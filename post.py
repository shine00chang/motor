import sys
from dataclasses import dataclass
from typing import Optional

sys.path.insert(0, "/Applications/femm_gui.app/Contents/Resources/bindings/pyfemm")
import femm  # pyfemm
import matplotlib.pyplot as plt
import numpy as np

import sim

mu0 = 1.25663706127e-6


@dataclass
class Parameters:
    """Design parameters for the axial flux motor."""
    S: int = 12  # slots
    P: int = 10  # poles
    kw: float = 0.933  # winding factor, grabbed online for 12s10p

    cored: bool = True # yes or no iron core in coil

    V_max: float = 30 / np.sqrt(3)  # V. peak phase voltage
    I_max: float = 10  # A

    D: float = 0.005  # m
    N: int = 10  # Turns. not per meter.

    R: float = 0.05  # m. outer radius
    R_in: float = 0.035  # m. inner radius
    tooth_frac: float = 0.5  # tooth width as a fraction of the coil width (FEMM model)

    A_coil: Optional[float] = None  # m2. Area of single coil. Defaults to pi * R^2 / S
    A_nd: float = 0.0064 * 0.0245 * 2  # m2. Area of magnet for a single tooth.
    t_coil: float = 0.01  # m
    t_nd: float = 0.005  # m. thickness of magnet
    B_nd: float = 1.24  # T. Remanence

    A_wire: float = 1e-6  # m2

    def __post_init__(self):
        if self.A_coil is None:
            self.A_coil = 0.5 * (0.003 + self.R) * 2 * np.pi * self.R / self.S
        if self.A_nd is None:
            self.A_nd = 0.5 * (0.003 + self.R) * 2 * np.pi * self.R / self.P


@dataclass
class Results:
    """Key performance values returned by design_sim."""
    axial_load_maxwell: float  # N. axial force on the rotor, weighted Maxwell stress tensor (FEMM, at I_max)
    axial_load_bn: float  # N. axial force from the RMS Bn in the air gap, B^2 A / 2 mu0 (FEMM, at I_max)
    L_ph: float # H. one phase
    B_g: float  # T. average Bn across the first coil at mid air gap, no load (FEMM)
    holding_torque: float  # Nm. torque at zero speed, T(0)
    w_noload: float  # rad/s (mech). max speed at no load
    peak_efficiency: float  # 0 to 1
    peak_power_uncapped: float  # W. peak mechanical power with no current limit (voltage limit only)
    w_corner: float  # rad/s (mech). speed at which I_volt first drops below I_max
    params: "Parameters"

    @property
    def rpm_noload(self):
        return self.w_noload * 30 / np.pi

    @property
    def rpm_corner(self):
        return self.w_corner * 30 / np.pi


def _load(path):
    """Re-open an analyzed FEMM model and load its solution into the post processor."""
    femm.opendocument(path)
    femm.mi_loadsolution()


def _unload():
    femm.mo_close()
    femm.mi_close()


def design_sim(params: Parameters, graph=0) -> Results:
    S, P = params.S, params.P
    V_max, I_max = params.V_max, params.I_max
    N = params.N
    A_coil, t_coil = params.A_coil, params.t_coil
    A_wire = params.A_wire


    geom = sim._geometry(params)
    W, depth, wc = geom["W"], geom["depth"], geom["wc"]  # m. model width, depth, coil width
    y_gap = 0.5 * (geom["y"][3] + geom["y"][4])  # m. middle of the air gap
    eps = 1e-6  # m. keeps contour end points off the periodic edges

    # 0. Derived quantities
    resistance = N * 2 * params.R / A_wire * 1.68e-8  # ohms. assuming 2R length per turn. Per coil.

    # Analytical inductance. The application of muR is wrong because it is assuming a muR core through the whole magnetic circuit.
    # L = mu0 * muR * N * N * A_coil / t_coil  # H, inductance of one coil

    # 1. Back emf coefficient. Rate of change of magnetic flux in coil wrt. angle.
    # rad/s (mech) -> V
    # A -> Nm (dJ/dtheta)
    # FEMM at zero current. Rotor position is fixed, so one phase on its own reads cos(angle) times its
    # peak. Take the amplitude of the three phase flux linkage space vector instead, which does not depend
    # on where the rotor happens to be. (The max picks the right rotation direction for the phase order.)
    path_noload = sim.design_sim(params, currents=(0, 0, 0))
    femm.mi_loadsolution()
    lam = np.array([np.real(femm.mo_getcircuitproperties(c)[2]) for c in sim.PHASES])  # Wb. flux linkage of A, B, C
    a = np.exp(2j * np.pi / 3)
    lam_pk = 2/3 * max(abs(lam[0] + a * lam[1] + a**2 * lam[2]), abs(lam[0] + a**2 * lam[1] + a * lam[2]))
    k_e = lam_pk * (P/2)
    _unload()

    # 2. Torque-speed curve
    # Per-phase quantities (S/3 coils in series per phase)
    R_ph = resistance * S/3  # ohm

    # Effective synchronous phase inductance (includes mutual coupling):
    # Recall LI = phi
    lam_noload = lam
    path_loaded = sim.design_sim(params, currents=(I_max, -0.5 * I_max, -0.5 * I_max))
    femm.mi_loadsolution()
    lam_loaded = np.array([np.real(femm.mo_getcircuitproperties(c)[2]) for c in sim.PHASES])  # Wb. flux linkage of A, B, C
    _unload()
    L_ph = abs(lam_loaded[0] - lam_noload[0]) / I_max

    # mechanical rad/s where back-EMF alone reaches V_max
    w_noload = V_max / k_e

    # Sweep SPEED and solve for the current, instead of sweeping current and solving for speed.
    # At each speed the terminal voltage |V| = sqrt((R*iq + E)^2 + (w_e*L*iq)^2) must stay <= V_max.
    # That is a quadratic in iq, so the largest allowed iq has a closed form.
    w_m = np.linspace(0, w_noload, 500)  # mechanical rad/s
    w_e = P/2 * w_m  # electrical rad/s
    E = k_e * w_m  # peak phase back-EMF

    A = R_ph**2 + (w_e * L_ph)**2
    B = 2 * R_ph * E
    C = E*E - V_max*V_max

    disc = B*B - 4*A*C
    I_volt = (-B + np.sqrt(np.maximum(disc, 0))) / (2*A)  # voltage-limited current
    I_use = np.minimum(I_max, I_volt)  # current limit applies at low speed, voltage limit at high speed

    T = 1.5 * k_e * I_use
    P_mech = T * w_m
    P_in = 1.5 * I_use**2 * R_ph + 1.5 * w_m * k_e * I_use
    eff = np.divide(P_mech, P_in, out=np.zeros_like(P_mech), where=P_in > 0)  # P_in = 0 at no load
    rpm = w_m * 30 / np.pi

    # Uncapped current case: no I_max, only the voltage limit applies
    T_unc = 1.5 * k_e * I_volt
    P_mech_unc = T_unc * w_m

    # 3. Axial force on the rotor, FEMM at I_max (default phase currents of sim.design_sim)
    sim.design_sim(params)
    femm.mi_loadsolution()

    # a. weighted Maxwell stress tensor, y component, over the rotor backiron and magnets
    femm.mo_clearblock()
    femm.mo_groupselectblock(sim.GROUP_ROTOR)
    axial_load_maxwell = femm.mo_blockintegral(19)
    femm.mo_clearblock()

    # b. RMS Bn along the full length of the middle of the air gap, then F = B^2 A / 2 mu0
    femm.mo_clearcontour()
    femm.mo_addcontour(eps, y_gap)
    femm.mo_addcontour(W - eps, y_gap)
    Bn_rms = np.sqrt(femm.mo_lineintegral(5)[1])  # 5 = (B.n)^2: total, average
    axial_load_bn = Bn_rms**2 * (W * depth) / (2 * mu0)
    femm.mo_clearcontour()
    _unload()

    # 4. Air gap flux density: average Bn across the first coil at the middle of the air gap, no load
    _load(path_noload)
    femm.mo_clearcontour()
    femm.mo_addcontour(eps, y_gap)
    femm.mo_addcontour(wc - eps, y_gap)
    B_g = abs(femm.mo_lineintegral(0)[1])  # 0 = B.n: total, average. abs() because the sign follows the contour direction
    femm.mo_clearcontour()
    #_unload()

    # Check: terminal voltage never exceeds V_max
    V_check = np.hypot(R_ph * I_use + E, w_e * L_ph * I_use)
    assert V_check.max() <= V_max * (1 + 1e-9), "voltage limit violated"
    V_check_unc = np.hypot(R_ph * I_volt + E, w_e * L_ph * I_volt)
    assert V_check_unc.max() <= V_max * (1 + 1e-9), "voltage limit violated (uncapped)"

    results = Results(
        holding_torque=T[0],
        axial_load_maxwell=axial_load_maxwell,
        axial_load_bn=axial_load_bn,
        L_ph=L_ph,
        B_g=B_g,
        w_noload=w_noload,
        peak_efficiency=eff.max(),
        peak_power_uncapped=P_mech_unc.max(),
        w_corner=w_m[np.argmax(I_volt < I_max)],  # first speed where the voltage limit takes over
        params=params
    )

    if not graph:
        return results 

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(rpm, T, 'b', label="torque")
    ax.plot(rpm, T_unc, 'b:', label="torque (uncapped current)")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("rpm")
    ax.set_ylabel("torque [Nm]", color='b')
    ax.set_title("motor curve")
    secax = ax.secondary_yaxis(-0.14, functions=(lambda T_: T_ / T[0] * I_max, lambda I_: I_ / I_max * T[0]))
    secax.set_ylabel("current [A]")

    ax2 = ax.twinx()
    ax2.plot(rpm, P_mech, 'r', label="mechanical power")
    ax2.plot(rpm, P_mech_unc, 'r:', label="mechanical power (uncapped current)")
    ax2.plot(rpm, P_in, 'g--', label="electrical power")
    ax2.set_ylim(bottom=0)
    ax2.set_ylabel("power [W]")

    ax3 = ax.twinx()
    ax3.spines["right"].set_position(("axes", 1.15))
    ax3.plot(rpm, eff, 'y--', label="efficiency")
    ax3.set_ylim([0, 1])
    ax3.set_ylabel("efficiency [/]")

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    h3, l3 = ax3.get_legend_handles_labels()
    ax2.legend(h1 + h2 + h3, l1 + l2 + l3, loc='lower left')

    fig.tight_layout()
    plt.show()

    return results

if __name__ == "__main__":
    params = Parameters()
    params.cored = True 
    params.N = 20

    r = design_sim(params, graph=1)
    print(f"axial load (Maxwell stress):\t{r.axial_load_maxwell:.4e} N")
    print(f"axial load (B^2 A / 2mu0):\t{r.axial_load_bn:.4e} N")
    print(f"L_ph (one phase):\t{r.L_ph:.4e} H")
    print(f"B_g (first coil, no load):\t{r.B_g:.4e} T")
    print(f"holding torque:\t{r.holding_torque:.4e} Nm")
    print(f"max rpm no load:\t{r.rpm_noload:.1f} rpm")
    print(f"peak efficiency:\t{r.peak_efficiency * 100:.1f} %")
    print(f"peak power, uncapped current:\t{r.peak_power_uncapped:.1f} W")
    print(f"torque derate corner:\t{r.rpm_corner:.1f} rpm ({r.w_corner:.1f} rad/s)")
