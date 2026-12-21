from dataclasses import dataclass
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np

mu0 = 1.25663706127e-6


@dataclass
class Parameters:
    """Design parameters for the axial flux motor."""
    muR: float = 1  # relative permeability of core
    S: int = 12  # slots
    P: int = 10  # poles
    kw: float = 0.933  # winding factor, grabbed online for 12s10p

    cored: bool = True # yes or no iron core in coil

    V_max: float = 30 / np.sqrt(3)  # V. peak phase voltage
    I_max: float = 10  # A

    D: float = 0.005  # m
    N: int = 10  # Turns. not per meter.

    R: float = 0.05
    A_coil: Optional[float] = None
    A_nd: Optional[float] = None
    t_coil: float = 0.01  # m
    t_nd: float = 0.005  # m. thickness of magnet
    B_nd: float = 1.24  # T. Remanence

    A_wire: float = 1e-6  # m2

    def __post_init__(self):
        if self.A_coil is None:
            self.A_coil = np.pi * self.R ** 2 / self.S * 0.7
        if self.A_nd is None:
            self.A_nd = np.pi * self.R ** 2 / self.P * 0.7


@dataclass
class Results:
    """Key performance values returned by design_sim."""
    axial_load: float # N.
    holding_torque: float  # Nm. torque at zero speed, T(0)
    w_noload: float  # rad/s (mech). max speed at no load
    peak_efficiency: float  # 0 to 1
    peak_power_uncapped: float  # W. peak mechanical power with no current limit (voltage limit only)
    w_corner: float  # rad/s (mech). speed at which I_volt first drops below I_max
    heat: float # W
    B_g: float # T
    params: "Parameters"

    @property
    def rpm_noload(self):
        return self.w_noload * 30 / np.pi

    @property
    def rpm_corner(self):
        return self.w_corner * 30 / np.pi


def design_sim(params: Parameters, graph=0) -> Results:
    muR, S, P, kw = params.muR, params.S, params.P, params.kw
    V_max, I_max = params.V_max, params.I_max
    D, N = params.D, params.N
    A_coil, A_nd, t_coil, t_nd, B_nd = params.A_coil, params.A_nd, params.t_coil, params.t_nd, params.B_nd
    A_wire = params.A_wire

    resistance = N * params.R * (2+2/S) / A_wire * 1.68e-8  # ohms. assuming 20cm per turn. Per coil.

    # 0. Derived quantities
    g = D if params.cored else D + t_coil
    B_g = B_nd / (1 + 1.05 * g / t_nd)  # T. Air gap flux density. from 1D circuit
    L = mu0 * muR * N * N * A_coil / t_coil  # H, inductance of one coil

    if not params.cored:
        B_g = B_g * 0.6 # eyeballed leakage factor

    # 1. Back emf coefficient. Rate of change of magnetic flux in coil wrt. angle.
    # Not sure what units but,
    # rad/s (mech) -> V
    # A -> Nm (dJ/dtheta)
    # NOTE: this assumes the flux through the coil is equivalent to the air-gap flux. This
    # is an overestimate without a low reluctance core, because some flux will leak out of the coil.
    k_e = N * A_coil * B_g * (S/3) * kw * (P/2)

    # 2. Torque-speed curve
    # Per-phase quantities (S/3 coils in series per phase)
    R_ph = resistance * S/3  # ohm
    L_ph = L * S/3  # H

    w_noload = V_max / k_e  # mechanical rad/s where back-EMF alone reaches V_max

    # Sweep SPEED and solve for the current, instead of sweeping current and solving for speed.
    # At each speed the terminal voltage |V| = sqrt((R*iq + E)^2 + (w_e*L*iq)^2) must stay <= V_max.
    # That is a quadratic in iq, so the largest allowed iq has a closed form.
    w_m = np.linspace(0, w_noload, 500)  # mechanical rad/s
    w_e = P/2 * w_m  # electrical rad/s
    E = k_e * w_m  # peak phase back-EMF
    Z2 = R_ph**2 + (w_e * L_ph)**2

    disc = (R_ph * E)**2 - Z2 * (E**2 - V_max**2)
    I_volt = (-R_ph * E + np.sqrt(np.maximum(disc, 0))) / Z2  # voltage-limited current
    I_use = np.minimum(I_max, I_volt)  # current limit applies at low speed, voltage limit at high speed

    T = 1.5 * k_e * I_use
    P_mech = T * w_m
    P_in = 1.5 * I_use**2 * R_ph + 1.5 * w_m * k_e * I_use
    eff = np.divide(P_mech, P_in, out=np.zeros_like(P_mech), where=P_in > 0)  # P_in = 0 at no load
    rpm = w_m * 30 / np.pi

    # Uncapped current case: no I_max, only the voltage limit applies
    T_unc = 1.5 * k_e * I_volt
    P_mech_unc = T_unc * w_m

    # 3. Axial force
    axial_load = 0
    if params.cored: 
        B = B_nd + mu0*muR*N/t_coil*I_max
        axial_load = 0.5 * B * B * A_coil * S / 2 / mu0

    # Check: terminal voltage never exceeds V_max
    V_check = np.hypot(R_ph * I_use + E, w_e * L_ph * I_use)
    assert V_check.max() <= V_max * (1 + 1e-9), "voltage limit violated"
    V_check_unc = np.hypot(R_ph * I_volt + E, w_e * L_ph * I_volt)
    assert V_check_unc.max() <= V_max * (1 + 1e-9), "voltage limit violated (uncapped)"

    results = Results(
        holding_torque=T[0],
        axial_load=axial_load,
        w_noload=w_noload,
        peak_efficiency=eff.max(),
        peak_power_uncapped=P_mech_unc.max(),
        w_corner=w_m[np.argmax(I_volt < I_max)],  # first speed where the voltage limit takes over
        heat = 1.5 * I_max**2 * R_ph, 
        B_g = B_g,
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
    params.muR = 4000
    params.N = 30
    params.A_coil = 0.024*0.04
    params.A_nd = 0.03*0.04
    params.D = 0.05
    params.R = 0.05
    params.l = 0.01

    r = design_sim(params, graph=1)
    print(f"axial load:\t{r.axial_load:.4e} N")
    print(f"holding torque:\t{r.holding_torque:.4e} Nm")
    print(f"max rpm no load:\t{r.rpm_noload:.1f} rpm")
    print(f"peak efficiency:\t{r.peak_efficiency * 100:.1f} %")
    print(f"peak power, uncapped current:\t{r.peak_power_uncapped:.1f} W")
    print(f"torque derate corner:\t{r.rpm_corner:.1f} rpm ({r.w_corner:.1f} rad/s)")
    print(f"Air gap field:\t{r.B_g:.1f} T")
