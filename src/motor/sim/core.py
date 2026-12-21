from dataclasses import dataclass

import numpy as np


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


