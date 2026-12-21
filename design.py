import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

mu0 = 1.25663706127e-6
muR = 1 # relative permeability of core
S = 12
P = 10
kw = 0.933 # grabbed online for 12s10p

V_max = 30 / np.sqrt(3)
I_max = 10 # A

D = 0.005 # m
N = 10 # Turns. not per meter.

A_coil = np.pi * 0.05 ** 2 / S # m2. Area of single coil.
A_nd = 0.0064 * 0.0245 * 2 # m2. Area of magnet for a single tooth.
t_coil = 0.01 # m
t_nd = 0.005 # m. thickness of magnet
B_nd = 1.24 # T. Remanence

A_wire = 1e-6 # m2

resistance = N * 0.2 / A_wire * 1.68e-8 # ohms. assuming 20cm per turn. Per coil. 

# 0. Derived quantities 
B_g = B_nd / (1 + muR * D / t_nd) # T. Air gap flux density. from 1D circuit
L = mu0 * muR * N * N * A_coil / t_coil # H, inductance of one coil

print(f"coil resistance:\t{resistance:.4e} ohm")
print(f"B_gap:\t{B_g:.4e} T")

# 1. Holding Torque

print(f"A_coil:\t{A_coil:.4e} m2")
print(f"A_nd:\t{A_nd:.4e} m2")

# NOTE: Below is an attempt at finding torque by modeling each coil-pole pair as point magnetic charges. 
# It over-estimates by alot. probably because the displacement is a lot smaller than the magnet size.

# m1 = B_nd * A_nd * t_nd / mu0 # A/m. permanent 
# m2 = N * I_max * A_coil # A/m. coil
#
# print(f"m_nd:\t{m1:.4e} Am2")
# print(f"m_coil:\t{m2:.4e} Am2")
#
# x = np.linspace(0, 0.01, 100) # m
# r = np.sqrt(D*D + x*x)
# theta = np.arcsin(x/r)
# Fb_x = (3 * mu0 / (4 * np.pi * r ** 5)) * m1 * m2 * x * (1 - 5 * np.cos(theta) ** 2)
#
# fig, ax = plt.subplots()
# ax.plot(x, Fb_x)
# ax.set_title("lateral force on magnet-coil pair over lateral displacement")
# ax.set_xlabel("lateral displacement [m]")
# ax.set_ylabel("force [N]")
# secax = ax.secondary_yaxis("right", functions=(lambda F: F * R_force * 0.5 * S * kw, lambda T: T / (R_force * 0.5 * S * kw)))
# secax.set_ylabel("holding torque [Nm]")
#
# # 1b. Find optimal x for max force
# i = np.argmax(-Fb_x)
# T_holding = -Fb_x[i] * R_force * 0.5 * S * kw
#
# print(f"holding torque:\t{T_holding:.4e} Nm")

# NOTE: 

# Back emf coefficient. Rate of change of magnetic flux in coil wrt. angle.
# Not sure what units but,
# rad/s (mech) -> V
# A -> Nm (dJ/dtheta)
k_e = N * A_nd * B_g * (S/3) * kw * (P/2)
T_holding = 1.5 * k_e * I_max

print(f"holding torque:\t{T_holding:.4e} Nm")

# 2. Torque-speed curve
# Per-phase quantities (S/3 coils in series per phase)
R_ph = resistance * S/3 # ohm
L_ph = L * S/3 # H

w_noload = V_max / k_e # mechanical rad/s where back-EMF alone reaches V_max
print(f"max rpm no load:\t{w_noload * 30 / np.pi:.1f} rpm")

# Sweep SPEED and solve for the current, instead of sweeping current and solving for speed.
# At each speed the terminal voltage |V| = sqrt((R*iq + E)^2 + (w_e*L*iq)^2) must stay <= V_max.
# That is a quadratic in iq, so the largest allowed iq has a closed form.
w_m = np.linspace(0, w_noload, 500) # mechanical rad/s
w_e = P/2 * w_m # electrical rad/s
E = k_e * w_m # peak phase back-EMF
Z2 = R_ph**2 + (w_e * L_ph)**2

disc = (R_ph * E)**2 - Z2 * (E**2 - V_max**2)
I_volt = (-R_ph * E + np.sqrt(np.maximum(disc, 0))) / Z2 # voltage-limited current
I_use = np.minimum(I_max, I_volt) # current limit applies at low speed, voltage limit at high speed

T = 1.5 * k_e * I_use
P_mech = T * w_m
P_in = 1.5 * I_use**2 * R_ph + 1.5 * w_m * k_e * I_use
rpm = w_m * 30 / np.pi

# Check: terminal voltage never exceeds V_max
V_check = np.hypot(R_ph * I_use + E, w_e * L_ph * I_use)
assert V_check.max() <= V_max * (1 + 1e-9), "voltage limit violated"


fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(rpm, T, 'b', label="torque")
ax.set_xlim(left=0)
ax.set_ylim(bottom=0)
ax.set_xlabel("rpm")
ax.set_ylabel("torque [Nm]", color='b')
ax.set_title("motor curve")
secax = ax.secondary_yaxis(-0.14, functions=(lambda T_: T_ / T[0] * I_max, lambda I_: I_ / I_max * T[0]))
secax.set_ylabel("current [A]")

ax2 = ax.twinx()
ax2.plot(rpm, P_mech, 'r', label="mechanical power")
ax2.plot(rpm, P_in, 'g--', label="electrical power")
ax2.set_ylim(bottom=0)
ax2.set_ylabel("power [W]")

ax3 = ax.twinx()
ax3.spines["right"].set_position(("axes", 1.15))
ax3.plot(rpm, P_mech / P_in, 'y--', label="efficiency")
ax3.set_ylim([0, 1])
ax3.set_ylabel("efficiency [/]")


h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
h3, l3 = ax3.get_legend_handles_labels()
ax2.legend(h1 + h2 + h3, l1 + l2 + l3, loc='lower left')

fig.tight_layout()
plt.show()
