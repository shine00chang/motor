from . import *

params = Parameters()
params.cored = True 
params.N = 13
params.R = 0.05
params.D = 0.003
params.t_coil = 0.01
params.t_nd = 0.0032

r = sim(params, graph=1)
print(f"axial load (Maxwell stress):\t{r.axial_load_maxwell:.4e} N")
print(f"axial load (B^2 A / 2mu0):\t{r.axial_load_bn:.4e} N")
print(f"L_ph (one phase):\t{r.L_ph:.4e} H")
print(f"B_g (first coil, no load):\t{r.B_g:.4e} T")
print(f"holding torque:\t{r.holding_torque:.4e} Nm")
print(f"max rpm no load:\t{r.rpm_noload:.1f} rpm")
print(f"peak efficiency:\t{r.peak_efficiency * 100:.1f} %")
print(f"peak power, uncapped current:\t{r.peak_power_uncapped:.1f} W")
print(f"torque derate corner:\t{r.rpm_corner:.1f} rpm ({r.w_corner:.1f} rad/s)")
