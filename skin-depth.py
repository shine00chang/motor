import numpy as np
import matplotlib.pyplot as plt

# Motor & silicon steel parameters
p = 5                # Pole pairs (12s10p motor -> 10 poles / 2)
mu_0 = 4 * np.pi * 1e-7
rho = 5.0e-7         # Resistivity of typical silicon steel (ohm-m)
mu_r = 1500          # Typical relative permeability before saturation

# RPM sweep (avoid 0 to prevent division by zero)
rpm = np.linspace(500, 12000, 500)
f_e = (rpm / 60.0) * p

# Skin depth in mm
delta_mm = np.sqrt(rho / (np.pi * f_e * mu_0 * mu_r)) * 1000.0

# Create plot
plt.figure(figsize=(8, 5))
plt.plot(rpm, delta_mm, linewidth=2.5, color='#1f77b4', label='Skin Depth $\\delta$')

# Common lamination thicknesses for reference
for t_mm, color, style in [(0.50, '#d62728', '--'), (0.35, '#ff7f0e', '--'), (0.20, '#2ca02c', '--')]:
    plt.axhline(y=t_mm, color=color, linestyle=style, linewidth=1.2, label=f'{t_mm:.2f} mm lamination')

plt.title('Silicon Steel Skin Depth vs. Mechanical Speed (12s10p, p=5)', fontsize=13, fontweight='bold')
plt.xlabel('Mechanical Speed (RPM)', fontsize=11)
plt.ylabel('Skin Depth $\\delta$ (mm)', fontsize=11)
plt.xlim(500, 12000)
plt.ylim(0, 1.5)
plt.grid(True, linestyle=':', alpha=0.7)
plt.legend(loc='upper right')
plt.tight_layout()

plt.show()
