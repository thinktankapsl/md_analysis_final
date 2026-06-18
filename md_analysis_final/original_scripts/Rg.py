import MDAnalysis as mda
import numpy as np
import matplotlib.pyplot as plt

# Single topology/trajectory pair
top = "npt.gro"
traj = "final_pbc.xtc"

u = mda.Universe(top, traj)
complex_structure = u.select_atoms("protein or resname UNL")

# Time in ns
dt = u.trajectory.dt / 1000.0  # ps → ns
time_ns = np.arange(len(u.trajectory)) * dt

# Radius of Gyration in Å
Rg_values = np.array([
    complex_structure.radius_of_gyration() * 10.0
    for ts in u.trajectory
])

# Plot
plt.figure(figsize=(10, 6))
plt.plot(time_ns, Rg_values, color="blue", linewidth=1.5)

plt.xlabel("Time (ns)", fontsize=12)
plt.ylabel("Radius of Gyration (Å)", fontsize=12)
plt.title("Radius of Gyration Over Time (Protein + Ligand)", fontsize=14)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("radius_of_gyration_single.png", dpi=300)
plt.show()
