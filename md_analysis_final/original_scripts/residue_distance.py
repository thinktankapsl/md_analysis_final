import MDAnalysis as mda
from MDAnalysis.analysis import distances
import numpy as np
import matplotlib.pyplot as plt
import os

# ========= Single Simulation ========= #
tpr = "md.tpr"
xtc = "final_pbc.xtc"

# Residue to analyze
resname = "GLY"
resid = 190

output_dir = "distance_outputs"
os.makedirs(output_dir, exist_ok=True)

print(f"▶ Processing {resname}{resid} in single simulation...")

u = mda.Universe(tpr, xtc)

ligand = u.select_atoms("resname EFZ")
residue = u.select_atoms(f"resname {resname} and resid {resid}")
res_atoms = residue.atoms

time_ns = []
distances_min = []

for ts in u.trajectory:
    time_ns.append(ts.time / 1000.0)

    dist_matrix = distances.distance_array(res_atoms.positions, ligand.positions)
    min_dist_idx = np.unravel_index(np.argmin(dist_matrix), dist_matrix.shape)
    distance = dist_matrix[min_dist_idx]
    distances_min.append(distance)

plt.figure(figsize=(12, 6))

plt.axhspan(0, 2.0, facecolor="skyblue", alpha=0.3, label="< 2.0 Å (Very Close Contact)")
plt.axhspan(2.0, 3.5, facecolor="lightgreen", alpha=0.3, label="2.0–3.5 Å (Equilibrium Contact)")
plt.axhspan(3.5, 10, facecolor="lightcoral", alpha=0.2, label="> 3.5 Å (Weak/No Contact)")

plt.plot(time_ns, distances_min, color="r", linewidth=1.5, label="Single Simulation")

plt.xlabel("Time (ns)", fontsize=12)
plt.ylabel("Minimum Distance (Å)", fontsize=12)
plt.title(f"Minimum Distance: {resname}{resid} - Ligand (EFZ)", fontsize=14)
plt.ylim(0, 10)
plt.legend(loc="upper right", fontsize=10)
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()

output_file = f"{output_dir}/{resname.lower()}{resid}_distance_plot.png"
plt.savefig(output_file, dpi=300)
plt.show()

print(f"✅ Plot saved: {output_file}")
