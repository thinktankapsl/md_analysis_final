import MDAnalysis as mda
from MDAnalysis.analysis.rms import RMSD
import matplotlib.pyplot as plt

# Single topology/trajectory pair
top = "npt.gro"
traj = "final_pbc.xtc"

u = mda.Universe(top, traj)
complex_structure = u.select_atoms("protein or resname EFZ")

# Reference from the same topology
ref = mda.Universe(top)
ref_complex = ref.select_atoms("protein or resname EFZ")

# RMSD analysis
rmsd_analysis = RMSD(complex_structure, reference=ref_complex, select="all")
rmsd_analysis.run()

time_ns = rmsd_analysis.rmsd[:, 1] / 1000.0  # ps → ns
rmsd_values = rmsd_analysis.rmsd[:, 2]

plt.figure(figsize=(8, 5))
plt.plot(time_ns, rmsd_values, color="blue", linewidth=1.5)
plt.xlabel("Time (ns)", fontsize=12)
plt.ylabel("RMSD (Å)", fontsize=12)
plt.title("RMSD of Protein-Ligand Complex", fontsize=14)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("complex_rmsd_single.png", dpi=300)
plt.show()
