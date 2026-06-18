import MDAnalysis as mda
import numpy as np
import matplotlib.pyplot as plt
from MDAnalysis.analysis.rms import RMSF

# ====== Single (TPR, XTC) pair ====== #
top = "md.tpr"
traj = "final_pbc.xtc"

u = mda.Universe(top, traj)

# Select Cα atoms
ca_atoms = u.select_atoms("name CA")
residue_ids = ca_atoms.resids

# Compute RMSF
rmsf = RMSF(ca_atoms).run()

# ====== Plot RMSF ====== #
plt.figure(figsize=(10, 6))
plt.plot(residue_ids, rmsf.rmsf, color="blue", linewidth=1.5)

plt.xlabel("Residue Number", fontsize=12)
plt.ylabel("RMSF (Å)", fontsize=12)
plt.title("Residue-wise RMSF (Cα Atoms)", fontsize=14)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("rmsf_single.png", dpi=300)
plt.show()
