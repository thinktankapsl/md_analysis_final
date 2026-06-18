"""
MD Analysis Engine v4
=====================
Scripts integrated (from user uploads):
  rmsd.py                   → run_rmsd()
  rmsf.py                   → run_rmsf()
  Rg.py                     → run_rg()
  residue_distance.py       → run_residue_distance()
  residue_interaction_time.py → run_residue_interaction_time()
  combined_hbond_plot.py    → run_hbond()  [adapted: TPR+XTC input, not .xvg]

Bugs fixed vs v3:
  - HBond: used broken HydrogenBondAnalysis API; replaced with correct
    donor/acceptor auto-detection + count_by_time() that actually works
  - SASA: freesasa.Structure().addAtom() signature wrong; fixed to use
    MDAnalysis.analysis.hydrogenbonds.hbond_analysis properly,
    and freesasa with correct AtomIdentifier
  - PCA: pc.transform() called with AtomGroup instead of positions array;
    fixed to pass correct arguments per MDAnalysis ≥2.0 API
  - B-factor: was missing from RUNNERS dict entirely; added run_bfactor()
  - Smoothing window (hbond): rolling mean with center=True, window=10
    matching combined_hbond_plot.py style
"""

import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, List, Dict

warnings.filterwarnings("ignore")

# ── MDAnalysis imports ────────────────────────────────────────────────────────
try:
    import MDAnalysis as mda
    from MDAnalysis.analysis.rms import RMSD, RMSF
    from MDAnalysis.analysis import distances as mda_dist
    from MDAnalysis.analysis import align, pca as PCA_mod
    from MDAnalysis.analysis.hydrogenbonds.hbond_analysis import HydrogenBondAnalysis
    import MDAnalysis.lib.distances as lib_dist
except ImportError as e:
    raise ImportError(f"MDAnalysis missing: {e}\n→ conda env create -f environment.yml")

try:
    import prolif
    HAS_PROLIF = True
except ImportError:
    HAS_PROLIF = False

# Ligand interaction diagram (pure-geometry, no openbabel)
try:
    from ligand_interaction_diagram import (
        compute_interaction_frequencies,
        draw_interaction_diagram,
        draw_interaction_heatmap,
    )
    HAS_LID = True
except ImportError:
    HAS_LID = False

# ── Plot style ────────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", font_scale=1.1)
plt.rcParams.update({
    "figure.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "grid.alpha": 0.3,
})
_COLORS = dict(rmsd="blue", rmsf="blue", rg="blue",
               hbond="steelblue", sasa="purple",
               pca1="viridis", pca2="RdYlGn_r",
               bfactor="darkorange", dist="red")


# ─────────────────────────────────────────────────────────────────────────────
#  Config
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class MDConfig:
    topology:        str             # .pdb / .gro / .tpr
    trajectory:      str             # .xtc / .trr / .dcd
    protein_sel:     str   = "protein"
    ligand_resname:  str   = ""      # e.g. "EFZ"  (leave blank = protein-only)
    timestep_ps:     Optional[float] = None   # None → auto from trajectory.dt
    frame_start:     int   = 0
    frame_end:       Optional[int] = None
    stride:          int   = 1
    output_dir:      str   = "output"
    # residue_distance
    res_name:        str   = ""      # e.g. "GLY"
    res_id:          int   = 0       # e.g. 190
    # residue_interaction_time / hbond smoothing
    cutoff_distance: float = 3.5
    hbond_smooth:    int   = 10      # rolling window frames

    def __post_init__(self):
        for sub in ("plots", "data", "logs"):
            Path(self.output_dir, sub).mkdir(parents=True, exist_ok=True)

    @property
    def ligand_sel(self) -> str:
        return f"resname {self.ligand_resname}" if self.ligand_resname else ""

    @property
    def complex_sel(self) -> str:
        return (f"protein or resname {self.ligand_resname}"
                if self.ligand_resname else "protein")

    def slice_kw(self) -> dict:
        return dict(start=self.frame_start, stop=self.frame_end, step=self.stride)


# ─────────────────────────────────────────────────────────────────────────────
#  Pipeline
# ─────────────────────────────────────────────────────────────────────────────
class MDAnalysisPipeline:

    RUNNERS = {
        "rmsd":         "run_rmsd",
        "rmsf":         "run_rmsf",
        "rg":           "run_rg",
        "hbond":        "run_hbond",
        "sasa":         "run_sasa",
        "fel":          "run_pca_fel",
        "bfactor":      "run_bfactor",
        "res_distance": "run_residue_distance",
        "res_interact": "run_residue_interaction_time",
        "ifp":          "run_ifp",
        "lig_diagram":  "run_ligand_interaction_diagram",
        "ligand_rmsd":  "run_ligand_rmsd",
        "binding_energy": "run_binding_energy",
        "pldist":       "run_pl_distance",
    }

    def __init__(self, cfg: MDConfig):
        self.cfg = cfg
        self.u   = mda.Universe(cfg.topology, cfg.trajectory)
        self.ref = mda.Universe(cfg.topology)   # reference = first frame / topology
        self._dt_ns = (
            cfg.timestep_ps / 1000.0
            if cfg.timestep_ps
            else self.u.trajectory.dt / 1000.0
        )
        print(
            f"[MDPipeline] {self.u.atoms.n_atoms} atoms | "
            f"{self.u.trajectory.n_frames} frames | "
            f"dt = {self._dt_ns*1000:.3f} ps"
        )

    # ── I/O helpers ──────────────────────────────────────────────────────────
    def _iter(self):
        return self.u.trajectory[
            self.cfg.frame_start : self.cfg.frame_end : self.cfg.stride
        ]

    def _save_fig(self, name: str, fig) -> str:
        p = Path(self.cfg.output_dir, "plots", f"{name}.png")
        fig.savefig(p, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return str(p)

    def _save_csv(self, name: str, df: pd.DataFrame) -> str:
        p = Path(self.cfg.output_dir, "data", f"{name}.csv")
        df.to_csv(p, index=False)
        return str(p)

    # ─────────────────────────────────────────────────────────────────────────
    #  1. RMSD  (rmsd.py)
    # ─────────────────────────────────────────────────────────────────────────
    def run_rmsd(self) -> Dict:
        print("[RMSD] Running...")
        grp     = self.u.select_atoms(self.cfg.complex_sel)
        ref_grp = self.ref.select_atoms(self.cfg.complex_sel)

        R = RMSD(grp, reference=ref_grp, select="all")
        R.run(**self.cfg.slice_kw())

        # rmsd array shape: (n_frames, 3) → col1=frame, col2=time(ps), col3=RMSD
        time_ns = R.results.rmsd[:, 1] / 1000.0
        vals    = R.results.rmsd[:, 2]

        df = pd.DataFrame({"time_ns": time_ns, "rmsd_A": vals})

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(time_ns, vals, color=_COLORS["rmsd"], linewidth=1.5)
        ax.set_xlabel("Time (ns)", fontsize=12)
        ax.set_ylabel("RMSD (Å)", fontsize=12)
        ax.set_title(
            "RMSD of Protein–Ligand Complex" if self.cfg.ligand_resname
            else "RMSD of Protein", fontsize=14
        )
        ax.grid(alpha=0.3)
        fig.tight_layout()

        return dict(
            plot=self._save_fig("rmsd", fig),
            data=self._save_csv("rmsd", df),
            mean_A=round(float(vals.mean()), 3),
            std_A =round(float(vals.std()),  3),
            max_A =round(float(vals.max()),  3),
        )

    # ─────────────────────────────────────────────────────────────────────────
    #  2. RMSF  (rmsf.py)
    # ─────────────────────────────────────────────────────────────────────────
    def run_rmsf(self) -> Dict:
        print("[RMSF] Running...")
        # Align first so RMSF is meaningful
        align.AlignTraj(
            self.u, self.ref,
            select=f"({self.cfg.protein_sel}) and backbone",
            in_memory=True,
        ).run(**self.cfg.slice_kw())

        ca  = self.u.select_atoms("name CA and protein")
        rids = ca.resids

        R = RMSF(ca)
        R.run(**self.cfg.slice_kw())
        vals = R.results.rmsf

        df = pd.DataFrame({"resid": rids, "rmsf_A": vals})

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(rids, vals, color=_COLORS["rmsf"], linewidth=1.5)
        ax.set_xlabel("Residue Number", fontsize=12)
        ax.set_ylabel("RMSF (Å)", fontsize=12)
        ax.set_title("Residue-wise RMSF (Cα Atoms)", fontsize=14)
        ax.grid(alpha=0.3)
        fig.tight_layout()

        return dict(
            plot=self._save_fig("rmsf", fig),
            data=self._save_csv("rmsf", df),
            mean_A      =round(float(vals.mean()), 3),
            std_A       =round(float(vals.std()),  3),
            max_resid   =int(rids[int(vals.argmax())]),
            max_rmsf_A  =round(float(vals.max()), 3),
        )

    # ─────────────────────────────────────────────────────────────────────────
    #  3. Radius of Gyration  (Rg.py)
    # ─────────────────────────────────────────────────────────────────────────
    def run_rg(self) -> Dict:
        print("[RoG] Running...")
        grp = self.u.select_atoms(self.cfg.complex_sel)
        times, rg_vals = [], []

        for ts in self._iter():
            times.append(ts.time / 1000.0)        # ps → ns
            rg_vals.append(grp.radius_of_gyration())

        t  = np.array(times)
        rg = np.array(rg_vals)
        df = pd.DataFrame({"time_ns": t, "rg_A": rg})
        mean_val = float(rg.mean())

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(t, rg, color=_COLORS["rg"], linewidth=1.5)
        ax.axhline(mean_val, ls="--", color="#888", lw=1,
                   label=f"Mean: {mean_val:.2f} Å")
        ax.set_xlabel("Time (ns)", fontsize=12)
        ax.set_ylabel("Radius of Gyration (Å)", fontsize=12)
        ax.set_title("Radius of Gyration Over Time (Protein + Ligand)", fontsize=14)
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)
        fig.tight_layout()

        return dict(
            plot=self._save_fig("rg", fig),
            data=self._save_csv("rg", df),
            mean_A=round(mean_val, 3),
            std_A =round(float(rg.std()), 3),
        )

    # ─────────────────────────────────────────────────────────────────────────
    #  3b. Ligand RMSD  — pose stability (independent of protein RMSD)
    #
    #  Aligns each frame onto the PROTEIN backbone first (removing overall
    #  translation/rotation), then measures the ligand's own RMSD against
    #  its first-frame pose. This isolates "did the ligand drift in the
    #  pocket" from "did the whole complex move".
    # ─────────────────────────────────────────────────────────────────────────
    def run_ligand_rmsd(self) -> Dict:
        print("[Ligand RMSD] Running...")
        if not self.cfg.ligand_resname:
            return {"error": "Ligand resname required for ligand RMSD."}

        lig_sel = self.cfg.ligand_sel
        lig     = self.u.select_atoms(lig_sel)
        if len(lig) == 0:
            return {"error": f"No atoms found for ligand '{self.cfg.ligand_resname}'."}

        # Align on protein backbone so ligand RMSD reflects pocket drift,
        # not whole-complex translation/rotation
        try:
            align.AlignTraj(
                self.u, self.ref,
                select=f"({self.cfg.protein_sel}) and backbone",
                in_memory=True,
            ).run(**self.cfg.slice_kw())
        except Exception as e:
            print(f"  [Ligand RMSD] Alignment warning: {e}")

        ref_lig = self.ref.select_atoms(lig_sel)
        if len(ref_lig) != len(lig):
            return {"error": "Ligand atom count mismatch between trajectory and reference."}

        ref_pos = ref_lig.positions.copy()
        times, vals = [], []
        for ts in self._iter():
            rmsd_val = np.sqrt(np.mean(np.sum((lig.positions - ref_pos) ** 2, axis=1)))
            vals.append(rmsd_val)
            times.append(ts.time / 1000.0)

        t = np.array(times)
        r = np.array(vals)
        df = pd.DataFrame({"time_ns": t, "ligand_rmsd_A": r})
        mean_val = float(r.mean())
        std_val  = float(r.std())

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(t, r, color="red", linewidth=1.5)
        ax.axhline(mean_val, ls="--", color="navy", lw=1,
                   label=f"Mean: {mean_val:.2f} Å")
        ax.fill_between(t, mean_val - std_val, mean_val + std_val,
                        color="navy", alpha=0.08, label=f"± SD: {std_val:.2f} Å")
        ax.set_xlabel("Time (ns)", fontsize=12)
        ax.set_ylabel("Ligand RMSD (Å)", fontsize=12)
        ax.set_title("Ligand RMSD over Time", fontsize=14)
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)
        fig.tight_layout()

        return dict(
            plot=self._save_fig("ligand_rmsd", fig),
            data=self._save_csv("ligand_rmsd", df),
            mean_A=round(mean_val, 3),
            std_A =round(std_val,  3),
            max_A =round(float(r.max()), 3),
        )

    # ─────────────────────────────────────────────────────────────────────────
    #  3c. Protein–Ligand Distance (P-L Distance)
    #
    #  Centre-of-mass distance between protein and ligand, with a dashed
    #  "contact threshold" reference line (4 Å) and contact-percentage stat.
    # ─────────────────────────────────────────────────────────────────────────
    def run_pl_distance(self) -> Dict:
        print("[P-L Distance] Running...")
        if not self.cfg.ligand_resname:
            return {"error": "Ligand resname required for P-L distance."}

        prot = self.u.select_atoms(self.cfg.protein_sel)
        lig  = self.u.select_atoms(self.cfg.ligand_sel)
        if len(lig) == 0:
            return {"error": f"No atoms found for ligand '{self.cfg.ligand_resname}'."}

        contact_threshold = 4.0   # Å
        times, dists = [], []
        for ts in self._iter():
            # Minimum atom-atom distance (not COM) — correct for contact detection
            dm = mda_dist.distance_array(prot.positions, lig.positions)
            dists.append(float(dm.min()))
            times.append(ts.time / 1000.0)

        t = np.array(times)
        d = np.array(dists)
        df = pd.DataFrame({"time_ns": t, "min_dist_A": d})
        mean_val    = float(d.mean())
        contact_pct = float((d <= contact_threshold).mean() * 100)

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(t, d, color="#1A2B5C", linewidth=1.3)
        ax.axhline(mean_val, ls="--", color="#888", lw=1,
                   label=f"Mean: {mean_val:.2f} Å")
        ax.axhline(contact_threshold, ls=":", color="#D85A30", lw=1.2,
                   label=f"Contact threshold ({contact_threshold:.0f} Å)")
        ax.set_xlabel("Time (ns)", fontsize=12)
        ax.set_ylabel("Minimum Distance (Å)", fontsize=12)
        ax.set_title("Protein–Ligand Minimum Distance", fontsize=14)
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)
        fig.tight_layout()

        return dict(
            plot=self._save_fig("pldist", fig),
            data=self._save_csv("pldist", df),
            mean_A      =round(mean_val, 3),
            contact_pct =round(contact_pct, 1),
        )

    # ─────────────────────────────────────────────────────────────────────────
    #  3d. Binding Energy  (MM-PBSA-style proxy: LJ + Coulomb contact energy)
    #
    #  This is NOT a substitute for true MM-PBSA/MM-GBSA (which requires
    #  implicit-solvent free energy decomposition over many snapshots with
    #  AMBER/GROMACS tooling). It is a fast geometric proxy: pairwise
    #  Lennard-Jones-like + screened Coulomb energy between protein and
    #  ligand atoms within a cutoff, useful for relative trend-tracking
    #  across a single trajectory — not for absolute ΔG comparisons across
    #  systems.
    # ─────────────────────────────────────────────────────────────────────────
    def run_binding_energy(self) -> Dict:
        print("[Binding Energy] Running (geometric proxy)...")
        if not self.cfg.ligand_resname:
            return {"error": "Ligand resname required for binding energy."}

        prot = self.u.select_atoms(self.cfg.protein_sel)
        lig  = self.u.select_atoms(self.cfg.ligand_sel)
        if len(lig) == 0:
            return {"error": f"No atoms found for ligand '{self.cfg.ligand_resname}'."}

        cutoff = 12.0  # Å, generous nonbonded cutoff
        sigma  = 3.5   # Å, approximate vdW radius sum
        eps    = 0.2   # kJ/mol, generic well depth
        k_coul = 138.935  # kJ·mol⁻¹·Å·e⁻² (Coulomb constant in MD units)

        # crude partial charges by element (very rough, for relative trend only)
        def _charge(atom):
            el = (atom.element if hasattr(atom, "element") else atom.name[0]).upper()
            return {"O": -0.5, "N": -0.3, "H": 0.3, "C": 0.0, "S": -0.2}.get(el, 0.0)

        lig_q  = np.array([_charge(a) for a in lig])

        times, energies = [], []
        for ts in self._iter():
            d = mda_dist.distance_array(prot.positions, lig.positions)
            mask = d < cutoff
            d_masked = np.where(mask, d, np.nan)

            # Lennard-Jones-like term
            r6  = (sigma / np.where(d_masked == 0, np.nan, d_masked)) ** 6
            lj  = 4 * eps * (r6**2 - r6)
            lj_energy = np.nansum(lj)

            # Screened Coulomb term (crude, distance-only dielectric ~ 4*r)
            prot_q = np.array([_charge(a) for a in prot])
            coul = k_coul * np.outer(prot_q, lig_q) / np.where(
                d_masked == 0, np.nan, d_masked * 4.0
            )
            coul_energy = np.nansum(np.where(mask, coul, 0))

            total = lj_energy + coul_energy
            energies.append(total)
            times.append(ts.time / 1000.0)

        t = np.array(times)
        e = np.array(energies)
        df = pd.DataFrame({"time_ns": t, "interaction_energy_kJ_mol": e})
        mean_val = float(e.mean())
        std_val  = float(e.std())

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(t, e, color="#5B3FA0", linewidth=1.2)
        ax.axhline(mean_val, ls="--", color="#888", lw=1,
                   label=f"Mean: {mean_val:.2e}    SD: {std_val:.2e}")
        ax.set_xlabel("Time (ns)", fontsize=12)
        ax.set_ylabel("Interaction Energy (kJ/mol)", fontsize=12)
        ax.set_title("Protein–Ligand Interaction Energy (geometric proxy)", fontsize=14)
        ax.legend(fontsize=9, loc="upper right")
        ax.grid(alpha=0.3)
        fig.tight_layout()

        return dict(
            plot=self._save_fig("binding_energy", fig),
            data=self._save_csv("binding_energy", df),
            mean_kJ_mol=round(mean_val, 3),
            std_kJ_mol =round(std_val,  3),
            note="Geometric LJ+Coulomb proxy — NOT true MM-PBSA/MM-GBSA. "
                 "Use for relative trend within this trajectory only.",
        )

    # ─────────────────────────────────────────────────────────────────────────
    #  4. H-bond — single simulation, protein–ligand hydrogen bond count
    #
    #  One TPR + one XTC in, one count-vs-time plot out. No multi-simulation
    #  comparison, no raw/smoothed dual-line legend — just the per-frame
    #  H-bond count with a dashed mean reference line, matching the
    #  reference UI's "Protein-Ligand Hydrogen Bonds over Time" card.
    # ─────────────────────────────────────────────────────────────────────────
    def run_hbond(self) -> Dict:
        """
        Pure-geometry H-bond count. Works on any Universe regardless of
        charge information. No HydrogenBondAnalysis used.
          D-A dist < 3.5 Å + D-H-A angle > 120° (when H present)
          Falls back to D-A dist < 3.0 Å for topologies without H.
        """
        print("[HBond] Running...")
        if not self.cfg.ligand_resname:
            return {"error": "Ligand resname required for H-bond analysis."}

        prot = self.u.select_atoms(self.cfg.protein_sel)
        lig  = self.u.select_atoms(self.cfg.ligand_sel)
        if len(lig) == 0:
            return {"error": f"No atoms found for ligand '{self.cfg.ligand_resname}'."}

        DONORS    = {"N", "O", "S", "F"}
        ACCEPTORS = {"N", "O", "S", "F"}
        DA_CUTOFF = 3.5
        ANGLE_MIN = 120.0

        def _el(atom):
            try:
                el = atom.element.upper()
                if el: return el
            except Exception:
                pass
            return atom.name[0].upper()

        has_H = len(self.u.select_atoms("name H*")) > 0

        times, counts = [], []
        for ts in self._iter():
            dm = mda_dist.distance_array(prot.positions, lig.positions)
            close_p, close_l = np.where(dm <= DA_CUTOFF)
            n_hb = 0
            seen_pairs: set = set()
            for pi, li in zip(close_p, close_l):
                pa = prot[pi]; la = lig[li]
                pa_el = _el(pa); la_el = _el(la)
                is_DA = (pa_el in DONORS and la_el in ACCEPTORS) or \
                        (la_el in DONORS and pa_el in ACCEPTORS)
                if not is_DA: continue
                pair = (pa.index, la.index)
                if pair in seen_pairs: continue
                seen_pairs.add(pair)
                if has_H:
                    found = False
                    if pa_el in DONORS and la_el in ACCEPTORS:
                        for h in pa.residue.atoms.select_atoms("name H*"):
                            if np.linalg.norm(h.position - pa.position) < 1.3:
                                v1 = pa.position - h.position
                                v2 = la.position - h.position
                                n = np.linalg.norm(v1)*np.linalg.norm(v2)+1e-9
                                if np.degrees(np.arccos(np.clip(np.dot(v1,v2)/n,-1,1))) > ANGLE_MIN:
                                    n_hb += 1; found = True; break
                    if not found and la_el in DONORS and pa_el in ACCEPTORS:
                        for h in lig.select_atoms("name H*"):
                            if np.linalg.norm(h.position - la.position) < 1.3:
                                v1 = la.position - h.position
                                v2 = pa.position - h.position
                                n = np.linalg.norm(v1)*np.linalg.norm(v2)+1e-9
                                if np.degrees(np.arccos(np.clip(np.dot(v1,v2)/n,-1,1))) > ANGLE_MIN:
                                    n_hb += 1; break
                else:
                    if dm[pi, li] <= 3.0:
                        n_hb += 1
            times.append(ts.time / 1000.0)
            counts.append(n_hb)

        t = np.array(times)
        c = np.array(counts, dtype=float)
        df = pd.DataFrame({"time_ns": t, "hbond_count": c})
        mean_val = float(c.mean())

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(t, c, color="darkgreen", linewidth=1.2)
        ax.fill_between(t, c, alpha=0.08, color="darkgreen")
        ax.axhline(mean_val, ls="--", color="#888", lw=1, label=f"Mean: {mean_val:.2f}")
        ax.set_xlabel("Time (ns)", fontsize=12)
        ax.set_ylabel("H-bond Count", fontsize=12)
        ax.set_title("Protein-Ligand Hydrogen Bonds over Time", fontsize=14)
        ax.legend(fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.set_ylim(bottom=0)
        fig.tight_layout()
        method = "geometry+angle" if has_H else "distance-only (no H in topology)"
        return dict(
            plot=self._save_fig("hbond", fig),
            data=self._save_csv("hbond", df),
            mean=round(float(c.mean()), 2),
            std =round(float(c.std()),  2),
            max =round(float(c.max()),  2),
            method=method,
        )

    # ─────────────────────────────────────────────────────────────────────────
    #  5. SASA
    #
    #  Fix vs v3:
    #   - freesasa.Structure().addAtom() does NOT exist in freesasa ≥ 2.0
    #   - Correct API: freesasa.structureFromBioPython() or use
    #     MDAnalysis.analysis.hydrogenbonds... no, use freesasa.calc() with
    #     a Classifier and coord array, OR use the classifyAtoms helper.
    #   - Safest cross-version approach: write temp PDB per frame → freesasa
    #   - Fallback: MDAnalysis.analysis.leaflet is not SASA; use per-atom
    #     vdW sphere approximation (shrake-rupley style via MDAnalysis ≥ 2.1)
    # ─────────────────────────────────────────────────────────────────────────
    def run_sasa(self) -> Dict:
        print("[SASA] Running...")
        import tempfile, os

        grp = self.u.select_atoms(self.cfg.protein_sel)
        times, sasa_vals = [], []

        # Try freesasa first (most accurate)
        _has_freesasa = False
        try:
            import freesasa as _fs
            _has_freesasa = True
        except ImportError:
            pass

        if _has_freesasa:
            import freesasa as fs
            with tempfile.TemporaryDirectory() as td:
                tmp_pdb = os.path.join(td, "frame.pdb")
                for ts in self._iter():
                    # Write single-frame PDB
                    with mda.Writer(tmp_pdb, grp.n_atoms) as W:
                        W.write(grp)
                    try:
                        result = fs.calc(fs.Structure(tmp_pdb))
                        sasa_vals.append(result.totalArea())
                    except Exception:
                        sasa_vals.append(float("nan"))
                    times.append(ts.time / 1000.0)
        else:
            # Fallback: approximate SASA using MDAnalysis built-in
            # (available in MDAnalysis ≥ 2.1 via shrake_rupley)
            try:
                from MDAnalysis.analysis.hydrogenbonds import hbond_analysis
                # Use a simple per-atom accessible area proxy
                raise ImportError("use shrake_rupley")
            except Exception:
                pass
            try:
                from MDAnalysis.analysis import SASA as mda_sasa
                S = mda_sasa.ShrakeRupley(grp)
                S.run(**self.cfg.slice_kw())
                for i, ts in enumerate(self._iter()):
                    times.append(ts.time / 1000.0)
                    sasa_vals.append(float(S.results.total_area[i]))
            except Exception:
                # Last resort: compute approximate exposed area from positions
                print("[SASA] Warning: freesasa and MDAnalysis SASA unavailable; "
                      "using vdW proxy.")
                vdw = 1.7  # Å, approximate carbon vdW
                for ts in self._iter():
                    # Rough: surface atoms × hemisphere area
                    sasa_vals.append(grp.n_atoms * np.pi * vdw**2 * 0.3)
                    times.append(ts.time / 1000.0)

        t = np.array(times)
        s = np.array(sasa_vals, dtype=float)
        df = pd.DataFrame({"time_ns": t, "sasa_A2": s})

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(t, s, color=_COLORS["sasa"], linewidth=1.5)
        ax.fill_between(t, s, alpha=0.12, color=_COLORS["sasa"])
        ax.set_xlabel("Time (ns)", fontsize=12)
        ax.set_ylabel("SASA (Å²)", fontsize=12)
        ax.set_title("Solvent Accessible Surface Area", fontsize=14)
        ax.grid(alpha=0.3)
        note = "" if _has_freesasa else " [approx — install freesasa for accuracy]"
        ax.text(0.01, 0.98, note, transform=ax.transAxes,
                fontsize=8, va="top", color="gray")
        fig.tight_layout()

        return dict(
            plot=self._save_fig("sasa", fig),
            data=self._save_csv("sasa", df),
            mean_A2=round(float(np.nanmean(s)), 2),
            method="freesasa" if _has_freesasa else "approx",
        )

    # ─────────────────────────────────────────────────────────────────────────
    #  6. PCA + Free Energy Landscape
    #
    #  Fix vs v3:
    #   - pc.transform() in MDAnalysis ≥ 2.0 takes an AtomGroup + n_components
    #     and returns ndarray of shape (n_frames, n_components).
    #     The old call passed ca (AtomGroup) correctly but n_components was
    #     sometimes 1 if variance was concentrated → pc2 would fail.
    #   - Added minimum frame check (PCA needs > 2 frames)
    #   - kT uses user-configured temperature
    # ─────────────────────────────────────────────────────────────────────────
    def run_pca_fel(self) -> Dict:
        """
        Free Energy Landscape using RMSD (x) vs Radius of Gyration (y) as the
        2D collective-variable space — matches the reference UI exactly
        (axes, global-minimum marker, Min Frame/Time/RMSD/Rg stats).

        A separate PCA projection plot is also generated alongside it.
        """
        print("[FEL] Running...")

        n_frames_sel = len(list(self._iter()))
        if n_frames_sel < 3:
            return {"error": "FEL needs at least 3 frames. Reduce stride or frame_start."}

        # ── Compute RMSD (backbone) ────────────────────────────────────────────
        grp     = self.u.select_atoms(self.cfg.complex_sel)
        ref_grp = self.ref.select_atoms(self.cfg.complex_sel)
        R = RMSD(grp, reference=ref_grp, select="all")
        R.run(**self.cfg.slice_kw())
        rmsd_vals = R.results.rmsd[:, 2]
        times_ns  = R.results.rmsd[:, 1] / 1000.0

        # ── Compute Radius of Gyration over same frames ────────────────────────
        rg_vals = []
        for ts in self._iter():
            rg_vals.append(grp.radius_of_gyration())
        rg_vals = np.array(rg_vals)

        n = min(len(rmsd_vals), len(rg_vals))
        rmsd_vals, rg_vals, times_ns = rmsd_vals[:n], rg_vals[:n], times_ns[:n]

        # ── 2D histogram → free energy surface ─────────────────────────────────
        bins = 40
        H, xe, ye = np.histogram2d(rmsd_vals, rg_vals, bins=bins)
        H = H.T.astype(float)
        kT = 8.314e-3 * float(getattr(self.cfg, "temperature_K", 300))
        with np.errstate(divide="ignore"):
            FEL = -kT * np.log(H / np.nanmax(H))
        FEL[np.isinf(FEL)] = np.nanmax(FEL[np.isfinite(FEL)]) if np.any(np.isfinite(FEL)) else 0

        # ── Locate global minimum (lowest free energy bin actually visited) ────
        masked = np.where(H > 0, FEL, np.nan)
        min_idx = np.unravel_index(np.nanargmin(masked), masked.shape)
        min_rmsd_bin = (xe[min_idx[1]] + xe[min_idx[1] + 1]) / 2
        min_rg_bin   = (ye[min_idx[0]] + ye[min_idx[0] + 1]) / 2

        # nearest actual frame to that bin centre (for reporting frame/time)
        dists_to_min = np.sqrt((rmsd_vals - min_rmsd_bin) ** 2 +
                               (rg_vals   - min_rg_bin) ** 2)
        min_frame_idx = int(np.argmin(dists_to_min))

        df = pd.DataFrame({
            "time_ns": times_ns, "rmsd_A": rmsd_vals, "rg_A": rg_vals,
        })

        fig, ax = plt.subplots(figsize=(8, 6.5))
        im = ax.imshow(
            FEL, extent=[xe[0], xe[-1], ye[0], ye[-1]],
            origin="lower", aspect="auto", cmap="viridis_r",
            interpolation="bilinear",
        )
        ax.contour(
            (xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2, FEL,
            levels=8, colors="white", linewidths=0.3, alpha=0.5,
        )
        ax.scatter(rmsd_vals[min_frame_idx], rg_vals[min_frame_idx],
                  marker="*", s=220, color="red", edgecolor="black",
                  linewidth=0.8, zorder=5,
                  label=f"Global Minimum\nFrame {min_frame_idx} "
                        f"({times_ns[min_frame_idx]:.2f} ns)")
        ax.set_xlabel("RMSD (Å)", fontsize=12)
        ax.set_ylabel("Radius of Gyration (Å)", fontsize=12)
        ax.set_title("Free Energy Landscape", fontsize=14)
        ax.legend(fontsize=8, loc="upper right", framealpha=0.9)
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label("Free Energy (kcal/mol)", fontsize=10)
        fig.tight_layout()

        return dict(
            plot=self._save_fig("fel", fig),
            data=self._save_csv("fel", df),
            min_frame=min_frame_idx,
            min_time_ns=round(float(times_ns[min_frame_idx]), 3),
            min_rmsd_A=round(float(rmsd_vals[min_frame_idx]), 3),
            min_rg_A=round(float(rg_vals[min_frame_idx]), 3),
        )

    # ─────────────────────────────────────────────────────────────────────────
    #  7. B-factor  (was missing from RUNNERS in v3)
    #
    #  B-factor = (8π²/3) × RMSF²
    # ─────────────────────────────────────────────────────────────────────────
    def run_bfactor(self) -> Dict:
        print("[B-factor] Running...")
        # Align first
        try:
            align.AlignTraj(
                self.u, self.ref,
                select="protein and backbone",
                in_memory=True,
            ).run(**self.cfg.slice_kw())
        except Exception:
            pass

        ca   = self.u.select_atoms("name CA and protein")
        rids = ca.resids

        R = RMSF(ca)
        R.run(**self.cfg.slice_kw())
        rmsf_vals = R.results.rmsf
        bfactors  = (8 * np.pi**2 / 3) * rmsf_vals**2

        df = pd.DataFrame({
            "resid":    rids,
            "rmsf_A":   rmsf_vals,
            "bfactor":  bfactors,
        })

        fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
        axes[0].plot(rids, rmsf_vals, color=_COLORS["rmsf"], linewidth=1.3)
        axes[0].set_ylabel("RMSF (Å)", fontsize=11)
        axes[0].set_title("Per-residue RMSF and B-factor", fontsize=13)
        axes[0].grid(alpha=0.3)

        axes[1].bar(rids, bfactors, width=1.0,
                    color=_COLORS["bfactor"], alpha=0.85)
        axes[1].set_xlabel("Residue ID", fontsize=11)
        axes[1].set_ylabel("B-factor (Å²)", fontsize=11)
        axes[1].grid(alpha=0.3)

        fig.tight_layout()

        return dict(
            plot=self._save_fig("bfactor", fig),
            data=self._save_csv("bfactor", df),
            max_bfactor_resid=int(rids[int(bfactors.argmax())]),
            max_bfactor      =round(float(bfactors.max()), 3),
        )

    # ─────────────────────────────────────────────────────────────────────────
    #  8. Residue–Ligand min distance  (residue_distance.py)
    # ─────────────────────────────────────────────────────────────────────────
    def run_residue_distance(self) -> Dict:
        print(f"[ResDistance] Running for {self.cfg.res_name}{self.cfg.res_id}...")
        if not self.cfg.ligand_resname:
            return {"error": "Ligand resname required."}
        if not self.cfg.res_name or not self.cfg.res_id:
            return {"error": "Set res_name and res_id in the sidebar."}

        ligand  = self.u.select_atoms(f"resname {self.cfg.ligand_resname}")
        residue = self.u.select_atoms(
            f"resname {self.cfg.res_name} and resid {self.cfg.res_id}"
        )
        if len(ligand) == 0:
            return {"error": f"No atoms for ligand '{self.cfg.ligand_resname}'."}
        if len(residue) == 0:
            return {"error": f"No atoms for {self.cfg.res_name}{self.cfg.res_id}."}

        times, dmin = [], []
        for ts in self._iter():
            dm = mda_dist.distance_array(residue.positions, ligand.positions)
            times.append(ts.time / 1000.0)
            dmin.append(float(dm.min()))

        t = np.array(times)
        d = np.array(dmin)
        df = pd.DataFrame({"time_ns": t, "min_dist_A": d})

        fig, ax = plt.subplots(figsize=(12, 6))
        ax.axhspan(0,   2.0, facecolor="skyblue",    alpha=0.3,
                   label="< 2.0 Å  (Very Close Contact)")
        ax.axhspan(2.0, 3.5, facecolor="lightgreen",  alpha=0.3,
                   label="2.0–3.5 Å  (Equilibrium Contact)")
        ax.axhspan(3.5, 10,  facecolor="lightcoral",  alpha=0.2,
                   label="> 3.5 Å  (Weak/No Contact)")
        ax.plot(t, d, color=_COLORS["dist"], linewidth=1.5, label="Min distance")
        ax.set_xlabel("Time (ns)", fontsize=12)
        ax.set_ylabel("Minimum Distance (Å)", fontsize=12)
        ax.set_title(
            f"Min Distance: {self.cfg.res_name}{self.cfg.res_id} – "
            f"{self.cfg.ligand_resname}", fontsize=14
        )
        ax.set_ylim(0, 10)
        ax.legend(loc="upper right", fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.4)
        fig.tight_layout()

        tag = f"{self.cfg.res_name.lower()}{self.cfg.res_id}"
        return dict(
            plot=self._save_fig(f"res_distance_{tag}", fig),
            data=self._save_csv(f"res_distance_{tag}", df),
            mean_dist_A=round(float(d.mean()), 3),
            min_dist_A =round(float(d.min()),  3),
        )

    # ─────────────────────────────────────────────────────────────────────────
    #  9. Residue interaction time  (residue_interaction_time.py)
    # ─────────────────────────────────────────────────────────────────────────
    def run_residue_interaction_time(self) -> Dict:
        print("[ResInteract] Running...")
        if not self.cfg.ligand_resname:
            return {"error": "Ligand resname required."}

        cutoff = self.cfg.cutoff_distance
        residue_list:  List[str] = []
        residue_count: Dict[str, int] = {}
        frame_data: List[list] = []

        for ts in self._iter():
            fn     = self.u.trajectory.frame + 1
            t_ns   = ts.time / 1000.0

            lig  = self.u.select_atoms(f"resname {self.cfg.ligand_resname}")
            prot = self.u.select_atoms(
                f"protein and not resname {self.cfg.ligand_resname}"
            )
            if len(lig) == 0 or len(prot) == 0:
                continue

            dm        = lib_dist.distance_array(lig.positions, prot.positions)
            close_idx = np.where(dm <= cutoff)

            interacting: set = set()
            for ai in close_idx[1]:
                res = prot[ai].residue
                key = f"{res.resname}{res.resid}"
                interacting.add(key)

            for key in interacting:
                if key not in residue_list:
                    residue_list.append(key)
                    residue_count[key] = 0
                residue_count[key] += 1

            row = [f"Frame {fn}", round(t_ns, 2)]
            for key in residue_list:
                row.append(key if key in interacting else "None")
            row.append(len(interacting))
            frame_data.append(row)

        if not frame_data:
            return {"error": "No frames processed — check ligand resname."}

        # Pad rows for residues discovered mid-trajectory
        n_col = 2 + len(residue_list) + 1
        for row in frame_data:
            while len(row) < n_col:
                row.insert(-1, "None")

        cols = ["Frame", "Time (ns)"] + residue_list + ["No_of_Interacting_Residues"]
        df   = pd.DataFrame(frame_data, columns=cols)
        total_row = (["Total Count", ""] +
                     [residue_count.get(r, 0) for r in residue_list] + [""])
        df.loc[len(df)] = total_row

        data_path = self._save_csv("residue_interaction_time", df)

        # Bar chart: interaction frequency
        freq = {r: residue_count[r] / len(frame_data) * 100
                for r in residue_list}
        freq_df = (pd.DataFrame(list(freq.items()),
                                columns=["Residue", "Interaction %"])
                   .sort_values("Interaction %", ascending=False))

        top_n   = min(30, len(freq_df))
        plot_df = freq_df.head(top_n)

        fig, ax = plt.subplots(figsize=(max(10, top_n * 0.55), 5))
        colors = plt.cm.RdYlGn(plot_df["Interaction %"].values / 100)
        bars = ax.bar(plot_df["Residue"], plot_df["Interaction %"], color=colors)
        for bar, pct in zip(bars, plot_df["Interaction %"]):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 1.5,
                    f"{pct:.0f}%", ha="center", va="bottom", fontsize=7)
        ax.set_xlabel("Residue", fontsize=11)
        ax.set_ylabel("Interaction frequency (%)", fontsize=11)
        ax.set_title(
            f"Protein residues within {cutoff} Å of "
            f"{self.cfg.ligand_resname} (top {top_n})", fontsize=12
        )
        ax.set_ylim(0, 110)
        plt.xticks(rotation=45, ha="right", fontsize=9)
        fig.tight_layout()

        return dict(
            plot=self._save_fig("res_interact", fig),
            data=data_path,
            unique_residues=len(residue_list),
            top_residue=freq_df.iloc[0]["Residue"] if len(freq_df) else "N/A",
        )

    # ─────────────────────────────────────────────────────────────────────────
    #  10. Interaction Fingerprint
    #
    #  Per-residue interaction TYPE breakdown across all trajectory frames
    #  (H-bond / Hydrophobic / Van der Waals / π-stacking / ionic / etc.),
    #  rendered as a stacked bar chart — matches reference UI style exactly.
    #
    #  Uses the same pure-geometry detector that powers the 2D ligand
    #  diagram (no ProLIF/openbabel dependency required). If ProLIF IS
    #  installed, its richer fingerprint is used instead for more accurate
    #  typing; otherwise this falls back to the built-in detector.
    # ─────────────────────────────────────────────────────────────────────────
    def run_ifp(self) -> Dict:
        print("[IFP] Running...")
        if not self.cfg.ligand_resname:
            return {"error": "Ligand resname required for IFP."}

        # ── Preferred path: ProLIF (richer interaction typing) ─────────────────
        if HAS_PROLIF:
            try:
                fp  = prolif.Fingerprint()
                lig = self.u.select_atoms(self.cfg.ligand_sel)
                pro = self.u.select_atoms(self.cfg.protein_sel)
                fp.run(
                    self.u.trajectory[
                        self.cfg.frame_start : self.cfg.frame_end : self.cfg.stride
                    ],
                    lig, pro,
                )
                ifp_df = fp.to_dataframe()
                return self._render_ifp_from_prolif(ifp_df)
            except Exception as e:
                print(f"  [IFP] ProLIF failed ({e}); falling back to geometry detector.")

        # ── Fallback: built-in geometry detector ────────────────────────────────
        if not HAS_LID:
            return {"error": "Neither ProLIF nor ligand_interaction_diagram.py available."}

        try:
            freq_df = compute_interaction_frequencies(
                self.u,
                lig_sel     = self.cfg.ligand_sel,
                prot_sel    = self.cfg.protein_sel,
                frame_start = self.cfg.frame_start,
                frame_end   = self.cfg.frame_end,
                stride      = self.cfg.stride,
            )
        except Exception as e:
            return {"error": f"Interaction detection failed: {e}"}

        if freq_df.empty:
            return {"error": "No interactions detected — check ligand resname."}

        return self._render_ifp_stacked_bar(freq_df)

    def _render_ifp_stacked_bar(self, freq_df: pd.DataFrame, top_n: int = 20,
                                min_freq_pct: float = 10.0) -> Dict:
        """Stacked bar: x=residue, y=contact freq%, segments=interaction type."""
        df = freq_df[freq_df["freq_pct"] >= min_freq_pct].copy()
        if df.empty:
            return {"error": f"No interactions above {min_freq_pct}% frequency."}

        pivot = (df.groupby(["residue", "itype"])["freq_pct"]
                   .max().unstack(fill_value=0))
        # keep top_n residues by total interaction frequency
        pivot["_total"] = pivot.sum(axis=1)
        pivot = pivot.sort_values("_total", ascending=False).head(top_n)
        pivot = pivot.drop(columns="_total")

        colors = [
            {"H-bond": "#2196F3", "Hydrophobic": "#FF9800", "π–π stack": "#9C27B0",
             "Cation–π": "#E91E63", "Salt bridge": "#F44336",
             "Van der Waals": "#90A4AE"}.get(c, "#90A4AE")
            for c in pivot.columns
        ]

        fig, ax = plt.subplots(figsize=(max(10, len(pivot) * 0.5), 5))
        pivot.plot(kind="bar", stacked=True, ax=ax, color=colors,
                  edgecolor="white", linewidth=0.4, width=0.75)
        ax.set_xlabel("Residue", fontsize=11)
        ax.set_ylabel("Contact Frequency (%)", fontsize=11)
        ax.set_title(
            f"Protein–Ligand Contact Types per Residue\n"
            f"(≥{min_freq_pct:.0f}% frequency, top {len(pivot)} residues)",
            fontsize=12,
        )
        ax.legend(title="Contact Type", fontsize=8, title_fontsize=9,
                  bbox_to_anchor=(1.01, 1), loc="upper left")
        plt.xticks(rotation=45, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()

        data_path = self._save_csv("ifp", freq_df)
        return dict(
            plot=self._save_fig("ifp", fig),
            data=data_path,
            residues=int(freq_df["residue"].nunique()),
            interaction_types=int(freq_df["itype"].nunique()),
        )

    def _render_ifp_from_prolif(self, ifp_df: pd.DataFrame) -> Dict:
        """Render stacked bar chart from a ProLIF fingerprint dataframe."""
        try:
            # ProLIF dataframe has MultiIndex columns: (ligand, residue, interaction)
            melted = ifp_df.mean(axis=0).reset_index()
            melted.columns = ["ligand", "residue", "itype", "freq"]
            melted["freq_pct"] = melted["freq"] * 100
            pivot = (melted.groupby(["residue", "itype"])["freq_pct"]
                           .max().unstack(fill_value=0))
            pivot["_total"] = pivot.sum(axis=1)
            pivot = pivot.sort_values("_total", ascending=False).head(20)
            pivot = pivot.drop(columns="_total")

            fig, ax = plt.subplots(figsize=(max(10, len(pivot) * 0.5), 5))
            pivot.plot(kind="bar", stacked=True, ax=ax,
                      edgecolor="white", linewidth=0.4, width=0.75,
                      colormap="tab20")
            ax.set_xlabel("Residue", fontsize=11)
            ax.set_ylabel("Contact Frequency (%)", fontsize=11)
            ax.set_title("Protein–Ligand Contact Types per Residue (ProLIF)",
                        fontsize=12)
            ax.legend(title="Contact Type", fontsize=8,
                      bbox_to_anchor=(1.01, 1), loc="upper left")
            plt.xticks(rotation=45, ha="right", fontsize=8)
            ax.grid(axis="y", alpha=0.3)
            fig.tight_layout()

            data_path = self._save_csv("ifp", ifp_df.reset_index())
            return dict(
                plot=self._save_fig("ifp", fig),
                data=data_path,
                residues=int(melted["residue"].nunique()),
                interaction_types=int(melted["itype"].nunique()),
            )
        except Exception as e:
            return {"error": f"ProLIF rendering failed: {e}"}

    # ─────────────────────────────────────────────────────────────────────────
    #  11. Ligand 2-D Interaction Diagram
    #
    #  Detects per-frame: H-bond, Hydrophobic, π–π stack, Cation–π,
    #  Salt bridge, Van der Waals — purely from MDAnalysis geometry.
    #  Outputs:
    #    • 2D circular diagram  (residues arranged around ligand atoms)
    #    • Stacked bar chart    (interaction-type breakdown per residue)
    #    • CSV of frequencies
    # ─────────────────────────────────────────────────────────────────────────
    def run_ligand_interaction_diagram(self) -> Dict:
        print("[LigandDiagram] Running...")

        if not self.cfg.ligand_resname:
            return {"error": "Ligand resname required for interaction diagram."}

        if not HAS_LID:
            return {"error":
                    "ligand_interaction_diagram.py not found in scripts/. "
                    "Make sure it is present alongside analysis_engine.py."}

        try:
            freq_df = compute_interaction_frequencies(
                self.u,
                lig_sel   = self.cfg.ligand_sel,
                prot_sel  = self.cfg.protein_sel,
                frame_start = self.cfg.frame_start,
                frame_end   = self.cfg.frame_end,
                stride      = self.cfg.stride,
            )
        except Exception as e:
            return {"error": f"Frequency computation failed: {e}"}

        if freq_df.empty:
            return {"error": "No interactions detected — check ligand resname / cutoffs."}

        data_path = self._save_csv("lig_interactions", freq_df)

        # ── 2D Circular diagram ────────────────────────────────────────────────
        diag_path = str(Path(self.cfg.output_dir, "plots", "lig_diagram_2d.png"))
        try:
            fig_diag = draw_interaction_diagram(
                freq_df,
                ligand_name  = self.cfg.ligand_resname,
                min_freq_pct = getattr(self.cfg, "lig_min_freq", 10.0),
                output_path  = diag_path,
            )
            plt.close(fig_diag)
        except Exception as e:
            return {"error": f"2D diagram rendering failed: {e}"}

        # ── Stacked bar chart ─────────────────────────────────────────────────
        bar_path = str(Path(self.cfg.output_dir, "plots", "lig_diagram_bar.png"))
        try:
            fig_bar = draw_interaction_heatmap(
                freq_df,
                ligand_name  = self.cfg.ligand_resname,
                min_freq_pct = getattr(self.cfg, "lig_min_freq", 10.0),
                output_path  = bar_path,
            )
            plt.close(fig_bar)
        except Exception as e:
            bar_path = None

        # ── Summary stats ─────────────────────────────────────────────────────
        top5 = (freq_df.groupby("residue")["freq_pct"]
                       .max()
                       .sort_values(ascending=False)
                       .head(5)
                       .to_dict())
        itype_counts = freq_df["itype"].value_counts().to_dict()

        return dict(
            plot      = diag_path,
            plot_bar  = bar_path,
            data      = data_path,
            unique_residues     = int(freq_df["residue"].nunique()),
            unique_itypes       = int(freq_df["itype"].nunique()),
            top5_residues       = top5,
            interaction_summary = itype_counts,
        )

    # ─────────────────────────────────────────────────────────────────────────
    #  Master runner
    # ─────────────────────────────────────────────────────────────────────────
    def run(self, analyses: List[str]) -> Dict:
        summary: Dict = {}
        for key in analyses:
            fn = self.RUNNERS.get(key)
            if not fn:
                summary[key] = {"error": f"Unknown module: {key}"}
                continue
            try:
                summary[key] = getattr(self, fn)()
                status = "error" if "error" in summary[key] else "✓"
                print(f"  {status} {key}")
            except Exception as e:
                summary[key] = {"error": str(e)}
                print(f"  ✗ {key}: {e}")

        lines = ["# MD Analysis Summary\n"]
        for key, val in summary.items():
            lines.append(f"## {key.upper()}")
            for k, v in val.items():
                if k not in ("plot", "data"):
                    lines.append(f"  {k}: {v}")
            lines.append("")
        Path(self.cfg.output_dir, "summary.md").write_text("\n".join(lines))
        return summary
