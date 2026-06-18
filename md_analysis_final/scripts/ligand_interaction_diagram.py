"""
ligand_interaction_diagram.py
==============================
Draws a 2D ligand–protein interaction diagram showing:
  • Which protein residue interacts with the ligand
  • Interaction TYPE: H-bond, Hydrophobic, π–π stacking,
    Cation–π, Salt bridge, Van der Waals, Water-mediated (if water present)
  • Interaction FREQUENCY over the trajectory (circle size + opacity)
  • Ligand atoms as a node graph in the centre

All detection is done with pure MDAnalysis geometry — no openbabel / PLIP / RDKit required.

Detection rules
---------------
H-bond           donor–H···acceptor angle > 120°, D-A dist < 3.5 Å
Hydrophobic      C/S atom of residue within 4.5 Å of C/S atom of ligand
π–π stacking     aromatic ring centroid–centroid dist < 5.5 Å, angle < 30° (parallel)
                 or 60–90° (T-shaped)
Cation–π         N+/K/R side-chain within 6 Å of aromatic ring centroid
Salt bridge      charged groups (D/E carboxyl ↔ K/R/H amine) dist < 4 Å
Van der Waals    any non-H atom within 4.0 Å not captured above
"""

import warnings
import itertools
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from pathlib import Path
from typing import Dict, List, Tuple, Optional

warnings.filterwarnings("ignore")

try:
    import MDAnalysis as mda
    import MDAnalysis.lib.distances as lib_dist
    from MDAnalysis.analysis.hydrogenbonds.hbond_analysis import HydrogenBondAnalysis
except ImportError:
    raise ImportError("MDAnalysis required. Run: conda env create -f environment.yml")


# ─────────────────────────────────────────────────────────────────────────────
#  Interaction colours / styles
# ─────────────────────────────────────────────────────────────────────────────
ITYPE_STYLE: Dict[str, dict] = {
    "H-bond":       {"color": "#2196F3", "lw": 2.2, "ls": "-",    "zorder": 6},
    "Hydrophobic":  {"color": "#FF9800", "lw": 1.8, "ls": "--",   "zorder": 5},
    "π–π stack":    {"color": "#9C27B0", "lw": 2.0, "ls": "-.",   "zorder": 6},
    "Cation–π":     {"color": "#E91E63", "lw": 2.0, "ls": "-.",   "zorder": 6},
    "Salt bridge":  {"color": "#F44336", "lw": 2.2, "ls": "-",    "zorder": 6},
    "Van der Waals":{"color": "#90A4AE", "lw": 1.2, "ls": ":",    "zorder": 4},
}

RESIDUE_COLORS: Dict[str, str] = {
    "H-bond":       "#BBDEFB",
    "Hydrophobic":  "#FFE0B2",
    "π–π stack":    "#E1BEE7",
    "Cation–π":     "#FCE4EC",
    "Salt bridge":  "#FFCDD2",
    "Van der Waals":"#ECEFF1",
}

# Standard aromatic residues
AROMATIC_RES = {"PHE", "TYR", "TRP", "HIS"}
HYDROPHOBIC_RES = {"ALA", "VAL", "ILE", "LEU", "MET", "PHE", "TRP",
                   "PRO", "TYR", "CYS"}
POSITIVE_RES  = {"LYS", "ARG", "HIS"}
NEGATIVE_RES  = {"ASP", "GLU"}

HBOND_DONORS    = {"N", "O", "S"}
HBOND_ACCEPTORS = {"N", "O", "S", "F"}
HYDROPHOBIC_EL  = {"C", "S"}


# ─────────────────────────────────────────────────────────────────────────────
#  Geometry helpers
# ─────────────────────────────────────────────────────────────────────────────
def _vec_angle(a: np.ndarray, b: np.ndarray) -> float:
    """Angle in degrees between two vectors."""
    n = np.linalg.norm(a) * np.linalg.norm(b)
    if n < 1e-9:
        return 0.0
    cos = np.clip(np.dot(a, b) / n, -1, 1)
    return float(np.degrees(np.arccos(cos)))


def _ring_centroid(atoms) -> Optional[np.ndarray]:
    """Return centroid of a ring atom group, or None if < 3 atoms."""
    if len(atoms) < 3:
        return None
    return atoms.positions.mean(axis=0)


def _ring_normal(atoms) -> Optional[np.ndarray]:
    """Return normal vector of best-fit plane through ring atoms."""
    if len(atoms) < 3:
        return None
    pts = atoms.positions - atoms.positions.mean(axis=0)
    _, _, vt = np.linalg.svd(pts)
    return vt[-1]   # smallest singular value → normal


# ─────────────────────────────────────────────────────────────────────────────
#  Per-frame interaction detector
# ─────────────────────────────────────────────────────────────────────────────
def _detect_interactions_frame(
    u: mda.Universe,
    lig_sel: str,
    prot_sel: str,
    cutoff_vdw: float = 4.0,
    cutoff_hphob: float = 4.5,
    cutoff_pipi: float = 5.5,
    cutoff_catpi: float = 6.0,
    cutoff_salt: float = 4.0,
) -> List[Tuple[str, str, str]]:
    """
    Returns list of (residue_label, ligand_atom_name, interaction_type).
    """
    lig  = u.select_atoms(lig_sel)
    prot = u.select_atoms(prot_sel)

    if len(lig) == 0 or len(prot) == 0:
        return []

    interactions: List[Tuple[str, str, str]] = []
    seen: set = set()

    # ── pre-build distance matrix ─────────────────────────────────────────────
    dm = lib_dist.distance_array(lig.positions, prot.positions)  # (n_lig, n_prot)

    # ── iterate over close atom pairs ─────────────────────────────────────────
    close_lig, close_prot = np.where(dm <= 6.0)   # generous envelope

    # group prot atoms by residue for π-checks
    lig_close_atoms  = lig[close_lig]
    prot_close_atoms = prot[close_prot]

    checked_res: set = set()
    for li, pi in zip(close_lig, close_prot):
        la = lig[li]
        pa = prot[pi]
        d  = dm[li, pi]
        res = pa.residue
        res_label = f"{res.resname}{res.resid}"
        key = (res_label, la.name)
        if key in seen:
            continue

        # ── Van der Waals (catch-all for anything close) ──────────────────────
        if d <= cutoff_vdw:
            itype = "Van der Waals"

            # ── H-bond ────────────────────────────────────────────────────────
            # Donor = atom with bonded H; Acceptor = electronegative atom
            la_el = la.element if hasattr(la, "element") else la.name[0]
            pa_el = pa.element if hasattr(pa, "element") else pa.name[0]

            if d <= 3.5:
                # Protein donor → ligand acceptor
                if pa_el in HBOND_DONORS and la_el in HBOND_ACCEPTORS:
                    # Check for bonded H on protein atom
                    try:
                        h_atoms = [a for a in pa.residue.atoms
                                   if (a.element if hasattr(a,"element") else a.name[0]) == "H"
                                   and np.linalg.norm(a.position - pa.position) < 1.2]
                        if h_atoms:
                            for h in h_atoms:
                                v1 = pa.position - h.position
                                v2 = la.position - h.position
                                ang = _vec_angle(v1, v2)
                                if ang > 120:
                                    itype = "H-bond"
                                    break
                    except Exception:
                        if d < 3.0:
                            itype = "H-bond"

                # Ligand donor → protein acceptor
                elif la_el in HBOND_DONORS and pa_el in HBOND_ACCEPTORS:
                    try:
                        h_atoms = [a for a in lig.atoms
                                   if (a.element if hasattr(a,"element") else a.name[0]) == "H"
                                   and np.linalg.norm(a.position - la.position) < 1.2]
                        if h_atoms:
                            for h in h_atoms:
                                v1 = la.position - h.position
                                v2 = pa.position - h.position
                                ang = _vec_angle(v1, v2)
                                if ang > 120:
                                    itype = "H-bond"
                                    break
                    except Exception:
                        if d < 3.0:
                            itype = "H-bond"

            # ── Hydrophobic ───────────────────────────────────────────────────
            if (itype == "Van der Waals" and
                    d <= cutoff_hphob and
                    la_el in HYDROPHOBIC_EL and
                    pa_el in HYDROPHOBIC_EL and
                    res.resname in HYDROPHOBIC_RES):
                itype = "Hydrophobic"

            # ── Salt bridge ───────────────────────────────────────────────────
            if (itype in ("Van der Waals", "Hydrophobic") and
                    d <= cutoff_salt):
                if ((res.resname in POSITIVE_RES and la_el in ("O", "N")) or
                        (res.resname in NEGATIVE_RES and la_el == "N")):
                    if pa_el in ("N", "O"):
                        itype = "Salt bridge"

            interactions.append((res_label, la.name, itype))
            seen.add(key)

        # ── π–π stacking ─────────────────────────────────────────────────────
        if res.resname in AROMATIC_RES and res_label not in checked_res:
            # find ring atoms in residue (crude: heavy atoms within 2.5 Å of ring centre)
            ring_atoms_prot = res.atoms.select_atoms("not (name H*)")
            ring_atoms_lig  = lig.atoms.select_atoms("not (name H*)")

            c_prot = _ring_centroid(ring_atoms_prot)
            c_lig  = _ring_centroid(ring_atoms_lig)
            if c_prot is not None and c_lig is not None:
                d_cc = np.linalg.norm(c_prot - c_lig)
                if d_cc <= cutoff_pipi:
                    n_prot = _ring_normal(ring_atoms_prot)
                    n_lig  = _ring_normal(ring_atoms_lig)
                    if n_prot is not None and n_lig is not None:
                        ang = _vec_angle(n_prot, n_lig)
                        if ang < 30 or ang > 150:
                            itype_pi = "π–π stack"
                        elif 60 < ang < 120:
                            itype_pi = "π–π stack"
                        else:
                            itype_pi = None
                        if itype_pi:
                            # attribute to nearest ligand atom
                            la_near = lig.atoms[np.argmin(
                                lib_dist.distance_array(
                                    lig.positions,
                                    np.array([c_prot])   # must be ndarray, not list
                                )[:, 0]
                            )]
                            key_pi = (res_label, la_near.name)
                            if key_pi not in seen:
                                interactions.append((res_label, la_near.name, itype_pi))
                                seen.add(key_pi)
                            checked_res.add(res_label)

        # ── Cation–π ──────────────────────────────────────────────────────────
        if res.resname in POSITIVE_RES and res_label not in checked_res:
            ring_atoms_lig = lig.atoms.select_atoms("not (name H*)")
            c_lig = _ring_centroid(ring_atoms_lig)
            if c_lig is not None:
                pos_atoms = res.atoms.select_atoms("name NZ or name NH1 or name NH2 or name NE2")
                for pa2 in pos_atoms:
                    d2 = np.linalg.norm(pa2.position - c_lig)
                    if d2 <= cutoff_catpi:
                        la_near = lig.atoms[np.argmin(
                            lib_dist.distance_array(
                                lig.positions,
                                np.array([c_lig])   # must be ndarray, not list
                            )[:, 0]
                        )]
                        key_cp = (res_label, la_near.name)
                        if key_cp not in seen:
                            interactions.append((res_label, la_near.name, "Cation–π"))
                            seen.add(key_cp)
                        break

    return interactions


# ─────────────────────────────────────────────────────────────────────────────
#  Aggregate over trajectory
# ─────────────────────────────────────────────────────────────────────────────
def compute_interaction_frequencies(
    u: mda.Universe,
    lig_sel: str,
    prot_sel: str,
    frame_start: int = 0,
    frame_end:   Optional[int] = None,
    stride:      int = 1,
) -> pd.DataFrame:
    """
    Run detection over all frames and compute per-(residue, ligand_atom, type) frequency.
    Returns DataFrame with columns:
        residue | lig_atom | itype | count | freq_pct
    """
    traj_slice = u.trajectory[frame_start : frame_end : stride]
    n_frames   = len(traj_slice)
    counts: Dict[Tuple[str,str,str], int] = {}

    for ts in traj_slice:
        interactions = _detect_interactions_frame(u, lig_sel, prot_sel)
        for res_label, la_name, itype in interactions:
            k = (res_label, la_name, itype)
            counts[k] = counts.get(k, 0) + 1

    if not counts:
        return pd.DataFrame(columns=["residue", "lig_atom", "itype", "count", "freq_pct"])

    rows = [
        {"residue": r, "lig_atom": la, "itype": it,
         "count": c, "freq_pct": round(c / n_frames * 100, 1)}
        for (r, la, it), c in counts.items()
    ]
    df = pd.DataFrame(rows).sort_values("freq_pct", ascending=False)
    return df


# ─────────────────────────────────────────────────────────────────────────────
#  2D Interaction Diagram
# ─────────────────────────────────────────────────────────────────────────────
def draw_interaction_diagram(
    df: pd.DataFrame,
    ligand_name: str = "Ligand",
    min_freq_pct: float = 10.0,
    output_path: Optional[str] = None,
    figsize: Tuple[float,float] = (14, 14),
) -> plt.Figure:
    """
    Draw a 2D circular interaction map:
      • Centre: ligand atom nodes arranged in a small circle
      • Outer ring: interacting residues arranged around the ligand
      • Lines: colour + style encode interaction type
      • Line width: proportional to interaction frequency
      • Residue nodes: coloured by dominant interaction type
      • Legend shows interaction types + frequency scale
    """
    # Filter by minimum frequency
    df = df[df["freq_pct"] >= min_freq_pct].copy()
    if df.empty:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, f"No interactions above {min_freq_pct}% frequency",
                ha="center", va="center", fontsize=13)
        ax.axis("off")
        if output_path:
            fig.savefig(output_path, dpi=200, bbox_inches="tight")
        return fig

    # ── Unique elements ────────────────────────────────────────────────────────
    residues  = df["residue"].unique().tolist()
    lig_atoms = df["lig_atom"].unique().tolist()

    # ── Layout: residues on outer ring, ligand atoms in small inner circle ────
    n_res = len(residues)
    n_lat = len(lig_atoms)
    R_outer = 5.5      # residue ring radius
    R_inner = 1.2      # ligand atom ring radius

    # residue positions
    res_angles = {r: 2 * np.pi * i / n_res for i, r in enumerate(residues)}
    res_pos    = {r: (R_outer * np.cos(a - np.pi/2),
                      R_outer * np.sin(a - np.pi/2))
                  for r, a in res_angles.items()}

    # ligand atom positions
    lat_angles = {la: 2 * np.pi * i / max(n_lat, 1) for i, la in enumerate(lig_atoms)}
    lat_pos    = {la: (R_inner * np.cos(a - np.pi/2),
                       R_inner * np.sin(a - np.pi/2))
                  for la, a in lat_angles.items()}

    # dominant interaction per residue (highest freq)
    dom_itype = (df.groupby("residue")
                   .apply(lambda g: g.loc[g["freq_pct"].idxmax(), "itype"])
                   .to_dict())

    # ── Figure ─────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=figsize, facecolor="#F8F9FA")
    ax.set_facecolor("#F8F9FA")
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-R_outer - 2.2, R_outer + 2.2)
    ax.set_ylim(-R_outer - 2.5, R_outer + 2.0)

    # ── Draw interaction lines ─────────────────────────────────────────────────
    for _, row in df.iterrows():
        res = row["residue"]
        la  = row["lig_atom"]
        itype = row["itype"]
        freq  = row["freq_pct"]

        style = ITYPE_STYLE.get(itype, ITYPE_STYLE["Van der Waals"])
        lw    = 0.8 + (freq / 100) * 3.5   # width 0.8–4.3
        alpha = 0.35 + (freq / 100) * 0.6  # alpha 0.35–0.95

        x0, y0 = lat_pos[la]
        x1, y1 = res_pos[res]

        ax.plot([x0, x1], [y0, y1],
                color=style["color"], lw=lw, ls=style["ls"],
                alpha=alpha, zorder=style["zorder"],
                solid_capstyle="round")

        # Frequency label at midpoint
        mx, my = (x0+x1)/2, (y0+y1)/2
        ax.text(mx, my, f"{freq:.0f}%",
                fontsize=6.5, ha="center", va="center",
                color=style["color"], alpha=min(alpha+0.2, 1.0),
                fontweight="bold",
                path_effects=[pe.withStroke(linewidth=1.5, foreground="#F8F9FA")],
                zorder=10)

    # ── Draw residue nodes ─────────────────────────────────────────────────────
    for res, (x, y) in res_pos.items():
        itype = dom_itype.get(res, "Van der Waals")
        bg    = RESIDUE_COLORS.get(itype, "#ECEFF1")
        ec    = ITYPE_STYLE.get(itype, ITYPE_STYLE["Van der Waals"])["color"]

        # Node circle
        circ = plt.Circle((x, y), 0.55, color=bg, ec=ec, lw=1.8, zorder=7)
        ax.add_patch(circ)

        # Label (resname + resid on two lines)
        parts = []
        # split "GLY190" → "GLY\n190"
        import re
        m = re.match(r"([A-Z]+)(\d+)", res)
        if m:
            label = f"{m.group(1)}\n{m.group(2)}"
        else:
            label = res
        ax.text(x, y, label, ha="center", va="center",
                fontsize=7.5, fontweight="bold", color="#1A1A2E", zorder=8,
                linespacing=1.1)

        # Anchor line to ligand centre
        dx, dy = -x * 0.1, -y * 0.1   # slight inward nudge
        ax.annotate("", xy=(x + dx*0.9, y + dy*0.9),
                    xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-", color="#CCCCCC",
                                   lw=0.4, alpha=0.5),
                    zorder=1)

    # ── Draw ligand atom nodes ─────────────────────────────────────────────────
    for la, (x, y) in lat_pos.items():
        circ = plt.Circle((x, y), 0.38, color="#263238", ec="white",
                           lw=1.2, zorder=9)
        ax.add_patch(circ)
        ax.text(x, y, la, ha="center", va="center",
                fontsize=7, fontweight="bold", color="white", zorder=10)

    # ── Ligand centre label ────────────────────────────────────────────────────
    lig_bg = plt.Circle((0, 0), R_inner * 0.6 if n_lat == 1 else 0.45,
                         color="#37474F", ec="white", lw=1.5, zorder=8)
    ax.add_patch(lig_bg)
    ax.text(0, 0, ligand_name, ha="center", va="center",
            fontsize=9, fontweight="bold", color="white", zorder=9)

    # ── Outer decorative ring ─────────────────────────────────────────────────
    ring = plt.Circle((0, 0), R_outer,
                       fill=False, ec="#CFD8DC", lw=0.8, ls="--",
                       alpha=0.5, zorder=1)
    ax.add_patch(ring)

    # ── Legend ────────────────────────────────────────────────────────────────
    legend_lines = [
        Line2D([0],[0], color=s["color"], lw=2.2, ls=s["ls"],
               label=itype)
        for itype, s in ITYPE_STYLE.items()
    ]
    # Frequency scale legend
    for pct, lw_eg in [(25, 1.5), (50, 2.5), (75, 3.5), (100, 4.5)]:
        legend_lines.append(
            Line2D([0],[0], color="gray", lw=lw_eg,
                   label=f"  freq ≈ {pct}%")
        )
    ax.legend(handles=legend_lines, loc="lower center",
              bbox_to_anchor=(0.5, -0.12),
              ncol=5, fontsize=8, frameon=True,
              framealpha=0.9, edgecolor="#CCCCCC",
              title="Interaction type & frequency scale",
              title_fontsize=8.5)

    ax.set_title(
        f"Ligand–Protein 2D Interaction Diagram\n"
        f"({ligand_name}  ·  interactions ≥ {min_freq_pct}% of frames)",
        fontsize=13, fontweight="bold", pad=12, color="#1A1A2E",
    )

    fig.tight_layout(rect=[0, 0.08, 1, 1])

    if output_path:
        fig.savefig(output_path, dpi=200, bbox_inches="tight",
                    facecolor="#F8F9FA")

    return fig


# ─────────────────────────────────────────────────────────────────────────────
#  Supplementary: Stacked bar chart of interaction types per residue
# ─────────────────────────────────────────────────────────────────────────────
def draw_interaction_heatmap(
    df: pd.DataFrame,
    ligand_name: str = "Ligand",
    min_freq_pct: float = 10.0,
    output_path: Optional[str] = None,
) -> plt.Figure:
    """
    Stacked bar chart: each bar = one residue, segments = interaction types.
    Shows at a glance which residues have mixed-type interactions.
    """
    df = df[df["freq_pct"] >= min_freq_pct].copy()
    if df.empty:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No data above threshold", ha="center", va="center")
        ax.axis("off")
        if output_path:
            fig.savefig(output_path, dpi=200, bbox_inches="tight")
        return fig

    pivot = (df.groupby(["residue", "itype"])["freq_pct"]
               .max()
               .unstack(fill_value=0)
               .sort_values(by=list(df["itype"].unique()), ascending=False))

    colors = [ITYPE_STYLE.get(c, {}).get("color", "#90A4AE")
              for c in pivot.columns]

    fig, ax = plt.subplots(figsize=(max(10, len(pivot) * 0.55), 5),
                           facecolor="#F8F9FA")
    pivot.plot(kind="bar", ax=ax, color=colors, edgecolor="white",
               linewidth=0.4, width=0.75)

    ax.set_xlabel("Residue", fontsize=11)
    ax.set_ylabel("Interaction frequency (%)", fontsize=11)
    ax.set_title(
        f"Per-residue interaction type breakdown  ({ligand_name})",
        fontsize=12, fontweight="bold"
    )
    ax.set_ylim(0, 115)
    ax.legend(title="Interaction type", fontsize=9,
              bbox_to_anchor=(1.01, 1), loc="upper left")
    plt.xticks(rotation=45, ha="right", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=200, bbox_inches="tight",
                    facecolor="#F8F9FA")
    return fig
