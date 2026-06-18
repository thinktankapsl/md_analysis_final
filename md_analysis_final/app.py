"""
MD Analysis Pipeline v5 — Streamlit UI
Run: streamlit run app.py
"""

import streamlit as st
import sys, tempfile
import pandas as pd
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "scripts"))

st.set_page_config(
    page_title="MD Analysis Pipeline",
    page_icon="⚛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
[data-testid="stSidebar"] { background:#f5f7fa; }
.sec { font-size:0.72rem; font-weight:700; letter-spacing:0.07em;
       text-transform:uppercase; color:#888; margin:0.9rem 0 0.25rem; }
.badge { display:inline-block; padding:2px 8px; border-radius:20px;
         font-size:0.68rem; font-weight:600; }
.badge-opt { background:#e8f0fe; color:#1a73e8; }
.badge-lig { background:#fef3e2; color:#c07000; }
.badge-new { background:#e6f4ea; color:#1a7f3c; }
.info  { background:#eef7ff; border-left:3px solid #378ADD;
         border-radius:6px; padding:8px 12px; font-size:0.82rem;
         margin-bottom:.6rem; color:#1a4a7a; }
.warn  { background:#fff8e1; border-left:3px solid #f0a500;
         border-radius:6px; padding:8px 12px; font-size:0.82rem;
         margin-bottom:.6rem; color:#7a4a00; }
</style>
""", unsafe_allow_html=True)

# ── Header ─────────────────────────────────────────────────────────────────────
c1, c2 = st.columns([0.05, 0.95])
with c1: st.markdown("## ⚛️")
with c2:
    st.markdown("## MD Analysis Pipeline")
    st.caption(
        "rmsd · rmsf · rg · hbond · sasa · pca · bfactor · "
        "residue-distance · interaction-time · IFP · **2D ligand diagram**"
    )
st.divider()

# ═══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:

    # ① Files
    st.markdown('<div class="sec">① Files</div>', unsafe_allow_html=True)
    topo_file = st.file_uploader("Topology (.pdb / .gro / .tpr)",
                                  type=["pdb", "gro", "tpr"])
    traj_file = st.file_uploader("Trajectory (.xtc / .trr / .dcd)",
                                  type=["xtc", "trr", "dcd"])

    st.divider()

    # ② System parameters
    st.markdown(
        '<div class="sec">② System parameters '
        '<span class="badge badge-opt">optional</span></div>',
        unsafe_allow_html=True,
    )
    protein_sel    = st.text_input("Protein selection", value="protein",
                                    help="MDAnalysis atom selection string")
    ligand_resname = st.text_input("Ligand residue name", value="",
                                    placeholder="e.g. EFZ  LIG  UNL",
                                    help="Used by hbond, diagram, interaction-time, "
                                         "residue-distance, IFP modules")
    if ligand_resname:
        st.markdown(
            f'<div class="info">Ligand <b>{ligand_resname}</b> active for '
            "hbond, 2D diagram, interaction-time, residue-distance, IFP.</div>",
            unsafe_allow_html=True,
        )

    col1, col2 = st.columns(2)
    with col1:
        timestep    = st.number_input("Timestep (ps)", value=0.0,
                                       min_value=0.0, step=0.5,
                                       help="0 = auto from trajectory")
        temperature = st.number_input("Temperature (K)", value=300,
                                       min_value=1, step=10)
    with col2:
        frame_start   = st.number_input("Frame start", value=0, min_value=0)
        frame_end_raw = st.number_input("Frame end (0=last)", value=0, min_value=0)
    frame_end = int(frame_end_raw) if frame_end_raw > 0 else None
    stride     = st.slider("Stride (every N frames)", 1, 50, 1)
    output_dir = st.text_input("Output directory", value="output")

    st.divider()

    # ③ Residue–Ligand distance
    st.markdown(
        '<div class="sec">③ Residue–Ligand distance '
        '<span class="badge badge-lig">needs ligand</span></div>',
        unsafe_allow_html=True,
    )
    col5, col6 = st.columns(2)
    with col5: res_name = st.text_input("Residue name", value="", placeholder="GLY")
    with col6: res_id   = st.number_input("Residue ID", value=0, min_value=0, step=1)

    st.divider()

    # ④ Interaction cutoff (res_interact)
    st.markdown(
        '<div class="sec">④ Contact cutoff '
        '<span class="badge badge-lig">needs ligand</span></div>',
        unsafe_allow_html=True,
    )
    cutoff = st.slider("Distance cutoff (Å)", 2.0, 8.0, 3.5, 0.5,
                        help="Used by residue-interaction-time module")

    st.divider()

    # ⑤ 2D Ligand interaction diagram settings
    st.markdown(
        '<div class="sec">⑤ 2D interaction diagram '
        '<span class="badge badge-new">new</span> '
        '<span class="badge badge-lig">needs ligand</span></div>',
        unsafe_allow_html=True,
    )
    lig_min_freq = st.slider(
        "Min interaction frequency (%)", 5, 80, 10, 5,
        help="Only show residues interacting in at least this % of frames"
    )
    st.caption(
        "Detects: H-bond · Hydrophobic · π–π stacking · "
        "Cation–π · Salt bridge · Van der Waals"
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  ANALYSIS SELECTION
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("### Select analyses")

col_a, col_b, col_c = st.columns(3)

with col_a:
    st.markdown('<div class="sec">Protein</div>', unsafe_allow_html=True)
    do_rmsd    = st.checkbox("RMSD", value=True,
                              help="rmsd.py — protein (+ ligand) vs reference")
    do_rmsf    = st.checkbox("RMSF", value=True,
                              help="rmsf.py — per-residue Cα fluctuation")
    do_rg      = st.checkbox("Radius of gyration", value=True,
                              help="Rg.py — compactness over time")
    do_sasa    = st.checkbox("SASA", value=False,
                              help="Solvent-accessible surface area")
    do_fel     = st.checkbox("Free energy landscape", value=False,
                              help="RMSD vs Rg axes, global minimum marked")
    do_bfactor = st.checkbox("B-factor", value=False,
                              help="Per-residue B-factor from RMSF")

with col_b:
    st.markdown(
        '<div class="sec">Protein–Ligand '
        '<span class="badge badge-lig">needs ligand</span></div>',
        unsafe_allow_html=True,
    )
    do_hbond    = st.checkbox("H-bond count", value=bool(ligand_resname),
                               help="combined_hbond_plot.py style — TPR/XTC, smoothed")
    do_pldist   = st.checkbox("P-L distance", value=False,
                               help="Centre-of-mass distance + contact %")
    do_lig_rmsd = st.checkbox("Ligand RMSD", value=False,
                               help="Pose stability, pocket-drift isolated")
    do_binding  = st.checkbox("Binding energy", value=False,
                               help="LJ+Coulomb geometric proxy (not true MM-PBSA)")
    do_res_d    = st.checkbox("Residue–Ligand min distance", value=False,
                               help="residue_distance.py — set residue name+ID in sidebar ③")
    do_rit      = st.checkbox("Residue interaction time", value=bool(ligand_resname),
                               help="residue_interaction_time.py — per-frame contacts")
    do_ifp      = st.checkbox("Interaction fingerprint (ProLIF)", value=False,
                               help="Requires prolif")
    do_lig_diag = st.checkbox(
        "2D Ligand interaction diagram",
        value=bool(ligand_resname),
        help=(
            "Circular diagram: which ligand atom interacts with which residue "
            "and what type of interaction — H-bond, Hydrophobic, π–π, Cation–π, "
            "Salt bridge, VdW. Line width ∝ frequency."
        ),
    )

with col_c:
    st.markdown('<div class="sec">Interaction types detected</div>', unsafe_allow_html=True)
    st.markdown("""
<div style="font-size:0.82rem;line-height:1.8;color:#333;
            background:#fff;border-radius:8px;padding:10px 12px;
            border:1px solid #e0e0e0;">
<span style="color:#2196F3;font-weight:700;">━━</span> H-bond<br>
<span style="color:#FF9800;font-weight:700;">╌╌</span> Hydrophobic<br>
<span style="color:#9C27B0;font-weight:700;">─·─</span> π–π stacking<br>
<span style="color:#E91E63;font-weight:700;">─·─</span> Cation–π<br>
<span style="color:#F44336;font-weight:700;">━━</span> Salt bridge<br>
<span style="color:#90A4AE;font-weight:700;">···</span> Van der Waals<br>
<br>
<b>Line width</b> ∝ interaction frequency<br>
<b>Node colour</b> = dominant interaction type<br>
<b>Label</b> shows freq % at midpoint
</div>
""", unsafe_allow_html=True)

# Warn if ligand modules active without ligand resname
lig_modules = {
    "hbond": do_hbond, "res_distance": do_res_d,
    "res_interact": do_rit, "ifp": do_ifp,
    "lig_diagram": do_lig_diag, "pldist": do_pldist,
    "ligand_rmsd": do_lig_rmsd, "binding_energy": do_binding,
}
if not ligand_resname and any(lig_modules.values()):
    active = [k for k, v in lig_modules.items() if v]
    st.markdown(
        f'<div class="warn">⚠ <b>{", ".join(active)}</b> require a ligand '
        "residue name — add it in sidebar ②.</div>",
        unsafe_allow_html=True,
    )

# ── Build selected module list ─────────────────────────────────────────────────
analysis_map = {
    "rmsd":           do_rmsd,
    "rmsf":           do_rmsf,
    "rg":             do_rg,
    "sasa":           do_sasa,
    "fel":            do_fel,
    "bfactor":        do_bfactor,
    "hbond":          do_hbond,
    "pldist":         do_pldist,
    "ligand_rmsd":    do_lig_rmsd,
    "binding_energy": do_binding,
    "res_distance":   do_res_d,
    "res_interact":   do_rit,
    "ifp":            do_ifp,
    "lig_diagram":    do_lig_diag,
}
selected = [k for k, v in analysis_map.items() if v]

st.divider()

# ── Readiness checks ───────────────────────────────────────────────────────────
if not topo_file:
    st.info("Upload a topology file (.pdb / .gro / .tpr) to begin.")
elif not traj_file:
    st.info("Upload a trajectory file (.xtc / .trr / .dcd) to continue.")
elif not selected:
    st.warning("Select at least one analysis module above.")

ready   = bool(topo_file and traj_file and selected)
run_btn = st.button("▶  Run pipeline", disabled=not ready,
                    type="primary", use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
#  RUN
# ═══════════════════════════════════════════════════════════════════════════════
if run_btn and ready:
    from analysis_engine import MDAnalysisPipeline, MDConfig

    with tempfile.TemporaryDirectory() as tmpdir:
        tp = Path(tmpdir) / topo_file.name
        xp = Path(tmpdir) / traj_file.name
        tp.write_bytes(topo_file.read())
        xp.write_bytes(traj_file.read())

        cfg = MDConfig(
            topology        = str(tp),
            trajectory      = str(xp),
            protein_sel     = protein_sel,
            ligand_resname  = ligand_resname.strip(),
            timestep_ps     = float(timestep) if timestep > 0 else None,
            frame_start     = int(frame_start),
            frame_end       = frame_end,
            stride          = int(stride),
            output_dir      = output_dir,
            res_name        = res_name.strip().upper(),
            res_id          = int(res_id),
            cutoff_distance = float(cutoff),
        )
        cfg.temperature_K = float(temperature)
        cfg.lig_min_freq  = float(lig_min_freq)

        try:
            pipeline = MDAnalysisPipeline(cfg)
        except Exception as e:
            st.error(f"Failed to load trajectory: {e}")
            st.stop()

        prog   = st.progress(0, text="Initialising pipeline...")
        res_ct = st.container()

        summary = {}
        for i, key in enumerate(selected):
            prog.progress(
                int(i / len(selected) * 100),
                text=f"[{i+1}/{len(selected)}] Running {key.upper()}...",
            )
            fn = pipeline.RUNNERS.get(key)
            if fn:
                try:
                    summary[key] = getattr(pipeline, fn)()
                except Exception as e:
                    summary[key] = {"error": str(e)}
            else:
                summary[key] = {"error": "Module not registered in RUNNERS."}

        prog.progress(100, text="✅ Analysis complete!")

        # ── Results ────────────────────────────────────────────────────────────
        with res_ct:
            st.markdown("### Results")

            tab_labels = [k.upper().replace("_", " ") for k in summary]
            tabs = st.tabs(tab_labels)

            for tab, (key, res) in zip(tabs, summary.items()):
                with tab:
                    if "error" in res:
                        st.error(f"{res['error']}")
                        continue

                    # ── Scalar metrics ─────────────────────────────────────────
                    metrics = {
                        k: v for k, v in res.items()
                        if k not in ("plot", "plot_bar", "data")
                        and not isinstance(v, (dict, list))
                    }
                    if metrics:
                        mcols = st.columns(min(len(metrics), 4))
                        for mc, (mk, mv) in zip(mcols, metrics.items()):
                            mc.metric(mk.replace("_", " ").title(), mv)

                    # ── Special rendering: lig_diagram has two plots ───────────
                    if key == "lig_diagram":
                        # 2D circular diagram
                        pp = res.get("plot")
                        if pp and Path(pp).exists():
                            st.markdown("#### 2D Interaction Map")
                            st.image(pp, use_container_width=True)

                        # Stacked bar chart
                        pb = res.get("plot_bar")
                        if pb and Path(pb).exists():
                            st.markdown("#### Interaction Type Breakdown per Residue")
                            st.image(pb, use_container_width=True)

                        # Dict summaries
                        top5 = res.get("top5_residues")
                        isum = res.get("interaction_summary")
                        if top5 or isum:
                            sc1, sc2 = st.columns(2)
                            with sc1:
                                if top5:
                                    st.markdown("**Top 5 interacting residues**")
                                    st.dataframe(
                                        pd.DataFrame(list(top5.items()),
                                                     columns=["Residue", "Max freq %"]),
                                        use_container_width=True, hide_index=True,
                                    )
                            with sc2:
                                if isum:
                                    st.markdown("**Interaction type counts**")
                                    st.dataframe(
                                        pd.DataFrame(list(isum.items()),
                                                     columns=["Type", "Occurrences"]),
                                        use_container_width=True, hide_index=True,
                                    )

                    else:
                        # ── Standard single plot ───────────────────────────────
                        pp = res.get("plot")
                        if pp and Path(pp).exists():
                            st.image(pp, use_container_width=True)
                        elif pp:
                            st.warning("Plot file not found.")

                    # ── Data table + download ─────────────────────────────────
                    dp = res.get("data")
                    if dp and Path(dp).exists():
                        df_view = pd.read_csv(dp)
                        with st.expander("View data table"):
                            st.dataframe(df_view, use_container_width=True)
                        with open(dp, "rb") as f:
                            st.download_button(
                                f"⬇ Download {key}.csv", f,
                                file_name=f"{key}.csv", mime="text/csv",
                            )

            # ── Summary download ───────────────────────────────────────────────
            sp = Path(output_dir) / "summary.md"
            if sp.exists():
                st.download_button(
                    "⬇ Download full summary", sp.read_text(),
                    file_name="md_summary.md", mime="text/markdown",
                )
