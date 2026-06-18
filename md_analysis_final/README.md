# MD Analysis Pipeline v6

## What's new in v6 — Flask Web UI matching reference design

A polished, standalone web application (`web_app.py`) replicating the
"MD Quick Plot" reference UI exactly: navy header bar, green dashed upload
zones, checkbox-grid analysis selection, live progress bar with frame/atom
metadata, and navy-headed result cards with PNG/CSV download buttons plus
a single "Download All (ZIP)" button.

The original Streamlit app (`app.py`) is kept as an alternative — both
share the same `scripts/analysis_engine.py` backend, so results are
identical either way.

### New analysis modules (to match reference exactly)

| Module | What it does |
|---|---|
| **Ligand RMSD** | Pose stability — aligns onto protein backbone first, then tracks ligand-only RMSD (isolates pocket drift from whole-complex motion) |
| **Binding Energy** | Fast LJ+Coulomb geometric proxy for protein–ligand interaction energy (NOT a substitute for true MM-PBSA/MM-GBSA — see note in UI) |
| **P-L Distance** | Centre-of-mass distance with a 4 Å contact-threshold reference line and contact % stat |
| **Free Energy Landscape** | Rebuilt on RMSD-vs-Rg axes (matches reference exactly) with a marked global-minimum star and Min Frame/Time/RMSD/Rg stats |
| **Interaction Fingerprint** | Per-residue stacked bar chart of contact types — uses ProLIF if installed, otherwise falls back to the built-in geometry detector |

All existing modules (RMSD, RMSF, Rg, H-bond, SASA, B-factor,
residue-distance, residue-interaction-time, 2D ligand diagram) are
unchanged from v5 and still fully match your original uploaded scripts.

---

## Quick start — Web UI

```bash
bash install.sh
conda activate md_analysis
python web_app.py
```

Then open **http://localhost:5000**

### How it works

1. **Upload Files** — drag/drop or click to browse topology (.pdb/.gro/.tpr)
   and trajectory (.xtc/.trr/.dcd). Files upload automatically once both
   are selected; the server probes atom/frame counts immediately.
2. **Selections** (optional) — protein/ligand selection strings, timestep
   override, temperature, frame range, stride, residue-distance target,
   H-bond smoothing window, 2D-diagram frequency threshold.
3. **Choose Analyses** — checkbox grid; "NEW" badges mark v5/v6 additions,
   "needs ligand" badges mark modules requiring a ligand selection.
4. **Run Analysis** — live progress bar shows frames/timestep/atoms as
   soon as the trajectory loads, then advances per module.
5. **Results** — one card per module: plot image, mean/std/max stats,
   collapsible data table, PNG + CSV download buttons. A single
   "Download All (ZIP)" button bundles every plot, CSV, and the
   summary.md.

---

## Alternative — Streamlit UI

```bash
conda activate md_analysis
streamlit run app.py
```

---

## CLI

```bash
conda activate md_analysis

python run_analysis.py -t npt.gro -x final_pbc.xtc \
    --ligand EFZ \
    --analyses rmsd rmsf rg fel binding_energy pldist ligand_rmsd \
               hbond ifp lig_diagram \
    --output ./results

python run_analysis.py --config config_example.json
python run_analysis.py --list
```

---

## All modules

| Key | Source | Description |
|---|---|---|
| `rmsd` | `rmsd.py` | RMSD protein (+ligand) vs first frame |
| `rmsf` | `rmsf.py` | Per-residue Cα RMSF (with alignment) |
| `rg` | `Rg.py` | Radius of gyration over time |
| `fel` | built-in | Free energy landscape (RMSD vs Rg axes) |
| `binding_energy` | built-in | LJ+Coulomb interaction energy proxy |
| `pldist` | built-in | Protein–ligand COM distance + contact % |
| `ligand_rmsd` | built-in | Ligand pose stability (pocket-drift isolated) |
| `hbond` | `combined_hbond_plot.py` | H-bond count + smoothed plot (TPR/XTC) |
| `ifp` | built-in / ProLIF | Per-residue interaction-type stacked bar |
| `lig_diagram` | `ligand_interaction_diagram.py` | 2D ligand interaction diagram |
| `sasa` | built-in | SASA via freesasa or MDAnalysis |
| `bfactor` | built-in | Per-residue B-factor from RMSF |
| `res_distance` | `residue_distance.py` | Min distance: one residue ↔ ligand |
| `res_interact` | `residue_interaction_time.py` | Per-frame contacts within cutoff |

---

## Architecture

```
web_app.py              Flask backend — upload/run/poll/download routes
templates/index.html    Page markup (3-step layout)
static/css/style.css    Navy/white styling matching reference
static/js/app.js        Upload handling, job polling, result rendering
scripts/
  analysis_engine.py             All analysis logic (MDAnalysis-based)
  ligand_interaction_diagram.py  Pure-geometry 2D interaction detector
uploads/                 Temporary session storage for uploaded files
jobs/<job_id>/output/    Per-job plots, CSVs, summary.md, all_results.zip
```

Jobs run in a background thread per request; the frontend polls
`/api/status/<job_id>` every ~900ms until `status == "done"`.

---

## Troubleshooting

See `TROUBLESHOOTING.md` for pyemma C++11 and plip/openbabel SWIG errors.

If port 5000 is already in use:
```bash
PORT=8080 python web_app.py
```
