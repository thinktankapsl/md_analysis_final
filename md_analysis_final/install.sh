#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# MD Analysis Pipeline — Installation Script
# Works on Linux x86-64. Run once after cloning the repo.
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

ENV_NAME="md_analysis"
YML="environment.yml"

log()  { echo "[install] $*"; }
warn() { echo "[WARN]    $*"; }

# ── 0. Locate conda ──────────────────────────────────────────────────────────
if ! command -v conda &>/dev/null; then
    log "conda not found — installing Miniforge3..."
    INSTALLER="Miniforge3-Linux-x86_64.sh"
    curl -fsSL "https://github.com/conda-forge/miniforge/releases/latest/download/$INSTALLER" -o /tmp/$INSTALLER
    bash /tmp/$INSTALLER -b -p "$HOME/miniforge3"
    source "$HOME/miniforge3/etc/profile.d/conda.sh"
    conda init bash
    log "Miniforge installed. You may need to restart your shell after this script."
else
    # Make sure conda shell functions are available in this script
    CONDA_BASE=$(conda info --base)
    source "$CONDA_BASE/etc/profile.d/conda.sh"
fi

# ── 1. Remove old env if it exists ───────────────────────────────────────────
if conda env list | grep -q "^${ENV_NAME} "; then
    log "Removing existing '${ENV_NAME}' environment..."
    conda env remove -n "$ENV_NAME" -y
fi

# ── 2. Create environment from YAML ─────────────────────────────────────────
log "Creating conda environment '${ENV_NAME}' (this may take 5-10 min)..."
conda env create -f "$YML"

# ── 3. Activate and verify ───────────────────────────────────────────────────
log "Verifying installation..."
conda run -n "$ENV_NAME" python - <<'PYCHECK'
import sys
ok = True
packages = {
    "MDAnalysis": "mdanalysis",
    "mdtraj":     "mdtraj",
    "pyemma":     "pyemma",
    "prolif":     "prolif",
    "streamlit":  "streamlit",
    "flask":      "flask",
    "sklearn":    "scikit-learn",
    "rdkit":      "rdkit",
}
for mod, pkg in packages.items():
    try:
        __import__(mod)
        print(f"  ✓  {pkg}")
    except ImportError:
        print(f"  ✗  {pkg}  <-- NOT INSTALLED")
        ok = False

try:
    from openbabel import openbabel
    print("  ✓  openbabel")
except ImportError:
    print("  ✗  openbabel  <-- NOT INSTALLED")
    ok = False

try:
    import plip
    print("  ✓  plip")
except ImportError:
    print("  ✗  plip  <-- NOT INSTALLED (optional — 2D diagrams disabled)")

sys.exit(0 if ok else 1)
PYCHECK

log ""
log "────────────────────────────────────────────────────"
log " Installation complete!"
log " Activate with:  conda activate ${ENV_NAME}"
log " Web UI (new):   python web_app.py        → http://localhost:5000"
log " Web UI (alt):   streamlit run app.py"
log " CLI:            python run_analysis.py --help"
log "────────────────────────────────────────────────────"
