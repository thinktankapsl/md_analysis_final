# Troubleshooting

## Recommended install method

Always use the provided script:

    bash install.sh

Or manually:

    conda env create -f environment.yml
    conda activate md_analysis

---

## Error: pyemma — "Unsupported compiler / C++11 support needed"

Cause: pip tried to build pyemma from source without a C++11 compiler.

Fix: The updated environment.yml installs pyemma via conda-forge (pre-built binary).
Do NOT put pyemma in the pip section.

Recreate the env if already broken:

    conda env remove -n md_analysis -y
    conda env create -f environment.yml

---

## Error: plip / openbabel — "SWIG failed / No such file pkg-config"

Cause: pip tried to compile openbabel C++ bindings from source.

Fix: openbabel is now in the conda section (pre-built), plip is installed via pip after.

To fix without recreating:

    conda activate md_analysis
    conda install -c conda-forge openbabel -y
    pip install plip

---

## SASA returns placeholder values

freesasa is optional. Install it:

    conda activate md_analysis
    conda install -c conda-forge freesasa -y

---

## Speed up conda env create

    conda install -n base conda-libmamba-solver -y
    conda config --set solver libmamba
    conda env create -f environment.yml

---

## Verify the environment

    conda activate md_analysis
    python verify_env.py

---

## Platform notes

- Linux x86-64   : fully supported
- macOS M-series : CONDA_SUBDIR=osx-arm64 conda env create -f environment.yml
- Windows        : use WSL2 with Ubuntu 22.04
