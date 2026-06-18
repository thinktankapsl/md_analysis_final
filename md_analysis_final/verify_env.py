#!/usr/bin/env python3
"""
verify_env.py — check that all required packages are installed correctly.
Run after: conda activate md_analysis
"""

REQUIRED = [
    ("MDAnalysis",  "mdanalysis",   True),
    ("mdtraj",      "mdtraj",       True),
    ("pyemma",      "pyemma",       True),
    ("numpy",       "numpy",        True),
    ("scipy",       "scipy",        True),
    ("pandas",      "pandas",       True),
    ("sklearn",     "scikit-learn", True),
    ("matplotlib",  "matplotlib",   True),
    ("seaborn",     "seaborn",      True),
    ("plotly",      "plotly",       True),
    ("streamlit",   "streamlit",    True),
    ("flask",       "flask",        True),
    ("prolif",      "prolif",       False),
    ("rdkit",       "rdkit",        False),
    ("freesasa",    "freesasa",     False),
]

OPENBABEL_REQUIRED = False

def check():
    passed, warned, failed = [], [], []

    for mod, pkg, required in REQUIRED:
        try:
            m = __import__(mod)
            ver = getattr(m, "__version__", "?")
            passed.append((pkg, ver))
        except ImportError:
            if required:
                failed.append(pkg)
            else:
                warned.append(pkg)

    try:
        from openbabel import openbabel
        passed.append(("openbabel", "ok"))
    except ImportError:
        if OPENBABEL_REQUIRED:
            failed.append("openbabel")
        else:
            warned.append("openbabel (needed for plip 2D diagrams)")

    try:
        import plip
        passed.append(("plip", getattr(plip, "__version__", "?")))
    except ImportError:
        warned.append("plip (optional — 2D interaction diagrams disabled)")

    print("\n── MD Analysis Environment Check ──────────────────")
    for pkg, ver in passed:
        print(f"  ✓  {pkg:<20} {ver}")
    for pkg in warned:
        print(f"  ⚠  {pkg:<20} not installed (optional)")
    for pkg in failed:
        print(f"  ✗  {pkg:<20} MISSING (required)")

    print("───────────────────────────────────────────────────")
    if failed:
        print(f"  {len(failed)} required package(s) missing.")
        print("  Run:  conda env create -f environment.yml")
        return False
    else:
        print(f"  {len(passed)} packages OK  |  {len(warned)} optional missing")
        print("  Environment is ready.")
        return True


if __name__ == "__main__":
    import sys
    ok = check()
    sys.exit(0 if ok else 1)
