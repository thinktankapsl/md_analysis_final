#!/usr/bin/env python3
"""
MD Analysis Pipeline — CLI
Usage examples:

  # Protein-only RMSD + RMSF + Rg
  python run_analysis.py -t npt.gro -x final_pbc.xtc --analyses rmsd rmsf rg

  # With ligand: all interaction modules
  python run_analysis.py -t npt.gro -x final_pbc.xtc \\
      --ligand EFZ --analyses rmsd rmsf rg hbond res_interact res_distance \\
      --res-name GLY --res-id 190 --cutoff 3.5

  # From JSON config
  python run_analysis.py --config config_example.json
"""

import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "scripts"))
from analysis_engine import MDAnalysisPipeline, MDConfig

ALL = ["rmsd", "rmsf", "rg", "fel", "binding_energy", "pldist", "ligand_rmsd",
       "hbond", "sasa", "bfactor", "res_interact", "res_distance",
       "ifp", "lig_diagram"]

DESCRIPTIONS = {
    "rmsd":           "RMSD of protein (+ ligand) vs reference   [rmsd.py]",
    "rmsf":           "Per-residue Cα RMSF                       [rmsf.py]",
    "rg":             "Radius of gyration over time               [Rg.py]",
    "fel":            "Free Energy Landscape (RMSD vs Rg axes)",
    "binding_energy": "Protein–ligand interaction energy (LJ+Coulomb proxy)",
    "pldist":         "Protein–ligand COM distance + contact %",
    "ligand_rmsd":    "Ligand pose stability (pocket-drift isolated)",
    "sasa":           "Solvent-accessible surface area",
    "bfactor":        "Per-residue B-factor from RMSF",
    "hbond":          "Protein–ligand H-bond count (smoothed)     [combined_hbond_plot.py]",
    "res_interact":   "Per-residue interaction time vs ligand     [residue_interaction_time.py]",
    "res_distance":   "Min distance: one residue ↔ ligand         [residue_distance.py]",
    "ifp":            "Interaction fingerprint (per-residue contact types)",
    "lig_diagram":    "2D ligand interaction diagram (H-bond/Hydrophobic/π-π/Cation-π/Salt/VdW)",
}


def parse():
    p = argparse.ArgumentParser(description="MD Analysis Pipeline CLI",
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=__doc__)
    p.add_argument("--topology",   "-t", help="Topology  (.pdb/.gro/.tpr)")
    p.add_argument("--trajectory", "-x", help="Trajectory (.xtc/.trr/.dcd)")
    p.add_argument("--config",     "-c", help="JSON config file")
    p.add_argument("--analyses",   "-a", nargs="+", default=["rmsd","rmsf","rg"],
                   choices=ALL + ["all"], metavar="MODULE")
    p.add_argument("--protein",    default="protein")
    p.add_argument("--ligand",     default="",   help="Ligand residue name  e.g. EFZ")
    p.add_argument("--timestep",   type=float, default=0.0, help="Timestep in ps (0=auto)")
    p.add_argument("--temperature",type=float, default=300.0)
    p.add_argument("--frame-start",type=int,   default=0)
    p.add_argument("--frame-end",  type=int,   default=None)
    p.add_argument("--stride",     type=int,   default=1)
    p.add_argument("--res-name",   default="",  help="Residue name for res_distance")
    p.add_argument("--res-id",     type=int, default=0, help="Residue ID for res_distance")
    p.add_argument("--cutoff",     type=float, default=3.5, help="Interaction cutoff Å")
    p.add_argument("--hbond-smooth", type=int, default=10, help="H-bond rolling window (frames)")
    p.add_argument("--lig-min-freq", type=float, default=10.0, help="2D diagram min frequency %")
    p.add_argument("--output",     "-o", default="output")
    p.add_argument("--list",       action="store_true")
    return p.parse_args()


def main():
    args = parse()
    if args.list:
        print("\nAvailable modules:")
        for k, v in DESCRIPTIONS.items():
            print(f"  {k:<15} {v}")
        return

    cfg_d = {}
    if args.config:
        cfg_d = json.loads(Path(args.config).read_text())

    top  = cfg_d.get("topology",  args.topology)
    traj = cfg_d.get("trajectory",args.trajectory)
    if not top or not traj:
        print("ERROR: topology and trajectory are required.")
        sys.exit(1)

    analyses = cfg_d.get("analyses", args.analyses)
    if "all" in analyses:
        analyses = ALL

    cfg = MDConfig(
        topology        = top,
        trajectory      = traj,
        protein_sel     = cfg_d.get("protein",     args.protein),
        ligand_resname  = cfg_d.get("ligand",      args.ligand),
        timestep_ps     = cfg_d.get("timestep",    args.timestep) or None,
        frame_start     = cfg_d.get("frame_start", args.frame_start),
        frame_end       = cfg_d.get("frame_end",   args.frame_end),
        stride          = cfg_d.get("stride",      args.stride),
        res_name        = cfg_d.get("res_name",    args.res_name).upper(),
        res_id          = cfg_d.get("res_id",      args.res_id),
        cutoff_distance = cfg_d.get("cutoff",      args.cutoff),
        hbond_smooth    = cfg_d.get("hbond_smooth", args.hbond_smooth),
        output_dir      = cfg_d.get("output",      args.output),
    )
    cfg.temperature_K = cfg_d.get("temperature", args.temperature)
    cfg.lig_min_freq  = cfg_d.get("lig_min_freq", args.lig_min_freq)

    print(f"\n{'='*56}")
    print("  MD Analysis Pipeline")
    print(f"{'='*56}")
    print(f"  Topology   : {top}")
    print(f"  Trajectory : {traj}")
    print(f"  Ligand     : {cfg.ligand_resname or '(none)'}")
    print(f"  Modules    : {', '.join(analyses)}")
    print(f"  Output     : {cfg.output_dir}")
    print(f"{'='*56}\n")

    pipeline = MDAnalysisPipeline(cfg)
    summary  = pipeline.run(analyses)

    print(f"\n{'='*56}")
    for key, val in summary.items():
        if "error" in val:
            print(f"  ✗  {key:<15} {val['error']}")
        else:
            pf = Path(val['plot']).name if val.get('plot') else '—'
            df = Path(val['data']).name if val.get('data') else '—'
            print(f"  ✓  {key:<15} plot:{pf}  data:{df}")
    print(f"\n  → {cfg.output_dir}/summary.md\n")


if __name__ == "__main__":
    main()
