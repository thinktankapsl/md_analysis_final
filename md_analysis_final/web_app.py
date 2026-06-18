"""
MD Analysis Pipeline — Flask Web Application
==============================================
Run: python web_app.py
Then open http://localhost:5000
"""

import os
import sys
import uuid
import json
import shutil
import zipfile
import threading
import traceback
from pathlib import Path
from datetime import datetime

from flask import (
    Flask, request, jsonify, render_template,
    send_file, abort, url_for,
)
from werkzeug.utils import secure_filename

sys.path.insert(0, str(Path(__file__).parent / "scripts"))

BASE_DIR    = Path(__file__).parent
UPLOAD_DIR  = BASE_DIR / "uploads"
JOBS_DIR    = BASE_DIR / "jobs"
UPLOAD_DIR.mkdir(exist_ok=True)
JOBS_DIR.mkdir(exist_ok=True)

ALLOWED_TOPOLOGY   = {"pdb", "gro", "tpr"}
ALLOWED_TRAJECTORY = {"xtc", "trr", "dcd"}
MAX_CONTENT_LENGTH = 2 * 1024 * 1024 * 1024  # 2 GB

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

# In-memory job registry: job_id -> {status, progress, message, results, error}
JOBS: dict = {}
JOBS_LOCK = threading.Lock()

ALL_MODULES = [
    "rmsd", "rmsf", "rg", "fel", "binding_energy", "pldist",
    "ligand_rmsd", "hbond", "ifp", "lig_diagram",
    "sasa", "bfactor", "res_distance", "res_interact",
]

MODULE_LABELS = {
    "rmsd":           "RMSD",
    "rmsf":           "RMSF",
    "rg":             "Radius of Gyration",
    "fel":            "Free Energy Landscape",
    "binding_energy": "Binding Energy",
    "pldist":         "P-L Distance",
    "ligand_rmsd":    "Ligand RMSD",
    "hbond":          "H-bond Count",
    "ifp":            "Interaction Fingerprint",
    "lig_diagram":    "2D Interaction Diagram",
    "sasa":           "SASA",
    "bfactor":        "B-factor",
    "res_distance":   "Residue–Ligand Distance",
    "res_interact":   "Residue Interaction Time",
}

NEW_MODULES = {"ligand_rmsd", "hbond", "ifp", "lig_diagram"}

LIGAND_REQUIRED = {
    "fel": False, "binding_energy": True, "pldist": True,
    "ligand_rmsd": True, "hbond": True, "ifp": True,
    "lig_diagram": True, "res_distance": True, "res_interact": True,
}


def _allowed(filename: str, allowed_exts: set) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in allowed_exts


def _job_dir(job_id: str) -> Path:
    return JOBS_DIR / job_id


# ─────────────────────────────────────────────────────────────────────────────
#  Routes — pages
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template(
        "index.html",
        modules=ALL_MODULES,
        labels=MODULE_LABELS,
        new_modules=list(NEW_MODULES),
        ligand_required=LIGAND_REQUIRED,
    )


# ─────────────────────────────────────────────────────────────────────────────
#  Routes — API
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/api/upload", methods=["POST"])
def upload():
    """Accepts topology + trajectory files, returns a session id + saved paths."""
    if "topology" not in request.files or "trajectory" not in request.files:
        return jsonify(error="Both topology and trajectory files are required."), 400

    topo = request.files["topology"]
    traj = request.files["trajectory"]

    if topo.filename == "" or traj.filename == "":
        return jsonify(error="No file selected."), 400

    if not _allowed(topo.filename, ALLOWED_TOPOLOGY):
        return jsonify(error=f"Topology must be one of: {', '.join(ALLOWED_TOPOLOGY)}"), 400
    if not _allowed(traj.filename, ALLOWED_TRAJECTORY):
        return jsonify(error=f"Trajectory must be one of: {', '.join(ALLOWED_TRAJECTORY)}"), 400

    session_id = uuid.uuid4().hex[:12]
    session_dir = UPLOAD_DIR / session_id
    session_dir.mkdir(parents=True, exist_ok=True)

    topo_name = secure_filename(topo.filename)
    traj_name = secure_filename(traj.filename)
    topo_path = session_dir / topo_name
    traj_path = session_dir / traj_name
    topo.save(topo_path)
    traj.save(traj_path)

    # Quick metadata probe (atom/frame counts) so the UI can show them immediately
    meta = {}
    try:
        import MDAnalysis as mda
        u = mda.Universe(str(topo_path), str(traj_path))
        meta = {
            "n_atoms":  int(u.atoms.n_atoms),
            "n_frames": int(u.trajectory.n_frames),
            "dt_ps":    round(float(u.trajectory.dt), 4),
        }
    except Exception as e:
        meta = {"warning": f"Could not pre-probe file: {e}"}

    return jsonify(
        session_id=session_id,
        topology_filename=topo_name,
        trajectory_filename=traj_name,
        meta=meta,
    )


@app.route("/api/run", methods=["POST"])
def run_analysis():
    """Kicks off a background analysis job. Returns a job_id to poll."""
    payload = request.get_json(force=True)

    session_id = payload.get("session_id")
    if not session_id:
        return jsonify(error="session_id is required (upload files first)."), 400

    session_dir = UPLOAD_DIR / session_id
    if not session_dir.exists():
        return jsonify(error="Unknown session_id — please re-upload files."), 400

    topo_filename = payload.get("topology_filename")
    traj_filename = payload.get("trajectory_filename")
    topo_path = session_dir / topo_filename
    traj_path = session_dir / traj_filename
    if not topo_path.exists() or not traj_path.exists():
        return jsonify(error="Uploaded files not found on server."), 400

    modules = payload.get("analyses", [])
    modules = [m for m in modules if m in ALL_MODULES]
    if not modules:
        return jsonify(error="Select at least one analysis module."), 400

    ligand_resname = (payload.get("ligand_selection") or "").strip()
    # Accept either a bare resname ("LIG") or a full selection ("resname LIG")
    if ligand_resname.lower().startswith("resname "):
        ligand_resname = ligand_resname.split(None, 1)[1].strip()

    cfg_kwargs = dict(
        topology       = str(topo_path),
        trajectory     = str(traj_path),
        protein_sel    = payload.get("protein_selection") or "protein",
        ligand_resname = ligand_resname,
        timestep_ps    = float(payload["timestep_ps"]) if payload.get("timestep_ps") else None,
        frame_start    = int(payload.get("frame_start") or 0),
        frame_end      = int(payload["frame_end"]) if payload.get("frame_end") else None,
        stride         = int(payload.get("stride") or 1),
        res_name       = (payload.get("res_name") or "").strip().upper(),
        res_id         = int(payload.get("res_id") or 0),
        cutoff_distance= float(payload.get("cutoff_distance") or 3.5),
        hbond_smooth   = int(payload.get("hbond_smooth") or 10),
    )
    temperature_K = float(payload.get("temperature_K") or 300)
    lig_min_freq  = float(payload.get("lig_min_freq") or 10.0)

    job_id  = uuid.uuid4().hex[:12]
    job_dir = _job_dir(job_id)
    (job_dir / "output").mkdir(parents=True, exist_ok=True)
    cfg_kwargs["output_dir"] = str(job_dir / "output")

    with JOBS_LOCK:
        JOBS[job_id] = {
            "status": "queued",
            "progress": 0,
            "message": "Queued...",
            "total": len(modules),
            "completed": 0,
            "modules": modules,
            "results": {},
            "error": None,
            "created_at": datetime.utcnow().isoformat(),
        }

    thread = threading.Thread(
        target=_run_job,
        args=(job_id, cfg_kwargs, modules, temperature_K, lig_min_freq),
        daemon=True,
    )
    thread.start()

    return jsonify(job_id=job_id)


def _run_job(job_id, cfg_kwargs, modules, temperature_K, lig_min_freq):
    try:
        from analysis_engine import MDAnalysisPipeline, MDConfig

        with JOBS_LOCK:
            JOBS[job_id]["status"] = "running"
            JOBS[job_id]["message"] = "Loading trajectory..."

        cfg = MDConfig(**cfg_kwargs)
        cfg.temperature_K = temperature_K
        cfg.lig_min_freq  = lig_min_freq

        pipeline = MDAnalysisPipeline(cfg)

        with JOBS_LOCK:
            JOBS[job_id]["meta"] = {
                "n_atoms":  int(pipeline.u.atoms.n_atoms),
                "n_frames": int(pipeline.u.trajectory.n_frames),
                "dt_ps":    round(float(pipeline._dt_ns * 1000), 4),
                "protein_atoms": int(pipeline.u.select_atoms(cfg.protein_sel).n_atoms),
                "ligand_atoms":  (int(pipeline.u.select_atoms(cfg.ligand_sel).n_atoms)
                                  if cfg.ligand_resname else 0),
            }

        results = {}
        for i, key in enumerate(modules):
            with JOBS_LOCK:
                JOBS[job_id]["message"] = f"Running {MODULE_LABELS.get(key, key)}..."
                JOBS[job_id]["progress"] = int(i / len(modules) * 100)

            fn_name = pipeline.RUNNERS.get(key)
            if not fn_name:
                results[key] = {"error": f"Unknown module: {key}"}
                continue
            try:
                res = getattr(pipeline, fn_name)()
            except Exception as e:
                res = {"error": str(e)}
                traceback.print_exc()
            results[key] = res

            with JOBS_LOCK:
                JOBS[job_id]["completed"] = i + 1
                JOBS[job_id]["results"] = _serialize_results(results, job_id)

        with JOBS_LOCK:
            JOBS[job_id]["status"]   = "done"
            JOBS[job_id]["progress"] = 100
            JOBS[job_id]["message"]  = "Analysis complete!"
            JOBS[job_id]["results"]  = _serialize_results(results, job_id)

        # Write summary.md
        lines = ["# MD Analysis Summary\n"]
        for key, val in results.items():
            lines.append(f"## {MODULE_LABELS.get(key, key)}")
            for k, v in val.items():
                if k not in ("plot", "plot_bar", "data"):
                    lines.append(f"  {k}: {v}")
            lines.append("")
        Path(cfg.output_dir, "summary.md").write_text("\n".join(lines))

        _build_zip(job_id)

    except Exception as e:
        traceback.print_exc()
        with JOBS_LOCK:
            JOBS[job_id]["status"] = "error"
            JOBS[job_id]["error"]  = str(e)
            JOBS[job_id]["message"] = f"Failed: {e}"


def _serialize_results(results: dict, job_id: str) -> dict:
    """Convert filesystem paths into URLs the frontend can fetch."""
    out = {}
    for key, val in results.items():
        item = dict(val)
        for fkey in ("plot", "plot_bar", "data"):
            p = item.get(fkey)
            if p and Path(p).exists():
                rel = Path(p).relative_to(_job_dir(job_id))
                item[fkey] = f"/api/file/{job_id}/{rel.as_posix()}"
            elif p:
                item[fkey] = None
        out[key] = item
    return out


def _build_zip(job_id: str):
    job_dir = _job_dir(job_id)
    zip_path = job_dir / "all_results.zip"
    out_dir  = job_dir / "output"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in out_dir.rglob("*"):
            if f.is_file():
                zf.write(f, f.relative_to(out_dir))


@app.route("/api/status/<job_id>")
def job_status(job_id):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if not job:
        return jsonify(error="Unknown job_id"), 404
    return jsonify(
        status=job["status"], progress=job["progress"], message=job["message"],
        completed=job["completed"], total=job["total"],
        results=job["results"], error=job["error"],
        meta=job.get("meta", {}),
    )


@app.route("/api/file/<job_id>/<path:relpath>")
def serve_file(job_id, relpath):
    job_dir = _job_dir(job_id)
    target  = (job_dir / relpath).resolve()
    if job_dir.resolve() not in target.parents and target != job_dir.resolve():
        abort(403)
    if not target.exists():
        abort(404)
    return send_file(target)


@app.route("/api/download_all/<job_id>")
def download_all(job_id):
    zip_path = _job_dir(job_id) / "all_results.zip"
    if not zip_path.exists():
        abort(404)
    return send_file(zip_path, as_attachment=True,
                     download_name=f"md_analysis_{job_id}.zip")


@app.route("/api/cleanup/<session_id>", methods=["POST"])
def cleanup_session(session_id):
    """Optional: remove uploaded files once analysis starts, to save disk."""
    session_dir = UPLOAD_DIR / session_id
    if session_dir.exists():
        shutil.rmtree(session_dir, ignore_errors=True)
    return jsonify(ok=True)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "1") == "1"
    print(f"\n{'='*60}")
    print("  MD Analysis Pipeline — Web UI")
    print(f"  http://localhost:{port}")
    print(f"{'='*60}\n")
    app.run(host="0.0.0.0", port=port, debug=debug, threaded=True)
