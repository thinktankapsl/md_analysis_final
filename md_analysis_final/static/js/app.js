/* MD Analysis Pipeline — frontend logic */

const MODULE_DESCRIPTIONS = {
  rmsd:           "Backbone RMSD over time",
  rmsf:           "Root mean square fluctuation per residue",
  rg:             "Protein compactness over time",
  fel:            "RMSD vs Rg free energy surface",
  sasa:           "Solvent accessible surface area",
  bfactor:        "Per-residue B-factor from RMSF",
  binding_energy: "Protein-ligand interaction energy (proxy)",
  pldist:         "Minimum atom-atom distance over time",
  ligand_rmsd:    "Ligand pose stability in binding pocket",
  hbond:          "Protein-ligand H-bond count (geometry-based, no charges needed)",
  ifp:            "Per-residue contact types across trajectory",
  lig_diagram:    "2D ligand-residue interaction map",
  res_distance:   "Min distance: one specific residue vs ligand",
  res_interact:   "All residues contacting ligand within cutoff",
};

/* Groups: prot-only | needs ligand | needs residue+ligand */
const MODULE_GROUPS = {
  protein:  ["rmsd", "rmsf", "rg", "fel", "sasa", "bfactor"],
  ligand:   ["binding_energy", "pldist", "ligand_rmsd", "hbond", "ifp", "lig_diagram"],
  residue:  ["res_distance", "res_interact"],
};
const DEFAULT_ON = new Set(["rmsd", "rmsf", "rg", "fel", "pldist", "ligand_rmsd", "hbond"]);

const state = {
  sessionId: null, topoFilename: null, trajFilename: null,
  jobId: null, pollTimer: null,
};

function buildAnalysisGrid() {
  const grids = {
    protein: document.getElementById("gridProtein"),
    ligand:  document.getElementById("gridLigand"),
    residue: document.getElementById("gridResidue"),
  };
  Object.entries(MODULE_GROUPS).forEach(([group, keys]) => {
    keys.forEach(key => {
      if (!window.MODULE_LABELS[key]) return;
      const label = window.MODULE_LABELS[key];
      const isNew = window.NEW_MODULES.includes(key);
      const wrap = document.createElement("label");
      wrap.className = "analysis-item";
      wrap.innerHTML = `
        <input type="checkbox" data-key="${key}" data-group="${group}" ${DEFAULT_ON.has(key) ? "checked" : ""}>
        <span class="label-wrap">
          <span class="label-main">
            ${label}${isNew ? ' <span class="badge-new">NEW</span>' : ""}
          </span>
          <span class="label-sub">${MODULE_DESCRIPTIONS[key] || ""}</span>
        </span>`;
      grids[group].appendChild(wrap);
    });
  });
  document.querySelectorAll("#gridProtein,#gridLigand,#gridResidue")
    .forEach(g => g.addEventListener("change", () => { checkWarnings(); updateRunButton(); }));
}

function getSelected() {
  return Array.from(document.querySelectorAll(".analysis-item input[type=checkbox]:checked"))
    .map(cb => cb.dataset.key);
}

function checkWarnings() {
  const ligand = document.getElementById("ligandSel").value.trim();
  const resName = document.getElementById("resName").value.trim();
  const resId   = document.getElementById("resId").value.trim();
  const selected = getSelected();
  const needsLig = selected.some(k => MODULE_GROUPS.ligand.includes(k) || MODULE_GROUPS.residue.includes(k));
  const needsRes = selected.includes("res_distance");
  document.getElementById("ligandWarning").style.display = (needsLig && !ligand) ? "flex" : "none";
  document.getElementById("resWarning").style.display = (needsRes && (!resName || !resId || resId === "0")) ? "flex" : "none";
}

function updateRunButton() {
  document.getElementById("runBtn").disabled = !state.sessionId || getSelected().length === 0;
}

function setupUploadZone(zoneId, inputId, filenameId) {
  const zone = document.getElementById(zoneId);
  const input = document.getElementById(inputId);
  const fnEl = document.getElementById(filenameId);
  input.addEventListener("change", () => {
    if (!input.files.length) return;
    fnEl.textContent = input.files[0].name;
    zone.classList.add("has-file");
    maybeUpload();
  });
  zone.addEventListener("dragover", e => { e.preventDefault(); zone.style.background = "#ddf3e7"; });
  zone.addEventListener("dragleave", () => { zone.style.background = ""; });
  zone.addEventListener("drop", e => {
    e.preventDefault();
    if (e.dataTransfer.files.length) { input.files = e.dataTransfer.files; input.dispatchEvent(new Event("change")); }
  });
}

async function maybeUpload() {
  const ti = document.getElementById("topoInput");
  const xi = document.getElementById("trajInput");
  if (!ti.files.length || !xi.files.length) return;
  const fd = new FormData();
  fd.append("topology", ti.files[0]);
  fd.append("trajectory", xi.files[0]);
  try {
    const r = await fetch("/api/upload", { method: "POST", body: fd });
    const d = await r.json();
    if (!r.ok) { alert(d.error || "Upload failed"); return; }
    state.sessionId    = d.session_id;
    state.topoFilename = d.topology_filename;
    state.trajFilename = d.trajectory_filename;
    updateRunButton();
  } catch (e) { alert("Upload failed: " + e); }
}

async function runAnalysis() {
  const modules = getSelected();
  if (!state.sessionId || !modules.length) return;
  const payload = {
    session_id: state.sessionId,
    topology_filename: state.topoFilename,
    trajectory_filename: state.trajFilename,
    analyses: modules,
    protein_selection: document.getElementById("proteinSel").value.trim() || "protein",
    ligand_selection: document.getElementById("ligandSel").value.trim(),
    timestep_ps: parseFloat(document.getElementById("timestepOverride").value) || 0,
    temperature_K: parseFloat(document.getElementById("temperatureK").value) || 300,
    frame_start: parseInt(document.getElementById("frameStart").value) || 0,
    frame_end:   parseInt(document.getElementById("frameEnd").value) || 0,
    stride:      parseInt(document.getElementById("strideInput").value) || 1,
    res_name: document.getElementById("resName").value.trim(),
    res_id:   parseInt(document.getElementById("resId").value) || 0,
    cutoff_distance: parseFloat(document.getElementById("cutoffDistance").value) || 3.5,
    lig_min_freq: parseFloat(document.getElementById("ligMinFreq").value) || 10,
  };
  document.getElementById("runBtn").disabled = true;
  document.getElementById("runBtn").textContent = "⏳ Running...";
  document.getElementById("progressCard").style.display = "block";
  document.getElementById("resultsSection").style.display = "none";
  setProgress(0, "Starting analysis...");
  try {
    const r = await fetch("/api/run", {
      method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify(payload)
    });
    const d = await r.json();
    if (!r.ok) { alert(d.error || "Failed to start analysis"); resetBtn(); return; }
    state.jobId = d.job_id;
    pollStatus();
  } catch (e) { alert("Error: " + e); resetBtn(); }
}

function resetBtn() {
  const btn = document.getElementById("runBtn");
  btn.disabled = false; btn.textContent = "▶ Run Analysis";
}
function setProgress(pct, msg, meta) {
  document.getElementById("progressFill").style.width = pct + "%";
  document.getElementById("progressPct").textContent = pct + "%";
  document.getElementById("progressStatus").textContent = msg;
  if (meta) {
    document.getElementById("progressMeta").innerHTML =
      Object.entries(meta).map(([k,v]) => `<span><b>${v}</b> ${k}</span>`).join("");
  }
}

async function pollStatus() {
  if (!state.jobId) return;
  try {
    const r = await fetch(`/api/status/${state.jobId}`);
    const d = await r.json();
    if (d.status === "error") { setProgress(100, "❌ " + (d.error || "Failed")); resetBtn(); return; }
    setProgress(d.progress || 0, d.message || "Running...", buildMeta(d));
    if (d.status === "done") {
      setProgress(100, "✅ Analysis complete!");
      renderResults(d.results);
      resetBtn();
      document.getElementById("resultsSection").style.display = "block";
      document.getElementById("resultsSection").scrollIntoView({ behavior: "smooth" });
      return;
    }
    state.pollTimer = setTimeout(pollStatus, 900);
  } catch { state.pollTimer = setTimeout(pollStatus, 1500); }
}

function buildMeta(data) {
  const m = {};
  if (data.meta) {
    if (data.meta.n_frames) m["Frames"] = data.meta.n_frames;
    if (data.meta.dt_ps)    m["Timestep (ps)"] = data.meta.dt_ps;
    if (data.meta.n_frames && data.meta.dt_ps)
      m["Total Time (ns)"] = ((data.meta.n_frames * data.meta.dt_ps)/1000).toFixed(2);
    if (data.meta.protein_atoms) m["Protein Atoms"] = data.meta.protein_atoms;
    if (data.meta.ligand_atoms)  m["Ligand Atoms"]  = data.meta.ligand_atoms;
  }
  return m;
}

function fmtKey(k) {
  return k.replace(/_/g," ").replace(/\b\w/g,c=>c.toUpperCase())
          .replace(/\bA\b/,"(Å)").replace(/Pct/i,"%");
}

function renderResults(results) {
  const grid = document.getElementById("resultsGrid");
  grid.innerHTML = "";
  Object.entries(results).forEach(([key, res]) => {
    const label = window.MODULE_LABELS[key] || key;
    const isNew = window.NEW_MODULES.includes(key);
    const wide  = ["lig_diagram","res_interact","ifp"].includes(key);
    const card  = document.createElement("div");
    card.className = "result-card" + (wide ? " wide" : "");
    let body = "";
    if (res.error) {
      body = `<div class="result-error">⚠ ${res.error}</div>`;
    } else {
      if (res.plot) body += `<img src="${res.plot}" alt="${label}">`;
      if (res.plot_bar) body += `<img src="${res.plot_bar}" alt="${label} breakdown">`;
      const scalars = Object.entries(res).filter(([k,v]) =>
        !["plot","plot_bar","data","note"].includes(k) && typeof v !== "object");
      if (scalars.length) body += `<div class="result-stats">`
        + scalars.map(([k,v]) => `<span><b>${fmtKey(k)}:</b> ${v}</span>`).join("") + `</div>`;
      if (res.note) body += `<div class="banner info" style="font-size:.76rem">${res.note}</div>`;
      const dicts = Object.entries(res).filter(([k,v]) => v && typeof v==="object" && !Array.isArray(v));
      dicts.forEach(([k,v]) => {
        const rows = Object.entries(v).map(([a,b]) =>
          `<tr><td>${a}</td><td>${typeof b==="number"?b.toFixed(1):b}</td></tr>`).join("");
        body += `<div style="font-size:.78rem;margin-bottom:.6rem"><b>${fmtKey(k)}</b>
          <table style="width:100%;margin-top:.3rem;border-collapse:collapse">${rows}</table></div>`;
      });
      if (res.data) {
        const tid = `table-${key}`;
        body += `<button class="table-toggle" onclick="toggleTable('${tid}','${res.data}')">View data table</button>
                 <div class="data-table-wrap" id="${tid}"></div>`;
      }
      body += `<div class="result-btn-row">`;
      if (res.plot) body += `<a class="dl-btn" href="${res.plot}" download>⬇ PNG</a>`;
      if (res.data) body += `<a class="dl-btn" href="${res.data}" download>⬇ CSV</a>`;
      body += `</div>`;
    }
    card.innerHTML = `
      <div class="result-card-header">${label}${isNew ? ' <span class="badge-new">NEW</span>' : ""}</div>
      <div class="result-card-body">${body}</div>`;
    grid.appendChild(card);
  });
}

async function toggleTable(tid, csvUrl) {
  const el = document.getElementById(tid);
  if (el.classList.contains("open")) { el.classList.remove("open"); return; }
  if (!el.dataset.loaded) {
    try {
      const r = await fetch(csvUrl);
      const txt = await r.text();
      const rows = txt.trim().split("\n").map(r => r.split(","));
      const head = rows[0]; const body = rows.slice(1, 201);
      el.innerHTML = `<table>
        <thead><tr>${head.map(h=>`<th>${h}</th>`).join("")}</tr></thead>
        <tbody>${body.map(r=>`<tr>${r.map(c=>`<td>${c}</td>`).join("")}</tr>`).join("")}</tbody>
      </table>`;
      el.dataset.loaded = "1";
    } catch { el.innerHTML = `<div style="padding:.6rem;color:#a5291f">Failed to load</div>`; }
  }
  el.classList.add("open");
}

function downloadAll() { if (state.jobId) window.location.href = `/api/download_all/${state.jobId}`; }

function resetForNewRun() {
  state.sessionId = state.jobId = state.topoFilename = state.trajFilename = null;
  ["topoFilename","trajFilename"].forEach(id => document.getElementById(id).textContent = "");
  ["topoZone","trajZone"].forEach(id => document.getElementById(id).classList.remove("has-file"));
  ["topoInput","trajInput"].forEach(id => document.getElementById(id).value = "");
  document.getElementById("progressCard").style.display = "none";
  document.getElementById("resultsSection").style.display = "none";
  updateRunButton();
}

document.addEventListener("DOMContentLoaded", () => {
  buildAnalysisGrid();
  setupUploadZone("topoZone", "topoInput", "topoFilename");
  setupUploadZone("trajZone",  "trajInput", "trajFilename");
  ["ligandSel","resName","resId"].forEach(id =>
    document.getElementById(id).addEventListener("input", checkWarnings));
  document.getElementById("runBtn").addEventListener("click", runAnalysis);
  document.getElementById("downloadAllBtn").addEventListener("click", downloadAll);
  document.getElementById("newRunLink").addEventListener("click", e => { e.preventDefault(); resetForNewRun(); });
  checkWarnings(); updateRunButton();
});
