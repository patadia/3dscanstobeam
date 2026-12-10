import { CANONICAL_COLORS, PointCloudViewer3D } from "/static/viewer3d.js";

const CLASS_NAMES = [
  "ceiling", "floor", "wall", "beam", "column", "window", "door",
  "table", "chair", "sofa", "bookcase", "board", "clutter",
];

const FAMILY_LABELS = {
  ptv3_foundation: "PTv3 Foundation (Pointcept)",
  hybrid: "Hybrid (PTv3 + Florent Poux Superpoints)",
  florent_poux_geometric: "Florent Poux Geometric & Superpoint",
  classic_dl_s3dis: "Classic S3DIS Deep Learning",
};

const state = {
  models: [],
  samples: [],
  projects: [],
  hardware: null,
  hardwarePlans: {},
  selectedModelIds: new Set(["sonata_scannet20", "ptv1_s3dis", "ransac_eigen_geom"]),
  activeProjectId: null,
  comparison: null,
  activeModelId: null,
  previews: new Map(), // key: `${projectId}:${modelId}` -> preview JSON
  classVisible: new Array(13).fill(true),
  pollTimer: null,
  logEntries: [], // { source: "server" | "ui", text: string }
  serverLogCursor: 0,
  lastServerStatusKey: "",
};

const els = {
  projectSelect: document.getElementById("projectSelect"),
  projectIdInput: document.getElementById("projectIdInput"),
  refreshBtn: document.getElementById("refreshBtn"),
  openLogsBtn: document.getElementById("openLogsBtn"),
  hardwarePill: document.getElementById("hardwarePill"),
  deviceSelect: document.getElementById("deviceSelect"),
  vramCapInput: document.getElementById("vramCapInput"),
  logsCountPill: document.getElementById("logsCountPill"),
  logsTabBadge: document.getElementById("logsTabBadge"),
  statusPill: document.getElementById("statusPill"),
  progressStageBadge: document.getElementById("progressStageBadge"),
  progressMessage: document.getElementById("progressMessage"),
  progressBarFill: document.getElementById("progressBarFill"),
  progressPctLabel: document.getElementById("progressPctLabel"),
  progressElapsedLabel: document.getElementById("progressElapsedLabel"),
  stageStepper: document.getElementById("stageStepper"),
  processLogBox: document.getElementById("processLogBox"),
  logSourceFilter: document.getElementById("logSourceFilter"),
  autoScrollLogsToggle: document.getElementById("autoScrollLogsToggle"),
  copyLogsBtn: document.getElementById("copyLogsBtn"),
  clearLogsBtn: document.getElementById("clearLogsBtn"),
  sampleSelect: document.getElementById("sampleSelect"),
  e57FileInput: document.getElementById("e57FileInput"),
  uploadFileName: document.getElementById("uploadFileName"),
  modelList: document.getElementById("modelList"),
  selectTrioBtn: document.getElementById("selectTrioBtn"),
  runBenchmarkBtn: document.getElementById("runBenchmarkBtn"),
  classFilters: document.getElementById("classFilters"),
  toggleAllClassesBtn: document.getElementById("toggleAllClassesBtn"),
  runSwitcher: document.getElementById("runSwitcher"),
  colorModeSelect: document.getElementById("colorModeSelect"),
  pointSizeInput: document.getElementById("pointSizeInput"),
  overlayToggle: document.getElementById("overlayToggle"),
  lockCamToggle: document.getElementById("lockCamToggle"),
  canvasHud: document.getElementById("canvasHud"),
  compareASelect: document.getElementById("compareASelect"),
  compareBSelect: document.getElementById("compareBSelect"),
  planColorSelect: document.getElementById("planColorSelect"),
  wallInspectorText: document.getElementById("wallInspectorText"),
  svgPlanA: document.getElementById("svgPlanA"),
  svgPlanB: document.getElementById("svgPlanB"),
  planTitleA: document.getElementById("planTitleA"),
  planTitleB: document.getElementById("planTitleB"),
  planMetaA: document.getElementById("planMetaA"),
  planMetaB: document.getElementById("planMetaB"),
  distBarsContainer: document.getElementById("distBarsContainer"),
  benchmarkTableBody: document.getElementById("benchmarkTableBody"),
  kpiModel: document.getElementById("kpiModel"),
  kpiPerf: document.getElementById("kpiPerf"),
  kpiWalls: document.getElementById("kpiWalls"),
  kpiDoors: document.getElementById("kpiDoors"),
  kpiQaPass: document.getElementById("kpiQaPass"),
  kpiRmse: document.getElementById("kpiRmse"),
};

const viewer = new PointCloudViewer3D(document.getElementById("glCanvas"));

const STEP_ORDER = ["upload", "s1a", "s1b", "s2a", "s2b", "s3", "s4", "s5"];

function detectStepKey(stage = "", message = "") {
  const s = `${stage} ${message}`.toLowerCase();
  if (s.includes("upload")) return "upload";
  if (s.includes("1a") || s.includes("loading e57")) return "s1a";
  if (s.includes("1b") || s.includes("dual-branch") || s.includes("preprocess")) return "s1b";
  if (s.includes("2a") || s.includes("semantic") || s.includes("batch") || s.includes("inference")) return "s2a";
  if (s.includes("2b") || s.includes("transfer") || s.includes("laz")) return "s2b";
  if (s.includes("3a") || s.includes("3b") || s.includes("storey") || s.includes("wall")) return "s3";
  if (s.includes("4b") || s.includes("door")) return "s4";
  if (s.includes("5") || s.includes("qa") || s.includes("ifc") || s.includes("dxf") || s.includes("revit")) return "s5";
  return "";
}

function updateStageStepper(status, stage, message) {
  if (!els.stageStepper) return;
  const activeKey = detectStepKey(stage, message);
  const activeIdx = STEP_ORDER.indexOf(activeKey);
  els.stageStepper.querySelectorAll(".step-chip").forEach((chip) => {
    const idx = STEP_ORDER.indexOf(chip.dataset.step || "");
    chip.classList.remove("active", "done");
    if (status === "done") {
      chip.classList.add("done");
    } else if (activeIdx >= 0) {
      if (idx < activeIdx) chip.classList.add("done");
      else if (idx === activeIdx && status === "running") chip.classList.add("active");
    }
  });
}

function formatTimeNow() {
  const d = new Date();
  return d.toTimeString().slice(0, 8);
}

function renderProcessLogs() {
  if (!els.processLogBox) return;
  const filter = els.logSourceFilter ? els.logSourceFilter.value : "all";
  const visible = state.logEntries.filter((entry) => {
    if (filter === "server") return entry.source === "server";
    if (filter === "ui") return entry.source === "ui";
    if (filter === "warn") return /\b(warn|warning|error|failed|oom)\b/i.test(entry.text);
    return true;
  });

  els.processLogBox.innerHTML = "";
  const frag = document.createDocumentFragment();
  for (const entry of visible) {
    const div = document.createElement("div");
    let cls = "log-line";
    if (/\b(error|failed|traceback)\b/i.test(entry.text)) cls += " error";
    else if (/\b(warn|warning|oom)\b/i.test(entry.text)) cls += " warn";
    else if (entry.source === "ui") cls += " ui";
    else if (/^\[\s*\d+\.\d+%/.test(entry.text)) cls += " milestone";
    div.className = cls;
    div.textContent = entry.text;
    frag.appendChild(div);
  }
  els.processLogBox.appendChild(frag);
  if (els.logsCountPill) els.logsCountPill.textContent = String(state.logEntries.length);
  if (els.logsTabBadge) els.logsTabBadge.textContent = String(state.logEntries.length);
  if (els.autoScrollLogsToggle && els.autoScrollLogsToggle.checked) {
    els.processLogBox.scrollTop = els.processLogBox.scrollHeight;
  }
}

function appendLog(source, text) {
  if (!text) return;
  const line = source === "ui" ? `${formatTimeNow()}  [UI]    ${text}` : text;
  const last = state.logEntries[state.logEntries.length - 1];
  if (last && last.source === source && last.text === line) return;
  state.logEntries.push({ source, text: line });
  if (state.logEntries.length > 600) {
    state.logEntries.splice(0, state.logEntries.length - 600);
  }
  renderProcessLogs();
}

function setStatus(status, message, opts = {}) {
  const clsStatus = status || "";
  const pctRaw = opts.pct !== undefined
    ? Number(opts.pct)
    : (clsStatus === "done" ? 100 : (clsStatus === "idle" || !clsStatus ? 0 : null));
  const stage = opts.stage || (clsStatus ? clsStatus.toUpperCase() : "IDLE");
  const pctText = pctRaw !== null && Number.isFinite(pctRaw) ? `${Math.round(pctRaw)}%` : null;

  els.statusPill.className = `status-pill ${clsStatus}`;
  els.statusPill.textContent = pctText && clsStatus === "running"
    ? `${pctText} · ${message || stage}`
    : (message || status || "Idle");

  if (els.progressStageBadge) {
    els.progressStageBadge.className = `stage-badge ${clsStatus}`;
    els.progressStageBadge.textContent = stage;
  }
  if (els.progressMessage) {
    els.progressMessage.textContent = message || status || "Ready";
  }
  if (els.progressBarFill && pctRaw !== null && Number.isFinite(pctRaw)) {
    const clamped = Math.max(0, Math.min(100, pctRaw));
    els.progressBarFill.className = `progress-fill ${clsStatus}`;
    els.progressBarFill.style.width = `${clamped.toFixed(1)}%`;
    if (els.progressPctLabel) els.progressPctLabel.textContent = `${Math.round(clamped)}%`;
  }
  if (els.progressElapsedLabel && opts.elapsedS !== undefined) {
    els.progressElapsedLabel.textContent = `${Number(opts.elapsedS).toFixed(1)}s`;
  }
  updateStageStepper(clsStatus, stage, message || "");

  if (opts.log && message) {
    appendLog("ui", pctText ? `${stage} (${pctText}): ${message}` : `${stage}: ${message}`);
  }
}

function rgbCss(arr) {
  return `rgb(${arr[0]}, ${arr[1]}, ${arr[2]})`;
}

async function fetchJson(url, opts) {
  const resp = await fetch(url, opts);
  if (!resp.ok) {
    const errText = await resp.text();
    throw new Error(`${resp.status} ${errText}`);
  }
  return resp.json();
}

async function fetchJsonWithProgress(url, onProgress) {
  const resp = await fetch(url);
  if (!resp.ok) {
    const errText = await resp.text();
    throw new Error(`${resp.status} ${errText}`);
  }
  const total = Number(resp.headers.get("content-length") || 0);
  if (!resp.body || typeof resp.body.getReader !== "function") {
    return resp.json();
  }
  const reader = resp.body.getReader();
  const chunks = [];
  let loaded = 0;
  let lastPct = -10;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value) {
      chunks.push(value);
      loaded += value.byteLength;
      if (total > 0 && onProgress) {
        const pct = Math.min(99, (loaded / total) * 100);
        if (pct - lastPct >= 10 || pct >= 99) {
          lastPct = pct;
          onProgress(pct, loaded, total);
        }
      }
    }
  }
  const blob = new Blob(chunks);
  const text = await blob.text();
  return JSON.parse(text);
}

function uploadFormWithProgress(url, formData, onUploadProgress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", url);
    let lastLogged = -25;
    xhr.upload.onprogress = (ev) => {
      if (!ev.lengthComputable || !onUploadProgress) return;
      const pct = Math.min(100, (ev.loaded / ev.total) * 100);
      const shouldLog = pct - lastLogged >= 25 || pct >= 99.9;
      if (shouldLog) lastLogged = pct;
      onUploadProgress(pct, ev.loaded, ev.total, shouldLog);
    };
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          resolve(JSON.parse(xhr.responseText || "{}"));
        } catch {
          resolve({});
        }
      } else {
        reject(new Error(`${xhr.status} ${xhr.responseText || xhr.statusText}`));
      }
    };
    xhr.onerror = () => reject(new Error("Network error during upload."));
    xhr.send(formData);
  });
}

function renderClassFilters(histogram = {}) {
  els.classFilters.innerHTML = "";
  CLASS_NAMES.forEach((name, cid) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `class-pill ${state.classVisible[cid] ? "" : "off"}`;
    const cnt = histogram[name] || 0;
    btn.innerHTML = `
      <span style="display:flex;align-items:center;gap:5px;">
        <span class="class-dot" style="background:${rgbCss(CANONICAL_COLORS[cid])};"></span>
        <span>${name}</span>
      </span>
      <span style="font-family:var(--mono);color:var(--muted);">${cnt > 999 ? `${(cnt / 1000).toFixed(1)}k` : cnt}</span>
    `;
    btn.addEventListener("click", () => {
      state.classVisible[cid] = !state.classVisible[cid];
      viewer.setClassVisible(cid, state.classVisible[cid]);
      renderClassFilters(histogram);
    });
    els.classFilters.appendChild(btn);
  });
}

function renderModelList() {
  els.modelList.innerHTML = "";
  const byFamily = new Map();
  for (const entry of state.models) {
    const fam = entry.spec.family;
    if (!byFamily.has(fam)) byFamily.set(fam, []);
    byFamily.get(fam).push(entry);
  }

  for (const [family, entries] of byFamily.entries()) {
    const header = document.createElement("div");
    header.className = "model-group-label";
    header.textContent = FAMILY_LABELS[family] || family;
    els.modelList.appendChild(header);

    for (const entry of entries) {
      const s = entry.spec;
      const item = document.createElement("div");
      const isActive = s.model_id === state.activeModelId;
      item.className = `model-item ${isActive ? "active" : ""}`;

      const checked = state.selectedModelIds.has(s.model_id);
      const cacheTag = entry.available
        ? (entry.cached ? `<span class="tag ok">cached</span>` : `<span class="tag warn">auto-dl</span>`)
        : `<span class="tag err">missing pkg</span>`;

      item.innerHTML = `
        <div class="model-item-top">
          <label class="model-check-wrap">
            <input type="checkbox" ${checked ? "checked" : ""} ${entry.available ? "" : "disabled"} />
            <span>${s.display_name}</span>
          </label>
          <div class="badge-row">
            <span class="tag">${s.taxonomy}</span>
            ${cacheTag}
          </div>
        </div>
        <div class="model-desc">${s.description}</div>
      `;

      const cb = item.querySelector("input[type='checkbox']");
      cb.addEventListener("change", () => {
        if (cb.checked) state.selectedModelIds.add(s.model_id);
        else state.selectedModelIds.delete(s.model_id);
      });

      els.modelList.appendChild(item);
    }
  }
}

async function getPreview(projectId, modelId, onProgress) {
  const key = `${projectId}:${modelId}`;
  if (state.previews.has(key)) return state.previews.get(key);
  const url = `/projects/${encodeURIComponent(projectId)}/runs/${encodeURIComponent(modelId)}/preview`;
  const data = await fetchJsonWithProgress(url, onProgress);
  state.previews.set(key, data);
  return data;
}

async function activateModelRun(modelId, { resetCamera = false } = {}) {
  if (!state.activeProjectId || !modelId) return;
  state.activeModelId = modelId;
  renderRunSwitcher();
  renderModelList();
  try {
    setStatus("running", `Loading ${modelId} 3D preview...`, { stage: "Preview", pct: 25, log: true });
    const preview = await getPreview(state.activeProjectId, modelId, (dlPct, loaded, total) => {
      const mbLoaded = (loaded / (1024 * 1024)).toFixed(1);
      const mbTotal = (total / (1024 * 1024)).toFixed(1);
      setStatus("running", `Downloading ${modelId} preview (${mbLoaded}/${mbTotal} MB)...`, {
        stage: "Preview",
        pct: 25 + dlPct * 0.6,
      });
    });
    setStatus("running", `Uploading ${preview.points.count.toLocaleString()} points to WebGL...`, {
      stage: "WebGL",
      pct: 90,
    });
    viewer.setPreview(preview, { resetCamera });

    const tel = preview.telemetry || {};
    const qa = preview.qa || {};
    els.kpiModel.textContent = preview.model_id;
    els.kpiPerf.textContent = `${tel.elapsed_s ?? 0}s / ${tel.peak_vram_mb ?? 0}MB`;
    els.kpiWalls.textContent = `${(preview.walls || []).length} (${qa.dual_face_walls ?? 0} dual)`;
    els.kpiDoors.textContent = `${(preview.doors || []).length}`;
    els.kpiQaPass.textContent = `${qa.pass_within_2cm_pct ?? 0}%`;
    els.kpiRmse.textContent = `${qa.overall_rmse_cm ?? 0} cm`;
    els.canvasHud.textContent =
      `${preview.display_name} | ${preview.points.count.toLocaleString()} preview pts | ` +
      `Conf ${(Number(tel.mean_confidence || 1) * 100).toFixed(1)}% | Left-drag Orbit · Right-drag Pan · Wheel Zoom`;

    renderClassFilters(tel.canonical_histogram || {});
    setStatus("done", `Viewing ${preview.model_id}`, { stage: "Ready", pct: 100, log: true });
  } catch (err) {
    setStatus("failed", `Preview error: ${err.message}`, { stage: "Error", pct: 0, log: true });
  }
}

function renderRunSwitcher() {
  els.runSwitcher.innerHTML = "";
  const runs = (state.comparison && state.comparison.runs) || [];
  const doneRuns = runs.filter((r) => r.status === "done");
  for (const r of doneRuns) {
    const pill = document.createElement("button");
    pill.type = "button";
    pill.className = `run-pill ${r.model_id === state.activeModelId ? "active" : ""}`;
    pill.textContent = `${r.model_id} (${r.qa_pass_pct}%)`;
    pill.addEventListener("click", () => {
      activateModelRun(r.model_id, { resetCamera: !els.lockCamToggle.checked });
    });
    els.runSwitcher.appendChild(pill);
  }
}

function renderFloorPlanSvg(svgEl, preview, titleEl, metaEl) {
  svgEl.innerHTML = "";
  if (!preview) {
    titleEl.textContent = "Unavailable";
    metaEl.textContent = "";
    return;
  }
  const walls = preview.walls || [];
  const doors = preview.doors || [];
  const qa = preview.qa || {};
  titleEl.textContent = preview.display_name || preview.model_id;
  metaEl.textContent = `${walls.length} walls · ${doors.length} doors · ${qa.pass_within_2cm_pct ?? 0}% <=2cm · ${qa.overall_rmse_cm ?? 0}cm`;

  const bounds = preview.bounds || { min: [0, 0, 0], max: [10, 10, 3] };
  const pad = 1.0;
  const xMin = bounds.min[0] - pad;
  const yMin = bounds.min[1] - pad;
  const wSpan = Math.max(2, bounds.max[0] - bounds.min[0] + pad * 2);
  const hSpan = Math.max(2, bounds.max[1] - bounds.min[1] + pad * 2);
  const yTop = bounds.max[1] + pad;
  svgEl.setAttribute("viewBox", `${xMin} 0 ${wSpan} ${hSpan}`);
  svgEl.setAttribute("preserveAspectRatio", "xMidYMid meet");

  const NS = "http://www.w3.org/2000/svg";
  const colorMode = els.planColorSelect.value;

  // Grid lines
  for (let gx = Math.floor(bounds.min[0]); gx <= Math.ceil(bounds.max[0]); gx += 2) {
    const l = document.createElementNS(NS, "line");
    l.setAttribute("x1", gx); l.setAttribute("y1", 0);
    l.setAttribute("x2", gx); l.setAttribute("y2", hSpan);
    l.setAttribute("stroke", "#1e293b");
    l.setAttribute("stroke-width", "0.03");
    svgEl.appendChild(l);
  }
  for (let gy = Math.floor(bounds.min[1]); gy <= Math.ceil(bounds.max[1]); gy += 2) {
    const sy = yTop - gy;
    const l = document.createElementNS(NS, "line");
    l.setAttribute("x1", xMin); l.setAttribute("y1", sy);
    l.setAttribute("x2", xMin + wSpan); l.setAttribute("y2", sy);
    l.setAttribute("stroke", "#1e293b");
    l.setAttribute("stroke-width", "0.03");
    svgEl.appendChild(l);
  }

  for (const w of walls) {
    const y1 = yTop - w.start_xyz[1];
    const y2 = yTop - w.end_xyz[1];
    let stroke = "#22c55e";
    if (colorMode === "qa") {
      if (w.qa_pct_within_2cm < 70) stroke = "#ef4444";
      else if (w.qa_pct_within_2cm < 90) stroke = "#f59e0b";
    } else {
      stroke = w.thickness_source === "measured_dual_face" ? "#38bdf8" : "#f59e0b";
    }
    const line = document.createElementNS(NS, "line");
    line.setAttribute("x1", w.start_xyz[0]); line.setAttribute("y1", y1);
    line.setAttribute("x2", w.end_xyz[0]); line.setAttribute("y2", y2);
    line.setAttribute("stroke", stroke);
    line.setAttribute("stroke-width", String(Math.max(0.12, w.thickness)));
    line.setAttribute("stroke-linecap", "square");
    line.style.cursor = "pointer";
    line.addEventListener("mouseenter", () => {
      const len = Math.hypot(w.end_xyz[0] - w.start_xyz[0], w.end_xyz[1] - w.start_xyz[1]);
      els.wallInspectorText.textContent =
        `${preview.model_id} | ${w.wall_id}: len=${len.toFixed(2)}m, thick=${w.thickness.toFixed(3)}m ` +
        `(${w.thickness_source}), pass2cm=${w.qa_pct_within_2cm}%, rmse=${w.rmse_cm}cm`;
    });
    svgEl.appendChild(line);
  }

  for (const d of doors) {
    const cy = yTop - d.insertion_xyz[1];
    const dot = document.createElementNS(NS, "circle");
    dot.setAttribute("cx", d.insertion_xyz[0]);
    dot.setAttribute("cy", cy);
    dot.setAttribute("r", String(Math.max(0.22, d.width * 0.32)));
    dot.setAttribute("fill", "rgba(56,189,248,0.28)");
    dot.setAttribute("stroke", "#38bdf8");
    dot.setAttribute("stroke-width", "0.06");
    svgEl.appendChild(dot);
  }
}

async function refreshFloorPlans() {
  if (!state.activeProjectId) return;
  const aId = els.compareASelect.value;
  const bId = els.compareBSelect.value || aId;
  const prevA = aId ? await getPreview(state.activeProjectId, aId).catch(() => null) : null;
  const prevB = bId ? await getPreview(state.activeProjectId, bId).catch(() => null) : null;
  renderFloorPlanSvg(els.svgPlanA, prevA, els.planTitleA, els.planMetaA);
  renderFloorPlanSvg(els.svgPlanB, prevB, els.planTitleB, els.planMetaB);
}

function renderBenchmarkView() {
  const runs = (state.comparison && state.comparison.runs) || [];
  els.distBarsContainer.innerHTML = "";
  els.benchmarkTableBody.innerHTML = "";

  const doneRuns = runs.filter((r) => r.status === "done");
  const selectOptions = doneRuns.map((r) => `<option value="${r.model_id}">${r.display_name || r.model_id}</option>`).join("");
  const oldA = els.compareASelect.value;
  const oldB = els.compareBSelect.value;
  els.compareASelect.innerHTML = selectOptions;
  els.compareBSelect.innerHTML = selectOptions;
  if (doneRuns.length > 0) {
    els.compareASelect.value = doneRuns.some((r) => r.model_id === oldA) ? oldA : doneRuns[0].model_id;
    els.compareBSelect.value = doneRuns.some((r) => r.model_id === oldB)
      ? oldB
      : doneRuns[Math.min(1, doneRuns.length - 1)].model_id;
  }

  for (const r of runs) {
    const tr = document.createElement("tr");
    if (r.status !== "done") {
      tr.innerHTML = `
        <td><strong>${r.model_id}</strong></td>
        <td>${r.model_family || "-"}</td>
        <td>${r.taxonomy || "-"}</td>
        <td colspan="10" style="color:var(--error);">Failed: ${r.error || "Unknown error"}</td>
      `;
      els.benchmarkTableBody.appendChild(tr);
      continue;
    }

    const wallPct = Number(r.wall_pct || 0);
    const floorPct = Number(r.floor_pct || 0);
    const ceilPct = Number(r.ceiling_pct || 0);
    const doorPct = Number(r.door_pct || 0);
    const otherPct = Math.max(0, 100 - wallPct - floorPct - ceilPct - doorPct);

    const rowBar = document.createElement("div");
    rowBar.className = "dist-row";
    rowBar.innerHTML = `
      <span style="font-weight:600;">${r.model_id}</span>
      <div class="stacked-bar">
        <div style="width:${wallPct}%;background:#f59e0b;" title="Wall ${wallPct}%"></div>
        <div style="width:${floorPct}%;background:#94a3b8;" title="Floor ${floorPct}%"></div>
        <div style="width:${ceilPct}%;background:#60a5fa;" title="Ceiling ${ceilPct}%"></div>
        <div style="width:${doorPct}%;background:#22c55e;" title="Door ${doorPct}%"></div>
        <div style="width:${otherPct.toFixed(2)}%;background:#475569;" title="Furniture/Clutter"></div>
      </div>
      <span style="font-family:var(--mono);font-size:11px;color:var(--muted);">W ${wallPct}% / C ${ceilPct}%</span>
    `;
    els.distBarsContainer.appendChild(rowBar);

    const baseDl = `/projects/${encodeURIComponent(state.activeProjectId)}/runs/${encodeURIComponent(r.model_id)}/download`;
    tr.innerHTML = `
      <td><button class="btn btn-sm" data-view-model="${r.model_id}" type="button">${r.model_id}</button></td>
      <td>${r.model_family}</td>
      <td><span class="tag">${r.taxonomy}</span></td>
      <td style="font-family:var(--mono);">${r.elapsed_s}</td>
      <td style="font-family:var(--mono);">${r.peak_vram_mb}</td>
      <td style="font-family:var(--mono);">${(Number(r.mean_confidence || 1) * 100).toFixed(1)}%</td>
      <td style="font-family:var(--mono);">${wallPct}%</td>
      <td style="font-family:var(--mono);">${ceilPct}%</td>
      <td style="font-family:var(--mono);">${r.walls} (${r.dual_face_walls})</td>
      <td style="font-family:var(--mono);">${r.doors}</td>
      <td style="font-family:var(--mono);">${r.qa_pass_pct}%</td>
      <td style="font-family:var(--mono);">${r.qa_overall_rmse_cm}</td>
      <td>
        <div class="downloads-row">
          <a class="btn btn-sm" href="${baseDl}/output.ifc">IFC</a>
          <a class="btn btn-sm" href="${baseDl}/output.dxf">DXF</a>
          <a class="btn btn-sm" href="${baseDl}/classified.laz">LAZ</a>
          <a class="btn btn-sm" href="${baseDl}/revit_bim_payload.json">Revit</a>
        </div>
      </td>
    `;
    tr.querySelector("[data-view-model]").addEventListener("click", () => {
      document.querySelector('[data-tab="view3d"]').click();
      activateModelRun(r.model_id, { resetCamera: false });
    });
    els.benchmarkTableBody.appendChild(tr);
  }
}

async function loadProject(projectId) {
  if (!projectId) return;
  state.activeProjectId = projectId;
  state.previews.clear();
  try {
    setStatus("running", `Loading project ${projectId}...`, { stage: "Loading", pct: 15, log: true });
    const comp = await fetchJson(`/projects/${encodeURIComponent(projectId)}/comparison`);
    state.comparison = comp;
    renderBenchmarkView();

    // Load saved server logs when opening an existing historical project.
    if (state.serverLogCursor === 0) {
      try {
        const logRes = await fetchJson(`/projects/${encodeURIComponent(projectId)}/logs`);
        if (Array.isArray(logRes.logs) && logRes.logs.length > 0) {
          state.logEntries = state.logEntries.filter((e) => e.source !== "server");
          state.serverLogCursor = Number(logRes.total_logs || logRes.logs.length);
          for (const ln of logRes.logs) appendLog("server", ln);
        }
      } catch {
        // Optional log file may not exist on older runs.
      }
    }

    const firstDone = (comp.runs || []).find((r) => r.status === "done");
    if (firstDone) {
      await activateModelRun(firstDone.model_id, { resetCamera: true });
      await refreshFloorPlans();
    } else {
      setStatus("failed", `No completed runs in ${projectId}`, { stage: "Failed", pct: 0, log: true });
    }
  } catch (err) {
    setStatus("failed", err.message, { stage: "Error", pct: 0, log: true });
  }
}

function renderHardwareInfo(sysData) {
  const hw = sysData?.hardware;
  state.hardware = hw || null;
  state.hardwarePlans = sysData?.plans || {};
  if (!hw) return;

  if (els.hardwarePill) {
    if (hw.device_type === "cuda") {
      const cc = Array.isArray(hw.compute_capability) ? `SM ${hw.compute_capability[0]}.${hw.compute_capability[1]}` : "CUDA";
      els.hardwarePill.textContent = `GPU: ${hw.gpu_name} · ${hw.recommended_vram_cap_gb}/${hw.total_vram_gb} GB (${cc})`;
    } else if (hw.device_type === "mps") {
      els.hardwarePill.textContent = "GPU: Apple Silicon (MPS)";
    } else {
      els.hardwarePill.textContent = "Compute: CPU Mode";
    }
  }

  if (els.deviceSelect) {
    const prev = els.deviceSelect.value || "auto";
    const opts = ['<option value="auto">Auto (Best GPU)</option>'];
    for (const d of (hw.available_devices || [])) {
      opts.push(`<option value="${d.device_str}">${d.device_str}: ${d.name} (${d.free_vram_gb}/${d.total_vram_gb} GB)</option>`);
    }
    opts.push('<option value="cpu">CPU Only</option>');
    els.deviceSelect.innerHTML = opts.join("");
    if ([...els.deviceSelect.options].some((o) => o.value === prev)) {
      els.deviceSelect.value = prev;
    }
  }

  if (els.vramCapInput && hw.device_type === "cuda") {
    els.vramCapInput.placeholder = `${hw.recommended_vram_cap_gb} (Auto)`;
  }
}

async function refreshMetadata() {
  setStatus("running", "Refreshing models & project catalog...", { stage: "Sync", pct: 35, log: true });
  const [mData, sData, sysData] = await Promise.all([
    fetchJson("/api/models"),
    fetchJson("/api/samples"),
    fetchJson("/api/system").catch(() => null),
  ]);
  if (sysData) renderHardwareInfo(sysData);
  state.models = mData.models || [];
  state.samples = sData.samples || [];
  state.projects = sData.projects || [];

  renderModelList();
  els.sampleSelect.innerHTML = state.samples.length
    ? state.samples.map((s) => `<option value="${s.path}">${s.name} (${s.size_mb} MB)</option>`).join("")
    : `<option value="">No .e57 files found in sample/</option>`;

  const prevProj = els.projectSelect.value;
  els.projectSelect.innerHTML = state.projects.length
    ? state.projects.map((p) => `<option value="${p.project_id}">${p.project_id} (${p.mode})</option>`).join("")
    : `<option value="">None yet</option>`;

  if (state.projects.length > 0) {
    const target = state.activeProjectId && state.projects.some((p) => p.project_id === state.activeProjectId)
      ? state.activeProjectId
      : (prevProj && state.projects.some((p) => p.project_id === prevProj) ? prevProj : state.projects[0].project_id);
    els.projectSelect.value = target;
    if (!state.comparison || state.activeProjectId !== target) {
      await loadProject(target);
      return;
    }
  }
  setStatus("done", "Catalog up to date", { stage: "Ready", pct: 100, log: true });
}

function pollBenchmark(projectId) {
  if (state.pollTimer) clearInterval(state.pollTimer);
  state.serverLogCursor = 0;
  state.lastServerStatusKey = "";

  const pollOnce = async () => {
    try {
      const st = await fetchJson(
        `/projects/${encodeURIComponent(projectId)}/status?since=${state.serverLogCursor}`
      );
      if (Array.isArray(st.logs) && st.logs.length > 0) {
        const baseOffset = Number(st.log_offset || state.serverLogCursor);
        state.serverLogCursor = Math.max(state.serverLogCursor, baseOffset + st.logs.length);
        for (const ln of st.logs) appendLog("server", ln);
      }

      const pct = st.progress_pct !== undefined ? Number(st.progress_pct) : (st.status === "done" ? 100 : 0);
      const statusKey = `${st.status}|${st.stage}|${pct}|${st.message}`;
      if (statusKey !== state.lastServerStatusKey) {
        state.lastServerStatusKey = statusKey;
      }
      setStatus(st.status, st.message, {
        pct,
        stage: st.stage || st.status.toUpperCase(),
        elapsedS: st.elapsed_s,
      });

      if (st.status === "done" || st.status === "failed") {
        clearInterval(state.pollTimer);
        state.pollTimer = null;
        els.runBenchmarkBtn.disabled = false;
        appendLog("ui", st.status === "done" ? `Finished ${projectId}: ${st.message}` : `Failed ${projectId}: ${st.message}`);
        await refreshMetadata();
        if (st.status === "done") await loadProject(projectId);
      }
    } catch (err) {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
      els.runBenchmarkBtn.disabled = false;
      setStatus("failed", err.message, { stage: "Error", pct: 0, log: true });
    }
  };

  pollOnce();
  state.pollTimer = setInterval(pollOnce, 800);
}

els.runBenchmarkBtn.addEventListener("click", async () => {
  const models = [...state.selectedModelIds];
  if (models.length === 0) {
    setStatus("failed", "Select at least one segmentation model.", { stage: "Error", pct: 0, log: true });
    return;
  }
  const projectId = (els.projectIdInput.value || "BENCH-001").trim();
  const fd = new FormData();
  fd.append("model_ids", models.join(","));
  if (els.deviceSelect && els.deviceSelect.value && els.deviceSelect.value !== "auto") {
    fd.append("device", els.deviceSelect.value);
  }
  const vramVal = els.vramCapInput ? els.vramCapInput.value.trim() : "";
  if (vramVal) {
    fd.append("max_vram_gb", vramVal);
  }
  const file = els.e57FileInput.files[0];
  if (file) {
    fd.append("file", file);
  } else if (els.sampleSelect.value) {
    fd.append("sample_path", els.sampleSelect.value);
  } else {
    setStatus("failed", "Select a sample .e57 or choose a file.", { stage: "Error", pct: 0, log: true });
    return;
  }

  els.runBenchmarkBtn.disabled = true;
  state.logEntries = [];
  state.serverLogCursor = 0;
  renderProcessLogs();

  setStatus("running", `Submitting ${models.length} model(s) for ${projectId}...`, {
    stage: file ? "Upload" : "Queued",
    pct: 0,
    elapsedS: 0,
    log: true,
  });

  try {
    if (file) {
      await uploadFormWithProgress(`/projects/${encodeURIComponent(projectId)}/benchmark`, fd, (pct, loaded, total, shouldLog) => {
        const mbL = (loaded / (1024 * 1024)).toFixed(1);
        const mbT = (total / (1024 * 1024)).toFixed(1);
        setStatus("running", `Uploading ${file.name} (${mbL}/${mbT} MB)...`, {
          stage: "Upload",
          pct,
          log: shouldLog,
        });
      });
    } else {
      await fetchJson(`/projects/${encodeURIComponent(projectId)}/benchmark`, { method: "POST", body: fd });
    }
    state.activeProjectId = projectId;
    pollBenchmark(projectId);
  } catch (err) {
    els.runBenchmarkBtn.disabled = false;
    setStatus("failed", err.message, { stage: "Error", pct: 0, log: true });
  }
});

els.selectTrioBtn.addEventListener("click", () => {
  state.selectedModelIds = new Set(["sonata_scannet20", "ptv1_s3dis", "ransac_eigen_geom", "hybrid_ptv3_superpoint"]);
  renderModelList();
});

els.toggleAllClassesBtn.addEventListener("click", () => {
  const anyOff = state.classVisible.some((v) => !v);
  const nextVal = anyOff;
  state.classVisible.fill(nextVal);
  for (let i = 0; i < 13; i += 1) viewer.setClassVisible(i, nextVal);
  const activePrev = state.previews.get(`${state.activeProjectId}:${state.activeModelId}`);
  renderClassFilters(activePrev?.telemetry?.canonical_histogram || {});
});

els.projectSelect.addEventListener("change", () => {
  state.serverLogCursor = 0;
  loadProject(els.projectSelect.value);
});
els.refreshBtn.addEventListener("click", () => refreshMetadata());
els.e57FileInput.addEventListener("change", () => {
  const f = els.e57FileInput.files[0];
  els.uploadFileName.textContent = f ? `Selected: ${f.name}` : "Or drop / select custom .e57 file...";
});

els.colorModeSelect.addEventListener("change", () => viewer.setColorMode(els.colorModeSelect.value));
els.pointSizeInput.addEventListener("input", () => viewer.setPointSize(Number(els.pointSizeInput.value)));
els.overlayToggle.addEventListener("change", () => viewer.setShowOverlay(els.overlayToggle.checked));
document.querySelectorAll("[data-cam]").forEach((btn) => {
  btn.addEventListener("click", () => viewer.resetCamera(btn.dataset.cam));
});

els.compareASelect.addEventListener("change", refreshFloorPlans);
els.compareBSelect.addEventListener("change", refreshFloorPlans);
els.planColorSelect.addEventListener("change", refreshFloorPlans);

function switchTab(tabName) {
  document.querySelectorAll(".tab-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === tabName);
  });
  document.querySelectorAll(".tab-panel").forEach((p) => {
    p.classList.toggle("active", p.id === `tab-${tabName}`);
  });
  if (tabName === "view3d") viewer.draw();
  if (tabName === "floorplan") refreshFloorPlans();
  if (tabName === "logs") renderProcessLogs();
}

document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => switchTab(btn.dataset.tab));
});

if (els.openLogsBtn) {
  els.openLogsBtn.addEventListener("click", () => switchTab("logs"));
}
if (els.logSourceFilter) {
  els.logSourceFilter.addEventListener("change", renderProcessLogs);
}
if (els.clearLogsBtn) {
  els.clearLogsBtn.addEventListener("click", () => {
    state.logEntries = [];
    renderProcessLogs();
  });
}
if (els.copyLogsBtn) {
  els.copyLogsBtn.addEventListener("click", async () => {
    const txt = state.logEntries.map((e) => e.text).join("\n");
    if (navigator.clipboard && txt) {
      await navigator.clipboard.writeText(txt);
      appendLog("ui", `Copied ${state.logEntries.length} log line(s) to clipboard.`);
    }
  });
}

renderClassFilters({});
renderProcessLogs();
refreshMetadata().catch((err) => setStatus("failed", err.message, { stage: "Error", pct: 0, log: true }));
