const SLIDER_GROUPS = {
  cryo: [
    { key: "glacier_thickness_m", label: "Ice Thickness (m)", min: 50, max: 600, step: 1 },
    { key: "ice_velocity_m_day", label: "Ice Velocity (m/day)", min: 0.1, max: 15, step: 0.1 },
    { key: "days_since_last_event", label: "Days Since Calving", min: 1, max: 365, step: 1 },
    { key: "snowfall_mm", label: "Snowfall (mm)", min: 0, max: 80, step: 0.5 },
    { key: "rainfall_mm", label: "Rainfall (mm)", min: 0, max: 60, step: 0.5 },
  ],
  atmo: [
    { key: "temperature_c", label: "Air Temp (°C)", min: -40, max: 15, step: 0.5 },
    { key: "ocean_temp_c", label: "Ocean Temp (°C)", min: -2, max: 15, step: 0.2 },
    { key: "humidity_pct", label: "Humidity (%)", min: 40, max: 100, step: 1 },
    { key: "wind_speed_kmh", label: "Wind Speed (km/h)", min: 0, max: 120, step: 1 },
    { key: "air_pressure_hpa", label: "Air Pressure (hPa)", min: 970, max: 1040, step: 1 },
  ],
};

const state = {
  sectors: [],
  activeSector: null,
  features: {},
  prediction: null,
  forecast: null,
  modelMeta: null,
  events: [],
  activeCtrlTab: "cryo",
  thermalSweep: true,
  wireframe: true,
  autoMonitor: true,
  isolated: false,
  prioritySector: false,
  seismicPulseTime: -10.0,
  batchCsvText: "",
  cam: { yaw: -0.32, pitch: 0.44, zoom: 1.05, dragging: false, lastX: 0, lastY: 0 },
};

let predictTimer = null;

function showToast(msg) {
  const el = document.getElementById("toastBox");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(el._t);
  el._t = setTimeout(() => el.classList.add("hidden"), 2800);
}

async function initApp() {
  const res = await fetch("/api/state");
  const data = await res.json();
  state.sectors = data.sectors;
  state.activeSector = data.active_sector;
  state.features = { ...data.active_sector.baseline_features };
  state.prediction = data.prediction;
  state.forecast = data.forecast;
  state.modelMeta = data.model_meta;
  state.events = data.events;

  populateSectorSelect();
  renderSliders();
  renderAllUI();
  initTerrainRenderer();
  bindEvents();
  startAutoMonitorLoop();
}

function populateSectorSelect() {
  const sel = document.getElementById("sectorSelect");
  sel.innerHTML = state.sectors
    .map((s) => `<option value="${s.id}">${s.name} · ${s.sector}</option>`)
    .join("");
  sel.value = state.activeSector.id;
}

function renderSliders() {
  const container = document.getElementById("slidersPanel");
  const defs = SLIDER_GROUPS[state.activeCtrlTab];
  container.innerHTML = defs
    .map((d) => {
      const val = state.features[d.key] ?? d.min;
      return `
        <div class="slider-item">
          <div class="slider-head">
            <span>${d.label}</span>
            <strong id="val-${d.key}">${Number(val).toFixed(d.step < 1 ? 1 : 0)}</strong>
          </div>
          <input type="range" class="tac-range" data-key="${d.key}" min="${d.min}" max="${d.max}" step="${d.step}" value="${val}" />
        </div>
      `;
    })
    .join("");

  container.querySelectorAll(".tac-range").forEach((inp) => {
    inp.addEventListener("input", (e) => {
      const k = e.target.dataset.key;
      const v = parseFloat(e.target.value);
      state.features[k] = v;
      const lbl = document.getElementById(`val-${k}`);
      if (lbl) lbl.textContent = v.toFixed(parseFloat(e.target.step) < 1 ? 1 : 0);
      schedulePrediction();
    });
  });
}

function schedulePrediction() {
  clearTimeout(predictTimer);
  predictTimer = setTimeout(runLivePrediction, 60);
}

async function runLivePrediction() {
  const res = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ features: state.features }),
  });
  state.prediction = await res.json();
  renderAllUI();
  runForecastUpdate();
}

async function runForecastUpdate() {
  const scenario = document.getElementById("forecastScenario").value;
  const res = await fetch("/api/forecast", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ features: state.features, scenario }),
  });
  state.forecast = await res.json();
  renderForecast();
}

function riskColor(level) {
  if (level === "HIGH") return "#ef4444";
  if (level === "MEDIUM") return "#f59e0b";
  return "#22c55e";
}

function titleCaseRisk(level) {
  if (level === "HIGH") return "High";
  if (level === "MEDIUM") return "Medium";
  return "Low";
}

function renderAllUI() {
  const s = state.activeSector;
  const p = state.prediction;
  if (!s || !p) return;

  const col = riskColor(p.risk_level);
  const activeSensors = s.sensors.filter((n) => n.status !== "OFF").length;
  document.getElementById("devicesCount").textContent = `${activeSensors} Active / ${s.sensors.length} Total`;
  document.getElementById("activeRegionLabel").textContent = s.region;

  // HUD Overlays
  document.getElementById("hudBannerSector").textContent = `${s.name} (${s.sector})`;
  document.getElementById("hudBannerMsg").textContent =
    p.risk_level === "HIGH"
      ? `Critical Fracture Stress · ${p.calving_probability}%`
      : `Calving Risk Index · ${p.calving_probability}%`;
  const dot = document.getElementById("hudBannerDot");
  dot.style.background = col;
  dot.style.boxShadow = `0 0 8px ${col}`;

  document.getElementById("reticleProb").textContent = `${Math.round(p.calving_probability)}%`;
  const rLbl = document.getElementById("reticleRisk");
  rLbl.textContent = p.risk_level;
  rLbl.style.color = col;
  const reticle = document.getElementById("targetReticle");
  reticle.style.borderColor = `${col}cc`;
  reticle.style.boxShadow = `0 0 28px ${col}40`;

  // KPIs
  const mainRisk = document.getElementById("mainRiskLabel");
  mainRisk.textContent = titleCaseRisk(p.risk_level);
  mainRisk.style.color = col;
  document.getElementById("mainRiskProb").textContent = `${p.calving_probability}%`;
  document.getElementById("volumeEstimate").textContent = `Est. Volume: ${p.estimated_volume_m3.toLocaleString()} m³`;

  const threatIcon = document.getElementById("threatIconBox");
  if (threatIcon) {
    threatIcon.style.color = col;
    threatIcon.style.borderColor = `${col}45`;
    threatIcon.style.background = `${col}1e`;
  }

  const statusEl = document.getElementById("systemStatusLabel");
  statusEl.textContent = state.isolated ? "Isolated" : (p.risk_level === "HIGH" ? "Alerting" : "Ready");
  statusEl.style.color = p.risk_level === "HIGH" ? "#f97316" : "#22c55e";
  document.getElementById("tsunamiHazard").textContent = `Tsunami Hazard: ${p.tsunami_hazard}`;

  // Station Cards
  const stGrid = document.getElementById("stationGrid");
  stGrid.innerHTML = s.sensors
    .slice(0, 2)
    .map((st) => {
      const bars = [35, 55, 75, 95]
        .map((th, i) => {
          const active = st.signal >= th;
          return `<div class="sig-bar" style="height:${4 + i * 2}px; opacity:${active ? 1 : 0.2}"></div>`;
        })
        .join("");
      const stCol = st.status === "CRIT" ? "#ef4444" : st.status === "WARN" ? "#f59e0b" : "#22c55e";
      return `
        <div class="station-card">
          <div class="station-top">
            <span>${st.id} · ${st.name.split(" ").slice(0, 2).join(" ")}</span>
            <span class="mono-num" style="color:${stCol}; font-size:10px;">${st.status}</span>
          </div>
          <div class="station-meta">
            <span class="mono-num">Freq: ${st.freq_ghz}</span>
            <div class="sig-bars">${bars}</div>
          </div>
        </div>
      `;
    })
    .join("");

  // Sensor Ring Dock
  const dock = document.getElementById("sensorDock");
  dock.innerHTML =
    s.sensors
      .map(
        (n, idx) => `
      <button class="sensor-node ${n.status}" data-sidx="${idx}" title="${n.name} (${n.status}) — Click to cycle">
        <span>${n.id.slice(-2)}</span>
        <span class="sensor-tag">${n.status}</span>
      </button>
    `
      )
      .join("") +
    `<button class="sensor-node" id="btnCycleSensors" title="Calibrate All Sensors">+</button>`;

  dock.querySelectorAll("[data-sidx]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = parseInt(btn.dataset.sidx, 10);
      const order = ["ON", "WARN", "CRIT", "OFF"];
      const cur = s.sensors[idx].status;
      s.sensors[idx].status = order[(order.indexOf(cur) + 1) % order.length];
      renderAllUI();
      showToast(`${s.sensors[idx].name} set to ${s.sensors[idx].status}`);
    });
  });

  const calBtn = document.getElementById("btnCycleSensors");
  if (calBtn) {
    calBtn.addEventListener("click", () => {
      s.sensors.forEach((n) => (n.status = "ON"));
      renderAllUI();
      showToast("All 5 glacier sensors calibrated & online.");
    });
  }

  // XAI Drivers
  const xaiList = document.getElementById("xaiList");
  xaiList.innerHTML = p.xai_drivers
    .slice(0, 7)
    .map((d) => {
      const width = Math.min(100, Math.abs(d.impact_pct) * 3.2);
      const barCol = d.impact_pct > 0 ? "#ef4444" : "#22c55e";
      const sign = d.impact_pct > 0 ? "+" : "";
      return `
        <div class="xai-row">
          <span>${d.label}</span>
          <div class="xai-bar-wrap">
            <div class="xai-bar-fill" style="width:${width}%; background:${barCol}"></div>
          </div>
          <strong class="mono-num" style="text-align:right; color:${barCol}">${sign}${d.impact_pct}%</strong>
        </div>
      `;
    })
    .join("");

  renderForecast();
  renderEventsDrawer();
}

function renderForecast() {
  if (!state.forecast) return;
  const f = state.forecast;
  const ttc = document.getElementById("ttcBadge");
  ttc.textContent =
    f.time_to_critical_days === null
      ? "Stable (>7 days)"
      : f.time_to_critical_days === 0
      ? "Critical now"
      : `Critical in ${f.time_to_critical_days} days`;

  const bars = document.getElementById("forecastBars");
  bars.innerHTML = f.forecast
    .map((d) => {
      const c = riskColor(d.risk_level);
      const h = Math.max(10, Math.round(d.probability * 0.92));
      return `
        <div class="f-col">
          <span class="f-val" style="color:${c}">${Math.round(d.probability)}%</span>
          <div class="f-bar" style="height:${h}%; background:linear-gradient(180deg, ${c}, ${c}38)"></div>
          <span class="f-lbl">${d.day === 0 ? "Now" : "+" + d.day + "d"}</span>
        </div>
      `;
    })
    .join("");
}

function renderEventsDrawer() {
  const unread = state.events.filter((e) => !e.acknowledged).length;
  const badge = document.getElementById("alertBadge");
  badge.textContent = unread;
  badge.style.display = unread > 0 ? "grid" : "none";

  const list = document.getElementById("eventsList");
  list.innerHTML = state.events
    .map(
      (e) => `
      <div class="event-card ${e.severity}">
        <div style="display:flex; justify-content:space-between; font-size:10px; color:var(--text-muted); margin-bottom:3px;">
          <span>${e.sector}</span>
          <span class="mono-num">${e.timestamp}</span>
        </div>
        <strong>${e.title}</strong>
        <div style="color:var(--text-muted); margin-top:2px;">${e.detail}</div>
      </div>
    `
    )
    .join("");
}

function bindEvents() {
  document.getElementById("sectorSelect").addEventListener("change", (e) => {
    const chosen = state.sectors.find((s) => s.id === e.target.value);
    if (!chosen) return;
    state.activeSector = chosen;
    state.features = { ...chosen.baseline_features };
    renderSliders();
    runLivePrediction();
    showToast(`Switched telemetry to ${chosen.name}`);
  });

  document.querySelectorAll("[data-lefttab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-lefttab]").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".left-tab-pane").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(`pane-${btn.dataset.lefttab}`).classList.add("active");
    });
  });

  document.querySelectorAll("[data-ctrl]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-ctrl]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.activeCtrlTab = btn.dataset.ctrl;
      renderSliders();
    });
  });

  document.getElementById("forecastScenario").addEventListener("change", runForecastUpdate);

  const toggleThermal = () => {
    state.thermalSweep = !state.thermalSweep;
    document.getElementById("railThermal").classList.toggle("active", state.thermalSweep);
    document.getElementById("tacThermalSweep").classList.toggle("active", state.thermalSweep);
  };
  document.getElementById("railThermal").addEventListener("click", toggleThermal);
  document.getElementById("tacThermalSweep").addEventListener("click", toggleThermal);

  document.getElementById("railWireframe").addEventListener("click", (e) => {
    state.wireframe = !state.wireframe;
    e.currentTarget.classList.toggle("active", state.wireframe);
  });

  document.getElementById("railXai").addEventListener("click", () => {
    document.querySelector('[data-lefttab="xai"]').click();
  });

  const openForecastTab = () => document.querySelector('[data-lefttab="forecast"]').click();
  document.getElementById("railForecast").addEventListener("click", openForecastTab);
  document.getElementById("tacForecastSim").addEventListener("click", openForecastTab);

  document.getElementById("railResetCam").addEventListener("click", () => {
    state.cam = { ...state.cam, yaw: -0.32, pitch: 0.44, zoom: 1.05 };
    showToast("Terrain camera reset.");
  });

  document.getElementById("tacAutoMonitor").addEventListener("click", (e) => {
    state.autoMonitor = !state.autoMonitor;
    e.currentTarget.classList.toggle("active", state.autoMonitor);
    showToast(state.autoMonitor ? "Autonomous telemetry enabled." : "Auto Monitor paused.");
  });

  const triggerSeismic = async () => {
    state.seismicPulseTime = performance.now() * 0.001;
    showToast("Acoustic & seismic fracture pulse dispatched across terminus.");
    await logEvent(
      "MEDIUM",
      "Seismic Burst Scan Executed",
      `Active acoustic sweep completed at ${state.activeSector.name} (${state.prediction.calving_probability}% risk).`
    );
  };
  document.getElementById("btnSeismicPulse").addEventListener("click", triggerSeismic);
  document.getElementById("tacSeismicBurst").addEventListener("click", triggerSeismic);

  document.getElementById("btnMarkPriority").addEventListener("click", async () => {
    state.prioritySector = !state.prioritySector;
    showToast(`${state.activeSector.name} marked as priority watch.`);
    await logEvent("HIGH", "Sector Marked Priority", `Operator elevated ${state.activeSector.name} to continuous watch.`);
  });

  document.getElementById("btnIsolateSector").addEventListener("click", () => {
    state.isolated = !state.isolated;
    renderAllUI();
    showToast(state.isolated ? "Maritime exclusion zone activated." : "Sector isolation cleared.");
  });

  document.getElementById("btnIssueAlert").addEventListener("click", async () => {
    await logEvent(
      state.prediction.risk_level,
      `Calving Advisory Issued (${state.prediction.calving_probability}%)`,
      `Tsunami hazard: ${state.prediction.tsunami_hazard}. Est. volume ${state.prediction.estimated_volume_m3.toLocaleString()} m³.`
    );
    showToast("Early-warning calving alert logged & broadcast.");
  });

  document.getElementById("tacLiveWeather").addEventListener("click", async () => {
    const city = document.getElementById("weatherCityInput").value.trim();
    showToast("Syncing live atmospheric telemetry...");
    const res = await fetch("/api/weather", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sector_id: state.activeSector.id, city }),
    });
    const data = await res.json();
    if (!data.ok) {
      showToast(`Weather error: ${data.error}`);
      return;
    }
    const w = data.weather;
    state.features.temperature_c = w.temperature_c;
    state.features.humidity_pct = w.humidity_pct;
    state.features.wind_speed_kmh = w.wind_speed_kmh;
    state.features.air_pressure_hpa = w.air_pressure_hpa;
    state.features.rainfall_mm = w.rainfall_mm;
    state.features.snowfall_mm = w.snowfall_mm;
    document.getElementById("weatherSyncInfo").textContent = `Synced: ${w.source}`;
    renderSliders();
    await runLivePrediction();
    await refreshEvents();
    showToast(`Live weather applied (${w.temperature_c}°C, ${w.condition})`);
  });

  document.getElementById("tacExportReport").addEventListener("click", async () => {
    const res = await fetch("/api/report", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sector_id: state.activeSector.id, features: state.features }),
    });
    const text = await res.text();
    downloadFile(`glaciersentry_${state.activeSector.id}_report.md`, text, "text/markdown");
    showToast("Cryospheric briefing report downloaded.");
  });

  document.getElementById("btnAlertsDrawer").addEventListener("click", () => {
    document.getElementById("alertsDrawer").classList.toggle("hidden");
  });

  document.getElementById("btnAckAll").addEventListener("click", async () => {
    const res = await fetch("/api/events", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: "ack_all" }),
    });
    const data = await res.json();
    state.events = data.events;
    renderEventsDrawer();
  });

  document.getElementById("btnViewActions").addEventListener("click", () => {
    const p = state.prediction;
    const body = document.getElementById("actionsModalBody");
    body.innerHTML =
      p.mitigation_actions
        .map(
          (a) => `
        <div class="mit-card">
          <strong>[${a.priority}] ${a.title}</strong>
          <div class="muted">${a.detail}</div>
        </div>
      `
        )
        .join("") +
      `<div class="mit-card">
        <strong>Engineered Cryospheric Indicators</strong>
        <div class="muted">Melt Index: ${p.engineered_metrics.melt_index} · Submarine Stress: ${p.engineered_metrics.thermal_ocean_stress} · Hydro-Fracture: ${p.engineered_metrics.hydro_fracture_risk} · Overhang Strain: ${p.engineered_metrics.overhang_strain}</div>
      </div>`;
    document.getElementById("actionsModal").classList.remove("hidden");
  });

  document.getElementById("btnModelLab").addEventListener("click", () => {
    const m = state.modelMeta;
    const rows = (m.benchmarks || [])
      .map(
        (b) => `
      <tr>
        <td><strong>${b.model}</strong></td>
        <td class="mono-num">${(b.test_accuracy * 100).toFixed(2)}%</td>
        <td class="mono-num">${(b.macro_f1 * 100).toFixed(2)}%</td>
        <td class="mono-num">${b.roc_auc.toFixed(4)}</td>
        <td class="mono-num">${(b.cv_5fold_accuracy * 100).toFixed(2)}%</td>
      </tr>
    `
      )
      .join("");
    document.getElementById("modelModalBody").innerHTML = `
      <div class="muted">Active Production Model: <strong style="color:var(--text-main)">${m.active_model}</strong> · Training Samples: <strong class="mono-num">${m.dataset_samples}</strong></div>
      <table class="bench-table">
        <thead><tr><th>Model</th><th>Test Acc</th><th>Macro F1</th><th>ROC-AUC</th><th>5-Fold CV</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>
      <div class="diag-imgs">
        <img src="/assets/confusion_matrix.png" alt="Confusion Matrix" />
        <img src="/assets/feature_importance.png" alt="Feature Importance" />
      </div>
    `;
    document.getElementById("modelModal").classList.remove("hidden");
  });

  document.getElementById("btnBatchModal").addEventListener("click", () => {
    document.getElementById("batchModal").classList.remove("hidden");
  });

  document.getElementById("btnRunBatch").addEventListener("click", async () => {
    const inp = document.getElementById("batchFileInput");
    if (!inp.files.length) {
      showToast("Select a CSV file first.");
      return;
    }
    const fd = new FormData();
    fd.append("file", inp.files[0]);
    const res = await fetch("/api/batch", { method: "POST", body: fd });
    const data = await res.json();
    if (!data.ok) {
      document.getElementById("batchResultsArea").innerHTML = `<div class="mit-card" style="color:var(--red)">${data.error}</div>`;
      return;
    }
    state.batchCsvText = data.csv_text;
    document.getElementById("btnDownloadBatch").classList.remove("hidden");
    const previewRows = data.records
      .slice(0, 12)
      .map(
        (r) => `
      <tr>
        <td class="mono-num">${r.temperature_c}°C</td>
        <td class="mono-num">${r.glacier_thickness_m}m</td>
        <td class="mono-num">${r.ice_velocity_m_day}</td>
        <td class="mono-num">${r.ocean_temp_c}°C</td>
        <td style="color:${riskColor(r.predicted_risk)}; font-weight:600">${r.predicted_risk}</td>
        <td class="mono-num">${r.calving_probability_pct}%</td>
      </tr>
    `
      )
      .join("");
    document.getElementById("batchResultsArea").innerHTML = `
      <div class="mit-card">
        <strong>Batch Summary (${data.total_rows} rows)</strong>
        <div class="muted">LOW: ${data.counts.LOW} · MEDIUM: ${data.counts.MEDIUM} · HIGH: ${data.counts.HIGH} · Avg Probability: ${data.avg_probability}% · Peak: ${data.max_probability}%</div>
      </div>
      <table class="bench-table">
        <thead><tr><th>Temp</th><th>Thickness</th><th>Velocity</th><th>Ocean</th><th>Risk</th><th>Prob</th></tr></thead>
        <tbody>${previewRows}</tbody>
      </table>
    `;
  });

  document.getElementById("btnDownloadBatch").addEventListener("click", () => {
    if (state.batchCsvText) {
      downloadFile("glacier_batch_predictions.csv", state.batchCsvText, "text/csv");
    }
  });

  document.querySelectorAll("[data-close]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.getElementById(btn.dataset.close).classList.add("hidden");
    });
  });
}

async function logEvent(severity, title, detail) {
  const res = await fetch("/api/events", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      sector: `${state.activeSector.name} (${state.activeSector.sector})`,
      severity,
      title,
      detail,
    }),
  });
  const data = await res.json();
  state.events = data.events;
  renderEventsDrawer();
}

async function refreshEvents() {
  const res = await fetch("/api/events");
  const data = await res.json();
  state.events = data.events;
  renderEventsDrawer();
}

function downloadFile(filename, content, mime) {
  const blob = new Blob([content], { type: mime });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
  URL.revokeObjectURL(a.href);
}

function startAutoMonitorLoop() {
  setInterval(() => {
    if (!state.autoMonitor) return;
    if (document.getElementById("systemModeSelect").value !== "Auto") return;
    const delta = (Math.random() - 0.5) * 0.05;
    state.features.ice_velocity_m_day = Math.max(0.1, Math.min(15, +(state.features.ice_velocity_m_day + delta).toFixed(2)));
    const lbl = document.getElementById("val-ice_velocity_m_day");
    if (lbl) lbl.textContent = state.features.ice_velocity_m_day.toFixed(1);
  }, 3800);
}

/* ==========================================================================
   High-Resolution WebGL 3D Ridged-Multifractal Alpine Glacier DEM Renderer
   ========================================================================== */
function initTerrainRenderer() {
  const canvas = document.getElementById("terrainCanvas");

  canvas.addEventListener("mousedown", (e) => {
    state.cam.dragging = true;
    state.cam.lastX = e.clientX;
    state.cam.lastY = e.clientY;
  });
  window.addEventListener("mouseup", () => (state.cam.dragging = false));
  window.addEventListener("mousemove", (e) => {
    if (!state.cam.dragging) return;
    const dx = e.clientX - state.cam.lastX;
    const dy = e.clientY - state.cam.lastY;
    state.cam.yaw += dx * 0.0045;
    state.cam.pitch = Math.max(0.24, Math.min(0.88, state.cam.pitch + dy * 0.0038));
    state.cam.lastX = e.clientX;
    state.cam.lastY = e.clientY;
  });
  canvas.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      state.cam.zoom = Math.max(0.75, Math.min(1.55, state.cam.zoom - e.deltaY * 0.0007));
    },
    { passive: false }
  );

  const gl = canvas.getContext("webgl", { antialias: true, alpha: false });
  if (!gl) {
    initCanvas2DFallback(canvas);
    return;
  }

  const VS = `
    attribute vec2 aGridPos;
    uniform float uTime;
    uniform float uSeed;
    uniform float uAspect;
    uniform float uYaw;
    uniform float uPitch;
    uniform float uZoom;
    uniform float uRisk;

    varying vec2 vUv;
    varying vec3 vWorldPos;
    varying vec3 vNormal;
    varying float vElev;
    varying float vStream;

    float hash(vec2 p) {
      p = fract(p * vec2(123.34, 456.21));
      p += dot(p, p + 45.32);
      return fract(p.x * p.y);
    }

    float noise(vec2 p) {
      vec2 i = floor(p);
      vec2 f = fract(p);
      vec2 u = f * f * (3.0 - 2.0 * f);
      return mix(
        mix(hash(i + vec2(0.0, 0.0)), hash(i + vec2(1.0, 0.0)), u.x),
        mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), u.x),
        u.y
      );
    }

    float ridgedFbm(vec2 p) {
      float sum = 0.0;
      float amp = 0.55;
      float freq = 1.0;
      mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
      for (int i = 0; i < 5; i++) {
        float n = 1.0 - abs(noise(p * freq) * 2.0 - 1.0);
        n = n * n;
        sum += n * amp;
        p = rot * p;
        freq *= 2.08;
        amp *= 0.48;
      }
      return sum;
    }

    float terrainHeight(vec2 p, out float streamMask) {
      vec2 sp = p * 1.45 + vec2(uSeed * 0.13, uSeed * 0.07);
      float ridge = ridgedFbm(sp);

      // Dramatic central alpine massif + secondary flanking ridges
      float mainPeak = exp(-dot(p - vec2(-0.04, -0.14), p - vec2(-0.04, -0.14)) * 3.8) * 1.15;
      float leftSpur = exp(-dot(p - vec2(-0.58, 0.16), p - vec2(-0.58, 0.16)) * 3.2) * 0.68;
      float rightRidge = exp(-dot(p - vec2(0.62, -0.18), p - vec2(0.62, -0.18)) * 3.5) * 0.58;

      // Winding glacial meltwater canyon on the right valley
      float riverCenter = 0.28 + 0.14 * sin(p.y * 3.6 + 0.5) - 0.12 * p.y;
      float distRiver = abs(p.x - riverCenter);
      float canyon = exp(-distRiver * distRiver * 42.0) * 0.26 * smoothstep(-0.7, 0.8, p.y);
      streamMask = exp(-distRiver * distRiver * 165.0) * smoothstep(-0.55, 0.85, p.y);

      float h = (mainPeak + leftSpur + rightRidge) * (0.62 + 0.68 * ridge) + ridge * 0.28 - canyon - 0.22;
      return h;
    }

    void main() {
      vUv = aGridPos;
      float streamM = 0.0;
      float h = terrainHeight(aGridPos, streamM);
      vElev = h;
      vStream = streamM;

      float eps = 0.014;
      float sDummy = 0.0;
      float hx = terrainHeight(aGridPos + vec2(eps, 0.0), sDummy);
      float hz = terrainHeight(aGridPos + vec2(0.0, eps), sDummy);
      vec3 norm = normalize(vec3(h - hx, eps * 1.35, h - hz));
      vNormal = norm;

      vec3 world = vec3(aGridPos.x * 2.15, h * 0.92, aGridPos.y * 1.75);
      vWorldPos = world;

      // Orbit camera transform
      float cy = cos(uYaw);
      float sy = sin(uYaw);
      float cp = cos(uPitch);
      float sp = sin(uPitch);

      vec3 r1 = vec3(world.x * cy - world.z * sy, world.y, world.x * sy + world.z * cy);
      vec3 r2 = vec3(r1.x, r1.y * cp - r1.z * sp, r1.y * sp + r1.z * cp);

      r2.z += 2.65 / uZoom;
      r2.y -= 0.08;

      float fov = 1.65;
      float xClip = (r2.x * fov) / (r2.z * uAspect);
      float yClip = (r2.y * fov) / r2.z;
      float zClip = clamp((r2.z - 0.2) / 6.0, 0.0, 1.0) * 2.0 - 1.0;

      gl_Position = vec4(xClip, yClip, zClip, 1.0);
    }
  `;

  const FS = `
    precision highp float;
    uniform float uTime;
    uniform float uThermal;
    uniform float uContours;
    uniform float uRisk;
    uniform float uPulseAge;

    varying vec2 vUv;
    varying vec3 vWorldPos;
    varying vec3 vNormal;
    varying float vElev;
    varying float vStream;

    float hash(vec2 p) {
      return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
    }

    float noise(vec2 p) {
      vec2 i = floor(p);
      vec2 f = fract(p);
      vec2 u = f * f * (3.0 - 2.0 * f);
      return mix(
        mix(hash(i), hash(i + vec2(1.0, 0.0)), u.x),
        mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), u.x),
        u.y
      );
    }

    void main() {
      // Micro-detail normal perturbation for realistic rock & crevasse texture
      float micro1 = noise(vUv * 42.0);
      float micro2 = noise(vUv * 96.0);
      vec3 N = normalize(vNormal + vec3((micro1 - 0.5) * 0.18, 0.0, (micro2 - 0.5) * 0.18));

      vec3 keyDir = normalize(vec3(0.55, 0.72, 0.42));
      vec3 rimDir = normalize(vec3(-0.7, 0.35, -0.6));
      float diff = max(dot(N, keyDir), 0.0);
      float rim = pow(max(dot(N, rimDir), 0.0), 2.5) * 0.35;

      // Base alpine rock & snow-capped ridges
      vec3 basalt = vec3(0.06, 0.08, 0.10);
      vec3 iceSlate = vec3(0.14, 0.22, 0.26);
      vec3 snowCap = vec3(0.68, 0.78, 0.85);

      float slope = 1.0 - max(N.y, 0.0);
      float snowMask = smoothstep(0.28, 0.62, vElev) * (1.0 - smoothstep(0.25, 0.65, slope));
      vec3 col = mix(basalt, iceSlate, clamp(vElev * 1.1 + 0.2, 0.0, 1.0));
      col = mix(col, snowCap, snowMask * 0.82);

      // Right-flank deep emerald valley & luminous meltwater stream (matches reference UI)
      float rightValley = smoothstep(-0.05, 0.65, vUv.x) * (1.0 - smoothstep(0.35, 0.75, vElev));
      vec3 emeraldMoss = vec3(0.05, 0.26, 0.20);
      col = mix(col, emeraldMoss, rightValley * 0.78);

      // Winding luminous meltwater channel + glacier river glow
      vec3 streamCol = vec3(0.18, 0.78, 0.58);
      col += streamCol * vStream * (0.45 + 0.15 * sin(uTime * 1.4 - vUv.y * 12.0));

      // Left-flank warm thermal fracture glow (matches reference UI warm orange-red ridge)
      float leftZone = smoothstep(0.18, -0.68, vUv.x) * smoothstep(-0.55, 0.55, vUv.y);
      float crackNoise = smoothstep(0.45, 0.88, noise(vUv * 18.0) * 0.6 + noise(vUv * 38.0) * 0.4);
      float thermalStrength = mix(0.22, 1.15, uRisk) * uThermal;
      vec3 magma = mix(vec3(0.65, 0.14, 0.06), vec3(0.98, 0.46, 0.14), crackNoise);
      col += magma * leftZone * (0.45 + 0.85 * crackNoise) * thermalStrength;

      // Apply directional lighting + ambient sky fill
      vec3 lit = col * (0.34 + 0.86 * diff) + vec3(0.09, 0.15, 0.20) * rim;

      // Crisp topographic elevation isolines (subtle cartographic finish)
      if (uContours > 0.5) {
        float contourVal = abs(fract(vElev * 16.0) - 0.5);
        float line = 1.0 - smoothstep(0.0, 0.045, contourVal);
        lit = mix(lit, vec3(0.35, 0.62, 0.70), line * 0.16);
      }

      // Expanding seismic acoustic pulse ring
      if (uPulseAge > 0.0 && uPulseAge < 2.2) {
        float dCenter = length(vUv - vec2(0.05, 0.05));
        float ringR = uPulseAge * 0.65;
        float ring = exp(-pow((dCenter - ringR) * 26.0, 2.0)) * (1.0 - uPulseAge / 2.2);
        lit += vec3(0.25, 0.85, 0.95) * ring * 0.75;
      }

      // Smooth atmospheric horizon fog & edge vignette
      float distFog = smoothstep(0.55, 1.25, length(vUv * vec2(0.85, 1.0)));
      vec3 fogColor = vec3(0.055, 0.072, 0.095);
      lit = mix(lit, fogColor, distFog * 0.82);

      // Subtle filmic tone-mapping
      lit = lit / (lit + vec3(0.85));
      lit = pow(lit, vec3(0.92));

      gl_FragColor = vec4(lit, 1.0);
    }
  `;

  function compile(type, src) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      console.error(gl.getShaderInfoLog(sh));
      return null;
    }
    return sh;
  }

  const vs = compile(gl.VERTEX_SHADER, VS);
  const fs = compile(gl.FRAGMENT_SHADER, FS);
  const prog = gl.createProgram();
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.useProgram(prog);

  // Build dense 210 x 160 terrain triangle mesh
  const NX = 210;
  const NZ = 160;
  const verts = new Float32Array((NX + 1) * (NZ + 1) * 2);
  let ptr = 0;
  for (let z = 0; z <= NZ; z++) {
    const nz = (z / NZ) * 2 - 1;
    for (let x = 0; x <= NX; x++) {
      const nx = (x / NX) * 2 - 1;
      verts[ptr++] = nx;
      verts[ptr++] = nz;
    }
  }

  const indices = new Uint16Array(NX * NZ * 6);
  let ip = 0;
  for (let z = 0; z < NZ; z++) {
    for (let x = 0; x < NX; x++) {
      const i0 = z * (NX + 1) + x;
      const i1 = i0 + 1;
      const i2 = i0 + (NX + 1);
      const i3 = i2 + 1;
      indices[ip++] = i0;
      indices[ip++] = i2;
      indices[ip++] = i1;
      indices[ip++] = i1;
      indices[ip++] = i2;
      indices[ip++] = i3;
    }
  }

  const vbo = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
  gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);

  const ibo = gl.createBuffer();
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);

  const locPos = gl.getAttribLocation(prog, "aGridPos");
  gl.enableVertexAttribArray(locPos);
  gl.vertexAttribPointer(locPos, 2, gl.FLOAT, false, 0, 0);

  const uTime = gl.getUniformLocation(prog, "uTime");
  const uSeed = gl.getUniformLocation(prog, "uSeed");
  const uAspect = gl.getUniformLocation(prog, "uAspect");
  const uYaw = gl.getUniformLocation(prog, "uYaw");
  const uPitch = gl.getUniformLocation(prog, "uPitch");
  const uZoom = gl.getUniformLocation(prog, "uZoom");
  const uRisk = gl.getUniformLocation(prog, "uRisk");
  const uThermal = gl.getUniformLocation(prog, "uThermal");
  const uContours = gl.getUniformLocation(prog, "uContours");
  const uPulseAge = gl.getUniformLocation(prog, "uPulseAge");

  const resize = () => {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.floor(window.innerWidth * dpr);
    canvas.height = Math.floor(window.innerHeight * dpr);
    gl.viewport(0, 0, canvas.width, canvas.height);
  };
  resize();
  window.addEventListener("resize", resize);

  gl.enable(gl.DEPTH_TEST);

  function frame(nowMs) {
    const t = nowMs * 0.001;
    const aspect = canvas.width / Math.max(1, canvas.height);
    const seed = state.activeSector ? state.activeSector.terrain_seed : 11;
    const risk = state.prediction ? state.prediction.calving_probability / 100.0 : 0.7;

    gl.clearColor(0.043, 0.055, 0.075, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    gl.uniform1f(uTime, t);
    gl.uniform1f(uSeed, seed);
    gl.uniform1f(uAspect, aspect);
    gl.uniform1f(uYaw, state.cam.yaw + Math.sin(t * 0.14) * 0.018);
    gl.uniform1f(uPitch, state.cam.pitch);
    gl.uniform1f(uZoom, state.cam.zoom);
    gl.uniform1f(uRisk, risk);
    gl.uniform1f(uThermal, state.thermalSweep ? 1.0 : 0.15);
    gl.uniform1f(uContours, state.wireframe ? 1.0 : 0.0);
    gl.uniform1f(uPulseAge, t - state.seismicPulseTime);

    gl.drawElements(gl.TRIANGLES, indices.length, gl.UNSIGNED_SHORT, 0);
    requestAnimationFrame(frame);
  }

  requestAnimationFrame(frame);
}

function initCanvas2DFallback(canvas) {
  const ctx = canvas.getContext("2d");
  const draw = () => {
    canvas.width = window.innerWidth;
    canvas.height = window.innerHeight;
    const g = ctx.createRadialGradient(
      canvas.width * 0.5,
      canvas.height * 0.42,
      40,
      canvas.width * 0.5,
      canvas.height * 0.5,
      canvas.width * 0.7
    );
    g.addColorStop(0, "#1c2a36");
    g.addColorStop(1, "#0b0e13");
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, canvas.width, canvas.height);
  };
  draw();
  window.addEventListener("resize", draw);
}

window.addEventListener("DOMContentLoaded", initApp);
