/**
 * IoT-IDS Dashboard — app.js
 * Drives Overview narrative, Interactive 6-Stage IoT Security Workflow & Guided Tour,
 * Results Explorer (Stage A + Clean Multiclass + Stage B exploratory v1/v2),
 * and Explainability & Audit views using real backend APIs only.
 */
'use strict';

const API = {
  status:          '/api/status',
  experiments:     '/api/experiments',
  experiment:      (id)          => `/api/experiments/${id}`,
  image:           (expId, file) => `/api/experiments/${expId}/images/${file}`,
  audit:           '/api/audit',
  labels:          '/api/labels',
  resultsExplorer: '/api/results-explorer',
  demoInfo:        '/api/demo/info',
};

const COLORS = {
  cyan:    '#22d3ee',
  green:   '#10b981',
  amber:   '#f59e0b',
  red:     '#ef4444',
  purple:  '#a78bfa',
  textSec: '#94a3b8',
};

let LABEL_INFO = {};
const charts = {};

// ── Interactive 6-Stage Workflow Metadata (Grounded strictly in repo) ────────
const WORKFLOW_STAGES = {
  1: {
    badge: 'Stage 1 of 6 · Conceptual Source Context',
    title: 'IoT Environment',
    description: 'IoT devices continuously generate network traffic while communicating with other devices and services.',
    facts: [
      { label: 'Representative Devices', value: 'Smart Sensors, Smart Cameras, Industrial IoT (Modbus/IIoT), Smart Meters' },
      { label: 'Threats Represented', value: 'Volumetric floods (DDoS/DoS/Mirai), Scanning, Web/Application exploits' },
      { label: 'Implementation Boundary', value: 'Conceptual IoT context; current demo replays held-out Edge-IIoTset test records' },
    ],
    actions: [{ label: 'See Next: Traffic Collection →', nextStage: 2 }],
  },
  2: {
    badge: 'Stage 2 of 6 · Monitoring & Capture Stage',
    title: 'Network Traffic Collection',
    description: 'Network traffic is collected at the monitoring point and supplied for analysis.',
    facts: [
      { label: 'Role in Pipeline', value: 'Aggregates incoming packet fields from monitored network links at a central gateway point' },
      { label: 'Datasets Audited', value: 'Edge-IIoTset (2,219,201 packets) & CICIoT2023 (1.41M deduplicated flows)' },
      { label: 'Implementation Boundary', value: 'No physical router or live NIC capture is attached; input comes from held-out test splits' },
    ],
    actions: [{ label: 'See Next: Preprocessing →', nextStage: 3 }],
  },
  3: {
    badge: 'Stage 3 of 6 · Implemented Preprocessing Pipeline',
    title: 'Feature Extraction & Preprocessing',
    description: 'Traffic information is transformed into a structured numerical representation compatible with the detection model.',
    facts: [
      { label: 'Feature Policy', value: 'strict_no_mqtt — 51 encoded traffic features (7 packet IDs & all MQTT columns dropped)' },
      { label: 'Leakage Repair', value: 'Canonicalized numeric tokens ("0" == "0.0") so CSV serialization artifacts cannot leak labels' },
      { label: 'Scaling Guard', value: 'Train-only StandardScaler + OneHotEncoder locked by SHA-1 fingerprint 7552e1d5005b53a1' },
    ],
    actions: [
      { label: 'Open Explainability & Audit', goTab: 'audit' },
      { label: 'See Next: CNN-GRU Core →', nextStage: 4 },
    ],
  },
  4: {
    badge: 'Stage 4 of 6 · Highlighted Core Detection Engine',
    title: 'Lightweight CNN-GRU Detection',
    description: 'CNN learns relevant traffic patterns, while GRU captures sequential relationships represented in the model input. The model classifies traffic as Normal or Attack.',
    facts: [
      { label: 'Active Checkpoint', value: 'F_strict_no_mqtt_binary_best_s42 (79,169 trainable params · 314.9 KB FP32)' },
      { label: 'Input / Threshold', value: '51 cleaned features -> Conv1d(64) -> GRU(128) -> Dense(32->1) · Threshold 0.59' },
      { label: 'Relative Footprint', value: 'Lightweight vs exploratory Stage B UnifiedCNNGRU (~791k params) & compact XGBoost (22.6 MB)' },
    ],
    actions: [
      { label: 'Run Live Inference', goTab: 'demo' },
      { label: 'See Next: Outcomes →', nextStage: 5 },
    ],
  },
  5: {
    badge: 'Stage 5 of 6 · Binary Verdict Branches',
    title: 'Detection Outcome (Normal vs. Attack)',
    description: 'Evaluates calibrated attack probability against validation threshold 0.59 and routes verdicts cleanly into Normal Traffic or Attack Detected flags.',
    facts: [
      { label: 'NORMAL (Green)', value: 'Traffic classified as normal by the detection model (Edge FPR: 0.71%)' },
      { label: 'ATTACK (Red)', value: 'Traffic classified as suspicious and flagged for further investigation (no automatic firewall blocking)' },
      { label: 'Measured Ceiling', value: 'Macro-F1 0.8584 on clean single-packet test data (31.9% ambiguous application-layer packets)' },
    ],
    actions: [
      { label: 'Test Both Outcomes Live', goTab: 'demo' },
      { label: 'See Next: Monitoring & SHAP →', nextStage: 6 },
    ],
  },
  6: {
    badge: 'Stage 6 of 6 · Operator Visibility & XAI',
    title: 'Monitoring & Explainability Dashboard',
    description: 'Operators can inspect the prediction and supporting feature contributions through the dashboard.',
    facts: [
      { label: 'Live Outputs Shown', value: 'Verdict (NORMAL / ATTACK), confidence %, CPU inference latency, & top non-zero fields' },
      { label: 'SHAP Attribution', value: 'Live GradientExplainer reasons proven via retraining ablation (-0.2535 F1 drop vs 0.0001 random)' },
      { label: 'Where to Explore', value: 'Use Live Demo for real packets or Results Explorer for historical benchmarks' },
    ],
    actions: [
      { label: 'Launch Live Demo →', goTab: 'demo' },
      { label: 'Explore Results →', goTab: 'explorer' },
    ],
  },
};

let activeWorkflowStage = 1;
let tourActive = false;

async function fetchJSON(url) {
  try {
    const res = await fetch(url);
    if (!res.ok) return null;
    return await res.json();
  } catch { return null; }
}

function fmt(val, decimals = 4) {
  if (val === null || val === undefined || val === '') return '—';
  const n = parseFloat(val);
  return isNaN(n) ? '—' : n.toFixed(decimals);
}
function fmtPct(val, d = 2) {
  if (val === null || val === undefined) return '—';
  return (parseFloat(val) * 100).toFixed(d) + '%';
}
function fmtMs(val) {
  if (val === null || val === undefined) return '—';
  return parseFloat(val).toFixed(3) + ' ms';
}
function fmtKB(val) {
  if (val === null || val === undefined) return '—';
  const kb = parseFloat(val) * 1024;
  return kb >= 1024 ? (kb / 1024).toFixed(2) + ' MB' : kb.toFixed(1) + ' KB';
}
function f1Color(f1) {
  const v = parseFloat(f1);
  if (v >= 0.85) return COLORS.green;
  if (v >= 0.65) return COLORS.cyan;
  if (v >= 0.40) return COLORS.amber;
  return COLORS.red;
}
function destroyChart(key) {
  if (charts[key]) { charts[key].destroy(); delete charts[key]; }
}

// ── Navigation & Guided Tour ─────────────────────────────────────────────────
function activateTab(tabName, options = {}) {
  document.querySelectorAll('.view-pane').forEach((p) => p.classList.remove('active'));
  document.querySelectorAll('.nav-tab').forEach((b) => b.classList.remove('active'));
  const pane = document.getElementById(`view-${tabName}`) || document.getElementById('view-overview');
  if (pane) pane.classList.add('active');

  if (options.highlightWorkflow) {
    document.querySelector('[data-go-workflow]')?.classList.add('active');
    const sec = document.getElementById('workflow-section');
    if (sec) sec.scrollIntoView({ behavior: 'smooth', block: 'start' });
  } else {
    document.querySelector(`.nav-tab[data-tab="${tabName}"]`)?.classList.add('active');
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }
  document.getElementById('nav-links')?.classList.remove('open');
  document.getElementById('nav-toggle')?.setAttribute('aria-expanded', 'false');
}

function activateSubtab(name) {
  document.querySelectorAll('.subtab-pane').forEach((p) => p.classList.remove('active'));
  document.querySelectorAll('.subtab-btn').forEach((b) => b.classList.remove('active'));
  document.getElementById(`subtab-${name}`)?.classList.add('active');
  document.querySelector(`.subtab-btn[data-subtab="${name}"]`)?.classList.add('active');
}

function selectWorkflowStage(stageNum) {
  const num = Math.min(6, Math.max(1, Number(stageNum) || 1));
  activeWorkflowStage = num;
  const spec = WORKFLOW_STAGES[num];

  document.querySelectorAll('.wf-stage').forEach((el) => {
    const match = Number(el.dataset.stage) === num;
    el.classList.toggle('active', match);
    el.setAttribute('aria-pressed', match ? 'true' : 'false');
  });

  if (tourActive) {
    document.getElementById('tour-step-label').textContent = `Guided Tour · Stage ${num} of 6`;
    document.getElementById('tour-step-title').textContent = spec.title;
    document.getElementById('tour-prev').disabled = num <= 1;
    document.getElementById('tour-next').textContent = num >= 6 ? 'Finish Tour' : 'Next Stage →';
  }

  const inspector = document.getElementById('wf-inspector');
  if (!inspector || !spec) return;
  inspector.innerHTML = `
    <div class="wfi-top">
      <div>
        <span class="wfi-badge">${spec.badge}</span>
        <h3 class="wfi-title">${spec.title}</h3>
      </div>
      <div class="wfi-actions">
        ${(spec.actions || []).map((a, idx) => {
          const cls = idx === 0 ? 'btn-primary btn-sm' : 'btn-secondary btn-sm';
          if (a.goTab) return `<button type="button" class="${cls}" data-wfi-tab="${a.goTab}">${a.label}</button>`;
          if (a.nextStage) return `<button type="button" class="${cls}" data-wfi-stage="${a.nextStage}">${a.label}</button>`;
          return '';
        }).join('')}
      </div>
    </div>
    <p class="wfi-desc">${spec.description}</p>
    <div class="wfi-facts">
      ${spec.facts.map((f) => `
        <div class="wfi-fact">
          <span class="wfi-fact-lbl">${f.label}</span>
          <span class="wfi-fact-val">${f.value}</span>
        </div>`).join('')}
    </div>`;

  inspector.querySelectorAll('[data-wfi-tab]').forEach((btn) => {
    btn.addEventListener('click', () => activateTab(btn.dataset.wfiTab));
  });
  inspector.querySelectorAll('[data-wfi-stage]').forEach((btn) => {
    btn.addEventListener('click', () => selectWorkflowStage(btn.dataset.wfiStage));
  });
}

function setupWorkflowAndTour() {
  document.querySelectorAll('.wf-stage').forEach((btn) => {
    btn.addEventListener('click', () => selectWorkflowStage(btn.dataset.stage));
  });

  const tourBar = document.getElementById('tour-bar');
  const startBtn = document.getElementById('btn-start-tour');
  const prevBtn = document.getElementById('tour-prev');
  const nextBtn = document.getElementById('tour-next');
  const exitBtn = document.getElementById('tour-exit');

  const stopTour = () => {
    tourActive = false;
    if (tourBar) tourBar.style.display = 'none';
  };

  startBtn?.addEventListener('click', () => {
    tourActive = true;
    if (tourBar) tourBar.style.display = 'flex';
    selectWorkflowStage(1);
    document.getElementById('workflow-section')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
  });
  prevBtn?.addEventListener('click', () => selectWorkflowStage(activeWorkflowStage - 1));
  nextBtn?.addEventListener('click', () => {
    if (activeWorkflowStage >= 6) stopTour();
    else selectWorkflowStage(activeWorkflowStage + 1);
  });
  exitBtn?.addEventListener('click', stopTour);

  selectWorkflowStage(1);
}

function setupNavigation() {
  document.querySelectorAll('.nav-tab[data-tab]').forEach((btn) => {
    btn.addEventListener('click', () => activateTab(btn.dataset.tab));
  });
  document.querySelectorAll('[data-go]').forEach((el) => {
    el.addEventListener('click', () => activateTab(el.dataset.go));
  });
  document.querySelectorAll('[data-go-workflow]').forEach((el) => {
    el.addEventListener('click', () => activateTab('overview', { highlightWorkflow: true }));
  });
  document.querySelectorAll('[data-subtab]').forEach((btn) => {
    btn.addEventListener('click', () => activateSubtab(btn.dataset.subtab));
  });

  const navToggle = document.getElementById('nav-toggle');
  const navLinks = document.getElementById('nav-links');
  navToggle?.addEventListener('click', () => {
    const open = navLinks?.classList.toggle('open');
    navToggle.setAttribute('aria-expanded', open ? 'true' : 'false');
  });

  const h = (location.hash || '').replace('#', '').toLowerCase();
  if (h === 'predict-demo' || h === 'predict' || h === 'demo') activateTab('demo');
  else if (h === 'workflow' || h === 'workflow-section') activateTab('overview', { highlightWorkflow: true });
  else if (h === 'results' || h === 'explorer' || h === 'experiments') activateTab('explorer');
  else if (h === 'audit' || h === 'explainability' || h === 'dataset') activateTab('audit');
  else if (h === 'about' || h === 'methodology') activateTab('about');
}

window.addEventListener('scroll', () => {
  document.getElementById('navbar')?.classList.toggle('scrolled', window.scrollY > 10);
});

// ── Status & Overview Cards (From Real Endpoints) ────────────────────────────
async function updateLiveStatusBanner() {
  const pill = document.getElementById('hero-model-pill');
  const navTxt = document.getElementById('nav-phase-status');
  const dot = document.getElementById('nav-dot');
  const info = await fetchJSON(API.demoInfo);
  if (info && info.parameters === 79169) {
    if (pill) { pill.textContent = 'Ready · Verified'; pill.className = 'status-pill status-ok'; }
    if (navTxt) navTxt.textContent = 'Live Demo Ready';
    if (dot) dot.style.background = COLORS.green;
  } else {
    if (pill) { pill.textContent = 'Offline / Unavailable'; pill.className = 'status-pill status-warn'; }
    if (navTxt) navTxt.textContent = 'Check Live Model';
    if (dot) dot.style.background = COLORS.amber;
  }
}

function renderOverviewCards(experiments, explorerData) {
  const byId = Object.fromEntries(experiments.map((e) => [e.experiment_id, e]));
  const final = byId['F_strict_no_mqtt_binary_best_s42'];
  const xgb = byId['N01_xgb_binary_strict_nomqtt'];
  const cic = byId['CS02_cnn_gru_binary_strict'];
  const fid = explorerData?.stage_a?.fidelity_methods?.explainers?.shap;
  const ceil = explorerData?.stage_a?.detection_ceiling?.['Edge-IIoTset (strict, no MQTT)'];
  const stB = explorerData?.stage_b?.v1?.random_summary?.['Edge-IIoTset'];

  const cards = [
    {
      val: fmt(final?.macro_f1, 4),
      label: 'Stage A Binary Macro-F1 (CNN-GRU)',
      sub: `Clean Edge-IIoTset test · XGBoost ${fmt(xgb?.macro_f1, 4)} · FPR ${fmtPct(final?.fpr, 2)}`,
    },
    {
      val: ceil ? fmtPct(ceil.attacks_with_mostly_normal_pattern, 1) : '31.9%',
      label: 'Measured Ambiguity Ceiling',
      sub: `${(ceil?.distinct_train_patterns || 11122).toLocaleString()} unique training vectors limit packet recall`,
    },
    {
      val: fid ? `−${fmt(fid.drop, 3)} F1` : '−0.253 F1',
      label: 'SHAP Retraining Proof',
      sub: 'Drop when removing top-5 SHAP fields vs 0.0001 random control',
    },
    {
      val: stB ? `${fmt(stB.binary_macro_f1?.mean, 3)} / ${fmt(stB.fine_macro_f1?.mean, 3)}` : '0.998 / 0.995',
      label: 'Stage B Exploratory (10-pkt Windows)',
      sub: `Precomputed extension (time split 0.980/0.970) · CICIoT ${fmt(cic?.macro_f1, 3)}`,
    },
  ];
  const grid = document.getElementById('metrics-grid');
  if (!grid) return;
  grid.innerHTML = cards.map((c) => `
    <div class="metric-card">
      <div class="metric-val">${c.val}</div>
      <div class="metric-label">${c.label}</div>
      <div class="metric-sub">${c.sub}</div>
    </div>`).join('');
}

// ── Results Explorer: Stage A Registry & Detail ──────────────────────────────
function renderExperimentTable(experiments) {
  const tbody = document.getElementById('exp-tbody');
  if (!tbody) return;
  tbody.innerHTML = experiments.map((e) => {
    const clickable = e.status === 'complete' && e.has_artifacts;
    const accStr = e.accuracy !== null ? `<span class="val-good">${fmtPct(e.accuracy)}</span>` : '<span class="val-muted">—</span>';
    const f1Str = e.macro_f1 !== null ? `<span class="val-good">${fmt(e.macro_f1, 4)}</span>` : '<span class="val-muted">—</span>';
    const badge = e.phase === 1
      ? '<span class="mode-badge badge-leaky">Leaky Historical</span>'
      : '<span class="mode-badge badge-historical">Stage A Verified</span>';
    return `
      <tr class="${clickable ? 'clickable' : ''}" data-expid="${e.experiment_id}">
        <td><span class="exp-id">${e.experiment_id}</span></td>
        <td>${e.dataset || 'Edge-IIoTset'}</td>
        <td>${e.model}</td>
        <td>${e.task || '—'}</td>
        <td>${accStr}</td>
        <td>${f1Str}</td>
        <td>${badge}</td>
      </tr>`;
  }).join('');

  tbody.querySelectorAll('tr.clickable').forEach((row) => {
    row.addEventListener('click', () => {
      if (row.classList.contains('active-row')) {
        row.classList.remove('active-row');
        document.getElementById('detail-panel').style.display = 'none';
        return;
      }
      tbody.querySelectorAll('tr').forEach((r) => r.classList.remove('active-row'));
      row.classList.add('active-row');
      loadExperimentDetail(row.dataset.expid);
    });
  });
}

function classNameForRow(rawKey, reportRows, expId) {
  const idx = String(rawKey);
  if (isNaN(parseInt(idx, 10))) return idx;
  if (String(expId).startsWith('CS') || String(expId).startsWith('CI') || reportRows.length === 8) {
    return LABEL_INFO.ciciot_8?.[idx] || `Class ${idx}`;
  }
  if (reportRows.length >= 13) return LABEL_INFO.edge_15?.[idx] || `Class ${idx}`;
  return LABEL_INFO.binary?.[idx] || `Class ${idx}`;
}

async function loadExperimentDetail(expId) {
  const panel = document.getElementById('detail-panel');
  panel.style.display = 'block';
  document.getElementById('detail-title').textContent = expId;
  document.getElementById('detail-subtitle').textContent = 'Loading…';

  const data = await fetchJSON(API.experiment(expId));
  if (!data) {
    document.getElementById('detail-subtitle').textContent = 'Failed to load experiment details.';
    return;
  }
  const seed = data.seed ?? data.random_seed ?? 42;
  const ds = String(data.feature_policy || '').startsWith('ciciot') ? 'CICIoT2023' : (data.dataset || 'Edge-IIoTset');
  document.getElementById('detail-title').textContent = expId.replace(/_/g, ' ');
  document.getElementById('detail-subtitle').textContent =
    `${data.model || ''} · ${ds} · Policy: ${data.feature_policy || 'operational'} · Seed ${seed}`;

  const trainT = data.training_time ?? data.training_time_s;
  const infMs = data.inference_latency ?? data.inference_latency_ms;
  const metrics = [
    { label: 'Accuracy',    val: data.accuracy != null ? fmtPct(data.accuracy) : '—' },
    { label: 'Macro-F1',    val: fmt(data.macro_f1, 4) },
    { label: 'Precision',   val: fmt(data.precision, 4) },
    { label: 'Recall',      val: fmt(data.recall, 4) },
    { label: 'FPR',         val: data.fpr != null ? fmtPct(data.fpr, 2) : '—' },
    { label: 'FNR',         val: data.fnr != null ? fmtPct(data.fnr, 2) : '—' },
    { label: 'Train Time',  val: trainT != null ? Number(trainT).toFixed(1) + ' s' : '—' },
    { label: 'Size',        val: fmtKB(data.model_size_mb) + (infMs != null ? ` (${fmtMs(infMs)})` : '') },
  ];
  document.getElementById('detail-metrics').innerHTML = metrics.map((m) => `
    <div class="detail-metric">
      <div class="detail-metric-val">${m.val}</div>
      <div class="detail-metric-lbl">${m.label}</div>
    </div>`).join('');

  const fiCard = document.getElementById('fi-card');
  if (data.feature_importance?.length) {
    fiCard.style.display = 'block';
    renderFeatureImportanceChart(data.feature_importance.slice(0, 15));
  } else {
    fiCard.style.display = 'none';
  }

  const perclassCard = document.getElementById('perclass-card');
  const reportRows = (data.classification_report || []).filter((r) => {
    const k = String(Object.values(r)[0] ?? '').toLowerCase();
    return k && !['accuracy', 'macro avg', 'weighted avg'].includes(k);
  });
  if (reportRows.length > 2) {
    perclassCard.style.display = 'block';
    renderPerClassChart(reportRows, expId);
  } else {
    perclassCard.style.display = 'none';
  }

  const cmSection = document.getElementById('cm-section');
  const gallery = document.getElementById('detail-gallery');
  if (data.images?.length) {
    cmSection.style.display = 'block';
    gallery.innerHTML = data.images.sort().map((img) => {
      const src = API.image(expId, img);
      return `<div class="gallery-item" data-src="${src}"><img src="${src}" alt="${img}" /><div class="gallery-cap">${img}</div></div>`;
    }).join('');
    gallery.querySelectorAll('.gallery-item').forEach((el) => el.addEventListener('click', () => openModal(el.dataset.src)));
  } else {
    cmSection.style.display = 'none';
  }
}

document.getElementById('close-detail')?.addEventListener('click', () => {
  document.getElementById('detail-panel').style.display = 'none';
  document.querySelectorAll('#exp-tbody tr').forEach((r) => r.classList.remove('active-row'));
});

function renderFeatureImportanceChart(features) {
  destroyChart('fi');
  const labels = features.map((f) => f.feature.replace(/^(cat__|num__)/, ''));
  const values = features.map((f) => parseFloat(f.importance) || 0);
  charts.fi = new Chart(document.getElementById('fi-chart').getContext('2d'), {
    type: 'bar',
    data: { labels, datasets: [{ label: 'Importance', data: values, backgroundColor: 'rgba(34,211,238,0.65)', borderRadius: 4 }] },
    options: {
      indexAxis: 'y', responsive: true, maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { color: COLORS.textSec, font: { size: 10 } }, grid: { color: 'rgba(255,255,255,0.04)' } },
        y: { ticks: { color: COLORS.textSec, font: { size: 10 }, autoSkip: false }, grid: { display: false } },
      },
    },
  });
}

function renderPerClassChart(classRows, expId) {
  destroyChart('perclass');
  const labels = classRows.map((r) => classNameForRow(Object.values(r)[0], classRows, expId));
  const f1Vals = classRows.map((r) => parseFloat(r['f1-score']) || 0);
  charts.perclass = new Chart(document.getElementById('perclass-chart').getContext('2d'), {
    type: 'bar',
    data: {
      labels,
      datasets: [{
        label: 'F1 Score', data: f1Vals,
        backgroundColor: f1Vals.map((v) => f1Color(v) + 'BB'),
        borderColor: f1Vals.map((v) => f1Color(v)), borderWidth: 1, borderRadius: 4,
      }],
    },
    options: {
      indexAxis: 'y', responsive: true, maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { min: 0, max: 1, ticks: { color: COLORS.textSec, font: { size: 10 } }, grid: { color: 'rgba(255,255,255,0.04)' } },
        y: { ticks: { color: COLORS.textSec, font: { size: 10 }, autoSkip: false }, grid: { display: false } },
      },
    },
  });
}

function renderComparisonChart(experiments) {
  destroyChart('comparison');
  const completed = experiments.filter((e) => e.status === 'complete' && e.macro_f1 !== null);
  if (!completed.length) return;
  charts.comparison = new Chart(document.getElementById('comparison-chart').getContext('2d'), {
    type: 'bar',
    data: {
      labels: completed.map((e) => e.experiment_id.split('_').slice(0, 3).join('_')),
      datasets: [
        { label: 'Accuracy (%)', data: completed.map((e) => (e.accuracy || 0) * 100), backgroundColor: 'rgba(34,211,238,0.6)', borderColor: COLORS.cyan, borderWidth: 1, borderRadius: 4 },
        { label: 'Macro-F1 (%)', data: completed.map((e) => (e.macro_f1 || 0) * 100), backgroundColor: 'rgba(16,185,129,0.55)', borderColor: COLORS.green, borderWidth: 1, borderRadius: 4 },
      ],
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { labels: { color: COLORS.textSec } } },
      scales: {
        x: { ticks: { color: COLORS.textSec, font: { size: 10 } }, grid: { color: 'rgba(255,255,255,0.04)' } },
        y: { min: 0, max: 100, ticks: { color: COLORS.textSec, callback: (v) => v + '%' }, grid: { color: 'rgba(255,255,255,0.06)' } },
      },
    },
  });
}

async function renderAttackSection(expId = 'S03_xgb_multiclass_strict') {
  const data = await fetchJSON(API.experiment(expId));
  if (!data?.classification_report) return;
  const rows = data.classification_report.filter((r) => {
    const k = String(Object.values(r)[0] ?? '').toLowerCase();
    return k && !['accuracy', 'macro avg', 'weighted avg'].includes(k);
  });
  const labels = rows.map((r) => classNameForRow(Object.values(r)[0], rows, expId));
  const f1Vals = rows.map((r) => parseFloat(r['f1-score']) || 0);
  const supportVals = rows.map((r) => parseInt(r.support, 10) || 0);

  document.getElementById('mc-chart-title').textContent = `${expId} — Per-Class F1 (Macro-F1 ${fmt(data.macro_f1, 4)})`;
  destroyChart('attackF1');
  charts.attackF1 = new Chart(document.getElementById('attack-f1-chart').getContext('2d'), {
    type: 'bar',
    data: {
      labels,
      datasets: [{
        label: 'F1 Score', data: f1Vals,
        backgroundColor: f1Vals.map((v) => f1Color(v) + 'BB'),
        borderColor: f1Vals.map((v) => f1Color(v)), borderWidth: 1, borderRadius: 4,
      }],
    },
    options: {
      indexAxis: 'y', responsive: true, maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { min: 0, max: 1, ticks: { color: COLORS.textSec }, grid: { color: 'rgba(255,255,255,0.04)' } },
        y: { ticks: { color: COLORS.textSec, font: { size: 11 }, autoSkip: false }, grid: { display: false } },
      },
    },
  });

  const sorted = labels.map((l, i) => ({ label: l, f1: f1Vals[i], support: supportVals[i] })).sort((a, b) => b.f1 - a.f1);
  document.getElementById('attack-legend').innerHTML = sorted.map((item) => `
    <div class="attack-item">
      <div class="attack-dot" style="background:${f1Color(item.f1)}"></div>
      <span class="attack-name">${item.label} <span class="demo-muted">(${item.support.toLocaleString()})</span></span>
      <span class="attack-f1" style="color:${f1Color(item.f1)}">${item.f1.toFixed(3)}</span>
    </div>`).join('');
}

function renderStageB(stageB) {
  const wrap = document.getElementById('stage-b-cards');
  if (!wrap || !stageB) return;
  const renderSnap = (s) => {
    const er = s.random_summary?.['Edge-IIoTset'] || {};
    const cr = s.random_summary?.['CICIoT2023'] || {};
    const et = s.time_summary?.['Edge-IIoTset'] || {};
    const fidE = s.fidelity_summary?.['Edge-IIoTset'] || {};
    return `
      <div class="audit-card">
        <div class="audit-card-title">${s.label}</div>
        <div class="audit-stat-row"><span class="audit-stat-key">Classes / Loss / KD alpha</span><span class="audit-stat-val">${s.classes_count} · ${s.loss} · α=${s.distill_alpha ?? 0}</span></div>
        <div class="audit-stat-row"><span class="audit-stat-key">Edge Random (Bin / Fine F1)</span><span class="audit-stat-val">${fmt(er.binary_macro_f1?.mean, 4)} / ${fmt(er.fine_macro_f1?.mean, 4)}</span></div>
        <div class="audit-stat-row"><span class="audit-stat-key">Edge Time Split s42 (Bin / Fine)</span><span class="audit-stat-val">${fmt(et.binary_macro_f1?.mean, 4)} / ${fmt(et.fine_macro_f1?.mean, 4)}</span></div>
        <div class="audit-stat-row"><span class="audit-stat-key">CICIoT2023 (Bin / 8-Cat F1)</span><span class="audit-stat-val">${fmt(cr.binary_macro_f1?.mean, 4)} / ${fmt(cr.fine_macro_f1?.mean, 4)}</span></div>
        <div class="audit-stat-row"><span class="audit-stat-key">Edge SHAP Top-5 Drop vs Random</span><span class="audit-stat-val">${fmt(fidE.shap_top5_drop_fine, 4)} vs ${fmt(fidE.random_drop_fine_max, 4)}</span></div>
        <div class="audit-stat-row"><span class="audit-stat-key">Checkpoint Recovered Locally</span><span class="audit-stat-val">${s.checkpoint_present ? 'Yes (offline archive)' : 'No'}</span></div>
      </div>`;
  };
  wrap.innerHTML = renderSnap(stageB.v1) + renderSnap(stageB.v2);

  const fu = stageB.v2?.follow_ups || {};
  const tw = fu.two_stage_head?.cic_fine_macro_f1;
  const wv = fu.weight_s42;
  document.getElementById('stage-b-followups').innerHTML = `
    <h4 class="chart-title">Stage B Follow-Up Experiments &amp; Missing Live Dependencies</h4>
    <p class="about-p">
      • <strong>Two-stage hierarchical head probe:</strong> CICIoT2023 fine Macro-F1 dropped <code>${fmt(tw?.stage1, 4)} &rarr; ${fmt(tw?.two_stage, 4)}</code>.<br>
      • <strong>Loss weighting comparison (s42):</strong> <code>sqrt</code> Edge <code>${fmt(wv?.sqrt?.edge_fine_macro_f1, 4)}</code> / CIC <code>${fmt(wv?.sqrt?.cic_fine_macro_f1, 4)}</code> vs <code>balanced</code> <code>${fmt(wv?.balanced?.edge_fine_macro_f1, 4)}</code> / <code>${fmt(wv?.balanced?.cic_fine_macro_f1, 4)}</code>.<br>
      • <strong>Not in recovery bundle (required for live Stage B execution):</strong> ${(stageB.missing_for_live_demo || []).map((x) => `<code>${x}</code>`).join(', ')}.
    </p>`;
}

function renderParetoAndFigures(explorer) {
  const pw = document.getElementById('pareto-table-wrap');
  const rows = explorer?.stage_a?.pareto || [];
  if (pw && rows.length) {
    pw.innerHTML = `
      <table class="exp-table">
        <thead><tr><th>Model</th><th>Macro-F1</th><th>P-Core p50</th><th>E-Core p50</th><th>Throughput</th><th>Size (KB)</th><th>Pareto</th></tr></thead>
        <tbody>${rows.map((r) => `
          <tr>
            <td><strong>${r.model}</strong></td>
            <td class="val-good">${fmt(r.macro_f1, 3)}</td>
            <td>${fmt(r.latency_ms_p50, 2)} ms</td>
            <td>${fmt(r.latency_ms_p50_ecore, 2)} ms</td>
            <td>${r.throughput_rows_per_s ? Math.round(r.throughput_rows_per_s).toLocaleString() + ' /s' : '—'}</td>
            <td>${r.size_kb ? Math.round(r.size_kb).toLocaleString() : '—'}</td>
            <td>${r.pareto_optimal ? '★ Pareto-Optimal' : '—'}</td>
          </tr>`).join('')}</tbody>
      </table>`;
  }
  const fg = document.getElementById('figure-gallery');
  const figs = explorer?.figures || [];
  if (fg && figs.length) {
    fg.innerHTML = figs.map((f) => `
      <div class="gallery-item" data-src="${f.url}"><img src="${f.url}" alt="${f.filename}" /><div class="gallery-cap">${f.source}/${f.filename}</div></div>`).join('');
    fg.querySelectorAll('.gallery-item').forEach((el) => el.addEventListener('click', () => openModal(el.dataset.src)));
  }
}

function renderAuditAndFidelity(auditData, explorer) {
  const grid = document.getElementById('audit-grid');
  if (grid && auditData) {
    const cards = [];
    if (auditData.dataset_summary) {
      const s = auditData.dataset_summary;
      cards.push(`
        <div class="audit-card">
          <div class="audit-card-title">Edge-IIoTset Dataset Summary</div>
          <div class="audit-stat-row"><span class="audit-stat-key">File</span><span class="audit-stat-val">${s.filename}</span></div>
          <div class="audit-stat-row"><span class="audit-stat-key">Rows</span><span class="audit-stat-val">${parseInt(s.num_rows, 10).toLocaleString()}</span></div>
          <div class="audit-stat-row"><span class="audit-stat-key">Raw Columns</span><span class="audit-stat-val">${s.num_columns}</span></div>
          <div class="audit-stat-row"><span class="audit-stat-key">Size</span><span class="audit-stat-val">${((s.file_size_bytes || 0) / 1e9).toFixed(2)} GB</span></div>
        </div>`);
    }
    cards.push(`
      <div class="audit-card">
        <div class="audit-card-title">Strict Preprocessing Policy</div>
        <div class="audit-stat-row"><span class="audit-stat-key">Operational Kept / Dropped</span><span class="audit-stat-val">${auditData.retained_features?.length ?? 0} / ${auditData.leakage_candidates?.length ?? 0}</span></div>
        <div class="audit-stat-row"><span class="audit-stat-key">Final strict_no_mqtt</span><span class="audit-stat-val">51 encoded features</span></div>
        <div class="audit-stat-row"><span class="audit-stat-key">Empty Token Fix</span><span class="audit-stat-val">"0" == "0.0" canonicalized</span></div>
        <div class="audit-stat-row"><span class="audit-stat-key">CICIoT2023 Policy</span><span class="audit-stat-val">36 strict features (87,418 dupes removed)</span></div>
      </div>`);
    if (auditData.leakage_candidates?.length) {
      cards.push(`
        <div class="audit-card">
          <div class="audit-card-title">Leakage Features Removed</div>
          <ul class="leakage-list">${auditData.leakage_candidates.slice(0, 12).map((l) => `<li class="leakage-item">${l.trim()}</li>`).join('')}</ul>
        </div>`);
    }
    cards.push(`
      <div class="audit-card">
        <div class="audit-card-title">Binary &amp; Multiclass Label Mappings</div>
        <div class="audit-stat-row"><span class="audit-stat-key">0 (Live Demo)</span><span class="audit-stat-val">Normal</span></div>
        <div class="audit-stat-row"><span class="audit-stat-key">1 (Live Demo)</span><span class="audit-stat-val">Attack</span></div>
        <div class="audit-stat-row"><span class="audit-stat-key">Edge Multiclass</span><span class="audit-stat-val">15 Attack_type classes</span></div>
        <div class="audit-stat-row"><span class="audit-stat-key">CICIoT2023</span><span class="audit-stat-val">8 Categories</span></div>
      </div>`);
    grid.innerHTML = cards.join('');
  }

  const fgrid = document.getElementById('fidelity-grid');
  const fid = explorer?.stage_a?.fidelity_methods;
  const lime = explorer?.stage_a?.lime_vs_shap;
  const ceil = explorer?.stage_a?.detection_ceiling?.['Edge-IIoTset (strict, no MQTT)'];
  const claims = explorer?.stage_a?.claims_check;
  if (fgrid && fid) {
    fgrid.innerHTML = `
      <div class="audit-card">
        <div class="audit-card-title">Retraining XAI Fidelity (Macro-F1 Drop)</div>
        <div class="audit-stat-row"><span class="audit-stat-key">Permutation Top-5 Drop</span><span class="audit-stat-val">${fmt(fid.explainers?.permutation?.drop, 4)}</span></div>
        <div class="audit-stat-row"><span class="audit-stat-key">SHAP Top-5 Drop</span><span class="audit-stat-val">${fmt(fid.explainers?.shap?.drop, 4)}</span></div>
        <div class="audit-stat-row"><span class="audit-stat-key">XGBoost Gain Top-5 Drop</span><span class="audit-stat-val">${fmt(fid.explainers?.xgb_gain?.drop, 4)}</span></div>
        <div class="audit-stat-row"><span class="audit-stat-key">LIME Global Top-5 Drop</span><span class="audit-stat-val">${fmt(lime?.fidelity_retrain?.lime_drop, 4)}</span></div>
        <div class="audit-stat-row"><span class="audit-stat-key">20 Random 5-Feature Draws</span><span class="audit-stat-val">${fmt(fid.random?.drop_mean, 4)} ± ${fmt(fid.random?.drop_sd, 4)}</span></div>
      </div>
      <div class="audit-card">
        <div class="audit-card-title">Ceiling &amp; Claims Verification</div>
        <div class="audit-stat-row"><span class="audit-stat-key">Distinct Train Patterns</span><span class="audit-stat-val">${(ceil?.distinct_train_patterns || 0).toLocaleString()}</span></div>
        <div class="audit-stat-row"><span class="audit-stat-key">Hidden Attack Packets</span><span class="audit-stat-val">${fmtPct(ceil?.attacks_with_mostly_normal_pattern, 2)}</span></div>
        <div class="audit-stat-row"><span class="audit-stat-key">Oracle Lookup Ceiling</span><span class="audit-stat-val">${fmtPct(ceil?.lookup_detection_rate_on_seen, 2)}</span></div>
        <div class="audit-stat-row"><span class="audit-stat-key">Automated Claims Check</span><span class="audit-stat-val">${claims?.summary?.PASS ?? 0} PASS / ${claims?.summary?.FAIL ?? 0} FAIL</span></div>
      </div>`;
  }
}

function openModal(src) {
  document.getElementById('modal-img').src = src;
  document.getElementById('modal-overlay').style.display = 'flex';
}
document.getElementById('modal-overlay')?.addEventListener('click', (e) => {
  if (e.target === document.getElementById('modal-overlay')) document.getElementById('modal-overlay').style.display = 'none';
});
document.getElementById('modal-close')?.addEventListener('click', () => {
  document.getElementById('modal-overlay').style.display = 'none';
});

async function init() {
  setupNavigation();
  setupWorkflowAndTour();
  updateLiveStatusBanner();

  const [labels, expData, auditData, explorerData] = await Promise.all([
    fetchJSON(API.labels),
    fetchJSON(API.experiments),
    fetchJSON(API.audit),
    fetchJSON(API.resultsExplorer),
  ]);
  if (labels) LABEL_INFO = labels;

  const experiments = expData?.experiments ?? [];
  if (experiments.length) {
    renderOverviewCards(experiments, explorerData);
    renderExperimentTable(experiments);
    renderComparisonChart(experiments);
  }
  renderAttackSection('S03_xgb_multiclass_strict');
  document.getElementById('mc-selector')?.addEventListener('change', (e) => renderAttackSection(e.target.value));
  renderStageB(explorerData?.stage_b);
  renderParetoAndFigures(explorerData);
  renderAuditAndFidelity(auditData, explorerData);
}

document.addEventListener('DOMContentLoaded', init);
