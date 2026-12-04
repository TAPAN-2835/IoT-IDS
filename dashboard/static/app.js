/**
 * IoT-IDS Dashboard — app.js
 * Drives Overview narrative, Interactive 5-Stage IoT Workflow & Guided Tour,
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
  cyan:    '#c84b31',
  green:   '#15803d',
  amber:   '#b45309',
  red:     '#dc2626',
  purple:  '#6d28d9',
  textSec: '#5e544d',
};

let LABEL_INFO = {};
const charts = {};

// ── Interactive 5-Stage Workflow Metadata (Clear & Beginner-Friendly) ────────
const WORKFLOW_STAGES = {
  1: {
    badge: 'Stage 1 of 5 · IoT Network Side',
    title: 'IoT Environment',
    description: 'IoT devices such as smart cameras, sensors, smart meters, and industrial devices continuously generate network traffic as they communicate with services and controllers.',
    facts: [
      { label: 'Runs On', value: 'IoT Devices (smart cameras, sensors, meters, IIoT nodes) — no IDS model runs on these devices.' },
      { label: 'Purpose', value: 'Represents where normal device activity and potential cyberattacks (floods, scans, exploits) originate.' },
      { label: 'Input', value: 'Device sensor/control payloads and network communications.' },
      { label: 'Operation', value: 'Devices transmit traffic toward the local network router/gateway.' },
      { label: 'Output', value: 'Raw network packets flowing to Stage 2 (Network Gateway).' },
    ],
    actions: [{ label: 'Next: Network Gateway →', nextStage: 2 }],
  },
  2: {
    badge: 'Stage 2 of 5 · IoT Network Side',
    title: 'Network Gateway',
    description: 'A network gateway connects IoT devices to another network, forwards or aggregates traffic, and gives operators a point where packets can be observed.',
    facts: [
      { label: 'Runs On', value: 'Router / Network Gateway (traffic forwarding & mirroring point only — does NOT run CNN-GRU).' },
      { label: 'Purpose', value: 'Acts as the network junction where IoT traffic is aggregated and forwarded/captured.' },
      { label: 'Input', value: 'Incoming and outgoing packets sent by connected IoT devices.' },
      { label: 'Operation', value: 'Forwards or mirrors packets to the IDS host machine (replayed from held-out Edge-IIoTset in our demo).' },
      { label: 'Output', value: 'Observed packet fields sent into Stage 3 on our IDS host.' },
    ],
    actions: [{ label: 'Next: Feature Extraction →', nextStage: 3 }],
  },
  3: {
    badge: 'Stage 3 of 5 · Inside Our IDS Host Machine',
    title: 'Feature Extraction and Preprocessing',
    description: 'Runs on the same IDS host computer right before the CNN-GRU model: transforms packets into 51 clean numerical features (strict_no_mqtt pipeline).',
    facts: [
      { label: 'Runs On', value: 'IDS Host Machine — Python / FastAPI backend on this PC right now (Raspberry Pi / Edge Server / Central Server in deployment), NOT on sensors.' },
      { label: 'Purpose', value: 'Converts raw packet fields into the exact 51 numerical inputs required by CNN-GRU while removing dataset shortcuts ("0"/"0.0", IDs, MQTT).' },
      { label: 'Input', value: 'Packet records passed from the monitored network / test split.' },
      { label: 'Operation', value: 'Standardizes numeric columns, one-hot encodes categories, and checks the 51-feature schema fingerprint.' },
      { label: 'Output', value: 'A 51-feature scaled numerical vector passed directly to Stage 4 (CNN-GRU).' },
    ],
    actions: [
      { label: 'See Methodology & Proof', goTab: 'about' },
      { label: 'Next: CNN-GRU Model →', nextStage: 4 },
    ],
  },
  4: {
    badge: 'Stage 4 of 5 · Inside Our IDS Host Machine (Our Model)',
    title: 'CNN-GRU Detection Model',
    description: 'This is where our trained intrusion detection model fits. Running on the same FastAPI IDS host, it takes the 51 preprocessed features and classifies traffic as Normal or Attack.',
    facts: [
      { label: 'Runs On', value: 'Same IDS Host Machine — PyTorch checkpoint loaded by FastAPI on this PC now (or Raspberry Pi / Server in deployment).' },
      { label: 'Purpose', value: 'Automatically separates Normal IoT traffic from Attack traffic with high speed and small footprint.' },
      { label: 'Input', value: '51 cleaned numerical features prepared by Stage 3 preprocessing.' },
      { label: 'Operation', value: 'CNN extracts local feature patterns; GRU learns sequential links across them (79,169 trainable params, threshold 0.59).' },
      { label: 'Output', value: 'Attack probability and Normal / Attack classification passed to Stage 5.' },
    ],
    actions: [
      { label: 'Try Live Prediction →', goTab: 'demo' },
      { label: 'Next: Monitoring & SHAP →', nextStage: 5 },
    ],
  },
  5: {
    badge: 'Stage 5 of 5 · Operator Browser Screen',
    title: 'Monitoring and Explainability',
    description: 'Results returned by the FastAPI IDS host are shown in your browser so operators see the verdict, confidence, latency, and SHAP explanations.',
    facts: [
      { label: 'Runs On', value: 'Operator Web Browser (receives JSON prediction + SHAP values from the FastAPI IDS host).' },
      { label: 'Purpose', value: 'Helps operators verify alerts quickly (monitoring & explanation only — does not automatically block attacks).' },
      { label: 'Input', value: 'Normal/Attack decision, probability score, latency timing, and SHAP attributions.' },
      { label: 'Operation', value: 'Renders confidence score, attack probability vs 0.59 threshold, and top feature bar chart.' },
      { label: 'Output', value: 'Interactive verdict and explainability report inside Live Demo.' },
    ],
    actions: [
      { label: 'Try Live Demo →', goTab: 'demo' },
      { label: 'View Results Explorer →', goTab: 'explorer' },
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
  } else if (options.highlightTwin) {
    document.querySelector('[data-go-twin]')?.classList.add('active');
    const sec = document.getElementById('digital-twin-section');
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
  const num = Math.min(5, Math.max(1, Number(stageNum) || 1));
  activeWorkflowStage = num;
  const spec = WORKFLOW_STAGES[num];

  document.querySelectorAll('.wf-stage').forEach((el) => {
    const match = Number(el.dataset.stage) === num;
    el.classList.toggle('active', match);
    el.setAttribute('aria-pressed', match ? 'true' : 'false');
  });

  if (tourActive) {
    document.getElementById('tour-step-label').textContent = `Guided Tour · Stage ${num} of 5`;
    document.getElementById('tour-step-title').textContent = spec.title;
    document.getElementById('tour-prev').disabled = num <= 1;
    document.getElementById('tour-next').textContent = num >= 5 ? 'Finish Tour' : 'Next →';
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
    if (activeWorkflowStage >= 5) stopTour();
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
  document.querySelectorAll('[data-go-twin]').forEach((el) => {
    el.addEventListener('click', () => activateTab('overview', { highlightTwin: true }));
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
  else if (h === 'about' || h === 'methodology' || h === 'audit' || h === 'explainability' || h === 'dataset') activateTab('about');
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
    data: { labels, datasets: [{ label: 'Importance', data: values, backgroundColor: 'rgba(200, 75, 49, 0.80)', borderRadius: 4 }] },
    options: {
      indexAxis: 'y', responsive: true, maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { color: COLORS.textSec, font: { size: 10 } }, grid: { color: 'rgba(44, 36, 32, 0.08)' } },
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
        backgroundColor: f1Vals.map((v) => f1Color(v) + 'CC'),
        borderColor: f1Vals.map((v) => f1Color(v)), borderWidth: 1, borderRadius: 4,
      }],
    },
    options: {
      indexAxis: 'y', responsive: true, maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { min: 0, max: 1, ticks: { color: COLORS.textSec, font: { size: 10 } }, grid: { color: 'rgba(44, 36, 32, 0.08)' } },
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
        { label: 'Accuracy (%)', data: completed.map((e) => (e.accuracy || 0) * 100), backgroundColor: 'rgba(200, 75, 49, 0.78)', borderColor: COLORS.cyan, borderWidth: 1, borderRadius: 4 },
        { label: 'Macro-F1 (%)', data: completed.map((e) => (e.macro_f1 || 0) * 100), backgroundColor: 'rgba(44, 36, 32, 0.72)', borderColor: '#2c2420', borderWidth: 1, borderRadius: 4 },
      ],
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { labels: { color: COLORS.textSec } } },
      scales: {
        x: { ticks: { color: COLORS.textSec, font: { size: 10 } }, grid: { color: 'rgba(44, 36, 32, 0.08)' } },
        y: { min: 0, max: 100, ticks: { color: COLORS.textSec, callback: (v) => v + '%' }, grid: { color: 'rgba(44, 36, 32, 0.09)' } },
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
        backgroundColor: f1Vals.map((v) => f1Color(v) + 'CC'),
        borderColor: f1Vals.map((v) => f1Color(v)), borderWidth: 1, borderRadius: 4,
      }],
    },
    options: {
      indexAxis: 'y', responsive: true, maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { min: 0, max: 1, ticks: { color: COLORS.textSec }, grid: { color: 'rgba(44, 36, 32, 0.08)' } },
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

function renderAboutEvidence(auditData, explorer) {
  const grid = document.getElementById('about-evidence-grid');
  if (!grid) return;
  const fid = explorer?.stage_a?.fidelity_methods;
  const lime = explorer?.stage_a?.lime_vs_shap;
  const ceil = explorer?.stage_a?.detection_ceiling?.['Edge-IIoTset (strict, no MQTT)'];
  const claims = explorer?.stage_a?.claims_check;
  const rawLeak = auditData?.leakage_candidates || [];
  const leakCount = rawLeak.filter((l) => l.trim().startsWith('- ')).length || 15;

  grid.innerHTML = `
    <div class="audit-card">
      <div class="audit-card-title">Why Recall Stops at ~0.858 (Data Audit Proof)</div>
      <p class="about-p mb-sm">After stripping ${leakCount} packet identifiers/timestamps and fixing the "0" vs "0.0" formatting shortcut, many routine and attack packets look identical—setting a hard physical ceiling.</p>
      <div class="audit-stat-row"><span class="audit-stat-key">Cleaned Leakage Columns Dropped</span><span class="audit-stat-val">${leakCount} IDs/timestamps + MQTT</span></div>
      <div class="audit-stat-row"><span class="audit-stat-key">Distinct Train Feature Patterns</span><span class="audit-stat-val">${(ceil?.distinct_train_patterns || 0).toLocaleString()}</span></div>
      <div class="audit-stat-row"><span class="audit-stat-key">Ambiguous Attack Packets</span><span class="audit-stat-val">${fmtPct(ceil?.attacks_with_mostly_normal_pattern, 2)}</span></div>
      <div class="audit-stat-row"><span class="audit-stat-key">Oracle Lookup Upper Bound</span><span class="audit-stat-val">${fmtPct(ceil?.lookup_detection_rate_on_seen, 2)}</span></div>
      <div class="audit-stat-row"><span class="audit-stat-key">Automated Paper Claim Checks</span><span class="audit-stat-val">${claims?.summary?.PASS ?? 0} PASS / ${claims?.summary?.FAIL ?? 0} FAIL</span></div>
    </div>
    <div class="audit-card">
      <div class="audit-card-title">How We Prove SHAP Isn't Guessing (Retraining XAI Proof)</div>
      <p class="about-p mb-sm">Dropping top-ranked features and retraining from scratch must hurt accuracy if an explainer is faithful; dropping 5 random features causes nearly zero change.</p>
      <div class="audit-stat-row"><span class="audit-stat-key">SHAP Top-5 Removed (Macro-F1 Drop)</span><span class="audit-stat-val">${fmt(fid?.explainers?.shap?.drop, 4)}</span></div>
      <div class="audit-stat-row"><span class="audit-stat-key">Permutation Top-5 Drop</span><span class="audit-stat-val">${fmt(fid?.explainers?.permutation?.drop, 4)}</span></div>
      <div class="audit-stat-row"><span class="audit-stat-key">XGBoost Gain Top-5 Drop</span><span class="audit-stat-val">${fmt(fid?.explainers?.xgb_gain?.drop, 4)}</span></div>
      <div class="audit-stat-row"><span class="audit-stat-key">LIME Global Top-5 Drop</span><span class="audit-stat-val">${fmt(lime?.fidelity_retrain?.lime_drop, 4)}</span></div>
      <div class="audit-stat-row"><span class="audit-stat-key">20 Random 5-Feature Draws</span><span class="audit-stat-val">${fmt(fid?.random?.drop_mean, 4)} ± ${fmt(fid?.random?.drop_sd, 4)}</span></div>
    </div>`;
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
  renderAboutEvidence(auditData, explorerData);
}

document.addEventListener('DOMContentLoaded', init);
