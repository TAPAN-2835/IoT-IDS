/* ============================================================================
   IoT-IDS — Interactive 3D IoT Cybersecurity Digital Twin & Arch Explorer
   Uses locally vendored Three.js r147 with crisp HTML projected overlays,
   5 camera presets, zoom controls, 6-stage Guided Presentation Mode,
   WITH / WITHOUT IDS traffic comparison, live /api/predict tracer, and a
   responsive 2.5D SVG + vertical mobile schematic fallback.
   ============================================================================ */

(function () {
  'use strict';

  var prefersReduced = window.matchMedia &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  function escHtml(s) {
    return String(s)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  /* ── 1. Component Inspector Metadata (6 Beginner-Friendly Fields) ─────── */
  var DT_NODES = {
    camera: {
      tag: 'Stage 1 · IoT Endpoint',
      title: 'Smart Security Camera',
      purpose: 'Represents an IP camera streaming video frames and control signals on the smart-home or campus network.',
      enters: 'Scene visual events, device status heartbeats, and remote configuration queries.',
      inside: 'Encodes media streams and packetizes RTSP/TCP/UDP bursts into regular network flows.',
      comesOut: 'Continuous bursts of outbound video and control packets heading to the local gateway.',
      projectRole: 'Conceptual IoT traffic source illustrated in this Digital Twin (not a physical camera feed).'
    },
    sensor: {
      tag: 'Stage 1 · IoT Endpoint',
      title: 'Temperature & Motion Sensors',
      purpose: 'Lightweight low-power telemetry nodes reporting environment readings and trigger alerts.',
      enters: 'Ambient temperature/motion state changes and periodic polling acknowledgements.',
      inside: 'Formats compact numeric readings into short, periodic telemetry packets.',
      comesOut: 'Small, frequent telemetry packets sent toward the network gateway.',
      projectRole: 'Conceptual traffic source illustrating how compromised sensors can emit flood or scan anomalies.'
    },
    meter: {
      tag: 'Stage 1 · IoT Endpoint',
      title: 'Smart Electricity Meter',
      purpose: 'Utility telemetry device reporting voltage, power draw, and billing intervals.',
      enters: 'Grid load readings, meter clock syncs, and utility polling commands.',
      inside: 'Aggregates timed telemetry intervals into structured network messages.',
      comesOut: 'Steady interval packets with occasional command-response bursts.',
      projectRole: 'Conceptual endpoint representing critical infrastructure telemetry monitored by the IDS.'
    },
    industrial: {
      tag: 'Stage 1 · IoT Endpoint',
      title: 'Industrial IIoT Machine',
      purpose: 'High-value manufacturing controller exchanging machine-to-machine status and actuation traffic.',
      enters: 'PLC actuator commands, equipment telemetry, and supervisory polls.',
      inside: 'Coordinates deterministic control loops that can become targets of reconnaissance or floods.',
      comesOut: 'Higher-rate operational packets routed alongside consumer IoT traffic.',
      projectRole: 'Conceptual endpoint showing industrial traffic sharing the same gateway path.'
    },
    gateway: {
      tag: 'Stage 2 · Forwarding Node (Not Our Model)',
      title: 'Network Router / Gateway',
      purpose: 'Connects local IoT devices to external networks and forwards packets toward inspection or destination.',
      enters: 'Raw mixed traffic streams arriving from cameras, sensors, meters, and industrial controllers.',
      inside: 'Routes and aggregates packets across LAN/WAN interfaces — it does NOT run our CNN-GRU neural network.',
      comesOut: 'Forwarded traffic mirrored to IDS feature extraction (WITH IDS) or passing uninspected (WITHOUT IDS).',
      projectRole: 'Clarifies a key viva boundary: routers forward traffic; our trained CNN-GRU runs separately in the FastAPI backend.'
    },
    raspberry_pi: {
      tag: 'Proposed Future Edge Host (Not Active in Demo)',
      title: 'Raspberry Pi / Edge Computer',
      purpose: 'Illustrates a compact gateway-adjacent host proposed for future local deployment of lightweight IDS models.',
      enters: 'Mirrored LAN packet captures from the local router/gateway if deployed on-site.',
      inside: 'Proposed host option because the 79,169-parameter model is lightweight — no Raspberry Pi latency benchmarks are claimed here.',
      comesOut: 'Would emit local alert telemetry; in this project, live inference currently runs on the centralized FastAPI backend.',
      projectRole: 'Honest architectural scope marker: proposed future deployment target, distinct from our active FastAPI server.'
    },
    preprocessing: {
      tag: 'Stage 3 · Feature Extraction Engine',
      title: '51-Feature Preprocessing Unit',
      purpose: 'Transforms raw network flow statistics into clean, standardized numeric vectors ready for neural inference.',
      enters: 'Observed packet/flow attributes (timing, packet lengths, TCP flags, header counts, protocol mix).',
      inside: 'Applies the strict_no_mqtt pipeline: drops shortcut identifiers (MQTT strings/IPs/ports), encodes & scales 51 features.',
      comesOut: 'Fixed [1, 51] floating-point tensor routed directly into the CNN-GRU input layer.',
      projectRole: 'Implemented in the Python/FastAPI preprocessing & feature pipeline backed by Stage A leakage audits.'
    },
    cnn_gru: {
      tag: 'Stage 4 · Centerpiece Intelligence Engine',
      title: 'OUR CNN-GRU IDS MODEL',
      purpose: 'Hybrid deep neural network trained to distinguish benign IoT traffic from cyberattacks using 51 traffic features.',
      enters: 'Scaled [1, 51] strict_no_mqtt feature vector produced by Stage 3.',
      inside: 'Conv1D (64 filters, k=5) + MaxPool(2) extracts local feature motifs -> GRU (128 hidden) models ordered transitions -> Dense(32->1) Sigmoid.',
      comesOut: 'Calibrated attack probability in [0, 1] compared against decision threshold 0.59 to flag Normal or Attack.',
      projectRole: 'Actual trained PyTorch checkpoint (79,169 trainable parameters) running in this dashboard’s /api/predict endpoint.'
    },
    monitoring: {
      tag: 'Stage 5 · Verdict & Explainability Console',
      title: 'Normal & Attack Monitoring Outputs',
      purpose: 'Presents actionable detection alerts, probabilities, and per-feature SHAP explanations to analysts.',
      enters: 'Model probability score, binary verdict (threshold 0.59), latency measurement, and SHAP feature attributions.',
      inside: 'Separates benign traffic (Normal branch) from flagged threats (Attack branch) without claiming automatic firewall blocking.',
      comesOut: 'Interactive operator verdict card with attack probability, confidence, inference latency, and top contributing features.',
      projectRole: 'Real dashboard reporting layer rendered live whenever you run the demonstration.'
    }
  };

  /* ── 2. CNN-GRU Internal Architecture Metadata (Verified src/models.py) ─ */
  var ARCH_BLOCKS = {
    input: {
      step: 'Layer 1 · Input Tensor',
      title: '51 strict_no_mqtt Numerical Features [1, 51]',
      desc: 'Receives the 51 standardized protocol, packet-length, flag, and timing features. Identifier and MQTT-leakage columns are excluded so predictions rely on transport behavior.'
    },
    cnn: {
      step: 'Layer 2 · Spatial Pattern Extractor',
      title: 'Conv1d(1 -> 64, kernel=5) + BatchNorm + ReLU + MaxPool1d(2) + Dropout(0.2388)',
      desc: '1D convolutions slide across nearby traffic features to detect local signatures such as flag combinations and byte-rate bursts, halving length from 51 to 25 feature steps.'
    },
    gru: {
      step: 'Layer 3 · Sequential Feature Learner',
      title: 'GRU(input=64, hidden=128, 1 layer)',
      desc: 'Takes the [N, 25, 64] feature sequence from the CNN block and summarizes ordered multi-feature dependencies into a compact 128-dimensional representation.'
    },
    dense: {
      step: 'Layer 4 · Classifier Head & Threshold',
      title: 'Linear(128 -> 32) + ReLU + Dropout -> Linear(32 -> 1) + Sigmoid',
      desc: 'Compresses the 128-d GRU vector to a single attack probability P(attack). Compared against configured threshold 0.59 across all 79,169 trainable parameters.'
    },
    output: {
      step: 'Layer 5 · Decision Branches',
      title: 'Normal (P <= 0.59) vs. Attack Verdict (P > 0.59)',
      desc: 'Produces the final detection label, confidence, latency, and SHAP explanations for the monitoring dashboard. Detection alerts analysts without auto-blocking gateway traffic.'
    }
  };

  /* ── 3. Guided Presentation Mode (6 Viva-Ready Stages) ────────────────── */
  var PRES_STAGES = [
    {
      node: 'camera',
      preset: 'devices',
      title: '1. IoT Devices Generate Mixed Network Traffic',
      caption: 'Smart cameras, environment sensors, electricity meters, and IIoT machines continuously transmit telemetry and control packets toward the local router.'
    },
    {
      node: 'gateway',
      preset: 'gateway',
      title: '2. Network Gateway Forwards Traffic (Not the Model)',
      caption: 'The router forwards LAN/WAN packets and mirrors traffic for analysis. Our CNN-GRU model does not live inside the router; Raspberry Pi is shown solely as a proposed future edge host.'
    },
    {
      node: 'preprocessing',
      preset: 'model',
      title: '3. Feature Extraction Creates 51 strict_no_mqtt Features',
      caption: 'Observed traffic properties are converted into 51 cleaned, scaled numerical features—stripping shortcut IP, port, and MQTT identifiers.'
    },
    {
      node: 'cnn_gru',
      preset: 'model',
      title: '4. OUR CNN-GRU IDS MODEL Analyzes Patterns & Sequences',
      caption: 'Our compact 79,169-parameter PyTorch CNN-GRU processes [1, 51] inputs through Conv1D + MaxPool, GRU(128), and Dense layers at threshold 0.59.'
    },
    {
      node: 'monitoring',
      preset: 'outputs',
      title: '5. Normal vs. Attack Classification Verdict',
      caption: 'Samples scoring <= 0.59 route to the Normal Traffic branch; samples > 0.59 trigger the Attack Detected alert branch for operator visibility.'
    },
    {
      node: 'monitoring',
      preset: 'full',
      title: '6. Monitoring, SHAP Explainability & Full Network View',
      caption: 'The monitoring interface displays verdict, confidence, latency, and SHAP feature reasons—highlighting threats without claiming autonomous blocking. Try Live Demo next!'
    }
  ];

  var CAMERA_PRESETS = {
    full:    { theta: 0.02,  phi: 0.94, r: 18.2, tx: 0.0,  ty: 0.55, tz: 0.2 },
    devices: { theta: 0.44,  phi: 1.00, r: 9.2,  tx: -6.8, ty: 0.70, tz: 0.2 },
    gateway: { theta: 0.14,  phi: 0.96, r: 8.4,  tx: -2.5, ty: 0.65, tz: 1.2 },
    model:   { theta: -0.16, phi: 0.95, r: 8.2,  tx: 2.0,  ty: 0.95, tz: 0.0 },
    outputs: { theta: -0.36, phi: 0.98, r: 8.8,  tx: 6.2,  ty: 0.85, tz: 0.0 }
  };

  /* ── Shared UI State ──────────────────────────────────────────────────── */
  var state = {
    mode: 'with',             // 'with' | 'without'
    selectedNode: 'cnn_gru',
    archKey: 'input',
    sampleKind: 'attack',
    useFallback: false,
    preset: 'full',
    presActive: false,
    presIdx: 0,
    presPaused: false,
    presTimer: null,
    livePulse: {
      active: false,
      phase: 'idle',          // 'idle' | 'analyzing' | 'verdict'
      verdict: null,          // 'NORMAL' | 'ATTACK'
      until: 0
    }
  };

  function byId(id) { return document.getElementById(id); }

  /* ── Inspector Renderer (6 Fields + Optional Internal Architecture) ────── */
  function renderInspector(nodeKey) {
    state.selectedNode = DT_NODES[nodeKey] ? nodeKey : 'cnn_gru';
    var d = DT_NODES[state.selectedNode];
    var box = byId('dt-inspector');
    if (box) {
      var archHtml = '';
      if (state.selectedNode === 'cnn_gru') {
        var ab = ARCH_BLOCKS[state.archKey] || ARCH_BLOCKS.input;
        archHtml =
          '<div class="dti-arch-pills">' +
            '<div class="dti-arch-title">Inspect CNN-GRU Internals</div>' +
            '<div class="dti-arch-row">' +
              '<button type="button" class="dti-arch-pill' + (state.archKey === 'input' ? ' active' : '') + '" data-dti-arch="input">51 Inputs</button>' +
              '<button type="button" class="dti-arch-pill' + (state.archKey === 'cnn' ? ' active' : '') + '" data-dti-arch="cnn">CNN (64)</button>' +
              '<button type="button" class="dti-arch-pill' + (state.archKey === 'gru' ? ' active' : '') + '" data-dti-arch="gru">GRU (128)</button>' +
              '<button type="button" class="dti-arch-pill' + (state.archKey === 'dense' ? ' active' : '') + '" data-dti-arch="dense">Dense</button>' +
              '<button type="button" class="dti-arch-pill' + (state.archKey === 'output' ? ' active' : '') + '" data-dti-arch="output">Verdict</button>' +
            '</div>' +
            '<div class="dti-arch-note"><strong>' + escHtml(ab.title) + ':</strong> ' + escHtml(ab.desc) + '</div>' +
          '</div>';
      }

      box.innerHTML =
        '<div class="dti-tag">' + escHtml(d.tag) + '</div>' +
        '<h3 class="dti-title">' + escHtml(d.title) + '</h3>' +
        '<p class="dti-role">' + escHtml(d.purpose) + '</p>' +
        '<div class="dti-meta">' +
          '<div class="dti-meta-item"><span>What Enters</span><strong>' + escHtml(d.enters) + '</strong></div>' +
          '<div class="dti-meta-item"><span>What Comes Out</span><strong>' + escHtml(d.comesOut) + '</strong></div>' +
          '<div class="dti-meta-item is-wide"><span>What Happens Inside</span><strong>' + escHtml(d.inside) + '</strong></div>' +
          '<div class="dti-meta-item is-wide"><span>Role in Project</span><strong>' + escHtml(d.projectRole) + '</strong></div>' +
        '</div>' +
        archHtml;

      box.querySelectorAll('[data-dti-arch]').forEach(function (btn) {
        btn.addEventListener('click', function () {
          selectArchBlock(btn.getAttribute('data-dti-arch'));
        });
      });
    }

    document.querySelectorAll('[data-dt-node]').forEach(function (btn) {
      var active = btn.getAttribute('data-dt-node') === state.selectedNode;
      btn.classList.toggle('active', active);
      btn.setAttribute('aria-pressed', active ? 'true' : 'false');
    });

    document.querySelectorAll('.dt-fb-node, .dt-mob-card, .dt-mob-verdict').forEach(function (el) {
      var target = el.getAttribute('data-fb-node');
      el.classList.toggle('is-selected', target === state.selectedNode);
    });

    document.querySelectorAll('.dt-html-label').forEach(function (lbl) {
      var target = lbl.getAttribute('data-label-node');
      lbl.classList.toggle('is-selected', target === state.selectedNode);
    });
  }

  /* ── Mode Banner Updater ──────────────────────────────────────────────── */
  function updateModeBanner() {
    var banner = byId('dt-mode-note');
    if (!banner) return;
    if (state.mode === 'without') {
      banner.className = 'dt-mode-banner is-without';
      banner.innerHTML =
        '<strong>WITHOUT IDS (Unmonitored Path):</strong> ' +
        'Without an intrusion detection system monitoring the traffic, suspicious activity may pass without being identified. ' +
        '<span class="dt-mode-sub">Network topology stays identical; packets bypass feature extraction and our CNN-GRU engine.</span>';
    } else {
      banner.className = 'dt-mode-banner is-with';
      banner.innerHTML =
        '<strong>WITH CNN-GRU IDS (Active Detection Flow):</strong> ' +
        'Our CNN-GRU IDS analyses the extracted traffic features and classifies the sample as Normal or Attack. ' +
        '<span class="dt-mode-sub">Note: The model detects &amp; flags anomalies for monitoring—it does not automatically block router traffic.</span>';
    }
    var fb = byId('dt-fallback-wrap');
    if (fb) fb.setAttribute('data-mode', state.mode);
  }

  /* ── Responsive 2.5D SVG + Vertical Mobile Fallback Renderer ──────────── */
  function ensureFallbackDOM() {
    var fb = byId('dt-fallback-wrap');
    if (!fb || fb.dataset.built === '1') return;
    fb.dataset.built = '1';
    fb.innerHTML =
      '<div class="dt-fb-topbar">' +
        '<span class="dt-fb-cap">Interactive 2.5D Architecture Schematic · Tap any component to inspect</span>' +
        '<span class="dt-fb-pill is-idle" id="dt-fb-status">Flow Active</span>' +
      '</div>' +
      '<svg class="dt-fb-svg" viewBox="0 0 880 355" role="img" aria-label="2.5D IoT Network and CNN-GRU IDS Schematic">' +
        '<defs>' +
          '<marker id="arr-cyan" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 1 L9 5 L0 9 Z" fill="#38bdf8"/></marker>' +
          '<marker id="arr-amber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 1 L9 5 L0 9 Z" fill="#f59e0b"/></marker>' +
          '<marker id="arr-indigo" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 1 L9 5 L0 9 Z" fill="#818cf8"/></marker>' +
          '<marker id="arr-green" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 1 L9 5 L0 9 Z" fill="#10b981"/></marker>' +
          '<marker id="arr-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 1 L9 5 L0 9 Z" fill="#ef4444"/></marker>' +
        '</defs>' +
        '<rect x="1" y="1" width="878" height="353" rx="12" fill="#09111e" stroke="#1e293b"/>' +
        '<g opacity="0.2"><path d="M0 70 H880 M0 140 H880 M0 210 H880 M0 280 H880" stroke="#1e293b"/><path d="M180 0 V355 M360 0 V355 M560 0 V355 M730 0 V355" stroke="#1e293b"/></g>' +
        '<g stroke="#38bdf8" stroke-width="2" fill="none">' +
          '<path d="M148 52 L222 140" marker-end="url(#arr-cyan)"/><path d="M148 118 L222 148" marker-end="url(#arr-cyan)"/>' +
          '<path d="M148 184 L222 162" marker-end="url(#arr-cyan)"/><path d="M148 250 L222 174" marker-end="url(#arr-cyan)"/>' +
        '</g>' +
        '<path d="M294 198 L294 252" stroke="#f59e0b" stroke-width="2" stroke-dasharray="5 5" fill="none" marker-end="url(#arr-amber)"/>' +
        '<g class="dt-path-without">' +
          '<path d="M352 142 C465 36, 610 36, 718 110" stroke="#f59e0b" stroke-width="2.6" stroke-dasharray="7 6" fill="none" marker-end="url(#arr-amber)"/>' +
          '<text x="530" y="34" fill="#fbbf24" font-size="11.5" font-weight="700" text-anchor="middle">WITHOUT IDS: Unmonitored Traffic Bypass (Suspicious Activity Unidentified)</text>' +
        '</g>' +
        '<g class="dt-path-with">' +
          '<path d="M358 156 L396 156" stroke="#38bdf8" stroke-width="2.4" fill="none" marker-end="url(#arr-cyan)"/>' +
          '<path d="M518 156 L556 156" stroke="#818cf8" stroke-width="2.4" fill="none" marker-end="url(#arr-indigo)"/>' +
          '<path d="M708 136 L748 100" stroke="#10b981" stroke-width="2.4" fill="none" marker-end="url(#arr-green)"/>' +
          '<path d="M708 176 L748 214" stroke="#ef4444" stroke-width="2.4" fill="none" marker-end="url(#arr-red)"/>' +
        '</g>' +
        '<g class="dt-fb-node" data-fb-node="camera"><rect x="20" y="28" width="126" height="48" rx="8" fill="#111c30" stroke="#334155"/><text x="32" y="50" fill="#f8fafc" font-size="12" font-weight="700">Smart Camera</text><text x="32" y="66" fill="#94a3b8" font-size="10">Video Stream</text></g>' +
        '<g class="dt-fb-node" data-fb-node="sensor"><rect x="20" y="94" width="126" height="48" rx="8" fill="#111c30" stroke="#334155"/><text x="32" y="116" fill="#f8fafc" font-size="12" font-weight="700">IoT Sensors</text><text x="32" y="132" fill="#94a3b8" font-size="10">Temp &amp; Motion</text></g>' +
        '<g class="dt-fb-node" data-fb-node="meter"><rect x="20" y="160" width="126" height="48" rx="8" fill="#111c30" stroke="#334155"/><text x="32" y="182" fill="#f8fafc" font-size="12" font-weight="700">Smart Meter</text><text x="32" y="198" fill="#94a3b8" font-size="10">Power Grid</text></g>' +
        '<g class="dt-fb-node" data-fb-node="industrial"><rect x="20" y="226" width="126" height="48" rx="8" fill="#111c30" stroke="#334155"/><text x="32" y="248" fill="#f8fafc" font-size="12" font-weight="700">Industrial IIoT</text><text x="32" y="264" fill="#94a3b8" font-size="10">Plant Machine</text></g>' +
        '<g class="dt-fb-node" data-fb-node="gateway"><rect x="226" y="112" width="132" height="86" rx="10" fill="#132238" stroke="#38bdf8"/><text x="292" y="146" fill="#e0f2fe" font-size="12.5" font-weight="700" text-anchor="middle">Gateway / Router</text><text x="292" y="164" fill="#7dd3fc" font-size="10.5" text-anchor="middle">Forwards Traffic</text><text x="292" y="181" fill="#fbbf24" font-size="10" font-weight="700" text-anchor="middle">Not Our Model</text></g>' +
        '<g class="dt-fb-node" data-fb-node="raspberry_pi"><rect x="218" y="256" width="152" height="58" rx="8" fill="#0f2419" stroke="#f59e0b" stroke-dasharray="5 3"/><text x="294" y="279" fill="#fde68a" font-size="11.5" font-weight="700" text-anchor="middle">Raspberry Pi Edge</text><text x="294" y="296" fill="#94a3b8" font-size="10" text-anchor="middle">Proposed Future Host</text></g>' +
        '<g class="dt-fb-node dt-ids-only" data-fb-node="preprocessing"><rect x="398" y="112" width="120" height="86" rx="10" fill="#111e33" stroke="#6366f1"/><text x="458" y="144" fill="#e0e7ff" font-size="12" font-weight="700" text-anchor="middle">Feature Extract</text><text x="458" y="162" fill="#a5b4fc" font-size="11" font-weight="700" text-anchor="middle">51 Features</text><text x="458" y="179" fill="#94a3b8" font-size="9.5" text-anchor="middle">strict_no_mqtt</text></g>' +
        '<g class="dt-fb-node dt-ids-only is-selected" data-fb-node="cnn_gru"><rect x="558" y="98" width="150" height="114" rx="12" fill="#1e1b4b" stroke="#818cf8" stroke-width="2.2"/><text x="633" y="130" fill="#e0e7ff" font-size="11.5" font-weight="700" text-anchor="middle">OUR CNN-GRU IDS</text><text x="633" y="150" fill="#c7d2fe" font-size="11" text-anchor="middle">79,169 Params</text><text x="633" y="168" fill="#38bdf8" font-size="11" font-weight="700" text-anchor="middle">Threshold: 0.59</text><text x="633" y="190" fill="#a5b4fc" font-size="9.5" text-anchor="middle">Conv1D + GRU + Dense</text></g>' +
        '<g class="dt-fb-node" data-fb-node="monitoring"><rect x="750" y="66" width="112" height="58" rx="8" fill="#064e3b" stroke="#10b981"/><text x="806" y="92" fill="#d1fae5" font-size="12" font-weight="700" text-anchor="middle">Normal</text><text x="806" y="109" fill="#6ee7b7" font-size="10" text-anchor="middle">Benign Flow</text></g>' +
        '<g class="dt-fb-node" data-fb-node="monitoring"><rect x="750" y="186" width="112" height="58" rx="8" fill="#7f1d1d" stroke="#ef4444"/><text x="806" y="212" fill="#fee2e2" font-size="12" font-weight="700" text-anchor="middle">Attack</text><text x="806" y="229" fill="#fca5a5" font-size="10" text-anchor="middle">Threat Alert</text></g>' +
      '</svg>' +
      /* Mobile Vertical Step Flow (visible on <= 720px viewports) */
      '<div class="dt-mob-flow" aria-label="Mobile Vertical IoT Network Flow">' +
        '<button type="button" class="dt-mob-card" data-fb-node="camera"><strong>1. IoT Devices (Traffic Sources)</strong><span>Smart Camera, Sensors, Smart Meter &amp; Industrial IIoT generate traffic toward the gateway.</span></button>' +
        '<div class="dt-mob-arrow">&darr;</div>' +
        '<button type="button" class="dt-mob-card" data-fb-node="gateway"><strong>2. Network Gateway (Not Our Model)</strong><span>Connects devices and forwards traffic to the IDS pipeline.</span></button>' +
        '<button type="button" class="dt-mob-card is-pi" data-fb-node="raspberry_pi"><strong>Proposed Edge Option: Raspberry Pi</strong><span>Future hardware deployment concept; live demo runs on FastAPI backend.</span></button>' +
        '<div class="dt-mob-arrow">&darr;</div>' +
        '<button type="button" class="dt-mob-card dt-ids-only" data-fb-node="preprocessing"><strong>3. Feature Extraction Unit</strong><span>Converts traffic into 51 selected strict_no_mqtt numerical features.</span></button>' +
        '<div class="dt-mob-arrow dt-ids-only">&darr;</div>' +
        '<button type="button" class="dt-mob-card is-core is-selected dt-ids-only" data-fb-node="cnn_gru"><strong>4. OUR CNN-GRU IDS MODEL</strong><span>79,169 trainable parameters · Conv1D + GRU + Dense · Threshold: 0.59</span></button>' +
        '<div class="dt-mob-arrow">&darr;</div>' +
        '<div class="dt-mob-split">' +
          '<button type="button" class="dt-mob-verdict ok" data-fb-node="monitoring">Normal Traffic<br><small style="font-weight:500;">P &le; 0.59</small></button>' +
          '<button type="button" class="dt-mob-verdict atk" data-fb-node="monitoring">Attack Detected<br><small style="font-weight:500;">Alert Triggered (&gt; 0.59)</small></button>' +
        '</div>' +
      '</div>';

    fb.querySelectorAll('[data-fb-node]').forEach(function (g) {
      g.addEventListener('click', function () {
        renderInspector(g.getAttribute('data-fb-node'));
      });
    });
  }

  function updateFallbackStatus(text, kind) {
    var pill = byId('dt-fb-status');
    if (!pill) return;
    pill.textContent = text;
    pill.className = 'dt-fb-pill ' + kind;
  }

  /* ── Interactive 3D Three.js Scene Manager ────────────────────────────── */
  var sceneMgr = null;

  function initThreeScene() {
    var wrap = byId('dt-canvas-wrap');
    var labelsLayer = byId('dt-labels-layer');
    var viewportBox = byId('dt-viewport-box');
    if (!wrap || !window.THREE) return false;
    var THREE = window.THREE;

    var renderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
    } catch (e) {
      return false;
    }

    var w = wrap.clientWidth || 760;
    var h = wrap.clientHeight || 430;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(w, h);
    wrap.innerHTML = '';
    wrap.appendChild(renderer.domElement);

    var scene = new THREE.Scene();
    scene.background = new THREE.Color(0x09111e);
    scene.fog = new THREE.FogExp2(0x09111e, 0.021);

    var camera = new THREE.PerspectiveCamera(41, w / h, 0.1, 100);
    var camTarget = new THREE.Vector3(0.0, 0.55, 0.2);
    var sph = { theta: 0.02, phi: 0.94, r: 18.2 };
    var tweenTo = null;

    function syncCamera() {
      sph.phi = Math.max(0.32, Math.min(1.42, sph.phi));
      sph.r = Math.max(6.8, Math.min(25, sph.r));
      camera.position.set(
        camTarget.x + sph.r * Math.sin(sph.phi) * Math.sin(sph.theta),
        camTarget.y + sph.r * Math.cos(sph.phi),
        camTarget.z + sph.r * Math.sin(sph.phi) * Math.cos(sph.theta)
      );
      camera.lookAt(camTarget);
    }
    syncCamera();

    // Studio Lighting (Restrained deep navy + cool cyan + subtle key light)
    scene.add(new THREE.AmbientLight(0xdbeafe, 0.88));
    var dirLight = new THREE.DirectionalLight(0xffffff, 1.05);
    dirLight.position.set(6, 15, 11);
    scene.add(dirLight);
    var rimLight = new THREE.PointLight(0x38bdf8, 1.15, 22);
    rimLight.position.set(-4, 5, -5);
    scene.add(rimLight);
    var coreGlowLight = new THREE.PointLight(0x818cf8, 1.45, 14);
    coreGlowLight.position.set(3.4, 2.8, 0);
    scene.add(coreGlowLight);

    var floorGrid = new THREE.GridHelper(32, 32, 0x1e3a5f, 0x111d30);
    floorGrid.position.y = -0.02;
    scene.add(floorGrid);

    // Soft glowing floor zone pads so groups read effortlessly
    function addFloorPad(x, z, pw, pd, color) {
      var pad = new THREE.Mesh(
        new THREE.BoxGeometry(pw, 0.04, pd),
        new THREE.MeshBasicMaterial({ color: color, transparent: true, opacity: 0.16 })
      );
      pad.position.set(x, 0.01, z);
      scene.add(pad);
    }
    addFloorPad(-7.2, 0.1, 3.0, 9.6, 0x38bdf8);   // IoT zone
    addFloorPad(-3.2, 0.0, 2.5, 3.0, 0x0ea5e9);   // Gateway
    addFloorPad(-1.5, 3.7, 2.4, 2.0, 0xf59e0b);   // Raspberry Pi proposed
    addFloorPad(-0.1, 0.0, 2.6, 3.2, 0x6366f1);   // 51 Features
    addFloorPad(3.4, 0.0, 3.4, 3.8, 0x818cf8);    // CNN-GRU Centerpiece

    // Selection highlight ring beneath active 3D object
    var selHalo = new THREE.Mesh(
      new THREE.RingGeometry(1.15, 1.38, 40),
      new THREE.MeshBasicMaterial({ color: 0x38bdf8, side: THREE.DoubleSide, transparent: true, opacity: 0.78 })
    );
    selHalo.rotation.x = -Math.PI / 2;
    selHalo.position.set(3.4, 0.06, 0);
    scene.add(selHalo);

    var pickables = [];
    var nodeRefs = {};
    var nodeAnchors = {
      camera:        new THREE.Vector3(-7.2, 0.06, -3.4),
      sensor:        new THREE.Vector3(-7.2, 0.06, -1.1),
      meter:         new THREE.Vector3(-7.2, 0.06, 1.25),
      industrial:    new THREE.Vector3(-7.2, 0.06, 3.6),
      gateway:       new THREE.Vector3(-3.2, 0.06, 0.0),
      raspberry_pi:  new THREE.Vector3(-1.5, 0.06, 3.7),
      preprocessing: new THREE.Vector3(-0.1, 0.06, 0.0),
      cnn_gru:       new THREE.Vector3(3.4,  0.06, 0.0),
      monitoring:    new THREE.Vector3(7.2,  0.06, 0.0)
    };

    function markGroup(group, key) {
      group.userData.dtNode = key;
      group.traverse(function (child) {
        if (child.isMesh) {
          child.userData.dtNode = key;
          pickables.push(child);
        }
      });
      nodeRefs[key] = group;
      scene.add(group);
    }

    var darkSlate = new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.45, metalness: 0.35 });
    var steelMat  = new THREE.MeshStandardMaterial({ color: 0x64748b, roughness: 0.32, metalness: 0.72 });
    var cyanGlass = new THREE.MeshStandardMaterial({ color: 0x38bdf8, emissive: 0x0284c7, emissiveIntensity: 0.65, roughness: 0.25 });

    // 1. Smart Security Camera (Wall pole + angled body + optic lens + rec LED)
    var camGrp = new THREE.Group();
    camGrp.position.set(-7.2, 0, -3.4);
    var camBase = new THREE.Mesh(new THREE.CylinderGeometry(0.45, 0.55, 0.14, 24), darkSlate);
    camBase.position.y = 0.07; camGrp.add(camBase);
    var camPost = new THREE.Mesh(new THREE.CylinderGeometry(0.11, 0.11, 0.88, 16), steelMat);
    camPost.position.set(-0.2, 0.5, 0); camGrp.add(camPost);
    var camBody = new THREE.Mesh(new THREE.BoxGeometry(0.95, 0.52, 0.58),
      new THREE.MeshStandardMaterial({ color: 0xe2e8f0, roughness: 0.38, metalness: 0.2 }));
    camBody.position.set(0.05, 0.92, 0); camBody.rotation.z = -0.1; camGrp.add(camBody);
    var lensRim = new THREE.Mesh(new THREE.CylinderGeometry(0.22, 0.24, 0.34, 24), darkSlate);
    lensRim.rotation.z = Math.PI / 2; lensRim.position.set(0.62, 0.87, 0); camGrp.add(lensRim);
    var optic = new THREE.Mesh(new THREE.CylinderGeometry(0.16, 0.16, 0.05, 24), cyanGlass);
    optic.rotation.z = Math.PI / 2; optic.position.set(0.80, 0.86, 0); camGrp.add(optic);
    var recLed = new THREE.Mesh(new THREE.SphereGeometry(0.06, 12, 12),
      new THREE.MeshBasicMaterial({ color: 0xef4444 }));
    recLed.position.set(0.32, 1.19, 0.22); camGrp.add(recLed);
    markGroup(camGrp, 'camera');

    // 2. IoT Sensor Pod (Dome sensor hub + probe + antenna + glow collar)
    var sensGrp = new THREE.Group();
    sensGrp.position.set(-7.2, 0, -1.1);
    var sPuck = new THREE.Mesh(new THREE.CylinderGeometry(0.56, 0.62, 0.36, 24),
      new THREE.MeshStandardMaterial({ color: 0x0f766e, roughness: 0.35 }));
    sPuck.position.y = 0.18; sensGrp.add(sPuck);
    var sDome = new THREE.Mesh(new THREE.SphereGeometry(0.4, 20, 14, 0, Math.PI * 2, 0, Math.PI / 2),
      new THREE.MeshStandardMaterial({ color: 0x99f6e4, emissive: 0x14b8a6, emissiveIntensity: 0.45 }));
    sDome.position.y = 0.36; sensGrp.add(sDome);
    var sProbe1 = new THREE.Mesh(new THREE.CylinderGeometry(0.035, 0.035, 0.56, 10), steelMat);
    sProbe1.position.set(-0.24, 0.62, 0.18); sensGrp.add(sProbe1);
    var sProbe2 = sProbe1.clone();
    sProbe2.position.set(0.24, 0.56, -0.18); sensGrp.add(sProbe2);
    markGroup(sensGrp, 'sensor');

    // 3. Smart Electricity Meter (Standing utility cabinet + backlit LCD face + conduits)
    var meterGrp = new THREE.Group();
    meterGrp.position.set(-7.2, 0, 1.25);
    var mPlinth = new THREE.Mesh(new THREE.BoxGeometry(0.82, 1.12, 0.62),
      new THREE.MeshStandardMaterial({ color: 0x334155, roughness: 0.45, metalness: 0.3 }));
    mPlinth.position.y = 0.56; meterGrp.add(mPlinth);
    var mFace = new THREE.Mesh(new THREE.BoxGeometry(0.06, 0.46, 0.46),
      new THREE.MeshStandardMaterial({ color: 0x0c4a6e, emissive: 0x0ea5e9, emissiveIntensity: 0.55 }));
    mFace.position.set(0.42, 0.72, 0); meterGrp.add(mFace);
    var mConduit = new THREE.Mesh(new THREE.CylinderGeometry(0.11, 0.11, 0.4, 14), steelMat);
    mConduit.position.set(0, 1.3, 0); meterGrp.add(mConduit);
    markGroup(meterGrp, 'meter');

    // 4. Industrial IIoT Machine (Chassis + dual pressurized cylinders + smokestack + status ring)
    var indGrp = new THREE.Group();
    indGrp.position.set(-7.2, 0, 3.6);
    var iBase = new THREE.Mesh(new THREE.BoxGeometry(1.18, 0.55, 1.12),
      new THREE.MeshStandardMaterial({ color: 0x475569, roughness: 0.5, metalness: 0.5 }));
    iBase.position.y = 0.28; indGrp.add(iBase);
    var iStripe = new THREE.Mesh(new THREE.BoxGeometry(1.21, 0.1, 1.15),
      new THREE.MeshStandardMaterial({ color: 0xf59e0b, roughness: 0.4 }));
    iStripe.position.y = 0.56; indGrp.add(iStripe);
    var iCyl = new THREE.Mesh(new THREE.CylinderGeometry(0.28, 0.28, 0.75, 20), steelMat);
    iCyl.position.set(-0.22, 0.96, -0.2); indGrp.add(iCyl);
    var iStack = new THREE.Mesh(new THREE.CylinderGeometry(0.14, 0.17, 1.0, 16), darkSlate);
    iStack.position.set(0.28, 1.08, 0.22); indGrp.add(iStack);
    var iCore = new THREE.Mesh(new THREE.TorusGeometry(0.24, 0.06, 12, 24), cyanGlass);
    iCore.rotation.y = Math.PI / 2; iCore.position.set(0.62, 0.34, 0); indGrp.add(iCore);
    markGroup(indGrp, 'industrial');

    // 5. Network Router / Gateway (Wide chassis + 4 angled antennae + port LEDs)
    var gwGrp = new THREE.Group();
    gwGrp.position.set(-3.2, 0, 0);
    var gwBody = new THREE.Mesh(new THREE.BoxGeometry(1.6, 0.48, 1.7),
      new THREE.MeshStandardMaterial({ color: 0x16243b, roughness: 0.35, metalness: 0.45 }));
    gwBody.position.y = 0.28; gwGrp.add(gwBody);
    var gwTopBar = new THREE.Mesh(new THREE.BoxGeometry(1.42, 0.08, 1.48),
      new THREE.MeshStandardMaterial({ color: 0x0284c7, emissive: 0x0284c7, emissiveIntensity: 0.45 }));
    gwTopBar.position.y = 0.54; gwGrp.add(gwTopBar);
    [[-0.62, -0.68], [-0.62, 0.68], [0.62, -0.68], [0.62, 0.68]].forEach(function (pt, idx) {
      var ant = new THREE.Mesh(new THREE.CylinderGeometry(0.045, 0.065, 1.05, 12), steelMat);
      ant.position.set(pt[0], 0.98, pt[1]);
      ant.rotation.z = idx < 2 ? 0.16 : -0.16;
      gwGrp.add(ant);
    });
    for (var l = -2; l <= 2; l++) {
      var portLed = new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.06, 0.12),
        new THREE.MeshBasicMaterial({ color: l === 0 ? 0x10b981 : 0x38bdf8 }));
      portLed.position.set(0.81, 0.28, l * 0.26);
      gwGrp.add(portLed);
    }
    markGroup(gwGrp, 'gateway');

    // 6. Raspberry Pi / Edge Computer (Green PCB + metallic USB/RJ45 + GPIO header + silver SoC)
    var piGrp = new THREE.Group();
    piGrp.position.set(-1.5, 0, 3.7);
    var piPedestal = new THREE.Mesh(new THREE.BoxGeometry(1.75, 0.18, 1.15), darkSlate);
    piPedestal.position.y = 0.09; piGrp.add(piPedestal);
    var piBoard = new THREE.Mesh(new THREE.BoxGeometry(1.55, 0.09, 0.98),
      new THREE.MeshStandardMaterial({ color: 0x15803d, roughness: 0.45, metalness: 0.12 }));
    piBoard.position.y = 0.23; piGrp.add(piBoard);
    var piSoc = new THREE.Mesh(new THREE.BoxGeometry(0.36, 0.09, 0.36), steelMat);
    piSoc.position.set(-0.1, 0.31, 0.05); piGrp.add(piSoc);
    var piGpio = new THREE.Mesh(new THREE.BoxGeometry(0.92, 0.14, 0.14),
      new THREE.MeshStandardMaterial({ color: 0xf59e0b, roughness: 0.35, metalness: 0.55 }));
    piGpio.position.set(-0.15, 0.33, -0.34); piGrp.add(piGpio);
    var piUsb = new THREE.Mesh(new THREE.BoxGeometry(0.32, 0.3, 0.32), steelMat);
    piUsb.position.set(0.56, 0.42, -0.18); piGrp.add(piUsb);
    var piEth = piUsb.clone();
    piEth.position.set(0.56, 0.40, 0.22); piGrp.add(piEth);
    markGroup(piGrp, 'raspberry_pi');

    // 7. Feature Extraction Engine (51 strict_no_mqtt blades + numeric ring)
    var prepGrp = new THREE.Group();
    prepGrp.position.set(-0.1, 0, 0);
    var prepBase = new THREE.Mesh(new THREE.CylinderGeometry(0.92, 1.02, 0.22, 6), darkSlate);
    prepBase.position.y = 0.11; prepGrp.add(prepBase);
    for (var b = 0; b < 3; b++) {
      var blade = new THREE.Mesh(new THREE.BoxGeometry(1.15, 0.24, 1.38),
        new THREE.MeshStandardMaterial({
          color: 0x1e293b, emissive: 0x4f46e5, emissiveIntensity: 0.22 + b * 0.14, roughness: 0.3
        }));
      blade.position.y = 0.36 + b * 0.32;
      prepGrp.add(blade);
    }
    var prepHalo = new THREE.Mesh(new THREE.TorusGeometry(0.75, 0.045, 10, 32),
      new THREE.MeshBasicMaterial({ color: 0x818cf8 }));
    prepHalo.rotation.x = Math.PI / 2; prepHalo.position.y = 1.25; prepGrp.add(prepHalo);
    markGroup(prepGrp, 'preprocessing');

    // 8. CENTRAL SHOWPIECE: OUR CNN-GRU IDS MODEL (79,169 params · Thr 0.59)
    var modelGrp = new THREE.Group();
    modelGrp.position.set(3.4, 0, 0);
    var ped1 = new THREE.Mesh(new THREE.CylinderGeometry(1.48, 1.62, 0.24, 32), darkSlate);
    ped1.position.y = 0.12; modelGrp.add(ped1);
    var pedGlow = new THREE.Mesh(new THREE.TorusGeometry(1.42, 0.055, 12, 40),
      new THREE.MeshBasicMaterial({ color: 0x38bdf8 }));
    pedGlow.rotation.x = Math.PI / 2; pedGlow.position.y = 0.26; modelGrp.add(pedGlow);
    var towerMat = new THREE.MeshStandardMaterial({
      color: 0x312e81, emissive: 0x4f46e5, emissiveIntensity: 0.55, roughness: 0.22, metalness: 0.4
    });
    var coreTower = new THREE.Mesh(new THREE.CylinderGeometry(0.72, 0.92, 1.28, 8), towerMat);
    coreTower.position.y = 0.88; modelGrp.add(coreTower);
    var neuralCoreMat = new THREE.MeshStandardMaterial({
      color: 0x38bdf8, emissive: 0x6366f1, emissiveIntensity: 0.95, roughness: 0.15, metalness: 0.25
    });
    var neuralCore = new THREE.Mesh(new THREE.OctahedronGeometry(0.64, 1), neuralCoreMat);
    neuralCore.position.y = 1.85; modelGrp.add(neuralCore);
    var convRing = new THREE.Mesh(new THREE.TorusGeometry(1.06, 0.055, 12, 42),
      new THREE.MeshBasicMaterial({ color: 0x38bdf8 }));
    convRing.position.y = 1.85; convRing.rotation.x = 1.1; modelGrp.add(convRing);
    var gruRing = new THREE.Mesh(new THREE.TorusGeometry(0.92, 0.045, 12, 42),
      new THREE.MeshBasicMaterial({ color: 0xc084fc }));
    gruRing.position.y = 1.85; gruRing.rotation.y = 1.1; modelGrp.add(gruRing);
    markGroup(modelGrp, 'cnn_gru');

    // 9. Monitoring Consoles (Normal Emerald vs Attack Red)
    function makeMonitor(z, colorHex, emissiveHex) {
      var g = new THREE.Group();
      g.position.set(7.2, 0, z);
      var stand = new THREE.Mesh(new THREE.CylinderGeometry(0.46, 0.58, 0.65, 20), darkSlate);
      stand.position.y = 0.32; g.add(stand);
      var bezel = new THREE.Mesh(new THREE.BoxGeometry(0.24, 1.05, 1.48), darkSlate);
      bezel.position.y = 1.12; bezel.rotation.z = 0.12; g.add(bezel);
      var screen = new THREE.Mesh(new THREE.BoxGeometry(0.06, 0.86, 1.26),
        new THREE.MeshStandardMaterial({ color: colorHex, emissive: emissiveHex, emissiveIntensity: 0.62, roughness: 0.2 }));
      screen.position.set(-0.12, 1.12, 0); screen.rotation.z = 0.12; g.add(screen);
      markGroup(g, 'monitoring');
      return g;
    }
    var monOk = makeMonitor(-2.0, 0x10b981, 0x059669);
    var monAtk = makeMonitor(2.0, 0xef4444, 0xb91c1c);

    // ── Network Flow Curves + Directional Arrow Cones ─────────────────────
    var withGroup = new THREE.Group();
    var withoutGroup = new THREE.Group();
    scene.add(withGroup);
    scene.add(withoutGroup);

    function addCurveWithArrow(targetGrp, points, color, dashed) {
      var curve = new THREE.CatmullRomCurve3(points);
      var geom = new THREE.BufferGeometry().setFromPoints(curve.getPoints(36));
      var mat = dashed
        ? new THREE.LineDashedMaterial({ color: color, dashSize: 0.35, gapSize: 0.22, transparent: true, opacity: 0.9 })
        : new THREE.LineBasicMaterial({ color: color, transparent: true, opacity: 0.72 });
      var line = new THREE.Line(geom, mat);
      if (dashed) line.computeLineDistances();
      targetGrp.add(line);

      // Directional Cone along path (~68% of curve)
      var pt = curve.getPoint(0.68);
      var tan = curve.getTangent(0.68).normalize();
      var cone = new THREE.Mesh(
        new THREE.ConeGeometry(0.13, 0.34, 10),
        new THREE.MeshBasicMaterial({ color: color })
      );
      cone.position.copy(pt);
      cone.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), tan);
      targetGrp.add(cone);

      return curve;
    }

    // Shared device -> gateway links
    var devCurves = [
      addCurveWithArrow(scene, [new THREE.Vector3(-6.4, 0.55, -3.4), new THREE.Vector3(-3.9, 0.5, -0.4)], 0x38bdf8, false),
      addCurveWithArrow(scene, [new THREE.Vector3(-6.4, 0.55, -1.1), new THREE.Vector3(-3.9, 0.5, -0.15)], 0x38bdf8, false),
      addCurveWithArrow(scene, [new THREE.Vector3(-6.4, 0.55, 1.25), new THREE.Vector3(-3.9, 0.5, 0.15)], 0x38bdf8, false),
      addCurveWithArrow(scene, [new THREE.Vector3(-6.4, 0.55, 3.6),  new THREE.Vector3(-3.9, 0.5, 0.45)], 0x38bdf8, false)
    ];

    // Proposed Raspberry Pi dashed amber branch from Gateway
    addCurveWithArrow(scene, [
      new THREE.Vector3(-2.7, 0.45, 0.8),
      new THREE.Vector3(-2.1, 0.65, 2.3),
      new THREE.Vector3(-1.5, 0.45, 3.2)
    ], 0xf59e0b, true);

    // WITH IDS Links
    var gwToPrep = addCurveWithArrow(withGroup, [new THREE.Vector3(-2.4, 0.5, 0), new THREE.Vector3(-1.0, 0.65, 0)], 0x38bdf8, false);
    var prepToModel = addCurveWithArrow(withGroup, [new THREE.Vector3(0.7, 0.75, 0), new THREE.Vector3(2.3, 1.0, 0)], 0x818cf8, false);
    var modelToOk = addCurveWithArrow(withGroup, [
      new THREE.Vector3(4.3, 0.9, -0.35),
      new THREE.Vector3(5.6, 1.15, -1.2),
      new THREE.Vector3(6.6, 0.95, -2.0)
    ], 0x10b981, false);
    var modelToAtk = addCurveWithArrow(withGroup, [
      new THREE.Vector3(4.3, 0.9, 0.35),
      new THREE.Vector3(5.6, 1.15, 1.2),
      new THREE.Vector3(6.6, 0.95, 2.0)
    ], 0xef4444, false);

    // WITHOUT IDS Bypass Links (arch cleanly over IDS center)
    var bypassOk = addCurveWithArrow(withoutGroup, [
      new THREE.Vector3(-2.4, 0.5, -0.2),
      new THREE.Vector3(2.1, 3.45, -1.3),
      new THREE.Vector3(6.6, 0.95, -2.0)
    ], 0xf59e0b, true);
    var bypassAtk = addCurveWithArrow(withoutGroup, [
      new THREE.Vector3(-2.4, 0.5, 0.2),
      new THREE.Vector3(2.1, 3.3, 1.3),
      new THREE.Vector3(6.6, 0.95, 2.0)
    ], 0xef4444, true);

    // ── Animated Traffic Particles ────────────────────────────────────────
    var packets = [];
    function spawnPacket(curve, colorHex, speed, offset, groupTag, kindTag) {
      var mesh = new THREE.Mesh(
        new THREE.SphereGeometry(0.135, 12, 12),
        new THREE.MeshBasicMaterial({ color: colorHex })
      );
      scene.add(mesh);
      packets.push({ mesh: mesh, curve: curve, t: offset, speed: speed, group: groupTag, kind: kindTag });
    }

    devCurves.forEach(function (c, i) {
      spawnPacket(c, 0x38bdf8, 0.36, i * 0.25, 'shared', 'dev');
      spawnPacket(c, 0x38bdf8, 0.36, (i * 0.25 + 0.5) % 1, 'shared', 'dev');
    });
    spawnPacket(gwToPrep, 0x38bdf8, 0.55, 0.1, 'with', 'stage2');
    spawnPacket(gwToPrep, 0x38bdf8, 0.55, 0.6, 'with', 'stage2');
    spawnPacket(prepToModel, 0x818cf8, 0.55, 0.2, 'with', 'stage3');
    spawnPacket(prepToModel, 0x818cf8, 0.55, 0.72, 'with', 'stage3');
    spawnPacket(modelToOk, 0x10b981, 0.45, 0.15, 'with', 'out_ok');
    spawnPacket(modelToOk, 0x10b981, 0.45, 0.65, 'with', 'out_ok');
    spawnPacket(modelToAtk, 0xef4444, 0.45, 0.38, 'with', 'out_atk');
    spawnPacket(bypassOk, 0xf59e0b, 0.34, 0.0, 'without', 'bypass');
    spawnPacket(bypassOk, 0xf59e0b, 0.34, 0.5, 'without', 'bypass');
    spawnPacket(bypassAtk, 0xef4444, 0.36, 0.25, 'without', 'bypass');

    // Featured Live Demo tracer sphere (highlights inference on /api/predict)
    var tracerMesh = new THREE.Mesh(
      new THREE.SphereGeometry(0.24, 16, 16),
      new THREE.MeshBasicMaterial({ color: 0x38bdf8 })
    );
    tracerMesh.visible = false;
    scene.add(tracerMesh);

    // ── Projected Crisp HTML Overlays ─────────────────────────────────────
    var labelSpecs = [
      { id: 'lbl-devices',  node: 'camera',        pos: new THREE.Vector3(-7.3, 0.25, 4.35), title: 'IoT Devices',        sub: 'Camera · Sensors · Meter · IIoT', cls: '',       prio: 1 },
      { id: 'lbl-gateway',  node: 'gateway',       pos: new THREE.Vector3(-3.3, 2.45, -0.5), title: 'NETWORK GATEWAY',    sub: 'Forwards traffic (Not Model)',    cls: '',       prio: 1 },
      { id: 'lbl-pi',       node: 'raspberry_pi',  pos: new THREE.Vector3(-1.5, 0.25, 4.65), title: 'RASPBERRY PI EDGE',  sub: 'Proposed future host',            cls: 'is-pi',  prio: 2 },
      { id: 'lbl-prep',     node: 'preprocessing', pos: new THREE.Vector3(-0.1, 0.25, 1.55), title: 'FEATURE EXTRACTION', sub: '51 Selected Features',            cls: '',       prio: 1 },
      { id: 'lbl-model',    node: 'cnn_gru',       pos: new THREE.Vector3(3.4,  2.85, -0.2), title: 'OUR CNN-GRU IDS MODEL', sub: '79,169 Params · Threshold 0.59', cls: 'is-core', prio: 0 },
      { id: 'lbl-ok',       node: 'monitoring',    pos: new THREE.Vector3(7.1,  2.45, -2.0), title: 'NORMAL TRAFFIC',     sub: 'Benign flow verified',            cls: 'is-ok',  prio: 1 },
      { id: 'lbl-atk',      node: 'monitoring',    pos: new THREE.Vector3(7.1,  0.25, 2.85), title: 'ATTACK DETECTED',    sub: 'Threat alert triggered',          cls: 'is-atk', prio: 1 }
    ];

    var labelEls = {};
    if (labelsLayer) {
      labelsLayer.innerHTML = '';
      labelSpecs.forEach(function (spec) {
        var el = document.createElement('div');
        el.className = 'dt-html-label ' + spec.cls + (spec.node === state.selectedNode ? ' is-selected' : '');
        el.setAttribute('data-label-node', spec.node);
        el.innerHTML = '<strong>' + escHtml(spec.title) + '</strong><span>' + escHtml(spec.sub) + '</span>';
        labelsLayer.appendChild(el);
        labelEls[spec.id] = el;
      });
    }

    var projVec = new THREE.Vector3();
    function updateProjectedLabels() {
      if (!labelsLayer || !viewportBox) return;
      var vw = wrap.clientWidth || 760;
      var vh = wrap.clientHeight || 430;
      var placed = [];
      // Sort by priority (0 = CNN-GRU always wins screen space)
      var sorted = labelSpecs.slice().sort(function (a, b) { return a.prio - b.prio; });

      sorted.forEach(function (spec) {
        var el = labelEls[spec.id];
        if (!el) return;
        projVec.copy(spec.pos).project(camera);
        if (projVec.z > 1 || projVec.z < -1) {
          el.style.display = 'none';
          return;
        }
        var sx = (projVec.x * 0.5 + 0.5) * vw;
        var sy = (-projVec.y * 0.5 + 0.5) * vh;
        if (sx < -40 || sx > vw + 40 || sy < 10 || sy > vh + 24) {
          el.style.display = 'none';
          return;
        }

        el.style.display = 'block';
        el.classList.toggle('is-dimmed', state.mode === 'without' && (spec.id === 'lbl-prep' || spec.id === 'lbl-model'));

        var ew = el.offsetWidth || 130;
        var eh = el.offsetHeight || 36;
        sx = Math.max(ew / 2 + 8, Math.min(vw - ew / 2 - 8, sx));
        sy = Math.max(eh + 6, Math.min(vh - 6, sy));
        var rect = { l: sx - ew / 2 - 3, r: sx + ew / 2 + 3, t: sy - eh - 3, b: sy + 3 };
        var collides = placed.some(function (p) {
          return !(rect.r < p.l || rect.l > p.r || rect.b < p.t || rect.t > p.b);
        });
        if (collides) {
          sy -= 30;
          rect.t -= 30; rect.b -= 30;
          collides = placed.some(function (p) {
            return !(rect.r < p.l || rect.l > p.r || rect.b < p.t || rect.t > p.b);
          });
        }
        if (collides || rect.t < 2) {
          el.style.display = 'none';
          return;
        }
        el.style.left = Math.round(sx) + 'px';
        el.style.top = Math.round(sy) + 'px';
        placed.push(rect);
      });
    }

    // ── Orbit + Zoom + Click-to-Inspect Interaction ───────────────────────
    var raycaster = new THREE.Raycaster();
    var pointer = new THREE.Vector2();
    var dragging = false, moved = 0, lastX = 0, lastY = 0;

    function onPointerDown(e) {
      dragging = true; moved = 0; lastX = e.clientX; lastY = e.clientY;
      tweenTo = null;
    }
    function onPointerMove(e) {
      if (!dragging) return;
      var dx = e.clientX - lastX, dy = e.clientY - lastY;
      moved += Math.abs(dx) + Math.abs(dy);
      lastX = e.clientX; lastY = e.clientY;
      sph.theta -= dx * 0.007;
      sph.phi -= dy * 0.006;
      syncCamera();
    }
    function onPointerUp(e) {
      if (!dragging) return;
      dragging = false;
      if (moved < 6) {
        var r = renderer.domElement.getBoundingClientRect();
        pointer.x = ((e.clientX - r.left) / r.width) * 2 - 1;
        pointer.y = -((e.clientY - r.top) / r.height) * 2 + 1;
        raycaster.setFromCamera(pointer, camera);
        var hits = raycaster.intersectObjects(pickables, false);
        if (hits.length && hits[0].object.userData.dtNode) {
          renderInspector(hits[0].object.userData.dtNode);
        }
      }
    }
    function onWheel(e) {
      e.preventDefault();
      tweenTo = null;
      sph.r += e.deltaY * 0.01;
      syncCamera();
    }

    var dom = renderer.domElement;
    dom.addEventListener('pointerdown', onPointerDown);
    window.addEventListener('pointermove', onPointerMove);
    window.addEventListener('pointerup', onPointerUp);
    dom.addEventListener('wheel', onWheel, { passive: false });

    function onResize() {
      var nw = wrap.clientWidth || 760;
      var nh = wrap.clientHeight || 430;
      camera.aspect = nw / nh;
      camera.updateProjectionMatrix();
      renderer.setSize(nw, nh);
    }
    window.addEventListener('resize', onResize);

    // ── Render Loop ───────────────────────────────────────────────────────
    var rafId = null;
    var lastTime = performance.now();

    function animate(now) {
      rafId = requestAnimationFrame(animate);
      var dt = Math.max(0, Math.min((now - lastTime) / 1000, 0.05));
      lastTime = now;
      var t = now * 0.001;

      // Smooth camera preset tweening
      if (tweenTo) {
        var k = Math.min(1, dt * 6.5);
        sph.theta += (tweenTo.theta - sph.theta) * k;
        sph.phi += (tweenTo.phi - sph.phi) * k;
        sph.r += (tweenTo.r - sph.r) * k;
        camTarget.x += (tweenTo.tx - camTarget.x) * k;
        camTarget.y += (tweenTo.ty - camTarget.y) * k;
        camTarget.z += (tweenTo.tz - camTarget.z) * k;
        syncCamera();
        if (Math.abs(tweenTo.r - sph.r) < 0.02 && Math.abs(tweenTo.tx - camTarget.x) < 0.02) {
          tweenTo = null;
        }
      }

      // Selection Halo follows selected component smoothly
      var targetAnchor = nodeAnchors[state.selectedNode] || nodeAnchors.cnn_gru;
      selHalo.position.x += (targetAnchor.x - selHalo.position.x) * 0.16;
      selHalo.position.z += (targetAnchor.z - selHalo.position.z) * 0.16;
      var haloPulse = 1 + 0.08 * Math.sin(t * 3.5);
      selHalo.scale.set(haloPulse, haloPulse, 1);

      var isWith = state.mode === 'with';
      withGroup.visible = isWith;
      withoutGroup.visible = !isWith;
      towerMat.emissiveIntensity = isWith ? 0.55 : 0.12;
      neuralCoreMat.emissiveIntensity = isWith ? (0.85 + 0.25 * Math.sin(t * 3)) : 0.15;
      prepGrp.children.forEach(function (c) {
        if (c.material && c.material.opacity !== undefined && c.geometry.type !== 'TorusGeometry') {
          c.material.opacity = isWith ? 1 : 0.35;
        }
      });

      // Animate CNN-GRU orbital rings + activation burst when packets arrive
      var modelActivated = false;
      if (!prefersReduced) {
        convRing.rotation.z += dt * (isWith ? 1.1 : 0.2);
        gruRing.rotation.x -= dt * (isWith ? 1.35 : 0.25);
        neuralCore.rotation.y += dt * (isWith ? 0.9 : 0.15);

        packets.forEach(function (p) {
          var vis = p.group === 'shared' || (isWith ? p.group === 'with' : p.group === 'without');
          p.mesh.visible = vis;
          if (!vis) return;
          p.t = (((p.t + dt * p.speed) % 1) + 1) % 1;
          p.curve.getPointAt(p.t, p.mesh.position);
          if (p.kind === 'stage3' && p.t > 0.78) modelActivated = true;
        });
      }

      // Live Demo Tracer Packet animation
      if (state.livePulse.active) {
        if (now > state.livePulse.until && state.livePulse.phase === 'verdict') {
          state.livePulse.active = false;
          tracerMesh.visible = false;
        } else if (state.livePulse.phase === 'analyzing') {
          tracerMesh.visible = true;
          tracerMesh.material.color.setHex(0x818cf8);
          var frac = Math.max(0, Math.min(0.999, (now * 0.0014) % 1));
          prepToModel.getPointAt(frac, tracerMesh.position);
          modelActivated = true;
        } else if (state.livePulse.phase === 'verdict') {
          tracerMesh.visible = true;
          var isAtk = state.livePulse.verdict === 'ATTACK';
          tracerMesh.material.color.setHex(isAtk ? 0xef4444 : 0x10b981);
          var vFrac = Math.max(0, Math.min(0.999, 1 - (state.livePulse.until - now) / 2200));
          (isAtk ? modelToAtk : modelToOk).getPointAt(vFrac, tracerMesh.position);
          modelActivated = true;
        }
      }

      // Subtle scale pulse on CNN-GRU core when analyzing packets
      var coreScale = modelActivated && isWith ? 1.18 + 0.08 * Math.sin(t * 14) : 1.0;
      neuralCore.scale.setScalar(coreScale);
      coreGlowLight.intensity = isWith ? (modelActivated ? 2.6 : 1.45) : 0.35;

      monOk.scale.setScalar(state.livePulse.phase === 'verdict' && state.livePulse.verdict === 'NORMAL' ? 1.08 : 1.0);
      monAtk.scale.setScalar(state.livePulse.phase === 'verdict' && state.livePulse.verdict === 'ATTACK' ? 1.08 : 1.0);

      updateProjectedLabels();
      renderer.render(scene, camera);
    }

    rafId = requestAnimationFrame(animate);

    return {
      applyPreset: function (name) {
        var p = CAMERA_PRESETS[name] || CAMERA_PRESETS.full;
        state.preset = name;
        if (prefersReduced) {
          sph.theta = p.theta; sph.phi = p.phi; sph.r = p.r;
          camTarget.set(p.tx, p.ty, p.tz);
          syncCamera();
        } else {
          tweenTo = { theta: p.theta, phi: p.phi, r: p.r, tx: p.tx, ty: p.ty, tz: p.tz };
        }
        document.querySelectorAll('[data-dt-preset]').forEach(function (btn) {
          btn.classList.toggle('active', btn.getAttribute('data-dt-preset') === name);
        });
      },
      zoom: function (delta) {
        tweenTo = null;
        sph.r += delta;
        syncCamera();
      },
      dispose: function () {
        if (rafId) cancelAnimationFrame(rafId);
        dom.removeEventListener('pointerdown', onPointerDown);
        window.removeEventListener('pointermove', onPointerMove);
        window.removeEventListener('pointerup', onPointerUp);
        dom.removeEventListener('wheel', onWheel);
        window.removeEventListener('resize', onResize);
        renderer.dispose();
        wrap.innerHTML = '';
        if (labelsLayer) labelsLayer.innerHTML = '';
      }
    };
  }

  /* ── Guided Presentation Controller ───────────────────────────────────── */
  function stopPresTimer() {
    if (state.presTimer) {
      clearInterval(state.presTimer);
      state.presTimer = null;
    }
  }

  function renderPresStage(idx) {
    state.presIdx = (idx + PRES_STAGES.length) % PRES_STAGES.length;
    var st = PRES_STAGES[state.presIdx];
    var bar = byId('dt-pres-bar');
    if (!bar) return;
    bar.style.display = 'flex';
    byId('dt-pres-step').textContent = 'Stage ' + (state.presIdx + 1) + ' of ' + PRES_STAGES.length;
    byId('dt-pres-title').textContent = st.title;
    byId('dt-pres-caption').textContent = st.caption;

    renderInspector(st.node);
    if (sceneMgr && !state.useFallback) sceneMgr.applyPreset(st.preset);
  }

  function startPresentation() {
    // Switch to WITH CNN-GRU IDS so full architecture is illuminated cleanly
    setMode('with');
    state.presActive = true;
    state.presPaused = false;
    var pauseBtn = byId('dt-pres-pause');
    if (pauseBtn) pauseBtn.textContent = 'Pause';
    renderPresStage(0);
    stopPresTimer();
    if (!prefersReduced) {
      state.presTimer = setInterval(function () {
        if (!state.presPaused && state.presActive) renderPresStage(state.presIdx + 1);
      }, 6500);
    }
  }

  function exitPresentation() {
    state.presActive = false;
    stopPresTimer();
    var bar = byId('dt-pres-bar');
    if (bar) bar.style.display = 'none';
    if (sceneMgr && !state.useFallback) sceneMgr.applyPreset('full');
  }

  function setMode(mode) {
    state.mode = mode === 'without' ? 'without' : 'with';
    document.querySelectorAll('[data-dt-mode]').forEach(function (b) {
      var active = b.getAttribute('data-dt-mode') === state.mode;
      b.classList.toggle('active', active);
      b.setAttribute('aria-pressed', active ? 'true' : 'false');
    });
    updateModeBanner();
  }

  /* ── Renderer Switch (3D <-> 2.5D Fallback) ───────────────────────────── */
  function setRendererMode(fallback) {
    state.useFallback = !!fallback;
    var vbox = byId('dt-viewport-box');
    var ctrls = document.querySelector('.dt-controls-bar');
    var fb = byId('dt-fallback-wrap');
    var btn = byId('dt-toggle-renderer');

    if (state.useFallback) {
      if (sceneMgr) { sceneMgr.dispose(); sceneMgr = null; }
      ensureFallbackDOM();
      if (vbox) vbox.style.display = 'none';
      if (ctrls) ctrls.style.display = 'none';
      if (fb) fb.style.display = 'block';
      if (btn) btn.textContent = 'Switch to 3D View';
    } else {
      if (vbox) vbox.style.display = '';
      if (ctrls) ctrls.style.display = '';
      if (fb) fb.style.display = 'none';
      sceneMgr = initThreeScene();
      if (!sceneMgr) {
        setRendererMode(true);
        if (btn) btn.style.display = 'none';
      } else if (btn) {
        btn.textContent = 'Switch to 2.5D Schematic';
      }
    }
  }

  /* ── CNN-GRU Architecture Explorer Sync ───────────────────────────────── */
  function selectArchBlock(key) {
    var d = ARCH_BLOCKS[key] || ARCH_BLOCKS.input;
    state.archKey = key;
    document.querySelectorAll('[data-arch-block]').forEach(function (b) {
      var active = b.getAttribute('data-arch-block') === key;
      b.classList.toggle('active', active);
      b.setAttribute('aria-pressed', active ? 'true' : 'false');
    });
    var panel = byId('arch-explorer-detail');
    if (panel) {
      panel.innerHTML =
        '<div class="dti-tag">' + escHtml(d.step) + '</div>' +
        '<h3 class="wfi-title" style="margin:4px 0 8px;">' + escHtml(d.title) + '</h3>' +
        '<p class="card-text">' + escHtml(d.desc) + '</p>';
    }
    if (state.selectedNode === 'cnn_gru') renderInspector('cnn_gru');
  }

  /* ── Real Backend Inference (/api/demo/sample + /api/predict) ─────────── */
  async function runTwinLiveDemo() {
    var out = byId('dt-live-output');
    var btn = byId('dt-run-live');
    if (!out || !btn) return;

    setMode('with');
    renderInspector('cnn_gru');
    if (sceneMgr && !state.useFallback) sceneMgr.applyPreset('full');

    state.livePulse.active = true;
    state.livePulse.phase = 'analyzing';
    state.livePulse.verdict = null;

    btn.disabled = true;
    out.style.display = 'block';
    out.innerHTML = '<div class="dt-live-loading">Fetching held-out sample &amp; running CNN-GRU inference...</div>';
    updateFallbackStatus('Extracting 51 features -> Running CNN-GRU...', 'is-warn');

    try {
      var sRes = await fetch('/api/demo/sample?kind=' + encodeURIComponent(state.sampleKind));
      if (!sRes.ok) throw new Error('Sample endpoint returned ' + sRes.status);
      var sample = await sRes.json();

      var pRes = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ sample_id: sample.sample_id })
      });
      if (!pRes.ok) throw new Error('Predict endpoint returned ' + pRes.status);
      var res = await pRes.json();

      var isAttack = res.prediction === 'ATTACK';
      var reasons = Array.isArray(res.top_reasons) ? res.top_reasons.slice(0, 4) : [];
      var maxAbs = Math.max.apply(null, reasons.map(function (r) { return Math.abs(r.contribution || 0); }).concat([0.001]));

      state.livePulse.active = true;
      state.livePulse.phase = 'verdict';
      state.livePulse.verdict = isAttack ? 'ATTACK' : 'NORMAL';
      state.livePulse.until = performance.now() + 2200;

      updateFallbackStatus(
        'Verdict: ' + res.prediction + ' (' + (res.confidence * 100).toFixed(1) + '%)',
        isAttack ? 'is-atk' : 'is-ok'
      );

      out.innerHTML =
        '<div class="dt-live-tag">REAL BACKEND PREDICTION · SAMPLE #' + escHtml(res.sample_id) + '</div>' +
        '<div class="dt-live-verdict-row">' +
          '<span class="verdict ' + (isAttack ? 'verdict-attack' : 'verdict-normal') + '">' + escHtml(res.prediction) + '</span>' +
          '<span>Prob(Attack): <strong>' + (res.probability_attack * 100).toFixed(2) + '%</strong></span>' +
          '<span>Conf: <strong>' + (res.confidence * 100).toFixed(1) + '%</strong></span>' +
          '<span>Thr: <strong>' + Number(res.threshold).toFixed(2) + '</strong></span>' +
          '<span>Latency: <strong>' + Number(res.latency_ms).toFixed(1) + ' ms</strong></span>' +
        '</div>' +
        (reasons.length
          ? '<div class="dt-live-shap-title">Top SHAP Feature Influences</div>' +
            reasons.map(function (r) {
              var wPct = Math.max(8, Math.round((Math.abs(r.contribution || 0) / maxAbs) * 100));
              var atkPush = r.pushes_towards === 'ATTACK';
              return '<div class="dt-shap-row">' +
                '<span class="dt-shap-feat" title="' + escHtml(r.feature) + '">' + escHtml(r.feature) + '</span>' +
                '<span class="dt-shap-track"><span class="dt-shap-bar ' + (atkPush ? 'towards-attack' : 'towards-normal') + '" style="width:' + wPct + '%"></span></span>' +
                '<span class="dt-shap-dir" style="color:' + (atkPush ? 'var(--red)' : 'var(--green)') + '">' + (atkPush ? 'ATTACK' : 'NORMAL') + '</span>' +
              '</div>';
            }).join('')
          : '<p class="card-text">SHAP summary unavailable for this sample.</p>');
    } catch (err) {
      state.livePulse.active = false;
      state.livePulse.phase = 'idle';
      updateFallbackStatus('Prediction request failed', 'is-atk');
      out.innerHTML = '<div class="notice-banner notice-warn">Could not reach <code>/api/predict</code>: ' + escHtml(err.message) + '</div>';
    } finally {
      btn.disabled = false;
    }
  }

  /* ── Initialize Module & Bind Events ──────────────────────────────────── */
  document.addEventListener('DOMContentLoaded', function () {
    // Always pre-build fallback DOM so narrow mobile (<=720px) immediately shows clean vertical cards
    ensureFallbackDOM();

    document.querySelectorAll('[data-dt-mode]').forEach(function (btn) {
      btn.addEventListener('click', function () { setMode(btn.getAttribute('data-dt-mode')); });
    });

    document.querySelectorAll('[data-dt-node]').forEach(function (btn) {
      btn.addEventListener('click', function () { renderInspector(btn.getAttribute('data-dt-node')); });
    });

    document.querySelectorAll('[data-dt-preset]').forEach(function (btn) {
      btn.addEventListener('click', function () {
        if (sceneMgr && !state.useFallback) sceneMgr.applyPreset(btn.getAttribute('data-dt-preset'));
      });
    });

    var zin = byId('dt-zoom-in');
    if (zin) zin.addEventListener('click', function () { if (sceneMgr) sceneMgr.zoom(-2.0); });
    var zout = byId('dt-zoom-out');
    if (zout) zout.addEventListener('click', function () { if (sceneMgr) sceneMgr.zoom(2.0); });

    function resetCamera() {
      if (sceneMgr && !state.useFallback) sceneMgr.applyPreset('full');
    }
    var resetBtn = byId('dt-reset-cam');
    if (resetBtn) resetBtn.addEventListener('click', resetCamera);
    var resetMini = byId('dt-reset-cam-mini');
    if (resetMini) resetMini.addEventListener('click', resetCamera);

    var toggleBtn = byId('dt-toggle-renderer');
    if (toggleBtn) toggleBtn.addEventListener('click', function () { setRendererMode(!state.useFallback); });

    // Presentation controls
    var presStart = byId('dt-start-pres');
    if (presStart) presStart.addEventListener('click', startPresentation);
    var presPrev = byId('dt-pres-prev');
    if (presPrev) presPrev.addEventListener('click', function () { renderPresStage(state.presIdx - 1); });
    var presNext = byId('dt-pres-next');
    if (presNext) presNext.addEventListener('click', function () { renderPresStage(state.presIdx + 1); });
    var presPause = byId('dt-pres-pause');
    if (presPause) {
      presPause.addEventListener('click', function () {
        state.presPaused = !state.presPaused;
        presPause.textContent = state.presPaused ? 'Resume' : 'Pause';
      });
    }
    var presExit = byId('dt-pres-exit');
    if (presExit) presExit.addEventListener('click', exitPresentation);

    document.querySelectorAll('[data-dt-kind]').forEach(function (pill) {
      pill.addEventListener('click', function () {
        state.sampleKind = pill.getAttribute('data-dt-kind');
        document.querySelectorAll('[data-dt-kind]').forEach(function (p) {
          p.classList.toggle('active', p === pill);
        });
      });
    });

    var runBtn = byId('dt-run-live');
    if (runBtn) runBtn.addEventListener('click', runTwinLiveDemo);

    document.querySelectorAll('[data-arch-block]').forEach(function (b) {
      b.addEventListener('click', function () { selectArchBlock(b.getAttribute('data-arch-block')); });
    });

    updateModeBanner();
    renderInspector('cnn_gru');
    selectArchBlock('input');

    var isNarrow = window.innerWidth <= 720;
    setRendererMode(isNarrow);

    window.addEventListener('beforeunload', function () {
      stopPresTimer();
      if (sceneMgr) sceneMgr.dispose();
    });
  });
})();
