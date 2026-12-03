/* ═══════════════════════════════════════════════════════════════════════════
   IoT-IDS Dashboard — predict.js
   Live Demo: Staged inference workflow calling real /api/demo/* & /api/predict.
   Zero fabricated predictions, confidence values, latencies, or SHAP bars.
   ═══════════════════════════════════════════════════════════════════════════ */
(function () {
  const lock = document.getElementById('predict-lock');
  const lockTitle = document.getElementById('predict-lock-title');
  const lockDesc = document.getElementById('predict-lock-desc');
  const form = document.getElementById('predict-form');
  const modelLine = document.getElementById('demo-model-line');
  const result = document.getElementById('predict-result');
  const runBtn = document.getElementById('btn-run-detection');
  const kindButtons = Array.from(document.querySelectorAll('[data-select-kind]'));
  const execSteps = Array.from(document.querySelectorAll('.exec-step'));
  if (!lock || !form) return;

  let selectedKind = 'attack';
  const pct = (v) => (v * 100).toFixed(1) + '%';
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const pause = (ms) => (reducedMotion ? Promise.resolve() : new Promise((res) => setTimeout(res, ms)));

  function setKind(kind) {
    selectedKind = kind;
    kindButtons.forEach((b) => b.classList.toggle('active', b.dataset.selectKind === kind));
  }

  kindButtons.forEach((b) => b.addEventListener('click', () => setKind(b.dataset.selectKind)));

  function setExecStep(activeIdx, failed = false) {
    execSteps.forEach((el) => {
      const idx = Number(el.dataset.exec);
      el.classList.remove('done', 'active', 'failed');
      if (failed && idx === activeIdx) el.classList.add('failed');
      else if (idx < activeIdx) el.classList.add('done');
      else if (idx === activeIdx) el.classList.add(activeIdx === 4 && !failed ? 'done' : 'active');
    });
  }

  async function getJSON(url, options) {
    const res = await fetch(url, options);
    const body = await res.json().catch(() => ({}));
    if (!res.ok) {
      const err = new Error(body.detail || `HTTP ${res.status}`);
      err.status = res.status;
      throw err;
    }
    return body;
  }

  async function waitForModel(attempt = 0) {
    try {
      const info = await getJSON('/api/demo/info');
      lock.style.display = 'none';
      form.style.display = 'flex';
      modelLine.innerHTML =
        `<strong>${esc(info.model)}</strong> (<code>${esc(info.experiment_id)}</code>) · ` +
        `${esc(info.dataset)} · ${info.parameters.toLocaleString()} params · ${info.size_kb} KB FP32<br>` +
        `<span class="demo-muted">Held-out benchmark reference: Macro-F1 ${info.test_macro_f1.toFixed(4)}, ` +
        `Detection ${pct(info.test_detection_rate)}, False Alarms ${pct(info.test_false_alarm_rate)} ` +
        `(Threshold ${info.threshold.toFixed(2)}, Pool ${info.pool_size} unseen packets).</span>`;

      if ((location.hash === '#predict-demo' || location.hash === '#demo') && !window._autoDemoTriggered) {
        window._autoDemoTriggered = true;
        setKind('attack');
        runDetection();
      }
    } catch (err) {
      const msg = String(err.message || '');
      const permanent = /does not match|not found|different data|mismatch/i.test(msg);
      if (!permanent && attempt < 15) {
        setTimeout(() => waitForModel(attempt + 1), 2000);
        return;
      }
      lock.querySelector('.lock-icon').textContent = '⚠️';
      lockTitle.textContent = 'Live demo unavailable';
      lockDesc.textContent = msg;
    }
  }

  function renderResult(r) {
    const maxAbs = Math.max(...r.top_reasons.map((x) => Math.abs(x.contribution)), 1e-9);
    const verdictClass = r.prediction === 'ATTACK' ? 'verdict-attack' : 'verdict-normal';
    const verdictLabel = r.prediction === 'ATTACK' ? 'ATTACK DETECTED' : 'NORMAL TRAFFIC';
    const conf = r.confidence != null ? r.confidence : (r.prediction === 'ATTACK' ? r.probability_attack : 1 - r.probability_attack);
    const check = r.correct
      ? '<span class="demo-ok">✓ Matches ground truth</span>'
      : '<span class="demo-miss">✗ Ground truth: ' + esc(r.actual) + '</span>';
    const missNote = (!r.correct && r.actual === 'ATTACK')
      ? '<p class="demo-note">Ambiguous Attack Packet: 31.9% of Edge-IIoTset attack rows share identical feature vectors with Normal packets, capping single-packet recall.</p>'
      : '';

    const rows = r.top_reasons.map((x) => {
      const width = Math.max(4, (Math.abs(x.contribution) / maxAbs) * 100);
      const dir = x.pushes_towards === 'attack' ? 'towards-attack' : 'towards-normal';
      return `<div class="reason-row">
          <div class="reason-name" title="${esc(x.feature)}">${esc(x.feature)} <span class="demo-muted">= ${esc(x.value)}</span></div>
          <div class="reason-bar-track"><div class="reason-bar ${dir}" style="width:${width}%"></div></div>
          <div class="reason-dir ${dir}">→ ${x.pushes_towards}</div>
        </div>`;
    }).join('');

    const fieldsHtml = (r.active_fields && r.active_fields.length)
      ? `<div class="demo-fields-wrap">
           <div class="demo-reasons-title">Relevant Non-Zero Input Packet Fields</div>
           <div class="demo-chips">${r.active_fields.map((f) => `<span class="feature-chip"><strong>${esc(f.feature)}</strong>: ${esc(f.value)}</span>`).join('')}</div>
         </div>`
      : '';

    const interpHtml = r.interpretation ? `<p class="demo-interp">${esc(r.interpretation)}</p>` : '';

    result.innerHTML = `
      <div class="demo-verdict-line">
        <span class="verdict ${verdictClass}">${verdictLabel}</span>
        <span>Confidence: <strong>${pct(conf)}</strong></span>
        <span>Attack Prob: <strong>${pct(r.probability_attack)}</strong> <span class="demo-muted">(thr ${r.threshold.toFixed(2)})</span></span>
        ${check}
        <span class="demo-muted">CPU Latency: <strong>${r.latency_ms.toFixed(2)} ms</strong></span>
      </div>
      ${interpHtml}
      ${missNote}
      <div class="demo-reasons-title">Live SHAP Feature Attribution (GradientExplainer)</div>
      ${rows}
      ${fieldsHtml}
      <div class="demo-muted demo-footnote">Held-out Edge-IIoTset packet #${r.sample_id} · Flagged for monitoring (no auto-blocking).</div>`;
    result.classList.add('visible');
  }

  async function runDetection() {
    if (!runBtn) return;
    runBtn.disabled = true;
    kindButtons.forEach((b) => (b.disabled = true));
    result.classList.add('visible');
    result.innerHTML = '<span class="demo-muted">Drawing held-out test sample and running live CNN-GRU + SHAP…</span>';

    let failedStage = 1;
    try {
      setExecStep(1);
      const sample = await getJSON(`/api/demo/sample?kind=${encodeURIComponent(selectedKind)}`);

      failedStage = 2;
      setExecStep(2);
      await pause(120);

      failedStage = 3;
      setExecStep(3);
      const prediction = await getJSON('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ sample_id: sample.sample_id }),
      });

      setExecStep(4);
      renderResult(prediction);
    } catch (err) {
      setExecStep(failedStage, true);
      result.innerHTML = `<span class="demo-miss">Inference failed cleanly: ${esc(err.message)}</span>`;
    } finally {
      runBtn.disabled = false;
      kindButtons.forEach((b) => (b.disabled = false));
    }
  }

  runBtn?.addEventListener('click', runDetection);
  waitForModel();
})();
