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
  const journey = document.getElementById('data-journey');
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
        `${esc(info.dataset)} · ${info.parameters.toLocaleString()} params · ${info.size_kb} KB (FP16)<br>` +
        `<span class="demo-muted">Held-out benchmark reference: Macro-F1 ${info.test_macro_f1.toFixed(4)}, ` +
        `Detection ${pct(info.test_detection_rate)}, False Alarms ${pct(info.test_false_alarm_rate)} ` +
        `(Threshold ${info.threshold.toFixed(2)}, Pool ${info.pool_size} unseen flows).</span>`;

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

  function renderJourney(r) {
    if (!journey) return;
    const n = r.n_features || 36;
    const tiles = (r.active_fields || []).slice(0, 8).map((f) =>
      `<div class="jtile"><div class="jtile-val">${esc(f.value)}</div><div class="jtile-name" title="${esc(f.feature)}">${esc(f.feature)}</div></div>`).join('');
    const probs = r.class_probabilities || [];
    const topP = probs.length ? Math.max(...probs.map((p) => p.prob)) : 1;
    const bars = probs.map((p) => {
      const w = Math.max(2, (p.prob / Math.max(topP, 1e-9)) * 100);
      const cls = p.class === r.predicted_category ? 'top' : (p.class === 'Benign' ? 'benign' : '');
      return `<div class="jprob-row">
          <div class="jprob-name">${esc(p.class)}</div>
          <div class="jprob-track"><div class="jprob-bar ${cls}" style="width:${w}%"></div></div>
          <div class="jprob-val">${pct(p.prob)}</div>
        </div>`;
    }).join('');
    const atk = r.prediction === 'ATTACK';
    const notBenign = r.predicted_category !== 'Benign' ? '<em>not</em> ' : '';
    journey.innerHTML = `
      <div class="journey-title">Watch the flow travel through the model</div>
      <div class="jstage" data-j="1">
        <div class="jhead"><span class="jnum">1</span> The network flow goes in</div>
        <div class="jbody">
          <p class="jnote">One CICIoT2023 flow is summarised into <strong>${n} numbers</strong> — measurements such as packet rate, packet sizes, time-to-live and TCP-flag fractions.&nbsp; <code>shape (1,&nbsp;${n})</code></p>
          <div class="jtiles">${tiles}</div>
          <div class="jmuted">the most active measurements for this flow</div>
        </div>
      </div>
      <div class="jarrow">&#9660;</div>
      <div class="jstage" data-j="2">
        <div class="jhead"><span class="jnum">2</span> CNN &mdash; 128 pattern detectors scan it</div>
        <div class="jbody"><p class="jnote">128 small filters slide across the measurements looking for tell-tale local patterns (for example, a burst of identical packet sizes).&nbsp; <code>(1,&nbsp;${n}) &rarr; (1,&nbsp;128,&nbsp;18)</code></p></div>
      </div>
      <div class="jarrow">&#9660;</div>
      <div class="jstage" data-j="3">
        <div class="jhead"><span class="jnum">3</span> GRU &mdash; condenses it into a 256-number memory</div>
        <div class="jbody"><p class="jnote">A recurrent memory reads the sequence and squeezes the whole flow into a single 256-number summary.&nbsp; <code>(1,&nbsp;128,&nbsp;18) &rarr; (1,&nbsp;256)</code></p></div>
      </div>
      <div class="jarrow">&#9660;</div>
      <div class="jstage" data-j="4">
        <div class="jhead"><span class="jnum">4</span> Classifier &mdash; scores every class</div>
        <div class="jbody">
          <p class="jnote">The summary becomes a confidence score for each class; the tallest bar wins.&nbsp; <code>(1,&nbsp;256) &rarr; (1,&nbsp;22)</code></p>
          <div class="jprobs">${bars}</div>
        </div>
      </div>
      <div class="jarrow">&#9660;</div>
      <div class="jstage jverdict ${atk ? 'attack' : 'normal'}" data-j="5">
        <div class="jhead"><span class="jnum">5</span> Verdict &amp; report</div>
        <div class="jbody"><p class="jnote">The top class is <strong>${esc(r.predicted_category)}</strong>. Because that is ${notBenign}&ldquo;Benign&rdquo;, the model reports <strong>${atk ? 'ATTACK' : 'NORMAL'}</strong>. The features that drove the decision are shown below.</p></div>
      </div>`;
    const steps = journey.querySelectorAll('.jstage, .jarrow');
    if (reducedMotion) { steps.forEach((s) => s.classList.add('shown')); return; }
    steps.forEach((s, i) => setTimeout(() => s.classList.add('shown'), i * 240));
  }

  function renderResult(r) {
    const maxAbs = Math.max(...r.top_reasons.map((x) => Math.abs(x.contribution)), 1e-9);
    const verdictClass = r.prediction === 'ATTACK' ? 'verdict-attack' : 'verdict-normal';
    const verdictLabel = r.prediction === 'ATTACK' ? 'ATTACK DETECTED' : 'NORMAL TRAFFIC';
    const conf = r.confidence != null ? r.confidence : (r.prediction === 'ATTACK' ? r.probability_attack : 1 - r.probability_attack);
    const check = r.correct
      ? '<span class="demo-ok">✓ Matches ground truth</span>'
      : '<span class="demo-miss">✗ Ground truth: ' + esc(r.actual) + '</span>';
    const missNote = (!r.correct)
      ? '<p class="demo-note">Note: the rare application-layer categories (Web, BruteForce) and the DoS–DDoS overlap are genuinely hard to separate on flow features — they stay difficult for every model, classical baselines included.</p>'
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
           <div class="demo-reasons-title">Key input features for this flow</div>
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
      <div class="demo-muted demo-footnote">Held-out CICIoT2023 flow #${r.sample_id} · Flagged for monitoring (no auto-blocking).</div>`;
    result.classList.add('visible');
  }

  async function runDetection() {
    if (!runBtn) return;
    runBtn.disabled = true;
    kindButtons.forEach((b) => (b.disabled = true));
    result.classList.add('visible');
    if (journey) journey.innerHTML = '';
    result.innerHTML = '<span class="demo-muted">Drawing an unseen held-out flow and running the live CNN-GRU + SHAP…</span>';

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
      renderJourney(prediction);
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
