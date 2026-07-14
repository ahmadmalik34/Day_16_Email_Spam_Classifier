/* Spam Desk — interactive threshold tuner + live /classify/ client. */
'use strict';

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));

function getCookie(name) {
  const m = document.cookie.match('(^|;)\\s*' + name + '\\s*=\\s*([^;]+)');
  return m ? m.pop() : '';
}

const toastEl = $('#toast');
let toastTimer;
function toast(msg, kind = '') {
  if (!toastEl) return;
  toastEl.textContent = msg;
  toastEl.className = 'toast show ' + kind;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (toastEl.className = 'toast'), 2600);
}

const pct = (x) => (x * 100).toFixed(1) + '%';
const two = (x) => x.toFixed(2);

/* ── Threshold tuner: recompute the confusion matrix + metrics live ──
   from the held-out test set's true labels + spam scores. This is the
   whole "threshold is a choice" lesson made tangible. */
const dataEl = $('#testData');
if (dataEl) {
  const TEST = JSON.parse(dataEl.textContent);
  const yTrue = TEST.y_true;
  const scores = TEST.scores;

  const slider = $('#thrSlider');

  function metricsAt(thr) {
    let tp = 0, fp = 0, tn = 0, fn = 0;
    for (let i = 0; i < scores.length; i++) {
      const pred = scores[i] >= thr ? 1 : 0;
      if (pred === 1 && yTrue[i] === 1) tp++;
      else if (pred === 1 && yTrue[i] === 0) fp++;
      else if (pred === 0 && yTrue[i] === 0) tn++;
      else fn++;
    }
    const precision = tp + fp ? tp / (tp + fp) : 0;
    const recall = tp + fn ? tp / (tp + fn) : 0;
    const f1 = precision + recall ? 2 * precision * recall / (precision + recall) : 0;
    const accuracy = (tp + tn) / scores.length;
    return { tp, fp, tn, fn, precision, recall, f1, accuracy };
  }

  function setBar(id, v) { const el = $(id); if (el) el.style.width = (v * 100).toFixed(1) + '%'; }

  function render(thr) {
    const m = metricsAt(thr);
    $('#thrVal').textContent = thr.toFixed(2);
    $('#cmTp').textContent = m.tp; $('#cmFp').textContent = m.fp;
    $('#cmTn').textContent = m.tn; $('#cmFn').textContent = m.fn;
    $('#mPrec').textContent = two(m.precision);
    $('#mRec').textContent = two(m.recall);
    $('#mF1').textContent = two(m.f1);
    $('#mAcc').textContent = pct(m.accuracy);
    setBar('#barPrec', m.precision); setBar('#barRec', m.recall);
    setBar('#barF1', m.f1); setBar('#barAcc', m.accuracy);

    const note = $('#thrNote');
    if (m.fn === 0) {
      note.innerHTML = '<b>Every spam caught (recall 1.00)</b> — but look at false positives: ' +
        m.fp + ' real email' + (m.fp === 1 ? '' : 's') + ' just got junked. That is the price of a low threshold.';
    } else if (m.fp === 0) {
      note.innerHTML = '<b>Zero false positives (precision 1.00)</b> — no real mail junked, but ' +
        m.fn + ' spam slipped through. Raising the threshold buys precision with recall.';
    } else {
      note.innerHTML = '<b>Precision vs recall is a dial, not a fact.</b> At threshold ' + thr.toFixed(2) +
        ': precision ' + two(m.precision) + ', recall ' + two(m.recall) +
        '. Pick the point that fits what a false positive costs you.';
    }
  }

  slider.addEventListener('input', () => render(parseFloat(slider.value)));
  $$('.preset').forEach((b) => b.addEventListener('click', () => {
    const t = parseFloat(b.dataset.thr);
    slider.value = t; render(t);
  }));
  render(parseFloat(slider.value));
}

/* ── Ham token bars: weights are negative, so normalise by max |weight| ── */
(function normaliseHamBars() {
  const bars = $$('.words-col.ham .w-bar span[data-w]');
  if (!bars.length) return;
  const max = Math.max(...bars.map((b) => Math.abs(parseFloat(b.dataset.w))));
  bars.forEach((b) => { b.style.width = (Math.abs(parseFloat(b.dataset.w)) / max * 100).toFixed(1) + '%'; });
})();

/* ── Sample email buttons ──────────────────────────────────────── */
$$('.sample-btn').forEach((b) => b.addEventListener('click', () => {
  const ta = $('#emailText');
  ta.value = b.dataset.text;
  ta.focus();
}));

/* ── Live classify against /classify/ ──────────────────────────── */
const classifyBtn = $('#classifyBtn');
if (classifyBtn) {
  const slider = $('#thrSlider');

  function renderTokens(elId, list, kind) {
    const el = $(elId);
    if (!list || !list.length) { el.innerHTML = '<span class="mono" style="color:var(--muted);font-size:12px">none</span>'; return; }
    el.innerHTML = list.map((t) => `<span class="tk ${kind}">${t.token}</span>`).join('');
  }

  async function classify() {
    const text = $('#emailText').value.trim();
    if (!text) { toast('Paste some email text first', 'err'); return; }
    // Score against whatever threshold the tuner is currently set to, so the
    // two panels tell one consistent story.
    const threshold = slider ? parseFloat(slider.value) : 0.5;
    $('#gVal').textContent = '…';
    try {
      const res = await fetch('/classify/', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-CSRFToken': getCookie('csrftoken') },
        body: JSON.stringify({ text, threshold }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Classification failed');

      $('#gVal').textContent = (data.probability * 100).toFixed(1);
      const v = $('#verdict');
      const isSpam = data.label === 'spam';
      v.className = 'verdict ' + (isSpam ? 'spam' : 'ham');
      v.textContent = isSpam ? '⚑ spam' : '✓ ham';
      $('#probFill').style.width = (data.probability * 100).toFixed(1) + '%';
      $('#probTick').style.left = (threshold * 100).toFixed(1) + '%';
      $('#epThr').textContent = threshold.toFixed(2);
      renderTokens('#spamTokens', data.spam_tokens, 'spam');
      renderTokens('#hamTokens', data.ham_tokens, 'ham');
    } catch (err) {
      $('#gVal').textContent = '—';
      const v = $('#verdict'); v.className = 'verdict idle'; v.textContent = 'error';
      toast(err.message, 'err');
    }
  }

  classifyBtn.addEventListener('click', classify);
  // Classify the pre-filled sample right away so the panel is never empty.
  // (app.js runs at end of <body>, so the DOM is already parsed here.)
  classify();
}
