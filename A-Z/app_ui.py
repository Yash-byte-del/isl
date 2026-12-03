"""The web page served by app_server.py (one self-contained HTML page, no internet needed)."""

INDEX_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ISL Glove Voice</title>
<style>
:root{--bg:#f5f6f8;--card:#fff;--ink:#14181f;--muted:#5a6573;--line:#dfe3e8;--accent:#1f5fd1;--accent-ink:#fff;
--good:#1a7f37;--warn:#8a5a00;--bad:#c62828;--chip:#eef1f5;--bar:#c9d8f5;--bar-lead:#7fa6ee}
@media (prefers-color-scheme:dark){:root{--bg:#0d1117;--card:#161b22;--ink:#e6edf3;--muted:#8d99a8;--line:#272e38;
--accent:#5b95ff;--accent-ink:#06101f;--good:#3fb950;--warn:#d9a441;--bad:#f2655d;--chip:#1e2530;--bar:#223656;--bar-lead:#3f6db8}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
header{display:flex;align-items:center;justify-content:space-between;gap:12px;padding:14px 16px;max-width:1040px;margin:0 auto}
h1{font-size:20px;margin:0}h2{font-size:13px;letter-spacing:.06em;text-transform:uppercase;color:var(--muted);margin:0 0 10px;font-weight:600}
main{max-width:1040px;margin:0 auto;padding:0 16px 40px;display:grid;gap:14px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px}
.chip{display:inline-flex;align-items:center;gap:8px;padding:5px 12px;border-radius:999px;background:var(--chip);font-size:14px;white-space:nowrap}
.dot{width:9px;height:9px;border-radius:50%;background:var(--muted)}
.live .dot{background:var(--good)}.connecting .dot,.nodata .dot{background:var(--warn)}.error .dot{background:var(--bad)}
.row{display:flex;flex-wrap:wrap;gap:10px;align-items:flex-end}
label{display:flex;flex-direction:column;gap:4px;font-size:13px;color:var(--muted)}
input[type=text]{padding:8px 10px;border:1px solid var(--line);border-radius:8px;background:var(--bg);color:var(--ink);font:inherit;width:150px}
select{padding:8px 10px;border:1px solid var(--line);border-radius:8px;background:var(--bg);color:var(--ink);font:inherit;max-width:260px}
button{padding:9px 14px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--ink);font:inherit;cursor:pointer}
button:hover{background:var(--chip)}button.primary{background:var(--accent);border-color:var(--accent);color:var(--accent-ink)}
button.primary:hover{filter:brightness(1.08)}button:focus-visible,input:focus-visible,select:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.muted{color:var(--muted);font-size:14px;margin:8px 0 0}
.hero{display:grid;gap:10px}
.now{font-size:clamp(44px,9vw,84px);font-weight:700;line-height:1.05;min-height:1.1em;word-break:break-word}
.now.word{color:var(--accent)}
.textline{min-height:2.4em;font-size:22px;display:flex;flex-wrap:wrap;gap:6px;align-items:center}
.sign{background:var(--accent);color:var(--accent-ink);padding:2px 10px;border-radius:8px;font-size:18px;font-weight:600}
.letters{letter-spacing:.08em;font-weight:600}.caret{width:2px;height:1.2em;background:var(--muted);animation:b 1s steps(2) infinite}
@keyframes b{50%{opacity:0}}
.actions{display:flex;flex-wrap:wrap;gap:8px}
.sentence{font-size:26px;font-weight:600;margin:0}.src{font-size:13px;color:var(--muted)}
ul.hist{list-style:none;margin:12px 0 0;padding:0;display:grid;gap:6px;color:var(--muted);font-size:14px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:14px}.grid2.single{grid-template-columns:1fr}
@media (max-width:720px){.grid2{grid-template-columns:1fr}}
.bar{display:grid;grid-template-columns:minmax(90px,150px) 1fr 44px;gap:8px;align-items:center;margin:6px 0;font-size:15px}
.track{height:14px;background:var(--chip);border-radius:7px;overflow:hidden}
.fill{height:100%;background:var(--bar);width:0;transition:width .12s}.lead .fill{background:var(--bar-lead)}
.pct{text-align:right;color:var(--muted);font-variant-numeric:tabular-nums}
.badge{font-size:12px;padding:2px 8px;border-radius:999px;background:var(--accent);color:var(--accent-ink);margin-left:6px;vertical-align:middle}
.off{opacity:.55}details summary{cursor:pointer;font-weight:600;color:var(--muted)}
.set{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:14px;margin-top:12px}
.set label{color:var(--ink)}.check{flex-direction:row;align-items:center;gap:8px;font-size:15px;color:var(--ink)}
</style>
</head>
<body>
<header>
  <h1>ISL Glove Voice</h1>
  <span id="status" class="chip"><span class="dot"></span><span id="statusText">Connecting to app...</span></span>
</header>
<main>
  <section class="card" aria-labelledby="hGloves">
    <h2 id="hGloves">Gloves</h2>
    <div class="row">
      <label>Right glove port<input type="text" id="right" list="ports" placeholder="COM10" autocomplete="off"></label>
      <label>Left glove port<input type="text" id="left" list="ports" placeholder="COM12" autocomplete="off"></label>
      <button id="refresh" type="button">Refresh ports</button>
      <button id="connect" type="button" class="primary">Connect</button>
    </div>
    <datalist id="ports"></datalist>
    <p class="muted" id="message">Use the Outgoing Bluetooth port of each glove (Windows Bluetooth settings, COM Ports).</p>
  </section>

  <section class="card hero" aria-labelledby="hNow">
    <h2 id="hNow">Signing now</h2>
    <div id="now" class="now" aria-live="polite">—</div>
    <div id="textline" class="textline" aria-label="Text so far"></div>
    <div class="actions">
      <button id="back" type="button">Backspace</button>
      <button id="clear" type="button">Clear</button>
      <button id="finish" type="button" class="primary">Say it now</button>
    </div>
    <p class="muted">The sentence is spoken after you relax your hands for a few seconds, or press Say it now.</p>
  </section>

  <section class="card" aria-labelledby="hSent">
    <h2 id="hSent">Sentence</h2>
    <p class="sentence" id="sentence">Nothing yet.</p>
    <p class="src" id="meta"></p>
    <div class="actions"><button id="again" type="button">Speak again</button></div>
    <ul class="hist" id="hist"></ul>
  </section>

  <div class="grid2">
    <section class="card" id="cardLetters" aria-labelledby="hL">
      <h2 id="hL">A–Z letters <span id="badgeL"></span></h2>
      <div id="barsL"></div>
    </section>
    <section class="card" id="cardWords" aria-labelledby="hW">
      <h2 id="hW">Word signs <span id="badgeW"></span></h2>
      <div id="barsW"></div>
    </section>
  </div>

  <section class="card" aria-labelledby="hVoice">
    <h2 id="hVoice">Voice and settings</h2>
    <div class="set">
      <label class="check"><input type="checkbox" id="auto"> Speak each finished sentence</label>
      <label class="check"><input type="checkbox" id="eachword"> Also speak each word sign as it is recognised</label>
      <label>Voice<select id="voice"></select></label>
      <label>Speed <span id="rateV"></span><input type="range" id="rate" min="0.6" max="1.4" step="0.05"></label>
      <div><button id="test" type="button">Test voice</button>
        <p class="muted">Click once so the browser allows speech.</p></div>
    </div>
    <details style="margin-top:14px"><summary>Recognition settings</summary>
      <div class="set">
        <label>Letter confidence <span id="confV"></span><input type="range" id="conf" min="0.5" max="0.95" step="0.01"></label>
        <label>Word confidence <span id="wconfV"></span><input type="range" id="wconf" min="0.5" max="0.95" step="0.01"></label>
        <label>Pause that ends a phrase (s) <span id="ppV"></span><input type="range" id="pp" min="2" max="8" step="0.5"></label>
      </div>
      <p class="muted">Raise a confidence if wrong signs appear; lower it if signs are not picked up.</p>
    </details>
  </section>
</main>
<script>
const $ = id => document.getElementById(id);
let ws = null, voices = [], lastState = null, lastSentence = '';
let S = {};
try { S = JSON.parse(localStorage.getItem('islvoice') || '{}'); } catch (e) { S = {}; }
const save = () => { try { localStorage.setItem('islvoice', JSON.stringify(S)); } catch (e) {} };

function setStatus(cls, text) { $('status').className = 'chip ' + cls; $('statusText').textContent = text; }

function connectWS() {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  ws = new WebSocket(proto + '://' + location.host + '/ws');
  ws.onopen = () => setStatus('', 'App connected');
  ws.onclose = () => { setStatus('error', 'App not reachable, retrying...'); setTimeout(connectWS, 1500); };
  ws.onmessage = ev => handle(JSON.parse(ev.data));
}
const send = o => { if (ws && ws.readyState === 1) ws.send(JSON.stringify(o)); };

function fillPorts(list) {
  const dl = $('ports'); dl.innerHTML = '';
  (list || []).forEach(p => { const o = document.createElement('option'); o.value = p.device; o.label = p.description; dl.appendChild(o); });
}

function handle(m) {
  if (m.type === 'hello') {
    fillPorts(m.ports);
    $('right').value = S.right || m.right || ''; $('left').value = S.left || m.left || '';
    const c = m.cfg || {};
    $('conf').value = S.conf ?? c.conf ?? 0.75; $('wconf').value = S.wconf ?? c.word_conf ?? 0.8; $('pp').value = S.pp ?? c.phrase_pause ?? 3;
    showSettings(); pushSettings();
  } else if (m.type === 'ports') fillPorts(m.ports);
  else if (m.type === 'state') render(m);
  else if (m.type === 'sign') {
    if (S.eachword !== false && $('eachword').checked && m.kind === 'word') speak(m.token);
  } else if (m.type === 'thinking') { $('sentence').textContent = 'Making a sentence...'; $('meta').textContent = m.raw; }
  else if (m.type === 'sentence') {
    lastSentence = m.sentence; $('sentence').textContent = m.sentence;
    $('meta').textContent = 'From: ' + m.raw + '  [' + m.source + ']';
    if ($('auto').checked) speak(m.sentence);
  }
}

function render(s) {
  lastState = s;
  const live = s.status === 'live';
  const map = { idle: ['', 'Not connected'], connecting: ['connecting', 'Connecting...'],
    live: [s.data_ok ? 'live' : 'nodata', s.data_ok ? 'Live' : 'Live, no glove data'], error: ['error', 'Error'] };
  const st = map[s.status] || ['', s.status]; setStatus(st[0], st[1]);
  $('message').textContent = s.message || '';
  $('connect').textContent = (live || s.status === 'connecting') ? 'Disconnect' : 'Connect';
  const nowEl = $('now'); nowEl.textContent = s.now; nowEl.className = 'now' + (s.now_kind === 'word' ? ' word' : '');
  const tl = $('textline'); tl.innerHTML = '';
  (s.parts || []).forEach(p => {
    const e = document.createElement('span'); e.className = p.kind === 'sign' ? 'sign' : 'letters'; e.textContent = p.text; tl.appendChild(e);
  });
  const caret = document.createElement('span'); caret.className = 'caret'; tl.appendChild(caret);
  bars('barsL', s.letters, s.lead === 'letters'); bars('barsW', s.words, s.lead === 'words');
  $('cardLetters').hidden = !s.models.letters; $('cardWords').hidden = !s.models.words;
  document.querySelector('.grid2').classList.toggle('single', !(s.models.letters && s.models.words));
  $('badgeL').innerHTML = s.lead === 'letters' && s.models.words ? '<span class="badge">leading</span>' : '';
  $('badgeW').innerHTML = s.lead === 'words' && s.models.letters ? '<span class="badge">leading</span>' : '';
  if (!lastSentence && s.history && s.history.length) {            // a page opened after a sentence was made
    const x = s.history[s.history.length - 1];
    lastSentence = x.sentence; $('sentence').textContent = x.sentence; $('meta').textContent = 'From: ' + x.raw + '  [' + x.source + ']';
  }
  const h = $('hist'); h.innerHTML = '';
  (s.history || []).slice().reverse().slice(0, 6).forEach(x => { const li = document.createElement('li'); li.textContent = x.at + '  ' + x.sentence; h.appendChild(li); });
}

function bars(id, list, lead) {
  const box = $(id); box.innerHTML = '';
  if (!list || !list.length) { box.innerHTML = '<p class="muted">Waiting for a sign...</p>'; return; }
  list.forEach(x => {
    const r = document.createElement('div'); r.className = 'bar' + (lead ? ' lead' : '');
    r.innerHTML = '<span></span><div class="track"><div class="fill"></div></div><span class="pct"></span>';
    r.children[0].textContent = x.label; r.children[1].firstChild.style.width = Math.round(x.p * 100) + '%';
    r.children[2].textContent = Math.round(x.p * 100) + '%'; box.appendChild(r);
  });
}

// ---- voice
function loadVoices() {
  voices = window.speechSynthesis ? speechSynthesis.getVoices() : [];
  const sel = $('voice'); sel.innerHTML = '';
  voices.forEach((v, i) => { const o = document.createElement('option'); o.value = v.name; o.textContent = v.name + ' (' + v.lang + ')'; sel.appendChild(o); });
  const want = S.voice || (voices.find(v => /en[-_]IN/i.test(v.lang)) || voices.find(v => /^en/i.test(v.lang)) || voices[0] || {}).name;
  if (want) sel.value = want;
}
function speak(text) {
  if (!text || !window.speechSynthesis) return;
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text);
  const v = voices.find(v => v.name === $('voice').value);
  if (v) { u.voice = v; u.lang = v.lang; } else u.lang = 'en-IN';
  u.rate = parseFloat($('rate').value) || 1;
  speechSynthesis.speak(u);
}
if (window.speechSynthesis) { speechSynthesis.onvoiceschanged = loadVoices; }

function showSettings() {
  $('rateV').textContent = $('rate').value; $('confV').textContent = $('conf').value;
  $('wconfV').textContent = $('wconf').value; $('ppV').textContent = $('pp').value;
}
function pushSettings() {
  S.conf = parseFloat($('conf').value); S.wconf = parseFloat($('wconf').value); S.pp = parseFloat($('pp').value); save();
  send({ cmd: 'settings', conf: S.conf, word_conf: S.wconf, phrase_pause: S.pp });
}

// ---- wiring
$('auto').checked = S.auto !== false; $('eachword').checked = !!S.eachword; $('rate').value = S.rate || 1;
$('conf').value = S.conf ?? 0.75; $('wconf').value = S.wconf ?? 0.8; $('pp').value = S.pp ?? 3; showSettings();
$('auto').onchange = () => { S.auto = $('auto').checked; save(); };
$('eachword').onchange = () => { S.eachword = $('eachword').checked; save(); };
$('voice').onchange = () => { S.voice = $('voice').value; save(); };
$('rate').oninput = () => { S.rate = parseFloat($('rate').value); save(); showSettings(); };
['conf', 'wconf', 'pp'].forEach(id => { $(id).oninput = () => { showSettings(); pushSettings(); }; });
$('test').onclick = () => speak('Hello. This is your sign language voice.');
$('again').onclick = () => speak(lastSentence);
$('refresh').onclick = () => send({ cmd: 'ports' });
$('back').onclick = () => send({ cmd: 'backspace' });
$('clear').onclick = () => send({ cmd: 'clear' });
$('finish').onclick = () => send({ cmd: 'finish' });
$('connect').onclick = () => {
  const busy = lastState && (lastState.status === 'live' || lastState.status === 'connecting');
  if (busy) { send({ cmd: 'disconnect' }); return; }
  S.right = $('right').value.trim(); S.left = $('left').value.trim(); save();
  send({ cmd: 'connect', right: S.right, left: S.left });
  if (window.speechSynthesis) { const u = new SpeechSynthesisUtterance(''); speechSynthesis.speak(u); }   // unlocks speech
};
document.addEventListener('keydown', e => { if (e.key === 'Enter' && !/INPUT|SELECT|BUTTON/.test(document.activeElement.tagName)) send({ cmd: 'finish' }); });
loadVoices(); connectWS();
</script>
</body>
</html>
"""
