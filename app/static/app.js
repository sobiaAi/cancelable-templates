/* Front end. Every animation is driven by a real server response;
   the only idle motion is the slow globe rotation that keeps it readable. */
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const sleep = ms => new Promise(r => setTimeout(r, ms));
const api = async (url, body) => {
  const r = await fetch(url, body === undefined ? {} : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  const j = await r.json();
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
};
function toast(msg, bad) {
  const t = $('#toast'); t.textContent = msg; t.className = 'toast show' + (bad ? ' bad' : '');
  clearTimeout(t._h); t._h = setTimeout(() => t.className = 'toast', 3400);
}
function countTo(el, to, dec = 0, ms = 900) {
  const from = parseFloat(el.dataset.v || 0) || 0; el.dataset.v = to; const t0 = performance.now();
  (function f(t) { const k = Math.min(1, (t - t0) / ms), e = 1 - Math.pow(1 - k, 3); el.textContent = (from + (to - from) * e).toFixed(dec); if (k < 1) requestAnimationFrame(f); })(t0);
}

/* =================================================================== GLOBE
   The sphere is the system: 3 share servers + the key box on its surface and
   100 enrolled people as markers. Searches, refreshes and breaches play out on it. */
const Globe = (() => {
  const cv = $('#globe'), g = cv.getContext('2d');
  const DPR = Math.min(2, devicePixelRatio || 1);
  let W, H, R, cx, cy;
  function size() {
    const r = cv.getBoundingClientRect(); W = cv.width = r.width * DPR; H = cv.height = r.height * DPR;
    R = Math.min(W, H) * .36; cx = W * .55; cy = H * .5;
  }
  size(); addEventListener('resize', size);
  const v3 = (lat, lon) => { lat *= Math.PI / 180; lon *= Math.PI / 180; return [Math.cos(lat) * Math.sin(lon), Math.sin(lat), Math.cos(lat) * Math.cos(lon)]; };
  const dots = []; const N = 1500, ga = Math.PI * (3 - Math.sqrt(5));
  for (let i = 0; i < N; i++) { const y = 1 - (i / (N - 1)) * 2, r = Math.sqrt(1 - y * y), t = ga * i; dots.push({ p: [Math.cos(t) * r, y, Math.sin(t) * r], flash: 0 }); }
  const nodes = {
    key: { p: v3(28, 10), name: 'KEY BOX', state: 'ok', glow: 0 },
    1: { p: v3(-8, -62), name: 'A', state: 'ok', glow: 0 },
    2: { p: v3(-30, 40), name: 'B', state: 'ok', glow: 0 },
    3: { p: v3(18, 105), name: 'C', state: 'ok', glow: 0 },
  };
  const people = Array.from({ length: 100 }, (_, i) => ({ p: v3(Math.sin(i * 12.9898) * 55, (i * 137.508) % 360 - 180), heat: 0, best: 0 }));
  const packets = [], debris = [];
  let rot = 0.6, tilt = -0.32, wave = null, spin = 0.0009;

  function rotate([x, y, z]) {
    const c = Math.cos(rot), s = Math.sin(rot); let X = x * c + z * s, Z = -x * s + z * c;
    const ct = Math.cos(tilt), st = Math.sin(tilt); const Y = y * ct - Z * st; Z = y * st + Z * ct;
    return [X, Y, Z];
  }
  const proj = ([x, y, z]) => { const f = 2.6 / (2.6 - z * .6); return [cx + x * R * f, cy - y * R * f, z, f]; };
  function arcPoint(a, b, t, lift = .22) {
    const d = Math.acos(Math.max(-1, Math.min(1, a[0] * b[0] + a[1] * b[1] + a[2] * b[2]))) || 1e-6;
    const s1 = Math.sin((1 - t) * d) / Math.sin(d), s2 = Math.sin(t * d) / Math.sin(d), h = 1 + lift * Math.sin(Math.PI * t);
    return [(a[0] * s1 + b[0] * s2) * h, (a[1] * s1 + b[1] * s2) * h, (a[2] * s1 + b[2] * s2) * h];
  }
  function drawArc(a, b, col, w, upto = 1, from = 0) {
    g.beginPath(); for (let i = 0; i <= 40; i++) { const t = from + (upto - from) * i / 40; const [x, y] = proj(rotate(arcPoint(a, b, t))); i ? g.lineTo(x, y) : g.moveTo(x, y); }
    g.strokeStyle = col; g.lineWidth = w * DPR; g.stroke();
  }

  function frame(now) {
    rot += spin; g.clearRect(0, 0, W, H);
    const atm = g.createRadialGradient(cx, cy, R * .8, cx, cy, R * 1.35);
    atm.addColorStop(0, 'rgba(67,243,207,.10)'); atm.addColorStop(1, 'rgba(67,243,207,0)');
    g.fillStyle = atm; g.beginPath(); g.arc(cx, cy, R * 1.35, 0, 7); g.fill();
    let wf = null;
    if (wave) { const k = (now - wave.t0) / wave.ms; if (k > 1) wave = null; else wf = k * Math.PI; }
    for (const d of dots) {
      const [x, y, z] = proj(rotate(d.p));
      if (wf !== null) { const ang = Math.acos(Math.max(-1, Math.min(1, d.p[0]))); if (Math.abs(ang - wf) < .12) d.flash = 1; }
      const a = (z + 1) / 2;
      if (d.flash > .01) { g.fillStyle = `rgba(190,255,245,${.25 + d.flash * .75})`; d.flash *= .94; }
      else g.fillStyle = `rgba(67,243,207,${.05 + a * .45})`;
      const s = (1 + a * 1.1 + d.flash) * DPR; g.fillRect(x, y, s, s);
    }
    for (const x of [1, 2, 3]) {
      const n = nodes[x]; const col = n.state === 'off' ? 'rgba(255,90,110,.15)' : `rgba(67,243,207,${.12 + n.glow * .6})`;
      drawArc(nodes.key.p, n.p, col, 1 + n.glow * 1.5); n.glow *= .965;
    }
    nodes.key.glow *= .965;
    for (const p of people) {
      const [x, y, z] = proj(rotate(p.p)); if (z < -.15) continue;
      const a = (z + 1) / 2, hr = Math.max(0, p.heat);
      g.fillStyle = p.best ? (p.best > 0 ? 'rgba(67,243,207,1)' : 'rgba(255,181,71,1)') : `rgba(170,255,240,${.15 + a * .25 + hr * .6})`;
      g.beginPath(); g.arc(x, y, (1.6 + hr * 3 + (p.best ? 3 : 0)) * DPR, 0, 7); g.fill();
      if (p.best) {
        const pulse = (now / 700) % 1; g.strokeStyle = p.best > 0 ? `rgba(67,243,207,${1 - pulse})` : `rgba(255,181,71,${1 - pulse})`;
        g.lineWidth = 1.5 * DPR; g.beginPath(); g.arc(x, y, (6 + pulse * 22) * DPR, 0, 7); g.stroke();
      }
    }
    for (let i = packets.length - 1; i >= 0; i--) {
      const k = packets[i]; const t = (now - k.t0) / k.ms; if (t >= 1) { packets.splice(i, 1); k.done && k.done(); continue; } if (t < 0) continue;
      drawArc(k.a, k.b, k.col.replace('A', '.85'), 2, t, Math.max(0, t - .25));
      const [x, y] = proj(rotate(arcPoint(k.a, k.b, t)));
      g.fillStyle = k.col.replace('A', '1'); g.shadowColor = k.col.replace('A', '1'); g.shadowBlur = 14 * DPR;
      g.beginPath(); g.arc(x, y, 3 * DPR, 0, 7); g.fill(); g.shadowBlur = 0;
    }
    for (let i = debris.length - 1; i >= 0; i--) {
      const d = debris[i]; d.life -= .01; if (d.life <= 0) { debris.splice(i, 1); continue; }
      d.r += d.v; const [x, y] = proj(rotate(d.p.map(c => c * d.r)));
      g.fillStyle = `rgba(255,90,110,${d.life})`; g.fillRect(x, y, 2 * DPR, 2 * DPR);
    }
    for (const key of ['key', 1, 2, 3]) {
      const n = nodes[key]; const [x, y, z] = proj(rotate(n.p)); const a = (z + 1) / 2;
      const col = (n.state === 'off' || n.state === 'stolen') ? '255,90,110' : key === 'key' ? '233,243,241' : '67,243,207';
      const r = (key === 'key' ? 7 : 5.5) * DPR;
      g.fillStyle = `rgba(${col},${n.state === 'off' ? .35 : .95})`; g.shadowColor = `rgba(${col},1)`; g.shadowBlur = (8 + n.glow * 26) * DPR;
      g.beginPath(); g.arc(x, y, r, 0, 7); g.fill(); g.shadowBlur = 0;
      g.strokeStyle = `rgba(${col},${.3 + a * .4})`; g.lineWidth = DPR; g.beginPath(); g.arc(x, y, r + 6 * DPR, 0, 7); g.stroke();
      g.font = `500 ${11 * DPR}px Inter`; g.fillStyle = `rgba(${col},${.45 + a * .55})`;
      g.fillText(key === 'key' ? 'KEY BOX' : 'SERVER ' + n.name + (n.state === 'off' ? ' · OFFLINE' : n.state === 'stolen' ? ' · STOLEN' : ''), x + 14 * DPR, y + 4 * DPR);
    }
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);

  const send = (a, b, col, ms, delay = 0) => new Promise(res => packets.push({ a, b, col, ms, t0: performance.now() + delay, done: res }));
  function faceTo(p) {
    const target = Math.atan2(-p[0], p[2]);
    const start = rot, diff = ((target - start) % (Math.PI * 2) + Math.PI * 3) % (Math.PI * 2) - Math.PI, t0 = performance.now();
    (function turn(t) { const k = Math.min(1, (t - t0) / 1100); rot = start + diff * (1 - Math.pow(1 - k, 3)); if (k < 1) requestAnimationFrame(turn); })(t0);
  }
  return {
    async search(used, down) {
      [1, 2, 3].forEach(x => { if (down.includes(x)) nodes[x].state = 'off'; else if (nodes[x].state === 'off') nodes[x].state = 'ok'; });
      spin = 0.0002;
      await Promise.all(used.map((x, i) => send(nodes.key.p, nodes[x].p, 'rgba(67,243,207,A)', 650, i * 90)));
      used.forEach(x => nodes[x].glow = 1);
      await Promise.all(used.map((x, i) => send(nodes[x].p, nodes.key.p, 'rgba(233,243,241,A)', 600, i * 90)));
      nodes.key.glow = 1; spin = 0.0009;
    },
    failedSearch(down) { down.forEach(x => nodes[x].state = 'off'); [1, 2, 3].filter(x => !down.includes(x)).forEach(x => send(nodes.key.p, nodes[x].p, 'rgba(255,90,110,A)', 700)); },
    scores(all, best, accepted) {
      const mx = Math.max(...all);
      people.forEach((p, i) => { p.heat = Math.max(0, all[i] / Math.max(mx, 1)); p.best = 0; });
      people[best].best = accepted ? 1 : -1;
      faceTo(people[best].p);
    },
    clearScores() { people.forEach(p => { p.best = 0; p.heat = 0; }); },
    refresh(ms) { wave = { t0: performance.now(), ms: Math.max(1100, ms * 40) }; [1, 2, 3].forEach(x => { nodes[x].glow = 1; if (nodes[x].state === 'stolen') nodes[x].state = 'ok'; }); },
    steal(x) {
      nodes[x].state = 'stolen'; faceTo(nodes[x].p);
      for (let i = 0; i < 180; i++) { const j = nodes[x].p.map(c => c + (Math.random() - .5) * .3); const L = Math.hypot(...j); debris.push({ p: j.map(c => c / L), r: 1, v: .003 + Math.random() * .012, life: 1 }); }
    },
    combine(x, y, ok) { if (x) send(nodes[x].p, nodes[y].p, ok ? 'rgba(255,181,71,A)' : 'rgba(255,90,110,A)', 900); },
    online(states) { states.forEach(s => { if (!s.online) nodes[s.x].state = 'off'; else if (nodes[s.x].state === 'off') nodes[s.x].state = 'ok'; }); },
  };
})();

/* =================================================================== NAV */
$$('.ri').forEach(b => b.onclick = () => {
  $$('.ri').forEach(t => t.classList.toggle('active', t === b));
  $$('.view').forEach(v => v.classList.toggle('active', v.id === 'view-' + b.dataset.view));
});

/* =================================================================== STATUS */
let STATUS = null;
function renderStatus(s) {
  STATUS = s;
  $('#pPeople').textContent = `${s.people} people`;
  $('#pPeriod').textContent = `${s.period} time${s.period === 1 ? '' : 's'}`;
  const on = s.servers.filter(v => v.online).length;
  $('#pServers').className = 'pill' + (on < 3 ? ' warn' : '');
  $('#pServers').innerHTML = `Servers: <b>${on} / 3 online</b>`;
  Globe.online(s.servers);
  $('#servers').innerHTML = s.servers.map(v => `
    <div class="server ${v.online ? '' : 'off'}">
      <div class="ic">${v.name.slice(-1)}</div>
      <div><div>${v.name} <span class="meta">· ${v.online ? 'online' : 'offline'}</span></div><div class="meta">${v.kb} KB stored · answered ${v.queries} searches</div></div>
      <button class="sbtn" data-x="${v.x}" data-on="${v.online ? 'off' : 'on'}">${v.online ? 'Turn off' : 'Turn on'}</button>
    </div>`).join('');
  $$('#servers .sbtn').forEach(b => b.onclick = async () => {
    renderStatus(await api(`/api/server/${b.dataset.x}/${b.dataset.on}`, {}));
    toast(b.dataset.on === 'off' ? `Server ${'ABC'[b.dataset.x - 1]} is off. Search still works while 2 are on.` : 'Server back on.', b.dataset.on === 'off');
  });
  $('#log').innerHTML = s.log.map(e => `<li><span>${e.t}</span><span class="k ${e.kind}">${e.kind}</span><span>${e.text}</span></li>`).join('');
}
const refreshStatus = async () => renderStatus(await api('/api/status'));

/* =================================================================== IDENTIFY */
let PROBES = [], current = null;
const SID = { 'Server A': 1, 'Server B': 2, 'Server C': 3 };
function choose(enrolled) {
  $('#pickKnown').classList.toggle('active', enrolled); $('#pickUnknown').classList.toggle('active', !enrolled);
  const pool = PROBES.filter(p => p.enrolled === enrolled && p.iris.length);
  const p = pool[Math.floor(Math.random() * pool.length)];
  const pick = a => a.length ? a[Math.floor(Math.random() * a.length)] : null;
  current = { person: p.person, enrolled, iris: pick(p.iris), finger: pick(p.finger) };
  $('#irisImg').src = `/img/iris/${current.iris}`;
  if (current.finger !== null) $('#fingerImg').src = `/img/finger/${current.finger}`; else $('#fingerImg').removeAttribute('src');
  $('#useFinger').checked = current.finger !== null; $('#useFinger').disabled = current.finger === null;
  $('#fingerBox figcaption').textContent = current.finger === null ? 'No fingerprint available' : 'Fingerprint';
  $('#useIris').checked = true;
  syncTraits(); resetResult();
}
function syncTraits() {
  $('#irisBox').classList.toggle('off', !$('#useIris').checked);
  $('#fingerBox').classList.toggle('off', !$('#useFinger').checked);
}
$('#useIris').onchange = $('#useFinger').onchange = () => { syncTraits(); resetResult(); };
$('#pickKnown').onclick = () => choose(true);
$('#pickUnknown').onclick = () => choose(false);

function resetResult() {
  $('#resultCard').className = 'panel step result';
  $('#emptyState').hidden = false; $('#answer').hidden = true;
  $('#gaugeFg').style.strokeDashoffset = 327; $('#gaugeVal').textContent = '–'; $('#gaugeVal').dataset.v = 0;
  $('#cands').innerHTML = ''; $('#stepTimes').innerHTML = '';
  $('#srvUsed').textContent = 'each one holds a random-looking piece';
  $$('#spikes i').forEach(i => { i.style.height = '0'; i.className = ''; });
  $$('#flow li').forEach(l => l.className = '');
  Globe.clearScores();
}
$('#spikes').innerHTML = Array(100).fill('<i></i>').join('') + '<div class="tline"></div>';
const label = c => c >= 2 ? 'Very strong match' : c >= 1 ? 'Strong match' : c >= .6 ? 'The closest person is not similar enough' : 'No one in the database looks like this';

$('#identifyBtn').onclick = async () => {
  if (!current) choose(true);
  const body = { iris: $('#useIris').checked ? current.iris : null, finger: $('#useFinger').checked ? current.finger : null };
  if (body.iris === null && body.finger === null) return toast('Turn on the eye or the fingerprint: there is nothing to search with.', true);
  resetResult();
  const btn = $('#identifyBtn'); btn.classList.add('busy'); btn.disabled = true;
  btn.querySelector('span').textContent = 'Searching…';
  $$('.sb:not(.off)').forEach(b => b.classList.add('scanning'));
  const done = () => { $$('.sb').forEach(b => b.classList.remove('scanning')); btn.classList.remove('busy'); btn.disabled = false; btn.querySelector('span').textContent = 'Search for this person'; };
  let res;
  try { res = await api('/api/identify', body); }
  catch (e) {
    Globe.failedSearch(STATUS.servers.filter(v => !v.online).map(v => v.x));
    done();
    $('#emptyState').hidden = true; $('#answer').hidden = false;
    $('#resultCard').className = 'panel step result err';
    $('#decision').textContent = 'Search stopped';
    $('#strength').textContent = 'Fewer than 2 servers are online.';
    $('#decisionSub').textContent = 'The system needs any 2 of the 3 servers. Turn one back on in the Servers tab.';
    return refreshStatus();
  }
  const tl = res.steps.flatMap(s => s.servers || []);
  const used = [...new Set(tl.filter(v => v.ok).map(v => SID[v.server]))];
  const down = [...new Set(tl.filter(v => !v.ok).map(v => SID[v.server]))];
  await Globe.search(used, down);
  done();

  $('#emptyState').hidden = true; $('#answer').hidden = false;
  const truth = current.enrolled ? `VX-${String(current.person + 1).padStart(4, '0')}` : null;
  $('#resultCard').className = 'panel step result ' + (res.accepted ? 'ok' : 'no');
  $('#decision').textContent = res.accepted ? `Person ${res.decision}` : 'Not in the database';
  $('#strength').textContent = label(res.confidence);
  $('#decisionSub').textContent = res.accepted
    ? (truth === res.decision ? '✓ Correct, this is who it was.' : truth ? `✗ Wrong person, it was ${truth}.` : '✗ This person was never enrolled.')
    : (truth ? `They are enrolled (${truth}), but this scan wasn't clear enough, so the system asks a person to check instead of guessing.` : '✓ Correct, this person was never enrolled.');
  const conf = Math.max(0, Math.min(1, res.confidence / 2));
  $('#gaugeFg').style.stroke = res.accepted ? 'var(--mint)' : 'var(--amber)';
  requestAnimationFrame(() => requestAnimationFrame(() => $('#gaugeFg').style.strokeDashoffset = 327 * (1 - conf)));
  countTo($('#gaugeVal'), res.confidence, 1);

  const all = res.all, mx = Math.max(1.6, ...all) * 1.08;
  $$('#spikes i').forEach((el, i) => {
    el.className = i === res.best_index ? 'best' + (res.accepted ? '' : ' no') : '';
    setTimeout(() => el.style.height = Math.max(1, all[i] / mx * 100) + '%', 80 + i * 6);
  });
  $('#spikes .tline').style.bottom = (1 / mx * 100) + '%';
  Globe.scores(all, res.best_index, res.accepted);

  const flow = $$('#flow li');
  $('#srvUsed').textContent = `Servers ${used.map(x => 'ABC'[x - 1]).join(' and ')} answered${down.length ? ` (server ${down.map(x => 'ABC'[x - 1]).join(', ')} was off)` : ''}; each saw only random-looking pieces`;
  flow.forEach((l, i) => setTimeout(() => l.classList.add('on'), i * 150));
  $('#kMs').textContent = Math.round(res.total_ms);
  $('#kSrv').textContent = used.map(x => 'ABC'[x - 1]).join(' + ');
  $('#resTraits').textContent = res.traits.map(t => t === 'iris' ? 'eye' : 'fingerprint').join(' + ');
  $('#stepTimes').innerHTML = res.steps.map(s => `<div><span>${s.step}</span><b>${s.ms} ms</b></div>`).join('');
  $('#cands').innerHTML = res.candidates.slice(0, 3).map((c, i) => `
    <div class="cand ${i === 0 && res.accepted ? 'top' : ''}">
      <span>${c.person}</span>
      <span class="sub">${c.iris_d !== null ? 'eye distance ' + c.iris_d : ''}${c.iris_d !== null && c.finger_d !== null ? '  ·  ' : ''}${c.finger_d !== null ? 'finger distance ' + c.finger_d : ''}</span>
      <span>${c.score.toFixed(2)}</span>
    </div>`).join('');
  refreshStatus();
};

/* =================================================================== HACK TEST */
function drawNoise(sample) {
  const cv = $('#noise'), g = cv.getContext('2d'), rows = sample.length, cols = sample[0].length;
  const cw = cv.width / cols, ch = cv.height / rows, P = 2147483647;
  g.clearRect(0, 0, cv.width, cv.height);
  sample.forEach((row, r) => row.forEach((v, c) => setTimeout(() => {
    const t = v / P; g.fillStyle = `rgba(${Math.round(120 + 135 * t)},${Math.round(60 + 60 * (1 - t))},${Math.round(90 + 40 * t)},${.3 + t * .65})`;
    g.fillRect(c * cw, r * ch, cw - 1, ch - 1);
  }, c * 9 + r * 4)));
}
const fmt = v => String(v % 1e6).padStart(6, '0');
function showGrid(sample) {
  const vals = sample[0].slice(0, 12).concat(sample[1].slice(0, 6));
  const grid = $('#shareGrid');
  if (grid.children.length !== 18) grid.innerHTML = Array(18).fill('<span>······</span>').join('');
  $$('span', grid).forEach((el, i) => {
    let n = 0; el.classList.add('flip');
    const h = setInterval(() => { el.textContent = String(Math.floor(Math.random() * 1e6)).padStart(6, '0'); if (++n > 9 + (i % 6)) { clearInterval(h); el.textContent = fmt(vals[i]); setTimeout(() => el.classList.remove('flip'), 500); } }, 45);
  });
}
function serverButtons(el, label, fn, cls = '') {
  el.innerHTML = ['A', 'B', 'C'].map((n, i) => `<button class="sg ${cls}" data-x="${i + 1}">${label} ${n}</button>`).join('');
  $$('button', el).forEach(b => b.onclick = () => fn(+b.dataset.x, b));
}
let stolenX = null;
serverButtons($('#stealBtns'), 'Steal server', async (x, b) => {
  const r = await api(`/api/steal/${x}`, {});
  stolenX = x; $$('#stealBtns .sg').forEach(s => s.classList.toggle('active', s === b));
  $$('#combineBtns .sg').forEach(s => s.disabled = +s.dataset.x === x);
  Globe.steal(x);
  $('#stealEmpty').hidden = true; $('#stealView').hidden = false;
  drawNoise(r.sample);
  $('#stealOut').innerHTML = `
    <div><span>Stolen</span><b class="r">${r.server}, ${r.people} people</b></div>
    <div><span>Can the hacker read anyone's code?</span><b class="m">No: guesses are right ${(r.bit_agreement * 100).toFixed(0)}% of the time, like a coin toss</b></div>`;
  $('#s2').classList.remove('locked'); $('#s3').classList.remove('locked');
  $('#combineOut').className = 'verdict'; $('#combineOut').innerHTML = '<small>Now pick a different server to break into.</small>';
  toast(`${r.server} stolen. All the hacker got is random numbers.`, true);
  refreshStatus();
}, 'red');
$('#refreshBtn').onclick = async () => {
  const b = $('#refreshBtn'); b.disabled = true; b.classList.add('busy');
  const r = await api('/api/refresh', {});
  Globe.refresh(r.ms);
  $('#refreshView').hidden = false; showGrid(r.sample);
  $('#refreshOut').innerHTML = `
    <div><span>Time taken, for all 100 people</span><b class="m">${r.ms} ms</b></div>
    <div><span>People who had to be scanned again</span><b>0</b></div>
    <div><span>Does search still work?</span><b class="m">Yes, results are identical</b></div>`;
  setTimeout(() => { b.disabled = false; b.classList.remove('busy'); }, 900);
  toast(`Every stored piece changed in ${r.ms} ms.`);
  refreshStatus();
};
serverButtons($('#combineBtns'), 'Break into', async y => {
  try {
    const r = await api(`/api/combine/${y}`, {});
    Globe.combine(stolenX, y, r.same_period);
    await sleep(900);
    const out = $('#combineOut');
    if (r.same_period) {
      out.className = 'verdict leak';
      out.innerHTML = `<b>The pieces fit</b><small>Both were stolen before a re-scramble, so the hacker can rebuild the scrambled codes. Do step 2, then try again.</small>`;
    } else {
      out.className = 'verdict safe';
      out.innerHTML = `<b>Useless to the hacker</b><small>The old copy and the new one don't fit together. Rebuilt codes are right ${(r.bit_agreement * 100).toFixed(0)}% of the time, the same as guessing.</small>`;
    }
    refreshStatus();
  } catch (e) { toast(e.message === 'nothing stolen yet' ? 'Do step 1 first.' : e.message, true); }
}, 'red');

/* =================================================================== BOOT */
(async () => {
  await refreshStatus();
  PROBES = await api('/api/probes');
  choose(true);
  setInterval(refreshStatus, 5000);
})();
