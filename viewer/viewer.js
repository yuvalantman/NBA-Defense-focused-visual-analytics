// Viewer. Shows stored measures from data/ (see DATA_FORMAT.md); it does not compute threat or exposure.
// Breakdowns and recovery come only through RRV (rrv.js). The 3D view is in court3d.js.
(function () {
  const $ = (id) => document.getElementById(id);
  const NS = 'http://www.w3.org/2000/svg';
  const E_LIM = 0.2;                         // colour scale limit for one defender, points (clipped beyond)
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const num = (v, d = 2) => (v == null ? '–' : v.toFixed(d));
  const signed = (v) => (v == null ? '–' : Math.abs(v) < 0.005 ? '0.00' : (v > 0 ? '+' : '−') + Math.abs(v).toFixed(2));
  const clockText = (s) => (s == null ? '–' : `${Math.floor(s / 60)}:${(s % 60).toFixed(1).padStart(4, '0')}`);
  const qName = (q) => (q > 4 ? `OT${q - 4}` : `Q${q}`);
  const known = (a) => a.filter((v) => v != null);

  function el(name, attrs, parent, text) {
    const e = document.createElementNS(NS, name);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (text !== undefined) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }
  function h(tag, text, cls) { const e = document.createElement(tag); if (text !== undefined) e.textContent = text; if (cls) e.className = cls; return e; }

  // diverging scale: blue (tighter than expected), grey (0), red (exposed)
  const BLUE = [37, 125, 224], GREY = [240, 240, 238], RED = [230, 60, 62];
  function colour(v, soft) {
    if (v == null) return '#ffffff';
    const u = clamp(v / E_LIM, -1, 1), to = u < 0 ? BLUE : RED, w = Math.abs(u) * (soft ? 0.55 : 1), from = soft ? [255, 255, 255] : GREY;
    return `rgb(${from.map((g, i) => Math.round(g + (to[i] - g) * w)).join(',')})`;
  }
  $('ramp').style.background = `linear-gradient(90deg, ${colour(-E_LIM)}, ${colour(0)}, ${colour(E_LIM)})`;
  $('sLo').textContent = `−${E_LIM} tighter`; $('sHi').textContent = `+${E_LIM} exposed`;

  let games = [], game = null, poss = [], shown = [], P = null, key = '', n = 0, pos = 0;
  let playing = false, last = 0, selected = -1, request = 0, marks = {}, cursors = [], names = new Map(), view3 = false, tab = 'rrv';

  // ---------- loading ----------
  // a second folder with the same format can be compared with the first one: same page, same possession, other version
  if (DATA !== 'data') $('version').value = DATA;
  fetch('data_franks/games.json', { method: 'HEAD' }).then((r) => { $('versionBox').hidden = !r.ok; }).catch(() => {});
  $('version').onchange = (e) => { location.href = `?version=${e.target.value}${location.hash}`; };
  async function read(f) { const r = await fetch(`${DATA}/${f}`); if (!r.ok) throw new Error(`could not read ${f}`); return r.json(); }
  const fail = (e) => { $('status').textContent = `Could not load: ${e.message}`; };

  async function init() {
    try {
      games = await read('games.json');
      $('game').replaceChildren(...games.map((g) => new Option(`${g.away} at ${g.home} · ${g.date}`, g.id)));
      const [g, p, f] = location.hash.slice(1).split('/');
      await openGame(games.some((x) => x.id === g) ? g : (games.find((x) => x.home === 'DAL') || games[0]).id, p, +f || 0);
    } catch (e) { fail(e); }
  }
  async function openGame(id, want, f) {
    const mine = ++request; setPlaying(false); $('status').textContent = '';
    try {
      const [ix] = await Promise.all([read(`${id}/index.json`), RRV.load(id)]);
      if (mine !== request) return;
      game = ix.game; poss = ix.possessions.map((p) => ({ ...p, key: `${p.poss_id}_${p.seg}` })); names = new Map(); $('game').value = id;
      $('team').replaceChildren(new Option('Both teams', ''), new Option(`${game.home} defending`, game.home), new Option(`${game.away} defending`, game.away));
      fillList(); buildGame();
      const first = poss.find((p) => p.key === want) || shown.find((p) => RRV.recovered(p.key)) || shown[0];
      await open(first.key, f);
    } catch (e) { if (mine === request) fail(e); }
  }
  async function open(k, f = 0, seconds) {
    const mine = ++request, e = poss.find((p) => p.key === k); if (!e) return;
    try {
      const d = await read(`${game.id}/${e.file}`); if (mine !== request) return;
      const keep = playing; setPlaying(false);
      P = d; key = k; n = P.t.length; selected = -1; pos = clamp(seconds == null ? f : P.t.findIndex((t) => t >= seconds - 0.01), 0, n - 1);
      for (const s of ['off', 'def']) for (const p of P.players[s]) names.set(p.id, p.name);
      $('title').textContent = `${P.meta.offense.abbr} attacking, ${P.meta.defense.abbr} defending · ${P.meta.outcome}`; $('status').textContent = '';
      buildCourt(); buildTables(); buildTimes(); buildFrames(); buildRRV(); stamp = ''; if (view3) Court3D.show(P); draw(); markList();
      if (keep) setPlaying(true);
    } catch (err) { if (mine === request) fail(err); }
  }
  const nameOf = (id) => names.get(id) || `#${id}`;

  // ---------- possession list ----------
  function fillList() {
    const f = $('filter').value, t = $('team').value;
    shown = poss.filter((p) => (!t || p.defense === t) && (f === 'all' || (f === 'bd' && RRV.of(p.key).length) || (f === 'rec' && RRV.recovered(p.key)) || (f === 'score' && p.points > 0)));
    const o = $('sort').value; if (o === 'peak') shown = [...shown].sort((a, b) => RRV.score(b.key) - RRV.score(a.key));
    if (o === 'low' || o === 'high') shown = shown.filter((p) => RRV.value(p.key) != null).sort((a, b) => (RRV.value(a.key) - RRV.value(b.key)) * (o === 'low' ? 1 : -1));
    $('count').textContent = `${shown.length} possessions`;
    $('list').replaceChildren(...shown.map((p) => {
      const li = h('li'), b = h('button'), m = RRV.of(p.key).length; b.dataset.key = p.key;
      b.append(h('b', p.outcome), h('small', `${qName(p.period)} ${clockText(p.clock).replace(/\.\d$/, '')} · ${p.offense} attacking`));
      if (m) { const s = h('span', RRV.sgn(RRV.value(p.key)), RRV.value(p.key) < 0 ? 'rvN neg' : 'rvN'); s.append(h('small', m > 1 ? `RRV, ${m} breakdowns` : 'RRV')); b.append(s); }
      const k = RRV.spark(p.key); if (k) b.append(k);
      b.onclick = () => open(p.key); li.append(b); return li;
    }));
    markList();
  }
  function markList() {
    for (const b of $('list').querySelectorAll('button')) {
      const on = b.dataset.key === key; b.setAttribute('aria-current', on);
      if (on) { const l = $('list'), r = b.getBoundingClientRect(), q = l.getBoundingClientRect(); if (r.top < q.top || r.bottom > q.bottom) l.scrollTop += r.top - q.top - q.height / 3; }
    }
  }
  function move(d) { const i = shown.findIndex((p) => p.key === key), j = i < 0 ? 0 : i + d; if (shown[j]) open(shown[j].key); }

  // ---------- 2D court ----------
  function buildCourt() {
    const s = $('court'); s.replaceChildren();
    el('rect', { class: 'paint', x: 75, y: 17, width: 19, height: 16 }, s);
    marks = {}; 
    const L = el('g', { class: 'lines' }, s);
    el('rect', { x: 47, y: 0, width: 47, height: 50 }, L);
    el('rect', { x: 75, y: 17, width: 19, height: 16 }, L);
    el('circle', { cx: 75, cy: 25, r: 6 }, L);
    el('path', { d: 'M47 19 A6 6 0 0 1 47 31' }, L);
    el('path', { d: 'M94 3 L79.8 3 A23.75 23.75 0 0 0 79.8 47 L94 47' }, L);
    el('path', { d: 'M90 21 L88.75 21 A4 4 0 0 0 88.75 29 L90 29' }, L);
    el('line', { x1: 90, y1: 22, x2: 90, y2: 28, 'stroke-width': 0.4, stroke: '#444' }, L);
    el('circle', { cx: 88.75, cy: 25, r: 0.75, stroke: '#e0561b' }, L);
    marks = { halo: [], open: [], match: [], arrow: [], ep: [], off: [], def: [], names: [] };
    marks.trail = el('polyline', { fill: 'none', stroke: '#d99a00', 'stroke-width': 0.5, 'stroke-linecap': 'round', 'stroke-dasharray': '0.1 0.9', visibility: 'hidden' }, s);
    marks.focus = el('circle', { r: 2.7, fill: '#ffc21a', 'fill-opacity': 0.55, stroke: '#b97f00', 'stroke-width': 0.35, visibility: 'hidden' }, s);
    for (let k = 0; k < 5; k++) { marks.halo.push(el('circle', { fill: '#6a4ce2', 'fill-opacity': 0.24 }, s)); marks.open.push(el('circle', { fill: 'none', stroke: '#6a4ce2', 'stroke-width': 0.25 }, s)); }
    for (let j = 0; j < 5; j++) marks.match.push(Array.from({ length: 5 }, () => el('line', { stroke: '#333', 'stroke-width': 0.24 }, s)));
    for (let j = 0; j < 5; j++) {
      marks.arrow.push(el('path', { fill: 'none', stroke: '#333', 'stroke-width': 0.28, 'stroke-linecap': 'round' }, s));
      marks.ep.push(el('circle', { r: 1.25, fill: 'none', stroke: '#333', 'stroke-width': 0.2, 'stroke-dasharray': '0.5 0.4' }, s));
    }
    const player = (side, i) => {
      const g = el('g', { class: 'player' }, s);
      el('circle', { r: 1.45, 'stroke-width': 0.28, stroke: side === 'off' ? '#fff' : '#191919', fill: '#6a4ce2' }, g);
      el('text', { fill: side === 'off' ? '#fff' : '#191919' }, g, P.players[side][i].num);
      marks.names.push(el('text', { class: 'nm', y: 2.4 }, g, P.players[side][i].name.replace(/^.\. /, '')));
      g.addEventListener('pointermove', (e) => tip(e, side === 'off' ? offTip(i) : defTip(i)));
      g.addEventListener('pointerleave', hideTip);
      g.addEventListener('click', () => select(side === 'off' ? i : 5 + i));
      return g;
    };
    for (let k = 0; k < 5; k++) marks.off.push(player('off', k));
    for (let j = 0; j < 5; j++) marks.def.push(player('def', j));
    marks.ball = el('circle', { fill: '#f47230', stroke: '#fff', 'stroke-width': 0.15, 'pointer-events': 'none' }, s);
  }
  const frame = () => clamp(Math.round(pos), 0, n - 1);
  function guarding(j, f) { const row = P.p[f][j]; let k = 0; row.forEach((v, i) => { if (v > row[k]) k = i; }); return [k, row[k]]; }
  const space = (k, f) => Math.min(...P.def[f].map((d) => Math.hypot(d[0] - P.off[f][k][0], d[1] - P.off[f][k][1])));
  const isOpen = (k, f) => P.handler[f] !== k && P.V[f][k] >= 1 && space(k, f) >= 8 && space(k, f) - Math.min(...P.ep[f].map((d) => Math.hypot(d[0] - P.off[f][k][0], d[1] - P.off[f][k][1]))) >= 4;      // left open: see the legend
  function closest(k, f) { let b = 0; P.p[f].forEach((r, j) => { if (r[k] > P.p[f][b][k]) b = j; }); return [b, P.p[f][b][k]]; }
  const partner = (q, f) => (q < 0 ? -1 : q < 5 ? (closest(q, f)[1] > 0.3 ? 5 + closest(q, f)[0] : -1) : guarding(q - 5, f)[0]);
  function offTip(k) { const f = frame(); return `${P.players.off[k].name}\nThreat ${num(P.T[f][k])} = ball ${num(P.A[f][k])} × shot ${num(P.V[f][k])}\nClosest defender ${num(space(k, f), 1)} ft`; }
  function defTip(j) { const f = frame(), [k, w] = guarding(j, f); return `${P.players.def[j].name}\nGuarding ${P.players.off[k].name} (${Math.round(w * 100)}%)\nExposure ${signed(P.E_def[f][j])} points`; }

  // ---------- side tables ----------
  function buildTables() {
    const row = (c) => { const tr = h('tr'); for (let i = 0; i < c; i++) tr.appendChild(h('td')); return tr; };
    $('defT').tBodies[0].replaceChildren(...P.players.def.map((p, j) => { const tr = row(4); tr.cells[0].append(h('i', '', 'sw'), `${p.num} ${p.name}`); tr.onclick = () => select(5 + j); return tr; }));
    $('offT').tBodies[0].replaceChildren(...P.players.off.map((p, k) => { const tr = row(6); tr.cells[0].textContent = `${p.num} ${p.name}`; tr.cells[0].append(h('span', 'open', 'openTag')); tr.onclick = () => select(k); return tr; }));
  }
  function select(j) { selected = selected === j ? -1 : j; buildTimes(); draw(); }

  // ---------- time charts ----------
  function path(vals, x, y) { let on = false; return vals.map((v, i) => { if (v == null) { on = false; return ''; } const c = `${on ? 'L' : 'M'}${x(i).toFixed(1)} ${y(v).toFixed(1)}`; on = true; return c; }).join(''); }
  function at(sec) {                                                 // seconds to moment index; a few possessions miss some frames
    const T = P.t; let i = 0; while (i < T.length - 2 && T[i + 1] <= sec) i++;
    return i + (sec - T[i]) / (T[i + 1] - T[i]);
  }
  let teamX = null;
  // area between the curve and a level, only on one side of it (sign 1 = above, -1 = under), from moment a to b
  function between(vals, a, b, ref, sign, x, y) {
    const up = [], add = (i, v) => up.push(`${x(i).toFixed(1)},${y(sign > 0 ? Math.max(v, ref) : Math.min(v, ref)).toFixed(1)}`);
    for (let i = a; i <= b; i++) { if (vals[i] == null) continue; add(i, vals[i]); const w = i < b ? vals[i + 1] : null; if (w != null && (vals[i] - ref) * (w - ref) < 0) add(i + (ref - vals[i]) / (w - vals[i]), ref); }
    return `${x(a).toFixed(1)},${y(ref).toFixed(1)} ${up.join(' ')} ${x(b).toFixed(1)},${y(ref).toFixed(1)}`;
  }
  function buildTimes() {
    if (!P) return;
    cursors = []; const s = $('timeline'); s.replaceChildren();
    const W = s.clientWidth, D = RRV.def, bs = RRV.of(key), sig = RRV.signal(key) || P.E_team, own = selected < 0 ? null : selected < 5 ? P.T.map((r, i) => (r[selected] == null ? null : r[selected] - P.T_ep[i][selected])) : P.E_def.map((r) => r[selected - 5]);
    const m = { l: 52, r: 24 }, A = { t: 46, b: 218 }, R = { t: 262, b: 336 }, H = 362, GREEN = '#1e8a4f', RED = '#d63333'; s.setAttribute('viewBox', `0 0 ${W} ${H}`);
    const vals = known([...sig, ...(own || [])]), step = (r) => [0.02, 0.05, 0.1, 0.2, 0.5].find((q) => r / q <= 5) || 1, lo = Math.min(-0.05, ...vals), hi = Math.max((D.high || 0.1) * 1.6, ...vals) * 1.04;
    const x = (i) => m.l + (W - m.l - m.r) * clamp(i, 0, n - 1) / (n - 1), y = (v) => A.t + (A.b - A.t) * (hi - v) / (hi - lo); teamX = { l: m.l, w: W - m.l - m.r };
    const text = (tx, ty, t, cls = '', anchor = 'start') => el('text', { x: tx, y: ty, class: cls, 'text-anchor': anchor }, s, t), rule = (y0, c, extra = {}) => el('line', { x1: m.l, x2: W - m.r, y1: y0, y2: y0, stroke: c, ...extra }, s);
    text(m.l, A.t - 32, 'Exposure (points)', 'ttl'); text(m.l, R.t - 12, `RRV (points), builds up for ${D.window_s || 2} s after the peak`, 'ttl');
    if (D.settle_s > P.t[0]) { const w = x(at(D.settle_s)) - m.l; el('rect', { x: m.l, y: A.t, width: w, height: A.b - A.t, fill: '#f0f0ed' }, s); if (w > 130) text(m.l + 6, A.b - 7, 'Getting set, not counted'); }
    const q = step(hi - lo); for (let v = Math.ceil(lo / q) * q; v <= hi; v += q) { rule(y(v), Math.abs(v) < 1e-9 ? '#8a8a85' : '#e7e7e3'); text(m.l - 8, y(v) + 4, Math.abs(v) < 1e-9 ? '0' : v.toFixed(q < 0.1 ? 2 : 1).replace('-', '−'), '', 'end'); }
    // breakdowns: a light band through both panels, coloured areas against the start line
    const build = bs.flatMap((b) => b.build || []), rl = Math.min(0, ...build) * 1.1, rh = Math.max(0.05, ...build) * 1.15, yr = (v) => R.t + (R.b - R.t) * (rh - v) / (rh - rl);
    bs.forEach((b, z) => {
      const i0 = Math.round(at(b.start)), i1 = Math.max(i0 + 1, Math.round(at(b.end))), ip = Math.round(at(b.peak)), w = b.build.length - 1, x0 = x(i0), x1 = x(i1), fin = RRV.final(b), top = sig[ip], held = [];
      for (let q = 0, v = top; q <= w; q++) { if (held.stop || sig[ip + q] == null) held.stop = true; else v = sig[ip + q]; held[ip + q] = v; }
      el('rect', { x: x0, y: A.t, width: x1 - x0, height: R.b - A.t, fill: '#191919', 'fill-opacity': 0.05 }, s);
      el('polygon', { points: between(sig, i0, i1, D.high, 1, x, y), fill: RED, 'fill-opacity': 0.4 }, s);
      el('polygon', { points: between(held, ip, ip + w, top, -1, x, y), fill: GREEN, 'fill-opacity': 0.35 }, s); el('line', { x1: x(ip), x2: x(ip + w), y1: y(top), y2: y(top), stroke: GREEN, 'stroke-dasharray': '3 3' }, s);
      const L = rrvLine(b, ip); el('polygon', { points: between(L, ip, ip + w, 0, 1, x, yr), fill: GREEN, 'fill-opacity': 0.3 }, s); el('path', { d: path(L, x, yr), fill: 'none', stroke: GREEN, 'stroke-width': 2.5, 'stroke-linejoin': 'round' }, s);
      const xe = x(ip + w), left = xe > W - 90; el('circle', { cx: xe, cy: yr(fin), r: 4, fill: GREEN, stroke: '#fff', 'stroke-width': 1.5 }, s); text(xe + (left ? -9 : 9), clamp(yr(fin) + 4, R.t + 9, R.b), `RRV ${RRV.sgn(fin)}`, 'val', left ? 'end' : 'start');
      text(clamp(x0, m.l, W - 110), A.t - 6, bs.length > 1 ? `Breakdown ${z + 1}` : 'Breakdown', 'val');
    });
    rule(yr(0), '#8a8a85'); text(m.l - 8, yr(0) + 4, '0', '', 'end'); if (!bs.length) text(m.l + 6, yr(0) - 8, 'No breakdown in this possession');
    const end = P.E_team.reduce((a, v, i) => (v == null ? a : i), -1), shot = (P.events || []).filter((e) => e.kind === 'shot');
    if (D.high != null) { rule(y(D.high), '#a11f1f', { 'stroke-dasharray': '7 4', 'stroke-width': 1.5 }); rule(y(D.low), '#14663a', { 'stroke-dasharray': '2 4', 'stroke-width': 1.5 }); const side = x(n - 1) - x(end) > 150; if (side) { text(W - m.r - 4, y(D.high) - 5, `start line ${D.high.toFixed(2)}`, '', 'end'); text(W - m.r - 4, y(D.low) + 13, `end line ${D.low.toFixed(2)}`, '', 'end'); } else { text(m.l + 6, y(D.high) - 5, `start line ${D.high.toFixed(2)}`); text(m.l + 6, y(D.low) - 5, `end line ${D.low.toFixed(2)}`); } }
    const every = P.t[n - 1] - P.t[0] > 16 ? 4 : 2; for (let c = 0; c <= P.t[n - 1]; c += every) if (c >= P.t[0]) text(x(at(c)), H - 6, `${c} s`, '', 'middle');
    for (const e of P.events || []) {
      const ex = x(at(e.t)), sh = e.kind === 'shot', g = el('g', {}, s);
      if (sh) { el('line', { x1: ex, x2: ex, y1: A.t - 20, y2: R.b, stroke: '#191919', 'stroke-width': 1.5 }, g); el('text', { x: ex + (ex > W * 0.45 ? -6 : 6), y: A.t - 20, class: 'val', 'text-anchor': ex > W * 0.45 ? 'end' : 'start' }, g, e.label); }
      else { el('line', { x1: ex, x2: ex, y1: A.b - 8, y2: A.b, stroke: '#777' }, g); el('circle', { cx: ex, cy: A.b, r: 4, fill: '#fff', stroke: '#555', 'stroke-width': 1.5 }, g); }
      g.addEventListener('pointermove', (ev) => { ev.stopPropagation(); tip(ev, `${sh ? 'Shot' : 'Pass'}: ${e.label}\n${e.t.toFixed(1)} s`); });
    }
    const peaks = () => bs.forEach((b) => { const ip = Math.round(at(b.peak)); el('circle', { cx: x(ip), cy: y(sig[ip]), r: 5, fill: '#a11f1f', stroke: '#fff', 'stroke-width': 1.5 }, s); });
    if (own) el('path', { d: path(own, x, y), fill: 'none', stroke: '#d99a00', 'stroke-width': 2.5, 'stroke-linejoin': 'round' }, s);
    $('ownKey').hidden = !own; if (own) $('ownKey').lastElementChild.textContent = `${(selected < 5 ? P.players.off[selected] : P.players.def[selected - 5]).name}, own part`;
    el('path', { d: path(sig, x, y), fill: 'none', stroke: '#191919', 'stroke-width': 2.5, 'stroke-linejoin': 'round' }, s);
    peaks();
    const gap = x(n - 1) - x(at(shot.length ? shot[shot.length - 1].t : P.t[n - 1])); if (gap > 90) text(x(n - 1) - 6, A.b - 7, gap > 180 ? 'After the shot: not measured' : 'Not measured', '', 'end');
    cursors.push({ x, line: el('line', { y1: A.t - 6, y2: R.b, stroke: '#1f6fd0', 'stroke-width': 2 }, s) });
    if (tab === 'defs') buildDefs();
  }
  const rrvLine = (b, i0) => { const a = []; b.build.forEach((v, i) => { a[i0 + i] = v; }); for (let i = 0; i < i0; i++) a[i] = null; return a; };
  function buildDefs() {
    const q = $('multiples'); q.replaceChildren(); cursors = cursors.slice(0, 1);
    const W = q.clientWidth, H = q.clientHeight, narrow = W < 700; if (!W) return;
    q.setAttribute('viewBox', `0 0 ${W} ${H}`);
    const all = known(P.E_def.flat()), a = Math.min(-0.05, ...all), b = Math.max(0.1, ...all), cw = narrow ? W : (W - 56) / 5, ch = narrow ? H / 5 : H;
    for (let j = 0; j < 5; j++) {
      const ox = narrow ? 0 : j * (cw + 14), oy = narrow ? j * ch : 0, g = el('g', {}, q), on = selected === 5 + j, v = P.E_def.map((r) => r[j]), top = known(v);
      g.addEventListener('click', () => select(5 + j));
      el('rect', { x: ox, y: oy, width: cw, height: ch - 4, rx: 6, fill: on ? '#e8f0fb' : '#f6f6f3' }, g);
      el('text', { x: ox + 8, y: oy + 15, style: on ? 'font-weight:700;fill:#191919' : '' }, g, P.players.def[j].name);
      const xx = (i) => ox + 8 + (cw - 16) * i / (n - 1), yy = (e) => oy + 24 + (ch - 38) * (b - e) / (b - a);
      if (top.length) el('text', { x: ox + cw - 8, y: oy + 15, 'text-anchor': 'end' }, g, `max ${signed(Math.max(...top))}`);
      el('line', { x1: xx(0), x2: xx(n - 1), y1: yy(0), y2: yy(0), stroke: '#ccc' }, g);
      el('path', { d: path(v, xx, yy), fill: 'none', stroke: on ? '#1f6fd0' : '#444', 'stroke-width': 2, 'stroke-linejoin': 'round' }, g);
      cursors.push({ x: xx, line: el('line', { y1: oy + 22, y2: oy + ch - 10, stroke: '#1f6fd0' }, g) });
    }
  }
  const pick = (e) => { const r = $('timeline').getBoundingClientRect(); return Math.round(clamp((e.clientX - r.left - teamX.l) / teamX.w * (n - 1), 0, n - 1)); };
  let drag = false;
  $('timeline').onpointerdown = (e) => { if (!P) return; drag = true; e.currentTarget.setPointerCapture(e.pointerId); setPlaying(false); pos = pick(e); draw(); };
  $('timeline').onpointermove = (e) => { if (!P) return; const f = pick(e); if (drag) { pos = f; draw(); } tip(e, `${P.t[f].toFixed(1)} s\nExposure ${signed((RRV.signal(key) || P.E_team)[f])}${RRV.live(key, P.t[f]) ? `\nRRV ${RRV.sgn(RRV.live(key, P.t[f]).value)}` : ''}`); };
  $('timeline').onpointerup = $('timeline').onpointercancel = () => { drag = false; };
  $('timeline').onpointerleave = hideTip;
  function tip(e, text) { const t = $('tip'); t.textContent = text; t.hidden = false; t.style.left = clamp(e.clientX + 14, 4, innerWidth - t.offsetWidth - 4) + 'px'; t.style.top = clamp(e.clientY + 14, 4, innerHeight - t.offsetHeight - 4) + 'px'; }
  function hideTip() { $('tip').hidden = true; }

  // ---------- tabs ----------
  function buildRRV() {
    const b = RRV.of(key), box = $('rrv');
    box.replaceChildren(b.length ? RRV.table(b.map((x, i) => ({ b: x, lead: [`${i + 1}. at ${x.start.toFixed(1)} s`] })), { lead: ['Start'], name: nameOf, onPick: (r) => seek(r.b.start) }) : h('p', 'No breakdown in this possession.'), h('p', RRV.def.text, 'note'));
  }
  function buildFrames() {
    const sig = RRV.signal(key), head = ['Second', 'Clock', 'Shot clock', 'Ball', 'Team exposure', ...(sig ? ['Smoothed'] : []), ...P.players.def.map((p) => p.name)];
    const tr = h('tr'); head.forEach((x) => tr.appendChild(h('th', x))); $('frameT').tHead.replaceChildren(tr);
    $('frameT').tBodies[0].replaceChildren(...P.t.map((t, f) => {
      const r = h('tr'); if (RRV.at(key, t)) r.classList.add('in');
      const c = [t.toFixed(1), clockText(P.game_clock[f]), num(P.shot_clock[f], 1), P.handler[f] < 0 ? 'in the air' : P.players.off[P.handler[f]].name, signed(P.E_team[f]), ...(sig ? [signed(sig[f])] : [])];
      c.forEach((x) => r.appendChild(h('td', x)));
      P.E_def[f].forEach((v) => { const d = h('td', signed(v)); d.style.background = colour(v, true); r.appendChild(d); });
      r.onclick = () => { setPlaying(false); pos = f; draw(); }; return r;
    }));
  }
  function buildGame() {
    const box = $('gameTab'); box.replaceChildren(); if (!RRV.ready) { box.append(h('p', RRV.def.text)); return; }
    box.append(RRV.gameTable(poss), h('h2', 'RRV of every breakdown (black line = team median, click a dot to watch it)'), RRV.dots(poss, { onPick: (d) => open(d.p.key, 0, d.b.start - 1), tip, hide: hideTip }));
    box.append(h('h2', 'Highest breakdown peak in each possession'));
    const s = el('svg', { class: 'strip', role: 'img', 'aria-label': 'Highest breakdown peak per possession, by defending team' }, box);
    const W = Math.max(600, $('tabs').clientWidth - 26), H = 170; s.setAttribute('viewBox', `0 0 ${W} ${H}`);
    const top = Math.max(0.2, ...poss.map((p) => RRV.score(p.key))), w = (W - 60) / poss.length;
    [game.home, game.away].forEach((t, i) => {
      const y0 = i ? H - 18 : 76; el('text', { x: 0, y: y0 - 24 }, s, `${t} def.`); el('line', { x1: 56, x2: W, y1: y0, y2: y0, stroke: '#ccc' }, s);
      poss.forEach((p, q) => { const v = RRV.score(p.key); if (p.defense !== t || !v) return; const b = el('rect', { class: 'bar', x: 58 + q * w, y: y0 - 64 * v / top, width: Math.max(3, w - 1), height: 64 * v / top, rx: 1, fill: '#d63333' }, s); b.addEventListener('pointermove', (e) => tip(e, `${qName(p.period)} ${clockText(p.clock)} · ${p.outcome}\nPeak ${v.toFixed(2)} points`)); b.addEventListener('pointerleave', hideTip); b.addEventListener('click', () => { const z = RRV.of(p.key); open(p.key, 0, z.length ? z[0].start - 1 : 0); }); });
    });
    let last = 0; poss.forEach((p, q) => { if (p.period !== last) { last = p.period; el('line', { x1: 57 + q * w, x2: 57 + q * w, y1: 8, y2: H - 18, stroke: '#ddd' }, s); el('text', { x: 60 + q * w, y: H - 4 }, s, qName(last)); } });
  }
  function seek(sec) { setPlaying(false); pos = clamp(Math.round(at(sec)), 0, n - 1); draw(); }
  for (const b of document.querySelectorAll('[data-tab]')) b.onclick = () => {
    tab = b.dataset.tab;
    for (const o of document.querySelectorAll('[data-tab]')) { o.setAttribute('aria-selected', o === b); $(o.dataset.tab).hidden = o !== b; }
    if (tab === 'gameTab') buildGame();
    buildTimes(); draw();
  };

  // ---------- drawing one moment ----------
  function placed() {                                  // positions between moments come from the stored 25 Hz data
    const F = P.fine, u = clamp(pos * P.meta.fine, 0, F.ball.length - 1), a = Math.floor(u), b = Math.min(a + 1, F.ball.length - 1), w = u - a;
    const mix = (p, q) => p.map((v, i) => v + (q[i] - v) * w);
    return { off: F.off[a].map((o, k) => mix(o, F.off[b][k])), def: F.def[a].map((o, k) => mix(o, F.def[b][k])), ball: mix(F.ball[a], F.ball[b]) };
  }
  function draw() {
    if (!P) return;
    const i = clamp(Math.floor(pos), 0, n - 1), k1 = Math.min(i + 1, n - 1), u = pos - i, f = frame(), { off, def, ball } = placed();
    const ep = P.ep[i].map((d, j) => d.map((v, q) => v + (P.ep[k1][j][q] - v) * u)), t = P.t[i] + (P.t[k1] - P.t[i]) * u;
    const show = { ep: $('tEP').checked, match: $('tMatch').checked, threat: $('tThreat').checked, names: $('tNames').checked };
    const vis = (e, on) => e.setAttribute('visibility', on ? 'visible' : 'hidden');
    show.partner = partner(selected, f);
    const opens = P.players.off.map((_, k) => isOpen(k, f));
    if (view3) Court3D.draw({ pos, f, t, ep, show, selected, opens, heatmap: null, colours: P.E_def[f].map((v) => colour(v)) });
    else {
      const lit = (q) => selected < 0 || q === selected || q === show.partner || (q < 5 && P.handler[f] === q);
      marks.off.concat(marks.def).forEach((g, q) => g.classList.toggle('fade', !lit(q))); marks.halo.forEach((g, k) => g.classList.toggle('fade', !lit(k))); marks.open.forEach((g, k) => { g.classList.toggle('fade', !lit(k)); vis(g, show.threat && opens[k]); g.setAttribute('cx', off[k][0]); g.setAttribute('cy', off[k][1]); g.setAttribute('r', 4.4 * Math.sqrt(P.V[f][k] || 0)); });
      vis(marks.focus, selected >= 0); vis(marks.trail, selected >= 0);
      if (selected >= 0) {
        const xy = selected < 5 ? off[selected] : def[selected - 5], src = selected < 5 ? P.fine.off : P.fine.def, u1 = Math.min(src.length - 1, Math.round(pos * P.meta.fine)), tr = [];
        marks.focus.setAttribute('cx', xy[0]); marks.focus.setAttribute('cy', xy[1]); for (let q = Math.max(0, u1 - 75); q <= u1; q += 3) tr.push(src[q][selected % 5].join(',')); marks.trail.setAttribute('points', tr.join(' '));
      }
      for (let k = 0; k < 5; k++) {
        const [x, y] = off[k], c = marks.halo[k]; marks.off[k].setAttribute('transform', `translate(${x} ${y})`);
        c.setAttribute('cx', x); c.setAttribute('cy', y); c.setAttribute('r', 4.4 * Math.sqrt(Math.max(0, P.T[f][k] || 0))); vis(c, show.threat);   // area is proportional to threat
      }
      for (let j = 0; j < 5; j++) {
        const [x, y] = def[j], [ex, ey] = ep[j], g = marks.def[j], dim = lit(5 + j) ? 1 : 0.2;
        g.setAttribute('transform', `translate(${x} ${y})`); g.firstChild.setAttribute('fill', colour(P.E_def[f][j])); g.firstChild.setAttribute('stroke-width', selected === 5 + j ? 0.55 : 0.28);
        const d = Math.hypot(ex - x, ey - y), a = marks.arrow[j], c = marks.ep[j];
        c.setAttribute('cx', ex); c.setAttribute('cy', ey); c.setAttribute('opacity', dim); a.setAttribute('opacity', dim); vis(c, show.ep); vis(a, show.ep && d > 2.2);
        if (d > 2.2) { const ux = (ex - x) / d, uy = (ey - y) / d; a.setAttribute('d', `M${x + ux * 1.5} ${y + uy * 1.5}L${ex} ${ey}M${ex - ux * 0.9 - uy * 0.55} ${ey - uy * 0.9 + ux * 0.55}L${ex} ${ey}L${ex - ux * 0.9 + uy * 0.55} ${ey - uy * 0.9 - ux * 0.55}`); }
        marks.match[j].forEach((l, k) => { const w = P.p[f][j][k]; vis(l, (show.match && w > 0.05) || (w > 0.3 && (selected === 5 + j || selected === k))); l.setAttribute('x1', x); l.setAttribute('y1', y); l.setAttribute('x2', off[k][0]); l.setAttribute('y2', off[k][1]); l.setAttribute('stroke-opacity', w * dim); });
      }
      marks.names.forEach((e, q) => vis(e, show.names || q === selected || q === show.partner));
      const rank = (j) => (selected === 5 + j ? 1e9 : P.E_def[f][j] || 0), order = [0, 1, 2, 3, 4].sort((a, b) => rank(a) - rank(b)), o = order.join('');
      if (o !== marks.order) { marks.order = o; order.forEach((j) => $('court').insertBefore(marks.def[j], marks.ball)); }
      marks.ball.setAttribute('cx', ball[0]); marks.ball.setAttribute('cy', ball[1]); marks.ball.setAttribute('r', 0.6 + 0.03 * clamp(ball[2] || 0, 0, 16));
    }
    cursors.forEach((c) => { const x = c.x(pos); c.line.setAttribute('x1', x); c.line.setAttribute('x2', x); });

    // numbers always belong to a stored moment, never to an in-between one; they change only with the moment
    const now = `${key}|${f}|${selected}|${tab}`; if (now !== stamp) { stamp = now; numbers(f); }
    if (!playing) history.replaceState(null, '', `#${game.id}/${key}/${f}`);
  }
  let stamp = '';
  function numbers(f) {
    const bd = RRV.at(key, P.t[f]);
    $('clock').textContent = `${qName(P.meta.period)} ${clockText(P.game_clock[f])} · shot clock ${num(P.shot_clock[f], 1)} · moment ${f + 1}/${n}`;
    $('eTeam').textContent = signed(P.E_team[f]);
    $('state').textContent = P.E_team[f] == null ? 'Not measured' : bd ? 'Breakdown' : P.t[f] < RRV.def.settle_s ? 'Getting set' : 'No breakdown'; $('state').className = bd ? 'bd' : '';
    const L = RRV.live(key, P.t[f]), up = RRV.of(key).length; $('rrvNow').textContent = L ? RRV.sgn(L.value) : '–'; $('rrvNow').className = L && L.value < 0 ? 'neg' : '';
    $('rrvTxt').textContent = L ? (L.done ? `Better than ${Math.round(L.rank)}% of breakdowns this season. Result: ${L.result}${L.when === '–' ? '' : `, ${L.when.toLowerCase()} the breakdown`}.` : `Removed so far, ${Math.max(0, P.t[f] - L.b.peak).toFixed(1)} s after the peak.`) : up ? 'RRV starts at the peak of a breakdown.' : 'No breakdown in this possession, so no RRV.';
    const fo = $('focus'); fo.hidden = selected < 0;
    if (selected >= 0) {
      const o = selected < 5, i = selected % 5, q = partner(selected, f), who = q < 0 ? null : (q < 5 ? P.players.off[q] : P.players.def[q - 5]).name, me = o ? P.players.off[i] : P.players.def[i], b = h('button', 'Clear'), d = h('div'); b.onclick = () => select(selected);
      const text = o ? `${who ? `Guarded by ${who}` : 'Nobody assigned'}, closest defender ${num(space(i, f), 1)} ft away. Shot worth ${num(P.V[f][i])}, chance he gets the ball ${P.A[f][i] == null ? '–' : Math.round(100 * P.A[f][i]) + '%'}.`
        : `Guarding ${who}, ${num(Math.hypot(P.def[f][i][0] - P.off[f][q][0], P.def[f][i][1] - P.off[f][q][1]), 1)} ft from him. Own exposure ${signed(P.E_def[f][i])}.`;
      d.append(h('b', `${me.num} ${me.name}`), text); fo.replaceChildren(d, b);
    }
    [...$('defT').tBodies[0].rows].forEach((tr, j) => {
      const [k, w] = guarding(j, f); tr.className = selected === 5 + j ? 'sel' : ''; tr.cells[0].firstChild.style.background = colour(P.E_def[f][j]);
      tr.cells[1].textContent = `${P.players.off[k].name} (${Math.round(w * 100)}%)`; tr.cells[2].textContent = signed(P.E_def[f][j]); tr.cells[3].textContent = num(P.d_def[f][j], 1);
    });
    const alone = P.E_def[f].reduce((s, v) => s + (v || 0), 0);
    $('shared').textContent = P.E_team[f] == null ? 'After a shot nothing is measured. If the offense keeps the ball, counting starts again 3 seconds later.' : `Covered or created together: ${signed(P.E_team[f] - alone)} points (team exposure minus the five defenders alone).`;
    [...$('offT').tBodies[0].rows].forEach((tr, k) => {
      tr.className = `${P.handler[f] === k ? 'hold' : ''} ${selected === k ? 'sel' : ''}`; tr.cells[0].lastChild.hidden = !isOpen(k, f); tr.cells[1].textContent = num(space(k, f), 1);
      [P.V, P.A, P.T, P.T_ep].forEach((a, c) => { tr.cells[c + 2].textContent = num(a[f][k]); });
    });
    if (tab === 'frames') [...$('frameT').tBodies[0].rows].forEach((r, q) => { r.classList.toggle('sel', q === f); if (q === f) { const b = r.closest('.scroll'); if (r.offsetTop < b.scrollTop + 30 || r.offsetTop > b.scrollTop + b.clientHeight - 40) b.scrollTop = r.offsetTop - b.clientHeight / 2; } });
  }

  // ---------- playback and controls ----------
  function setPlaying(on) { playing = on; $('play').textContent = on ? 'Pause' : 'Play'; if (on) { last = performance.now(); requestAnimationFrame(tick); } }
  function tick(now) {
    if (!playing) return;
    pos += (now - last) / 1000 * P.meta.hz * +$('speed').value; last = now;
    if (pos >= n - 1) { pos = n - 1; setPlaying(false); }
    draw(); if (playing) requestAnimationFrame(tick);
  }
  function toggle() { if (!P) return; if (!playing && pos >= n - 1) pos = 0; setPlaying(!playing); }
  function step(d) { if (!P) return; setPlaying(false); pos = clamp(Math.round(pos) + d, 0, n - 1); draw(); }
  function setView(three) {
    if (three && !Court3D.start($('court3d'), () => draw())) { $('status').textContent = '3D is not available in this browser.'; return; }
    view3 = three; $('court3d').hidden = $('cams').hidden = $('note3d').hidden = !three; $('v2').setAttribute('aria-pressed', !three); $('v3').setAttribute('aria-pressed', three);
    if (three && P) { Court3D.resize(); Court3D.show(P); } draw();
  }
  $('v2').onclick = () => setView(false); $('v3').onclick = () => setView(true);
  for (const b of $('cams').children) b.onclick = () => { Court3D.camera(b.dataset.cam); draw(); };
  $('play').onclick = toggle; $('back').onclick = () => step(-1); $('fwd').onclick = () => step(1); $('prevP').onclick = () => move(-1); $('nextP').onclick = () => move(1);
  $('game').onchange = (e) => openGame(e.target.value); for (const id of ['filter', 'team', 'sort']) $(id).onchange = fillList;
  for (const id of ['tEP', 'tMatch', 'tThreat', 'tNames']) $(id).onchange = draw;
  addEventListener('keydown', (e) => {
    if (e.target.tagName === 'SELECT' || (e.key === ' ' && /INPUT|BUTTON/.test(e.target.tagName))) return;
    const a = { ' ': toggle, ArrowLeft: () => step(-1), ArrowRight: () => step(1), ArrowUp: () => move(-1), ArrowDown: () => move(1) }[e.key];
    if (a) { e.preventDefault(); a(); }
  });
  addEventListener('resize', () => { if (!P) return; buildTimes(); if (view3) Court3D.resize(); draw(); });
  init();
})();
