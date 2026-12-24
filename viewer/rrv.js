// Breakdowns and recovery (RRV): the only part of the viewer that knows about this step.
// It reads data/<game>/rrv.json, written by scripts/export_rrv.py. The rest of the viewer uses only:
//   RRV.load(game)            read the file (a missing file just means no breakdowns are shown)
//   RRV.def                   { settle_s, high, low, high_label, low_label, text }
//   RRV.of(key)               breakdowns of one possession: [{ start, peak, end, values }] in seconds
//   RRV.at(key, t)            the breakdown running at time t, or null
//   RRV.signal(key)           the curve the rule was applied to, one value per moment (null = not counted)
//   RRV.score(key)            number used to order possessions
//   RRV.live(key, t)          recovery value built up so far
//   RRV.table(list, opts)     table with whatever columns the file lists
//   RRV.gameTable(possessions)  one row per defending team
// To change the definition, change the Python step and export again. New columns appear by themselves.
window.RRV = (function () {
  let D = null, byPoss = new Map();
  const none = { settle_s: 0, high: null, low: null, text: 'No breakdown file for this game.' };
  const col = (key) => D.columns.findIndex((c) => c.key === key);
  const median = (a) => { const s = a.filter((v) => v != null).sort((x, y) => x - y); return s.length ? (s[(s.length - 1) >> 1] + s[s.length >> 1]) / 2 : null; };

  const sgn = (v, d = 3) => (v == null ? '–' : Math.abs(v) < 0.5 * 10 ** -d ? (0).toFixed(d) : (v > 0 ? '' : '−') + Math.abs(v).toFixed(d));
  function fmt(v, c, name) {
    if (v == null) return '–';
    if (c.type === 'signed') return sgn(v, c.digits); return c.type === 'percent' ? `${Math.round(v)}%` : c.type === 'number' ? v.toFixed(c.digits).replace('-', '−') : c.type === 'player' ? name(v) : v;
  }
  function make(tag, text, cls) { const e = document.createElement(tag); if (text !== undefined) e.textContent = text; if (cls) e.className = cls; return e; }

  const NS = 'http://www.w3.org/2000/svg', svg = (n, a, p, t) => { const e = document.createElementNS(NS, n); for (const k in a) e.setAttribute(k, a[k]); if (t !== undefined) e.textContent = t; if (p) p.appendChild(e); return e; };
  const val = (b, k) => { const i = col(k); return i < 0 ? null : b.values[i]; };

  return {
    // RRV at time t for the breakdown that is running or was last: it builds up from the peak for window_s seconds
    live(key, t) {
      const b = this.of(key).filter((x) => x.peak <= t + 0.01).pop(); if (!b || !b.build) return null;
      const i = Math.round((t - b.peak) * 5), done = i >= b.build.length - 1; return { value: done ? val(b, 'rrv') : b.build[Math.max(0, i)], done, rank: val(b, 'rank'), result: val(b, 'result'), when: val(b, 'when'), b };
    },
    final: (b) => val(b, 'rrv'),
    value(key) { const v = D ? this.of(key).map((b) => val(b, 'rrv')).filter((x) => x != null) : []; return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null; },
    spark(key) {                                             // small curve for the possession list, breakdowns in red
      const s = this.signal(key); if (!s || !s.some((v) => v != null)) return null; const e = svg('svg', { class: 'spark', viewBox: '0 0 200 18', preserveAspectRatio: 'none' }), n = s.length - 1 || 1, y = (v) => 14 - 13 * Math.max(-0.2, Math.min(1, v / 0.25));
      let on = false; const d = s.map((v, i) => { if (v == null) { on = false; return ''; } const c = `${on ? 'L' : 'M'}${(200 * i / n).toFixed(1)} ${y(v).toFixed(1)}`; on = true; return c; }).join('');
      svg('path', { d, fill: 'none', stroke: '#8a8a85', 'stroke-width': 1.2, 'vector-effect': 'non-scaling-stroke' }, e); svg('line', { x1: 0, x2: 200, y1: y(D.definition.high), y2: y(D.definition.high), stroke: '#d63333', 'stroke-width': 0.6, 'stroke-dasharray': '2 3', 'vector-effect': 'non-scaling-stroke' }, e); return e;
    },
    dots(possessions, { onPick, tip, hide }) {              // every breakdown of the game: one dot at its recovery value, one row per defense
      const e = svg('svg', { class: 'dots', viewBox: '0 0 900 150', role: 'img', 'aria-label': 'Recovery value of every breakdown, by defending team' }), all = possessions.flatMap((p) => this.of(p.key).map((b) => ({ p, b, v: val(b, 'rrv') }))), hi = Math.max(0.2, ...all.map((d) => d.v)), lo = Math.min(-0.02, ...all.map((d) => d.v)), x = (v) => 70 + 810 * (Math.max(lo, v) - lo) / (hi - lo);
      
      const teams = [...new Set(possessions.map((p) => p.defense))].sort(), md = D.definition.rrv_median; svg('line', { x1: x(md), x2: x(md), y1: 16, y2: 124, stroke: '#888', 'stroke-dasharray': '4 4' }, e); svg('text', { x: x(md) + 5, y: 13 }, e, `league median ${sgn(md)}`);
      for (let v = 0; v <= hi; v += 0.05) svg('text', { x: x(v), y: 142, 'text-anchor': 'middle' }, e, sgn(v, 2));
      teams.forEach((t, r) => { const y0 = 45 + r * 52, q = all.filter((d) => d.p.defense === t).sort((a, b) => a.v - b.v), used = []; svg('text', { x: 0, y: y0 + 4, style: 'font-weight:700;fill:#191919' }, e, t); svg('line', { x1: 64, x2: 885, y1: y0, y2: y0, stroke: '#e6e6e2' }, e);
        for (const d of q) { let k = 0; while (used.some((u) => Math.abs(u[0] - x(d.v)) < 9 && u[1] === k)) k = k > 0 ? -k : -k + 1; used.push([x(d.v), k]); const c = svg('circle', { cx: x(d.v), cy: y0 + Math.max(-20, Math.min(20, k * 8)), r: 4.5, fill: '#1e8a4f', 'fill-opacity': 0.75, stroke: '#fff' }, e); c.addEventListener('pointermove', (ev) => tip(ev, `RRV ${sgn(d.v)} (better than ${Math.round(val(d.b, 'rank'))}%)\n${val(d.b, 'result')} · ${val(d.b, 'when')}`)); c.addEventListener('pointerleave', hide); c.addEventListener('click', () => onPick(d)); }
        const m = median(q.map((d) => d.v)); if (m != null) { svg('line', { x1: x(m), x2: x(m), y1: y0 - 22, y2: y0 + 22, stroke: '#191919', 'stroke-width': 3 }, e); } });
      return e;
    },
    async load(game) {
      D = null; byPoss = new Map();
      const r = await fetch(`${DATA}/${game}/rrv.json`);
      if (!r.ok) return;
      D = await r.json();
      for (const b of D.breakdowns) { if (!byPoss.has(b.poss)) byPoss.set(b.poss, []); byPoss.get(b.poss).push(b); }
    },
    get def() { return D ? D.definition : none; },
    of: (key) => byPoss.get(key) || [],
    at(key, t) { return this.of(key).find((b) => t >= b.start - 0.01 && t <= b.end + 0.01) || null; },
    signal: (key) => (D && D.signal && D.signal[key]) || null,
    recovered(key) { return D ? this.of(key).some((b) => b.values[col('ending')] === 'Recovery') : false; },
    score(key) { const i = D ? col('peak_E') : -1; return i < 0 ? 0 : Math.max(0, ...this.of(key).map((b) => b.values[i])); },

    // rows: [{ b, lead: [text, ...] }]; onPick(row) when a row is clicked
    table(rows, { lead, name, onPick, current }) {
      const t = make('table', undefined, 'rrvT'), h = t.createTHead().insertRow();
      for (const l of lead) h.appendChild(make('th', l));
      for (const c of D.columns) { const th = make('th', c.label, c.type); th.title = c.help; h.appendChild(th); }
      const body = t.createTBody();
      for (const r of rows) {
        const tr = body.insertRow(); tr.tabIndex = 0; if (current && current(r)) tr.className = 'sel';
        for (const l of r.lead) tr.appendChild(make('td', l));
        D.columns.forEach((c, i) => {
          const td = make('td', undefined, c.type), v = fmt(r.b.values[i], c, name);
          if (c.key === 'ending') td.append(make('span', v, `pill ${String(v).toLowerCase()}`)); else td.textContent = v;
          tr.appendChild(td);
        });
        tr.onclick = () => onPick(r); tr.onkeydown = (e) => { if (e.key === 'Enter') onPick(r); };
      }
      return t;
    },
    gameTable(possessions) {
      const t = make('table', undefined, 'rrvT small'), h = t.createTHead().insertRow();
      for (const l of ['Defense', 'RRV, average', 'Possessions', 'Breakdowns', 'Per 100', 'Recovered']) h.appendChild(make('th', l));
      const body = t.createTBody(), v = (b, k) => b.values[col(k)];
      for (const team of [...new Set(possessions.map((p) => p.defense))].sort()) {
        const ps = possessions.filter((p) => p.defense === team), bs = ps.flatMap((p) => this.of(p.key)), rec = bs.filter((b) => v(b, 'ending') === 'Recovery');
        const f = (x, d) => (x == null ? '–' : x.toFixed(d)), tr = body.insertRow();
        for (const c of [team, sgn(bs.length ? bs.reduce((a, b) => a + v(b, 'rrv'), 0) / bs.length : null), ps.length, bs.length, f(100 * bs.length / ps.length, 1), bs.length ? `${Math.round(100 * rec.length / bs.length)}%` : '–']) tr.appendChild(make('td', c));
      }
      return t;
    },
    sgn,
    get ready() { return !!D; },
  };
})();
