// Court heatmaps. Live map: the fitted shot-value model (data/model.json) evaluated at every spot of the half court
// for the defenders of one moment. It is the same formula as shot value V in src/nba_defense/threat.py.
// Game maps: stored sums per 2 ft cell (data/<game>/maps.json).
window.Heat = (function () {
  const HX = 88.75, HY = 25, Q = 2, W = 47 * Q, H = 50 * Q, TEAL = [6, 95, 98], BLUE = [37, 125, 224], RED = [214, 40, 42], clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const canvas = document.createElement('canvas'); canvas.width = W; canvas.height = H; const g = canvas.getContext('2d'), img = g.createImageData(W, H);
  let coef = null; const dist = new Float32Array(W * H), three = new Uint8Array(W * H), base = new Float32Array(W * H);
  const isThree = (x, y, d) => d > 23.75 || ((y < 3 || y > 47) && x > 80);
  function logit(d, open, th) {
    const c = coef, op = Math.log1p(Math.min(open, 10)), n10 = clamp(1 - d / 10, 0, 1), n5 = clamp(1 - d / 5, 0, 1), h = (k) => Math.max(d - k, 0) / 10;
    return c[0] + c[1] * d / 10 + c[2] * h(2) + c[3] * h(4) + c[4] * h(7) + c[5] * h(10) + c[6] * h(22) + c[7] * th + c[8] * op + c[9] * op * n10 + c[10] * op * n5 + c[11] * op * th + c[12] * Math.max(op - Math.log(5), 0) * n10;
  }
  function value(x, y, D) {                                 // points if a shot is taken from (x, y) with these defenders
    const d = Math.hypot(x - HX, y - HY), th = isThree(x, y, d) ? 1 : 0; let o = 99; for (const q of D) o = Math.min(o, Math.hypot(q[0] - x, q[1] - y));
    return (th ? 3 : 2) / (1 + Math.exp(-logit(d, o, th)));
  }
  const LIM = { value: [0.7, 1.5], gap: [-0.4, 0.4] };
  function draw(mode, D, EP) {                              // fills the shared canvas; far shots (over 30 ft) are left out
    for (let j = 0, p = 0; j < H; j++) for (let i = 0; i < W; i++, p += 4) {
      const x = 47 + (i + 0.5) / Q, y = (j + 0.5) / Q, far = Math.hypot(x - HX, y - HY) > 29 || x > 93.5; let c = TEAL, a = 0;
      if (!far) { const v = value(x, y, D); if (mode === 'value') a = 0.86 * clamp((v - LIM.value[0]) / (LIM.value[1] - LIM.value[0]), 0, 1) ** 1.3; else { const u = v - value(x, y, EP); c = u > 0 ? RED : BLUE; a = 0.85 * clamp(Math.abs(u) / LIM.gap[1], 0, 1); } }
      img.data[p] = c[0]; img.data[p + 1] = c[1]; img.data[p + 2] = c[2]; img.data[p + 3] = 255 * a;
    }
    g.putImageData(img, 0, 0); return canvas;
  }
  function legend(mode) { const c = (k, a) => `rgba(${k.join(',')},${a})`; return mode === 'value' ? { lo: `${LIM.value[0]} points`, hi: `${LIM.value[1]}+`, css: `linear-gradient(90deg, ${c(TEAL, 0)}, ${c(TEAL, 0.35)}, ${c(TEAL, 0.86)})` } : { lo: `−${LIM.gap[1]} covered`, hi: `+${LIM.gap[1]} left open`, css: `linear-gradient(90deg, ${c(BLUE, 0.85)}, ${c(BLUE, 0)}, ${c(RED, 0)}, ${c(RED, 0.85)})` }; }
  // one small court for the whole game; grid[row][col] over 2 ft cells
  function map(grid, mode, top) {
    const nx = grid[0].length, ny = grid.length, c = document.createElement('canvas'); c.width = nx; c.height = ny; const q = c.getContext('2d'), im = q.createImageData(nx, ny);
    grid.forEach((r, j) => r.forEach((v, i) => { const p = 4 * (j * nx + i), k = mode === 'value' ? TEAL : v > 0 ? RED : BLUE; im.data.set([...k, 255 * 0.9 * clamp(Math.abs(v) / top, 0, 1) ** 0.8], p); }));
    q.putImageData(im, 0, 0); return c.toDataURL();
  }
  return { async load() { const r = await fetch(`${DATA}/model.json`); if (r.ok) coef = (await r.json()).value_coef; return !!coef; }, get ready() { return !!coef; }, value, draw, legend, map, canvas };
})();
