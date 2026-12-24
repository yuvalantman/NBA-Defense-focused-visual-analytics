// 3D view of a possession, with three.js. Positions, player heights and the ball (including its height) are data.
// Body movements are computed for illustration, the way sports games layer them on a moving player:
//   feet   each foot is planted on the floor and stays there while the body passes over it (no sliding), then swings to the next step
//   body   faces the hoop with the ball, the ball without it, the man and the ball on defense; it turns away only in a sprint
//   hands  always aimed at a point (ball, contest, running swing, defensive stance); poses fade into each other
// Everything is a function of the moment, so scrubbing and playing give the same picture. Units: feet; court (x, y) is (x, z) here.
window.Court3D = (function () {
  const HOOP = [88.75, 25], UP = 10, clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  let T, R, scene, cam, orbit, box, P = null, M = null, team = [], ballM, ballShadow, follow = false, redraw = null, heat = null, beam = null;
  const mat = (c, o = {}) => new T.MeshStandardMaterial({ color: c, roughness: 0.75, ...o });

  // ---------- scene ----------
  function start(el, onChange) {
    if (R) return true;
    if (!window.THREE) return false;
    T = window.THREE; box = el; redraw = onChange;
    try { R = new T.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true }); } catch (e) { R = null; return false; }
    R.setPixelRatio(Math.min(1.5, devicePixelRatio)); R.shadowMap.enabled = true; R.shadowMap.type = T.PCFSoftShadowMap; R.outputEncoding = T.sRGBEncoding; el.appendChild(R.domElement);
    scene = new T.Scene(); scene.background = new T.Color('#16181d'); scene.fog = new T.Fog('#16181d', 90, 190);
    cam = new T.PerspectiveCamera(38, 1, 0.5, 400);
    scene.add(new T.HemisphereLight('#ffffff', '#8a7350', 0.62));
    const sun = new T.DirectionalLight('#fff6e8', 0.85); sun.position.set(58, 60, 5); sun.target.position.set(72, 0, 25); sun.castShadow = true; sun.shadow.mapSize.set(1024, 1024);
    Object.assign(sun.shadow.camera, { left: -36, right: 36, top: 36, bottom: -36, near: 5, far: 130 }); sun.shadow.bias = -0.0006; scene.add(sun, sun.target);
    const rim = new T.DirectionalLight('#9db8ff', 0.25); rim.position.set(110, 30, 60); scene.add(rim);
    floor(); hoop();
    ballM = new T.Mesh(new T.SphereGeometry(0.42, 24, 16), mat('#e8641b', { roughness: 0.6 })); ballM.castShadow = true; scene.add(ballM);
    ballShadow = new T.Mesh(new T.CircleGeometry(0.42, 24), new T.MeshBasicMaterial({ color: '#000', transparent: true, opacity: 0.35, depthWrite: false })); ballShadow.rotation.x = -Math.PI / 2; ballShadow.position.y = 0.04; scene.add(ballShadow);
    heat = new T.Mesh(new T.PlaneGeometry(47, 50), new T.MeshBasicMaterial({ map: new T.CanvasTexture(document.createElement('canvas')), transparent: true, opacity: 0.9, depthWrite: false })); heat.rotation.x = -Math.PI / 2; heat.position.set(70.5, 0.02, 25); heat.visible = false; scene.add(heat);
    beam = new T.Mesh(new T.CylinderGeometry(1.1, 2.1, 18, 32, 1, true), new T.MeshBasicMaterial({ color: '#ffc21a', transparent: true, opacity: 0.2, side: T.DoubleSide, depthWrite: false })); beam.visible = false; scene.add(beam);
    orbit = new T.OrbitControls(cam, R.domElement); orbit.maxPolarAngle = Math.PI / 2 - 0.04; orbit.minDistance = 8; orbit.maxDistance = 120; camera('side'); orbit.addEventListener('change', () => R.render(scene, cam));
    return true;
  }
  function floor() {
    const S = 20, c = document.createElement('canvas'); c.width = 54 * S; c.height = 58 * S; const g = c.getContext('2d');
    g.fillStyle = '#2b3a55'; g.fillRect(0, 0, c.width, c.height); g.translate(-44 * S, 4 * S); g.scale(S, S);
    let r = 7; const rnd = () => (r = (r * 16807) % 2147483647) / 2147483647;
    for (let y = 0; y < 50; y += 0.5) { let x = 44; while (x < 94) { const w = 3 + rnd() * 5, L = 62 + rnd() * 7; g.fillStyle = `hsl(34 48% ${L}%)`; g.fillRect(x, y, Math.min(w, 94 - x), 0.5); x += w; } }
    g.fillStyle = '#2b3a55'; g.globalAlpha = 0.82; g.fillRect(75, 17, 19, 16); g.globalAlpha = 1; g.strokeStyle = '#fff'; g.lineWidth = 0.17;
    const line = (f) => { g.beginPath(); f(); g.stroke(); };
    g.strokeRect(47, 0.08, 46.9, 49.84); g.strokeRect(75, 17, 19, 16); line(() => g.arc(75, 25, 6, 0, 7)); line(() => g.arc(47, 25, 6, -Math.PI / 2, Math.PI / 2));
    line(() => { const a = Math.asin(22 / 23.75); g.moveTo(94, 3); g.lineTo(88.75 - 23.75 * Math.cos(a), 3); g.arc(88.75, 25, 23.75, Math.PI + a, Math.PI - a, true); g.lineTo(94, 47); });
    line(() => { g.moveTo(90, 21); g.lineTo(88.75, 21); g.arc(88.75, 25, 4, -Math.PI / 2, Math.PI / 2, true); g.lineTo(90, 29); });
    const tex = new T.CanvasTexture(c); tex.anisotropy = R.capabilities.getMaxAnisotropy(); tex.encoding = T.sRGBEncoding;
    const f = new T.Mesh(new T.PlaneGeometry(54, 58), new T.MeshStandardMaterial({ map: tex, roughness: 0.42 })); f.rotation.x = -Math.PI / 2; f.position.set(71, 0, 25); f.receiveShadow = true; scene.add(f);
    const around = new T.Mesh(new T.PlaneGeometry(400, 400), new T.MeshBasicMaterial({ color: '#1b1e25' })); around.rotation.x = -Math.PI / 2; around.position.set(71, -0.06, 25); scene.add(around);
  }
  function hoop() {
    const add = (g, m, x, y, z) => { const o = new T.Mesh(g, m); o.position.set(x, y, z); o.castShadow = true; scene.add(o); return o; }, dark = mat('#2a2d33');
    const glass = new T.MeshStandardMaterial({ color: '#dfeaf5', transparent: true, opacity: 0.32, roughness: 0.1, side: T.DoubleSide }), b = add(new T.BoxGeometry(0.12, 3.5, 6), glass, 90.06, 11, 25); b.castShadow = false;
    const e = new T.LineSegments(new T.EdgesGeometry(new T.BoxGeometry(0.14, 3.5, 6)), new T.LineBasicMaterial({ color: '#fff' })); e.position.copy(b.position); scene.add(e);
    const q = new T.LineSegments(new T.EdgesGeometry(new T.PlaneGeometry(2, 1.5)), new T.LineBasicMaterial({ color: '#ff6a2a' })); q.rotation.y = Math.PI / 2; q.position.set(89.96, 10.95, 25); scene.add(q);
    add(new T.TorusGeometry(0.75, 0.06, 10, 36), mat('#ff5a1f', { roughness: 0.4 }), HOOP[0], 10, 25).rotation.x = Math.PI / 2; add(new T.BoxGeometry(0.6, 0.12, 0.4), mat('#ff5a1f'), 89.75, 10, 25);
    const pts = []; for (let i = 0; i < 12; i++) for (const s of [1, -1]) for (let k = 0; k < 4; k++) for (const w of [k, k + 1]) { const a = (i + s * w * 0.5) / 12 * Math.PI * 2, r = 0.74 - 0.09 * w; pts.push(new T.Vector3(HOOP[0] + r * Math.cos(a), 10 - 0.38 * w, 25 + r * Math.sin(a))); }
    scene.add(new T.LineSegments(new T.BufferGeometry().setFromPoints(pts), new T.LineBasicMaterial({ color: '#ffffff', transparent: true, opacity: 0.75 })));
    add(new T.BoxGeometry(0.7, 11, 0.7), dark, 97, 5.5, 25); const arm = add(new T.BoxGeometry(7, 0.45, 0.45), dark, 93.6, 11, 25); arm.rotation.z = 0; add(new T.BoxGeometry(4, 1.4, 3), dark, 98, 0.7, 25);
  }

  // ---------- players: simple figures at their real height ----------
  function numberTex(txt, fg, bg) { const c = document.createElement('canvas'); c.width = c.height = 128; const g = c.getContext('2d'); g.fillStyle = bg; g.fillRect(0, 0, 128, 128); g.fillStyle = fg; g.font = '800 88px system-ui'; g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText(txt, 64, 68); const t = new T.CanvasTexture(c); t.encoding = T.sRGBEncoding; return t; }
  function label(txt) { const c = document.createElement('canvas'); c.width = 512; c.height = 96; const g = c.getContext('2d'); g.font = '600 46px system-ui'; const w = Math.min(500, g.measureText(txt).width + 36); g.fillStyle = 'rgba(16,18,22,.78)'; g.beginPath(); g.roundRect(256 - w / 2, 12, w, 72, 18); g.fill(); g.fillStyle = '#fff'; g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText(txt, 256, 50); const t = new T.CanvasTexture(c); t.encoding = T.sRGBEncoding; const s = new T.Sprite(new T.SpriteMaterial({ map: t, depthTest: false })); s.scale.set(6.4, 1.2, 1); s.renderOrder = 9; return s; }
  function figure(p, side) {
    const H = (p.height_in || 79) / 12, k = H / 6.6, off = side === 'off', body = off ? '#6a4ce2' : '#f4f4f2', trim = off ? '#4a32b0' : '#d2d2cd', ink = off ? '#ffffff' : '#191919';
    const G = new T.Group(), skin = mat('#a9805f', { roughness: 0.6 }), kit = mat(body), low = mat(trim), shoe = mat(off ? '#f2f2f2' : '#22252b'), hair = mat('#1d1815'), mats = [skin, kit, low, shoe, hair];
    const mesh = (g, m, par, x = 0, y = 0, z = 0) => { const o = new T.Mesh(g, m); o.position.set(x, y, z); o.castShadow = true; par.add(o); return o; };
    const L = { thigh: 1.58 * k, shin: 1.6 * k, upper: 1.06 * k, fore: 1.12 * k, torso: 1.72 * k, sh: 0.74 * k, hip: 0.33 * k, ankle: 0.26 * k };
    // a limb part hangs from its own origin along -y and is aimed from joint to joint
    const part = (r0, r1, len, m) => { const g = new T.CylinderGeometry(r0 * k, r1 * k, len, 12); g.translate(0, -len / 2, 0); const o = mesh(g, m, G); const c = mesh(new T.SphereGeometry(r0 * k, 12, 8), m, o); c.castShadow = false; o.userData.len = len; return o; };
    const hips = new T.Group(); G.add(hips); mesh(new T.SphereGeometry(0.52 * k, 16, 12), low, hips, 0, 0.02).scale.set(1.0, 0.72, 0.74);
    const chest = new T.Group(); hips.add(chest);
    const prof = [[0.40, 0], [0.45, 0.25], [0.50, 0.7], [0.60, 1.2], [0.62, 1.45], [0.45, 1.66], [0.17, 1.8]].map(([r, y]) => new T.Vector2(r * k, y * k)); mesh(new T.LatheGeometry(prof, 22), kit, chest).scale.z = 0.62;
    for (const s of [-1, 1]) mesh(new T.SphereGeometry(0.235 * k, 12, 10), kit, chest, s * L.sh * 0.93, 1.47 * k);
    const neck = mesh(new T.CylinderGeometry(0.15 * k, 0.17 * k, 0.32 * k, 10), skin, chest, 0, 1.88 * k); neck.castShadow = false;
    const head = new T.Group(); head.position.y = 2.3 * k; chest.add(head); mesh(new T.SphereGeometry(0.36 * k, 20, 16), skin, head).scale.set(0.86, 1.12, 0.96); mesh(new T.SphereGeometry(0.365 * k, 18, 12, 0, Math.PI * 2, 0, 1.45), hair, head, 0, 0.05 * k, -0.045 * k).scale.set(0.9, 1.08, 0.98); mesh(new T.SphereGeometry(0.06 * k, 8, 6), skin, head, 0, -0.02 * k, 0.35 * k);
    const nt = numberTex(p.num, ink, body); for (const s of [1, -1]) { const m = new T.Mesh(new T.PlaneGeometry(0.7 * k, 0.7 * k), mat('#ffffff', { map: nt })); mats.push(m.material); m.position.set(0, 1.05 * k, s * 0.385 * k); if (s < 0) m.rotation.y = Math.PI; chest.add(m); }
    const legs = [-1, 1].map((s) => { const a = part(0.25, 0.17, L.thigh, skin), b = part(0.165, 0.095, L.shin, skin), sh = mesh(new T.CylinderGeometry(0.30 * k, 0.34 * k, L.thigh * 0.72, 14), low, a, 0, -L.thigh * 0.34); sh.castShadow = false; const f = new T.Group(); G.add(f); mesh(new T.BoxGeometry(0.3 * k, 0.2 * k, 0.62 * k), shoe, f, 0, -0.14 * k, 0.12 * k); const toe = mesh(new T.CylinderGeometry(0.15 * k, 0.15 * k, 0.17 * k, 12), shoe, f, 0, -0.155 * k, 0.43 * k); toe.castShadow = false; return { s, a, b, f }; });
    const arms = [-1, 1].map((s) => { const a = part(0.145, 0.105, L.upper, skin), b = part(0.105, 0.075, L.fore, skin), h = mesh(new T.SphereGeometry(0.15 * k, 10, 8), skin, G); h.scale.set(0.8, 1.1, 0.8); return { s, a, b, h }; });
    const flat = (g, c, o, y) => { const m = new T.Mesh(g, new T.MeshBasicMaterial({ color: c, side: T.DoubleSide, transparent: true, opacity: o, depthWrite: false })); m.rotation.x = -Math.PI / 2; m.position.y = y; return m; };
    const ring = flat(new T.RingGeometry(1.25, 1.75, 40), '#fff', 0.95, 0.05), halo = flat(new T.CircleGeometry(1, 48), '#7d5cff', 0.42, 0.03), open = flat(new T.RingGeometry(0.955, 1, 64), '#6a4ce2', 0.95, 0.035), ghost = flat(new T.RingGeometry(1.0, 1.22, 24, 1), '#10131a', 0.85, 0.06), arrow = flat(new T.PlaneGeometry(1, 0.2), '#10131a', 0.75, 0.055);
    const link = Array.from({ length: off ? 0 : 5 }, () => flat(new T.PlaneGeometry(1, 0.13), '#fff', 1, 0.07));
    const tag = label(`${p.num} ${p.name.replace(/^.\. /, '')}`), all = new T.Group(); all.add(G, ring, halo, open, ghost, arrow, tag, ...link); scene.add(all);
    return { all, G, hips, chest, head, legs, arms, ring, halo, open, ghost, arrow, link, tag, L, H, k, side, mats, faded: false };
  }

  // ---------- joints ----------
  const V3 = (x = 0, y = 0, z = 0) => new T.Vector3(x, y, z), DOWN = [0, -1, 0];
  function aim(o, a, b) { o.position.copy(a); const d = b.clone().sub(a), n = d.length() || 1; o.quaternion.setFromUnitVectors(V3(...DOWN), d.divideScalar(n)); o.scale.set(1, n / o.userData.len, 1); }
  function twoBone(a, target, l1, l2, pole) {           // middle joint and end of a two-part limb, bending towards pole
    const d = target.clone().sub(a), D = clamp(d.length(), Math.abs(l1 - l2) + 0.05, l1 + l2 - 0.01), dir = d.normalize(), A = (l1 * l1 + D * D - l2 * l2) / (2 * D), h = Math.sqrt(Math.max(0, l1 * l1 - A * A));
    const q = pole.clone().addScaledVector(dir, -pole.dot(dir)).normalize(); return [a.clone().addScaledVector(dir, A).addScaledVector(q, h), a.clone().addScaledVector(dir, D)];
  }

  // ---------- one possession: things worked out once, so that scrubbing and playing give the same picture ----------
  const ease = (x) => { x = clamp(x, 0, 1); return x * x * (3 - 2 * x); };
  function blur(a, r, times = 2) { const N = a.length; for (let q = 0; q < times; q++) { const c = new Float64Array(N + 1); for (let i = 0; i < N; i++) c[i + 1] = c[i] + a[i]; for (let i = 0; i < N; i++) { const l = Math.max(0, i - r), h = Math.min(N, i + r + 1); a[i] = (c[h] - c[l]) / (h - l); } } return a; }
  const TAU = Math.PI * 2;
  function show(p) {
    P = p; for (const f of team) scene.remove(f.all); team = [];
    for (const s of ['off', 'def']) P.players[s].forEach((q) => team.push(figure(q, s)));
    const F = P.fine, N = F.ball.length, hz = P.meta.hz * P.meta.fine, arr = () => new Float32Array(N); M = { N, hz, events: P.events || [], q: [] };
    const T0 = P.t, time = arr(); for (let i = 0; i < N; i++) { const c = Math.min(T0.length - 1, Math.floor(i / P.meta.fine)), d = Math.min(T0.length - 1, c + 1); time[i] = T0[c] + (T0[d] - T0[c]) * (i / P.meta.fine - c); }
    const idx = (t) => { let a = 0, b = N - 1; while (a < b) { const m = (a + b) >> 1; if (time[m] < t) a = m + 1; else b = m; } return a; };
    for (let q = 0; q < 10; q++) {
      const raw = (q < 5 ? F.off : F.def).map((r) => r[q % 5]), X = blur(Float32Array.from(raw, (r) => r[0]), 1, 1), Y = blur(Float32Array.from(raw, (r) => r[1]), 1, 1), vx = arr(), vy = arr(), sp = arr(), ph = arr(), fx = arr(), fy = arr(), hold = arr(), guard = arr(), both = arr();
      for (let i = 0; i < N; i++) { const a = Math.max(0, i - 4), b = Math.min(N - 1, i + 4), dt = Math.max(1, b - a) / hz; vx[i] = (X[b] - X[a]) / dt; vy[i] = (Y[b] - Y[a]) / dt; }
      blur(vx, 3); blur(vy, 3);
      for (let i = 0; i < N; i++) { sp[i] = Math.hypot(vx[i], vy[i]); const slow = ease(sp[i] / 2.2); ph[i] = i ? ph[i - 1] + TAU * sp[i] * slow / hz / (2 * (1.5 + 0.21 * sp[i])) : q * 1.7; }
      for (let i = 0; i < N; i++) {
        const c = Math.min(T0.length - 1, Math.round(i / P.meta.fine)), B = F.ball[i], db = Math.hypot(B[0] - X[i], B[1] - Y[i]); let tx = 0, ty = 0; const add = (x, y, w, soft = 3) => { const dx = x - X[i], dy = y - Y[i], m = Math.hypot(dx, dy) || 1; w *= Math.min(1, m / soft); tx += w * dx / m; ty += w * dy / m; };
        if (q < 5) { const mine = P.handler[c] === q; hold[i] = mine && db < 4.5 ? 1 : 0; both[i] = B[2] > 3.4 ? 1 : 0; if (mine) add(HOOP[0], HOOP[1], 1); else { add(B[0], B[1], 0.7); add(HOOP[0], HOOP[1], 0.35); } }
        else { const w = P.p[c][q - 5]; let k = 0; w.forEach((v, z) => { if (v > w[k]) k = z; }); add(F.off[i][k][0], F.off[i][k][1], 0.7); add(B[0], B[1], 0.5); guard[i] = db < 18 ? 1 : 0.35; }
        const r = 0.75 * ease((sp[i] - (q < 5 ? 8 : 12)) / 9), m = Math.hypot(tx, ty) || 1, s = sp[i] || 1; fx[i] = tx / m * (1 - r) + vx[i] / s * r; fy[i] = ty / m * (1 - r) + vy[i] / s * r;
      }
      blur(fx, 5); blur(fy, 5); blur(hold, 3); blur(guard, 6); blur(both, 4);
      // the ball is never behind the player who holds it: turn the body until it is within 65 degrees of the front
      if (q < 5) { const turn = arr(); for (let i = 0; i < N; i++) { const B = F.ball[i], a = Math.atan2(fx[i], fy[i]), b = Math.atan2(B[0] - X[i], B[1] - Y[i]); let d = b - a; d = Math.atan2(Math.sin(d), Math.cos(d)); const lim = 65 * Math.PI / 180, far = ease((Math.hypot(B[0] - X[i], B[1] - Y[i]) - 0.6) / 1.2); turn[i] = Math.sign(d) * Math.max(0, Math.abs(d) - lim) * far * hold[i]; } blur(turn, 4); for (let i = 0; i < N; i++) { const a = Math.atan2(fx[i], fy[i]) + turn[i]; fx[i] = Math.sin(a); fy[i] = Math.cos(a); } }
      const yaw = arr(); for (let i = 0; i < N; i++) { const a = Math.atan2(fx[i], fy[i]); yaw[i] = i ? yaw[i - 1] + Math.atan2(Math.sin(a - yaw[i - 1]), Math.cos(a - yaw[i - 1])) : a; } blur(yaw, 5, 3);
      const side = arr(); if (q < 5) { for (let i = 0; i < N; i++) { const dx = F.ball[i][0] - X[i], dy = F.ball[i][1] - Y[i]; side[i] = clamp((dx * Math.cos(yaw[i]) - dy * Math.sin(yaw[i])) * 1.6, -1, 1); } blur(side, 6); }
      M.q.push({ X, Y, vx, vy, sp, ph, yaw, hold, guard, both, side });
    }
    M.soft = [0, 1, 2].map((c) => blur(Float32Array.from(F.ball, (r) => r[c]), c === 2 ? 1 : 3));                       // steadier ball while it is in somebody's hands
    for (const e of M.events) if (e.kind === 'shot' && e.off >= 0) { const i = idx(e.t), s = M.q[e.off]; e.contest = [5, 6, 7, 8, 9].map((q) => [q, Math.hypot(M.q[q].X[i] - s.X[i], M.q[q].Y[i] - s.Y[i])]).filter((c) => c[1] < 6.5).sort((a, b) => a[1] - b[1]).slice(0, 2).map((c) => c[0]); }
  }
  // where a foot is: planted while its half of the cycle lasts, then swinging to the next step. Returns world x, z, height, and swing part
  function foot(m, u, s, speed, stance) {
    const N = M.N, a = Math.floor(u), b = Math.min(a + 1, N - 1), ph = m.ph[a] + (m.ph[b] - m.ph[a]) * (u - a), duty = clamp(0.64 - 0.016 * speed, 0.36, 0.64), c = (ph + (s > 0 ? Math.PI : 0)) / TAU, n = Math.floor(c), w = c - n;
    const when = (cyc) => { const want = (cyc + duty / 2) * TAU - (s > 0 ? Math.PI : 0); let l = 0, h = N - 1; if (want <= m.ph[0]) return 0; if (want >= m.ph[N - 1]) return N - 1; while (h - l > 1) { const q = (l + h) >> 1; if (m.ph[q] < want) l = q; else h = q; } const d = m.ph[h] - m.ph[l]; return l + (d > 1e-6 ? (want - m.ph[l]) / d : 0); };
    const plant = (cyc) => { const v = when(cyc), i = Math.floor(v), j = Math.min(i + 1, N - 1), r = v - i, y = m.yaw[i] + (m.yaw[j] - m.yaw[i]) * r; return [m.X[i] + (m.X[j] - m.X[i]) * r + s * stance * Math.cos(y), m.Y[i] + (m.Y[j] - m.Y[i]) * r - s * stance * Math.sin(y)]; };
    const p0 = plant(n); if (w <= duty) return [p0[0], p0[1], 0, 0];
    const p1 = plant(n + 1), r = (w - duty) / (1 - duty), e = ease(r); return [p0[0] + (p1[0] - p0[0]) * e, p0[1] + (p1[1] - p0[1]) * e, Math.sin(Math.PI * r) * clamp(speed / 14, 0, 1), r];
  }

  // ---------- one moment ----------
  const bump = (t, a, b, c, d) => ease((t - a) / (b - a)) * (1 - ease((t - c) / (d - c)));          // fades in from a to b, out from c to d
  function draw({ pos, f, t, ep, show: S, selected, colours, heatmap, opens }) {
    if (!P || !R) return;
    const F = P.fine, u = clamp(pos * P.meta.fine, 0, M.N - 1), a = Math.floor(u), b = Math.min(a + 1, M.N - 1), w = u - a, mix = (x, y) => x + (y - x) * w, B = [0, 1, 2].map((i) => mix(F.ball[a][i], F.ball[b][i])), ball = V3(B[0], Math.max(0.42, B[2]), B[1]);
    const shot = M.events.find((e) => e.kind === 'shot' && t > e.t - 0.8 && t < e.t + 0.9), at = (m, k) => mix(m[k][a], m[k][b]);
    // while a player holds the ball it is drawn in front of his chest line, never inside or behind him
    const held = Math.min(1, [0, 1, 2, 3, 4].reduce((z, q) => z + at(M.q[q], 'hold'), 0)); ['x', 'z', 'y'].forEach((c, i) => { ball[c] = Math.max(i === 2 ? 0.42 : -99, ball[c] + (mix(M.soft[i][a], M.soft[i][b]) - ball[c]) * held); });
    for (let q = 0; q < 5; q++) { const m = M.q[q], h = at(m, 'hold'); if (h < 0.02) continue; const y = at(m, 'yaw'), dx = ball.x - at(m, 'X'), dz = ball.z - at(m, 'Y'); let lx = dx * Math.cos(y) - dz * Math.sin(y), lz = dx * Math.sin(y) + dz * Math.cos(y); const nz = Math.max(lz, 0.95 - 0.35 * Math.min(1, Math.abs(lx) / 1.6)), nx = clamp(lx, -2.1, 2.1); lz += (nz - lz) * h; lx += (nx - lx) * h; ball.x = at(m, 'X') + lx * Math.cos(y) + lz * Math.sin(y); ball.z = at(m, 'Y') - lx * Math.sin(y) + lz * Math.cos(y); }
    ballM.position.copy(ball); ballM.rotation.set(t * 6, t * 3, 0); ballShadow.position.x = ball.x; ballShadow.position.z = ball.z;
    team.forEach((o, q) => {
      const off = q < 5, i = q % 5, m = M.q[q], L = o.L, k = o.k, x = at(m, 'X'), z = at(m, 'Y'), yaw = at(m, 'yaw'), sp = at(m, 'sp'), hold = at(m, 'hold'), run = ease((sp - 3) / 13), cy = Math.cos(yaw), sy = Math.sin(yaw), ph = at(m, 'ph');
      const loc = (wx, wy, wz) => V3((wx - x) * cy - (wz - z) * sy, wy - o.G.position.y, (wx - x) * sy + (wz - z) * cy), vf = at(m, 'vx') * sy + at(m, 'vy') * cy, vs = at(m, 'vx') * cy - at(m, 'vy') * sy;
      const shooter = shot && shot.off === q, contest = shot && !off && shot.contest && shot.contest.includes(q), air = (e, h) => { const s = (t - e.t + 0.34) / 0.68; return s > 0 && s < 1 ? 4 * h * s * (1 - s) : 0; }, jump = shooter ? air(shot, 1.4) : contest ? air(shot, 1.1) : 0, g = at(m, 'guard') * (1 - run);
      const crouch = (off ? 0.16 + 0.22 * hold * (1 - at(m, 'both')) : 0.2 + 0.38 * g) * (1 - 0.55 * run) + (shooter ? 0.35 * bump(t, shot.t - 0.8, shot.t - 0.45, shot.t - 0.42, shot.t - 0.2) : 0);
      o.G.position.set(x, jump, z); o.G.rotation.y = yaw;
      // feet first, then the hips are placed so that both legs can reach
      const stance = (off ? 0.42 : 0.42 + 0.55 * g) * k, leg = L.thigh + L.shin, feet = o.legs.map((l) => { const p = foot(m, u, l.s, sp, stance), v = loc(p[0], 0, p[1]); v.y = L.ankle + p[2] * (0.35 + 0.95 * run) * k; if (jump > 0) v.y = Math.max(v.y - jump, L.ankle - 0.35 * jump); v.x = clamp(v.x, -1.9 * k, 1.9 * k); v.z = clamp(v.z, -2.3 * k, 2.3 * k); return [v, p[3]]; });
      let hy = L.ankle + leg * (1 - 0.30 * crouch) * 0.985 - 0.06 * run; feet.forEach(([v, r]) => { if (!r && !jump) hy = Math.min(hy, v.y + Math.sqrt(Math.max(1, (leg * 0.99) ** 2 - v.z * v.z - (Math.abs(v.x) - L.hip) ** 2))); }); hy = Math.max(hy, leg * 0.62); hy += 0.06 * k * run * Math.cos(2 * ph);
      o.hips.position.set(0, hy, 0); o.hips.rotation.set(0, 0.16 * run * Math.sin(ph), 0); o.chest.rotation.set(0.12 + 0.42 * crouch + clamp(vf / 60, -0.12, 0.28), -0.34 * run * Math.sin(ph), clamp(-vs / 90, -0.14, 0.14));
      o.legs.forEach((l, s) => { const [v, r] = feet[s], h = V3(l.s * L.hip, hy, 0), [kn, an] = twoBone(h, v, L.thigh, L.shin, V3(l.s * (off ? 0.12 : 0.3), 0.15, 1)); aim(l.a, h, kn); aim(l.b, kn, an); l.f.position.copy(an); l.f.rotation.set(r ? 0.75 * run * Math.cos(Math.PI * r) * (r < 0.5 ? 1 : 0.5) : 0, l.s * 0.12, 0); });
      // hands: a base pose, then faded towards the ball, a pass, a shot or a contest
      o.hips.updateMatrix(); o.chest.updateMatrix(); const mx = o.hips.matrix.clone().multiply(o.chest.matrix), sho = o.arms.map((r) => V3(r.s * L.sh, 1.47 * k, 0).applyMatrix4(mx)), bl = loc(ball.x, ball.y, ball.z), both = at(m, 'both'), lead = at(m, 'side');
      const pass = off && M.events.find((e) => e.kind === 'pass' && ((e.off === q && t > e.t - 0.2 && t < e.t + 0.45) || (e.to === q && t > e.t1 - 0.45 && t < e.t1 + 0.3)));
      o.arms.forEach((r, s) => {
        const sw = Math.sin(ph + (s ? 0 : Math.PI)), S0 = sho[s], hand = V3(r.s * (0.98 - 0.25 * run) * k, hy + (0.05 + 0.55 * run) * k + (off ? 0.35 * (1 - run) * k : 0), (0.42 + 0.95 * run * sw) * k);        // relaxed or running
        if (!off) hand.lerp(V3(r.s * 1.75 * k, S0.y - (s === (lead > 0 ? 1 : 0) ? 0.15 : 0.45) * k, 1.0 * k), g);                                        // defensive stance
        let pole = V3(r.s * 0.7, -0.6, -0.8); const mine = r.s < 0 ? clamp(0.5 - lead * 1.4, 0, 1) : clamp(0.5 + lead * 1.4, 0, 1), near = 1 - ease((bl.length() - 5.5) / 2);
        if (hold > 0.01) { const drib = V3(bl.x + r.s * 0.1, Math.max(bl.y + 0.45, hy - 0.35 * k), bl.z), grip = V3(bl.x + r.s * 0.42, bl.y, bl.z - 0.12); hand.lerp(drib, hold * (1 - both) * ease(mine) * near); hand.lerp(grip, hold * both * near); }
        if (pass) { const giving = pass.off === q, W = giving ? bump(t, pass.t - 0.2, pass.t, pass.t + 0.15, pass.t + 0.45) : bump(t, pass.t1 - 0.45, pass.t1 - 0.1, pass.t1 + 0.1, pass.t1 + 0.3), d = V3(bl.x, 0, bl.z).normalize(); if (d.z < 0.1) { d.z = 0.1; d.normalize(); } hand.lerp(V3(d.x * 1.9 * k + r.s * 0.3, S0.y - 0.2, d.z * 1.9 * k), W * 0.9); }
        if (shooter) { const h = loc(HOOP[0], 0, HOOP[1]), n = Math.hypot(h.x, h.z) || 1, up = V3(h.x / n * 0.9 + r.s * (s ? 0.35 : 0.1), S0.y + (s ? 1.35 : 1.95) * k, h.z / n * 0.9); hand.lerp(V3(bl.x + r.s * 0.4, bl.y - 0.1, bl.z), bump(t, shot.t - 0.7, shot.t - 0.45, shot.t, shot.t + 0.08) * near); hand.lerp(up, bump(t, shot.t - 0.06, shot.t + 0.08, shot.t + 0.4, shot.t + 0.9)); pole = V3(r.s * 0.5, -0.5, 0.6); }
        if (contest && s === (q % 2)) { const c = M.q[shot.off], h = loc(at(c, 'X'), 0, at(c, 'Y')), n = Math.hypot(h.x, h.z) || 1; hand.lerp(V3(h.x / n * 0.8, S0.y + 1.95 * k, h.z / n * 0.8), bump(t, shot.t - 0.45, shot.t - 0.1, shot.t + 0.15, shot.t + 0.6)); }
        const rad = Math.hypot(hand.x, hand.z / 0.75); if (rad < 0.62 * k) { const e = 0.62 * k / Math.max(rad, 0.08), c = 1 - ease((hand.y - S0.y) / 0.6); hand.x *= 1 + (e - 1) * c; hand.z *= 1 + (e - 1) * c; }                       // hands stay outside the body
        const [el, en] = twoBone(S0, hand, L.upper, L.fore, pole); aim(r.a, S0, el); aim(r.b, el, en); r.h.position.copy(en);
      });
      const look = Math.atan2(bl.x, bl.z); o.head.rotation.set(-0.1 - 0.3 * crouch, Math.abs(look) < 2.4 ? clamp(look, -1.15, 1.15) : 0, 0);
      // floor marks and focus
      const focus = selected === q, faded = selected >= 0 && !focus && P.handler[f] !== q && !(S.partner === q); if (faded !== o.faded) { o.faded = faded; o.mats.forEach((c) => { c.transparent = faded; c.opacity = faded ? 0.28 : 1; c.depthWrite = !faded; c.needsUpdate = true; }); }
      o.ring.material.color.set(focus ? '#ffc21a' : off ? '#8f75ff' : colours[i]); o.ring.position.set(x, 0.05, z); o.ring.visible = !off || hold > 0.5 || focus; o.ring.scale.setScalar(focus ? 1.7 : 1); o.ring.material.opacity = faded ? 0.35 : 0.95;
      const th = off ? P.T[f][i] || 0 : 0; o.halo.visible = off && S.threat && th > 0; if (o.halo.visible) { o.halo.position.x = x; o.halo.position.z = z; o.halo.scale.setScalar(4.4 * Math.sqrt(th)); }
      o.open.visible = off && S.threat && !!opens[i]; if (o.open.visible) { o.open.position.x = x; o.open.position.z = z; o.open.scale.setScalar(4.4 * Math.sqrt(P.V[f][i])); }
      o.tag.visible = S.names || focus || S.partner === q; o.tag.position.set(x, o.H + jump + 1.3, z); const e = off ? null : ep[i], d = e ? Math.hypot(e[0] - x, e[1] - z) : 0;
      o.ghost.visible = !off && S.ep; o.arrow.visible = !off && S.ep && d > 2.6; if (e) { o.ghost.position.x = e[0]; o.ghost.position.z = e[1]; o.ghost.material.opacity = o.arrow.material.opacity = faded ? 0.2 : 0.8; bar(o.arrow, x, z, e[0], e[1], 1.7, 1.2); }
      o.link.forEach((l, g) => { const p = P.p[f][i][g]; l.visible = (S.match && p > 0.05) || (focus && p > 0.3); if (l.visible) { l.material.opacity = p * 0.85; bar(l, x, z, at(M.q[g], 'X'), at(M.q[g], 'Y'), 1.7, 0.4); } });
      if (focus) beam.position.set(x, 9, z);
    });
    beam.visible = selected >= 0; heat.visible = !!heatmap; if (heatmap) { if (heat.material.map.image !== heatmap) heat.material.map = new T.CanvasTexture(heatmap); heat.material.map.needsUpdate = true; heat.material.needsUpdate = true; }
    if (follow) { orbit.target.lerp(V3(B[0], 4, B[1]), 0.12); orbit.update(); }
    R.render(scene, cam);
  }
  function bar(m, x0, z0, x1, z1, c0, c1) { const d = Math.hypot(x1 - x0, z1 - z0) || 1, L = Math.max(0.01, d - c0 - c1), q = (c0 + L / 2) / d; m.position.x = x0 + (x1 - x0) * q; m.position.z = z0 + (z1 - z0) * q; m.scale.x = L; m.rotation.z = -Math.atan2(z1 - z0, x1 - x0); }
  function camera(name) {
    follow = name === 'ball'; const C = { side: [[64, 22, 71], [73, 2.5, 25]], hoop: [[100, 35, 25], [77, 0, 25]], top: [[71, 74, 25.5], [71, 0, 25]], ball: [[52, 17, 62], [75, 4, 25]] }[name];
    cam.position.set(...C[0]); orbit.target.set(...C[1]); orbit.update();
  }
  function resize() { if (!R) return; const w = box.clientWidth, h = box.clientHeight; if (!w) return; R.setSize(w, h); cam.aspect = w / h; cam.updateProjectionMatrix(); }
  return { start, show, draw, camera, resize, get parts() { return { team, M, ball: ballM, cam, orbit }; } };
})();
