/* Exact ray trace of the C++ binocular models, 555 nm. Lengths in mm, light travels along -z.
   A barrel is described in the neutral hinge frame: pupil at (+-R, 0), R being the hinge arm. The viewer looks along +z,
   so the +x barrel serves the viewer's LEFT eye. */
const Optics = (() => {
  const AM = Math.PI / 10800, DEG = Math.PI / 180;
  const FIELD = 0.4195;                      // tangent of the half angle at which the field stop cuts the view
  const MODEL = Object.fromEntries(Object.entries(GEOMETRY).map(([k, g]) => [k, g.model]));  // scale, R, clock, eyeZ
  // Objective centre of the +x barrel, before the hinge turns it.
  const objOf = {};
  const Rz = a => [Math.cos(a), -Math.sin(a), 0, Math.sin(a), Math.cos(a), 0, 0, 0, 1];
  const Ry = a => [Math.cos(a), 0, Math.sin(a), 0, 1, 0, -Math.sin(a), 0, Math.cos(a)];
  const Rx = a => [1, 0, 0, 0, Math.cos(a), -Math.sin(a), 0, Math.sin(a), Math.cos(a)];
  const mul = (a, b) => { const o = []; for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) o.push(a[3*i]*b[j] + a[3*i+1]*b[3+j] + a[3*i+2]*b[6+j]); return o; };
  const app = (m, x, y, z) => [m[0]*x + m[1]*y + m[2]*z, m[3]*x + m[4]*y + m[5]*z, m[6]*x + m[7]*y + m[8]*z];
  const about = (m, p, c) => { const q = app(m, p[0]-c[0], p[1]-c[1], p[2]-c[2]); return [q[0]+c[0], q[1]+c[1], q[2]+c[2]]; };
  const tilt = (yaw, pitch) => mul(Rx(pitch*AM), Ry(yaw*AM));

  for (const k in GEOMETRY) {
    const c = GEOMETRY[k].caps.find(c => c[0] === 'objective0');
    objOf[k] = [c[1], c[2], 0]; 
  }
  const pivotCache = {};
  function prismPivot(design) {
    if (pivotCache[design]) return pivotCache[design];
    const lo = [1e9,1e9,1e9], hi = [-1e9,-1e9,-1e9];
    for (const g of GEOMETRY[design].glass) if (g[1]) for (let v = 0; v < 9; v++) { lo[v%3] = Math.min(lo[v%3], g[2+v]); hi[v%3] = Math.max(hi[v%3], g[2+v]); }
    return pivotCache[design] = lo.map((x, i) => (x + hi[i]) / 2);
  }

  /* err: {yaw,pitch, clock,pyaw,ppitch, ox,oy}; trim: {yaw,pitch}. side +1 is the +x barrel. */
  function barrel(design, side, err, trim) {
    const G = GEOMETRY[design], M = tilt(err.yaw + trim.yaw, err.pitch + trim.pitch);
    const eye = [side*MODEL[design].R, 0, MODEL[design].eyeZ], pm = mul(tilt(err.pyaw, err.ppitch), Rz(err.clock*AM));
    const pc = prismPivot(design).slice(); pc[0] *= side;
    const matN = m => G.metal.includes(m) ? -1 : G.n[m];
    const caps = G.caps.map(c => {
      let p = [side*c[1], c[2], c[3]]; const a = [side*c[5], c[6], c[7]];
      if (c[0].startsWith('objective')) p = [p[0]+err.ox, p[1]+err.oy, p[2]];
      const s = G.surf[c[0]], q = about(M, p, eye), n = app(M, a[0], a[1], a[2]);
      return { name: c[0], c: q, r: c[4], a: n, h2: c[8]*c[8], f: matN(s[0]), b: matN(s[1]) };
    });
    const tris = G.glass.map(g => {
      const v = [0,1,2].map(i => { let p = [side*g[2+3*i], g[3+3*i], g[4+3*i]]; if (g[1]) p = about(pm, p, pc); return about(M, p, eye); });
      if (side < 0) [v[1], v[2]] = [v[2], v[1]];
      const e1 = v[1].map((x, i) => x - v[0][i]), e2 = v[2].map((x, i) => x - v[0][i]);
      const n = [e1[1]*e2[2]-e1[2]*e2[1], e1[2]*e2[0]-e1[0]*e2[2], e1[0]*e2[1]-e1[1]*e2[0]], l = Math.hypot(...n);
      const black = G.black.includes(g[0]), s = G.surf[g[0]];
      return { v: v[0], e1, e2, n: n.map(x => x/l), black, window: g[0] === 'window', second: g[1], pts: v, f: black ? 0 : matN(s[0]), b: black ? 0 : matN(s[1]) };
    });
    return { design, side, caps, tris, eye, obj: [side*objOf[design][0], objOf[design][1], 0], scale: MODEL[design].scale, clock: MODEL[design].clock*DEG, M };
  }

  /* Follow one ray. Returns {ok, d, path, hits}. */
  function trace(B, o, d, keep) {
    let [x,y,z] = o, [a,b,c] = d; const path = keep ? [[x,y,z]] : null; let hits = 0;
    for (let ev = 0; ev < 40; ev++) {
      let t = Infinity, S = null, nx = 0, ny = 0, nz = 0;
      for (const s of B.caps) {
        const X = x-s.c[0], Y = y-s.c[1], Z = z-s.c[2], q = X*a+Y*b+Z*c, D = q*q - (X*X+Y*Y+Z*Z - s.r*s.r);
        if (D < 0) continue;
        const w = Math.sqrt(D);
        for (const u of [-q-w, -q+w]) if (u > 1e-6 && u < t) {
          const px = X+a*u, py = Y+b*u, pz = Z+c*u, k = px*s.a[0]+py*s.a[1]+pz*s.a[2];
          if (k <= 0 || px*px+py*py+pz*pz - k*k > s.h2) continue;
          t = u; S = s; nx = px/s.r; ny = py/s.r; nz = pz/s.r; break;
        }
      }
      for (const s of B.tris) {
        const [e,f,g] = s.e1, [h,i,j] = s.e2, px = b*j-c*i, py = c*h-a*j, pz = a*i-b*h, det = e*px+f*py+g*pz;
        if (Math.abs(det) < 1e-13) continue;
        const X = x-s.v[0], Y = y-s.v[1], Z = z-s.v[2], u = (X*px+Y*py+Z*pz)/det;
        if (u < -1e-12 || u > 1+1e-12) continue;
        const qx = Y*g-Z*f, qy = Z*e-X*g, qz = X*f-Y*e, v = (a*qx+b*qy+c*qz)/det;
        if (v < -1e-12 || u+v > 1+1e-12) continue;
        const w = (h*qx+i*qy+j*qz)/det;
        if (w > 1e-6 && w < t) { t = w; S = s; nx = s.n[0]; ny = s.n[1]; nz = s.n[2]; }
      }
      if (!S) { if (keep) path.push([x+a*keep, y+b*keep, z+c*keep]); return { ok: c < -.8, d: [a,b,c], o: [x,y,z], path, hits }; }
      x += a*t; y += b*t; z += c*t; hits++;
      if (keep) path.push([x,y,z]);
      if (S.black) return { ok: false, path, hits };
      let k = a*nx+b*ny+c*nz, n1 = S.f, n2 = S.b;
      if (k > 0) { nx = -nx; ny = -ny; nz = -nz; k = -k; n1 = S.b; n2 = S.f; }
      const e = n1/n2, q = 1 - e*e*(1-k*k);
      if (n1 < 0 || n2 < 0 || q <= 0) { a -= 2*k*nx; b -= 2*k*ny; c -= 2*k*nz; }
      else { const m = -e*k - Math.sqrt(q); a = e*a+m*nx; b = e*b+m*ny; c = e*c+m*nz; }
      const l = Math.hypot(a,b,c); a /= l; b /= l; c /= l;
    }
    return { ok: false, path, hits };
  }

  const XS = [-7,-3,3,7];
  const launches = B => XS.map(x => [x*B.scale*Math.cos(B.clock), B.side*x*B.scale*Math.sin(B.clock)]);
  /* Mean outgoing slope (tan) for a distant point whose light travels along (ux, uy, -1). */
  function exit(B, ux = 0, uy = 0) {
    const l = Math.hypot(ux, uy, 1), m = [0,0,0], z0 = 25*B.scale;
    for (const [px,py] of launches(B)) {
      const r = trace(B, [B.obj[0]+px-ux*z0, B.obj[1]+py-uy*z0, z0], [ux/l, uy/l, -1/l]);
      if (!r.ok) return null;
      for (let i = 0; i < 3; i++) m[i] += r.d[i];
    }
    return [m[0]/-m[2], m[1]/-m[2]];
  }
  const axis = B => { const e = exit(B); return e && e.map(v => Math.atan(v)/AM); };      // arcmin
  function lean(B) {                                                                      // arcmin, + is clockwise for the viewer
    const h = Math.tan(.25*DEG), a = exit(B,h,0), b = exit(B,-h,0), c = exit(B,0,h), d = exit(B,0,-h);
    return a && b && c && d && Math.atan2((a[1]-b[1]) - (c[0]-d[0]), (a[0]-b[0]) + (c[1]-d[1]))/AM;
  }
  /* The whole-barrel trim that makes a ray parallel to the hinge leave parallel to the hinge. */
  function collimate(design, side, err) {
    const t = { yaw: 0, pitch: 0 }, at = (y, p) => axis(barrel(design, side, err, { yaw: y, pitch: p }));
    for (let n = 0; n < 12; n++) {
      const e = at(t.yaw, t.pitch); if (!e) return null;
      if (Math.hypot(...e) < .0025) return t;
      const h = .05, a = at(t.yaw+h, t.pitch), b = at(t.yaw-h, t.pitch), c = at(t.yaw, t.pitch+h), d = at(t.yaw, t.pitch-h);
      if (!(a && b && c && d)) return null;
      const A = (a[0]-b[0])/(2*h), C = (a[1]-b[1])/(2*h), Bb = (c[0]-d[0])/(2*h), D = (c[1]-d[1])/(2*h), det = A*D-Bb*C;
      t.yaw += (-D*e[0]+Bb*e[1])/det; t.pitch += (C*e[0]-A*e[1])/det;
    }
    return null;
  }
  /* Map from slope in the scene to slope in the eyepiece, fitted to traced chief rays inside 2.9 degrees.
     Returns a function (ux,uy) -> [x,y] in the unrolled barrel frame. */
  function fieldMap(B) {
    const N = 10, AtA = Array.from({ length: N }, () => new Float64Array(N)), Aty = [new Float64Array(N), new Float64Array(N)];
    const K = 1/Math.tan(3*DEG), basis = (u, v) => { u *= K; v *= K; const r = u*u+v*v; return [1,u,v,u*u,u*v,v*v,u*r,v*r,u*r*r,v*r*r]; };
    let used = 0, expect = trace(B, [B.obj[0]+.4, B.obj[1]+.3, 25*B.scale], [0,0,-1]).hits;
    for (let ring = 0; ring <= 8; ring++) for (let k = 0, m = ring ? 6+2*ring : 1; k < m; k++) {
      const r = Math.tan(2.9*DEG)*ring/8, u = r*Math.cos(2*Math.PI*k/m), v = r*Math.sin(2*Math.PI*k/m), l = Math.hypot(u,v,1), z0 = 25*B.scale;
      const q = trace(B, [B.obj[0]+.4-u*z0, B.obj[1]+.3-v*z0, z0], [u/l, v/l, -1/l]);
      if (!q.ok || q.hits !== expect) continue; used++;
      const f = basis(u,v), y = [q.d[0]/-q.d[2], q.d[1]/-q.d[2]];
      for (let i = 0; i < N; i++) { for (let j = 0; j < N; j++) AtA[i][j] += f[i]*f[j]; Aty[0][i] += f[i]*y[0]; Aty[1][i] += f[i]*y[1]; }
    }
    if (used < 40) return null;
    const M = AtA.map((r, i) => [...r, Aty[0][i], Aty[1][i]]);
    for (let i = 0; i < N; i++) {
      let p = i; for (let j = i+1; j < N; j++) if (Math.abs(M[j][i]) > Math.abs(M[p][i])) p = j;
      [M[i], M[p]] = [M[p], M[i]];
      for (let j = 0; j < N; j++) if (j !== i) { const f = M[j][i]/M[i][i]; for (let k = i; k < N+2; k++) M[j][k] -= f*M[i][k]; }
    }
    const cx = M.map((r, i) => r[N]/r[i]), cy = M.map((r, i) => r[N+1]/r[i]);
    return (u, v) => { const f = basis(u,v); let x = 0, y = 0; for (let i = 0; i < N; i++) { x += cx[i]*f[i]; y += cy[i]*f[i]; } return [x,y]; };
  }
  /* Smallest gap (mm) between the two roof prisms. */
  function roofGap(design, err) {
    if (!design.startsWith('roof')) return 1;
    const B = barrel(design, 1, { yaw:0, pitch:0, clock:0, pyaw:0, ppitch:0, ox:0, oy:0 }, { yaw:0, pitch:0 });
    const E = barrel(design, 1, { ...err, yaw:0, pitch:0, ox:0, oy:0 }, { yaw:0, pitch:0 });
    const win = (A, sec) => A.tris.filter(t => t.window && t.second === sec), dist = (t, p) => (p[0]-t.v[0])*t.n[0]+(p[1]-t.v[1])*t.n[1]+(p[2]-t.v[2])*t.n[2];
    let face = null, best = 1e9;          // the facing pair: parallel windows with the smallest gap that is not the straight-through entrance
    for (const t of win(B, 0)) for (const u of win(B, 1)) {
      if (Math.abs(t.n[0]*u.n[0]+t.n[1]*u.n[1]+t.n[2]*u.n[2]) < .999 || Math.abs(t.n[2]) > .99) continue;
      const g = Math.abs(dist(t, u.v)); if (g < best) { best = g; face = [t, Math.sign(dist(t, u.v))]; }
    }
    return Math.min(...E.tris.filter(t => t.second).flatMap(t => t.pts).map(p => face[1]*dist(face[0], p)));
  }
  const NONE = () => ({ yaw:0, pitch:0, clock:0, pyaw:0, ppitch:0, ox:0, oy:0 });
  return { AM, DEG, FIELD, MODEL, barrel, trace, launches, exit, axis, lean, collimate, fieldMap, roofGap, prismPivot, tilt, Rz, NONE };
})();
if (typeof module !== 'undefined') module.exports = Optics;
