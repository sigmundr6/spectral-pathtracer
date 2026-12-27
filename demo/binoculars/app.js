{
const O = Optics, $ = id => document.getElementById(id), T = THREE;
// Everything on screen is from the viewer's side: right and up are positive. The viewer's left eye uses the +x barrel.
const SIDE = { left: 1, right: -1 }, zero = () => ({ side:0, up:0, turn:0, pside:0, pup:0, ox:0, oy:0 });
const MODELS = { porro: ['Porro','8×25'], p40: ['Porro','8×40'], rev: ['Reverse Porro','8×25'], rev40: ['Reverse Porro','8×40'], roof: ['Schmidt-Pechan','8×25'], roof40: ['Schmidt-Pechan','8×40'], ak: ['Abbe-Koenig','8×25'], ak40: ['Abbe-Koenig','8×40'] };
const pick = (type, size) => Object.keys(MODELS).find(k => MODELS[k][0] === type && MODELS[k][1] === size);
const roof = s => s.design.startsWith('roof'), block = () => S.design.startsWith('ak'), angle = () => Math.acos(S.ipd/(2*O.MODEL[S.design].R));
const PRESETS = {
  'Knocked barrel': s => { Object.assign(s.err.left, { side:3, up:2 }); Object.assign(s.err.right, { side:-2, up:-1 }); },
  'Turned prism': s => { s.err.right.turn = roof(s) ? 4 : 10; },
  'Shifted objective': s => { Object.assign(s.err.left, { ox:.09, oy:-.06 }); },
  'Dropped': s => { Object.assign(s.err.left, { side:-4, up:3, turn: roof(s) ? 3 : 7, pside:2, oy:.05 }); Object.assign(s.err.right, { side:2, up:-3, ox:-.04 }); },
};
const fresh = () => ({ design:'p40', shell:'glass', ipd:64, side:'left', trimmed:false, err:{ left:zero(), right:zero() } });
let S = fresh(); PRESETS['Knocked barrel'](S);
const conv = e => ({ yaw:-e.side, pitch:-e.up, clock:e.turn, pyaw:-e.pside, ppitch:-e.pup, ox:-e.ox, oy:e.oy });
const NOTRIM = { yaw:0, pitch:0 };

/* ---------- picture of a harbour, plus or minus 4.2 degrees ---------- */
const HALF = Math.tan(4.2*O.DEG);
function harbour() {
  const c = document.createElement('canvas'); c.width = c.height = 1536; const g = c.getContext('2d'); g.scale(1.5,1.5);
  const sky = g.createLinearGradient(0,0,0,600); sky.addColorStop(0,'#6fa9cf'); sky.addColorStop(1,'#f6dfc0'); g.fillStyle = sky; g.fillRect(0,0,1024,600);
  const hill = (col, y, a, k) => { g.fillStyle = col; g.beginPath(); g.moveTo(0,600); for (let x = 0; x <= 1024; x += 8) g.lineTo(x, y - a*(Math.sin(x*k)+.6*Math.sin(x*k*2.3+1)+.25*Math.sin(x*k*6.1))); g.lineTo(1024,600); g.fill(); };
  hill('#a9b7c4',505,38,.007); hill('#7f93a0',548,24,.012);
  const sea = g.createLinearGradient(0,575,0,1024); sea.addColorStop(0,'#5f97a6'); sea.addColorStop(1,'#174a5e'); g.fillStyle = sea; g.fillRect(0,575,1024,449);
  g.strokeStyle = 'rgba(255,255,255,.28)'; for (let i = 0; i < 260; i++) { const y = 582+440*((i*.618)%1)**1.5, x = (i*379)%1024, w = 6+(y-575)*.09; g.lineWidth = 1+(y-575)/260; g.beginPath(); g.moveTo(x,y); g.lineTo(x+w,y); g.stroke(); }
  g.fillStyle = '#4b4340'; g.beginPath(); g.moveTo(330,606); g.quadraticCurveTo(395,560,470,566); g.lineTo(560,564); g.quadraticCurveTo(650,572,700,606); g.fill();
  g.fillStyle = '#f7f3ea'; g.beginPath(); g.moveTo(486,568); g.lineTo(497,436); g.lineTo(527,436); g.lineTo(538,568); g.fill();
  g.fillStyle = '#c8371f'; for (const [a,b] of [[545,516],[486,458]]) { const w = y => 15+11*(y-436)/132; g.beginPath(); g.moveTo(512-w(a),a); g.lineTo(512+w(a),a); g.lineTo(512+w(b),b); g.lineTo(512-w(b),b); g.fill(); }
  g.fillStyle = 'rgba(40,20,50,.16)'; g.beginPath(); g.moveTo(516,568); g.lineTo(515,436); g.lineTo(527,436); g.lineTo(538,568); g.fill();
  g.fillStyle = '#2b2430'; g.fillRect(490,430,44,6); g.fillRect(501,404,22,4); g.fillStyle = '#ffd36b'; g.fillRect(502,408,20,22); g.fillStyle = '#2b2430'; for (const x of [502,511,520]) g.fillRect(x,408,2,22); g.beginPath(); g.moveTo(498,404); g.lineTo(512,390); g.lineTo(526,404); g.fill(); g.fillRect(511,378,2,14);
  g.fillStyle = '#efe5d4'; g.fillRect(556,540,56,27); g.fillStyle = '#8b3a2b'; g.beginPath(); g.moveTo(550,541); g.lineTo(584,522); g.lineTo(618,541); g.fill(); g.fillStyle = '#35506a'; g.fillRect(565,548,9,10); g.fillRect(594,548,9,10);
  const boat = (x,y,k) => { g.save(); g.translate(x,y); g.scale(k,k); g.fillStyle = '#fff'; g.beginPath(); g.moveTo(2,-92); g.lineTo(2,-12); g.lineTo(48,-12); g.fill(); g.fillStyle = '#e9d9c4'; g.beginPath(); g.moveTo(-3,-84); g.lineTo(-3,-12); g.lineTo(-34,-12); g.fill(); g.fillStyle = '#5b2b22'; g.fillRect(-1.5,-98,3,92); g.fillStyle = '#23303f'; g.beginPath(); g.moveTo(-46,-8); g.lineTo(54,-8); g.quadraticCurveTo(44,10,26,12); g.lineTo(-30,12); g.fill(); g.restore(); };
  boat(262,640,1.05); boat(772,672,1.45); boat(160,588,.45); boat(868,590,.5);
  g.strokeStyle = '#3b3038'; g.lineWidth = 2; for (const [x,y] of [[640,330],[668,318],[694,334],[300,280]]) { g.beginPath(); g.arc(x-7,y,8,Math.PI*1.1,Math.PI*1.9); g.stroke(); g.beginPath(); g.arc(x+8,y,8,Math.PI*1.1,Math.PI*1.9); g.stroke(); }
  return c;
}

/* ---------- 3D bench ---------- */
const gl = new T.WebGLRenderer({ canvas:$('view'), antialias:true, alpha:true }); gl.setPixelRatio(Math.min(2, devicePixelRatio)); gl.outputEncoding = T.sRGBEncoding;
const scene = new T.Scene(), cam = new T.PerspectiveCamera(28, 1, 10, 3000), root = new T.Group(); scene.add(root);
scene.add(new T.HemisphereLight('#fff4fb','#4a2f58',.85)); const key = new T.DirectionalLight('#ffffff',.95); key.position.set(-200,400,-250); scene.add(key); const rim = new T.DirectionalLight('#e6b8ff',.5); rim.position.set(300,-100,300); scene.add(rim);
const bytes = b => { const s = atob(b), u = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i); return new Uint16Array(u.buffer); };
function unpack(p) { const v = bytes(p.v), i = bytes(p.i), f = new Float32Array(v.length); for (let k = 0; k < v.length; k++) f[k] = (v[k]+p.o[k%3])/200; const flat = new Float32Array(i.length*3); i.forEach((n, k) => { for (let j = 0; j < 3; j++) flat[3*k+j] = f[3*n+j]; }); const g = new T.BufferGeometry(); g.setAttribute('position', new T.BufferAttribute(flat,3)); g.computeVertexNormals(); return g; }
const mat = { body:new T.MeshStandardMaterial({ color:'#5b4a66', roughness:.62, metalness:.15, side:T.DoubleSide }), metal:new T.MeshStandardMaterial({ color:'#8d7b98', roughness:.4, metalness:.4, side:T.DoubleSide }),
  lens:new T.MeshStandardMaterial({ color:'#9fd4ff', roughness:.08, metalness:.1, transparent:true, opacity:.34, side:T.DoubleSide, depthWrite:false }),
  prism:new T.MeshStandardMaterial({ color:'#8ff0dc', roughness:.1, metalness:0, transparent:true, opacity:.26, side:T.DoubleSide, depthWrite:false }),
  edge:new T.LineBasicMaterial({ color:'#a9f5e6', transparent:true, opacity:.75 }), ray:new T.LineBasicMaterial({ color:'#ff8a4c', transparent:true, opacity:.95 }) };
const shells = {}; // design -> geometries
const arms = { 1:new T.Group(), [-1]:new T.Group() }; let drum = null; root.add(arms[1], arms[-1]);
const live = { 1:null, [-1]:null };
function shellFor(d) { if (!shells[d]) shells[d] = { shell:unpack(GEOMETRY[d].shell), bridge:unpack(GEOMETRY[d].bridge), drum:unpack(GEOMETRY[d].drum) }; return shells[d]; }
function capGeometry(c) {
  const g = new T.SphereGeometry(c.r, 40, 7, 0, 2*Math.PI, 0, Math.asin(Math.min(1, Math.sqrt(c.h2)/c.r)));
  g.applyMatrix4(new T.Matrix4().makeRotationFromQuaternion(new T.Quaternion().setFromUnitVectors(new T.Vector3(0,1,0), new T.Vector3(...c.a)))); g.translate(...c.c); return g;
}
function drawBarrel(side, B) {
  const grp = arms[side]; grp.traverse(o => { if (o.geometry && !o.userData.keep) o.geometry.dispose(); }); grp.clear();
  const sh = shellFor(S.design), hold = new T.Group(); // mechanical parts: mirrored for -x, tilted about the pupil
  const m = B.M, tilt = new T.Matrix4().set(m[0],m[1],m[2],0,m[3],m[4],m[5],0,m[6],m[7],m[8],0,0,0,0,1), e = B.eye;
  const mirror = new T.Matrix4().makeScale(side,1,1);
  if (S.shell !== 'off') {
    const s = new T.Mesh(sh.shell, S.shell === 'glass' ? ghost : mat.body); s.userData.keep = 1; s.renderOrder = 5; s.matrixAutoUpdate = false;
    s.matrix = new T.Matrix4().makeTranslation(...e).multiply(tilt).multiply(new T.Matrix4().makeTranslation(-e[0],-e[1],-e[2])).multiply(mirror); hold.add(s);
  }
  const b = new T.Mesh(sh.bridge, mat.metal); b.userData.keep = 1; b.matrixAutoUpdate = false; b.matrix = mirror; hold.add(b);
  for (const c of B.caps) hold.add(new T.Mesh(capGeometry(c), mat.lens));
  const pos = new Float32Array(B.tris.flatMap(t => t.pts.flat())), pg = new T.BufferGeometry(); pg.setAttribute('position', new T.BufferAttribute(pos,3)); pg.computeVertexNormals();
  hold.add(new T.Mesh(pg, mat.prism), new T.LineSegments(new T.EdgesGeometry(pg, 12), mat.edge));
  const seg = [], z0 = 45*B.scale;
  for (const x of [-10.5,-7,-3.5,3.5,7,10.5]) { const a = B.clock, r = O.trace(B, [B.obj[0]+x*B.scale*Math.cos(a), B.obj[1]+side*x*B.scale*Math.sin(a), z0], [0,0,-1], 60*B.scale); for (let i = 1; i < r.path.length; i++) seg.push(...r.path[i-1], ...r.path[i]); }
  const rg = new T.BufferGeometry(); rg.setAttribute('position', new T.BufferAttribute(new Float32Array(seg),3)); const rays = new T.LineSegments(rg, mat.ray); rays.renderOrder = 9; hold.add(rays);
  grp.add(hold);
}
const ghost = new T.MeshStandardMaterial({ color:'#b79ac6', roughness:.5, transparent:true, opacity:.13, side:T.DoubleSide, depthWrite:false });
function pose() { const th = angle(); arms[1].rotation.z = -th; arms[-1].rotation.z = th; paint(); }
const orbit = { a:2.62, e:.52, d:1 };
const FRAME = { porro:[235,-30,-66], p40:[330,-38,-88], rev:[265,-8,-66], rev40:[400,-14,-104], roof:[250,-26,-80], roof40:[390,-34,-128], ak:[310,-30,-100], ak40:[490,-40,-160] }; // size, height and depth of the middle
function paint() {
  const w = $('bench').clientWidth, h = $('bench').clientHeight; gl.setSize(w,h,false); cam.aspect = w/h; cam.updateProjectionMatrix();
  const [len, cy, cz] = FRAME[S.design], c = new T.Vector3(0, cy, cz), need = Math.max(1, 1.35/cam.aspect);
  const r = len*1.5*need*orbit.d, ce = Math.cos(orbit.e);
  cam.position.set(c.x+r*ce*Math.sin(orbit.a), c.y+r*Math.sin(orbit.e), c.z+r*ce*Math.cos(orbit.a)); cam.lookAt(c);
  gl.render(scene, cam);
}

/* ---------- what the eyes see ---------- */
const eg = new T.WebGLRenderer({ canvas:$('eyes'), antialias:true, alpha:true }); eg.setPixelRatio(Math.min(2, devicePixelRatio)); eg.autoClear = false;
const pic = new T.CanvasTexture(harbour()); pic.anisotropy = eg.capabilities.getMaxAnisotropy();
const GRID = 44, REACH = Math.tan(3.85*O.DEG);
function eyeMesh(alpha) {
  const g = new T.BufferGeometry(), n = GRID+1, uv = new Float32Array(n*n*2), ix = [];
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) { const u = REACH*(2*i/GRID-1), v = REACH*(2*j/GRID-1), k = j*n+i; uv[2*k] = .5+.5*u/HALF; uv[2*k+1] = .5-.5*v/HALF; if (i < GRID && j < GRID) ix.push(k,k+1,k+n, k+1,k+n+1,k+n); }
  g.setAttribute('uv', new T.BufferAttribute(uv,2)); g.setAttribute('position', new T.BufferAttribute(new Float32Array(n*n*3),3)); g.setIndex(ix);
  const m = new T.ShaderMaterial({ transparent:true, depthTest:false, side:T.DoubleSide, uniforms:{ t:{ value:pic }, c:{ value:new T.Vector2() }, r:{ value:O.FIELD }, a:{ value:alpha }, tint:{ value:new T.Color(1,1,1) } },
    vertexShader:'varying vec2 u,p;void main(){u=uv;p=position.xy;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',
    fragmentShader:'uniform sampler2D t;uniform vec2 c;uniform float r,a;uniform vec3 tint;varying vec2 u,p;void main(){float d=length(p-c);if(d>r)discard;float e=smoothstep(r,r*.985,d);gl_FragColor=vec4(texture2D(t,u).rgb*tint*e,a);}' });
  const o = new T.Mesh(g, m); o.frustumCulled = false; const s = new T.Scene(); s.add(o); return { s, o };
}
const view = { left:eyeMesh(1), right:eyeMesh(1) }, flat = new T.OrthographicCamera(-.43,.43,.43,-.43,-1,1);
/* The map is worked out in the neutral frame, so turn the scene and the result with the hinge. */
const maps = {};
function eyeUpdate(name) {
  const f = maps[name], side = SIDE[name], th = -side*angle(), c = Math.cos(th), s = Math.sin(th), n = GRID+1, p = view[name].o.geometry.attributes.position;
  view[name].o.visible = !!f; if (!f) return;
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
    const u = REACH*(2*i/GRID-1), v = REACH*(2*j/GRID-1), q = f(c*u+s*v, -s*u+c*v), x = c*q[0]-s*q[1], y = s*q[0]+c*q[1];
    p.setXYZ(j*n+i, x, -y, 0);           // screen right is the travel direction's x, screen up is minus its y
  }
  p.needsUpdate = true;
}
function eyesPaint() {
  const w = $('eyes').clientWidth, h = w/3; eg.setSize(w,h,false); eg.setScissorTest(false); eg.setClearColor(0,0); eg.clear(); eg.setScissorTest(true);
  const put = (k, zoom, objs) => { const d = h*.98, x = (k+.5)*w/3-d/2; eg.setViewport(x,(h-d)/2,d,d); eg.setScissor(x,(h-d)/2,d,d); flat.left = -.43/zoom; flat.right = .43/zoom; flat.top = .43/zoom; flat.bottom = -.43/zoom; flat.updateProjectionMatrix(); for (const [n,a] of objs) { const m = view[n].o.material.uniforms; m.a.value = a; m.r.value = O.FIELD/zoom; eg.render(view[n].s, flat); } };
  put(0,1,[['left',1]]); put(1,6,[['left',1],['right',.5]]); put(2,1,[['right',1]]);
}

/* ---------- state to screen ---------- */
let trims = { left:NOTRIM, right:NOTRIM }, now = null, before = null;
const rotv = (v, a) => [Math.cos(a)*v[0]-Math.sin(a)*v[1], Math.sin(a)*v[0]+Math.cos(a)*v[1]];
function measure(tr) {
  const o = {}; for (const n of ['left','right']) { const B = O.barrel(S.design, SIDE[n], conv(S.err[n]), tr[n]); o[n] = { B, axis:O.axis(B), lean:O.lean(B) }; }
  return o;
}
function mismatch(m) {
  if (!m.left.axis || !m.right.axis) return null; const th = angle();
  const l = rotv(m.left.axis, -th), r = rotv(m.right.axis, th), d = [r[0]-l[0], r[1]-l[1]];
  return { h:d[0], v:d[1], all:Math.hypot(...d), lean:m.right.lean-m.left.lean };
}
const n1 = v => Math.abs(v) < .05 ? (Math.abs(v) < .01 ? '0' : v.toFixed(2)) : v.toFixed(1), A = v => n1(Math.abs(v))+'′';
function rebuild() {
  before = measure({ left:NOTRIM, right:NOTRIM }); trims = { left:NOTRIM, right:NOTRIM }; let failed = false;
  if (S.trimmed) for (const n of ['left','right']) { const t = O.collimate(S.design, SIDE[n], conv(S.err[n])); if (t) trims[n] = t; else failed = true; }
  now = S.trimmed ? measure(trims) : before;
  for (const n of ['left','right']) { drawBarrel(SIDE[n], now[n].B); maps[n] = O.fieldMap(now[n].B); }
  if (drum) root.remove(drum); drum = new T.Mesh(shellFor(S.design).drum, mat.metal); root.add(drum);
  spacing(failed);
}
function spacing(failed) {
  pose(); eyeUpdate('left'); eyeUpdate('right'); eyesPaint();
  const b = mismatch(before), m = mismatch(now), rows = m && b ? [['Sideways', m.h, b.h], ['Up and down', m.v, b.v], ['Image lean', m.lean, b.lean]] : [];
  const tl = Math.max(...['left','right'].map(n => Math.hypot(trims[n].yaw, trims[n].pitch)));
  $('num').innerHTML = rows.map(([k,v,w]) => `<div><dt>${k}</dt><dd><span class="big">${A(v)}</span>${S.trimmed ? ` <small>was ${A(w)}</small>` : ''}</dd></div>`).join('') + `<div><dt>Largest barrel trim</dt><dd><span class="big">${S.trimmed ? tl.toFixed(1)+'′' : 'none'}</span></dd></div>`;
  const leaning = m && Math.abs(m.lean) >= 1, off = m && m.all >= 1;
  $('say').textContent = failed || !m ? 'Too much light is lost to measure this setting. Make an error smaller.'
    : !off && !leaning ? (S.trimmed ? 'Both barrels now point along the hinge, so the images stay together at every eye spacing.' : 'The barrels are in line, and both eyes see the same picture.')
    : S.trimmed && leaning ? `The images meet in the centre, but one still leans by ${A(m.lean)}. Tilting a barrel can’t turn its image. The prism itself has to be set straight. A lean this small is hard to spot in the drawing, so go by the number.`
    : `The two images are ${A(m.all)} apart${leaning ? `, and one leans by ${A(m.lean)}` : ''}. Look at the lighthouse in the middle view, then press Collimate.`;
  if (block() && (S.err.left.turn || S.err.right.turn)) $('say').textContent += ' This prism is one solid block, so turning it shifts the image but doesn’t make it lean.';
  document.querySelectorAll('#sliders legend')[1].textContent = block() ? 'Prism' : 'Second prism';
  $('ipd-o').textContent = S.ipd+' mm'; $('go').disabled = false; $('undo').hidden = !S.trimmed;
}

/* ---------- controls ---------- */
const FIELDS = [['The whole barrel', [['side','Tilt sideways',10,.5,'′'],['up','Tilt up',10,.5,'′']]], ['Second prism', [['turn','Turn',10,.5,'′'],['pside','Tilt sideways',10,.5,'′'],['pup','Tilt up',10,.5,'′']]], ['Objective lens', [['ox','Shift right',.1,.01,' mm'],['oy','Shift up',.1,.01,' mm']]]];
const seg = (id, items, get, set) => { $(id).innerHTML = items.map(([v,l]) => `<button id="${id}-${v.replace(/\W/g,'')}" data-v="${v}">${l}</button>`).join(''); $(id).onclick = e => { const v = e.target.dataset?.v; if (v) { set(v); sync(); } }; return () => { for (const b of $(id).children) if (get) b.setAttribute('aria-pressed', get() === b.dataset.v); }; };
const fits = () => { for (const n of ['left','right']) for (const k of ['turn','pside','pup']) if (roof(S)) S.err[n][k] = Math.max(-4, Math.min(4, S.err[n][k])); };
const segs = [
  seg('type', ['Porro','Reverse Porro','Schmidt-Pechan','Abbe-Koenig'].map(k => [k,k]), () => MODELS[S.design][0], v => { S.design = pick(v, MODELS[S.design][1]); fits(); rebuild(); }),
  seg('size', ['8×25','8×40'].map(k => [k,k]), () => MODELS[S.design][1], v => { S.design = pick(MODELS[S.design][0], v); rebuild(); }),
  seg('shell', [['glass','See-through'],['solid','Solid'],['off','Glass only']], () => S.shell, v => { S.shell = v; rebuild(); }),
  seg('preset', Object.keys(PRESETS).map(k => [k,k]), null, v => { S.err = { left:zero(), right:zero() }; S.trimmed = false; PRESETS[v](S); if (v === 'Turned prism') S.side = 'right'; else S.side = 'left'; rebuild(); }),
  seg('side', [['left','Left barrel'],['right','Right barrel']], () => S.side, v => { S.side = v; }),
];
$('sliders').innerHTML = FIELDS.map(([t, f]) => `<fieldset><legend>${t}</legend>${f.map(([k,l,m,st]) => `<label class="r" for="e-${k}">${l}<input type="range" id="e-${k}" min="${-m}" max="${m}" step="${st}"><output for="e-${k}" id="o-${k}"></output></label>`).join('')}</fieldset>`).join('');
let queued = false; const soon = f => { if (queued) return; queued = true; requestAnimationFrame(() => { queued = false; f(); }); };
function sync() {
  segs.forEach(f => f()); $('ipd').value = S.ipd;
  for (const [, f] of FIELDS) for (const [k,,m,,u] of f) { const i = $('e-'+k), lim = roof(S) && ['turn','pside','pup'].includes(k) ? 4 : m; i.min = -lim; i.max = lim; i.value = S.err[S.side][k]; $('o-'+k).textContent = (S.err[S.side][k] > 0 ? '+' : '')+(+S.err[S.side][k].toFixed(2))+u; }
}
$('sliders').oninput = e => { const k = e.target.id.slice(2); S.err[S.side][k] = +e.target.value; S.trimmed = false; sync(); soon(rebuild); };
$('ipd').oninput = e => { S.ipd = +e.target.value; soon(() => spacing(false)); };
$('go').onclick = () => { S.trimmed = true; rebuild(); }; $('undo').onclick = () => { S.trimmed = false; rebuild(); };
$('reset').onclick = () => { S.err = { left:zero(), right:zero() }; S.trimmed = false; sync(); rebuild(); };
const v = $('view'); let grab = null;
v.onpointerdown = e => { grab = [e.clientX, e.clientY]; v.setPointerCapture(e.pointerId); $('hint').hidden = true; };
v.onpointermove = e => { if (!grab) return; orbit.a -= (e.clientX-grab[0])*.008; orbit.e = Math.max(-1.4, Math.min(1.4, orbit.e+(e.clientY-grab[1])*.008)); grab = [e.clientX, e.clientY]; soon(paint); };
v.onpointerup = v.onpointercancel = () => { grab = null; };
v.addEventListener('wheel', e => { if (!e.ctrlKey && document.activeElement !== v) return; e.preventDefault(); orbit.d = Math.max(.35, Math.min(2, orbit.d*Math.exp(e.deltaY*.001))); soon(paint); }, { passive:false });
v.onkeydown = e => { const k = { ArrowLeft:[.1,0], ArrowRight:[-.1,0], ArrowUp:[0,.1], ArrowDown:[0,-.1] }[e.key]; if (k) { orbit.a += k[0]; orbit.e = Math.max(-1.4, Math.min(1.4, orbit.e+k[1])); } else if (e.key === '+' || e.key === '=') orbit.d = Math.max(.35, orbit.d/1.1); else if (e.key === '-') orbit.d = Math.min(2, orbit.d*1.1); else return; e.preventDefault(); soon(paint); };
const ro = new ResizeObserver(() => { if (now) { paint(); eyesPaint(); } }); ro.observe($('bench')); ro.observe($('eyes'));
const start = d => { if (d?.S) S = d.S; sync(); rebuild(); $('wait').remove(); };
window.claude?.hot?.snapshot?.(() => ({ S }));
window.claude?.hot?.ready ? window.claude.hot.ready(start) : start(window.claude?.hot?.data);
}
