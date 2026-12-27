"""Pack the C++ binocular models for the browser demo.

python build_geometry.py <folder with h_<name>.optics/.obj/.txt built at --hinge --ipd 64> <geometry.js>
Names are roof, roof40, porro, p40, rev, rev40, ak and ak40; the .txt is what optics_assemble printed.
Everything is stored for the +X barrel in the neutral hinge frame (pupil at x = hinge radius, y=0), in mm.
"""
import base64, json, math, sys
import numpy as np
src, dest = sys.argv[1:3]
def rot(v, a):
    v = np.asarray(v, float); c, s = math.cos(a), math.sin(a)
    return np.stack([c*v[..., 0]-s*v[..., 1], s*v[..., 0]+c*v[..., 1], v[..., 2]], -1)
def optics(p):
    n, metal, diffuse, surf, caps, tris = {}, [], [], {}, [], []
    for line in open(p):
        w = line.split()
        if not w: continue
        if w[0] == 'index': n[w[1]] = float(w[2+17])        # 555 nm
        elif w[0] == 'metal': metal.append(w[1])
        elif w[0] == 'diffuse': diffuse.append(w[1])
        elif w[0] == 'surface': surf[w[1]] = [w[2], w[3]]
        elif w[0] == 'cap':
            v = np.array(w[2:], float)
            if v[0] > 0: caps.append([w[1], *rot(v[:3], TH), v[3], *rot(v[4:7], TH), v[7]])
    return n, metal, diffuse, surf, caps
def obj(p):
    V, parts, cur = [], {}, None
    for line in open(p):
        w = line.split()
        if not w: continue
        if w[0] == 'v': V.append([float(x) for x in w[1:4]])
        elif w[0] == 'o': cur = w[1]; parts.setdefault(cur, [])
        elif w[0] == 'f': parts[cur].append([int(t.split('/')[0])-1 for t in w[1:]])
    return np.array(V), parts
def pack(T):
    """triangles (n,3,3) -> welded, quantised to 1/200 mm"""
    q = np.round(T.reshape(-1, 3)*200).astype(int); o = q.min(0); u, i = np.unique(q-o, axis=0, return_inverse=True)
    assert u.max() < 65536 and len(u) < 65536
    return {'o': o.tolist(), 'v': base64.b64encode(u.astype('<u2').tobytes()).decode(), 'i': base64.b64encode(i.reshape(-1).astype('<u2').tobytes()).decode()}
def exact_tris(p):
    out = []
    for line in open(p):
        w = line.split()
        if w and w[0] == 'tri':
            t = np.array(w[2:], float).reshape(3, 3)
            if t[:, 0].mean() > 0: out.append((w[1], t))
    return out
SHOW = ('case', 'shoulder', 'objective_bell', 'eyecup', 'grip', 'focus')
CLOCK = dict(roof=23, roof40=49.3, porro=23, p40=23, rev=149, rev40=152.5, ak=47, ak40=47)  # pairModel() in src/optics/pair.cpp
data = {}
for name in ('roof', 'roof40', 'porro', 'p40', 'rev', 'rev40', 'ak', 'ak40'):
    said = dict(l.strip().split(': ', 1) for l in open(f'{src}/h_{name}.txt') if ': ' in l)
    model = dict(scale=float(said['scale']), R=float(said['hinge_radius_mm']), clock=CLOCK[name], eyeZ=float(said['left_eye'].strip('( )m').split(',')[2].strip(' )')))
    TH = math.acos(32 / model['R'])
    V, parts = obj(f'{src}/h_{name}.obj'); n, metal, diffuse, surf, caps = optics(f'{src}/h_{name}.optics')
    tri = lambda k: V[np.array(parts[k])]
    d = {'bridge': pack(rot(tri('left_housing_bridge'), TH)), 'drum': pack(tri('housing_focus_drum'))}
    ex = exact_tris(f'{src}/h_{name}.optics'); prisms = {}
    P = {k: tri(k) for k in parts if k.startswith('left_') and 'prism' in k and 'housing' not in k}
    keys = {tuple(np.round(t, 3).ravel()): k for k, T in P.items() for t in T}
    glass = []
    for s, t in ex:
        k = min(((np.abs(T-t).reshape(len(T), -1).max(1).min(), k) for k, T in P.items()))
        if k[0] < 1e-3: glass.append([s, 1 if ('schmidt' in k[1] or 'abbe' in k[1] or k[1].endswith('_2')) else 0, *rot(t, TH).round(7).ravel().tolist()])
    assert len(glass) == sum(map(len, P.values())), (len(glass), sum(map(len, P.values())))
    d.update(model=model, n=n, metal=metal, black=diffuse, surf=surf, caps=[[c[0], *[round(float(x), 9) for x in c[1:]]] for c in caps], glass=glass,
             shell=pack(rot(np.concatenate([tri(k) for k in parts if k.startswith('left_housing_') and any(k.endswith(e) for e in SHOW)]), TH)))
    data[name] = d; print(name, len(glass), 'glass faces', len(caps), 'caps', len(json.dumps(d))//1024, 'KB')
open(dest, 'w').write('const GEOMETRY=' + json.dumps(data, separators=(',', ':')) + ';\n')
