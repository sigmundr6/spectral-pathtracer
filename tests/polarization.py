"""Polarized light in the spectral renderer against closed forms.

Run from the checkout root: python tests/polarization.py EXE [group ...] [--base OLD_EXE]
Groups: bubble rough slab prism off errors. No name runs all of them.
off: with the mode off, renders equal those of OLD_EXE bit for bit (skipped without --base).
"""
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "tests"), str(root / "tools")]
import binocular as b
import binocular_scene as bs
import scene_files

args = sys.argv[1:]
base = Path(args.pop(args.index("--base") + 1)).resolve() if "--base" in args else None
args = [a for a in args if a != "--base"]
exe, names = Path(args[0]).resolve(), args[1:]
tmp = Path(tempfile.mkdtemp(prefix="polar"))
NM = np.arange(385., 776, 10)
unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
dot = lambda a, c: (a * c).sum(-1)


def render(tag, scene, cam, size, spp, sky=None, depth=8, program=None, fail=None, mode="spectral", **settings):
    """Band radiance, rows from the top."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("CS184_") or k == "CS184_NVRTC"}
    env.update(CS184_RENDERER=mode, CS184_SEED="1", CS184_SPECTRAL_OUTPUT=str(tmp / f"{tag}.npy"), **{k: str(v) for k, v in settings.items()})
    p = subprocess.run([str(program or exe), "-s", str(spp), "-a", str(spp), "0", "-o", "0", "-l", "1", "-m", str(depth), "-r", str(size), str(size),
                        *(["-e", sky.as_posix()] if sky else []), "-c", cam.as_posix(), "-f", (tmp / f"{tag}.png").as_posix(), scene.as_posix()],
                       cwd=tmp, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if fail:
        assert p.returncode != 0 and fail in p.stdout, (tag, p.stdout[-600:])
        return
    assert p.returncode == 0 and "ms tracing" in p.stdout, (tag, p.stdout[-1500:])
    return np.load(tmp / f"{tag}.npy").astype(float)


def sky(path, light, h=512):
    w = 2 * h  # Sample positions used by environment() in trace.cu
    th, ph = np.meshgrid(np.pi * np.arange(h) / h, 2 * np.pi * np.arange(w) / w - np.pi, indexing="ij")
    d = np.stack([np.sin(th) * np.cos(ph), np.cos(th), -np.sin(th) * np.sin(ph)], -1)
    scene_files.exr(path, light(d)[..., None] * np.ones(3))


def ball(path):
    """The unit sphere of bubble.dae alone, at the origin."""
    tree = ET.parse(root / "tests/comparison/bubble.dae")
    r = tree.getroot()
    ET.register_namespace("", r.tag[1:].split("}")[0])
    visual = r.find(".//{*}visual_scene")
    for node in list(visual):
        if node.get("id") == "Sphere1":
            node.find("{*}matrix").text = "1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1"
        elif node.find("{*}instance_camera") is None:
            visual.remove(node)
    r.find(".//{*}geometry[@id='Sphere1-data']//{*}radius").text = "1"
    tree.write(path, encoding="utf-8", xml_declaration=True)


def rays(eye, target, vfov, size, sub=3):
    """Directions of sub x sub points in every pixel, rows from the top, and the camera's right and up."""
    m = scene_files.axes(eye, target)
    t = math.tan(math.radians(vfov / 2)) * ((np.arange(size * sub) + .5) / (size * sub) * 2 - 1)
    x, y = np.meshgrid(t, -t)
    return unit(x[..., None] * m[0] + y[..., None] * m[1] - m[2]), m[0], m[1]


def shrink(v, sub=3):
    n = v.shape[0] // sub
    return v.reshape(n, sub, n, sub, *v.shape[2:]).mean((1, 3))


def across(d, axis):
    return unit(axis - d * dot(axis, d)[..., None])


def seen(s, d0, d1, a_s, a_p, right, up, analyser=None, sheet=None, sun=None, degree=0.):
    """Share of the light from -d1 that reaches the camera ray d0 through amplitudes a_s, a_p (..., 40). s: common s axis."""
    p0, p1 = np.cross(-d0, s), np.cross(-d1, s)
    D, axis = np.zeros(d0.shape[:-1]), s
    if sun is not None:
        g = dot(d1, sun)
        D, axis = degree * (1 - g * g) / (1 + g * g) * (d1[..., 1] > 0), unit(np.cross(d1, sun))
    if sheet is not None:
        D, axis = D * 0 + 1, across(d1, sheet)
    ax, ay = dot(axis, s), dot(axis, p1)
    c2, s2 = D * (ax * ax - ay * ay), D * 2 * ax * ay
    S, P, X = abs(a_s)**2 * ((1 + c2) / 2)[..., None], abs(a_p)**2 * ((1 - c2) / 2)[..., None], (a_s * a_p.conj()).real * (s2 / 2)[..., None]
    if analyser is None:
        out = S + P
    else:  # A vector at `analyser` degrees from the camera's right towards its up, across the ray
        r = across(d0, right)
        a = math.radians(analyser)
        v = r * math.cos(a) + np.cross(-d0, r) * math.sin(a)
        cs, cp = dot(v, s)[..., None], dot(v, p0)[..., None]
        out = cs**2 * S + cp**2 * P + 2 * cs * cp * X
    return out * (.5 if sheet is not None else 1)


CASES = dict(plain={}, analyser=dict(analyser=35.), sky=dict(sun=unit(np.array([.8, .5, .3])), degree=.8),
             sheet=dict(sheet=np.array([.3, 1., 0])), crossed=dict(analyser=20., sheet=np.array([1., .4, 0])),
             skyfilter=dict(analyser=70., sun=unit(np.array([.8, .5, .3])), degree=.8))


def switches(analyser=None, sheet=None, sun=None, degree=0.):
    out = dict(CS184_POLARIZATION=1)
    if analyser is not None:
        out["CS184_POLARIZER"] = analyser
    if sheet is not None:
        out["CS184_LIGHT_POLARIZER"] = ",".join(map(str, sheet))
    if sun is not None:  # A black sun: only its direction counts.
        (tmp / "sun.txt").write_text(" ".join(map(str, [*sun, .27] + [0] * 40)))
        out.update(CS184_SUN=tmp / "sun.txt", CS184_SKY_POLARIZATION=degree)
    return out


GLOW = unit(np.array([.1, .5, .8]))
light = lambda d: (1.05 + dot(d, GLOW))**2


def close(tag, got, want, group, limit):
    """Compare groups of pixels: all bands together to 1.5%, eight colours to `limit`. group: one integer per pixel, negative is left out."""
    worst = total = 0
    for k in range(group.max() + 1):
        m = group == k
        if m.sum() < 40:
            continue
        g, w = got[m].mean(0), want[m].mean(0)
        coarse = abs(g.reshape(8, 5).sum(1) - w.reshape(8, 5).sum(1)) / w.sum() * 8
        worst = max(worst, coarse.max())
        total = max(total, abs(g.sum() / w.sum() - 1))
    assert worst < limit and total < .015, (tag, worst, total)
    return total


def bubble():
    """Front and back wall, and every reflection inside, for a bubble 380 nm thick."""
    n, h, size, spp = 1.33, 380., 64, 16000
    ball(tmp / "ball.dae"), sky(tmp / "glow.exr", light)
    eye, target, vfov = np.array([0, 0, 4.]), np.zeros(3), 31.
    scene_files.camera(tmp / "ball.cam", eye, target, vfov, size, size)
    d, right, up = rays(eye, target, vfov, size)
    q = dot(eye, d)
    root2 = q * q - dot(eye, eye) + 1
    hit = root2 > 1e-4
    t = -q - np.sqrt(np.maximum(root2, 0))
    normal = np.where(hit[..., None], eye + d * t[..., None], [0, 0, 1.])
    c = np.clip(-dot(d, normal), 1e-4, 1)
    s = unit(np.where(hit[..., None], np.cross(d, normal), [1., 0, 0]))
    k = np.sqrt(n * n - 1 + c * c)
    e = np.exp(2j * np.pi * (k * h)[..., None] / NM)
    def film(r):
        r = r[..., None]
        return r * (1 - e * e) / (1 - r * r * e * e), (1 - r * r) * e / (1 - r * r * e * e)
    (rs, ts), (rp, tp) = film((c - k) / (c + k)), film((n * n * c - k) / (n * n * c + k))
    bounce = lambda v, m: v - 2 * dot(v, m)[..., None] * m
    white = render("open", tmp / "ball.dae", tmp / "ball.cam", 8, 4000, tmp / "glow.exr")[0, 0]
    dc = shrink(light(rays(eye, target, vfov, 8)[0])[..., None])[0, 0]
    white = white / dc
    dist = shrink(np.where(hit, np.sqrt(np.maximum(1 - c * c, 0)), 9)[..., None])[..., 0]
    inside = shrink(hit[..., None].astype(float))[..., 0] == 1
    group = np.where(inside & (dist < .97), (dist * 6).astype(int), -1)
    side = (np.arange(size) >= size // 2) * 1
    group = np.where(group < 0, -1, group * 4 + side[:, None] * 2 + side[None])
    note = []
    for name, case in CASES.items():
        path = bounce(d, normal)
        want = seen(s, d, path, rs, rp, right, up, **case) * light(path)[..., None]
        go, point, As, Ap = d, normal, ts * ts, tp * tp
        for _ in range(11):  # As many as the depth allows
            want = want + seen(s, d, go, As, Ap, right, up, **case) * light(go)[..., None]
            point = point - 2 * dot(point, go)[..., None] * go  # Next wall along the chord
            go = bounce(go, point)
            As, Ap = As * rs, Ap * rp
        got = render(f"bubble-{name}", tmp / "ball.dae", tmp / "ball.cam", size, spp, tmp / "glow.exr", depth=12, CS184_FILM_MODEL="constant",
                     CS184_FILM_NM=h, **switches(**case))
        note.append(f"{name} {close(name, got, shrink(want) * white, group, .05):.3f}")
        if name == "plain":
            old = render("bubble-off", tmp / "ball.dae", tmp / "ball.cam", size, spp, tmp / "glow.exr", depth=12, CS184_FILM_MODEL="constant", CS184_FILM_NM=h)
            ring = (dist > .7) & (dist < .9)
            note.append(f"(mode off: {old[ring].mean() / got[ring].mean() - 1:+.3f} in the outer ring)")
    print("bubble: worst brightness error", ", ".join(note))


ROUGH = dict(
    petrol=("<film_ior>1.43</film_ior><substrate_ior>1.33</substrate_ior>", 1.43, 1.33, 420),
    tint=("<film_ior>2.4</film_ior><substrate_eta>0.4 0.4 0.4</substrate_eta><substrate_k>3 3 3</substrate_k>", 2.4, .4 + 3j, 60),
)


def rough():
    """A nearly smooth coated surface seen at 60 degrees from its normal."""
    size, tilt = 16, math.radians(60)
    eye = 3 * np.array([.3 * math.sin(tilt), math.cos(tilt), .954 * math.sin(tilt)])
    sky(tmp / "upper.exr", lambda d: light(d) * (d[..., 1] > 0))
    scene_files.camera(tmp / "flat.cam", eye, np.zeros(3), 6, size, size)
    d, right, up = rays(eye, np.zeros(3), 6, size)
    normal = np.broadcast_to([0, 1., 0], d.shape)
    s, out = unit(np.cross(d, normal)), d * (1, -1, 1)
    c = -d[..., 1]
    ball(tmp / "ball.dae")
    scene_files.camera(tmp / "up.cam", np.array([0, 5., 0]), np.array([0, 9., 1]), 2, 8, 8)
    white = render("white", tmp / "ball.dae", tmp / "up.cam", 8, 4000, tmp / "upper.exr").mean((0, 1)) / light(rays(np.array([0, 5., 0]), np.array([0, 9., 1]), 2, 8)[0]).mean()
    note = []
    for name, (xml, n1, n2, nm) in ROUGH.items():
        scene_files.collada(tmp / f"{name}.dae", [(*scene_files.grid(4, 8, lambda x, z: 0 * x), (0, 0, 0),
                            f"<rough_film><alpha>0.001</alpha><thickness_nm>{nm}</thickness_nm>{xml}</rough_film>")])
        a = [b.amplitudes(1., n2, [(n1, nm)], c, um / 1000)[:2] for um in NM]
        rs, rp = (np.stack([v[i] for v in a], -1) for i in (0, 1))
        for key, case in CASES.items():
            want = shrink(seen(s, d, out, rs, rp, right, up, **case) * light(out)[..., None]) * white
            got = render(f"{name}-{key}", tmp / f"{name}.dae", tmp / "flat.cam", size, 40000, tmp / "upper.exr", **switches(**case))
            # Dark cases: compare against the brightness of the plain one.
            scale = shrink((abs(rs)**2 + abs(rp)**2) / 2 * light(out)[..., None]).mean((0, 1)) * white
            worst = abs((got - want).mean((0, 1)).reshape(8, 5).sum(1)).max() / scale.sum() * 8
            assert worst < .03, (name, key, worst)
            note.append(f"{name} {key} {worst:.3f}")
    print("rough:", ", ".join(note))


def speck():
    if not (tmp / "speck.dae").exists():
        scene_files.collada(tmp / "speck.dae", [(np.array([(900., 900, -900), (901, 900, -900), (900, 901, -900), (900, 900, -901)]),
                                                np.array([(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]), (0, 0, 0), "")])
    return tmp / "speck.dae"


def slab():
    """A window tilted by 55 degrees, with every reflection inside it, under a polarizer."""
    tilt = math.radians(55)
    n = np.array([0, -math.sin(tilt), math.cos(tilt)])
    v = np.array([0, math.cos(tilt), math.sin(tilt)])
    o = bs.Optics(np.ones(3))
    o.index("bk7"), o.surface("face", "air", "bk7")
    for side in (-1, 1):
        q = np.array([0, 0, 40.]) + n * side
        o.polygon("face", [q + 60 * (np.array([i, 0, 0]) + j * v) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))], n * side)
    o.write(tmp / "slab.txt")
    o = bs.Optics(np.ones(3))
    o.write(tmp / "none.txt")
    scene_files.camera(tmp / "z.cam", np.zeros(3), np.array([0, 0, 1.]), 3, 8, 8)
    r = [b.amplitudes(1., b.index("bk7", um / 1000), [], np.array([math.cos(tilt)]), um / 1000)[:2] for um in NM]
    Ts, Tp = (np.array([(1 - abs(v[i][0])**2) / (1 + abs(v[i][0])**2) for v in r]) for i in (0, 1))
    # Only the light straight behind: a narrow bright patch.
    sky(tmp / "patch.exr", lambda d: (d[..., 2] > math.cos(math.radians(8))) * 1., 512)
    clear = render("patch", speck(), tmp / "z.cam", 8, 8000, tmp / "patch.exr", CS184_OPTICS=tmp / "none.txt").mean((0, 1))
    note = []
    for key, want, more in (("plain", (Ts + Tp) / 2, {}), ("filter upright", Tp / 2, dict(CS184_POLARIZER=90)), ("filter level", Ts / 2, dict(CS184_POLARIZER=0)),
                            ("sheet upright", Tp / 2, dict(CS184_LIGHT_POLARIZER="0,1,0")), ("crossed", 0 * Tp, dict(CS184_LIGHT_POLARIZER="1,0,0", CS184_POLARIZER=90))):
        got = render(key.replace(" ", "-"), speck(), tmp / "z.cam", 8, 40000, tmp / "patch.exr", depth=40, CS184_OPTICS=tmp / "slab.txt", CS184_POLARIZATION=1, **more).mean((0, 1)) / clear
        assert abs(got - want).max() < .02 and abs((got - want).mean()) < .004, (key, got - want)
        note.append(f"{key} {got.mean():.4f} ({want.mean():.4f})")
    print("slab:", ", ".join(note))


def prism():
    """The bare Schmidt-Pechan prism between polarizers, against the double precision field trace."""
    size, vfov, far = 32, 3., 250.
    middle = np.array([0, 0, b.PRISM["z0"] + 14.])
    eye = middle - (0, 0, far)
    sky(tmp / "patch.exr", lambda d: (d[..., 2] > math.cos(math.radians(8))) * 1., 512)
    scene_files.camera(tmp / "prism.cam", eye, middle, vfov, size, size)
    lines = (tmp / "prism.cam").read_text().splitlines()  # Far clip beyond the prism, in millimetres
    for i in (0, 2):
        lines[i] = lines[i].rsplit(" ", 1)[0] + " 5000"
    (tmp / "prism.cam").write_text("\n".join(lines) + "\n")
    d, right, up = rays(eye, middle, vfov, size)
    note = []
    for tag, layers in (("bare", ()), ("coated", b.PHASE)):
        o = bs.Optics(np.ones(3))
        for g in ("bak4", "mgf2", "tantala", "silver"):
            o.index(g)
        o.add("diffuse", "ground", 0.)
        solid = b.Prism(phase=layers, **b.PRISM)
        bs.prism_pair(o, solid, b.MGF2, "ground")
        o.write(tmp / f"{tag}.txt")
        o = bs.Optics(np.ones(3))
        o.write(tmp / "none.txt")
        clear = render("patch", speck(), tmp / "prism.cam", size, 4000, tmp / "patch.exr", CS184_OPTICS=tmp / "none.txt").mean((0, 1))
        for angle, sheet in ((90, (1., 0, 0)), (0, (1., 0, 0)), (30, (1., 1., 0))):
            want = np.zeros((size, size, 40))
            flat = d.reshape(-1, 3)
            a = math.radians(angle)
            front = across(flat, right)
            front = front * math.cos(a) + np.cross(-flat, front) * math.sin(a)
            good = np.ones((size, size), bool)
            for k in range(2, 40, 5):
                r = b.Rays(np.repeat([eye], len(flat), 0), flat, NM[k] / 1000)
                b.Prism(phase=layers, **b.PRISM).trace(r, b.MGF2)
                power = abs(np.einsum("ni,nij,nj->n", across(r.d, np.array(sheet)), r.P, front))**2 / 2
                want[..., k] = shrink(np.nan_to_num(power).reshape(*d.shape[:2], 1))[..., 0]
                good &= shrink(r.ok.reshape(*d.shape[:2], 1) * 1.)[..., 0] == 1
            got = render(f"{tag}-{angle}", speck(), tmp / "prism.cam", size, 8000, tmp / "patch.exr", depth=60, CS184_OPTICS=tmp / f"{tag}.txt", CS184_POLARIZATION=1,
                         CS184_POLARIZER=angle, CS184_LIGHT_POLARIZER=",".join(map(str, sheet))) / clear
            half = np.arange(size) < size // 2
            for side in (half, ~half):  # Each roof half separately
                m = good & side[None]
                g, w = got[m][:, 2::5].mean(0), want[m][:, 2::5].mean(0)
                assert m.sum() > 50 and abs(g - w).max() < .025, (tag, angle, m.sum(), g, w)
            note.append(f"{tag} {angle}/{sheet[0]:.0f}{sheet[1]:.0f} {got[good].mean():.3f} ({want[good][:, 2::5].mean():.3f})")
    print("prism:", ", ".join(note))


def off():
    """Every material, with the mode unset and set to 0."""
    if base is None:
        return print("off: skipped, no --base")
    cb, cam = root / "dae/sky", root / "tests/comparison/original.cset"
    ball(tmp / "ball.dae"), sky(tmp / "glow.exr", light)
    scene_files.camera(tmp / "ball.cam", np.array([0, 0, 4.]), np.zeros(3), 31, 64, 64)
    bs.write(tmp / "barrel.txt")
    bs.pfm(tmp / "grey.pfm", np.ones((8, 8, 3)))
    scene_files.collada(tmp / "wet.dae", [(*scene_files.grid(4, 8, lambda x, z: 0 * x), (0, 0, 0), "<rough_film><alpha>0.1</alpha><thickness_nm>420</thickness_nm>"
                        "<film_liquid>petrol</film_liquid><substrate_liquid>water</substrate_liquid></rough_film>")])
    scene_files.collada(tmp / "lens.dae", [(*scene_files.grid(4, 8, lambda x, z: 0 * x), (0, 0, 0), '<rough_film><alpha>0.1</alpha><coating_layer nm="100">mgf2</coating_layer>'
                        "<substrate_dielectric>bk7</substrate_dielectric></rough_film>")])
    scene_files.camera(tmp / "flat.cam", np.array([0, 1.5, 2.6]), np.zeros(3), 40, 64, 64)
    scene_files.camera(tmp / "bino.cam", bs.eye(), bs.eye() + (0, 0, 1), 40, 64, 64)
    for tag, scene, c, s, more in (
            ("bubble", tmp / "ball.dae", tmp / "ball.cam", tmp / "glow.exr", dict(CS184_FILM_MODEL="constant", CS184_FILM_NM=380)),
            ("petrol", tmp / "wet.dae", tmp / "flat.cam", tmp / "glow.exr", {}),
            ("coating", tmp / "lens.dae", tmp / "flat.cam", tmp / "glow.exr", dict(CS184_ROUGH_SPLIT=.2)),
            ("glass", cb / "CBspheres.dae", cam, None, {}),
            ("films", cb / "CBspheres_thinfilm.dae", cam, None, {}),
            ("barrel", speck(), tmp / "bino.cam", tmp / "glow.exr", dict(CS184_OPTICS=tmp / "barrel.txt")),
            ("rgb", cb / "CBspheres.dae", cam, None, dict(mode="cuda"))):
        kind = more.pop("mode", "spectral")
        images = []
        for program, flag in ((base, {}), (exe, {}), (exe, dict(CS184_POLARIZATION=0))):
            hdr = tmp / "off-hdr.npy"
            hdr.unlink(missing_ok=True)
            env = {k: v for k, v in os.environ.items() if not k.startswith("CS184_") or k == "CS184_NVRTC"}
            env.update(CS184_RENDERER=kind, CS184_SEED="1", CS184_HDR_OUTPUT=str(hdr), **{k: str(v) for k, v in {**more, **flag}.items()})
            p = subprocess.run([str(program), "-s", "400", "-a", "400", "0", "-l", "1", "-m", "12", "-r", "64", "64", *(["-e", s.as_posix()] if s else []),
                                "-c", Path(c).as_posix(), "-f", (tmp / "off.png").as_posix(), Path(scene).as_posix()],
                               cwd=tmp, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            assert p.returncode == 0 and "ms tracing" in p.stdout, (tag, p.stdout[-1500:])
            images.append(np.load(hdr))
        assert images[0].max() > 0 and all(np.array_equal(images[0], i) for i in images[1:]), tag
    print("off: bubble, petrol, coating, glass, films, barrel and RGB renders are bit-identical")


def errors():
    ball(tmp / "ball.dae")
    scene_files.camera(tmp / "ball.cam", np.array([0, 0, 4.]), np.zeros(3), 31, 8, 8)
    on = dict(CS184_POLARIZATION=1)
    go = lambda text, mode="spectral", **k: render("bad", tmp / "ball.dae", tmp / "ball.cam", 8, 40, mode=mode, fail=text, **k)
    for v in ("2", "yes", "1 ", "-1"):
        go("Invalid CS184_POLARIZATION setting", CS184_POLARIZATION=v)
    for v in ("180", "-1", "nan", "5x"):
        go("Invalid CS184_POLARIZER setting", CS184_POLARIZER=v, **on)
    for v in ("0", "1.1", "inf"):
        go("Invalid CS184_SKY_POLARIZATION setting", CS184_SKY_POLARIZATION=v, **on)
    for v in ("0,0,0", "1,2", "1,2,3,4", "a,b,c"):
        go("Invalid CS184_LIGHT_POLARIZER setting", CS184_LIGHT_POLARIZER=v, **on)
    for name, v in (("CS184_POLARIZER", 0), ("CS184_SKY_POLARIZATION", .5), ("CS184_LIGHT_POLARIZER", "1,0,0")):
        go(f"{name} requires CS184_POLARIZATION=1", **{name: v})
    go("CS184_SKY_POLARIZATION requires CS184_SUN", CS184_SKY_POLARIZATION=.5, **on)
    go("CS184_CHECK_ROUGH cannot be combined with CS184_POLARIZATION", CS184_CHECK_ROUGH=tmp / "c.csv", **on)
    go("CS184_POLARIZATION requires CS184_RENDERER=spectral", mode="cuda", **on)
    print("errors: bad settings are refused")


for name in names or ["bubble", "rough", "slab", "prism", "off", "errors"]:
    globals()[name]()
