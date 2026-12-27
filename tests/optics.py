"""Lens faces, interfaces and the roof prism binocular in the spectral renderer.

Run from the checkout root: python tests/optics.py EXE [group ...]
Groups: prism phase design (no renderer), slab lens silver barrel porro flat ed colour losses scatter housing errors. No name runs all of them at once.
"""
from concurrent.futures import ThreadPoolExecutor
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "tests"), str(root / "tools")]
import binocular as b
import binocular_scene as bs
import porro as pr
import scene_files
import transmission as tr

exe = Path(sys.argv[1]).resolve()
tmp = Path(tempfile.mkdtemp(prefix="optics"))
bands = bs.BANDS
# The renderer needs some ordinary scene. This speck sits far outside every view.
scene_files.collada(tmp / "speck.dae", [(np.array([(900., 900, -900), (901, 900, -900), (900, 901, -900), (900, 900, -901)]),
                                        np.array([(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]), (0, 0, 0), "")])


def render(tag, optics, eye, vfov=20., size=64, spp=400, depth=60, fail=False, mode="spectral", **settings):
    """Band radiance (rows from the top, columns, 40) looking along +z. optics: a file."""
    cam = tmp / f"{tag}.cam"
    eye = np.array(eye, float)
    scene_files.camera(cam, eye, eye + (0, 0, 1), vfov, size, size)
    env = {k: v for k, v in os.environ.items() if not k.startswith("CS184_") or k == "CS184_NVRTC"}
    env.update(CS184_RENDERER=mode, CS184_SEED="1", CS184_OPTICS=str(optics), CS184_SPECTRAL_OUTPUT=str(tmp / f"{tag}.npy"),
               **{k: str(v) for k, v in settings.items()})
    p = subprocess.run([str(exe), "-s", str(spp), "-a", str(spp), "0", "-l", "1", "-m", str(depth), "-r", str(size), str(size),
                        "-c", cam.as_posix(), "-f", (tmp / f"{tag}.png").as_posix(), (tmp / "speck.dae").as_posix()],
                       cwd=tmp, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if fail:
        assert p.returncode != 0, f"{tag}: accepted"
        return p.stdout
    assert p.returncode == 0 and "ms tracing" in p.stdout, f"{tag}: {p.stdout}"
    return np.load(tmp / f"{tag}.npy")


def pictures(tan, n=512):
    """White, and two ramps from 0 to 1 in x and y."""
    g = (np.arange(n) + .5) / n
    for name, v in (("white", np.ones((n, n))), ("x", np.tile(g, (n, 1))), ("y", np.tile(g[:, None], (1, n)))):
        bs.pfm(tmp / f"{name}-{tan}.pfm", np.repeat(v[..., None], 3, -1))


def looked_up(tag, write, tan, eye, **options):
    """Mean direction (tan x, tan y) in which each pixel sees the picture, and the white radiance."""
    pictures(tan)
    out = []
    for name in ("white", "x", "y"):
        path = tmp / f"{tag}-{name}.txt"
        write(path, f"{name}-{tan}.pfm")
        out.append(render(f"{tag}-{name}", path, eye, **options))
    white = np.maximum(out[0], 1e-12)
    return np.stack([(v / white * 2 - 1) * tan for v in out[1:]], -1), out[0]


def pixels(size, vfov):
    """Directions of pixel centres in the renderer. Looking along +z, the right hand side is -x."""
    t = math.tan(math.radians(vfov / 2))
    g = ((np.arange(size) + .5) / size * 2 - 1) * t
    x, y = np.meshgrid(-g, -g)
    d = np.stack([x, y, np.ones_like(x)], -1)
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def prism():
    """Straight through, turned by 180 degrees, known glass path, and no light lost at the total reflections."""
    p = b.Prism(**b.PRISM)
    o = np.array([[.5, 0, 0], [3, 0, 0], [-2, 4, 0], [2, -4, 0.]])
    r = b.Rays(o, np.repeat([[0, 0, 1.]], 4, 0), .55)
    p.trace(r)
    assert r.ok.all() and np.allclose(r.d, [0, 0, 1], atol=1e-12) and np.allclose(r.o[:, :2], -o[:, :2], atol=1e-9)
    length = (r.opl - p.z0 - p.gap) / b.index("bak4", .55)
    assert np.allclose(length, (5 + 3 * 2**.5) * p.a, atol=1e-6), length / p.a
    print("prism: straight through, turned 180 degrees, glass path 4.62 apertures")


def phase():
    """Textbook total reflection phase, equal halves with ideal mirrors, and the size of the roof effect."""
    n, um = b.index("bak4", .55), .55
    for deg in (41, 49.21, 60, 80):
        c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        rs, rp, _, _ = b.amplitudes(n, 1., [], np.array([c]), um)
        # Born and Wolf 1.5.4: tan((dp - ds) / 2) = cos sqrt(sin^2 - 1/n^2) / sin^2, up to the p axis used here.
        want = 2 * math.degrees(math.atan(c * math.sqrt(s * s - 1 / n**2) / s**2))
        got = b.phase_error((), um, np.array([c]))[0]
        assert abs(abs(rs[0]) - 1) < 1e-12 and abs(abs(rp[0]) - 1) < 1e-12
        assert min(abs(abs(got) - want), abs(abs(got) - (180 - want))) < 1e-9, (deg, got, want)
    worst = abs(b.phase_error(b.PHASE, np.linspace(.42, .68, 27))).max()
    assert worst < 6, worst
    f = {k: b.pupil_field(.55, 96, phase=v) for k, v in (("bare", ()), ("coated", b.PHASE))}
    # Energy is the same, only its placement changes.
    power = {k: (abs(v)**2).sum() for k, v in f.items()}
    assert abs(power["bare"] / power["coated"] - 1) < 1e-3, power
    peak = {k: b.point_spread(v).max() for k, v in f.items()}
    assert peak["bare"] < .5 * peak["coated"], peak
    print(f"phase: textbook values, coating within {worst:.1f} degrees from 420 to 680 nm, bare peak {peak['bare'] / peak['coated']:.2f} of coated")


def slab():
    """A tilted window: unpolarised loss and multiple reflections against the closed form."""
    for name, ar in (("bare", ()), ("coated", (("mgf2", 100.),))):
        tilt = math.radians(35)
        u, v, n = np.array([1., 0, 0]), np.array([0, math.cos(tilt), math.sin(tilt)]), np.array([0, -math.sin(tilt), math.cos(tilt)])

        def write(path, picture):
            o = bs.Optics(np.ones(3))
            o.index("bk7"), o.index("mgf2")
            o.surface("face", "air", "bk7", ar)
            for side in (-1, 1):
                q = np.array([0, 0, 20.]) + n * side
                o.polygon("face", [q + 40 * (i * u + j * v) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))], n * side)
            o.add("picture", picture, .6, .6)
            o.write(path)
        where, white = looked_up(f"slab-{name}", write, .6, (0, 0, 0), vfov=4, size=16, spp=40000)
        path = tmp / f"open-{name}.txt"
        o = bs.Optics(np.ones(3))
        o.add("picture", "white-0.6.pfm", .6, .6), o.write(path)
        clear = render(f"open-{name}", path, (0, 0, 0), vfov=4, size=16, spp=400)
        want = np.zeros(40)
        for k, um in enumerate(bands):
            rs, rp, _, _ = b.amplitudes(1., b.index("bk7", um), [(b.index(m, um), d) for m, d in ar], np.array([math.cos(tilt)]), um)
            r = (abs(rs[0])**2 + abs(rp[0])**2) / 2  # The renderer averages the polarisations at every face.
            want[k] = (1 - r) / (1 + r)
        got = white.mean((0, 1)) / clear.mean((0, 1))
        assert abs(got - want).max() < 4e-3 and abs((got - want).mean()) < 8e-4, (name, got - want)
        flat = pixels(16, 4)
        assert abs(where - (flat[..., :2] / flat[..., 2:])[:, :, None]).max() < 3e-3
        print(f"slab {name}: transmission {got.mean():.4f}, expected {want.mean():.4f}")


def lens():
    """The objective alone, pixel by pixel and band by band, against the double precision trace."""
    size, vfov, eye_z = 32, 12., 60.

    def write(path, picture):
        o = bs.Optics()
        for g in ("bk7", "f2", "mgf2"):
            o.index(g)
        o.add("diffuse", "black", 0.)
        bs.lens_group(o, b.OBJECTIVE, b.HALF_OBJECTIVE, "objective", b.MGF2, "black")
        o.add("picture", picture, .3, .3)
        o.write(path)
    where, _ = looked_up("lens", write, .3, bs.eye(eye_z), vfov=vfov, size=size, spp=16000, depth=4)  # No depth left for ghosts
    d = pixels(size, vfov).reshape(-1, 3)
    worst = 0
    for k in range(0, 40, 3):
        got = where[:, :, k].reshape(-1, 2)
        want, ok = backwards(d, bands[k], eye_z, (b.OBJECTIVE,))
        assert ok.all()
        worst = max(worst, abs(np.median(got - want, 0)).max(), np.percentile(abs(got - want), 90))
    assert worst < 2.5e-4, worst
    print(f"lens: directions agree within {worst:.1e} rad across 14 wavelengths")


def backwards(d, um, eye_z, groups):
    """Trace renderer directions from the eye out to the world in the barrel frame, mirrored so light runs along +z.

    Returns tan x and tan y in the renderer frame.
    """
    r = b.Rays(np.repeat([[0, 0, -eye_z]], len(d), 0), d * (-1, 1, 1), um)  # Barrel z is minus the travel here.
    for rows in groups:
        if isinstance(rows, b.Prism):
            rows.trace_back(r)
            continue
        glasses = ["air"] + [g for _, _, g in rows]
        for i in range(len(rows) - 1, -1, -1):
            z, radius, _ = rows[i]
            half = b.HALF_OBJECTIVE if rows is b.OBJECTIVE else b.HALF_EYEPIECE
            r.sphere(-z, -radius, half, glasses[i], polar=False)
    return r.d[:, :2] / r.d[:, 2:] * (-1, 1), r.ok


def silver():
    """A silvered glass block seen through its front face: two passes through the face and one mirror."""
    def write(path, picture):
        o = bs.Optics(np.ones(3))
        o.index("bk7"), o.index("silver")
        o.surface("face", "air", "bk7"), o.surface("back", "bk7", "silver")
        # The mirror looks up at 45 degrees from +z to +y, and a second one brings the view back to +z.
        for z0, y0, up in ((20., 0., 1), (20., 30., -1)):
            u, v = np.array([1., 0, 0]), np.array([0, .5**.5, .5**.5])
            m = np.array([0, y0, z0])
            n = np.array([0, .5**.5, -.5**.5]) * up
            square = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
            o.polygon("back", [m + 9 * (i * u + j * v) for i, j in square], n)
            o.polygon("face", [m + n * 1. + 9 * (i * u + j * v) for i, j in square], n)
        o.add("picture", picture, .3, .3)
        o.write(path)
    _, white = looked_up("silver", write, .3, (0, 0, 0), vfov=3, size=16, spp=20000)
    path = tmp / "open-silver.txt"
    o = bs.Optics(np.ones(3))
    o.add("picture", "white-0.3.pfm", .3, .3), o.write(path)
    clear = render("open-silver", path, (0, 0, 0), vfov=3, size=16, spp=400).mean((0, 1))
    want = np.zeros(40)
    c1 = math.cos(math.radians(45))
    for k, um in enumerate(bands):
        n = float(b.index("bk7", um))
        power = lambda *a: (lambda q: (abs(q[0][0])**2 + abs(q[1][0])**2) / 2)(b.amplitudes(*a))
        r = power(1., n, [], np.array([c1]), um)
        m = power(n, b.index("silver", um), [], np.array([math.sqrt(1 - (1 - c1**2) / n**2)]), um)
        want[k] = (r + (1 - r)**2 * m / (1 - r * m))**2
    got = white.mean((0, 1)) / clear
    # Neighbouring pixels leave through the block edges only outside this narrow view.
    assert abs(got - want).max() < .02 and abs((got - want).mean()) < 4e-3, (got - want).round(4)
    print(f"silver: two mirrors return {got.mean():.4f}, expected {want.mean():.4f}")


def check_barrel(tag, write, eye_pos, prism=None, depth=20, eyepiece=b.CLASSIC, objective=b.OBJECTIVE):
    """Shared barrel check: magnification, upright image, directions and brightness."""
    size, vfov = 32, 34.
    where, plain = looked_up(tag, write, .06, eye_pos, vfov=vfov, size=size, spp=8000, depth=depth)
    d = pixels(size, vfov).reshape(-1, 3)
    k = 16
    got = where[:, :, k].reshape(-1, 2)
    # Invert the forward trace: match apparent to real direction along rays through the eye point.
    real = np.linspace(-.05, .05, 41)
    apparent = np.array([forward(a, bands[k], prism=prism, eyepiece=eyepiece, objective=objective) for a in real])
    radius = np.hypot(d[:, 0], d[:, 1]) / d[:, 2]
    use = (radius < apparent.max() * .93) & (radius > .02)
    scale = np.interp(radius, apparent[apparent[:, 0].argsort()].ravel(), real[apparent[:, 0].argsort()])
    want = d[:, :2] / d[:, 2:] * (scale / radius)[:, None]
    error = np.linalg.norm(got - want, axis=1)[use]
    assert np.percentile(error, 95) < 4e-4 and np.median(error) < 1.5e-4, np.percentile(error, (50, 95, 100))
    path = tmp / f"open-{tag}.txt"
    o = bs.Optics()
    o.add("picture", "white-0.06.pfm", .06, .06), o.write(path)
    clear = render(f"open-{tag}", path, (0, 0, 0), vfov=2, size=16, spp=400).mean((0, 1))
    mid = slice(size // 2 - 4, size // 2 + 4)
    got = plain[mid, mid].mean((0, 1)) / clear
    ghosts = render(f"ghosts-{tag}", tmp / f"{tag}-white.txt", eye_pos, vfov=vfov, size=size, spp=8000)[mid, mid].mean((0, 1)) / clear - got
    want = []
    for um in bands:
        r = b.Rays([[2., 3., -5]], [[0, 0, 1.]], um)
        b.barrel(r, prism=prism, eyepiece=eyepiece, objective=objective)
        want.append((abs(r.P[0, :2, :2])**2).sum() / 2)
    want = np.array(want)
    assert abs(got - want).max() < .016 and abs((got - want).mean()) < .002, (got - want).round(4)
    print(f"{tag}: upright, directions within {np.percentile(error, 95):.1e} rad for 95% of pixels, "
          f"brightness {got.mean():.4f}, expected {want.mean():.4f}, ghosts add {ghosts.mean():.4f}")


def barrel():
    """The whole binocular: magnification, upright image, directions and brightness."""
    # 19 faces (6 eyepiece, 10 prism, 3 objective) and the picture: depth 20 leaves out all ghost reflections.
    write = lambda path, picture: bs.write(path, picture=picture, tan=(.06, .06))
    check_barrel("barrel", write, bs.eye(), depth=20)


def porro_check(n=32):
    """Geometry, total reflection and point spread of the Porro prism barrel (no renderer)."""
    p = pr.Porro()
    o = np.array([[.5, 0, 0], [3, 0, 0], [-2, 4, 0], [2, -4, 0.]])
    r = b.Rays(o, np.repeat([[0, 0, 1.]], 4, 0), .55)
    p.trace(r)
    assert r.ok.all() and np.allclose(r.d, [0, 0, 1], atol=1e-12) and np.allclose(r.o[:, :2], -o[:, :2], atol=1e-9)
    length = (r.opl - p.z0 - p.gap) / b.index("bak4", .55)
    assert np.allclose(length, 8 * p.a, atol=1e-6), length / p.a

    g = (np.arange(n) + .5) / n * 2 - 1
    x, y = np.meshgrid(g, g)
    use = (x * x + y * y <= 1).ravel()
    for glass in ("bak4", "bk7"):
        pg = pr.Porro(glass)
        for deg in ((0, 3) if glass == "bak4" else (3,)):
            d = np.array([0, math.sin(math.radians(deg)), math.cos(math.radians(deg))])
            pts = np.stack([x.ravel() * b.APERTURE, y.ravel() * b.APERTURE, 0 * x.ravel()], -1)[use] - d * 5
            for um in (.45, .55, .65):
                ro = b.Rays(pts, np.repeat(d[None], len(pts), 0), um)
                for z, rad, gl in b.OBJECTIVE:
                    ro.sphere(z, rad, b.HALF_OBJECTIVE, gl, (), polar=False)
                rp = b.Rays(ro.o, ro.d, um)
                rp.ok &= ro.ok
                pg.trace(rp, ar=(), polar=True)
                power = (abs(rp.P)**2).sum((1, 2)) / 2
                m = rp.ok
                if glass == "bak4":
                    _, _, ts, tp = b.amplitudes(1., b.index(glass, um), [], ro.d[m, 2], um)
                    want = ((abs(ts)**2 + abs(tp)**2) / 2)**4
                    assert abs(power[m] - want).max() < 1e-4, (deg, um, abs(power[m] - want).max())
                else:
                    assert power[m].min() < .5 * power[m].max(), (um, power[m].min(), power[m].max())

    fp = b.pupil_field(.55, 96, prism=pr.Porro())
    fr = b.pupil_field(.55, 96, phase=b.PHASE)
    pp, pf = b.point_spread(fp), b.point_spread(fr)
    ratio = pp.max() / (pf.max() * pp.sum() / pf.sum())
    assert ratio >= .98, ratio
    return ratio


def porro():
    """The Porro prism barrel: geometry, total reflection, point spread, directions and brightness."""
    ratio = porro_check()
    print(f"porro geometry: straight through, turned 180 degrees, glass path 8a, total reflection, peak ratio {ratio:.3f}")
    # 17 faces (6 eyepiece, 4 prism 2, 4 prism 1, 3 objective) and the picture: depth 18 leaves out all ghost reflections.
    p = pr.Porro()
    write = lambda path, picture: pr.write(path, picture=picture, tan=(.06, .06), prism=p)
    check_barrel("porro", write, pr.eye(p), prism=p, depth=18)


def flat():
    """The Porro barrel with the field-flattened eyepiece: directions and centre brightness."""
    p = pr.Porro()
    # 19 faces (6 eyepiece, 2 flattener, 8 Porro prism, 3 objective) and the picture: depth 20 leaves out ghosts.
    write = lambda path, picture: pr.write(path, picture=picture, tan=(.06, .06), prism=p, eyepiece=b.FLAT)
    check_barrel("flat", write, pr.eye(p, b.FLAT.eye), prism=p, depth=20, eyepiece=b.FLAT)


def ed():
    """The Porro barrel with ED_OBJECTIVE and FLAT_ED: directions and centre brightness."""
    p = pr.Porro()
    # 20 faces (6 eyepiece, 2 flattener, 8 Porro prism, 4 objective) and the picture: depth 21 leaves out ghosts.
    write = lambda path, picture: pr.write(path, picture=picture, tan=(.06, .06), prism=p, eyepiece=b.FLAT_ED, objective=b.ED_OBJECTIVE)
    check_barrel("ed", write, pr.eye(p, b.FLAT_ED.eye), prism=p, depth=21, eyepiece=b.FLAT_ED, objective=b.ED_OBJECTIVE)


def colour():
    """Axial colour (dioptres relative to 550 nm) and pincushion distortion ratio (no renderer)."""
    p = pr.Porro("bak4")
    ys = np.linspace(-b.APERTURE, b.APERTURE, 33)

    def axial_dioptres(um, ep, obj):
        o = np.stack([np.zeros_like(ys), ys, np.full_like(ys, -5.)], -1)
        r = b.Rays(o, np.repeat([[0., 0., 1.]], len(ys), 0), um)
        b.barrel(r, polar=False, prism=p, eyepiece=ep, objective=obj)
        use = r.ok
        h = r.o[use, 1]
        ang = r.d[use, 1] / r.d[use, 2]
        return float((h * ang).sum() / (h * h).sum()) * 1000.0

    def mag_ratio(ep, obj):
        a0, a3 = math.tan(math.radians(.1)), math.tan(math.radians(3.))
        m0 = forward(a0, .55, prism=p, eyepiece=ep, objective=obj)[0] / a0
        m3 = forward(a3, .55, prism=p, eyepiece=ep, objective=obj)[0] / a3
        return m3 / m0

    sets = (
        ("CLASSIC", b.CLASSIC, b.OBJECTIVE, None, None, 1.112),
        ("CONTROL", b.CONTROL, b.OBJECTIVE, 1.02, None, 1.123),
        ("FLAT", b.FLAT, b.OBJECTIVE, 1.17, 1.78, .995),
        ("ED", b.FLAT_ED, b.ED_OBJECTIVE, -.02, .05, .984),
    )
    parts = []
    for name, ep, obj, ref44, ref42, ref_mag in sets:
        d55 = axial_dioptres(.55, ep, obj)
        d44 = axial_dioptres(.44, ep, obj) - d55
        d42 = axial_dioptres(.42, ep, obj) - d55
        mr = mag_ratio(ep, obj)
        if ref44 is not None:
            assert abs(d44 - ref44) < .08, (name, .44, d44, ref44)
        if ref42 is not None:
            assert abs(d42 - ref42) < .08, (name, .42, d42, ref42)
        assert abs(mr - ref_mag) < .006, (name, mr, ref_mag)
        parts.append(f"{name} ({d42:+.2f}/{d44:+.2f} D, {mr:.3f})")
    print("colour: " + ", ".join(parts))


def losses():
    """Bulk glass absorption, zero-k equivalence to barrel(), factor product, dielectric mirror and rejection."""
    saved = tr.extinction
    try:
        tr.extinction = lambda name, um: 0.0
        for um in (.42, .55, .68):
            g = (np.arange(16) + .5) / 16 * 2 - 1
            x, y = np.meshgrid(g, g)
            inside = (x * x + y * y <= 1).ravel()
            o = np.stack([x.ravel()[inside] * b.APERTURE, y.ravel()[inside] * b.APERTURE, np.full(inside.sum(), -5.)], -1)
            r = b.Rays(o, np.repeat([[0., 0., 1.]], len(o), 0), um)
            b.barrel(r, ar=b.MGF2, polar=True, prism=pr.Porro(), eyepiece=b.CLASSIC)
            want = float(((abs(r.P[r.ok, :2, :2])**2).sum((1, 2)) / 2).mean())
            total, surf, glass = tr.transmission(um, pr.Porro(), b.CLASSIC, b.MGF2)
            assert abs(total - want) < 1e-12 and abs(glass - 1.0) < 1e-12, (um, total, want, glass)
    finally:
        tr.extinction = saved

    t400 = math.exp(-4 * math.pi * tr.extinction("bak4", .40) * 106.3 / (.40 * 1e-3))
    t550 = math.exp(-4 * math.pi * tr.extinction("bak4", .55) * 106.3 / (.55 * 1e-3))
    assert abs(t400 - .918) < .002, t400
    assert abs(t550 - .983) < .002, t550

    for um in (.40, .50, .55, .65, .70):
        total, surf, glass = tr.transmission(um, pr.Porro(), b.FLAT, tr.BROADBAND)
        assert abs(total - surf * glass) < 1e-15, (um, total, surf, glass)

    ums = np.linspace(.40, .70, 61)
    refl = []
    c = math.cos(math.radians(22.5))
    for um in ums:
        n0 = b.index("bak4", um)
        rs, rp, _, _ = b.amplitudes(n0, 1., [(b.index(m, um), d) for m, d in tr.DIELECTRIC], np.array([c]), um)
        refl.append((abs(rs[0])**2 + abs(rp[0])**2) / 2)
    mean_r = float(np.mean(refl))
    assert abs(mean_r - .9986) < .001, mean_r

    try:
        bs.prism_pair(bs.Optics(), b.Prism(mirror_layers=tr.DIELECTRIC, **b.PRISM), b.MGF2)
    except ValueError:
        pass
    else:
        raise AssertionError("prism_pair accepted mirror_layers")

    print(f"losses: k=0 matches barrel to 1e-12, 106.3 mm BaK4 {t400:.3f} (400 nm) / {t550:.3f} (550 nm), "
          f"dielectric mirror mean {mean_r:.4f}, mirror_layers rejected")


def forward(a, um, prism=None, eyepiece=b.CLASSIC, objective=b.OBJECTIVE):
    """Apparent direction (tan) of a point at tan a, for a ray through the middle of the exit pupil. Upright is positive."""
    lo, hi = -6., 6.
    s = sign(um, prism=prism, eyepiece=eyepiece, objective=objective)
    for _ in range(50):
        h = (lo + hi) / 2
        r = b.Rays([[.01, h - 5 * a, -5.]], [np.array([0, a, 1]) / math.hypot(a, 1)], um)
        b.barrel(r, polar=False, prism=prism, eyepiece=eyepiece, objective=objective)
        # The exit pupil image of the entrance pupil is turned and shrunk or upright and shrunk; find its sign once.
        if (r.o[0, 1] > 0) == (s > 0):
            hi = h
        else:
            lo = h
    return r.d[0, 1] / r.d[0, 2],


def sign(um, prism=None, eyepiece=b.CLASSIC, objective=b.OBJECTIVE, cache={}):
    key = (um, id(prism), eyepiece, objective)
    if key not in cache:
        r = b.Rays([[.01, 1., -5.]], [[0, 0, 1.]], um)
        b.barrel(r, polar=False, prism=prism, eyepiece=eyepiece, objective=objective)
        cache[key] = r.o[0, 1]
    return cache[key]


def scatter():
    """Haze on a pane and uniform mist in a slab: straight light, scattering angles and energy, against closed forms."""
    n, tan, theta = 1024, .4, .2
    g = ((np.arange(n) + .5) / n * 2 - 1) * tan
    disc = (np.hypot(*np.meshgrid(g, g)) < math.tan(theta)).astype(float)
    for name, v in (("disc", disc), ("ones", np.ones((8, 8))), ("dot", (np.hypot(*np.meshgrid(g, g)) < .06).astype(float))):
        bs.pfm(tmp / f"{name}.pfm", np.repeat(v[..., None], 3, -1))
    w = np.linspace(.01, .05, 65)  # Every scattered ray turns by at least 8 degrees.
    straight, sigma = np.linspace(.1, .9, 40), np.linspace(.01, .2, 40)
    words = lambda first: " ".join(f"{v:.9g}" for v in [*first, *np.tile(w, 40)])
    pane = f"haze h {words(straight)}\ntri h -9 -9 5 9 -9 5 0 18 5\n"
    slab = f"mist 5 15 {words(sigma)}\n"
    seen = {}
    for name, body in (("open", ""), ("haze", pane), ("mist", slab)):
        for target, t in (("dot", tan), ("disc", tan), ("ones", 60.)):
            path = tmp / f"scatter-{name}-{target}.txt"
            path.write_text(f"{body}picture {target}.pfm {t} {t}\n")
            seen[name, target] = render(path.stem, path, (0, 0, 0), vfov=.5, size=16, spp=40000).mean((0, 1))
    share = lambda name, target: seen[name, target] / seen["open", target]
    inside = np.interp(1 - math.cos(theta), w, np.linspace(0, 1, 65))
    depth = np.exp(-10 * sigma)
    worst = [abs(share("haze", "dot") - straight).max(), abs(share("haze", "disc") - straight - (1 - straight) * inside).max(),
             abs(share("mist", "dot") - depth)[sigma < .03].max()]
    assert max(worst) < .012, worst
    # A path that scatters twice can return to the middle, so dense mist may only be brighter than the straight light.
    assert (share("mist", "dot") - depth > -.012).all()
    for name in ("haze", "mist"):
        assert abs(share(name, "ones") - 1).max() < .012, (name, share(name, "ones"))
    print(f"scatter: straight light and angles within {max(worst):.4f}, no energy lost")


def housing():
    """Gas and droplet formulas against published values, and light lost to dew in the whole barrel."""
    import housing_air as ha
    # Peck and Khanna 1966: nitrogen at 0 C, 546.2 nm. Bohren and Huffman: Q = 2.8820 for x = 10, m = 1.5.
    assert abs(ha.refractivity(.5462, 0, 101325, gas="nitrogen") - 2.991e-4) < 2e-7
    assert abs(ha.mie(10, 1.5, np.ones(1))[0] - 2.8820) < 1e-4
    assert abs(ha.Fill(20, .6).dew_point() - 12) < .6  # 12.0 at constant pressure, slightly lower in a sealed volume
    for film in (.01, .1, 1.):
        a, share = ha.droplets(film)
        assert abs(share * a * ha.cap_shape(ha.CONTACT)[0] / film - 1) < 1e-9
    # Stripes much finer than the scattering angles, even as seen through the eyepiece: only straight light keeps them.
    n = 1200
    stripes = np.tile((np.arange(n) // 40 % 2) * 1., (n, 1))
    bs.pfm(tmp / "stripes.pfm", np.repeat(stripes[..., None], 3, -1))
    p = pr.Porro()
    got = {}
    for name, film in (("clear", 0.), ("dew", .1), ("everywhere", .02)):
        ha.write(tmp / f"housing-{name}.txt", film, name == "everywhere", picture="stripes.pfm", tan=(.06, .06), prism=p)
        v = render(f"housing-{name}", tmp / f"housing-{name}.txt", pr.eye(p), vfov=10, size=32, spp=16000, depth=60)
        got[name] = v - v.mean((0, 1))
    error = []
    for name, film, faces in (("dew", .1, 2), ("everywhere", .02, ha.FACES)):
        want = np.array([ha.dew(*ha.droplets(film), um)[0] for um in bands])**faces
        error.append((got[name] * got["clear"]).sum((0, 1)) / (got["clear"]**2).sum((0, 1)) - want)
    error = np.array(error)
    assert abs(error).max() < .02, error.round(3)
    print(f"housing: contrast of fine stripes through two and eight dewy faces within {abs(error).max():.4f} of the calculated straight light")


def errors():
    good = ["index a " + " ".join(["1"] * 40), "index g " + " ".join(["1.5"] * 40), "metal m " + " ".join(["0.1"] * 40 + ["3"] * 40),
            "surface s a g", "cap s 0 0 5 5 0 0 1 2", "tri s 0 0 0 1 0 0 0 1 0"]
    bad = {"word": "prism 1", "short": "index b 1 1", "low": "index b " + " ".join(["0.5"] * 40), "nan": "index b " + " ".join(["nan"] * 40),
           "twice": good[0], "unknown": "surface t a q", "front": "surface t m g", "coat": "surface t a m g 100", "odd": "surface t a g g",
           "nine": "surface t a g" + " g 10" * 9, "thick": "surface t a g g 2000", "dark": "diffuse d 1.5", "axis": "cap s 0 0 5 5 0 0 0 2",
           "wide": "cap s 0 0 5 5 0 0 1 6", "ball": "cap s 0 0 5 -5 0 0 1 2", "flat": "tri s 0 0 0 1 0 0 2 0 0", "tail": "tri s 0 0 0 1 0 0 0 1 0 7",
           "text": "diffuse d 0.5x", "file": "picture nothere.pfm 0.1 0.1", "layer": "surface t a g m 50",
           "haze_short": "haze h " + " ".join(["0.5"] * 40 + ["0"] * 10),
           "haze_dec": "haze h " + " ".join(["0.5"] * 40 + ["1", "0.5"] + ["0.5"] * 2598),
           "haze_high": "haze h " + " ".join(["1.5"] * 40 + ["0"] * 2600),
           "haze_twice": "haze s " + " ".join(["0.5"] * 40 + ["0"] * 2600),
           "mist_z": "mist 5 5 " + " ".join(["0.1"] * 40 + ["0"] * 2600),
           "mist_neg": "mist 0 5 " + " ".join(["-0.1"] * 40 + ["0"] * 2600)}
    ok = tmp / "ok.txt"
    ok.write_text("# fine\n\n" + "\n".join(good) + "\n")
    render("ok", ok, (0, 0, -3), size=8, spp=40)

    def one(item):
        path = tmp / f"bad-{item[0]}.txt"
        path.write_text("\n".join(good + [item[1]]) + "\n")
        text = render("bad" + item[0], path, (0, 0, -3), size=8, spp=40, fail=True)
        assert f"{path.name}:{len(good) + 1}:" in text, (item[0], text[-400:])
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(one, bad.items()))
    assert "CS184_OPTICS" in render("rgb", ok, (0, 0, -3), size=8, spp=40, fail=True, mode="cuda")
    for value in ("0", "0.6", "nan", "0.3x"):
        assert "CS184_OPTICS_SPLIT" in render("split", ok, (0, 0, -3), size=8, spp=40, fail=True, CS184_OPTICS_SPLIT=value)
    print(f"errors: {len(bad)} bad files and 5 bad settings rejected")


if __name__ == "__main__":
    names = sys.argv[2:] or ["prism", "phase", "slab", "lens", "silver", "barrel", "porro", "flat", "ed", "colour", "losses", "scatter", "housing", "errors"]
    failed = False
    with ThreadPoolExecutor(4) as pool:
        for name, job in [(n, pool.submit(globals()[n])) for n in names]:
            try:
                job.result()
            except Exception as e:
                failed = True
                print(f"{name} FAILED: {type(e).__name__}: {str(e)[:1500]}")
    sys.exit(failed)
