"""Rough thin films, metal leaf and rough metals: optics, sampling and transport.

Run from the checkout root: python tests/rough_film.py EXE [group ...]
Groups: optics phase coating tint sampling match mis spill errors cpu. No group runs all of them.
Reference reflectances come from a separate double precision matrix method here.
"""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from generate_dielectrics import dielectrics
from generate_liquids import bands, liquids
from generate_metals import resampled
import scene_files

exe = Path(sys.argv[1]).resolve()
root = Path(__file__).resolve().parents[1]
tmp = Path(tempfile.mkdtemp(prefix="rough_"))
base = (root / "dae/sky/CBspheres_microfacet_al_ag.dae").read_text()
# In the Cornell boxes the light source is 0.6 x 0.8 but the visible lamp is 0.8 x 0.6.
# Give both the same shape, or reflections of the two cannot agree.
turned = ('>0.6 0 0 0 0 0.8 0 0 0 0 1 1.49', '>0.8 0 0 0 0 0.6 0 0.004315853 0 0 1 1.49')
assert turned[0] in base
base = base.replace(*turned)
# Two spheres of radius 0.3 fill the frame. The renderer's own camera depends on the image size.
cam = tmp / "spheres.cam"
cam.write_text("28 28 1 0.01 100\n0 0.45 0 0 0 0\n1.4 0 3 0.01 100\n1 0 0 0 1 0 0 0 1\n512 512 837.3\n3 0\n")
KEEP = ("CS184_NVRTC", "CS184_ROUGH_SPLIT")  # Set the second to run every group with even splitting.
lam = 385. + 10 * np.arange(40)
metals = resampled()


def film(alpha, nm, layer="<film_ior>1.33</film_ior>", under="", swing=0):
    return (f"<rough_film><alpha>{alpha}</alpha><thickness_nm>{nm}</thickness_nm>"
            f"<thickness_swing_nm>{swing}</thickness_swing_nm>{layer}{under}</rough_film>")


def constant(part, value):
    kind = "ior" if isinstance(value, (int, float)) else "liquid" if value in liquids else "dielectric" if value in dielectrics else "metal"
    return f"<{part}_{kind}>{value}</{part}_{kind}>"


def coated(alpha, layers, under):
    """Several layers, listed from the air inwards as (material, nm)."""
    return (f"<rough_film><alpha>{alpha}</alpha>" + "".join(f'<coating_layer nm="{d}">{m}</coating_layer>' for m, d in layers)
            + under + "</rough_film>")


def metal(name):
    return constant("film", name)


def on(index):
    return constant("substrate", index)


GLASS = ("<glass><transmittance>1 1 1</transmittance><reflectance>1 1 1</reflectance>"
         "<roughness>0</roughness><ior>1.5</ior></glass>")
THIN = "<thinfilm><ior>1.33</ior><thickness_nm>400</thickness_nm></thinfilm>"


def scene(name, left, right, black=False):
    """The Cornell box with these two materials on its spheres."""
    blocks = iter((left, right))
    text, n = re.subn(r"<microfacet>.*?</microfacet>", lambda _: next(blocks), base, flags=re.S)
    assert n == 2
    if black:
        text = re.sub(r'(<color sid="diffuse">)[^<]*', r"\g<1>0 0 0 1", text)
    path = tmp / f"{name}.dae"
    path.write_text(text)
    return path


def render(path, tag, mode="spectral", spp=400, size=96, depth=6, extra=(), cube=True, fail=False, light=2, **settings):
    env = {k: v for k, v in os.environ.items() if not k.startswith("CS184_") or k in KEEP}
    env.update(CS184_RENDERER=mode, **{k: str(v) for k, v in settings.items()})
    if cube and mode == "spectral":
        env["CS184_SPECTRAL_OUTPUT"] = str(tmp / f"{tag}.npy")
    p = subprocess.run([str(exe), "-s", str(spp), "-a", str(spp), "0", "-l", str(light), "-m", str(depth),
                        "-r", str(size), str(size), *extra, "-c", cam.as_posix(), "-f", (tmp / f"{tag}.png").as_posix(), str(path)],
                       cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=600)
    if fail:
        assert p.returncode, f"{tag} should have been rejected\n{p.stdout}"
        return p.stdout
    assert p.returncode == 0 and (mode == "cpu" or "ms tracing" in p.stdout), f"{tag} exit {p.returncode}\n{p.stdout}"
    if cube and mode == "spectral":
        return np.load(tmp / f"{tag}.npy").astype(float)
    return np.asarray(Image.open(tmp / f"{tag}.png").convert("RGB"), float)


def multilayer(n0, layers, n2, c):
    """R, T of ambient/layers/substrate by the characteristic matrix. Layers are (complex n, nm) in the order met."""
    kx = n0 * np.sqrt(1 - c * c)

    def normal(n):
        q = np.sqrt(np.asarray(n, complex)**2 - kx**2 + 0j)
        return np.where(q.imag < 0, -q, q)
    R = T = 0
    for tilt in (lambda n, q: q, lambda n, q: n**2 / q):
        y0, y2 = tilt(n0, n0 * c + 0j), tilt(np.asarray(n2, complex), normal(n2))
        B, C = np.ones(40, complex), y2 * np.ones(40)
        for n, d in reversed(layers):
            n = np.asarray(n, complex)
            delta, y = 2 * np.pi * normal(n) * d / lam, tilt(n, normal(n))
            B, C = np.cos(delta) * B - 1j / y * np.sin(delta) * C, np.cos(delta) * C - 1j * y * np.sin(delta) * B
        R = R + .5 * abs((y0 * B - C) / (y0 * B + C))**2
        T = T + .5 * 4 * y0.real * y2.real / abs(y0 * B + C)**2
    return R, T


def matrix_stack(n0, n1, n2, c, d):
    return multilayer(n0, [(n1, d)], n2, c)


def nk(kind):
    if isinstance(kind, (int, float)):
        return np.full(40, kind + 0j)
    if kind in dielectrics:
        return dielectrics[kind](bands) + 0j
    return liquids[kind](bands) + 0j if kind in liquids else metals[kind][0] + 1j * metals[kind][1]


# Green seen straight on, wine red when tilted. See tests/comparison/ar_coating.py.
GREEN = [("silica", 107), ("tantala", 30), ("silica", 42), ("tantala", 21)]
# name, alpha, thickness, layer, substrate. A coating has a list of layers and no thickness.
STACKS = [("soap", .3, 400, 1.33, 1), ("coated", .2, 300, 2.2, 1.5),
          ("goldleaf", .3, 20, "gold", 1), ("silverglass", .25, 15, "silver", 1.5),
          ("titania", .3, 60, 2.4, "titanium"), ("thickgold", .5, 2000, "gold", 1.5),
          ("bareglass", .4, 0, 1.33, 1.5), ("aluminium", 1., 0, 1.33, "aluminium"),
          ("copperleaf", .05, 12, "copper", 1), ("smoothglass", .01, 100, 1.38, 1.5),
          ("petrol", .2, 400, "petrol", "water"), ("lowfilm", .3, 100, 1.25, "water"),
          ("quarter", .3, None, [("mgf2", 100)], "bk7"), ("single", .3, 100, "mgf2", "bk7"),
          ("green", .2, None, GREEN, "bk7"),
          ("broad", .001, None, [("mgf2", 98), ("tantala", 125), ("alumina", 80)], "bk7"),
          ("eight", .3, None, [(1.38, 1000), (2.3, 60), (1, 200), (1.7, 0), (2.1, 400), (1.45, 90), (5, 7), (1.46, 333)], 1.8),
          ("wetcoat", .4, None, [("tantala", 40), (1.2, 150)], "water")]
_rows = {}


def material(spec):
    _, alpha, thick, layer, under = spec
    return coated(alpha, layer, on(under)) if thick is None else film(alpha, thick, constant("film", layer), on(under))


def expected(spec, c, inside=False):
    _, _, thick, layer, under = spec
    layers = [(nk(m), d) for m, d in (layer if thick is None else [(layer, thick)])]
    if inside:
        return multilayer(nk(under).real, layers[::-1], nk(1), c)
    return multilayer(1, layers, nk(under), c)


def check_rows():
    if _rows:
        return _rows

    def job(i):
        pair = STACKS[i:i + 2]
        texts = [material(spec) for spec in pair]
        path = scene(f"stack{i}", *texts)
        listing = render(path, f"list{i}", spp=40, size=16, cube=False, CS184_CHECK_ROUGH=tmp / f"c{i}.csv")
        rows = [r.split(",") for r in (tmp / f"c{i}.csv").read_text().splitlines()]
        S = np.array([r[1:] for r in rows if r[0] == "S" and r[1] != "material" and not r[0].startswith("#")], float)
        L = np.array([r[1:] for r in rows if r[0] == "L" and r[1] != "material" and not r[0].startswith("#")], float)
        ids = sorted(set(S[:, 0]))
        assert len(ids) == 2, ids
        # The export order follows the tree, so match by the optics themselves.
        def error(m, spec):
            s = S[(S[:, 0] == m) & (S[:, 1] == 0) & (abs(S[:, 2] - 1) < 1e-4)]
            R, T = expected(spec, 1.)
            return abs(s[:, 4] - R).max()
        order = ids if error(ids[0], pair[0]) < error(ids[0], pair[1]) else ids[::-1]
        return {spec[0]: (spec, S[S[:, 0] == m][:, 1:], L[L[:, 0] == m][:, 1:]) for m, spec in zip(order, pair)}
    with ThreadPoolExecutor(6) as pool:
        for part in pool.map(job, range(0, len(STACKS), 2)):
            _rows.update(part)
    return _rows


def optics():
    worst = 0
    for name, (spec, S, _) in check_rows().items():
        _, _, _, layer, under = spec
        solid = under != 1 and isinstance(under, float) or under in liquids or under in dielectrics
        assert set(S[:, 0]) == ({0, 1} if solid else {0}), name
        for side in sorted(set(S[:, 0])):
            for c in sorted(set(S[:, 1])):
                got = S[(S[:, 0] == side) & (S[:, 1] == c)]
                assert np.array_equal(got[:, 2], np.arange(40)), name
                R, T = expected(spec, min(c, 1 - 1e-12), side == 1)
                if under in metals:
                    T = 0 * T
                err = max(abs(got[:, 3] - R).max(), abs(got[:, 4] - T).max())
                assert err < 2e-4, f"{name} side {side} cos {c}: {err}"
                assert (got[:, 3] + got[:, 4]).max() <= 1 + 1e-6
                if (isinstance(layer, list) or layer not in metals) and under not in metals:
                    assert abs(got[:, 3] + got[:, 4] - 1).max() < 1e-4, f"{name} absorbs without k"
                worst = max(worst, err)
    # Gold leaf lets green through more than red. That is why it looks green against a light.
    _, S, _ = check_rows()["goldleaf"]
    s = S[abs(S[:, 1] - 1) < 1e-4]
    assert s[16, 4] > 1.5 * s[28, 4] and s[28, 3] > s[8, 3]
    print(f"optics: {len(STACKS)} stacks match the matrix method, worst error {worst:.1e}")


def phase():
    """Where the half-wave shifts happen, seen in the renderer's own numbers at normal incidence."""
    def head_on(name):
        _, S, _ = check_rows()[name]
        return S[(S[:, 0] == 0) & (abs(S[:, 1] - 1) < 1e-4)][:, 3]
    bare = matrix_stack(1, nk(1.33), nk("water"), 1., 0)[0]
    n, water = nk("petrol").real, nk("water").real
    assert (n > water).all()
    # One shift, as in a soap film: R = bare water when the optical path is a whole wave.
    path = 2 * n * 400 / lam
    got = head_on("petrol")
    assert (got > bare * .999).all(), "a petrol film must never be darker than bare water"
    bright = ((n**2 - water) / (n**2 + water))**2
    whole, half = abs(path - 2).argmin(), abs(path - 2.5).argmin()
    assert abs(got[whole] / bare[whole] - 1) < .02 and abs(got[half] / bright[half] - 1) < .02
    # Two shifts, index below water: the film only darkens the surface.
    assert (head_on("lowfilm") < bare * 1.001).all()
    print(f"phase: petrol {got.min():.4f} to {got.max():.4f}, bare water {bare.mean():.4f}, "
          f"index 1.25 film {head_on('lowfilm').min():.4f} to {head_on('lowfilm').max():.4f}")


def coating():
    """The tint of a coating, from the renderer's own numbers, and one layer both ways."""
    def curve(name, c):
        _, S, _ = check_rows()[name]
        return S[(S[:, 0] == 0) & (abs(S[:, 1] - c) < 1e-4)][:, 3]
    a, b = (check_rows()[k][1] for k in ("quarter", "single"))
    assert abs(a - b).max() < 2e-5, "one coating layer must equal the single film"
    bare = matrix_stack(1, nk(1), nk("bk7"), 1., 0)[0]
    blue, mid, red = (slice(*np.searchsorted(lam, r)) for r in ((420, 460), (510, 560), (620, 680)))
    head, tilted = curve("green", 1.), curve("green", .6)
    assert head[mid].mean() > 2 * max(head[blue].mean(), head[red].mean()), "green head on"
    assert tilted[red].mean() > 1.3 * tilted[mid].mean(), "red when tilted"
    assert head[mid].max() < .3 * bare[mid].min() and curve("broad", 1.)[mid].max() < .02 * bare[mid].min()
    print(f"coating: four layers reflect {head[blue].mean():.2%} blue, {head[mid].mean():.2%} green, {head[red].mean():.2%} red head on, "
          f"{tilted[blue].mean():.2%}, {tilted[mid].mean():.2%}, {tilted[red].mean():.2%} at 53 degrees, bare glass {bare[mid].mean():.2%}")


def spill():
    """Every pixel of a slick seen from above under an even white sky and over blackness, against theory."""
    size, high, radius, centre, peak = 48, 2., .7, (.1, -.15), 900.
    exr, camera = tmp / "white.exr", tmp / "above.cam"
    scene_files.exr(exr, np.repeat([1., 0.], 8)[:, None, None] * np.ones((16, 16, 3)))
    eye, fov = (.5, high, .3), 50
    scene_files.camera(camera, eye, (0, 0, 0), fov, size, size)
    where = f"<spill_center>{centre[0]} {centre[1]}</spill_center><spill_radius>{radius}</spill_radius>"
    points, faces = scene_files.grid(8, 2, lambda x, z: 0 * x)
    out = {}
    for tag, layer, extra in (("petrol", "petrol", ""), ("bare", "petrol", None), ("swirl", "petrol", "<spill_swirl>0.6</spill_swirl>")):
        path = tmp / f"spill{tag}.dae"
        stuff = film(.001, 0 if extra is None else peak, metal(layer), on("water") + where + (extra or ""))
        scene_files.collada(path, [(points, faces, (0, 0, 0), stuff)])
        args = ["-s", "100000", "-a", "100000", "0", "-l", "1", "-m", "4", "-r", str(size), str(size), "-e", exr.as_posix(),
                "-c", camera.as_posix(), "-f", (tmp / f"spill{tag}.png").as_posix(), str(path)]
        env = {k: v for k, v in os.environ.items() if not k.startswith("CS184_") or k in KEEP}
        env.update(CS184_RENDERER="spectral", CS184_SPECTRAL_OUTPUT=str(tmp / f"spill{tag}.npy"))
        p = subprocess.run([str(exe), *args], cwd=tmp, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert p.returncode == 0 and "ms tracing" in p.stdout, p.stdout
        out[tag] = np.load(tmp / f"spill{tag}.npy").astype(float)
    # Average theory over 8 x 8 points in each pixel, as the renderer's samples do.
    m, k = scene_files.axes(eye, (0, 0, 0)), 8
    s = ((np.arange(size * k) + .5) / (size * k) * 2 - 1) * np.tan(np.radians(fov / 2))
    u, v = np.meshgrid(s, s)
    d = u[..., None] * m[0] + v[..., None] * m[1] - m[2]
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    hit = np.array(eye) - d * (eye[1] / d[..., 1:2])
    rho2 = ((hit[..., 0] - centre[0])**2 + (hit[..., 2] - centre[1])**2) / radius**2
    thick = peak * np.maximum(0, 1 - rho2)
    def theory(h):
        R, _ = matrix_stack(1, nk("petrol"), nk("water"), -d[..., 1:2], h[..., None])
        return R.reshape(size, k, size, k, 40).mean((1, 3))
    want, bare = theory(thick), theory(0 * thick)
    fit = [np.sqrt(np.mean((image - want)**2)) for image in (out["petrol"], out["petrol"][::-1])]
    flip = fit[1] < fit[0]
    got = {t: a[::-1] if flip else a for t, a in out.items()}
    # Each sample reflects or not, so noise per band is about sqrt(R / 2500). Blocks of 16 pixels divide it by 4.
    block = lambda a: a.reshape(12, 4, 12, 4, 40).mean((1, 3))
    error, change = block(got["petrol"] - want), block(want - bare)
    slope = (error * change).sum() / (change**2).sum()
    print(f"spill: rms error {np.sqrt((error**2).mean()):.5f}, rms film signal {np.sqrt((change**2).mean()):.5f}, "
          f"signal scale error {slope:+.3%}, bare water {out['bare'].mean() / bare.mean() - 1:+.3%}")
    assert abs(slope) < .03 and abs(got["petrol"].mean() / want.mean() - 1) < .01 and abs(out["bare"].mean() / bare.mean() - 1) < .01
    assert np.sqrt((error**2).mean()) < .15 * np.sqrt((change**2).mean())
    change = abs(got["swirl"] - got["petrol"]).mean()
    assert change > abs(got["petrol"] - want).mean() and got["swirl"].mean() > got["bare"].mean()


def tint():
    """A coated plane under an even white sky, straight on and tilted: the rendered spectrum against theory."""
    size, exr = 32, tmp / "even.exr"
    scene_files.exr(exr, np.repeat([1., 0.], 8)[:, None, None] * np.ones((16, 16, 3)))
    points, faces = scene_files.grid(16, 8, lambda x, z: 0 * x)
    path = tmp / "tint.dae"
    scene_files.collada(path, [(points, faces, (0, 0, 0), coated(.001, GREEN, on("bk7")))])

    def one(angle):
        a, tag = np.radians(angle), f"tint{angle}"
        eye, up = (0, 2 * np.cos(a), 2 * np.sin(a)), (0, np.sin(a), -np.cos(a))
        scene_files.camera(tmp / f"{tag}.cam", eye, (0, 0, 0), 10, size, size, up)
        env = {k: v for k, v in os.environ.items() if not k.startswith("CS184_") or k in KEEP}
        env.update(CS184_RENDERER="spectral", CS184_SPECTRAL_OUTPUT=str(tmp / f"{tag}.npy"))
        p = subprocess.run([str(exe), "-s", "100000", "-a", "100000", "0", "-l", "1", "-m", "4", "-r", str(size), str(size), "-e", exr.as_posix(),
                            "-c", (tmp / f"{tag}.cam").as_posix(), "-f", (tmp / f"{tag}.png").as_posix(), str(path)],
                           cwd=tmp, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert p.returncode == 0 and "ms tracing" in p.stdout, p.stdout
        got = np.load(tmp / f"{tag}.npy").astype(float).mean((0, 1))
        m = scene_files.axes(eye, (0, 0, 0), up)
        s = ((np.arange(size) + .5) / size * 2 - 1) * np.tan(np.radians(5))
        u, v = np.meshgrid(s, s)
        d = u[..., None] * m[0] + v[..., None] * m[1] - m[2]
        cos = -(d / np.linalg.norm(d, axis=-1, keepdims=True))[..., 1].ravel()
        want = np.mean([multilayer(1, [(nk(k), nm) for k, nm in GREEN], nk("bk7"), c)[0] for c in cos], 0)
        # Each band gets about 2500 samples in each of 1024 pixels, and a fraction R of them reflect.
        noise = np.sqrt(want / (2500 * size * size))
        print(f"  tint {angle}: mean {got.mean():.5f} against {want.mean():.5f}, bands at {np.sqrt((((got - want) / noise)**2).mean()):.2f} sigma")
        assert abs(got.mean() / want.mean() - 1) < .01 and abs(got - want).max() < 6 * noise.max() + .01 * want.max()
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(one, (0, 55)))
    print("tint: a rendered coated plane has the predicted spectrum at 0 and 55 degrees")


def sampling():
    worst = dict(pdf=0, value=0, ratio=0)
    for name, (spec, _, L) in check_rows().items():
        for row in L:
            side, c, band, pR, pT, pS, mR, mT, mS, iR, iT, vR, vT, ratio = row
            where = f"{name} side {side:.0f} cos {c} band {band:.0f}"
            under = 1 if spec[4] in metals else nk(spec[4])[int(band)].real
            scale = under**2 if side == 1 else under**-2
            assert mR + mT / scale + mS <= 1 + 3e-3, where
            assert (pS > 0) == (spec[4] == 1), where
            if spec[4] in metals:
                assert pT == 0 and mT == 0, where
            # Next to the critical angle T falls to zero, and rounding the facet angle to 32 bits can lose it on one ray in
            # a million. Natural splitting cancels T out of this ratio. With CS184_ROUGH_SPLIT only the averages below count.
            limit = np.inf if side == 1 and os.environ.get("CS184_ROUGH_SPLIT") else 2e-2
            assert ratio < limit, f"{where}: value/pdf differs from weight by {ratio}"
            worst["ratio"] = max(worst["ratio"], ratio)
            if spec[1] >= .2:  # Uniform directions cannot integrate a narrow lobe.
                for key, a, b in (("pdf", pR, iR), ("pdf", pT, iT), ("value", mR, vR), ("value", mT / scale, vT / scale)):
                    tol = .012 + .02 * max(a, b)
                    assert abs(a - b) < tol, f"{where} {key}: sampled {a} integral {b}"
                    worst[key] = max(worst[key], abs(a - b))
    print("sampling: worst differences", ", ".join(f"{k} {v:.1e}" for k, v in worst.items()))


SEEDS = 8


def seeded(path, tag, **k):
    """Block averages, summed over wavelength, for several independent random seeds."""
    out = []
    for seed in range(1, SEEDS + 1):
        x = render(path, tag, CS184_SEED=seed, **k)
        s = x.shape[0] // 12
        out.append(x.reshape(12, s, 12, s, 40).mean((1, 3)).sum(-1))
    return np.array(out)


def compare(a, b, tag):
    """Equal within the noise measured between seeds, block by block and in total."""
    noise = np.sqrt((a.var(0, ddof=1) + b.var(0, ddof=1)) / SEEDS)
    lit = b.mean(0) > 1e-3 * b.mean(0).max()
    z = (a.mean(0) - b.mean(0))[lit] / np.maximum(noise[lit], 1e-6 * b.max())
    total_a, total_b = a.sum((1, 2)), b.sum((1, 2))
    diff = total_a.mean() / total_b.mean() - 1
    error = np.hypot(total_a.std(ddof=1), total_b.std(ddof=1)) / np.sqrt(SEEDS) / total_b.mean()
    spread = np.sqrt(np.mean(np.minimum(abs(z), 20)**2))
    print(f"  {tag}: total {diff:+.3%} +- {error:.3%}, {lit.sum()} blocks at {spread:.2f} sigma, worst {abs(z).max():.1f}", flush=True)
    return abs(diff) < max(4 * error, .002) and error < .02 and spread < 1.6


def match():
    """Alpha 0.001 must look like the smooth materials."""
    a = scene("glass", GLASS, GLASS), scene("glass0", *[film(.001, 0, under=on(1.5))] * 2)
    # Black walls: only light seen directly, reflected by or through the spheres counts.
    b = (scene("thin", THIN, THIN, True), scene("thin0", *[film(.001, 400, under=on(1))] * 2, True))
    c = dict(CS184_FILM_MODEL="constant", CS184_FILM_NM=400)
    with ThreadPoolExecutor(4) as pool:
        r = [pool.submit(seeded, p, t, spp=2000, depth=8, **k) for p, t, k in
             ((a[0], "g", {}), (a[1], "g0", {}), (b[0], "t", c), (b[1], "t0", {}))]
        g, g0, t, t0 = [x.result() for x in r]
    assert all([compare(g0, g, "glass"), compare(t0, t, "free film")])
    print("match: alpha 0.001 agrees with smooth glass and thin film")


def mis():
    """Light sampling must agree with plain path tracing, which finds the lamp by chance."""
    cases = [("metal", film(.3, 0, under=on("gold")), film(.1, 60, "<film_ior>2.4</film_ior>", on("titanium"))),
             ("solid", film(.3, 300, "<film_ior>2.2</film_ior>", on(1.5)), film(.15, 15, metal("silver"), on(1.5))),
             ("coated", coated(.3, [("tantala", 60), (1.38, 200)], on("bk7")), coated(.1, GREEN, on(1.8))),
             ("leaf", film(.3, 20, metal("gold")), film(.6, 400))]

    def one(job):
        name, l, r, chance = job
        return seeded(scene(f"{name}{chance}", l, r, True), f"m{name}{chance}", spp=8000 if chance else 2000, depth=30,
                      extra=("-H",) if chance else ())
    with ThreadPoolExecutor(3) as pool:
        out = list(pool.map(one, [(*c, h) for c in cases for h in (0, 1)]))
    assert all([compare(out[2 * i], out[2 * i + 1], c[0]) for i, c in enumerate(cases)])
    print("mis: light sampling agrees with plain path tracing")


def errors():
    good = film(.2, 400)
    bad = {"alpha": film(0, 400), "alpha2": film(1.5, 400), "thickness": film(.2, -1), "thickness2": film(.2, "4x"),
           "swing": film(.2, 400, swing=-5), "nolayer": film(.2, 400, layer=""),
           "metal": film(.2, 400, metal("unobtainium")), "twolayers": film(.2, 400, metal("gold") + "<film_ior>2</film_ior>"),
           "etaonly": film(.2, 400, "<film_eta>1 1 1</film_eta>"), "near1": film(.2, 400, under=on(1.005)),
           "zero": film(.2, 400, "<film_ior>0</film_ior>"), "nan": film(.2, 400, "<film_ior>nan</film_ior>"),
           "liquid": film(.2, 400, "<film_liquid>treacle</film_liquid>"),
           "twounder": film(.2, 400, under=on("water") + on(1.5)),
           "spillonly": film(.2, 400, under=on("water") + "<spill_radius>1</spill_radius>"),
           "spillzero": film(.2, 400, under=on("water") + "<spill_center>0 0</spill_center><spill_radius>0</spill_radius>"),
           "spilltext": film(.2, 400, under=on("water") + "<spill_center>0 0 0</spill_center><spill_radius>1</spill_radius>"),
           "swirlonly": film(.2, 400, under=on("water") + "<spill_swirl>1</spill_swirl>"),
           "negk": film(.2, 400, "<film_eta>1 1 1</film_eta><film_k>1 -1 1</film_k>")}
    glass, one = on("bk7"), [("silica", 100)]
    fine = coated(.2, one, glass)
    join = lambda extra: fine.replace("</alpha>", "</alpha>" + extra)
    bad |= {"nine": coated(.2, one * 9, glass), "layername": coated(.2, [("butter", 100)], glass),
            "layerempty": coated(.2, [("", 100)], glass), "layerindex": coated(.2, [(.5, 100)], glass),
            "layertext": coated(.2, [("1.5x", 100)], glass), "layerthick": coated(.2, [("silica", 1001)], glass),
            "layernm": coated(.2, [("silica", "1e")], glass), "nonm": fine.replace(' nm="100"', ""),
            "attribute": fine.replace("nm=", "um="), "extraattribute": fine.replace("nm=", 'um="1" nm='),
            "coatmetal": coated(.2, one, on("gold")), "coatair": coated(.2, one, on(1)), "coatnothing": coated(.2, one, ""),
            "coatfilm": join("<film_ior>1.4</film_ior>"), "coatthick": join("<thickness_nm>100</thickness_nm>"),
            "coatswing": join("<thickness_swing_nm>9</thickness_swing_nm>"), "coatspill": join("<spill_center>0 0</spill_center><spill_radius>1</spill_radius>"),
            "glassname": coated(.2, one, "<substrate_dielectric>jelly</substrate_dielectric>"),
            "twoglass": coated(.2, one, glass + on(1.5)), "filmglass": film(.2, 400, "<film_dielectric>jelly</film_dielectric>")}
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(lambda kv: render(scene("bad" + kv[0], good, kv[1]), "bad" + kv[0], spp=1, size=8, fail=True), bad.items()))
    text = render(scene("cputrans", good, good), "cputrans", mode="cpu", spp=1, size=8, fail=True)
    assert "CS184_RENDERER" in text, text
    for value in ("0", "0.6", "nan", "0.3x", "-1"):
        text = render(scene("split", good, good), "split", spp=1, size=8, fail=True, CS184_ROUGH_SPLIT=value)
        assert "CS184_ROUGH_SPLIT" in text, text
    print(f"errors: {len(bad)} bad materials and transmission on the CPU rejected")


def cpu():
    """Rough metals on both renderers. Same RGB transport, separate path tracing code."""
    path = scene("cpu", film(.3, 0, under=on("gold")), film(.5, 60, "<film_ior>2.4</film_ior>", on("titanium")))
    with ThreadPoolExecutor(2) as pool:
        a = pool.submit(render, path, "cpu", mode="cpu", spp=1024, depth=4, light=1, extra=("-t", "8"))
        b = pool.submit(render, path, "gpu", mode="cuda", spp=4096, depth=4, light=1)
        a, b = a.result(), b.result()
    s = 8
    small = lambda x: x.reshape(96 // s, s, 96 // s, s, 3).mean((1, 3))
    diff = abs(small(a) - small(b))
    print(f"cpu: 8-bit block difference mean {diff.mean():.2f}, worst {diff.max():.1f}")
    assert diff.mean() < 2 and diff.max() < 16


groups = dict(optics=optics, phase=phase, coating=coating, tint=tint, sampling=sampling, match=match, mis=mis, spill=spill, errors=errors, cpu=cpu)
for g in sys.argv[2:] or groups:
    groups[g]()
