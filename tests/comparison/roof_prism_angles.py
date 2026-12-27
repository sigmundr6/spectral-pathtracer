"""The bare prism with and without its phase coating, from different angles.

Run from the checkout root: python tests/comparison/roof_prism_angles.py EXE OUT_DIR [through] [outside]
through: looking through the prism at a lamp panel. Plain light is path traced. Crossed polarisers are calculated from the
phase of every ray, because the renderer carries no polarisation; only the straight path through the prism is counted.
outside: looking at the roof faces from outside, path traced.
"""
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

root = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(root / "tests"), str(root / "tools")]
import binocular as b
import binocular_scene as bs
import scene_files

exe, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
names = sys.argv[3:] or ["through", "outside"]
data = out / "data"
data.mkdir(parents=True, exist_ok=True)
FONT = lambda size: ImageFont.truetype("arial.ttf", size)
INK, SOFT, PAPER = "#0b0b0b", "#52514e", "#fcfcfb"
COATINGS = (("No phase coating", ()), ("Phase coating", b.PHASE))
MIDDLE = np.array([0, 0, b.PRISM["z0"] + 14.])


def weights():
    import re
    text = (root / "src/cuda/spectrum.h").read_text()
    rows = re.findall(r"\{([^{}]*)f\}", text.split("weights[40] = {")[1].split("};")[0])
    return np.array([[float(v.strip().rstrip("f")) for v in row.split(",")] for row in rows])


def encode(rgb):
    rgb = np.clip(rgb, 0, 1)
    return Image.fromarray((255 * np.where(rgb <= .0031308, 12.92 * rgb, 1.055 * rgb**(1 / 2.4) - .055)).round().astype("u1"))


def sky(path, light):
    """light(x, y, z) gives RGB for unit directions."""
    h, w = 512, 1024
    th, ph = np.meshgrid((np.arange(h) + .5) * np.pi / h, (np.arange(w) + .5) * 2 * np.pi / w - np.pi, indexing="ij")
    scene_files.exr(path, light(np.sin(th) * np.cos(ph), np.cos(th), -np.sin(th) * np.sin(ph)))


def shoot(tag, optics, env_map, eye, target, vfov, size, spp):
    cam, speck = data / f"{tag}.cam", data / f"speck-{tag}.dae"
    scene_files.camera(cam, eye, target, vfov, size, size)
    lines = cam.read_text().splitlines()  # Far clip beyond the prism, in millimetres
    lines[0] = lines[0].rsplit(" ", 1)[0] + " 5000"
    lines[2] = lines[2].rsplit(" ", 1)[0] + " 5000"
    cam.write_text("\n".join(lines) + "\n")
    far = 90000.
    scene_files.collada(speck, [(np.array([(far, far, -far), (far + 1, far, -far), (far, far + 1, -far), (far, far, -far - 1)]),
                                 np.array([(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]), (0, 0, 0), "")])
    env = {k: v for k, v in os.environ.items() if not k.startswith("CS184_") or k == "CS184_NVRTC"}
    env.update(CS184_RENDERER="spectral", CS184_OPTICS=str(optics), CS184_SEED="1")
    log = subprocess.run([str(exe), "-s", str(spp), "-a", str(spp), "0", "-l", "1", "-m", "40", "-r", str(size), str(size),
                          "-e", env_map.as_posix(), "-c", cam.as_posix(), "-f", (data / f"{tag}.png").as_posix(), speck.as_posix()],
                         cwd=data, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert log.returncode == 0 and "ms tracing" in log.stdout, log.stdout
    print(tag, [t for t in log.stdout.splitlines() if "ms tracing" in t][0], flush=True)
    return Image.open(data / f"{tag}.png").convert("RGB")


def bench(path, phase, sides=.35, table=False):
    o = bs.Optics(np.ones(3))
    for name in ("bak4", "mgf2", "tantala", "silver"):
        o.index(name)
    o.add("diffuse", "ground", sides)
    prism = b.Prism(phase=phase, **b.PRISM)
    bs.prism_pair(o, prism, b.MGF2, "ground")
    # The paint behind the silver
    back = prism.planes["C"][1] * .05
    c = [np.array([x, *q]) + back for q in prism.pechan[1:] for x in (-prism.a, prism.a)]
    o.polygon("ground", [c[0], c[1], c[3], c[2]], back)
    if table:
        o.add("diffuse", "table", .12)
        s, y = 400., prism.pechan[:, 0].min() - .3
        o.polygon("table", [(-s, y, -s), (s, y, -s), (s, y, s), (-s, y, s)], (0, 1, 0))
    o.write(path)


def polarised(eye, vfov, size, phase):
    """Share of the lamp's light passing crossed polarisers, one upright and one level, as linear RGB."""
    m = scene_files.axes(eye, MIDDLE)
    t = math.tan(math.radians(vfov / 2)) * ((np.arange(size) + .5) / size * 2 - 1)
    x, y = np.meshgrid(t, -t)
    d = x[..., None] * m[0] + y[..., None] * m[1] - m[2]
    d = (d / np.linalg.norm(d, axis=-1, keepdims=True)).reshape(-1, 3)
    w, step = weights(), 3
    rgb = np.zeros((size * size, 3))

    def across(d, axis):
        v = axis - d * (d @ axis)[:, None]
        return v / np.linalg.norm(v, axis=1, keepdims=True)
    for k in range(1, 40, step):
        r = b.Rays(np.repeat([eye], len(d), 0), d, bs.BANDS[k])
        b.Prism(phase=phase, **b.PRISM).trace(r, b.MGF2)
        level, upright = across(d, np.array([1., 0, 0])), across(r.d, np.array([0, 1., 0]))
        power = abs(np.einsum("ni,nij,nj->n", upright, r.P, level))**2 * r.ok
        rgb += np.nan_to_num(power)[:, None] * w[max(0, k - 1):k + 2].sum(0)
    return rgb.reshape(size, size, 3)


def through():
    size, vfov, far = 330, 7.4, 250.
    panel = data / "panel.exr"
    sky(panel, lambda x, y, z: np.where((z > math.cos(math.radians(24)))[..., None], .5, .04) * np.ones(3))
    views = (("Straight", 0, 0), ("5° sideways", 5, 0), ("10° sideways", 10, 0), ("5° up", 0, 5))
    for tag, (_, phase) in zip(("bare", "coated"), COATINGS):
        bench(data / f"prism-{tag}.txt", phase)
    left, top = 210, 100
    page = Image.new("RGB", (left + 4 * (size + 12) + 10, top + 4 * (size + 12) + 40), PAPER)
    draw = ImageDraw.Draw(page)
    draw.text((20, 16), "Looking through the bare prism at a white lamp panel, no magnification", INK, FONT(28))
    for k, (label, side, up) in enumerate(views):
        a, e = math.radians(side), math.radians(up)
        eye = MIDDLE + far * np.array([math.sin(a), math.sin(e), -math.cos(a) * math.cos(e)])
        draw.text((left + k * (size + 12), 66), label, INK, FONT(20))
        for j, (tag, (_, phase)) in enumerate(zip(("bare", "coated"), COATINGS)):
            im = shoot(f"through-{tag}-{k}", data / f"prism-{tag}.txt", panel, eye, MIDDLE, vfov, size, 800)
            page.paste(im, (left + k * (size + 12), top + j * (size + 12)))
            light = polarised(eye, vfov, size, phase)
            mid = light[size // 2 - 30:size // 2 + 30, size // 2 - 30:size // 2 + 30, 1].mean()
            print(label, tag, "crossed polarisers, middle", round(mid, 3))
            page.paste(encode(.5 * light), (left + k * (size + 12), top + (2 + j) * (size + 12)))
    for j, (head, sub) in enumerate((("Plain light", COATINGS[0][0]), ("Plain light", COATINGS[1][0]),
                                     ("Between crossed\npolarisers", COATINGS[0][0]), ("Between crossed\npolarisers", COATINGS[1][0]))):
        y = top + j * (size + 12) + 120
        draw.text((20, y), head, INK, FONT(20))
        draw.text((20, y + (54 if "\n" in head else 28)), sub, "#c4501c" if j % 2 == 0 else "#1f6fd1", FONT(18))
    draw.text((20, page.height - 32), "Plain light: path traced. Polarisers: calculated from the phase of each ray, straight path through the prism only.", SOFT, FONT(17))
    page.save(out / "angles-through.png")


def outside():
    size = 420

    def light(x, y, z):
        base = np.where((y > 0)[..., None], np.array([.32, .36, .42]) + .25 * np.clip(y, 0, 1)[..., None], .05)
        box = (abs(x / np.maximum(y, 1e-3)) < .75) & (abs(z / np.maximum(y, 1e-3) - .1) < .75) & (y > 0)
        return np.where(box[..., None], 1.5, base * .55)
    room = data / "room.exr"
    sky(room, light)
    for tag, (_, phase) in zip(("bare", "coated"), COATINGS):
        bench(data / f"table-{tag}.txt", phase, .5, True)
    views = (("From above", 60, 15), ("Lower", 38, 15), ("From the side", 38, 50), ("Low and sideways", 20, 65))
    left, top = 190, 100
    page = Image.new("RGB", (left + 4 * (size + 12) + 10, top + 2 * (size + 12) + 40), PAPER)
    draw = ImageDraw.Draw(page)
    draw.text((20, 16), "Looking at the roof faces from outside, plain light, no magnification", INK, FONT(28))
    for k, (label, up, side) in enumerate(views):
        e, a = math.radians(up), math.radians(side)
        target = MIDDLE + (0, 2, 0)
        eye = target + 300 * np.array([math.sin(a) * math.cos(e), math.sin(e), -math.cos(a) * math.cos(e)])
        draw.text((left + k * (size + 12), 66), label, INK, FONT(20))
        for j, tag in enumerate(("bare", "coated")):
            im = shoot(f"outside-{tag}-{k}", data / f"table-{tag}.txt", room, eye, target, 13, size, 1600)
            page.paste(im, (left + k * (size + 12), top + j * (size + 12)))
    for j, (name, _) in enumerate(COATINGS):
        draw.text((20, top + j * (size + 12) + 190), name.replace("No phase ", "No phase\n"), "#c4501c" if j == 0 else "#1f6fd1", FONT(20))
    draw.text((20, page.height - 32), "Path traced. The table shows no light focused by the glass.", SOFT, FONT(17))
    page.save(out / "angles-outside.png")


for name in names:
    globals()[name]()
