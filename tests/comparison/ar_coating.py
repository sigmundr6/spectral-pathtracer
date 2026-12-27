"""Antireflective coatings on glass at different viewing angles.

Run from the checkout root: python tests/comparison/ar_coating.py EXE OUT_DIR [samples] [name ...]
Names: strips lenses orbit. No name makes strips and lenses. orbit renders the frames of a GIF.
12000 samples are enough for orbit.
"""
import math
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scene_files
from generate_dielectrics import bands, dielectrics

exe, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
spp = sys.argv[3] if len(sys.argv) > 3 else "40000"  # At most. Pixels stop earlier once they are clean.
names = sys.argv[4:] or ["strips", "lenses"]
out.mkdir(parents=True, exist_ok=True)
glass = dielectrics["bk7"](bands)
# Layers from the air inwards, in nanometres. "Four layers" was fitted for a green reflection.
COATINGS = [("Uncoated glass", []),
            ("One layer: magnesium fluoride", [("mgf2", 100)]),
            ("Four layers: silica and tantala", [("silica", 107), ("tantala", 30), ("silica", 42), ("tantala", 21)])]
FONT = lambda size: ImageFont.truetype("arial.ttf", size)
INK, SOFT, PAPER = "#0b0b0b", "#52514e", "#fcfcfb"


def reflectance(layers, degrees):
    """Unpolarised reflectance of one glass surface at the 40 bands, by the characteristic matrix."""
    s2, total = math.sin(math.radians(degrees))**2, 0
    for p in (False, True):
        tilt = lambda n: n**2 / np.sqrt(n**2 - s2) if p else np.sqrt(n**2 - s2)
        B, C = np.ones(40, complex), tilt(glass) + 0j
        for name, d in reversed(layers):
            n = dielectrics[name](bands)
            delta, y = 2 * np.pi * np.sqrt(n**2 - s2) * d / (1000 * bands), tilt(n)
            B, C = np.cos(delta) * B - 1j / y * np.sin(delta) * C, np.cos(delta) * C - 1j * y * np.sin(delta) * B
        y0 = tilt(np.ones(40))
        total = total + .5 * abs((y0 * B - C) / (y0 * B + C))**2
    return total


def weights():
    """Linear sRGB of each band, as the renderer uses them. White light sums to about one."""
    text = (Path(__file__).resolve().parents[2] / "src/cuda/spectrum.h").read_text()
    rows = re.findall(r"\{([^{}]*)f\}", text.split("weights[40] = {")[1].split("};")[0])
    return np.array([[float(v.strip().rstrip("f")) for v in row.split(",")] for row in rows])


def encode(rgb):
    rgb = np.clip(rgb, 0, 1)
    return np.where(rgb <= .0031308, 12.92 * rgb, 1.055 * rgb**(1 / 2.4) - .055)


def exposure(degrees, level=.24):
    """Brightness of the sky that shows a bare surface at the same level from every angle."""
    return level / (reflectance([], degrees) @ weights()).mean()


def strips():
    """Reflected colour against angle, and reflectance curves head on and tilted. Computed, not rendered."""
    left, width, w = 90, 1100, weights()
    page = Image.new("RGB", (left + width + 40, 930), PAPER)
    draw = ImageDraw.Draw(page)
    draw.text((left, 18), "Colour reflected by one coated glass surface, against viewing angle", INK, FONT(26))
    draw.text((left, 52), "White light. At each angle the brightness is scaled so that bare glass keeps the same grey.", SOFT, FONT(16))
    angles = np.linspace(0, 75, 276)
    y = 88
    for name, layers in COATINGS:
        rgb = np.array([exposure(a, .6) * reflectance(layers, a) @ w for a in angles])
        rgb = np.stack([np.interp(np.linspace(0, 75, width), angles, rgb[:, c]) for c in range(3)], -1)
        draw.text((left, y), name, INK, FONT(18))
        page.paste(Image.fromarray(np.tile((255 * encode(rgb)).round().astype(np.uint8), (64, 1, 1))), (left, y + 26))
        y += 104
    for tick in range(0, 76, 15):
        draw.text((left + (width - 1) * tick / 75, y - 8), f"{tick}°", SOFT, FONT(16), anchor="mt")
    y += 40
    colors = ("#8a8984", "#a04bc4", "#00a37a")
    half = (width - 80) // 2
    for k, (angle, high, step) in enumerate(((0, 5, 1), (55, 10, 2))):
        x0, top, bottom = left + k * (half + 80), y + 40, 860
        draw.text((x0, y), f"Reflected share (%), {'straight on' if not angle else f'tilted {angle}°'}", INK, FONT(18))
        at = lambda v: bottom - (bottom - top) * v / high
        for tick in range(0, high + 1, step):
            draw.line([(x0, at(tick)), (x0 + half, at(tick))], "#e1e0d9", 1)
            draw.text((x0 - 10, at(tick)), str(tick), SOFT, FONT(16), anchor="rm")
        px = lambda nm: x0 + half * (nm - 400) / 320
        for nm in range(400, 721, 80):
            draw.text((px(nm), bottom + 8), f"{nm}", SOFT, FONT(16), anchor="mt")
        draw.text((x0 + half / 2, bottom + 32), "Wavelength (nm)", SOFT, FONT(16), anchor="mt")
        nm = np.linspace(400, 720, 161)
        for (name, layers), color in zip(COATINGS, colors):
            curve = np.interp(nm, 1000 * bands, 100 * reflectance(layers, angle))
            draw.line([(px(a), at(v)) for a, v in zip(nm, curve)], color, 3, joint="curve")
            label = {0: "uncoated", 1: "one layer", 4: "four layers"}[len(layers)]
            if not k:
                spot, dy, anchor = {0: (480, -8, "mb"), 1: (600, -8, "mb"), 4: (550, 8, "rt")}[len(layers)]
                draw.text((px(spot), at(np.interp(spot, nm, curve)) + dy), label, color, FONT(16), anchor=anchor)
    page.save(out / "tint-against-angle.png")


def lathe(profile, centre, around=160, axis="y"):
    """Closed surface of revolution. profile: (radius, height) from the top pole to the bottom pole."""
    r, h = np.array(profile, float).T
    a = 2 * np.pi * np.arange(around) / around
    ring = np.stack([np.outer(r[1:-1], np.cos(a)), np.repeat(h[1:-1, None], around, 1), np.outer(r[1:-1], np.sin(a))], -1)
    points = np.concatenate([[(0, h[0], 0)], ring.reshape(-1, 3), [(0, h[-1], 0)]])
    rows, i = len(r) - 2, np.arange(around)
    j, last, faces = (i + 1) % around, len(points) - 1, []
    faces.append(np.stack([0 * i, 1 + j, 1 + i], -1))
    for k in range(rows - 1):
        p, q = 1 + k * around, 1 + (k + 1) * around
        faces += [np.stack([p + i, p + j, q + j], -1), np.stack([p + i, q + j, q + i], -1)]
    p = 1 + (rows - 1) * around
    faces.append(np.stack([p + i, p + j, 0 * i + last], -1))
    if axis == "z":
        points = points[:, [2, 0, 1]]  # A cyclic swap keeps the orientation.
    return points + centre, np.concatenate(faces)


def lens(radius=.42, front=1.5, back=1.7, rim=.02):
    """A spectacle lens: convex above, hollow below, with a rounded rim.

    A lens bulging both ways shows the sky by total reflection at its near edge, which hides the coating.
    """
    cap = lambda R: np.linspace(0, math.asin(radius / R), 60)
    top = [(R * math.sin(t), rim + R * (math.cos(t) - math.cos(cap(R)[-1]))) for R in (front,) for t in cap(R)]
    low = [(R * math.sin(t), -rim + R * (math.cos(t) - math.cos(cap(R)[-1]))) for R in (back,) for t in cap(R)[::-1]]
    edge = [(radius + rim * math.cos(t), rim * math.sin(t)) for t in np.linspace(math.pi / 2, -math.pi / 2, 12)[1:-1]]
    return top + edge + low


def torus(centre, radius, tube, n=160, m=24):
    a, b = np.meshgrid(2 * np.pi * np.arange(n) / n, 2 * np.pi * np.arange(m) / m, indexing="ij")
    points = np.stack([(radius + tube * np.cos(b)) * np.cos(a), tube * np.sin(b), (radius + tube * np.cos(b)) * np.sin(a)], -1)
    i, j = (v.ravel() for v in np.meshgrid(np.arange(n), np.arange(m), indexing="ij"))
    at = lambda i, j: (i % n) * m + j % m
    a, b, c, d = at(i, j), at(i, j + 1), at(i + 1, j + 1), at(i + 1, j)
    return points.reshape(-1, 3) + centre, np.concatenate([np.stack([a, b, c], -1), np.stack([a, c, d], -1)])


SPACING, HEIGHT = .98, .09


def build():
    objects = [(*scene_files.grid(14, 40, lambda x, z: 0 * x), (.004, .004, .0042), "")]
    for z in np.arange(-.36, .37, .12):  # Pale cords on the dark cloth show how clear each lens is.
        half = 1.62
        rod = [(0, half), *[(.012 * math.sin(t), half - .012 + .012 * math.cos(t)) for t in np.linspace(.3, math.pi / 2, 6)],
               *[(.012, h) for h in np.linspace(half - .1, -half + .1, 40)],
               *[(.012 * math.sin(t), -half + .012 + .012 * math.cos(t)) for t in np.linspace(math.pi / 2, math.pi - .3, 6)], (0, -half)]
        points, faces = lathe(rod, (0, 0, 0), 24)
        points = points[:, [1, 2, 0]] + (0, .012, z)
        objects.append((points, faces, (.03, .03, .029), ""))
    for k, (_, layers) in enumerate(COATINGS):
        centre = ((k - 1) * SPACING, HEIGHT, 0)
        stack = "".join(f'<coating_layer nm="{d}">{m}</coating_layer>' for m, d in layers) or \
            "<thickness_nm>0</thickness_nm><film_ior>1.5</film_ior>"
        stuff = f"<rough_film><alpha>0.001</alpha>{stack}<substrate_dielectric>bk7</substrate_dielectric></rough_film>"
        objects.append((*lathe(lens(), centre), (0, 0, 0), stuff))
        objects.append((*torus(centre, .445, .032), (.006, .006, .006), ""))
    scene_files.collada(out / "lenses.dae", objects)


def shoot(tag, degrees, width, height, samples, tolerance="0.04"):
    """The three lenses under an even white sky, seen `degrees` away from straight above."""
    sky, cam = out / f"{tag}.exr", out / f"{tag}.cam"
    scene_files.exr(sky, np.repeat([exposure(degrees), 0.], 16)[:, None, None] * np.ones((32, 32, 3)))
    a, r = math.radians(degrees), 6.
    scene_files.camera(cam, (0, HEIGHT + r * math.cos(a), r * math.sin(a)), (0, HEIGHT, 0), 11.5, width, height,
                       up=(0, math.sin(a), -math.cos(a)))
    env = {k: v for k, v in os.environ.items() if not k.startswith("CS184_") or k == "CS184_NVRTC"}
    env.update(CS184_RENDERER="spectral", CS184_ROUGH_SPLIT="0.2")  # Follow the faint reflections often enough.
    log = subprocess.run([str(exe), "-s", samples, "-a", "800", tolerance, "-l", "1", "-m", "8", "-r", str(width), str(height),
                          "-e", sky.as_posix(), "-c", cam.as_posix(), "-f", (out / f"{tag}.png").as_posix(),
                          (out / "lenses.dae").as_posix()],
                         cwd=out, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert log.returncode == 0 and "ms tracing" in log.stdout, log.stdout
    print(tag, [t for t in log.stdout.splitlines() if "ms tracing" in t][0], flush=True)
    return Image.open(out / f"{tag}.png").convert("RGB")


def titled(picture, degrees, heads):
    """The render under its angle, with the lens names above when heads is set."""
    top = 44 if heads else 0
    page = Image.new("RGB", (picture.width, picture.height + top), "#101010")
    page.paste(picture, (0, top))
    draw = ImageDraw.Draw(page)
    if heads:
        for k, (name, _) in enumerate(COATINGS):
            draw.text((picture.width * (.5 + (k - 1) * .3), 22), name, "#e8e7e2", FONT(19), anchor="mm")
    draw.text((14, top + 12), f"{degrees:.0f}°", "#e8e7e2", FONT(22))
    return page


if "strips" in names:
    strips()
if {"lenses", "orbit"} & set(names):
    build()
if "lenses" in names:
    rows = []
    for a in (0, 30, 50, 65):
        cut = int(200 * (1 - math.cos(math.radians(a))))  # A tilted lens looks flatter. Trim the empty cloth.
        rows.append(titled(shoot(f"angle-{a}", a, 1200, 440, spp).crop((0, cut, 1200, 440 - cut)), a, a == 0))
    page = Image.new("RGB", (1200, sum(r.height for r in rows)))
    y = 0
    for r in rows:
        page.paste(r, (0, y))
        y += r.height
    page.save(out / "lenses.png")
if "orbit" in names:
    angles = 34 - 34 * np.cos(np.linspace(0, np.pi, 30))
    frames = [titled(shoot(f"orbit-{i:02d}", a, 900, 330, spp, "0.08"), a, True) for i, a in enumerate(angles)]
    # Each frame gets its own 256 colours. One shared palette leaves more visible grain than the renderer does.
    frames = [f.quantize(palette=f.quantize(256, kmeans=3), dither=Image.Dither.FLOYDSTEINBERG) for f in frames]
    order = frames + frames[-2:0:-1]
    order[0].save(out / "lenses.gif", save_all=True, append_images=order[1:], duration=80, loop=0)
