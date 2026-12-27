"""Petrol on a puddle under an overcast sky, and film colour against thickness.

Run from the checkout root: python tests/comparison/petrol_puddle.py EXE OUT_DIR [samples] [name ...]
Names: puddle close strips. No name makes all of them.
"""
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scene_files

exe, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
spp = sys.argv[3] if len(sys.argv) > 3 else "4000"
names = sys.argv[4:] or ["puddle", "close", "strips"]
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(7)


def noise(n, size, slope, wavelengths):
    """Periodic random field with unit deviation, holding only these wavelengths (scene units)."""
    k = np.hypot(*np.meshgrid(np.fft.fftfreq(n, size / n), np.fft.fftfreq(n, size / n)))
    keep = (k > 1 / wavelengths[1]) & (k < 1 / wavelengths[0])
    field = np.fft.ifft2(np.fft.fft2(rng.normal(size=(n, n))) * np.where(keep, np.maximum(k, 1e-9)**-slope, 0)).real
    return field / field.std()


def sky():
    """Bright overcast sky with soft clouds, darkness below the horizon."""
    h, w = 256, 512
    up = np.cos(np.pi * (np.arange(h) + .5) / h)[:, None]
    clouds = noise(w, 2, 1.7, (.03, 2))[:h]
    seam = np.linspace(0, 1, w)
    clouds = clouds * (1 - seam**8) + clouds[:, :1] * seam**8
    level = np.where(up > 0, (1 + 2 * np.maximum(up, 0)) / 3 * np.exp(.16 * clouds), 0)
    scene_files.exr(out / "overcast.exr", level[..., None] * np.array([7.6, 8., 8.5]))


def puddle(name, thickness, eye, target, fov, width, height, swirl=.6):
    size, n = 4.4, 900
    large, grain = noise(n + 1, size, 1.6, (.5, 5)), noise(n + 1, size, .5, (.014, .05))
    s = np.linspace(-size / 2, size / 2, n + 1)
    x, z = np.meshgrid(s, s)
    reach = np.hypot(x / 1.25, z / .95) - .16 * large
    ground = .035 * np.tanh(3 * (reach - 1)) + .0032 * grain
    points, faces = scene_files.grid(size, n, lambda *_: ground)
    # Wet asphalt is darker than dry asphalt, because light is trapped under the water.
    ripple = noise(161, size, 1.5, (.35, 3)) * .0009
    water = scene_files.grid(size, 160, lambda *_: ripple)
    film = (f"<rough_film><alpha>0.001</alpha><thickness_nm>{thickness}</thickness_nm><film_liquid>petrol</film_liquid>"
            f"<substrate_liquid>water</substrate_liquid><spill_center>-0.05 0.05</spill_center><spill_radius>0.85</spill_radius>"
            f"<spill_swirl>{swirl}</spill_swirl></rough_film>")

    # Dark wet asphalt. A bright bottom would drown a reflection of a few percent.
    scene_files.collada(out / f"{name}.dae", [(points, faces, (.015, .0147, .0143), ""), (*water, (0, 0, 0), film)])
    scene_files.camera(out / f"{name}.cam", eye, target, fov, width, height)
    env = {k: v for k, v in os.environ.items() if not k.startswith("CS184_") or k == "CS184_NVRTC"}
    env["CS184_RENDERER"] = "spectral"
    log = subprocess.run([str(exe), "-s", spp, "-a", spp, "0", "-l", "1", "-m", "8", "-r", str(width), str(height),
                          "-e", (out / "overcast.exr").as_posix(), "-c", (out / f"{name}.cam").as_posix(),
                          "-f", (out / f"{name}.png").as_posix(), (out / f"{name}.dae").as_posix()],
                         cwd=out, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert log.returncode == 0 and "ms tracing" in log.stdout, log.stdout
    print(name, [t for t in log.stdout.splitlines() if "ms tracing" in t][0], flush=True)


if {"puddle", "close"} & set(names):
    sky()
state = rng.bit_generator.state
views = dict(puddle=(720, (.1, 1.75, 1.75), (.12, 0, .1), 41), close=(720, (.1, .9, .75), (.05, 0, .02), 40))
for name in names:
    if name in views:
        rng.bit_generator.state = state  # The same ground and ripples in every view.
        puddle(name, *views[name], 1200, 800)


def strips():
    """Colour and reflectance against thickness at normal incidence, computed from the Fresnel equations."""
    import re
    from PIL import Image, ImageDraw, ImageFont
    from generate_liquids import bands, liquids
    text = (Path(__file__).resolve().parents[2] / "src/cuda/spectrum.h").read_text()
    weights = np.array(re.findall(r"\{([^{}]*)f\}", text.split("weights[40] = {")[1].split("};")[0]))
    weights = np.array([[float(v.strip().rstrip("f")) for v in row.split(",")] for row in weights])
    assert weights.shape == (40, 3)
    left, right, width = 70, 30, 1100
    nm = np.linspace(0, 1000, width)

    def reflect(n1, n2, lam):
        a, b = (1 - n1) / (1 + n1), (n1 - n2) / (n1 + n2)
        turn = np.exp(4j * np.pi * n1 * nm[:, None] / (1000 * lam))
        return abs((a + b * turn) / (1 + a * b * turn))**2
    petrol, water = (liquids[k] for k in ("petrol", "water"))
    rows = [("Petrol on water: one half-wave shift, on top of water's 2% reflection", petrol, water, "#257de0"),
            ("Soap film in air: one half-wave shift, black when thin", lambda l: 1.33 + 0 * l, lambda l: 1 + 0 * l, "#f47230"),
            ("Film of index 1.25 on water (not petrol): two shifts, brightest when thin", lambda l: 1.25 + 0 * l, water, "#00b894")]
    page = Image.new("RGB", (left + width + right, 800), "#fcfcfb")
    draw = ImageDraw.Draw(page)
    font = lambda size: ImageFont.truetype("arial.ttf", size)
    ink, soft = "#0b0b0b", "#52514e"
    draw.text((left, 18), "Film colour against thickness, seen straight on under white light", ink, font(26))
    y = 66
    for name, n1, n2, _ in rows:
        rgb = np.clip(11 * reflect(n1(bands), n2(bands), bands) @ weights, 0, 1)
        rgb = np.where(rgb <= .0031308, 12.92 * rgb, 1.055 * rgb**(1 / 2.4) - .055)
        page.paste(Image.fromarray(np.tile((255 * rgb).round().astype(np.uint8), (64, 1, 1))), (left, y + 26))
        draw.text((left, y), name, ink, font(18))
        y += 106
    top, bottom, high = y + 44, 730, 8.
    draw.text((left, y + 4), "Reflected share of 550 nm light (%)", ink, font(18))
    at = lambda r: bottom - (bottom - top) * r / high
    for tick in (0, 2, 4, 6, 8):
        draw.line([(left, at(tick)), (left + width, at(tick))], "#e1e0d9", 1)
        draw.text((left - 12, at(tick)), str(tick), soft, font(16), anchor="rm")
    for tick in range(0, 1001, 200):
        draw.text((left + (width - 1) * tick / 1000, bottom + 10), str(tick), soft, font(16), anchor="mt")
    draw.text((left + width / 2, bottom + 36), "Film thickness (nm)", soft, font(16), anchor="mt")
    for name, n1, n2, color in rows:
        r = 100 * reflect(n1(np.array([.55])), n2(np.array([.55])), np.array([.55]))[:, 0]
        draw.line([(left + i, at(v)) for i, v in enumerate(r)], color, 3, joint="curve")
    x = left + width
    for name, _, _, color in rows[::-1]:
        label = name.split(":")[0].split(" (")[0]
        x -= draw.textlength(label, font(16))
        draw.text((x, y + 6), label, soft, font(16))
        draw.line([(x - 28, y + 15), (x - 8, y + 15)], color, 3)
        x -= 48
    page.save(out / "colour-against-thickness.png")


if "strips" in names:
    strips()
