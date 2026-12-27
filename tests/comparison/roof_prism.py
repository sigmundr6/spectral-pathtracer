"""Views through the roof prism binocular of tools/binocular.py, with and without its coatings.

Run from the checkout root: python tests/comparison/roof_prism.py EXE OUT_DIR [name ...]
Names: layout point view chart. No name makes all of them.
layout and point are calculated. view and chart are path traced. chart then blurs every wavelength with the calculated
image of a point, because the path tracer adds brightness and knows nothing about phase.
"""
import math
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

root = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(root / "tests"), str(root / "tools")]
import binocular as b
import binocular_scene as bs
import scene_files

exe, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
names = sys.argv[3:] or ["layout", "point", "view", "chart"]
data = out / "data"
data.mkdir(parents=True, exist_ok=True)
FONT = lambda size: ImageFont.truetype("arial.ttf", size)
INK, SOFT, PAPER = "#0b0b0b", "#52514e", "#fcfcfb"
LABELS = ("No phase coating", "Phase coating")


def weights():
    text = (root / "src/cuda/spectrum.h").read_text()
    rows = re.findall(r"\{([^{}]*)f\}", text.split("weights[40] = {")[1].split("};")[0])
    return np.array([[float(v.strip().rstrip("f")) for v in row.split(",")] for row in rows])


def encode(rgb):
    rgb = np.clip(rgb, 0, 1)
    return Image.fromarray((255 * np.where(rgb <= .0031308, 12.92 * rgb, 1.055 * rgb**(1 / 2.4) - .055)).round().astype("u1"))


def linear(image):
    v = np.asarray(image.convert("RGB"), float) / 255
    return np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055)**2.4)


def shoot(tag, optics, eye, vfov, width, height, spp, depth=60, pupil=0., split=None, cube=False):
    """Renders looking along +z. Returns the picture, or band radiance (rows, columns, 40) with cube."""
    cam = data / f"{tag}.cam"
    eye = np.array(eye, float)
    scene_files.camera(cam, eye, eye + (0, 0, 1), vfov, width, height)
    speck = data / "speck.dae"
    scene_files.collada(speck, [(np.array([(900., 900, -900), (901, 900, -900), (900, 901, -900), (900, 900, -901)]),
                                 np.array([(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]), (0, 0, 0), "")])
    env = {k: v for k, v in os.environ.items() if not k.startswith("CS184_") or k == "CS184_NVRTC"}
    env.update(CS184_RENDERER="spectral", CS184_OPTICS=str(optics), CS184_SEED="1")
    if split:
        env["CS184_OPTICS_SPLIT"] = str(split)
    if cube:
        env["CS184_SPECTRAL_OUTPUT"] = str(data / f"{tag}.npy")
    log = subprocess.run([str(exe), "-s", str(spp), "-a", str(spp), "0", "-l", "1", "-m", str(depth), "-r", str(width), str(height),
                          "-b", str(pupil), "-d", "1e6",  # Eye pupil radius, focused far away. The .cam file cannot set these.
                          "-c", cam.as_posix(), "-f", (data / f"{tag}.png").as_posix(), speck.as_posix()],
                         cwd=data, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert log.returncode == 0 and "ms tracing" in log.stdout, log.stdout
    print(tag, [t for t in log.stdout.splitlines() if "ms tracing" in t][0], flush=True)
    return np.load(data / f"{tag}.npy") if cube else Image.open(data / f"{tag}.png").convert("RGB")


def picture(name, rgb):
    """rgb as the naked eye sees it, top row first. The renderer's camera has -x on its right."""
    bs.pfm(data / name, rgb[::-1, ::-1])


def layout():
    """Side view of the barrel with traced rays."""
    s, W, H = 10.5, 1720, 830
    page = Image.new("RGB", (W * 2, H * 2), PAPER)
    draw = ImageDraw.Draw(page)
    px = lambda z, y: (2 * (60 + s * (z + 14)), 2 * (440 - s * y))
    prism = b.Prism(**b.PRISM)

    def path(points, color, width):
        draw.line([px(z, y) for y, z in points], color, width, joint="curve")
    for rows, half in ((b.OBJECTIVE, b.HALF_OBJECTIVE), (b.EYEPIECE, b.HALF_EYEPIECE)):
        ys = np.linspace(-half, half, 60)
        face = [[(y, z + r - math.copysign(math.sqrt(r * r - y * y), r)) for y in ys] for z, r, _ in rows]
        for i, (_, _, glass) in enumerate(rows):
            if glass != "air":
                draw.polygon([px(z, y) for y, z in face[i] + face[i + 1][::-1]],
                             {"bk7": "#dbe8f5", "bak4": "#dbe8f5", "f2": "#c3d5ea", "sf10": "#c3d5ea"}[glass])
        for f in face:
            path(f, "#5b7fa6", 3)
    for corners in (prism.pechan, prism.schmidt):
        draw.polygon([px(z, y) for y, z in corners], "#dff0ea")
        draw.line([px(z, y) for y, z in [*corners, corners[0]]], "#3f8f78", 3)
    draw.line([px(z, y) for y, z in prism.pechan[1:]], "#8a8984", 11)
    draw.line([px(z, y) for y, z in prism.schmidt[[0, 2]]], "#d9622b", 11)
    for y0 in (-1, 1):
        draw.line([px(b.FOCUS, y0 * b.FIELD_STOP), px(b.FOCUS, y0 * 13)], INK, 6)
    for deg, color in ((0, "#1f6fd1"), (2, "#c23f8a")):
        for h in (-12, 0, 12):
            d = np.array([0, math.sin(math.radians(deg)), math.cos(math.radians(deg))])
            r = b.Rays([[1e-3, h - 14 * d[1], -14.]], [d], .55)
            seen = [r.o[0]]
            step = r.step
            r.step = lambda t: (step(t), seen.append(r.o[0]))
            b.barrel(r, polar=False)
            seen.append(r.o[0] + r.d[0] * 6 / r.d[0, 2])
            path([(q[1], q[2]) for q in seen], color, 3)
    text = lambda z, y, t, c=INK, size=20, a="mm": draw.text(px(z, y), t, c, FONT(2 * size), anchor=a)
    draw.text((60, 40), "One 8x25 barrel, side view, with traced rays", INK, FONT(52))
    draw.text((60, 108), "Blue: straight ahead. Pink: 2 degrees off the axis. All faces exposed to air have an antireflective layer, except the roof.", SOFT, FONT(32))
    text(4, -16, "Objective lens")
    text(38, -22, "Silvered face", "#6d6c68", a="rm")
    text(43, 22, "Roof faces, phase coated", "#c4501c", a="rm")
    text(50, -31, "Schmidt-Pechan roof prism", "#2f7a65", a="lm")
    text(b.FOCUS - 2, -15, "Focus")
    text(b.EYEPIECE[3][0], -11.5, "Eyepiece")
    text(b.EYE, -5, "Eye")
    page.save(out / "layout.png")


def spread(phase, pad=8, n=128):
    """Images of a point for the 40 bands."""
    return [b.point_spread(b.pupil_field(um, n, phase=phase), pad) for um in bs.BANDS]


def resample(p, um, pitch, size, pad=8):
    """Put the image of a point on square pixels of `pitch` radians in object space, keeping its energy."""
    own = um * 1e-3 / (2 * b.APERTURE * pad)
    fine = max(1, math.ceil(2 * pitch / own))  # Average over each pixel.
    g = (np.arange(size * fine) + .5) / fine - size / 2
    at = np.clip(g * pitch / own + len(p) // 2, 0, len(p) - 1.001)
    i, f = at.astype(int), at % 1
    rows = p[i] * (1 - f)[:, None] + p[i + 1] * f[:, None]
    q = rows[:, i] * (1 - f) + rows[:, i + 1] * f
    q *= (abs(g * pitch) < own * (len(p) // 2 - 2))[:, None] * (abs(g * pitch) < own * (len(p) // 2 - 2))
    q = q.reshape(size, fine, size, fine).mean((1, 3)) * (pitch / own)**2
    return q


def point():
    """The image of a star, in white light, and what is left of the contrast of fine lines."""
    w, pitch, size = weights(), 1.5e-6, 160
    page = Image.new("RGB", (1240, 640), PAPER)
    draw = ImageDraw.Draw(page)
    draw.text((40, 22), "The image of a single star", INK, FONT(28))
    draw.text((40, 60), "Calculated from phase and polarisation, white light, 240 millionths of a radian wide", SOFT, FONT(16))
    curves, top, images = [], None, []
    line = np.exp(-((bs.BANDS - .555) / .045)**2)  # Close to the eye's sensitivity in daylight
    for phase in ((), b.PHASE):
        bands = [resample(p, um, pitch, size) for p, um in zip(spread(phase), bs.BANDS)]
        images.append(sum(q[..., None] * v for q, v in zip(bands, w)))
        seen = sum(q * v for q, v in zip(bands, line))
        m = abs(np.fft.fft(seen.sum(0), 4096))
        curves.append(m / m[0])
    top = images[1].max()
    for k, im in enumerate(images):
        # Turned to the renderer's view: the ridge is vertical, so the split runs left to right.
        page.paste(encode((im / top)[::-1, ::-1] * 1.).resize((360, 360), Image.BICUBIC), (40 + 380 * k, 130))
        draw.text((40 + 380 * k, 500), LABELS[k], INK, FONT(20))
        draw.text((40 + 380 * k, 528), f"Peak brightness {im.max() / top:.0%}", SOFT, FONT(16))
    x0, x1, y0, y1 = 860, 1200, 130, 490
    draw.text((x0 - 30, 98), "Contrast left in fine upright stripes", INK, FONT(17))
    most = 40000.
    for t in range(0, 101, 25):
        y = y1 - (y1 - y0) * t / 100
        draw.line([(x0, y), (x1, y)], "#e1e0d9", 1)
        draw.text((x0 - 8, y), f"{t}%", SOFT, FONT(14), anchor="rm")
    for k, (c, color) in enumerate(zip(curves, ("#c4501c", "#1f6fd1"))):
        f = np.arange(2048) / (4096 * pitch)
        use = f < most
        draw.line([(x0 + (x1 - x0) * a / most, y1 - (y1 - y0) * v) for a, v in zip(f[use], c[:2048][use])], color, 3, joint="curve")
        at, level = (800, .02) if k == 0 else (15000, .56)
        draw.text((x0 + (x1 - x0) * at / most + 8, y1 - (y1 - y0) * level),
                  LABELS[k], color, FONT(15), anchor="lb")
        print(LABELS[k], "contrast at 5, 10, 15, 20 thousand line pairs per radian", np.interp([5e3, 1e4, 1.5e4, 2e4], f, c[:2048]).round(3))
    for t in (0, 10000, 20000, 30000, 40000):
        draw.text((x0 + (x1 - x0) * t / most, y1 + 8), f"{t // 1000}", SOFT, FONT(14), anchor="mt")
    draw.text(((x0 + x1) / 2, y1 + 32), "Thousand stripes per radian", SOFT, FONT(15), anchor="mt")
    page.save(out / "point.png")


def landscape(n, half):
    """A hill at dusk with a mast and birds, top row first. half: tan of the half width."""
    rng = np.random.default_rng(3)
    y, x = np.mgrid[0:n, 0:n] / (n - 1) * 2 - 1
    y = -y
    t = np.clip((y + .35) / 1.35, 0, 1)[..., None]
    rgb = np.array([.95, .62, .36]) * (1 - t)**1.5 + np.array([.22, .36, .62]) * (1 - (1 - t)**1.5)
    for depth, (level, color) in enumerate(((-.12, (.30, .33, .42)), (-.24, (.13, .17, .20)), (-.42, (.035, .055, .045)))):
        ridge = level + sum(rng.uniform(.3, 1) * .09 / k**1.1 * np.sin(k * 3.1 * x[0] + rng.uniform(0, 7)) for k in range(1, 9 + 20 * depth))
        if depth == 2:
            for _ in range(500):  # Fir trees
                c, h = rng.uniform(-1, 1), rng.uniform(.03, .11)
                u = abs(x[0] - c) / (.22 * h)
                base = np.interp(c, x[0], level + 0 * x[0])
                ridge = np.maximum(ridge, np.where(u < 1, base + h * (1 - u) * (1 + .12 * np.sign(np.sin(40 * u))), -9))
        rgb = np.where((y < ridge)[..., None], np.array(color), rgb)
    k = 2
    art = Image.new("L", (n, n), 0)
    draw = ImageDraw.Draw(art)
    q = lambda a, c: ((a + 1) / 2 * n, (1 - c) / 2 * n)
    mast = lambda f: .012 * (1 - .7 * f)
    for f in np.linspace(0, 1, 23)[:-1]:  # A lattice mast
        g = f + 1 / 22
        y0, y1 = -.35 + .75 * f, -.35 + .75 * g
        for a, c in ((-1, -1), (1, 1), (-1, 1), (1, -1)):
            draw.line([q(.12 + a * mast(f), y0), q(.12 + c * mast(g), y1)], 255, max(1, round(n * .0009)))
        draw.line([q(.12 - mast(g), y1), q(.12 + mast(g), y1)], 255, max(1, round(n * .0009)))
    draw.line([q(.12, .4), q(.12, .5)], 255, max(2, round(n * .001)))
    for cx, cy, s, lift in ((-.22, .2, .05, .5), (-.36, .27, .036, .8), (-.12, .33, .03, .2), (-.45, .12, .04, .35), (.35, .22, .034, .6)):
        for side in (-1, 1):
            u = np.linspace(0, 1, 24)
            upper = [(cx + side * s * v, cy + s * (lift * math.sin(2.4 * v) * .8 - .12 * v)) for v in u]
            lower = [(cx + side * s * v, cy + s * (lift * math.sin(2.4 * v) * .8 - .12 * v) - s * .16 * (1 - v)**.7) for v in u]
            draw.polygon([q(*p) for p in upper + lower[::-1]], 255)
        a, c = q(cx - s * .1, cy + s * .08), q(cx + s * .1, cy - s * .3)
        draw.ellipse([*a, *c], 255)
    art = (np.asarray(art, float) / 255)[..., None]
    rgb = rgb * (1 - art) + np.array([.02, .02, .025]) * art
    sun = np.exp(-((x + .62)**2 + (y - .02)**2) / .0009)[..., None] * (y > -.05)[..., None]
    return (rgb + sun * np.array([1.6, 1.1, .6])).astype("f4")


def view():
    """What the naked eye sees, and the view through the binocular with coated and uncoated lenses."""
    half, size = .075, 620
    picture("landscape.pfm", landscape(4096, half) * .62)
    o = bs.Optics()
    o.add("picture", "landscape.pfm", half, half), o.write(data / "open.txt")
    bs.write(data / "coated.txt", picture="landscape.pfm", tan=(half, half))
    bs.write(data / "bare.txt", ar=(), picture="landscape.pfm", tan=(half, half))
    shots = [shoot("open", data / "open.txt", (0, 0, 0), 8.4, size, size, 800)]
    for tag in ("bare", "coated"):
        shots.append(shoot(tag, data / f"{tag}.txt", bs.eye(), 60, size, size, 1600, pupil=1.2))
    page = Image.new("RGB", (3 * size + 80, size + 110), PAPER)
    draw = ImageDraw.Draw(page)
    for k, (im, label) in enumerate(zip(shots, ("The scene without the binocular, 8.4 degrees wide", "Through the binocular, no antireflective coatings",
                                                "Through the binocular, coated lenses and prisms"))):
        page.paste(im, (20 + k * (size + 20), 70))
        draw.text((20 + k * (size + 20), 28), label, INK, FONT(22))
    page.save(out / "view.png")


def chart_art(n):
    """Stripe groups, a star of spokes and small print, black on white. Top row first."""
    big = Image.new("L", (n, n), 255)
    draw = ImageDraw.Draw(big)
    u = n / 1000
    cx, cy, r = 285, 330, 215
    for i in range(36):
        a = [math.radians(10 * i + d) for d in (0, 5)]
        draw.polygon([(cx * u, cy * u), *[((cx + r * math.cos(t)) * u, (cy + r * math.sin(t)) * u) for t in np.linspace(*a, 6)]], 0)
    x = 560
    for k, w in enumerate((14, 11, 8.5, 6.5, 5)):
        y = 118 + 88 * k
        for i in range(5):
            draw.rectangle([(x + 2 * w * i) * u, y * u, (x + 2 * w * i + w) * u, (y + 66) * u], 0)
            draw.rectangle([(x + 190) * u, (y + 2 * w * i * 66 / 126) * u, (x + 256) * u, (y + (2 * w * i + w) * 66 / 126) * u], 0) if 0 else None
        for i in range(5):
            h = min(w, 66 / 9)
            draw.rectangle([(x + 190) * u, (y + 2 * h * i) * u, (x + 330) * u, (y + 2 * h * i + h) * u], 0)
    for y, size, text in ((600, 62, "ROOF PRISM 8x25"), (690, 44, "phase coating brings the two"), (756, 34, "halves of the beam back together"),
                          (816, 26, "so that fine detail keeps its contrast"), (866, 20, "small print is the first thing to go")):
        draw.text((72 * u, y * u), text, 0, ImageFont.truetype("arial.ttf", round(size * u)))
    return np.asarray(big, "f4") / 255


def chart():
    """A test chart far away, magnified further so that the effect of the phase coating is visible on a screen."""
    half, size = .0011, 720  # The chart is 2.2 thousandths of a radian wide: 22 cm at 100 m.
    art = .03 + .82 * chart_art(2048)
    art = np.pad(art, 256, "edge")  # Paper beyond the view, for colours that arrive slightly displaced.
    picture("chart.pfm", np.repeat(art[..., None], 3, -1))
    bs.write(data / "chart.txt", picture="chart.pfm", tan=(half * 1.25, half * 1.25))
    vfov = 2 * math.degrees(math.atan(8 * half * .97))
    # Set 0.2 mm aside, because rays exactly along the middle would draw the thin ridge of the roof.
    # A pinhole at the eye point gives the view without blur. The blur of the full beam, lens errors included, follows below.
    cube = shoot("chart", data / "chart.txt", bs.eye() + (.2, 0, 0), vfov, size, size, 1200, cube=True)
    w = weights()
    pitch = 2 * half * .97 / size
    shots, tile = [], 161
    for phase in ((), b.PHASE):
        total = np.zeros((size, size, 3))
        for k, (p, um) in enumerate(zip(spread(phase), bs.BANDS)):
            q = resample(p, um, pitch, tile)
            q /= p.sum()  # The renderer has already counted the light lost on the way.
            q = q[::-1, ::-1]
            plate = np.pad(cube[..., k], tile // 2, "edge")
            m = plate.shape[0] + tile - 1
            full = np.fft.irfft2(np.fft.rfft2(plate, (m, m)) * np.fft.rfft2(q, (m, m)), (m, m))
            total += full[tile - 1:tile - 1 + size, tile - 1:tile - 1 + size, None] * w[k]
        shots.append(total)
    sharp = np.tensordot(cube, w, 1)
    white = np.percentile(sharp[..., 1], 95)
    page = Image.new("RGB", (2 * size + 60, size + 130), PAPER)
    draw = ImageDraw.Draw(page)
    for k, im in enumerate(shots):
        page.paste(encode(im / white * .85), (20 + k * (size + 20), 100))
        draw.text((20 + k * (size + 20), 62), LABELS[k], INK, FONT(24))
    draw.text((20, 18), "A chart 22 cm wide at 100 m through the binocular, enlarged further so the blur shows", INK, FONT(26))
    page.save(out / "chart.png")
    encode(sharp / white * .85).save(data / "chart-no-blur.png")


for name in names:
    globals()[name]()
