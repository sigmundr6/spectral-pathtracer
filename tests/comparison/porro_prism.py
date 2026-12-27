"""Porro prism binocular compared with the roof prism binocular of tools/binocular.py.

Run from the checkout root: python tests/comparison/porro_prism.py EXE OUT_DIR [layout view pupil stray light ...]
No name makes all of them.
"""
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw

root = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(root / "tests"), str(root / "tools")]
import binocular as b
import binocular_scene as bs
import porro as pr
import scene_files


def load_roof():
    """Load helpers and paths from roof_prism.py without running its main loop."""
    path = Path(__file__).resolve().with_name("roof_prism.py")
    src = path.read_text().split("for name in names:")[0]
    ns = {"__file__": str(path), "__name__": "roof_prism_helpers"}
    saved = sys.argv
    try:
        sys.argv = [str(path), saved[1], saved[2]]
        exec(compile(src, str(path), "exec"), ns)
    finally:
        sys.argv = saved
    return ns


rp = load_roof()
exe, out, data = rp["exe"], rp["out"], rp["data"]
FONT, INK, SOFT, PAPER = rp["FONT"], rp["INK"], rp["SOFT"], rp["PAPER"]
shoot, picture, landscape, encode, weights = rp["shoot"], rp["picture"], rp["landscape"], rp["encode"], rp["weights"]
names = sys.argv[3:] or ["layout", "view", "pupil", "stray", "light"]


def trace_points(prism, axis, deg, h):
    """Trace one ray in the unshifted barrel frame and return its (x, y, z) vertices."""
    ang = math.radians(deg)
    d = np.zeros(3)
    d[axis] = math.sin(ang)
    d[2] = math.cos(ang)
    o = np.array([1e-3, 1e-3, -14.])
    o[axis] = h - 14 * d[axis]
    r = b.Rays([o], [d], .55)
    seen = [r.o[0].copy()]
    step = r.step
    offset = np.zeros(3)

    def rec(t):
        step(t)
        seen.append(r.o[0].copy() + offset)

    r.step = rec
    for lenses, half in ((b.OBJECTIVE, b.HALF_OBJECTIVE), (b.EYEPIECE, b.HALF_EYEPIECE)):
        for z, radius, glass in lenses:
            r.sphere(z, radius, half, glass, (), polar=False)
        if lenses is b.OBJECTIVE:
            prism.trace(r, (), polar=False)
            offset[:] = prism.shift
            r.step(r.plane_t(np.array([0, 0, b.FOCUS]), np.array([0, 0, 1.])))
    r.step(r.plane_t(np.array([0, 0, b.EYE]), np.array([0, 0, 1.])))
    seen.append(r.o[0].copy() + offset + r.d[0] * 6 / r.d[0, 2])
    return np.array(seen)


def layout():
    """Two equal-scale projections (x-z and y-z) of the Porro barrel with traced rays."""
    prism = pr.Porro()
    a, z1, z2, sz = prism.a, prism.z1, prism.z2, prism.shift[2]
    s, W, H = 6.2, 1740, 620
    page = Image.new("RGB", (W * 2, H * 2), PAPER)
    draw = ImageDraw.Draw(page)
    origins = (65, 925)
    y_mid = 395

    def draw_view(axis, x0, title):
        px = lambda z, u: (2 * (x0 + s * (z + 15)), 2 * (y_mid - s * u))
        off_u = prism.shift[axis]

        def path(pts, color, width):
            draw.line([px(z, u) for u, z in pts], color, width, joint="curve")

        # Lenses: objective at 0, eyepiece shifted by prism.shift.
        for rows, half, dz, du in ((b.OBJECTIVE, b.HALF_OBJECTIVE, 0., 0.),
                                   (b.EYEPIECE, b.HALF_EYEPIECE, sz, off_u)):
            us = np.linspace(-half, half, 60)
            faces = [[(du + u, dz + z + r - math.copysign(math.sqrt(r * r - u * u), r)) for u in us]
                     for z, r, _ in rows]
            for i, (_, _, glass) in enumerate(rows):
                if glass != "air":
                    draw.polygon([px(z, u) for u, z in faces[i] + faces[i + 1][::-1]],
                                 {"bk7": "#dbe8f5", "bak4": "#dbe8f5", "f2": "#c3d5ea", "sf10": "#c3d5ea"}[glass])
            for f in faces:
                path(f, "#5b7fa6", 3)

        # Prisms.
        p1_tri = [(u, z) for u, z in prism.first]
        p2_tri = [(u, z) for u, z in prism.second]
        p1_rect = [(-a, z1), (a, z1), (a, z1 + 2 * a), (-a, z1 + 2 * a)]
        p2_rect = [(a, z2 - 2 * a), (3 * a, z2 - 2 * a), (3 * a, z2), (a, z2)]
        shapes = (p1_tri, p2_rect) if axis == 0 else (p1_rect, p2_tri)
        for poly in shapes:
            draw.polygon([px(z, u) for u, z in poly], "#dff0ea")
            draw.line([px(z, u) for u, z in [*poly, poly[0]]], "#3f8f78", 3)
        face, back = (z1, z1 + prism.groove) if axis == 0 else (z2, z2 - prism.groove)
        draw.line([px(face, a), px(back, a)], INK, 6)

        # Field stop at focus.
        zf = b.FOCUS + sz
        for sg in (-1, 1):
            draw.line([px(zf, off_u + sg * b.FIELD_STOP), px(zf, off_u + sg * 13)], INK, 5)

        # Traced rays: 0 deg blue, 2 deg pink in the plane of the projection.
        for deg, color in ((0, "#1f6fd1"), (2, "#c23f8a")):
            for h in (-12, 0, 12):
                pts = trace_points(prism, axis, deg, h)
                path([(q[axis], q[2]) for q in pts], color, 3)

        text = lambda z, u, t, c=INK, size=16, anchor="mm": draw.text(px(z, u), t, c, FONT(2 * size), anchor=anchor)
        draw.text((2 * x0, 2 * 108), title, INK, FONT(38))
        text(4, -20, "Objective lens")
        if axis == 0:
            text(z1 + a, -20, "Porro prism 1", "#2f7a65")
            text(z2 - a, 46, "Porro prism 2", "#2f7a65")
        else:
            text(z1 + a, -20, "Porro prism 1", "#2f7a65")
            text(z2 - a, 46, "Porro prism 2", "#2f7a65")
        text(zf, off_u + 16, "Focus")
        text(b.EYEPIECE[3][0] + sz, off_u + 16, "Eyepiece")
        text(b.EYE + sz, off_u - 11, "Eye")

    draw.text((80, 38), "One 8x25 Porro barrel from the top and from the side, with traced rays", INK, FONT(52))
    draw.text((80, 106), "Blue: on the axis. Pink: 2 degrees off the axis. Black lines in the long prism faces are the blackened grooves.", SOFT, FONT(30))
    draw_view(0, origins[0], "From the top")
    draw_view(1, origins[1], "From the side")
    page.save(out / "layout.png")


def view():
    """2 x 2 grid: roof and Porro, each uncoated and coated, from the same landscape."""
    half, size = .075, 620
    picture("landscape.pfm", landscape(4096, half) * .62)
    configs = (
        ("roof-bare", lambda p: bs.write(p, ar=(), picture="landscape.pfm", tan=(half, half)), bs.eye(), "Roof prism, uncoated"),
        ("roof-coated", lambda p: bs.write(p, ar=b.MGF2, picture="landscape.pfm", tan=(half, half)), bs.eye(), "Roof prism, coated"),
        ("porro-bare", lambda p: pr.write(p, ar=(), picture="landscape.pfm", tan=(half, half)), pr.eye(), "Porro prism, uncoated"),
        ("porro-coated", lambda p: pr.write(p, ar=b.MGF2, picture="landscape.pfm", tan=(half, half)), pr.eye(), "Porro prism, coated"),
    )
    shots = []
    for tag, write, eye_pos, label in configs:
        path = data / f"{tag}.txt"
        write(path)
        shots.append((shoot(tag, path, eye_pos, 60, size, size, 1600, pupil=1.2), label))
    page = Image.new("RGB", (2 * size + 60, 2 * size + 160), PAPER)
    draw = ImageDraw.Draw(page)
    for k, (im, label) in enumerate(shots):
        row, col = divmod(k, 2)
        x = 20 + col * (size + 20)
        y = 20 + row * (size + 70)
        draw.text((x, y), label, INK, FONT(22))
        page.paste(im, (x, y + 36))
    page.save(out / "view.png")


def forward_porro(a, um, prism):
    """Apparent direction (tan) of a field point at tan a through the middle of the exit pupil."""
    def sign_val():
        r = b.Rays([[.01, 1., -5.]], [[0, 0, 1.]], um)
        b.barrel(r, polar=False, prism=prism)
        return r.o[0, 1]

    s = sign_val()
    lo, hi = -6., 6.
    for _ in range(50):
        h = (lo + hi) / 2
        r = b.Rays([[.01, h - 5 * a, -5.]], [np.array([0, a, 1]) / math.hypot(a, 1)], um)
        b.barrel(r, polar=False, prism=prism)
        if (r.o[0, 1] > 0) == (s > 0):
            hi = h
        else:
            lo = h
    return r.d[0, 1] / r.d[0, 2]


def shoot_target(tag, optics, eye, target, vfov, size, spp, depth=40):
    """Render with an explicit camera target and far clip large enough for 300 mm pupil views."""
    cam, speck = data / f"{tag}.cam", data / "speck.dae"
    scene_files.camera(cam, eye, target, vfov, size, size)
    lines = cam.read_text().splitlines()
    lines[0] = lines[0].rsplit(" ", 1)[0] + " 5000"
    lines[2] = lines[2].rsplit(" ", 1)[0] + " 5000"
    cam.write_text("\n".join(lines) + "\n")
    scene_files.collada(speck, [(np.array([(900., 900, -900), (901, 900, -900), (900, 901, -900), (900, 900, -901)]),
                                 np.array([(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]), (0, 0, 0), "")])
    env = {k: v for k, v in os.environ.items() if not k.startswith("CS184_") or k == "CS184_NVRTC"}
    env.update(CS184_RENDERER="spectral", CS184_OPTICS=str(optics), CS184_SEED="1",
               CS184_SPECTRAL_OUTPUT=str(data / f"{tag}.npy"))
    log = subprocess.run([str(exe), "-s", str(spp), "-a", str(spp), "0", "-l", "1", "-m", str(depth),
                          "-r", str(size), str(size), "-c", cam.as_posix(), "-f", (data / f"{tag}.png").as_posix(),
                          speck.as_posix()], cwd=data, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert log.returncode == 0 and "ms tracing" in log.stdout, log.stdout
    print(tag, [t for t in log.stdout.splitlines() if "ms tracing" in t][0], flush=True)
    return np.load(data / f"{tag}.npy")


NAMES = {"bak4": "BaK4", "bk7": "BK7"}


def stray():
    """The exit pupil and its surroundings, 9 mm wide, with and without the grooves in the long prism faces."""
    bs.pfm(data / "white-pupil.pfm", np.ones((64, 64, 3), "f4"))
    dist, size, images = 300., 420, []
    y, x = np.mgrid[0:size, 0:size]
    radius = np.hypot(x + .5 - size / 2, y + .5 - size / 2) * 9 / size
    for groove in (0., 3.):
        prism, tag = pr.Porro(groove=groove), f"stray-{groove:.0f}"
        pr.write(data / f"{tag}.txt", picture="white-pupil.pfm", tan=(.3, .3), prism=prism)
        target = pr.eye(prism)
        cube = shoot_target(tag, data / f"{tag}.txt", target - (0, 0, dist), target, 2 * math.degrees(math.atan(4.5 / dist)), size, 1200)
        images.append(np.tensordot(cube, weights(), 1))
        im = images[-1][..., 1]
        print(tag, f"light within a 7 mm eye pupil but outside the exit pupil: {im[(radius > 1.65) & (radius < 3.5)].sum() / im[radius < 1.65].sum():.1%}")
    page = Image.new("RGB", (2 * size + 60, size + 80), PAPER)
    draw = ImageDraw.Draw(page)
    for k, (im, label) in enumerate(zip(images, ("Plain prisms", "With blackened grooves"))):
        draw.text((20 + k * (size + 20), 18), label, INK, FONT(22))
        page.paste(encode(im / images[0][size // 2, size // 2, 1] * .9), (20 + k * (size + 20), 54))
    page.save(out / "stray.png")


def pupil():
    """Exit pupil seen from 300 mm behind it, bak4 vs bk7, on axis and 2.5 deg off axis."""
    bs.pfm(data / "white-pupil.pfm", np.ones((64, 64, 3), "f4"))
    dist, size = 300., 420
    vfov = 2 * math.degrees(math.atan(2.5 / dist))  # ~5 mm across the exit pupil
    w = weights()
    cubes, labels = [], []
    for glass in ("bak4", "bk7"):
        prism = pr.Porro(glass)
        optics = data / f"pupil-{glass}.txt"
        pr.write(optics, ar=b.MGF2, picture="white-pupil.pfm", tan=(.3, .3), prism=prism)
        target = pr.eye(prism)
        apparent = forward_porro(math.tan(math.radians(2.5)), .55, prism)
        ang = math.atan(apparent)
        for tag, eye_pos, title in (
            (f"pupil-{glass}-0", target + np.array([0., 0., -dist]), f"{NAMES[glass]} prisms, straight ahead"),
            (f"pupil-{glass}-25", target + dist * np.array([0., -math.sin(ang), -math.cos(ang)]),
             f"{NAMES[glass]} prisms, 2.5 degrees off axis"),
        ):
            cubes.append(shoot_target(tag, optics, eye_pos, target, vfov, size, 1200))
            labels.append(title)
    images = [np.tensordot(c, w, 1) for c in cubes]
    top = max(float(np.percentile(im, 99)) for im in images)
    page = Image.new("RGB", (2 * size + 60, 2 * size + 160), PAPER)
    draw = ImageDraw.Draw(page)
    for k, (im, label) in enumerate(zip(images, labels)):
        row, col = divmod(k, 2)
        x = 20 + col * (size + 20)
        y = 20 + row * (size + 70)
        draw.text((x, y), label, INK, FONT(22))
        page.paste(encode(im / top * .9), (x, y + 36))
    page.save(out / "pupil.png")


def light():
    """Calculated axial transmission from 400 to 700 nm for roof and Porro, uncoated and coated."""
    ums = np.linspace(.4, .7, 61)
    series = (
        ("Roof, uncoated", "#c4501c", True, None, ()),
        ("Roof, coated", "#c4501c", False, None, b.MGF2),
        ("Porro, uncoated", "#1f6fd1", True, pr.Porro(), ()),
        ("Porro, coated", "#1f6fd1", False, pr.Porro(), b.MGF2),
    )
    curves = []
    for label, color, dashed, prism, ar in series:
        vals = []
        for um in ums:
            r = b.Rays([[2., 3., -5.]], [[0, 0, 1.]], float(um))
            b.barrel(r, ar=ar, prism=prism)
            vals.append(float((abs(r.P[0, :2, :2])**2).sum() / 2))
        vals = np.array(vals)
        print(f"{label}: mean {100 * vals.mean():.2f}% (400-700 nm)")
        curves.append((label, color, dashed, vals))

    W, H = 980, 560
    page = Image.new("RGB", (W, H), PAPER)
    draw = ImageDraw.Draw(page)
    x0, x1, y0, y1 = 80, W - 40, 100, H - 70
    draw.text((40, 22), "Calculated transmission along the axis (400 to 700 nm)", INK, FONT(26))
    draw.text((40, 56), "Solid: MgF2 coated. Dashed: uncoated.", SOFT, FONT(16))

    for t in range(0, 101, 25):
        y = y1 - (y1 - y0) * t / 100
        draw.line([(x0, y), (x1, y)], "#e1e0d9", 1)
        draw.text((x0 - 10, y), f"{t}%", SOFT, FONT(14), anchor="rm")
    for nm in range(400, 701, 50):
        x = x0 + (x1 - x0) * (nm - 400) / 300
        draw.line([(x, y0), (x, y1)], "#eeeee8", 1)
        draw.text((x, y1 + 10), f"{nm}", SOFT, FONT(14), anchor="mt")
    draw.text(((x0 + x1) / 2, y1 + 36), "Wavelength (nm)", SOFT, FONT(15), anchor="mt")

    for k, (label, color, dashed, vals) in enumerate(curves):
        pts = [(x0 + (x1 - x0) * (um - .4) / .3, y1 - (y1 - y0) * v) for um, v in zip(ums, vals)]
        if dashed:
            for i in range(0, len(pts) - 1, 2):
                draw.line([pts[i], pts[i + 1]], color, 3)
        else:
            draw.line(pts, color, 3, joint="curve")
        lx, ly = x1 - 240, y1 - 115 + k * 24
        if dashed:
            draw.line([(lx, ly), (lx + 12, ly)], color, 3)
            draw.line([(lx + 18, ly), (lx + 30, ly)], color, 3)
        else:
            draw.line([(lx, ly), (lx + 30, ly)], color, 3)
        draw.text((lx + 40, ly), f"{label} ({100 * vals.mean():.1f}%)", INK, FONT(15), anchor="lm")

    page.save(out / "light.png")


for name in names:
    globals()[name]()
