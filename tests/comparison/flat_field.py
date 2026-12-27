"""Field-flattened eyepiece compared with a refitted control eyepiece in the Porro barrel.

Run from the checkout root: python tests/comparison/flat_field.py EXE OUT_DIR [curves view]
No name makes both. curves is calculated (no renderer). view is path traced.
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
picture, encode, weights = rp["picture"], rp["encode"], rp["weights"]
LABEL = {"CONTROL": "Without flattener", "FLAT": "With flattener"}
names = sys.argv[3:] or ["curves", "view"]


def trace_barrel_rays(o, d, um, prism, eyepiece, objective=b.OBJECTIVE):
    """Trace rays through the Porro barrel (polar=False) to the eye plane."""
    r = b.Rays(o, d, um)
    b.barrel(r, ar=b.MGF2, polar=False, prism=prism, eyepiece=eyepiece, objective=objective)
    return r


def aperture_grid(n=81):
    """Uniform-ish circular grid of approximately n points over the 25 mm entrance aperture."""
    # Golden-angle sunflower disc gives an exact 81-point uniform circular grid.
    k = np.arange(n)
    rad = b.APERTURE * np.sqrt((k + 0.5) / n)
    ang = k * (math.pi * (3 - math.sqrt(5)))
    return rad * np.cos(ang), rad * np.sin(ang)


def chief_ray(deg, um, prism, eyepiece, objective=b.OBJECTIVE):
    """Find the ray along field angle `deg` in +y passing through (0, 0, eyepiece.eye)."""
    a = math.tan(math.radians(deg))
    d = np.array([0., a, 1.]) / math.hypot(a, 1.)
    r0 = trace_barrel_rays([[0., 1., -5.]], [[0., 0., 1.]], um, prism, eyepiece, objective)
    sgn = r0.o[0, 1] > 0
    lo, hi = -8., 8.
    for _ in range(52):
        h = (lo + hi) / 2
        r = trace_barrel_rays([[0., h - 5 * a, -5.]], [d], um, prism, eyepiece, objective)
        if (r.o[0, 1] > 0) == sgn:
            hi = h
        else:
            lo = h
    return h, r.d[0]


def focus_error_dioptres(deg, um, prism, eyepiece, eps=1e-3):
    """Tangential and sagittal focus error in dioptres via close ray pairs at the aperture centre."""
    a = math.tan(math.radians(deg))
    d = np.array([0., a, 1.]) / math.hypot(a, 1.)
    base = np.array([0., -5 * a, -5.])
    pts = np.array([base + [eps, 0., 0.], base - [eps, 0., 0.], base + [0., eps, 0.], base - [0., eps, 0.]])
    r = trace_barrel_rays(pts, np.repeat([d], 4, 0), um, prism, eyepiece)
    ez = r.d.mean(0)
    ez /= np.linalg.norm(ez)
    ex = np.cross(np.array([0., 1., 0.]), ez)
    ex /= np.linalg.norm(ex)
    ey = np.cross(ez, ex)

    # Sagittal (x pair: indices 0, 1), tangential (y pair: indices 2, 3).
    ds_pos = float(np.dot(r.o[0] - r.o[1], ex))
    ds_ang = float(np.dot(r.d[0] / np.dot(r.d[0], ez) - r.d[1] / np.dot(r.d[1], ez), ex))
    dt_pos = float(np.dot(r.o[2] - r.o[3], ey))
    dt_ang = float(np.dot(r.d[2] / np.dot(r.d[2], ez) - r.d[3] / np.dot(r.d[3], ez), ey))
    return (dt_ang / dt_pos) * 1000.0, (ds_ang / ds_pos) * 1000.0


def spot_stats(deg, um, prism, eyepiece, k0=0.0):
    """RMS blur in arcminutes (unrefocused at k0, and best refocus with linear slope k)."""
    ax, ay = aperture_grid(81)
    a = math.tan(math.radians(deg))
    d = np.array([0., a, 1.]) / math.hypot(a, 1.)
    o = np.stack([ax, ay - 5 * a, np.full_like(ax, -5.)], -1)
    r = trace_barrel_rays(o, np.repeat([d], len(ax), 0), um, prism, eyepiece)
    use = r.ok
    dirs = r.d[use] / np.linalg.norm(r.d[use], axis=-1, keepdims=True)
    mean_d = dirs.mean(0)
    mean_d /= np.linalg.norm(mean_d)
    ex = np.cross(np.array([0., 1., 0.]), mean_d)
    ex /= np.linalg.norm(ex)
    ey = np.cross(mean_d, ex)

    pos = r.o[use] - r.o[use].mean(0)
    px, py = pos @ ex, pos @ ey
    # Transverse angle relative to mean direction (radians).
    tx = (dirs @ ex) / (dirs @ mean_d)
    ty = (dirs @ ey) / (dirs @ mean_d)

    # Unrefocused (with centre defocus k0 removed).
    rx0, ry0 = tx - k0 * px, ty - k0 * py
    rms0 = math.degrees(math.sqrt((rx0**2 + ry0**2).mean())) * 60.0

    # Best refocus: remove linear part angle = k * position with one k.
    denom = (px**2 + py**2).sum()
    k = float((tx * px + ty * py).sum() / denom) if denom > 0 else 0.0
    rx, ry = tx - k * px, ty - k * py
    rms_best = math.degrees(math.sqrt((rx**2 + ry**2).mean())) * 60.0
    return rms0, rms_best, k


def curves():
    """Calculated rms blur and tangential/sagittal focus error across 0 to 3 degrees."""
    prism = pr.Porro("bak4")
    um = 0.55
    angles = np.arange(0.0, 3.01, 0.25)
    results = {}

    for name, ep in (("CONTROL", b.CONTROL), ("FLAT", b.FLAT)):
        blur0, blur_best, dt_list, ds_list = [], [], [], []
        for deg in angles:
            r0, rb, _ = spot_stats(float(deg), um, prism, ep, k0=0.0)
            dt, ds = focus_error_dioptres(float(deg), um, prism, ep)
            blur0.append(r0)
            blur_best.append(rb)
            dt_list.append(dt)
            ds_list.append(ds)
        results[name] = (np.array(blur0), np.array(blur_best), np.array(dt_list), np.array(ds_list))
        idx = [0, 4, 8, 12]
        print(f"{name} unrefocused blur (arcmin) at 0, 1, 2, 3 deg: "
              + " ".join(f"{blur0[i]:.2f}" for i in idx))
        print(f"{name} best refocus blur (arcmin) at 0, 1, 2, 3 deg: "
              + " ".join(f"{blur_best[i]:.2f}" for i in idx))
        print(f"{name} at 3 deg: tangential {dt_list[-1]:.2f} D, sagittal {ds_list[-1]:.2f} D")
        for mdeg in (0.5, 3.0):
            _, dc = chief_ray(mdeg, um, prism, ep)
            mag = math.degrees(math.atan2(dc[1], dc[2])) / mdeg
            print(f"{name} magnification at {mdeg} deg: {mag:.3f}x")

    # Draw two-panel figure.
    W, H = 1280, 620
    page = Image.new("RGB", (W, H), PAPER)
    draw = ImageDraw.Draw(page)
    draw.text((48, 22), "Field-flattened eyepiece cuts edge blur and field curvature", INK, FONT(28))
    draw.text((48, 58), "Porro barrel, BaK4, MgF2, 550 nm. Blue: without the flattener lens. Orange: with it.", SOFT, FONT(16))

    colors = {"CONTROL": "#1f6fd1", "FLAT": "#c4501c"}
    panels = (
        (80, 590, 135, 520, "RMS blur seen by the eye (arcmin)", 0, 9, 2),
        (710, 1220, 135, 520, "Focus error (dioptres)", -3, 1, 1),
    )

    for p_idx, (x0, x1, y0, y1, ylabel, ymin, ymax, ystep) in enumerate(panels):
        draw.rectangle([x0, y0, x1, y1], outline="#d0cfc7", width=1)
        for yv in range(ymin, ymax + 1, ystep):
            y = y1 - (y1 - y0) * (yv - ymin) / (ymax - ymin)
            col = "#b8b7ae" if yv == 0 else "#eae9e2"
            draw.line([(x0, y), (x1, y)], col, 1)
            draw.text((x0 - 8, y), f"{yv}", SOFT, FONT(13), anchor="rm")
        for xv in (0, 0.5, 1, 1.5, 2, 2.5, 3):
            x = x0 + (x1 - x0) * xv / 3.0
            draw.line([(x, y0), (x, y1)], "#eeeee8", 1)
            draw.text((x, y1 + 8), f"{xv:g}", SOFT, FONT(13), anchor="mt")
        draw.text(((x0 + x1) / 2, y1 + 32), "Field angle (degrees)", SOFT, FONT(14), anchor="mt")
        draw.text((x0, y0 - 24), ylabel, INK, FONT(16), anchor="lb")

        def draw_series(vals, color, dashed=False):
            pts = [(x0 + (x1 - x0) * a / 3.0, y1 - (y1 - y0) * (v - ymin) / (ymax - ymin))
                   for a, v in zip(angles, vals)]
            if dashed:
                for i in range(len(pts) - 1):
                    p0, p1 = pts[i], pts[i + 1]
                    for s in range(0, 6, 2):
                        t0, t1 = s / 6.0, (s + 1) / 6.0
                        draw.line([(p0[0] + (p1[0] - p0[0]) * t0, p0[1] + (p1[1] - p0[1]) * t0),
                                   (p0[0] + (p1[0] - p0[0]) * t1, p0[1] + (p1[1] - p0[1]) * t1)], color, 3)
            else:
                draw.line(pts, color, 3, joint="curve")

        for name in ("CONTROL", "FLAT"):
            b0, bb, dt, ds = results[name]
            c = colors[name]
            if p_idx == 0:
                draw_series(b0, c, dashed=False)
                draw_series(bb, c, dashed=True)
            else:
                draw_series(dt, c, dashed=False)
                draw_series(ds, c, dashed=True)

        if p_idx == 0:
            draw.text((x0 + 18, y0 + 18), "Solid: focused for centre", SOFT, FONT(13))
            draw.text((x0 + 18, y0 + 38), "Dashed: best refocus", SOFT, FONT(13))
        else:
            draw.text((x0 + 18, y1 - 44), "Solid: tangential", SOFT, FONT(13))
            draw.text((x0 + 18, y1 - 24), "Dashed: sagittal", SOFT, FONT(13))

    draw.text((48, H - 30), "Calculated 81-point circular aperture trace through the Porro BaK4 barrel.", SOFT, FONT(12))
    page.save(out / "curves.png")


def chart_tile(n=1024):
    """Dark-on-white test chart tile with Siemens star, small stripes and letters 'E F P T O Z'."""
    im = Image.new("L", (n, n), 245)
    draw = ImageDraw.Draw(im)
    u = n / 1000.0
    # Siemens star.
    cx, cy, r = 300, 340, 210
    for i in range(36):
        a0, a1 = math.radians(10 * i), math.radians(10 * i + 5)
        draw.polygon([(cx * u, cy * u),
                      *(( (cx + r * math.cos(t)) * u, (cy + r * math.sin(t)) * u ) for t in np.linspace(a0, a1, 6))], 20)
    # Vertical and horizontal stripes.
    x = 560
    for k, w in enumerate((18, 13, 9, 6, 4)):
        y = 140 + 82 * k
        for i in range(5):
            draw.rectangle([(x + 2 * w * i) * u, y * u, (x + 2 * w * i + w) * u, (y + 56) * u], 20)
            draw.rectangle([(x + 210) * u, (y + 2 * w * i * 0.5) * u, (x + 360) * u, (y + (2 * w * i + w) * 0.5) * u], 20)
    # Eye-chart letters.
    draw.text((500 * u, 740 * u), "E F P T O Z", 20, FONT(round(115 * u)), anchor="mm")
    return np.asarray(im, "f4") / 255.0


def shoot_oriented(tag, optics, eye_pos, direction, vfov, size, spp, pupil=2.0, depth=40):
    """Render with camera at `eye_pos` looking along `direction`, focused at infinity with lens radius `pupil`."""
    cam, speck = data / f"{tag}.cam", data / "speck.dae"
    target = np.asarray(eye_pos, float) + np.asarray(direction, float) * 100.0
    scene_files.camera(cam, eye_pos, target, vfov, size, size)
    scene_files.collada(speck, [(np.array([(900., 900, -900), (901, 900, -900), (900, 901, -900), (900, 900, -901)]),
                                 np.array([(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]), (0, 0, 0), "")])
    env = {k: v for k, v in os.environ.items() if not k.startswith("CS184_") or k == "CS184_NVRTC"}
    env.update(CS184_RENDERER="spectral", CS184_OPTICS=str(optics), CS184_SEED="1",
               CS184_SPECTRAL_OUTPUT=str(data / f"{tag}.npy"))
    log = subprocess.run([str(exe), "-s", str(spp), "-a", str(spp), "0", "-l", "1", "-m", str(depth),
                          "-r", str(size), str(size), "-b", str(pupil), "-d", "1e6", "-c", cam.as_posix(), "-f", (data / f"{tag}.png").as_posix(),
                          speck.as_posix()], cwd=data, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert log.returncode == 0 and "ms tracing" in log.stdout, log.stdout
    print(tag, [t for t in log.stdout.splitlines() if "ms tracing" in t][0], flush=True)
    return np.load(data / f"{tag}.npy")


def view():
    """Path-traced 2 x 3 crops (CONTROL, FLAT) x (0, 1.5, 2.8 deg) in white light and 555 nm green."""
    prism = pr.Porro("bak4")
    angles = (0.0, 1.5, 2.8)
    apparent_fov = 2.5
    size = 360
    # One tall, narrow picture holds all three charts, so its pixels stay finer than the eye's view of them.
    half_x, half_y, high = .0035, .055, 12288
    wide = round(high * half_x / half_y)
    canvas = np.full((high, wide), .96, "f4")
    chart = round(math.radians(.29) / (2 * half_y) * high)
    tile = np.asarray(Image.fromarray((chart_tile(2048) * 255).astype("u1")).resize((chart, chart), Image.LANCZOS), "f4") / 255
    for deg in angles:
        top = round((.5 - math.tan(math.radians(deg)) / (2 * half_y)) * high) - chart // 2
        left = (wide - chart) // 2
        canvas[top:top + chart, left:left + chart] = tile
    picture("flat-chart.pfm", np.repeat(canvas[..., None], 3, -1))

    w = weights()
    g_band = int(np.argmin(abs(bs.BANDS - 0.555)))
    cubes = []
    for row_name, ep in (("CONTROL", b.CONTROL), ("FLAT", b.FLAT)):
        for deg in angles:
            optics = data / f"flat-{row_name}-{deg:.1f}.txt"
            pr.write(optics, ar=b.MGF2, picture="flat-chart.pfm", tan=(half_x, half_y), prism=prism, eyepiece=ep)
            _, dc = chief_ray(deg, 0.55, prism, ep)
            # Turn barrel direction to renderer frame: (x, y, z) -> (-x, y, -z), looking outward from eye.
            view_dir = np.array([-dc[0], dc[1], dc[2]])
            view_dir /= np.linalg.norm(view_dir)
            cube = shoot_oriented(f"flat-{row_name}-{deg:.1f}", optics, pr.eye(prism, ep.eye), view_dir,
                                  apparent_fov, size, 6400, pupil=2.0)
            cubes.append((row_name, deg, cube))

    white_imgs = [np.tensordot(c, w, 1) for _, _, c in cubes]
    scale = max(float(np.percentile(im[..., 1], 98)) for im in white_imgs) * 1.08

    for suffix, title, subtitle, green_only in (
        ("view.png", "The flattener keeps the edge of the view sharper",
         "Path traced through the Porro barrel in white light. Every picture covers 2.5 degrees as seen by the eye.", False),
        ("view-green.png", "The same in one colour only, so colour fringes play no part",
         f"Band nearest 555 nm ({bs.BANDS[g_band] * 1000:.0f} nm) shown in grey.", True),
    ):
        page = Image.new("RGB", (3 * size + 80, 2 * size + 170), PAPER)
        draw = ImageDraw.Draw(page)
        draw.text((20, 18), title, INK, FONT(24))
        draw.text((20, 50), subtitle, SOFT, FONT(15))
        for k, (row_name, deg, cube) in enumerate(cubes):
            row, col = divmod(k, 3)
            x = 20 + col * (size + 20)
            y = 88 + row * (size + 42)
            draw.text((x, y), f"{LABEL[row_name]}, " + (f"{deg:g} degrees off axis" if deg else "centre"), INK, FONT(18))
            if green_only:
                g_im = cube[..., g_band] / scale
                im = encode(np.repeat(g_im[..., None], 3, -1))
            else:
                im = encode(white_imgs[k] / scale)
            page.paste(im, (x, y + 26))
        page.save(out / suffix)


for name in names:
    globals()[name]()
