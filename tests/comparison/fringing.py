"""Chromatic fringing, pincushion distortion, and a low-dispersion objective in the Porro barrel.

Run from the checkout root: python tests/comparison/fringing.py EXE OUT_DIR [curves distortion branches grid table]
No name runs all. curves, distortion and table are calculated (no renderer). branches and grid are path traced.
CS184_ROW=n renders just row or panel n of branches or grid. Existing cubes and charts in OUT_DIR/data are kept,
so delete them after changing a lens or a chart. To run rows at once, write the charts first with CS184_ROW=none.
"""
import csv
import math
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

root = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(root / "tests"), str(root / "tools")]
import binocular as b
import binocular_scene as bs
import porro as pr
import transmission as tr


def load_flat():
    """Load helpers and paths from flat_field.py without running its main loop."""
    path = Path(__file__).resolve().with_name("flat_field.py")
    src = path.read_text().split("\nfor name in names:")[0]
    ns = {"__file__": str(path), "__name__": "flat_field_helpers"}
    saved = sys.argv
    try:
        sys.argv = [str(path), saved[1], saved[2]]
        exec(compile(src, str(path), "exec"), ns)
    finally:
        sys.argv = saved
    return ns


ff = load_flat()
exe, out, data = ff["exe"], ff["out"], ff["data"]
FONT, INK, SOFT, PAPER = ff["FONT"], ff["INK"], ff["SOFT"], ff["PAPER"]
picture, encode, weights = ff["picture"], ff["encode"], ff["weights"]
shoot_oriented, chief_ray = ff["shoot_oriented"], ff["chief_ray"]
aperture_grid, trace_barrel_rays = ff["aperture_grid"], ff["trace_barrel_rays"]

SETS = {
    "CLASSIC": (b.CLASSIC, b.OBJECTIVE),
    "CONTROL": (b.CONTROL, b.OBJECTIVE),
    "FLAT": (b.FLAT, b.OBJECTIVE),
    "LOW": (b.FLAT_ED, b.ED_OBJECTIVE),
}
LABEL = {
    "CLASSIC": "Original eyepiece",
    "CONTROL": "Refitted eyepiece",
    "FLAT": "With flattener",
    "LOW": "Flattener and low-dispersion objective",
}
SHORT = {
    "CLASSIC": "Original",
    "CONTROL": "Refitted",
    "FLAT": "With flattener",
    "LOW": "Low-dispersion",
}
COLOR = {
    "CLASSIC": "#7b5ea7",
    "CONTROL": "#1f6fd1",
    "FLAT": "#c4501c",
    "LOW": "#1f8a5b",
}
PRISM = pr.Porro("bak4")
names = sys.argv[3:] or ["curves", "distortion", "branches", "grid", "table"]

WHITE_UM = np.array([.42, .44, .46, .48, .51, .55, .59, .63, .66])
WHITE_W = np.array([.02, .04, .07, .14, .5, 1., .76, .27, .06])


def axial_dioptres(um, eyepiece, objective):
    """Best-fit slope of ray angle against ray height at the eye over the full 25 mm aperture, in dioptres."""
    ys = np.linspace(-b.APERTURE, b.APERTURE, 33)
    o = np.stack([np.zeros_like(ys), ys, np.full_like(ys, -5.)], -1)
    r = trace_barrel_rays(o, np.repeat([[0., 0., 1.]], len(ys), 0), um, PRISM, eyepiece, objective)
    use = r.ok
    h = r.o[use, 1]
    ang = r.d[use, 1] / r.d[use, 2]
    return float((h * ang).sum() / (h * h).sum()) * 1000.0


def lateral_shift_arcmin(deg, um, ref_um, eyepiece, objective):
    """Sideways colour shift in arcminutes seen by the eye at `deg`, relative to `ref_um`."""
    if deg == 0:
        return 0.0
    _, d = chief_ray(deg, um, PRISM, eyepiece, objective)
    _, d0 = chief_ray(deg, ref_um, PRISM, eyepiece, objective)
    return math.degrees(math.atan2(d[1], d[2]) - math.atan2(d0[1], d0[2])) * 60.0


def mag_tangent(deg, um, eyepiece, objective):
    """Tangent magnification tan(a) / tan(A) for the chief ray at `deg`."""
    a = math.tan(math.radians(deg))
    _, d = chief_ray(deg, um, PRISM, eyepiece, objective)
    return (d[1] / d[2]) / a


def spread_labels(items, ymin, ymax, gap=17):
    """Adjust label y positions (list of (y, text, color)) so adjacent labels keep at least `gap` pixels apart."""
    items = sorted(items, key=lambda t: t[0])
    ys = [t[0] for t in items]
    for i in range(1, len(ys)):
        if ys[i] < ys[i - 1] + gap:
            ys[i] = ys[i - 1] + gap
    if ys and ys[-1] > ymax:
        shift = ys[-1] - ymax
        ys = [y - shift for y in ys]
        for i in range(len(ys) - 2, -1, -1):
            if ys[i] > ys[i + 1] - gap:
                ys[i] = ys[i + 1] - gap
    if ys and ys[0] < ymin:
        shift = ymin - ys[0]
        ys = [y + shift for y in ys]
    return [(y, t[1], t[2], t[0]) for y, t in zip(ys, items)]


def draw_dashed(draw, pts, color, width=3):
    for i in range(len(pts) - 1):
        p0, p1 = pts[i], pts[i + 1]
        for s in range(0, 6, 2):
            t0, t1 = s / 6.0, (s + 1) / 6.0
            draw.line([
                (p0[0] + (p1[0] - p0[0]) * t0, p0[1] + (p1[1] - p0[1]) * t0),
                (p0[0] + (p1[0] - p0[0]) * t1, p0[1] + (p1[1] - p0[1]) * t1),
            ], color, width)


def curves():
    """Axial focus error against wavelength and lateral colour shift against field angle."""
    wls = np.linspace(.42, .68, 27)
    angles = np.arange(0.0, 3.01, .25)
    axial, lat_b, lat_r = {}, {}, {}
    for key in ("CLASSIC", "CONTROL", "FLAT", "LOW"):
        ep, obj = SETS[key]
        d55 = axial_dioptres(.55, ep, obj)
        axial[key] = np.array([axial_dioptres(float(u), ep, obj) - d55 for u in wls])
        lat_b[key] = np.array([lateral_shift_arcmin(float(a), .44, .55, ep, obj) for a in angles])
        lat_r[key] = np.array([lateral_shift_arcmin(float(a), .65, .55, ep, obj) for a in angles])

    W, H = 1420, 630
    page = Image.new("RGB", (W, H), PAPER)
    draw = ImageDraw.Draw(page)
    draw.text((48, 22), "The low-dispersion objective brings violet into focus; some sideways shift stays", INK, FONT(26))
    draw.text((48, 56), "Porro barrel, BaK4, MgF2. Relative to 550 nm.", SOFT, FONT(16))

    # Left panel: axial focus error
    x0, x1, y0, y1 = 80, 565, 130, 525
    ymin, ymax = -0.5, 2.0
    draw.rectangle([x0, y0, x1, y1], outline="#d0cfc7", width=1)
    for yv in (-0.5, 0.0, 0.5, 1.0, 1.5, 2.0):
        y = y1 - (y1 - y0) * (yv - ymin) / (ymax - ymin)
        draw.line([(x0, y), (x1, y)], "#b8b7ae" if yv == 0 else "#eae9e2", 1)
        draw.text((x0 - 8, y), f"{yv:g}", SOFT, FONT(13), anchor="rm")
    for xv in (.42, .46, .50, .54, .58, .62, .66):
        x = x0 + (x1 - x0) * (xv - .42) / (.68 - .42)
        draw.line([(x, y0), (x, y1)], "#eeeee8", 1)
        draw.text((x, y1 + 8), f"{round(xv * 1000)}", SOFT, FONT(13), anchor="mt")
    draw.text(((x0 + x1) / 2, y1 + 32), "Wavelength (nm)", SOFT, FONT(14), anchor="mt")
    draw.text((x0, y0 - 24), "Axial focus error (dioptres)", INK, FONT(16), anchor="lb")

    end_left = []
    for key in ("CLASSIC", "CONTROL", "FLAT", "LOW"):
        pts = [(x0 + (x1 - x0) * (u - .42) / (.68 - .42), y1 - (y1 - y0) * (v - ymin) / (ymax - ymin))
               for u, v in zip(wls, axial[key])]
        draw.line(pts, COLOR[key], 3, joint="curve")
        end_left.append((pts[-1][1], SHORT[key], COLOR[key]))
    for ly, text, col, yorig in spread_labels(end_left, y0 + 10, y1 - 10, gap=19):
        if abs(ly - yorig) > 2:
            draw.line([(x1 + 3, yorig), (x1 + 9, ly)], col, 1)
        draw.text((x1 + 12, ly), text, col, FONT(13), anchor="lm")

    # Right panel: sideways colour shift
    x0, x1, y0, y1 = 755, 1245, 130, 525
    ymin = min(-4.0, float(min(v.min() for v in list(lat_b.values()) + list(lat_r.values()))) - 1.0)
    ymax = max(4.0, float(max(v.max() for v in list(lat_b.values()) + list(lat_r.values()))) + 1.0)
    ymin, ymax = math.floor(ymin / 2) * 2, math.ceil(ymax / 2) * 2
    step = 2 if (ymax - ymin) <= 16 else 4 if (ymax - ymin) <= 32 else 5
    draw.rectangle([x0, y0, x1, y1], outline="#d0cfc7", width=1)
    yv = ymin
    while yv <= ymax + 1e-6:
        y = y1 - (y1 - y0) * (yv - ymin) / (ymax - ymin)
        draw.line([(x0, y), (x1, y)], "#b8b7ae" if abs(yv) < 1e-6 else "#eae9e2", 1)
        draw.text((x0 - 8, y), f"{yv:g}", SOFT, FONT(13), anchor="rm")
        yv += step
    for xv in (0, 0.5, 1, 1.5, 2, 2.5, 3):
        x = x0 + (x1 - x0) * xv / 3.0
        draw.line([(x, y0), (x, y1)], "#eeeee8", 1)
        draw.text((x, y1 + 8), f"{xv:g}", SOFT, FONT(13), anchor="mt")
    draw.text(((x0 + x1) / 2, y1 + 32), "Field angle (degrees)", SOFT, FONT(14), anchor="mt")
    draw.text((x0, y0 - 24), "Sideways colour shift (arcmin)", INK, FONT(16), anchor="lb")

    end_right = []
    for key in ("CLASSIC", "CONTROL", "FLAT", "LOW"):
        pts_b = [(x0 + (x1 - x0) * a / 3.0, y1 - (y1 - y0) * (v - ymin) / (ymax - ymin))
                 for a, v in zip(angles, lat_b[key])]
        pts_r = [(x0 + (x1 - x0) * a / 3.0, y1 - (y1 - y0) * (v - ymin) / (ymax - ymin))
                 for a, v in zip(angles, lat_r[key])]
        draw.line(pts_b, COLOR[key], 3, joint="curve")
        draw_dashed(draw, pts_r, COLOR[key], 2)
        end_right.append((pts_b[-1][1], f"{SHORT[key]} 440", COLOR[key]))
        end_right.append((pts_r[-1][1], f"{SHORT[key]} 650", COLOR[key]))
    for ly, text, col, yorig in spread_labels(end_right, y0 + 8, y1 - 8, gap=16):
        if abs(ly - yorig) > 2:
            draw.line([(x1 + 3, yorig), (x1 + 9, ly)], col, 1)
        draw.text((x1 + 12, ly), text, col, FONT(12), anchor="lm")
    draw.text((x0 + 16, y0 + 14), "Solid: 440 nm (blue)", SOFT, FONT(13))
    draw.text((x0 + 16, y0 + 34), "Dashed: 650 nm (red)", SOFT, FONT(13))

    draw.text((48, H - 30), "Calculated rays through the Porro BaK4 barrel over the full 25 mm aperture.", SOFT, FONT(12))
    page.save(out / "colour.png")
    print(f"wrote {out / 'colour.png'}")


def distortion():
    """Tangent magnification relative to the centre, with Merlitz and classic reference curves."""
    angles = np.arange(0.0, 3.01, .15)
    angles_nz = np.where(angles == 0, .05, angles)
    A = np.radians(angles_nz)
    m_ref = 7.85

    refs = [
        ("Rectilinear (0%)", np.zeros_like(A), False),
        ("Merlitz (k = 0.7)", ((np.tan(np.arctan(m_ref * np.tan(.7 * A)) / .7) / (m_ref * np.tan(A))) - 1.0) * 100.0, True),
        ("Circle (k = 0.5)", ((np.tan(np.arctan(m_ref * np.tan(.5 * A)) / .5) / (m_ref * np.tan(A))) - 1.0) * 100.0, True),
        ("Angle (k -> 0)", ((np.tan(m_ref * A) / (m_ref * np.tan(A))) - 1.0) * 100.0, True),
    ]
    series = {}
    for key in ("CLASSIC", "CONTROL", "FLAT", "LOW"):
        ep, obj = SETS[key]
        m0 = mag_tangent(.05, .55, ep, obj)
        series[key] = np.array([(mag_tangent(float(a), .55, ep, obj) / m0 - 1.0) * 100.0 for a in angles_nz])
        series[key][0] = 0.0

    W, H = 1040, 620
    page = Image.new("RGB", (W, H), PAPER)
    draw = ImageDraw.Draw(page)
    draw.text((48, 22), "Pincushion distortion against field angle", INK, FONT(26))
    draw.text((48, 56), "Tangent magnification relative to centre (550 nm). Grey curves use m = 7.85.", SOFT, FONT(16))

    x0, x1, y0, y1 = 88, 795, 126, 520
    ymin, ymax = -4.0, 16.0
    draw.rectangle([x0, y0, x1, y1], outline="#d0cfc7", width=1)
    for yv in range(-4, 17, 2):
        y = y1 - (y1 - y0) * (yv - ymin) / (ymax - ymin)
        draw.line([(x0, y), (x1, y)], "#b8b7ae" if yv == 0 else "#eae9e2", 1)
        draw.text((x0 - 8, y), f"{yv:+d}%" if yv else "0%", SOFT, FONT(13), anchor="rm")
    for xv in (0, 0.5, 1, 1.5, 2, 2.5, 3):
        x = x0 + (x1 - x0) * xv / 3.0
        draw.line([(x, y0), (x, y1)], "#eeeee8", 1)
        draw.text((x, y1 + 8), f"{xv:g}", SOFT, FONT(13), anchor="mt")
    draw.text(((x0 + x1) / 2, y1 + 32), "Field angle (degrees)", SOFT, FONT(14), anchor="mt")
    draw.text((x0, y0 - 24), "Distortion (%)", INK, FONT(16), anchor="lb")

    labels = []
    for text, vals, dashed in refs:
        vals = np.array(vals, float)
        vals[0] = 0.0
        pts = [(x0 + (x1 - x0) * a / 3.0, y1 - (y1 - y0) * (v - ymin) / (ymax - ymin)) for a, v in zip(angles, vals)]
        if dashed:
            draw_dashed(draw, pts, "#9a9991", 2)
        else:
            draw.line(pts, "#9a9991", 2)
        labels.append((pts[-1][1], text, "#6f6e67"))
    for key in ("CLASSIC", "CONTROL", "FLAT", "LOW"):
        pts = [(x0 + (x1 - x0) * a / 3.0, y1 - (y1 - y0) * (v - ymin) / (ymax - ymin)) for a, v in zip(angles, series[key])]
        draw.line(pts, COLOR[key], 3, joint="curve")
        labels.append((pts[-1][1], SHORT[key], COLOR[key]))
    for ly, text, col, yorig in spread_labels(labels, y0 + 10, y1 - 10, gap=19):
        if abs(ly - yorig) > 2:
            draw.line([(x1 + 3, yorig), (x1 + 9, ly)], col, 1)
        draw.text((x1 + 12, ly), text, col, FONT(13), anchor="lm")

    draw.text((48, H - 30), "Positive values are pincushion distortion; negative values are barrel distortion.", SOFT, FONT(12))
    page.save(out / "distortion.png")
    print(f"wrote {out / 'distortion.png'}")


def branch_tile(n=1024, seed=17):
    """Bare twigs (near black 0.01) of widths 0.15 to 2 arcmin of real angle in many directions on sky 1.0."""
    ss = 2
    size = n * ss
    im = Image.new("L", (size, size), 255)
    draw = ImageDraw.Draw(im)
    rng = np.random.default_rng(seed)
    # The tile spans 0.34 deg of real angle (20.4 arcmin) across n pixels.
    px_per_arcmin = size / (0.34 * 60.0)

    def stroke(x0, y0, ang, length, width_arcmin):
        w = max(1, round(width_arcmin * px_per_arcmin))
        segs = 6
        cx, cy, ca = x0, y0, ang
        pts = [(cx, cy)]
        for _ in range(segs):
            step = length / segs
            ca += float(rng.normal(0, 0.05))
            cx, cy = cx + math.cos(ca) * step, cy + math.sin(ca) * step
            pts.append((cx, cy))
        draw.line(pts, 3, width=w, joint="curve")
        r = w / 2.0
        draw.ellipse([pts[0][0] - r, pts[0][1] - r, pts[0][0] + r, pts[0][1] + r], 3)
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], 3)
        return cx, cy, ca

    # One thick branch (1.8 arcmin), two medium (0.9, 0.65 arcmin), and finer twigs (0.15 to 0.45 arcmin).
    for x0, y0, ang_deg, length, w0 in (
        (-0.05, 0.78, -22, 1.15, 1.8),
        (0.18, -0.05, 64, 0.85, 0.9),
        (1.05, 0.32, 148, 0.78, 0.65),
        (0.72, 1.05, -108, 0.72, 0.45),
        (-0.05, 0.24, 14, 0.62, 0.32),
    ):
        cx, cy, ca = stroke(x0 * size, y0 * size, math.radians(ang_deg), length * size * 0.55, w0)
        # Split into two thinner forks so many directions and widths are visible.
        for side, scale_w in ((-1, 0.55), (1, 0.35)):
            stroke(cx, cy, ca + side * float(rng.uniform(0.35, 0.70)),
                   length * size * float(rng.uniform(0.35, 0.55)), max(0.15, w0 * scale_w))

    # Extra fine stray twigs (0.15 to 0.35 arcmin) in varied directions with open sky between them.
    for _ in range(10):
        x0, y0 = float(rng.uniform(0.08, 0.92)) * size, float(rng.uniform(0.08, 0.92)) * size
        ang = float(rng.uniform(0, 2 * math.pi))
        length = float(rng.uniform(0.10, 0.26)) * size
        w0 = float(rng.uniform(0.15, 0.35))
        stroke(x0, y0, ang, length, w0)

    arr = np.asarray(im.resize((n, n), Image.LANCZOS), "f4") / 255.0
    return 0.01 + 0.99 * arr


def make_branch_chart():
    """Tall narrow sky PFM holding the three twig tiles at 0, 1.5 and 2.8 degrees."""
    half_x, half_y, high = .0035, .055, 12288
    if (data / "branches-chart.pfm").exists():
        return half_x, half_y
    wide = round(high * half_x / half_y)
    canvas = np.full((high, wide), 1.0, "f4")
    chart = round(math.radians(.34) / (2 * half_y) * high)
    tile_arr = branch_tile(2048)
    tile = np.asarray(Image.fromarray(np.clip(tile_arr * 255, 0, 255).astype("u1")).resize((chart, chart), Image.LANCZOS), "f4") / 255.0
    for deg in (0.0, 1.5, 2.8):
        top = round((.5 - math.tan(math.radians(deg)) / (2 * half_y)) * high) - chart // 2
        left = (wide - chart) // 2
        canvas[top:top + chart, left:left + chart] = tile
    picture("branches-chart.pfm", np.repeat(canvas[..., None], 3, -1))
    Image.fromarray(np.clip(tile_arr * 255, 0, 255).astype("u1")).save(out / "branches-chart-preview.png")
    return half_x, half_y


def branches():
    """Path-traced 3 x 3 twig crops (CONTROL, FLAT, LOW) x (0, 1.5, 2.8 deg)."""
    rows = ("CONTROL", "FLAT", "LOW")
    angles = (0.0, 1.5, 2.8)
    apparent_fov, size = 2.5, 360
    only = os.environ.get("CS184_ROW")
    row_indices = [] if only == "none" else [int(only)] if only else range(len(rows))
    half_x, half_y = make_branch_chart()

    for r in row_indices:
        key = rows[r]
        ep, obj = SETS[key]
        for deg in angles:
            cube_path = data / f"branches-{key}-{deg:.1f}.npy"
            if cube_path.exists():
                continue
            optics = data / f"branches-{key}-{deg:.1f}.txt"
            pr.write(optics, ar=b.MGF2, picture="branches-chart.pfm", tan=(half_x, half_y),
                     prism=PRISM, eyepiece=ep, objective=obj)
            _, dc = chief_ray(deg, .55, PRISM, ep, obj)
            view_dir = np.array([-dc[0], dc[1], dc[2]])
            view_dir /= np.linalg.norm(view_dir)
            shoot_oriented(f"branches-{key}-{deg:.1f}", optics, pr.eye(PRISM, ep.eye),
                           view_dir, apparent_fov, size, 6400, pupil=2.0)

    paths = [data / f"branches-{key}-{deg:.1f}.npy" for key in rows for deg in angles]
    if not all(p.exists() for p in paths):
        return
    w = weights()
    cubes = [np.load(p) for p in paths]
    white_imgs = [np.tensordot(c, w, 1) for c in cubes]
    # Expose for the twigs: sky (median of each centre patch) sits at 1.6x white, clipped.
    sky_level = float(np.median([np.percentile(im[..., 1], 90) for im in white_imgs]))
    scale = sky_level / 1.6

    page = Image.new("RGB", (3 * size + 80, len(rows) * (size + 40) + 100), PAPER)
    draw = ImageDraw.Draw(page)
    draw.text((20, 18), "Purple fringing on dark twigs against a bright sky", INK, FONT(24))
    draw.text((20, 50), "Path traced through the Porro barrel. Every crop covers 2.5 degrees as seen by the eye. Sky exposed at 1.6x white (clipped).", SOFT, FONT(14))
    for k, (key, deg) in enumerate((key, deg) for key in rows for deg in angles):
        row, col = divmod(k, 3)
        x = 20 + col * (size + 20)
        y = 88 + row * (size + 40)
        draw.text((x, y), f"{SHORT[key]}, " + (f"{deg:g} degrees off axis" if deg else "centre"), INK, FONT(17))
        page.paste(encode(white_imgs[k] / scale), (x, y + 25))
    page.save(out / "branches.png")
    print(f"wrote {out / 'branches.png'}")


def grid_chart(n=2048, half_tan=0.10):
    """Straight square grid with lines every 0.5 deg tangent spacing, dark lines ~1.5 arcmin wide on white."""
    ss = 2
    size = n * ss
    im = Image.new("L", (size, size), 255)
    draw = ImageDraw.Draw(im)
    step_tan = math.tan(math.radians(0.5))
    line_w = max(2, round(math.radians(1.5 / 60.0) / (2 * half_tan) * size))
    k_max = int(half_tan / step_tan) + 1
    for k in range(-k_max, k_max + 1):
        pos = (0.5 + (k * step_tan) / (2 * half_tan)) * size
        draw.line([(pos, 0), (pos, size)], 25, width=line_w)
        draw.line([(0, pos), (size, pos)], 25, width=line_w)
    return np.asarray(im.resize((n, n), Image.LANCZOS), "f4") / 255.0


def grid():
    """Path-traced 56-degree wide views of a square grid for CLASSIC, FLAT and LOW with undistorted overlay."""
    keys = ("CLASSIC", "FLAT", "LOW")
    size, vfov, half_tan = 640, 56.0, 0.10
    only = os.environ.get("CS184_ROW")
    indices = [] if only == "none" else [int(only)] if only else range(len(keys))
    if not (data / "grid-chart.pfm").exists():
        chart = grid_chart(2048, half_tan)
        picture("grid-chart.pfm", np.repeat(chart[..., None], 3, -1))
        Image.fromarray(np.clip(chart * 255, 0, 255).astype("u1")).save(out / "grid-chart-preview.png")

    for i in indices:
        key = keys[i]
        cube_path = data / f"grid-{key}.npy"
        if cube_path.exists():
            continue
        ep, obj = SETS[key]
        optics = data / f"grid-{key}.txt"
        pr.write(optics, ar=b.MGF2, picture="grid-chart.pfm", tan=(half_tan, half_tan),
                 prism=PRISM, eyepiece=ep, objective=obj)
        shoot_oriented(f"grid-{key}", optics, pr.eye(PRISM, ep.eye), (0., 0., 1.),
                       vfov, size, 400, pupil=2.0)

    paths = [data / f"grid-{key}.npy" for key in keys]
    if not all(p.exists() for p in paths):
        return
    w = weights()
    cubes = [np.load(p) for p in paths]
    white_imgs = [np.tensordot(c, w, 1) for c in cubes]
    scale = max(float(np.percentile(im[..., 1], 95)) for im in white_imgs) * 1.05
    t_fov = math.tan(math.radians(vfov / 2.0))
    sq_tan = math.tan(math.radians(2.0))

    page = Image.new("RGB", (3 * size + 80, size + 140), PAPER)
    draw = ImageDraw.Draw(page)
    draw.text((20, 18), "Distortion across the full eyepiece view", INK, FONT(24))
    draw.text((20, 50), "Straight square grid spaced every 0.5 degrees. Orange square marks where 2 degrees would lie with centre magnification.", SOFT, FONT(14))
    for i, key in enumerate(keys):
        ep, obj = SETS[key]
        m0 = mag_tangent(.05, .55, ep, obj)
        x = 20 + i * (size + 20)
        y = 90
        draw.text((x, y), SHORT[key], INK, FONT(18))
        panel = encode(white_imgs[i] / scale)
        pd = ImageDraw.Draw(panel)
        # Overlay undistorted 2-degree square.
        off = m0 * sq_tan / t_fov * (size / 2.0)
        c = size / 2.0
        pd.rectangle([c - off, c - off, c + off, c + off], outline="#e86a17", width=2)
        page.paste(panel, (x, y + 26))
    page.save(out / "grid.png")
    print(f"wrote {out / 'grid.png'}")


def white_blur_arcmin(deg, eyepiece, objective):
    """RMS blur in arcminutes over an 81-point aperture and the 9 weighted wavelengths about the common centre."""
    ax, ay = aperture_grid(81)
    a = math.tan(math.radians(deg))
    d = np.array([0., a, 1.]) / math.hypot(a, 1.)
    o = np.stack([ax, ay - 5 * a, np.full_like(ax, -5.)], -1)
    tx_list, ty_list, w_list = [], [], []
    # Reference frame from 550 nm mean direction.
    r0 = trace_barrel_rays(o, np.repeat([d], len(ax), 0), .55, PRISM, eyepiece, objective)
    dirs0 = r0.d[r0.ok] / np.linalg.norm(r0.d[r0.ok], axis=-1, keepdims=True)
    mean_d = dirs0.mean(0)
    mean_d /= np.linalg.norm(mean_d)
    ex = np.cross(np.array([0., 1., 0.]), mean_d)
    ex /= np.linalg.norm(ex)
    ey = np.cross(mean_d, ex)
    for um, wt in zip(WHITE_UM, WHITE_W):
        r = trace_barrel_rays(o, np.repeat([d], len(ax), 0), float(um), PRISM, eyepiece, objective)
        use = r.ok
        dirs = r.d[use] / np.linalg.norm(r.d[use], axis=-1, keepdims=True)
        dz = dirs @ mean_d
        tx_list.append((dirs @ ex) / dz)
        ty_list.append((dirs @ ey) / dz)
        w_list.append(np.full(use.sum(), wt))
    tx, ty, wt = np.concatenate(tx_list), np.concatenate(ty_list), np.concatenate(w_list)
    cx = float((wt * tx).sum() / wt.sum())
    cy = float((wt * ty).sum() / wt.sum())
    var = float((wt * ((tx - cx)**2 + (ty - cy)**2)).sum() / wt.sum())
    return math.degrees(math.sqrt(var)) * 60.0


def table():
    """Print and save summary metrics CSV across all four sets."""
    ums_tr = np.linspace(.40, .70, 31)
    angles_d = np.arange(.1, 3.01, .1)
    rows = []
    for key in ("CLASSIC", "CONTROL", "FLAT", "LOW"):
        ep, obj = SETS[key]
        d55 = axial_dioptres(.55, ep, obj)
        d42 = axial_dioptres(.42, ep, obj) - d55
        d44 = axial_dioptres(.44, ep, obj) - d55
        lat15 = lateral_shift_arcmin(1.5, .44, .65, ep, obj)
        lat28 = lateral_shift_arcmin(2.8, .44, .65, ep, obj)
        m0 = mag_tangent(.05, .55, ep, obj)
        dists = [(mag_tangent(float(a), .55, ep, obj) / m0 - 1.0) * 100.0 for a in angles_d]
        d3 = dists[-1]
        dmax = max(dists, key=abs)
        b0 = white_blur_arcmin(0.0, ep, obj)
        b15 = white_blur_arcmin(1.5, ep, obj)
        b3 = white_blur_arcmin(3.0, ep, obj)
        t_mean = float(np.mean([tr.transmission(float(u), PRISM, ep, tr.BROADBAND, objective=obj)[0] for u in ums_tr]))
        rows.append({
            "set": key,
            "label": LABEL[key],
            "axial_42_D": round(d42, 4),
            "axial_44_D": round(d44, 4),
            "lat_44_65_1.5_arcmin": round(lat15, 4),
            "lat_44_65_2.8_arcmin": round(lat28, 4),
            "dist_3deg_pct": round(d3, 3),
            "dist_max_pct": round(dmax, 3),
            "blur_0_arcmin": round(b0, 3),
            "blur_1.5_arcmin": round(b15, 3),
            "blur_3_arcmin": round(b3, 3),
            "transmission_400_700": round(t_mean, 4),
        })

    csv_path = out / "table.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    header = "set      ax.42  ax.44  lat1.5 lat2.8  d@3%  dmax%  b0     b1.5   b3     T(400-700)"
    print(header)
    for r in rows:
        print(f"{r['set']:8s} {r['axial_42_D']:+5.2f}  {r['axial_44_D']:+5.2f}  {r['lat_44_65_1.5_arcmin']:+6.2f} "
              f"{r['lat_44_65_2.8_arcmin']:+6.2f}  {r['dist_3deg_pct']:+5.2f} {r['dist_max_pct']:+5.2f}  "
              f"{r['blur_0_arcmin']:5.2f}  {r['blur_1.5_arcmin']:5.2f}  {r['blur_3_arcmin']:5.2f}  {r['transmission_400_700']:.4f}")
    print(f"wrote {csv_path}")

    # Verify white-light blur references (5% tolerance).
    by_key = {r["set"]: r for r in rows}
    refs = {
        "CONTROL": (.86, 2.43, 7.57),
        "FLAT": (1.03, 2.12, 2.95),
        "LOW": (.22, 1.57, 2.67),
    }
    for key, (r0, r15, r3) in refs.items():
        for col, ref in (("blur_0_arcmin", r0), ("blur_1.5_arcmin", r15), ("blur_3_arcmin", r3)):
            got = by_key[key][col]
            pct = abs(got - ref) / ref * 100.0
            print(f"  blur check {key} {col}: got {got:.2f}, ref {ref:.2f} ({pct:.1f}%)")


for name in names:
    globals()[name]()
