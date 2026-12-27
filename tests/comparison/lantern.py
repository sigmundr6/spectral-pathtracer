"""Sunlit lantern: fringing at a very bright edge, and whether it needs HDR.

Run from the checkout root: python tests/comparison/lantern.py EXE OUT_DIR [scene views page]
No name runs all in order. Existing outputs in OUT_DIR/data are kept.
CS184_ROW=n renders only the n-th entry of views; CS184_ROW=none writes canvases and optics only.
"""
import csv
import math
import os
from pathlib import Path
import re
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
import transmission as tr


def load_fringing():
    """Load helpers and paths from fringing.py without running its main loop."""
    path = Path(__file__).resolve().with_name("fringing.py")
    src = path.read_text().split("\nfor name in names:")[0]
    ns = {"__file__": str(path), "__name__": "fringing_helpers"}
    saved = sys.argv
    try:
        sys.argv = [str(path), saved[1], saved[2]]
        exec(compile(src, str(path), "exec"), ns)
    finally:
        sys.argv = saved
    return ns


fr = load_fringing()
exe, out, data = fr["exe"], fr["out"], fr["data"]
FONT, INK, SOFT, PAPER = fr["FONT"], fr["INK"], fr["SOFT"], fr["PAPER"]
picture, weights = fr["picture"], fr["weights"]
shoot_oriented, chief_ray = fr["shoot_oriented"], fr["chief_ray"]
SETS, PRISM, COLOR = fr["SETS"], fr["PRISM"], fr["COLOR"]
SHORT = {"FLAT": "Standard objective", "LOW": "Low-dispersion objective"}
spread_labels = fr["spread_labels"]
names = sys.argv[3:] or ["scene", "views", "page"]

FIELD = 2.6
LANTERN_SPAN = 1.9
ROT_DEG = 22.0
EDGE_Y = 0.345
BACKDROP_GAIN = 8.0
PUPIL = 2.0  # Eye pupil radius, mm. The 3.2 mm wide beam fits inside.
LUMA = np.array([0.2126, 0.7152, 0.0722])
DIST = 0.70 / math.tan(math.radians(LANTERN_SPAN / 2.0))
HALF_TAN = math.tan(math.radians(FIELD / 2.0))
METAL_XML = (
    "<rough_film><alpha>0.10</alpha><thickness_nm>0</thickness_nm>"
    "<film_ior>1.5</film_ior><substrate_eta>1.5 1.5 1.5</substrate_eta>"
    "<substrate_k>0.15 0.15 0.15</substrate_k></rough_film>"
)
METAL_RGB = (0.04, 0.04, 0.04)
PANE_RGB = (0.75, 0.71, 0.60)
BELL_PTS = np.array([
    (0.50, 0.00), (0.485, 0.02), (0.43, 0.06), (0.39, 0.12), (0.365, 0.20),
    (0.345, 0.28), (0.325, 0.34), (0.29, 0.385), (0.23, 0.415), (0.16, 0.43),
])
VIEWS = [
    ("whole", "FLAT", 0.0, 18.0, 720, 1600, False),
    ("whole", "LOW", 0.0, 18.0, 720, 1600, False),
    ("edge0", "FLAT", 0.0, 4.0, 480, 6400, False),
    ("edge0", "LOW", 0.0, 4.0, 480, 6400, False),
    ("edge2", "FLAT", 2.2, 4.0, 480, 6400, False),
    ("edge2", "LOW", 2.2, 4.0, 480, 6400, False),
    ("clip0", "FLAT", 0.0, 4.0, 480, 6400, True),
]
BANDS_NM = bs.BANDS * 1000.0
VIOLET_MASK = (BANDS_NM >= 400.0) & (BANDS_NM <= 450.0)
GREEN_MASK = (BANDS_NM >= 520.0) & (BANDS_NM <= 580.0)


def encode(rgb):
    """sRGB. Violet outside its gamut moves towards grey at the same luminance instead of losing its negative green."""
    grey = np.maximum(rgb @ LUMA, 0)[..., None]
    low = np.minimum(rgb.min(-1, keepdims=True), 0)
    return fr["encode"](grey + (rgb - grey) * np.where(low < 0, grey / np.maximum(grey - low, 1e-12), 1))


def rot_y(deg=ROT_DEG):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])


def monotone_interp(y_src, x_src, y_dst):
    """Fritsch-Carlson monotone cubic interpolation of x(y)."""
    h = np.diff(y_src)
    d = np.diff(x_src) / h
    m = np.zeros_like(x_src)
    m[0], m[-1] = d[0], d[-1]
    for i in range(1, len(x_src) - 1):
        if d[i - 1] * d[i] > 0:
            w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
            m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])
    idx = np.clip(np.searchsorted(y_src, y_dst, side="right") - 1, 0, len(h) - 1)
    t = (y_dst - y_src[idx]) / h[idx]
    h00 = 2 * t**3 - 3 * t**2 + 1
    h10 = t**3 - 2 * t**2 + t
    h01 = -2 * t**3 + 3 * t**2
    h11 = t**3 - t**2
    return h00 * x_src[idx] + h10 * h[idx] * m[idx] + h01 * x_src[idx + 1] + h11 * h[idx] * m[idx + 1]


def bell_profile(steps=48):
    y_dst = np.linspace(BELL_PTS[0, 1], BELL_PTS[-1, 1], steps + 1)
    w_dst = monotone_interp(BELL_PTS[:, 1], BELL_PTS[:, 0], y_dst)
    return w_dst, y_dst


def cells(cols, rows):
    """Triangles of a grid of points stored row by row, counterclockwise when columns run right and rows up."""
    k = (np.arange(rows)[:, None] * (cols + 1) + np.arange(cols)).ravel()
    return np.concatenate([np.stack([k, k + 1, k + cols + 2], -1), np.stack([k, k + cols + 2, k + cols + 1], -1)])


def spread(n):
    """0 to 1 in n steps plus a hairline cell at each end. The mesh loader's vertex normals are wrong on the rim of an open
    patch, so the wrong ones are kept inside a strip far thinner than a pixel."""
    s = np.linspace(0.0, 1.0, n + 1)
    return np.concatenate([[0.0, 2e-4], s[1:-1], [1 - 2e-4, 1.0]])


def quad_obj(p0, p1, p2, p3, rgb, extra):
    """Single flat quad with CCW winding seen from outside."""
    s = spread(2)
    u, v = (g[..., None] for g in np.meshgrid(s, s))
    p0, p1, p2, p3 = (np.asarray(p, float) for p in (p0, p1, p2, p3))
    pts = ((p0 * (1 - u) + p1 * u) * (1 - v) + (p3 * (1 - u) + p2 * u) * v).reshape(-1, 3)
    return (pts, cells(len(s) - 1, len(s) - 1), rgb, extra)


def box_faces(x0, x1, y0, y1, z0, z1, rgb, extra):
    """Six separate flat faces of an axis-aligned box, CCW from outside."""
    return [
        quad_obj((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1), rgb, extra),
        quad_obj((x1, y0, z0), (x0, y0, z0), (x0, y1, z0), (x1, y1, z0), rgb, extra),
        quad_obj((x1, y0, z1), (x1, y0, z0), (x1, y1, z0), (x1, y1, z1), rgb, extra),
        quad_obj((x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0), rgb, extra),
        quad_obj((x0, y1, z1), (x1, y1, z1), (x1, y1, z0), (x0, y1, z0), rgb, extra),
        quad_obj((x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1), rgb, extra),
    ]


def tapered_side(w0, y0, w1, y1, s0, s1, side_idx, rgb, extra):
    """One face of a frustum between bottom (w0, y0) and top (w1, y1), spanning [s0, s1] of width."""
    def pt(w, y, s):
        if side_idx == 0:  # front (+z)
            return (s * w, y, w)
        if side_idx == 1:  # right (+x)
            return (w, y, -s * w)
        if side_idx == 2:  # back (-z)
            return (-s * w, y, -w)
        return (-w, y, s * w)  # left (-x)
    return quad_obj(pt(w0, y0, s0), pt(w0, y0, s1), pt(w1, y1, s1), pt(w1, y1, s0), rgb, extra)


def build_lantern_objects():
    """Return list of (points, triangles, rgb, extra) for the lantern rotated by ROT_DEG."""
    R = rot_y(ROT_DEG)
    objs = []
    y_prof = BELL_PTS[-1, 1] * spread(48)
    w_prof = monotone_interp(BELL_PTS[:, 1], BELL_PTS[:, 0], y_prof)
    n = len(w_prof)

    # Cap: 4 curved sides, each its own object for sharp corners and smooth profile.
    for side in range(4):
        pts, s = [], spread(24)[:, None]
        for w, y in zip(w_prof, y_prof):
            if side == 0:
                a, b_pt = (-w, y, w), (w, y, w)
            elif side == 1:
                a, b_pt = (w, y, w), (w, y, -w)
            elif side == 2:
                a, b_pt = (w, y, -w), (-w, y, -w)
            else:
                a, b_pt = (-w, y, -w), (-w, y, w)
            pts.extend(np.array(a) * (1 - s) + np.array(b_pt) * s)
        objs.append((np.array(pts, float), cells(len(s) - 1, n - 1), METAL_RGB, METAL_XML))

    # Eave rim (y -0.03 to 0, half 0.50) and closed underside.
    for side in range(4):
        objs.append(tapered_side(0.50, -0.03, 0.50, 0.0, -1.0, 1.0, side, METAL_RGB, METAL_XML))
    objs.append(quad_obj((-0.50, -0.03, -0.50), (0.50, -0.03, -0.50), (0.50, -0.03, 0.50), (-0.50, -0.03, 0.50),
                         METAL_RGB, METAL_XML))
    # Flat square on top of cap.
    objs.append(quad_obj((-0.16, 0.43, 0.16), (0.16, 0.43, 0.16), (0.16, 0.43, -0.16), (-0.16, 0.43, -0.16),
                         METAL_RGB, METAL_XML))

    # Chimney cylinder (r=0.12, y=0.43..0.60, 64 segments) and cone cap (r=0.15, y=0.60..0.70).
    segs = 64
    ang = np.linspace(0.0, 2.0 * math.pi, segs, endpoint=False)
    circle = np.stack([np.cos(ang), 0 * ang, np.sin(ang)], -1)

    def turned(rings, tip=None):
        """Surface of revolution through rings (radius, y) listed upwards, closed by a tip."""
        pts = [q * circle + (0, y, 0) for q, y in rings]
        k = np.arange(segs)
        j = (k + 1) % segs
        tris = [np.concatenate([np.stack([m + k, m + segs + k, m + segs + j], -1), np.stack([m + k, m + segs + j, m + j], -1)])
                for m in segs * np.arange(len(rings) - 1)]
        if tip is not None:
            m = segs * (len(rings) - 1)
            pts.append(np.array([[0.0, tip, 0.0]]))
            tris.append(np.stack([m + k, 0 * k + m + segs, m + j], -1))
        return np.concatenate(pts), np.concatenate(tris), METAL_RGB, METAL_XML

    objs.append(turned([(0.12, 0.43 + 0.17 * v) for v in spread(2)]))
    # A last ring close to the tip keeps its averaged normal from darkening the cone.
    objs.append(turned([(0.15 * (1 - v), 0.60 + 0.10 * v) for v in (0, 2e-4, .25, .5, .75, .96)], 0.70))
    points, tris, *look = turned([(0.15, 0.60), (0.1499, 0.60)], 0.60)
    objs.append((points, tris[:, ::-1], *look))

    # Body: tapered box half 0.40 at y=-0.03 to 0.24 at y=-0.62, corner posts/bars ~0.035 wide, panes set back 0.01.
    y_bot, y_top, w_bot, w_top, bar = -0.62, -0.03, 0.24, 0.40, 0.035
    yt_in, yb_in = y_top - bar, y_bot + bar
    wt_in = w_bot + (w_top - w_bot) * (yt_in - y_bot) / (y_top - y_bot)
    wb_in = w_bot + (w_top - w_bot) * (yb_in - y_bot) / (y_top - y_bot)
    for side in range(4):
        # Outer frame pieces (flush with outer frustum): top bar, bottom bar, left post, right post.
        objs.append(tapered_side(wt_in, yt_in, w_top, y_top, -1.0, 1.0, side, METAL_RGB, METAL_XML))
        objs.append(tapered_side(w_bot, y_bot, wb_in, yb_in, -1.0, 1.0, side, METAL_RGB, METAL_XML))
        st = 1.0 - bar / wt_in
        sb = 1.0 - bar / wb_in
        def side_pt(w, y, s):
            if side == 0: return (s * w, y, w)
            if side == 1: return (w, y, -s * w)
            if side == 2: return (-s * w, y, -w)
            return (-w, y, s * w)
        objs.append(quad_obj(side_pt(wb_in, yb_in, -1.0), side_pt(wb_in, yb_in, -sb),
                             side_pt(wt_in, yt_in, -st), side_pt(wt_in, yt_in, -1.0), METAL_RGB, METAL_XML))
        objs.append(quad_obj(side_pt(wb_in, yb_in, sb), side_pt(wb_in, yb_in, 1.0),
                             side_pt(wt_in, yt_in, 1.0), side_pt(wt_in, yt_in, st), METAL_RGB, METAL_XML))
        # Inner bevel strips around the pane opening (recessed by 0.01).
        inset = 0.01
        objs.append(quad_obj(side_pt(wb_in, yb_in, -sb), side_pt(wb_in - inset, yb_in, -sb),
                             side_pt(wt_in - inset, yt_in, -st), side_pt(wt_in, yt_in, -st), METAL_RGB, METAL_XML))
        objs.append(quad_obj(side_pt(wb_in - inset, yb_in, sb), side_pt(wb_in, yb_in, sb),
                             side_pt(wt_in, yt_in, st), side_pt(wt_in - inset, yt_in, st), METAL_RGB, METAL_XML))
        objs.append(quad_obj(side_pt(wt_in - inset, yt_in, -st), side_pt(wt_in - inset, yt_in, st),
                             side_pt(wt_in, yt_in, st), side_pt(wt_in, yt_in, -st), METAL_RGB, METAL_XML))
        objs.append(quad_obj(side_pt(wb_in, yb_in, -sb), side_pt(wb_in, yb_in, sb),
                             side_pt(wb_in - inset, yb_in, sb), side_pt(wb_in - inset, yb_in, -sb), METAL_RGB, METAL_XML))
        # Recessed pale pane.
        objs.append(quad_obj(side_pt(wb_in - inset, yb_in, -sb), side_pt(wb_in - inset, yb_in, sb),
                             side_pt(wt_in - inset, yt_in, st), side_pt(wt_in - inset, yt_in, -st), PANE_RGB, ""))

    # Base block (half 0.25, y -0.62 to -0.70).
    objs.extend(box_faces(-0.25, 0.25, -0.70, -0.62, -0.25, 0.25, METAL_RGB, METAL_XML))

    # Rotate every object about y by ROT_DEG.
    return [(pts @ R.T, tris, rgb, extra) for pts, tris, rgb, extra in objs]


def insert_sun_light(dae_path, sun_dir, color):
    """Insert a COLLADA directional light whose dirToLight points along sun_dir."""
    # GLScene::DirectionalLight computes -(M * (0,0,-1,1)).to3D(), and
    # SceneObjects::DirectionalLight sets dirToLight = -direction = M * (0,0,-1).
    # Setting column 2 of M to -sun_dir yields dirToLight == +sun_dir.
    ez = -np.asarray(sun_dir, float)
    ez /= np.linalg.norm(ez)
    up = np.array([0.0, 1.0, 0.0]) if abs(ez[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    ex = np.cross(up, ez)
    ex /= np.linalg.norm(ex)
    ey = np.cross(ez, ex)
    mat = (f"{ex[0]:.8g} {ey[0]:.8g} {ez[0]:.8g} 0 "
           f"{ex[1]:.8g} {ey[1]:.8g} {ez[1]:.8g} 0 "
           f"{ex[2]:.8g} {ey[2]:.8g} {ez[2]:.8g} 0 "
           "0 0 0 1")
    lib = (f'<library_lights><light id="sun-light" name="sun"><technique_common><directional>'
           f'<color sid="color">{color[0]:.8g} {color[1]:.8g} {color[2]:.8g}</color>'
           f'</directional></technique_common></light></library_lights>\n')
    node = (f'<node id="Sun" name="Sun" type="NODE"><matrix sid="transform">{mat}</matrix>'
            f'<instance_light url="#sun-light"/></node>\n')
    text = dae_path.read_text(encoding="utf-8")
    text = text.replace("<library_effects>", lib + "<library_effects>", 1)
    text = text.replace('<visual_scene id="Scene" name="Scene">\n',
                        '<visual_scene id="Scene" name="Scene">\n' + node, 1)
    dae_path.write_text(text, encoding="utf-8")


def read_sun(sun_path):
    vals = np.array(sun_path.read_text().split(), float)
    return vals[:3], float(vals[3]), vals[4:]


def project_point(p):
    """Project 3D point p to camera tangent coordinates (tx, ty) looking along -z from (0,0,DIST)."""
    dz = DIST - p[2]
    return np.array([p[0] / dz, p[1] / dz])


def edge_info():
    """Return projected EDGE tangent point and unit direction (tx, ty) on the image plane."""
    R = rot_y(ROT_DEG)
    eps = 0.005
    w0 = float(monotone_interp(BELL_PTS[:, 1], BELL_PTS[:, 0], np.array([EDGE_Y]))[0])
    wp = float(monotone_interp(BELL_PTS[:, 1], BELL_PTS[:, 0], np.array([EDGE_Y + eps]))[0])
    wm = float(monotone_interp(BELL_PTS[:, 1], BELL_PTS[:, 0], np.array([EDGE_Y - eps]))[0])
    p0 = R @ np.array([w0, EDGE_Y, w0])
    pp = R @ np.array([wp, EDGE_Y + eps, wp])
    pm = R @ np.array([wm, EDGE_Y - eps, wm])
    t0 = project_point(p0)
    td = project_point(pp) - project_point(pm)
    td /= np.linalg.norm(td)
    return t0, td


def side_mask(shape, side_idx, y_lo=0.02, y_hi=0.41):
    """Rasterize a cap side in tangent space to build a boolean mask over (H, W)."""
    R = rot_y(ROT_DEG)
    w_prof, y_prof = bell_profile(48)
    keep = (y_prof >= y_lo) & (y_prof <= y_hi)
    w_sub, y_sub = w_prof[keep], y_prof[keep]
    left_pts, right_pts = [], []
    for w, y in zip(w_sub, y_sub):
        if side_idx == 0:
            a, b_pt = (-w, y, w), (w, y, w)
        else:
            a, b_pt = (w, y, w), (w, y, -w)
        left_pts.append(project_point(R @ np.array(a)))
        right_pts.append(project_point(R @ np.array(b_pt)))
    poly_t = left_pts + right_pts[::-1]
    h, w_img = shape
    poly_px = [((0.5 + t[0] / (2 * HALF_TAN)) * w_img, (0.5 - t[1] / (2 * HALF_TAN)) * h) for t in poly_t]
    im = Image.new("L", (w_img, h), 0)
    ImageDraw.Draw(im).polygon(poly_px, fill=255)
    return np.asarray(im) > 127


def white_level(rgb):
    """WHITE = 25x the median luminance of the shaded front of the cap, so that side looks dark as in a daylight photo."""
    luma = np.maximum(rgb, 0.0) @ LUMA
    return 25.0 * float(np.median(luma[side_mask(luma.shape, 0)]))


def read_exr(path):
    """Read the uncompressed float map that sunny_sky.py writes."""
    raw = path.read_bytes()
    at = raw.index(b"dataWindow\0box2i\0") + len(b"dataWindow\0box2i\0") + 4
    x0, y0, x1, y1 = np.frombuffer(raw, "<i4", 4, at)
    w, h = x1 - x0 + 1, y1 - y0 + 1
    rows = np.frombuffer(raw[-h * (8 + 12 * w):], "u1").reshape(h, -1)[:, 8:]
    return np.ascontiguousarray(rows).view("<f4").reshape(h, 3, w).transpose(0, 2, 1)[..., ::-1]


def lift_backdrop(rgb, gain):
    """sunny_sky.py keeps the trees behind its bubble very dark. Brighten them towards sunlit foliage near -z only."""
    h, w, _ = rgb.shape
    phi = 2 * np.pi * np.arange(w) / w - np.pi
    theta = np.pi * np.arange(h) / h
    facing = np.sin(theta)[:, None] * np.sin(phi)  # Cosine of the angle to -z
    s = np.clip((facing - math.cos(math.radians(10))) / (1 - math.cos(math.radians(10))) * 2, 0, 1)
    return rgb * (1 + (gain - 1) * (s * s * (3 - 2 * s))[..., None])


def write_scene_files():
    """Write sky, sun.txt, lantern.dae, lantern.cam and print sun/edge diagnostics."""
    sky_dir = data / "sky"
    if not (sky_dir / "sky.exr").exists() or not (sky_dir / "sun.txt").exists():
        log = subprocess.run([sys.executable, str(root / "tools/sunny_sky.py"), str(sky_dir),
                              "--elevation", "19", "--azimuth", "33"],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert log.returncode == 0, log.stdout
        print(log.stdout.strip())
        scene_files.exr(sky_dir / "sky.exr", lift_backdrop(read_exr(sky_dir / "sky.exr"), BACKDROP_GAIN))
    sun_dir, sun_rad, bands = read_sun(sky_dir / "sun.txt")
    solid = 4.0 * math.pi * math.sin(math.radians(sun_rad) / 2.0) ** 2
    sun_rgb = np.maximum(0.0, (bands * solid) @ weights())

    objs = build_lantern_objects()
    dae_path = data / "lantern.dae"
    scene_files.collada(dae_path, objs)
    insert_sun_light(dae_path, sun_dir, sun_rgb)

    size = int(os.environ.get("LANTERN_SIZE", 3072))
    cam_path = data / "lantern.cam"
    scene_files.camera(cam_path, (0.0, 0.0, DIST), (0.0, 0.0, 0.0), FIELD, size, size)

    t0, td = edge_info()
    print(f"EDGE tangent ({t0[0]:.6f}, {t0[1]:.6f}), angle ({math.degrees(math.atan(t0[0])):.3f}, "
          f"{math.degrees(math.atan(t0[1])):.3f}) deg, dir ({td[0]:.4f}, {td[1]:.4f})")
    return dae_path, cam_path, sky_dir / "sky.exr", size


def scene():
    dae_path, cam_path, sky_exr, size = write_scene_files()
    npy_path = data / "lantern.npy"
    if not npy_path.exists():
        spp = int(os.environ.get("LANTERN_SPP", 1024))
        env = {k: v for k, v in os.environ.items() if not k.startswith("CS184_") or k == "CS184_NVRTC"}
        env.update(CS184_RENDERER="spectral", CS184_HDR_OUTPUT=str(npy_path), CS184_SEED="1")
        log = subprocess.run([str(exe), "-s", str(spp), "-a", str(spp), "0", "-l", "1", "-m", "5",
                              "-r", str(size), str(size), "-e", str(sky_exr),
                              "-c", cam_path.as_posix(), "-f", (data / "lantern.png").as_posix(),
                              dae_path.as_posix()],
                             cwd=data, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert log.returncode == 0 and "ms tracing" in log.stdout, log.stdout
        print([t for t in log.stdout.splitlines() if "ms tracing" in t][0], flush=True)

    rgb = np.load(npy_path)
    luma = np.maximum(rgb, 0.0) @ LUMA
    front_m = side_mask(luma.shape, 0)
    right_m = side_mask(luma.shape, 1)
    f_med = float(np.median(luma[front_m]))
    r_med = float(np.median(luma[right_m]))
    print(f"luminance max {luma.max():.3f}, p99.9 {np.percentile(luma, 99.9):.3f}, "
          f"front med {f_med:.4f}, sunlit med {r_med:.3f}, ratio {r_med / max(f_med, 1e-9):.1f}")
    print(f"WHITE {white_level(rgb):.4f}")


def canvas(name, rgb, point, deg):
    """Write a PFM where tangent `point` sits `deg` degrees off axis in +y (plain shift, small angles)."""
    rgb = np.maximum(np.asarray(rgb, "f4"), 0.0)
    sh, sw, _ = rgb.shape
    half_x = HALF_TAN
    half_y = half_x if deg == 0 else 0.06
    d_tan = 2.0 * half_x / sw
    w = sw
    h = max(1, round(2.0 * half_y / d_tan))
    px, py = float(point[0]), float(point[1])
    y_off = math.tan(math.radians(deg))
    tx = (np.arange(w) + 0.5) / w * (2.0 * half_x) - half_x
    ty = half_y - (np.arange(h) + 0.5) / h * (2.0 * half_y)
    # Bilinear sample with edge clamping (repeat edge pixels).
    sx = px + tx
    sy = py + (ty - y_off)
    sc = np.clip((0.5 + sx / (2.0 * half_x)) * sw - 0.5, 0.0, sw - 1.0)
    sr = np.clip((0.5 - sy / (2.0 * half_x)) * sh - 0.5, 0.0, sh - 1.0)
    c0 = np.floor(sc).astype(int)
    r0 = np.floor(sr).astype(int)
    c1 = np.minimum(c0 + 1, sw - 1)
    r1 = np.minimum(r0 + 1, sh - 1)
    fc = (sc - c0)[None, :, None].astype("f4")
    fr_ = (sr - r0)[:, None, None].astype("f4")
    top = rgb[r0[:, None], c0[None, :]] * (1.0 - fc) + rgb[r0[:, None], c1[None, :]] * fc
    bot = rgb[r1[:, None], c0[None, :]] * (1.0 - fc) + rgb[r1[:, None], c1[None, :]] * fc
    out_arr = top * (1.0 - fr_) + bot * fr_
    picture(name, np.maximum(out_arr, 0.0))
    return half_x, half_y


def crop_direct(rgb, center, apparent_fov, size, mag):
    """Crop `rgb` around tangent `center` matching apparent_fov / mag with an area filter."""
    sh, sw, _ = rgb.shape
    half_real = math.tan(math.radians(apparent_fov / 2.0)) / mag
    cx = (0.5 + center[0] / (2.0 * HALF_TAN)) * sw
    cy = (0.5 - center[1] / (2.0 * HALF_TAN)) * sh
    r_px = half_real / (2.0 * HALF_TAN) * sw
    box = (cx - r_px, cy - r_px, cx + r_px, cy + r_px)
    chans = []
    for c in range(3):
        im = Image.fromarray(rgb[..., c].astype("f4"), mode="F")
        chans.append(np.asarray(im.resize((size, size), Image.BOX, box=box), "f4"))
    return np.stack(chans, -1)


def barrel_mag(key, deg=0.0):
    ep, obj = SETS[key]
    a = 0.05 if deg == 0 else deg
    _, d = chief_ray(a, 0.55, PRISM, ep, obj)
    return (d[1] / d[2]) / math.tan(math.radians(a))


def barrel_transmission(key):
    """Coating transmission near 550 nm times the share of the eye pupil that the exit pupil fills.
    The path tracer leaves glass absorption out."""
    ep, obj = SETS[key]
    fill = min(1.0, (b.APERTURE / barrel_mag(key) / PUPIL) ** 2)
    return fill * float(tr.transmission(0.55, PRISM, ep, b.MGF2, objective=obj)[1])


def flat_ratio(rgb):
    """Violet to green ratio of an RGB colour in the spectrum that the renderer gives the picture (radiance() in spectrum.h)."""
    text = (root / "src/cuda/spectrum.h").read_text().split("primaries[40] = {")[1].split("};")[0]
    prim = np.array([[float(v) for v in m] for m in re.findall(r"\{([-\d.e+]+)f, ([-\d.e+]+)f, ([-\d.e+]+)f\}", text)])
    assert prim.shape == (40, 3)
    order = np.argsort(rgb)
    lo, mid, hi = np.asarray(rgb)[order]
    s = np.minimum(hi, lo + (mid - lo) * (1 - prim[:, order[0]]) + (hi - mid) * prim[:, order[2]])
    return s[VIOLET_MASK].sum() / s[GREEN_MASK].sum()


def views():
    npy_path = data / "lantern.npy"
    assert npy_path.exists(), f"missing {npy_path}; run scene first"
    rgb = np.load(npy_path)
    white = white_level(rgb)
    t_edge, _ = edge_info()
    only = os.environ.get("CS184_ROW")
    indices = [] if only == "none" else [int(only)] if only else list(range(len(VIEWS)))

    pfms = {}
    for label, deg, point, clipped in (
        ("whole", 0.0, (0.0, 0.0), False),
        ("edge0", 0.0, t_edge, False),
        ("edge2", 2.2, t_edge, False),
        ("clip0", 0.0, t_edge, True),
    ):
        src = np.minimum(rgb, white) if clipped else rgb
        pfms[label] = canvas(f"{label}.pfm", src, point, deg)

    for i in range(len(VIEWS)):
        label, key, deg, fov, size, spp, _ = VIEWS[i]
        tag = f"{label}-{key}"
        cube_path = data / f"{tag}.npy"
        if cube_path.exists():
            continue
        ep, obj = SETS[key]
        optics = data / f"{tag}.txt"
        half_x, half_y = pfms[label]
        pr.write(optics, ar=b.MGF2, picture=f"{label}.pfm", tan=(half_x, half_y),
                 prism=PRISM, eyepiece=ep, objective=obj)
        if i in indices:
            _, dc = chief_ray(deg, 0.55, PRISM, ep, obj)
            view_dir = np.array([-dc[0], dc[1], dc[2]])
            view_dir /= np.linalg.norm(view_dir)
            shoot_oriented(tag, optics, pr.eye(PRISM, ep.eye), view_dir, fov, size, spp, pupil=PUPIL)


def view_rgb_corrected(tag):
    """Load band cube, convert to RGB, and divide by barrel transmission."""
    cube = np.load(data / f"{tag}.npy")
    rgb = np.tensordot(cube, weights(), 1)
    t = barrel_transmission(tag.split("-")[1])
    return cube / t, rgb / t, t


def edge_profile(arr, t_edge, t_dir, apparent_fov, mag):
    """Sample along normal to EDGE, averaged along +-20 arcmin, from -40 (front) to +20 (sunlit)."""
    h, w = arr.shape[:2]
    # Normal pointing from dark front side toward bright sunlit right side (+x).
    n_vec = np.array([t_dir[1], -t_dir[0]])
    if n_vec[0] < 0:
        n_vec = -n_vec
    dists_arcmin = np.arange(-40.0, 20.1, 1.0)
    along_arcmin = np.linspace(-20.0, 20.0, 41)
    half_app = math.tan(math.radians(apparent_fov / 2.0))
    # Convert apparent arcmin to normalised pixel offsets around image centre.
    dx_d = np.radians(dists_arcmin / 60.0) / half_app * (w / 2.0)
    dx_a = np.radians(along_arcmin / 60.0) / half_app * (w / 2.0)
    # In pixel coords y is flipped relative to tangent y.
    np_px = np.array([n_vec[0], -n_vec[1]])
    td_px = np.array([t_dir[0], -t_dir[1]])
    cx, cy = w / 2.0 - 0.5, h / 2.0 - 0.5
    xs = cx + dx_d[:, None] * np_px[0] + dx_a[None, :] * td_px[0]
    ys = cy + dx_d[:, None] * np_px[1] + dx_a[None, :] * td_px[1]
    ix = np.clip(np.round(xs).astype(int), 0, w - 1)
    iy = np.clip(np.round(ys).astype(int), 0, h - 1)
    samples = arr[iy, ix]
    return dists_arcmin, samples.mean(axis=1)


def page():
    npy_path = data / "lantern.npy"
    assert npy_path.exists(), f"missing {npy_path}"
    direct_full = np.load(npy_path)
    white = white_level(direct_full)
    t_edge, t_dir = edge_info()
    w_mat = weights()

    # 1. lantern.png: direct, FLAT whole, LOW whole at exposure 0.
    sz_w = 480
    direct_whole = crop_direct(direct_full, (0.0, 0.0), 18.0, sz_w, barrel_mag("FLAT", 0.0))
    panels_w = [("Direct (no binocular)", direct_whole)]
    for key in ("FLAT", "LOW"):
        p = data / f"whole-{key}.npy"
        if p.exists():
            _, rgb_c, _ = view_rgb_corrected(f"whole-{key}")
            panels_w.append((f"{SHORT[key]}", rgb_c))
    pw = len(panels_w) * (sz_w + 20) + 20
    im_w = Image.new("RGB", (pw, sz_w + 130), PAPER)
    dw = ImageDraw.Draw(im_w)
    dw.text((20, 18), "Sunlit lantern seen through the Porro barrel", INK, FONT(24))
    dw.text((20, 48), f"Exposure 0: white is 25 times the brightness of the shaded front of the cap.", SOFT, FONT(14))
    for i, (title, arr) in enumerate(panels_w):
        x = 20 + i * (sz_w + 20)
        dw.text((x, 82), title, INK, FONT(16))
        pic = encode(arr / white).resize((sz_w, sz_w), Image.LANCZOS)
        im_w.paste(pic, (x, 108))
    im_w.save(out / "lantern.png")
    print(f"wrote {out / 'lantern.png'}")

    # 2. exposures.png: edge0 and edge2, rows direct / FLAT / LOW, cols 0, +2, +4 stops.
    stops = (0, 2, 4)
    sz_e = 260
    row_keys = ("direct", "FLAT", "LOW")
    block_w = len(stops) * (sz_e + 12) - 12
    total_w = 2 * block_w + 80
    total_h = len(row_keys) * (sz_e + 34) + 125
    im_e = Image.new("RGB", (total_w, total_h), PAPER)
    de = ImageDraw.Draw(im_e)
    de.text((24, 16), "Bright edge across exposures", INK, FONT(24))
    de.text((24, 46), "Every crop covers 4 degrees as seen by the eye, around the sunlit corner of the cap. Left: centre. Right: 2.2 degrees off axis.", SOFT, FONT(14))
    for bi, (label, deg) in enumerate((("edge0", 0.0), ("edge2", 2.2))):
        bx = 24 + bi * (block_w + 32)
        de.text((bx, 74), f"{'Centre (0 deg)' if deg == 0 else '2.2 deg off axis'}", INK, FONT(16))
        mag = barrel_mag("FLAT", deg)
        d_crop = crop_direct(direct_full, t_edge, 4.0, sz_e, mag)
        for ri, rk in enumerate(row_keys):
            ry = 104 + ri * (sz_e + 34)
            if rk == "direct":
                arr = d_crop
            else:
                p = data / f"{label}-{rk}.npy"
                if not p.exists():
                    continue
                _, arr, _ = view_rgb_corrected(f"{label}-{rk}")
            lbl = "Direct" if rk == "direct" else SHORT[rk]
            for ci, st in enumerate(stops):
                cx = bx + ci * (sz_e + 12)
                de.text((cx, ry), f"{lbl}, {st:+d} stops" if st else f"{lbl}, 0 stops", SOFT, FONT(13))
                scaled = arr * (2.0 ** st / white)
                pic = encode(scaled).resize((sz_e, sz_e), Image.LANCZOS)
                im_e.paste(pic, (cx, ry + 18))
    im_e.save(out / "exposures.png")
    print(f"wrote {out / 'exposures.png'}")

    # 3. hdr.png: clip0 vs edge0 for FLAT at 0, +2, +4 stops.
    sz_h = 300
    im_h = Image.new("RGB", (len(stops) * (sz_h + 16) + 32, 2 * (sz_h + 36) + 120), PAPER)
    dh = ImageDraw.Draw(im_h)
    dh.text((24, 16), "What is lost when the input picture is clipped before the lens", INK, FONT(24))
    dh.text((24, 46), "Standard objective, centre of the view. Bottom: brightness cut off at white first, as in an 8-bit photo.", SOFT, FONT(14))
    d_edge0 = crop_direct(direct_full, t_edge, 4.0, sz_h, barrel_mag("FLAT", 0.0))
    for ri, (tag, rlbl) in enumerate((("edge0-FLAT", "HDR input"), ("clip0-FLAT", "Clipped first"))):
        p = data / f"{tag}.npy"
        if not p.exists():
            continue
        _, arr, _ = view_rgb_corrected(tag)
        ry = 92 + ri * (sz_h + 36)
        for ci, st in enumerate(stops):
            cx = 24 + ci * (sz_h + 16)
            dh.text((cx, ry), f"{rlbl}, {st:+d} stops" if st else f"{rlbl}, 0 stops", INK, FONT(14))
            pic = encode(arr * (2.0 ** st / white)).resize((sz_h, sz_h), Image.LANCZOS)
            im_h.paste(pic, (cx, ry + 20))
    im_h.save(out / "hdr.png")
    print(f"wrote {out / 'hdr.png'}")

    # 4. profile.png and profile.csv.
    mag0 = barrel_mag("FLAT", 0.0)
    d_ref = crop_direct(direct_full, t_edge, 4.0, 480, mag0)
    dists, d_prof_rgb = edge_profile(d_ref, t_edge, t_dir, 4.0, mag0)
    d_luma = np.maximum(d_prof_rgb, 0.0) @ LUMA / white

    base = flat_ratio(np.maximum(np.median(d_prof_rgb[:10], 0), 0))  # The shaded side itself, without a barrel
    series = {}
    for name, tag, col in (
        ("Standard", "edge0-FLAT", COLOR["FLAT"]),
        ("Low-dispersion", "edge0-LOW", COLOR["LOW"]),
        ("Standard, clipped", "clip0-FLAT", "#7b5ea7"),
    ):
        p = data / f"{tag}.npy"
        if not p.exists():
            continue
        cube_c, rgb_c, _ = view_rgb_corrected(tag)
        _, prof_cube = edge_profile(cube_c, t_edge, t_dir, 4.0, mag0)
        _, prof_rgb = edge_profile(rgb_c, t_edge, t_dir, 4.0, mag0)
        lum = np.maximum(prof_rgb, 0.0) @ LUMA / white
        v_e = np.maximum(prof_cube[:, VIOLET_MASK].sum(axis=1), 0.0)
        g_e = np.maximum(prof_cube[:, GREEN_MASK].sum(axis=1), 1e-12)
        ratio = v_e / g_e
        series[name] = (lum, ratio / base, col)

    csv_path = out / "profile.csv"
    with open(csv_path, "w", newline="") as f:
        fields = ["arcmin", "direct_luma_white"]
        for name in series:
            slug = name.lower().replace(", ", "_").replace("-", "_")
            fields.extend([f"{slug}_luma_white", f"{slug}_violet_excess"])
        wr = csv.writer(f)
        wr.writerow(fields)
        for k, d in enumerate(dists):
            row = [f"{d:.1f}", f"{d_luma[k]:.6g}"]
            for name in series:
                row.extend([f"{series[name][0][k]:.6g}", f"{series[name][1][k]:.6g}"])
            wr.writerow(row)
    print(f"wrote {csv_path}")

    W, H = 1360, 560
    pg = Image.new("RGB", (W, H), PAPER)
    dp = ImageDraw.Draw(pg)
    dp.text((48, 20), "Brightness and violet excess across the sunlit cap edge", INK, FONT(24))
    dp.text((48, 52), "Averaged along +-20 arcmin of the edge. Negative angles lie on the dark front side.", SOFT, FONT(14))

    # Left panel: log luminance / WHITE.
    x0, x1, y0, y1 = 80, 540, 118, 470
    lmin, lmax = -3.0, 2.0
    dp.rectangle([x0, y0, x1, y1], outline="#d0cfc7", width=1)
    for lv in range(-3, 3):
        y = y1 - (y1 - y0) * (lv - lmin) / (lmax - lmin)
        dp.line([(x0, y), (x1, y)], "#eae9e2", 1)
        dp.text((x0 - 8, y), f"10^{lv}" if lv else "1", SOFT, FONT(12), anchor="rm")
    for xv in (-40, -30, -20, -10, 0, 10, 20):
        x = x0 + (x1 - x0) * (xv + 40.0) / 60.0
        dp.line([(x, y0), (x, y1)], "#b8b7ae" if xv == 0 else "#eeeee8", 1)
        dp.text((x, y1 + 8), f"{xv:+d}" if xv else "0", SOFT, FONT(12), anchor="mt")
    dp.text(((x0 + x1) / 2, y1 + 30), "Apparent angle across edge (arcmin)", SOFT, FONT(13), anchor="mt")
    dp.text((x0, y0 - 20), "Brightness (1 = white at exposure 0)", INK, FONT(15), anchor="lb")

    end_l = []
    def lpt(d, v):
        lv = np.clip(math.log10(max(float(v), 1e-6)), lmin, lmax)
        return (x0 + (x1 - x0) * (d + 40.0) / 60.0, y1 - (y1 - y0) * (lv - lmin) / (lmax - lmin))
    d_pts = [lpt(d, v) for d, v in zip(dists, d_luma)]
    dp.line(d_pts, INK, 2, joint="curve")
    end_l.append((d_pts[-1][1], "Direct", INK))
    for name, (lum, _, col) in series.items():
        pts = [lpt(d, v) for d, v in zip(dists, lum)]
        dp.line(pts, col, 3, joint="curve")
        end_l.append((pts[-1][1], name, col))
    for ly, text, col, yorig in spread_labels(end_l, y0 + 10, y1 - 10, gap=18):
        if abs(ly - yorig) > 2:
            dp.line([(x1 + 3, yorig), (x1 + 9, ly)], col, 1)
        dp.text((x1 + 12, ly), text, col, FONT(12), anchor="lm")

    # Right panel: violet excess.
    x0, x1 = 720, 1180
    vmax = max(2.0, float(max((v.max() for _, v, _ in series.values()), default=2.0)) * 1.1)
    raw = vmax / 6.0
    mag10 = 10.0 ** math.floor(math.log10(raw))
    step = next(m * mag10 for m in (1.0, 2.0, 5.0, 10.0) if m * mag10 >= raw)
    vmax = math.ceil(vmax / step) * step
    dp.rectangle([x0, y0, x1, y1], outline="#d0cfc7", width=1)
    yv = 0.0
    while yv <= vmax + 1e-6:
        y = y1 - (y1 - y0) * yv / vmax
        dp.line([(x0, y), (x1, y)], "#b8b7ae" if abs(yv - 1.0) < 1e-6 else "#eae9e2", 1)
        dp.text((x0 - 8, y), f"{yv:g}", SOFT, FONT(12), anchor="rm")
        yv += step
    for xv in (-40, -30, -20, -10, 0, 10, 20):
        x = x0 + (x1 - x0) * (xv + 40.0) / 60.0
        dp.line([(x, y0), (x, y1)], "#b8b7ae" if xv == 0 else "#eeeee8", 1)
        dp.text((x, y1 + 8), f"{xv:+d}" if xv else "0", SOFT, FONT(12), anchor="mt")
    dp.text(((x0 + x1) / 2, y1 + 30), "Apparent angle across edge (arcmin)", SOFT, FONT(13), anchor="mt")
    dp.text((x0, y0 - 20), "Violet to green light (1 = same as the shaded metal)", INK, FONT(15), anchor="lb")

    end_r = []
    for name, (_, vex, col) in series.items():
        pts = [(x0 + (x1 - x0) * (d + 40.0) / 60.0, y1 - (y1 - y0) * min(float(v), vmax) / vmax)
               for d, v in zip(dists, vex)]
        dp.line(pts, col, 3, joint="curve")
        end_r.append((pts[-1][1], name, col))
    for ly, text, col, yorig in spread_labels(end_r, y0 + 10, y1 - 10, gap=18):
        if abs(ly - yorig) > 2:
            dp.line([(x1 + 3, yorig), (x1 + 9, ly)], col, 1)
        dp.text((x1 + 12, ly), text, col, FONT(12), anchor="lm")

    pg.save(out / "profile.png")
    print(f"wrote {out / 'profile.png'}")


for name in names:
    globals()[name]()
