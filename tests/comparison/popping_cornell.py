"""Render six synchronized popping-bubble GIFs of dae/sky/CBbubbles.dae.

Run from checkout root:
    python tests/comparison/popping_cornell.py EXE OUT_DIR [--preview] [--only NAME] [--swing-only]

Outputs in OUT_DIR:
    cornell-popping.gif  Opening camera swing + whole room (0..17..143 ms)
    cornell-swing.gif    Opening camera swing and hold only (with --swing-only)
    pop-1.gif..pop-4.gif Close-ups of left small, lower small, large, right small
    last-drop.gif        Follow camera tracking the large bubble's last drop
    pop-1.cset..pop-4.cset Generated close-up camera files
    popping.csv          Combined state of every bubble and last drop across sequences
    frames/<name>/       Resumable PNG frames, logs, per-frame cameras, and sequence.csv
"""
import argparse
import csv
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

SCENE = "dae/sky/CBbubbles.dae"
ORIG_CSET = Path("tests/comparison/original.cset")
SPP = 4800
PREVIEW_SPP = 400
FRAME_DURATION_MS = 60
LAST_FRAME_HOLD_MS = 1200

POP_STARTS_MS = [1.0, 3.5, 6.0, 12.0]
POP_SPOTS_VIEW = [
    (-0.6, 0.6, 0.5),
    (0.2, -0.8, 0.55),
    (0.45, -0.75, 0.5),
    (-0.7, -0.3, 0.6),
]
VALID_NAMES = ("cornell-popping", "pop-1", "pop-2", "pop-3", "pop-4", "last-drop")


def v_add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def v_sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def v_scale(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def v_dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def v_cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def v_norm(a):
    return math.sqrt(v_dot(a, a))


def v_unit(a):
    n = v_norm(a)
    if n <= 0.0:
        raise ValueError("Zero-length vector")
    return (a[0] / n, a[1] / n, a[2] / n)


def parse_cset(path):
    """Parse a .cset file and compute the exact world basis used by Camera::compute_position()."""
    lines = [line.strip().split() for line in Path(path).read_text().splitlines() if line.strip()]
    if len(lines) < 6:
        raise ValueError(f"Unexpected camera file format: {path}")
    hfov, vfov, ar, nclip, fclip = map(float, lines[0])
    _, _, _, tx, ty, tz = map(float, lines[1])
    phi, theta, r, min_r, max_r = map(float, lines[2])
    sw, sh, sdist = map(float, lines[4])
    focal, lens = map(float, lines[5])

    sin_phi = math.sin(phi)
    if sin_phi == 0.0:
        phi += 1e-6
        sin_phi = math.sin(phi)
    dir_to_cam = (
        r * sin_phi * math.sin(theta),
        r * math.cos(phi),
        r * sin_phi * math.cos(theta),
    )
    eye = v_add((tx, ty, tz), dir_to_cam)
    up_ref = (0.0, 1.0 if sin_phi > 0.0 else -1.0, 0.0)
    right = v_unit(v_cross(up_ref, dir_to_cam))
    up = v_unit(v_cross(dir_to_cam, right))
    to_cam = v_unit(dir_to_cam)
    return {
        "hfov": hfov,
        "vfov": vfov,
        "ar": ar,
        "nclip": nclip,
        "fclip": fclip,
        "eye": eye,
        "target": (tx, ty, tz),
        "phi": phi,
        "theta": theta,
        "r": r,
        "min_r": min_r,
        "max_r": max_r,
        "right": right,
        "up": up,
        "to_cam": to_cam,
        "sw": sw,
        "sh": sh,
        "sdist": sdist,
        "focal": focal,
        "lens": lens,
    }


def write_closeup_cset(path, orig_cam, center, radius, width, height, half_radii=2.4):
    """Write a .cset keeping the original eye, looking at center, framing half_radii each side."""
    eye = orig_cam["eye"]
    dir_to_cam = v_sub(eye, center)
    r = v_norm(dir_to_cam)
    if r <= 0.0:
        raise ValueError("Bubble center coincides with camera eye position")
    cos_phi = max(-1.0, min(1.0, dir_to_cam[1] / r))
    phi = math.acos(cos_phi)
    theta = math.atan2(dir_to_cam[0], dir_to_cam[2])
    sin_phi = math.sin(phi)
    if sin_phi == 0.0:
        phi += 1e-6
        sin_phi = math.sin(phi)
    # Recompute basis identically to Camera::compute_position().
    d_check = (
        r * sin_phi * math.sin(theta),
        r * math.cos(phi),
        r * sin_phi * math.cos(theta),
    )
    up_ref = (0.0, 1.0 if sin_phi > 0.0 else -1.0, 0.0)
    right = v_unit(v_cross(up_ref, d_check))
    up = v_unit(v_cross(d_check, right))
    to_cam = v_unit(d_check)

    half_vfov_rad = math.atan((half_radii * radius) / r)
    vfov_deg = 2.0 * math.degrees(half_vfov_rad)
    ar = float(width) / float(height)
    half_hfov_rad = math.atan(math.tan(half_vfov_rad) * ar)
    hfov_deg = 2.0 * math.degrees(half_hfov_rad)
    screen_dist = (float(height) / 2.0) / math.tan(half_vfov_rad)

    # Camera::load_settings reads c2w in row-major order: c2w(row, col), where
    # columns 0, 1, 2 are right, up, to_cam (world-space camera basis vectors).
    c2w_row_major = (
        right[0], up[0], to_cam[0],
        right[1], up[1], to_cam[1],
        right[2], up[2], to_cam[2],
    )
    min_r = 0.05 * r
    max_r = 10.0 * r
    lines = [
        f"{hfov_deg:.10g} {vfov_deg:.10g} {ar:.10g} {orig_cam['nclip']:.10g} {orig_cam['fclip']:.10g}",
        f"{eye[0]:.10g} {eye[1]:.10g} {eye[2]:.10g} {center[0]:.10g} {center[1]:.10g} {center[2]:.10g}",
        f"{phi:.10g} {theta:.10g} {r:.10g} {min_r:.10g} {max_r:.10g}",
        " ".join(f"{x:.10g}" for x in c2w_row_major),
        f"{float(width):.10g} {float(height):.10g} {screen_dist:.10g}",
        f"{r:.10g} 0.0",
    ]
    Path(path).write_text("\n".join(lines) + "\n")


def write_orbit_cset(path, orig_cam, delta_theta):
    """Write a .cset orbiting orig_cam's target at its own height, distance, and lens."""
    target = orig_cam["target"]
    phi = orig_cam["phi"]
    theta = orig_cam["theta"] + delta_theta
    r = orig_cam["r"]
    sin_phi = math.sin(phi)
    dir_to_cam = (
        r * sin_phi * math.sin(theta),
        r * math.cos(phi),
        r * sin_phi * math.cos(theta),
    )
    eye = v_add(target, dir_to_cam)
    up_ref = (0.0, 1.0 if sin_phi > 0.0 else -1.0, 0.0)
    right = v_unit(v_cross(up_ref, dir_to_cam))
    up = v_unit(v_cross(dir_to_cam, right))
    to_cam = v_unit(dir_to_cam)
    c2w_row_major = (
        right[0], up[0], to_cam[0],
        right[1], up[1], to_cam[1],
        right[2], up[2], to_cam[2],
    )
    lines = [
        f"{orig_cam['hfov']:.10g} {orig_cam['vfov']:.10g} {orig_cam['ar']:.10g} {orig_cam['nclip']:.10g} {orig_cam['fclip']:.10g}",
        f"{eye[0]:.10g} {eye[1]:.10g} {eye[2]:.10g} {target[0]:.10g} {target[1]:.10g} {target[2]:.10g}",
        f"{phi:.10g} {theta:.10g} {r:.10g} {orig_cam['min_r']:.10g} {orig_cam['max_r']:.10g}",
        " ".join(f"{x:.10g}" for x in c2w_row_major),
        f"{orig_cam['sw']:.10g} {orig_cam['sh']:.10g} {orig_cam['sdist']:.10g}",
        f"{orig_cam['focal']:.10g} {orig_cam['lens']:.10g}",
    ]
    Path(path).write_text("\n".join(lines) + "\n")


def build_swing_views(orig_cam, cam_dir, preview=False):
    """Build 48 orbit swing frames + 6 hold frames of the original view at clock 0."""
    cam_dir.mkdir(parents=True, exist_ok=True)
    views = []
    for k in range(48):
        u = k / 48.0
        s = u * u * (3.0 - 2.0 * u)
        az = 0.5 * math.sin(2.0 * math.pi * s)
        if az == 0.0:
            cam_path = ORIG_CSET
        else:
            cam_path = cam_dir / f"swing-{k:04d}.cset"
            write_orbit_cset(cam_path, orig_cam, az)
        views.append((cam_path, az))
    for _ in range(6):
        views.append((ORIG_CSET, 0.0))
    if preview:
        keep = list(range(0, len(views), 2))
        if keep[-1] != len(views) - 1:
            keep.append(len(views) - 1)
        views = [views[i] for i in keep]
    return views


def parse_tag_lines(stdout, tag):
    recs = []
    prefix = tag + " "
    for line in stdout.splitlines():
        if line.startswith(prefix):
            rec = {}
            for tok in line.split(prefix, 1)[1].split():
                k, v = tok.split("=", 1)
                if k == "state":
                    rec[k] = v
                elif k in ("sphere", "landed"):
                    rec[k] = int(v)
                elif "," in v:
                    rec[k] = tuple(float(x) for x in v.split(","))
                else:
                    try:
                        rec[k] = float(v)
                    except ValueError:
                        rec[k] = v
            recs.append(rec)
    return recs


def parse_schedule_lines(stdout):
    return parse_tag_lines(stdout, "[Schedule]")


def parse_last_drop_lines(stdout):
    return {r["sphere"]: r for r in parse_tag_lines(stdout, "[LastDrop]")}


def parse_rupture_lines(stdout):
    return {r["sphere"]: r for r in parse_tag_lines(stdout, "[Rupture]")}


def base_env():
    return {k: v for k, v in os.environ.items() if not k.startswith("CS184_")}


def physics_env(rupture_list, clock_ms):
    env = base_env()
    env.update(
        CS184_RENDERER="spectral",
        CS184_FILM_MODEL="inertial",
        CS184_FILM_SECONDS="0.02",
        CS184_FILM_GRID="32",
        CS184_FILM_DEFORM="1",
        CS184_FILM_DEFORM_AMP="0",
        CS184_FILM_DEFORM_REMESH_ITERS="0",
        CS184_FILM_DEFORM_SUBDIV="4",
        CS184_FILM_RUPTURE="1",
        CS184_FILM_RUPTURE_REFINE="2",
        CS184_FILM_DROPLETS="1",
        CS184_FILM_RECOIL="1",
        CS184_FILM_AIR="1",
        CS184_FILM_VENT="1",
        CS184_FILM_DROP_DRAG="1",
        CS184_FILM_RUPTURE_LIST=rupture_list,
        CS184_FILM_RUPTURE_MS=f"{clock_ms:.6f}",
        CS184_SEED="1",
    )
    return env


def probe_bubbles(exe):
    """Run a tiny whole-bubble render at clock=0 to read exact scene-space [Schedule] entries."""
    env = base_env()
    env.update(
        CS184_RENDERER="spectral",
        CS184_FILM_MODEL="inertial",
        CS184_FILM_SECONDS="0.0",
        CS184_FILM_GRID="8",
        CS184_FILM_DEFORM="1",
        CS184_FILM_DEFORM_AMP="0",
        CS184_FILM_DEFORM_REMESH_ITERS="0",
        CS184_FILM_DEFORM_SUBDIV="2",
        CS184_FILM_RUPTURE="1",
        CS184_FILM_RUPTURE_LIST="0:1,0,0:1",
        CS184_FILM_RUPTURE_MS="0",
        CS184_SEED="1",
    )
    with tempfile.TemporaryDirectory() as tmp_dir:
        probe_png = Path(tmp_dir) / "probe.png"
        p = subprocess.run(
            [
                str(exe),
                "-s", "40",
                "-a", "40", "0",
                "-m", "2",
                "-l", "1",
                "-o", "1",
                "-c", ORIG_CSET.as_posix(),
                "-r", "16", "16",
                "-f", probe_png.as_posix(),
                SCENE,
            ],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    if p.returncode != 0:
        raise RuntimeError(f"Bubble probe failed:\n{p.stdout}\n{p.stderr}")
    recs = parse_schedule_lines(p.stdout)
    if len(recs) != 4:
        raise RuntimeError(f"Expected 4 thin-film bubbles in [Schedule], got {len(recs)}:\n{p.stdout}")
    return recs


def classify_bubbles(bubbles, orig_cam):
    """Order bubbles as: left small, lower small, large, right small (in original camera view)."""
    eye = orig_cam["eye"]
    right = orig_cam["right"]
    up = orig_cam["up"]
    to_cam = orig_cam["to_cam"]

    enriched = []
    for b in bubbles:
        center = (b["x"], b["y"], b["z"])
        d = v_sub(center, eye)
        x_cam = v_dot(d, right)
        y_cam = v_dot(d, up)
        depth = -v_dot(d, to_cam)
        if depth <= 0.0:
            raise ValueError(f"Bubble {b['sphere']} is behind the camera")
        enriched.append(dict(b, center=center, sx=x_cam / depth, sy=y_cam / depth))

    large = max(enriched, key=lambda b: b["radius"])
    small = [b for b in enriched if b["sphere"] != large["sphere"]]
    if len(small) != 3:
        raise ValueError("Expected 1 large and 3 small bubbles")
    lower_small = min(small, key=lambda b: b["sy"])
    lr_small = [b for b in small if b["sphere"] != lower_small["sphere"]]
    left_small = min(lr_small, key=lambda b: b["sx"])
    right_small = max(lr_small, key=lambda b: b["sx"])
    return [left_small, lower_small, large, right_small]


def arange_ms(start, end, step):
    out = []
    k = 0
    while True:
        t = round(start + k * step, 6)
        if t > end + 1e-9:
            break
        out.append(max(0.0, t) if abs(t) < 1e-12 else t)
        k += 1
    return out


def probe_physics_at(exe, rupture_list, clock_ms):
    """Run a tiny render to read [Schedule], [Rupture], and [LastDrop] at clock_ms."""
    env = physics_env(rupture_list, clock_ms)
    with tempfile.TemporaryDirectory() as tmp_dir:
        probe_png = Path(tmp_dir) / "probe.png"
        p = subprocess.run(
            [
                str(exe),
                "-s", "40",
                "-a", "40", "0",
                "-m", "2",
                "-l", "1",
                "-o", "1",
                "-c", ORIG_CSET.as_posix(),
                "-r", "16", "16",
                "-f", probe_png.as_posix(),
                SCENE,
            ],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    if p.returncode != 0:
        raise RuntimeError(f"Physics probe failed at t={clock_ms} ms:\n{p.stdout}\n{p.stderr}")
    return (
        {r["sphere"]: r for r in parse_schedule_lines(p.stdout)},
        parse_rupture_lines(p.stdout),
        parse_last_drop_lines(p.stdout),
    )


def plan_last_drop_frames(exe, rupture_list, large_bubble, large_start_ms, orig_cam, cam_dir, w, h, stride):
    """Probe the large bubble's last drop from closing until 10 ms after landing in 1 ms steps."""
    sid = large_bubble["sphere"]
    sched_ref, rup_ref, ld_ref = probe_physics_at(exe, rupture_list, large_start_ms + 15.0)
    sc = sched_ref[sid]
    if sc["state"] != "gone" or sid not in ld_ref:
        raise RuntimeError(f"Large bubble {sid} not yet gone at t={large_start_ms + 15.0} ms: {sc}")
    close_clock_ms = large_start_ms + sc["close_ms"]
    rup_r = rup_ref[sid]
    scene_factor = sc["radius"] / (rup_r["radius_mm"] * 1e-3)
    center_w = (sc["x"], sc["y"], sc["z"])

    cam_dir.mkdir(parents=True, exist_ok=True)
    times = []
    cam_paths = []
    end_clock_ms = None
    step_ms = 1.0 * stride
    k = 0
    while True:
        t_ms = round(close_clock_ms + k * step_ms, 6)
        if end_clock_ms is not None and t_ms > end_clock_ms + 1e-9:
            break
        if k > 250:
            break
        _, _, lds = probe_physics_at(exe, rupture_list, t_ms)
        ld = lds[sid]
        drop_center_w = (
            center_w[0] + ld["x"][0] * scene_factor,
            center_w[1] + ld["x"][1] * scene_factor,
            center_w[2] + ld["x"][2] * scene_factor,
        )
        drop_radius_w = ld["radius_m"] * scene_factor
        cam_path = cam_dir / f"cam-{k:04d}.cset"
        write_closeup_cset(cam_path, orig_cam, drop_center_w, drop_radius_w, w, h, half_radii=4.0)
        times.append(t_ms)
        cam_paths.append(cam_path)
        if end_clock_ms is None and int(ld["landed"]) == 1:
            end_clock_ms = large_start_ms + ld["land_ms"] + 10.0
        k += 1
    return times, cam_paths


def render_frame(exe, cam_path, png_path, log_path, width, height, spp, rupture_list, clock_ms):
    if png_path.exists():
        stdout = log_path.read_text() if log_path.exists() else ""
        return parse_schedule_lines(stdout), parse_last_drop_lines(stdout), True

    png_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_png = png_path.with_name(png_path.stem + ".tmp.png")
    tmp_log = log_path.with_name(log_path.stem + ".tmp.log")
    if tmp_png.exists():
        tmp_png.unlink()

    env = physics_env(rupture_list, clock_ms)
    cmd = [
        str(exe),
        "-s", str(spp),
        "-a", str(spp), "0",
        "-m", "8",
        "-l", "1",
        "-o", "1",
        "-c", Path(cam_path).as_posix(),
        "-r", str(width), str(height),
        "-f", tmp_png.as_posix(),
        SCENE,
    ]
    p = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    combined = p.stdout + "\n" + p.stderr
    if p.returncode != 0 or "ms tracing" not in combined:
        if tmp_png.exists():
            tmp_png.unlink()
        raise RuntimeError(f"Render failed for {png_path} (t={clock_ms} ms):\n{combined}")

    tmp_log.write_text(p.stdout)
    os.replace(tmp_png, png_path)
    os.replace(tmp_log, log_path)
    return parse_schedule_lines(p.stdout), parse_last_drop_lines(p.stdout), False


def caption_frame(img, clock_ms, slow_factor, text=None):
    out = img.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    if text is None:
        text = f"t = {clock_ms:.2f} ms  |  {slow_factor:.0f}x slower than real time"
    pad_x, pad_y = 6, 4
    bbox = draw.textbbox((0, 0), text)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    box = (6, 6, 6 + tw + 2 * pad_x, 6 + th + 2 * pad_y)
    draw.rectangle(box, fill=(16, 16, 20))
    draw.text((6 + pad_x, 6 + pad_y), text, fill=(240, 240, 245))
    return out


def save_shared_palette_gif(frames, out_gif):
    if not frames:
        return
    w, h = frames[0].size
    # Sample up to 12 evenly spaced frames into a strip to build one shared palette.
    if len(frames) <= 12:
        sample_idxs = list(range(len(frames)))
    else:
        sample_idxs = sorted({round(i * (len(frames) - 1) / 11) for i in range(12)})
    strip = Image.new("RGB", (w, h * len(sample_idxs)))
    for row, idx in enumerate(sample_idxs):
        strip.paste(frames[idx], (0, row * h))
    palette_img = strip.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    quantized = [f.quantize(palette=palette_img, dither=Image.Dither.NONE) for f in frames]
    durations = [FRAME_DURATION_MS] * (len(quantized) - 1) + [LAST_FRAME_HOLD_MS]
    tmp_gif = out_gif.with_name(out_gif.stem + ".tmp.gif")
    quantized[0].save(
        tmp_gif,
        format="GIF",
        save_all=True,
        append_images=quantized[1:],
        duration=durations,
        loop=0,
        optimize=False,
    )
    os.replace(tmp_gif, out_gif)


def main():
    parser = argparse.ArgumentParser(description="Render six popping-bubble GIFs of CBbubbles.dae.")
    parser.add_argument("exe", help="Path to pathtracer executable")
    parser.add_argument("out_dir", help="Output directory")
    parser.add_argument("--preview", action="store_true", help="Half size, 400 spp, every 4th frame")
    parser.add_argument("--only", default=None, help=f"Render only one sequence: {', '.join(VALID_NAMES)}")
    parser.add_argument("--swing-only", action="store_true", help="Render only the opening swing and hold to cornell-swing.gif")
    args = parser.parse_args()

    exe = Path(args.exe).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    only_name = None
    if args.swing_only and args.only is not None:
        raise SystemExit("--swing-only cannot be combined with --only")
    if args.only is not None:
        only_name = args.only[:-4] if args.only.endswith(".gif") else args.only
        if only_name not in VALID_NAMES:
            raise SystemExit(f"Invalid --only {args.only!r}; expected one of: {', '.join(VALID_NAMES)}")

    orig_cam = parse_cset(ORIG_CSET)
    raw_bubbles = probe_bubbles(exe)
    ordered = classify_bubbles(raw_bubbles, orig_cam)

    # Convert viewer-relative spots (right, up, towards camera) into world space.
    list_parts = []
    for b, start_ms, (sr, su, st) in zip(ordered, POP_STARTS_MS, POP_SPOTS_VIEW):
        dir_w = v_add(
            v_add(v_scale(orig_cam["right"], sr), v_scale(orig_cam["up"], su)),
            v_scale(orig_cam["to_cam"], st),
        )
        list_parts.append(
            f"{b['sphere']}:{dir_w[0]:.9g},{dir_w[1]:.9g},{dir_w[2]:.9g}:{start_ms:.6g}"
        )
    rupture_list = ";".join(list_parts)
    print(f"Schedule: {rupture_list}", flush=True)

    scale = 2 if args.preview else 1
    spp = PREVIEW_SPP if args.preview else SPP
    stride = 4 if args.preview else 1

    sequences = []
    if args.swing_only:
        swing_cam_dir = out_dir / "frames" / "cornell-swing" / "cams"
        swing_views = build_swing_views(orig_cam, swing_cam_dir, preview=args.preview)
        swing_cams = [c for c, _ in swing_views]
        swing_az = [a for _, a in swing_views]
        swing_times = [0.0] * len(swing_views)
        swing_caps = ["before the first pop"] * len(swing_views)
        sequences.append(("cornell-swing", swing_cams, 640 // scale, 480 // scale, swing_times, swing_az, swing_caps))
    else:
        room_cam_dir = out_dir / "frames" / "cornell-popping" / "cams"
        swing_views = build_swing_views(orig_cam, room_cam_dir, preview=args.preview)
        room_times_main = (arange_ms(0.0, 17.0, 0.2) + arange_ms(20.0, 143.0, 3.0))[::stride]
        room_cams = [c for c, _ in swing_views] + [ORIG_CSET] * len(room_times_main)
        room_az = [a for _, a in swing_views] + [0.0] * len(room_times_main)
        room_times = [0.0] * len(swing_views) + room_times_main
        room_caps = ["before the first pop"] * len(swing_views) + [None] * len(room_times_main)
        sequences.append(("cornell-popping", room_cams, 640 // scale, 480 // scale, room_times, room_az, room_caps))

        for i, (b, start_ms) in enumerate(zip(ordered, POP_STARTS_MS), start=1):
            cw, ch = 480 // scale, 480 // scale
            cam_path = out_dir / f"pop-{i}.cset"
            write_closeup_cset(cam_path, orig_cam, b["center"], b["radius"], cw, ch)
            is_large = (i == 3)
            if is_large:
                times = (
                    arange_ms(start_ms - 0.4, start_ms + 5.0, 0.1)
                    + arange_ms(start_ms + 6.5, start_ms + 40.0, 1.5)
                )[::stride]
            else:
                times = (
                    arange_ms(start_ms - 0.2, start_ms + 2.2, 0.05)
                    + arange_ms(start_ms + 3.7, start_ms + 40.0, 1.5)
                )[::stride]
            sequences.append((f"pop-{i}", [cam_path] * len(times), cw, ch, times, [0.0] * len(times), [None] * len(times)))

        if only_name is None or only_name == "last-drop":
            lw, lh = 480 // scale, 480 // scale
            ld_cam_dir = out_dir / "frames" / "last-drop" / "cams"
            ld_times, ld_cams = plan_last_drop_frames(
                exe, rupture_list, ordered[2], POP_STARTS_MS[2], orig_cam, ld_cam_dir, lw, lh, stride
            )
            sequences.append(("last-drop", ld_cams, lw, lh, ld_times, [0.0] * len(ld_times), [None] * len(ld_times)))

        if only_name is not None:
            sequences = [s for s in sequences if s[0] == only_name]

    fieldnames = [
        "sequence", "frame", "clock_ms", "azimuth_rad", "sphere", "start_ms",
        "elapsed_ms", "close_ms", "state", "x", "y", "z", "radius",
        "drop_x", "drop_y", "drop_z", "drop_vx", "drop_vy", "drop_vz",
        "drop_speed", "drop_landed", "drop_land_ms",
    ]
    for name, cam_paths, w, h, times, azimuths, captions in sequences:
        frame_dir = out_dir / "frames" / name
        frame_dir.mkdir(parents=True, exist_ok=True)
        frames = []
        seq_rows = []
        for idx, (t_ms, cam_path, az, cap) in enumerate(zip(times, cam_paths, azimuths, captions)):
            if cap is not None:
                effective_dt_ms = 1.0
            elif idx == 0 or captions[idx - 1] is not None:
                if idx + 1 < len(times) and captions[idx + 1] is None:
                    effective_dt_ms = times[idx + 1] - t_ms
                else:
                    effective_dt_ms = 1.0
            else:
                effective_dt_ms = t_ms - times[idx - 1]
            slow_factor = FRAME_DURATION_MS / max(effective_dt_ms, 1e-6)
            png_path = frame_dir / f"frame-{idx:04d}.png"
            log_path = frame_dir / f"frame-{idx:04d}.log"
            recs, last_drops, skipped = render_frame(
                exe, cam_path, png_path, log_path, w, h, spp, rupture_list, t_ms
            )
            tag = "skip" if skipped else "done"
            print(f"{name} [{idx + 1}/{len(times)}] t={t_ms:.2f} ms az={az:.4f} ({tag})", flush=True)
            img = Image.open(png_path).convert("RGB")
            frames.append(caption_frame(img, t_ms, slow_factor, text=cap))
            for rec in recs:
                ld = last_drops.get(rec["sphere"])
                if ld is not None:
                    dx, dy, dz = ld["x"]
                    dvx, dvy, dvz = ld["v"]
                    dspeed = v_norm(ld["v"])
                    row_drop = {
                        "drop_x": f"{dx:.9g}",
                        "drop_y": f"{dy:.9g}",
                        "drop_z": f"{dz:.9g}",
                        "drop_vx": f"{dvx:.9g}",
                        "drop_vy": f"{dvy:.9g}",
                        "drop_vz": f"{dvz:.9g}",
                        "drop_speed": f"{dspeed:.9g}",
                        "drop_landed": str(int(ld["landed"])),
                        "drop_land_ms": f"{ld['land_ms']:.6f}" if int(ld["landed"]) == 1 else "-1",
                    }
                else:
                    row_drop = {
                        "drop_x": "",
                        "drop_y": "",
                        "drop_z": "",
                        "drop_vx": "",
                        "drop_vy": "",
                        "drop_vz": "",
                        "drop_speed": "",
                        "drop_landed": "",
                        "drop_land_ms": "",
                    }
                row = {
                    "sequence": name,
                    "frame": idx,
                    "clock_ms": f"{t_ms:.6f}",
                    "azimuth_rad": f"{az:.9g}",
                    "sphere": rec["sphere"],
                    "start_ms": f"{rec['start_ms']:.6f}",
                    "elapsed_ms": f"{rec['elapsed_ms']:.6f}",
                    "close_ms": f"{rec['close_ms']:.6f}",
                    "state": rec["state"],
                    "x": f"{rec['x']:.9g}",
                    "y": f"{rec['y']:.9g}",
                    "z": f"{rec['z']:.9g}",
                    "radius": f"{rec['radius']:.9g}",
                }
                row.update(row_drop)
                seq_rows.append(row)

        seq_csv = frame_dir / "sequence.csv"
        tmp_seq_csv = seq_csv.with_name(seq_csv.stem + ".tmp.csv")
        with tmp_seq_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(seq_rows)
        os.replace(tmp_seq_csv, seq_csv)

        out_gif = out_dir / f"{name}.gif"
        save_shared_palette_gif(frames, out_gif)
        print(f"Wrote {out_gif}", flush=True)

    if not args.swing_only:
        # Merge every sequence CSV present so popping.csv covers all rendered sequences.
        combined_rows = []
        for seq_name in VALID_NAMES:
            seq_csv = out_dir / "frames" / seq_name / "sequence.csv"
            if seq_csv.exists():
                with seq_csv.open("r", newline="") as f:
                    reader = csv.DictReader(f)
                    combined_rows.extend(reader)

        csv_path = out_dir / "popping.csv"
        tmp_csv = csv_path.with_name(csv_path.stem + ".tmp.csv")
        with tmp_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(combined_rows)
        os.replace(tmp_csv, csv_path)
        print(f"Wrote {csv_path}", flush=True)


if __name__ == "__main__":
    main()
