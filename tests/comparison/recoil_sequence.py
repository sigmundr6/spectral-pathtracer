"""Render a labeled side-by-side spectral comparison of locked vs free-recoil rupture.

Run from checkout root:
    python tests/comparison/recoil_sequence.py EXE OUT_DIR [--preview]
"""
import csv
import math
import os
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw

exe = Path(sys.argv[1]).resolve()
out = Path(sys.argv[2]).resolve()
out.mkdir(parents=True, exist_ok=True)

preview = "--preview" in sys.argv[3:]
w, h = (240, 240) if preview else (384, 384)
spp = "200" if preview else "1600"

# Wide fixed camera matching bubble.dae scene orientation so recoil travel stays in frame.
cam_path = out / "recoil_wide.cam"
cam_path.write_text(
    "44 44 1 0.01 100\n"
    "0 0 4 0 0 0\n"
    "1.5707963 0 4 0.01 100\n"
    "1 0 0 0 1 0 0 0 1\n"
    "512 512 837.3\n"
    "4 0\n"
)

# Sample from early opening through multiple shedding events and significant lateral recoil.
rupture_times_ms = [i / 5 for i in range(19)]

base_env = {k: v for k, v in os.environ.items() if not k.startswith("CS184_")}
base_env.update(
    CS184_RENDERER="spectral",
    CS184_FILM_MODEL="inertial",
    CS184_FILM_SPIN="0",
    CS184_FILM_GRID="24",
    CS184_FILM_SECONDS="0.0",
    CS184_FILM_NM="950",
    CS184_FILM_VARIATION="0.0",
    CS184_FILM_GRAVITY="9.81",
    CS184_FILM_DEFORM="1",
    CS184_FILM_DEFORM_AMP="0.0",
    CS184_FILM_DEFORM_SUBDIV="3",
    CS184_FILM_DEFORM_REMESH_ITERS="0",
    CS184_FILM_RUPTURE="1",
    CS184_FILM_RUPTURE_X="1.0",
    CS184_FILM_RUPTURE_Y="0.0",
    CS184_FILM_RUPTURE_Z="0.15",
    CS184_FILM_DROPLETS="1",
    CS184_FILM_DROP_FRACTION="0.25",
    CS184_FILM_DROP_SEED="7",
)


def parse_tag(stdout, tag):
    for line in stdout.splitlines():
        if tag in line:
            rec = {}
            for tok in line.split(tag, 1)[1].split():
                k, v = tok.split("=", 1)
                rec[k] = v
            return rec
    return {}


def render_one(png, t_ms, recoil_on):
    env = dict(base_env, CS184_FILM_RUPTURE_MS=f"{t_ms:.4f}", CS184_FILM_RECOIL="1" if recoil_on else "0")
    p = subprocess.run(
        [
            str(exe),
            "-s", spp,
            "-a", spp, "0",
            "-m", "6",
            "-l", "1",
            "-o", "1",
            "-c", cam_path.as_posix(),
            "-r", str(w), str(h),
            "-f", png.as_posix(),
            "tests/comparison/bubble.dae",
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    combined = p.stdout + "\n" + p.stderr
    if p.returncode or "ms tracing" not in combined:
        raise RuntimeError(combined)
    if recoil_on and "[Recoil]" not in p.stdout:
        raise RuntimeError(f"Missing [Recoil] diagnostic:\n{combined}")
    return parse_tag(p.stdout, "[Recoil]"), parse_tag(p.stdout, "[Droplets]")


def label_pair(img_left, img_right, t_ms, x_vec, particles):
    bar_h = 34
    canvas = Image.new("RGB", (w * 2 + 2, h + bar_h), (24, 24, 28))
    canvas.paste(img_left, (0, bar_h))
    canvas.paste(img_right, (w + 2, bar_h))
    draw = ImageDraw.Draw(canvas)
    x_mm = tuple(float(c) * 1e3 for c in x_vec)
    disp_mm = math.sqrt(sum(c * c for c in x_mm))
    draw.text((8, 6), "Fixed center", fill=(235, 235, 240))
    draw.text(
        (w + 10, 6),
        "Free recoil",
        fill=(255, 224, 140),
    )
    draw.text((8, 19), f"{t_ms:.1f} ms   /   {particles} droplets", fill=(170, 175, 185))
    draw.text((w + 10, 19), f"{t_ms:.1f} ms   /   {disp_mm:.2f} mm displacement", fill=(210, 195, 150))
    for cx in (w // 2, w + 2 + w // 2):
        draw.line((cx, bar_h, cx, bar_h + 9), fill=(160,165,174))
        draw.line((cx, bar_h+h-10, cx, bar_h+h-1), fill=(160,165,174))
    return canvas


records = []
frames = []
for i, t_ms in enumerate(rupture_times_ms):
    png_lock = out / f"recoil-locked-{i:02d}.png"
    png_free = out / f"recoil-free-{i:02d}.png"
    png_pair = out / f"recoil-pair-{i:02d}.png"

    _, dr_lock = render_one(png_lock, t_ms, recoil_on=False)
    rc_free, dr_free = render_one(png_free, t_ms, recoil_on=True)

    x_str = rc_free.get("X", "0,0,0")
    x_vals = [float(v) for v in x_str.split(",")]
    u_str = rc_free.get("U", "0,0,0")
    u_vals = [float(v) for v in u_str.split(",")]
    disp_m = math.sqrt(sum(c * c for c in x_vals))
    particles = dr_free.get("particles", dr_lock.get("particles", "0"))

    pair = label_pair(
        Image.open(png_lock).convert("RGB"),
        Image.open(png_free).convert("RGB"),
        t_ms,
        x_vals,
        particles,
    )
    pair.save(png_pair)
    frames.append(pair)

    records.append(
        {
            "frame": i,
            "time_ms": f"{t_ms:.4f}",
            "time_s": rc_free.get("time_s", ""),
            "particles": particles,
            "X_x_m": f"{x_vals[0]:.17g}",
            "X_y_m": f"{x_vals[1]:.17g}",
            "X_z_m": f"{x_vals[2]:.17g}",
            "X_mag_m": f"{disp_m:.17g}",
            "U_x_ms": f"{u_vals[0]:.17g}",
            "U_y_ms": f"{u_vals[1]:.17g}",
            "U_z_ms": f"{u_vals[2]:.17g}",
            "F_err_norm": rc_free.get("F_err_norm", ""),
            "mom_err_norm": rc_free.get("mom_err_norm", ""),
        }
    )
    print(
        f"recoil frame {i:02d}/{len(rupture_times_ms) - 1} "
        f"t={t_ms:.2f} ms |X|={disp_m*1e3:.3f} mm Xx={x_vals[0]*1e3:+.3f} mm particles={particles}",
        flush=True,
    )

frames[0].save(
    out / "recoil.gif",
    save_all=True,
    append_images=frames[1:],
    duration=120,
    loop=0,
)

with (out / "recoil.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
    writer.writeheader()
    writer.writerows(records)

print(f"Wrote recoil comparison PNGs, recoil.gif, and recoil.csv to {out}")
