"""Render a labeled side-by-side spectral comparison of liquid-only vs air-loaded recoil.

Run from checkout root:
    python tests/comparison/air_sequence.py EXE OUT_DIR [--preview]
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
spp = "200" if preview else "1200"

# Wide fixed camera matching recoil_sequence.py so lateral recoil stays in frame.
cam_path = out / "air_wide.cam"
cam_path.write_text(
    "44 44 1 0.01 100\n"
    "0 0 4 0 0 0\n"
    "1.5707963 0 4 0.01 100\n"
    "1 0 0 0 1 0 0 0 1\n"
    "512 512 837.3\n"
    "4 0\n"
)

rupture_times_ms = [0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.4, 2.8, 3.2]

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
    CS184_FILM_RECOIL="1",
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


def render_one(png, t_ms, air_on):
    env = dict(base_env, CS184_FILM_RUPTURE_MS=f"{t_ms:.4f}")
    if air_on:
        env.update(
            CS184_FILM_AIR="1",
            CS184_FILM_AIR_DENSITY="1.2",
            CS184_FILM_AIR_CA="0.5",
            CS184_FILM_AIR_CD="1.0",
            CS184_FILM_AIR_STEP_US="25",
        )
    else:
        env["CS184_FILM_AIR"] = "0"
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
    if "[Recoil]" not in p.stdout:
        raise RuntimeError(f"Missing [Recoil] diagnostic:\n{combined}")
    if air_on and "[Air]" not in p.stdout:
        raise RuntimeError(f"Missing [Air] diagnostic:\n{combined}")
    return (
        parse_tag(p.stdout, "[Recoil]"),
        parse_tag(p.stdout, "[Air]"),
        parse_tag(p.stdout, "[Droplets]"),
    )


def parse_vec(rec, key):
    return [float(v) for v in rec.get(key, "0,0,0").split(",")]


def label_pair(img_left, img_right, t_ms, x_liq, x_air, particles):
    bar_h = 34
    canvas = Image.new("RGB", (w * 2 + 2, h + bar_h), (24, 24, 28))
    canvas.paste(img_left, (0, bar_h))
    canvas.paste(img_right, (w + 2, bar_h))
    draw = ImageDraw.Draw(canvas)
    d_liq_mm = math.sqrt(sum(c * c for c in x_liq)) * 1e3
    d_air_mm = math.sqrt(sum(c * c for c in x_air)) * 1e3
    supp = 100.0 * (1.0 - x_air[0] / x_liq[0]) if abs(x_liq[0]) > 1e-12 else 0.0
    draw.text((8, 6), "Liquid-only recoil", fill=(235, 235, 240))
    draw.text((w + 10, 6), "Air-loaded (const Ca=0.5, Cd=1.0)", fill=(160, 225, 255))
    draw.text((8, 19), f"{t_ms:.1f} ms  |X|={d_liq_mm:.2f} mm  {particles} drops", fill=(170, 175, 185))
    draw.text((w + 10, 19), f"{t_ms:.1f} ms  |X|={d_air_mm:.2f} mm  supp={supp:.1f}%", fill=(155, 200, 220))
    for cx in (w // 2, w + 2 + w // 2):
        draw.line((cx, bar_h, cx, bar_h + 9), fill=(160, 165, 174))
        draw.line((cx, bar_h + h - 10, cx, bar_h + h - 1), fill=(160, 165, 174))
    return canvas


records = []
frames = []
for i, t_ms in enumerate(rupture_times_ms):
    png_liq = out / f"air-liquid-{i:02d}.png"
    png_air = out / f"air-loaded-{i:02d}.png"
    png_pair = out / f"air-pair-{i:02d}.png"

    rc_liq, _, dr_liq = render_one(png_liq, t_ms, air_on=False)
    rc_air, air_rec, dr_air = render_one(png_air, t_ms, air_on=True)

    x_liq = parse_vec(rc_liq, "X")
    x_air = parse_vec(rc_air, "X")
    supp = 100.0 * (1.0 - x_air[0] / x_liq[0]) if abs(x_liq[0]) > 1e-12 else 0.0
    particles = dr_air.get("particles", dr_liq.get("particles", "0"))

    pair = label_pair(
        Image.open(png_liq).convert("RGB"),
        Image.open(png_air).convert("RGB"),
        t_ms,
        x_liq,
        x_air,
        particles,
    )
    pair.save(png_pair)
    frames.append(pair)

    records.append(
        {
            "frame": i,
            "time_ms": f"{t_ms:.4f}",
            "particles": particles,
            "X_liq_x_m": f"{x_liq[0]:.17g}",
            "X_liq_y_m": f"{x_liq[1]:.17g}",
            "X_liq_z_m": f"{x_liq[2]:.17g}",
            "X_air_x_m": f"{x_air[0]:.17g}",
            "X_air_y_m": f"{x_air[1]:.17g}",
            "X_air_z_m": f"{x_air[2]:.17g}",
            "suppression_x_pct": f"{supp:.6f}",
            "drag_work_j": air_rec.get("drag_work_j", "0"),
            "air_steps": air_rec.get("steps", "0"),
            "air_mom_err_norm": air_rec.get("mom_err_norm", "0"),
            "liq_mom_err_norm": rc_liq.get("mom_err_norm", "0"),
        }
    )
    print(
        f"air frame {i:02d}/{len(rupture_times_ms) - 1} "
        f"t={t_ms:.2f} ms Xx_liq={x_liq[0]*1e3:+.3f}mm Xx_air={x_air[0]*1e3:+.3f}mm supp={supp:.2f}%",
        flush=True,
    )

frames[0].save(
    out / "air.gif",
    save_all=True,
    append_images=frames[1:],
    duration=180,
    loop=0,
)

with (out / "air.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
    writer.writeheader()
    writer.writerows(records)

print(f"Wrote air comparison PNGs, air.gif, and air.csv to {out}")
