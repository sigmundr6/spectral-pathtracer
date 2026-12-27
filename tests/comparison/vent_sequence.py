"""Render a labeled fixed-camera side-by-side spectral comparison of air vs air+vent recoil.

Run from checkout root:
    python tests/comparison/vent_sequence.py EXE OUT_DIR [--preview]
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
spp = "200" if preview else "800"

# Wide fixed camera matching air_sequence.py so lateral recoil stays in frame.
cam_path = out / "vent_wide.cam"
cam_path.write_text(
    "44 44 1 0.01 100\n"
    "0 0 4 0 0 0\n"
    "1.5707963 0 4 0.01 100\n"
    "1 0 0 0 1 0 0 0 1\n"
    "512 512 837.3\n"
    "4 0\n"
)

rupture_times_ms = [0.0, 0.1, 0.2, 0.4, 0.8, 1.2, 1.6, 2.0, 2.4]

base_env = {k: v for k, v in os.environ.items() if not k.startswith("CS184_")}
base_env.update(
    CS184_RENDERER="spectral",
    CS184_FILM_MODEL="inertial",
    CS184_FILM_SPIN="0",
    CS184_FILM_GRID="24",
    CS184_FILM_SECONDS="0.0",
    CS184_FILM_NM="550",
    CS184_FILM_VARIATION="0.0",
    CS184_FILM_GRAVITY="0.0",
    CS184_FILM_TENSION="0.03",
    CS184_FILM_RADIUS_MM="15",
    CS184_FILM_DEFORM="1",
    CS184_FILM_DEFORM_AMP="0.0",
    CS184_FILM_DEFORM_SUBDIV="3",
    CS184_FILM_DEFORM_REMESH_ITERS="0",
    CS184_FILM_RUPTURE="1",
    CS184_FILM_RUPTURE_X="1.0",
    CS184_FILM_RUPTURE_Y="0.0",
    CS184_FILM_RUPTURE_Z="0.0",
    CS184_FILM_DROPLETS="0",
    CS184_FILM_RECOIL="1",
    CS184_FILM_AIR="1",
    CS184_FILM_AIR_DENSITY="1.2",
    CS184_FILM_AIR_CA="0.5",
    CS184_FILM_AIR_CD="1.0",
    CS184_FILM_AIR_STEP_US="10",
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


def render_one(png, t_ms, vent_on):
    env = dict(base_env, CS184_FILM_RUPTURE_MS=f"{t_ms:.4f}")
    if vent_on:
        env.update(
            CS184_FILM_VENT="1",
            CS184_FILM_VENT_CD="0.65",
            CS184_FILM_VENT_SCALE="1.0",
            CS184_FILM_VENT_STEP_US="10",
        )
    else:
        env["CS184_FILM_VENT"] = "0"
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
    if "[Recoil]" not in p.stdout or "[Air]" not in p.stdout:
        raise RuntimeError(f"Missing [Recoil]/[Air] diagnostic:\n{combined}")
    if vent_on and "[Vent]" not in p.stdout:
        raise RuntimeError(f"Missing [Vent] diagnostic:\n{combined}")
    return (
        parse_tag(p.stdout, "[Recoil]"),
        parse_tag(p.stdout, "[Air]"),
        parse_tag(p.stdout, "[Vent]"),
    )


def parse_vec(rec, key):
    return [float(v) for v in rec.get(key, "0,0,0").split(",")]


def label_pair(img_left, img_right, t_ms, dx_um, q_pa, x_air_mm, x_vent_mm):
    bar_h = 34
    canvas = Image.new("RGB", (w * 2 + 2, h + bar_h), (24, 24, 28))
    canvas.paste(img_left, (0, bar_h))
    canvas.paste(img_right, (w + 2, bar_h))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 6), "Air-only (Ca=0.5, Cd=1.0)", fill=(235, 235, 240))
    draw.text((w + 10, 6), "Air + vent (Cd=0.65, scale=1)", fill=(160, 225, 255))
    draw.text((8, 19), f"{t_ms:.1f} ms  Xx={x_air_mm:+.3f} mm", fill=(170, 175, 185))
    draw.text((w + 10, 19), f"q={q_pa:.3f} Pa  dXx={dx_um:+.2f} um  Xx={x_vent_mm:+.3f} mm", fill=(155, 200, 220))
    for cx in (w // 2, w + 2 + w // 2):
        draw.line((cx, bar_h, cx, bar_h + 9), fill=(160, 165, 174))
        draw.line((cx, bar_h + h - 10, cx, bar_h + h - 1), fill=(160, 165, 174))
    return canvas


records = []
frames = []
for i, t_ms in enumerate(rupture_times_ms):
    png_air = out / f"vent-air-{i:02d}.png"
    png_both = out / f"vent-both-{i:02d}.png"
    png_pair = out / f"vent-pair-{i:02d}.png"

    rc_air, air_only, _ = render_one(png_air, t_ms, vent_on=False)
    rc_both, air_both, vent_rec = render_one(png_both, t_ms, vent_on=True)

    x_air = parse_vec(rc_air, "X")
    x_both = parse_vec(rc_both, "X")
    dx_um = (x_both[0] - x_air[0]) * 1e6
    q_pa = float(vent_rec.get("q_pa", "0"))

    pair = label_pair(
        Image.open(png_air).convert("RGB"),
        Image.open(png_both).convert("RGB"),
        t_ms,
        dx_um,
        q_pa,
        x_air[0] * 1e3,
        x_both[0] * 1e3,
    )
    pair.save(png_pair)
    frames.append(pair)

    records.append(
        {
            "frame": i,
            "time_ms": f"{t_ms:.4f}",
            "q_pa": f"{q_pa:.17g}",
            "X_air_x_m": f"{x_air[0]:.17g}",
            "X_air_y_m": f"{x_air[1]:.17g}",
            "X_air_z_m": f"{x_air[2]:.17g}",
            "X_vent_x_m": f"{x_both[0]:.17g}",
            "X_vent_y_m": f"{x_both[1]:.17g}",
            "X_vent_z_m": f"{x_both[2]:.17g}",
            "dX_x_um": f"{dx_um:.6f}",
            "H_x_Ns": str(parse_vec(vent_rec, "H")[0]),
            "depleted": vent_rec.get("depleted", "0"),
            "depletion_s": vent_rec.get("depletion_s", "-1"),
            "vent_steps": vent_rec.get("steps", "0"),
            "vent_mom_err_norm": vent_rec.get("mom_err_norm", "0"),
            "vent_mass_err_norm": vent_rec.get("mass_err_norm", "0"),
            "air_mom_err_norm": air_only.get("mom_err_norm", "0"),
            "both_air_mom_err_norm": air_both.get("mom_err_norm", "0"),
        }
    )
    print(
        f"vent frame {i:02d}/{len(rupture_times_ms) - 1} "
        f"t={t_ms:.2f} ms q={q_pa:.4f} Pa dXx={dx_um:+.2f} um",
        flush=True,
    )

frames[0].save(
    out / "vent.gif",
    save_all=True,
    append_images=frames[1:],
    duration=200,
    loop=0,
)

with (out / "vent.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
    writer.writeheader()
    writer.writerows(records)

print(f"Wrote vent comparison PNGs, vent.gif, and vent.csv to {out}")
