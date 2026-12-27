"""Render a short spectral studio sequence of rim fragmentation and ballistic droplet transport.

Run from checkout root:
    python tests/comparison/droplet_sequence.py EXE OUT_DIR [--preview]
"""
import csv
import os
import subprocess
import sys
from pathlib import Path

from PIL import Image

exe = Path(sys.argv[1]).resolve()
out = Path(sys.argv[2]).resolve()
out.mkdir(parents=True, exist_ok=True)

preview = "--preview" in sys.argv[3:]
w, h = (240, 240) if preview else (400, 400)
spp = "200" if preview else "1600"

# Sample from warm-up through multiple shedding events on a fixed pre-state.
rupture_times_ms = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0]

base_env = {k: v for k, v in os.environ.items() if not k.startswith("CS184_")}
base_env.update(
    CS184_RENDERER="spectral",
    CS184_FILM_MODEL="inertial",
    CS184_FILM_SPIN="0",
    CS184_FILM_GRID="24",
    CS184_FILM_SECONDS="0.008",
    CS184_FILM_NM="950",
    CS184_FILM_GRAVITY="9.81",
    CS184_FILM_DEFORM="1",
    CS184_FILM_DEFORM_MODE="lobe",
    CS184_FILM_DEFORM_AMP="0.35",
    CS184_FILM_DEFORM_SUBDIV="3",
    CS184_FILM_DEFORM_REMESH_ITERS="3",
    CS184_FILM_DEFORM_DAMPING="0.06",
    CS184_FILM_RUPTURE="1",
    CS184_FILM_RUPTURE_X="0.25",
    CS184_FILM_RUPTURE_Y="0.20",
    CS184_FILM_RUPTURE_Z="0.95",
    CS184_FILM_DROPLETS="1",
    CS184_FILM_DROP_FRACTION="0.35",
    CS184_FILM_DROP_SEED="7",
)

records = []
frames = []
for i, t_ms in enumerate(rupture_times_ms):
    env = dict(base_env, CS184_FILM_RUPTURE_MS=f"{t_ms:.4f}")
    png = out / f"droplets-{i:02d}.png"
    p = subprocess.run(
        [
            str(exe),
            "-s", spp,
            "-a", spp, "0",
            "-m", "6",
            "-l", "1",
            "-o", "1",
            "-c", "tests/comparison/deform.cam",
            "-r", str(w), str(h),
            "-f", png.as_posix(),
            "tests/comparison/bubble.dae",
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if p.returncode or "[Droplets]" not in p.stdout or "ms tracing" not in p.stdout:
        raise RuntimeError(p.stdout)

    rec = {"frame": str(i)}
    for line in p.stdout.splitlines():
        if "[Droplets]" in line:
            for tok in line.split("[Droplets]", 1)[1].split():
                k, v = tok.split("=", 1)
                rec[k] = v
        if "[Rupture]" in line:
            for tok in line.split("[Rupture]", 1)[1].split():
                k, v = tok.split("=", 1)
                rec["rupture_" + k] = v
    records.append(rec)
    frames.append(Image.open(png).convert("RGB"))
    print(f"droplets frame {i:02d}/{len(rupture_times_ms) - 1} t={t_ms:.2f} ms particles={rec.get('particles', '0')}", flush=True)

frames[0].save(
    out / "droplets.gif",
    save_all=True,
    append_images=frames[1:],
    duration=160,
    loop=0,
)

with (out / "droplets.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in records for k in r)))
    writer.writeheader()
    writer.writerows(records)

print(f"Wrote droplet sequence GIF and droplets.csv to {out}")
