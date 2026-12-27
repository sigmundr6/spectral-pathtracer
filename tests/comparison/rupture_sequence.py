"""Render a short spectral studio sequence of seeded bubble rupture with a fixed camera and pre-state.

Run from checkout root:
    python tests/comparison/rupture_sequence.py EXE OUT_DIR [--preview]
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
w, h = (200, 200) if preview else (320, 320)
spp = "200" if preview else "2000"

# Intact (0 ms), early growing, mid, and late supported aperture on the same frozen substrate.
rupture_times_ms = [i / 5 for i in range(15)]

base_env = {k: v for k, v in os.environ.items() if not k.startswith("CS184_")}
base_env.update(
    CS184_RENDERER="spectral",
    CS184_FILM_MODEL="inertial",
    CS184_FILM_SPIN="0",
    CS184_FILM_GRID="24",
    CS184_FILM_SECONDS="0.008",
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
)

records = []
frames = []
for i, t_ms in enumerate(rupture_times_ms):
    env = dict(base_env, CS184_FILM_RUPTURE_MS=f"{t_ms:.4f}")
    png = out / f"studio-{i:02d}.png"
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
    if p.returncode or "[Rupture]" not in p.stdout or "ms tracing" not in p.stdout:
        raise RuntimeError(p.stdout)

    for line in p.stdout.splitlines():
        if "[Rupture]" in line:
            rec = dict(tok.split("=", 1) for tok in line.split("[Rupture]", 1)[1].split())
            records.append(dict(frame=i, **rec))
    frames.append(Image.open(png).convert("RGB"))
    print(f"studio frame {i:02d}/{len(rupture_times_ms) - 1} rupture={t_ms:.2f} ms", flush=True)

frames[0].save(
    out / "studio.gif",
    save_all=True,
    append_images=frames[1:],
    duration=110,
    loop=0,
)

with (out / "rupture.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
    writer.writeheader()
    writer.writerows(records)

print(f"Wrote rupture sequence GIF and rupture.csv to {out}")
