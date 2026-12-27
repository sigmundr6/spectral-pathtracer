"""Render 12 spectral frames over one quadrupole period for studio and original scenes.

Run from checkout root:
    python tests/comparison/shape_sequence.py EXE OUT_DIR
"""
import csv
import math
import os
import subprocess
import sys
from pathlib import Path

from PIL import Image

exe = Path(sys.argv[1]).resolve()
out = Path(sys.argv[2]).resolve()
out.mkdir(parents=True, exist_ok=True)

# Match defaults in src/film/shape.h for the largest sphere (R0 = 15 mm).
R0 = 0.015
h0 = 550e-9
tension = 0.03
gas_density = 1.2
sigma2 = 1000.0 * h0 + (5.0 / 6.0) * gas_density * R0
omega2 = math.sqrt((8.0 * tension) / (sigma2 * R0 * R0))
period = 2.0 * math.pi / omega2
num_frames = 12

base_env = {k: v for k, v in os.environ.items() if not k.startswith("CS184_")}
base_env.update(
    CS184_RENDERER="spectral",
    CS184_FILM_MODEL="inertial",
    CS184_FILM_SPIN="0",
    CS184_FILM_GRID="32",
    CS184_FILM_SHAPE="1",
    CS184_FILM_SHAPE_AMP="0.12",
)

records = []
scenes = [
    ("studio", 400, 400, "bubble.cam", "tests/comparison/bubble.dae"),
    ("original", 480, 360, "original.cset", "dae/sky/CBbubbles.dae"),
]

for name, w, h, cam, scene in scenes:
    frames = []
    for i in range(num_frames):
        seconds = i * period / (num_frames - 1)
        env = dict(base_env, CS184_FILM_SECONDS=f"{seconds:.6f}")
        png = out / f"{name}-{i:02d}.png"
        p = subprocess.run(
            [
                str(exe),
                "-s", "1600",
                "-a", "1600", "0",
                "-m", "6",
                "-l", "1",
                "-o", "1",
                "-c", f"tests/comparison/{cam}",
                "-r", str(w), str(h),
                "-f", png.as_posix(),
                scene,
            ],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if p.returncode or "[Shape]" not in p.stdout or "ms tracing" not in p.stdout:
            raise RuntimeError(p.stdout)

        for line in p.stdout.splitlines():
            if "[Shape]" in line:
                rec = dict(tok.split("=") for tok in line.split("[Shape]")[1].split())
                records.append(dict(scene=name, frame=i, seconds=f"{seconds:.6f}", **rec))
        frames.append(Image.open(png).convert("RGB"))
        print(f"{name} frame {i:02d}/{num_frames - 1} t={seconds * 1000:.2f} ms", flush=True)

    frames[0].save(
        out / f"{name}.gif",
        save_all=True,
        append_images=frames[1:],
        duration=120,
        loop=0,
    )

with (out / "shape.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
    writer.writeheader()
    writer.writerows(records)

print(f"Wrote GIFs and shape.csv to {out}")
