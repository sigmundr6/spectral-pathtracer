"""Render spectral frames of an evolving large-deformation non-ellipsoidal bubble mesh.

Run from checkout root:
    python tests/comparison/deform_sequence.py EXE OUT_DIR [--preview]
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

num_frames = 12
total_seconds = 0.045

base_env = {k: v for k, v in os.environ.items() if not k.startswith("CS184_")}
base_env.update(
    CS184_RENDERER="spectral",
    CS184_FILM_MODEL="inertial",
    CS184_FILM_SPIN="0",
    CS184_FILM_GRID="24",
    CS184_FILM_DEFORM="1",
    CS184_FILM_DEFORM_MODE="lobe",
    CS184_FILM_DEFORM_AMP="0.38",
    CS184_FILM_DEFORM_SUBDIV="3",
    CS184_FILM_DEFORM_REMESH_ITERS="3",
    CS184_FILM_DEFORM_DAMPING="0.06",
)

records = []
scenes = [
    ("studio", 400, 400, "deform.cam", "tests/comparison/bubble.dae"),
    ("original", 480, 360, "original.cset", "dae/sky/CBbubbles.dae"),
]

for name, w, h, cam, scene in scenes:
    preview = "--preview" in sys.argv[3:]
    spp = "800" if preview else "1600"
    if preview:
        w, h = w // 2, h // 2
    frames = []
    for i in range(num_frames):
        seconds = i * total_seconds / (num_frames - 1)
        env = dict(base_env, CS184_FILM_SECONDS=f"{seconds:.6f}")
        png = out / f"{name}-{i:02d}.png"
        p = subprocess.run(
            [
                str(exe),
                "-s", spp,
                "-a", spp, "0",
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
        if p.returncode or "[Deform]" not in p.stdout or "ms tracing" not in p.stdout:
            raise RuntimeError(p.stdout)

        for line in p.stdout.splitlines():
            if "[Deform]" in line:
                rec = dict(tok.split("=", 1) for tok in line.split("[Deform]", 1)[1].split())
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

with (out / "deform.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
    writer.writeheader()
    writer.writerows(records)

print(f"Wrote GIFs and deform.csv to {out}")
