"""Render the same puncture with liquid-only recoil, with 6d air + venting, and with droplet drag.

Run from checkout root:
    python tests/comparison/drag_sequence.py EXE OUT_DIR [--preview] [--baseline EXE_6D]

The first two panels use the baseline executable when one is given.
"""
import csv
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw

args = sys.argv[1:]
baseline = None
if "--baseline" in args:
    at = args.index("--baseline")
    baseline = Path(args[at + 1]).resolve()
    del args[at:at + 2]
preview = "--preview" in args
exe = Path(args[0]).resolve()
out = Path(args[1]).resolve()
baseline = baseline or exe
out.mkdir(parents=True, exist_ok=True)

w, h = (240, 240) if preview else (384, 384)
spp = "200" if preview else "800"
step_ms = 0.4 if preview else 0.1
last_ms = 2.8
times_ms = [round(i * step_ms, 4) for i in range(int(round(last_ms / step_ms)) + 1)]

# Like the camera in air_sequence.py, but as wide as the studio lights allow.
cam_path = out / "drag_wide.cam"
cam_path.write_text(
    "46 46 1 0.01 100\n0 0 4 0 0 0\n1.5707963 0 4 0.01 100\n"
    "1 0 0 0 1 0 0 0 1\n512 512 837.3\n4 0\n"
)

base_env = {k: v for k, v in os.environ.items() if not k.startswith("CS184_")}
base_env.update(
    CS184_RENDERER="spectral",
    CS184_FILM_MODEL="inertial",
    CS184_FILM_SPIN="0",
    CS184_FILM_GRID="24",
    CS184_FILM_SECONDS="0.0",
    CS184_FILM_NM="550",
    CS184_FILM_VARIATION="0.0",
    CS184_FILM_TENSION="0.03",
    CS184_FILM_RADIUS_MM="15",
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
air_vent = dict(
    CS184_FILM_AIR="1",
    CS184_FILM_AIR_DENSITY="1.2",
    CS184_FILM_AIR_CA="0.5",
    CS184_FILM_AIR_CD="1.0",
    CS184_FILM_AIR_STEP_US="10",
    CS184_FILM_VENT="1",
    CS184_FILM_VENT_CD="0.65",
    CS184_FILM_VENT_STEP_US="10",
)
cases = [
    ("liquid", "No air effects", baseline, {}),
    ("airvent", "6d: air + venting", baseline, air_vent),
    ("drag", "New: + droplet drag", exe, dict(air_vent, CS184_FILM_DROP_DRAG="1")),
]


def parse_tag(stdout, tag):
    for line in stdout.splitlines():
        if tag in line:
            return dict(tok.split("=", 1) for tok in line.split(tag, 1)[1].split())
    return {}


def render(job):
    i, t_ms, (name, _, binary, extra) = job
    png = out / f"drag-{name}-{i:02d}.png"
    p = subprocess.run(
        [str(binary), "-s", spp, "-a", spp, "0", "-m", "6", "-l", "1", "-o", "1",
         "-c", cam_path.as_posix(), "-r", str(w), str(h), "-f", png.as_posix(),
         "tests/comparison/bubble.dae"],
        env=dict(base_env, **extra, CS184_FILM_RUPTURE_MS=f"{t_ms:.4f}"),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    combined = p.stdout + "\n" + p.stderr
    if p.returncode or "ms tracing" not in combined or "[Recoil]" not in p.stdout:
        raise RuntimeError(combined)
    if name == "drag" and t_ms > 0 and "[DropDrag]" not in p.stdout:
        raise RuntimeError(f"Missing [DropDrag] diagnostic:\n{p.stdout}")
    return (i, name), (png, {t: parse_tag(p.stdout, f"[{t}]") for t in ("Recoil", "Droplets", "DropDrag")})


jobs = [(i, t, c) for i, t in enumerate(times_ms) for c in cases]
with ThreadPoolExecutor(max_workers=3) as pool:
    done = dict(pool.map(render, jobs))

bar_h, gap = 34, 2
frames, records = [], []
for i, t_ms in enumerate(times_ms):
    canvas = Image.new("RGB", (w * 3 + gap * 2, h + bar_h), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    row = {"frame": i, "time_ms": t_ms}
    for k, (name, label, _, _) in enumerate(cases):
        png, tags = done[(i, name)]
        x0 = k * (w + gap)
        canvas.paste(Image.open(png).convert("RGB"), (x0, bar_h))
        shift_mm = float(tags["Recoil"]["X"].split(",")[0]) * 1e3
        drops = int(tags["Droplets"].get("particles", 0))
        lag_mm = float(tags["DropDrag"].get("mean_shortfall_m", 0)) * 1e3
        info = f"{t_ms:.1f} ms  bubble {shift_mm:+.2f} mm"
        if name == "drag":
            info = f"{t_ms:.1f} ms  drops {lag_mm:.2f} mm behind drag-free path (mean)"
        draw.text((x0 + 8, 6), label, fill=(235, 235, 240) if k < 2 else (160, 225, 255))
        draw.text((x0 + 8, 19), info, fill=(170, 175, 185))
        row.update({f"{name}_shift_mm": shift_mm, f"{name}_drops": drops})
    row["drag_mean_shortfall_mm"] = lag_mm
    records.append(row)
    frames.append(canvas)

frames[len(frames) * 3 // 4].save(out / "drag-still.png")
durations = [90] * len(frames)
durations[-1] = 900
frames[0].save(out / "drag.gif", save_all=True, append_images=frames[1:], duration=durations, loop=0)
with (out / "drag.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)
print(f"Wrote {len(frames)} frames, drag.gif, and drag.csv to {out}; last row {records[-1]}")
