"""Render the sunlit bubble from saved film frames.

    python tests/comparison/sunlit_sequence.py EXE FILM_PREFIX OUT_DIR [--samples 6400]

FILM_PREFIX-0000.npy, ... come from tools/film_swirl.cpp. Existing PNGs are kept,
so an interrupted run continues.
"""
import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root/'tools'))
from develop import develop

ap = argparse.ArgumentParser()
ap.add_argument('exe', type=Path)
ap.add_argument('film')
ap.add_argument('out', type=Path)
ap.add_argument('--samples', type=int, default=6400)
ap.add_argument('--size', type=int, default=1080)
ap.add_argument('--exposure', type=float, default=2.6)
ap.add_argument('--glare', type=float, default=.12)
ap.add_argument('--every', type=int, default=1)
a = ap.parse_args()
out = a.out.resolve()
out.mkdir(parents=True, exist_ok=True)
subprocess.run([sys.executable, root/'tools/sunny_sky.py', out/'scene'], check=True)
films = sorted(Path(a.film).resolve().parent.glob(Path(a.film).name+'-*.npy'))[::a.every]
if not films:
    sys.exit('No film frames at '+a.film)
base = {k: v for k, v in os.environ.items() if not k.startswith('CS184_')}


def finish(hdr, png):
    image = develop(np.load(hdr).astype(float), a.exposure, a.glare)
    part = png.with_suffix('.part')
    image.save(part, 'PNG')
    part.replace(png)
    hdr.unlink()


with ThreadPoolExecutor(3) as pool:
    jobs = []
    for film in films:
        name = 'frame-'+film.stem.rsplit('-', 1)[1]
        png, hdr = out/(name+'.png'), out/(name+'.npy')
        if png.exists():
            continue
        env = dict(base, CS184_RENDERER='spectral', CS184_FILM_MODEL='state',
                   CS184_FILM_STATE=film.as_posix(), CS184_SUN=(out/'scene/sun.txt').as_posix(),
                   CS184_HDR_OUTPUT=hdr.as_posix(), CS184_SEED=str(1+int(film.stem[-4:])))
        run = subprocess.run([a.exe.resolve(), '-s', str(a.samples), '-a', str(a.samples), '0', '-o', '0',
                              '-l', '1', '-m', '10', '-r', str(a.size), str(a.size),
                              '-e', (out/'scene/sky.exr').as_posix(), '-c', (out/'scene/bubble.cam').as_posix(),
                              '-f', (out/'preview.png').as_posix(), (out/'scene/bubble.dae').as_posix()],
                             env=env, cwd=out, capture_output=True, text=True)
        if run.returncode or not hdr.exists():
            sys.exit((run.stdout+run.stderr)[-1500:])
        jobs.append(pool.submit(finish, hdr, png))
        if len(jobs) > 6:
            jobs.pop(0).result()
        print(name, run.stdout.split('primitives, ')[-1].splitlines()[0], flush=True)
    for job in jobs:
        job.result()
