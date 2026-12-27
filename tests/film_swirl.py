"""Check tools/film_swirl.cpp: python tests/film_swirl.py SWIRL_EXE"""
import math
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np

exe = Path(sys.argv[1]).resolve()


def run(**options):
    p = subprocess.run([exe]+[f'{k}={v}' for k, v in options.items()],
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stdout+p.stderr
    return [{k: float(v) for k, v in (t.split('=') for t in line.split()[1:])}
            for line in p.stdout.splitlines() if line.startswith('[Swirl]')]


# A film whose thickness rises linearly along one axis turns rigidly about a
# horizontal axis like a pendulum, an exact solution without drag or viscosity:
# omega^2 = g (rho H / sigma) slope / (2 R).
film, layer = 1000*480e-9, 2*1.2*1.2e-3
omega = math.sqrt(9.81*film/(film+layer)*.4/(2*.02))
test = dict(noise=0, wind=0, evaporation=0, inviscid=1, slope=.4, warmup=0)
errors = []
for lat in (64, 128):
    rows = run(lat=lat, tilt=.05, fps=20, frames=41, dt=.004 if lat == 64 else .002, **test)
    t = np.array([r['t'] for r in rows])
    error = np.abs(np.array([r['tilt'] for r in rows])-.05*np.cos(omega*t)).max()/.05
    errors.append(error)
    assert abs(rows[-1]['mean_nm']-480) < 1e-3
print('Pendulum relative errors', errors)
assert errors[1] < errors[0] and errors[1] < .03, errors

# Without gravity a solid rotation carries the pattern round unchanged.
turn = 2*math.pi/5
with tempfile.TemporaryDirectory() as tmp:
    run(lat=128, grid=64, spin=5, tilt=1.2, gravity=0, fps=1/turn, frames=2,
        out=(Path(tmp)/'f').as_posix(), **test)
    a, b = (np.load(Path(tmp)/f'f-{k:04d}.npy') for k in (0, 1))
assert a.shape == (6, 64, 64) and a.dtype == np.dtype('<f4')
print('Thickness change after one turn, nm', np.abs(a-b).max(), 'of', np.ptp(a))
assert np.abs(a-b).max() < .01*np.ptp(a)

# Evaporation is a plain rate, and stirring only redistributes liquid.
rows = run(lat=64, wind=.05, noise=.2, evaporation=5, warmup=0, fps=1, frames=2)
assert abs(rows[1]['mean_nm']-rows[0]['mean_nm']+5) < .01, rows
assert abs(rows[1]['volume_drift']) < .005, rows
print('Passed pendulum, solid rotation, evaporation and volume checks')
