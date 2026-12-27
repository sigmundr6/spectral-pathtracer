"""Verify opt-in small-amplitude bubble shape dynamics and CUDA rendering.

Run from checkout root:
    python tests/shape.py EXE [output.csv]
"""
import csv
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

exe = Path(sys.argv[1]).resolve()
rows = []


def analytic_omega2(radius_m, h_m, tension, gas_density):
    sigma2 = 1000.0 * h_m + (5.0 / 6.0) * gas_density * radius_m
    return math.sqrt((8.0 * tension) / (sigma2 * radius_m * radius_m))


def analytic_omega0(radius_m, h_m, tension, gas_density, gamma, atm_pa=101325.0):
    p0 = atm_pa + 4.0 * tension / radius_m
    sigma0 = 1000.0 * h_m + gas_density * radius_m
    return math.sqrt((3.0 * gamma * p0 - 4.0 * tension / radius_m) / (sigma0 * radius_m))


def run(name, save_img=False, **params):
    env = {k: v for k, v in os.environ.items() if not k.startswith("CS184_")}
    env.update(
        CS184_RENDERER="spectral",
        CS184_FILM_MODEL="inertial",
        CS184_FILM_SPIN="0",
        CS184_FILM_VARIATION="0",
        CS184_FILM_GRAVITY="0",
        CS184_FILM_EVAP_NM_S="0",
        CS184_FILM_GRID="16",
        CS184_FILM_SHAPE="1",
    )
    env.update({"CS184_FILM_" + k: str(v) for k, v in params.items()})
    with tempfile.TemporaryDirectory() as tmp:
        out_png = Path(tmp) / "out.png"
        p = subprocess.run(
            [
                str(exe),
                "-s", "40",
                "-a", "40", "0",
                "-r", "64", "64",
                "-m", "6",
                "-l", "1",
                "-c", "tests/comparison/bubble.cam",
                "-f", out_png.as_posix(),
                "tests/comparison/bubble.dae",
            ],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        assert p.returncode == 0 and "ms tracing" in p.stdout, p.stdout
        img = np.asarray(Image.open(out_png).convert("RGB"), dtype=np.float32) if save_img else None

    def read(tag):
        return [
            {k: float(v) for k, v in (tok.split("=") for tok in line.split(tag)[1].split())}
            for line in p.stdout.splitlines()
            if tag in line
        ]

    film_rec, = read("[Film]")
    shape_recs = read("[Shape]")
    assert len(shape_recs) == 1, p.stdout
    shape = shape_recs[0]
    rows.append(dict(case=name, seconds=float(params["SECONDS"]), **shape))
    print(name, shape, flush=True)
    return shape, img


def main():
    R0 = 0.015
    h0 = 550e-9
    tension = 0.03
    rho_g = 1.2
    gamma = 1.4
    p_atm = 101325.0
    p0_exact = p_atm + 4.0 * tension / R0

    w2 = analytic_omega2(R0, h0, tension, rho_g)
    T2 = 2.0 * math.pi / w2
    w0 = analytic_omega0(R0, h0, tension, rho_g, gamma, p_atm)

    # 1. Rest equilibrium check (amplitude 0 matches static sphere).
    rest, rest_img = run("rest", save_img=True, SECONDS=f"{0.25 * T2:.6f}", SHAPE_AMP=0, BREATH_AMP=0)
    assert abs(rest["q"]) < 1e-12 and abs(rest["b"]) < 1e-12
    assert abs(rest["sx"] - 1.0) < 1e-7 and abs(rest["sy"] - 1.0) < 1e-7 and abs(rest["sz"] - 1.0) < 1e-7
    assert abs(rest["vol_ratio"] - 1.0) < 1e-9
    assert abs(rest["p0_pa"] - p0_exact) < 1e-3
    assert abs(rest["p_pa"] - p0_exact) < 1e-3
    assert abs(rest["omega2"] / w2 - 1.0) < 1e-5
    assert abs(rest["omega0"] / w0 - 1.0) < 1e-5

    # 2. Quadrupole volume conservation, symmetry, energy, and rendered change.
    q0 = 0.12
    start, start_img = run("quad_0", save_img=True, SECONDS=0.0, SHAPE_AMP=q0)
    half, _ = run("quad_half", SECONDS=f"{0.5 * T2:.6f}", SHAPE_AMP=q0)
    full, _ = run("quad_full", SECONDS=f"{T2:.6f}", SHAPE_AMP=q0)

    assert start["sy"] > 1.0 > start["sx"]
    assert half["q"] < -0.05 and half["sy"] < 1.0 < half["sx"]
    assert full["q"] > 0.08 and full["sy"] > 1.0 > full["sx"]
    for st in (start, half, full):
        assert abs(st["sx"] - st["sz"]) < 1e-7
        assert abs(st["vol_ratio"] - 1.0) < 1e-4
        assert abs(st["energy_err"]) < 1e-5
    diff = float(np.mean(np.abs(start_img - rest_img)))
    assert diff > 0.25, f"Expected deformed ellipsoid render to differ from rest sphere, got {diff}"

    # 3. Thin-shell limit (zero gas density) checks analytic omega2 formula.
    w2_shell = analytic_omega2(R0, h0, tension, 0.0)
    T2_shell = 2.0 * math.pi / w2_shell
    shell, _ = run(
        "shell_half",
        SECONDS=f"{0.5 * T2_shell:.6f}",
        SHAPE_AMP=0.08,
        GAS_DENSITY=0.0,
    )
    assert abs(shell["omega2"] / w2_shell - 1.0) < 1e-5
    assert shell["q"] < -0.05

    # 4. Amplitude reversal symmetry.
    rev, _ = run("quad_rev_half", SECONDS=f"{0.5 * T2:.6f}", SHAPE_AMP=-q0)
    assert rev["q"] > 0.05 and abs(rev["sx"] - rev["sz"]) < 1e-7
    # The area potential is asymmetric at finite amplitude. Check odd
    # symmetry in the linear regime and retain both large excursion tests.
    assert abs(rev["energy_err"]) < 1e-5
    pos, _ = run("linear_pos", SECONDS=T2/2, SHAPE_AMP=.001)
    neg, _ = run("linear_neg", SECONDS=T2/2, SHAPE_AMP=-.001)
    assert abs(neg["q"] / pos["q"] + 1.0) < .005

    # Measure the integrated frequency from the first zero crossing.
    for mode, omega in (("q", w2), ("b", w0)):
        period = 2 * math.pi / omega
        samples = []
        for phase in (.245, .255):
            state, _ = run(f"{mode}_{phase}", SECONDS=phase * period,
                           SHAPE_AMP=.001 if mode == "q" else 0,
                           BREATH_AMP=.0001 if mode == "b" else 0)
            samples.append(state[mode])
        a, b = samples
        assert a > 0 > b
        crossing = period * (.245 + .01 * a / (a - b))
        assert abs(4 * crossing / period - 1) < .01

    # 5. Damping reduces oscillation amplitude.
    damped, _ = run("quad_damped", SECONDS=f"{T2:.6f}", SHAPE_AMP=q0, SHAPE_DAMPING=0.15)
    assert 0.0 < damped["q"] < full["q"]

    # 6. Breathing mode and polytropic gas law (adiabatic gamma=1.4 and isothermal gamma=1.0).
    for g in (1.4, 1.0):
        wg = analytic_omega0(R0, h0, tension, rho_g, g, p_atm)
        Tg = 2.0 * math.pi / wg
        br, _ = run(
            f"breath_gamma_{g}",
            SECONDS=f"{0.5 * Tg:.6f}",
            SHAPE_AMP=0.0,
            BREATH_AMP=0.002,
            GAS_GAMMA=g,
        )
        expected_p = br["p0_pa"] * (br["vol_ratio"] ** (-g))
        assert abs(br["omega0"] / wg - 1.0) < 1e-5
        assert abs(br["p_pa"] - expected_p) / expected_p < 1e-4
        assert abs(br["energy_err"]) < 1e-4

    print("Passed rest, volume, frequency, gas-law, reversal, damping, and render checks")
    if len(sys.argv) > 2:
        out_csv = Path(sys.argv[2])
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
