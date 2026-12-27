"""Verify opt-in Schiller-Naumann air drag on detached droplets.

Run from checkout root:
    python tests/drop_drag.py EXE [output.csv]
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

RHO_LIQ = 1000.0
RHO_AIR = 1.2
MU_AIR = 1.81e-5
MAX_RE = 800.0
PY_MAX_STEP_S = 2e-6


def parse_tag(stdout, tag):
    out = []
    for line in stdout.splitlines():
        if line.startswith(tag + " "):
            rec = {}
            for tok in line.split(tag, 1)[1].split():
                k, v = tok.split("=", 1)
                if "," in v:
                    rec[k] = tuple(float(x) for x in v.split(","))
                else:
                    try:
                        rec[k] = float(v)
                    except ValueError:
                        rec[k] = v
            out.append(rec)
    return out


def extract_lines(stdout, tag):
    return [line for line in stdout.splitlines() if line.startswith(tag + " ")]


def base_env():
    return {k: v for k, v in os.environ.items() if not k.startswith("CS184_")}


def run_raw(env_overrides, scene="tests/comparison/bubble.dae", cam="tests/comparison/bubble.cam",
            save_img=False, res=(64, 64), spp=40):
    env = base_env()
    env.update(
        CS184_RENDERER="spectral",
        CS184_FILM_MODEL="inertial",
        CS184_FILM_SPIN="0",
        CS184_FILM_GRAVITY="0",
        CS184_FILM_EVAP_NM_S="0",
        CS184_FILM_GRID="16",
    )
    for k, v in env_overrides.items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = str(v)
    with tempfile.TemporaryDirectory() as tmp:
        out_png = Path(tmp) / "out.png"
        cmd = [
            str(exe),
            "-s", str(spp),
            "-a", str(spp), "0",
            "-r", str(res[0]), str(res[1]),
            "-m", "6",
            "-l", "1",
            "-c", cam,
            "-f", out_png.as_posix(),
            scene,
        ]
        p = subprocess.run(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        img = None
        if save_img and p.returncode == 0 and out_png.exists():
            img = np.asarray(Image.open(out_png).convert("RGB"), dtype=np.float32)
    return p, img


def run_ok(name, save_img=False, scene="tests/comparison/bubble.dae",
           cam="tests/comparison/bubble.cam", res=(64, 64), spp=40, **params):
    env_overrides = {
        "CS184_FILM_DEFORM": "1",
        "CS184_FILM_RUPTURE": "1",
        "CS184_FILM_DROPLETS": "1",
    }
    for k, v in params.items():
        key = k if k.startswith("CS184_") else "CS184_FILM_" + k
        env_overrides[key] = v
    p, img = run_raw(env_overrides, scene=scene, cam=cam, save_img=save_img, res=res, spp=spp)
    combined = p.stdout + "\n" + p.stderr
    assert p.returncode == 0 and "ms tracing" in combined, f"{name} failed:\n{combined}"
    drag_recs = parse_tag(p.stdout, "[DropDrag]")
    for rec in drag_recs:
        rows.append(dict(case=name, **rec))
    if drag_recs:
        print(name, drag_recs[0], flush=True)
    else:
        print(name, "(no [DropDrag])", flush=True)
    return p.stdout, img


def expect_fail(name, expected_var, **env_overrides):
    p, _ = run_raw(env_overrides, save_img=False, res=(32, 32), spp=40)
    combined = p.stdout + "\n" + p.stderr
    assert p.returncode != 0, f"Expected failure for {name}, but command succeeded:\n{combined}"
    assert expected_var in combined, f"Expected {expected_var!r} in error for {name}, got:\n{combined}"
    print(f"rejected_ok {name}: exit={p.returncode}", flush=True)


def v_add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def v_sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def v_scale(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def v_dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def v_norm(a):
    return math.sqrt(v_dot(a, a))


def v_cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def integrate_particle_py(x0, v0, age_s, r, mass, gravity, scale=1.0):
    """Independent classic RK4 integration of Schiller-Naumann drag (dt <= 2 us)."""
    if age_s <= 0.0:
        return x0, v0
    g_vec = (0.0, -gravity, 0.0)
    n_steps = max(1, int(math.ceil(age_s / PY_MAX_STEP_S)))
    dt = age_s / n_steps

    def accel(v):
        speed = v_norm(v)
        re = (2.0 * RHO_AIR * r * speed) / MU_AIR
        assert re <= MAX_RE, f"Reference Re={re} exceeded {MAX_RE}"
        coeff = scale * 6.0 * math.pi * MU_AIR * r * (1.0 + 0.15 * (re ** 0.687))
        return v_sub(g_vec, v_scale(v, coeff / mass))

    x = x0
    v = v0
    for _ in range(n_steps):
        k1v = accel(v)
        k1x = v

        v2 = v_add(v, v_scale(k1v, 0.5 * dt))
        k2v = accel(v2)
        k2x = v2

        v3 = v_add(v, v_scale(k2v, 0.5 * dt))
        k3v = accel(v3)
        k3x = v3

        v4 = v_add(v, v_scale(k3v, dt))
        k4v = accel(v4)
        k4x = v4

        dx = v_scale(v_add(v_add(k1x, v_scale(k2x, 2.0)), v_add(v_scale(k3x, 2.0), k4x)), dt / 6.0)
        dv = v_scale(v_add(v_add(k1v, v_scale(k2v, 2.0)), v_add(v_scale(k3v, 2.0), k4v)), dt / 6.0)
        x = v_add(x, dx)
        v = v_add(v, dv)
    return x, v


def main():
    common_uniform = dict(
        SECONDS=0.0,
        DEFORM_AMP=0.0,
        DEFORM_SUBDIV=3,
        DEFORM_REMESH_ITERS=0,
        VARIATION=0.0,
        NM=550.0,
        TENSION=0.03,
        RADIUS_MM=15.0,
        DROP_FRACTION=0.12,
        DROP_SEED=1,
    )

    # 1. Invalid flags, scales, missing droplets, and incompatible models.
    base_valid = dict(
        CS184_FILM_DEFORM="1",
        CS184_FILM_RUPTURE="1",
        CS184_FILM_DROPLETS="1",
    )
    expect_fail("bad_flag", "CS184_FILM_DROP_DRAG", CS184_FILM_DROP_DRAG="maybe", **base_valid)
    expect_fail("scale_neg", "CS184_FILM_DROP_DRAG_SCALE", CS184_FILM_DROP_DRAG="1", CS184_FILM_DROP_DRAG_SCALE="-0.1", **base_valid)
    expect_fail("scale_high", "CS184_FILM_DROP_DRAG_SCALE", CS184_FILM_DROP_DRAG="1", CS184_FILM_DROP_DRAG_SCALE="2.1", **base_valid)
    expect_fail("scale_nan", "CS184_FILM_DROP_DRAG_SCALE", CS184_FILM_DROP_DRAG="1", CS184_FILM_DROP_DRAG_SCALE="nan", **base_valid)
    expect_fail("no_droplets", "CS184_FILM_DROP_DRAG", CS184_FILM_DEFORM="1", CS184_FILM_RUPTURE="1", CS184_FILM_DROPLETS="0", CS184_FILM_DROP_DRAG="1")
    expect_fail("perlin_model", "CS184_FILM_DROP_DRAG", CS184_FILM_MODEL="perlin", CS184_FILM_DROP_DRAG="1")
    expect_fail("constant_model", "CS184_FILM_DROP_DRAG", CS184_FILM_MODEL="constant", CS184_FILM_DROP_DRAG="1")

    # 2. Drag unset, drag 0, and drag 1 with scale 0 give identical pixels and [Drop] lines.
    out_unset, img_unset = run_ok(
        "drag_unset", save_img=True, RUPTURE_MS=1.8, DROP_LOG=1, **common_uniform
    )
    out_off, img_off = run_ok(
        "drag_0", save_img=True, RUPTURE_MS=1.8, DROP_LOG=1, DROP_DRAG=0, **common_uniform
    )
    out_s0, img_s0 = run_ok(
        "drag_scale_0", save_img=True, RUPTURE_MS=1.8, DROP_LOG=1, DROP_DRAG=1, DROP_DRAG_SCALE=0, **common_uniform
    )
    assert float(np.max(np.abs(img_unset - img_off))) == 0.0, "drag unset vs 0 pixels differ"
    assert float(np.max(np.abs(img_unset - img_s0))) == 0.0, "drag unset vs scale 0 pixels differ"
    drops_unset = extract_lines(out_unset, "[Drop]")
    drops_off = extract_lines(out_off, "[Drop]")
    drops_s0 = extract_lines(out_s0, "[Drop]")
    assert drops_unset and drops_unset == drops_off == drops_s0, "[Drop] lines differ between unset, 0, and scale 0"
    assert not parse_tag(out_unset, "[DropDrag]"), "drag unset should not print [DropDrag]"
    assert not parse_tag(out_off, "[DropDrag]"), "drag 0 should not print [DropDrag]"
    drag_s0 = parse_tag(out_s0, "[DropDrag]")
    assert len(drag_s0) == 1 and int(drag_s0[0]["active"]) == 0, f"scale 0 must report active=0: {drag_s0}"

    # 3. Independent Python RK4 reference match (without and with gravity).
    out_s1, _ = run_ok(
        "drag_s1_g0", RUPTURE_MS=1.8, DROP_LOG=1, DROP_DRAG=1, DROP_DRAG_SCALE=1.0,
        GRAVITY=0.0, **common_uniform
    )
    dp_s1 = parse_tag(out_s1, "[Drop]")
    dd_s1 = parse_tag(out_s1, "[DropDrag]")[0]
    assert int(dd_s1["active"]) == 1 and len(dp_s1) == int(dd_s1["particles"]) and len(dp_s1) > 0

    t_req = 1.8e-3
    for dp in dp_s1:
        age = max(0.0, t_req - dp["birth_s"])
        mass = RHO_LIQ * dp["vol_m3"]
        x_ref, v_ref = integrate_particle_py(dp["x0"], dp["v0"], age, dp["radius_m"], mass, 0.0, scale=1.0)
        x_err = v_norm(v_sub(dp["x"], x_ref))
        v_err = v_norm(v_sub(dp["v"], v_ref))
        assert x_err < 1e-9, f"g=0 position mismatch {x_err} for id={dp['id']}"
        assert v_err < 1e-6, f"g=0 velocity mismatch {v_err} for id={dp['id']}"

    out_g, _ = run_ok(
        "drag_s1_g981", RUPTURE_MS=1.8, DROP_LOG=1, DROP_DRAG=1, DROP_DRAG_SCALE=1.0,
        GRAVITY=9.81, **common_uniform
    )
    dp_g = parse_tag(out_g, "[Drop]")
    for dp in dp_g:
        age = max(0.0, t_req - dp["birth_s"])
        mass = RHO_LIQ * dp["vol_m3"]
        x_ref, v_ref = integrate_particle_py(dp["x0"], dp["v0"], age, dp["radius_m"], mass, 9.81, scale=1.0)
        x_err = v_norm(v_sub(dp["x"], x_ref))
        v_err = v_norm(v_sub(dp["v"], v_ref))
        assert x_err < 1e-9, f"g=9.81 position mismatch {x_err} for id={dp['id']}"
        assert v_err < 1e-6, f"g=9.81 velocity mismatch {v_err} for id={dp['id']}"

    # 4. Zero-gravity physical monotonicity and scale 2 > scale 1 shortfall.
    for dp in dp_s1:
        age = t_req - dp["birth_s"]
        if age > 0.0:
            v0_n = v_norm(dp["v0"])
            v_n = v_norm(dp["v"])
            assert v_n < v0_n, f"Particle did not slow down: |v|={v_n} >= |v0|={v0_n}"
            sin_angle = v_norm(v_cross(dp["v0"], dp["v"])) / max(v0_n * v_n, 1e-30)
            # Without recoil, [Drop] prints 12 significant digits, so allow for rounding.
            assert sin_angle < 1e-11, f"Velocity not parallel to v0 without gravity: sin={sin_angle}"
            x_bal = v_add(dp["x0"], v_scale(dp["v0"], age))
            assert v_norm(v_sub(dp["x"], dp["x0"])) < v_norm(v_sub(x_bal, dp["x0"])), \
                "Drag travel must be shorter than ballistic travel"

    out_s2, _ = run_ok(
        "drag_s2_g0", RUPTURE_MS=1.8, DROP_LOG=1, DROP_DRAG=1, DROP_DRAG_SCALE=2.0,
        GRAVITY=0.0, **common_uniform
    )
    dd_s2 = parse_tag(out_s2, "[DropDrag]")[0]
    assert dd_s2["mean_shortfall_m"] > dd_s1["mean_shortfall_m"], \
        f"Expected scale 2 mean shortfall > scale 1: {dd_s2['mean_shortfall_m']} vs {dd_s1['mean_shortfall_m']}"

    # 5. Immutable birth and particle attributes match drag-off exactly.
    dp_off = parse_tag(out_unset, "[Drop]")
    assert len(dp_off) == len(dp_s1)
    for a, b in zip(dp_off, dp_s1):
        for key in ("id", "radius_m", "vol_m3", "soap", "x0", "v0"):
            assert a[key] == b[key], f"Immutable field {key} changed: {a[key]} vs {b[key]}"

    # 6. Recoil and Recoil+Air+Vent lines are identical with drag on and off;
    #    [Drop] positions differ. Also check 7 (impulse and shortfalls) at 17 digits.
    for label, extra in (
        ("recoil", dict(RECOIL=1)),
        ("recoil_air_vent", dict(RECOIL=1, AIR=1, VENT=1, AIR_STEP_US=10.0, VENT_STEP_US=10.0)),
    ):
        out_r_off, _ = run_ok(
            f"{label}_drag_off", RUPTURE_MS=1.8, DROP_LOG=1, DROP_DRAG=0, **extra, **common_uniform
        )
        out_r_on, _ = run_ok(
            f"{label}_drag_on", RUPTURE_MS=1.8, DROP_LOG=1, DROP_DRAG=1, DROP_DRAG_SCALE=1.0, **extra, **common_uniform
        )
        assert extract_lines(out_r_off, "[Recoil]") == extract_lines(out_r_on, "[Recoil]"), \
            f"{label}: [Recoil] lines changed with drag"
        assert extract_lines(out_r_off, "[RecoilEvent]") == extract_lines(out_r_on, "[RecoilEvent]"), \
            f"{label}: [RecoilEvent] lines changed with drag"
        dp_r_off = parse_tag(out_r_off, "[Drop]")
        dp_r_on = parse_tag(out_r_on, "[Drop]")
        assert any(a["x"] != b["x"] for a, b in zip(dp_r_off, dp_r_on)), \
            f"{label}: expected [Drop] positions to differ with drag"

        # 7. Recompute impulse and shortfalls from 17-digit [Drop] lines (recoil on).
        dd_r = parse_tag(out_r_on, "[DropDrag]")[0]
        imp = (0.0, 0.0, 0.0)
        shortfalls = []
        for dp in dp_r_on:
            age = max(0.0, t_req - dp["birth_s"])
            x_bal = v_add(dp["x0"], v_scale(dp["v0"], age))
            v_bal = dp["v0"]
            mass = RHO_LIQ * dp["vol_m3"]
            shortfalls.append(v_norm(v_sub(x_bal, dp["x"])))
            imp = v_add(imp, v_scale(v_sub(dp["v"], v_bal), mass))
        mean_sf = sum(shortfalls) / len(shortfalls)
        max_sf = max(shortfalls)
        assert abs(mean_sf - dd_r["mean_shortfall_m"]) / dd_r["mean_shortfall_m"] < 1e-9, \
            f"{label}: mean_shortfall_m mismatch"
        assert abs(max_sf - dd_r["max_shortfall_m"]) / dd_r["max_shortfall_m"] < 1e-9, \
            f"{label}: max_shortfall_m mismatch"
        imp_err = v_norm(v_sub(imp, dd_r["impulse"])) / max(v_norm(dd_r["impulse"]), 1e-30)
        assert imp_err < 1e-9, f"{label}: impulse mismatch rel={imp_err}"

        if label == "recoil_air_vent":
            radii_um = [dp["radius_m"] * 1e6 for dp in dp_r_on]
            print(
                f"anchor_check ({label}): particles={len(dp_r_on)} "
                f"r_um=[{min(radii_um):.2f}, {max(radii_um):.2f}] "
                f"mean_sf_mm={mean_sf * 1e3:.4f} max_sf_mm={max_sf * 1e3:.4f}",
                flush=True,
            )

    # Sanity anchor at 1.8 ms with recoil and air (no vent):
    # separate estimate ~883 drops of 19-37 um, mean shortfall ~1.3 mm, max ~4.5 mm.
    out_ra, _ = run_ok(
        "anchor_recoil_air", RUPTURE_MS=1.8, DROP_LOG=1, DROP_DRAG=1, DROP_DRAG_SCALE=1.0,
        RECOIL=1, AIR=1, **common_uniform
    )
    dd_ra = parse_tag(out_ra, "[DropDrag]")[0]
    dp_ra = parse_tag(out_ra, "[Drop]")
    radii_um = [dp["radius_m"] * 1e6 for dp in dp_ra]
    mean_sf_mm = dd_ra["mean_shortfall_m"] * 1e3
    max_sf_mm = dd_ra["max_shortfall_m"] * 1e3
    print(
        f"anchor_recoil_air: particles={len(dp_ra)} "
        f"r_um=[{min(radii_um):.2f}, {max(radii_um):.2f}] "
        f"mean_sf_mm={mean_sf_mm:.4f} max_sf_mm={max_sf_mm:.4f} "
        f"max_re={dd_ra['max_re']:.2f}",
        flush=True,
    )
    assert (1.3 / 1.5) <= mean_sf_mm <= (1.3 * 1.5), f"mean shortfall {mean_sf_mm} mm outside 1.5x of 1.3 mm"
    assert (4.5 / 1.5) <= max_sf_mm <= (4.5 * 1.5), f"max shortfall {max_sf_mm} mm outside 1.5x of 4.5 mm"

    # 8. Query exactly at the first birth time keeps x = x0 and v = v0.
    ev_recs = parse_tag(out_unset, "[DropEvent]")
    first_birth_ms = ev_recs[0]["time_ms"]
    out_at_birth, _ = run_ok(
        "at_first_birth", RUPTURE_MS=f"{first_birth_ms:.4f}", DROP_LOG=1, DROP_DRAG=1, **common_uniform
    )
    dp_birth = parse_tag(out_at_birth, "[Drop]")
    assert len(dp_birth) == int(ev_recs[0]["count"])
    for dp in dp_birth:
        assert dp["x"] == dp["x0"], f"At birth x != x0: {dp['x']} vs {dp['x0']}"
        assert dp["v"] == dp["v0"], f"At birth v != v0: {dp['v']} vs {dp['v0']}"

    # 9. Before any birth: no particles and documented empty values.
    out_pre, _ = run_ok(
        "before_birth", RUPTURE_MS=0.3, DROP_DRAG=1, DROP_DRAG_SCALE=1.0, **common_uniform
    )
    dd_pre = parse_tag(out_pre, "[DropDrag]")[0]
    assert int(dd_pre["active"]) == 0
    assert int(dd_pre["particles"]) == 0
    assert dd_pre["max_re"] == 0.0
    assert dd_pre["mean_shortfall_m"] == 0.0
    assert dd_pre["max_shortfall_m"] == 0.0
    assert dd_pre["mean_speed_ratio"] == 1.0
    assert dd_pre["impulse"] == (0.0, 0.0, 0.0)

    # 10. Multi-sphere scene prints one [DropDrag] line per sphere.
    out_multi, _ = run_ok(
        "multi_sphere",
        scene="dae/sky/CBbubbles.dae",
        cam="tests/comparison/original.cset",
        res=(64, 48),
        spp=40,
        SECONDS=0.0,
        DEFORM_AMP=0.0,
        DEFORM_SUBDIV=2,
        DEFORM_REMESH_ITERS=0,
        VARIATION=0.0,
        NM=800.0,
        TENSION=0.03,
        RADIUS_MM=15.0,
        RUPTURE_MS=0.9,
        DROP_FRACTION=0.2,
        DROP_SEED=1,
        DROP_DRAG=1,
    )
    dd_multi = parse_tag(out_multi, "[DropDrag]")
    assert len(dd_multi) == 4, f"Expected 4 [DropDrag] lines for CBbubbles.dae, got {len(dd_multi)}"
    assert [int(x["sphere"]) for x in dd_multi] == [0, 1, 2, 3]

    print("Passed all droplet air drag checks")
    if len(sys.argv) > 2:
        out_csv = Path(sys.argv[2])
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
