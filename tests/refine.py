"""Verify opt-in local seed-patch refinement around the rupture puncture.

Run from checkout root:
    python tests/refine.py EXE [output.csv]
"""
import csv
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

exe = Path(sys.argv[1]).resolve()
rows = []

RHO_LIQ = 1000.0
RHO_GAS = 1.2
P_ATM = 101325.0
GAMMA = 1.4


def circular_vent_ref(t_ms, vent_cd=0.65, vent_scale=1.0,
                      radius=0.015, thickness=550e-9, sigma=0.03):
    """Circular-cap part of spherical_ref from tests/vent.py (0.1 us midpoint)."""
    omega = math.sqrt((2.0 * sigma) / (RHO_LIQ * thickness)) / radius
    V = (4.0 / 3.0) * math.pi * radius**3
    q0 = vent_scale * (4.0 * sigma / radius)
    y = math.sqrt(q0)
    H = 0.0
    sqrt2rho = math.sqrt(2.0 * RHO_GAS)

    dt = 0.1e-6
    n_steps = round(t_ms * 1e-3 / dt)
    for i in range(n_steps):
        theta = omega * (i + 0.5) * dt
        s = math.sin(theta)
        S_z = -math.pi * radius**2 * s * s
        A = abs(S_z)
        if y > 0.0:
            k = (GAMMA * P_ATM * vent_cd * A) / (V * sqrt2rho)
            h = min(dt, y / k) if k > 0.0 else dt
            y_end = max(0.0, y - k * dt)
            I = S_z * (y * y * h - y * k * h * h + k * k * h * h * h / 3.0)
            H += I
            y = y_end
    return y * y, H


def h_total_closed(V, q0, cd):
    """Closed-form total vent impulse magnitude independent of aperture history."""
    return V * math.sqrt(2.0 * RHO_GAS) * (q0 ** 1.5) / (3.0 * GAMMA * P_ATM * cd)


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


def strip_ms_field(line):
    return re.sub(r"\s+ms=[^\s]+", "", line)


def base_env():
    return {k: v for k, v in os.environ.items() if not k.startswith("CS184_")}


def v_norm(a):
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def v_sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def run_raw(env_overrides, scene="tests/comparison/bubble.dae",
            cam="tests/comparison/bubble.cam", save_img=False, res=(64, 64), spp=40):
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
        "CS184_FILM_RECOIL": "1",
    }
    for k, v in params.items():
        key = k if k.startswith("CS184_") else "CS184_FILM_" + k
        env_overrides[key] = v
    p, img = run_raw(env_overrides, scene=scene, cam=cam, save_img=save_img, res=res, spp=spp)
    combined = p.stdout + "\n" + p.stderr
    assert p.returncode == 0 and "ms tracing" in combined, f"{name} failed:\n{combined}"
    return p.stdout, img


def expect_fail(name, expected_var, **env_overrides):
    p, _ = run_raw(env_overrides, save_img=False, res=(32, 32), spp=40)
    combined = p.stdout + "\n" + p.stderr
    assert p.returncode != 0, f"Expected failure for {name}, but command succeeded:\n{combined}"
    assert expected_var in combined, f"Expected {expected_var!r} in error for {name}, got:\n{combined}"
    print(f"rejected_ok {name}: exit={p.returncode}", flush=True)


def check_conservation(label, stdout, expect_vent=True, expect_air=False, expect_droplets=False):
    r_recs = parse_tag(stdout, "[Rupture]")
    rc_recs = parse_tag(stdout, "[Recoil]")
    assert len(r_recs) == len(rc_recs) and len(r_recs) >= 1, f"{label}: missing [Rupture]/[Recoil]"
    r = r_recs[0]
    rc = rc_recs[0]

    assert abs(r["liquid_err"]) < 1e-6, f"{label}: rupture liquid_err={r['liquid_err']}"
    assert abs(r["soap_err"]) < 1e-6, f"{label}: rupture soap_err={r['soap_err']}"
    if r["rupture_ms"] > 0.0:
        assert int(r["boundary_loops"]) == 1, f"{label}: boundary_loops={r['boundary_loops']}"
        assert abs(r["tube_vol_err"]) < 1e-6, f"{label}: tube_vol_err={r['tube_vol_err']}"

    assert rc["mom_err_norm"] < 1e-7, f"{label}: recoil mom_err_norm={rc['mom_err_norm']}"
    assert rc["F_err_norm"] < 1e-7, f"{label}: recoil F_err_norm={rc['F_err_norm']}"

    if expect_droplets:
        d_recs = parse_tag(stdout, "[Droplets]")
        assert len(d_recs) == len(r_recs), f"{label}: missing [Droplets]"
        assert abs(d_recs[0]["liquid_err"]) < 1e-6, f"{label}: droplets liquid_err={d_recs[0]['liquid_err']}"
        assert abs(d_recs[0]["soap_err"]) < 1e-6, f"{label}: droplets soap_err={d_recs[0]['soap_err']}"
    if expect_air:
        a_recs = parse_tag(stdout, "[Air]")
        assert len(a_recs) == len(r_recs), f"{label}: missing [Air]"
        assert a_recs[0]["mom_err_norm"] < 1e-7, f"{label}: air mom_err_norm={a_recs[0]['mom_err_norm']}"
    if expect_vent:
        v_recs = parse_tag(stdout, "[Vent]")
        assert len(v_recs) == len(r_recs), f"{label}: missing [Vent]"
        assert v_recs[0]["mass_err_norm"] < 1e-10, f"{label}: vent mass_err_norm={v_recs[0]['mass_err_norm']}"
        assert v_recs[0]["mom_err_norm"] < 1e-7, f"{label}: vent mom_err_norm={v_recs[0]['mom_err_norm']}"


def main():
    # 1. Rejected settings.
    base_valid = dict(CS184_FILM_DEFORM="1", CS184_FILM_RUPTURE="1")
    for bad in ("-1", "5", "1.5", "nan", "abc"):
        expect_fail(f"bad_{bad}", "CS184_FILM_RUPTURE_REFINE", CS184_FILM_RUPTURE_REFINE=bad, **base_valid)
    expect_fail("no_rupture", "CS184_FILM_RUPTURE_REFINE",
                CS184_FILM_DEFORM="1", CS184_FILM_RUPTURE="0", CS184_FILM_RUPTURE_REFINE="1")
    expect_fail("perlin_model", "CS184_FILM_RUPTURE_REFINE",
                CS184_FILM_MODEL="perlin", CS184_FILM_RUPTURE_REFINE="1")
    expect_fail("constant_model", "CS184_FILM_RUPTURE_REFINE",
                CS184_FILM_MODEL="constant", CS184_FILM_RUPTURE_REFINE="1")

    R = 0.015
    h = 550e-9
    sigma = 0.03
    cd = 0.65
    omega = math.sqrt((2.0 * sigma) / (RHO_LIQ * h)) / R
    common = dict(
        SECONDS=0.0,
        DEFORM_AMP=0.0,
        DEFORM_SUBDIV=3,
        DEFORM_REMESH_ITERS=0,
        VARIATION=0.0,
        NM=550.0,
        TENSION=0.03,
        RADIUS_MM=15.0,
        RUPTURE_X=0,
        RUPTURE_Y=0,
        RUPTURE_Z=1,
        VENT=1,
        VENT_CD=cd,
        VENT_SCALE=1.0,
        VENT_STEP_US=2.0,
    )

    # 2. Unset and 0 give identical pixels and identical [Rupture], [Recoil], [Vent] lines (ignoring ms).
    out_unset, img_unset = run_ok("unset_t01", save_img=True, RUPTURE_MS=0.1, **common)
    out_l0, img_l0 = run_ok("level0_t01", save_img=True, RUPTURE_MS=0.1, RUPTURE_REFINE=0, **common)
    assert float(np.max(np.abs(img_unset - img_l0))) == 0.0, "unset vs level 0 pixels differ"
    assert not parse_tag(out_unset, "[Refine]"), "unset should not emit [Refine]"
    assert not parse_tag(out_l0, "[Refine]"), "level 0 should not emit [Refine]"
    for tag in ("[Rupture]", "[Recoil]", "[Vent]"):
        l_unset = [strip_ms_field(s) for s in extract_lines(out_unset, tag)]
        l_zero = [strip_ms_field(s) for s in extract_lines(out_l0, tag)]
        assert l_unset and l_unset == l_zero, f"{tag} lines differ between unset and 0"
    print("identity_ok: unset == level 0", flush=True)

    r_l0 = parse_tag(out_l0, "[Rupture]")[0]
    v_l0 = parse_tag(out_l0, "[Vent]")[0]
    a_ref_01 = math.pi * R * R * (math.sin(omega * 0.1e-3) ** 2)
    q_ref_01, h_ref_01 = circular_vent_ref(0.1, vent_cd=cd)
    a_ratio_0 = v_l0["area_m2"] / a_ref_01
    h_err_0 = abs(v_l0["H"][2] - h_ref_01) / abs(h_ref_01)
    rows.append(dict(
        case="t01_level0", level=0, time_ms=0.1,
        a_ratio=a_ratio_0, q_pa=v_l0["q_pa"], H_z=v_l0["H"][2], h_rel_err=h_err_0,
        first_ring_m="", area_err=0.0, vol_err=0.0, liquid_err=0.0, soap_err=0.0,
    ))
    print(f"t=0.1ms L0: A/A_ref={a_ratio_0:.6f} q={v_l0['q_pa']:.6f} H_z={v_l0['H'][2]:.6e} h_err={h_err_0:.4f}", flush=True)

    # 3. Levels 1..4 at t = 0.1 ms: conservation, unchanged seed, first ring halving, loop & recoil checks.
    a_ratios = {0: a_ratio_0}
    h_errs = {0: h_err_0}
    prev_ring = None
    seed_idx_ref = int(r_l0["seed_idx"])
    seed_pos_ref = (r_l0["seed_x"], r_l0["seed_y"], r_l0["seed_z"])
    for lv in (1, 2, 3, 4):
        out_lv, _ = run_ok(f"level{lv}_t01", RUPTURE_MS=0.1, RUPTURE_REFINE=lv, **common)
        rf_list = parse_tag(out_lv, "[Refine]")
        assert len(rf_list) == 1, f"level {lv}: expected 1 [Refine] line, got {len(rf_list)}"
        rf = rf_list[0]
        r_lv = parse_tag(out_lv, "[Rupture]")[0]
        v_lv = parse_tag(out_lv, "[Vent]")[0]

        for k in ("area_err", "vol_err", "liquid_err", "soap_err"):
            assert abs(rf[k]) <= 1e-10, f"level {lv}: {k}={rf[k]} exceeds 1e-10"
        assert int(rf["seed_idx"]) == seed_idx_ref, f"level {lv}: seed_idx changed {rf['seed_idx']} != {seed_idx_ref}"
        assert int(r_lv["seed_idx"]) == seed_idx_ref, f"level {lv}: rupture seed_idx changed"
        seed_pos_lv = (r_lv["seed_x"], r_lv["seed_y"], r_lv["seed_z"])
        assert v_norm(v_sub(seed_pos_lv, seed_pos_ref)) <= 1e-6, f"level {lv}: seed pos moved {seed_pos_lv} vs {seed_pos_ref}"

        ring = rf["first_ring_m"]
        if prev_ring is not None:
            ratio = ring / prev_ring
            assert abs(ratio - 0.5) < 1e-6, f"level {lv}: first_ring did not halve (ratio={ratio})"
        prev_ring = ring

        check_conservation(f"level{lv}_t01", out_lv, expect_vent=True)

        a_ratio = v_lv["area_m2"] / a_ref_01
        h_err = abs(v_lv["H"][2] - h_ref_01) / abs(h_ref_01)
        a_ratios[lv] = a_ratio
        h_errs[lv] = h_err
        rows.append(dict(
            case=f"t01_level{lv}", level=lv, time_ms=0.1,
            a_ratio=a_ratio, q_pa=v_lv["q_pa"], H_z=v_lv["H"][2], h_rel_err=h_err,
            first_ring_m=ring, area_err=rf["area_err"], vol_err=rf["vol_err"],
            liquid_err=rf["liquid_err"], soap_err=rf["soap_err"],
        ))
        print(
            f"t=0.1ms L{lv}: A/A_ref={a_ratio:.6f} q={v_lv['q_pa']:.6f} "
            f"H_z={v_lv['H'][2]:.6e} h_err={h_err:.4f} first_ring_mm={ring*1e3:.5f}",
            flush=True,
        )

    # 4. Accuracy improvement at 0.1 ms.
    assert abs(a_ratios[2] - 1.0) < abs(a_ratios[0] - 1.0), (
        f"Expected L2 A/A_ref ({a_ratios[2]}) closer to 1 than L0 ({a_ratios[0]})"
    )
    assert abs(a_ratios[3] - 1.0) < 0.05, (
        f"Expected L3 A/A_ref ({a_ratios[3]}) within 0.05 of 1"
    )
    assert abs(a_ratios[4] - 1.0) < 0.02, (
        f"Expected L4 A/A_ref ({a_ratios[4]}) within 0.02 of 1"
    )
    assert h_errs[3] < 0.05, (
        f"Expected L3 impulse error ({h_errs[3]}) within 5% of continuous reference"
    )
    print(f"early_accuracy_ok: h_err L0={h_errs[0]:.4f} L3={h_errs[3]:.4f}", flush=True)

    # 5. Final impulse at 0.4 ms matches closed-form H_total within 1e-6 relative at every level.
    for lv in (0, 1, 2, 3, 4):
        out_04, _ = run_ok(f"level{lv}_t04", RUPTURE_MS=0.4, RUPTURE_REFINE=lv, **common)
        v_04 = parse_tag(out_04, "[Vent]")[0]
        assert int(v_04["depleted"]) == 1, f"level {lv}: expected depleted=1 at 0.4 ms"
        h_closed = h_total_closed(v_04["V_m3"], v_04["q0_pa"], v_04["cd"])
        rel = abs(abs(v_04["H"][2]) - h_closed) / h_closed
        assert rel < 1e-6, f"level {lv}: final impulse rel err={rel:.3e} >= 1e-6"
        rows.append(dict(
            case=f"t04_level{lv}", level=lv, time_ms=0.4,
            a_ratio="", q_pa=v_04["q_pa"], H_z=v_04["H"][2], h_rel_err=rel,
            first_ring_m="", area_err="", vol_err="", liquid_err="", soap_err="",
        ))
    print("final_impulse_identity_ok: levels 0..4 match closed form < 1e-6", flush=True)

    # 6. Off-axis seed on evolved lobe mesh with gravity, droplets, recoil, air and vent, level 2.
    out_lobe, _ = run_ok(
        "lobe_offaxis_l2",
        SECONDS=0.008,
        DEFORM_MODE="lobe",
        DEFORM_AMP=0.35,
        DEFORM_SUBDIV=3,
        DEFORM_REMESH_ITERS=3,
        VARIATION=0.35,
        NM=550.0,
        TENSION=0.03,
        RADIUS_MM=15.0,
        GRAVITY=9.81,
        RUPTURE_MS=0.8,
        RUPTURE_REFINE=2,
        RUPTURE_X=0.45,
        RUPTURE_Y=0.35,
        RUPTURE_Z=0.82,
        DROPLETS=1,
        DROP_FRACTION=0.12,
        DROP_SEED=1,
        AIR=1,
        AIR_DENSITY=1.2,
        AIR_CA=0.5,
        AIR_CD=1.0,
        AIR_STEP_US=10.0,
        VENT=1,
        VENT_CD=0.65,
        VENT_SCALE=1.0,
        VENT_STEP_US=10.0,
    )
    rf_lobe = parse_tag(out_lobe, "[Refine]")
    assert len(rf_lobe) == 1
    for k in ("area_err", "vol_err", "liquid_err", "soap_err"):
        assert abs(rf_lobe[0][k]) <= 1e-10, f"lobe_l2: {k}={rf_lobe[0][k]}"
    check_conservation("lobe_offaxis_l2", out_lobe, expect_vent=True, expect_air=True, expect_droplets=True)
    print("lobe_offaxis_ok", flush=True)

    # 7. CBbubbles.dae with level 1 prints one [Refine] line per sphere.
    out_multi, _ = run_ok(
        "multi_sphere_l1",
        scene="dae/sky/CBbubbles.dae",
        cam="tests/comparison/original.cset",
        res=(48, 36),
        spp=40,
        SECONDS=0.0,
        DEFORM_AMP=0.0,
        DEFORM_SUBDIV=2,
        DEFORM_REMESH_ITERS=0,
        VARIATION=0.0,
        NM=550.0,
        TENSION=0.03,
        RADIUS_MM=15.0,
        RUPTURE_MS=0.2,
        RUPTURE_REFINE=1,
        VENT=1,
        VENT_STEP_US=10.0,
    )
    rf_multi = parse_tag(out_multi, "[Refine]")
    r_multi = parse_tag(out_multi, "[Rupture]")
    assert len(rf_multi) == len(r_multi) and len(rf_multi) == 4, (
        f"Expected 4 [Refine] lines for CBbubbles.dae, got {len(rf_multi)}"
    )
    print(f"multi_sphere_ok: {len(rf_multi)} [Refine] lines", flush=True)

    # 8. At RUPTURE_MS=0, level 3 differs from level 0 by mean abs pixel diff < 1.0 (0..255).
    out_t0_l0, img_t0_l0 = run_ok("t0_l0", save_img=True, RUPTURE_MS=0.0, RUPTURE_REFINE=0, **common)
    out_t0_l3, img_t0_l3 = run_ok("t0_l3", save_img=True, RUPTURE_MS=0.0, RUPTURE_REFINE=3, **common)
    mad = float(np.mean(np.abs(img_t0_l3 - img_t0_l0)))
    print(f"t0_shading_mad: {mad:.6f} (0..255)", flush=True)
    assert mad < 1.0, f"At RUPTURE_MS=0, L3 vs L0 MAD={mad:.6f} >= 1.0"

    print("Passed all puncture refinement checks")
    if len(sys.argv) > 2:
        out_csv = Path(sys.argv[2])
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(dict.fromkeys(k for row in rows for k in row))
        with out_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
