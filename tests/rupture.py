"""Verify opt-in seeded rupture, Taylor-Culick front propagation, rim mass conservation, and CUDA rendering.

Run from checkout root:
    python tests/rupture.py EXE [output.csv]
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
RHO = 1000.0


def parse_tag(stdout, tag):
    out = []
    for line in stdout.splitlines():
        if tag in line:
            rec = {}
            for tok in line.split(tag, 1)[1].split():
                k, v = tok.split("=", 1)
                try:
                    rec[k] = float(v)
                except ValueError:
                    rec[k] = v
            out.append(rec)
    return out


def base_env():
    return {k: v for k, v in os.environ.items() if not k.startswith("CS184_")}


def run_raw(env_overrides, save_img=False, res=(64, 64), spp=40):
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
        p = subprocess.run(
            [
                str(exe),
                "-s", str(spp),
                "-a", str(spp), "0",
                "-r", str(res[0]), str(res[1]),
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
        img = None
        if save_img and p.returncode == 0 and out_png.exists():
            img = np.asarray(Image.open(out_png).convert("RGB"), dtype=np.float32)
    return p, img


def run_ok(name, save_img=False, expect_rupture=True, res=(64, 64), spp=40, **params):
    env_overrides = {"CS184_FILM_DEFORM": "1"}
    if expect_rupture:
        env_overrides["CS184_FILM_RUPTURE"] = "1"
    for k, v in params.items():
        key = k if k.startswith("CS184_") else "CS184_FILM_" + k
        env_overrides[key] = v
    p, img = run_raw(env_overrides, save_img=save_img, res=res, spp=spp)
    assert p.returncode == 0 and "ms tracing" in p.stdout, f"{name} failed:\n{p.stdout}"
    recs = parse_tag(p.stdout, "[Rupture]")
    if not expect_rupture:
        assert not recs, f"Expected no [Rupture] output for {name}, got {recs}"
        return None, None, img
    assert len(recs) == 1, f"{name} expected 1 [Rupture] record:\n{p.stdout}"
    rec = recs[0]
    deform_recs = parse_tag(p.stdout, "[Deform]")
    drec = deform_recs[0] if deform_recs else None
    rows.append(dict(case=name, **rec))
    print(name, rec, flush=True)
    return rec, drec, img


def expect_fail(name, **env_overrides):
    p, _ = run_raw(env_overrides, save_img=False, res=(32, 32), spp=40)
    assert p.returncode != 0, f"Expected failure for {name}, but command succeeded:\n{p.stdout}"
    print(f"rejected_ok {name}: exit={p.returncode}", flush=True)


def fit_slope_through_origin(ts, ds):
    ts = np.asarray(ts, dtype=np.float64)
    ds = np.asarray(ds, dtype=np.float64)
    return float(np.dot(ts, ds) / np.dot(ts, ts))


def check_inventory_independent(rec, label):
    init_v = rec["init_vol_m3"]
    ret_v = rec["retained_vol_m3"]
    rim_v = rec["rim_vol_m3"]
    assert init_v > 0.0 and ret_v > 0.0 and rim_v > 0.0, f"{label}: non-positive volume"
    liq_res = abs((ret_v + rim_v) - init_v) / init_v
    assert liq_res < 1e-8, f"{label}: liquid residual {liq_res}"
    assert abs(rec["liquid_err"]) < 1e-8, f"{label}: reported liquid_err {rec['liquid_err']}"

    init_s = rec["init_soap"]
    ret_s = rec["retained_soap"]
    rim_s = rec["rim_soap"]
    assert init_s > 0.0 and ret_s > 0.0 and rim_s > 0.0, f"{label}: non-positive soap"
    soap_res = abs((ret_s + rim_s) - init_s) / init_s
    assert soap_res < 1e-8, f"{label}: soap residual {soap_res}"
    assert abs(rec["soap_err"]) < 1e-8, f"{label}: reported soap_err {rec['soap_err']}"

    mass_res = abs(rec["rim_mass_kg"] - RHO * rim_v) / rec["rim_mass_kg"]
    assert mass_res < 1e-6, f"{label}: rim mass mismatch {mass_res}"

    perim = rec["perimeter_m"]
    r_rim = rec["rim_radius_m"]
    assert perim > 0.0 and r_rim > 0.0 and math.isfinite(r_rim), f"{label}: invalid rim geometry"
    tube_v_indep = math.pi * r_rim * r_rim * perim
    tube_res = abs(tube_v_indep - rim_v) / rim_v
    assert tube_res < 1e-6, f"{label}: tube volume mismatch {tube_res}"
    assert abs(rec["tube_vol_err"]) < 1e-8, f"{label}: reported tube_vol_err {rec['tube_vol_err']}"


def main():
    # 1. Invalid settings and conflicting mode rejections.
    expect_fail("perlin_model", CS184_FILM_MODEL="perlin", CS184_FILM_RUPTURE="1")
    expect_fail("constant_model", CS184_FILM_MODEL="constant", CS184_FILM_RUPTURE="1")
    expect_fail("no_deform", CS184_FILM_DEFORM="0", CS184_FILM_RUPTURE="1")
    expect_fail("with_shape", CS184_FILM_DEFORM="0", CS184_FILM_SHAPE="1", CS184_FILM_RUPTURE="1")
    expect_fail("bad_bool", CS184_FILM_DEFORM="1", CS184_FILM_RUPTURE="maybe")
    expect_fail("negative_ms", CS184_FILM_DEFORM="1", CS184_FILM_RUPTURE="1", CS184_FILM_RUPTURE_MS="-0.5")
    expect_fail("nan_ms", CS184_FILM_DEFORM="1", CS184_FILM_RUPTURE="1", CS184_FILM_RUPTURE_MS="nan")
    expect_fail(
        "zero_seed_dir",
        CS184_FILM_DEFORM="1",
        CS184_FILM_RUPTURE="1",
        CS184_FILM_RUPTURE_X="0",
        CS184_FILM_RUPTURE_Y="0",
        CS184_FILM_RUPTURE_Z="0",
    )
    expect_fail(
        "zero_tension",
        CS184_FILM_DEFORM="1",
        CS184_FILM_RUPTURE="1",
        CS184_FILM_TENSION="0",
        CS184_FILM_RUPTURE_MS="0.5",
    )
    expect_fail(
        "overrun_uniform",
        CS184_FILM_DEFORM="1",
        CS184_FILM_DEFORM_AMP="0.0",
        CS184_FILM_DEFORM_REMESH_ITERS="0",
        CS184_FILM_VARIATION="0.0",
        CS184_FILM_RUPTURE="1",
        CS184_FILM_RUPTURE_MS="20.0",
    )

    # 2. Default-off vs zero-time image equality, and positive-time visible opening.
    _, _, off_img = run_ok(
        "default_off",
        save_img=True,
        expect_rupture=False,
        SECONDS=0.0,
        DEFORM_AMP=0.0,
        DEFORM_SUBDIV=3,
        DEFORM_REMESH_ITERS=0,
        VARIATION=0.0,
    )
    zero_rec, _, zero_img = run_ok(
        "zero_time",
        save_img=True,
        SECONDS=0.0,
        DEFORM_AMP=0.0,
        DEFORM_SUBDIV=3,
        DEFORM_REMESH_ITERS=0,
        VARIATION=0.0,
        RUPTURE_MS=0.0,
    )
    assert zero_rec["boundary_loops"] == 0
    assert zero_rec["rim_faces"] == 0
    assert zero_rec["removed_area_m2"] == 0.0
    assert zero_rec["rim_radius_m"] == 0.0
    diff_zero = float(np.max(np.abs(zero_img - off_img)))
    assert diff_zero == 0.0, f"Expected exact zero-time image equality with default-off, max diff={diff_zero}"

    open_rec, _, open_img = run_ok(
        "visible_opening",
        save_img=True,
        SECONDS=0.0,
        DEFORM_AMP=0.0,
        DEFORM_SUBDIV=3,
        DEFORM_REMESH_ITERS=0,
        VARIATION=0.0,
        RUPTURE_MS=1.5,
    )
    assert open_rec["boundary_loops"] == 1
    assert open_rec["rim_faces"] > 0
    diff_open = float(np.mean(np.abs(open_img - zero_img)))
    assert diff_open > 0.5, f"Expected visible opening pixel difference > 0.5, got {diff_open}"
    print(f"image_checks: zero_max_diff={diff_zero} open_mean_diff={diff_open:.4f}", flush=True)

    # 3. Uniform sphere Taylor-Culick propagation test at coarse (subdiv 3) and fine (subdiv 4).
    radius_m = 0.015
    tension = 0.03
    times_ms = [0.5, 1.0, 1.5]
    times_s = [t * 1e-3 for t in times_ms]

    slopes = {}
    for subdiv in (3, 4):
        h_nm = 550.0
        u_pred = math.sqrt((2.0 * tension) / (RHO * h_nm * 1e-9))
        geodesics = []
        for t_ms in times_ms:
            rec, _, _ = run_ok(
                f"uniform_s{subdiv}_h550_t{t_ms}",
                SECONDS=0.0,
                DEFORM_AMP=0.0,
                DEFORM_SUBDIV=subdiv,
                DEFORM_REMESH_ITERS=0,
                VARIATION=0.0,
                NM=h_nm,
                TENSION=tension,
                RADIUS_MM=radius_m * 1000.0,
                RUPTURE_MS=t_ms,
                RUPTURE_X=0.0,
                RUPTURE_Y=0.0,
                RUPTURE_Z=1.0,
            )
            assert rec["boundary_loops"] == 1
            check_inventory_independent(rec, f"uniform_s{subdiv}_h550_t{t_ms}")
            a_rem = rec["removed_area_m2"]
            cos_arg = max(-1.0, min(1.0, 1.0 - a_rem / (2.0 * math.pi * radius_m * radius_m)))
            d_meas = radius_m * math.acos(cos_arg)
            assert abs(d_meas - rec["geodesic_m"]) / max(d_meas, 1e-12) < 1e-5
            geodesics.append(d_meas)
        slope = fit_slope_through_origin(times_s, geodesics)
        rel_err = abs(slope - u_pred) / u_pred
        slopes[subdiv] = (slope, u_pred, rel_err)
        print(
            f"taylor_culick subdiv={subdiv} h=550nm measured={slope:.4f} m/s pred={u_pred:.4f} m/s err={rel_err*100:.2f}%",
            flush=True,
        )
        if subdiv == 4:
            assert rel_err < 0.05, f"Subdiv 4 Taylor-Culick slope error {rel_err*100:.2f}% exceeds 5%"

    # 4. Inverse square-root thickness scaling check at subdiv 4 with h = 220 nm.
    h2_nm = 220.0
    u_pred_2 = math.sqrt((2.0 * tension) / (RHO * h2_nm * 1e-9))
    geodesics_2 = []
    times2_ms = [0.4, 0.7, 1.0]
    times2_s = [t * 1e-3 for t in times2_ms]
    for t_ms in times2_ms:
        rec, _, _ = run_ok(
            f"uniform_s4_h220_t{t_ms}",
            SECONDS=0.0,
            DEFORM_AMP=0.0,
            DEFORM_SUBDIV=4,
            DEFORM_REMESH_ITERS=0,
            VARIATION=0.0,
            NM=h2_nm,
            TENSION=tension,
            RADIUS_MM=radius_m * 1000.0,
            RUPTURE_MS=t_ms,
        )
        assert rec["boundary_loops"] == 1
        check_inventory_independent(rec, f"uniform_s4_h220_t{t_ms}")
        a_rem = rec["removed_area_m2"]
        d_meas = radius_m * math.acos(max(-1.0, min(1.0, 1.0 - a_rem / (2.0 * math.pi * radius_m * radius_m))))
        geodesics_2.append(d_meas)
    slope_2 = fit_slope_through_origin(times2_s, geodesics_2)
    err_2 = abs(slope_2 - u_pred_2) / u_pred_2
    ratio_meas = slope_2 / slopes[4][0]
    ratio_pred = math.sqrt(550.0 / h2_nm)
    ratio_err = abs(ratio_meas - ratio_pred) / ratio_pred
    print(
        f"thickness_scaling h=220nm measured={slope_2:.4f} m/s pred={u_pred_2:.4f} m/s err={err_2*100:.2f}% "
        f"ratio={ratio_meas:.4f} pred_ratio={ratio_pred:.4f} ratio_err={ratio_err*100:.2f}%",
        flush=True,
    )
    assert err_2 < 0.05, f"h=220nm slope error {err_2*100:.2f}% exceeds 5%"
    assert ratio_err < 0.05, f"Thickness scaling ratio error {ratio_err*100:.2f}% exceeds 5%"

    # 5. Nonuniform, remeshed, non-ellipsoidal bubble with off-axis seed.
    def_times = [0.6, 1.2, 1.8]
    prev_area = 0.0
    prev_mass = 0.0
    for t_ms in def_times:
        rec, drec, _ = run_ok(
            f"deformed_lobe_t{t_ms}",
            SECONDS=0.008,
            DEFORM_MODE="lobe",
            DEFORM_AMP=0.35,
            DEFORM_SUBDIV=3,
            DEFORM_REMESH_ITERS=3,
            VARIATION=0.35,
            RUPTURE_MS=t_ms,
            RUPTURE_X=0.45,
            RUPTURE_Y=0.35,
            RUPTURE_Z=0.82,
        )
        assert drec is not None and drec["splits"] + drec["collapses"] + drec["flips"] > 0
        assert drec["non_ellip"] > 0.02
        assert rec["boundary_loops"] == 1
        assert rec["rim_faces"] > 0 and rec["rim_radius_m"] > 0.0
        check_inventory_independent(rec, f"deformed_lobe_t{t_ms}")
        assert rec["removed_area_m2"] > prev_area, "Removed area must increase monotonically"
        assert rec["rim_mass_kg"] > prev_mass, "Rim mass must increase monotonically"
        prev_area = rec["removed_area_m2"]
        prev_mass = rec["rim_mass_kg"]

    # Overrun rejection on deformed bubble.
    expect_fail(
        "overrun_deformed",
        CS184_FILM_SECONDS="0.004",
        CS184_FILM_DEFORM="1",
        CS184_FILM_DEFORM_MODE="lobe",
        CS184_FILM_DEFORM_AMP="0.35",
        CS184_FILM_DEFORM_SUBDIV="3",
        CS184_FILM_DEFORM_REMESH_ITERS="3",
        CS184_FILM_RUPTURE="1",
        CS184_FILM_RUPTURE_MS="25.0",
        CS184_FILM_RUPTURE_X="0.45",
        CS184_FILM_RUPTURE_Y="0.35",
        CS184_FILM_RUPTURE_Z="0.82",
    )

    print("Passed all rupture validation checks")
    if len(sys.argv) > 2:
        out_csv = Path(sys.argv[2])
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
