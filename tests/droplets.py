"""Verify opt-in rim fragmentation, droplet conservation, ballistic transport, determinism, and rendering.

Run from checkout root:
    python tests/droplets.py EXE [output.csv]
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
RAYLEIGH_K = 0.697
GROWTH_THRESHOLD = 4.0


def parse_tag(stdout, tag):
    out = []
    for line in stdout.splitlines():
        if tag in line:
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
        # Avoid interleaving progress messages with buffered particle records.
        p.stdout += "\n" + p.stderr
        img = None
        if save_img and p.returncode == 0 and out_png.exists():
            img = np.asarray(Image.open(out_png).convert("RGB"), dtype=np.float32)
    return p, img


def run_ok(name, expect_droplets=True, expect_drops_log=False, save_img=False,
           scene="tests/comparison/bubble.dae", cam="tests/comparison/bubble.cam",
           res=(64, 64), spp=40, **params):
    env_overrides = {"CS184_FILM_DEFORM": "1", "CS184_FILM_RUPTURE": "1"}
    if expect_droplets:
        env_overrides["CS184_FILM_DROPLETS"] = "1"
    if expect_drops_log:
        env_overrides["CS184_FILM_DROP_LOG"] = "1"
    for k, v in params.items():
        key = k if k.startswith("CS184_") else "CS184_FILM_" + k
        env_overrides[key] = v
    p, img = run_raw(env_overrides, scene=scene, cam=cam, save_img=save_img, res=res, spp=spp)
    assert p.returncode == 0 and "ms tracing" in p.stdout, f"{name} failed:\n{p.stdout}"
    r_recs = parse_tag(p.stdout, "[Rupture]")
    d_recs = parse_tag(p.stdout, "[Droplets]")
    ev_recs = parse_tag(p.stdout, "[DropEvent]")
    drop_recs = parse_tag(p.stdout, "[Drop]")
    scene_recs = parse_tag(p.stdout, "[DropletsScene]")
    if not expect_droplets:
        assert not d_recs, f"Expected no [Droplets] for {name}, got {d_recs}"
        assert not ev_recs, f"Expected no [DropEvent] for {name}, got {ev_recs}"
        assert not drop_recs, f"Expected no [Drop] for {name}, got {drop_recs}"
        return r_recs, [], [], [], scene_recs, img
    assert len(d_recs) == len(r_recs) and len(r_recs) >= 1, f"{name} missing [Droplets]:\n{p.stdout}"
    for dr in d_recs:
        rows.append(dict(case=name, **dr))
    print(name, d_recs[0], flush=True)
    return r_recs, d_recs, ev_recs, drop_recs, scene_recs, img


def expect_fail(name, **env_overrides):
    p, _ = run_raw(env_overrides, save_img=False, res=(32, 32), spp=40)
    assert p.returncode != 0, f"Expected failure for {name}, but command succeeded:\n{p.stdout}"
    print(f"rejected_ok {name}: exit={p.returncode}", flush=True)


def check_events_and_conservation(label, base_r, r_rec, d_rec, ev_recs, drop_recs, fraction):
    # Film area and faces unchanged relative to disabled run at identical time.
    assert r_rec["film_faces"] == base_r["film_faces"], f"{label}: film_faces changed"
    assert abs(r_rec["removed_area_m2"] - base_r["removed_area_m2"]) == 0.0, f"{label}: removed area changed"
    assert abs(r_rec["init_vol_m3"] - base_r["init_vol_m3"]) / base_r["init_vol_m3"] < 1e-12
    assert abs(r_rec["init_soap"] - base_r["init_soap"]) / base_r["init_soap"] < 1e-12

    # Check event schedule, site count N, and emitted volume fraction.
    assert len(ev_recs) == int(d_rec["events"])
    assert len(drop_recs) == int(d_rec["particles"])
    for ev in ev_recs:
        assert ev["growth"] >= GROWTH_THRESHOLD, f"{label}: event below growth threshold"
        a = ev["rim_radius_m"]
        lam = (2.0 * math.pi * a) / RAYLEIGH_K
        expected_n = max(3, int(round(ev["perimeter_m"] / lam)))
        assert int(ev["count"]) == expected_n, f"{label}: count {ev['count']} != expected {expected_n}"
        expected_shed = fraction * ev["pre_vol_m3"]
        rel_shed = abs(ev["shed_vol_m3"] - expected_shed) / max(expected_shed, 1e-30)
        assert rel_shed < 1e-10, f"{label}: shed_vol mismatch {rel_shed}"

    # Independently sum 4/3 pi d^3 and soap from individual [Drop] records.
    sum_vol_radii = 0.0
    sum_soap = 0.0
    for dp in drop_recs:
        d = dp["radius_m"]
        assert d > 0.0 and math.isfinite(d), f"{label}: non-positive drop radius"
        sum_vol_radii += (4.0 / 3.0) * math.pi * d * d * d
        sum_soap += dp["soap"]

    init_v = r_rec["init_vol_m3"]
    ret_v = r_rec["retained_vol_m3"]
    rem_v = r_rec["rim_vol_m3"]
    assert rem_v > 0.0 and sum_vol_radii > 0.0
    liq_err = abs((ret_v + rem_v + sum_vol_radii) - init_v) / init_v
    assert liq_err < 1e-8, f"{label}: liquid residual {liq_err}"
    assert abs(d_rec["liquid_err"]) < 1e-8, f"{label}: reported liquid_err {d_rec['liquid_err']}"
    assert abs(r_rec["liquid_err"]) < 1e-8, f"{label}: reported rupture liquid_err {r_rec['liquid_err']}"

    # Compare total rim+drops against disabled run's rim volume at identical time.
    vs_base_v = abs((rem_v + sum_vol_radii) - base_r["rim_vol_m3"]) / base_r["rim_vol_m3"]
    assert vs_base_v < 1e-8, f"{label}: rim+drops vs disabled mismatch {vs_base_v}"

    init_s = r_rec["init_soap"]
    ret_s = r_rec["retained_soap"]
    rem_s = r_rec["rim_soap"]
    soap_err = abs((ret_s + rem_s + sum_soap) - init_s) / init_s
    assert soap_err < 1e-8, f"{label}: soap residual {soap_err}"
    assert abs(d_rec["soap_err"]) < 1e-8, f"{label}: reported soap_err {d_rec['soap_err']}"
    vs_base_s = abs((rem_s + sum_soap) - base_r["rim_soap"]) / base_r["rim_soap"]
    assert vs_base_s < 1e-8, f"{label}: soap rim+drops vs disabled mismatch {vs_base_s}"

    # Remaining tube pi * a^2 * L matches remaining rim volume.
    perim = r_rec["perimeter_m"]
    r_rim = r_rec["rim_radius_m"]
    tube_v = math.pi * r_rim * r_rim * perim
    tube_err = abs(tube_v - rem_v) / rem_v
    assert tube_err < 1e-8, f"{label}: remaining tube volume mismatch {tube_err}"
    assert r_rim < base_r["rim_radius_m"], f"{label}: rim must get thinner after shedding"


def check_ballistic(label, drop_recs, t_s, gravity):
    g_vec = (0.0, -gravity, 0.0)
    dp = drop_recs[0]
    u = t_s - dp["birth_s"]
    assert u >= -1e-12
    u = max(0.0, u)
    x0, v0 = dp["x0"], dp["v0"]
    x_pred = tuple(x0[i] + v0[i] * u + 0.5 * g_vec[i] * u * u for i in range(3))
    v_pred = tuple(v0[i] + g_vec[i] * u for i in range(3))
    x_err = math.sqrt(sum((dp["x"][i] - x_pred[i]) ** 2 for i in range(3)))
    v_err = math.sqrt(sum((dp["v"][i] - v_pred[i]) ** 2 for i in range(3)))
    assert x_err < 1e-10, f"{label}: ballistic position error {x_err}"
    assert v_err < 1e-9, f"{label}: ballistic velocity error {v_err}"


def main():
    # 1. Invalid flags, incompatible modes, overrun, NaN, out-of-range controls.
    expect_fail("perlin_model", CS184_FILM_MODEL="perlin", CS184_FILM_DROPLETS="1")
    expect_fail("constant_model", CS184_FILM_MODEL="constant", CS184_FILM_DROPLETS="1")
    expect_fail("no_deform", CS184_FILM_DEFORM="0", CS184_FILM_RUPTURE="1", CS184_FILM_DROPLETS="1")
    expect_fail("no_rupture", CS184_FILM_DEFORM="1", CS184_FILM_RUPTURE="0", CS184_FILM_DROPLETS="1")
    expect_fail("with_shape", CS184_FILM_DEFORM="0", CS184_FILM_SHAPE="1", CS184_FILM_RUPTURE="1", CS184_FILM_DROPLETS="1")
    expect_fail("bad_flag", CS184_FILM_DEFORM="1", CS184_FILM_RUPTURE="1", CS184_FILM_DROPLETS="maybe")
    expect_fail("bad_log_flag", CS184_FILM_DEFORM="1", CS184_FILM_RUPTURE="1", CS184_FILM_DROPLETS="1", CS184_FILM_DROP_LOG="yes?")
    expect_fail("frac_neg", CS184_FILM_DEFORM="1", CS184_FILM_RUPTURE="1", CS184_FILM_DROPLETS="1", CS184_FILM_DROP_FRACTION="-0.05")
    expect_fail("frac_high", CS184_FILM_DEFORM="1", CS184_FILM_RUPTURE="1", CS184_FILM_DROPLETS="1", CS184_FILM_DROP_FRACTION="0.51")
    expect_fail("frac_nan", CS184_FILM_DEFORM="1", CS184_FILM_RUPTURE="1", CS184_FILM_DROPLETS="1", CS184_FILM_DROP_FRACTION="nan")
    expect_fail("seed_neg", CS184_FILM_DEFORM="1", CS184_FILM_RUPTURE="1", CS184_FILM_DROPLETS="1", CS184_FILM_DROP_SEED="-1")
    expect_fail("seed_float", CS184_FILM_DEFORM="1", CS184_FILM_RUPTURE="1", CS184_FILM_DROPLETS="1", CS184_FILM_DROP_SEED="1.5")
    expect_fail("seed_alpha", CS184_FILM_DEFORM="1", CS184_FILM_RUPTURE="1", CS184_FILM_DROPLETS="1", CS184_FILM_DROP_SEED="abc")
    expect_fail("overrun_ticks", CS184_FILM_DEFORM="1", CS184_FILM_RUPTURE="1", CS184_FILM_DROPLETS="1", CS184_FILM_RUPTURE_MS="60.0")

    common_uniform = dict(
        SECONDS=0.0,
        DEFORM_AMP=0.0,
        DEFORM_SUBDIV=3,
        DEFORM_REMESH_ITERS=0,
        VARIATION=0.0,
        NM=550.0,
        TENSION=0.03,
        RADIUS_MM=15.0,
    )

    # 2. Image identity checks: off, zero time, pre-event (0.3 ms warm-up), zero fraction.
    _, _, _, _, _, off_0 = run_ok("off_t0", expect_droplets=False, save_img=True, RUPTURE_MS=0.0, **common_uniform)
    _, d0, _, _, _, on_0 = run_ok("on_t0", save_img=True, RUPTURE_MS=0.0, **common_uniform)
    assert int(d0[0]["particles"]) == 0
    assert float(np.max(np.abs(on_0 - off_0))) == 0.0, "Zero-time image must match disabled"

    _, _, _, _, _, off_03 = run_ok("off_t03", expect_droplets=False, save_img=True, RUPTURE_MS=0.3, **common_uniform)
    _, d03, _, _, _, on_03 = run_ok("on_t03", save_img=True, RUPTURE_MS=0.3, **common_uniform)
    assert int(d03[0]["particles"]) == 0
    assert float(np.max(np.abs(on_03 - off_03))) == 0.0, "Pre-event warm-up image must match disabled"

    _, _, _, _, _, off_10 = run_ok("off_t10", expect_droplets=False, save_img=True, RUPTURE_MS=1.0, **common_uniform)
    _, dz, _, _, _, on_z = run_ok("zero_frac_t10", save_img=True, RUPTURE_MS=1.0, DROP_FRACTION=0.0, **common_uniform)
    assert int(dz[0]["particles"]) == 0
    assert float(np.max(np.abs(on_z - off_10))) == 0.0, "Zero-fraction image must match disabled"
    print("image_identity_ok: off == zero == pre-event == zero-fraction", flush=True)

    # 3. Uniform film across multiple events, exact conservation, birth schedule, ID persistence.
    frac = 0.12
    base_u10, _, _, _, _, _ = run_ok("base_uniform_t10", expect_droplets=False, RUPTURE_MS=1.0, **common_uniform)
    r_u10, d_u10, ev_u10, dp_u10, sc_u10, img_u10 = run_ok(
        "uniform_t10", expect_drops_log=True, save_img=True,
        RUPTURE_MS=1.0, DROP_FRACTION=frac, DROP_SEED=1, **common_uniform
    )
    assert int(d_u10[0]["events"]) >= 2, f"Expected >=2 events by 1.0 ms, got {d_u10[0]['events']}"
    check_events_and_conservation("uniform_t10", base_u10[0], r_u10[0], d_u10[0], ev_u10, dp_u10, frac)

    # Check velocity points away from the bubble surface on the uniform sphere.
    for dp in dp_u10:
        assert dp["x0"][0] * dp["v0"][0] + dp["x0"][1] * dp["v0"][1] + dp["x0"][2] * dp["v0"][2] > 0.0

    # Check immediately before first birth (incomplete tick must not fire).
    first_birth_ms = ev_u10[0]["time_ms"]
    _, d_pre, ev_pre, _, _, _ = run_ok(
        "uniform_pre_birth", RUPTURE_MS=f"{first_birth_ms - 0.01:.4f}",
        DROP_FRACTION=frac, DROP_SEED=1, **common_uniform
    )
    assert int(d_pre[0]["events"]) == 0 and int(d_pre[0]["particles"]) == 0

    _, d_at, ev_at, dp_at, _, _ = run_ok(
        "uniform_at_birth", expect_drops_log=True, RUPTURE_MS=f"{first_birth_ms:.4f}",
        DROP_FRACTION=frac, DROP_SEED=1, **common_uniform
    )
    assert int(d_at[0]["events"]) == 1 and int(d_at[0]["particles"]) == int(ev_u10[0]["count"])

    # Earlier IDs must persist at later time.
    ids_at = {int(dp["id"]) for dp in dp_at}
    ids_10 = {int(dp["id"]) for dp in dp_u10}
    assert ids_at.issubset(ids_10), "Earlier droplet IDs must persist at later times"

    # Ballistic arithmetic check without and with gravity.
    check_ballistic("uniform_g0", dp_u10, 1.0e-3, 0.0)
    _, _, _, dp_g, _, _ = run_ok(
        "uniform_t10_g981", expect_drops_log=True, RUPTURE_MS=1.0,
        DROP_FRACTION=frac, DROP_SEED=1, GRAVITY=9.81, **common_uniform
    )
    check_ballistic("uniform_g981", dp_g, 1.0e-3, 9.81)

    # 4. Out-of-order determinism and seed variation without changing total mass.
    _, d_ooo, _, dp_ooo, _, img_ooo = run_ok(
        "uniform_t10_ooo", expect_drops_log=True, save_img=True,
        RUPTURE_MS=1.0, DROP_FRACTION=frac, DROP_SEED=1, **common_uniform
    )
    assert [int(x["id"]) for x in dp_ooo] == [int(x["id"]) for x in dp_u10]
    assert float(np.max(np.abs(img_ooo - img_u10))) == 0.0, "Out-of-order render must be pixel-identical"

    _, d_s2, _, dp_s2, _, _ = run_ok(
        "uniform_t10_seed2", expect_drops_log=True,
        RUPTURE_MS=1.0, DROP_FRACTION=frac, DROP_SEED=2, **common_uniform
    )
    assert int(d_s2[0]["particles"]) == int(d_u10[0]["particles"])
    assert abs(d_s2[0]["shed_mass_kg"] - d_u10[0]["shed_mass_kg"]) / d_u10[0]["shed_mass_kg"] < 1e-12
    assert dp_s2[0]["x0"] != dp_u10[0]["x0"], "Different seed should shift angular phase"

    # 5. Remeshed off-axis nonuniform bubble across >=2 events.
    nonuni_params = dict(
        SECONDS=0.008,
        DEFORM_MODE="lobe",
        DEFORM_AMP=0.35,
        DEFORM_SUBDIV=3,
        DEFORM_REMESH_ITERS=3,
        VARIATION=0.35,
        RUPTURE_X=0.45,
        RUPTURE_Y=0.35,
        RUPTURE_Z=0.82,
        RUPTURE_MS=1.1,
    )
    base_nu, _, _, _, _, _ = run_ok("base_nonuni", expect_droplets=False, **nonuni_params)
    r_nu, d_nu, ev_nu, dp_nu, _, _ = run_ok(
        "nonuni_t11", expect_drops_log=True, DROP_FRACTION=frac, DROP_SEED=3, **nonuni_params
    )
    assert int(d_nu[0]["events"]) >= 2, f"Expected >=2 events on nonuniform bubble, got {d_nu[0]['events']}"
    check_events_and_conservation("nonuni_t11", base_nu[0], r_nu[0], d_nu[0], ev_nu, dp_nu, frac)

    # 6. Prove droplets reach renderer (primitive count delta and visible image change).
    assert len(sc_u10) == 1
    vis_params = dict(
        SECONDS=0.0,
        DEFORM_AMP=0.0,
        DEFORM_SUBDIV=3,
        DEFORM_REMESH_ITERS=0,
        VARIATION=0.0,
        NM=950.0,
        TENSION=0.03,
        RADIUS_MM=15.0,
        RUPTURE_MS=1.2,
    )
    _, _, _, _, _, img_vis_off = run_ok(
        "vis_off", expect_droplets=False, save_img=True,
        cam="tests/comparison/deform.cam", res=(128, 128), spp=40, **vis_params
    )
    _, d_vis, _, _, sc_vis, img_vis_on = run_ok(
        "vis_on", save_img=True,
        cam="tests/comparison/deform.cam", res=(128, 128), spp=40,
        DROP_FRACTION=0.4, DROP_SEED=1, **vis_params
    )
    assert int(d_vis[0]["particles"]) > 0
    assert int(sc_vis[0]["primitives"]) > int(d_vis[0]["particles"])
    vis_diff = float(np.mean(np.abs(img_vis_on - img_vis_off)))
    assert vis_diff > 0.01, f"Expected visible image difference from droplets/thinner rim, got {vis_diff}"
    print(f"render_check: prims={int(sc_vis[0]['primitives'])} particles={int(d_vis[0]['particles'])} mean_diff={vis_diff:.4f}", flush=True)

    # 7. Multi-sphere scene check (dae/sky/CBbubbles.dae has 4 bubbles).
    multi_params = dict(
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
    )
    r_multi, d_multi, _, _, sc_multi, _ = run_ok(
        "multi_sphere",
        scene="dae/sky/CBbubbles.dae",
        cam="tests/comparison/original.cset",
        res=(64, 48),
        spp=40,
        **multi_params,
    )
    assert len(d_multi) == 4, f"Expected 4 spheres in CBbubbles.dae, got {len(d_multi)}"
    total_particles = sum(int(x["particles"]) for x in d_multi)
    assert total_particles > 0 and len(sc_multi) == 1
    for i, dr in enumerate(d_multi):
        assert abs(dr["liquid_err"]) < 1e-8 and abs(dr["soap_err"]) < 1e-8, f"sphere {i} residual too large"
    print(f"multi_sphere_ok: spheres={len(d_multi)} total_particles={total_particles} prims={int(sc_multi[0]['primitives'])}", flush=True)

    print("Passed all droplet validation checks")
    if len(sys.argv) > 2:
        out_csv = Path(sys.argv[2])
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
