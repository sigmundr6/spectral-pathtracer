"""Verify per-bubble rupture schedules (CS184_FILM_RUPTURE_LIST) and pop closing.

Run from checkout root:
    python tests/schedule.py EXE
"""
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
SCENE = "dae/sky/CBbubbles.dae"
CAM = "tests/comparison/original.cset"
RES = (64, 48)
SPP = 40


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


def strip_timing(line):
    # Remove wall-clock timing fields (ms=... and replay_ms=...) for exact log comparison.
    return re.sub(r"\s+(?:replay_)?ms=[0-9eE.+\-]+", "", line).strip()


def base_env():
    return {k: v for k, v in os.environ.items() if not k.startswith("CS184_")}


def run_raw(env_overrides, save_img=False, res=RES, spp=SPP):
    env = base_env()
    env.update(
        CS184_RENDERER="spectral",
        CS184_FILM_MODEL="inertial",
        CS184_FILM_SPIN="0",
        CS184_FILM_GRID="16",
        CS184_FILM_SECONDS="0.0",
        CS184_FILM_DEFORM="1",
        CS184_FILM_DEFORM_AMP="0.0",
        CS184_FILM_DEFORM_SUBDIV="2",
        CS184_FILM_DEFORM_REMESH_ITERS="0",
        CS184_FILM_VARIATION="0.0",
        CS184_FILM_NM="550",
        CS184_FILM_TENSION="0.03",
        CS184_FILM_RADIUS_MM="15",
        CS184_FILM_GRAVITY="9.81",
        CS184_SEED="1",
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
            "-o", "1",
            "-c", CAM,
            "-f", out_png.as_posix(),
            SCENE,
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


def run_ok(name, env_overrides, save_img=False, res=RES, spp=SPP):
    p, img = run_raw(env_overrides, save_img=save_img, res=res, spp=spp)
    combined = p.stdout + "\n" + p.stderr
    assert p.returncode == 0 and "ms tracing" in combined, f"{name} failed:\n{combined}"
    print(f"ok {name}", flush=True)
    return p.stdout, img


def expect_fail(name, env_overrides):
    p, _ = run_raw(env_overrides, save_img=False, res=(32, 24), spp=40)
    combined = p.stdout + "\n" + p.stderr
    assert p.returncode != 0, f"Expected failure for {name}, but command succeeded:\n{combined}"
    assert "CS184_FILM_RUPTURE_LIST" in combined, (
        f"Expected CS184_FILM_RUPTURE_LIST in error for {name}, got:\n{combined}"
    )
    print(f"rejected_ok {name}: exit={p.returncode}", flush=True)


def v_norm(a):
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def v_unit(a):
    n = v_norm(a)
    return (a[0] / n, a[1] / n, a[2] / n)


def v_sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def by_sphere(recs):
    return {int(r["sphere"]): r for r in recs}


def main():
    # 1. Unset list: rupture render works as before and prints no [Schedule].
    legacy_dir = (0.3, 0.2, 0.9)
    out_legacy, img_legacy = run_ok(
        "unset_legacy",
        dict(
            CS184_FILM_RUPTURE="1",
            CS184_FILM_RUPTURE_MS="1.0",
            CS184_FILM_RUPTURE_X=str(legacy_dir[0]),
            CS184_FILM_RUPTURE_Y=str(legacy_dir[1]),
            CS184_FILM_RUPTURE_Z=str(legacy_dir[2]),
            CS184_FILM_DROPLETS="1",
            CS184_FILM_RECOIL="1",
        ),
        save_img=True,
    )
    assert not parse_tag(out_legacy, "[Schedule]"), "Unset list must not print [Schedule]"
    assert not parse_tag(out_legacy, "[LastDrop]"), "Unset list must not print [LastDrop]"

    # 2. All four bubbles with same direction and start 0 match legacy X/Y/Z at 1 ms.
    same_list = ";".join(
        f"{i}:{legacy_dir[0]},{legacy_dir[1]},{legacy_dir[2]}:0" for i in range(4)
    )
    out_same, img_same = run_ok(
        "same_as_legacy",
        dict(
            CS184_FILM_RUPTURE="1",
            CS184_FILM_RUPTURE_MS="1.0",
            CS184_FILM_RUPTURE_LIST=same_list,
            CS184_FILM_DROPLETS="1",
            CS184_FILM_RECOIL="1",
        ),
        save_img=True,
    )
    assert float(np.max(np.abs(img_legacy - img_same))) == 0.0, (
        "Same-direction start=0 list PNG differs from legacy X/Y/Z render"
    )
    for tag in ("[Rupture]", "[Droplets]", "[Recoil]"):
        l_lines = [strip_timing(x) for x in extract_lines(out_legacy, tag)]
        s_lines = [strip_timing(x) for x in extract_lines(out_same, tag)]
        assert l_lines and l_lines == s_lines, (
            f"{tag} lines differ between legacy and same-list:\nlegacy={l_lines}\nlist={s_lines}"
        )

    # 3. Different starts: states match clock, elapsed_ms is right, whole bubbles print
    #    no [Rupture], and each seed direction is within mesh spacing of its request.
    dirs = {
        0: (1.0, 0.0, 0.0),
        1: (0.0, 1.0, 0.3),
        2: (-0.5, 0.2, 0.8),
    }
    starts = {0: 0.0, 1: 1.5, 2: 5.0}
    clock_ms = 2.0
    mixed_list = ";".join(
        f"{i}:{dirs[i][0]},{dirs[i][1]},{dirs[i][2]}:{starts[i]}" for i in (0, 1, 2)
    )
    out_mixed, _ = run_ok(
        "different_starts",
        dict(
            CS184_FILM_RUPTURE="1",
            CS184_FILM_RUPTURE_MS=str(clock_ms),
            CS184_FILM_RUPTURE_LIST=mixed_list,
            CS184_FILM_DROPLETS="1",
            CS184_FILM_RECOIL="1",
        ),
    )
    sched_m = by_sphere(parse_tag(out_mixed, "[Schedule]"))
    assert len(sched_m) == 4, f"Expected 4 [Schedule] lines, got {sched_m}"
    assert sched_m[3]["start_ms"] == -1.0 and sched_m[3]["state"] == "whole"
    assert sched_m[3]["close_ms"] == 0.0
    assert sched_m[2]["state"] == "whole" and sched_m[2]["close_ms"] == 0.0
    assert abs(sched_m[2]["elapsed_ms"] - (clock_ms - starts[2])) < 1e-5
    assert sched_m[1]["state"] == "opening"
    assert abs(sched_m[1]["elapsed_ms"] - (clock_ms - starts[1])) < 1e-5
    assert abs(sched_m[0]["elapsed_ms"] - (clock_ms - starts[0])) < 1e-5

    rup_m = by_sphere(parse_tag(out_mixed, "[Rupture]"))
    assert 2 not in rup_m and 3 not in rup_m, f"Whole bubbles printed [Rupture]: {rup_m.keys()}"
    for sid in (0, 1):
        assert sid in rup_m, f"Missing [Rupture] for sphere {sid}"
        r = rup_m[sid]
        seed_dir = v_unit((r["seed_x"], r["seed_y"], r["seed_z"]))
        req_dir = v_unit(dirs[sid])
        radius_m = r["radius_mm"] * 1e-3
        chord_m = v_norm(v_sub(seed_dir, req_dir)) * radius_m
        assert chord_m <= r["spatial_res_m"] * 1.05, (
            f"Sphere {sid} seed mismatch {chord_m:.6g} m > spatial_res {r['spatial_res_m']:.6g} m"
        )

    # 4. close_ms is identical at three clocks after closing and lies in [0.50, 0.98] * T.
    #    Find a small bubble radius from [Schedule] / [Rupture] to estimate T = pi*R/U.
    small_sid = min(sched_m.keys(), key=lambda k: sched_m[k]["radius"])
    small_list = f"{small_sid}:1,0,0:0"
    close_values = []
    for t_clk in (6.0, 10.0, 15.0):
        out_c, _ = run_ok(
            f"close_clock_{t_clk}",
            dict(
                CS184_FILM_RUPTURE="1",
                CS184_FILM_RUPTURE_MS=str(t_clk),
                CS184_FILM_RUPTURE_LIST=small_list,
                CS184_FILM_DROPLETS="1",
                CS184_FILM_RECOIL="1",
            ),
        )
        sc = by_sphere(parse_tag(out_c, "[Schedule]"))[small_sid]
        rc = by_sphere(parse_tag(out_c, "[Rupture]"))[small_sid]
        assert sc["state"] == "gone", f"Expected gone at {t_clk} ms, got {sc}"
        close_values.append(sc["close_ms"])
        # Estimate uniform-sphere retraction time T = pi * R / speed_mean_ms.
        r_m = rc["radius_mm"] * 1e-3
        t_est_ms = (math.pi * r_m / rc["speed_mean_ms"]) * 1e3
        assert 0.50 * t_est_ms * 0.95 <= sc["close_ms"] <= 0.98 * t_est_ms * 1.05, (
            f"close_ms={sc['close_ms']} outside [0.50, 0.98] of estimated T={t_est_ms:.4f} ms"
        )
    assert close_values[0] == close_values[1] == close_values[2], (
        f"close_ms varied with clock: {close_values}"
    )
    close_ms = close_values[0]

    # 5. Just before and just after closing both render; after closing there is no film
    #    or rim, [LastDrop] conserves liquid within 1e-6, and position moves continuously.
    t_before = max(0.05, close_ms - 0.05)
    t_after1 = close_ms + 0.05
    t_after2 = close_ms + 0.25
    out_bef, _ = run_ok(
        "just_before_close",
        dict(
            CS184_FILM_RUPTURE="1",
            CS184_FILM_RUPTURE_MS=f"{t_before:.6f}",
            CS184_FILM_RUPTURE_LIST=small_list,
            CS184_FILM_DROPLETS="1",
            CS184_FILM_RECOIL="1",
        ),
    )
    out_af1, _ = run_ok(
        "just_after_close_1",
        dict(
            CS184_FILM_RUPTURE="1",
            CS184_FILM_RUPTURE_MS=f"{t_after1:.6f}",
            CS184_FILM_RUPTURE_LIST=small_list,
            CS184_FILM_DROPLETS="1",
            CS184_FILM_RECOIL="1",
        ),
    )
    out_af2, _ = run_ok(
        "just_after_close_2",
        dict(
            CS184_FILM_RUPTURE="1",
            CS184_FILM_RUPTURE_MS=f"{t_after2:.6f}",
            CS184_FILM_RUPTURE_LIST=small_list,
            CS184_FILM_DROPLETS="1",
            CS184_FILM_RECOIL="1",
        ),
    )
    out_at_close, _ = run_ok(
        "at_close",
        dict(
            CS184_FILM_RUPTURE="1",
            CS184_FILM_RUPTURE_MS=f"{close_ms:.6f}",
            CS184_FILM_RUPTURE_LIST=small_list,
            CS184_FILM_DROPLETS="1",
            CS184_FILM_RECOIL="1",
        ),
    )
    assert by_sphere(parse_tag(out_bef, "[Schedule]"))[small_sid]["state"] == "opening"
    assert not parse_tag(out_bef, "[LastDrop]")
    for tag_out in (out_at_close, out_af1, out_af2):
        assert by_sphere(parse_tag(tag_out, "[Schedule]"))[small_sid]["state"] == "gone"
        ld = by_sphere(parse_tag(tag_out, "[LastDrop]"))[small_sid]
        assert abs(ld["liquid_err"]) <= 1e-6, f"LastDrop liquid_err too large: {ld}"

    # Verify primitive count drops (exact removal of film and rim triangles, +1 last drop).
    prim_bef = int(parse_tag(out_bef, "[DropletsScene]")[0]["primitives"])
    prim_af1 = int(parse_tag(out_af1, "[DropletsScene]")[0]["primitives"])
    rup_bef = by_sphere(parse_tag(out_bef, "[Rupture]"))[small_sid]
    rup_af1 = by_sphere(parse_tag(out_af1, "[Rupture]"))[small_sid]
    drop_bef = by_sphere(parse_tag(out_bef, "[Droplets]"))[small_sid]
    drop_af1 = by_sphere(parse_tag(out_af1, "[Droplets]"))[small_sid]
    expected_delta = (
        int(rup_bef["film_faces"])
        + int(rup_bef["rim_faces"])
        + int(drop_bef["particles"])
    ) - (int(drop_af1["particles"]) + 1)
    assert prim_bef - prim_af1 == expected_delta, (
        f"Expected film and rim removed after closing: prim_bef={prim_bef}, prim_af1={prim_af1}, "
        f"expected_delta={expected_delta}, rup_af1_film={rup_af1['film_faces']}, "
        f"rup_af1_rim={rup_af1['rim_faces']}, drops={drop_bef['particles']}->{drop_af1['particles']}"
    )

    ld0 = by_sphere(parse_tag(out_at_close, "[LastDrop]"))[small_sid]
    ld1 = by_sphere(parse_tag(out_af1, "[LastDrop]"))[small_sid]
    ld2 = by_sphere(parse_tag(out_af2, "[LastDrop]"))[small_sid]
    d01 = v_norm(v_sub(ld1["x"], ld0["x"]))
    d12 = v_norm(v_sub(ld2["x"], ld1["x"]))
    assert math.isfinite(d01) and math.isfinite(d12)
    # Continuous ballistic motion over 0.05 ms vs 0.20 ms (dt ratio = 4).
    v0_mag = v_norm(ld0["v"])
    assert d01 <= (v0_mag * 0.05e-3 + 0.5 * 9.81 * (0.05e-3) ** 2) * 1.1 + 1e-7, (
        f"Unexpected jump just after close_ms: d01={d01}, |v0|={v0_mag}"
    )
    assert d12 > d01, f"Expected motion to continue past close_ms: d01={d01}, d12={d12}"

    # 5b. With recoil, birth velocity equals attached_mom / attached_mass within 1e-6 relative.
    rec0 = by_sphere(parse_tag(out_at_close, "[Recoil]"))[small_sid]
    expected_v0 = tuple(m / rec0["attached_mass_kg"] for m in rec0["attached_mom"])
    v0_rel_err = v_norm(v_sub(ld0["v"], expected_v0)) / max(v_norm(expected_v0), 1e-12)
    assert v0_rel_err <= 1e-6, (
        f"Birth velocity mismatch: ld0={ld0['v']}, expected={expected_v0}, rel_err={v0_rel_err}"
    )
    assert int(ld0["landed"]) == 0 and ld0["land_ms"] == -1.0, f"Unexpected early landing: {ld0}"

    # 5c. Without recoil and drag, and before landing, the drop falls by g*t^2/2 within 1e-6 m.
    out_nr0, _ = run_ok(
        "no_recoil_at_close",
        dict(
            CS184_FILM_RUPTURE="1",
            CS184_FILM_RUPTURE_MS=f"{close_ms:.6f}",
            CS184_FILM_RUPTURE_LIST=small_list,
            CS184_FILM_DROPLETS="0",
            CS184_FILM_RECOIL="0",
        ),
    )
    fall_t_ms = 10.0
    out_nr1, _ = run_ok(
        "no_recoil_fall_10ms",
        dict(
            CS184_FILM_RUPTURE="1",
            CS184_FILM_RUPTURE_MS=f"{close_ms + fall_t_ms:.6f}",
            CS184_FILM_RUPTURE_LIST=small_list,
            CS184_FILM_DROPLETS="0",
            CS184_FILM_RECOIL="0",
        ),
    )
    ld_nr0 = by_sphere(parse_tag(out_nr0, "[LastDrop]"))[small_sid]
    ld_nr1 = by_sphere(parse_tag(out_nr1, "[LastDrop]"))[small_sid]
    assert int(ld_nr0["landed"]) == 0 and int(ld_nr1["landed"]) == 0, (
        f"Expected unlanded free fall: {ld_nr0}, {ld_nr1}"
    )
    u_fall = (close_ms + fall_t_ms - ld_nr1["birth_ms"]) * 1e-3
    expected_x = (
        ld_nr0["x"][0],
        ld_nr0["x"][1] - 0.5 * 9.81 * u_fall * u_fall,
        ld_nr0["x"][2],
    )
    fall_err = v_norm(v_sub(ld_nr1["x"], expected_x))
    assert fall_err <= 1e-6, (
        f"Free-fall mismatch: got={ld_nr1['x']}, expected={expected_x}, err={fall_err}"
    )

    # 6. Far beyond the end, 40 ms, all four gone, renders cleanly.
    all_list = ";".join(f"{i}:0.6,0.3,0.7:{i * 0.5}" for i in range(4))
    out_40, _ = run_ok(
        "all_gone_40ms",
        dict(
            CS184_FILM_RUPTURE="1",
            CS184_FILM_RUPTURE_MS="40.0",
            CS184_FILM_RUPTURE_LIST=all_list,
            CS184_FILM_DROPLETS="1",
            CS184_FILM_RECOIL="1",
            CS184_FILM_AIR="1",
            CS184_FILM_VENT="1",
            CS184_FILM_DROP_DRAG="1",
        ),
    )
    sched_40 = by_sphere(parse_tag(out_40, "[Schedule]"))
    assert len(sched_40) == 4 and all(v["state"] == "gone" for v in sched_40.values())
    lds_40 = by_sphere(parse_tag(out_40, "[LastDrop]"))
    assert len(lds_40) == 4
    for sid, ld in lds_40.items():
        assert abs(ld["liquid_err"]) <= 1e-6, f"Sphere {sid} at 40ms liquid_err={ld['liquid_err']}"
        assert v_norm(ld["v"]) <= 5.0, f"Sphere {sid} at 40ms exceeded 5 m/s: {v_norm(ld['v'])}"

    # 6b. No last drop of the four-bubble scene is ever faster than 5 m/s in the first 60 ms.
    for t_spd in (10.0, 20.0, 60.0):
        out_spd, _ = run_ok(
            f"speed_check_{int(t_spd)}ms",
            dict(
                CS184_FILM_RUPTURE="1",
                CS184_FILM_RUPTURE_MS=f"{t_spd:.6f}",
                CS184_FILM_RUPTURE_LIST=all_list,
                CS184_FILM_DROPLETS="1",
                CS184_FILM_RECOIL="1",
                CS184_FILM_AIR="1",
                CS184_FILM_VENT="1",
                CS184_FILM_DROP_DRAG="1",
            ),
        )
        for sid, ld in by_sphere(parse_tag(out_spd, "[LastDrop]")).items():
            spd = v_norm(ld["v"])
            assert spd <= 5.0, f"Sphere {sid} at {t_spd} ms exceeded 5 m/s: {spd}"

    # 6c. Landing checks at 150 ms and 200 ms, plus independence and continuity across landing.
    def dist_to_room_plane_m(sched_rec, rup_rec, ld_rec):
        scale_w = sched_rec["radius"]
        radius_m = rup_rec["radius_mm"] * 1e-3
        scene_factor = scale_w / radius_m
        wx = sched_rec["x"] + ld_rec["x"][0] * scene_factor
        wy = sched_rec["y"] + ld_rec["x"][1] * scene_factor
        wz = sched_rec["z"] + ld_rec["x"][2] * scene_factor
        dists_scene = [
            abs(wx - (-1.0)),
            abs(wx - 1.0),
            abs(wy - 0.0),
            abs(wy - 1.5),
            abs(wz - (-1.0)),
        ]
        if -0.4 <= wx <= 0.4 and -0.3 <= wz <= 0.3:
            dists_scene.append(abs(wy - 1.49))
        min_dist_m = min(dists_scene) / scene_factor
        return abs(min_dist_m - ld_rec["radius_m"])

    out_150, _ = run_ok(
        "landing_150ms",
        dict(
            CS184_FILM_RUPTURE="1",
            CS184_FILM_RUPTURE_MS="150.0",
            CS184_FILM_RUPTURE_LIST=all_list,
            CS184_FILM_DROPLETS="1",
            CS184_FILM_RECOIL="1",
            CS184_FILM_AIR="1",
            CS184_FILM_VENT="1",
            CS184_FILM_DROP_DRAG="1",
        ),
    )
    out_200, _ = run_ok(
        "landing_200ms",
        dict(
            CS184_FILM_RUPTURE="1",
            CS184_FILM_RUPTURE_MS="200.0",
            CS184_FILM_RUPTURE_LIST=all_list,
            CS184_FILM_DROPLETS="1",
            CS184_FILM_RECOIL="1",
            CS184_FILM_AIR="1",
            CS184_FILM_VENT="1",
            CS184_FILM_DROP_DRAG="1",
        ),
    )
    sched_150 = by_sphere(parse_tag(out_150, "[Schedule]"))
    rup_150 = by_sphere(parse_tag(out_150, "[Rupture]"))
    lds_150 = by_sphere(parse_tag(out_150, "[LastDrop]"))
    lds_200 = by_sphere(parse_tag(out_200, "[LastDrop]"))
    assert len(lds_150) == 4 and len(lds_200) == 4
    landed_sample = None
    for sid in range(4):
        ld150 = lds_150[sid]
        ld200 = lds_200[sid]
        if int(ld150["landed"]) == 1:
            assert v_norm(ld150["v"]) == 0.0, f"Landed drop {sid} has nonzero velocity: {ld150}"
            assert ld150["land_ms"] >= ld150["birth_ms"], f"Invalid land_ms: {ld150}"
            plane_err = dist_to_room_plane_m(sched_150[sid], rup_150[sid], ld150)
            assert plane_err <= 1e-4, f"Landed drop {sid} plane gap {plane_err} m > 1e-4 m"
            assert int(ld200["landed"]) == 1 and ld200["x"] == ld150["x"], (
                f"Landed drop {sid} moved between 150 and 200 ms: {ld150['x']} vs {ld200['x']}"
            )
            assert v_norm(ld200["v"]) == 0.0
            if landed_sample is None:
                landed_sample = (sid, sched_150[sid]["start_ms"], ld150["land_ms"])
        else:
            assert ld150["land_ms"] == -1.0
            assert v_norm(ld150["v"]) > 0.0, f"Unlanded drop {sid} stopped moving: {ld150}"

    # Query-order independence: re-query at 40 ms and verify identical positions.
    out_40_b, _ = run_ok(
        "all_gone_40ms_repeat",
        dict(
            CS184_FILM_RUPTURE="1",
            CS184_FILM_RUPTURE_MS="40.0",
            CS184_FILM_RUPTURE_LIST=all_list,
            CS184_FILM_DROPLETS="1",
            CS184_FILM_RECOIL="1",
            CS184_FILM_AIR="1",
            CS184_FILM_VENT="1",
            CS184_FILM_DROP_DRAG="1",
        ),
    )
    lds_40_b = by_sphere(parse_tag(out_40_b, "[LastDrop]"))
    for sid in range(4):
        assert lds_40_b[sid]["x"] == lds_40[sid]["x"], (
            f"Drop {sid} position varied between identical queries: {lds_40[sid]['x']} vs {lds_40_b[sid]['x']}"
        )

    # Continuity across landing for a bubble that landed by 150 ms.
    if landed_sample is not None:
        lsid, lstart_ms, land_ms = landed_sample
        t_pre = lstart_ms + land_ms - 0.1
        t_post = lstart_ms + land_ms + 0.1
        out_pre, _ = run_ok(
            "land_pre",
            dict(
                CS184_FILM_RUPTURE="1",
                CS184_FILM_RUPTURE_MS=f"{t_pre:.6f}",
                CS184_FILM_RUPTURE_LIST=all_list,
                CS184_FILM_DROPLETS="1",
                CS184_FILM_RECOIL="1",
                CS184_FILM_AIR="1",
                CS184_FILM_VENT="1",
                CS184_FILM_DROP_DRAG="1",
            ),
        )
        out_post, _ = run_ok(
            "land_post",
            dict(
                CS184_FILM_RUPTURE="1",
                CS184_FILM_RUPTURE_MS=f"{t_post:.6f}",
                CS184_FILM_RUPTURE_LIST=all_list,
                CS184_FILM_DROPLETS="1",
                CS184_FILM_RECOIL="1",
                CS184_FILM_AIR="1",
                CS184_FILM_VENT="1",
                CS184_FILM_DROP_DRAG="1",
            ),
        )
        ld_pre = by_sphere(parse_tag(out_pre, "[LastDrop]"))[lsid]
        ld_post = by_sphere(parse_tag(out_post, "[LastDrop]"))[lsid]
        assert int(ld_pre["landed"]) == 0, f"Expected unlanded before land_ms: {ld_pre}"
        assert int(ld_post["landed"]) == 1 and v_norm(ld_post["v"]) == 0.0, (
            f"Expected landed after land_ms: {ld_post}"
        )
        jump = v_norm(v_sub(ld_post["x"], ld_pre["x"]))
        assert jump <= 5.0 * 0.2e-3 + 1e-4, (
            f"Discontinuity across landing for sphere {lsid}: jump={jump} m"
        )

    # 7. Feature toggle matrix: with and without droplets, recoil, air, vent, and drag.
    combos = [
        ("none", dict(CS184_FILM_DROPLETS="0", CS184_FILM_RECOIL="0")),
        ("droplets_only", dict(CS184_FILM_DROPLETS="1", CS184_FILM_RECOIL="0")),
        ("recoil_only", dict(CS184_FILM_DROPLETS="0", CS184_FILM_RECOIL="1")),
        ("droplets_drag", dict(CS184_FILM_DROPLETS="1", CS184_FILM_RECOIL="0", CS184_FILM_DROP_DRAG="1")),
        ("recoil_air_vent", dict(CS184_FILM_DROPLETS="0", CS184_FILM_RECOIL="1", CS184_FILM_AIR="1", CS184_FILM_VENT="1")),
        ("all_on", dict(CS184_FILM_DROPLETS="1", CS184_FILM_RECOIL="1", CS184_FILM_AIR="1", CS184_FILM_VENT="1", CS184_FILM_DROP_DRAG="1")),
    ]
    for cname, extra in combos:
        env = dict(
            CS184_FILM_RUPTURE="1",
            CS184_FILM_RUPTURE_MS="8.0",
            CS184_FILM_RUPTURE_LIST=all_list,
        )
        env.update(extra)
        out_k, _ = run_ok(f"combo_{cname}", env)
        lds_k = by_sphere(parse_tag(out_k, "[LastDrop]"))
        assert len(lds_k) == 4, f"{cname}: expected 4 [LastDrop] lines, got {len(lds_k)}"
        for ld in lds_k.values():
            assert abs(ld["liquid_err"]) <= 1e-6, f"{cname}: bad liquid_err {ld}"

    # 8. Bad lists rejected with CS184_FILM_RUPTURE_LIST in error message.
    base_ok = dict(CS184_FILM_RUPTURE="1", CS184_FILM_RUPTURE_MS="1.0")
    expect_fail("empty_entry_mid", dict(base_ok, CS184_FILM_RUPTURE_LIST="0:1,0,0:0;;1:0,1,0:1"))
    expect_fail("empty_entry_trail", dict(base_ok, CS184_FILM_RUPTURE_LIST="0:1,0,0:0;"))
    expect_fail("repeated_index", dict(base_ok, CS184_FILM_RUPTURE_LIST="0:1,0,0:0;0:0,1,0:1"))
    expect_fail("index_9", dict(base_ok, CS184_FILM_RUPTURE_LIST="9:1,0,0:0"))
    expect_fail("zero_direction", dict(base_ok, CS184_FILM_RUPTURE_LIST="0:0,0,0:0"))
    expect_fail("negative_start", dict(base_ok, CS184_FILM_RUPTURE_LIST="0:1,0,0:-0.5"))
    expect_fail("nan_value", dict(base_ok, CS184_FILM_RUPTURE_LIST="0:nan,0,0:0"))
    expect_fail("trailing_text", dict(base_ok, CS184_FILM_RUPTURE_LIST="0:1,0,0:1.0xyz"))
    expect_fail("without_rupture", dict(CS184_FILM_RUPTURE="0", CS184_FILM_RUPTURE_LIST="0:1,0,0:0"))
    expect_fail("with_rupture_x", dict(base_ok, CS184_FILM_RUPTURE_X="1", CS184_FILM_RUPTURE_LIST="0:1,0,0:0"))

    print("Passed all schedule checks")


if __name__ == "__main__":
    main()
