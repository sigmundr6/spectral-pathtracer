"""Verify opt-in pressure discharge (venting) and signed rupture recoil.

Run from checkout root:
    python tests/vent.py EXE [output.csv] [--fine]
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
RHO_GAS = 1.2
P_ATM = 101325.0
GAMMA = 1.4


def spherical_ref(t_ms, vent_on=False, air_on=False, vent_cd=0.65, vent_scale=1.0,
                  ca=0.5, cd_air=1.0, radius=0.015, thickness=550e-9, sigma=0.03):
    """Independent axial reference for a uniform, continuously retracting sphere.

    Solves the coupled liquid + added-mass + quadratic normal drag + linearized
    isentropic orifice discharge system with a fine midpoint step (0.1 us),
    independent of the triangle mesh or C++ implementation.
    """
    mass = 4.0 * math.pi * radius**2 * RHO_LIQ * thickness
    omega = math.sqrt((2.0 * sigma) / (RHO_LIQ * thickness)) / radius
    V = (4.0 / 3.0) * math.pi * radius**3
    q0 = vent_scale * (4.0 * sigma / radius) if vent_on else 0.0
    y = math.sqrt(q0)
    H = 0.0
    C = 0.0
    J = 0.0
    B = 0.0
    x = 0.0
    m_dis = 0.0
    sqrt2rho = math.sqrt(2.0 * RHO_GAS)

    dt = 0.1e-6
    n_steps = round(t_ms * 1e-3 / dt)
    for i in range(n_steps):
        theta = omega * (i + 0.5) * dt
        c = math.cos(theta)
        s = math.sin(theta)
        f = 0.5 * (1.0 - c)
        # Surviving film oriented area along +Z for a +Z puncture points -Z.
        S_z = -math.pi * radius**2 * s * s
        A = abs(S_z)

        H_old = H
        K = 0.0
        if vent_on and y > 0.0:
            k = (GAMMA * P_ATM * vent_cd * A) / (V * sqrt2rho)
            h = min(dt, y / k) if k > 0.0 else dt
            y_end = max(0.0, y - k * dt)
            I = S_z * (y * y * h - y * k * h * h + k * k * h * h * h / 3.0)
            K = dt * I - S_z * (0.5 * y * y * h * h - (2.0 / 3.0) * y * k * h * h * h + 0.25 * k * k * h * h * h * h)
            m_dis += vent_cd * A * sqrt2rho * (y * h - 0.5 * k * h * h)
            C += dt * H_old + K
            H += I
            y = y_end
        elif vent_on:
            C += dt * H_old

        added = (RHO_GAS * ca * (2.0 * math.pi * radius**3) * (1.0 + c**3) / 3.0) if air_on else 0.0
        drag = (RHO_GAS * cd_air * (math.pi * radius**2) * (1.0 + c * abs(c)**3) / 4.0) if air_on else 0.0
        rhs = mass * radius * f * s * omega + J + H_old + (K / dt)
        inertia = mass + added
        if air_on and drag > 0.0:
            u = 2.0 * rhs / (inertia + math.sqrt(inertia * inertia + 2.0 * dt * drag * abs(rhs)))
            d_mid = -drag * abs(u) * u
            J_new = J + dt * d_mid
            B += (0.5 * (J + J_new) - added * u) * dt
            J = J_new
        else:
            u = rhs / inertia
        x += dt * u
    return x, y * y, H, C, m_dis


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


def v_add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def v_sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def v_scale(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def v_norm(a):
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def v_dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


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


def run_ok(name, expect_vent=True, expect_air=False, expect_droplets=False, expect_drops_log=False,
           save_img=False, scene="tests/comparison/bubble.dae", cam="tests/comparison/bubble.cam",
           res=(64, 64), spp=40, **params):
    env_overrides = {
        "CS184_FILM_DEFORM": "1",
        "CS184_FILM_RUPTURE": "1",
        "CS184_FILM_RECOIL": "1",
    }
    if expect_vent:
        env_overrides["CS184_FILM_VENT"] = "1"
    if expect_air:
        env_overrides["CS184_FILM_AIR"] = "1"
    if expect_droplets:
        env_overrides["CS184_FILM_DROPLETS"] = "1"
    if expect_drops_log:
        env_overrides["CS184_FILM_DROP_LOG"] = "1"
    for k, v in params.items():
        key = k if k.startswith("CS184_") else "CS184_FILM_" + k
        env_overrides[key] = v
    p, img = run_raw(env_overrides, scene=scene, cam=cam, save_img=save_img, res=res, spp=spp)
    combined = p.stdout + "\n" + p.stderr
    assert p.returncode == 0 and "ms tracing" in combined, f"{name} failed:\n{combined}"
    r_recs = parse_tag(p.stdout, "[Rupture]")
    d_recs = parse_tag(p.stdout, "[Droplets]")
    ev_recs = parse_tag(p.stdout, "[DropEvent]")
    drop_recs = parse_tag(p.stdout, "[Drop]")
    rc_recs = parse_tag(p.stdout, "[Recoil]")
    rc_ev_recs = parse_tag(p.stdout, "[RecoilEvent]")
    air_recs = parse_tag(p.stdout, "[Air]")
    vent_recs = parse_tag(p.stdout, "[Vent]")
    assert len(rc_recs) == len(r_recs) and len(r_recs) >= 1, f"{name} missing [Recoil]:\n{combined}"
    if expect_air:
        assert len(air_recs) == len(r_recs), f"{name} missing [Air]:\n{combined}"
    else:
        assert not air_recs, f"Expected no [Air] for {name}, got {air_recs}"
    if expect_vent:
        assert len(vent_recs) == len(r_recs), f"{name} missing [Vent]:\n{combined}"
    else:
        assert not vent_recs, f"Expected no [Vent] for {name}, got {vent_recs}"
    return r_recs, d_recs, ev_recs, drop_recs, rc_recs, rc_ev_recs, air_recs, vent_recs, img


def expect_fail(name, **env_overrides):
    p, _ = run_raw(env_overrides, save_img=False, res=(32, 32), spp=40)
    assert p.returncode != 0, f"Expected failure for {name}, but command succeeded:\n{p.stdout}\n{p.stderr}"
    print(f"rejected_ok {name}: exit={p.returncode}", flush=True)


def check_vent_invariants(label, r_rec, rc_rec, vent_rec, drop_recs, air_rec=None, d_rec=None,
                          gravity=0.0, radius_m=0.015):
    t_s = rc_rec["time_s"]
    M = rc_rec["total_mass_kg"]
    v_char = rc_rec["v_char_ms"]
    assert M > 0.0 and math.isfinite(M)
    assert v_char > 0.0 and math.isfinite(v_char)
    assert rc_rec["attached_mass_kg"] > 0.0

    for key in ("F_err_norm", "mom_err_norm", "F_err_abs", "mom_err_abs"):
        assert math.isfinite(rc_rec[key]), f"{label}: non-finite recoil {key}"
    assert rc_rec["F_err_norm"] < 1e-7, f"{label}: F_err_norm={rc_rec['F_err_norm']}"
    assert rc_rec["mom_err_norm"] < 1e-7, f"{label}: mom_err_norm={rc_rec['mom_err_norm']}"

    # Vent diagnostics & gas mass invariants.
    assert math.isfinite(vent_rec["q0_pa"]) and vent_rec["q0_pa"] >= 0.0
    assert math.isfinite(vent_rec["q_pa"]) and 0.0 <= vent_rec["q_pa"] <= vent_rec["q0_pa"] + 1e-12
    assert math.isfinite(vent_rec["flow_kgs"]) and vent_rec["flow_kgs"] >= 0.0
    assert math.isfinite(vent_rec["discharged_mass_kg"]) and vent_rec["discharged_mass_kg"] >= 0.0
    assert vent_rec["discharged_mass_kg"] <= vent_rec["excess_mass_kg"] * (1.0 + 1e-11)
    assert vent_rec["excess_mass_kg"] < vent_rec["total_gas_mass_kg"]
    assert vent_rec["mass_err_norm"] < 1e-10, f"{label}: mass_err_norm={vent_rec['mass_err_norm']}"
    assert vent_rec["mom_err_norm"] < 1e-7, f"{label}: vent mom_err_norm={vent_rec['mom_err_norm']}"

    # Aperture = -S, area = |S|, force = q * S.
    S = vent_rec["S"]
    ap = vent_rec["aperture"]
    assert v_norm(v_add(S, ap)) <= 1e-14 * max(v_norm(S), 1e-30)
    assert abs(v_norm(S) - vent_rec["area_m2"]) <= 1e-14 * max(v_norm(S), 1e-30)
    assert v_norm(v_sub(vent_rec["force_n"], v_scale(S, vent_rec["q_pa"]))) <= 1e-14 * max(v_norm(vent_rec["force_n"]), 1e-30)
    if int(vent_rec["depleted"]) == 1:
        assert vent_rec["q_pa"] == 0.0
        assert vent_rec["flow_kgs"] == 0.0
        assert v_norm(vent_rec["force_n"]) == 0.0
        assert vent_rec["depletion_s"] >= 0.0 and vent_rec["depletion_s"] <= t_s + 1e-15

    # Independently check ballistic droplets.
    g_vec = (0.0, -gravity, 0.0)
    sum_m = 0.0
    sum_mx = (0.0, 0.0, 0.0)
    sum_mv = (0.0, 0.0, 0.0)
    sum_vol_radii = 0.0
    sum_soap = 0.0
    for dp in drop_recs:
        d = dp["radius_m"]
        vol = (4.0 / 3.0) * math.pi * d * d * d
        mi = RHO_LIQ * vol
        u = max(0.0, t_s - dp["birth_s"])
        x_pred = v_add(v_add(dp["x0"], v_scale(dp["v0"], u)), v_scale(g_vec, 0.5 * u * u))
        v_pred = v_add(dp["v0"], v_scale(g_vec, u))
        assert v_norm(v_sub(dp["x"], x_pred)) < 1e-12, f"{label}: ballistic x mismatch"
        assert v_norm(v_sub(dp["v"], v_pred)) < 1e-11, f"{label}: ballistic v mismatch"
        sum_m += mi
        sum_mx = v_add(sum_mx, v_scale(x_pred, mi))
        sum_mv = v_add(sum_mv, v_scale(v_pred, mi))
        sum_vol_radii += vol
        sum_soap += dp["soap"]

    assert abs(sum_m - rc_rec["detached_mass_kg"]) / max(M, 1e-30) < 1e-12
    assert abs((rc_rec["attached_mass_kg"] + sum_m) - M) / M < 1e-12

    m_att = rc_rec["attached_mass_kg"]
    X = rc_rec["X"]
    U = rc_rec["U"]
    Q = rc_rec["Q"]
    Qdot = rc_rec["Qdot"]
    Q0 = rc_rec["Q0"]
    H = vent_rec["H"]
    C = vent_rec["C"]
    J = air_rec["J"] if (air_rec is not None and int(air_rec["active"]) == 1) else (0.0, 0.0, 0.0)
    B = air_rec["B"] if (air_rec is not None and int(air_rec["active"]) == 1) else (0.0, 0.0, 0.0)
    au_calc = (0.0, 0.0, 0.0)
    if air_rec is not None and int(air_rec["active"]) == 1:
        assert math.isfinite(air_rec["mom_err_norm"]) and air_rec["mom_err_norm"] < 1e-7
        D = air_rec["drag"]
        assert v_dot(D, U) <= 1e-24 * max(1.0, v_norm(D) * v_norm(U))
        assert air_rec["drag_work_j"] <= 1e-24
        au_calc = (
            air_rec["A_xx"] * U[0] + air_rec["A_xy"] * U[1] + air_rec["A_xz"] * U[2],
            air_rec["A_xy"] * U[0] + air_rec["A_yy"] * U[1] + air_rec["A_yz"] * U[2],
            air_rec["A_xz"] * U[0] + air_rec["A_yz"] * U[1] + air_rec["A_zz"] * U[2],
        )

    # Combined momentum: P_liquid + A U = M g t + J + H
    target_P = v_add(v_add(v_scale(g_vec, M * t_s), J), H)
    P_liq = v_add(v_add(Qdot, v_scale(U, m_att)), sum_mv)
    P_comb = v_add(P_liq, au_calc)
    p_err_ind = v_norm(v_sub(P_comb, target_P)) / (M * v_char)
    assert p_err_ind < 1e-7, f"{label}: independent combined mom err={p_err_ind}"

    # First moment: F_liquid = Q0 + 0.5 M g t^2 + B + C
    target_F = v_add(v_add(v_add(Q0, v_scale(g_vec, 0.5 * M * t_s * t_s)), B), C)
    total_F = v_add(v_add(Q, v_scale(X, m_att)), sum_mx)
    f_err_ind = v_norm(v_sub(total_F, target_F)) / (M * radius_m)
    assert f_err_ind < 1e-7, f"{label}: independent F err={f_err_ind}"

    # Liquid & surfactant conservation (gas mass must NOT enter liquid inventory).
    init_v = r_rec["init_vol_m3"]
    liq_err = abs((r_rec["retained_vol_m3"] + r_rec["rim_vol_m3"] + sum_vol_radii) - init_v) / init_v
    assert liq_err < 1e-8, f"{label}: liquid_err={liq_err}"

    init_s = r_rec["init_soap"]
    soap_err = abs((r_rec["retained_soap"] + r_rec["rim_soap"] + sum_soap) - init_s) / init_s
    assert soap_err < 1e-8, f"{label}: soap_err={soap_err}"

    if d_rec is not None:
        assert abs(d_rec["liquid_err"]) < 1e-8
        assert abs(d_rec["soap_err"]) < 1e-8


def main():
    # 1. Invalid flags, conflicts, and out-of-range / nonfinite settings.
    base_req = dict(
        CS184_FILM_DEFORM="1",
        CS184_FILM_RUPTURE="1",
        CS184_FILM_RECOIL="1",
    )
    expect_fail("perlin_model", CS184_FILM_MODEL="perlin", CS184_FILM_VENT="1")
    expect_fail("constant_model", CS184_FILM_MODEL="constant", CS184_FILM_VENT="1")
    expect_fail("no_recoil", CS184_FILM_DEFORM="1", CS184_FILM_RUPTURE="1", CS184_FILM_RECOIL="0", CS184_FILM_VENT="1")
    expect_fail("no_rupture", CS184_FILM_DEFORM="1", CS184_FILM_RUPTURE="0", CS184_FILM_RECOIL="1", CS184_FILM_VENT="1")
    expect_fail("no_deform", CS184_FILM_DEFORM="0", CS184_FILM_RUPTURE="1", CS184_FILM_RECOIL="1", CS184_FILM_VENT="1")
    expect_fail("with_shape", CS184_FILM_DEFORM="0", CS184_FILM_SHAPE="1", CS184_FILM_RUPTURE="1", CS184_FILM_RECOIL="1", CS184_FILM_VENT="1")
    expect_fail("bad_vent_flag", **base_req, CS184_FILM_VENT="maybe")
    expect_fail("small_cd", **base_req, CS184_FILM_VENT="1", CS184_FILM_VENT_CD="0.05")
    expect_fail("big_cd", **base_req, CS184_FILM_VENT="1", CS184_FILM_VENT_CD="1.01")
    expect_fail("nan_cd", **base_req, CS184_FILM_VENT="1", CS184_FILM_VENT_CD="nan")
    expect_fail("inf_cd", **base_req, CS184_FILM_VENT="1", CS184_FILM_VENT_CD="inf")
    expect_fail("neg_scale", **base_req, CS184_FILM_VENT="1", CS184_FILM_VENT_SCALE="-0.01")
    expect_fail("big_scale", **base_req, CS184_FILM_VENT="1", CS184_FILM_VENT_SCALE="2.01")
    expect_fail("nan_scale", **base_req, CS184_FILM_VENT="1", CS184_FILM_VENT_SCALE="nan")
    expect_fail("small_step", **base_req, CS184_FILM_VENT="1", CS184_FILM_VENT_STEP_US="1.5")
    expect_fail("big_step", **base_req, CS184_FILM_VENT="1", CS184_FILM_VENT_STEP_US="101")
    expect_fail("nan_step", **base_req, CS184_FILM_VENT="1", CS184_FILM_VENT_STEP_US="nan")

    common_uniform = dict(
        SECONDS=0.0,
        DEFORM_AMP=0.0,
        DEFORM_SUBDIV=4 if "--fine" in sys.argv else 3,
        DEFORM_REMESH_ITERS=0,
        VARIATION=0.0,
        NM=550.0,
        TENSION=0.03,
        RADIUS_MM=15.0,
    )
    R = 0.015

    # 2. Off and zero-scale pixel & trajectory identity (both liquid-only and air-loaded).
    _, _, _, _, rc_off, _, _, _, img_off = run_ok(
        "baseline_off", expect_vent=False, expect_air=False, save_img=True, RUPTURE_MS=1.8, **common_uniform
    )
    _, _, _, _, rc_exp0, _, _, _, img_exp0 = run_ok(
        "explicit_off", expect_vent=False, expect_air=False, save_img=True, VENT="0", RUPTURE_MS=1.8, **common_uniform
    )
    _, _, _, _, rc_zscale, _, _, v_zscale, img_zscale = run_ok(
        "zero_scale", expect_vent=True, expect_air=False, save_img=True, VENT_SCALE="0", RUPTURE_MS=1.8, **common_uniform
    )
    assert float(np.max(np.abs(img_off - img_exp0))) == 0.0
    assert float(np.max(np.abs(img_off - img_zscale))) == 0.0
    assert rc_off[0]["X"] == rc_exp0[0]["X"] == rc_zscale[0]["X"]
    assert rc_off[0]["U"] == rc_exp0[0]["U"] == rc_zscale[0]["U"]
    assert int(v_zscale[0]["active"]) == 0 and int(v_zscale[0]["steps"]) == 0
    print("identity_ok: off == explicit_0 == zero_scale", flush=True)

    # 3. Intact t = 0 state: q0 = 8 Pa, S = 0, force = 0, flow = 0, H = C = 0.
    _, _, _, _, rc0, _, _, v0, _ = run_ok(
        "t0_intact", expect_vent=True, RUPTURE_MS=0.0, **common_uniform
    )
    # The mesh radius and tension enter through the existing float grid.
    q_init = 4 * float(np.float32(.03)) / v0[0]["R_m"]
    assert abs(q_init - 8.0) < 1e-6
    assert abs(v0[0]["q0_pa"] - q_init) < 1e-12
    assert abs(v0[0]["q_pa"] - q_init) < 1e-12
    assert v_norm(v0[0]["S"]) == 0.0 and v0[0]["area_m2"] == 0.0
    assert v_norm(v0[0]["force_n"]) == 0.0 and v0[0]["flow_kgs"] == 0.0
    assert v_norm(v0[0]["H"]) == 0.0 and v_norm(v0[0]["C"]) == 0.0
    assert v_norm(rc0[0]["X"]) == 0.0 and v_norm(rc0[0]["U"]) == 0.0
    assert int(v0[0]["depleted"]) == 0 and v0[0]["depletion_s"] < 0.0
    assert int(v0[0]["steps"]) == 0
    print(f"intact_ok: q0={v0[0]['q0_pa']:.6f} Pa sound_crossing={v0[0]['sound_crossing_s']*1e6:.3f} us", flush=True)

    # 4. Primary comparison across early and later times: liquid, vent, air, air+vent.
    cases = [
        ("liquid", False, False),
        ("vent", True, False),
        ("air", False, True),
        ("air+vent", True, True),
    ]
    times_ms = [0.1, 0.2, 0.4, 1.0, 1.8, 2.4]
    print("\nPrimary comparison (R=15mm, h=550nm, g=0, no drops, +Z puncture):")
    print(f"{'t_ms':>5} {'case':>8} {'q_Pa':>8} {'A_mm2':>8} {'Xz_um':>10} {'dXz_um':>10} {'Uz_ms':>9} {'Hz_uNs':>9} {'dep':>4} {'P_err':>9}")
    prev_q = None
    prev_H_after_dep = None
    for t_ms in times_ms:
        x_by_case = {}
        for cname, vent_on, air_on in cases:
            r_rec, _, _, _, rc_rec, _, air_rec, vent_rec, _ = run_ok(
                f"cmp_{t_ms}_{cname}",
                expect_vent=vent_on,
                expect_air=air_on,
                RUPTURE_MS=t_ms,
                RUPTURE_X=0, RUPTURE_Y=0, RUPTURE_Z=1,
                VENT_CD="0.65", VENT_SCALE="1.0", VENT_STEP_US="10",
                AIR_DENSITY="1.2", AIR_CA="0.5", AIR_CD="1.0", AIR_STEP_US="10",
                **common_uniform,
            )
            r0 = r_rec[0]
            rc0_r = rc_rec[0]
            v_r = vent_rec[0] if vent_on else None
            a_r = air_rec[0] if air_on else None
            xz = rc0_r["X"][2]
            uz = rc0_r["U"][2]
            x_by_case[cname] = xz

            # No spurious transverse motion.
            assert math.hypot(rc0_r["X"][0], rc0_r["X"][1]) < 0.02 * max(abs(xz), 1e-6)

            if vent_on:
                check_vent_invariants(f"cmp_{t_ms}_{cname}", r0, rc0_r, v_r, [], air_rec=a_r, gravity=0.0, radius_m=R)
                # Compare projected aperture A against pi * R^2 * sin^2(theta) from missing area.
                f_area = r0["removed_area_m2"] / (4.0 * math.pi * R * R)
                c_cap = 1.0 - 2.0 * f_area
                sin2_theta = max(0.0, 1.0 - c_cap * c_cap)
                a_exact = math.pi * R * R * sin2_theta
                rel_a = abs(v_r["area_m2"] - a_exact) / max(a_exact, 1e-12)
                assert rel_a < 0.05, f"Aperture area mismatch at t={t_ms}: got={v_r['area_m2']} exact={a_exact} rel={rel_a}"

                if cname == "vent":
                    if prev_q is not None:
                        assert v_r["q_pa"] <= prev_q + 1e-14, f"Pressure increased: {prev_q} -> {v_r['q_pa']}"
                    prev_q = v_r["q_pa"]
                    if int(v_r["depleted"]) == 1:
                        if prev_H_after_dep is not None:
                            assert v_norm(v_sub(v_r["H"], prev_H_after_dep)) <= 1e-13 * max(v_norm(prev_H_after_dep), 1e-30), \
                                f"Impulse changed after depletion: {prev_H_after_dep} -> {v_r['H']}"
                        prev_H_after_dep = v_r["H"]
                    # Check signed direction: puncture at +Z gives S_z < 0, H_z < 0, X_vent < X_liquid.
                    assert v_r["S"][2] < 0.0 and v_r["aperture"][2] > 0.0
                    assert v_r["H"][2] < 0.0
                    assert xz < x_by_case["liquid"]

            # Independent continuous spherical reference check for vent & air+vent.
            if cname in ("vent", "air+vent"):
                x_ref, q_ref, H_ref, _, m_ref = spherical_ref(
                    t_ms, vent_on=vent_on, air_on=air_on
                )
                rel_h = abs(v_r["H"][2] - H_ref) / max(abs(H_ref), 1e-12)
                # Before depletion the mesh's first ring resolves a polygon,
                # not the ideal circular cap. Eliminate area using dy/dt to
                # check impulse at the actual pressure independently of time.
                coeff = GAMMA * P_ATM * .65 / (v_r["V_m3"] * math.sqrt(2 * RHO_GAS))
                h_exact = (v_r["q_pa"]**1.5 - v_r["q0_pa"]**1.5) / (3 * coeff)
                assert math.isclose(v_r["H"][2], h_exact, rel_tol=1e-7)
                if v_r["depleted"] and q_ref == 0:
                    assert rel_h < 0.05, (cname, t_ms, rel_h)

            dx_um = 0.0
            if cname == "vent":
                dx_um = (xz - x_by_case["liquid"]) * 1e6
            elif cname == "air+vent":
                dx_um = (xz - x_by_case["air"]) * 1e6
            q_str = f"{v_r['q_pa']:8.4f}" if vent_on else f"{'—':>8}"
            a_str = f"{v_r['area_m2']*1e6:8.2f}" if vent_on else f"{'—':>8}"
            hz_str = f"{v_r['H'][2]*1e6:9.4f}" if vent_on else f"{'—':>9}"
            dep_str = f"{int(v_r['depleted']):4d}" if vent_on else f"{'—':>4}"
            p_err = v_r["mom_err_norm"] if vent_on else (a_r["mom_err_norm"] if air_on else rc0_r["mom_err_norm"])
            print(f"{t_ms:5.1f} {cname:>8} {q_str} {a_str} {xz*1e6:10.3f} {dx_um:10.3f} {uz:9.4f} {hz_str} {dep_str} {p_err:9.2e}")
            rows.append(dict(
                case=f"primary_{t_ms}_{cname}",
                time_ms=t_ms,
                model=cname,
                subdivision=common_uniform["DEFORM_SUBDIV"],
                continuum_impulse_relative_error=rel_h if vent_on else "",
                q_pa=0.0 if not vent_on else v_r["q_pa"],
                area_m2=0.0 if not vent_on else v_r["area_m2"],
                X_z_um=xz * 1e6,
                dX_z_um=dx_um,
                U_z_ms=uz,
                H_z_uNs=0.0 if not vent_on else v_r["H"][2] * 1e6,
                depleted=0 if not vent_on else int(v_r["depleted"]),
                depletion_s=-1.0 if not vent_on else v_r["depletion_s"],
                discharged_mass_kg=0.0 if not vent_on else v_r["discharged_mass_kg"],
                mom_err_norm=p_err,
            ))

    # 5. Reverse seed symmetry (-Z vs +Z).
    _, _, _, _, rc_pz, _, _, v_pz, _ = run_ok(
        "sym_pz", expect_vent=True, expect_air=True, RUPTURE_MS=0.4,
        RUPTURE_X=0, RUPTURE_Y=0, RUPTURE_Z=1, **common_uniform
    )
    _, _, _, _, rc_nz, _, _, v_nz, _ = run_ok(
        "sym_nz", expect_vent=True, expect_air=True, RUPTURE_MS=0.4,
        RUPTURE_X=0, RUPTURE_Y=0, RUPTURE_Z=-1, **common_uniform
    )
    assert v_pz[0]["H"][2] < 0.0 and v_nz[0]["H"][2] > 0.0
    assert abs(v_pz[0]["H"][2] + v_nz[0]["H"][2]) / abs(v_pz[0]["H"][2]) < 0.05
    assert abs(rc_pz[0]["X"][2] + rc_nz[0]["X"][2]) / max(abs(rc_pz[0]["X"][2]), 1e-9) < 0.05
    print("reverse_seed_ok", flush=True)

    # 6. Step convergence check (20 -> 10 -> 5 us).
    conv_H = {}
    conv_X = {}
    for dt_us in (20.0, 10.0, 5.0):
        _, _, _, _, rc_c, _, _, v_c, _ = run_ok(
            # Final impulse is step-independent once pressure is exhausted.
            f"conv_{dt_us}", expect_vent=True, expect_air=False, RUPTURE_MS=0.1,
            RUPTURE_X=0, RUPTURE_Y=0, RUPTURE_Z=1, VENT_STEP_US=str(dt_us),
            **common_uniform,
        )
        conv_H[dt_us] = v_c[0]["H"][2]
        conv_X[dt_us] = rc_c[0]["X"][2]
    dH_coarse = abs(conv_H[20.0] - conv_H[10.0])
    dH_fine = abs(conv_H[10.0] - conv_H[5.0])
    rel_H_fine = dH_fine / max(abs(conv_H[5.0]), 1e-30)
    assert rel_H_fine < 1e-2, f"Vent H dt convergence too large: {conv_H} (rel={rel_H_fine})"
    assert dH_fine < dH_coarse, f"Expected H convergence when halving dt: {dH_coarse} -> {dH_fine}"
    print(f"dt_convergence_ok: dH20_10={dH_coarse:.3e} dH10_5={dH_fine:.3e} rel={rel_H_fine:.3e}", flush=True)

    # 7. Off-axis remeshed bubble with gravity, multiple births, replay persistence,
    #    and birth while pressure remains positive (low VENT_CD=0.1).
    nu_params = dict(
        # A larger reservoir keeps the pressure pulse active at first birth.
        RADIUS_MM=45,
        SECONDS=0.008,
        DEFORM_MODE="lobe",
        DEFORM_AMP=0.35,
        DEFORM_SUBDIV=3,
        DEFORM_REMESH_ITERS=3,
        VARIATION=0.35,
        RUPTURE_X=0.45,
        RUPTURE_Y=0.35,
        RUPTURE_Z=0.82,
        GRAVITY=9.81,
        DROP_FRACTION=0.12,
        DROP_SEED=3,
        VENT_CD="0.1",
        VENT_SCALE="2.0",
        VENT_STEP_US="10",
        AIR_DENSITY="1.2",
        AIR_CA="0.5",
        AIR_CD="1.0",
        AIR_STEP_US="10",
    )
    r_nu, d_nu, ev_nu, dp_nu, rc_nu, rc_ev_nu, a_nu, v_nu, img_nu = run_ok(
        "nonuni_vent_t11", expect_vent=True, expect_air=True, expect_droplets=True, expect_drops_log=True,
        save_img=True, RUPTURE_MS=1.1, **nu_params
    )
    assert int(d_nu[0]["events"]) >= 2, f"Expected >=2 events, got {d_nu[0]['events']}"
    assert len(rc_ev_nu) == int(d_nu[0]["events"])
    check_vent_invariants("nonuni_vent_t11", r_nu[0], rc_nu[0], v_nu[0], dp_nu, air_rec=a_nu[0], d_rec=d_nu[0], gravity=9.81, radius_m=0.045)

    first_b_ms = ev_nu[0]["time_ms"]
    r_at, d_at, _, dp_at, rc_at, _, a_at, v_at, _ = run_ok(
        "nonuni_vent_at_birth", expect_vent=True, expect_air=True, expect_droplets=True, expect_drops_log=True,
        RUPTURE_MS=f"{first_b_ms:.5f}", **nu_params
    )
    check_vent_invariants("nonuni_vent_at_birth", r_at[0], rc_at[0], v_at[0], dp_at, air_rec=a_at[0], d_rec=d_at[0], gravity=9.81, radius_m=0.045)
    assert v_at[0]["q_pa"] > 0.0, f"Expected positive pressure at first birth (t={first_b_ms} ms), got {v_at[0]['q_pa']}"
    print(f"positive_pressure_at_birth_ok: t={first_b_ms:.3f}ms q={v_at[0]['q_pa']:.6f} Pa", flush=True)

    # Birth records must remain immutable at later queries.
    by_id_at = {int(dp["id"]): dp for dp in dp_at}
    by_id_11 = {int(dp["id"]): dp for dp in dp_nu}
    assert set(by_id_at.keys()).issubset(by_id_11.keys())
    for pid, p0 in by_id_at.items():
        p1 = by_id_11[pid]
        assert v_norm(v_sub(p0["x0"], p1["x0"])) < 1e-14, f"Birth x0 drifted for id={pid}"
        assert v_norm(v_sub(p0["v0"], p1["v0"])) < 1e-14, f"Birth v0 drifted for id={pid}"
    print(f"birth_persistence_ok: checked {len(by_id_at)} particles across t={first_b_ms:.3f}->1.1ms", flush=True)

    # Zero air density with active vent: vent must still run identically to vent-only!
    r_zrho, d_zrho, _, dp_zrho, rc_zrho, _, a_zrho, v_zrho, _ = run_ok(
        "vent_with_zero_air_rho", expect_vent=True, expect_air=True, expect_droplets=True, expect_drops_log=True,
        RUPTURE_MS=1.1, **{**nu_params, "AIR_DENSITY": "0"}
    )
    check_vent_invariants("vent_with_zero_air_rho", r_zrho[0], rc_zrho[0], v_zrho[0], dp_zrho, air_rec=a_zrho[0], d_rec=d_zrho[0], gravity=9.81, radius_m=0.045)
    assert int(a_zrho[0]["active"]) == 0 and int(v_zrho[0]["active"]) == 1
    assert v_zrho[0]["q_pa"] > 0.0 or int(v_zrho[0]["depleted"]) == 1
    print("zero_air_rho_with_vent_ok", flush=True)

    # 8. Multi-sphere scene check (dae/sky/CBbubbles.dae).
    r_ms, _, _, _, rc_ms, _, _, v_ms, _ = run_ok(
        "multi_sphere",
        expect_vent=True, expect_air=False,
        scene="dae/sky/CBbubbles.dae", cam="tests/comparison/original.cset",
        res=(48, 36), spp=40,
        SECONDS=0.0, DEFORM_AMP=0.0, DEFORM_SUBDIV=2, DEFORM_REMESH_ITERS=0,
        VARIATION=0.0, NM=550.0, TENSION=0.03, RADIUS_MM=15.0,
        RUPTURE_MS=0.2, VENT_CD="0.65", VENT_SCALE="1.0", VENT_STEP_US="10",
    )
    assert len(v_ms) >= 2, f"Expected multiple spheres, got {len(v_ms)}"
    for i in range(len(v_ms)):
        check_vent_invariants(f"multi_sphere_{i}", r_ms[i], rc_ms[i], v_ms[i], [], gravity=0.0, radius_m=v_ms[i]["R_m"])
    print(f"multi_sphere_ok: {len(v_ms)} spheres verified", flush=True)

    print("Passed all pressure discharge (vent) validation checks")
    if len(sys.argv) > 2 and sys.argv[2] != "--fine":
        out_csv = Path(sys.argv[2])
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
