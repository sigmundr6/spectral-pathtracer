"""Verify opt-in ambient air loading (added mass + quadratic normal drag) during rupture.

Run from checkout root:
    python tests/air.py EXE [output.csv] [--fine]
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


K_TR_TABLE = (
    1.500000, 1.499199, 1.496114, 1.487502, 1.471097, 1.445158, 1.408467, 1.360409,
    1.300998, 1.230851, 1.151127, 1.063440, 0.969754, 0.872258, 0.773249, 0.675004,
    0.579670, 0.489168, 0.405109, 0.328747, 0.260941, 0.202147, 0.152437, 0.111534,
    0.078860, 0.053607, 0.034805, 0.021395, 0.012306, 0.006514, 0.003097, 0.001273,
    0.000425, 0.000102, 0.000014, 0.000000, 0.000000,
)


def k_ax_closed(alpha):
    """Axial added-mass factor for a rigid thin spherical shell with opening alpha."""
    beta = max(0.0, min(math.pi, math.pi - alpha))
    if beta <= 0.0:
        return 0.0
    if beta >= math.pi:
        return 1.5
    if beta < 0.05:
        return 2.0 * (beta ** 3) / math.pi
    val = (
        1.5 * beta
        + 0.75 * math.sin(beta)
        - 0.75 * math.sin(2.0 * beta)
        - 0.25 * math.sin(3.0 * beta)
    ) / math.pi
    return max(0.0, min(1.5, val))


def k_tr_interp(alpha):
    """Catmull-Rom interpolation of transverse added-mass factor table."""
    step = math.pi / 36.0
    s = max(0.0, min(36.0, alpha / step))
    if s <= 0.0:
        return K_TR_TABLE[0]
    if s >= 36.0:
        return K_TR_TABLE[36]
    i = min(int(math.floor(s)), 35)
    t = s - i
    p1 = K_TR_TABLE[i]
    p2 = K_TR_TABLE[i + 1]
    m1 = (p2 - p1) if i == 0 else 0.5 * (p2 - K_TR_TABLE[i - 1])
    m2 = (p2 - p1) if i + 1 == 36 else 0.5 * (K_TR_TABLE[i + 2] - p1)
    t2 = t * t
    t3 = t2 * t
    val = (
        (2.0 * t3 - 3.0 * t2 + 1.0) * p1
        + (t3 - 2.0 * t2 + t) * m1
        + (-2.0 * t3 + 3.0 * t2) * p2
        + (t3 - t2) * m2
    )
    return max(0.0, min(1.5, val))


def spherical_shift(t_ms, ca, cd, opening=False):
    """Independent axial reference for a uniform, continuously retracting sphere.

    Integrate over cos(theta) in [-1, c] analytically. The moving cap
    contributes -M d(R f^2)/dt to the momentum. Use a scalar quadratic
    midpoint solve, independent of the triangle mesh or C++ tensor code.
    """
    radius, thickness, density = .015, 550e-9, 1.2
    mass = 4 * math.pi * radius**2 * RHO * thickness
    vol = 4 * math.pi * radius**3 / 3
    omega = math.sqrt(.06 / (RHO * thickness)) / radius
    dt = .2e-6
    x = impulse = 0.
    for i in range(round(t_ms * 1e-3 / dt)):
        theta = omega * (i + .5) * dt
        c = math.cos(theta)
        f = (1 - c) / 2
        if opening:
            added = density * vol * k_ax_closed(min(math.pi, max(0.0, theta)))
        else:
            added = density * ca * 2 * math.pi * radius**3 * (1 + c**3) / 3
        drag = density * cd * math.pi * radius**2 * (1 + c * abs(c)**3) / 4
        rhs = mass * radius * f * math.sin(theta) * omega + impulse
        inertia = mass + added
        u = 2 * rhs / (inertia + math.sqrt(inertia**2 + 2 * dt * drag * abs(rhs)))
        impulse -= dt * drag * abs(u) * u
        x += dt * u
    return x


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


def run_ok(name, expect_air=True, expect_droplets=False, expect_drops_log=False,
           save_img=False, scene="tests/comparison/bubble.dae", cam="tests/comparison/bubble.cam",
           res=(64, 64), spp=40, **params):
    env_overrides = {
        "CS184_FILM_DEFORM": "1",
        "CS184_FILM_RUPTURE": "1",
        "CS184_FILM_RECOIL": "1",
    }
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
    assert len(rc_recs) == len(r_recs) and len(r_recs) >= 1, f"{name} missing [Recoil]:\n{combined}"
    if expect_air:
        assert len(air_recs) == len(r_recs), f"{name} missing [Air]:\n{combined}"
    else:
        assert not air_recs, f"Expected no [Air] for {name}, got {air_recs}"
    return r_recs, d_recs, ev_recs, drop_recs, rc_recs, rc_ev_recs, air_recs, img


def expect_fail(name, **env_overrides):
    p, _ = run_raw(env_overrides, save_img=False, res=(32, 32), spp=40)
    assert p.returncode != 0, f"Expected failure for {name}, but command succeeded:\n{p.stdout}\n{p.stderr}"
    print(f"rejected_ok {name}: exit={p.returncode}", flush=True)


def check_combined_invariants(label, r_rec, rc_rec, air_rec, drop_recs, d_rec=None,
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
    assert math.isfinite(air_rec["mom_err_norm"])
    assert air_rec["mom_err_norm"] < 1e-7, f"{label}: air mom_err_norm={air_rec['mom_err_norm']}"

    # Drag dissipation checks: D dot U <= 0 and drag work <= 0.
    U = rc_rec["U"]
    D = air_rec["drag"]
    d_dot_u = v_dot(D, U)
    scale_du = max(1.0, v_norm(D) * v_norm(U))
    assert d_dot_u <= 1e-24 * scale_du, f"{label}: non-dissipative drag D.U={d_dot_u}"
    assert air_rec["drag_work_j"] <= 1e-24, f"{label}: positive drag work={air_rec['drag_work_j']}"

    # Independently check A*U against tensor entries.
    au_calc = (
        air_rec["A_xx"] * U[0] + air_rec["A_xy"] * U[1] + air_rec["A_xz"] * U[2],
        air_rec["A_xy"] * U[0] + air_rec["A_yy"] * U[1] + air_rec["A_yz"] * U[2],
        air_rec["A_xz"] * U[0] + air_rec["A_yz"] * U[1] + air_rec["A_zz"] * U[2],
    )
    assert v_norm(v_sub(au_calc, air_rec["AU"])) <= 1e-12 * max(M * v_char, 1e-30)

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
        mi = RHO * vol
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
    Q = rc_rec["Q"]
    Qdot = rc_rec["Qdot"]
    Q0 = rc_rec["Q0"]
    J = air_rec["J"]
    B = air_rec["B"]

    # Combined momentum: P_liq + A U = M g t + J
    target_P_comb = v_add(v_scale(g_vec, M * t_s), J)
    P_liq = v_add(v_add(Qdot, v_scale(U, m_att)), sum_mv)
    P_comb = v_add(P_liq, au_calc)
    p_err_ind = v_norm(v_sub(P_comb, target_P_comb)) / (M * v_char)
    assert p_err_ind < 1e-7, f"{label}: independent combined mom err={p_err_ind}"

    # First moment: F_liq = Q0 + 0.5 M g t^2 + B
    target_F = v_add(v_add(Q0, v_scale(g_vec, 0.5 * M * t_s * t_s)), B)
    total_F = v_add(v_add(Q, v_scale(X, m_att)), sum_mx)
    f_err_ind = v_norm(v_sub(total_F, target_F)) / (M * radius_m)
    assert f_err_ind < 1e-7, f"{label}: independent F err={f_err_ind}"

    # Liquid & surfactant conservation.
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
    expect_fail("perlin_model", CS184_FILM_MODEL="perlin", CS184_FILM_AIR="1")
    expect_fail("constant_model", CS184_FILM_MODEL="constant", CS184_FILM_AIR="1")
    expect_fail("no_recoil", CS184_FILM_DEFORM="1", CS184_FILM_RUPTURE="1", CS184_FILM_RECOIL="0", CS184_FILM_AIR="1")
    expect_fail("no_rupture", CS184_FILM_DEFORM="1", CS184_FILM_RUPTURE="0", CS184_FILM_RECOIL="1", CS184_FILM_AIR="1")
    expect_fail("no_deform", CS184_FILM_DEFORM="0", CS184_FILM_RUPTURE="1", CS184_FILM_RECOIL="1", CS184_FILM_AIR="1")
    expect_fail("with_shape", CS184_FILM_DEFORM="0", CS184_FILM_SHAPE="1", CS184_FILM_RUPTURE="1", CS184_FILM_RECOIL="1", CS184_FILM_AIR="1")
    expect_fail("bad_air_flag", **base_req, CS184_FILM_AIR="maybe")
    expect_fail("neg_density", **base_req, CS184_FILM_AIR="1", CS184_FILM_AIR_DENSITY="-0.1")
    expect_fail("big_density", **base_req, CS184_FILM_AIR="1", CS184_FILM_AIR_DENSITY="10.1")
    expect_fail("nan_density", **base_req, CS184_FILM_AIR="1", CS184_FILM_AIR_DENSITY="nan")
    expect_fail("neg_ca", **base_req, CS184_FILM_AIR="1", CS184_FILM_AIR_CA="-0.01")
    expect_fail("big_ca", **base_req, CS184_FILM_AIR="1", CS184_FILM_AIR_CA="5.1")
    expect_fail("neg_cd", **base_req, CS184_FILM_AIR="1", CS184_FILM_AIR_CD="-0.01")
    expect_fail("big_cd", **base_req, CS184_FILM_AIR="1", CS184_FILM_AIR_CD="5.1")
    expect_fail("inf_cd", **base_req, CS184_FILM_AIR="1", CS184_FILM_AIR_CD="inf")
    expect_fail("small_step", **base_req, CS184_FILM_AIR="1", CS184_FILM_AIR_STEP_US="1.5")
    expect_fail("big_step", **base_req, CS184_FILM_AIR="1", CS184_FILM_AIR_STEP_US="101")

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

    # 2. Disabled / zero-density / zero-coeff pixel and trajectory identity.
    _, _, _, _, rc_off, _, _, img_off = run_ok(
        "baseline_off", expect_air=False, save_img=True, RUPTURE_MS=1.8, **common_uniform
    )
    _, _, _, _, rc_exp0, _, _, img_exp0 = run_ok(
        "explicit_off", expect_air=False, save_img=True, AIR="0", RUPTURE_MS=1.8, **common_uniform
    )
    _, _, _, _, rc_zrho, _, a_zrho, img_zrho = run_ok(
        "zero_density", expect_air=True, save_img=True, AIR_DENSITY="0", RUPTURE_MS=1.8, **common_uniform
    )
    _, _, _, _, rc_zcoef, _, a_zcoef, img_zcoef = run_ok(
        "zero_coeffs", expect_air=True, save_img=True, AIR_CA="0", AIR_CD="0", RUPTURE_MS=1.8, **common_uniform
    )
    assert float(np.max(np.abs(img_off - img_exp0))) == 0.0
    assert float(np.max(np.abs(img_off - img_zrho))) == 0.0
    assert float(np.max(np.abs(img_off - img_zcoef))) == 0.0
    assert rc_off[0]["X"] == rc_exp0[0]["X"] == rc_zrho[0]["X"] == rc_zcoef[0]["X"]
    assert rc_off[0]["U"] == rc_exp0[0]["U"] == rc_zrho[0]["U"] == rc_zcoef[0]["U"]
    assert int(a_zrho[0]["active"]) == 0 and int(a_zrho[0]["steps"]) == 0
    assert int(a_zrho[0]["opening"]) == 1
    assert int(a_zcoef[0]["active"]) == 0 and int(a_zcoef[0]["steps"]) == 0
    assert int(a_zcoef[0]["opening"]) == 0
    print("identity_ok: off == explicit_0 == zero_density == zero_coeffs", flush=True)

    # 3. Zero time: intact tensor vs analytical limit Ca * rho * (4 pi R^3 / 3) * I.
    _, _, _, _, rc0, _, a0, _ = run_ok(
        "t0_intact", expect_air=True, RUPTURE_MS=0.0,
        AIR_DENSITY="1.2", AIR_CA="0.5", AIR_CD="1.0", **common_uniform
    )
    a_intact_exact = 0.5 * 1.2 * (4.0 * math.pi * (R ** 3) / 3.0)
    assert v_norm(rc0[0]["X"]) == 0.0 and v_norm(rc0[0]["U"]) == 0.0
    assert int(a0[0]["steps"]) == 0 and a0[0]["drag_work_j"] == 0.0
    assert v_norm(a0[0]["J"]) == 0.0 and v_norm(a0[0]["B"]) == 0.0
    for comp in ("A_xx", "A_yy", "A_zz"):
        rel = abs(a0[0][comp] - a_intact_exact) / a_intact_exact
        assert rel < 0.02, f"Intact {comp}={a0[0][comp]} vs exact={a_intact_exact} (rel={rel})"
    for offdiag in ("A_xy", "A_xz", "A_yz"):
        assert abs(a0[0][offdiag]) < 1e-3 * a_intact_exact
    print(f"intact_tensor_ok: A_diag~{a0[0]['A_zz']:.6e} exact={a_intact_exact:.6e}", flush=True)

    # 4. Primary comparison at 1.0, 1.8, 2.4 ms: liquid-only, added-only, drag-only, both.
    cases = [
        ("liquid", False, 0.0, 0.0),
        ("added", True, 0.5, 0.0),
        ("drag", True, 0.0, 1.0),
        ("both", True, 0.5, 1.0),
    ]
    times_ms = [1.0, 1.8, 2.4]
    print("\nPrimary comparison (R=15mm, h=550nm, g=0, no drops, +Z puncture):")
    print(f"{'t_ms':>5} {'case':>7} {'f':>7} {'Rf2_mm':>8} {'Xz_mm':>9} {'Uz_ms':>8} {'supp_%':>8} {'P_err':>9}")
    for t_ms in times_ms:
        x_liq = None
        f_ref = None
        m_ref = None
        for cname, air_on, ca, cd in cases:
            r_rec, _, _, _, rc_rec, _, air_rec, _ = run_ok(
                f"cmp_{t_ms}_{cname}",
                expect_air=air_on,
                RUPTURE_MS=t_ms,
                RUPTURE_X=0, RUPTURE_Y=0, RUPTURE_Z=1,
                AIR_DENSITY="1.2", AIR_CA=ca, AIR_CD=cd, AIR_STEP_US="25",
                **common_uniform,
            )
            r0, rc0_r = r_rec[0], rc_rec[0]
            f_area = r0["removed_area_m2"] / (4.0 * math.pi * R * R)
            rf2 = R * f_area * f_area
            xz = rc0_r["X"][2]
            uz = rc0_r["U"][2]
            # No spurious transverse motion.
            assert math.hypot(rc0_r["X"][0], rc0_r["X"][1]) < 0.02 * max(abs(xz), 1e-9)

            if cname == "liquid":
                x_liq = xz
                f_ref = f_area
                m_ref = rc0_r["total_mass_kg"]
                supp = 0.0
                p_err = rc0_r["mom_err_norm"]
            else:
                a_r = air_rec[0]
                check_combined_invariants(f"cmp_{t_ms}_{cname}", r0, rc0_r, a_r, [], gravity=0.0, radius_m=R)
                # Same aperture and liquid mass across cases.
                assert abs(f_area - f_ref) < 1e-12
                assert abs(rc0_r["total_mass_kg"] - m_ref) / m_ref < 1e-12
                # Positive coefficients reduce translation in this controlled regime.
                assert xz < x_liq, f"Expected suppression at t={t_ms}ms for {cname}: {xz} >= {x_liq}"
                supp = 100.0 * (1.0 - xz / x_liq)
                p_err = a_r["mom_err_norm"]

                # Independent spherical-cap tensor & force check.
                c = 1.0 - 2.0 * f_area
                if ca > 0.0:
                    azz_exact = 1.2 * ca * R * (2.0 * math.pi * R * R / 3.0) * (1.0 + c ** 3)
                    axx_exact = 1.2 * ca * (math.pi * R ** 3) * (2.0 / 3.0 + c - (c ** 3) / 3.0)
                    assert abs(a_r["A_zz"] - azz_exact) / azz_exact < 0.03, (
                        f"A_zz mismatch at t={t_ms}: got={a_r['A_zz']} exact={azz_exact}"
                    )
                    assert abs(a_r["A_xx"] - axx_exact) / axx_exact < 0.03, (
                        f"A_xx mismatch at t={t_ms}: got={a_r['A_xx']} exact={axx_exact}"
                    )
                if cd > 0.0:
                    int_abs_t3 = 0.25 * (1.0 + c ** 4) if c >= 0.0 else 0.25 * (1.0 - c ** 4)
                    dz_exact = -0.5 * 1.2 * cd * abs(uz) * uz * (2.0 * math.pi * R * R) * int_abs_t3
                    assert abs(a_r["drag"][2] - dz_exact) / max(abs(dz_exact), 1e-30) < 0.04, (
                        f"drag_z mismatch at t={t_ms}: got={a_r['drag'][2]} exact={dz_exact}"
                    )

            print(f"{t_ms:5.1f} {cname:>7} {f_area:7.4f} {rf2*1e3:8.4f} {xz*1e3:9.4f} {uz:8.4f} {supp:8.3f} {p_err:9.2e}")
            rows.append(dict(
                case=f"primary_{t_ms}_{cname}",
                time_ms=t_ms,
                model=cname,
                subdivision=common_uniform["DEFORM_SUBDIV"],
                continuum_m=spherical_shift(t_ms, ca, cd),
                f=f_area,
                Rf2_m=rf2,
                X_z_m=xz,
                U_z_ms=uz,
                suppression_pct=supp,
                mom_err_norm=p_err,
                steps=0 if cname == "liquid" else int(air_rec[0]["steps"]),
                drag_work_j=0.0 if cname == "liquid" else air_rec[0]["drag_work_j"],
            ))

    # 5. Reverse seed symmetry (-Z vs +Z).
    _, _, _, _, rc_pz, _, a_pz, _ = run_ok(
        "sym_pz", expect_air=True, RUPTURE_MS=1.8, RUPTURE_X=0, RUPTURE_Y=0, RUPTURE_Z=1,
        AIR_DENSITY="1.2", AIR_CA="0.5", AIR_CD="1.0", AIR_STEP_US="25", **common_uniform
    )
    _, _, _, _, rc_nz, _, a_nz, _ = run_ok(
        "sym_nz", expect_air=True, RUPTURE_MS=1.8, RUPTURE_X=0, RUPTURE_Y=0, RUPTURE_Z=-1,
        AIR_DENSITY="1.2", AIR_CA="0.5", AIR_CD="1.0", AIR_STEP_US="25", **common_uniform
    )
    assert rc_pz[0]["X"][2] > 0.0 and rc_nz[0]["X"][2] < 0.0
    assert abs(rc_pz[0]["X"][2] + rc_nz[0]["X"][2]) / abs(rc_pz[0]["X"][2]) < 0.05
    assert abs(rc_pz[0]["U"][2] + rc_nz[0]["U"][2]) / abs(rc_pz[0]["U"][2]) < 0.05
    print("reverse_seed_ok", flush=True)

    # 6. Time-step convergence check (halving dt: 50 -> 25 -> 12.5 us).
    conv_x = {}
    for dt_us in (50.0, 25.0, 12.5):
        _, _, _, _, rc_c, _, a_c, _ = run_ok(
            f"conv_{dt_us}", expect_air=True, RUPTURE_MS=1.8,
            RUPTURE_X=0, RUPTURE_Y=0, RUPTURE_Z=1,
            AIR_DENSITY="1.2", AIR_CA="0.5", AIR_CD="1.0", AIR_STEP_US=str(dt_us),
            **common_uniform,
        )
        conv_x[dt_us] = rc_c[0]["X"][2]
    d_coarse = abs(conv_x[50.0] - conv_x[25.0])
    d_fine = abs(conv_x[25.0] - conv_x[12.5])
    rel_fine = d_fine / max(abs(conv_x[12.5]), 1e-30)
    assert rel_fine < 1e-2, f"Air dt convergence too large: {conv_x} (rel_fine={rel_fine})"
    assert d_fine < d_coarse, f"Expected convergence when halving dt: {d_coarse} -> {d_fine}"
    print(f"dt_convergence_ok: d50_25={d_coarse:.3e} d25_12.5={d_fine:.3e} rel={rel_fine:.3e}", flush=True)

    # 7. Off-axis remeshed bubble with gravity and multiple shedding events.
    nu_params = dict(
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
        AIR_DENSITY="1.2",
        AIR_CA="0.5",
        AIR_CD="1.0",
        AIR_STEP_US="25",
    )
    r_nu, d_nu, ev_nu, dp_nu, rc_nu, rc_ev_nu, a_nu, img_nu = run_ok(
        "nonuni_air_t11", expect_air=True, expect_droplets=True, expect_drops_log=True,
        save_img=True, RUPTURE_MS=1.1, **nu_params
    )
    assert int(d_nu[0]["events"]) >= 2, f"Expected >=2 events, got {d_nu[0]['events']}"
    assert len(rc_ev_nu) == int(d_nu[0]["events"])
    check_combined_invariants("nonuni_air_t11", r_nu[0], rc_nu[0], a_nu[0], dp_nu, d_rec=d_nu[0], gravity=9.81, radius_m=R)

    first_b_ms = ev_nu[0]["time_ms"]
    r_at, d_at, _, dp_at, rc_at, _, a_at, _ = run_ok(
        "nonuni_air_at_birth", expect_air=True, expect_droplets=True, expect_drops_log=True,
        RUPTURE_MS=f"{first_b_ms:.5f}", **nu_params
    )
    check_combined_invariants("nonuni_air_at_birth", r_at[0], rc_at[0], a_at[0], dp_at, d_rec=d_at[0], gravity=9.81, radius_m=R)

    # Birth records must remain immutable at later queries.
    by_id_at = {int(dp["id"]): dp for dp in dp_at}
    by_id_11 = {int(dp["id"]): dp for dp in dp_nu}
    assert set(by_id_at.keys()).issubset(by_id_11.keys())
    for pid, p0 in by_id_at.items():
        p1 = by_id_11[pid]
        assert v_norm(v_sub(p0["x0"], p1["x0"])) < 1e-14, f"Birth x0 drifted for id={pid}"
        assert v_norm(v_sub(p0["v0"], p1["v0"])) < 1e-14, f"Birth v0 drifted for id={pid}"
    print(f"birth_persistence_ok: checked {len(by_id_at)} particles across t={first_b_ms:.3f}->1.1ms", flush=True)

    # Out-of-order repeatability.
    _, _, _, dp_ooo, rc_ooo, _, a_ooo, img_ooo = run_ok(
        "nonuni_air_t11_ooo", expect_air=True, expect_droplets=True, expect_drops_log=True,
        save_img=True, RUPTURE_MS=1.1, **nu_params
    )
    assert [int(x["id"]) for x in dp_ooo] == [int(x["id"]) for x in dp_nu]
    assert v_norm(v_sub(rc_ooo[0]["X"], rc_nu[0]["X"])) == 0.0
    assert a_ooo[0]["drag_work_j"] == a_nu[0]["drag_work_j"]
    assert float(np.max(np.abs(img_ooo - img_nu))) == 0.0
    print("repeatability_ooo_ok", flush=True)

    # 8. Opening-dependent added-mass model (CS184_FILM_AIR_CA unset).
    # The engine stores the radius in single precision (15 mm times 0.001f).
    r_engine = float(np.float32(15) * np.float32(0.001))
    rho_v = 1.2 * (4.0 * math.pi * (r_engine ** 3) / 3.0)
    a_full_exact = 1.5 * rho_v

    # 8a. Intact sphere (t = 0): isotropic 1.5 rho V tensor.
    _, _, _, _, rc_op0, _, a_op0, _ = run_ok(
        "opening_t0_intact", expect_air=True, RUPTURE_MS=0.0,
        AIR_DENSITY="1.2", AIR_CD="1.0", **common_uniform
    )
    a0_mesh = a_op0[0]["area_m2"]
    assert int(a_op0[0]["opening"]) == 1
    assert a_op0[0]["alpha_rad"] == 0.0
    assert a_op0[0]["ca"] == 0.0
    assert v_norm(rc_op0[0]["X"]) == 0.0 and v_norm(rc_op0[0]["U"]) == 0.0
    for comp in ("A_xx", "A_yy", "A_zz"):
        rel = abs(a_op0[0][comp] - a_full_exact) / a_full_exact
        assert rel < 1e-9, f"Opening intact {comp}={a_op0[0][comp]} vs exact={a_full_exact} (rel={rel})"
    for offdiag in ("A_xy", "A_xz", "A_yz"):
        assert abs(a_op0[0][offdiag]) < 1e-12 * a_full_exact, (
            f"Opening intact {offdiag}={a_op0[0][offdiag]} vs exact={a_full_exact}"
        )
    print(f"opening_intact_ok: A_diag~{a_op0[0]['A_zz']:.6e} exact={a_full_exact:.6e}", flush=True)

    # 8b. Uniform sphere (+Z) at 0.5, 1.0, 1.8, 2.4 ms: verify k_ax, A_zz, A_xx, A_yy.
    for t_ms in (0.5, 1.0, 1.8, 2.4):
        r_op, _, _, _, rc_op, _, a_op, _ = run_ok(
            f"opening_uniform_{t_ms}", expect_air=True,
            RUPTURE_MS=t_ms, RUPTURE_X=0, RUPTURE_Y=0, RUPTURE_Z=1,
            AIR_DENSITY="1.2", AIR_CD="1.0", AIR_STEP_US="25",
            **common_uniform,
        )
        ao = a_op[0]
        assert int(ao["opening"]) == 1
        assert ao["ca"] == 0.0
        check_combined_invariants(f"opening_uniform_{t_ms}", r_op[0], rc_op[0], ao, [], gravity=0.0, radius_m=R)
        f_area = min(1.0, max(0.0, 1.0 - ao["area_m2"] / a0_mesh))
        alpha_ref = math.acos(min(1.0, max(-1.0, 1.0 - 2.0 * f_area)))
        k_ax_ref = k_ax_closed(alpha_ref)
        k_tr_ref = k_tr_interp(alpha_ref)
        assert abs(ao["k_ax"] - k_ax_ref) < 1e-9, (
            f"t={t_ms} k_ax mismatch: got={ao['k_ax']} ref={k_ax_ref}"
        )
        assert abs(ao["A_zz"] - rho_v * k_ax_ref) / (rho_v * k_ax_ref) < 1e-3, (
            f"t={t_ms} A_zz mismatch: got={ao['A_zz']} ref={rho_v * k_ax_ref}"
        )
        assert abs(ao["A_xx"] - rho_v * k_tr_ref) / (rho_v * k_tr_ref) < 1e-3, (
            f"t={t_ms} A_xx mismatch: got={ao['A_xx']} ref={rho_v * k_tr_ref}"
        )
        assert abs(ao["A_yy"] - rho_v * k_tr_ref) / (rho_v * k_tr_ref) < 1e-3, (
            f"t={t_ms} A_yy mismatch: got={ao['A_yy']} ref={rho_v * k_tr_ref}"
        )
        print(
            f"opening_tensor_ok t={t_ms:.1f}ms alpha={alpha_ref:.4f} "
            f"k_ax={ao['k_ax']:.6f} k_tr={ao['k_tr']:.6f}",
            flush=True,
        )

    # 8c. Refined uniform sphere (subdiv=4, refine=3) vs generalized spherical_shift.
    refined_uniform = dict(common_uniform, DEFORM_SUBDIV=4, RUPTURE_REFINE=3)
    xz_op_18 = None
    for t_ms in (1.8, 2.4):
        r_ref, _, _, _, rc_ref, _, a_ref, _ = run_ok(
            f"opening_ref_{t_ms}", expect_air=True,
            RUPTURE_MS=t_ms, RUPTURE_X=0, RUPTURE_Y=0, RUPTURE_Z=1,
            AIR_DENSITY="1.2", AIR_CD="1.0", AIR_STEP_US="25",
            **refined_uniform,
        )
        assert int(a_ref[0]["opening"]) == 1
        x_meas = rc_ref[0]["X"][2]
        x_ref = spherical_shift(t_ms, 0.0, 1.0, opening=True)
        rel = abs(x_meas - x_ref) / abs(x_ref)
        assert rel < 0.05, f"Opening shift t={t_ms}ms: meas={x_meas} ref={x_ref} (rel={rel})"
        if t_ms == 1.8:
            xz_op_18 = x_meas
        print(f"opening_shift_ok t={t_ms:.1f}ms meas={x_meas*1e3:.4f}mm ref={x_ref*1e3:.4f}mm rel={rel:.4f}", flush=True)

    # 8d. Displacement at 1.8 ms is positive and smaller than constant Ca=0.5.
    _, _, _, _, rc_c05_18, _, _, _ = run_ok(
        "const_ca05_ref_1.8", expect_air=True,
        RUPTURE_MS=1.8, RUPTURE_X=0, RUPTURE_Y=0, RUPTURE_Z=1,
        AIR_DENSITY="1.2", AIR_CA="0.5", AIR_CD="1.0", AIR_STEP_US="25",
        **refined_uniform,
    )
    xz_c05_18 = rc_c05_18[0]["X"][2]
    assert xz_op_18 > 0.0 and xz_op_18 < xz_c05_18, (
        f"Expected 0 < X_opening < X_ca05 at 1.8ms: opening={xz_op_18} ca05={xz_c05_18}"
    )
    print(f"opening_smaller_ok: opening={xz_op_18*1e3:.4f}mm < ca05={xz_c05_18*1e3:.4f}mm", flush=True)

    # 8e. Reverse seed symmetry (+Z vs -Z) with AIR_CA unset.
    _, _, _, _, rc_op_pz, _, a_op_pz, _ = run_ok(
        "opening_sym_pz", expect_air=True, RUPTURE_MS=1.8, RUPTURE_X=0, RUPTURE_Y=0, RUPTURE_Z=1,
        AIR_DENSITY="1.2", AIR_CD="1.0", AIR_STEP_US="25", **common_uniform
    )
    _, _, _, _, rc_op_nz, _, a_op_nz, _ = run_ok(
        "opening_sym_nz", expect_air=True, RUPTURE_MS=1.8, RUPTURE_X=0, RUPTURE_Y=0, RUPTURE_Z=-1,
        AIR_DENSITY="1.2", AIR_CD="1.0", AIR_STEP_US="25", **common_uniform
    )
    assert int(a_op_pz[0]["opening"]) == 1 and int(a_op_nz[0]["opening"]) == 1
    assert rc_op_pz[0]["X"][2] > 0.0 and rc_op_nz[0]["X"][2] < 0.0
    assert abs(rc_op_pz[0]["X"][2] + rc_op_nz[0]["X"][2]) / abs(rc_op_pz[0]["X"][2]) < 0.05
    assert abs(rc_op_pz[0]["U"][2] + rc_op_nz[0]["U"][2]) / abs(rc_op_pz[0]["U"][2]) < 0.05
    print("opening_reverse_seed_ok", flush=True)

    # 8f. Nonuniform remeshed bubble with gravity and droplets, AIR_CA unset.
    nu_op_params = {k: v for k, v in nu_params.items() if k != "AIR_CA"}
    r_nuo, d_nuo, _, dp_nuo, rc_nuo, rc_ev_nuo, a_nuo, _ = run_ok(
        "nonuni_air_opening_t11", expect_air=True, expect_droplets=True, expect_drops_log=True,
        RUPTURE_MS=1.1, **nu_op_params
    )
    assert int(a_nuo[0]["opening"]) == 1
    assert a_nuo[0]["ca"] == 0.0
    assert int(d_nuo[0]["events"]) >= 2, f"Expected >=2 events, got {d_nuo[0]['events']}"
    assert len(rc_ev_nuo) == int(d_nuo[0]["events"])
    check_combined_invariants("nonuni_air_opening_t11", r_nuo[0], rc_nuo[0], a_nuo[0], dp_nuo, d_rec=d_nuo[0], gravity=9.81, radius_m=R)
    print("opening_nonuni_ok", flush=True)

    print("Passed all air loading validation checks")
    if len(sys.argv) > 2 and sys.argv[2] != "--fine":
        out_csv = Path(sys.argv[2])
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
