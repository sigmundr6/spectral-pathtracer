"""Verify opt-in per-bubble free-body translation recoil during rupture and droplet shedding.

Run from checkout root:
    python tests/recoil.py EXE [output.csv]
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


def run_ok(name, expect_recoil=True, expect_droplets=False, expect_drops_log=False,
           save_img=False, scene="tests/comparison/bubble.dae", cam="tests/comparison/bubble.cam",
           res=(64, 64), spp=40, explicit_recoil_off=False, **params):
    env_overrides = {"CS184_FILM_DEFORM": "1", "CS184_FILM_RUPTURE": "1"}
    if expect_recoil:
        env_overrides["CS184_FILM_RECOIL"] = "1"
    elif explicit_recoil_off:
        env_overrides["CS184_FILM_RECOIL"] = "0"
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
    if not expect_recoil:
        assert not rc_recs, f"Expected no [Recoil] for {name}, got {rc_recs}"
        assert not rc_ev_recs, f"Expected no [RecoilEvent] for {name}, got {rc_ev_recs}"
    else:
        assert len(rc_recs) == len(r_recs) and len(r_recs) >= 1, f"{name} missing [Recoil]:\n{combined}"
        for rc in rc_recs:
            rows.append(dict(case=name, **rc))
        print(
            f"{name} t={rc_recs[0]['time_s']*1e3:.4f}ms "
            f"X={rc_recs[0]['X']} "
            f"F_err={rc_recs[0]['F_err_norm']:.3e} "
            f"P_err={rc_recs[0]['mom_err_norm']:.3e}",
            flush=True,
        )
    return r_recs, d_recs, ev_recs, drop_recs, rc_recs, rc_ev_recs, img


def expect_fail(name, **env_overrides):
    p, _ = run_raw(env_overrides, save_img=False, res=(32, 32), spp=40)
    assert p.returncode != 0, f"Expected failure for {name}, but command succeeded:\n{p.stdout}\n{p.stderr}"
    print(f"rejected_ok {name}: exit={p.returncode}", flush=True)


def check_recoil_invariants(label, r_rec, rc_rec, drop_recs, d_rec=None, gravity=0.0, radius_m=0.015):
    t_s = rc_rec["time_s"]
    M = rc_rec["total_mass_kg"]
    R = radius_m
    v_char = rc_rec["v_char_ms"]
    assert M > 0.0 and math.isfinite(M)
    assert v_char > 0.0 and math.isfinite(v_char)
    assert rc_rec["attached_mass_kg"] > 0.0

    # Check reported residuals are finite and below 1e-7.
    for key in ("F_err_norm", "mom_err_norm", "F_err_abs", "mom_err_abs"):
        assert math.isfinite(rc_rec[key]), f"{label}: non-finite {key}"
    assert rc_rec["F_err_norm"] < 1e-7, f"{label}: F_err_norm={rc_rec['F_err_norm']}"
    assert rc_rec["mom_err_norm"] < 1e-7, f"{label}: mom_err_norm={rc_rec['mom_err_norm']}"

    # Independently recompute detached mass, first moment, and momentum from logged radii & trajectories.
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
        u = t_s - dp["birth_s"]
        assert u >= -1e-12, f"{label}: negative particle age {u}"
        u = max(0.0, u)
        x_pred = v_add(v_add(dp["x0"], v_scale(dp["v0"], u)), v_scale(g_vec, 0.5 * u * u))
        v_pred = v_add(dp["v0"], v_scale(g_vec, u))
        assert v_norm(v_sub(dp["x"], x_pred)) < 1e-12, f"{label}: ballistic x mismatch"
        assert v_norm(v_sub(dp["v"], v_pred)) < 1e-11, f"{label}: ballistic v mismatch"
        sum_m += mi
        sum_mx = v_add(sum_mx, v_scale(x_pred, mi))
        sum_mv = v_add(sum_mv, v_scale(v_pred, mi))
        sum_vol_radii += vol
        sum_soap += dp["soap"]

    # Check detached mass and moments match [Recoil].
    assert abs(sum_m - rc_rec["detached_mass_kg"]) / max(M, 1e-30) < 1e-12
    assert abs((rc_rec["attached_mass_kg"] + sum_m) - M) / M < 1e-12

    m_att = rc_rec["attached_mass_kg"]
    X = rc_rec["X"]
    U = rc_rec["U"]
    Q = rc_rec["Q"]
    Qdot = rc_rec["Qdot"]
    Q0 = rc_rec["Q0"]

    target_F = v_add(Q0, v_scale(g_vec, 0.5 * M * t_s * t_s))
    target_P = v_scale(g_vec, M * t_s)
    total_F = v_add(v_add(Q, v_scale(X, m_att)), sum_mx)
    total_P = v_add(v_add(Qdot, v_scale(U, m_att)), sum_mv)

    f_err_ind = v_norm(v_sub(total_F, target_F)) / (M * R)
    p_err_ind = v_norm(v_sub(total_P, target_P)) / (M * v_char)
    assert f_err_ind < 1e-7, f"{label}: independent F_err_norm={f_err_ind}"
    assert p_err_ind < 1e-7, f"{label}: independent mom_err_norm={p_err_ind}"

    # Check liquid and surfactant conservation < 1e-8.
    init_v = r_rec["init_vol_m3"]
    ret_v = r_rec["retained_vol_m3"]
    rem_v = r_rec["rim_vol_m3"]
    liq_err = abs((ret_v + rem_v + sum_vol_radii) - init_v) / init_v
    assert liq_err < 1e-8, f"{label}: liquid_err={liq_err}"

    init_s = r_rec["init_soap"]
    ret_s = r_rec["retained_soap"]
    rem_s = r_rec["rim_soap"]
    soap_err = abs((ret_s + rem_s + sum_soap) - init_s) / init_s
    assert soap_err < 1e-8, f"{label}: soap_err={soap_err}"

    if d_rec is not None:
        assert abs(d_rec["liquid_err"]) < 1e-8
        assert abs(d_rec["soap_err"]) < 1e-8


def main():
    # 1. Reject invalid flags, wrong modes, and recoil without rupture/deform.
    expect_fail("perlin_model", CS184_FILM_MODEL="perlin", CS184_FILM_RECOIL="1")
    expect_fail("constant_model", CS184_FILM_MODEL="constant", CS184_FILM_RECOIL="1")
    expect_fail("no_deform", CS184_FILM_DEFORM="0", CS184_FILM_RUPTURE="1", CS184_FILM_RECOIL="1")
    expect_fail("no_rupture", CS184_FILM_DEFORM="1", CS184_FILM_RUPTURE="0", CS184_FILM_RECOIL="1")
    expect_fail("with_shape", CS184_FILM_DEFORM="0", CS184_FILM_SHAPE="1", CS184_FILM_RUPTURE="1", CS184_FILM_RECOIL="1")
    expect_fail("bad_flag", CS184_FILM_DEFORM="1", CS184_FILM_RUPTURE="1", CS184_FILM_RECOIL="maybe")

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

    # 2. Default-off vs explicit-off and zero-time image identity.
    _, _, _, _, _, _, img_def = run_ok("def_off_t0", expect_recoil=False, save_img=True, RUPTURE_MS=0.0, **common_uniform)
    _, _, _, _, _, _, img_exp = run_ok("exp_off_t0", expect_recoil=False, explicit_recoil_off=True, save_img=True, RUPTURE_MS=0.0, **common_uniform)
    _, _, _, _, rc0, _, img_on0 = run_ok("on_t0", expect_recoil=True, save_img=True, RUPTURE_MS=0.0, **common_uniform)
    assert float(np.max(np.abs(img_def - img_exp))) == 0.0, "Default-off must match explicit off"
    assert float(np.max(np.abs(img_on0 - img_def))) == 0.0, "Zero-time recoil must match disabled"
    assert v_norm(rc0[0]["X"]) == 0.0 and v_norm(rc0[0]["U"]) == 0.0
    print("image_identity_ok: default_off == explicit_off == on_t0", flush=True)

    # Positive-time image must change with fixed camera (lateral rupture).
    vis_params = dict(
        SECONDS=0.0,
        DEFORM_AMP=0.0,
        DEFORM_SUBDIV=3,
        DEFORM_REMESH_ITERS=0,
        VARIATION=0.0,
        NM=950.0,
        TENSION=0.03,
        RADIUS_MM=15.0,
        RUPTURE_X=1.0,
        RUPTURE_Y=0.0,
        RUPTURE_Z=0.0,
        RUPTURE_MS=2.0,
    )
    _, _, _, _, _, _, img_lock = run_ok(
        "vis_locked", expect_recoil=False, save_img=True,
        cam="tests/comparison/deform.cam", res=(128, 128), spp=40, **vis_params
    )
    _, _, _, _, rc_free, _, img_free = run_ok(
        "vis_free", expect_recoil=True, save_img=True,
        cam="tests/comparison/deform.cam", res=(128, 128), spp=40, **vis_params
    )
    assert v_norm(rc_free[0]["X"]) > 1e-4
    vis_diff = float(np.mean(np.abs(img_free - img_lock)))
    assert vis_diff > 0.005, f"Expected visible image shift from recoil, got {vis_diff}"
    print(f"positive_time_image_diff_ok: mean_diff={vis_diff:.4f} |X|={v_norm(rc_free[0]['X'])*1e3:.3f}mm", flush=True)

    # 3. Uniform undeformed sphere, g=0, drops off, +Z and -Z seeds + analytic R*f^2 limit on subdiv 4.
    R = 0.015
    subdiv4 = dict(common_uniform, DEFORM_SUBDIV=4, RUPTURE_MS=1.8)
    r_pz, _, _, _, rc_pz, _, _ = run_ok("uni_plus_z", expect_droplets=False, RUPTURE_X=0, RUPTURE_Y=0, RUPTURE_Z=1, **subdiv4)
    r_nz, _, _, _, rc_nz, _, _ = run_ok("uni_minus_z", expect_droplets=False, RUPTURE_X=0, RUPTURE_Y=0, RUPTURE_Z=-1, **subdiv4)
    check_recoil_invariants("uni_plus_z", r_pz[0], rc_pz[0], [], gravity=0.0, radius_m=R)
    check_recoil_invariants("uni_minus_z", r_nz[0], rc_nz[0], [], gravity=0.0, radius_m=R)

    X_pz = rc_pz[0]["X"]
    X_nz = rc_nz[0]["X"]
    assert X_pz[2] > 1e-4 and X_nz[2] < -1e-4, f"Expected reversed sign: {X_pz} vs {X_nz}"
    assert math.hypot(X_pz[0], X_pz[1]) < 0.02 * abs(X_pz[2]), f"Transverse error too large: {X_pz}"
    assert math.hypot(X_nz[0], X_nz[1]) < 0.02 * abs(X_nz[2]), f"Transverse error too large: {X_nz}"
    assert abs(X_pz[2] + X_nz[2]) / abs(X_pz[2]) < 0.05

    f_area = r_pz[0]["removed_area_m2"] / (4.0 * math.pi * R * R)
    x_analytic = R * f_area * f_area
    rel_analytic = abs(X_pz[2] - x_analytic) / x_analytic
    assert rel_analytic < 0.05, f"Analytic R*f^2 mismatch: got={X_pz[2]} expected={x_analytic} rel={rel_analytic}"
    print(f"analytic_cap_ok: f={f_area:.4f} Xz={X_pz[2]:.6e} Rf2={x_analytic:.6e} rel={rel_analytic:.4f}", flush=True)

    # 4. Zero fraction and pre-first-emission support.
    r_zf, d_zf, _, dp_zf, rc_zf, _, _ = run_ok(
        "zero_frac", expect_droplets=True, expect_drops_log=True,
        DROP_FRACTION=0.0, RUPTURE_MS=1.0, **common_uniform
    )
    assert len(dp_zf) == 0
    check_recoil_invariants("zero_frac", r_zf[0], rc_zf[0], [], d_rec=d_zf[0], gravity=0.0, radius_m=R)

    r_pre0, d_pre0, _, dp_pre0, rc_pre0, _, _ = run_ok(
        "pre_emit", expect_droplets=True, expect_drops_log=True,
        DROP_FRACTION=0.12, RUPTURE_MS=0.3, **common_uniform
    )
    assert len(dp_pre0) == 0
    check_recoil_invariants("pre_emit", r_pre0[0], rc_pre0[0], [], d_rec=d_pre0[0], gravity=0.0, radius_m=R)

    # 5. Compare U against finite difference of rendered X at neighboring times away from births.
    t_mid_ms = 1.5
    dt_fd_ms = 0.01
    _, _, _, _, rc_m, _, _ = run_ok("fd_minus", expect_droplets=False, RUPTURE_MS=f"{t_mid_ms - dt_fd_ms:.5f}", **common_uniform)
    _, _, _, _, rc_0, _, _ = run_ok("fd_center", expect_droplets=False, RUPTURE_MS=f"{t_mid_ms:.5f}", **common_uniform)
    _, _, _, _, rc_p, _, _ = run_ok("fd_plus", expect_droplets=False, RUPTURE_MS=f"{t_mid_ms + dt_fd_ms:.5f}", **common_uniform)
    u_fd = v_scale(v_sub(rc_p[0]["X"], rc_m[0]["X"]), 1.0 / (2.0 * dt_fd_ms * 1e-3))
    u_rep = rc_0[0]["U"]
    u_fd_err = v_norm(v_sub(u_fd, u_rep)) / max(v_norm(u_rep), 1e-12)
    assert u_fd_err < 0.02, f"U vs finite-diff dX/dt mismatch: u_rep={u_rep} u_fd={u_fd} rel={u_fd_err}"
    print(f"u_fd_ok: u_rep={u_rep[2]:.6f} u_fd={u_fd[2]:.6f} rel={u_fd_err:.4e}", flush=True)

    # 6. Nonuniform off-axis case with >=2 events under gravity: before, at, and after emission.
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
    )
    r_nu, d_nu, ev_nu, dp_nu, rc_nu, rc_ev_nu, img_nu = run_ok(
        "nonuni_g_t11", expect_droplets=True, expect_drops_log=True, save_img=True,
        RUPTURE_MS=1.1, **nu_params
    )
    assert int(d_nu[0]["events"]) >= 2, f"Expected >=2 events, got {d_nu[0]['events']}"
    assert len(rc_ev_nu) == int(d_nu[0]["events"])
    check_recoil_invariants("nonuni_g_t11", r_nu[0], rc_nu[0], dp_nu, d_rec=d_nu[0], gravity=9.81, radius_m=R)

    first_b_ms = ev_nu[0]["time_ms"]
    r_bf, d_bf, _, dp_bf, rc_bf, _, _ = run_ok(
        "nonuni_before_birth", expect_droplets=True, expect_drops_log=True,
        RUPTURE_MS=f"{first_b_ms - 0.01:.5f}", **nu_params
    )
    r_at, d_at, _, dp_at, rc_at, rc_ev_at, _ = run_ok(
        "nonuni_at_birth", expect_droplets=True, expect_drops_log=True,
        RUPTURE_MS=f"{first_b_ms:.5f}", **nu_params
    )
    r_af, d_af, _, dp_af, rc_af, _, _ = run_ok(
        "nonuni_after_birth", expect_droplets=True, expect_drops_log=True,
        RUPTURE_MS=f"{first_b_ms + 0.01:.5f}", **nu_params
    )
    assert len(dp_bf) == 0 and len(dp_at) > 0 and len(dp_af) == len(dp_at)
    check_recoil_invariants("nonuni_before_birth", r_bf[0], rc_bf[0], dp_bf, d_rec=d_bf[0], gravity=9.81, radius_m=R)
    check_recoil_invariants("nonuni_at_birth", r_at[0], rc_at[0], dp_at, d_rec=d_at[0], gravity=9.81, radius_m=R)
    check_recoil_invariants("nonuni_after_birth", r_af[0], rc_af[0], dp_af, d_rec=d_af[0], gravity=9.81, radius_m=R)

    # Prior birth states must persist identically at later times!
    by_id_at = {int(dp["id"]): dp for dp in dp_at}
    by_id_11 = {int(dp["id"]): dp for dp in dp_nu}
    assert set(by_id_at.keys()).issubset(by_id_11.keys())
    for pid, p0 in by_id_at.items():
        p1 = by_id_11[pid]
        assert v_norm(v_sub(p0["x0"], p1["x0"])) < 1e-14, f"Birth x0 drifted for id={pid}"
        assert v_norm(v_sub(p0["v0"], p1["v0"])) < 1e-14, f"Birth v0 drifted for id={pid}"
    print(f"birth_persistence_ok: checked {len(by_id_at)} particles across t={first_b_ms:.3f}->1.1ms", flush=True)

    # 7. Repeatability out of order.
    _, _, _, dp_ooo, rc_ooo, _, img_ooo = run_ok(
        "nonuni_g_t11_ooo", expect_droplets=True, expect_drops_log=True, save_img=True,
        RUPTURE_MS=1.1, **nu_params
    )
    assert [int(x["id"]) for x in dp_ooo] == [int(x["id"]) for x in dp_nu]
    assert v_norm(v_sub(rc_ooo[0]["X"], rc_nu[0]["X"])) == 0.0
    assert float(np.max(np.abs(img_ooo - img_nu))) == 0.0
    print("repeatability_ooo_ok", flush=True)

    # 8. Multi-bubble scene with independent centers (CBbubbles.dae has 4 bubbles).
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
        GRAVITY=9.81,
    )
    r_multi, d_multi, _, dp_multi, rc_multi, _, _ = run_ok(
        "multi_bubble",
        expect_droplets=True,
        expect_drops_log=True,
        scene="dae/sky/CBbubbles.dae",
        cam="tests/comparison/original.cset",
        res=(64, 48),
        spp=40,
        **multi_params,
    )
    assert len(rc_multi) == 4, f"Expected 4 spheres, got {len(rc_multi)}"
    for i in range(4):
        drops_i = [dp for dp in dp_multi if int(dp["sphere"]) == i]
        r_i = r_multi[i]
        vol_tot = r_i["init_vol_m3"]
        # Infer physical radius from sphere volume or [Rupture] radius_mm.
        rad_i = r_i["radius_mm"] * 1e-3
        check_recoil_invariants(f"multi_sphere_{i}", r_i, rc_multi[i], drops_i, d_rec=d_multi[i], gravity=9.81, radius_m=rad_i)
    print("multi_bubble_ok: 4 independent spheres verified", flush=True)

    # With zero pre-time, changing gravity only translates the entire solution
    # by free fall. Even newborn drops must inherit all earlier acceleration.
    runs = []
    for g in (0.0, 9.81):
        _, _, _, particles, rc, _, _ = run_ok(
            f"free_fall_{g}", expect_droplets=True, expect_drops_log=True,
            **dict(nu_params, SECONDS=0.0, GRAVITY=g, RUPTURE_MS=1.8))
        runs.append((rc[0], {p["id"]: p for p in particles}))
    (r0, p0), (rg, pg) = runs
    assert p0 and p0.keys() == pg.keys()
    def check_fall(a, b, pos, vel, t):
        dx = (0, -0.5 * 9.81 * t**2, 0)
        dv = (0, -9.81 * t, 0)
        assert v_norm(v_sub(b[pos], v_add(a[pos], dx))) < 1e-12
        assert v_norm(v_sub(b[vel], v_add(a[vel], dv))) < 1e-11
    check_fall(r0, rg, "X", "U", .0018)
    for key, p in p0.items():
        check_fall(p, pg[key], "x", "v", .0018)
        check_fall(p, pg[key], "x0", "v0", p["birth_s"])
    print("Passed all recoil validation checks")
    if len(sys.argv) > 2:
        out_csv = Path(sys.argv[2])
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
