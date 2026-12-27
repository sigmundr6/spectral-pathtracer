"""Measurement study script for early venting error, gas inertia, and resolution estimates.

Run from checkout root:
    python tests/comparison/vent_study.py EXE OUT_DIR
"""
from concurrent.futures import ThreadPoolExecutor
import csv
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

RHO_LIQ = 1000.0
RHO_GAS = 1.2
P_ATM = 101325.0
GAMMA = 1.4
SIGMA = 0.03
H_FILM = 550e-9
RADIUS = 0.015
CD_DEFAULT = 0.65

VOLUME = (4.0 / 3.0) * math.pi * RADIUS ** 3
Q0 = 4.0 * SIGMA / RADIUS
U_TC = math.sqrt((2.0 * SIGMA) / (RHO_LIQ * H_FILM))
OMEGA_TC = U_TC / RADIUS
C_SOUND = math.sqrt((GAMMA * P_ATM) / RHO_GAS)
HEX_FACTOR = (3.0 * math.sqrt(3.0)) / (2.0 * math.pi)
M_LIQ = 4.0 * math.pi * (RADIUS ** 2) * RHO_LIQ * H_FILM

SCENE = "tests/comparison/bubble.dae"
CAM = "tests/comparison/bubble.cam"


def base_env():
    return {k: v for k, v in os.environ.items() if not k.startswith("CS184_")}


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


def run_renderer(exe, env_overrides, res=(48, 48), spp=40):
    env = base_env()
    env.update(
        CS184_RENDERER="spectral",
        CS184_FILM_MODEL="inertial",
        CS184_FILM_SPIN="0",
        CS184_FILM_GRAVITY="0",
        CS184_FILM_EVAP_NM_S="0",
        CS184_FILM_GRID="16",
        CS184_FILM_SECONDS="0",
        CS184_FILM_DEFORM="1",
        CS184_FILM_DEFORM_AMP="0",
        CS184_FILM_DEFORM_REMESH_ITERS="0",
        CS184_FILM_VARIATION="0",
        CS184_FILM_NM="550",
        CS184_FILM_TENSION="0.03",
        CS184_FILM_RADIUS_MM="15",
        CS184_FILM_RUPTURE="1",
        CS184_FILM_RUPTURE_X="0",
        CS184_FILM_RUPTURE_Y="0",
        CS184_FILM_RUPTURE_Z="1",
        CS184_FILM_RECOIL="1",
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
    if p.returncode != 0 or "ms tracing" not in (p.stdout + p.stderr):
        raise RuntimeError(f"Renderer failed for {env_overrides}:\n{p.stdout}\n{p.stderr}")
    return p.stdout


def write_csv(path, rows):
    if not rows:
        return
    fieldnames = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def quasi_steady_ref(t_ms, area_scale=1.0, cd=CD_DEFAULT, dt=0.1e-6):
    """Continuous quasi-steady orifice discharge model (positive H magnitude)."""
    y = math.sqrt(Q0)
    H = 0.0
    sqrt2rho = math.sqrt(2.0 * RHO_GAS)
    t_dep = None
    n_steps = int(round((t_ms * 1e-3) / dt))
    for i in range(n_steps):
        t_mid = (i + 0.5) * dt
        s = math.sin(OMEGA_TC * t_mid)
        A = area_scale * math.pi * (RADIUS ** 2) * s * s
        if y > 0.0:
            k = (GAMMA * P_ATM * cd * A) / (VOLUME * sqrt2rho)
            h = min(dt, y / k) if k > 0.0 else dt
            y_end = max(0.0, y - k * dt)
            H += A * (y * y * h - y * k * h * h + k * k * h * h * h / 3.0)
            y = y_end
            if y == 0.0 and t_dep is None:
                t_dep = i * dt + h
    return y * y, -H, t_dep


def solve_gas_inertia(t_end_s, sample_times_s, k_len, cd, radiation, dt=0.5e-6):
    """RK4 solver for orifice gas inertia model: state (q, m=l*u, H)."""
    t0 = 1e-7
    q = Q0
    m = (Q0 * t0) / RHO_GAS
    H = 0.0
    t = t0

    def rhs(tt, qq, mm):
        a = RADIUS * math.sin(OMEGA_TC * tt)
        A = math.pi * a * a
        l = k_len * a
        u = mm / l if l > 0.0 else 0.0
        Q = u * A
        dq = -(GAMMA * P_ATM / VOLUME) * Q
        r = 0.0
        if radiation and l > 0.0:
            omega_h2 = (GAMMA * P_ATM * A) / (RHO_GAS * VOLUME * l)
            r = (omega_h2 * Q) / (4.0 * math.pi * C_SOUND)
        dm = qq / RHO_GAS - (u * abs(u)) / (2.0 * cd * cd) - r
        dH = qq * A
        return dq, dm, dH

    targets = sorted(sample_times_s)
    t_idx = 0
    samples = {}
    q_min = q
    q_max = q
    H_peak_abs = abs(H)
    H_peak_signed = H

    while t < t_end_s - 1e-15:
        step = min(dt, t_end_s - t)
        if t_idx < len(targets) and t + step > targets[t_idx]:
            step = targets[t_idx] - t
        k1 = rhs(t, q, m)
        k2 = rhs(t + 0.5 * step, q + 0.5 * step * k1[0], m + 0.5 * step * k1[1])
        k3 = rhs(t + 0.5 * step, q + 0.5 * step * k2[0], m + 0.5 * step * k2[1])
        k4 = rhs(t + step, q + step * k3[0], m + step * k3[1])
        q += (step / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
        m += (step / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
        H += (step / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])
        t += step

        if q < q_min:
            q_min = q
        if q > q_max:
            q_max = q
        if abs(H) > H_peak_abs:
            H_peak_abs = abs(H)
            H_peak_signed = H

        if t_idx < len(targets) and abs(t - targets[t_idx]) <= 1e-15:
            a_now = RADIUS * math.sin(OMEGA_TC * t)
            samples[targets[t_idx]] = (q, -H, a_now / RADIUS)
            t_idx += 1

    return samples, q_min, q_max, -H_peak_signed


def solve_quasi_steady_algebraic(t_end_s, dt=0.5e-6):
    """Drop dm/dt and r=0: solve u algebraically from u|u|/(2 Cd^2) = q/rho."""
    q = Q0
    H = 0.0
    t = 0.0
    while t < t_end_s - 1e-15:
        step = min(dt, t_end_s - t)

        def rhs(tt, qq):
            a = RADIUS * math.sin(OMEGA_TC * tt)
            A = math.pi * a * a
            sgn = 1.0 if qq >= 0.0 else -1.0
            u = sgn * CD_DEFAULT * math.sqrt((2.0 * abs(qq)) / RHO_GAS)
            Q = u * A
            return -(GAMMA * P_ATM / VOLUME) * Q, qq * A

        k1 = rhs(t, q)
        k2 = rhs(t + 0.5 * step, q + 0.5 * step * k1[0])
        k3 = rhs(t + 0.5 * step, q + 0.5 * step * k2[0])
        k4 = rhs(t + step, q + step * k3[0])
        q += (step / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
        H += (step / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
        t += step
    return q, -H


def main():
    if len(sys.argv) < 3:
        raise SystemExit("Usage: python tests/comparison/vent_study.py EXE OUT_DIR")
    exe = Path(sys.argv[1]).resolve()
    out_dir = Path(sys.argv[2]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Precompute continuous references for B1.
    b1_times = [0.05, 0.10, 0.15, 0.19, 0.30, 0.60]
    ref_circ = {}
    ref_hex = {}
    for t_ms in b1_times:
        qc, hc, _ = quasi_steady_ref(t_ms, area_scale=1.0)
        qh, hh, _ = quasi_steady_ref(t_ms, area_scale=HEX_FACTOR)
        ref_circ[t_ms] = (qc, hc)
        ref_hex[t_ms] = (qh, hh)

    # Queue renderer jobs for B1, B2, and B5 (at most 3 processes at once).
    b1_specs = []
    for subdiv, levels in ((3, (0, 1, 2, 3, 4)), (4, (0, 2))):
        for lv in levels:
            for t_ms in b1_times:
                b1_specs.append((subdiv, lv, t_ms, 2.0))
                if t_ms == 0.10:
                    b1_specs.append((subdiv, lv, t_ms, 10.0))

    b2_times = [0.4, 1.0, 1.8, 2.4]
    b2_cases = [
        ("liquid", 0, 0),
        ("vent", 1, 0),
        ("air", 0, 1),
        ("air+vent", 1, 1),
    ]
    b2_specs = []
    for lv in (0, 3):
        for t_ms in b2_times:
            for cname, v_on, a_on in b2_cases:
                b2_specs.append((lv, t_ms, cname, v_on, a_on))

    def job_b1(spec):
        subdiv, lv, t_ms, step_us = spec
        env = dict(
            CS184_FILM_DEFORM_SUBDIV=subdiv,
            CS184_FILM_RUPTURE_REFINE=lv,
            CS184_FILM_RUPTURE_MS=t_ms,
            CS184_FILM_VENT=1,
            CS184_FILM_VENT_CD=CD_DEFAULT,
            CS184_FILM_VENT_SCALE=1.0,
            CS184_FILM_VENT_STEP_US=step_us,
        )
        return spec, run_renderer(exe, env)

    def job_b2(spec):
        lv, t_ms, cname, v_on, a_on = spec
        env = dict(
            CS184_FILM_DEFORM_SUBDIV=3,
            CS184_FILM_RUPTURE_REFINE=lv,
            CS184_FILM_RUPTURE_MS=t_ms,
            CS184_FILM_VENT=v_on,
            CS184_FILM_VENT_CD=CD_DEFAULT,
            CS184_FILM_VENT_SCALE=1.0,
            CS184_FILM_VENT_STEP_US=10.0,
            CS184_FILM_AIR=a_on,
            CS184_FILM_AIR_DENSITY=1.2,
            CS184_FILM_AIR_CA=0.5,
            CS184_FILM_AIR_CD=1.0,
            CS184_FILM_AIR_STEP_US=10.0,
        )
        return spec, run_renderer(exe, env)

    def job_b5():
        env = dict(
            CS184_FILM_DEFORM_SUBDIV=3,
            CS184_FILM_RUPTURE_REFINE=0,
            CS184_FILM_RUPTURE_MS=1.8,
            CS184_FILM_DROPLETS=1,
            CS184_FILM_DROP_FRACTION=0.12,
            CS184_FILM_DROP_SEED=1,
            CS184_FILM_DROP_LOG=1,
            CS184_FILM_DROP_DRAG=1,
            CS184_FILM_DROP_DRAG_SCALE=1.0,
            CS184_FILM_AIR=1,
            CS184_FILM_AIR_DENSITY=1.2,
            CS184_FILM_AIR_CA=0.5,
            CS184_FILM_AIR_CD=1.0,
            CS184_FILM_AIR_STEP_US=10.0,
        )
        return run_renderer(exe, env)

    with ThreadPoolExecutor(max_workers=3) as pool:
        f_b1 = [pool.submit(job_b1, s) for s in b1_specs]
        f_b2 = [pool.submit(job_b2, s) for s in b2_specs]
        f_b5 = pool.submit(job_b5)

        b1_results = [f.result() for f in f_b1]
        b2_results = [f.result() for f in f_b2]
        b5_stdout = f_b5.result()

    # B1. Aperture and impulse table.
    print("=== B1: Aperture and Impulse ===")
    print(f"A_ref = pi R^2 sin^2(U t / R), A_cap = 2 pi R^2 (1 - cos(U t / R)), U = {U_TC:.6f} m/s")
    print(f"{'sub':>3} {'ref':>3} {'t_ms':>5} {'dt_us':>5} {'A/A_ref':>8} {'Ar/Acap':>8} {'q_Pa':>8} {'Hz_Ns':>12} {'e_circ':>8} {'e_hex':>8}")
    b1_rows = []
    for (subdiv, lv, t_ms, step_us), out in b1_results:
        r = parse_tag(out, "[Rupture]")[0]
        v = parse_tag(out, "[Vent]")[0]
        theta = OMEGA_TC * t_ms * 1e-3
        a_ref = math.pi * (RADIUS ** 2) * (math.sin(theta) ** 2)
        a_cap = 2.0 * math.pi * (RADIUS ** 2) * (1.0 - math.cos(theta))
        a_ratio = v["area_m2"] / a_ref
        cap_ratio = r["removed_area_m2"] / a_cap
        hz = v["H"][2]
        _, h_c = ref_circ[t_ms]
        _, h_h = ref_hex[t_ms]
        e_circ = (hz - h_c) / abs(h_c)
        e_hex = (hz - h_h) / abs(h_h)
        print(
            f"{subdiv:3d} {lv:3d} {t_ms:5.2f} {step_us:5.1f} {a_ratio:8.5f} {cap_ratio:8.5f} "
            f"{v['q_pa']:8.4f} {hz:12.5e} {e_circ:+8.4f} {e_hex:+8.4f}"
        )
        b1_rows.append(dict(
            subdiv=subdiv, refine=lv, t_ms=t_ms, step_us=step_us,
            A_over_Aref=a_ratio, removed_over_Acap=cap_ratio,
            q_pa=v["q_pa"], H_z_Ns=hz, H_circ_Ns=h_c, H_hex_Ns=h_h,
            err_circ=e_circ, err_hex=e_hex,
        ))
    write_csv(out_dir / "vent_study.csv", b1_rows)

    # B2. Displacement table.
    print("\n=== B2: Displacement (step_us = 10, subdiv = 3) ===")
    print(f"{'ref':>3} {'t_ms':>5} {'case':>8} {'Xz_um':>11} {'vent_shift_um':>14}")
    b2_map = {}
    for (lv, t_ms, cname, v_on, a_on), out in b2_results:
        rc = parse_tag(out, "[Recoil]")[0]
        b2_map[(lv, t_ms, cname)] = rc["X"][2] * 1e6
    b2_rows = []
    for lv in (0, 3):
        for t_ms in b2_times:
            x_liq = b2_map[(lv, t_ms, "liquid")]
            x_air = b2_map[(lv, t_ms, "air")]
            for cname in ("liquid", "vent", "air", "air+vent"):
                xz = b2_map[(lv, t_ms, cname)]
                shift = 0.0
                if cname == "vent":
                    shift = xz - x_liq
                elif cname == "air+vent":
                    shift = xz - x_air
                print(f"{lv:3d} {t_ms:5.2f} {cname:>8} {xz:11.4f} {shift:+14.4f}")
                b2_rows.append(dict(refine=lv, t_ms=t_ms, case=cname, Xz_um=xz, vent_shift_um=shift))
    write_csv(out_dir / "vent_study_b2.csv", b2_rows)

    # B3. Gas inertia, standalone Python.
    print("\n=== B3: Gas Inertia (standalone RK4) ===")
    print("dq/dt = -(gamma p / V) Q, dm/dt = q/rho - u|u|/(2 Cd^2) - r, l = k a, A = pi a^2, a = R sin(U t / R)")
    t_half = (RADIUS / U_TC) * math.asin(0.5)
    sample_times = [0.1e-3, 0.19e-3, 0.4e-3, t_half, 1.8e-3]
    qs_refs = {}
    for ts in sample_times:
        _, hq, _ = quasi_steady_ref(ts * 1e3, area_scale=1.0, cd=CD_DEFAULT)
        qs_refs[ts] = hq

    print(f"{'k':>3} {'Cd':>4} {'rad':>3} {'t_ms':>7} {'a/R':>6} {'q_Pa':>9} {'H_Ns':>12} {'H/H_qs':>8} {'note':>12} {'dt_rel':>9}")
    b3_rows = []
    for k_len in (1.2, 1.7):
        for cd in (0.65, 1.0):
            for rad in (False, True):
                s1, qmin, qmax, hpeak = solve_gas_inertia(1.8e-3, sample_times, k_len, cd, rad, dt=0.5e-6)
                s2, _, _, _ = solve_gas_inertia(1.8e-3, sample_times, k_len, cd, rad, dt=0.25e-6)
                for ts in sample_times:
                    q_val, h_val, ar = s1[ts]
                    _, h_val2, _ = s2[ts]
                    h_qs = qs_refs[ts]
                    ratio = h_val / h_qs if abs(h_qs) > 0.0 else 0.0
                    dt_rel = abs(h_val2 - h_val) / max(abs(h_val2), 1e-30)
                    note = "extrapolated" if ar > 0.5 else ""
                    print(
                        f"{k_len:3.1f} {cd:4.2f} {int(rad):3d} {ts*1e3:7.4f} {ar:6.3f} "
                        f"{q_val:9.4f} {h_val:12.5e} {ratio:8.4f} {note:>12} {dt_rel:9.2e}"
                    )
                    b3_rows.append(dict(
                        k=k_len, cd=cd, radiation=int(rad), t_ms=ts * 1e3, a_over_R=ar,
                        q_pa=q_val, H_Ns=h_val, H_over_Hqs=ratio, note=note, dt_halve_rel=dt_rel,
                        q_min_pa=qmin, q_max_pa=qmax, H_peak_Ns=hpeak,
                    ))
                print(f"    extrema: q_min={qmin:.4f} Pa, q_max={qmax:.4f} Pa, H_at_peak_abs={hpeak:.5e} N s")
    q_alg, h_alg = solve_quasi_steady_algebraic(0.4e-3, dt=0.5e-6)
    q_qs04, h_qs04, t_dep_qs = quasi_steady_ref(0.4, area_scale=1.0, cd=CD_DEFAULT)
    alg_rel = abs(h_alg - h_qs04) / abs(h_qs04)
    print(f"algebraic_check (t=0.4 ms, dm/dt=0, r=0): q={q_alg:.6g} H={h_alg:.10e} H_qs={h_qs04:.10e} rel_diff={alg_rel:.3e}")
    write_csv(out_dir / "vent_study_b3.csv", b3_rows)

    # B4. Force and time scales.
    print("\n=== B4: Force and Time Scales ===")
    t_sound = RADIUS / C_SOUND
    u_jet = math.sqrt((2.0 * Q0) / RHO_GAS)
    a_dep = RADIUS * math.sin(OMEGA_TC * t_dep_qs)
    t_inertia_12 = (1.2 * a_dep) * math.sqrt(RHO_GAS / (2.0 * Q0))
    t_inertia_17 = (1.7 * a_dep) * math.sqrt(RHO_GAS / (2.0 * Q0))
    print(f"sound_transit = R / c = {t_sound*1e6:.4f} us (c = {C_SOUND:.4f} m/s)")
    print(f"quasi_steady_depletion_time = {t_dep_qs*1e6:.4f} us (a_dep = {a_dep*1e3:.4f} mm)")
    print(f"orifice_inertia_time (k=1.2) = l sqrt(rho/(2 q0)) = {t_inertia_12*1e6:.4f} us")
    print(f"orifice_inertia_time (k=1.7) = l sqrt(rho/(2 q0)) = {t_inertia_17*1e6:.4f} us")
    print(f"jet_speed = sqrt(2 q0 / rho) = {u_jet:.4f} m/s, Mach = u_jet / c = {u_jet / C_SOUND:.5f}")
    print(f"U / u_jet = {U_TC / u_jet:.4f}")
    for a_mm in (1.0, 3.0, 7.5):
        a = a_mm * 1e-3
        A = math.pi * a * a
        f_12 = (1.0 / (2.0 * math.pi)) * math.sqrt((GAMMA * P_ATM * A) / (RHO_GAS * VOLUME * (1.2 * a)))
        f_17 = (1.0 / (2.0 * math.pi)) * math.sqrt((GAMMA * P_ATM * A) / (RHO_GAS * VOLUME * (1.7 * a)))
        print(f"Helmholtz f_H (a={a_mm:.1f} mm) = sqrt(gamma p A / (rho V l))/(2 pi): k=1.2 -> {f_12:.2f} Hz, k=1.7 -> {f_17:.2f} Hz")
    print(f"M_liq * U = {M_LIQ * U_TC:.5e} N s (M_liq = {M_LIQ:.5e} kg)")
    for t_ms in (0.19, 1.8, 2.4):
        ts = t_ms * 1e-3
        theta = OMEGA_TC * ts
        f_cap = 4.0 * math.pi * SIGMA * RADIUS * (math.sin(theta) ** 2)
        int_f_cap = 2.0 * math.pi * SIGMA * RADIUS * (ts - (RADIUS * math.sin(2.0 * theta)) / (2.0 * U_TC))
        _, h_vent, _ = quasi_steady_ref(t_ms, area_scale=1.0, cd=CD_DEFAULT)
        print(
            f"t={t_ms:4.2f} ms: F_cap = 4 pi sigma R sin^2(theta) = {f_cap:.5e} N, "
            f"int(F_cap) = {int_f_cap:.5e} N s, H_vent = {h_vent:.5e} N s"
        )

    # B5. Droplet drag comparison.
    print("\n=== B5: Droplet Drag Comparison (t = 1.8 ms, DROP_DRAG = 1, air on) ===")
    dd = parse_tag(b5_stdout, "[DropDrag]")[0]
    rp = parse_tag(b5_stdout, "[Rupture]")[0]
    dp = parse_tag(b5_stdout, "[Drop]")
    drop_radii = [d["radius_m"] for d in dp]
    min_drop_r = min(drop_radii)
    max_drop_r = max(drop_radii)
    rim_r = rp["rim_radius_m"]
    vent_shift_18_um = b2_map[(0, 1.8, "vent")] - b2_map[(0, 1.8, "liquid")]
    print(
        f"particles={int(dd['particles'])} rim_r_um={rim_r*1e6:.3f} "
        f"drop_r_um=[{min_drop_r*1e6:.3f}, {max_drop_r*1e6:.3f}] "
        f"mean_shortfall_mm={dd['mean_shortfall_m']*1e3:.4f} "
        f"max_shortfall_mm={dd['max_shortfall_m']*1e3:.4f} "
        f"vent_shift_1.8ms_um={vent_shift_18_um:+.4f}"
    )

    # B6. Flow-solver resolution estimates.
    print("\n=== B6: Flow-Solver Resolution Estimates (estimates only) ===")
    print(f"{'case':>22} {'cells/R':>10} {'dx_m':>11} {'3D(6R)^3':>12} {'mem_GB':>10} {'axi(3Rx6R)':>12} {'st_acoust':>11} {'st_conv':>11} {'st_cap':>11}")
    t_target = 2.4e-3
    cases_b6 = [
        ("8 cells / rim diam", 2.0 * rim_r / 8.0),
        ("8 cells / min drop", 2.0 * min_drop_r / 8.0),
        ("8 cells / 550 nm film", H_FILM / 8.0),
    ]
    for label, dx in cases_b6:
        cells_per_r = RADIUS / dx
        n3d = (6.0 * RADIUS / dx) ** 3
        mem_gb = (n3d * 40.0) / 1e9
        n_axi = (3.0 * RADIUS / dx) * (6.0 * RADIUS / dx)
        dt_ac = dx / C_SOUND
        dt_cv = dx / U_TC
        dt_cp = math.sqrt((RHO_LIQ * (dx ** 3)) / (2.0 * math.pi * SIGMA))
        print(
            f"{label:>22} {cells_per_r:10.3g} {dx:11.3e} {n3d:12.3e} {mem_gb:10.3g} "
            f"{n_axi:12.3e} {t_target/dt_ac:11.3e} {t_target/dt_cv:11.3e} {t_target/dt_cp:11.3e}"
        )
    dx_air = (6.0 * RADIUS) / 256.0
    n3d_air = 256 ** 3
    mem_air_gb = (n3d_air * 40.0) / 1e9
    n_axi_air = 128 * 256
    dt_ac_air = dx_air / C_SOUND
    dt_cv_air = dx_air / U_TC
    dt_cp_air = math.sqrt((RHO_LIQ * (dx_air ** 3)) / (2.0 * math.pi * SIGMA))
    print(
        f"{'air-only 256^3 (6R)':>22} {RADIUS/dx_air:10.3g} {dx_air:11.3e} {float(n3d_air):12.3e} "
        f"{mem_air_gb:10.3g} {float(n_axi_air):12.3e} {t_target/dt_ac_air:11.3e} {t_target/dt_cv_air:11.3e} {t_target/dt_cp_air:11.3e}"
    )


if __name__ == "__main__":
    main()
