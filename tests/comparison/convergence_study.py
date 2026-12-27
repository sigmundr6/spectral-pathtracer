"""Convergence and sensitivity study suite (Milestone 7a).

Run from checkout root:
    python tests/comparison/convergence_study.py EXE OUT_DIR
"""
from concurrent.futures import ThreadPoolExecutor
import csv
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

RHO_LIQ = 1000.0
SIGMA = 0.03
H_FILM = 550e-9
RADIUS = 0.015
U_TC = math.sqrt((2.0 * SIGMA) / (RHO_LIQ * H_FILM))

SCENE = "tests/comparison/bubble.dae"
CAM = "tests/comparison/bubble.cam"
MAX_WORKERS = 4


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


def last_error_line(text):
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1] if lines else "unknown error"


def run_renderer(exe, env_overrides, res=(32, 32), spp=40, return_image=False):
    env = base_env()
    env.update(
        CS184_RENDERER="spectral",
        CS184_FILM_MODEL="inertial",
        CS184_FILM_SPIN="0",
        CS184_FILM_GRAVITY="0",
        CS184_FILM_EVAP_NM_S="0",
        CS184_FILM_GRID="16",
        CS184_FILM_VARIATION="0",
        CS184_FILM_NM="550",
        CS184_FILM_TENSION="0.03",
        CS184_FILM_RADIUS_MM="15",
    )
    for k, v in env_overrides.items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = str(v)
    try:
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
            combined = (p.stdout or "") + ("\n" + p.stderr if p.stderr else "")
            if p.returncode != 0 or "ms tracing" not in combined:
                return dict(ok=False, error=last_error_line(combined), stdout=p.stdout, img=None)
            img = None
            if return_image:
                img = np.asarray(Image.open(out_png).convert("RGB"), dtype=np.float64)
            return dict(ok=True, error="", stdout=p.stdout, img=img)
    except Exception as exc:
        return dict(ok=False, error=last_error_line(str(exc)), stdout="", img=None)


def write_csv(path, rows):
    if not rows:
        return
    fieldnames = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def conv_metrics(f1, f2, f3):
    """Return (change, order_str) for three refinement levels with ratio 2."""
    if f1 is None or f2 is None or f3 is None:
        return None, "n/a"
    if not (math.isfinite(f1) and math.isfinite(f2) and math.isfinite(f3)):
        return None, "n/a"
    d1 = f2 - f1
    d2 = f3 - f2
    change = abs(d2) / abs(f3) if f3 != 0.0 else None
    if d2 == 0.0 or d1 == 0.0 or (d1 * d2) <= 0.0:
        return change, "n/a"
    p = math.log2(abs(d1) / abs(d2))
    return change, f"{p:.3f}"


def fmt_num(val, spec=".6g"):
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return "n/a"
    return format(val, spec)


def fmt_pct(val):
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return "n/a"
    return f"{val:.4e}"


def fit_log_log_slope(xs, ys):
    valid = [(math.log(x), math.log(y)) for x, y in zip(xs, ys) if x > 0.0 and y > 0.0]
    if len(valid) < 2:
        return None
    lx = np.array([v[0] for v in valid], dtype=np.float64)
    ly = np.array([v[1] for v in valid], dtype=np.float64)
    slope, _ = np.polyfit(lx, ly, 1)
    return float(slope)


def extract_deform_metrics(res):
    if not res["ok"]:
        return None
    recs = parse_tag(res["stdout"], "[Deform]")
    if not recs:
        return None
    d = recs[0]
    mean_nm = d["mean_nm"]
    return {
        "area_m1": d["area_ratio"] - 1.0,
        "non_ellip": d["non_ellip"],
        "max_over_mean": d["max_nm"] / mean_nm if mean_nm != 0.0 else None,
        "min_over_mean": d["min_nm"] / mean_nm if mean_nm != 0.0 else None,
    }


def main():
    if len(sys.argv) < 3:
        raise SystemExit("Usage: python tests/comparison/convergence_study.py EXE OUT_DIR")
    exe = Path(sys.argv[1]).resolve()
    out_dir = Path(sys.argv[2]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Queue all study jobs in deterministic order.
    c1_modes = ("lobe", "pear", "peanut")
    c1_subdivs = (2, 3, 4)
    c1_times_ms = (5, 10, 20, 50, 100)
    c1_specs = [
        (mode, t_ms, subdiv)
        for mode in c1_modes
        for t_ms in c1_times_ms
        for subdiv in c1_subdivs
    ]

    c2_modes = ("lobe", "peanut")
    c2_remesh = (3, 0)
    c2_times_ms = (10, 20, 100)
    c2_substeps = (1, 2, 4, 8)
    c2_specs = [
        (mode, remesh, t_ms, substeps)
        for mode in c2_modes
        for remesh in c2_remesh
        for t_ms in c2_times_ms
        for substeps in c2_substeps
    ]

    c3_refines = (0, 3)
    c3_times_ms = (0.1, 0.5, 1.0, 1.8, 2.4)
    c3_subdivs = (2, 3, 4)
    c3_specs = [
        (refine, t_ms, subdiv)
        for refine in c3_refines
        for t_ms in c3_times_ms
        for subdiv in c3_subdivs
    ]

    c4_times_ms = (1.8, 2.4)
    c4_cases = ("liquid", "air+vent")
    c4_mesh_specs = [
        (case, refine, t_ms, subdiv)
        for case in c4_cases
        for refine in c3_refines
        for t_ms in c4_times_ms
        for subdiv in c3_subdivs
    ]
    c4_step_vals = (40, 20, 10, 5)
    c4_step_specs = [
        (t_ms, step_us)
        for t_ms in c4_times_ms
        for step_us in c4_step_vals
    ]

    c5_subdivs = (2, 3, 4)
    c6_grids = (16, 32, 64, 128)
    c7_samples = (200, 800, 3200, 25600)

    c8_specs = [
        ("base", {}),
        ("tension_x0.8", {"CS184_FILM_TENSION": 0.03 * 0.8}),
        ("tension_x1.2", {"CS184_FILM_TENSION": 0.03 * 1.2}),
        ("thickness_x0.8", {"CS184_FILM_NM": 550.0 * 0.8}),
        ("thickness_x1.2", {"CS184_FILM_NM": 550.0 * 1.2}),
        ("air_ca_0.5", {"CS184_FILM_AIR_CA": 0.5}),
        ("air_ca_1.5", {"CS184_FILM_AIR_CA": 1.5}),
        ("air_cd_0.5", {"CS184_FILM_AIR_CD": 0.5}),
        ("air_cd_2.0", {"CS184_FILM_AIR_CD": 2.0}),
        ("vent_cd_0.5", {"CS184_FILM_VENT_CD": 0.5}),
        ("vent_cd_1.0", {"CS184_FILM_VENT_CD": 1.0}),
        ("drop_fraction_0.06", {"CS184_FILM_DROP_FRACTION": 0.06}),
        ("drop_fraction_0.24", {"CS184_FILM_DROP_FRACTION": 0.24}),
        ("drop_drag_scale_0.5", {"CS184_FILM_DROP_DRAG_SCALE": 0.5}),
        ("drop_drag_scale_1.5", {"CS184_FILM_DROP_DRAG_SCALE": 1.5}),
    ]

    def job_c1(spec):
        mode, t_ms, subdiv = spec
        env = dict(
            CS184_FILM_DEFORM=1,
            CS184_FILM_DEFORM_MODE=mode,
            CS184_FILM_DEFORM_AMP=0.35,
            CS184_FILM_DEFORM_REMESH_ITERS=3,
            CS184_FILM_DEFORM_SUBDIV=subdiv,
            CS184_FILM_SECONDS=t_ms * 1e-3,
        )
        return spec, run_renderer(exe, env)

    def job_c2(spec):
        mode, remesh, t_ms, substeps = spec
        env = dict(
            CS184_FILM_DEFORM=1,
            CS184_FILM_DEFORM_MODE=mode,
            CS184_FILM_DEFORM_AMP=0.35,
            CS184_FILM_DEFORM_REMESH_ITERS=remesh,
            CS184_FILM_DEFORM_SUBDIV=3,
            CS184_FILM_DEFORM_SUBSTEPS=substeps,
            CS184_FILM_SECONDS=t_ms * 1e-3,
        )
        return spec, run_renderer(exe, env)

    def sphere_rupture_env(t_ms, subdiv, refine):
        return dict(
            CS184_FILM_SECONDS=0,
            CS184_FILM_DEFORM=1,
            CS184_FILM_DEFORM_AMP=0,
            CS184_FILM_DEFORM_REMESH_ITERS=0,
            CS184_FILM_DEFORM_SUBDIV=subdiv,
            CS184_FILM_RUPTURE=1,
            CS184_FILM_RUPTURE_X=0,
            CS184_FILM_RUPTURE_Y=0,
            CS184_FILM_RUPTURE_Z=1,
            CS184_FILM_RUPTURE_REFINE=refine,
            CS184_FILM_RUPTURE_MS=t_ms,
        )

    def job_c3(spec):
        refine, t_ms, subdiv = spec
        return spec, run_renderer(exe, sphere_rupture_env(t_ms, subdiv, refine))

    def job_c4_mesh(spec):
        case, refine, t_ms, subdiv = spec
        env = sphere_rupture_env(t_ms, subdiv, refine)
        env["CS184_FILM_RECOIL"] = 1
        if case == "air+vent":
            env["CS184_FILM_AIR"] = 1
            env["CS184_FILM_VENT"] = 1
            env["CS184_FILM_AIR_STEP_US"] = 10
            env["CS184_FILM_VENT_STEP_US"] = 10
        return spec, run_renderer(exe, env)

    def job_c4_step(spec):
        t_ms, step_us = spec
        env = sphere_rupture_env(t_ms, 3, 0)
        env.update(
            CS184_FILM_RECOIL=1,
            CS184_FILM_AIR=1,
            CS184_FILM_VENT=1,
            CS184_FILM_AIR_STEP_US=step_us,
            CS184_FILM_VENT_STEP_US=step_us,
        )
        return spec, run_renderer(exe, env)

    def job_c5(subdiv):
        env = sphere_rupture_env(1.8, subdiv, 0)
        env.update(
            CS184_FILM_DROPLETS=1,
            CS184_FILM_RECOIL=1,
            CS184_FILM_AIR=1,
            CS184_FILM_VENT=1,
            CS184_FILM_AIR_STEP_US=10,
            CS184_FILM_VENT_STEP_US=10,
            CS184_FILM_DROP_DRAG=1,
        )
        return subdiv, run_renderer(exe, env)

    def job_c6(grid):
        env = dict(
            CS184_FILM_GRAVITY=9.81,
            CS184_FILM_VARIATION=0.35,
            CS184_FILM_SPIN=None,
            CS184_FILM_SECONDS=0.1,
            CS184_FILM_GRID=grid,
        )
        return grid, run_renderer(exe, env)

    def job_c7(spp):
        env = dict(CS184_FILM_SECONDS=0)
        return spp, run_renderer(exe, env, res=(128, 128), spp=spp, return_image=True)

    def job_c8(spec):
        label, overrides = spec
        env = sphere_rupture_env(1.8, 3, 3)
        env.update(
            CS184_FILM_DROPLETS=1,
            CS184_FILM_RECOIL=1,
            CS184_FILM_AIR=1,
            CS184_FILM_VENT=1,
            CS184_FILM_AIR_STEP_US=10,
            CS184_FILM_VENT_STEP_US=10,
            CS184_FILM_DROP_DRAG=1,
        )
        env.update(overrides)
        return spec, run_renderer(exe, env)

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        f_c1 = [pool.submit(job_c1, s) for s in c1_specs]
        f_c2 = [pool.submit(job_c2, s) for s in c2_specs]
        f_c3 = [pool.submit(job_c3, s) for s in c3_specs]
        f_c4_mesh = [pool.submit(job_c4_mesh, s) for s in c4_mesh_specs]
        f_c4_step = [pool.submit(job_c4_step, s) for s in c4_step_specs]
        f_c5 = [pool.submit(job_c5, s) for s in c5_subdivs]
        f_c6 = [pool.submit(job_c6, g) for g in c6_grids]
        f_c7 = [pool.submit(job_c7, s) for s in c7_samples]
        f_c8 = [pool.submit(job_c8, s) for s in c8_specs]

        c1_results = [f.result() for f in f_c1]
        c2_results = [f.result() for f in f_c2]
        c3_results = [f.result() for f in f_c3]
        c4_mesh_results = [f.result() for f in f_c4_mesh]
        c4_step_results = [f.result() for f in f_c4_step]
        c5_results = [f.result() for f in f_c5]
        c6_results = [f.result() for f in f_c6]
        c7_results = [f.result() for f in f_c7]
        c8_results = [f.result() for f in f_c8]

    # C1: Deformation, mesh.
    print("=== C1: Deformation Mesh Convergence ===")
    print(f"{'mode':>7} {'t_ms':>5} {'sub':>3} {'status':>6} {'area-1':>12} {'non_ellip':>12} {'max/mean':>10} {'min/mean':>10}")
    c1_map = {}
    c1_rows = []
    for (mode, t_ms, subdiv), res in c1_results:
        m = extract_deform_metrics(res)
        c1_map[(mode, t_ms, subdiv)] = m
        if m is None:
            err = res["error"] or "missing [Deform]"
            print(f"{mode:>7} {t_ms:5d} {subdiv:3d} {'failed':>6} {err}")
            c1_rows.append(dict(mode=mode, t_ms=t_ms, subdiv=subdiv, status="failed", error=err))
        else:
            print(
                f"{mode:>7} {t_ms:5d} {subdiv:3d} {'ok':>6} "
                f"{fmt_num(m['area_m1']):>12} {fmt_num(m['non_ellip']):>12} "
                f"{fmt_num(m['max_over_mean']):>10} {fmt_num(m['min_over_mean']):>10}"
            )
            c1_rows.append(dict(
                mode=mode, t_ms=t_ms, subdiv=subdiv, status="ok", error="",
                area_m1=m["area_m1"], non_ellip=m["non_ellip"],
                max_over_mean=m["max_over_mean"], min_over_mean=m["min_over_mean"],
            ))
    print("  Convergence (subdiv 2, 3, 4):")
    print(f"  {'mode':>7} {'t_ms':>5} {'metric':>14} {'change':>12} {'p':>7}")
    c1_conv = {}
    for mode in c1_modes:
        for t_ms in c1_times_ms:
            for metric in ("area_m1", "non_ellip", "max_over_mean", "min_over_mean"):
                vals = [c1_map[(mode, t_ms, s)][metric] if c1_map[(mode, t_ms, s)] else None for s in c1_subdivs]
                chg, order = conv_metrics(*vals)
                c1_conv[(mode, t_ms, metric)] = (chg, order)
                print(f"  {mode:>7} {t_ms:5d} {metric:>14} {fmt_pct(chg):>12} {order:>7}")
                c1_rows.append(dict(
                    mode=mode, t_ms=t_ms, subdiv="2-3-4", status="conv", error="",
                    metric=metric, change=chg, order=order,
                ))
    write_csv(out_dir / "c1_deform_mesh.csv", c1_rows)

    # C2: Deformation, time step.
    print("\n=== C2: Deformation Time-Step Convergence (subdiv = 3) ===")
    print(f"{'mode':>7} {'rem':>3} {'t_ms':>5} {'sub':>3} {'status':>6} {'area-1':>12} {'non_ellip':>12} {'max/mean':>10} {'min/mean':>10}")
    c2_map = {}
    c2_rows = []
    for (mode, remesh, t_ms, substeps), res in c2_results:
        m = extract_deform_metrics(res)
        c2_map[(mode, remesh, t_ms, substeps)] = m
        if m is None:
            err = res["error"] or "missing [Deform]"
            print(f"{mode:>7} {remesh:3d} {t_ms:5d} {substeps:3d} {'failed':>6} {err}")
            c2_rows.append(dict(mode=mode, remesh=remesh, t_ms=t_ms, substeps=substeps, status="failed", error=err))
        else:
            print(
                f"{mode:>7} {remesh:3d} {t_ms:5d} {substeps:3d} {'ok':>6} "
                f"{fmt_num(m['area_m1']):>12} {fmt_num(m['non_ellip']):>12} "
                f"{fmt_num(m['max_over_mean']):>10} {fmt_num(m['min_over_mean']):>10}"
            )
            c2_rows.append(dict(
                mode=mode, remesh=remesh, t_ms=t_ms, substeps=substeps, status="ok", error="",
                area_m1=m["area_m1"], non_ellip=m["non_ellip"],
                max_over_mean=m["max_over_mean"], min_over_mean=m["min_over_mean"],
            ))
    print("  Convergence (substeps 2, 4, 8):")
    print(f"  {'mode':>7} {'rem':>3} {'t_ms':>5} {'metric':>14} {'change':>12} {'p':>7}")
    c2_conv = {}
    for mode in c2_modes:
        for remesh in c2_remesh:
            for t_ms in c2_times_ms:
                for metric in ("area_m1", "non_ellip", "max_over_mean", "min_over_mean"):
                    vals = [
                        c2_map[(mode, remesh, t_ms, s)][metric] if c2_map[(mode, remesh, t_ms, s)] else None
                        for s in (2, 4, 8)
                    ]
                    chg, order = conv_metrics(*vals)
                    c2_conv[(mode, remesh, t_ms, metric)] = (chg, order)
                    print(f"  {mode:>7} {remesh:3d} {t_ms:5d} {metric:>14} {fmt_pct(chg):>12} {order:>7}")
                    c2_rows.append(dict(
                        mode=mode, remesh=remesh, t_ms=t_ms, substeps="2-4-8", status="conv", error="",
                        metric=metric, change=chg, order=order,
                    ))
    write_csv(out_dir / "c2_deform_timestep.csv", c2_rows)

    # C3: Hole growth.
    print(f"\n=== C3: Hole Growth (U = {U_TC:.6f} m/s) ===")
    print(f"{'ref':>3} {'t_ms':>5} {'sub':>3} {'status':>6} {'geodesic_m':>13} {'exact_Ut_m':>13} {'rel_err':>12}")
    c3_map = {}
    c3_rows = []
    for (refine, t_ms, subdiv), res in c3_results:
        exact = U_TC * t_ms * 1e-3
        recs = parse_tag(res["stdout"], "[Rupture]") if res["ok"] else []
        if not res["ok"] or not recs:
            err = res["error"] or "missing [Rupture]"
            c3_map[(refine, t_ms, subdiv)] = None
            print(f"{refine:3d} {t_ms:5.1f} {subdiv:3d} {'failed':>6} {err}")
            c3_rows.append(dict(refine=refine, t_ms=t_ms, subdiv=subdiv, status="failed", error=err, exact_Ut_m=exact))
        else:
            geo = recs[0]["geodesic_m"]
            rel_err = (geo - exact) / exact if exact != 0.0 else None
            c3_map[(refine, t_ms, subdiv)] = geo
            print(
                f"{refine:3d} {t_ms:5.1f} {subdiv:3d} {'ok':>6} "
                f"{geo:13.6e} {exact:13.6e} {fmt_pct(rel_err):>12}"
            )
            c3_rows.append(dict(
                refine=refine, t_ms=t_ms, subdiv=subdiv, status="ok", error="",
                geodesic_m=geo, exact_Ut_m=exact, rel_err=rel_err,
            ))
    print("  Convergence (subdiv 2, 3, 4):")
    print(f"  {'ref':>3} {'t_ms':>5} {'change':>12} {'p':>7}")
    c3_conv = {}
    for refine in c3_refines:
        for t_ms in c3_times_ms:
            vals = [c3_map[(refine, t_ms, s)] for s in c3_subdivs]
            chg, order = conv_metrics(*vals)
            c3_conv[(refine, t_ms)] = (chg, order)
            print(f"  {refine:3d} {t_ms:5.1f} {fmt_pct(chg):>12} {order:>7}")
            c3_rows.append(dict(refine=refine, t_ms=t_ms, subdiv="2-3-4", status="conv", error="", change=chg, order=order))
    write_csv(out_dir / "c3_hole_growth.csv", c3_rows)

    # C4: Bubble motion.
    print("\n=== C4: Bubble Motion ===")
    print(f"{'case':>9} {'ref':>3} {'t_ms':>5} {'sub':>3} {'dt_us':>5} {'status':>6} {'X_z_m':>13} {'exact_Rf2':>13} {'rel_err':>12}")
    c4_mesh_map = {}
    c4_rows = []
    for (case, refine, t_ms, subdiv), res in c4_mesh_results:
        f_area = 0.5 * (1.0 - math.cos((U_TC * t_ms * 1e-3) / RADIUS))
        exact_x = RADIUS * (f_area ** 2) if case == "liquid" else None
        dt_us = 10 if case == "air+vent" else None
        recs = parse_tag(res["stdout"], "[Recoil]") if res["ok"] else []
        if not res["ok"] or not recs:
            err = res["error"] or "missing [Recoil]"
            c4_mesh_map[(case, refine, t_ms, subdiv)] = None
            print(f"{case:>9} {refine:3d} {t_ms:5.1f} {subdiv:3d} {str(dt_us or ''):>5} {'failed':>6} {err}")
            c4_rows.append(dict(
                study="mesh", case=case, refine=refine, t_ms=t_ms, subdiv=subdiv,
                step_us=dt_us, status="failed", error=err, exact_Rf2_m=exact_x,
            ))
        else:
            xz = recs[0]["X"][2]
            rel_err = ((xz - exact_x) / exact_x) if (exact_x is not None and exact_x != 0.0) else None
            c4_mesh_map[(case, refine, t_ms, subdiv)] = xz
            print(
                f"{case:>9} {refine:3d} {t_ms:5.1f} {subdiv:3d} {str(dt_us or ''):>5} {'ok':>6} "
                f"{xz:13.6e} {fmt_num(exact_x, '.6e'):>13} {fmt_pct(rel_err):>12}"
            )
            c4_rows.append(dict(
                study="mesh", case=case, refine=refine, t_ms=t_ms, subdiv=subdiv,
                step_us=dt_us, status="ok", error="", X_z_m=xz, exact_Rf2_m=exact_x, rel_err=rel_err,
            ))
    print("  Mesh convergence (subdiv 2, 3, 4):")
    print(f"  {'case':>9} {'ref':>3} {'t_ms':>5} {'change':>12} {'p':>7}")
    c4_mesh_conv = {}
    for case in c4_cases:
        for refine in c3_refines:
            for t_ms in c4_times_ms:
                vals = [c4_mesh_map[(case, refine, t_ms, s)] for s in c3_subdivs]
                chg, order = conv_metrics(*vals)
                c4_mesh_conv[(case, refine, t_ms)] = (chg, order)
                print(f"  {case:>9} {refine:3d} {t_ms:5.1f} {fmt_pct(chg):>12} {order:>7}")
                c4_rows.append(dict(
                    study="mesh_conv", case=case, refine=refine, t_ms=t_ms, subdiv="2-3-4",
                    status="conv", error="", change=chg, order=order,
                ))

    c4_step_map = {}
    print("  Air+vent step sweep (subdiv=3, refine=0, AIR_STEP_US=VENT_STEP_US):")
    for (t_ms, step_us), res in c4_step_results:
        recs = parse_tag(res["stdout"], "[Recoil]") if res["ok"] else []
        if not res["ok"] or not recs:
            err = res["error"] or "missing [Recoil]"
            c4_step_map[(t_ms, step_us)] = None
            print(f"{'air+vent':>9} {0:3d} {t_ms:5.1f} {3:3d} {step_us:5d} {'failed':>6} {err}")
            c4_rows.append(dict(
                study="step", case="air+vent", refine=0, t_ms=t_ms, subdiv=3,
                step_us=step_us, status="failed", error=err,
            ))
        else:
            xz = recs[0]["X"][2]
            c4_step_map[(t_ms, step_us)] = xz
            print(f"{'air+vent':>9} {0:3d} {t_ms:5.1f} {3:3d} {step_us:5d} {'ok':>6} {xz:13.6e}")
            c4_rows.append(dict(
                study="step", case="air+vent", refine=0, t_ms=t_ms, subdiv=3,
                step_us=step_us, status="ok", error="", X_z_m=xz,
            ))
    print("  Step convergence (step_us 20, 10, 5):")
    print(f"  {'t_ms':>5} {'change':>12} {'p':>7}")
    c4_step_conv = {}
    for t_ms in c4_times_ms:
        vals = [c4_step_map[(t_ms, s)] for s in (20, 10, 5)]
        chg, order = conv_metrics(*vals)
        c4_step_conv[t_ms] = (chg, order)
        print(f"  {t_ms:5.1f} {fmt_pct(chg):>12} {order:>7}")
        c4_rows.append(dict(
            study="step_conv", case="air+vent", refine=0, t_ms=t_ms, subdiv=3,
            step_us="20-10-5", status="conv", error="", change=chg, order=order,
        ))
    write_csv(out_dir / "c4_bubble_motion.csv", c4_rows)

    # C5: Droplets.
    print("\n=== C5: Droplets (t = 1.8 ms, refine = 0, air+vent+drag) ===")
    print(f"{'sub':>3} {'status':>6} {'particles':>10} {'shed_vol_m3':>13} {'max_re':>10} {'mean_shortfall_m':>17}")
    c5_map = {}
    c5_rows = []
    for subdiv, res in c5_results:
        drecs = parse_tag(res["stdout"], "[Droplets]") if res["ok"] else []
        ddrecs = parse_tag(res["stdout"], "[DropDrag]") if res["ok"] else []
        if not res["ok"] or not drecs or not ddrecs:
            err = res["error"] or "missing [Droplets]/[DropDrag]"
            c5_map[subdiv] = None
            print(f"{subdiv:3d} {'failed':>6} {err}")
            c5_rows.append(dict(subdiv=subdiv, status="failed", error=err))
        else:
            d = drecs[0]
            dd = ddrecs[0]
            rec = dict(
                particles=d["particles"],
                shed_vol_m3=d["shed_vol_m3"],
                max_re=dd["max_re"],
                mean_shortfall_m=dd["mean_shortfall_m"],
            )
            c5_map[subdiv] = rec
            print(
                f"{subdiv:3d} {'ok':>6} {int(rec['particles']):10d} "
                f"{rec['shed_vol_m3']:13.6e} {rec['max_re']:10.4f} {rec['mean_shortfall_m']:17.6e}"
            )
            c5_rows.append(dict(subdiv=subdiv, status="ok", error="", **rec))
    print("  Convergence (subdiv 2, 3, 4):")
    print(f"  {'metric':>18} {'change':>12} {'p':>7}")
    c5_conv = {}
    for metric in ("particles", "shed_vol_m3", "max_re", "mean_shortfall_m"):
        vals = [c5_map[s][metric] if c5_map[s] else None for s in c5_subdivs]
        chg, order = conv_metrics(*vals)
        c5_conv[metric] = (chg, order)
        print(f"  {metric:>18} {fmt_pct(chg):>12} {order:>7}")
        c5_rows.append(dict(subdiv="2-3-4", status="conv", error="", metric=metric, change=chg, order=order))
    write_csv(out_dir / "c5_droplets.csv", c5_rows)

    # C6: Film grid.
    print("\n=== C6: Film Grid (inertial, g=9.81, var=0.35, default spin, t=0.1 s) ===")
    print(f"{'grid':>4} {'status':>6} {'min_nm':>10} {'max_nm':>10} {'delta_y':>13} {'ms':>10}")
    c6_map = {}
    c6_rows = []
    for grid, res in c6_results:
        recs = parse_tag(res["stdout"], "[Film]") if res["ok"] else []
        if not res["ok"] or not recs:
            err = res["error"] or "missing [Film]"
            c6_map[grid] = None
            print(f"{grid:4d} {'failed':>6} {err}")
            c6_rows.append(dict(grid=grid, status="failed", error=err))
        else:
            f = recs[0]
            rec = dict(min_nm=f["min_nm"], max_nm=f["max_nm"], delta_y=f["delta_y"], ms=f["ms"])
            c6_map[grid] = rec
            print(
                f"{grid:4d} {'ok':>6} {rec['min_nm']:10.3f} {rec['max_nm']:10.3f} "
                f"{rec['delta_y']:13.6e} {rec['ms']:10.3f}"
            )
            c6_rows.append(dict(grid=grid, status="ok", error="", **rec))
    print("  Convergence (grid 32, 64, 128):")
    print(f"  {'metric':>10} {'change':>12} {'p':>7}")
    for metric in ("min_nm", "max_nm", "delta_y"):
        vals = [c6_map[g][metric] if c6_map[g] else None for g in (32, 64, 128)]
        chg, order = conv_metrics(*vals)
        print(f"  {metric:>10} {fmt_pct(chg):>12} {order:>7}")
        c6_rows.append(dict(grid="32-64-128", status="conv", error="", metric=metric, change=chg, order=order))
    write_csv(out_dir / "c6_film_grid.csv", c6_rows)

    # C7: Image noise.
    print("\n=== C7: Image Noise (128x128, ref = 25600 spp) ===")
    print("  Note: ideal log-log slope is -0.5; gamma, clipping, and shared sample prefixes bias this.")
    c7_map = dict(c7_results)
    ref_res = c7_map[25600]
    ref_img = ref_res["img"] if ref_res["ok"] else None
    c7_rows = []
    fit_x = []
    fit_y = []
    if ref_img is None:
        print(f"  reference 25600 spp failed: {ref_res['error']}")
        c7_rows.append(dict(samples=25600, status="failed", error=ref_res["error"], rmse_255=None, slope=None))
    else:
        print(f"{'samples':>8} {'status':>6} {'rmse_255':>12}")
        for spp in (200, 800, 3200):
            res = c7_map[spp]
            if not res["ok"] or res["img"] is None:
                err = res["error"] or "missing image"
                print(f"{spp:8d} {'failed':>6} {err}")
                c7_rows.append(dict(samples=spp, status="failed", error=err, rmse_255=None))
            else:
                rmse = float(np.sqrt(np.mean((res["img"] - ref_img) ** 2)))
                fit_x.append(float(spp))
                fit_y.append(rmse)
                print(f"{spp:8d} {'ok':>6} {rmse:12.6f}")
                c7_rows.append(dict(samples=spp, status="ok", error="", rmse_255=rmse))
        slope = fit_log_log_slope(fit_x, fit_y)
        print(f"  fitted log(RMSE) vs log(samples) slope = {fmt_num(slope, '.4f')} (ideal -0.5)")
        c7_rows.append(dict(samples="fit", status="ok", error="", rmse_255=None, slope=slope))
    write_csv(out_dir / "c7_image_noise.csv", c7_rows)

    # C8: Assumed inputs.
    print("\n=== C8: Assumed Inputs Sensitivity (t = 1.8 ms, subdiv = 3, refine = 3) ===")
    print(f"{'case':>20} {'status':>6} {'X_z_m':>13} {'dX_rel':>11} {'geodesic_m':>13} {'dgeo_rel':>11} {'shortfall_m':>13} {'dshf_rel':>11}")
    c8_parsed = []
    for (label, _), res in c8_results:
        r_recs = parse_tag(res["stdout"], "[Rupture]") if res["ok"] else []
        rc_recs = parse_tag(res["stdout"], "[Recoil]") if res["ok"] else []
        dd_recs = parse_tag(res["stdout"], "[DropDrag]") if res["ok"] else []
        if not res["ok"] or not r_recs or not rc_recs or not dd_recs:
            c8_parsed.append((label, None, res["error"] or "missing [Rupture]/[Recoil]/[DropDrag]"))
        else:
            c8_parsed.append((label, dict(
                X_z_m=rc_recs[0]["X"][2],
                geodesic_m=r_recs[0]["geodesic_m"],
                mean_shortfall_m=dd_recs[0]["mean_shortfall_m"],
            ), ""))
    c8_base = c8_parsed[0][1]
    c8_rows = []
    max_c8_geo = None
    max_c8_x = None
    max_c8_shf = None
    for label, vals, err in c8_parsed:
        if vals is None:
            print(f"{label:>20} {'failed':>6} {err}")
            c8_rows.append(dict(case=label, status="failed", error=err))
            continue
        def rel_change(key):
            if c8_base is None or c8_base[key] == 0.0:
                return None
            return (vals[key] - c8_base[key]) / c8_base[key]
        dx = rel_change("X_z_m")
        dg = rel_change("geodesic_m")
        ds = rel_change("mean_shortfall_m")
        if label != "base":
            if dx is not None:
                max_c8_x = abs(dx) if max_c8_x is None else max(max_c8_x, abs(dx))
            if dg is not None:
                max_c8_geo = abs(dg) if max_c8_geo is None else max(max_c8_geo, abs(dg))
            if ds is not None:
                max_c8_shf = abs(ds) if max_c8_shf is None else max(max_c8_shf, abs(ds))
        print(
            f"{label:>20} {'ok':>6} "
            f"{vals['X_z_m']:13.6e} {fmt_pct(dx):>11} "
            f"{vals['geodesic_m']:13.6e} {fmt_pct(dg):>11} "
            f"{vals['mean_shortfall_m']:13.6e} {fmt_pct(ds):>11}"
        )
        c8_rows.append(dict(
            case=label, status="ok", error="",
            X_z_m=vals["X_z_m"], dX_rel=dx,
            geodesic_m=vals["geodesic_m"], dgeo_rel=dg,
            mean_shortfall_m=vals["mean_shortfall_m"], dshf_rel=ds,
        ))
    write_csv(out_dir / "c8_assumed_inputs.csv", c8_rows)

    # Summary table (no conclusions).
    print("\n=== Summary ===")
    print(f"{'quantity':>38} {'mesh_change':>13} {'step_change':>13} {'c8_max_change':>14}")
    summary_rows = [
        ("area_ratio-1 @ 20 ms (lobe, r3)", c1_conv[("lobe", 20, "area_m1")][0], c2_conv[("lobe", 3, 20, "area_m1")][0], None),
        ("area_ratio-1 @ 20 ms (peanut, r3)", c1_conv[("peanut", 20, "area_m1")][0], c2_conv[("peanut", 3, 20, "area_m1")][0], None),
        ("non_ellip @ 20 ms (lobe, r3)", c1_conv[("lobe", 20, "non_ellip")][0], c2_conv[("lobe", 3, 20, "non_ellip")][0], None),
        ("non_ellip @ 20 ms (peanut, r3)", c1_conv[("peanut", 20, "non_ellip")][0], c2_conv[("peanut", 3, 20, "non_ellip")][0], None),
        ("max_nm/mean_nm @ 20 ms (lobe, r3)", c1_conv[("lobe", 20, "max_over_mean")][0], c2_conv[("lobe", 3, 20, "max_over_mean")][0], None),
        ("max_nm/mean_nm @ 20 ms (peanut, r3)", c1_conv[("peanut", 20, "max_over_mean")][0], c2_conv[("peanut", 3, 20, "max_over_mean")][0], None),
        ("hole geodesic_m @ 1.8 ms (ref=0)", c3_conv[(0, 1.8)][0], None, max_c8_geo),
        ("hole geodesic_m @ 1.8 ms (ref=3)", c3_conv[(3, 1.8)][0], None, max_c8_geo),
        ("displacement X_z @ 1.8 ms (air+vent)", c4_mesh_conv[("air+vent", 0, 1.8)][0], c4_step_conv[1.8][0], max_c8_x),
        ("drop shortfall @ 1.8 ms (ref=0)", c5_conv["mean_shortfall_m"][0], None, max_c8_shf),
    ]
    for label, mc, sc, c8c in summary_rows:
        print(f"{label:>38} {fmt_pct(mc):>13} {fmt_pct(sc):>13} {fmt_pct(c8c):>14}")


if __name__ == "__main__":
    main()
