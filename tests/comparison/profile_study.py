"""Profiling study suite (Milestone 7d).

Run from checkout root:
    python tests/comparison/profile_study.py EXE OUT_DIR
"""
import csv
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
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

WARMUPS = 1
REPEATS = 5

TOP_STAGES = (
    "export",
    "context",
    "compile",
    "load",
    "film",
    "bvh",
    "upload",
    "trace",
    "readback",
    "other",
)
FILM_STAGES = (
    "film.grid",
    "film.deform",
    "film.refine",
    "film.rupture",
    "film.droplets",
    "film.recoil",
    "film.drag",
    "film.scene",
    "film.other",
)
ALL_STAGES = ("wall", "total", "process_other") + TOP_STAGES + FILM_STAGES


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


def parse_primitives(stdout):
    m = re.search(r"(\d+)\s+primitives,", stdout)
    return int(m.group(1)) if m else None


def last_error_line(text):
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1] if lines else "unknown error"


def write_csv(path, rows):
    if not rows:
        return
    fieldnames = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def run_once(exe, env_overrides, res=(512, 512), spp=800, return_image=False):
    env = base_env()
    env.update(
        CS184_RENDERER="spectral",
        CS184_PROFILE="1",
        CS184_FILM_MODEL="constant",
        CS184_FILM_NM="550",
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
        t0 = time.perf_counter()
        p = subprocess.run(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0
        combined = (p.stdout or "") + ("\n" + p.stderr if p.stderr else "")
        if p.returncode != 0 or "ms tracing" not in combined:
            return dict(ok=False, error=last_error_line(combined), stdout=p.stdout,
                        wall=wall_ms, profile=None, img=None)
        profs = parse_tag(p.stdout, "[Profile]")
        if not profs:
            return dict(ok=False, error="missing [Profile]", stdout=p.stdout,
                        wall=wall_ms, profile=None, img=None)
        prof = dict(profs[0])
        prof["wall"] = wall_ms
        prof["process_other"] = wall_ms - prof["total"]
        img = None
        if return_image:
            img = np.asarray(Image.open(out_png).convert("RGB"), dtype=np.float64)
        return dict(ok=True, error="", stdout=p.stdout, wall=wall_ms, profile=prof, img=img)


def measure_case(exe, env_overrides, res=(512, 512), spp=800,
                 warmups=WARMUPS, repeats=REPEATS, return_last_image=False):
    for _ in range(warmups):
        w = run_once(exe, env_overrides, res=res, spp=spp, return_image=False)
        if not w["ok"]:
            return dict(ok=False, error=w["error"], stats=None, last=w)
    runs = []
    for i in range(repeats):
        want_img = return_last_image and (i == repeats - 1)
        r = run_once(exe, env_overrides, res=res, spp=spp, return_image=want_img)
        if not r["ok"]:
            return dict(ok=False, error=r["error"], stats=None, last=r)
        runs.append(r)
    stats = {}
    for k in ALL_STAGES:
        vals = [r["profile"][k] for r in runs if k in r["profile"]]
        if vals:
            stats[k] = (statistics.median(vals), min(vals), max(vals))
    return dict(ok=True, error="", stats=stats, last=runs[-1], runs=runs)


def fmt_ms(triple):
    if triple is None:
        return "n/a"
    med, lo, hi = triple
    return f"{med:.3f} [{lo:.3f}..{hi:.3f}]"


def flatten_stats(stats, keys=ALL_STAGES):
    row = {}
    if not stats:
        return row
    for k in keys:
        if k in stats:
            med, lo, hi = stats[k]
            row[f"{k}_med_ms"] = med
            row[f"{k}_min_ms"] = lo
            row[f"{k}_max_ms"] = hi
    return row


def full_rupture_env(t_ms=1.8, subdiv=3, refine=0, extra=None):
    env = dict(
        CS184_FILM_MODEL="inertial",
        CS184_FILM_SECONDS="0",
        CS184_FILM_SPIN="0",
        CS184_FILM_GRAVITY="0",
        CS184_FILM_EVAP_NM_S="0",
        CS184_FILM_GRID="16",
        CS184_FILM_VARIATION="0",
        CS184_FILM_NM="550",
        CS184_FILM_TENSION="0.03",
        CS184_FILM_RADIUS_MM="15",
        CS184_FILM_DEFORM="1",
        CS184_FILM_DEFORM_AMP="0",
        CS184_FILM_DEFORM_REMESH_ITERS="0",
        CS184_FILM_DEFORM_SUBDIV=subdiv,
        CS184_FILM_RUPTURE="1",
        CS184_FILM_RUPTURE_X="0",
        CS184_FILM_RUPTURE_Y="0",
        CS184_FILM_RUPTURE_Z="1",
        CS184_FILM_RUPTURE_MS=t_ms,
        CS184_FILM_RUPTURE_REFINE=refine,
        CS184_FILM_DROPLETS="1",
        CS184_FILM_RECOIL="1",
        CS184_FILM_AIR="1",
        CS184_FILM_VENT="1",
        CS184_FILM_AIR_STEP_US="10",
        CS184_FILM_VENT_STEP_US="10",
        CS184_FILM_DROP_DRAG="1",
    )
    if extra:
        env.update(extra)
    return env


def rupture_only_env(t_ms=1.8, subdiv=3, refine=0):
    return dict(
        CS184_FILM_MODEL="inertial",
        CS184_FILM_SECONDS="0",
        CS184_FILM_SPIN="0",
        CS184_FILM_GRAVITY="0",
        CS184_FILM_EVAP_NM_S="0",
        CS184_FILM_GRID="16",
        CS184_FILM_VARIATION="0",
        CS184_FILM_NM="550",
        CS184_FILM_TENSION="0.03",
        CS184_FILM_RADIUS_MM="15",
        CS184_FILM_DEFORM="1",
        CS184_FILM_DEFORM_AMP="0",
        CS184_FILM_DEFORM_REMESH_ITERS="0",
        CS184_FILM_DEFORM_SUBDIV=subdiv,
        CS184_FILM_RUPTURE="1",
        CS184_FILM_RUPTURE_X="0",
        CS184_FILM_RUPTURE_Y="0",
        CS184_FILM_RUPTURE_Z="1",
        CS184_FILM_RUPTURE_MS=t_ms,
        CS184_FILM_RUPTURE_REFINE=refine,
    )


def main():
    if len(sys.argv) < 3:
        raise SystemExit("Usage: python tests/comparison/profile_study.py EXE OUT_DIR")
    exe = Path(sys.argv[1]).resolve()
    out_dir = Path(sys.argv[2]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # P1: Stages (512x512, 800 spp).
    print("=== P1: Stages (512x512, 800 spp) ===", flush=True)
    p1_cases = [
        ("constant", dict(CS184_FILM_MODEL="constant")),
        ("fluid_0.1s", dict(CS184_FILM_MODEL="fluid", CS184_FILM_SECONDS="0.1")),
        ("inertial_0.1s", dict(CS184_FILM_MODEL="inertial", CS184_FILM_SECONDS="0.1")),
        ("deform_default", dict(CS184_FILM_MODEL="inertial", CS184_FILM_DEFORM="1")),
        ("rupture_1.8ms", rupture_only_env(t_ms=1.8, subdiv=3, refine=0)),
        ("full_rupture_1.8ms", full_rupture_env(t_ms=1.8, subdiv=3, refine=0)),
        ("full_rupture_refine3", full_rupture_env(t_ms=1.8, subdiv=3, refine=3)),
        ("rgb_constant", dict(CS184_RENDERER="cuda", CS184_FILM_MODEL="constant")),
    ]
    p1_rows = []
    for name, env in p1_cases:
        res = measure_case(exe, env, res=(512, 512), spp=800)
        if not res["ok"]:
            print(f"  {name:>22}: FAILED ({res['error']})", flush=True)
            p1_rows.append(dict(case=name, status="failed", error=res["error"]))
            continue
        s = res["stats"]
        print(
            f"  {name:>22}  wall={fmt_ms(s['wall'])}  total={fmt_ms(s['total'])}  "
            f"proc_other={fmt_ms(s['process_other'])}  compile={fmt_ms(s['compile'])}  "
            f"load={fmt_ms(s['load'])}  film={fmt_ms(s['film'])}  trace={fmt_ms(s['trace'])}",
            flush=True,
        )
        p1_rows.append(dict(case=name, status="ok", error="", **flatten_stats(s)))
    write_csv(out_dir / "p1_stages.csv", p1_rows)

    # P2: Cold start (CUDA_CACHE_DISABLE=1 vs default).
    print("\n=== P2: Cold Start (512x512, 800 spp) ===", flush=True)
    p2_cases = [
        ("constant", "default", dict(CS184_FILM_MODEL="constant", CUDA_CACHE_DISABLE=None)),
        ("constant", "cache_disabled", dict(CS184_FILM_MODEL="constant", CUDA_CACHE_DISABLE="1")),
        ("full_rupture", "default", full_rupture_env(extra=dict(CUDA_CACHE_DISABLE=None))),
        ("full_rupture", "cache_disabled", full_rupture_env(extra=dict(CUDA_CACHE_DISABLE="1"))),
    ]
    p2_rows = []
    for case, cache_mode, env in p2_cases:
        res = measure_case(exe, env, res=(512, 512), spp=800)
        if not res["ok"]:
            print(f"  {case:>14} {cache_mode:>15}: FAILED ({res['error']})", flush=True)
            p2_rows.append(dict(case=case, cache_mode=cache_mode, status="failed", error=res["error"]))
            continue
        s = res["stats"]
        print(
            f"  {case:>14} {cache_mode:>15}  load={fmt_ms(s['load'])}  "
            f"compile={fmt_ms(s['compile'])}  wall={fmt_ms(s['wall'])}",
            flush=True,
        )
        p2_rows.append(dict(case=case, cache_mode=cache_mode, status="ok", error="", **flatten_stats(s)))
    write_csv(out_dir / "p2_cold_start.csv", p2_rows)

    # P3: Tracing cost.
    print("\n=== P3: Tracing Cost ===", flush=True)
    p3_rows = []
    p3_specs = [
        ("const_spp", dict(CS184_FILM_MODEL="constant"), (512, 512), 200),
        ("const_spp", dict(CS184_FILM_MODEL="constant"), (512, 512), 800),
        ("const_spp", dict(CS184_FILM_MODEL="constant"), (512, 512), 3200),
        ("const_res", dict(CS184_FILM_MODEL="constant"), (256, 256), 800),
        ("const_res", dict(CS184_FILM_MODEL="constant"), (512, 512), 800),
        ("const_res", dict(CS184_FILM_MODEL="constant"), (1024, 1024), 800),
        ("rupture_subdiv2", full_rupture_env(subdiv=2), (512, 512), 800),
        ("rupture_subdiv3", full_rupture_env(subdiv=3), (512, 512), 800),
        ("rupture_subdiv4", full_rupture_env(subdiv=4), (512, 512), 800),
    ]
    for group, env, (w, h), spp in p3_specs:
        res = measure_case(exe, env, res=(w, h), spp=spp)
        if not res["ok"]:
            print(f"  {group:>16} {w}x{h} {spp:>4}spp: FAILED ({res['error']})", flush=True)
            p3_rows.append(dict(group=group, width=w, height=h, spp=spp, status="failed", error=res["error"]))
            continue
        s = res["stats"]
        trace_med = s["trace"][0]
        msamp_s = (w * h * spp) / (trace_med * 1e-3) / 1e6 if trace_med > 0 else None
        prims = parse_primitives(res["last"]["stdout"])
        msamp_str = f"{msamp_s:.3f}" if msamp_s is not None else "n/a"
        print(
            f"  {group:>16} {w}x{h} {spp:>4}spp  prims={prims}  "
            f"trace={fmt_ms(s['trace'])}  Msamp/s={msamp_str}",
            flush=True,
        )
        p3_rows.append(dict(
            group=group, width=w, height=h, spp=spp, status="ok", error="",
            primitives=prims, m_samples_per_s=msamp_s, **flatten_stats(s),
        ))
    write_csv(out_dir / "p3_tracing_cost.csv", p3_rows)

    # P4: Accuracy against time.
    print("\n=== P4: Accuracy Against Time ===", flush=True)
    p4_rows = []

    # P4a: Film grid 16, 32, 64, 128 (inertial, 0.1 s, VARIATION=0.35).
    p4_grid_results = {}
    for grid in (16, 32, 64, 128):
        env = dict(
            CS184_FILM_MODEL="inertial",
            CS184_FILM_SECONDS="0.1",
            CS184_FILM_VARIATION="0.35",
            CS184_FILM_GRID=grid,
        )
        res = measure_case(exe, env, res=(32, 32), spp=40)
        p4_grid_results[grid] = res
    ref_dy = None
    if p4_grid_results[128]["ok"]:
        frecs = parse_tag(p4_grid_results[128]["last"]["stdout"], "[Film]")
        if frecs:
            ref_dy = frecs[0]["delta_y"]
    print("  P4a Film grid (inertial, 0.1 s, variation=0.35):", flush=True)
    for grid in (16, 32, 64, 128):
        res = p4_grid_results[grid]
        if not res["ok"]:
            print(f"    grid={grid:>3}: FAILED ({res['error']})", flush=True)
            p4_rows.append(dict(part="film_grid", param=grid, status="failed", error=res["error"]))
            continue
        frecs = parse_tag(res["last"]["stdout"], "[Film]")
        dy = frecs[0]["delta_y"] if frecs else None
        diff = (dy - ref_dy) if (dy is not None and ref_dy is not None) else None
        t_triple = res["stats"]["film.grid"]
        diff_str = f"{diff:.6e}" if diff is not None else "n/a"
        dy_str = f"{dy:.8f}" if dy is not None else "n/a"
        print(f"    grid={grid:>3}  delta_y={dy_str}  diff_vs_128={diff_str}  film.grid={fmt_ms(t_triple)}", flush=True)
        p4_rows.append(dict(
            part="film_grid", param=grid, status="ok", error="",
            delta_y=dy, diff_vs_ref=diff,
            time_stage="film.grid",
            time_med_ms=t_triple[0], time_min_ms=t_triple[1], time_max_ms=t_triple[2],
        ))

    # P4b: Deformation subdivision 2, 3, 4 (lobe 0.35, 0.02 s).
    p4_def_results = {}
    for subdiv in (2, 3, 4):
        env = dict(
            CS184_FILM_MODEL="inertial",
            CS184_FILM_SPIN="0",
            CS184_FILM_GRAVITY="0",
            CS184_FILM_EVAP_NM_S="0",
            CS184_FILM_GRID="16",
            CS184_FILM_VARIATION="0",
            CS184_FILM_DEFORM="1",
            CS184_FILM_DEFORM_MODE="lobe",
            CS184_FILM_DEFORM_AMP="0.35",
            CS184_FILM_DEFORM_SUBDIV=subdiv,
            CS184_FILM_DEFORM_REMESH_ITERS="3",
            CS184_FILM_SECONDS="0.02",
        )
        p4_def_results[subdiv] = measure_case(exe, env, res=(32, 32), spp=40)
    ref_ne = None
    if p4_def_results[4]["ok"]:
        drecs = parse_tag(p4_def_results[4]["last"]["stdout"], "[Deform]")
        if drecs:
            ref_ne = drecs[0]["non_ellip"]
    print("  P4b Deformation (lobe, amp=0.35, 0.02 s):", flush=True)
    for subdiv in (2, 3, 4):
        res = p4_def_results[subdiv]
        if not res["ok"]:
            print(f"    subdiv={subdiv}: FAILED ({res['error']})", flush=True)
            p4_rows.append(dict(part="deform", param=subdiv, status="failed", error=res["error"]))
            continue
        drecs = parse_tag(res["last"]["stdout"], "[Deform]")
        ne = drecs[0]["non_ellip"] if drecs else None
        diff = (ne - ref_ne) if (ne is not None and ref_ne is not None) else None
        t_triple = res["stats"]["film.deform"]
        diff_str = f"{diff:.6e}" if diff is not None else "n/a"
        ne_str = f"{ne:.8g}" if ne is not None else "n/a"
        print(f"    subdiv={subdiv}  non_ellip={ne_str}  diff_vs_4={diff_str}  film.deform={fmt_ms(t_triple)}", flush=True)
        p4_rows.append(dict(
            part="deform", param=subdiv, status="ok", error="",
            non_ellip=ne, diff_vs_ref=diff,
            time_stage="film.deform",
            time_med_ms=t_triple[0], time_min_ms=t_triple[1], time_max_ms=t_triple[2],
        ))

    # P4c: Recoil (subdiv 2, 3, 4; refine 0, 3; 1.8 ms; no air).
    t_ms = 1.8
    f_area = 0.5 * (1.0 - math.cos((U_TC * t_ms * 1e-3) / RADIUS))
    exact_x = RADIUS * (f_area ** 2)
    print(f"  P4c Recoil (1.8 ms, no air, exact_Rf2={exact_x:.6e}):", flush=True)
    for refine in (0, 3):
        for subdiv in (2, 3, 4):
            env = rupture_only_env(t_ms=t_ms, subdiv=subdiv, refine=refine)
            env["CS184_FILM_RECOIL"] = "1"
            res = measure_case(exe, env, res=(32, 32), spp=40)
            if not res["ok"]:
                print(f"    refine={refine} subdiv={subdiv}: FAILED ({res['error']})", flush=True)
                p4_rows.append(dict(part="recoil", param=f"r{refine}_s{subdiv}", refine=refine,
                                    subdiv=subdiv, status="failed", error=res["error"]))
                continue
            rcrecs = parse_tag(res["last"]["stdout"], "[Recoil]")
            xz = rcrecs[0]["X"][2] if rcrecs else None
            rel_err = ((xz - exact_x) / exact_x) if (xz is not None and exact_x != 0.0) else None
            totals = [
                r["profile"]["film.rupture"] + r["profile"]["film.refine"] + r["profile"]["film.recoil"]
                for r in res["runs"]
            ]
            t_triple = (statistics.median(totals), min(totals), max(totals))
            re_str = f"{rel_err:.4e}" if rel_err is not None else "n/a"
            print(
                f"    refine={refine} subdiv={subdiv}  rel_err={re_str}  "
                f"rupture+refine+recoil={fmt_ms(t_triple)}",
                flush=True,
            )
            p4_rows.append(dict(
                part="recoil", param=f"r{refine}_s{subdiv}", refine=refine, subdiv=subdiv,
                status="ok", error="", X_z_m=xz, exact_Rf2_m=exact_x, rel_err=rel_err,
                time_stage="film.rupture+film.refine+film.recoil",
                time_med_ms=t_triple[0], time_min_ms=t_triple[1], time_max_ms=t_triple[2],
            ))

    # P4d: Samples 200, 800, 3200 at 256x256 vs 25600 spp reference.
    print("  P4d Samples (256x256, constant film, ref=25600 spp):", flush=True)
    ref_spp_res = run_once(exe, dict(CS184_FILM_MODEL="constant"), res=(256, 256), spp=25600, return_image=True)
    ref_img = ref_spp_res["img"] if ref_spp_res["ok"] else None
    if ref_img is None:
        print(f"    ref 25600 spp: FAILED ({ref_spp_res['error']})", flush=True)
        p4_rows.append(dict(part="samples", param=25600, status="failed", error=ref_spp_res["error"]))
    for spp in (200, 800, 3200):
        res = measure_case(exe, dict(CS184_FILM_MODEL="constant"), res=(256, 256), spp=spp, return_last_image=True)
        if not res["ok"]:
            print(f"    spp={spp:>4}: FAILED ({res['error']})", flush=True)
            p4_rows.append(dict(part="samples", param=spp, status="failed", error=res["error"]))
            continue
        rmse = None
        if ref_img is not None and res["last"]["img"] is not None:
            rmse = float(np.sqrt(np.mean((res["last"]["img"] - ref_img) ** 2)))
        t_triple = res["stats"]["trace"]
        rmse_str = f"{rmse:.6f}" if rmse is not None else "n/a"
        print(f"    spp={spp:>4}  rmse_255={rmse_str}  trace={fmt_ms(t_triple)}", flush=True)
        p4_rows.append(dict(
            part="samples", param=spp, status="ok", error="",
            rmse_255=rmse, time_stage="trace",
            time_med_ms=t_triple[0], time_min_ms=t_triple[1], time_max_ms=t_triple[2],
        ))
    write_csv(out_dir / "p4_accuracy_vs_time.csv", p4_rows)

    # P5: Typical animation frame (full rupture, 384x384, 800 spp).
    print("\n=== P5: Typical Animation Frame (384x384, 800 spp, full rupture) ===", flush=True)
    p5_res = measure_case(exe, full_rupture_env(), res=(384, 384), spp=800)
    p5_rows = []
    if not p5_res["ok"]:
        print(f"  FAILED ({p5_res['error']})", flush=True)
        p5_rows.append(dict(stage="all", status="failed", error=p5_res["error"]))
    else:
        s = p5_res["stats"]
        wall_med = s["wall"][0]
        share_keys = ("process_other",) + TOP_STAGES + FILM_STAGES
        entries = []
        for k in share_keys:
            med, lo, hi = s[k]
            share = (100.0 * med / wall_med) if wall_med > 0 else 0.0
            entries.append((med, share, k, lo, hi))
        entries.sort(key=lambda x: x[0], reverse=True)
        print(f"  wall={fmt_ms(s['wall'])}  total={fmt_ms(s['total'])}", flush=True)
        for med, share, k, lo, hi in entries:
            print(f"  {k:>16}  {med:9.3f} ms [{lo:.3f}..{hi:.3f}]  ({share:6.2f}% of wall)", flush=True)
            p5_rows.append(dict(
                stage=k, status="ok", error="",
                med_ms=med, min_ms=lo, max_ms=hi, share_pct=share,
                wall_med_ms=wall_med,
            ))
    write_csv(out_dir / "p5_typical_frame.csv", p5_rows)


if __name__ == "__main__":
    main()
