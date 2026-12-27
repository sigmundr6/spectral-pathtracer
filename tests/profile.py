"""Verify opt-in CS184_PROFILE stage timing output.

Run from checkout root:
    python tests/profile.py EXE
"""
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

exe = Path(sys.argv[1]).resolve()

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
)
ALL_KEYS = ("total",) + TOP_STAGES + ("other",) + FILM_STAGES + ("film.other",)


def base_env():
    return {k: v for k, v in os.environ.items() if not k.startswith("CS184_")}


def parse_profile(stdout):
    lines = [ln for ln in stdout.splitlines() if ln.startswith("[Profile] ")]
    if not lines:
        return []
    out = []
    for line in lines:
        rec = {}
        for tok in line.split("[Profile] ", 1)[1].split():
            k, v = tok.split("=", 1)
            rec[k] = float(v)
        out.append(rec)
    return out


def parse_trace_ms(stdout):
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s+ms tracing", stdout)
    return float(m.group(1)) if m else None


def normalize_log(stdout):
    out = []
    for line in stdout.splitlines():
        if (line.startswith("[Profile] ") or line.startswith("[ShaderCache] ")
                or line.startswith("[Launches] ")):
            continue
        line = re.sub(r"\b\w*ms=[^\s]+", "<ms>", line)
        line = re.sub(r"([0-9]+(?:\.[0-9]+)?)\s+ms tracing", "<trace> ms tracing", line)
        out.append(line)
    return "\n".join(out)


def run_raw(env_overrides, scene="tests/comparison/bubble.dae",
            cam="tests/comparison/bubble.cam", res=(32, 32), spp=40):
    env = base_env()
    env.update(
        CS184_RENDERER="spectral",
        CS184_FILM_MODEL="fluid",
        CS184_FILM_SECONDS="0.02",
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
        png_bytes = out_png.read_bytes() if (p.returncode == 0 and out_png.exists()) else None
    return p, png_bytes


def run_ok(name, **env_overrides):
    p, png_bytes = run_raw(env_overrides)
    combined = (p.stdout or "") + "\n" + (p.stderr or "")
    assert p.returncode == 0 and "ms tracing" in combined, f"{name} failed:\n{combined}"
    assert png_bytes is not None, f"{name} did not produce PNG"
    return p.stdout, png_bytes


def check_profile_record(name, stdout):
    recs = parse_profile(stdout)
    assert len(recs) == 1, f"{name}: expected 1 [Profile] line, got {len(recs)}"
    rec = recs[0]
    for key in ALL_KEYS:
        assert key in rec, f"{name}: missing stage {key}"
        val = rec[key]
        assert math.isfinite(val), f"{name}: {key}={val} is not finite"
        assert val >= -0.01, f"{name}: {key}={val} is below -0.01"

    top_sum = sum(rec[k] for k in TOP_STAGES) + rec["other"]
    assert abs(top_sum - rec["total"]) <= 0.1, (
        f"{name}: top stages + other = {top_sum:.4f} != total {rec['total']:.4f}"
    )
    film_sum = sum(rec[k] for k in FILM_STAGES) + rec["film.other"]
    assert abs(film_sum - rec["film"]) <= 0.1, (
        f"{name}: film.* + film.other = {film_sum:.4f} != film {rec['film']:.4f}"
    )

    trace_ms = parse_trace_ms(stdout)
    assert trace_ms is not None, f"{name}: missing ms tracing value"
    tol = max(1.0, 0.05 * trace_ms)
    assert abs(rec["trace"] - trace_ms) <= tol, (
        f"{name}: profile trace={rec['trace']:.3f} vs ms tracing={trace_ms:.3f} (tol={tol:.3f})"
    )
    return rec


def expect_fail(name, **env_overrides):
    p, _ = run_raw(env_overrides)
    combined = (p.stdout or "") + "\n" + (p.stderr or "")
    assert p.returncode != 0, f"{name}: expected failure, got rc=0"
    assert "CS184_PROFILE" in combined, f"{name}: error did not name CS184_PROFILE:\n{combined}"
    print(f"PASS {name}: rejected as expected", flush=True)


def main():
    full_env = dict(
        CS184_FILM_MODEL="fluid",
        CS184_FILM_SECONDS="0.02",
        CS184_FILM_GRID="16",
        CS184_FILM_GRAVITY="0",
        CS184_FILM_EVAP_NM_S="0",
        CS184_FILM_DEFORM="1",
        CS184_FILM_DEFORM_SUBDIV="2",
        CS184_FILM_DEFORM_AMP="0",
        CS184_FILM_DEFORM_REMESH_ITERS="0",
        CS184_FILM_RUPTURE="1",
        CS184_FILM_RUPTURE_MS="1.8",
        CS184_FILM_DROPLETS="1",
        CS184_FILM_RECOIL="1",
        CS184_FILM_AIR="1",
        CS184_FILM_VENT="1",
        CS184_FILM_AIR_STEP_US="10",
        CS184_FILM_VENT_STEP_US="10",
        CS184_FILM_DROP_DRAG="1",
    )

    # Off vs 0 vs 1 identity on full case.
    out_unset, png_unset = run_ok("full_unset", CS184_PROFILE=None, **full_env)
    out_zero, png_zero = run_ok("full_0", CS184_PROFILE="0", **full_env)
    out_one, png_one = run_ok("full_1", CS184_PROFILE="1", **full_env)

    assert not parse_profile(out_unset), "unset emitted [Profile]"
    assert not parse_profile(out_zero), "CS184_PROFILE=0 emitted [Profile]"
    assert png_unset == png_zero, "PNG mismatch between unset and CS184_PROFILE=0"
    assert png_unset == png_one, "PNG mismatch between unset and CS184_PROFILE=1"
    assert normalize_log(out_unset) == normalize_log(out_zero), "log mismatch between unset and 0"
    assert normalize_log(out_unset) == normalize_log(out_one), "log mismatch between unset and 1"
    print("PASS off/0/1 PNG and normalized log identity", flush=True)

    # Check full profile record.
    rec_full = check_profile_record("full_1", out_one)
    assert rec_full["film.rupture"] > 0.0, f"expected film.rupture > 0, got {rec_full['film.rupture']}"
    assert rec_full["film.recoil"] > 0.0, f"expected film.recoil > 0, got {rec_full['film.recoil']}"
    assert rec_full["film.droplets"] > 0.0, f"expected film.droplets > 0, got {rec_full['film.droplets']}"
    print(f"PASS full_1 profile sums and active stages: {rec_full}", flush=True)

    # Check disabled stages are 0 when those features are off.
    out_basic, _ = run_ok(
        "basic_fluid_on",
        CS184_PROFILE="on",
        CS184_FILM_MODEL="fluid",
        CS184_FILM_SECONDS="0.02",
        CS184_FILM_GRID="16",
    )
    rec_basic = check_profile_record("basic_fluid_on", out_basic)
    assert rec_basic["film.rupture"] == 0.0, f"expected film.rupture == 0, got {rec_basic['film.rupture']}"
    assert rec_basic["film.recoil"] == 0.0, f"expected film.recoil == 0, got {rec_basic['film.recoil']}"
    assert rec_basic["film.droplets"] == 0.0, f"expected film.droplets == 0, got {rec_basic['film.droplets']}"
    print("PASS basic_fluid_on inactive stages are 0", flush=True)

    # Reject invalid values.
    expect_fail("reject_2", CS184_PROFILE="2")
    expect_fail("reject_yes", CS184_PROFILE="yes")


if __name__ == "__main__":
    main()
