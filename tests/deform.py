"""Verify opt-in large non-ellipsoidal bubble mesh, remeshing, conservation, and CUDA rendering.

Run from checkout root:
    python tests/deform.py EXE [output.csv]
"""
import csv
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

exe = Path(sys.argv[1]).resolve()
rows = []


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


def deform_line_without_ms(stdout):
    for line in stdout.splitlines():
        if "[Deform]" in line:
            return " ".join(tok for tok in line.split() if not tok.startswith("ms="))
    return ""


def run(name, save_img=False, expect_deform=True, **params):
    env = {k: v for k, v in os.environ.items() if not k.startswith("CS184_")}
    env.update(
        CS184_RENDERER="spectral",
        CS184_FILM_MODEL="inertial",
        CS184_FILM_SPIN="0",
        CS184_FILM_GRAVITY="0",
        CS184_FILM_EVAP_NM_S="0",
        CS184_FILM_GRID="16",
    )
    if expect_deform:
        env["CS184_FILM_DEFORM"] = "1"
    env.update({"CS184_FILM_" + k: str(v) for k, v in params.items()})
    with tempfile.TemporaryDirectory() as tmp:
        out_png = Path(tmp) / "out.png"
        p = subprocess.run(
            [
                str(exe),
                "-s", "40",
                "-a", "40", "0",
                "-r", "64", "64",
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
        assert p.returncode == 0 and "ms tracing" in p.stdout, p.stdout
        img = np.asarray(Image.open(out_png).convert("RGB"), dtype=np.float32) if save_img else None

    deform_recs = parse_tag(p.stdout, "[Deform]")
    if not expect_deform:
        assert not deform_recs, f"Expected no [Deform] output by default, got {deform_recs}"
        return None, None, None, img, None

    assert len(deform_recs) == 1, p.stdout
    rec = deform_recs[0]
    # Independently check transfer from the spherical grid using the two
    # area-weighted means. Both diagnostics round thickness to 0.001 nm.
    source, = parse_tag(p.stdout, "[Film]")
    assert abs(rec["mean_nm"] * rec["area_ratio"] - source["mean_nm"]) < .003
    assert rec["verts"] - rec["edges"] + rec["faces"] == 2
    assert rec["min_nm"] > 0
    row = dict(case=name, seconds=(float(params["SECONDS"]) if "SECONDS" in params else ""), **rec)
    return row, f"{name} {rec}", rec, img, deform_line_without_ms(p.stdout)


def expect_fail(name, expected_msg="Deformable bubble mesh broke down", **params):
    env = {k: v for k, v in os.environ.items() if not k.startswith("CS184_")}
    env.update(
        CS184_RENDERER="spectral",
        CS184_FILM_MODEL="inertial",
        CS184_FILM_SPIN="0",
        CS184_FILM_GRAVITY="0",
        CS184_FILM_EVAP_NM_S="0",
        CS184_FILM_GRID="16",
        CS184_FILM_DEFORM="1",
    )
    env.update({"CS184_FILM_" + k: str(v) for k, v in params.items()})
    with tempfile.TemporaryDirectory() as tmp:
        out_png = Path(tmp) / "out.png"
        p = subprocess.run(
            [
                str(exe),
                "-s", "40",
                "-a", "40", "0",
                "-r", "32", "32",
                "-m", "6",
                "-l", "1",
                "-c", "tests/comparison/bubble.cam",
                "-f", out_png.as_posix(),
                "tests/comparison/bubble.dae",
            ],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    combined = p.stdout + "\n" + p.stderr
    assert p.returncode != 0, f"Expected failure for {name}, but command succeeded:\n{combined}"
    assert expected_msg in combined, f"Expected {expected_msg!r} in failure output for {name}, got:\n{combined}"
    return None, f"rejected_ok {name}: exit={p.returncode}", None, None, None


def assert_accepted_common(name, rec):
    assert rec["nonmanifold"] == 0, f"{name}: nonmanifold={rec['nonmanifold']}"
    assert abs(rec["liquid_err"]) < 1e-9, f"Liquid conservation violated for {name}: {rec['liquid_err']}"
    assert abs(rec["soap_err"]) < 1e-9, f"Soap conservation violated for {name}: {rec['soap_err']}"
    assert abs(rec["vol_err"]) < 1e-6, f"Volume conservation violated for {name}: {rec['vol_err']}"


def main():
    specs = [
        ("run", "default_off", dict(expect_deform=False, SECONDS=0.0)),
        ("run", "rest_sphere", dict(save_img=True, SECONDS=0.0, DEFORM_AMP=0.0, DEFORM_SUBDIV=3)),
        ("run", "mode_lobe", dict(save_img=True, SECONDS=0.0, DEFORM_MODE="lobe", DEFORM_AMP=0.35, DEFORM_SUBDIV=3, DEFORM_REMESH_ITERS=3)),
        ("run", "mode_pear", dict(SECONDS=0.0, DEFORM_MODE="pear", DEFORM_AMP=0.35, DEFORM_SUBDIV=3, DEFORM_REMESH_ITERS=3)),
        ("run", "mode_peanut", dict(SECONDS=0.0, DEFORM_MODE="peanut", DEFORM_AMP=0.35, DEFORM_SUBDIV=3, DEFORM_REMESH_ITERS=3)),
        ("run", "lobe_no_remesh", dict(SECONDS=0.0, DEFORM_MODE="lobe", DEFORM_AMP=0.45, DEFORM_SUBDIV=3, DEFORM_REMESH_ITERS=0)),
        ("run", "lobe_with_remesh", dict(SECONDS=0.0, DEFORM_MODE="lobe", DEFORM_AMP=0.45, DEFORM_SUBDIV=3, DEFORM_REMESH_ITERS=4)),
        ("run", "lobe_evolve", dict(SECONDS=0.008, DEFORM_MODE="lobe", DEFORM_AMP=0.35, DEFORM_SUBDIV=3, DEFORM_REMESH_ITERS=3, DEFORM_DAMPING=0.08)),
        ("run", "det_a", dict(SECONDS=0.004, DEFORM_MODE="pear", DEFORM_AMP=0.35, DEFORM_SUBDIV=2, DEFORM_REMESH_ITERS=2)),
        ("run", "det_b", dict(SECONDS=0.004, DEFORM_MODE="pear", DEFORM_AMP=0.35, DEFORM_SUBDIV=2, DEFORM_REMESH_ITERS=2)),
        # Item 1: formerly failing cases that must now succeed.
        ("run", "breakdown_lobe_035_01", dict(DEFORM_MODE="lobe", DEFORM_AMP=0.35, SECONDS=0.1, DEFORM_SUBDIV=3, DEFORM_REMESH_ITERS=3)),
        ("run", "breakdown_peanut_035_0008", dict(DEFORM_MODE="peanut", DEFORM_AMP=0.35, SECONDS=0.008, DEFORM_SUBDIV=3, DEFORM_REMESH_ITERS=3)),
        # Item 2: additional accepted cases.
        ("run", "accept_pear_035_01", dict(DEFORM_MODE="pear", DEFORM_AMP=0.35, SECONDS=0.1, DEFORM_SUBDIV=3, DEFORM_REMESH_ITERS=3)),
        ("run", "accept_peanut_035_01", dict(DEFORM_MODE="peanut", DEFORM_AMP=0.35, SECONDS=0.1, DEFORM_SUBDIV=3, DEFORM_REMESH_ITERS=3)),
        ("run", "accept_lobe_035_05", dict(DEFORM_MODE="lobe", DEFORM_AMP=0.35, SECONDS=0.5, DEFORM_SUBDIV=3, DEFORM_REMESH_ITERS=3)),
        ("run", "accept_lobe_06_01", dict(DEFORM_MODE="lobe", DEFORM_AMP=0.6, SECONDS=0.1, DEFORM_SUBDIV=3, DEFORM_REMESH_ITERS=3)),
        ("run", "accept_pear_06_01", dict(DEFORM_MODE="pear", DEFORM_AMP=0.6, SECONDS=0.1, DEFORM_SUBDIV=3, DEFORM_REMESH_ITERS=3)),
        ("run", "accept_peanut_06_01", dict(DEFORM_MODE="peanut", DEFORM_AMP=0.6, SECONDS=0.1, DEFORM_SUBDIV=3, DEFORM_REMESH_ITERS=3)),
        ("run", "accept_lobe_neg035_01", dict(DEFORM_MODE="lobe", DEFORM_AMP=-0.35, SECONDS=0.1, DEFORM_SUBDIV=3, DEFORM_REMESH_ITERS=3)),
        ("run", "accept_lobe_035_01_sub4", dict(DEFORM_MODE="lobe", DEFORM_AMP=0.35, SECONDS=0.1, DEFORM_SUBDIV=4, DEFORM_REMESH_ITERS=3)),
        # Existing accepted cases.
        ("run", "accept_lobe_035_0008", dict(DEFORM_MODE="lobe", DEFORM_AMP=0.35, SECONDS=0.008, DEFORM_SUBDIV=3, DEFORM_REMESH_ITERS=3)),
        ("run", "accept_lobe_01_01", dict(DEFORM_MODE="lobe", DEFORM_AMP=0.1, SECONDS=0.1, DEFORM_SUBDIV=3, DEFORM_REMESH_ITERS=3)),
        ("run", "accept_amp0_0", dict(DEFORM_MODE="lobe", DEFORM_AMP=0.0, SECONDS=0.0, DEFORM_SUBDIV=3, DEFORM_REMESH_ITERS=3)),
        # Item 4: uniform stays uniform.
        ("run", "uniform_lobe_035_01", dict(VARIATION=0, DEFORM_MODE="lobe", DEFORM_AMP=0.35, SECONDS=0.1, DEFORM_SUBDIV=3, DEFORM_REMESH_ITERS=3)),
        # Item 6: default settings run (mode, amplitude, time, subdivision, remesh count unset).
        ("run", "default_settings", dict()),
        # Item 5: remaining rejected deep-dent case.
        ("fail", "reject_pear_neg06_003", dict(DEFORM_MODE="pear", DEFORM_AMP=-0.6, SECONDS=0.03, DEFORM_SUBDIV=3, DEFORM_REMESH_ITERS=3)),
        # DEFORM_SUBSTEPS checks.
        ("run", "substeps_unset_002", dict(DEFORM_MODE="lobe", DEFORM_AMP=0.35, SECONDS=0.02, DEFORM_SUBDIV=3, DEFORM_REMESH_ITERS=3)),
        ("run", "substeps_1_002", dict(DEFORM_MODE="lobe", DEFORM_AMP=0.35, SECONDS=0.02, DEFORM_SUBDIV=3, DEFORM_REMESH_ITERS=3, DEFORM_SUBSTEPS=1)),
        ("run", "substeps_4_002", dict(DEFORM_MODE="lobe", DEFORM_AMP=0.35, SECONDS=0.02, DEFORM_SUBDIV=3, DEFORM_REMESH_ITERS=3, DEFORM_SUBSTEPS=4)),
        ("fail", "reject_substeps_0", dict(expected_msg="CS184_FILM_DEFORM_SUBSTEPS", DEFORM_SUBSTEPS=0)),
        ("fail", "reject_substeps_17", dict(expected_msg="CS184_FILM_DEFORM_SUBSTEPS", DEFORM_SUBSTEPS=17)),
        ("fail", "reject_substeps_1_5", dict(expected_msg="CS184_FILM_DEFORM_SUBSTEPS", DEFORM_SUBSTEPS=1.5)),
        ("fail", "reject_substeps_abc", dict(expected_msg="CS184_FILM_DEFORM_SUBSTEPS", DEFORM_SUBSTEPS="abc")),
    ]

    results = {}
    raw_lines = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [
            (
                name,
                pool.submit(run if kind == "run" else expect_fail, name, **kwargs),
            )
            for kind, name, kwargs in specs
        ]
        for name, fut in futures:
            row, line, rec, img, raw_line = fut.result()
            if row is not None:
                rows.append(row)
            if line is not None:
                print(line, flush=True)
            results[name] = (rec, img)
            raw_lines[name] = raw_line

    # 2. Rest icosphere check (amp = 0): exact volume, near-zero non-ellipsoidal residual,
    #    closed manifold, and exact liquid/surfactant conservation.
    rest, rest_img = results["rest_sphere"]
    assert_accepted_common("rest_sphere", rest)
    assert abs(rest["vol_err"]) < 1e-9
    assert rest["sphericity"] > 0.99
    assert rest["non_ellip"] < 1e-2
    assert abs(rest["liquid_err"]) < 1e-10
    assert abs(rest["soap_err"]) < 1e-10

    # 3. Large non-ellipsoidal deformations across all three modes with real remeshing.
    for mode in ("lobe", "pear", "peanut"):
        name = f"mode_{mode}"
        rec, _ = results[name]
        assert_accepted_common(name, rec)
        assert rec["non_ellip"] > 0.02, f"Expected non-ellipsoidal residual > 0.02 for {mode}, got {rec['non_ellip']}"
        assert rec["sphericity"] < 0.985, f"Expected deformed sphericity < 0.985 for {mode}, got {rec['sphericity']}"
        ops = rec["splits"] + rec["collapses"] + rec["flips"]
        assert ops > 0, f"Expected real remeshing ops for {mode}, got {ops}"
        assert rec["min_quality"] > 0.05

    diff = float(np.mean(np.abs(results["mode_lobe"][1] - rest_img)))
    assert diff > 0.5, f"Expected deformed render to differ from rest sphere, got {diff}"

    # 4. A/B check: remeshing disabled vs enabled on the same large deformation.
    no_remesh, _ = results["lobe_no_remesh"]
    with_remesh, _ = results["lobe_with_remesh"]
    assert_accepted_common("lobe_no_remesh", no_remesh)
    assert_accepted_common("lobe_with_remesh", with_remesh)
    assert no_remesh["splits"] == 0 and no_remesh["collapses"] == 0 and no_remesh["flips"] == 0
    assert with_remesh["splits"] + with_remesh["collapses"] + with_remesh["flips"] > 0

    # 5. Dynamic time evolution under surface tension + damping + remeshing.
    dyn, _ = results["lobe_evolve"]
    assert_accepted_common("lobe_evolve", dyn)
    assert dyn["area_ratio"] > 1.0
    assert dyn["min_quality"] > 0.05

    # 6. Determinism check: identical settings yield identical diagnostics.
    det_a, _ = results["det_a"]
    det_b, _ = results["det_b"]
    assert_accepted_common("det_a", det_a)
    assert_accepted_common("det_b", det_b)
    for k in ("verts", "faces", "edges", "splits", "collapses", "flips", "vol_err", "liquid_err", "soap_err", "non_ellip"):
        assert det_a[k] == det_b[k], f"Non-deterministic {k}: {det_a[k]} vs {det_b[k]}"

    # 7. Accepted operating regimes (items 1 and 2) with tighter quality,
    #    thickness-ratio, and long-time area-ratio bounds.
    for name, secs in (
        ("breakdown_lobe_035_01", 0.1),
        ("breakdown_peanut_035_0008", 0.008),
        ("accept_pear_035_01", 0.1),
        ("accept_peanut_035_01", 0.1),
        ("accept_lobe_035_05", 0.5),
        ("accept_lobe_06_01", 0.1),
        ("accept_pear_06_01", 0.1),
        ("accept_peanut_06_01", 0.1),
        ("accept_lobe_neg035_01", 0.1),
        ("accept_lobe_035_01_sub4", 0.1),
    ):
        acc, _ = results[name]
        assert_accepted_common(name, acc)
        ratio = acc["max_nm"] / acc["mean_nm"]
        assert ratio <= 8.0, f"{name}: thickness ratio {ratio}"
        assert acc["min_quality"] >= 0.2, f"{name}: min_quality {acc['min_quality']}"
        if secs >= 0.1:
            assert acc["area_ratio"] < 1.02, f"{name}: area_ratio {acc['area_ratio']}"

    for name in ("accept_lobe_035_0008", "accept_lobe_01_01", "accept_amp0_0", "default_settings"):
        acc, _ = results[name]
        assert_accepted_common(name, acc)
        assert acc["max_nm"] / acc["mean_nm"] <= 20.0, f"{name}: thickness ratio {acc['max_nm'] / acc['mean_nm']}"
        assert acc["min_quality"] >= 0.01, f"{name}: min_quality {acc['min_quality']}"

    uni, _ = results["uniform_lobe_035_01"]
    assert_accepted_common("uniform_lobe_035_01", uni)
    assert uni["max_nm"] / uni["mean_nm"] <= 3.0, f"uniform_lobe_035_01: thickness ratio {uni['max_nm'] / uni['mean_nm']}"
    assert uni["min_quality"] >= 0.01, f"uniform_lobe_035_01: min_quality {uni['min_quality']}"

    # 8. DEFORM_SUBSTEPS checks: 1 matches unset (ignoring ms), 4 changes non_ellip < 5%.
    sub_unset, _ = results["substeps_unset_002"]
    sub_1, _ = results["substeps_1_002"]
    sub_4, _ = results["substeps_4_002"]
    assert_accepted_common("substeps_unset_002", sub_unset)
    assert_accepted_common("substeps_1_002", sub_1)
    assert_accepted_common("substeps_4_002", sub_4)
    assert raw_lines["substeps_1_002"] == raw_lines["substeps_unset_002"], (
        f"DEFORM_SUBSTEPS=1 differed from unset:\n"
        f"{raw_lines['substeps_1_002']}\nvs\n{raw_lines['substeps_unset_002']}"
    )
    rel_non_ellip = abs(sub_4["non_ellip"] - sub_unset["non_ellip"]) / max(abs(sub_unset["non_ellip"]), 1e-30)
    assert rel_non_ellip < 0.05, f"DEFORM_SUBSTEPS=4 changed non_ellip by {rel_non_ellip:.4%}"

    print("Passed default-off, rest, non-ellipsoidal modes, remeshing conservation, evolution, determinism, breakdown, substeps, and render checks")
    if len(sys.argv) > 2:
        out_csv = Path(sys.argv[2])
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
