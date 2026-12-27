"""Standalone CPU verification for hinged paired binoculars and 3-axis collimation.

Usage:
    python tests/hinge.py PATH_TO_OPTICS_ASSEMBLE_EXE
"""

from __future__ import annotations

import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile

_NUM = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_RAD_TO_ARCMIN = (180.0 * 60.0) / math.pi
_RAD_TO_DEG = 180.0 / math.pi
_HINGE_RADIUS = 42.0


def run_cli(exe: Path, args: list[str], expect_ok: bool = True) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        [str(exe), *args],
        shell=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120.0,
    )
    if expect_ok:
        assert proc.returncode == 0, (
            f"CLI failed ({proc.returncode}): {args}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    else:
        assert proc.returncode != 0, f"CLI unexpectedly succeeded: {args}\nSTDOUT:\n{proc.stdout}"
        assert proc.stderr.strip(), f"Expected error message on stderr for {args}"
    return proc


def parse_kv(stdout: str, key: str) -> str:
    m = re.search(rf"^{re.escape(key)}:\s*(.+)$", stdout, re.MULTILINE)
    assert m is not None, f"Missing '{key}:' in stdout:\n{stdout}"
    return m.group(1).strip()


def parse_vec3(stdout: str, key: str) -> tuple[float, float, float]:
    val = parse_kv(stdout, key)
    m = re.fullmatch(rf"\(\s*({_NUM}),\s*({_NUM}),\s*({_NUM})\s*\)\s*mm", val)
    assert m is not None, f"Bad vec3 '{key}': {val!r}"
    return float(m.group(1)), float(m.group(2)), float(m.group(3))


def parse_pair_nums(stdout: str, key: str, k1: str, k2: str) -> tuple[float, float]:
    val = parse_kv(stdout, key)
    m = re.fullmatch(rf"{k1}=({_NUM})\s+{k2}=({_NUM})", val)
    assert m is not None, f"Bad '{key}': {val!r}"
    return float(m.group(1)), float(m.group(2))


def parse_triple_nums(stdout: str, key: str) -> tuple[float, float, float]:
    val = parse_kv(stdout, key)
    m = re.fullmatch(rf"left=({_NUM})\s+right=({_NUM})\s+pair=({_NUM})", val)
    assert m is not None, f"Bad '{key}': {val!r}"
    return float(m.group(1)), float(m.group(2)), float(m.group(3))


def parse_hinge_samples(stdout: str) -> list[tuple[float, float, float, float]]:
    samples: list[tuple[float, float, float, float]] = []
    pat = re.compile(
        rf"^hinge_sample:\s*ipd=({_NUM})\s+left=({_NUM})\s+right=({_NUM})\s+pair=({_NUM})$"
    )
    for line in stdout.splitlines():
        if line.startswith("hinge_sample:"):
            m = pat.fullmatch(line.strip())
            assert m is not None, f"Bad hinge_sample line: {line!r}"
            samples.append((float(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4))))
    return samples


def parse_rays(path: Path) -> list[dict]:
    rays: dict[int, dict] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        toks = raw.strip().split()
        if not toks:
            continue
        cmd = toks[0]
        if cmd == "ray":
            idx = int(toks[1])
            rays[idx] = {
                "index": idx,
                "start": (float(toks[2]), float(toks[3]), float(toks[4])),
                "dir": (float(toks[5]), float(toks[6]), float(toks[7])),
                "points": [],
                "term": "",
                "refr": 0,
                "refl": 0,
            }
        elif cmd == "point":
            idx = int(toks[1])
            rays[idx]["points"].append({
                "pos": (float(toks[3]), float(toks[4]), float(toks[5])),
                "event": toks[6],
                "part": toks[7],
                "surface": toks[8],
            })
        elif cmd == "end":
            idx = int(toks[1])
            rays[idx]["term"] = toks[2]
            rays[idx]["refr"] = int(toks[3])
            rays[idx]["refl"] = int(toks[4])
    return [rays[i] for i in sorted(rays)]


def parse_obj_parts(path: Path) -> dict[str, list[tuple[float, float, float]]]:
    parts: dict[str, list[tuple[float, float, float]]] = {}
    cur = ""
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line.startswith("o "):
            cur = line[2:].strip()
            parts.setdefault(cur, [])
        elif line.startswith("v ") and cur:
            toks = line.split()
            parts[cur].append((float(toks[1]), float(toks[2]), float(toks[3])))
    return parts


def parse_optics_counts(path: Path) -> tuple[int, int]:
    caps = 0
    tris = 0
    for raw in path.read_text(encoding="utf-8").splitlines():
        if raw.startswith("cap "):
            caps += 1
        elif raw.startswith("tri "):
            tris += 1
    return caps, tris


def vnorm(v: tuple[float, float, float]) -> tuple[float, float, float]:
    n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    assert n > 0.0
    return (v[0] / n, v[1] / n, v[2] / n)


def vdist(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def ray_axis_errors(rays: list[dict], design: str) -> tuple[float, float, float]:
    assert len(rays) == 8
    left_dirs = []
    right_dirs = []
    expected_refl = 6 if design == "roof" else 4
    for i, r in enumerate(rays):
        assert r["index"] == i
        assert r["term"] == "escape"
        assert r["refr"] == 15
        assert r["refl"] == expected_refl
        assert abs(r["dir"][0]) < 1e-12
        assert abs(r["dir"][1]) < 1e-12
        assert abs(r["dir"][2] + 1.0) < 1e-12
        prefix = "right_" if i < 4 else "left_"
        hits = [pt["part"] for pt in r["points"] if pt["event"] in ("refract", "reflect", "tir")]
        assert hits and all(p.startswith(prefix) for p in hits)
        p0 = r["points"][-2]["pos"]
        p1 = r["points"][-1]["pos"]
        d = vnorm((p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]))
        assert d[2] < 0.0
        (right_dirs if i < 4 else left_dirs).append(d)
    ml = vnorm(tuple(sum(d[k] for d in left_dirs) for k in range(3)))
    mr = vnorm(tuple(sum(d[k] for d in right_dirs) for k in range(3)))
    hL = math.atan2(ml[0], -ml[2]) * _RAD_TO_ARCMIN
    vL = math.atan2(ml[1], -ml[2]) * _RAD_TO_ARCMIN
    hR = math.atan2(mr[0], -mr[2]) * _RAD_TO_ARCMIN
    vR = math.atan2(mr[1], -mr[2]) * _RAD_TO_ARCMIN
    return math.hypot(hL, vL), math.hypot(hR, vR), math.hypot(hR - hL, vR - vL)


def expected_sweep_ipds(selected_ipd: float) -> list[float]:
    vals = [float(i) for i in range(60, 76)] + [selected_ipd]
    vals.sort()
    out: list[float] = []
    for v in vals:
        if not out or abs(v - out[-1]) > 1e-12:
            out.append(v)
    return out


def check_geometry_and_contract(exe: Path, tmp: Path, design: str, large_porro: bool, ipd: float) -> dict:
    tag = f"{design}_{'8x40' if large_porro else '8x25'}_{ipd:g}"
    opt = tmp / f"{tag}.optics"
    obj = tmp / f"{tag}.obj"
    rays_p = tmp / f"{tag}.rays"
    args = ["--design", design, "--pair", "--hinge", "--ipd", f"{ipd:g}",
            "--out", str(opt), "--obj", str(obj), "--rays", str(rays_p)]
    if large_porro:
        args.append("--large-porro")
    proc = run_cli(exe, args)

    assert parse_kv(proc.stdout, "mode") == "pair"
    assert parse_kv(proc.stdout, "collimation_status") == "measured"
    rad = float(parse_kv(proc.stdout, "hinge_radius_mm"))
    ang_deg = float(parse_kv(proc.stdout, "hinge_angle_deg"))
    assert abs(rad - _HINGE_RADIUS) < 1e-9
    expected_theta = math.acos(ipd / (2.0 * _HINGE_RADIUS))
    assert abs(ang_deg - expected_theta * _RAD_TO_DEG) < 1e-4

    le = parse_vec3(proc.stdout, "left_eye")
    re_ = parse_vec3(proc.stdout, "right_eye")
    lo = parse_vec3(proc.stdout, "left_objective")
    ro = parse_vec3(proc.stdout, "right_objective")

    assert abs(math.hypot(le[0], le[1]) - _HINGE_RADIUS) < 1e-6
    assert abs(math.hypot(re_[0], re_[1]) - _HINGE_RADIUS) < 1e-6
    assert abs(le[0] - _HINGE_RADIUS * math.cos(expected_theta)) < 1e-6
    assert abs(le[1] + _HINGE_RADIUS * math.sin(expected_theta)) < 1e-6
    assert abs(le[0] + re_[0]) < 1e-6
    assert abs(le[1] - re_[1]) < 1e-6
    assert abs(le[2] - re_[2]) < 1e-6
    assert abs((le[0] - re_[0]) - ipd) < 1e-6

    lcorr = parse_pair_nums(proc.stdout, "hinge_left_correction_arcmin", "yaw", "pitch")
    rcorr = parse_pair_nums(proc.stdout, "hinge_right_correction_arcmin", "yaw", "pitch")
    assert lcorr == (0.0, 0.0) and rcorr == (0.0, 0.0)

    samples = parse_hinge_samples(proc.stdout)
    exp_ipds = expected_sweep_ipds(ipd)
    assert len(samples) == len(exp_ipds), f"{tag}: expected {len(exp_ipds)} samples, got {len(samples)}"
    for s, e in zip(samples, exp_ipds):
        assert abs(s[0] - e) < 1e-9

    rays = parse_rays(rays_p)
    l_err, r_err, p_err = ray_axis_errors(rays, design)
    assert l_err < 1e-3 and r_err < 1e-3 and p_err < 1e-3

    # Match chosen IPD sample against actual ray errors.
    match = [s for s in samples if abs(s[0] - ipd) < 1e-9]
    assert len(match) == 1
    assert abs(match[0][1] - l_err) < 1e-4
    assert abs(match[0][2] - r_err) < 1e-4
    assert abs(match[0][3] - p_err) < 1e-4

    # Verify clearance & stationary drum + rotated bridge arms in OBJ.
    parts = parse_obj_parts(obj)
    assert "housing_focus_drum" in parts
    assert "left_housing_bridge" in parts
    assert "right_housing_bridge" in parts
    for name, verts in parts.items():
        if name.startswith("right_"):
            assert all(v[0] < 0.0 for v in verts), f"{tag}: {name} crosses center plane"
        elif name.startswith("left_"):
            assert all(v[0] > 0.0 for v in verts), f"{tag}: {name} crosses center plane"

    caps, tris = parse_optics_counts(opt)
    assert caps > 0 and tris > 0
    return {
        "drum": parts["housing_focus_drum"],
        "eye_to_obj": vdist(re_, ro),
        "left_eye_to_obj": vdist(le, lo),
        "ro_dist_xy": math.hypot(ro[0] - re_[0], ro[1] - re_[1]),
    }


def check_fixed_geometry_across_ipds(exe: Path, tmp: Path, design: str, large_porro: bool) -> None:
    d60 = check_geometry_and_contract(exe, tmp, design, large_porro, 60.0)
    d635 = check_geometry_and_contract(exe, tmp, design, large_porro, 63.5)
    d75 = check_geometry_and_contract(exe, tmp, design, large_porro, 75.0)
    for a, b in ((d60, d635), (d60, d75)):
        assert abs(a["eye_to_obj"] - b["eye_to_obj"]) < 1e-6
        assert abs(a["left_eye_to_obj"] - b["left_eye_to_obj"]) < 1e-6
        assert abs(a["ro_dist_xy"] - b["ro_dist_xy"]) < 1e-6
        assert len(a["drum"]) == len(b["drum"])
        max_drum_diff = max(vdist(va, vb) for va, vb in zip(a["drum"], b["drum"]))
        assert max_drum_diff < 1e-6, f"Stationary focus drum moved by {max_drum_diff} mm"
    label = f"{design}_{'8x40' if large_porro else '8x25'}"
    print(f"PASS hinge layout & fixed geometry {label} (ipd 60, 63.5, 75)")


def check_common_mode_and_asymmetric(exe: Path, tmp: Path, design: str, large_porro: bool) -> None:
    tag = f"{design}_{'8x40' if large_porro else '8x25'}"
    base_extra = ["--large-porro"] if large_porro else []

    # 1. Equal nonzero errors in both barrels (common-mode: pair error ~0, per-eye large).
    eq_yaw, eq_pitch = 3.0, -2.5
    cm_opt = tmp / f"{tag}_cm_m.optics"
    cm_rays = tmp / f"{tag}_cm_m.rays"
    proc_cm = run_cli(exe, [
        "--design", design, "--pair", "--hinge", *base_extra,
        "--ipd", "64",
        "--right-yaw-arcmin", str(eq_yaw), "--right-pitch-arcmin", str(eq_pitch),
        "--yaw-arcmin", str(eq_yaw), "--pitch-arcmin", str(eq_pitch),
        "--out", str(cm_opt), "--rays", str(cm_rays),
    ])
    assert parse_kv(proc_cm.stdout, "collimation_status") == "measured"
    cm_before = parse_triple_nums(proc_cm.stdout, "hinge_before_arcmin")
    cm_after = parse_triple_nums(proc_cm.stdout, "hinge_after_arcmin")
    assert cm_before == cm_after
    assert cm_before[0] > 3.0 and cm_before[1] > 3.0, f"{tag}: common-mode missed per-eye error: {cm_before}"
    assert parse_pair_nums(proc_cm.stdout, "hinge_left_correction_arcmin", "yaw", "pitch") == (0.0, 0.0)
    assert parse_pair_nums(proc_cm.stdout, "hinge_right_correction_arcmin", "yaw", "pitch") == (0.0, 0.0)
    cm_l, cm_r, cm_p = ray_axis_errors(parse_rays(cm_rays), design)
    assert cm_l > 3.0 and cm_r > 3.0

    # Solve common-mode at 64 and 72.25; corrections must be identical & all poses < 0.01'.
    solved_corrs = []
    for ipd in (64.0, 72.25):
        s_opt = tmp / f"{tag}_cm_s_{ipd:g}.optics"
        s_obj = tmp / f"{tag}_cm_s_{ipd:g}.obj"
        s_rays = tmp / f"{tag}_cm_s_{ipd:g}.rays"
        proc_s = run_cli(exe, [
            "--design", design, "--pair", "--hinge", *base_extra,
            "--ipd", f"{ipd:g}",
            "--right-yaw-arcmin", str(eq_yaw), "--right-pitch-arcmin", str(eq_pitch),
            "--yaw-arcmin", str(eq_yaw), "--pitch-arcmin", str(eq_pitch),
            "--collimate",
            "--out", str(s_opt), "--obj", str(s_obj), "--rays", str(s_rays),
        ])
        assert parse_kv(proc_s.stdout, "collimation_status") == "solved"
        lc = parse_pair_nums(proc_s.stdout, "hinge_left_correction_arcmin", "yaw", "pitch")
        rc = parse_pair_nums(proc_s.stdout, "hinge_right_correction_arcmin", "yaw", "pitch")
        lc_compat = parse_pair_nums(proc_s.stdout, "collimation_correction_arcmin", "yaw", "pitch")
        assert lc == lc_compat
        assert abs(lc[0] + eq_yaw) < 0.05 and abs(lc[1] + eq_pitch) < 0.05
        assert abs(rc[0] + eq_yaw) < 0.05 and abs(rc[1] + eq_pitch) < 0.05
        after = parse_triple_nums(proc_s.stdout, "hinge_after_arcmin")
        assert max(after) < 0.01, f"{tag}: common-mode post-solve too high: {after}"
        samples = parse_hinge_samples(proc_s.stdout)
        assert all(max(s[1], s[2], s[3]) < 0.01 for s in samples)
        rl, rr, rp = ray_axis_errors(parse_rays(s_rays), design)
        assert max(rl, rr, rp) < 0.01
        if ipd == 64.0:
            assert s_opt.read_bytes() != cm_opt.read_bytes()
        solved_corrs.append((lc, rc))

    assert solved_corrs[0] == solved_corrs[1], f"{tag}: corrections depended on IPD: {solved_corrs}"

    # 2. Asymmetric errors in left and right barrels, pose independence across 60 vs 75.
    ly, lp, ry, rp = -4.2, 2.8, 3.6, -1.9
    asym_corrs = []
    for ipd in (60.0, 67.25, 75.0):
        a_opt = tmp / f"{tag}_asym_{ipd:g}.optics"
        a_rays = tmp / f"{tag}_asym_{ipd:g}.rays"
        proc_a = run_cli(exe, [
            "--design", design, "--pair", "--hinge", *base_extra,
            "--ipd", f"{ipd:g}",
            "--right-yaw-arcmin", str(ry), "--right-pitch-arcmin", str(rp),
            "--yaw-arcmin", str(ly), "--pitch-arcmin", str(lp),
            "--collimate",
            "--out", str(a_opt), "--rays", str(a_rays),
        ])
        assert parse_kv(proc_a.stdout, "collimation_status") == "solved"
        before = parse_triple_nums(proc_a.stdout, "hinge_before_arcmin")
        after = parse_triple_nums(proc_a.stdout, "hinge_after_arcmin")
        assert before[0] > 5.0 and before[1] > 4.0 and before[2] > 5.0
        assert max(after) < 0.01
        lc = parse_pair_nums(proc_a.stdout, "hinge_left_correction_arcmin", "yaw", "pitch")
        rc = parse_pair_nums(proc_a.stdout, "hinge_right_correction_arcmin", "yaw", "pitch")
        assert abs(lc[0] + ly) < 0.05 and abs(lc[1] + lp) < 0.05
        assert abs(rc[0] + ry) < 0.05 and abs(rc[1] + rp) < 0.05
        samples = parse_hinge_samples(proc_a.stdout)
        exp_ipds = expected_sweep_ipds(ipd)
        assert [round(s[0], 9) for s in samples] == [round(e, 9) for e in exp_ipds]
        assert all(max(s[1], s[2], s[3]) < 0.01 for s in samples)
        rl, rr, rpair = ray_axis_errors(parse_rays(a_rays), design)
        assert max(rl, rr, rpair) < 0.01
        match = [s for s in samples if abs(s[0] - ipd) < 1e-9][0]
        assert abs(match[1] - rl) < 1e-4 and abs(match[2] - rr) < 1e-4 and abs(match[3] - rpair) < 1e-4
        asym_corrs.append((lc, rc))

    assert asym_corrs[0] == asym_corrs[1] == asym_corrs[2], (
        f"{tag}: asymmetric corrections varied with IPD: {asym_corrs}"
    )
    print(f"PASS common-mode & asymmetric hinge collimation {tag}")


def check_incomplete_invalid_and_regression(exe: Path, tmp: Path) -> None:
    # Missing optical component: builds with unavailable + hinge header lines, no alignment lines.
    for comp in ("objective", "prism", "flattener", "eyepiece"):
        out = tmp / f"hinge_no_{comp}.optics"
        proc = run_cli(exe, ["--design", "roof", "--pair", "--hinge", "--without", comp, "--out", str(out)])
        assert parse_kv(proc.stdout, "collimation_status") == "unavailable"
        assert float(parse_kv(proc.stdout, "hinge_radius_mm")) == 42.0
        assert "hinge_angle_deg:" in proc.stdout
        assert "hinge_left_correction_arcmin:" not in proc.stdout
        assert "hinge_right_correction_arcmin:" not in proc.stdout
        assert "hinge_before_arcmin:" not in proc.stdout
        assert "hinge_after_arcmin:" not in proc.stdout
        assert "hinge_sample:" not in proc.stdout
        run_cli(exe, ["--design", "roof", "--pair", "--hinge", "--without", comp,
                      "--collimate", "--out", str(tmp / f"hinge_fail_{comp}.optics")], expect_ok=False)

    # Without housing only: still solves.
    proc_nh = run_cli(exe, [
        "--design", "porro", "--pair", "--hinge", "--without", "housing",
        "--right-yaw-arcmin", "2.0", "--yaw-arcmin", "-2.0", "--collimate",
        "--out", str(tmp / "hinge_no_housing.optics"),
    ])
    assert parse_kv(proc_nh.stdout, "collimation_status") == "solved"
    assert max(parse_triple_nums(proc_nh.stdout, "hinge_after_arcmin")) < 0.01

    # All components disabled: 0 rays, unavailable.
    empty_opt = tmp / "hinge_empty.optics"
    empty_rays = tmp / "hinge_empty.rays"
    proc_e = run_cli(exe, [
        "--design", "roof", "--pair", "--hinge",
        "--without", "objective,prism,flattener,eyepiece,housing",
        "--out", str(empty_opt), "--rays", str(empty_rays),
    ])
    assert parse_kv(proc_e.stdout, "collimation_status") == "unavailable"
    assert len(parse_rays(empty_rays)) == 0

    # Invalid CLI combinations.
    bad = str(tmp / "bad.optics")
    invalid_cases = [
        ["--design", "roof", "--hinge", "--out", bad],
        ["--design", "roof", "--pair", "--right-yaw-arcmin", "0", "--out", bad],
        ["--design", "roof", "--pair", "--right-pitch-arcmin", "1", "--out", bad],
        ["--design", "roof", "--right-yaw-arcmin", "1", "--out", bad],
        ["--design", "roof", "--pair", "--hinge", "--right-yaw-arcmin", "10.1", "--out", bad],
        ["--design", "roof", "--pair", "--hinge", "--right-pitch-arcmin", "-10.1", "--out", bad],
        ["--design", "roof", "--pair", "--hinge", "--right-yaw-arcmin", "nan", "--out", bad],
        ["--design", "roof", "--pair", "--hinge", "--right-pitch-arcmin", "inf", "--out", bad],
        ["--design", "roof", "--pair", "--hinge", "--hinge", "--out", bad],
        ["--design", "roof", "--pair", "--hinge", "--right-yaw-arcmin", "1", "--right-yaw-arcmin", "2", "--out", bad],
        ["--design", "roof", "--pair", "--hinge", "--right-pitch-arcmin", "1", "--right-pitch-arcmin", "2", "--out", bad],
        ["--design", "roof", "--pair", "--hinge", "--defaults"],
        ["--design", "roof", "--pair", "--hinge", "--ipd", "59.9", "--out", bad],
        ["--design", "roof", "--pair", "--hinge", "--ipd", "75.1", "--out", bad],
        ["--design", "roof", "--pair", "--hinge", "--large-porro", "--out", bad],
    ]
    for args in invalid_cases:
        run_cli(exe, args, expect_ok=False)

    # Fixed pair mode must not emit any hinge_ lines.
    proc_fixed = run_cli(exe, ["--design", "roof", "--pair", "--ipd", "64", "--out", str(tmp / "fixed.optics")])
    assert not any(line.startswith("hinge_") for line in proc_fixed.stdout.splitlines())
    print("PASS incomplete optics, invalid CLI rejections, and non-hinge regression")


def main() -> None:
    if len(sys.argv) != 2:
        print(f"Usage: python {sys.argv[0]} PATH_TO_OPTICS_ASSEMBLE_EXE", file=sys.stderr)
        sys.exit(2)
    exe = Path(sys.argv[1]).resolve()
    assert exe.exists(), f"Executable not found: {exe}"

    with tempfile.TemporaryDirectory(prefix="test_hinge_") as td:
        tmp = Path(td)
        for design, large in (("roof", False), ("porro", False), ("porro", True)):
            check_fixed_geometry_across_ipds(exe, tmp, design, large)
            check_common_mode_and_asymmetric(exe, tmp, design, large)
        check_incomplete_invalid_and_regression(exe, tmp)

    print("ALL HINGE TESTS PASSED")


if __name__ == "__main__":
    main()
