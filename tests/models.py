"""Standalone CPU verification for the three added binocular models.

Tests:
  - roof 8x40          (--design roof --large)
  - reverse Porro 8x25 (--design porro --reverse)
  - reverse Porro 8x40 (--design porro --reverse --large)

Usage:
    python tests/models.py PATH_TO_OPTICS_ASSEMBLE_EXE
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

MODELS = [
    ("roof_8x40", "roof", ["--large"], 1.6, 46.0, 40.0, False),
    ("reverse_8x25", "porro", ["--reverse"], 1.0, 42.0, 25.0, True),
    ("reverse_8x40", "porro", ["--reverse", "--large"], 1.6, 60.0, 40.0, True),
    ("abbe_koenig_8x25", "abbe_koenig", [], 1.0, 42.0, 25.0, False),
    ("abbe_koenig_8x40", "abbe_koenig", ["--large"], 1.6, 42.0, 40.0, False),
]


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


def parse_lean_triple(stdout: str, key: str) -> tuple[float, float, float]:
    val = parse_kv(stdout, key)
    m = re.fullmatch(rf"left=({_NUM})\s+right=({_NUM})\s+difference=({_NUM})", val)
    assert m is not None, f"Bad '{key}': {val!r}"
    return float(m.group(1)), float(m.group(2)), float(m.group(3))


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


def parse_aperture_diameter_mm(optics_path: Path, part_name: str) -> float:
    for raw in optics_path.read_text(encoding="utf-8").splitlines():
        toks = raw.strip().split()
        if toks and toks[0] == "cap" and part_name in toks:
            # Find half-aperture field: cap <surf> cx cy cz r ax ay az half vertex signedR [part]
            return 2.0 * float(toks[8])
    raise AssertionError(f"Cap for {part_name} not found in {optics_path}")


def parse_optics_obj_aperture_mm(optics_path: Path) -> float:
    for raw in optics_path.read_text(encoding="utf-8").splitlines():
        if raw.startswith("cap "):
            toks = raw.split()
            # First cap is right_objective_0; half-aperture is index 9 after "cap <cx> <cy> <cz> <r> <ax> <ay> <az> <half>"
            return 2.0 * float(toks[8])
    raise AssertionError(f"No cap found in {optics_path}")


def check_aperture_stop_diameter(parts: dict[str, list[tuple[float, float, float]]],
                                 eye_or_obj: tuple[float, float, float],
                                 expected_dia: float,
                                 tag: str) -> None:
    verts = parts.get("left_housing_aperture_stop")
    assert verts, f"{tag}: missing left_housing_aperture_stop"
    dists = [math.hypot(v[0] - eye_or_obj[0], v[1] - eye_or_obj[1]) for v in verts]
    clear_dia = 2.0 * min(dists)
    assert abs(clear_dia - expected_dia) < 0.05, (
        f"{tag}: clear aperture {clear_dia:.3f} mm != expected {expected_dia:.3f} mm"
    )


def vnorm(v: tuple[float, float, float]) -> tuple[float, float, float]:
    n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    assert n > 0.0
    return (v[0] / n, v[1] / n, v[2] / n)


def ray_axis_errors(rays: list[dict], design: str) -> tuple[float, float, float]:
    assert len(rays) == 8
    left_dirs = []
    right_dirs = []
    expected_refr = 13 if design == "abbe_koenig" else 15
    expected_refl = 6 if design == "roof" else 4
    for i, r in enumerate(rays):
        assert r["index"] == i
        assert r["term"] == "escape", f"ray {i} term={r['term']}"
        assert r["refr"] == expected_refr, f"ray {i} refr={r['refr']} != {expected_refr}"
        assert r["refl"] == expected_refl, f"ray {i} refl={r['refl']} != {expected_refl}"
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


def check_mirror(parts: dict[str, list[tuple[float, float, float]]], tag: str) -> None:
    left_names = sorted(n for n in parts if n.startswith("left_") and "bridge" not in n)
    right_names = sorted(n for n in parts if n.startswith("right_") and "bridge" not in n)
    assert len(left_names) == len(right_names) and left_names
    for ln in left_names:
        rn = "right_" + ln[5:]
        assert rn in parts, f"{tag}: missing mirrored part {rn}"
        lv = sorted((round(v[0], 5), round(v[1], 5), round(v[2], 5)) for v in parts[ln])
        rv_m = sorted((round(-v[0], 5), round(v[1], 5), round(v[2], 5)) for v in parts[rn])
        assert len(lv) == len(rv_m), f"{tag}: vertex count mismatch on {ln}"
        max_d = max(
            math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)
            for a, b in zip(lv, rv_m)
        )
        assert max_d < 1e-4, f"{tag}: right barrel not X mirror of left on {ln} (max_d={max_d})"


def check_model(exe: Path, tmp: Path, spec: tuple) -> None:
    name, design, flags, expected_scale, expected_radius, expected_ap, is_reverse = spec

    for mode in ("hinge", "fixed"):
        for ipd in (60.0, 64.0, 75.0):
            tag = f"{name}_{mode}_{ipd:g}"
            opt = tmp / f"{tag}.optics"
            obj = tmp / f"{tag}.obj"
            rays_p = tmp / f"{tag}.rays"
            args = ["--design", design, "--pair", *flags, "--ipd", f"{ipd:g}",
                    "--out", str(opt), "--obj", str(obj), "--rays", str(rays_p)]
            if mode == "hinge":
                args.append("--hinge")
            proc = run_cli(exe, args)

            assert parse_kv(proc.stdout, "mode") == "pair"
            assert parse_kv(proc.stdout, "design") == design
            assert abs(float(parse_kv(proc.stdout, "scale")) - expected_scale) < 1e-9
            if is_reverse:
                assert parse_kv(proc.stdout, "layout") == "reverse"
            else:
                assert "layout:" not in proc.stdout

            le = parse_vec3(proc.stdout, "left_eye")
            re_ = parse_vec3(proc.stdout, "right_eye")
            lo = parse_vec3(proc.stdout, "left_objective")
            ro = parse_vec3(proc.stdout, "right_objective")

            assert abs(le[0] - ipd / 2.0) < 1e-6, f"{tag}: left_eye.x={le[0]}"
            assert abs(re_[0] + ipd / 2.0) < 1e-6, f"{tag}: right_eye.x={re_[0]}"
            assert abs(le[1] - re_[1]) < 1e-6
            assert abs(le[2] - re_[2]) < 1e-6

            if mode == "hinge":
                rad = float(parse_kv(proc.stdout, "hinge_radius_mm"))
                assert abs(rad - expected_radius) < 1e-9, f"{tag}: radius={rad}"
                assert abs(math.hypot(le[0], le[1]) - expected_radius) < 1e-6

            if is_reverse:
                eye_sep = abs(le[0] - re_[0])
                obj_sep = abs(lo[0] - ro[0])
                assert obj_sep < eye_sep, f"{tag}: obj_sep={obj_sep} >= eye_sep={eye_sep}"

            rays = parse_rays(rays_p)
            l_err, r_err, p_err = ray_axis_errors(rays, design)
            assert max(l_err, r_err, p_err) < 1e-2, f"{tag}: ray errs {(l_err, r_err, p_err)}"

            parts = parse_obj_parts(obj)
            check_aperture_stop_diameter(parts, lo, expected_ap, tag)
            for pname, verts in parts.items():
                if pname == "housing_focus_drum" or "bridge" in pname:
                    continue
                if pname.startswith("right_"):
                    assert all(v[0] < 0.0 for v in verts), f"{tag}: {pname} crosses x=0"
                elif pname.startswith("left_"):
                    assert all(v[0] > 0.0 for v in verts), f"{tag}: {pname} crosses x=0"
            check_mirror(parts, tag)

        # Check --collimate from errors reaches < 0.01 arcmin
        tag_c = f"{name}_{mode}_collimate"
        c_opt = tmp / f"{tag_c}.optics"
        c_rays = tmp / f"{tag_c}.rays"
        c_args = [
            "--design", design, "--pair", *flags, "--ipd", "64",
            "--yaw-arcmin", "3.0", "--pitch-arcmin", "-2.0",
            "--collimate", "--out", str(c_opt), "--rays", str(c_rays),
        ]
        if mode == "hinge":
            c_args.extend(["--hinge", "--right-yaw-arcmin", "-2.5", "--right-pitch-arcmin", "1.5"])
        proc_c = run_cli(exe, c_args)
        assert parse_kv(proc_c.stdout, "collimation_status") == "solved"
        if mode == "hinge":
            after = parse_triple_nums(proc_c.stdout, "hinge_after_arcmin")
            assert max(after) < 0.01, f"{tag_c}: hinge_after={after}"
        else:
            fh, fv = parse_pair_nums(proc_c.stdout, "collimation_final_arcmin", "h", "v")
            assert max(abs(fh), abs(fv)) < 0.01, f"{tag_c}: final=({fh}, {fv})"
        rl, rr, rp = ray_axis_errors(parse_rays(c_rays), design)
        assert max(rl, rr, rp) < 0.01, f"{tag_c}: ray errs {(rl, rr, rp)}"

    # Check lean from 5 arcmin prism clock: 2x (Porro), 0.293x (roof), 0 (abbe_koenig)
    lean_opt = tmp / f"{name}_lean.optics"
    proc_l = run_cli(exe, [
        "--design", design, "--pair", *flags, "--ipd", "64", "--hinge",
        "--left-prism-arcmin", "5,0,0", "--lean", "--out", str(lean_opt),
    ])
    assert parse_kv(proc_l.stdout, "image_lean_status") == "measured"
    l_lean, r_lean, _ = parse_lean_triple(proc_l.stdout, "image_lean_final_arcmin")
    if design == "abbe_koenig":
        assert abs(l_lean) < 0.05, f"{name}: left lean {l_lean} should be ~0"
        assert abs(r_lean) < 0.05, f"{name}: right lean {r_lean} should be ~0"
        # 5 arcmin prism yaw gives pointing error > 0.5 arcmin that --collimate removes.
        yaw_opt = tmp / f"{name}_prism_yaw.optics"
        yaw_rays = tmp / f"{name}_prism_yaw.rays"
        proc_y = run_cli(exe, [
            "--design", design, "--pair", *flags, "--ipd", "64", "--hinge",
            "--left-prism-arcmin", "0,5,0", "--out", str(yaw_opt), "--rays", str(yaw_rays),
        ])
        before_y = parse_triple_nums(proc_y.stdout, "hinge_before_arcmin")
        assert before_y[0] > 0.5, f"{name}: 5' prism yaw left error {before_y[0]} <= 0.5'"
        proc_yc = run_cli(exe, [
            "--design", design, "--pair", *flags, "--ipd", "64", "--hinge",
            "--left-prism-arcmin", "0,5,0", "--collimate",
            "--out", str(yaw_opt), "--rays", str(yaw_rays),
        ])
        assert parse_kv(proc_yc.stdout, "collimation_status") == "solved"
        after_y = parse_triple_nums(proc_yc.stdout, "hinge_after_arcmin")
        assert max(after_y) < 0.01, f"{name}: collimated prism yaw error {after_y}"
        # Clearance at 60/64/75 with 10 arcmin errors too.
        for ipd in (60.0, 64.0, 75.0):
            run_cli(exe, [
                "--design", design, "--pair", *flags, "--ipd", f"{ipd:g}", "--hinge",
                "--yaw-arcmin", "10", "--pitch-arcmin", "10",
                "--right-yaw-arcmin", "-10", "--right-pitch-arcmin", "-10",
                "--left-prism-arcmin", "10,10,10", "--right-prism-arcmin", "-10,-10,-10",
                "--out", str(tmp / f"{name}_err10_{ipd:g}.optics"),
            ])
    else:
        expected_ratio = (1.0 - math.cos(math.pi / 4.0)) if design == "roof" else 2.0
        expected_lean = 5.0 * expected_ratio
        assert abs(abs(l_lean) - expected_lean) / expected_lean < 0.02, (
            f"{name}: left lean {l_lean} vs expected ±{expected_lean}"
        )
        assert abs(r_lean) < 0.05, f"{name}: right lean {r_lean} should be ~0"
    print(f"PASS {name} (hinge + fixed at 60/64/75, collimation, mirror, lean={l_lean:+.3f}')")


def check_cli_rejections_and_alias(exe: Path, tmp: Path) -> None:
    bad = str(tmp / "bad.optics")
    reject_cases = [
        ["--design", "roof", "--large", "--out", bad],
        ["--design", "porro", "--large", "--out", bad],
        ["--design", "porro", "--reverse", "--out", bad],
        ["--design", "roof", "--pair", "--reverse", "--out", bad],
        ["--design", "porro", "--pair", "--large", "--large-porro", "--out", bad],
        ["--design", "roof", "--pair", "--large", "--large", "--out", bad],
        ["--design", "porro", "--pair", "--reverse", "--reverse", "--out", bad],
    ]
    for args in reject_cases:
        run_cli(exe, args, expect_ok=False)

    # --large-porro on roof keeps exact existing error message
    p = run_cli(exe, ["--design", "roof", "--pair", "--large-porro", "--out", bad], expect_ok=False)
    assert "--large-porro is only supported for --design porro in --pair mode" in p.stderr

    # --reverse on roof exact error message
    p = run_cli(exe, ["--design", "roof", "--pair", "--reverse", "--out", bad], expect_ok=False)
    assert "--reverse is only supported for --design porro in --pair mode" in p.stderr

    # --large --design porro output identical to --large-porro
    d1 = tmp / "alias_large"
    d2 = tmp / "alias_lp"
    d1.mkdir()
    d2.mkdir()
    p1 = run_cli(exe, ["--design", "porro", "--pair", "--large", "--ipd", "64",
                       "--out", str(d1 / "a.optics"), "--obj", str(d1 / "a.obj"), "--rays", str(d1 / "a.rays")])
    p2 = run_cli(exe, ["--design", "porro", "--pair", "--large-porro", "--ipd", "64",
                       "--out", str(d2 / "a.optics"), "--obj", str(d2 / "a.obj"), "--rays", str(d2 / "a.rays")])
    for fn in ("a.optics", "a.obj", "a.rays"):
        assert (d1 / fn).read_bytes() == (d2 / fn).read_bytes(), f"--large vs --large-porro differ on {fn}"
    s1 = p1.stdout.replace(str(d1), "<DIR>")
    s2 = p2.stdout.replace(str(d2), "<DIR>")
    assert s1 == s2, f"--large vs --large-porro stdout differ:\n{s1}\nvs\n{s2}"
    print("PASS CLI rejections and --large/--large-porro alias identity")


def main() -> None:
    if len(sys.argv) != 2:
        print(f"Usage: python {sys.argv[0]} PATH_TO_OPTICS_ASSEMBLE_EXE", file=sys.stderr)
        sys.exit(2)
    exe = Path(sys.argv[1]).resolve()
    assert exe.exists(), f"Executable not found: {exe}"

    with tempfile.TemporaryDirectory(prefix="test_models_") as td:
        tmp = Path(td)
        for spec in MODELS:
            check_model(exe, tmp, spec)
        check_cli_rejections_and_alias(exe, tmp)

    print("ALL MODEL TESTS PASSED")


if __name__ == "__main__":
    main()
