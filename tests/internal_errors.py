"""Test internal barrel misalignments, image lean, collimation, and CLI hygiene.

Usage:
    python tests/internal_errors.py PATH_TO_OPTICS_ASSEMBLE_EXE
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile

_LEAN_STATUS_RE = re.compile(r"^image_lean_status:\s*(\S+)$", re.MULTILINE)
_LEAN_INIT_RE = re.compile(
    r"^image_lean_initial_arcmin:\s*left=(\S+)\s+right=(\S+)\s+difference=(\S+)$",
    re.MULTILINE,
)
_LEAN_FINAL_RE = re.compile(
    r"^image_lean_final_arcmin:\s*left=(\S+)\s+right=(\S+)\s+difference=(\S+)$",
    re.MULTILINE,
)
_COLL_STATUS_RE = re.compile(r"^collimation_status:\s*(\S+)$", re.MULTILINE)
_COLL_INIT_RE = re.compile(r"^collimation_initial_arcmin:\s*h=(\S+)\s+v=(\S+)$", re.MULTILINE)
_COLL_FINAL_RE = re.compile(r"^collimation_final_arcmin:\s*h=(\S+)\s+v=(\S+)$", re.MULTILINE)
_HINGE_AFTER_RE = re.compile(
    r"^hinge_after_arcmin:\s*left=(\S+)\s+right=(\S+)\s+pair=(\S+)$", re.MULTILINE
)


def run_cli(exe: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(exe), *args],
        shell=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        check=False,
    )


def parse_report(stdout: str) -> dict:
    out: dict = {}
    m = _COLL_STATUS_RE.search(stdout)
    if m:
        out["coll_status"] = m.group(1)
    m = _COLL_INIT_RE.search(stdout)
    if m:
        out["coll_init"] = (float(m.group(1)), float(m.group(2)))
    m = _COLL_FINAL_RE.search(stdout)
    if m:
        out["coll_final"] = (float(m.group(1)), float(m.group(2)))
    m = _HINGE_AFTER_RE.search(stdout)
    if m:
        out["hinge_after"] = (float(m.group(1)), float(m.group(2)), float(m.group(3)))
    m = _LEAN_STATUS_RE.search(stdout)
    if m:
        out["lean_status"] = m.group(1)
    m = _LEAN_INIT_RE.search(stdout)
    if m:
        out["lean_init"] = tuple(float(m.group(i)) for i in (1, 2, 3))
    m = _LEAN_FINAL_RE.search(stdout)
    if m:
        out["lean_final"] = tuple(float(m.group(i)) for i in (1, 2, 3))
    return out


def parse_obj_vertices_by_part(path: Path) -> dict[str, list[tuple[float, float, float]]]:
    parts: dict[str, list[tuple[float, float, float]]] = {}
    current: str | None = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("o "):
            current = line[2:].strip()
            parts.setdefault(current, [])
        elif line.startswith("v ") and current is not None:
            _, x, y, z = line.split()
            parts[current].append((float(x), float(y), float(z)))
    return parts


def parse_optics_caps(path: Path) -> list[tuple[str, float, float, float]]:
    caps = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("cap "):
            toks = line.split()
            caps.append((toks[1], float(toks[2]), float(toks[3]), float(toks[4])))
    return caps


def normalize_stdout_paths(stdout: str, prefix: Path) -> str:
    return stdout.replace(str(prefix), "<DIR>")


def test_zero_byte_identity(exe: Path, tmp: Path) -> None:
    layouts = [
        ("roof", [], False),
        ("porro", [], False),
        ("porro", ["--large-porro"], False),
        ("roof", [], True),
        ("porro", [], True),
        ("porro", ["--large-porro"], True),
    ]

    def check(item):
        design, extra, hinge = item
        tag = f"{design}_{'lp' if extra else 'std'}_{'hinge' if hinge else 'fixed'}"
        mode_args = ["--pair"] + (["--hinge"] if hinge else []) + extra
        d1 = tmp / f"z1_{tag}"
        d2 = tmp / f"z2_{tag}"
        d1.mkdir()
        d2.mkdir()
        p1 = run_cli(
            exe,
            ["--design", design, *mode_args,
             "--out", str(d1 / "a.optics"), "--obj", str(d1 / "a.obj"), "--rays", str(d1 / "a.rays")],
        )
        p2 = run_cli(
            exe,
            ["--design", design, *mode_args,
             "--left-prism-arcmin", "0,0,0", "--right-prism-arcmin", "0,0,0",
             "--left-objective-mm", "0,0", "--right-objective-mm", "0,0",
             "--out", str(d2 / "a.optics"), "--obj", str(d2 / "a.obj"), "--rays", str(d2 / "a.rays")],
        )
        assert p1.returncode == 0, (tag, p1.stderr)
        assert p2.returncode == 0, (tag, p2.stderr)
        assert normalize_stdout_paths(p1.stdout, d1) == normalize_stdout_paths(p2.stdout, d2), (
            tag, "stdout differs with explicit zeros"
        )
        for fn in ("a.optics", "a.obj", "a.rays"):
            assert (d1 / fn).read_bytes() == (d2 / fn).read_bytes(), (tag, fn)
        assert "internal_left:" not in p1.stdout, (tag, "unexpected internal_left line")
        assert "image_lean_status:" not in p1.stdout, (tag, "unexpected image_lean_status line")

    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(check, layouts))
    print("PASS zero values byte-identical across all layouts and modes")


def test_clocking_lean(exe: Path, tmp: Path) -> None:
    cases = [
        ("porro_r_pos_60", ["--design", "porro", "--pair", "--ipd", "60", "--right-prism-arcmin", "10,0,0"], "right", 1.0),
        ("porro_r_pos_75", ["--design", "porro", "--pair", "--ipd", "75", "--right-prism-arcmin", "10,0,0"], "right", 1.0),
        ("porro_r_neg_64", ["--design", "porro", "--pair", "--ipd", "64", "--right-prism-arcmin", "-10,0,0"], "right", -1.0),
        ("porro_l_pos_64", ["--design", "porro", "--pair", "--ipd", "64", "--left-prism-arcmin", "10,0,0"], "left", 1.0),
        ("porro_lp_hinge", ["--design", "porro", "--pair", "--hinge", "--large-porro", "--ipd", "66", "--left-prism-arcmin", "-10,0,0"], "left", -1.0),
        ("roof_r_pos_64", ["--design", "roof", "--pair", "--ipd", "64", "--right-prism-arcmin", "4,0,0"], "right", 1.0),
        ("roof_r_neg_64", ["--design", "roof", "--pair", "--ipd", "64", "--right-prism-arcmin", "-4,0,0"], "right", -1.0),
    ]

    def run_case(item):
        name, args, side, sign_dir = item
        out = tmp / f"{name}.optics"
        proc = run_cli(exe, [*args, "--out", str(out)])
        assert proc.returncode == 0, (name, proc.stderr)
        rep = parse_report(proc.stdout)
        assert rep.get("lean_status") == "measured", (name, proc.stdout)
        left_l, right_l, diff_l = rep["lean_final"]
        assert abs(diff_l - (left_l - right_l)) < 1e-5, (name, rep["lean_final"])
        active = right_l if side == "right" else left_l
        other = left_l if side == "right" else right_l
        # Porro II rotates the image by twice its clocking. A Schmidt prism has a 45 degree
        # deviation, so its clocking turns the image by only (1 - cos 45 deg).
        expected = 4.0 * (1.0 - math.cos(math.pi / 4)) if name.startswith("roof") else 20.0
        assert abs(active - sign_dir * expected) <= 0.01 * expected + 0.02, (name, rep["lean_final"])
        assert abs(other) <= 0.2, (name, rep["lean_final"])
        return name, active, sign_dir

    with ThreadPoolExecutor(max_workers=4) as ex:
        results = {name: (val, sdir) for name, val, sdir in ex.map(run_case, cases)}

    # Sign flips with input
    assert results["porro_r_pos_60"][0] * results["porro_r_neg_64"][0] < 0, results
    assert results["roof_r_pos_64"][0] * results["roof_r_neg_64"][0] < 0, results
    # Same at IPD 60 and 75
    assert abs(results["porro_r_pos_60"][0] - results["porro_r_pos_75"][0]) < 0.05, results
    print("PASS prism clocking produces the expected lean, flips sign, invariant with IPD")


def test_collimate_cancels_axis_keeps_lean(exe: Path, tmp: Path) -> None:
    cases = [
        ("fixed_porro", ["--design", "porro", "--pair", "--ipd", "64",
                         "--left-prism-arcmin", "10,2,-1", "--right-prism-arcmin", "0,-3,2",
                         "--left-objective-mm", "0.08,-0.05", "--right-objective-mm", "-0.06,0.04"], False),
        ("hinge_porro_lp", ["--design", "porro", "--pair", "--hinge", "--large-porro", "--ipd", "68",
                            "--left-prism-arcmin", "10,-2,1", "--right-prism-arcmin", "-5,3,-2",
                            "--left-objective-mm", "0.05,0.05", "--right-objective-mm", "-0.04,0.06"], True),
        ("fixed_roof", ["--design", "roof", "--pair", "--ipd", "64",
                        "--left-prism-arcmin", "0,1,-1", "--right-prism-arcmin", "0,-1,1",
                        "--left-objective-mm", "0.03,-0.02", "--right-objective-mm", "-0.03,0.02"], False),
    ]

    def run_case(item):
        name, args, hinge = item
        out_m = tmp / f"{name}_m.optics"
        out_c = tmp / f"{name}_c.optics"
        pm = run_cli(exe, [*args, "--out", str(out_m)])
        pc = run_cli(exe, [*args, "--collimate", "--out", str(out_c)])
        assert pm.returncode == 0, (name, "measure", pm.stderr)
        assert pc.returncode == 0, (name, "collimate", pc.stderr)
        rm = parse_report(pm.stdout)
        rc = parse_report(pc.stdout)
        assert rm["coll_status"] == "measured", (name, rm)
        assert rc["coll_status"] == "solved", (name, rc)
        assert rc["lean_status"] == "measured", (name, rc)
        if hinge:
            assert max(rc["hinge_after"]) < 0.01, (name, rc["hinge_after"])
        else:
            fh, fv = rc["coll_final"]
            assert abs(fh) < 0.01 and abs(fv) < 0.01, (name, rc["coll_final"])
        # Lean from clocking must stay after whole-barrel trim.
        if "porro" in name:
            assert abs(abs(rc["lean_final"][0]) - 20.0) <= 0.2, (name, rc["lean_final"])
            assert abs(rc["lean_final"][0] - rc["lean_init"][0]) <= 0.2, (name, rc["lean_init"], rc["lean_final"])

    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(run_case, cases))
    print("PASS collimation cancels axis errors from internal faults while lean persists")


def test_only_intended_parts_move(exe: Path, tmp: Path) -> None:
    def check_prism(design: str):
        base = tmp / f"base_{design}"
        pert = tmp / f"pert_prism_{design}"
        base.mkdir()
        pert.mkdir()
        assert run_cli(exe, ["--design", design, "--pair", "--out", str(base / "a.optics"), "--obj", str(base / "a.obj")]).returncode == 0
        p = run_cli(exe, ["--design", design, "--pair", "--right-prism-arcmin", "4,0,0",
                          "--out", str(pert / "a.optics"), "--obj", str(pert / "a.obj")])
        assert p.returncode == 0, p.stderr
        vb = parse_obj_vertices_by_part(base / "a.obj")
        vp = parse_obj_vertices_by_part(pert / "a.obj")
        assert vb.keys() == vp.keys()
        expected = f"right_{'schmidt_prism' if design == 'roof' else 'porro_prism_2'}"
        moved = {k for k in vb if vb[k] != vp[k]}
        assert moved == {expected}, (design, moved)

    def check_objective(design: str, extra: list[str], dx: float, dy: float):
        tag = f"{design}_{'lp' if extra else 'std'}"
        base = tmp / f"base_obj_{tag}"
        pert = tmp / f"pert_obj_{tag}"
        base.mkdir()
        pert.mkdir()
        assert run_cli(exe, ["--design", design, "--pair", *extra,
                             "--out", str(base / "a.optics"), "--obj", str(base / "a.obj")]).returncode == 0
        p = run_cli(exe, ["--design", design, "--pair", *extra,
                          "--left-objective-mm", f"{dx},{dy}",
                          "--out", str(pert / "a.optics"), "--obj", str(pert / "a.obj")])
        assert p.returncode == 0, p.stderr
        vb = parse_obj_vertices_by_part(base / "a.obj")
        vp = parse_obj_vertices_by_part(pert / "a.obj")
        assert vb.keys() == vp.keys()
        moved = {k for k in vb if vb[k] != vp[k]}
        assert all(k.startswith("left_objective_") for k in moved) and len(moved) >= 2, (tag, moved)
        assert "left_housing_aperture_stop" not in moved
        assert "left_housing_objective_rings" not in moved
        # Verify exact cap shift in .optics
        cb = parse_optics_caps(base / "a.optics")
        cp = parse_optics_caps(pert / "a.optics")
        assert len(cb) == len(cp)
        shifted_caps = 0
        for (sb, xb, yb, zb), (sp, xp, yp, zp) in zip(cb, cp):
            assert sb == sp
            if abs(xp - xb) > 1e-12 or abs(yp - yb) > 1e-12 or abs(zp - zb) > 1e-12:
                assert abs((xp - xb) - dx) < 1e-8, (tag, sb, xp - xb, dx)
                assert abs((yp - yb) - dy) < 1e-8, (tag, sb, yp - yb, dy)
                assert abs(zp - zb) < 1e-8, (tag, sb, zp - zb)
                shifted_caps += 1
        assert shifted_caps == 3, (tag, shifted_caps)

    check_prism("porro")
    check_prism("roof")
    check_objective("porro", [], 0.09, -0.07)
    check_objective("porro", ["--large-porro"], 0.09, -0.07)
    check_objective("roof", [], -0.05, 0.11)
    print("PASS only intended parts move and objective shift is exact")


def test_cli_rejections_and_roof_gap(exe: Path, tmp: Path) -> None:
    sentinel = tmp / "keep.optics"
    sentinel.write_text("KEEP", encoding="utf-8")

    bad_cases = [
        # Without --pair
        ["--design", "porro", "--left-prism-arcmin", "1,0,0", "--out", str(sentinel)],
        ["--design", "porro", "--right-objective-mm", "0.05,0", "--out", str(sentinel)],
        ["--design", "porro", "--lean", "--out", str(sentinel)],
        # Conflicts with --defaults
        ["--design", "porro", "--defaults", "--lean"],
        ["--design", "porro", "--defaults", "--left-prism-arcmin", "0,0,0"],
        ["--design", "porro", "--defaults", "--right-objective-mm", "0,0"],
        # Duplicates
        ["--design", "porro", "--pair", "--lean", "--lean", "--out", str(sentinel)],
        ["--design", "porro", "--pair", "--left-prism-arcmin", "0,0,0", "--left-prism-arcmin", "0,0,0", "--out", str(sentinel)],
        ["--design", "porro", "--pair", "--right-objective-mm", "0,0", "--right-objective-mm", "0,0", "--out", str(sentinel)],
        # Wrong counts / blanks / non-finite
        ["--design", "porro", "--pair", "--left-prism-arcmin", "1,2", "--out", str(sentinel)],
        ["--design", "porro", "--pair", "--left-prism-arcmin", "1,2,3,4", "--out", str(sentinel)],
        ["--design", "porro", "--pair", "--left-prism-arcmin", "1, ,3", "--out", str(sentinel)],
        ["--design", "porro", "--pair", "--left-prism-arcmin", "nan,0,0", "--out", str(sentinel)],
        ["--design", "porro", "--pair", "--left-objective-mm", "0.1", "--out", str(sentinel)],
        ["--design", "porro", "--pair", "--left-objective-mm", "0.1,0,0", "--out", str(sentinel)],
        ["--design", "porro", "--pair", "--left-objective-mm", "0.1,", "--out", str(sentinel)],
        # Out of range
        ["--design", "porro", "--pair", "--left-prism-arcmin", "10.01,0,0", "--out", str(sentinel)],
        ["--design", "porro", "--pair", "--right-prism-arcmin", "0,-10.5,0", "--out", str(sentinel)],
        ["--design", "porro", "--pair", "--left-objective-mm", "0.12,0.12", "--out", str(sentinel)],
        # Disabled component with nonzero error
        ["--design", "porro", "--pair", "--without", "prism", "--left-prism-arcmin", "1,0,0", "--out", str(sentinel)],
        ["--design", "porro", "--pair", "--without", "objective", "--right-objective-mm", "0.05,0", "--out", str(sentinel)],
    ]

    for args in bad_cases:
        proc = run_cli(exe, args)
        assert proc.returncode != 0, f"Expected failure for {args}, got 0"
        assert sentinel.read_text(encoding="utf-8") == "KEEP", f"Output touched on rejection for {args}"

    # Roof prism air gap closure rejection on both sides and both modes
    gap_cases = [
        ("right_fixed", ["--design", "roof", "--pair", "--right-prism-arcmin", "0,0,-10", "--out", str(sentinel)]),
        ("left_fixed", ["--design", "roof", "--pair", "--left-prism-arcmin", "0,0,-10", "--out", str(sentinel)]),
        ("right_hinge", ["--design", "roof", "--pair", "--hinge", "--right-prism-arcmin", "0,0,-10", "--out", str(sentinel)]),
        ("left_hinge", ["--design", "roof", "--pair", "--hinge", "--left-prism-arcmin", "0,0,-10", "--out", str(sentinel)]),
    ]
    for name, args in gap_cases:
        proc = run_cli(exe, args)
        assert proc.returncode != 0, f"Expected roof gap failure for {name}"
        assert "roof prism air gap" in proc.stderr.lower(), (name, proc.stderr)
        assert sentinel.read_text(encoding="utf-8") == "KEEP", (name, "sentinel modified")

    # --help mentions the new flags
    help_proc = run_cli(exe, ["--help"])
    assert help_proc.returncode == 0
    for flag in ("--left-prism-arcmin", "--right-prism-arcmin", "--left-objective-mm", "--right-objective-mm", "--lean"):
        assert flag in help_proc.stdout, f"Missing {flag} in --help"

    print("PASS all CLI rejections, sentinel preservation, roof air gap check, and --help")


def main() -> None:
    if len(sys.argv) != 2:
        print(f"Usage: python {sys.argv[0]} PATH_TO_OPTICS_ASSEMBLE_EXE", file=sys.stderr)
        sys.exit(2)
    exe = Path(sys.argv[1]).resolve()
    assert exe.exists(), f"Executable not found: {exe}"

    with tempfile.TemporaryDirectory(prefix="internal_errors_") as td:
        tmp = Path(td)
        test_zero_byte_identity(exe, tmp)
        test_clocking_lean(exe, tmp)
        test_collimate_cancels_axis_keeps_lean(exe, tmp)
        test_only_intended_parts_move(exe, tmp)
        test_cli_rejections_and_roof_gap(exe, tmp)

    print("ALL INTERNAL ERROR TESTS PASSED")


if __name__ == "__main__":
    main()
