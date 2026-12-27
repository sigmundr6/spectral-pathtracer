"""CPU verification for paired binoculars, 8x40 scaling, collimation, and bridge.

Usage:
    python tests/pair.py PATH_TO_OPTICS_ASSEMBLE_EXE
"""

from __future__ import annotations

import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "blender" / "binocular_optics"))

import bridge

_NUM_RE = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_RAD_TO_ARCMIN = (180.0 * 60.0) / math.pi


def run_raw_cli(exe: Path, args: list[str], expect_ok: bool = True) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        [str(exe), *args],
        shell=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60.0,
    )
    if expect_ok:
        assert proc.returncode == 0, (
            f"CLI failed ({proc.returncode}): {args}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    else:
        assert proc.returncode != 0, (
            f"CLI unexpectedly succeeded: {args}\nSTDOUT:\n{proc.stdout}"
        )
        assert proc.stderr.strip(), f"Expected error message on stderr for {args}"
    return proc


def parse_kv(stdout: str, key: str) -> str:
    m = re.search(rf"^{re.escape(key)}:\s*(.+)$", stdout, re.MULTILINE)
    assert m is not None, f"Missing '{key}:' line in stdout:\n{stdout}"
    return m.group(1).strip()


def parse_vec3_line(stdout: str, key: str) -> tuple[float, float, float]:
    val = parse_kv(stdout, key)
    m = re.fullmatch(rf"\(\s*({_NUM_RE}),\s*({_NUM_RE}),\s*({_NUM_RE})\s*\)\s*mm", val)
    assert m is not None, f"Could not parse vec3 '{key}': {val!r}"
    return float(m.group(1)), float(m.group(2)), float(m.group(3))


def parse_pair_optics(path: Path) -> dict:
    materials: list[str] = []
    diffuses: list[str] = []
    surfaces: list[str] = []
    surface_names: list[str] = []
    caps: list[tuple[str, float, float, float, float, float, float, float, float]] = []
    tris: list[tuple] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        toks = line.split()
        cmd = toks[0]
        if cmd in ("index", "metal"):
            materials.append(line)
        elif cmd == "diffuse":
            diffuses.append(line)
        elif cmd == "surface":
            surfaces.append(line)
            surface_names.append(toks[1])
        elif cmd == "cap":
            caps.append((
                toks[1],
                float(toks[2]), float(toks[3]), float(toks[4]), float(toks[5]),
                float(toks[6]), float(toks[7]), float(toks[8]), float(toks[9]),
            ))
        elif cmd == "tri":
            tris.append(tuple(toks[1:]))
    return {
        "materials": materials,
        "diffuses": diffuses,
        "surfaces": surfaces,
        "surface_names": surface_names,
        "caps": caps,
        "tris": tris,
    }


def vnorm(v: tuple[float, float, float]) -> tuple[float, float, float]:
    length = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    assert length > 0.0
    return (v[0] / length, v[1] / length, v[2] / length)


def ray_bundle_residual_arcmin(bundle: bridge.RayBundle) -> tuple[float, float]:
    assert len(bundle.rays) == 8
    left_dirs = []
    right_dirs = []
    for i, r in enumerate(bundle.rays):
        assert r.index == i
        assert r.termination == "escape"
        p0, p1 = r.points[-2], r.points[-1]
        d = vnorm((p1.x - p0.x, p1.y - p0.y, p1.z - p0.z))
        assert d[2] < 0.0
        if i < 4:
            right_dirs.append(d)
        else:
            left_dirs.append(d)
    ml = vnorm(tuple(sum(d[k] for d in left_dirs) for k in range(3)))
    mr = vnorm(tuple(sum(d[k] for d in right_dirs) for k in range(3)))
    h = (math.atan2(ml[0], -ml[2]) - math.atan2(mr[0], -mr[2])) * _RAD_TO_ARCMIN
    v = (math.atan2(ml[1], -ml[2]) - math.atan2(mr[1], -mr[2])) * _RAD_TO_ARCMIN
    return h, v


def check_nominal_pair(exe: Path, tmp: Path, design: str, ipd: float, large_porro: bool) -> dict:
    tag = f"{design}_{'8x40' if large_porro else '8x25'}_{ipd:g}"
    single_opt = tmp / f"{tag}_single.optics"
    pair_opt = tmp / f"{tag}_pair.optics"
    pair_obj = tmp / f"{tag}_pair.obj"
    pair_rays = tmp / f"{tag}_pair.rays"

    s_proc = run_raw_cli(exe, ["--design", design, "--out", str(single_opt)])
    assert "mode: pair" not in s_proc.stdout
    assert "left_eye:" not in s_proc.stdout
    s_data = parse_pair_optics(single_opt)

    args = [
        "--design", design,
        "--pair",
        "--ipd", f"{ipd:g}",
        "--out", str(pair_opt),
        "--obj", str(pair_obj),
        "--rays", str(pair_rays),
    ]
    if large_porro:
        args.append("--large-porro")

    proc = run_raw_cli(exe, args)
    assert parse_kv(proc.stdout, "mode") == "pair"
    assert parse_kv(proc.stdout, "design") == design
    scale = float(parse_kv(proc.stdout, "scale"))
    expected_scale = 1.6 if large_porro else 1.0
    assert abs(scale - expected_scale) < 1e-12
    assert abs(float(parse_kv(proc.stdout, "ipd_mm")) - ipd) < 1e-12

    left_eye = parse_vec3_line(proc.stdout, "left_eye")
    right_eye = parse_vec3_line(proc.stdout, "right_eye")
    left_obj = parse_vec3_line(proc.stdout, "left_objective")
    right_obj = parse_vec3_line(proc.stdout, "right_objective")

    # Named for the viewer, who looks along +Z with +Y up, so +X is on the left.
    assert abs(left_eye[0] - 0.5 * ipd) < 1e-9
    assert abs(right_eye[0] + 0.5 * ipd) < 1e-9
    assert abs(left_eye[1]) < 1e-9 and abs(right_eye[1]) < 1e-9
    assert abs(left_eye[2] - right_eye[2]) < 1e-9
    assert abs((left_eye[0] - right_eye[0]) - ipd) < 1e-9

    if design == "roof":
        assert abs(left_obj[0] - left_eye[0]) < 1e-9
        assert abs(right_obj[0] - right_eye[0]) < 1e-9
        assert abs(left_obj[1]) < 1e-9 and abs(right_obj[1]) < 1e-9
    else:
        assert left_obj[0] > left_eye[0] + 15.0 * expected_scale
        assert right_obj[0] < right_eye[0] - 15.0 * expected_scale
        assert abs(left_obj[0] + right_obj[0]) < 1e-9
        assert abs(left_obj[1]) < 1e-9 and abs(right_obj[1]) < 1e-9
        assert (left_obj[0] - right_obj[0]) > (left_eye[0] - right_eye[0])

    # Shared materials/diffuses/surfaces, no prefixed surface identifiers, 2x caps.
    p_data = parse_pair_optics(pair_opt)
    assert p_data["materials"] == s_data["materials"], "Materials changed in pair/scaled output"
    assert p_data["diffuses"] == s_data["diffuses"], "Diffuses changed in pair/scaled output"
    assert p_data["surfaces"] == s_data["surfaces"], "Surfaces/coatings changed in pair/scaled output"
    assert all(not n.startswith(("left_", "right_")) for n in p_data["surface_names"])
    assert len(p_data["caps"]) == 2 * len(s_data["caps"])

    # Check scaled objective clear aperture and eye lens diameter from actual optics caps.
    eye_last_caps = [c for c in p_data["caps"] if c[0] == "eyepiece5"]
    assert len(eye_last_caps) == 2
    eye_diam = 2.0 * eye_last_caps[0][8]
    expected_eye_diam = 34.56 if large_porro else 21.6
    assert abs(eye_diam - expected_eye_diam) < 1e-6, f"Expected eye lens diameter {expected_eye_diam}, got {eye_diam}"

    # Verify OBJ prefixes and symmetry (shared center bridge drum has no side prefix).
    mesh = bridge.parse_obj(pair_obj)
    part_names = {p.name for p in mesh.parts}
    assert part_names, "Empty OBJ mesh"
    shared_center_parts = {"housing_focus_drum"}
    sided_parts = part_names - shared_center_parts
    assert all(n.startswith(("left_", "right_")) for n in sided_parts), sorted(sided_parts)
    left_parts = {n[5:] for n in sided_parts if n.startswith("left_")}
    right_parts = {n[6:] for n in sided_parts if n.startswith("right_")}
    assert left_parts == right_parts

    # Check actual 8x40 clear objective aperture diameter = 40.0 mm from aperture stop inner ring.
    stop_part = mesh.part_map().get("right_housing_aperture_stop")
    assert stop_part is not None
    inner_r = min(
        math.hypot(x - right_obj[0], y - right_obj[1])
        for x, y, _z in stop_part.vertices
    )
    expected_clear_d = 40.0 if large_porro else 25.0
    assert abs(2.0 * inner_r - expected_clear_d) < 1e-5, (
        f"Expected clear objective diameter {expected_clear_d}, got {2.0 * inner_r}"
    )

    # Verify ray bundle: 8 sequential rays, world -Z, matching local offsets, full traversal.
    bundle = bridge.parse_rays(pair_rays, expected_design=design)
    assert len(bundle.rays) == 8
    assert abs(bundle.wavelength_nm - 555.0) < 1e-9
    for i, r in enumerate(bundle.rays):
        assert r.index == i
        assert r.termination == "escape"
        assert abs(r.start_direction[0]) < 1e-12
        assert abs(r.start_direction[1]) < 1e-12
        assert abs(r.start_direction[2] + 1.0) < 1e-12
        assert r.refraction_count == 15
        expected_refl = 6 if design == "roof" else 4
        assert r.reflection_count == expected_refl
        prefix = "right_" if i < 4 else "left_"
        obj_x = right_obj[0] if i < 4 else left_obj[0]
        assert abs(r.start_position[0] - obj_x) > 1.0, "Ray should avoid ridge / center axis"
        hit_parts = [pt.part for pt in r.points if pt.event in ("refract", "reflect", "tir")]
        assert hit_parts and all(p.startswith(prefix) for p in hit_parts)

    h_res, v_res = ray_bundle_residual_arcmin(bundle)
    assert abs(h_res) < 1e-3 and abs(v_res) < 1e-3, (
        f"Nominal {tag} not aligned: h={h_res}, v={v_res}"
    )
    print(f"PASS nominal pair {tag}: eye_d={eye_diam:.2f}, clear_d={2*inner_r:.2f}, h={h_res:.6f}', v={v_res:.6f}'")
    return p_data


def check_collimation(exe: Path, tmp: Path, design: str, large_porro: bool) -> None:
    tag = f"{design}_{'8x40' if large_porro else '8x25'}_coll"
    yaw_err = 3.5
    pitch_err = -2.2

    tilted_opt = tmp / f"{tag}_tilted.optics"
    tilted_rays = tmp / f"{tag}_tilted.rays"
    solved_opt = tmp / f"{tag}_solved.optics"
    solved_obj = tmp / f"{tag}_solved.obj"
    solved_rays = tmp / f"{tag}_solved.rays"

    base_args = [
        "--design", design,
        "--pair",
        "--ipd", "66",
        "--yaw-arcmin", str(yaw_err),
        "--pitch-arcmin", str(pitch_err),
    ]
    if large_porro:
        base_args.append("--large-porro")

    proc_t = run_raw_cli(exe, [*base_args, "--out", str(tilted_opt), "--rays", str(tilted_rays)])
    assert parse_kv(proc_t.stdout, "collimation_status") == "measured"
    t_bundle = bridge.parse_rays(tilted_rays, expected_design=design)
    th, tv = ray_bundle_residual_arcmin(t_bundle)
    assert abs(th) > 5.0 and abs(tv) > 5.0, (
        f"{tag}: expected large residual from tilt, got h={th}, v={tv}"
    )
    # Incident rays must remain exact world -Z (never rotated with barrel).
    for r in t_bundle.rays:
        assert abs(r.start_direction[0]) < 1e-12
        assert abs(r.start_direction[1]) < 1e-12
        assert abs(r.start_direction[2] + 1.0) < 1e-12

    proc_s = run_raw_cli(
        exe,
        [*base_args, "--collimate", "--out", str(solved_opt), "--obj", str(solved_obj), "--rays", str(solved_rays)],
    )
    assert parse_kv(proc_s.stdout, "collimation_status") == "solved"
    s_bundle = bridge.parse_rays(solved_rays, expected_design=design)
    sh, sv = ray_bundle_residual_arcmin(s_bundle)
    assert abs(sh) < 0.01 and abs(sv) < 0.01, (
        f"{tag}: solved residual too large: h={sh}, v={sv}"
    )

    # Confirm geometry actually moved (solved optics != tilted optics).
    assert tilted_opt.read_bytes() != solved_opt.read_bytes(), (
        f"{tag}: --collimate did not update geometry"
    )

    # Confirm bridge stdout parser reads before/after/correction accurately.
    parsed = bridge._parse_pair_metadata(proc_s.stdout)
    c = parsed["collimation"]
    assert c is not None and c.status == "solved"
    assert c.left_valid == 4 and c.right_valid == 4
    assert abs(c.initial_h_arcmin - th) < 1e-3
    assert abs(c.initial_v_arcmin - tv) < 1e-3
    assert abs(c.final_h_arcmin) < 0.01 and abs(c.final_v_arcmin) < 0.01
    assert c.correction_yaw_arcmin is not None and abs(c.correction_yaw_arcmin + yaw_err) < 0.05
    assert c.correction_pitch_arcmin is not None and abs(c.correction_pitch_arcmin + pitch_err) < 0.05

    print(
        f"PASS collimation {tag}: before=({th:+.3f}, {tv:+.3f})' "
        f"after=({sh:+.6f}, {sv:+.6f})' "
        f"corr=({c.correction_yaw_arcmin:+.4f}, {c.correction_pitch_arcmin:+.4f})' "
        f"iters={c.iterations}"
    )


def check_partial_and_invalid(exe: Path, tmp: Path) -> None:
    # Enlarged Porro housings cross the center plane at the lowest IPD.
    proc = run_raw_cli(exe, ["--design", "porro", "--pair", "--large-porro",
                             "--ipd", "60", "--out", str(tmp / "overlap.optics")],
                       expect_ok=False)
    assert "clearance" in proc.stderr
    # Missing optical component: build succeeds without --collimate, reports unavailable.
    for comp in ("objective", "prism", "flattener", "eyepiece"):
        out = tmp / f"no_{comp}.optics"
        rays = tmp / f"no_{comp}.rays"
        proc = run_raw_cli(
            exe,
            ["--design", "roof", "--pair", "--without", comp, "--out", str(out), "--rays", str(rays)],
        )
        assert parse_kv(proc.stdout, "collimation_status") == "unavailable"
        # With --collimate it must fail.
        run_raw_cli(
            exe,
            ["--design", "roof", "--pair", "--without", comp, "--collimate", "--out", str(tmp / f"fail_{comp}.optics")],
            expect_ok=False,
        )

    # Without housing only: all optical components present, collimation still solves.
    proc_noh = run_raw_cli(
        exe,
        [
            "--design", "porro", "--pair", "--without", "housing",
            "--yaw-arcmin", "2.0", "--pitch-arcmin", "-1.5", "--collimate",
            "--out", str(tmp / "no_housing.optics"),
        ],
    )
    assert parse_kv(proc_noh.stdout, "collimation_status") == "solved"

    # All components disabled: ray_count 0, unavailable without --collimate.
    empty_opt = tmp / "empty.optics"
    empty_rays = tmp / "empty.rays"
    proc_e = run_raw_cli(
        exe,
        [
            "--design", "roof", "--pair",
            "--without", "objective,prism,flattener,eyepiece,housing",
            "--out", str(empty_opt), "--rays", str(empty_rays),
        ],
    )
    assert parse_kv(proc_e.stdout, "collimation_status") == "unavailable"
    assert len(bridge.parse_rays(empty_rays, expected_design="roof").rays) == 0

    # Invalid CLI combinations.
    dummy_out = str(tmp / "bad.optics")
    invalid_cases = [
        ["--design", "roof", "--pair", "--ipd", "59", "--out", dummy_out],
        ["--design", "roof", "--pair", "--ipd", "76", "--out", dummy_out],
        ["--design", "roof", "--pair", "--ipd", "nan", "--out", dummy_out],
        ["--design", "roof", "--pair", "--ipd", "64mm", "--out", dummy_out],
        ["--design", "roof", "--pair", "--large-porro", "--out", dummy_out],
        ["--design", "roof", "--pair", "--yaw-arcmin", "10.1", "--out", dummy_out],
        ["--design", "roof", "--pair", "--pitch-arcmin", "-10.1", "--out", dummy_out],
        ["--design", "roof", "--pair", "--yaw-arcmin", "inf", "--out", dummy_out],
        ["--design", "roof", "--ipd", "64", "--out", dummy_out],
        ["--design", "porro", "--large-porro", "--out", dummy_out],
        ["--design", "roof", "--yaw-arcmin", "1", "--out", dummy_out],
        ["--design", "roof", "--pitch-arcmin", "1", "--out", dummy_out],
        ["--design", "roof", "--collimate", "--out", dummy_out],
        ["--design", "roof", "--pair", "--defaults"],
        ["--design", "roof", "--pair", "--pair", "--out", dummy_out],
        ["--design", "roof", "--pair", "--ipd", "64", "--ipd", "65", "--out", dummy_out],
        ["--design", "porro", "--pair", "--large-porro", "--large-porro", "--out", dummy_out],
        ["--design", "roof", "--pair", "--collimate", "--collimate", "--out", dummy_out],
    ]
    for args in invalid_cases:
        run_raw_cli(exe, args, expect_ok=False)

    print("PASS partial components and invalid CLI rejections")


def check_bridge(exe: Path, tmp: Path) -> None:
    # Roof ignores large_porro in pair_cli_args.
    roof_args = bridge.pair_cli_args(
        "roof",
        bridge.PairOptions(pair_enabled=True, ipd_mm=65.0, large_porro=True, yaw_arcmin=1.0, pitch_arcmin=-1.0, auto_collimate=True),
    )
    assert "--large-porro" not in roof_args
    assert "--pair" in roof_args and "--collimate" in roof_args

    porro_args = bridge.pair_cli_args(
        "porro",
        bridge.PairOptions(pair_enabled=True, ipd_mm=65.0, large_porro=True),
    )
    assert "--large-porro" in porro_args

    # Invalid bridge pair options raise BridgeError.
    for bad in (
        bridge.PairOptions(pair_enabled=True, ipd_mm=59.0),
        bridge.PairOptions(pair_enabled=True, ipd_mm=76.0),
        bridge.PairOptions(pair_enabled=True, yaw_arcmin=11.0),
        bridge.PairOptions(pair_enabled=True, pitch_arcmin=-11.0),
        bridge.PairOptions(pair_enabled=True, yaw_arcmin=float("nan")),
    ):
        try:
            bridge.pair_cli_args("porro", bad)
        except bridge.BridgeError:
            pass
        else:
            raise AssertionError(f"Expected BridgeError for {bad}")

    rx = bridge.fetch_defaults(exe, "porro")
    opts = bridge.PairOptions(
        pair_enabled=True,
        ipd_mm=68.0,
        large_porro=True,
        yaw_arcmin=2.5,
        pitch_arcmin=-1.8,
        auto_collimate=True,
    )
    enabled = {c: True for c in bridge.COMPONENTS}
    res = bridge.build_preview(exe, rx, enabled, pair_options=opts)
    assert res.mode == "pair"
    assert abs(res.scale - 1.6) < 1e-12
    assert res.ipd_mm is not None and abs(res.ipd_mm - 68.0) < 1e-12
    assert res.collimation is not None and res.collimation.status == "solved"
    assert res.rays is not None and len(res.rays.rays) == 8
    assert res.obj is not None and all(
        p.name == "housing_focus_drum" or p.name.startswith(("left_", "right_"))
        for p in res.obj.parts
    )

    exp_path = tmp / "bridge_pair.optics"
    exp = bridge.export_optics(exe, rx, enabled, exp_path, pair_options=opts)
    assert exp.mode == "pair" and exp_path.exists()
    assert exp.caps == res.caps and exp.tris == res.tris
    print("PASS Python bridge pair build_preview and export_optics")


def main() -> None:
    if len(sys.argv) != 2:
        print(f"Usage: python {sys.argv[0]} PATH_TO_OPTICS_ASSEMBLE_EXE", file=sys.stderr)
        sys.exit(2)
    exe = Path(sys.argv[1]).resolve()
    assert exe.exists(), f"Executable not found: {exe}"

    with tempfile.TemporaryDirectory(prefix="test_pair_") as td:
        tmp = Path(td)
        check_nominal_pair(exe, tmp, "roof", 60.0, False)
        check_nominal_pair(exe, tmp, "roof", 64.0, False)
        check_nominal_pair(exe, tmp, "porro", 64.0, False)
        check_nominal_pair(exe, tmp, "porro", 64.0, True)
        check_nominal_pair(exe, tmp, "porro", 75.0, True)
        check_collimation(exe, tmp, "roof", False)
        check_collimation(exe, tmp, "porro", False)
        check_collimation(exe, tmp, "porro", True)
        check_partial_and_invalid(exe, tmp)
        check_bridge(exe, tmp)

    print("ALL PAIR TESTS PASSED")


if __name__ == "__main__":
    main()
