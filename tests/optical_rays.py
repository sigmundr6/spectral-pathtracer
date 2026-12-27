"""Verify CPU optical ray tracing sidecars, CLI hygiene, and bridge ray parser.

Usage:
    python tests/optical_rays.py PATH_TO_OPTICS_ASSEMBLE_EXE
"""

from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "blender" / "binocular_optics"))

import bridge

_EYE_RE = re.compile(r"eye:\s*\(([^,]+),\s*([^,]+),\s*([^)]+)\)\s*mm")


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


def parse_eye_mm(stdout: str) -> tuple[float, float, float]:
    m = _EYE_RE.search(stdout)
    assert m is not None, f"Could not parse eye position from stdout:\n{stdout}"
    return float(m.group(1)), float(m.group(2)), float(m.group(3))


def vsub(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def vdot(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def vlen(a: tuple[float, float, float]) -> float:
    return math.sqrt(vdot(a, a))


def vnorm(a: tuple[float, float, float]) -> tuple[float, float, float]:
    length = vlen(a)
    assert length > 0.0, f"Zero-length vector: {a}"
    return (a[0] / length, a[1] / length, a[2] / length)


def seg_dir(p0: bridge.RayPoint, p1: bridge.RayPoint) -> tuple[float, float, float]:
    return vnorm(vsub((p1.x, p1.y, p1.z), (p0.x, p0.y, p0.z)))


def check_path_continuity(ray: bridge.RayPath) -> None:
    assert len(ray.points) >= 2
    assert ray.points[0].event == "start"
    p0 = ray.points[0]
    assert abs(p0.x - ray.start_position[0]) < 1e-12
    assert abs(p0.y - ray.start_position[1]) < 1e-12
    assert abs(p0.z - ray.start_position[2]) < 1e-12

    d0 = seg_dir(ray.points[0], ray.points[1])
    sd = vnorm(ray.start_direction)
    assert vdot(d0, sd) > 1.0 - 1e-12, f"Ray {ray.index} initial segment misaligned: {d0} vs {sd}"

    for i in range(1, len(ray.points)):
        dist = vlen(vsub((ray.points[i].x, ray.points[i].y, ray.points[i].z),
                         (ray.points[i - 1].x, ray.points[i - 1].y, ray.points[i - 1].z)))
        assert dist > 1e-6, f"Ray {ray.index} degenerate segment at {i}: dist={dist}"
        assert all(math.isfinite(c) for c in (ray.points[i].x, ray.points[i].y, ray.points[i].z))


def check_default_design(exe: Path, tmp: Path, design: str) -> tuple[bridge.RayBundle, tuple[float, float, float]]:
    optics_no_rays = tmp / f"{design}_norays.optics"
    optics_with_rays = tmp / f"{design}_withrays.optics"
    obj_path = tmp / f"{design}.obj"
    rays_path = tmp / f"{design}.rays"

    run_raw_cli(exe, ["--design", design, "--out", str(optics_no_rays)])
    proc = run_raw_cli(
        exe,
        [
            "--design", design,
            "--out", str(optics_with_rays),
            "--obj", str(obj_path),
            "--rays", str(rays_path),
        ],
    )
    assert optics_no_rays.read_bytes() == optics_with_rays.read_bytes(), (
        f"{design}: --rays altered .optics output"
    )

    eye_mm = parse_eye_mm(proc.stdout)
    bundle = bridge.parse_rays(rays_path, expected_design=design)
    assert bundle.version == 1
    assert bundle.design == design
    assert abs(bundle.wavelength_nm - 555.0) < 1e-9
    assert bundle.frame == "renderer_mm"
    assert len(bundle.rays) == 4

    xs = [r.start_position[0] for r in bundle.rays]
    assert all(abs(x) > 0.0 for x in xs), f"Expected nonzero starting x: {xs}"
    assert any(x < 0.0 for x in xs) and any(x > 0.0 for x in xs), f"Expected both sides of x=0: {xs}"
    assert xs == [-7.0, -3.0, 3.0, 7.0], f"Unexpected ray xs: {xs}"

    for ray in bundle.rays:
        check_path_continuity(ray)
        assert ray.termination == "escape", (
            f"{design} ray {ray.index} (x={ray.start_position[0]}) terminated early with "
            f"{ray.termination} at {ray.points[-1]}"
        )
        assert ray.points[-1].z < eye_mm[2], (
            f"{design} ray {ray.index} exit point z={ray.points[-1].z} did not cross eye z={eye_mm[2]}"
        )
        assert ray.refraction_count == 15, (
            f"{design} ray {ray.index}: expected 15 refractions, got {ray.refraction_count}"
        )

        # Verify alternating groups appear in physical order.
        parts = [pt.part for pt in ray.points if pt.event in ("refract", "reflect", "tir")]
        assert parts[0].startswith("objective_")
        assert any(p.startswith("flattener_") for p in parts)
        assert any(p.startswith("eyepiece_") for p in parts)

        if design == "roof":
            assert ray.reflection_count == 6, (
                f"roof ray {ray.index}: expected 6 reflections, got {ray.reflection_count}"
            )
            silver_hits = [pt for pt in ray.points if pt.event == "reflect" and pt.surface == "silvered"]
            assert len(silver_hits) == 1, f"roof ray {ray.index}: expected 1 silver reflection, got {len(silver_hits)}"

            # Confirm BOTH roof faces (R and L) are hit via opposite x components of reflection normals.
            roof_indices = [i for i, pt in enumerate(ray.points) if pt.surface == "roof" and pt.event == "tir"]
            assert len(roof_indices) == 2, f"roof ray {ray.index}: expected 2 roof TIR hits, got {len(roof_indices)}"
            normal_xs = []
            for idx in roof_indices:
                d_in = seg_dir(ray.points[idx - 1], ray.points[idx])
                d_out = seg_dir(ray.points[idx], ray.points[idx + 1])
                normal = vnorm(vsub(d_out, d_in))
                normal_xs.append(normal[0])
                # Roof faces are tilted +-45 deg around the ridge: |nx| == sqrt(0.5).
                assert abs(abs(normal[0]) - math.sqrt(0.5)) < 1e-4, (
                    f"roof ray {ray.index} unexpected roof normal {normal}"
                )
            assert normal_xs[0] * normal_xs[1] < 0.0, (
                f"roof ray {ray.index} did not hit opposite roof faces: normal_xs={normal_xs}"
            )
            # Roof barrel is centered on x=0, y=0; exit ray stays close to axis.
            assert abs(ray.points[-1].x) < 15.0 and abs(ray.points[-1].y) < 15.0
        else:
            assert ray.reflection_count == 4, (
                f"porro ray {ray.index}: expected 4 reflections, got {ray.reflection_count}"
            )
            leg_hits = [pt for pt in ray.points if pt.event == "tir" and pt.surface == "leg"]
            assert len(leg_hits) == 4, f"porro ray {ray.index}: expected 4 leg TIR hits, got {len(leg_hits)}"
            assert all(pt.event != "reflect" for pt in ray.points)
            # Porro folds the eyepiece onto eye_mm (non-zero x and y offset!).
            assert abs(eye_mm[0]) > 15.0 and abs(eye_mm[1]) > 15.0
            exit_dx = abs(ray.points[-1].x - eye_mm[0])
            exit_dy = abs(ray.points[-1].y - eye_mm[1])
            assert exit_dx < 15.0 and exit_dy < 15.0, (
                f"porro ray {ray.index} missed offset eye {eye_mm}: exit={ray.points[-1]}"
            )
            # Confirm prism 1 -> prism 2 -> flattener -> eyepiece order.
            assert "porro_prism_1" in parts and "porro_prism_2" in parts
            p1_last = max(i for i, p in enumerate(parts) if p == "porro_prism_1")
            p2_first = min(i for i, p in enumerate(parts) if p == "porro_prism_2")
            fl_first = min(i for i, p in enumerate(parts) if p.startswith("flattener_"))
            assert p1_last < p2_first < fl_first

    print(
        f"PASS default rays ({design}): {len(bundle.rays)} rays, "
        f"refr={bundle.rays[0].refraction_count}, refl={bundle.rays[0].reflection_count}, "
        f"eye=({eye_mm[0]:.2f}, {eye_mm[1]:.2f}, {eye_mm[2]:.2f}) mm"
    )
    return bundle, eye_mm


def clone_rx(rx: bridge.Prescription) -> bridge.Prescription:
    return bridge.Prescription(
        version=rx.version,
        design=rx.design,
        glasses=tuple(rx.glasses),
        semi_apertures=dict(rx.semi_apertures),
        surfaces=[replace(s) for s in rx.surfaces],
    )


def check_edits_removals_and_vignetting(exe: Path, tmp: Path) -> None:
    all_on = {c: True for c in bridge.COMPONENTS}

    # 1. Changed prescription alters ray path positions and refractions.
    rx_base = bridge.fetch_defaults(exe, "roof")
    res_base = bridge.build_preview(exe, rx_base, all_on)
    assert res_base.rays is not None and len(res_base.rays.rays) == 4

    rx_edit = clone_rx(rx_base)
    rx_edit.surfaces[0].radius = "55.0"
    rx_edit.surfaces[0].glass = "sf10"
    res_edit = bridge.build_preview(exe, rx_edit, all_on)
    assert res_edit.rays is not None and len(res_edit.rays.rays) == 4
    base_pt = res_base.rays.rays[0].points[2]
    edit_pt = res_edit.rays.rays[0].points[2]
    shift = vlen(vsub((base_pt.x, base_pt.y, base_pt.z), (edit_pt.x, edit_pt.y, edit_pt.z)))
    assert shift > 0.01, f"Edited prescription did not move traced ray point: shift={shift}"

    # 2. Component removals produce physically updated ray paths.
    res_no_obj = bridge.build_preview(exe, rx_base, dict(all_on, objective=False))
    assert res_no_obj.rays is not None
    assert all(
        not pt.part.startswith("objective_")
        for r in res_no_obj.rays.rays
        for pt in r.points
    )

    res_no_prism = bridge.build_preview(exe, rx_base, dict(all_on, prism=False))
    assert res_no_prism.rays is not None
    assert all(
        "prism" not in pt.part
        for r in res_no_prism.rays.rays
        for pt in r.points
    )

    res_no_flat = bridge.build_preview(exe, rx_base, dict(all_on, flattener=False))
    assert res_no_flat.rays is not None
    assert all(
        not pt.part.startswith("flattener_")
        for r in res_no_flat.rays.rays
        for pt in r.points
    )

    res_no_eye = bridge.build_preview(exe, rx_base, dict(all_on, eyepiece=False))
    assert res_no_eye.rays is not None
    assert all(
        not pt.part.startswith("eyepiece_")
        for r in res_no_eye.rays.rays
        for pt in r.points
    )

    res_no_housing = bridge.build_preview(exe, rx_base, dict(all_on, housing=False))
    assert res_no_housing.rays is not None
    assert all(r.termination == "escape" and r.reflection_count == 6 for r in res_no_housing.rays.rays)

    # 3. Empty build emits zero rays (no stray rays).
    all_off = {c: False for c in bridge.COMPONENTS}
    res_empty = bridge.build_preview(exe, rx_base, all_off)
    assert res_empty.rays is not None and res_empty.rays.rays == []

    # 4. Vignetting: shrinking objective semi-aperture to 5.0 mm clips outer rays (x = +-7 mm)
    #    while inner rays (x = +-3 mm) still enter the objective.
    rx_vig = clone_rx(rx_base)
    rx_vig.semi_apertures["objective"] = "5.0"
    res_vig = bridge.build_preview(exe, rx_vig, all_on)
    assert res_vig.rays is not None
    outer_r0 = res_vig.rays.rays[0]  # x = -7
    inner_r1 = res_vig.rays.rays[1]  # x = -3
    assert outer_r0.termination == "black", f"Expected outer ray clipped by housing, got {outer_r0.termination}"
    assert inner_r1.points[1].part == "objective_0" and inner_r1.points[1].event == "refract"

    # 5. Porro removal of prism removes Porro reflections cleanly.
    porro_rx = bridge.fetch_defaults(exe, "porro")
    res_porro_np = bridge.build_preview(exe, porro_rx, dict(all_on, prism=False))
    assert res_porro_np.rays is not None
    assert all("porro_prism" not in pt.part for r in res_porro_np.rays.rays for pt in r.points)

    print("PASS prescription edits, component removals, empty build, and vignetting")


def check_cli_hygiene_and_parser(exe: Path, tmp: Path) -> None:
    sentinel_optics = tmp / "keep.optics"
    sentinel_obj = tmp / "keep.obj"
    sentinel_rays = tmp / "keep.rays"
    sentinel_optics.write_text("KEEP_OPTICS", encoding="utf-8")
    sentinel_obj.write_text("KEEP_OBJ", encoding="utf-8")
    sentinel_rays.write_text("KEEP_RAYS", encoding="utf-8")

    rx_path = tmp / "rx.txt"
    rx_text = run_raw_cli(exe, ["--design", "roof", "--defaults"]).stdout
    rx_path.write_text(rx_text, encoding="utf-8", newline="\n")

    bad_args_list = [
        # Duplicate / missing / empty --rays
        ["--design", "roof", "--out", str(sentinel_optics), "--rays", str(sentinel_rays), "--rays", str(tmp / "r2.rays")],
        ["--design", "roof", "--out", str(sentinel_optics), "--rays"],
        ["--design", "roof", "--out", str(sentinel_optics), "--rays", ""],
        # Forbidden with --defaults
        ["--design", "roof", "--defaults", "--rays", str(sentinel_rays)],
        # Path collisions
        ["--design", "roof", "--out", str(sentinel_optics), "--rays", str(sentinel_optics)],
        ["--design", "roof", "--out", str(sentinel_optics), "--obj", str(sentinel_obj), "--rays", str(sentinel_obj)],
        ["--design", "roof", "--prescription", str(rx_path), "--out", str(sentinel_optics), "--rays", str(rx_path)],
        ["--design", "roof", "--out", str(sentinel_optics), "--obj", str(sentinel_optics)],
    ]
    if sys.platform == "win32":
        bad_args_list.append(
            ["--design", "roof", "--out", str(sentinel_optics), "--rays", str(sentinel_optics).upper()]
        )

    for args in bad_args_list:
        run_raw_cli(exe, args, expect_ok=False)
        assert sentinel_optics.read_text(encoding="utf-8") == "KEEP_OPTICS"
        assert sentinel_obj.read_text(encoding="utf-8") == "KEEP_OBJ"
        assert sentinel_rays.read_text(encoding="utf-8") == "KEEP_RAYS"

    # Strict parser rejections.
    valid_rays = (
        "optics_rays 1\n"
        "design roof\n"
        "wavelength_nm 555\n"
        "frame renderer_mm\n"
        "ray_count 1\n"
        "ray 0 0 0 15 0 0 -1\n"
        "point 0 0 0 0 15 start - -\n"
        "point 0 1 0 0 -10 escape - -\n"
        "end 0 escape 0 0\n"
    )
    assert len(bridge.parse_rays_text(valid_rays, expected_design="roof").rays) == 1

    bad_texts = [
        "",
        valid_rays.replace("optics_rays 1", "optics_rays 2"),
        valid_rays.replace("design roof", "design porro"),
        valid_rays.replace("frame renderer_mm", "frame mm"),
        valid_rays.replace("wavelength_nm 555", "wavelength_nm 0"),
        valid_rays.replace("ray_count 1", "ray_count 2"),
        valid_rays.replace("end 0 escape 0 0", "end 0 escape 1 0"),
        valid_rays.replace("point 0 1 0 0 -10 escape - -", "point 0 1 0 0 nan escape - -"),
        valid_rays.replace("point 0 1 0 0 -10 escape - -", "point 0 1 0 0 -10 bogus - -"),
        valid_rays.replace("end 0 escape 0 0\n", ""),
        valid_rays.replace("point 0 0 0 0 15 start - -", "point 0 1 0 0 15 start - -"),
        valid_rays + "extra 1 2\n",
    ]
    for bad in bad_texts:
        try:
            bridge.parse_rays_text(bad, expected_design="roof")
            raise AssertionError(f"Expected BridgeError for invalid ray text:\n{bad}")
        except bridge.BridgeError:
            pass

    print(f"PASS CLI hygiene ({len(bad_args_list)} cases) and ray sidecar parser ({len(bad_texts)} cases)")


def main() -> None:
    if len(sys.argv) != 2:
        print(f"Usage: python {sys.argv[0]} PATH_TO_OPTICS_ASSEMBLE_EXE", file=sys.stderr)
        sys.exit(2)
    exe = Path(sys.argv[1]).resolve()
    assert exe.exists(), f"Executable not found: {exe}"

    with tempfile.TemporaryDirectory(prefix="optical_rays_test_") as td:
        tmp = Path(td)
        check_default_design(exe, tmp, "roof")
        check_default_design(exe, tmp, "porro")
        check_edits_removals_and_vignetting(exe, tmp)
        check_cli_hygiene_and_parser(exe, tmp)

    print("ALL OPTICAL RAY TESTS PASSED")


if __name__ == "__main__":
    main()
