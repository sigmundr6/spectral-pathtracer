"""Verify the C++ prescription CLI and pure-Python Blender bridge module.

Usage:
    python tests/blender_bridge.py PATH_TO_OPTICS_ASSEMBLE_EXE
"""

from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "blender" / "binocular_optics"))

import bridge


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


def parse_optics_summary(path: Path) -> tuple[dict[str, tuple[str, str]], list[tuple[str, list[float]]], list[str]]:
    surfaces: dict[str, tuple[str, str]] = {}
    caps: list[tuple[str, list[float]]] = []
    tri_surfs: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        toks = line.split()
        if toks[0] == "surface":
            surfaces[toks[1]] = (toks[2], toks[3])
        elif toks[0] == "cap":
            caps.append((toks[1], [float(x) for x in toks[2:]]))
        elif toks[0] == "tri":
            tri_surfs.append(toks[1])
    return surfaces, caps, tri_surfs


def clone_rx(rx: bridge.Prescription) -> bridge.Prescription:
    return bridge.Prescription(
        version=rx.version,
        design=rx.design,
        glasses=tuple(rx.glasses),
        semi_apertures=dict(rx.semi_apertures),
        surfaces=[replace(s) for s in rx.surfaces],
    )


def mutate_line(text: str, prefix: str, replacement: str) -> str:
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.startswith(prefix):
            lines[i] = replacement
            return "\n".join(lines) + "\n"
    raise AssertionError(f"Line starting with {prefix!r} not found")


def test_defaults_and_roundtrip(exe: Path, tmp: Path, design: str) -> bridge.Prescription:
    raw = run_raw_cli(exe, ["--design", design, "--defaults"], expect_ok=True).stdout
    rx = bridge.fetch_defaults(exe, design)
    assert rx.version == 1
    assert rx.design == design
    assert "air" not in rx.glasses and "silver" not in rx.glasses
    assert len(rx.glasses) >= 4
    assert len(rx.group_surfaces("objective")) == 3
    assert len(rx.group_surfaces("flattener")) == 2
    assert len(rx.group_surfaces("eyepiece")) == 6

    serialized = bridge.serialize_prescription(rx)
    assert serialized == raw, f"{design}: serialized defaults did not preserve exact --defaults text"

    # Full round-trip must produce byte-identical .optics vs legacy CLI.
    legacy_out = tmp / f"legacy_{design}.optics"
    rx_out = tmp / f"roundtrip_{design}.optics"
    rx_path = tmp / f"defaults_{design}.txt"
    rx_path.write_text(serialized, encoding="utf-8", newline="\n")

    run_raw_cli(exe, ["--design", design, "--out", str(legacy_out)])
    run_raw_cli(exe, ["--design", design, "--prescription", str(rx_path), "--out", str(rx_out)])
    assert legacy_out.read_bytes() == rx_out.read_bytes(), (
        f"{design}: round-trip prescription .optics differs from legacy CLI"
    )

    # Also verify bridge.export_optics reproduces the exact same bytes.
    exported = tmp / f"bridge_export_{design}.optics"
    enabled_all = {c: True for c in bridge.COMPONENTS}
    exp_res = bridge.export_optics(exe, rx, enabled_all, exported)
    assert exported.read_bytes() == legacy_out.read_bytes(), (
        f"{design}: bridge.export_optics differs from legacy CLI"
    )
    assert exp_res.caps == 11 and exp_res.eye_mm is not None

    print(f"PASS defaults & byte-identical round-trip ({design}): {len(rx.glasses)} glasses, {len(rx.surfaces)} surfaces")
    return rx


def test_edits_change_geometry_and_materials(exe: Path, tmp: Path, base_rx: bridge.Prescription) -> None:
    design = base_rx.design
    edited = clone_rx(base_rx)

    # Preserve exact precision on untouched entries while editing objective[0], objective[1], semi-aperture.
    orig_obj2_z = edited.surfaces[2].z
    orig_flat0_r = edited.surfaces[3].radius
    edited.semi_apertures["objective"] = "11.5"
    edited.surfaces[0].z = "-0.75"
    edited.surfaces[0].radius = "72.5"
    edited.surfaces[0].glass = "bak4"
    edited.surfaces[1].glass = "sf10"

    edited_text = bridge.serialize_prescription(edited)
    reparsed = bridge.parse_prescription(edited_text, expected_design=design)
    assert reparsed.surfaces[2].z == orig_obj2_z, "Unchanged surface z lost precision string"
    assert reparsed.surfaces[3].radius == orig_flat0_r, "Unchanged surface radius lost precision string"

    base_out = tmp / f"edit_base_{design}.optics"
    edit_out = tmp / f"edit_mod_{design}.optics"
    edit_rx_path = tmp / f"edit_{design}.txt"
    edit_rx_path.write_text(edited_text, encoding="utf-8", newline="\n")

    run_raw_cli(exe, ["--design", design, "--out", str(base_out)])
    run_raw_cli(exe, ["--design", design, "--prescription", str(edit_rx_path), "--out", str(edit_out)])

    base_surfs, base_caps, _ = parse_optics_summary(base_out)
    edit_surfs, edit_caps, _ = parse_optics_summary(edit_out)

    assert edit_surfs["objective0"] == ("air", "bak4"), f"Expected bak4, got {edit_surfs['objective0']}"
    assert edit_surfs["objective1"] == ("sf10", "bak4"), f"Expected (sf10, bak4), got {edit_surfs['objective1']}"
    assert base_surfs["objective0"] != edit_surfs["objective0"]

    b_cap0 = dict(base_caps)["objective0"]
    e_cap0 = dict(edit_caps)["objective0"]
    # Renderer frame applies turn (-1, 1, -1): center_z = -(vertex + radius) = -(-0.75 + 72.5) = -71.75
    assert abs(e_cap0[2] - (-71.75)) < 1e-6, f"Unexpected cap center z: {e_cap0[2]}"
    assert abs(e_cap0[3] - 72.5) < 1e-6, f"Unexpected cap radius: {e_cap0[3]}"
    assert abs(e_cap0[7] - 11.5) < 1e-6, f"Unexpected cap semi-aperture: {e_cap0[7]}"
    assert abs(e_cap0[3] - b_cap0[3]) > 1.0

    # Also test swapping a glass in flattener and negative signed radius edit.
    edited2 = clone_rx(base_rx)
    edited2.surfaces[3].radius = "-15.5"
    edited2.surfaces[3].glass = "silica"
    edit2_out = tmp / f"edit2_{design}.optics"
    bridge.export_optics(exe, edited2, {c: True for c in bridge.COMPONENTS}, edit2_out)
    e2_surfs, e2_caps, _ = parse_optics_summary(edit2_out)
    assert e2_surfs["flattener0"] == ("silica", "air")
    assert abs(dict(e2_caps)["flattener0"][3] - 15.5) < 1e-6

    print(f"PASS edited surfaces and glass ({design})")


def test_toggles_and_obj(exe: Path, tmp: Path, rx: bridge.Prescription) -> None:
    design = rx.design
    all_on = {c: True for c in bridge.COMPONENTS}
    full_res = bridge.build_preview(exe, rx, all_on)
    assert full_res.obj is not None
    full_parts = full_res.obj.part_map()
    expected_prisms = {"pechan_prism", "schmidt_prism"} if design == "roof" else {"porro_prism_1", "porro_prism_2"}
    assert expected_prisms.issubset(full_parts.keys())
    assert any(k.startswith("housing_") for k in full_parts)
    assert any(k.startswith("flattener_") for k in full_parts)
    for part in full_res.obj.parts:
        assert len(part.vertices) > 0 and len(part.faces) > 0
        for nx, ny, nz in part.normals:
            assert abs(math.sqrt(nx * nx + ny * ny + nz * nz) - 1.0) < 1e-5

    # Housing off: removed from BOTH OBJ preview and .optics export.
    no_housing = dict(all_on, housing=False)
    nh_res = bridge.build_preview(exe, rx, no_housing)
    assert nh_res.obj is not None
    nh_parts = nh_res.obj.part_map()
    assert not any(k.startswith("housing_") for k in nh_parts)
    assert expected_prisms.issubset(nh_parts.keys())
    nh_optics = tmp / f"no_housing_{design}.optics"
    bridge.export_optics(exe, rx, no_housing, nh_optics)
    _, _, nh_tri_surfs = parse_optics_summary(nh_optics)
    assert nh_res.tris is not None and full_res.tris is not None and nh_res.tris < full_res.tris
    assert len(nh_tri_surfs) == nh_res.tris
    # Compare against CLI --without housing directly for exact parity.
    cli_nh = tmp / f"cli_nh_{design}.optics"
    run_raw_cli(exe, ["--design", design, "--without", "housing", "--out", str(cli_nh)])
    assert nh_optics.read_bytes() == cli_nh.read_bytes()

    # Flattener off: flattener removed from both exports, field stop kept.
    no_flat = dict(all_on, flattener=False)
    nf_res = bridge.build_preview(exe, rx, no_flat)
    assert nf_res.obj is not None
    nf_parts = nf_res.obj.part_map()
    assert not any(k.startswith("flattener_") for k in nf_parts)
    assert "housing_field_stop" in nf_parts
    nf_optics = tmp / f"no_flat_{design}.optics"
    bridge.export_optics(exe, rx, no_flat, nf_optics)
    _, nf_caps, _ = parse_optics_summary(nf_optics)
    assert not any(name.startswith("flattener") for name, _ in nf_caps)
    assert len(nf_caps) == 9

    # All components off -> valid empty OBJ preview.
    all_off = {c: False for c in bridge.COMPONENTS}
    empty_res = bridge.build_preview(exe, rx, all_off)
    assert empty_res.obj is not None and len(empty_res.obj.parts) == 0
    assert empty_res.caps == 0 and empty_res.tris == 0

    print(f"PASS toggles & OBJ parsing ({design}): {len(full_parts)} parts")


def test_invalid_prescriptions(exe: Path, tmp: Path, base_rx: bridge.Prescription) -> None:
    valid_text = bridge.serialize_prescription(base_rx)
    design = base_rx.design
    other_design = "porro" if design == "roof" else "roof"

    def replace_line(prefix: str, new_line: str) -> str:
        return mutate_line(valid_text, prefix, new_line)

    def drop_line(prefix: str) -> str:
        lines = [ln for ln in valid_text.splitlines() if not ln.startswith(prefix)]
        return "\n".join(lines) + "\n"

    bad_cases = [
        ("empty", ""),
        ("bad_version", replace_line("optics_prescription ", "optics_prescription 2")),
        ("missing_header", drop_line("optics_prescription ")),
        ("dup_header", "optics_prescription 1\n" + valid_text),
        ("missing_design", drop_line("design ")),
        ("wrong_design", replace_line("design ", f"design {other_design}")),
        ("missing_glasses", drop_line("glasses ")),
        ("air_in_glasses", replace_line("glasses ", "glasses air bk7 bak4 f2 sf10 silica mgf2 tantala")),
        ("metal_in_glasses", replace_line("glasses ", "glasses silver bk7 bak4 f2 sf10 silica mgf2 tantala")),
        ("dup_glass", replace_line("glasses ", "glasses bk7 bk7 bak4 f2 sf10 silica mgf2 tantala")),
        ("missing_semi", drop_line("semi_aperture objective ")),
        ("dup_semi", valid_text.replace("semi_aperture objective 13", "semi_aperture objective 13\nsemi_aperture objective 13")),
        ("zero_semi", replace_line("semi_aperture objective ", "semi_aperture objective 0")),
        ("neg_semi", replace_line("semi_aperture objective ", "semi_aperture objective -5")),
        ("nan_semi", replace_line("semi_aperture objective ", "semi_aperture objective nan")),
        ("missing_surface", drop_line("surface objective 2 ")),
        ("extra_surface", valid_text + "surface eyepiece 6 140 -50 air\n"),
        ("wrong_index", replace_line("surface objective 1 ", "surface objective 2 5 -53.16 f2")),
        ("out_of_order_group", valid_text.replace(
            "surface objective 2 7.5 -171.94999999999999 air\nsurface flattener 0 91.457000000000008 -13.33 bk7",
            "surface flattener 0 91.457000000000008 -13.33 bk7\nsurface objective 2 7.5 -171.94999999999999 air",
        )),
        ("nan_z", replace_line("surface objective 0 ", "surface objective 0 nan 85.77 bk7")),
        ("inf_radius", replace_line("surface objective 0 ", "surface objective 0 0 inf bk7")),
        ("zero_radius", replace_line("surface objective 0 ", "surface objective 0 0 0 bk7")),
        ("hex_float", replace_line("surface objective 0 ", "surface objective 0 0x1p0 85.77 bk7")),
        ("trailing_garbage", replace_line("surface objective 0 ", "surface objective 0 0 85.77 bk7 extra")),
        ("unknown_glass", replace_line("surface objective 0 ", "surface objective 0 0 85.77 unobtanium")),
        ("metal_glass", replace_line("surface objective 0 ", "surface objective 0 0 85.77 silver")),
        ("break_air_boundary", replace_line("surface objective 2 ", "surface objective 2 7.5 -171.95 bk7")),
        ("glass_to_air", replace_line("surface objective 0 ", "surface objective 0 0 85.77 air")),
        ("equal_z", replace_line("surface objective 1 ", "surface objective 1 0 -53.16 f2")),
        ("decreasing_z", replace_line("surface objective 1 ", "surface objective 1 -1 -53.16 f2")),
        ("semi_eq_radius", replace_line("surface objective 0 ", "surface objective 0 0 13 bk7")),
        ("semi_gt_radius", replace_line("surface objective 0 ", "surface objective 0 0 12.5 bk7")),
        # Axial vertices strictly increase (0 < 0.5), but concave/convex edges cross at half=13!
        ("intersecting_edges", mutate_line(
            replace_line("surface objective 0 ", "surface objective 0 0 14 bk7"),
            "surface objective 1 ",
            "surface objective 1 0.5 -14 f2",
        )),
        ("unknown_directive", valid_text + "bogus 123\n"),
    ]

    sentinel_optics = tmp / "sentinel.optics"
    sentinel_obj = tmp / "sentinel.obj"
    sentinel_optics.write_text("KEEP_ME_OPTICS", encoding="utf-8")
    sentinel_obj.write_text("KEEP_ME_OBJ", encoding="utf-8")

    for label, bad_text in bad_cases:
        bad_path = tmp / f"bad_{label}.txt"
        bad_path.write_text(bad_text, encoding="utf-8", newline="\n")
        run_raw_cli(
            exe,
            [
                "--design",
                design,
                "--prescription",
                str(bad_path),
                "--out",
                str(sentinel_optics),
                "--obj",
                str(sentinel_obj),
            ],
            expect_ok=False,
        )
        assert sentinel_optics.read_text(encoding="utf-8") == "KEEP_ME_OPTICS", (
            f"Invalid case {label} overwrote --out"
        )
        assert sentinel_obj.read_text(encoding="utf-8") == "KEEP_ME_OBJ", (
            f"Invalid case {label} overwrote --obj"
        )

    # Also test --defaults CLI flag rejection cases.
    bad_defaults_args = [
        ["--defaults"],
        ["--design", "roof", "--defaults", "--out", str(sentinel_optics)],
        ["--design", "roof", "--defaults", "--obj", str(sentinel_obj)],
        ["--design", "roof", "--defaults", "--without", "housing"],
        ["--design", "roof", "--defaults", "--prescription", str(tmp / "x.txt")],
    ]
    for args in bad_defaults_args:
        run_raw_cli(exe, args, expect_ok=False)

    # Verify bridge.export_optics preserves existing file when validation fails.
    bad_rx = clone_rx(base_rx)
    bad_rx.surfaces[0].radius = "10"  # < semi_aperture 13
    try:
        bridge.export_optics(exe, bad_rx, {c: True for c in bridge.COMPONENTS}, sentinel_optics)
        raise AssertionError("Expected bridge.export_optics to fail for semi_aperture >= |radius|")
    except bridge.BridgeError:
        pass
    assert sentinel_optics.read_text(encoding="utf-8") == "KEEP_ME_OPTICS"

    # Verify bridge.parse_prescription / serialize_prescription reject bad inputs too.
    for bad_text in (
        "",
        replace_line("optics_prescription ", "optics_prescription 9"),
        replace_line("surface objective 0 ", "surface objective 0 nan 85.77 bk7"),
        replace_line("surface objective 0 ", "surface objective 0 0 85.77 unknown"),
    ):
        try:
            bridge.parse_prescription(bad_text, expected_design=design)
            raise AssertionError(f"Expected BridgeError for: {bad_text[:60]!r}")
        except bridge.BridgeError:
            pass

    air_tamper = clone_rx(base_rx)
    air_tamper.surfaces[2].glass = "bk7"
    try:
        bridge.serialize_prescription(air_tamper)
        raise AssertionError("Expected BridgeError when tampering fixed air boundary")
    except bridge.BridgeError:
        pass

    print(f"PASS invalid inputs: {len(bad_cases)} CLI cases + --defaults flags + atomic export")


def test_bridge_safety_and_obj_parser(tmp: Path) -> None:
    for bad_exe in ("", "relative/optics_assemble.exe", str(tmp), str(tmp / "missing.exe")):
        try:
            bridge.validate_executable(bad_exe)
            raise AssertionError(f"Expected BridgeError for executable {bad_exe!r}")
        except bridge.BridgeError:
            pass

    empty = bridge.parse_obj_text("# empty\n")
    assert empty.parts == []

    sample = (
        "# Design: roof\n"
        "# Eye position (mm): 0 0 -151.66\n"
        "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
        "vn 0 0 1\n"
        "o test_tri\n"
        "f 1//1 2//1 3//1\n"
    )
    parsed = bridge.parse_obj_text(sample)
    assert parsed.design == "roof"
    assert parsed.eye_mm == (0.0, 0.0, -151.66)
    assert len(parsed.parts) == 1
    assert parsed.parts[0].name == "test_tri"
    assert parsed.parts[0].faces == [(0, 1, 2)]

    bad_objs = [
        "f 1//1 2//1 3//1\n",
        "o a\nv 0 0 0\nv 1 0 0\nv 0 1 0\nvn 0 0 1\nf 1//1 2//1 9//1\n",
        "o a\nv 0 0 0\nv 1 0 0\nv 0 1 0\nvn 0 0 1\nf 1//1 1//1 3//1\n",
        "o a\nv 0 0 0\nv 1 0 0\nv 0 1 0\nvn 0 0 0\nf 1//1 2//1 3//1\n",
        "bogus 1 2\n",
    ]
    for bad in bad_objs:
        try:
            bridge.parse_obj_text(bad)
            raise AssertionError(f"Expected BridgeError for OBJ: {bad!r}")
        except bridge.BridgeError:
            pass

    print("PASS bridge executable safety and OBJ parser validation")


def main() -> None:
    if len(sys.argv) != 2:
        print(f"Usage: python {sys.argv[0]} PATH_TO_OPTICS_ASSEMBLE_EXE", file=sys.stderr)
        sys.exit(2)
    exe = Path(sys.argv[1]).resolve()
    assert exe.exists(), f"Executable not found: {exe}"

    with tempfile.TemporaryDirectory(prefix="blender_bridge_test_") as td:
        tmp = Path(td)
        for design in ("roof", "porro"):
            rx = test_defaults_and_roundtrip(exe, tmp, design)
            test_edits_change_geometry_and_materials(exe, tmp, rx)
            test_toggles_and_obj(exe, tmp, rx)
            if design == "roof":
                test_invalid_prescriptions(exe, tmp, rx)
        test_bridge_safety_and_obj_parser(tmp)

    print("ALL BLENDER BRIDGE TESTS PASSED")


if __name__ == "__main__":
    main()
