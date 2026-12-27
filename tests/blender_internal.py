"""Headless Blender test for internal errors, lean readout, and export readout isolation.

Usage (with Blender's ``bpy`` installed):
    python tests/blender_internal.py PATH_TO_OPTICS_ASSEMBLE_EXE
"""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
BLENDER_ADDONS_DIR = ROOT / "blender"
if str(BLENDER_ADDONS_DIR) not in sys.path:
    sys.path.insert(0, str(BLENDER_ADDONS_DIR))

from blender_pair import managed_objects


READOUT_ATTRS = (
    "collimation_status",
    "collimation_reason",
    "collimation_valid",
    "collimation_before",
    "collimation_after",
    "collimation_adjustment",
    "collimation_scale_text",
    "collimation_iterations",
    "hinge_summary",
    "hinge_samples",
    "lean_status",
    "lean_summary",
    "lean_warning",
)

INTERNAL_ATTRS = (
    "left_prism_clock_arcmin",
    "left_prism_yaw_arcmin",
    "left_prism_pitch_arcmin",
    "left_objective_x_mm",
    "left_objective_y_mm",
    "right_prism_clock_arcmin",
    "right_prism_yaw_arcmin",
    "right_prism_pitch_arcmin",
    "right_objective_x_mm",
    "right_objective_y_mm",
)


def snapshot_readout(props) -> dict:
    return {attr: getattr(props, attr) for attr in READOUT_ATTRS}


def main(exe: Path) -> None:
    assert exe.exists(), f"Executable not found: {exe}"

    import bpy
    import addon_utils

    addon = addon_utils.enable("binocular_optics", default_set=True)
    assert addon
    assert addon.bl_info["version"] >= (1, 4, 0), addon.bl_info

    bpy.context.preferences.addons["binocular_optics"].preferences.executable_path = str(exe)
    ops = bpy.ops.binocular_optics
    scene = bpy.context.scene
    p = scene.binocular_optics

    for attr in INTERNAL_ATTRS:
        assert hasattr(p, attr), f"Missing property {attr}"
    assert hasattr(p, "expand_internal")
    assert p.expand_internal is False

    # Build a hinge pair with clocking error to populate readout and lean warning.
    p.design = "porro"
    assert ops.load_defaults() == {"FINISHED"}
    p.pair_enabled = True
    p.hinge_enabled = True
    p.auto_collimate = True
    p.ipd_mm = 64.0
    p.right_prism_clock_arcmin = 10.0
    p.left_objective_x_mm = 0.05
    p.left_objective_y_mm = -0.02
    assert ops.build() == {"FINISHED"}
    assert not p.last_error
    assert p.collimation_status == "solved"
    assert p.lean_status == "measured"
    assert p.lean_summary != ""
    assert p.lean_warning == "Barrel trim cannot fix lean"

    before_readout = snapshot_readout(p)
    before_names = {o.name for o in managed_objects(scene, p.assembly_token)}

    # Export with changed settings: readout and view objects must stay untouched.
    with tempfile.TemporaryDirectory(prefix="blender_internal_") as td:
        p.auto_collimate = False
        p.right_prism_clock_arcmin = -5.0
        p.left_prism_yaw_arcmin = 2.0
        out_path = Path(td) / "changed.optics"
        assert ops.export_optics(filepath=str(out_path)) == {"FINISHED"}
        assert out_path.exists()
        assert snapshot_readout(p) == before_readout, "Export modified Last build readout!"
        assert {o.name for o in managed_objects(scene, p.assembly_token)} == before_names
        assert "| alignment measured" in p.last_status, p.last_status

        # A subsequent build DOES update the readout.
        assert ops.build() == {"FINISHED"}
        assert p.collimation_status == "measured"
        assert snapshot_readout(p) != before_readout

        # Properties survive save and reopen.
        saved = {attr: getattr(p, attr) for attr in INTERNAL_ATTRS}
        blend_path = str(Path(td) / "internal.blend")
        bpy.ops.wm.save_as_mainfile(filepath=blend_path)
        bpy.ops.wm.open_mainfile(filepath=blend_path)
        p2 = bpy.context.scene.binocular_optics
        reopened = {attr: getattr(p2, attr) for attr in INTERNAL_ATTRS}
        assert reopened == saved, (saved, reopened)

    print("ALL BLENDER INTERNAL TESTS PASSED")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
