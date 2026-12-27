"""Headless Blender smoke test for paired binocular controls and collimation readout.

Usage (with Blender's ``bpy`` installed):
    python tests/blender_pair.py PATH_TO_OPTICS_ASSEMBLE_EXE
"""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
BLENDER_ADDONS_DIR = ROOT / "blender"
if str(BLENDER_ADDONS_DIR) not in sys.path:
    sys.path.insert(0, str(BLENDER_ADDONS_DIR))


def managed_objects(scene, token: str):
    out = []
    for col in scene.collection.children:
        if col.get("binocular_optics_managed") and col.get("binocular_optics_token") == token:
            out.extend(list(col.objects))
    return out


def main() -> None:
    if len(sys.argv) != 2:
        print(f"Usage: python {sys.argv[0]} PATH_TO_OPTICS_ASSEMBLE_EXE", file=sys.stderr)
        sys.exit(2)
    exe = Path(sys.argv[1]).resolve()
    assert exe.exists(), f"Executable not found: {exe}"

    import bpy
    import binocular_optics

    assert binocular_optics.bl_info["version"] >= (1, 2, 0), binocular_optics.bl_info

    enabled_via_ops = False
    try:
        bpy.ops.preferences.addon_enable(module="binocular_optics")
        enabled_via_ops = True
    except Exception:
        binocular_optics.register()

    scene = bpy.context.scene
    props = scene.binocular_optics
    prefs = bpy.context.preferences.addons["binocular_optics"].preferences
    prefs.executable_path = str(exe)

    try:
        # Verify required property names exist.
        for attr in ("pair_enabled", "ipd_mm", "large_porro", "yaw_arcmin", "pitch_arcmin", "auto_collimate"):
            assert hasattr(props, attr), f"Missing property {attr}"

        # Build paired 8x40 Porro with 2-axis error and auto-collimation.
        props.design = "porro"
        assert bpy.ops.binocular_optics.load_defaults() == {"FINISHED"}
        props.pair_enabled = True
        props.ipd_mm = 68.0
        props.large_porro = True
        props.yaw_arcmin = 3.0
        props.pitch_arcmin = -2.0
        props.auto_collimate = True
        props.show_rays = True
        assert bpy.ops.binocular_optics.build() == {"FINISHED"}
        assert not props.last_error

        token = props.assembly_token
        objs = managed_objects(scene, token)
        mesh_objs = [o for o in objs if o.type == "MESH"]
        ray_objs = [o for o in objs if o.type == "CURVE"]
        names = {o.get("binocular_optics_part", o.name) for o in mesh_objs}

        assert all(n == "housing_focus_drum" or n.startswith(("left_", "right_")) for n in names), sorted(names)
        # finish_housing() must be skipped in pair mode (no barrel.py sleeve/collars).
        assert not any(
            "housing_sleeve" in n or "housing_rear_collar" in n or "housing_front_collar" in n
            for n in names
        ), sorted(names)

        kinds = {o.get("binocular_optics_kind") for o in mesh_objs}
        assert {"housing", "lens", "prism"} == kinds, kinds

        assert len(ray_objs) == 1
        assert len(ray_objs[0].data.splines) == 8
        assert ray_objs[0].hide_viewport is False

        assert props.collimation_status == "solved"
        assert "L 4/4, R 4/4" == props.collimation_valid
        assert props.collimation_before and props.collimation_after and props.collimation_adjustment
        assert "1.6x" in props.collimation_scale_text

        # Export .optics with same pair settings.
        with tempfile.TemporaryDirectory(prefix="blender_pair_") as td:
            out_pair = Path(td) / "pair_8x40.optics"
            assert bpy.ops.binocular_optics.export_optics(filepath=str(out_pair)) == {"FINISHED"}
            assert out_pair.exists()
            caps = sum(1 for ln in out_pair.read_text(encoding="utf-8").splitlines() if ln.startswith("cap "))
            assert caps == 22, f"Expected 22 caps for paired assembly, got {caps}"

        # Switching to Roof preserves large_porro and ignores it during build.
        props.design = "roof"
        assert props.large_porro is True
        assert bpy.ops.binocular_optics.build() == {"FINISHED"}
        assert not props.last_error
        assert props.large_porro is True
        assert props.collimation_status == "solved"
        assert "1x" in props.collimation_scale_text

        # Switching back to single mode clears collimation readout.
        props.pair_enabled = False
        assert bpy.ops.binocular_optics.build() == {"FINISHED"}
        assert props.collimation_status == ""
    finally:
        if enabled_via_ops:
            bpy.ops.preferences.addon_disable(module="binocular_optics")
        else:
            binocular_optics.unregister()

    print("ALL BLENDER PAIR TESTS PASSED")


if __name__ == "__main__":
    main()
