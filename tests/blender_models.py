"""Check the three new models in headless Blender with live hinge motion."""

import sys
from pathlib import Path
from unittest.mock import patch

import bpy

from blender_hinge import compare, geometry


def main(exe):
    import addon_utils
    addon = addon_utils.enable("binocular_optics", default_set=True)
    assert addon
    bpy.context.preferences.addons["binocular_optics"].preferences.executable_path = str(exe)
    ops = bpy.ops.binocular_optics
    scene = bpy.context.scene
    p = scene.binocular_optics
    p.pair_enabled = p.hinge_enabled = p.show_rays = True
    p.auto_collimate = False

    cases = [
        ("roof", False, True, False),
        ("porro", False, False, True),
        ("porro", True, False, True),
        ("abbe_koenig", False, False, False),
        ("abbe_koenig", False, True, False),
    ]
    for design, large_porro, large_roof, reverse_porro in cases:
        p.design = design
        p.large_porro = large_porro
        p.large_roof = large_roof
        p.reverse_porro = reverse_porro
        assert ops.load_defaults() == {"FINISHED"}
        p.ipd_mm = 60
        assert ops.build() == {"FINISHED"}
        pose60 = geometry(scene)
        with patch.object(addon.bridge, "run_cli", side_effect=AssertionError("live IPD spawned CLI")):
            p.ipd_mm = 75
            pose75 = geometry(scene)
        assert ops.build() == {"FINISHED"}
        compare(pose75, geometry(scene))
        assert pose60["housing_focus_drum"] == pose75["housing_focus_drum"]
        print("PASS blender model", design, large_porro, large_roof, reverse_porro)

    # Legacy Roof scene with only large_porro ticked must stay scale 1.
    p.design = "roof"
    p.large_porro = True
    p.large_roof = False
    p.reverse_porro = False
    assert ops.load_defaults() == {"FINISHED"}
    p.ipd_mm = 64
    assert ops.build() == {"FINISHED"}
    assert p.collimation_scale_text.startswith("1x"), p.collimation_scale_text
    print("PASS roof with only large_porro stays scale 1")

    # Old enum indices 0/1 must still map to roof/porro.
    p["design"] = 0
    assert p.design == "roof"
    p["design"] = 1
    assert p.design == "porro"
    p["design"] = 2
    assert p.design == "abbe_koenig"
    print("PASS legacy design enum indices 0/1/2")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
