"""Check the live Blender hinge pose against fresh world-space C++ geometry."""

import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import bpy
from mathutils import Vector

from blender_pair import managed_objects


def geometry(scene):
    bpy.context.view_layer.update()
    values = {}
    for obj in managed_objects(scene, scene.binocular_optics.assembly_token):
        if obj.type == "CURVE":
            points = [p.co.xyz for line in obj.data.splines for p in line.points]
        elif obj.get("binocular_optics_kind") == "lens":
            # The C++ OBJ writer chooses a fresh azimuthal seam on each
            # rotationally symmetric cap. Compare pole and aperture center.
            verts = obj.data.vertices
            rim = [v.co for v in verts[-48:]]
            points = [verts[0].co, sum(rim, Vector()) / len(rim)]
        else:
            verts = obj.data.vertices
            points = [verts[k].co for k in (0, len(verts) // 2, -1)]
        values[obj["binocular_optics_part"]] = [obj.matrix_world @ v for v in points]
    return values


def compare(actual, expected):
    assert actual.keys() == expected.keys()
    for part, coords in actual.items():
        assert len(coords) == len(expected[part])
        assert max((a-b).length for a, b in zip(coords, expected[part])) < 2e-7, part


def main(exe):
    import addon_utils
    addon = addon_utils.enable("binocular_optics", default_set=True)
    assert addon
    bpy.context.preferences.addons["binocular_optics"].preferences.executable_path = str(exe)
    ops = bpy.ops.binocular_optics
    scene = bpy.context.scene
    p = scene.binocular_optics
    p.pair_enabled = p.hinge_enabled = p.auto_collimate = p.show_rays = True
    p.right_yaw_arcmin, p.right_pitch_arcmin = -2, 1
    p.yaw_arcmin, p.pitch_arcmin = 3, -2
    for p.design, p.large_porro in (("roof", False), ("porro", False), ("porro", True)):
        assert ops.load_defaults() == {"FINISHED"}
        p.ipd_mm = 64
        assert ops.build() == {"FINISHED"}
        assert p.collimation_status == "solved" and len(p.hinge_samples.splitlines()) == 16
        reference = geometry(scene)
        assert {"left_ray_paths", "right_ray_paths", "housing_focus_drum"} <= reference.keys()
        for ipd in (60, 75, 66.5, 64):
            with patch.object(addon.bridge, "run_cli", side_effect=AssertionError("live IPD spawned CLI")):
                p.ipd_mm = ipd
                pose = geometry(scene)
            assert pose["housing_focus_drum"] == reference["housing_focus_drum"]
            assert ops.build() == {"FINISHED"}
            assert len(p.hinge_samples.splitlines()) == (17 if ipd == 66.5 else 16)
            compare(pose, geometry(scene))
        compare(geometry(scene), reference)
        print("PASS live hinge", p.design, p.large_porro)
    with tempfile.TemporaryDirectory() as td:
        p.ipd_mm = 60
        snapshot = geometry(scene)
        path = str(Path(td) / "live.blend")
        bpy.ops.wm.save_as_mainfile(filepath=path)
        bpy.ops.wm.open_mainfile(filepath=path)
        scene = bpy.context.scene
        compare(geometry(scene), snapshot)
        scene.binocular_optics.ipd_mm = 64
        compare(geometry(scene), reference)
    print("PASS saved hinge motion")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
