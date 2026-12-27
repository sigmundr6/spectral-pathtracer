"""Files saved before add-on version 1.5 keep every error on the same physical barrel.

Usage (with Blender's ``bpy`` installed):
    python tests/blender_sides.py PATH_TO_OPTICS_ASSEMBLE_EXE
"""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender"))

PART = "binocular_optics_part"
ERRORS = ("prism_clock_arcmin", "prism_yaw_arcmin", "prism_pitch_arcmin", "objective_x_mm", "objective_y_mm")


def swapped(name: str) -> str:
    for a, b in (("left_", "right_"), ("right_", "left_")):
        if name.startswith(a):
            return b + name[len(a):]
    return name


def geometry(scene) -> dict:
    bpy.context.view_layer.update()
    out = {}
    for obj in scene.objects:
        if PART in obj:
            if obj.type == "CURVE":
                pts = [p.co.xyz for s in obj.data.splines for p in s.points]
            else:
                pts = [v.co for v in obj.data.vertices]
            out[obj[PART]] = [tuple(obj.matrix_world @ p) for p in pts]
    return out


def compare(a: dict, b: dict) -> None:
    assert a.keys() == b.keys(), a.keys() ^ b.keys()
    for name in a:
        assert len(a[name]) == len(b[name]), name
        worst = max((abs(x - y) for p, q in zip(a[name], b[name]) for x, y in zip(p, q)), default=0.0)
        assert worst < 2e-6, (name, worst)


def main(exe: Path) -> None:
    import addon_utils

    addon = addon_utils.enable("binocular_optics", default_set=True)
    bpy.context.preferences.addons["binocular_optics"].preferences.executable_path = str(exe)
    ops, p = bpy.ops.binocular_optics, bpy.context.scene.binocular_optics
    p.design = "porro"
    assert ops.load_defaults() == {"FINISHED"}
    p.pair_enabled = p.hinge_enabled = p.show_rays = True
    p.ipd_mm = 64
    p.yaw_arcmin, p.pitch_arcmin, p.right_yaw_arcmin, p.right_pitch_arcmin = 3, -2, -1.5, 0.5
    p.left_prism_clock_arcmin, p.right_objective_x_mm = 4, 0.05
    assert ops.build() == {"FINISHED"}
    reference = geometry(bpy.context.scene)
    assert max(v[0] for v in reference["left_objective_0"]) > 0 > min(v[0] for v in reference["right_objective_0"])
    p.ipd_mm = 70
    moved = geometry(bpy.context.scene)
    p.ipd_mm = 64

    # Put the scene back into the form that version 1.4 saved.
    old = {f"{s}_{e}": getattr(p, f"{swapped(s + '_')}{e}") for s in ("left", "right") for e in ERRORS}
    for name, value in old.items():
        setattr(p, name, value)
    p.left_yaw_arcmin, p.left_pitch_arcmin = p.right_yaw_arcmin, p.right_pitch_arcmin
    p.right_yaw_arcmin = p.right_pitch_arcmin = 0
    blocks = [b for c in (bpy.data.objects, bpy.data.meshes, bpy.data.curves) for b in c if PART in b]
    names = [swapped(b.name) for b in blocks]
    for i, b in enumerate(blocks):
        b[PART], b.name = swapped(b[PART]), f"tmp{i}"
    for b, name in zip(blocks, names):
        b.name = name
    p.sides_version = 0
    save_pre = bpy.app.handlers.save_pre
    save_pre.remove(addon._on_save)

    with tempfile.TemporaryDirectory() as td:
        path = str(Path(td) / "old.blend")
        bpy.ops.wm.save_as_mainfile(filepath=path)
        save_pre.append(addon._on_save)
        for _ in range(2):  # the second pass opens the file saved after conversion
            bpy.ops.wm.open_mainfile(filepath=path)
            p = bpy.context.scene.binocular_optics
            assert p.sides_version == 1
            assert (p.yaw_arcmin, p.pitch_arcmin, p.right_yaw_arcmin, p.right_pitch_arcmin) == (3, -2, -1.5, 0.5)
            assert p.left_yaw_arcmin == p.left_pitch_arcmin == 0
            assert abs(p.left_prism_clock_arcmin - 4) < 1e-6 and abs(p.right_objective_x_mm - 0.05) < 1e-6
            assert p.right_prism_clock_arcmin == p.left_objective_x_mm == 0
            compare(geometry(bpy.context.scene), reference)
            assert "left_objective_0" in bpy.data.objects
            bpy.ops.wm.save_as_mainfile(filepath=path)
        p.ipd_mm = 70
        compare(geometry(bpy.context.scene), moved)
        p.ipd_mm = 64
        assert ops.build() == {"FINISHED"}
        compare(geometry(bpy.context.scene), reference)
    print("ALL BLENDER SIDE NAME TESTS PASSED")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
