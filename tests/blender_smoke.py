"""Headless Blender smoke test for the binocular_optics legacy add-on.

Usage (with Blender's ``bpy`` installed):
    python tests/blender_smoke.py PATH_TO_OPTICS_ASSEMBLE_EXE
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


def part_names(objs) -> set[str]:
    return {obj.get("binocular_optics_part", obj.name) for obj in objs}


def count_owned_datablocks(collection, token: str) -> int:
    return sum(
        1
        for item in collection
        if item.get("binocular_optics_managed") and item.get("binocular_optics_token") == token
    )


def count_optics_tris(path: Path) -> int:
    return sum(
        1
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip().startswith("tri ")
    )


def main() -> None:
    if len(sys.argv) != 2:
        print(f"Usage: python {sys.argv[0]} PATH_TO_OPTICS_ASSEMBLE_EXE", file=sys.stderr)
        sys.exit(2)
    exe = Path(sys.argv[1]).resolve()
    assert exe.exists(), f"Executable not found: {exe}"

    try:
        import bpy
    except ImportError as exc:
        print(f"ERROR: bpy is required to run {sys.argv[0]}: {exc}", file=sys.stderr)
        sys.exit(1)

    import binocular_optics

    # Enable as a normal legacy add-on module so AddonPreferences are registered.
    enabled_via_ops = False
    try:
        bpy.ops.preferences.addon_enable(module="binocular_optics")
        enabled_via_ops = True
    except Exception:
        binocular_optics.register()

    scene = bpy.context.scene
    props = scene.binocular_optics
    prefs = None
    addon_entry = bpy.context.preferences.addons.get("binocular_optics")
    if addon_entry is not None:
        prefs = addon_entry.preferences
    assert prefs is not None, "Expected AddonPreferences for binocular_optics"
    prefs.executable_path = str(exe)

    # Record unrelated object and scene settings to ensure they are never disturbed.
    orig_unit_system = scene.unit_settings.system
    orig_scale_length = scene.unit_settings.scale_length
    user_mesh = bpy.data.meshes.new("UserKeepCubeMesh")
    user_mesh.from_pydata(
        [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)],
        [],
        [(0, 1, 2, 3)],
    )
    user_mesh.update()
    user_obj = bpy.data.objects.new("UserKeepObject", user_mesh)
    scene.collection.objects.link(user_obj)

    try:
        # 1. Load roof defaults and verify precision & air boundaries.
        props.design = "roof"
        res = bpy.ops.binocular_optics.load_defaults()
        assert res == {"FINISHED"}, res
        assert props.has_defaults and len(props.surfaces) == 11
        assert "air" not in props.glass_choices.split()
        assert "silver" not in props.glass_choices.split()
        assert props.surfaces[2].is_air_boundary and props.surfaces[2].glass_name == "air"
        assert not props.surfaces[0].is_air_boundary

    # 2. Build roof assembly in mm -> m scale and verify cached hidden ray curve.
        assert props.show_rays is False
        res = bpy.ops.binocular_optics.build()
        assert res == {"FINISHED"}, res
        assert not props.last_error
        token = props.assembly_token
        assert token
        objs = managed_objects(scene, token)
        mesh_objs = [o for o in objs if o.type == "MESH"]
        ray_objs = [o for o in objs if o.type == "CURVE"]
        names = part_names(objs)
        assert {"pechan_prism", "schmidt_prism", "housing_barrel", "objective_0", "flattener_0", "eyepiece_0", "ray_paths"}.issubset(names)
        assert len(objs) == len(names), "Duplicate managed objects detected"
        assert len(ray_objs) == 1, f"Expected 1 ray curve object, got {len(ray_objs)}"
        ray_obj = ray_objs[0]
        assert bool(ray_obj.get("binocular_optics_ray_paths")) is True
        assert ray_obj.show_in_front is True
        assert ray_obj.hide_render is True
        assert ray_obj.hide_viewport is True
        assert ray_obj.data.bevel_depth > 0.0 and ray_obj.data.bevel_resolution <= 4
        assert len(ray_obj.data.splines) == 4
        assert all(s.type == "POLY" for s in ray_obj.data.splines)
        assert len(ray_obj.data.materials) == 1
        ray_mat = ray_obj.data.materials[0]
        assert ray_mat.diffuse_color[0] > 0.8 and ray_mat.diffuse_color[1] > 0.4
        obj_kinds = {obj.get("binocular_optics_kind") for obj in objs}
        assert {"housing", "lens", "prism", "rays"}.issubset(obj_kinds)
        max_extent = max(abs(c) for obj in mesh_objs for v in obj.data.vertices for c in v.co)
        assert 0.05 < max_extent < 1.0, f"Expected metre-scale geometry, got max extent {max_extent}"
        ray_max_extent = max(abs(c) for s in ray_obj.data.splines for p in s.points for c in p.co[:3])
        assert 0.05 < ray_max_extent < 1.0, f"Expected metre-scale ray curve, got {ray_max_extent}"

        # 2b. Toggle Ray Paths WITHOUT launching optics_assemble, including coordinator curve
        #     and scene isolation.
        comp_curve_data = bpy.data.curves.new("CoordinatorCompCurveData", type="CURVE")
        comp_curve_data.dimensions = "3D"
        comp_spline = comp_curve_data.splines.new(type="POLY")
        comp_spline.points.add(1)
        comp_spline.points[0].co = (0.0, 0.0, 0.0, 1.0)
        comp_spline.points[1].co = (0.0, 0.0, -0.05, 1.0)
        comp_obj = bpy.data.objects.new("CoordinatorCompRays", comp_curve_data)
        comp_obj["binocular_optics_ray_paths"] = True
        comp_obj.hide_viewport = True
        scene.collection.objects.link(comp_obj)

        other_scene = bpy.data.scenes.new("OtherRayScene")
        other_curve_data = bpy.data.curves.new("OtherSceneCurveData", type="CURVE")
        other_obj = bpy.data.objects.new("OtherSceneRays", other_curve_data)
        other_obj["binocular_optics_ray_paths"] = True
        other_obj.hide_viewport = True
        other_scene.collection.objects.link(other_obj)

        # Old scene with no cached ray curve must toggle cleanly without calling CLI.
        empty_scene = bpy.data.scenes.new("OldNoCacheScene")
        orig_run_cli = binocular_optics.bridge.run_cli

        def forbid_cli(*args, **kwargs):
            raise AssertionError(f"run_cli must NOT be invoked when toggling show_rays: {args}")

        binocular_optics.bridge.run_cli = forbid_cli
        try:
            props.show_rays = True
            assert ray_obj.hide_viewport is False
            assert comp_obj.hide_viewport is False
            assert other_obj.hide_viewport is True, "Scene isolation violated"
            assert user_obj.hide_viewport is False
            props.show_rays = False
            assert ray_obj.hide_viewport is True
            assert comp_obj.hide_viewport is True
            assert other_obj.hide_viewport is True
            empty_scene.binocular_optics.show_rays = True
            empty_scene.binocular_optics.show_rays = False
        finally:
            binocular_optics.bridge.run_cli = orig_run_cli

        # Keep show_rays True to verify rebuild retains visibility.
        props.show_rays = True
        assert ray_obj.hide_viewport is False
        assert comp_obj.hide_viewport is False

        # Remove temporary test scenes (keep comp_obj in primary scene to verify rebuild keeps it).
        bpy.data.scenes.remove(other_scene)
        bpy.data.objects.remove(other_obj, do_unlink=True)
        bpy.data.curves.remove(other_curve_data)
        bpy.data.scenes.remove(empty_scene)

        # 3. Disable housing and flattener, verify checkbox states and hidden edits survive rebuild.
        saved_flat_z = props.surfaces[3].z_text
        props.show_housing = False
        props.show_flattener = False
        res = bpy.ops.binocular_optics.build()
        assert res == {"FINISHED"}, res
        assert props.show_housing is False and props.show_flattener is False
        assert props.surfaces[3].z_text == saved_flat_z
        objs_hidden = managed_objects(scene, token)
        names_hidden = part_names(objs_hidden)
        assert not any(n.startswith("housing_") for n in names_hidden)
        assert not any(n.startswith("flattener_") for n in names_hidden)
        assert {"pechan_prism", "schmidt_prism", "objective_0"}.issubset(names_hidden)

        # 4. Re-enable all, switch to Porro, load defaults, rebuild, and check no drift/leaks.
        props.show_housing = True
        props.show_flattener = True
        props.design = "porro"
        assert bpy.ops.binocular_optics.load_defaults() == {"FINISHED"}
        assert bpy.ops.binocular_optics.build() == {"FINISHED"}
        porro_objs = managed_objects(scene, token)
        porro_mesh_objs = [o for o in porro_objs if o.type == "MESH"]
        porro_ray_objs = [o for o in porro_objs if o.type == "CURVE"]
        porro_names = part_names(porro_objs)
        assert {"porro_prism_1", "porro_prism_2", "housing_barrel", "flattener_0", "ray_paths"}.issubset(porro_names)
        assert "pechan_prism" not in porro_names and "schmidt_prism" not in porro_names
        assert all(".001" not in o.name for o in porro_objs), [o.name for o in porro_objs]
        assert len(porro_ray_objs) == 1
        assert porro_ray_objs[0].hide_viewport is False, "Rebuild did not retain show_rays visibility"
        assert comp_obj.name in bpy.data.objects, "Rebuild removed coordinator comparison curve"
        assert count_owned_datablocks(bpy.data.meshes, token) == len(porro_mesh_objs)
        assert count_owned_datablocks(bpy.data.curves, token) == 1
        assert count_owned_datablocks(bpy.data.materials, token) == 4

        # 5. Edit objective[0] and confirm real geometry updates.
        assert {"housing_sleeve", "housing_grip"}.issubset(porro_names)
        # Objects added by a user inside the generated collection must survive.
        porro_objs[0].users_collection[0].objects.link(user_obj)
        orig_radius_text = props.surfaces[0].radius_text
        orig_glass = props.surfaces[0].glass_name
        orig_obj0 = next(o for o in porro_objs if o.get("binocular_optics_part") == "objective_0")
        orig_ray_obj = next(o for o in porro_objs if o.get("binocular_optics_part") == "ray_paths")
        orig_verts_z = [round(v.co.z, 7) for v in orig_obj0.data.vertices]
        orig_ray_pt = tuple(round(c, 7) for c in orig_ray_obj.data.splines[0].points[2].co[:3])
        orig_count = len(porro_objs)
        props.surfaces[0].radius_text = "65.0"
        props.surfaces[0].glass = "bak4"
        assert props.surfaces[0].glass_name == "bak4"
        assert bpy.ops.binocular_optics.build() == {"FINISHED"}
        edited_objs = managed_objects(scene, token)
        edited_mesh_objs = [o for o in edited_objs if o.type == "MESH"]
        edited_obj0 = next(o for o in edited_objs if o.get("binocular_optics_part") == "objective_0")
        edited_ray_obj = next(o for o in edited_objs if o.get("binocular_optics_part") == "ray_paths")
        edited_verts_z = [round(v.co.z, 7) for v in edited_obj0.data.vertices]
        edited_ray_pt = tuple(round(c, 7) for c in edited_ray_obj.data.splines[0].points[2].co[:3])
        assert edited_verts_z != orig_verts_z, "Editing objective_0 radius did not update mesh vertices"
        assert edited_ray_pt != orig_ray_pt, "Editing objective_0 did not update cached ray paths"
        assert edited_ray_obj.hide_viewport is False
        assert len(edited_objs) == orig_count
        assert count_owned_datablocks(bpy.data.meshes, token) == len(edited_mesh_objs)
        assert count_owned_datablocks(bpy.data.curves, token) == 1

        # 6. Trigger failed rebuild; confirm last good model stays intact.
        good_names = part_names(edited_objs)
        props.surfaces[0].radius_text = "5.0"  # < semi-aperture 13
        def expect_failed_build():
            # Blender raises for operator.report({'ERROR'}, ...) in Python.
            try:
                result = bpy.ops.binocular_optics.build()
            except RuntimeError as exc:
                assert props.last_error and props.last_error in str(exc), exc
            else:
                assert result == {"CANCELLED"}, result

        expect_failed_build()
        assert props.last_error
        after_fail_objs = managed_objects(scene, token)
        assert part_names(after_fail_objs) == good_names
        assert count_owned_datablocks(bpy.data.meshes, token) == len(good_names) - 1
        assert count_owned_datablocks(bpy.data.curves, token) == 1

        # 7. Restore valid radius and glass, rebuild cleanly.
        props.surfaces[0].radius_text = orig_radius_text
        props.surfaces[0].glass_name = orig_glass
        assert bpy.ops.binocular_optics.build() == {"FINISHED"}
        assert not props.last_error

        # 8. Export .optics with housing on and off.
        with tempfile.TemporaryDirectory(prefix="blender_smoke_") as td:
            out_on = Path(td) / "porro_on.optics"
            out_off = Path(td) / "porro_off.optics"
            assert bpy.ops.binocular_optics.export_optics(filepath=str(out_on)) == {"FINISHED"}
            props.show_housing = False
            assert bpy.ops.binocular_optics.export_optics(filepath=str(out_off)) == {"FINISHED"}
            props.show_housing = True
            assert out_on.exists() and out_off.exists()
            assert count_optics_tris(out_off) < count_optics_tris(out_on)

        # 9. Empty build removes all managed objects and owned datablocks (no stray rays).
        props.show_objective = False
        props.show_prism = False
        props.show_flattener = False
        props.show_eyepiece = False
        props.show_housing = False
        assert bpy.ops.binocular_optics.build() == {"FINISHED"}
        assert managed_objects(scene, token) == []
        assert count_owned_datablocks(bpy.data.meshes, token) == 0
        assert count_owned_datablocks(bpy.data.curves, token) == 0
        assert count_owned_datablocks(bpy.data.materials, token) == 0

        # 10. Clearing AddonPreferences must prevent execution even if a scene prop contains a path.
        scene["optics_assemble_path"] = str(exe)
        prefs.executable_path = ""
        expect_failed_build()
        assert props.last_error

        # 11. Unrelated user object and scene settings untouched.
        assert user_obj.name in bpy.data.objects
        assert user_obj.name in scene.collection.objects
        assert scene.unit_settings.system == orig_unit_system
        assert scene.unit_settings.scale_length == orig_scale_length
    finally:
        if enabled_via_ops:
            bpy.ops.preferences.addon_disable(module="binocular_optics")
        else:
            binocular_optics.unregister()
        if user_obj.name in bpy.data.objects:
            bpy.data.objects.remove(user_obj, do_unlink=True)
        if user_mesh.name in bpy.data.meshes:
            bpy.data.meshes.remove(user_mesh)
        if "comp_obj" in locals() and comp_obj.name in bpy.data.objects:
            bpy.data.objects.remove(comp_obj, do_unlink=True)
        if "comp_curve_data" in locals() and comp_curve_data.name in bpy.data.curves:
            bpy.data.curves.remove(comp_curve_data)

    print("ALL BLENDER SMOKE TESTS PASSED")


if __name__ == "__main__":
    main()
