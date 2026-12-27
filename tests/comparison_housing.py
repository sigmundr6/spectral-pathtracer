"""Standalone headless Blender tests for simultaneous comparison housing.

Usage:
    python tests/comparison_housing.py
"""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
BLENDER_ADDONS_DIR = ROOT / "blender"
if str(BLENDER_ADDONS_DIR) not in sys.path:
    sys.path.insert(0, str(BLENDER_ADDONS_DIR))

HOUSING_PARTS = (
    "housing_aperture_stop",
    "housing_barrel",
    "housing_eyepiece_rings",
    "housing_field_stop",
    "housing_flattener_rings",
    "housing_front_collar",
    "housing_grip",
    "housing_objective_rings",
    "housing_prism_mount",
    "housing_rear_collar",
    "housing_sleeve",
)


def _make_mesh(bpy, name: str, x_offset: float = 0.0):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(
        [
            (x_offset, 0.0, 0.0),
            (x_offset + 0.01, 0.0, 0.0),
            (x_offset + 0.01, 0.01, 0.0),
            (x_offset, 0.01, 0.0),
        ],
        [],
        [(0, 1, 2, 3)],
    )
    mesh.update()
    return mesh


def _make_ray_curve(bpy, name: str, col):
    curve_data = bpy.data.curves.new(f"{name}_data", type="CURVE")
    curve_data.dimensions = "3D"
    spline = curve_data.splines.new(type="POLY")
    spline.points.add(1)
    spline.points[0].co = (0.0, 0.0, 0.0, 1.0)
    spline.points[1].co = (0.0, 0.0, -0.05, 1.0)
    obj = bpy.data.objects.new(name, curve_data)
    obj["binocular_optics_ray_paths"] = True
    obj.hide_viewport = True
    col.objects.link(obj)
    return obj


def _build_fixture(bpy, register_fn, *, include_porro_source: bool = True,
                   include_porro_anchor: bool = True, include_roof_housing: bool = True):
    from mathutils import Vector

    bpy.ops.wm.read_factory_settings(use_empty=True)
    register_fn()

    # Create editable source scenes matching the real file's naming pattern.
    src_data = {}
    for design, scene_name, src_origin, prism_part in (
        ("roof", "02  Roof", Vector((0.0, 0.0, 0.0)), "pechan_prism"),
        ("porro", "03  Porro", Vector((0.05, -0.02, 0.03)), "porro_prism_1"),
    ):
        if design == "porro" and not include_porro_source:
            continue
        sc = bpy.data.scenes.new(scene_name)
        sc.binocular_optics.design = design
        token = f"tok_{design}"
        sc.binocular_optics.assembly_token = token
        col = bpy.data.collections.new(f"BinocularOptics_{design}")
        col["binocular_optics_managed"] = True
        col["binocular_optics_token"] = token
        sc.collection.children.link(col)

        def add_part(obj_name: str, part: str, kind: str, local_pos: Vector):
            mesh = _make_mesh(bpy, f"{design}_{part}_mesh")
            obj = bpy.data.objects.new(obj_name, mesh)
            obj.location = src_origin + local_pos
            obj["binocular_optics_managed"] = True
            obj["binocular_optics_token"] = token
            obj["binocular_optics_part"] = part
            obj["binocular_optics_kind"] = kind
            col.objects.link(obj)
            return obj

        anchor = add_part(f"objective_0.001" if design == "porro" else "objective_0",
                          "objective_0", "lens", Vector((0.0, 0.0, 0.0)))
        rim = add_part(f"{design}_objective_rim", "objective_rim", "housing", Vector((0.0, 0.0, -0.002)))
        add_part(f"{design}_{prism_part}", prism_part, "prism", Vector((0.0, 0.0, -0.04)))

        housing_map = {}
        if not (design == "roof" and not include_roof_housing):
            for idx, part in enumerate(HOUSING_PARTS):
                # Deliberately add Blender numeric suffixes to verify tag-based matching.
                obj_name = f"{part}.001" if design == "porro" else part
                housing_map[part] = add_part(
                    obj_name,
                    part,
                    "housing",
                    Vector((0.002 * (idx + 1), -0.001 * idx, -0.01 * idx)),
                )

        if sc.view_layers:
            sc.view_layers[0].update()
        src_data[design] = {
            "scene": sc,
            "collection": col,
            "anchor": anchor,
            "rim": rim,
            "housing": housing_map,
        }

    # Create comparison scene with snapshot offsets and independent ray curves.
    comp = bpy.data.scenes.new("01  Comparison")
    comp["binocular_optics_comparison"] = True
    comp_offsets = {
        "roof": Vector((-0.12, 0.04, 0.0)),
        "porro": Vector((0.18, -0.06, 0.02)),
    }
    comp_cols = {}
    comp_anchors = {}
    comp_rays = {}
    for design, label, col_name in (
        ("roof", "Roof", "Roof | exposed optics"),
        ("porro", "Porro", "Porro | exposed optics"),
    ):
        col = bpy.data.collections.new(col_name)
        comp.collection.children.link(col)
        comp_cols[design] = col
        if not (design == "porro" and not include_porro_anchor):
            anchor_mesh = _make_mesh(bpy, f"{label}_anchor_mesh")
            anchor_obj = bpy.data.objects.new(f"{label} | objective_0", anchor_mesh)
            anchor_obj.location = comp_offsets[design]
            if design == "porro":
                anchor_obj.rotation_euler = (0.0, 0.0, 0.25)
            col.objects.link(anchor_obj)
            comp_anchors[design] = anchor_obj
        comp_rays[design] = _make_ray_curve(bpy, f"{label} | ray_paths", col)

    # Unrelated mesh and label object in the comparison scene.
    unrelated_obj = bpy.data.objects.new("UnrelatedMesh", _make_mesh(bpy, "UnrelatedMeshData"))
    comp.collection.objects.link(unrelated_obj)
    label_obj = bpy.data.objects.new("ComparisonLabel", None)
    comp.collection.objects.link(label_obj)

    if comp.view_layers:
        comp.view_layers[0].update()

    return {
        "comp": comp,
        "comp_cols": comp_cols,
        "comp_anchors": comp_anchors,
        "comp_rays": comp_rays,
        "unrelated": unrelated_obj,
        "label": label_obj,
        "sources": src_data,
    }


def _snapshot_housing_objs(scene, design: str | None = None):
    out = []
    for obj in scene.objects:
        tag = obj.get("binocular_optics_comparison_housing")
        if tag in ("roof", "porro") and (design is None or tag == design):
            out.append(obj)
    return out


def _assert_vec_close(a, b, tol: float = 1e-5, msg: str = ""):
    diff = (a - b).length
    assert diff <= tol, f"{msg}: expected {tuple(b)}, got {tuple(a)} (diff={diff})"


def _record_layout_calls(panel_cls, scene):
    calls: list[tuple[str, str]] = []

    class DummyLayout:
        def __init__(self, target):
            self.target = target
            self.alert = False

        def box(self):
            return self

        def column(self, align=False):
            return self

        def row(self, align=False):
            return self

        def label(self, text="", icon="NONE"):
            self.target.append(("label", text))

        def prop(self, _data, attr, **_kwargs):
            self.target.append(("prop", attr))

        def separator(self):
            self.target.append(("separator", ""))

        def operator(self, name, **_kwargs):
            self.target.append(("operator", name))

    class DummyContext:
        pass

    class DummyPanel:
        def __init__(self, layout):
            self.layout = layout

        def _draw_group(self, *args, **kwargs):
            return None

    ctx = DummyContext()
    ctx.scene = scene
    ctx.preferences = type("Prefs", (), {"addons": {}})()
    panel_cls.draw(DummyPanel(DummyLayout(calls)), ctx)
    return calls


def main() -> None:
    try:
        import bpy
    except ImportError as exc:
        print(f"ERROR: bpy is required to run {sys.argv[0]}: {exc}", file=sys.stderr)
        sys.exit(1)

    import binocular_optics

    def ensure_registered():
        if not hasattr(bpy.types.Scene, "binocular_optics"):
            binocular_optics.register()

    # 1. Verify metadata, property defaults, and panel draw order.
        assert binocular_optics.bl_info["version"] >= (1, 1, 1), binocular_optics.bl_info["version"]
    fx = _build_fixture(bpy, ensure_registered)
    ensure_registered()
    comp = fx["comp"]
    props = comp.binocular_optics
    assert props.show_comparison_housing is False
    prop_rna = binocular_optics.BinocularOpticsSettings.bl_rna.properties["show_comparison_housing"]
    assert prop_rna.name == "Housing"

    comp_calls = _record_layout_calls(binocular_optics.VIEW3D_PT_binocular_optics, comp)
    prop_names = [name for kind, name in comp_calls if kind == "prop"]
    assert prop_names == ["show_comparison_housing", "show_rays"], comp_calls

    edit_calls = _record_layout_calls(
        binocular_optics.VIEW3D_PT_binocular_optics, fx["sources"]["roof"]["scene"]
    )
    edit_props = [name for kind, name in edit_calls if kind == "prop"]
    assert "show_comparison_housing" not in edit_props
    assert "show_housing" in edit_props and "show_rays" in edit_props

    # 2. Forbid subprocess / CLI execution during comparison housing toggles.
    orig_run_cli = binocular_optics.bridge.run_cli

    def forbid_cli(*args, **kwargs):
        raise AssertionError(f"run_cli must NOT be invoked for comparison housing: {args}")

    binocular_optics.bridge.run_cli = forbid_cli
    try:
        # Keep a different scene active to confirm context independence.
        bpy.context.window.scene = fx["sources"]["roof"]["scene"]
        active_before = bpy.context.window.scene

        # Record source object transforms and visibility before first toggle.
        src_snapshots = {}
        for d, info in fx["sources"].items():
            src_snapshots[d] = {
                obj.name: (obj.matrix_world.copy(), obj.hide_viewport, obj.hide_render,
                           obj.get("binocular_optics_part"))
                for obj in info["collection"].objects
            }

        # First toggle ON creates both sets of 11 housing objects.
        props.show_comparison_housing = True
        assert props.last_error == "", props.last_error
        assert bpy.context.window.scene == active_before, "Active scene changed"

        all_copies = _snapshot_housing_objs(comp)
        roof_copies = _snapshot_housing_objs(comp, "roof")
        porro_copies = _snapshot_housing_objs(comp, "porro")
        assert len(all_copies) == 22, len(all_copies)
        assert len(roof_copies) == 11 and len(porro_copies) == 11

        managed_tags = (
            "binocular_optics_managed",
            "binocular_optics_token",
            "binocular_optics_part",
            "binocular_optics_kind",
            "binocular_optics_ray_paths",
        )
        for design, copies in (("roof", roof_copies), ("porro", porro_copies)):
            src_info = fx["sources"][design]
            comp_col = fx["comp_cols"][design]
            comp_anchor = fx["comp_anchors"][design]
            delta = comp_anchor.matrix_world @ src_info["anchor"].matrix_world.inverted()
            seen_names = set()
            for obj in copies:
                assert obj.name in comp_col.objects, f"{obj.name} not in {comp_col.name}"
                assert obj.name not in seen_names
                seen_names.add(obj.name)
                assert obj.hide_viewport is False and obj.hide_render is False
                for tag in managed_tags:
                    assert tag not in obj, f"Managed tag {tag} leaked onto {obj.name}"
                assert "objective_rim" not in obj.name
                assert "pechan_prism" not in obj.name and "porro_prism" not in obj.name
                assert obj.name.split(" | ", 1)[1].startswith("housing_")
                assert obj.type == "MESH"
                part = obj.name.split(" | ", 1)[1].split(".", 1)[0]
                src_obj = src_info["housing"][part]
                assert obj != src_obj
                assert obj.data == src_obj.data, f"{obj.name} must share source mesh data"
                expected_pos = (delta @ src_obj.matrix_world).to_translation()
                _assert_vec_close(obj.matrix_world.to_translation(), expected_pos, msg=obj.name)

        # Unrelated objects, labels, and ray curves remain untouched.
        assert fx["unrelated"].hide_viewport is False
        assert fx["label"].hide_viewport is False
        assert fx["comp_rays"]["roof"].hide_viewport is True
        assert fx["comp_rays"]["porro"].hide_viewport is True

        # Source scenes remain untouched.
        for d, info in fx["sources"].items():
            for obj in info["collection"].objects:
                mat, hv, hr, part = src_snapshots[d][obj.name]
                _assert_vec_close(obj.matrix_world.to_translation(), mat.to_translation(), msg=obj.name)
                assert obj.hide_viewport == hv and obj.hide_render == hr
                assert obj.get("binocular_optics_part") == part

        # 3. Repeated toggles & independent Ray Paths toggle.
        names_before = sorted(o.name for o in all_copies)
        props.show_comparison_housing = False
        assert len(_snapshot_housing_objs(comp)) == 22
        assert all(o.hide_viewport and o.hide_render for o in _snapshot_housing_objs(comp))

        props.show_rays = True
        assert fx["comp_rays"]["roof"].hide_viewport is False
        assert fx["comp_rays"]["porro"].hide_viewport is False
        assert all(o.hide_viewport and o.hide_render for o in _snapshot_housing_objs(comp))

        props.show_comparison_housing = True
        assert sorted(o.name for o in _snapshot_housing_objs(comp)) == names_before
        assert all(not o.hide_viewport and not o.hide_render for o in _snapshot_housing_objs(comp))
        assert fx["comp_rays"]["roof"].hide_viewport is False

        props.show_rays = False
        assert fx["comp_rays"]["roof"].hide_viewport is True
        assert fx["comp_rays"]["porro"].hide_viewport is True
        assert all(not o.hide_viewport and not o.hide_render for o in _snapshot_housing_objs(comp))

        # 4. Reuse cached snapshot even after source housing changes.
        roof_src_barrel = fx["sources"]["roof"]["housing"]["housing_barrel"]
        bpy.data.objects.remove(roof_src_barrel, do_unlink=True)
        props.show_comparison_housing = False
        props.show_comparison_housing = True
        assert props.last_error == ""
        assert len(_snapshot_housing_objs(comp)) == 22
        assert all(not o.hide_viewport and not o.hide_render for o in _snapshot_housing_objs(comp))

        # 5. Save and reopen .blend; verify stable toggling with no duplicates.
        with tempfile.TemporaryDirectory(prefix="comp_housing_") as td:
            blend_path = Path(td) / "comparison_test.blend"
            props.show_comparison_housing = False
            bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
            bpy.ops.wm.open_mainfile(filepath=str(blend_path))
            ensure_registered()
            reloaded = bpy.data.scenes["01  Comparison"]
            r_props = reloaded.binocular_optics
            assert r_props.show_comparison_housing is False
            assert len(_snapshot_housing_objs(reloaded)) == 22
            assert all(o.hide_viewport and o.hide_render for o in _snapshot_housing_objs(reloaded))
            r_props.show_comparison_housing = True
            assert r_props.last_error == ""
            assert len(_snapshot_housing_objs(reloaded)) == 22
            assert all(not o.hide_viewport and not o.hide_render for o in _snapshot_housing_objs(reloaded))
            r_props.show_comparison_housing = False
            assert all(o.hide_viewport and o.hide_render for o in _snapshot_housing_objs(reloaded))

        # 6. Direct ensure_comparison_housing(scene) prepopulation independent of active context.
        fx2 = _build_fixture(bpy, ensure_registered)
        ensure_registered()
        bpy.context.window.scene = fx2["sources"]["porro"]["scene"]
        created = binocular_optics.ensure_comparison_housing(fx2["comp"])
        assert len(created) == 22
        assert all(o.hide_viewport and o.hide_render for o in created)
        # Calling again reuses the exact same objects without duplicates.
        again = binocular_optics.ensure_comparison_housing(fx2["comp"])
        assert len(again) == 22
        assert {o.name for o in again} == {o.name for o in created}

        # 7. Error handling: missing source scene, missing anchor, missing housing parts.
        for case_name, kwargs in (
            ("missing_porro_source", {"include_porro_source": False}),
            ("missing_porro_anchor", {"include_porro_anchor": False}),
            ("missing_roof_housing", {"include_roof_housing": False}),
        ):
            bad_fx = _build_fixture(bpy, ensure_registered, **kwargs)
            ensure_registered()
            bad_comp = bad_fx["comp"]
            bad_props = bad_comp.binocular_optics
            bad_props.show_comparison_housing = True
            assert bad_props.show_comparison_housing is False, f"{case_name} did not reset off state"
            assert bad_props.last_error, f"{case_name} did not report an error"
            assert _snapshot_housing_objs(bad_comp) == [], f"{case_name} left partial housing"
    finally:
        binocular_optics.bridge.run_cli = orig_run_cli
        if hasattr(bpy.types.Scene, "binocular_optics"):
            binocular_optics.unregister()

    print("ALL COMPARISON HOUSING TESTS PASSED")


if __name__ == "__main__":
    main()
