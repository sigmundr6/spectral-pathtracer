"""Blender 4.5 legacy add-on for single-barrel roof and Porro optics.

Uses the standalone ``optics_assemble`` C++ executable configured explicitly in
Add-on Preferences (never a path stored inside a ``.blend`` file). All optical
geometry comes from C++; this add-on imports only preview OBJ geometry via the
Blender data API (converting millimetres to metres).
"""


import math
import textwrap
import uuid

import bpy

from . import bridge

bl_info = {
    "name": "Binocular Optics",
    "author": "Porro / Optics Assemble",
    "version": (1, 7, 0),
    "blender": (4, 5, 0),
    "location": "View3D > Sidebar > Optics",
    "description": "Edit and preview modular roof, Porro, and Abbe-Koenig binocular optics via optics_assemble",
    "category": "Object",
}

_ADDON_ID = __package__ or "binocular_optics"

# Version 1.5 names each barrel for the eye that looks through it (+X is left).
_SIDES_VERSION = 1
_PROP_MANAGED = "binocular_optics_managed"
_PROP_TOKEN = "binocular_optics_token"
_PROP_PART = "binocular_optics_part"
_PROP_KIND = "binocular_optics_kind"
_PROP_RAY_PATHS = "binocular_optics_ray_paths"
_PROP_COMPARISON = "binocular_optics_comparison"
_PROP_COMPARISON_HOUSING = "binocular_optics_comparison_housing"

_COMPARISON_DESIGNS = ("roof", "porro")
_COMPARISON_SPECS = {
    "roof": ("Roof", "Roof | exposed optics"),
    "porro": ("Porro", "Porro | exposed optics"),
}
_COMPARISON_UPDATING: set[int] = set()

_RAY_BEVEL_DEPTH_M = 0.00025
_RAY_BEVEL_RESOLUTION = 2

_GLASS_ITEMS_CACHE: dict[tuple[str, ...], list[tuple[str, str, str]]] = {}
_EMPTY_GLASS_ITEMS: list[tuple[str, str, str]] = [
    ("__unloaded__", "Load defaults", "Click Load / Reset Defaults to populate C++ glass choices")
]

_GROUP_LABELS = {
    "objective": "Objective",
    "flattener": "Field flattener",
    "eyepiece": "Eyepiece",
}

_GROUP_TOGGLE_PROPS = {
    "objective": "show_rx_objective",
    "flattener": "show_rx_flattener",
    "eyepiece": "show_rx_eyepiece",
}

_GROUP_SEMI_PROPS = {
    "objective": "objective_semi_aperture",
    "flattener": "flattener_semi_aperture",
    "eyepiece": "eyepiece_semi_aperture",
}


def _glass_items_from_choices(raw: str) -> list[tuple[str, str, str]]:
    choices = tuple(tok for tok in (raw or "").split() if tok and tok != "air")
    if not choices:
        return _EMPTY_GLASS_ITEMS
    cached = _GLASS_ITEMS_CACHE.get(choices)
    if cached is None:
        cached = [(name, name.upper(), f"Optical material '{name}' from C++ table") for name in choices]
        _GLASS_ITEMS_CACHE[choices] = cached
    return cached


def _get_surface_glass_items(self, context) -> list[tuple[str, str, str]]:
    raw = ""
    owner = getattr(self, "id_data", None)
    if owner is not None and hasattr(owner, "binocular_optics"):
        raw = owner.binocular_optics.glass_choices
    elif context is not None and getattr(context, "scene", None) is not None:
        raw = context.scene.binocular_optics.glass_choices
    return _glass_items_from_choices(raw)


def _get_glass_enum(self) -> int:
    items = _get_surface_glass_items(self, None)
    current = self.glass_name
    for idx, (ident, _name, _desc) in enumerate(items):
        if ident == current:
            return idx
    return 0


def _set_glass_enum(self, value: int) -> None:
    if self.is_air_boundary:
        return
    items = _get_surface_glass_items(self, None)
    if 0 <= value < len(items):
        ident = items[value][0]
        if ident != "__unloaded__":
            self.glass_name = ident


def _get_addon_preferences(context):
    addons = context.preferences.addons
    for key in (_ADDON_ID, __name__, "binocular_optics"):
        entry = addons.get(key)
        if entry is not None:
            return entry.preferences
    return None


def _get_trusted_executable(context) -> str:
    prefs = _get_addon_preferences(context)
    if prefs is None:
        raise bridge.BridgeError(
            "Binocular Optics add-on preferences are unavailable. "
            "Enable the add-on and set the optics_assemble executable path."
        )
    path = prefs.executable_path
    bridge.validate_executable(path)
    return path


def _ensure_token(props) -> str:
    if not props.assembly_token:
        props.assembly_token = uuid.uuid4().hex
    props.sides_version = _SIDES_VERSION
    return props.assembly_token


def _enabled_map(props) -> dict[str, bool]:
    return {
        "objective": bool(props.show_objective),
        "prism": bool(props.show_prism),
        "flattener": bool(props.show_flattener),
        "eyepiece": bool(props.show_eyepiece),
        "housing": bool(props.show_housing),
    }


def _apply_prescription_to_props(props, rx: bridge.Prescription) -> None:
    props.glass_choices = " ".join(rx.glasses)
    props.loaded_design = rx.design
    props.has_defaults = True
    for grp, attr in _GROUP_SEMI_PROPS.items():
        setattr(props, attr, repr(float(rx.semi_apertures[grp])))
    props.surfaces.clear()
    for surf in rx.surfaces:
        item = props.surfaces.add()
        item.group = surf.group
        item.index = surf.index
        item.z_text = repr(float(surf.z))
        item.radius_text = repr(float(surf.radius))
        item.is_air_boundary = surf.is_air_boundary
        item.glass_name = "air" if surf.is_air_boundary else surf.glass


def _build_prescription_from_props(props, executable: str) -> bridge.Prescription:
    if not props.has_defaults or len(props.surfaces) == 0:
        rx = bridge.fetch_defaults(executable, props.design)
        _apply_prescription_to_props(props, rx)
        return rx

    glasses = tuple(tok for tok in props.glass_choices.split() if tok and tok != "air")
    semi_apertures = {grp: getattr(props, attr) for grp, attr in _GROUP_SEMI_PROPS.items()}
    surfaces: list[bridge.SurfaceEntry] = []
    for item in props.surfaces:
        glass = "air" if item.is_air_boundary else item.glass_name
        surfaces.append(
            bridge.SurfaceEntry(
                group=item.group,
                index=item.index,
                z=item.z_text,
                radius=item.radius_text,
                glass=glass,
                is_air_boundary=bool(item.is_air_boundary),
            )
        )
    return bridge.Prescription(
        version=bridge.PRESCRIPTION_VERSION,
        design=props.design,
        glasses=glasses,
        semi_apertures=semi_apertures,
        surfaces=surfaces,
    )


def _pair_options_from_props(props) -> bridge.PairOptions:
    return bridge.PairOptions(
        pair_enabled=bool(props.pair_enabled),
        ipd_mm=float(props.ipd_mm),
        large_porro=bool(props.large_porro),
        large_roof=bool(props.large_roof),
        reverse_porro=bool(props.reverse_porro),
        yaw_arcmin=float(props.yaw_arcmin),
        pitch_arcmin=float(props.pitch_arcmin),
        auto_collimate=bool(props.auto_collimate),
        hinge=props.hinge_enabled,
        right_yaw_arcmin=props.right_yaw_arcmin,
        right_pitch_arcmin=props.right_pitch_arcmin,
        left_prism=(
            float(props.left_prism_clock_arcmin),
            float(props.left_prism_yaw_arcmin),
            float(props.left_prism_pitch_arcmin),
        ),
        right_prism=(
            float(props.right_prism_clock_arcmin),
            float(props.right_prism_yaw_arcmin),
            float(props.right_prism_pitch_arcmin),
        ),
        left_objective=(
            float(props.left_objective_x_mm),
            float(props.left_objective_y_mm),
        ),
        right_objective=(
            float(props.right_objective_x_mm),
            float(props.right_objective_y_mm),
        ),
    )


def _pose_hinge(self, context):
    """Rotate the last built geometry about its axle, without cumulative drift."""
    scene = self.id_data
    if not self.assembly_token:
        return
    for col in _find_owned_collections(scene, self.assembly_token):
        radius = col.get("optics_hinge_radius")
        if not radius:
            continue
        angle = math.acos(self.ipd_mm / (2 * radius))
        delta = angle - math.acos(col["optics_built_ipd"] / (2 * radius))
        for obj in col.objects:
            part = obj.get(_PROP_PART, "")
            if obj.get(_PROP_TOKEN) != self.assembly_token:
                continue
            if part.startswith("right_"):
                obj.delta_rotation_euler.z = delta
            elif part.startswith("left_"):
                obj.delta_rotation_euler.z = -delta


def _clear_collimation_readout(props) -> None:
    props.hinge_summary = ""
    props.hinge_samples = ""
    props.collimation_status = ""
    props.collimation_reason = ""
    props.collimation_valid = ""
    props.collimation_before = ""
    props.collimation_after = ""
    props.collimation_adjustment = ""
    props.collimation_scale_text = ""
    props.collimation_iterations = 0
    props.lean_status = ""
    props.lean_summary = ""
    props.lean_warning = ""


def _apply_collimation_result(props, result: bridge.BuildResult) -> None:
    if result.mode != "pair" or result.collimation is None:
        _clear_collimation_readout(props)
        return
    c = result.collimation
    props.hinge_summary = ""
    props.hinge_samples = ""
    if c.hinge and c.hinge.samples:
        h = c.hinge
        lines = [
            f"60–75 mm   |   {len(h.samples)} poses",
            "Worst error (arcmin)",
            "               Before      After",
        ]
        for tag, pre, post in zip(("Left", "Right", "Pair"), h.before, h.after):
            lines.append(f"{tag:<7}   {pre:.4f}    {post:.4f}")
        if c.status == "solved":
            lines.extend(["Trim: yaw / pitch (arcmin)",
                          f"L   {h.left[0]:+.4f}   {h.left[1]:+.4f}",
                          f"R   {h.right[0]:+.4f}   {h.right[1]:+.4f}"])
        props.hinge_summary = "\n".join(lines)
        props.hinge_samples = "\n".join(
            f"{d:g}   {l:.4f}   {r:.4f}   {diff:.4f}" for d, l, r, diff in h.samples)
    props.collimation_status = c.status
    props.collimation_reason = c.reason
    props.collimation_valid = (
        f"L {c.left_valid}/{c.left_expected}, R {c.right_valid}/{c.right_expected}"
    )
    props.collimation_scale_text = f"{result.scale:g}x (IPD {result.ipd_mm:g} mm)" if result.ipd_mm is not None else f"{result.scale:g}x"
    if c.initial_h_arcmin is not None and c.initial_v_arcmin is not None:
        props.collimation_before = f"H {c.initial_h_arcmin:+.4f}, V {c.initial_v_arcmin:+.4f} '"
    else:
        props.collimation_before = "unavailable"
    if c.final_h_arcmin is not None and c.final_v_arcmin is not None:
        props.collimation_after = f"H {c.final_h_arcmin:+.4f}, V {c.final_v_arcmin:+.4f} '"
    else:
        props.collimation_after = "unavailable"
    if c.correction_yaw_arcmin is not None and c.correction_pitch_arcmin is not None:
        props.collimation_adjustment = (
            f"yaw {c.correction_yaw_arcmin:+.4f}, pitch {c.correction_pitch_arcmin:+.4f} '"
        )
    else:
        props.collimation_adjustment = (
            f"applied yaw {c.applied_yaw_arcmin:+.4f}, pitch {c.applied_pitch_arcmin:+.4f} '"
        )
    props.collimation_iterations = int(c.iterations) if c.iterations is not None else 0
    props.lean_status = c.lean_status
    props.lean_summary = ""
    props.lean_warning = ""
    if c.lean_status == "measured" and c.lean_after is not None:
        left_l, right_l, diff_l = c.lean_after
        props.lean_summary = f"L {left_l:+.2f}, R {right_l:+.2f}, diff {diff_l:+.2f}"
        if abs(diff_l) >= 1.0:
            props.lean_warning = "Barrel trim cannot fix lean"
    elif c.lean_status == "unavailable":
        props.lean_summary = "unavailable"


def _other_side(name: str) -> str:
    if name.startswith("left_"):
        return "right_" + name[5:]
    if name.startswith("right_"):
        return "left_" + name[6:]
    return name


def _correct_saved_sides() -> None:
    """Swap the side names in scenes saved before version 1.5.

    Those versions called the +X barrel "right". Every error stays on the same
    physical barrel, and built parts keep their place; only the names change.
    """
    tokens = set()
    for scene in bpy.data.scenes:
        props = scene.binocular_optics
        if props.sides_version >= _SIDES_VERSION:
            continue
        props.sides_version = _SIDES_VERSION
        # yaw_arcmin and pitch_arcmin always meant the +X barrel, so they need no change.
        for axis in ("yaw", "pitch"):
            old = f"left_{axis}_arcmin"
            if getattr(props, old) != 0.0:
                setattr(props, f"right_{axis}_arcmin", getattr(props, old))
                setattr(props, old, 0.0)
        for error in ("prism_clock_arcmin", "prism_yaw_arcmin", "prism_pitch_arcmin",
                      "objective_x_mm", "objective_y_mm"):
            left, right = (getattr(props, f"{side}_{error}") for side in ("left", "right"))
            if left != right:
                setattr(props, f"left_{error}", right)
                setattr(props, f"right_{error}", left)
        if props.assembly_token:
            tokens.add(props.assembly_token)
        if props.collimation_status:
            _clear_collimation_readout(props)
            props.last_status = "Left and right names corrected. Build again for a new readout."

    renamed = []
    for blocks in (bpy.data.objects, bpy.data.meshes, bpy.data.curves):
        for block in blocks:
            part = str(block.get(_PROP_PART, ""))
            if block.get(_PROP_TOKEN) not in tokens or _other_side(part) == part:
                continue
            block[_PROP_PART] = _other_side(part)
            if _other_side(block.name) != block.name:
                renamed.append((block, _other_side(block.name)))
    for i, (block, _name) in enumerate(renamed):
        block.name = f".bo_side_{i}"  # frees both names before either is reused
    for block, name in renamed:
        block.name = name


@bpy.app.handlers.persistent
def _on_load(_path=None, *_args) -> None:
    _correct_saved_sides()


@bpy.app.handlers.persistent
def _on_save(_path=None, *_args) -> None:
    for scene in bpy.data.scenes:
        scene.binocular_optics.sides_version = _SIDES_VERSION


def _correct_open_file() -> None:
    """For a file that was already open when the add-on was switched on."""
    if hasattr(bpy.types.Scene, "binocular_optics"):
        _correct_saved_sides()


def _strip_side_prefix(part_name: str) -> str:
    if part_name.startswith("left_"):
        return part_name[5:]
    if part_name.startswith("right_"):
        return part_name[6:]
    return part_name


def _part_material_kind(part_name: str) -> str:
    base_name = _strip_side_prefix(part_name)
    if base_name.startswith("housing_") or base_name.endswith("_rim"):
        return "housing"
    if "prism" in base_name:
        return "prism"
    return "lens"


def _create_material(kind: str, token: str):
    mat = bpy.data.materials.new(name=f".bo_stage_{kind}")
    mat[_PROP_MANAGED] = True
    mat[_PROP_TOKEN] = token
    mat[_PROP_KIND] = kind
    mat.use_nodes = True

    nt = mat.node_tree
    bsdf = None
    if nt is not None:
        for node in nt.nodes:
            if node.type == "BSDF_PRINCIPLED":
                bsdf = node
                break

    if kind == "housing":
        mat.diffuse_color = (0.075, 0.08, 0.09, 1.0)
        if bsdf is not None:
            bsdf.inputs["Base Color"].default_value = (0.06, 0.065, 0.075, 1.0)
            if "Metallic" in bsdf.inputs:
                bsdf.inputs["Metallic"].default_value = 0.2
            if "Roughness" in bsdf.inputs:
                bsdf.inputs["Roughness"].default_value = 0.62
    elif kind == "prism":
        mat.diffuse_color = (0.42, 0.86, 0.78, 0.52)
        if bsdf is not None:
            bsdf.inputs["Base Color"].default_value = (0.64, 0.93, 0.87, 1.0)
            if "Roughness" in bsdf.inputs:
                bsdf.inputs["Roughness"].default_value = 0.03
            if "IOR" in bsdf.inputs:
                bsdf.inputs["IOR"].default_value = 1.57
            if "Transmission Weight" in bsdf.inputs:
                bsdf.inputs["Transmission Weight"].default_value = 0.92
            if "Alpha" in bsdf.inputs:
                bsdf.inputs["Alpha"].default_value = 0.42
    elif kind == "rays":
        mat.diffuse_color = (1.0, 0.68, 0.10, 1.0)
        if bsdf is not None:
            bsdf.inputs["Base Color"].default_value = (1.0, 0.72, 0.14, 1.0)
            if "Roughness" in bsdf.inputs:
                bsdf.inputs["Roughness"].default_value = 0.2
            if "Emission Color" in bsdf.inputs:
                bsdf.inputs["Emission Color"].default_value = (1.0, 0.68, 0.10, 1.0)
            if "Emission Strength" in bsdf.inputs:
                bsdf.inputs["Emission Strength"].default_value = 3.0
    else:
        mat.diffuse_color = (0.56, 0.82, 0.96, 0.45)
        if bsdf is not None:
            bsdf.inputs["Base Color"].default_value = (0.74, 0.89, 0.97, 1.0)
            if "Roughness" in bsdf.inputs:
                bsdf.inputs["Roughness"].default_value = 0.04
            if "IOR" in bsdf.inputs:
                bsdf.inputs["IOR"].default_value = 1.52
            if "Transmission Weight" in bsdf.inputs:
                bsdf.inputs["Transmission Weight"].default_value = 0.94
            if "Alpha" in bsdf.inputs:
                bsdf.inputs["Alpha"].default_value = 0.36
    return mat


def _find_ray_path_objects(scene) -> list:
    if scene is None:
        return []
    return [obj for obj in scene.objects
            if obj.type == "CURVE" and obj.get(_PROP_RAY_PATHS, False)]


def _set_ray_visibility(scene, visible: bool) -> int:
    count = 0
    for obj in _find_ray_path_objects(scene):
        obj.hide_viewport = not visible
        # The callback can run for a scene outside the current view layer.
        # One visibility flag suffices and avoids stale per-layer hide bits.
        count += 1
    return count


def _on_show_rays_updated(self, context) -> None:
    scene = getattr(self, "id_data", None)
    if scene is None or not hasattr(scene, "objects"):
        scene = getattr(context, "scene", None)
    _set_ray_visibility(scene, bool(self.show_rays))


def _update_scene_matrices(scene) -> None:
    if scene is not None and scene.view_layers:
        scene.view_layers[0].update()


def _find_comparison_housing(scene, design: str | None = None) -> list:
    if scene is None:
        return []
    out = []
    for obj in scene.objects:
        tag = obj.get(_PROP_COMPARISON_HOUSING)
        if tag in _COMPARISON_DESIGNS and (design is None or tag == design):
            out.append(obj)
    return out


def _set_comparison_housing_visibility(scene, visible: bool) -> int:
    count = 0
    for obj in _find_comparison_housing(scene):
        obj.hide_viewport = not visible
        obj.hide_render = not visible
        count += 1
    return count


def _find_collection_by_name(root_col, name: str):
    for child in root_col.children:
        if child.name == name:
            return child
        found = _find_collection_by_name(child, name)
        if found is not None:
            return found
    return None


def _find_managed_collection(scene, token: str):
    if token:
        matches = _find_owned_collections(scene, token)
        if matches:
            return matches[0]
    for child in scene.collection.children:
        if child.get(_PROP_MANAGED):
            return child
    return None


def _find_comparison_anchor(comp_col, label: str, col_name: str):
    meshes = [obj for obj in comp_col.objects if obj.type == "MESH"]
    tagged = [obj for obj in meshes if obj.get(_PROP_PART) == "objective_0"]
    if len(tagged) == 1:
        return tagged[0]
    if len(tagged) > 1:
        raise ValueError(f"Multiple objective_0 anchors found in '{col_name}'.")
    target_name = f"{label} | objective_0"
    named = [obj for obj in meshes if obj.name == target_name]
    if len(named) == 1:
        return named[0]
    if len(named) > 1:
        raise ValueError(f"Multiple '{target_name}' anchors found in '{col_name}'.")
    raise ValueError(
        f"Comparison collection '{col_name}' is missing objective anchor '{target_name}'."
    )


def _find_source_scene_and_collection(comp_scene, design: str):
    label = _COMPARISON_SPECS[design][0]
    candidates = []
    for candidate in bpy.data.scenes:
        if candidate == comp_scene or candidate.get(_PROP_COMPARISON):
            continue
        c_props = getattr(candidate, "binocular_optics", None)
        if c_props is None or c_props.design != design:
            continue
        col = _find_managed_collection(candidate, c_props.assembly_token)
        if col is not None:
            candidates.append((candidate, col))
    if not candidates:
        raise ValueError(
            f"Missing editable {label} scene with a managed assembly. "
            f"Ensure the {label} scene exists and is built with Housing enabled."
        )
    if len(candidates) > 1:
        token_matched = [
            pair for pair in candidates
            if pair[0].binocular_optics.assembly_token
            and pair[1].get(_PROP_TOKEN) == pair[0].binocular_optics.assembly_token
        ]
        if len(token_matched) == 1:
            return token_matched[0]
        named = [pair for pair in candidates if design in pair[0].name.lower()]
        if len(named) == 1:
            return named[0]
        names = ", ".join(pair[0].name for pair in candidates)
        raise ValueError(
            f"Ambiguous editable {label} source scenes: {names}."
        )
    return candidates[0]


def _collect_source_housing(src_scene, src_col, design: str):
    label = _COMPARISON_SPECS[design][0]
    meshes = [obj for obj in src_col.objects if obj.type == "MESH"]
    anchors = [obj for obj in meshes if obj.get(_PROP_PART) == "objective_0"]
    if len(anchors) != 1:
        raise ValueError(
            f"Source {label} scene '{src_scene.name}' must have exactly one "
            f"mesh tagged {_PROP_PART}='objective_0' (found {len(anchors)})."
        )
    housing: list = []
    seen_parts: set[str] = set()
    for obj in meshes:
        part = obj.get(_PROP_PART)
        if not isinstance(part, str) or not part.startswith("housing_"):
            continue
        if part in seen_parts:
            raise ValueError(
                f"Source {label} scene '{src_scene.name}' has duplicate housing part '{part}'."
            )
        seen_parts.add(part)
        housing.append((part, obj))
    if not housing:
        raise ValueError(
            f"Source {label} scene '{src_scene.name}' has no housing parts. "
            "Enable Housing and rebuild it before showing comparison housing."
        )
    housing.sort(key=lambda item: item[0])
    return anchors[0], housing


def ensure_comparison_housing(scene, *, visible: bool | None = None) -> list:
    """Create or reuse both comparison barrel housing snapshots for ``scene``.

    Safe to call independent of the active context. Copies share source mesh
    data, are placed relative to each barrel's matched ``objective_0`` anchor,
    never carry managed assembly tags, and never modify source scenes.
    """
    if scene is None:
        raise ValueError("Comparison scene is required.")
    if not scene.get(_PROP_COMPARISON):
        raise ValueError(f"Scene '{scene.name}' is not a comparison scene.")

    existing_by_design = {d: _find_comparison_housing(scene, d) for d in _COMPARISON_DESIGNS}
    present = [d for d in _COMPARISON_DESIGNS if existing_by_design[d]]
    if len(present) == len(_COMPARISON_DESIGNS):
        return [obj for d in _COMPARISON_DESIGNS for obj in existing_by_design[d]]
    if present:
        missing = [d for d in _COMPARISON_DESIGNS if not existing_by_design[d]]
        raise ValueError(
            f"Comparison housing snapshot is incomplete (missing {', '.join(missing)}). "
            "Remove partial snapshot copies before retrying."
        )

    if visible is None:
        visible = bool(scene.binocular_optics.show_comparison_housing)

    _update_scene_matrices(scene)
    plans = []
    for design in _COMPARISON_DESIGNS:
        label, col_name = _COMPARISON_SPECS[design]
        comp_col = _find_collection_by_name(scene.collection, col_name)
        if comp_col is None:
            raise ValueError(
                f"Comparison scene '{scene.name}' is missing collection '{col_name}'."
            )
        comp_anchor = _find_comparison_anchor(comp_col, label, col_name)
        src_scene, src_col = _find_source_scene_and_collection(scene, design)
        _update_scene_matrices(src_scene)
        src_anchor, src_housing = _collect_source_housing(src_scene, src_col, design)
        try:
            delta = comp_anchor.matrix_world @ src_anchor.matrix_world.inverted()
        except ValueError as exc:
            raise ValueError(
                f"Source {label} anchor '{src_anchor.name}' has a non-invertible transform."
            ) from exc
        plans.append((design, label, comp_col, delta, src_housing))

    staged: list[tuple[object, object]] = []
    try:
        for design, label, comp_col, delta, src_housing in plans:
            for part_name, src_obj in src_housing:
                copy_obj = bpy.data.objects.new(
                    name=f"{label} | {part_name}",
                    object_data=src_obj.data,
                )
                staged.append((comp_col, copy_obj))
                copy_obj.parent = None
                copy_obj.matrix_world = delta @ src_obj.matrix_world
                copy_obj[_PROP_COMPARISON_HOUSING] = design
                copy_obj.hide_viewport = not visible
                copy_obj.hide_render = not visible
                for tag in (_PROP_MANAGED, _PROP_TOKEN, _PROP_PART, _PROP_KIND, _PROP_RAY_PATHS):
                    if tag in copy_obj:
                        del copy_obj[tag]
        for comp_col, copy_obj in staged:
            comp_col.objects.link(copy_obj)
    except Exception:
        for _comp_col, copy_obj in staged:
            if copy_obj.name in bpy.data.objects:
                bpy.data.objects.remove(copy_obj, do_unlink=True)
        raise

    _update_scene_matrices(scene)
    return [copy_obj for _comp_col, copy_obj in staged]


def _on_show_comparison_housing_updated(self, context) -> None:
    scene = getattr(self, "id_data", None)
    if scene is None or not hasattr(scene, "objects"):
        scene = getattr(context, "scene", None)
    if scene is None or not scene.get(_PROP_COMPARISON):
        return
    key = scene.as_pointer()
    if key in _COMPARISON_UPDATING:
        return
    _COMPARISON_UPDATING.add(key)
    try:
        if self.show_comparison_housing:
            ensure_comparison_housing(scene, visible=True)
            _set_comparison_housing_visibility(scene, True)
            self.last_error = ""
        else:
            _set_comparison_housing_visibility(scene, False)
    except Exception as exc:
        self.last_error = str(exc)
        self.show_comparison_housing = False
        _set_comparison_housing_visibility(scene, False)
    finally:
        _COMPARISON_UPDATING.discard(key)


def _find_owned_collections(scene, token: str) -> list:
    matches = []
    for child in scene.collection.children:
        if child.get(_PROP_MANAGED) and child.get(_PROP_TOKEN) == token:
            matches.append(child)
    return matches


def _cleanup_unused_owned(token: str) -> None:
    for mesh in list(bpy.data.meshes):
        if mesh.users == 0 and mesh.get(_PROP_MANAGED) and mesh.get(_PROP_TOKEN) == token:
            bpy.data.meshes.remove(mesh)
    for curve in list(bpy.data.curves):
        if curve.users == 0 and curve.get(_PROP_MANAGED) and curve.get(_PROP_TOKEN) == token:
            bpy.data.curves.remove(curve)
    for mat in list(bpy.data.materials):
        if mat.users == 0 and mat.get(_PROP_MANAGED) and mat.get(_PROP_TOKEN) == token:
            bpy.data.materials.remove(mat)


def _remove_datablocks(collection, objects, meshes, materials, curves=()) -> None:
    for obj in objects:
        if obj.name in bpy.data.objects:
            bpy.data.objects.remove(obj, do_unlink=True)
    if collection is not None and collection.name in bpy.data.collections:
        bpy.data.collections.remove(collection)
    for mesh in meshes:
        if mesh.name in bpy.data.meshes and mesh.users == 0:
            bpy.data.meshes.remove(mesh)
    for curve in curves:
        if curve.name in bpy.data.curves and curve.users == 0:
            bpy.data.curves.remove(curve)
    for mat in materials:
        if mat.name in bpy.data.materials and mat.users == 0:
            bpy.data.materials.remove(mat)


def _stage_and_swap(
    scene,
    token: str,
    design: str,
    obj_mesh: bridge.ObjMesh,
    ray_bundle: bridge.RayBundle | None = None,
    *,
    show_rays: bool = False,
    pair_mode: bool = False,
    hinge_radius: float | None = None,
) -> None:
    """Build all replacement datablocks first, then atomically swap into scene."""
    staged_col = None
    staged_objects = []
    staged_meshes = []
    staged_curves = []
    staged_materials: dict[str, object] = {}

    try:
        staged_col = bpy.data.collections.new(name=f".bo_stage_{design}")
        staged_col[_PROP_MANAGED] = True
        staged_col[_PROP_TOKEN] = token
        if hinge_radius is not None:
            staged_col["optics_hinge_radius"] = hinge_radius
            staged_col["optics_built_ipd"] = float(scene.binocular_optics.ipd_mm)

        if not pair_mode:
            from .barrel import finish_housing
            finish_housing(obj_mesh)
        scale = bridge.MM_TO_METERS
        for part in obj_mesh.parts:
            if not part.faces or not part.vertices:
                continue

            kind = _part_material_kind(part.name)
            mat = staged_materials.get(kind)
            if mat is None:
                mat = _create_material(kind, token)
                staged_materials[kind] = mat

            mesh = bpy.data.meshes.new(name=f".bo_stage_{part.name}_mesh")
            staged_meshes.append(mesh)
            mesh[_PROP_MANAGED] = True
            mesh[_PROP_TOKEN] = token
            mesh[_PROP_PART] = part.name

            verts_m = [(x * scale, y * scale, z * scale) for x, y, z in part.vertices]
            mesh.from_pydata(verts_m, [], part.faces)
            mesh.update()

            applied_custom_normals = False
            if (
                part.normals
                and len(mesh.polygons) == len(part.faces)
                and all(p.loop_total == 3 for p in mesh.polygons)
                and all(all(ni >= 0 for ni in fn) for fn in part.face_normals)
            ):
                loop_normals = []
                for fn in part.face_normals:
                    for ni in fn:
                        loop_normals.append(part.normals[ni])
                if len(loop_normals) == len(mesh.loops):
                    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
                    mesh.normals_split_custom_set(loop_normals)
                    applied_custom_normals = True

            if not applied_custom_normals and len(mesh.polygons) > 0:
                use_smooth = kind == "lens"
                mesh.polygons.foreach_set("use_smooth", [use_smooth] * len(mesh.polygons))
            mesh.update()

            mesh.materials.append(mat)

            obj = bpy.data.objects.new(name=f".bo_stage_{part.name}", object_data=mesh)
            staged_objects.append(obj)
            obj[_PROP_MANAGED] = True
            obj[_PROP_TOKEN] = token
            obj[_PROP_PART] = part.name
            obj[_PROP_KIND] = kind
            staged_col.objects.link(obj)

        # Hinged arms rotate independently, including their cached ray splines.
        if ray_bundle is not None and any(len(r.points) >= 2 for r in ray_bundle.rays):
            ray_mat = _create_material("rays", token)
            staged_materials["rays"] = ray_mat

            paths = ray_bundle.rays
            split = len(paths) // 2
            groups = [("", paths)] if hinge_radius is None else [
                ("right_", paths[:split]), ("left_", paths[split:])]
            for side, paths in groups:
                curve_data = bpy.data.curves.new(name=".bo_stage_ray_paths_curve", type="CURVE")
                staged_curves.append(curve_data)
                curve_data[_PROP_MANAGED] = True
                curve_data[_PROP_TOKEN] = token
                curve_data[_PROP_PART] = side + "ray_paths"
                curve_data[_PROP_KIND] = "rays"
                curve_data.dimensions = "3D"
                curve_data.resolution_u = 1
                curve_data.bevel_depth = _RAY_BEVEL_DEPTH_M
                curve_data.bevel_resolution = _RAY_BEVEL_RESOLUTION
                curve_data.materials.append(ray_mat)

                for ray in paths:
                    if len(ray.points) < 2:
                        continue
                    spline = curve_data.splines.new(type="POLY")
                    spline.points.add(len(ray.points) - 1)
                    for i, pt in enumerate(ray.points):
                        spline.points[i].co = (pt.x * scale, pt.y * scale, pt.z * scale, 1.0)

                ray_obj = bpy.data.objects.new(name=".bo_stage_ray_paths", object_data=curve_data)
                staged_objects.append(ray_obj)
                ray_obj[_PROP_MANAGED] = True
                ray_obj[_PROP_TOKEN] = token
                ray_obj[_PROP_PART] = side + "ray_paths"
                ray_obj[_PROP_KIND] = "rays"
                ray_obj[_PROP_RAY_PATHS] = True
                ray_obj.show_in_front = True
                ray_obj.hide_render = True
                ray_obj.hide_viewport = not show_rays
                staged_col.objects.link(ray_obj)
    except Exception:
        _remove_datablocks(
            staged_col,
            staged_objects,
            staged_meshes,
            list(staged_materials.values()),
            staged_curves,
        )
        raise

    # Swap only after staging succeeded completely.
    old_collections = _find_owned_collections(scene, token)
    scene.collection.children.link(staged_col)

    for old_col in old_collections:
        if old_col.users > 1:
            scene.collection.children.unlink(old_col)
            continue
        for old_obj in list(old_col.objects):
            if old_obj.get(_PROP_MANAGED) and old_obj.get(_PROP_TOKEN) == token:
                old_col.objects.unlink(old_obj)
                if old_obj.users == 0:
                    bpy.data.objects.remove(old_obj)
        if old_col.objects or old_col.children:
            del old_col[_PROP_MANAGED]
            del old_col[_PROP_TOKEN]
        else:
            bpy.data.collections.remove(old_col)

    _cleanup_unused_owned(token)

    # Restore clean human-readable names after removing the previous assembly.
    staged_col.name = f"BinocularOptics_{design}"
    for kind, mat in staged_materials.items():
        mat.name = f"BinocularOptics_{kind.capitalize()}"
    for obj in staged_objects:
        part_name = obj.get(_PROP_PART)
        if part_name:
            obj.name = part_name
            if obj.data is not None:
                suffix = "curve" if obj.type == "CURVE" else "mesh"
                obj.data.name = f"{part_name}_{suffix}"
    _set_ray_visibility(scene, show_rays)


def _set_error(props, operator, message: str):
    props.last_error = message
    props.last_status = ""
    operator.report({"ERROR"}, message)
    return {"CANCELLED"}


def _set_status(props, operator, message: str):
    props.last_error = ""
    props.last_status = message
    operator.report({"INFO"}, message)
    return {"FINISHED"}


class BinocularOpticsPreferences(bpy.types.AddonPreferences):
    bl_idname = _ADDON_ID

    executable_path: bpy.props.StringProperty(
        name="optics_assemble Executable",
        description=(
            "Trusted absolute path to the compiled optics_assemble executable. "
            "Never loaded from a .blend file"
        ),
        subtype="FILE_PATH",
        default="",
    )

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "executable_path")
        box = layout.box()
        box.label(text="Enter an absolute path to optics_assemble (no relative // paths).", icon="INFO")
        box.label(text="The executable is never invoked automatically when opening a file.")


class BinocularSurfaceProperty(bpy.types.PropertyGroup):
    group: bpy.props.StringProperty(name="Group", default="")
    index: bpy.props.IntProperty(name="Index", default=0)
    z_text: bpy.props.StringProperty(
        name="z (mm)",
        description="Axial vertex position in millimetres (stored as text for full double precision)",
        default="0",
    )
    radius_text: bpy.props.StringProperty(
        name="Radius (mm)",
        description="Signed radius of curvature in millimetres (stored as text for full double precision)",
        default="100",
    )
    is_air_boundary: bpy.props.BoolProperty(name="Air Boundary", default=False)
    glass_name: bpy.props.StringProperty(name="Glass Name", default="")
    glass: bpy.props.EnumProperty(
        name="Glass",
        description="Optical glass after this surface (derived from C++ material table)",
        items=_get_surface_glass_items,
        get=_get_glass_enum,
        set=_set_glass_enum,
    )


class BinocularOpticsSettings(bpy.types.PropertyGroup):
    assembly_token: bpy.props.StringProperty(default="")
    design: bpy.props.EnumProperty(
        name="Design",
        description="Single-barrel binocular optical design",
        items=[
            ("roof", "Schmidt-Pechan", "Schmidt-Pechan roof binocular barrel"),
            ("porro", "Porro", "Porro binocular barrel"),
            ("abbe_koenig", "Abbe-Koenig", "Abbe-Koenig roof binocular barrel"),
        ],
        default="roof",
    )
    show_objective: bpy.props.BoolProperty(name="Objective", default=True)
    show_prism: bpy.props.BoolProperty(name="Prism pair", default=True)
    show_flattener: bpy.props.BoolProperty(name="Field flattener", default=True)
    show_eyepiece: bpy.props.BoolProperty(name="Eyepiece", default=True)
    show_housing: bpy.props.BoolProperty(name="Housing", default=True)
    show_comparison_housing: bpy.props.BoolProperty(
        name="Housing",
        description="Toggle cached roof and Porro comparison housings together without rebuilding",
        default=False,
        update=_on_show_comparison_housing_updated,
    )
    show_rays: bpy.props.BoolProperty(
        name="Ray Paths",
        description="Toggle cached 555 nm CPU optical ray paths in Solid mode without rebuilding",
        default=False,
        update=_on_show_rays_updated,
    )
    pair_enabled: bpy.props.BoolProperty(
        name="Two barrels",
        description="Build paired left/right binocular barrels with IPD spacing and CPU collimation",
        default=False,
    )
    hinge_enabled: bpy.props.BoolProperty(
        name="Hinge-axis alignment", default=False,
        description="Use rigid arms and measure both axes against the hinge at 60–75 mm IPD")
    right_yaw_arcmin: bpy.props.FloatProperty(
        name="Right yaw (arcmin)", min=-10, max=10, precision=3)
    right_pitch_arcmin: bpy.props.FloatProperty(
        name="Right pitch (arcmin)", min=-10, max=10, precision=3)
    # Read once from files saved before version 1.5, then reset. See _correct_saved_sides.
    left_yaw_arcmin: bpy.props.FloatProperty(options={"HIDDEN"})
    left_pitch_arcmin: bpy.props.FloatProperty(options={"HIDDEN"})
    sides_version: bpy.props.IntProperty(default=0, options={"HIDDEN"})
    expand_internal: bpy.props.BoolProperty(name="Inside the barrels", default=False)
    left_prism_clock_arcmin: bpy.props.FloatProperty(
        name="Clock (')", min=-10.0, max=10.0, precision=3, default=0.0,
        description="Left second prism clocking error about +Z (arcmin)")
    left_prism_yaw_arcmin: bpy.props.FloatProperty(
        name="Yaw (')", min=-10.0, max=10.0, precision=3, default=0.0,
        description="Left second prism yaw error (arcmin)")
    left_prism_pitch_arcmin: bpy.props.FloatProperty(
        name="Pitch (')", min=-10.0, max=10.0, precision=3, default=0.0,
        description="Left second prism pitch error (arcmin)")
    left_objective_x_mm: bpy.props.FloatProperty(
        name="Obj X (mm)", min=-0.15, max=0.15, precision=3, default=0.0,
        description="Left objective X decenter in final millimetres")
    left_objective_y_mm: bpy.props.FloatProperty(
        name="Obj Y (mm)", min=-0.15, max=0.15, precision=3, default=0.0,
        description="Left objective Y decenter in final millimetres")
    right_prism_clock_arcmin: bpy.props.FloatProperty(
        name="Clock (')", min=-10.0, max=10.0, precision=3, default=0.0,
        description="Right second prism clocking error about +Z (arcmin)")
    right_prism_yaw_arcmin: bpy.props.FloatProperty(
        name="Yaw (')", min=-10.0, max=10.0, precision=3, default=0.0,
        description="Right second prism yaw error (arcmin)")
    right_prism_pitch_arcmin: bpy.props.FloatProperty(
        name="Pitch (')", min=-10.0, max=10.0, precision=3, default=0.0,
        description="Right second prism pitch error (arcmin)")
    right_objective_x_mm: bpy.props.FloatProperty(
        name="Obj X (mm)", min=-0.15, max=0.15, precision=3, default=0.0,
        description="Right objective X decenter in final millimetres")
    right_objective_y_mm: bpy.props.FloatProperty(
        name="Obj Y (mm)", min=-0.15, max=0.15, precision=3, default=0.0,
        description="Right objective Y decenter in final millimetres")
    hinge_summary: bpy.props.StringProperty()
    hinge_samples: bpy.props.StringProperty()
    expand_sweep: bpy.props.BoolProperty(name="Sweep details", default=False)
    ipd_mm: bpy.props.FloatProperty(
        update=_pose_hinge,
        name="IPD (mm)",
        description="Exit pupil interpupillary distance in millimetres (60 to 75 mm)",
        default=64.0,
        min=60.0,
        max=75.0,
        precision=2,
    )
    large_porro: bpy.props.BoolProperty(
        name="8x40",
        description="Scale paired Porro assembly uniformly by 1.6x for 40 mm objectives",
        default=False,
    )
    large_roof: bpy.props.BoolProperty(
        name="8x40",
        description="Scale paired Roof assembly uniformly by 1.6x for 40 mm objectives",
        default=False,
    )
    reverse_porro: bpy.props.BoolProperty(
        name="Reverse (objectives inside)",
        description="Use reverse Porro layout with objectives between the eyepieces",
        default=False,
    )
    yaw_arcmin: bpy.props.FloatProperty(
        name="Left yaw (arcmin)",
        description="Left barrel mechanical yaw error relative to right, pivoted around left eye (-10 to +10 arcmin)",
        default=0.0,
        min=-10.0,
        max=10.0,
        precision=3,
    )
    pitch_arcmin: bpy.props.FloatProperty(
        name="Left pitch (arcmin)",
        description="Left barrel mechanical pitch error relative to right, pivoted around left eye (-10 to +10 arcmin)",
        default=0.0,
        min=-10.0,
        max=10.0,
        precision=3,
    )
    auto_collimate: bpy.props.BoolProperty(
        name="Auto Collimate",
        description="Align both eyes to the hinge in hinge mode, or the left eye to the right in fixed mode",
        default=False,
    )

    collimation_status: bpy.props.StringProperty(default="")
    collimation_reason: bpy.props.StringProperty(default="")
    collimation_valid: bpy.props.StringProperty(default="")
    collimation_before: bpy.props.StringProperty(default="")
    collimation_after: bpy.props.StringProperty(default="")
    collimation_adjustment: bpy.props.StringProperty(default="")
    collimation_scale_text: bpy.props.StringProperty(default="")
    collimation_iterations: bpy.props.IntProperty(default=0)
    lean_status: bpy.props.StringProperty(default="")
    lean_summary: bpy.props.StringProperty(default="")
    lean_warning: bpy.props.StringProperty(default="")

    has_defaults: bpy.props.BoolProperty(default=False)
    loaded_design: bpy.props.StringProperty(default="")
    glass_choices: bpy.props.StringProperty(default="")

    objective_semi_aperture: bpy.props.StringProperty(
        name="Semi-aperture (mm)",
        description="Objective semi-aperture in millimetres (stored as text for full double precision)",
        default="",
    )
    flattener_semi_aperture: bpy.props.StringProperty(
        name="Semi-aperture (mm)",
        description="Field flattener semi-aperture in millimetres (stored as text for full double precision)",
        default="",
    )
    eyepiece_semi_aperture: bpy.props.StringProperty(
        name="Semi-aperture (mm)",
        description="Eyepiece semi-aperture in millimetres (stored as text for full double precision)",
        default="",
    )
    surfaces: bpy.props.CollectionProperty(type=BinocularSurfaceProperty)

    show_rx_objective: bpy.props.BoolProperty(name="Objective", default=True)
    show_rx_flattener: bpy.props.BoolProperty(name="Field flattener", default=False)
    show_rx_eyepiece: bpy.props.BoolProperty(name="Eyepiece", default=False)

    last_error: bpy.props.StringProperty(default="")
    last_status: bpy.props.StringProperty(default="")


class BINOCULAR_OPTICS_OT_load_defaults(bpy.types.Operator):
    bl_idname = "binocular_optics.load_defaults"
    bl_label = "Load / Reset Defaults"
    bl_description = "Load default prescription and glass choices from optics_assemble"

    def execute(self, context):
        props = context.scene.binocular_optics
        try:
            exe = _get_trusted_executable(context)
            rx = bridge.fetch_defaults(exe, props.design)
            _apply_prescription_to_props(props, rx)
        except bridge.BridgeError as exc:
            return _set_error(props, self, str(exc))
        except Exception as exc:
            return _set_error(props, self, f"Unexpected error loading defaults: {exc}")
        return _set_status(
            props,
            self,
            f"Loaded {rx.design} defaults ({len(rx.surfaces)} surfaces, {len(rx.glasses)} glasses)",
        )


class BINOCULAR_OPTICS_OT_build(bpy.types.Operator):
    bl_idname = "binocular_optics.build"
    bl_label = "Build / Update"
    bl_options = {"REGISTER", "UNDO"}
    bl_description = "Validate edits, build preview geometry via optics_assemble, and update this scene's assembly"

    def execute(self, context):
        scene = context.scene
        props = scene.binocular_optics
        try:
            exe = _get_trusted_executable(context)
            rx = _build_prescription_from_props(props, exe)
            enabled = _enabled_map(props)
            pair_opts = _pair_options_from_props(props)
            result = bridge.build_preview(exe, rx, enabled, pair_options=pair_opts)
            if result.obj is None:
                raise bridge.BridgeError("optics_assemble did not produce preview OBJ geometry")
            token = _ensure_token(props)
            _stage_and_swap(
                scene,
                token,
                rx.design,
                result.obj,
                result.rays,
                show_rays=bool(props.show_rays),
                pair_mode=(result.mode == "pair"),
                hinge_radius=(result.collimation.hinge.radius
                              if result.collimation and result.collimation.hinge else None),
            )
            _apply_collimation_result(props, result)
        except bridge.BridgeError as exc:
            return _set_error(props, self, str(exc))
        except Exception as exc:
            return _set_error(props, self, f"Unexpected error building assembly: {exc}")
        mode_label = f"{rx.design.title()} pair" if result.mode == "pair" else rx.design.title()
        return _set_status(props, self, f"{mode_label} | {result.caps} caps | {len(result.obj.parts)} parts")


class BINOCULAR_OPTICS_OT_export_optics(bpy.types.Operator):
    bl_idname = "binocular_optics.export_optics"
    bl_label = "Export .optics"
    bl_description = "Validate edits and export a CS184_OPTICS file using current design, edits, and toggles"

    check_existing: bpy.props.BoolProperty(default=True, options={"HIDDEN"})
    filepath: bpy.props.StringProperty(
        name="File Path",
        description="Destination .optics file path",
        subtype="FILE_PATH",
        default="",
    )
    filter_glob: bpy.props.StringProperty(
        default="*.optics",
        options={"HIDDEN"},
    )

    def invoke(self, context, _event):
        props = context.scene.binocular_optics
        if not self.filepath:
            self.filepath = f"{props.design}.optics"
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        props = context.scene.binocular_optics
        try:
            exe = _get_trusted_executable(context)
            rx = _build_prescription_from_props(props, exe)
            enabled = _enabled_map(props)
            pair_opts = _pair_options_from_props(props)
            if not self.filepath.lower().endswith(".optics"):
                raise bridge.BridgeError("Choose an output filename ending in .optics")
            result = bridge.export_optics(
                exe,
                rx,
                enabled,
                bpy.path.abspath(self.filepath),
                pair_options=pair_opts,
            )
        except bridge.BridgeError as exc:
            return _set_error(props, self, str(exc))
        except Exception as exc:
            return _set_error(props, self, f"Unexpected error exporting .optics: {exc}")
        status_msg = result.summary
        if (
            result.mode == "pair"
            and result.collimation is not None
            and result.collimation.status in ("solved", "measured")
        ):
            status_msg = f"{status_msg} | alignment {result.collimation.status}"
        return _set_status(props, self, status_msg)


class VIEW3D_PT_binocular_optics(bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Optics"
    bl_label = "Binocular Optics"

    def _draw_group(self, layout, props, group: str):
        box = layout.box()
        toggle_attr = _GROUP_TOGGLE_PROPS[group]
        expanded = getattr(props, toggle_attr)
        enabled = getattr(props, f"show_{group}")
        label = _GROUP_LABELS[group]
        if not enabled:
            label = f"{label} (hidden)"

        header = box.row(align=True)
        header.prop(
            props,
            toggle_attr,
            text="",
            icon="TRIA_DOWN" if expanded else "TRIA_RIGHT",
            emboss=False,
        )
        header.label(text=label)

        if not expanded:
            return

        if not enabled:
            note = box.row()
            note.label(text="Excluded from build; edits are preserved.", icon="HIDE_ON")

        box.prop(props, _GROUP_SEMI_PROPS[group], text="Semi-ap (mm)")
        rows = [s for s in props.surfaces if s.group == group]
        if not rows:
            box.label(text="No surfaces loaded.")
            return

        col = box.column(align=True)
        hdr = col.row(align=True)
        hdr = hdr.split(factor=.10, align=True)
        hdr.label(text="#")
        hdr = hdr.row(align=True)
        hdr.label(text="z (mm)")
        hdr.label(text="R (mm)")
        hdr.label(text="Glass")

        for surf in rows:
            row = col.row(align=True)
            row = row.split(factor=.10, align=True)
            row.label(text=str(surf.index))
            row = row.row(align=True)
            row.prop(surf, "z_text", text="")
            row.prop(surf, "radius_text", text="")
            if surf.is_air_boundary:
                locked = row.row(align=True)
                locked.enabled = False
                locked.label(text="air")
            else:
                row.prop(surf, "glass", text="")

    def draw(self, context):
        layout = self.layout
        props = context.scene.binocular_optics
        if context.scene.get(_PROP_COMPARISON):
            box = layout.box()
            box.label(text="Roof and Porro comparison")
            box.prop(props, "show_comparison_housing")
            box.prop(props, "show_rays")
            box.label(text="4 rays per barrel at 555 nm")
            if props.last_error:
                err_box = layout.box()
                err_box.alert = True
                for line in textwrap.wrap(props.last_error, width=38) or [props.last_error]:
                    err_box.label(text=line)
            layout.label(text="For prescription edits, switch")
            layout.label(text="scenes to Schmidt-Pechan, Porro, or Abbe-Koenig.")
            return
        prefs = _get_addon_preferences(context)

        if prefs is None or not prefs.executable_path.strip():
            warn = layout.box()
            warn.alert = True
            warn.label(text="Executable not configured.", icon="ERROR")
            warn.label(text="Set path in Add-on Preferences.")

        layout.prop(props, "design", expand=True)

        pair_box = layout.box()
        pair_box.prop(props, "pair_enabled")
        if props.pair_enabled:
            col = pair_box.column(align=True)
            col.prop(props, "hinge_enabled")
            col.prop(props, "ipd_mm", slider=True)
            if props.design == "porro":
                col.prop(props, "large_porro")
                col.prop(props, "reverse_porro")
                if props.large_porro and not props.reverse_porro and not props.hinge_enabled and props.ipd_mm < 63:
                    col.label(text="Try 64 mm for clearance", icon="INFO")
            else:
                col.prop(props, "large_roof")
            col.prop(props, "yaw_arcmin")
            col.prop(props, "pitch_arcmin")
            if props.hinge_enabled:
                col.prop(props, "right_yaw_arcmin")
                col.prop(props, "right_pitch_arcmin")
            col.prop(props, "auto_collimate")
            int_box = pair_box.box()
            int_hdr = int_box.row(align=True)
            int_hdr.prop(
                props,
                "expand_internal",
                text="",
                icon="TRIA_DOWN" if props.expand_internal else "TRIA_RIGHT",
                emboss=False,
            )
            int_hdr.label(text="Inside the barrels")
            if props.expand_internal:
                cols = int_box.split(factor=0.5, align=True)
                prism_label = "Prism" if props.design == "abbe_koenig" else "Second prism"
                left_col = cols.column(align=True)
                left_col.label(text="Left")
                left_col.label(text=prism_label)
                left_col.prop(props, "left_prism_clock_arcmin")
                left_col.prop(props, "left_prism_yaw_arcmin")
                left_col.prop(props, "left_prism_pitch_arcmin")
                left_col.prop(props, "left_objective_x_mm")
                left_col.prop(props, "left_objective_y_mm")
                right_col = cols.column(align=True)
                right_col.label(text="Right")
                right_col.label(text=prism_label)
                right_col.prop(props, "right_prism_clock_arcmin")
                right_col.prop(props, "right_prism_yaw_arcmin")
                right_col.prop(props, "right_prism_pitch_arcmin")
                right_col.prop(props, "right_objective_x_mm")
                right_col.prop(props, "right_objective_y_mm")
            if props.collimation_status:
                res_box = pair_box.box()
                res_box.label(text=f"Last build | {props.collimation_status}")
                if props.collimation_scale_text and not props.hinge_summary:
                    res_box.label(text=f"Scale: {props.collimation_scale_text}")
                if props.collimation_valid:
                    res_box.label(text=f"Valid rays: {props.collimation_valid}")
                if props.hinge_summary:
                    for line in props.hinge_summary.splitlines():
                        res_box.label(text=line)
                    res_box.prop(props, "expand_sweep")
                    if props.expand_sweep:
                        res_box.label(text="IPD    Left    Right    Pair")
                        for line in props.hinge_samples.splitlines():
                            res_box.label(text=line)
                elif props.collimation_status == "unavailable":
                    if props.collimation_reason:
                        for line in textwrap.wrap(props.collimation_reason, width=36):
                            res_box.label(text=line)
                else:
                    if props.collimation_before:
                        res_box.label(text=f"Before: {props.collimation_before}")
                    if props.collimation_after:
                        res_box.label(text=f"After:  {props.collimation_after}")
                    if props.collimation_adjustment:
                        for line in textwrap.wrap("Adjust " + props.collimation_adjustment, width=31):
                            res_box.label(text=line)
                    if props.collimation_status == "solved":
                        res_box.label(text=f"Iterations: {props.collimation_iterations}")
                if props.lean_status:
                    res_box.label(text="Image lean (arcmin)")
                    if props.lean_summary:
                        res_box.label(text=props.lean_summary)
                    if props.lean_warning:
                        res_box.label(text=props.lean_warning, icon="ERROR")

        toggles = layout.box()
        toggles.label(text="Components")
        col = toggles.column(align=True)
        col.prop(props, "show_objective")
        col.prop(props, "show_prism")
        col.prop(props, "show_flattener")
        col.prop(props, "show_eyepiece")
        col.prop(props, "show_housing")
        col.separator()
        col.prop(props, "show_rays")
        if props.show_rays and not _find_ray_path_objects(context.scene):
            hint = toggles.row()
            hint.label(text="Click Build / Update once to cache ray paths.", icon="INFO")

        actions = layout.column(align=True)
        actions.operator("binocular_optics.load_defaults", icon="FILE_REFRESH")
        row = actions.row(align=True)
        row.operator("binocular_optics.build", icon="MOD_BUILD")
        row.operator("binocular_optics.export_optics", icon="EXPORT")

        if props.last_error:
            err_box = layout.box()
            err_box.alert = True
            for line in textwrap.wrap(props.last_error, width=38) or [props.last_error]:
                err_box.label(text=line)
        elif props.last_status:
            status_box = layout.box()
            status_box.label(text=props.last_status, icon="CHECKMARK")

        if props.has_defaults:
            rx_header = layout.row()
            is_large = (props.design == "porro" and props.large_porro) or (
                props.design in ("roof", "abbe_koenig") and props.large_roof
            )
            if props.pair_enabled and is_large:
                rx_header.label(text="Base prescription (mm, 1.6x scale)")
            else:
                rx_header.label(text="Base prescription (mm)")
            for grp in bridge.LENS_GROUPS:
                self._draw_group(layout, props, grp)
        else:
            info = layout.box()
            info.label(text="Click Load / Reset Defaults to edit surfaces.")


_CLASSES = (
    BinocularOpticsPreferences,
    BinocularSurfaceProperty,
    BinocularOpticsSettings,
    BINOCULAR_OPTICS_OT_load_defaults,
    BINOCULAR_OPTICS_OT_build,
    BINOCULAR_OPTICS_OT_export_optics,
    VIEW3D_PT_binocular_optics,
)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.binocular_optics = bpy.props.PointerProperty(type=BinocularOpticsSettings)
    bpy.app.handlers.load_post.append(_on_load)
    bpy.app.handlers.save_pre.append(_on_save)
    if hasattr(bpy.data, "scenes"):
        _correct_open_file()
    else:  # Blender limits access to the file while it switches add-ons on
        bpy.app.timers.register(_correct_open_file, first_interval=0.0)


def unregister():
    for handlers, func in ((bpy.app.handlers.load_post, _on_load), (bpy.app.handlers.save_pre, _on_save)):
        if func in handlers:
            handlers.remove(func)
    if hasattr(bpy.types.Scene, "binocular_optics"):
        del bpy.types.Scene.binocular_optics
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
