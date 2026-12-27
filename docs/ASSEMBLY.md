# Modular binocular geometry (`optics_assemble`)

A standalone CPU C++17 tool that builds one Schmidt–Pechan **roof** barrel,
one **Porro** barrel, or one **Abbe–Koenig** (`abbe_koenig`) roof prism barrel
using the standard objective and `FLAT` field-flattened eyepiece prescription.
The Abbe–Koenig prism is one cemented block with two 30° faces and a roof whose
ridge runs along the axis 3a below it. Every reflection is total (no silvering),
with 4 reflections per ray, and the barrel is 43.2 mm longer in 8×25 than the
Schmidt–Pechan layout. It emits:

1. A native `CS184_OPTICS` file with exact analytic spherical lens caps and
   planar prism facets for the existing spectral renderer.
2. An optional grouped `.obj` preview mesh (in millimetres) for visual
   inspection in Blender. **The OBJ mesh never feeds optical tracing.**

## Architecture

| File | Role |
|---|---|
| [`tools/assembly_data.py`](../tools/assembly_data.py) | Data-only bridge exporting prescription parameters and 40-band material tables from `binocular.py`, `binocular_scene.py`, and `porro.py` (no triangles or prism vertices baked) |
| [`src/optics/assembly_data.h`](../src/optics/assembly_data.h) | Checked-in generated C++ header produced by `tools/assembly_data.py` |
| [`src/optics/assembly.h`](../src/optics/assembly.h) | Typed C++17 configuration (`AssemblyConfig`), component ownership metadata (`CapRecord`, `TriRecord`), and builder API |
| [`src/optics/assembly.cpp`](../src/optics/assembly.cpp) | Double-precision geometry construction (signed radii, cap axes, coating order, oriented prism facets, Porro offset, coordinate turn), `.optics` writer, and grouped `.obj` preview writer |
| [`src/optics/rays.h`](../src/optics/rays.h) / [`src/optics/rays.cpp`](../src/optics/rays.cpp) | CPU double-precision optical ray tracer for the actual `Assembly` at 555 nm (analytic spherical caps, oriented finite triangles, Snell refraction, metal reflection, TIR, black termination) |
| [`src/optics/pair.h`](../src/optics/pair.h) / [`src/optics/pair.cpp`](../src/optics/pair.cpp) | Paired binocular builder (IPD spacing, Porro +45° roll, X-mirror right barrel, optional 1.6× 8×40 uniform scaling, left-barrel yaw/pitch pivot, 2×2 finite-difference Newton collimation solve) |
| [`src/optics/pair_housing.cpp`](../src/optics/pair_housing.cpp) | Fitted prism cases, objective bells, ocular cups, bridge and center drum |
| [`src/optics/assemble.cpp`](../src/optics/assemble.cpp) | Standalone CLI executable (`optics_assemble`) |
| [`tests/assembly.py`](../tests/assembly.py) | Numerical parity against Python writers, component removal/restoration, OBJ grouping, and invalid CLI tests |
| [`tests/optical_rays.py`](../tests/optical_rays.py) | Ray-path continuity, reflection/refraction counts, roof face coverage, Porro offset, edits, removals, vignetting, CLI hygiene, and sidecar parser validation |
| [`tests/pair.py`](../tests/pair.py) | Paired binocular geometry, 8×40 scaling, IPD/objective offsets, 8-ray collimation solve, partial components, invalid flags, and Python bridge tests |
| [`tests/internal_errors.py`](../tests/internal_errors.py) | Prism and objective errors, image lean, trims that leave lean unchanged, roof air gap, and rejected options |
| [`tests/blender_internal.py`](../tests/blender_internal.py) | Error controls and lean readout in Blender, export leaving the last build readout alone, and save/reopen |
| [`tests/blender_sides.py`](../tests/blender_sides.py) | Scenes saved before version 1.5 keep each error on the same physical barrel |
| [`tests/blender_pair.py`](../tests/blender_pair.py) | Headless Blender smoke test for paired controls, skipped `finish_housing()`, material classification, 8-ray curve, and persisted collimation readout |

## Regenerate prescription data header

Run from the repository root (deterministic output with `\n` line endings):

```powershell
$env:PYTHONPATH=(Resolve-Path ../work/runtime).Path
python tools/assembly_data.py
```

## Build

`optics_assemble` is a standalone C++17 target in `CMakeLists.txt` with no
CUDA, OpenGL, CGL, Python, or Blender runtime dependencies. Configuring the full project still requires its normal build dependencies.

Using the existing configured build directory:

```powershell
cmake --build ../work/modular-build --config Release --target optics_assemble --parallel 4
```

Or configure a fresh build directory:

```powershell
cmake -S . -B ../work/modular-build -G "Visual Studio 17 2022" -A x64 "-DCMAKE_POLICY_VERSION_MINIMUM=3.5"
cmake --build ../work/modular-build --config Release --target optics_assemble --parallel 4
```

## Usage

```text
optics_assemble --design <roof|porro|abbe_koenig> --out <file.optics> [--obj <file.obj>] [--rays <file.rays>] [--without <comp[,comp...]> ...]
```

Valid component names for `--without` (repeatable or comma-separated):

- `objective` — objective doublet caps, rim tubes, and dedicated front/rear retaining rings
- `prism` — prism pair (including ground flanks and Porro grooves) and dedicated prism mounts/shelf
- `flattener` — field flattener caps, rim tube, and dedicated front/rear edge rings
- `eyepiece` — eyepiece lens caps, rim tubes, and dedicated front/rear edge rings
- `housing` — outer/inner barrel tubes, stops, retaining/edge rings, and prism mounts

Removing a group removes its rims and dedicated mounts without refocusing or
shifting any other group. Independent stops are preserved whenever `housing` is
enabled: the entrance aperture stop stays when `objective` is removed, and the
field stop stays when `flattener` or `eyepiece` is removed. Adding a group back
restores the exact original geometry. Removing the flattener alone leaves the eyepiece at its original position and can cause severe defocus and vignetting. Use a separately optimized prescription for a fair image-quality comparison.

Examples:

```powershell
$exe = "../work/modular-build/Release/optics_assemble.exe"

# Full roof barrel with Blender preview
& $exe --design roof --out roof.optics --obj roof.obj

# Full Porro barrel without the field flattener (field stop and all other optics preserved)
& $exe --design porro --without flattener --out porro_no_flat.optics --obj porro_no_flat.obj

# Combine multiple disabled components
& $exe --design roof --without flattener,housing --out roof_core.optics
```

On success, stdout prints the design, disabled components, primitive counts,
output paths, and the renderer-frame eye coordinates in millimetres (matching
`binocular_scene.eye(b.FLAT.eye)` / `porro.eye(Porro(), b.FLAT.eye)`).

## Orientation and Blender import

Both `.optics` and `.obj` use **millimetres (mm)** in the spectral renderer
frame:

- Half-turn about the Y axis relative to the barrel design frame:
  `(x, y, z) = (-x_barrel, y_barrel, -z_barrel)`.
- `+z` points toward the outside world, `+y` is up, `-z` points toward the eye.
- Porro barrels preserve the exact 3D fold offset on the flattener, eyepiece,
  and eyepiece-side housing.

To import the preview `.obj` into Blender (File → Import → Wavefront `.obj`):

- Set **Split By Object** (or keep **Import Objects**) so each named part
  appears separately:
  - Lenses and rims: `objective_0..2`, `objective_rim`, `flattener_0..1`,
    `flattener_rim`, `eyepiece_0..5`, `eyepiece_rim`
  - Prisms (separate objects): `pechan_prism` and `schmidt_prism` for roof;
    `porro_prism_1` and `porro_prism_2` for Porro
  - Housing: `housing_aperture_stop`, `housing_field_stop`, `housing_barrel`,
    `housing_objective_rings`, `housing_flattener_rings`,
    `housing_eyepiece_rings`, `housing_prism_mount`
- **Forward Axis:** `Z` (or `-Z` if aligning the eye toward `+Z`), **Up Axis:** `Y`.
- **Scale:** `1.0` if working directly in mm units, or `0.001` for Blender's
  default metre scene scale.

## CPU ray-path sidecar (`--rays`)

Pass `--rays <file.rays>` to trace a deterministic bundle of 4 on-axis parallel
rays in double precision directly against the constructed `Assembly` (analytic
spherical caps and oriented finite triangles — never the Blender preview mesh):

- **Wavelength:** single green band at **555 nm** (`kBandsUm[17] = 0.555` um).
- **Initial bundle:** `x ∈ {-7, -3, +3, +7}` mm, `y = 0` mm (nonzero and
  symmetric across `x = 0` so rays hit both sides of the roof ridge), traveling
  along renderer `-Z` from 15 mm in front of the front-most optical element or
  aperture stop.
- **Physics:** nearest positive intersection with a `1e-6` mm self-hit
  tolerance, Snell refraction using each surface's `front`/`back` media,
  reflection on metals (`silver`) and total internal reflection (TIR),
  termination on diffuse/black surfaces (`black`), escape (with a 25 mm exit
  segment), or a 64-event limit. No Fresnel ghost rays, no CUDA, and no GPU.
- **Default counts:** roof rays cross the eyepiece with 15 refractions and 6
  reflections (1 silver mirror + 5 TIR, hitting both roof faces); Porro rays
  cross with 15 refractions and 4 TIR reflections, shifted by the exact Porro
  3D fold offset. Empty assemblies emit `ray_count 0`.
- **CLI safety:** duplicate `--rays`, empty paths, combining `--rays` with
  `--defaults`, and any path collision among `--out`, `--obj`, `--rays`, and
  `--prescription` (case-insensitive on Windows) exit non-zero before writing
  any output file. Calls without `--rays` are unchanged.

Versioned text format (`optics_rays 1`, renderer frame in millimetres):

```text
optics_rays 1
design <roof|porro|abbe_koenig>
wavelength_nm 555
frame renderer_mm
ray_count <N>
ray <idx> <start_x> <start_y> <start_z> <dir_x> <dir_y> <dir_z>
point <idx> <seq> <x> <y> <z> <event> <part> <surface>
...
end <idx> <termination> <refraction_count> <reflection_count>
```

Events are `start`, `refract`, `reflect`, `tir`, `black`, `escape`, `limit`, or
`invalid`; non-surface points use `-` for `<part>` and `<surface>`. Coordinates
and directions are formatted with full IEEE-754 double round-trip precision.

In the Blender **Optics** panel, **Build / Update** computes and caches these
paths as one hidden `CURVE` object (`ray_paths`, `POLY` splines, thin bevel,
warm material, `show_in_front=True`, `hide_render=True`, scaled `0.001` from mm
to metres) inside the managed collection. Toggle **Ray Paths** to show or hide
cached curves immediately in Solid mode (including through opaque housing)
without launching `optics_assemble` or rebuilding. External comparison curves
in the same scene carrying the custom property `binocular_optics_ray_paths=True`
are toggled together without affecting other scenes or unrelated objects. Old
scenes without cached ray paths prompt to click **Build / Update** once.

## Prescription format and Blender 4.5 add-on

### CLI flags for prescriptions

`optics_assemble` supports exporting and loading a versioned plain-text
prescription format covering the `objective`, `flattener`, and `eyepiece`
surfaces (axial vertex `z`, signed radius, and glass after each surface) plus
per-group semi-apertures. Glass choices are derived directly from the C++
material table (`src/optics/assembly_data.h`).

```text
# Print default prescription (round-trip IEEE-754 doubles) to stdout; no output files
optics_assemble --design <roof|porro|abbe_koenig> --defaults

# Build with a custom validated prescription file
optics_assemble --design <roof|porro|abbe_koenig> --prescription <file> --out <file.optics> [--obj <file.obj>] [--without ...]
```

Format (`optics_prescription 1`):

- `optics_prescription 1` header (required first directive)
- `design <roof|porro|abbe_koenig>` (must match `--design`)
- `glasses <g1> <g2> ...` (all non-metal, non-air materials from C++)
- `semi_aperture <objective|flattener|eyepiece> <mm>`
- `surface <group> <index> <z_mm> <radius_mm> <glass>` in fixed group/index order

`--prescription` is validated strictly before any output file is written:
completeness, exact group sizes, finite decimal values, allowed glass materials,
preserved fixed `air` boundaries, strictly increasing axial vertices within
each group, nonintersecting edges at the group semi-aperture, and
`0 < semi_aperture < |radius|`. Invalid input exits non-zero with a diagnostic
on stderr and leaves existing outputs untouched.

### Add-on layout and installation (Blender 4.5 legacy add-on)

The add-on lives in [`blender/binocular_optics/`](../blender/binocular_optics/)
with no third-party dependencies:

- `blender/binocular_optics/__init__.py` — Blender 4.5 registration, preferences, scene properties, operators, and View3D sidebar **Optics** panel
- `blender/binocular_optics/bridge.py` — Pure-Python prescription serializer/parser, safe subprocess invocation, and grouped OBJ parser

To install as a ZIP package in Blender 4.5, zip the `binocular_optics` directory
so the archive root contains:

```text
binocular_optics/
  __init__.py
  bridge.py
  barrel.py
```

Then in Blender 4.5:

1. Open **Edit → Preferences → Add-ons**, click the top-right drop-down, and
   choose **Install from Disk…**, selecting the ZIP archive.
2. Enable **Object: Binocular Optics**.
3. Expand the add-on entry and set **optics_assemble Executable** to the
   explicit **absolute path** of your compiled `optics_assemble` binary
   (relative `//` paths and paths stored inside `.blend` files are rejected).

### Using the Optics panel

Open the 3D Viewport sidebar (`N`) → **Optics**:

- Choose **Roof** or **Porro**.
- Toggle any of the five components: **Objective**, **Prism pair**, **Field flattener**, **Eyepiece**, **Housing** (all enabled by default). Hidden groups retain their edited prescription values.
- Click **Load / Reset Defaults** to populate semi-apertures, surface entries, and C++ glass choices with full round-trip precision (stored as text so Blender's 32-bit float properties never round unchanged values). Fixed `air` boundaries are locked.
- Click **Build / Update** to validate edits, invoke `optics_assemble` in a temporary directory, stage replacement meshes/materials via the Blender data API, and swap only this scene's managed assembly. Failed builds leave the last good model intact and display the error in the panel.
- Click **Export .optics** to save a `CS184_OPTICS` file using the current design, edits, and component toggles (unchecking **Housing** removes housing geometry from both the viewport preview and `.optics` export).

### Comparison scene housing toggle

In comparison scenes (`scene["binocular_optics_comparison"] = True`), the
**Optics** panel shows a single **Housing** checkbox immediately above **Ray
Paths**. Toggling **Housing** shows or hides both cached roof and Porro
single-barrel housings together via `hide_viewport` and `hide_render`, without
running `optics_assemble`, rebuilding geometry, or affecting ray paths,
labels, unrelated objects, or the editable **Roof** and **Porro** scenes.

- On first enable in an existing comparison file (or when pre-populated via
  `binocular_optics.ensure_comparison_housing(scene)`), the add-on stages
  distinct object copies sharing source mesh data for every `housing_*` part
  from each editable scene's managed collection (rim objects stay with glass).
- Each barrel's transform is derived from its source and comparison
  `objective_0` anchors; copies are tagged with
  `binocular_optics_comparison_housing` (`"roof"` or `"porro"`), carry no
  managed assembly tags, and live in `Roof | exposed optics` and
  `Porro | exposed optics`.
- Copies are reused on subsequent toggles and after save/reopen as a static
  snapshot, so later edits to editable scenes do not alter them. Missing source
  scenes, anchors, or housing parts leave the checkbox off with no partial
  copies and display the error in the comparison panel.

### Viewing the barrel

Start in an empty scene or open a sample file. The default cube can hide the entire instrument. In the Outliner, select the generated collection's objects and press Numpad Period to frame them. Use Solid shading with Material colors. The **Housing** checkbox includes the optical stops and mounts in C++ and a charcoal sleeve, ribbed grip and collars in Blender. The add-on trims oversized baffle edges in the preview. The cosmetic details never enter the optical path. Uncheck **Housing** and click **Build / Update** to inspect the glass.

The two layouts share the same lens prescription. Switching designs preserves edits. Surface positions are local axial coordinates before the renderer coordinate turn and Porro offset. Validation checks lens groups individually. It does not check for collisions between groups or automatically refocus. Blender mesh edits are preview-only and are replaced on rebuild.

### Units, materials, and cleanup

- C++ emits millimetres (mm); the add-on converts preview vertices to **metres**
  (`0.001` scale) without modifying scene unit settings.
- Named parts are preserved (`objective_0`, `pechan_prism`, `porro_prism_1`,
  `housing_barrel`, etc.) with distinct charcoal housing, translucent blue lens
  glass, and cyan-tinted prism glass materials.
- Repeat builds replace only the current scene's tagged assembly, clean up
  unused owned mesh/material datablocks, and never touch unrelated objects.

## Hinge-axis alignment in Blender

Use an editable pair scene. In **Optics**, enable **Two barrels** and
**Hinge-axis alignment**, then click **Build / Update**. Drag **IPD (mm)**
through 60–75 mm. The two arms and their cached rays rotate immediately
around the fixed spindle. The mesh and splines retain the last built
prescription. Changing glass, components, mechanical errors, or solver mode
requires another **Build / Update**. **Export .optics** always uses the
selected IPD and current settings. The comparison snapshot is static.

Enter left and right mounting errors in arcminutes. With **Auto Collimate**
off, build to inspect the input errors. With it on, build to solve once for
both eyes. **Sweep details** shows each optical axis relative to the hinge
and the difference between them. Positive yaw tips the objective toward +X,
positive pitch toward −Y in the neutral frame. The displayed trims are
additive mechanical corrections. The input fields stay unchanged so the
same error can be reproduced.

### Geometry and checks

The model assumes a straight Z spindle. Each model has its own arm radius `R`
(42, 46 or 60 mm) and mounting angle, listed under `--large` and `--reverse`
below. These are model choices, not measurements of a product.
For IPD `d`, the left arm rotates by `-acos(d/(2R))` and the right by the
opposite angle. The pupils share a height that changes as the arms pivot.
Every model supports the entire interval in hinge mode. The original translating layout remains available without `--hinge`.

The CPU solver aligns the mean outgoing ray direction of each barrel to
−Z, using four on-axis rays per eye at 555 nm. It holds the resulting four
corrections fixed. Under rigid rotation around Z, incident axial light is
unchanged and the outgoing paths rotate with the arm. Each axis therefore
retains its angular distance from the spindle. The solver targets less than
0.0025 arcmin per eye, leaving margin for the sum of both errors between
samples. It checks both eyes and their mismatch against 0.01 arcmin at every
whole millimetre plus the selected setting. Reported maxima refer to these
samples. These are numerical model tolerances, not manufacturing tolerances.

```powershell
& $exe --design porro --pair --hinge --large-porro --ipd 66.5 --right-yaw-arcmin -2 --right-pitch-arcmin 1 --yaw-arcmin 3 --pitch-arcmin -2 --collimate --out hinge.optics --rays hinge.rays
python tests/hinge.py $exe
python tests/internal_errors.py $exe
# With Blender's bpy installed
python tests/blender_hinge.py $exe
python tests/blender_internal.py $exe
python tests/blender_sides.py $exe
```

## Paired binoculars and CPU collimation (`--pair`)

Single-barrel behavior is unchanged unless `--pair` is specified. In pair mode:

```text
optics_assemble --design <roof|porro|abbe_koenig> --pair
                [--ipd <60..75>] [--large | --large-porro] [--reverse]
                [--hinge [--right-yaw-arcmin <-10..10>] [--right-pitch-arcmin <-10..10>]]
                [--yaw-arcmin <-10..10>] [--pitch-arcmin <-10..10>]
                [--collimate]
                --out <file.optics> [--obj <file.obj>] [--rays <file.rays>]
                [--prescription <file>] [--without <comp[,comp...]> ...]
```

- **Shared materials and prefixed part names:** One merged `CS184_OPTICS`
  assembly with shared materials, diffuses, and unprefixed surface
  identifiers. Barrel parts have a `left_` or `right_` prefix. The shared
  `housing_focus_drum` has no prefix.
- **Housing fit:** When `housing` is enabled, `fitPairHousing(local, cfg)`
  (implemented in `src/optics/pair_housing.cpp`) runs on the unscaled single
  barrel **before** scaling, roll, mirroring, or placement.
  The two channels must clear the center plane after adjustment. With
  the fixed-pair 8×40 housing use at least 63 mm IPD, preferably 64 mm or more
  when testing tilt. Both smaller designs support the full 60–75 mm range.
  The bridge follows IPD. Its center drum is a visual model with no focus linkage.
  This clearance check does not test arbitrary prescription edits for mechanical interference.
- **8×25 and 8×40 models (`--large`, `--large-porro`, `--reverse`):**
  `--large` (any design in `--pair` mode) and `--large-porro` (Porro + `--pair`
  only; cannot be combined with `--large`) uniformly scale all geometry, radii,
  apertures, pupil, ray launch offsets, and housing by `1.6` (40 mm clear
  objective diameter, 34.56 mm eye lens diameter) while leaving spectral
  material and coating parameters unchanged. `--reverse` (Porro + `--pair` only)
  turns each barrel around its pupil so the objectives sit closer together than
  the eyepieces and prints `layout: reverse` after `scale:`.
  All six models use a fixed hinge radius, hinge clock, and fixed-layout roll:
  roof 8×25 (scale 1, hinge radius 42 mm, hinge clock 23°), roof 8×40 (scale
  1.6, hinge radius 46 mm, hinge clock 49.3°), Porro 8×25 (scale 1, hinge radius
  42 mm, hinge clock 23°), Porro 8×40 (scale 1.6, hinge radius 42 mm, hinge
  clock 23°), reverse Porro 8×25 (scale 1, hinge radius 42 mm, hinge clock
  149°, fixed roll 104.5°), reverse Porro 8×40 (scale 1.6, hinge radius
  60 mm, hinge clock 152.5°, fixed roll 92.5°, prism size `a = 11` mm),
  Abbe–Koenig 8×25 (scale 1, hinge radius 42 mm, hinge clock 47°), and
  Abbe–Koenig 8×40 (scale 1.6, hinge radius 42 mm, hinge clock 47°).
  The 8×40 reverse Porro uses smaller prisms and a wider hinge because two
  40 mm objectives cannot sit between the eyes at normal eye spacing in a flat
  layout, so they sit above the eyepieces, about 56 mm apart. Focus is
  maintained automatically by keeping `air + path/n` constant when `a` changes
  from the prescription default. The smaller prisms cost almost no light in the
  centre of the view and about 8% near its edge (12% in the worst direction).
  Base prescription inputs remain in original unscaled millimetres. This is a
  geometrically scaled prescription, not a separately optimized commercial
  instrument.
- **Layout and mirroring:** Roof barrels stay straight and parallel at
  `(±IPD/2, 0, eye.z)`. Porro rolls the left barrel by `+45°` about world `+Z`
  (mapping local eye shift `(-s, +s)` to `(-√2·s, 0)`), places exit pupils at
  `(±IPD/2, 0, scaled_eye.z)` so objectives sit farther apart than eyepieces,
  and mirrors world `X` for the right barrel while reversing triangle winding to
  preserve oriented normals.
- **Sign conventions (right-handed renderer frame: `+X` left, `+Y` up, `+Z`
  toward world, `-Z` toward eye):**
  - Sides are named for the viewer, who looks along `+Z`. The `+X` barrel serves
    the left eye.
  - Left-barrel mechanical tilt pivots around `left_eye = (+IPD/2, 0, eye.z)`
    with `R(yaw, pitch) = Rx(pitch) · Ry(yaw)`.
  - Positive `yaw` tilts the objective (`+Z`) toward `+X` (left) and an outgoing
    `-Z` ray toward `-X`.
  - Positive `pitch` tilts the objective (`+Z`) toward `-Y` (down) and an
    outgoing `-Z` ray toward `+Y`.
  - Optical residual angles are measured as left minus right mean normalized
    escaped ray directions:
    `H = (atan2(meanL.x, -meanL.z) - atan2(meanR.x, -meanR.z)) · 10800/π`,
    `V = (atan2(meanL.y, -meanL.z) - atan2(meanR.y, -meanR.z)) · 10800/π`
    (arcminutes).
- **CPU collimation (`--collimate`):** Launches 4 world `-Z` rays per barrel
  (8 sequential rays in one `RayBundle`) at matching local pupil offsets scaled
  by `scale`, avoiding the roof ridge, without rotating incident rays with the
  barrel. Uses valid escaped rays that traversed all required optical components
  including the final eyepiece surface, with no black or stray hits. An
  iterative central-difference 2×2 Newton solve adjusts left-barrel mechanical
  yaw/pitch to `< 0.01` arcmin residual (rejecting singular Jacobians, missing
  coverage, or non-convergence). Without `--collimate`, incomplete
  configurations still build and report `collimation_status: unavailable`.
- **Blender add-on (v1.7.0):** Adds **Two barrels** (`pair_enabled`),
  `ipd_mm`, **8x40** (`large_porro` or `large_roof`, kept separately for each
  design), **Reverse** (`reverse_porro`), `yaw_arcmin`,
  `pitch_arcmin`, **Auto Collimate** (`auto_collimate`), collapsible **Inside
  the barrels** internal misalignment controls, and a persistent collimation
  and image lean readout (before/after residual, mechanical adjustment, valid
  ray counts, scale) in editable scenes. Passes identical pair options to builds
  and `.optics` exports. **Export .optics** never overwrites the **Last build**
  readout; for measured or solved pair exports it appends
  `| alignment <status>` to the export status line. Paired builds skip
  `finish_housing()` completely and strip `left_`/`right_` prefixes solely for
  material classification.

### Files made before version 1.5

Earlier versions called the `+X` barrel "right", although it serves the viewer's
left eye. Only names have changed. Geometry, numbers and signs are the same.

- **`.blend`:** the add-on corrects old scenes when they open. Every error stays
  on the same physical barrel, and part names and field labels swap. The old
  "Last build" readout is cleared, so build again to fill it. Snapshot scenes
  have no side names and stay as they are.
- **`.optics`:** these files contain no side names and need no change.
- **Command line:** `--yaw-arcmin` and `--pitch-arcmin` still set the `+X` barrel,
  now called left. The options for the other barrel are now
  `--right-yaw-arcmin` and `--right-pitch-arcmin`. In `--left-prism-arcmin`,
  `--right-prism-arcmin`, `--left-objective-mm` and `--right-objective-mm`,
  left and right now mean the viewer's sides.
- Use the add-on and `optics_assemble` from the same version. The add-on refuses
  an older program for paired builds.

### Internal errors inside a barrel and image lean

Both fixed and hinge pair modes support opt-in internal misalignments fixed to
each barrel (applied after placement, clocking, and mirroring, and before any
barrel tilt or hinge roll):

```text
--left-prism-arcmin <clock,yaw,pitch>    --right-prism-arcmin <clock,yaw,pitch>
--left-objective-mm <x,y>                --right-objective-mm <x,y>
--lean
```

- **Prism (`porro_prism_2` / `schmidt_prism` / `abbe_koenig_prism`):** Rotates
  only the glass tris (including its blackened faces and groove) about the
  centre of its bounding box by `R(yaw, pitch) * Rz(clock)`. For `abbe_koenig`,
  the cemented block moves as a whole (no air gap check). Mounts and housing
  stay fixed.
  Each angle must be a finite decimal within `[-10, +10]` arcmin; positive
  `clock` is right-handed about `+Z`, and `yaw`/`pitch` share the same sign
  convention as barrel tilt (`R(yaw, pitch) = Rx(pitch) * Ry(yaw)`).
- **Objective:** Translates objective caps and tris by `(x, y, 0)` in **final
  millimetres** (after `--large-porro` scaling). Aperture stop and housing rings
  stay fixed. Offsets must be finite with `hypot(x, y) <= 0.15` mm.
- **Validation:** Each option requires `--pair`, rejects duplicates, blank
  entries, wrong counts, and conflicts with `--defaults`. Nonzero errors on a
  disabled prism or objective are rejected. On roof designs, the Pechan–Schmidt
  air gap is `0.05` mm; any rotation that moves a `schmidt_prism` vertex onto or
  past the opposing Pechan `window` face is rejected before writing files.
- **Image lean (`--lean` or any nonzero internal error):** Traces the four
  launch points per barrel with incoming directions tilted by `±0.25°` in X and
  Y (keeping the `z = 0` crossing fixed), builds the central-difference 2×2
  Jacobian `J = d(u_out)/d(u_in)` with `u = (d.x/-d.z, d.y/-d.z)`, and reports
  `atan2(J10 - J01, J00 + J11)` in arcminutes. Positive lean is right-handed
  about `+Z`, which appears **clockwise** to a viewer at the eyepiece looking
  toward `+Z`. Lean is independent of IPD.
  Clocking `porro_prism_2` turns the image by twice the clocking angle. Clocking
  `schmidt_prism` turns it by only `1 - cos 45° = 0.293` times, because that prism
  deviates the axis by 45°. Prism yaw and pitch also add a little lean on the roof design.
- **Whole-barrel collimation cannot fix lean:** `--collimate` trims whole
  barrels to cancel axis errors (including those caused by internal prism tilt
  or objective decenter), but **lean from prism clocking cannot be removed by
  whole-barrel trims** — removing image lean requires a prism adjustment.
- **Additional stdout lines** (emitted only when `--lean` is passed or any
  internal error is nonzero; the Blender bridge always passes `--lean` in pair
  mode):

```text
internal_left: clock=<v> yaw=<v> pitch=<v> x=<v> y=<v>
internal_right: clock=<v> yaw=<v> pitch=<v> x=<v> y=<v>
image_lean_status: measured|unavailable
image_lean_initial_arcmin: left=<v> right=<v> difference=<v>
image_lean_final_arcmin: left=<v> right=<v> difference=<v>
```

  `difference = left - right` in arcminutes (`%.6f`). The last two lines are
  emitted only when `image_lean_status` is `measured`.

## Verification

```powershell
$env:CUDA_VISIBLE_DEVICES='-1'
cmake -S . -B ../work/modular-build
cmake --build ../work/modular-build --config Release --target optics_assemble --parallel 4
$env:PYTHONPATH=(Resolve-Path ../work/runtime).Path
python tests/assembly.py ../work/modular-build/Release/optics_assemble.exe
python tests/blender_bridge.py ../work/modular-build/Release/optics_assemble.exe
python tests/pair.py ../work/modular-build/Release/optics_assemble.exe
python tests/optical_rays.py ../work/modular-build/Release/optics_assemble.exe
git diff --check
git status --short
```

When Blender's `bpy` Python module is installed, run the headless add-on smoke,
pair, and comparison housing tests:

```powershell
$env:PYTHONPATH=''
../work/bpy-env/Scripts/python.exe tests/comparison_housing.py
../work/bpy-env/Scripts/python.exe tests/blender_smoke.py ../work/modular-build/Release/optics_assemble.exe
../work/bpy-env/Scripts/python.exe tests/blender_pair.py ../work/modular-build/Release/optics_assemble.exe
```

## Limitations

- Fixed-pair alignment evaluates one IPD. Hinge mode covers 60–75 mm.
  Both assume a distant on-axis target at 555 nm. They do not model
  hinge play, flexure, off-axis field matching or chromatic alignment.

- Targets the standard `OBJECTIVE` and `FLAT` eyepiece prescriptions with the
  default MgF2 coating and bare roof faces; surface vertices, signed radii,
  semi-apertures, and glass choices can be edited via `--prescription` and the
  Blender add-on, while prism dimensions, stops, and coatings remain fixed in
  the C++ defaults.
- The OBJ export is tessellated solely for visual preview in Blender and is
  never read back by `CS184_OPTICS` or the spectral renderer.
- Curved lens faces are exported analytically as `cap` statements in `.optics`;
  only the OBJ preview samples them into triangles (`ObjOptions::capRings`,
  `capSectors`).
- Polarisation, roof phase error, and diffraction remain outside the spectral
  renderer, matching the existing Python writers.
- The `--rays` overlay traces a single 555 nm green band of 4 deterministic
  on-axis rays with no Fresnel ghost reflections, no dispersion fan, and no
  off-axis field bundles.
- `optics_assemble` runs only on explicit user action (never automatically on
  `.blend` load) and uses only the absolute executable path configured in
  Add-on Preferences.

## Example: adding a new selectable group

To add a new component (for example, a removable `sunshade` tube in front of the
objective):

1. Add `Sunshade` to `enum class Component` in `src/optics/assembly.h`, bump
   `kComponentCount` to `6`, and extend `ComponentSet::flags` defaults to 6
   `true` entries.
2. Handle `Component::Sunshade` in `componentName()` and `parseComponent()` in
   `src/optics/assembly.cpp`.
3. Add any new dimensions (e.g. length, inner radius) to `HousingConfig` (and
   `tools/assembly_data.py` if derived from Python prescriptions).
4. In `buildAssembly()` (`src/optics/assembly.cpp`), guard creation with
   `if (cfg.enabled.isEnabled(Component::Sunshade))` and pass
   `Component::Sunshade` as the owner and `"sunshade"` as `partName` to
   `b.addTube(...)`.
5. Update the `--without` help text in `src/optics/assemble.cpp` and add a
   removal/restoration check in `tests/assembly.py`.
