# Engine requirements and known limitations

> This public copy leaves out the CPU renderer, the course scene files and parts of the GPU
> renderer. Commands that use `pathtracer.exe` need the full version. See the
> [README](README.md#what-is-left-out).

The baseline includes milestone 6c. Later work adds 6d pressure
discharge, 6e droplet drag and mesh breakdown stop, 6f puncture refinement and 6g, which fixes the cause of
the mesh breakdown. 6g changes the shape and thickness of every evolved
deformed bubble, so older deformed renders do not reproduce exactly. The links below point into the current checkout.

**Interpretation.** This engine renders a prescribed sequence of bubble
states. Its numerical checks cover internal consistency and selected
analytical limits. No high-speed footage calibration has been completed.
Do not interpret a convincing render, small conservation residual or the
air suppression percentages as measured behavior of real soap solutions.

## Before running

1. Start at the repository root in a fresh PowerShell process. Follow the
   [Windows build and smoke test](docs/REFERENCE.md#windows-build-and-smoke-test).
   The tested configuration is Windows x64, VS 2022, CMake, FreeType,
   NVIDIA RTX 5080 and CUDA 12.8 NVRTC. This is a reference configuration,
   not a minimum hardware spec. Other OS, WSL and GPU combinations are
   unverified here. Build with `ENABLE_CUDA_RENDERER=ON`.
2. Use a working NVIDIA driver. The backend selects device 0 and loads
   NVRTC at runtime (`nvrtc64_120_0.dll` or `libnvrtc.so.12`). Put matching
   NVRTC and builtins on the library path. `CS184_NVRTC` overrides the
   compiler library path. Keep the source tree at the build location.
   Reconfigure and rebuild after moving it. C++ header changes require a
   rebuild even when kernel sources are runtime compiled.
3. Python, NumPy and Pillow are for tests and comparison scripts. The C++
   application runs independently. [experiments/spectral](experiments/spectral)
   is a separate prototype. Use full-frame file output for reproducibility.
4. Inspect inherited settings with `Get-ChildItem Env:CS184_*`. Start with
   simulation flags, spectrum overrides and output paths unset. Variables
   persist between runs in a shell. Use separate processes for concurrent
   variants and distinct output filenames. Keep the same camera, scene,
   sampling budget, pre-state and seed for paired comparisons.

### Small end-to-end check

Run in a clean session after the Release build. This starts with a spherical
mesh at rest and enables a single puncture, droplets, recoil and air.
The last argument is the original scene, not an exported mesh.

```powershell
$exe = "./build/Release/pathtracer.exe"
$env:CS184_RENDERER = "spectral"
$env:CS184_FILM_MODEL = "inertial"
$env:CS184_FILM_SECONDS = "0"
$env:CS184_FILM_DEFORM = "1"
$env:CS184_FILM_DEFORM_AMP = "0"
$env:CS184_FILM_RUPTURE = "1"
$env:CS184_FILM_RUPTURE_MS = "1.8"
$env:CS184_FILM_DROPLETS = "1"
$env:CS184_FILM_RECOIL = "1"
$env:CS184_FILM_AIR = "1"
& $exe -r 192 192 -s 400 -a 400 0 -l 1 -m 6 -c tests/comparison/deform.cam -f build/burst.png tests/comparison/bubble.dae
if ($LASTEXITCODE) { throw "Bubble render failed" }
```

Expect `[CUDA] spectral` with `ms tracing`, a PNG and stage logs including
`[Film]`, `[Deform]`, `[Rupture]`, `[Droplets]`, `[Recoil]` and `[Air]`.
This small image checks execution. Micrometre-scale droplets can be subpixel.
Use higher resolution or closer framing to assess them. Close the test
shell before trying another preset.

## Compatibility and units

Settings below abbreviate `CS184_FILM_*` to the suffix. Use explicit values.
See [simulation.h](src/film/simulation.h) for parsing order and
[the reference](docs/REFERENCE.md) for the individual mode controls.

| Selection | Required setup and exclusions |
|---|---|
| `CS184_RENDERER` | Default `cpu`. Use `cuda` for RGB or `spectral` for wavelength transport. Cell rendering follows the CPU path. A plain RGB CUDA failure may fall back to CPU. Spectral or explicitly selected film modes can fail outright. Check the actual log. |
| `MODEL` | Default `perlin` is procedural. `constant` uses a uniform thickness. Neither runs the grid solver. Both return early, so shape or deformation flags alone can appear to do nothing. |
| `MODEL=fluid` or `inertial` | Full-frame CUDA, at least one thin-film sphere, no thin-film triangle inputs. Other materials may use triangles. Inertial spin, vortex and shear controls require `inertial`. |
| `SHAPE=1` or `DEFORM=1` | Choose one with a grid solver. The small oscillator and large triangle mesh cannot be combined. Both are off by default. |
| `RUPTURE=1` | Requires `DEFORM=1`. Positive tension and nonzero seed direction required. At zero elapsed time the surface is intact. No spontaneous puncture. |
| `DROPLETS=1`, `RECOIL=1` | Each independently requires rupture. Shedding alone leaves the center fixed. Recoil works without droplets. |
| `AIR=1` | Requires recoil. Zero air density, or `AIR_CA=0` with `AIR_CD=0`, disables added mass and drag. Pre-burst gas inertia, shear and venting are separate controls. |
| `DROP_DRAG=1` | Requires droplets. Off by default. Slows detached drops only and does not act back on the bubble. |
| `RUPTURE_REFINE=1` to `4` | Requires rupture. Default 0. Use level 3 or 4 when the first 0.2 ms matters, for example for venting. |
| `VENT=1` | Requires recoil. Optional with or without air and droplets. Set `AIR_STEP_US` and `VENT_STEP_US` equal for comparisons (e.g. 10). The smaller active step wins. Zero vent scale disables the pressure force. |

- `SECONDS` advances pre-puncture state from initialization (0–600 s).
  Default 30 s for plain fluid, 0.1 s for inertial or either geometry mode.
  `RUPTURE_MS` advances **milliseconds** since puncture. Keep the first
  clock fixed for an opening sequence. A valid numeric input can still
  exceed a stability, topology or work limit. One frame replays the history.
- `RADIUS_MM` (1–100, default 15) sets the largest thin-film sphere's
  physical radius. Others scale proportionally. Adding a larger sphere
  changes existing spheres' physics. Scene units are separate from SI.
  `NM` (100–1000, default 550) sets nominal film thickness. Tension is
  per interface in N/m. Positive gravity points along world minus Y.
- Global controls apply across bubbles. Each has its own state, mass,
  loop and budget. There is no collision, coalescence or shared airflow.
  Smaller bubbles may exhaust their usable rupture interval first.

## Limitations register

IDs are stable references for issues and future commits. Test filenames
are relative to [tests](tests). Each entry names a check and remaining work.

### Rendering

| ID | Current boundary and consequence | How to revisit |
|---|---|---|
| R1 | [CUDA export](src/cuda/export.cpp) supports spheres and triangles, 32-bit indexing and input BVH depth at most 63. Supported lights are point, directional, area, infinite hemisphere and at most one valid environment map. Unsupported primitive, material or light can abort export. | Run `cuda-smoke.ps1`. Add small fixtures before extending the exporter. Verify camera clipping and scale. The CUDA ray epsilon is fixed in world units, so extreme scales and tiny objects merit intersection checks. |
| R2 | CPU environment lighting covers the background and matte surfaces only: mirrors, glass and films do not reflect the environment map there, and it is sampled evenly over the sphere. The CPU renderer has no transmission through rough materials. CPU is not a ground truth reference for these features. The alternative triplanar Perlin implementation is duplicated on CPU and GPU. | See [trace.cu](src/cuda/trace.cu). The noise code is not in this copy. Set `CS184_CHECK_PERLIN=1` for the 4,096-position comparison, then unset it. Maintain both copies. |
| R3 | Spectral mode traces one band per sample, 40 centers from 385 to 775 nm in 10 nm steps. Narrow lines and fast spectral oscillations may be undersampled. RGB reconstruction cannot recover the original spectrum. Elastic transport excludes fluorescence. Analytic observer fits, normalization, exposure and gamma affect displayed color. | Run `spectral_transport.py`. Use complete cycles (e.g. `-s 400 -a 400 0`). Compare linear bands before PNGs. The viewer's block-averaged differences measure noise and disagreement, not physical accuracy. |
| R4 | Native spectra require 40 ordered samples and scene-specific indices. Area lights and visible emitters are separate. The environment uses reconstructed RGB. A spectral cube costs another 160 GPU bytes/pixel, plus host/output storage. Partial cycles can leave zero bins. | Recheck `CS184_SPECTRA=list` after scene or BVH changes. Match light and emission data. See [native spectra](docs/REFERENCE.md#native-spectra-and-per-pixel-output). Reduce resolution or unset `CS184_SPECTRAL_OUTPUT` when memory is tight. |
| R5 | [Backend](src/cuda/backend.cpp) tracing time excludes runtime compilation, transfer and saving. Host mesh evolution, remeshing, clipping, replay and BVH work can dominate. No general CPU/GPU speedup claim follows from one scene or unequal sample budgets. | Record end-to-end time and stage timings separately. Compare equal workloads and equal image noise, include warm-up and device details. |
| R6 | [Rough films and metals](docs/REFERENCE.md#rough-thin-films-and-metals) use single scattering, so light that would bounce twice between facets is lost. Seen head-on, a perfect mirror loses 1% at alpha 0.1, 5% at 0.2, 12% at 0.3, 31% at 0.5 and 69% at 1, so very rough metals look too dark. Every facet has the same layer thickness, with both faces parallel, so a free-standing film never blurs what is seen through it. Metal constants are bulk values, while real films of 10 to 20 nm can differ or break into islands. Solids do not absorb inside. On the CPU, highlights ignore `thickness_swing_nm`. | Run `rough_film.py`. It checks the optics against a separate matrix method, the sampling against direct integration, and the images against smooth materials and plain path tracing. |
| R8 | Diffuse surfaces weight area lights by one factor of distance too much, following the original `AreaLight::sample_L`. Rough materials on the GPU use the correct weight and the CPU uses the original one. In the Cornell boxes the light source is 0.6 x 0.8 but the visible lamp is 0.8 x 0.6, so rough and mirror reflections of the lamp differ in shape. | Correct the light formula and the scene files together, then re-tune brightness. |
| R9 | [Petrol on water](docs/REFERENCE.md#rough-thin-films-and-metals) uses a model petrol of 65% octane and 35% toluene by volume, because no measured dispersion curve was found. Its index is 1.431 at 589 nm. Real blends vary. Absorption in petrol and water is neglected. The slick shape is an artistic pattern, not a spreading or evaporation simulation. The reversed p-polarised fringes between about 55 and 77 degrees from vertical can only be seen separately with `CS184_POLARIZATION=1` and a polarizer. | Regenerate with `generate_liquids.py` for another blend. Run `rough_film.py` groups `optics`, `phase` and `spill`. |
| R10 | [Antireflective coatings](docs/REFERENCE.md#rough-thin-films-and-metals) take 1 to 8 lossless layers of even thickness on a transparent solid. Metal layers, metal substrates, thickness that varies over a curved lens, and free-standing stacks are not supported. Indices for magnesium fluoride and silica are bulk values, and evaporated films are often less dense. The four-layer green design in `ar_coating.py` was fitted here to give a green reflection and is not a manufacturer's recipe. The tint is sensitive: a few nanometres change it. Light is unpolarised and one design is used on both faces. | Run `rough_film.py` groups `optics`, `coating` and `tint`. Coatings reflect so little that plain sampling looks grainy: set `CS184_ROUGH_SPLIT=0.2`, and set it before running the tests to check that mode. |
| R11 | [Optical instruments](docs/REFERENCE.md#optical-instruments) are traced by brightness, with polarization if `CS184_POLARIZATION=1`. Interference between the halves of the roof, diffraction and the blur that a phase coating removes are calculated apart from the renderer in [binocular.py](tools/binocular.py) and applied as a blur per wavelength, for the middle of the view only. The lens shapes and the roof coating were fitted here and are not a manufacturer's design. The housing absorbs nearly everything, so stray light from the barrel walls is missing. Glass and coatings do not absorb, faces are perfect, and the silver index is a coarse table. Ray offsets are fixed at 1e-4 world units, so use millimetres. | Run `optics.py`. It compares directions and brightness through the whole barrel with a double precision ray trace. |
| R13 | The [Porro barrel](tools/porro.py), the flattened eyepiece and the [transmission curves](tools/transmission.py) share the limits of the roof prism barrel. Glass absorption is calculated apart from the renderer, for the middle of the view, so path traced pictures are a few percent too bright. Lens shapes were fitted here. The flattener lowers field curvature and distortion but adds colour fringes (3.8 against 1.7 arcminutes at 1.5 degrees off axis, 480 to 630 nm), and its image lies inside the first doublet, so the field edge is soft. The grooves in the Porro prisms leave one bright stray patch beside the exit pupil. | Run `optics.py` groups `porro`, `flat` and `losses`, then `porro_prism.py`, `flat_field.py` and `transmission.py` in `tests/comparison`. |
| R14 | The [colour fringe and distortion study](tests/comparison/fringing.py) shows the light reaching the eye. The eye's own colour error, which is of similar size in violet, is left out, and the twig pictures are overexposed on purpose, so the fringes look stronger than most people would see. The low-dispersion set still shifts colours sideways off the axis (about 3 arcminutes from 440 to 650 nm at 1.5 degrees), is dim and yellowish in the last fraction of a degree, and is a paper design without tolerances. | Run `optics.py` groups `ed` and `colour`, then `fringing.py`. Add an eye model before judging what is visible. |
| R12 | The optional solar disc (`CS184_SUN` in [trace.cu](src/cuda/trace.cu)) is spectral mode only, models a uniform disc without limb darkening, and omits caustics after diffuse surfaces (`diffuse -> specular -> sun`) to avoid fireflies. Rough materials find the sun only when a bounced ray happens to hit it, so they look grainy in sunlight. | Run `sunlight.py`. Add importance-sampled limb darkening or path guiding if caustic or solar-profile fidelity is needed. |
| R15 | [Dew and mist in a barrel](tools/housing_air.py) take the amount of water from the sealed gas, but assume where it lands, 100 cm³ of gas, 200 cm² of inner surfaces, 60 degree droplets, 10 million per cm² and 55% cover once they merge. How much lands on the glass decides the fog: at 5 °C the two extremes let 61% and 3% of the light pass straight. Droplets are thin phase plates at random places, which is rough beyond about 45 degrees. Dew on totally reflecting prism faces, frost, leaks, warming of the glass, and evaporation are left out. Mist must be even. | Run `optics.py` groups `scatter` and `housing`. Change `CONTACT`, `COVER` and `SEEDS` in the script to see how the result moves. |
| R16 | [Polarized light](docs/REFERENCE.md#polarized-light) is off by default, so existing pictures stay as they are. With it off, s and p are averaged at every surface: exact for one reflection, but the back wall of a bubble comes out up to about 30% too bright near 55 degrees and light passing through several films too dim. Coated binoculars change by less than 0.02% in plain light. With it on, lamps and the sun are unpolarized, the sky follows a single-scattering Rayleigh pattern with one chosen maximum that also covers clouds and trees, matte surfaces depolarize fully, and paths do not interfere. | Run `polarization.py`. It compares bubbles, rough films, a tilted window and a roof prism between polarizers with closed forms. |
| R17 | The [sunlit lantern](tests/comparison/lantern.py) has matte white panes in place of frosted glass, a sun without a visible disc, and background trees brightened eightfold. The eye takes in the full 3.2 mm beam and has no colour error of its own. The brightness of the views is corrected for the coatings and the pupil, not for losses off the axis. Pure violet lies outside sRGB, so its shade in the pictures is approximate. The mesh loader's vertex normals are wrong on the rim of open meshes, so the script adds a hairline cell along every edge. | Rerun `lantern.py` with a smaller `PUPIL` and an eye model before judging what is visible. |

### Film and geometry

| ID | Current boundary and consequence | How to revisit |
|---|---|---|
| F1 | [Fluid](src/film/solver.cu) uses an overdamped thin-film balance on a cubed sphere. Initial variations, slip and material laws are illustrative. No inertial vortices, dry-out continuation or automatic bursting. | `film.py` checks drainage, evaporation and conservation. Calibrate material parameters and test grid convergence against measured thickness. |
| F2 | [Inertial transport](src/film/inertial.cu) is depth-integrated with explicit stepping, approximate viscosity, linearized stresses and tangential projection. Numerical damping affects rotation and vortex decay. Angular momentum is monitored without exact enforcement. | `inertial.py`, `vortices.py`. Refine grid and time step separately. Spin and vortices are initial conditions. Prescribed shear does not solve surrounding air. |
| F3 | [Small oscillations](src/film/shape.h) use radial breathing and one axisymmetric quadrupole. No general modes or two-way transport coupling. Thickness is sampled in spherical material coordinates. | `shape.py`. Check small-amplitude frequency, equilibrium and gas law separately from finite-amplitude asymmetric motion. |
| F4 | [Large deformation](src/film/deform.h) uses a closed triangulated shell with volume projection and approximate gas inertia. Grid fields transfer once per render. Local interpolation, normalization and remeshing can redistribute detail despite global conservation. No self-collision or feedback to the grid. A run stops when the maximum thickness exceeds 20 times the mean or triangle quality falls below 0.01. Since 6g the film moves only along its normal, which stands in for surfactant elasticity, so in-plane film flow is absent. Default settings complete. Pear and peanut shapes near amplitude -0.6 can still stop about 1 ms in, because their deep dent concentrates film. | `deform.py`. Track mesh quality, local thickness, orientation and global inventories. Manifold checks alone cannot rule out intersections. |
| F5 | [Surface film](src/film/surface.h) (`SURFACE=1`) runs drainage and rupture on one closed thin-film mesh, tested on a sphere, a torus and the Lucy statue. The shape is frozen: nothing holds a real film in such a shape. Flow uses the overdamped model on triangles with a two-point flux, and fluxes are capped on finely meshed areas (about half the edges on Lucy), so only the resting state, not the time taken to reach it, is meaningful there. The hole edge may split into several loops, but all rims share one mixed radius. No recoil, air loading or film motion ahead of the rim. | `surface.py`. Compare thickness against the analytic resting profile, then vary mesh resolution. |
| F6 | [Swirl flow](tools/film_swirl.cpp) assumes a perfectly rigid surfactant layer, so the film surface cannot stretch. The sphere stays fixed. Gravity, inertia, viscosity and drag from a 1.2 mm air layer are solved, but the breeze that stirs the film is prescribed, not computed. Surface viscosity and air layer thickness are estimates. The starting thickness pattern is chosen. No drainage by slip between the film surfaces. | `film_swirl.py` checks an exact pendulum solution, solid rotation, evaporation and volume. Compare speeds with footage before quantitative use. |

### Rupture and motion

| ID | Current boundary and consequence | How to revisit |
|---|---|---|
| B1 | [Rupture](src/film/rupture.h) follows a single seeded front on the frozen pre-state. Local Taylor–Culick speed is prescribed. Surface paths and vertex seed approximation depend on mesh resolution. Without `RUPTURE_REFINE` the hole starts as a hexagon with 0.827 of the circular area. No moving far-field deformation, multiple holes, topology changes beyond a single loop or complete collapse. | `rupture.py`, `refine.py`. Compare aperture area over time at multiple subdivisions. Agreement with the input speed law tests implementation, not experimental prediction. |
| B2 | Swept liquid and insoluble surfactant mix uniformly around the rim. Radius follows a circular tube inventory. The displayed 16-sided water/glass tube has fixed IOR 1.333. Its faceted geometry is an approximation. No local rim flow, neck resolution or rim self-contact. | Check retained plus swept quantities and the tube formula separately from rendered geometry. A local rim momentum model would need segment transport and momentum exchange. |
| B3 | [Shedding](src/film/droplets.h) uses an inviscid cylinder instability scale, 0.3 ms warm-up, 0.1 ms ticks, growth threshold 4 and default fraction 0.12. These are model choices. Droplets are ballistic unless `DROP_DRAG=1`, which adds Schiller–Naumann drag on isolated rigid spheres in still air. No wakes, collision, evaporation, secondary breakup or recapture. | `droplets.py`, `drop_drag.py`. Compare birth timing, spacing, size distributions and stable IDs. Test before and after a tick. Changing phase seed shifts placement, not the mass rule. |
| B4 | [Recoil](src/film/recoil.h) translates the substrate from a liquid first-moment constraint. It starts at rest, approximates internal momentum by finite differences and treats simultaneous births discretely. Small frame corrections at birth are possible. No rotational recoil, full momentum field or energy conservation. | `recoil.py`. Check mirrored seeds, displacement derivatives, birth jumps and gravity. The geometric shift `R f²` assumes uniform spherical film, removed area fraction f, no gravity, drops or air. The reference center differs from the liquid center of mass. |
| B5 | [Air loading](src/film/air.h) uses a rigid open-shell added mass and quadratic drag for translation. Defaults 1.2 kg/m³ and Cd 1 are assumptions. Added mass follows the hole by default, and setting `AIR_CA` selects the old constant model (see the convergence study). The model excludes rim and drop drag, air flow fields, pressure release, venting jets, walls and post-puncture shape feedback. | `air.py` and `air.py EXE results.csv --fine`. Check combined liquid and added momentum against gravity and drag impulse. Do not impose liquid-only momentum conservation here. Vary coefficients and time step before comparing footage. |
| B6 | [Discharge](src/film/vent.h) approximates pressure by one fixed-volume reservoir. Its effective opening is projected area. Curved contours can cancel. The model cannot resolve unsteady gas inertia, backflow, acoustic waves, changing cavity volume or jet structure. | Run `vent.py` with and without `--fine`. Compare signed impulse and pressure decay across resolutions. Especially early in the pulse, the aperture may span only the seed vertex's first ring; use `RUPTURE_REFINE`. Final impulse agreement is an identity of the model and does not validate it. See [the venting study](#venting-study-and-flow-solver-decision). Subpixel motion requires numerical diagnostics. |

Several bubbles can pop in one scene, each with its own spot and start time,
through `CS184_FILM_RUPTURE_LIST`:

- Bubbles do not affect each other. A pop sends no air flow or droplets into its
  neighbours.
- The last few percent of the film are not simulated. The bubble closes slightly
  early and the liquid left in its film and rim becomes one drop with the same
  mass and velocity. A real rim breaks into several drops.
- Small droplets pass through walls and other bubbles. The last drop stops at
  the first room surface it touches, but passes through other bubbles.
- A landed last drop stays a perfect ball. It does not splash, bounce, spread or
  wet the surface, and it does not wobble in flight.
- Whole bubbles hang still. They do not drift or sink.

## Venting study and flow solver decision

Regenerate with `python tests/comparison/vent_study.py $exe OUT_DIR`. Values
use the uniform 15 mm, 550 nm, 0.03 N/m bubble at mesh subdivision 3. Air-loaded
values here predate 7b and use the constant `AIR_CA=0.5` model.

**The early 15% impulse error was geometric.** At 0.1 ms:

| `RUPTURE_REFINE` | Aperture / circular reference | Impulse error |
|---:|---:|---:|
| 0 | 0.824 | 15.0% |
| 2 | 0.954 | 7.1% |
| 3 | 0.986 | 2.4% |
| 4 | 0.993 | 1.0% |

Within the quasi-steady model the final impulse is
`V sqrt(2 rho) q0^1.5 / (3 gamma p Cd)` for any aperture history. Its close
agreement therefore says nothing about the missing physics.

**Gas inertia changes the pressure history.** The hole edge moves at 10.4 m/s
and the jet at about 3.7 m/s. A lumped inertia model does not empty by
0.19 ms. It oscillates, with pressure extremes of 12 to 16 Pa in magnitude
instead of decaying from 8 Pa. The vent impulse can exceed the quasi-steady
value by more than a factor of 100 and change sign.

**The visible effect stays small.** This is a separate hand estimate from the
same lumped model with radiation damping, neck length 1.2 to 1.7 hole radii and
Cd 0.65 to 1. It is not part of the study script. Up to 1.8 ms, the peak bubble
shift is 34 to 58 µm without air and 5 to 9 µm with constant added mass. The
modeled recoil is 1,651 and 385 µm. Values beyond a hole radius of half the
bubble radius (0.75 ms) extrapolate the reservoir idea and are only orders of
magnitude. For comparison, droplet drag shortens drop travel by 1,209 µm on
average at 1.8 ms.

**Decision: do not add a Navier–Stokes solver to the engine.** Estimated
uniform-grid sizes for a cube six bubble radii wide:

| Resolved feature | 3D cells | Memory at 40 B/cell |
|---|---:|---:|
| Rim, 8 cells per diameter | 8.0e11 | 32 TB |
| Smallest drop, 8 cells per diameter | 6.4e12 | 256 TB |
| 550 nm film, 8 cells | 2.2e18 | 9e10 GB |
| Air only, 256³, no film or rim | 1.7e7 | 0.7 GB |

Adaptive grids lower these figures but add a separate research code. An
axisymmetric grid resolving the rim needs about 4.3e7 cells and could serve as
an offline check, without 3D droplets. The air-only grid fits in memory, but
its 0.35 mm cells do not resolve the early hole.

Revisit this if the goal becomes the burst sound, the air flow itself or
quantitative footage matching. For sound, model the capillary forcing first.
[Bussonnière et al.](https://arxiv.org/abs/1810.05599) attribute the acoustic
emission mainly to capillary stresses, which venting alone does not represent.

## Convergence study

Measured with [convergence_study.py](tests/comparison/convergence_study.py) on
a 15 mm, 550 nm bubble. "Change" compares the two finest levels. It is not a
bound on the error.

| Quantity | Finding |
|---|---|
| Hole radius, 1.8 ms | 2.0% low at subdivision 3 without refinement and 0.9% low with `RUPTURE_REFINE=3`. Refined runs stay 0.3 to 1.0% low after 0.5 ms and do not improve steadily with subdivision. |
| Recoil displacement, 1.8 ms | 7.0% low at subdivision 3 without refinement and 3.2% low with it. Air and vent step size changes it by less than 0.01%. |
| Droplets, 1.8 ms | Mean drag shortfall changes 1.6% and shed volume 1.8% from subdivision 3 to 4. |
| Deformed shape | Before 10 ms, non-ellipsoidal residual changes 1 to 10%. At 20 ms it changes 18 to 37%, and by 100 ms up to 50%. The late absolute changes are below 0.5% of the radius. Doubling the time step count changes it by at most 1%. |
| Deformed film extremes | `max_nm` is not converged. It changes up to 35% with subdivision and up to 10% with time step, because remeshing events differ. With remeshing off, all time-step errors fall at first order. |
| Film grid, 0.1 s | Close to first order. Extrapolation puts `delta_y` about 17% low at the default `GRID=32`. Grid 128 takes 5.1 s against 0.2 s. |
| Image noise | RMSE falls as samples to the power -0.45 (ideal -0.5, biased by clipping). |

At 1.8 ms the assumed inputs matter more than resolution. Changing tension by
20% changes displacement by 35 to 41%, and thickness by 15 to 24%. `AIR_CD` and
`VENT_CD` change it by less than 0.1%. Drop drag scale and shed fraction change
drop shortfall by 26 to 45%.

**Added mass follows the hole since 7b.** Earlier revisions used a constant
`AIR_CA=0.5`, which covers only the air outside a closed sphere. The film also
moves the air inside. The default now uses the potential-flow result for a rigid
shell with a circular opening, checked by
[added_mass_reference.py](tests/comparison/added_mass_reference.py) with two
separate methods. At 1.8 ms the displacement with air and venting falls from
402 to 104 µm (subdivision 3, refine 3), and an independent one-dimensional
reference agrees within 3% (air only, subdivision 4). Set `AIR_CA=0.5` to
reproduce older results.
Flow separation at the rim, rotation and the outflow are still left out. The
footage comparison below supports the correction but does not measure the
coefficient.

## Comparison with real bursts

[footage_study.py](tests/comparison/footage_study.py) compares the engine with
positions read by hand from
[an 18,000 fps video](https://www.youtube.com/watch?v=ktvZ2Z_s4Bo) (The Slow Mo
Guys, from 1:11). The frame rate is stated. Bubble size, film thickness and
liquid are not. A radius near 70 mm is a rough estimate from the hand in frame.
Matching the measured opening rate at 0.03 N/m then implies a 2.4 µm film. This
is a fit, so the clip does not test the absolute speed.

| Check | Result |
|---|---|
| Recoil, hole at 84 degrees | Footage 0 ± 3% of the radius. No air 19%, constant Ca 0.5 4.5%, current model 1.2%. |
| Recoil, hole at 111 degrees | Footage 2% (0 to 3%). No air 45%, constant Ca 0.5 11%, current model 3.4%. |
| Recoil, hole at 144 degrees | Footage 4% (2 to 5%). Current model 11%, so late recoil is still too large. |
| Opening rate | The hole opens about 30% faster in the second half. A uniform film opens at a constant rate. A film about 1.7 times thicker at the bottom would explain it. |

The no-air result does not depend on the bubble size. For radii of 50 to 90 mm
the current model gives 0.6 to 2.9% at 84 degrees and the constant model 2.4 to
8.8%. The clip's air-to-film weight ratio at 70 mm (35) is close to the default
bubble's (33), so the comparison applies to the default scene. The footage
error is the spread across four columns of the top edge, which also changes
shape slightly.

**Published measurements.**
[Bussonnière et al.](https://arxiv.org/abs/1810.05599) report that rim speed on
drained soap bubbles follows the Taylor-Culick law used here. They also see a
compression front running ahead of the rim at 1.57 times its speed, which
thickens the film by 1.27. The engine leaves the film ahead of the rim
unchanged. [Bird et al.](https://doi.org/10.1038/nature09069) name the ratio of
gas to film inertia as a control on how far a bursting film folds inward. The
engine keeps the film rigid, so it cannot fold. No source found reports recoil.
[Botta et al.](https://bulletin.incas.ro/files/botta__magos__balan__vol_12_iss_1.pdf)
tabulate speed, size and thickness, but their surface tensions do not follow
from the other columns, so the table is not used.

## Where the time goes

Measured with [profile_study.py](tests/comparison/profile_study.py) on an RTX
5080, driver 621.47. Median of five runs, one process at a time. Times are for
one image and include starting the program.

The first table uses three runs. "Before" is commit `e29d91c`. "After" has the faster tracing and the stored
shader. The first image with a new combination of renderer and film settings
still compiles for about 0.8 s.

| Scene, 800 samples | Tracing before | after | Whole run before | after |
|---|---:|---:|---:|---:|
| Constant film, 512x512 | 0.14 s | 0.04 s | 1.12 s | 0.24 s |
| Deformed, default settings, 512x512 | 1.52 s | 0.19 s | 2.78 s | 0.64 s |
| Full rupture, 1.8 ms, 384x384 | 1.45 s | 0.14 s | 2.54 s | 0.41 s |
| Full rupture, 1.8 ms, 512x512 | 2.38 s | 0.19 s | 3.48 s | 0.49 s |
| Full rupture, 1.8 ms, 1024x1024 | 8.86 s | 0.54 s | 10.08 s | 0.94 s |

- **Images.** Up to 24 pixels per megapixel changed. A brute-force check of the
  prototype traced this to compiler rounding, plus one tie between two surfaces
  at the same distance. Changing the random seed alters about half the pixels.
- **Long renders.** Work is split by samples, aiming for 0.3 s per GPU launch.
  The longest seen was 0.33 s, in renders up to 1024x1024 with 6,400 samples.
  Windows resets the GPU at about 2 s. One sample for every pixel in a group is
  the smallest step, so an extreme scene could still exceed that.
- **What is left.** In a 384x384 rupture, simulation takes 0.10 s, most of it
  recoil, and starting the program and the GPU about 0.17 s.
- **Not tried.** The card's ray tracing hardware, through OptiX.

Times in the next table were measured before the tracing change.

| Choice | Accuracy | Time |
|---|---|---|
| `GRID` 32 to 64, 0.1 s | `delta_y` difference from grid 128 falls from 11% to 4% | 0.13 to 0.68 s. Grid 128 takes 4.4 s |
| `DEFORM_SUBDIV` 3 to 4 | Shape residual changes 18% | 27 to 141 ms, plus slower tracing |
| `RUPTURE_REFINE` 0 to 3 | Liquid-only recoil error falls from 7.0% to 3.2% | 1.4 to 4.9 ms. With air and venting, simulation rises from 98 to 264 ms |
| Samples 800 to 3200 | Image noise halves | 4 times the tracing |

## Failure and recovery checklist

| Symptom or guard | First action |
|---|---|
| Missing driver, NVRTC, runtime source or CUDA timing | Check driver visibility, DLL/builtins paths, checkout location, build option, renderer selection and full-frame output. Capture both stdout and stderr separately. |
| No thin-film spheres, unchanged image or incompatible flags | Start with the example scene. Check mode prerequisites, elapsed clock and whether the requested stage printed its diagnostic. Check frame visibility and sample noise. |
| Film instability or excessive steps | Grid is an integer 8–256 per cube face axis (6 N² cells). Limit 1,000,000 film steps. Measured grid states require thickness above zero and at most 2 µm and relative surfactant in [0,2]. Shorten pre-time first. Coarsening changes the physics estimate. |
| Oscillator or mesh budget | Shape amplitudes are bounded by 0.25 quadrupole and 0.05 breathing in magnitude, with at most 5 million steps. Mesh amplitude magnitude at most 0.6, subdivision 2–4, remesh passes 0–10 and at most 200,000 steps. Reduce time or amplitude before changing resolution. |
| Deformable mesh broke down | Shorten `SECONDS` or reduce `DEFORM_AMP`, or avoid pear and peanut amplitudes below about -0.45. Keep remeshing on. |
| Broken loop, degenerate cut, overrun or conservation error | Shorten rupture time. Verify a nonzero direction, positive tension and a sound pre-cut mesh. Isolate the smallest sphere. Never suppress inventory checks to obtain a frame. |
| Replay too expensive | Per sphere, droplets allow 512 ticks and 8,192 particles. Air allows 2,048 steps, 2–100 µs each (default 25). Shorten the interval, or test a larger air step and measure convergence. Offscreen particles remain in the inventory. |
| No visible drops or weak recoil | Check event and particle counts, fraction, pre-state, units and seed. Compare fixed-camera runs with one switch changed at a time. Read displacement from logs rather than estimating it from the opening edge. |

## Reproduction and maintenance

Run in a fresh shell with the same build and libraries. These commands
generate local output and can take time. A passing test does not cover all
allowed scene scales, modes or combinations.

```powershell
$exe = "./build/Release/pathtracer.exe"
./tests/cuda-smoke.ps1 -Exe $exe
python tests/generate_spectrum.py --check
foreach ($suite in "spectral_transport","film","inertial","vortices","shape","deform","rupture","droplets","recoil","air","vent","drop_drag","refine","schedule","surface","film_light","rough_film","sunlight","optics","tracing","profile") {
    python "tests/$suite.py" $exe
    if ($LASTEXITCODE) { throw "Failed $suite" }
}
```

Record commit and dirty state, OS, driver, GPU, NVRTC, build options, scene
and camera, spectrum files and IDs, every CS184 setting, random seeds,
resolution, samples, depth, both clocks and exact commands. Save raw logs,
CSV and PNG alongside results. GIF playback is slowed and palette limited.
Use matching time stamps and input geometry when comparing frames.

**Historical anchors.** At 1.8 ms the subdivision-4 uniform 15 mm, 550 nm
test without gravity or drops gave 1.697 mm liquid-only and 0.397 mm with
the old constant air model (`AIR_CA=0.5`, 76.6% suppression). The separate 950 nm lateral demo with
gravity and shedding gave 4.438 vs 1.558 mm along X at 3.2 ms. Neither is
a universal correction factor. Regenerate with the [air tests](tests/air.py)
and [comparison script](tests/comparison/air_sequence.py).

**Traceability.** Start with [milestones](ROADMAP.md). The implementation and tests
establish behavior.
When revisiting an ID, record the triggering scene, old and new measurements,
test command and resolving commit. Keep historical results tied to their
revision. Next validation work includes footage with a known bubble size and film
thickness.
