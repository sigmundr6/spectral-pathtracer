# Settings reference

> This public copy leaves out the CPU renderer, the course scene files and parts of the GPU
> renderer. Commands that use `pathtracer.exe` need the full version. See the
> [README](../README.md#what-is-left-out).

Start with [engine requirements and known limitations](../LIMITATIONS.md) for a runnable example, compatible modes, failure recovery and validation boundaries. See the [simulation roadmap](../ROADMAP.md) for milestones and validation goals.

## Soap film on an arbitrary closed mesh (`CS184_FILM_SURFACE`)

Set `CS184_FILM_SURFACE=1` (with `CS184_FILM_MODEL=fluid`) to run the
overdamped film drainage, surfactant transport, multi-loop rupture, and
droplet shedding models directly on a frozen closed thin-film triangle mesh
(such as Lucy from `dae/sky/CBlucy.dae`). Leave it unset (default off) to keep
all existing sphere modes unchanged. This is an art feature; a real soap film
could not hold an arbitrary concave shape.

| Environment variable | Default | Range | Meaning |
|---|---|---|---|
| `CS184_FILM_SURFACE` | off | `0`/`1`/`on`/`off`/`true`/`false` | Enable film physics on closed thin-film triangle meshes |
| `CS184_FILM_SURFACE_HEIGHT_MM` | `45` | `5..500` | Physical world-Y extent of the mesh in mm |
| `CS184_FILM_SURFACE_START` | `settled` | `even`, `settled` | Initial profile (`even` perturbed mean or hydrostatic `settled`) |
| `CS184_FILM_SURFACE_STATE` | unset | path | Load evolved film state if file exists, else write it after solve |

Reuses `CS184_FILM_NM`, `CS184_FILM_VARIATION`, `CS184_FILM_SECONDS` (default
`30`), `CS184_FILM_GRAVITY`, `CS184_FILM_VISCOSITY`, `CS184_FILM_TENSION`,
`CS184_FILM_ELASTICITY` (default `0.00007` in this mode),
`CS184_FILM_DIFFUSION`, `CS184_FILM_EVAP_NM_S`, `CS184_FILM_RUPTURE`,
`CS184_FILM_RUPTURE_MS`, `CS184_FILM_RUPTURE_X/Y/Z`, `CS184_FILM_DROPLETS`,
`CS184_FILM_DROP_FRACTION`, `CS184_FILM_DROP_SEED`, and `CS184_FILM_DROP_LOG`.
Rejects `inertial`, `SHAPE`, `DEFORM`, `RECOIL`, `AIR`, `VENT`, `DROP_DRAG`,
`RUPTURE_REFINE`, and scenes containing thin-film spheres.

**Conductance cap:** Tiny triangles on scanned meshes would force roughly
`10^8` explicit steps. Each shared edge length is scaled by
`min(1, cap/row_i, cap/row_j)` where `cap` is the median discrete Laplacian
row sum (`sum(length/distance)/area`), storing the exact same float on both
faces. Conservation and the hydrostatic steady state are unaffected because
every edge has zero flux at rest regardless of its length; only the approach
to rest in finely meshed regions is slower.

**State file and diagnostics:** When `CS184_FILM_SURFACE_STATE` is set, the
evolved film cells are cached in a binary file keyed by a 64-bit hash of the
mesh vertices, topology, and all solve settings (written to a temporary file
and renamed). A hash mismatch errors and instructs you to delete the file.
Runs log `[SurfaceState] loaded|saved`, `[SurfaceFilm]`, and (when enabled)
`[Rupture]` (with `loops` and `max_arrival_ms`), `[DropEvent]`, `[Droplets]`,
and `[DropletsScene]`.

```bash
python tests/comparison/lucy_scene.py ../an/lucy.dae
python tests/surface.py ../build/Release/pathtracer.exe
```

## Sunlight and HDR

Three opt-in environment variables support rendering an intact soap bubble from
an external thickness field under an HDR sky map (`-e file.exr`) plus a solar
disc light. Leave them unset for unchanged images and logs.

| Environment variable | Meaning |
|---|---|
| `CS184_HDR_OUTPUT` | Write pre-clamp, un-gamma-corrected linear RGB as NPY v1.0 `<f4` `(height, width, 3)`, top row first |
| `CS184_SUN` | Text file with `dirX dirY dirZ angularRadiusDeg` and 40 non-negative band radiances (385–775 nm); spectral mode only, incompatible with `-H` |
| `CS184_FILM_STATE` | With `CS184_FILM_MODEL=state`, NPY v1.0 `<f4` `(6, n, n)` (`n` in `[8, 1024]`) film thickness in nm for thin-film spheres |

```powershell
$env:CS184_RENDERER = "spectral"
$env:CS184_FILM_MODEL = "state"
$env:CS184_FILM_STATE = "film_state.npy"
$env:CS184_SUN = "sun.txt"
$env:CS184_HDR_OUTPUT = "render.npy"
./build/Release/pathtracer.exe -s 400 -a 400 0 -l 1 -m 6 -r 512 512 -e sky.exr -c tests/comparison/bubble.cam -f render.png tests/comparison/bubble.dae
```

### Animated sunlit bubble

```powershell
g++ -O3 -march=native -fopenmp -static -o film_swirl.exe tools/film_swirl.cpp
mkdir film
./film_swirl.exe out=film/f lat=1024 grid=512 wind=.035 noise=.25 warmup=2 fps=25 frames=251
python tests/comparison/sunlit_sequence.py $exe film/f outputs/sunlit --glare .15
```

[film_swirl.cpp](../tools/film_swirl.cpp) simulates the film flow in real time units,
[sunny_sky.py](../tools/sunny_sky.py) builds the sky, sun and scenery, and
[develop.py](../tools/develop.py) adds lens glare and tone-maps the HDR frames.
[frames_to_mp4.ps1](../tools/frames_to_mp4.ps1) `-Dir FRAMES -Out VIDEO.mp4` (absolute paths)
encodes them with the Windows video encoder.
The existing inertial solver needs about 200,000 steps per second of film at
grid 128. The swirl solver drops surface sound waves and needs 500.

## Stage profiling (`CS184_PROFILE`)

Set `CS184_PROFILE=1` (or `on`) to print one `[Profile]` line at the end of a
successful `gpu::render` call with non-overlapping stage timings in
milliseconds (three decimal places). Unset, empty, `0`, or `off` disables
profiling and leaves output and behaviour unchanged. Any other value fails
with an error naming `CS184_PROFILE`. The existing `ms tracing` line is
unchanged.

| Stage | Covers |
|---|---|
| `export` | `export_scene` |
| `context` | loading the CUDA driver library through `cuCtxCreate_v2` |
| `compile` | `compile(...)` (NVRTC source to PTX) |
| `load` | `cuModuleLoadData` and `cuModuleGetFunction` (driver PTX load) |
| `film` | `film::prepare` |
| `bvh` | `buildBvh` (CPU SAH wide-BVH build for every scene) |
| `upload` | scene uploads and pixel buffer allocation |
| `trace` | kernel launch loop (same span as `ms tracing`) |
| `readback` | downloads, validation, tone clamp, and `saveBands` |
| `other` | `total` minus the nine top-level stages above |
| `film.grid` | fluid solve setup and per-sphere solve, uploads, and downloads |
| `film.deform` | `deform::simulate` |
| `film.refine` | `refine::apply` |
| `film.rupture` | `rupture::apply` |
| `film.droplets` | `droplets::apply` |
| `film.recoil` | `recoil::apply` (includes air and vent) |
| `film.drag` | `droplets::applyDrag` |
| `film.scene` | triangle conversion and primitive replacement |
| `film.other` | `film` minus the eight `film.*` stages above |

## Tracing settings and shader cache

| Environment variable | Default | Range | Meaning |
|---|---|---|---|
| `CS184_LAUNCH_SAMPLES` | unset (adaptive) | `1..1000000` | Fix the number of samples per kernel launch; intended for testing |
| `CS184_SHADER_CACHE` | platform cache dir | path, `0`, or `off` | Directory for cached PTX shaders; `0` or `off` disables caching |

Each scene builds a wide two-child SAH BVH on the CPU before
upload. Pixels are traced in 8×4 warp tiles using blocks of 128 threads (four
consecutive tiles). Passes cover up to 32,768 tiles (1,048,576 pixels); larger
frames split into interleaved groups finished one at a time. Each launch traces
a bounded number of further samples for its group, storing per-pixel loop state
in a device `PixelState` array between launches so results do not depend on how
samples are split. Without `CS184_LAUNCH_SAMPLES`, the samples per launch adapt
toward a 300 ms target to stay below driver timeouts. With `CS184_PROFILE=1`,
the renderer prints `[Launches] count=N longest_ms=X` before `[ShaderCache]`
and `[Profile]`.

Before calling NVRTC, `src/cuda/shader_cache.h` checks for cached PTX keyed by
the complete source text, compile options, and NVRTC version. On Windows the
default folder is `%LOCALAPPDATA%\cs184-pathtracer\shaders`; elsewhere it is
`$XDG_CACHE_HOME/cs184-pathtracer/shaders` or
`~/.cache/cs184-pathtracer/shaders`. If none of those variables are set,
caching is disabled. Up to 32 `.ptxcache` files are kept; older ones are
removed after a write. To disable caching for a run, set
`CS184_SHADER_CACHE=0` or `CS184_SHADER_CACHE=off`. To clear the cache, delete
the `*.ptxcache` files in that folder. With `CS184_PROFILE=1`, the renderer
prints `[ShaderCache] hit`, `miss`, or `off`; otherwise it prints nothing new.

```powershell
$exe = "./build/Release/pathtracer.exe"
python tests/tracing.py $exe
```

```powershell
$exe = "./build/Release/pathtracer.exe"
python tests/profile.py $exe
python tests/comparison/profile_study.py $exe build/profile
```

`tests/profile.py` checks off/0/1 PNG and normalized log identity, stage
accounting, active/inactive stage values, and invalid-flag rejection.
`tests/comparison/profile_study.py` runs each case sequentially (one warm-up
and five timed repeats) and writes one CSV per part (`p1_stages.csv` through
`p5_typical_frame.csv`).

## Per-bubble rupture schedule and pop closing (opt-in)

Use `CS184_FILM_RUPTURE_LIST` together with `fluid` or `inertial` film,
`CS184_FILM_DEFORM=1`, and `CS184_FILM_RUPTURE=1` to puncture individual
bubbles at their own seed directions and start times, and to finish each pop
past retraction. Leave it unset to preserve exact existing outputs, logs, and
errors.

| Environment variable | Default | Format / Range | Meaning |
|---|---|---|---|
| CS184_FILM_RUPTURE_LIST | unset | `index:x,y,z:start_ms` joined by `;` | Per-bubble rupture direction and start time (`0..100000` ms) |

`index` matches the zero-based `sphere=` ID used by film diagnostics. Parsing
is strict (`src/film/schedule.h`): finite numbers, non-zero direction,
`start_ms` in `[0, 100000]`, no repeated or out-of-range indices, no empty
entries, and no trailing text. All parse and compatibility errors name
`CS184_FILM_RUPTURE_LIST`. It cannot be combined with
`CS184_FILM_RUPTURE_X/Y/Z`.

When set, `CS184_FILM_RUPTURE_MS` acts as the scene clock. A listed bubble uses
`elapsed_ms = clock - start_ms`. Unlisted bubbles (logged with `start_ms=-1`)
and listed bubbles with `elapsed_ms <= 0` take the existing non-rupture branch
as whole deformed meshes with no refinement, rupture, droplets, or recoil. For
each film bubble, the renderer prints:

`[Schedule] sphere=%d x=%.9g y=%.9g z=%.9g radius=%.9g start_ms=%.6f elapsed_ms=%.6f close_ms=%.6f state=%s`

with scene-space centre and radius, `close_ms=0` while whole or before
`0.5 T`, and `state` in `{whole, opening, gone}`.

**Closing rule (`close_ms`):** Because the clip solver cannot remove the last
sliver of film, each listed bubble closes at a time `close_ms` that depends
only on the bubble and its settings, never on the scene clock. Once
`elapsed_ms >= 0.5 T` (where `T` is the maximum arrival time over the mesh
after optional refinement), `schedule::findCloseMs` tests cuts at `0.50 T`,
`0.51 T`, ..., `0.98 T` using the cached arrival times and `buildRim=false`,
picking the last cut before the first failure (rethrowing if `0.50 T` fails).

**Final coalesced drop (`gone` state):** When `elapsed_ms >= close_ms`, the
bubble evaluates rupture, droplets, and recoil at `close_ms` (and prints their
usual `[Rupture]`, `[Droplets]`, and `[Recoil]` lines and checks for that
state), draws no film or rim triangles, and advances all shed droplets from
their stored birth states to `elapsed_ms` (with drag when
`CS184_FILM_DROP_DRAG=1`, otherwise ballistically under gravity). The remaining
film and rim liquid is gathered into one last drop born at `close_ms` at the
volume-weighted centre of the remaining film and rim (including recoil
displacement when enabled), with the liquid's own recoil velocity
(`attachedMomKgMs / attachedMassKg` from `[Recoil]`, or zero without recoil)
and a reserved collision-free ID (`tick=0xFFFFFF, site=0xFFFFFF`). It is drawn
alone if droplets are disabled. For this large final drop only, drag uses
Schiller–Naumann up to `Re = 800` and a constant sphere drag coefficient
`C_D = 0.44` above `Re = 800`. The last drop advances from birth in fixed
`0.25 ms` slices (plus a final partial slice to `elapsed_ms`) using the drag
or ballistic step and stops at the first non-thin-film room triangle it touches
while moving towards it (bisected to `1 µs`, then held at rest with zero
velocity and its surface touching the surface; drops starting in contact and
moving away are not held). Each gone bubble prints:

`[LastDrop] sphere=%d birth_ms=%.6f radius_m=%.9g vol_m3=%.17g mass_kg=%.17g x=%.9g,%.9g,%.9g v=%.9g,%.9g,%.9g liquid_err=%.9g landed=%d land_ms=...`

with `land_ms=-1` before landing (in the bubble's own elapsed time), and fails
if `|liquid_err| > 1e-6` comparing shed plus last-drop volume against the
initial liquid.

```powershell
$exe = "./build/Release/pathtracer.exe"
python tests/schedule.py $exe
python tests/comparison/popping_cornell.py $exe build/popping --preview
python tests/comparison/popping_cornell.py $exe build/popping
```

`tests/comparison/popping_cornell.py` renders six synchronized GIFs of
`dae/sky/CBbubbles.dae`: `cornell-popping.gif` (`640×480`, opening with a
48-frame azimuth orbit swing of `0.5 sin(2πs)` radians about the original
target at `clock = 0` and a 6-frame hold at the original view captioned
`before the first pop`, then `0..17 ms` in `0.2 ms` steps and `20..143 ms` in
`3 ms` steps), `pop-1.gif` through `pop-4.gif` (`480×480` close-ups in
camera-derived popping order: left small, lower small, large, right small,
starting at `1.0`, `3.5`, `6.0`, and `12.0 ms`, with fast steps followed by
`1.5 ms` steps out to `40 ms` after start), and `last-drop.gif` (`480×480`
follow camera from the original eye position tracking the large bubble's last
drop at `4` drop radii each side from closing until `10 ms` after it lands in
`1 ms` steps). It writes close-up camera files (`pop-1.cset`..`pop-4.cset`),
resumable per-frame PNGs, logs, per-frame orbit/follow `.cset` files,
per-sequence CSVs, captions showing time and the current-step slow-motion
factor (`60 ms` per frame), single shared-palette GIFs without dithering
flicker, and a combined `popping.csv` including `azimuth_rad`, last-drop
position, velocity, speed, and landing state across all rendered sequences. Use
`--preview` for half resolution, `400` spp (vs `4800`), and every fourth frame,
`--only NAME` to render one sequence, or `--swing-only` to render just the
opening swing and hold to `cornell-swing.gif` (with `--preview`, keeping every
second frame and always preserving the final default view).

## Pressure discharge and signed rupture recoil (opt-in)

Use `CS184_FILM_VENT=1` together with `fluid` or `inertial` film,
`CS184_FILM_DEFORM=1`, `CS184_FILM_RUPTURE=1`, and `CS184_FILM_RECOIL=1` to
add a short-time, lumped linearized isentropic Laplace-pressure discharge
experiment to the rupture recoil solver. Ambient air loading
(`CS184_FILM_AIR`) and rim droplet shedding (`CS184_FILM_DROPLETS`) are
independently optional. Leave it unset (default `0`) to keep the exact
liquid-only and air-only paths unchanged. Setting `CS184_FILM_VENT_SCALE=0`
also executes the exact unmodified baseline arithmetic. Invalid flags,
incompatible modes (`perlin`, `constant`, `CS184_FILM_SHAPE=1`), and
non-finite or out-of-range settings fail fast before early returns.

| Environment variable | Default | Range | Meaning |
|---|---:|---|---|
| CS184_FILM_VENT | 0 | 0/1 | Enable lumped Laplace-pressure venting (`0`/`off` or `1`/`on`) |
| CS184_FILM_VENT_CD | 0.65 | [0.1, 1] | Assumed orifice discharge coefficient `C_d` (dimensionless) |
| CS184_FILM_VENT_SCALE | 1 | [0, 2] | Multiplier on initial Laplace gauge pressure `q0` (dimensionless) |
| CS184_FILM_VENT_STEP_US | 10 | [2, 100] | Deterministic integration step in µs |

**Equations and units:** All arithmetic runs in double-precision SI using
independent internal reference gas constants (`ρ = 1.2 kg/m³`,
`p = 101325 Pa`, `γ = 1.4`) with no hidden linkage to
`CS184_FILM_GAS_DENSITY` or `CS184_FILM_AIR_DENSITY`. For each sphere with
physical rest radius `R` (m) and single-interface tension `σ` (N/m):
- Fixed volume `V = 4πR³/3` (m³), initial gauge pressure `q0 = scale · 4σ/R` (Pa)
  (small `q0/p ≤ 0.05` regime enforced)
- Excess gas mass `ρ V q0 / (γ p)` (kg), reported separately from total gas mass `ρ V` (kg)
- Sound transit scale `R / sqrt(γ p / ρ)` (s)
- Oriented surviving film area vector `S = Σ(0.5 R² cross(b - a, c - a))` (m²,
  outward winding; `S = 0` exactly at `t = 0`), aperture vector `-S`,
  effective area `A = ‖S‖` (projected hole area, not missing curved area;
  no rim tube or droplet surfaces)

The linearized isentropic reservoir evolves via `y = sqrt(q)` with constant
`k = γ p C_d A / (V sqrt(2 ρ))` over each midpoint interval:
- `dm_out/dt = C_d A sqrt(2 ρ q)` (kg/s)
- `dq/dt = -(γ p / (ρ V)) dm_out/dt` (Pa/s)
- `F_pressure = q S` (N, the **only** new force; no second jet-thrust term)

Impulse `H = ∫ F_pressure dt` (kg·m/s) and its time integral `C = ∫ H dt`
(kg·m) are integrated analytically per frozen-aperture step and added to the
existing momentum and first-moment targets (`P_liq + A U = M g t + J + H`,
`F_liq = Q0 + ½ M g t² + B + C`). When air loading is also active, the smaller
step size is used and `H_old + K/Δt` enters the midpoint velocity RHS so drag
and added mass respond to pressure within the step. Venting stops at zero
excess pressure and skips unused geometry when air loading is off. Step
count is capped at `2048` per sphere.

**Diagnostics:** Each enabled sphere emits a `[Vent]` line at 17 significant
digits with `active`, `scale`, `cd`, `step_us`, `steps`, `R_m`, `V_m3`,
`q0_pa`, `q_pa`, `S`, `aperture`, `area_m2`, `force_n`, `flow_kgs`,
`excess_mass_kg`, `total_gas_mass_kg`, `discharged_mass_kg`, `depleted`,
`depletion_s` (`-1` sentinel before depletion), `sound_crossing_s`, `H`, `C`,
`mom_err_norm`, and `mass_err_norm`.

**Assumptions and limitations:** This is a short-time, lumped sensitivity
experiment, not a steady jet, validated trajectory, sign reversal, fully
coupled gas dynamics, or sound-prediction model. It uses an equivalent-sphere
initial condition even on deformed geometry and omits orifice inertia,
backflow, acoustic waves, volume-change compression, gas feedback on the
aperture, torque, and local bending.

```powershell
$exe = "./build/Release/pathtracer.exe"
python tests/vent.py $exe build/vent/vent-checks.csv
python tests/vent.py $exe build/vent/vent-fine.csv --fine
python tests/comparison/vent_sequence.py $exe build/vent
```

For a paired test, set both integration steps to 10 microseconds. The air
and vent defaults differ. A different time step can introduce a numerical
shift comparable to the small pressure signal. Positive displacement points
toward the puncture. A negative change in that displacement means less
motion toward the hole, which can occur without a reversal.

The zero-flow time is the end of the predicted **excess pressure**.
The cavity still contains gas. Compare it with the acoustic transit time
before interpreting this approximation. For experimental context see
[Acoustic Sensing of Forces Driving Fast Capillary Flows](https://doi.org/10.1103/PhysRevLett.124.084502).

## Refinement around the puncture (opt-in)

Use `CS184_FILM_RUPTURE_REFINE` (integer `0` to `4`, default `0`) together
with `fluid` or `inertial` film, `CS184_FILM_DEFORM=1`, and
`CS184_FILM_RUPTURE=1` to locally refine the pre-puncture mesh around the
rupture seed vertex before fast marching and clipping. Level `0` (or unset)
takes the exact existing path and leaves images and logs bit-identical.
Non-integers, out-of-range values, and nonzero values without rupture
(including in `perlin` and `constant` modes) fail fast with an error naming
`CS184_FILM_RUPTURE_REFINE`.

| Environment variable | Default | Range | Meaning |
|---|---:|---|---|
| CS184_FILM_RUPTURE_REFINE | 0 | 0..4 | Local seed-patch refinement passes around the rupture seed |

**Why the unrefined hole starts as a polygon:** On an icosphere the seed
vertex has six neighbours. While the rupture front stays inside that first
ring, linear edge clipping produces a regular hexagon inscribed in the ideal
circle, whose area ratio is `3 sqrt(3) / (2 pi) = 0.8270`. Under the
quasi-steady venting model this reduces early impulse relative to a circular
cap (at `0.1 ms` on the uniform 15 mm sphere, `H = 6.54e-10 N s` for the
hexagon versus `7.67e-10 N s` for the circle). Global subdivision does not
remove the error until the first ring is smaller than the hole. Within the
quasi-steady model, however, the aperture history cancels once pressure
depletes, so the final vent impulse
`H_total = V sqrt(2 rho) q0^1.5 / (3 gamma p C_d)` does not depend on the
aperture history.

**Algorithm and conservation:** Refinement selects the seed vertex once on
the original mesh via `rupture::selectSeedVertex` and never moves or reindexes
it. Within a fixed Euclidean patch radius `D = 2.5` times the longest original
seed-incident edge, each pass splits all three edges of marked triangles and
closes adjacent unmarked triangles with 2, 3, or 4 children without hanging
nodes. Midpoints stay on flat parent edges (unprojected) and are shared
deterministically in first-use order. Children copy their parent's face
thickness `h` and surfactant `g`, so area, enclosed volume, liquid, and
surfactant are conserved up to rounding (relative errors above `1e-10` fail).
Smooth normals and optical thickness are interpolated from the original mesh
into optional `shadeN`/`shadeH` arrays on `Mesh` so flat midpoints do not
produce facets; output films leave both arrays empty. For refined meshes,
`refine::apply` also records the largest thickness of any original seed-incident
facet containing each vertex in `seedFanH` so `computeArrivalTimes` can
initialize those vertices directly from their straight-line distance and
Taylor–Culick speed before fast marching (leaving them unaccepted so marching
can still lower them). Output films leave `seedFanH` empty as well.

**Diagnostics:** When the refinement level is above `0`, each sphere emits one
`[Refine]` line reporting `sphere`, `level`, `seed_idx`, `valence`,
`verts_before`, `verts_after`, `faces_before`, `faces_after`, `patch_radius_m`,
`first_ring_m` (longest seed-incident edge after refinement), `area_err`,
`vol_err`, `liquid_err`, and `soap_err`. Doubles are printed at `%.17g`.

**Cost and limits:** Each pass roughly halves `first_ring_m` and adds
triangles only inside the fixed seed patch. Refinement fails if it produces a
degenerate child, a non-manifold or open mesh, conservation errors above
`1e-10`, or more than `200000` triangles. It does not add a flow solver, GPU
caching, or gas inertia to the engine; those experiments live in the
standalone study script.

```powershell
$exe = "./build/Release/pathtracer.exe"
python tests/refine.py $exe build/refine/refine-checks.csv
python tests/comparison/vent_study.py $exe build/vent_study
```

## Ambient air loading during rupture (opt-in)

Use `CS184_FILM_AIR=1` together with `fluid` or `inertial` film,
`CS184_FILM_DEFORM=1`, `CS184_FILM_RUPTURE=1`, and `CS184_FILM_RECOIL=1` to
couple the translating bubble film to still ambient air via an added-mass
tensor and quadratic normal drag. Leave it unset (default `0`) to keep the
exact liquid-only recoil path unchanged. Setting `CS184_FILM_AIR_DENSITY=0`
also executes the exact unmodified baseline arithmetic. By default (when
`CS184_FILM_AIR_CA` is unset or empty), added mass follows the opening hole;
setting `CS184_FILM_AIR_CA` selects the older constant-coefficient model
(where setting both `CS184_FILM_AIR_CA=0` and `CS184_FILM_AIR_CD=0` also runs
the unmodified baseline). Default air-loaded recoil differs from earlier
revisions because the opening-dependent tensor carries both interior and
exterior air (starting at `1.5 ρ_air V` instead of `0.5 ρ_air V`). This model
is independent of the pre-rupture gas density (`CS184_FILM_GAS_DENSITY`) and
surface shear (`CS184_FILM_SHEAR`). Invalid flags, conflicts, and non-finite
or out-of-range settings fail fast before early returns.

| Environment variable | Default | Range | Meaning |
|---|---:|---|---|
| CS184_FILM_AIR | 0 | 0/1 | Enable ambient air loading (`0`/`off` or `1`/`on`) |
| CS184_FILM_AIR_DENSITY | 1.2 | [0, 10] | Ambient air density `ρ_air` in kg/m³ |
| CS184_FILM_AIR_CA | unset (opening) | [0, 5] | Optional constant added-mass coefficient `C_a`; when unset or empty, uses the opening-dependent shell tensor |
| CS184_FILM_AIR_CD | 1.0 | [0, 5] | Quadratic normal drag coefficient `C_d` (dimensionless) |
| CS184_FILM_AIR_STEP_US | 25 | [2, 100] | Deterministic integration step in µs |

**Equations and units:** All air-loading arithmetic runs in double-precision
SI. On the surviving clipped film (one physical area `dS` in m² and unit
geometric normal `n` per face; never counting missing-cap area), for body
translation velocity `U` (m/s) in still inertial air, with sphere volume
`V = 4πR³/3` and uncut pre-rupture mesh area `A0`:
- Added-mass tensor (kg), default opening-dependent mode (`CS184_FILM_AIR_CA`
  unset or empty): `A = ρ_air V [k_ax a aᵀ + k_tr (I - a aᵀ)]`, where
  `f = clamp(1 - area/A0, 0, 1)`, `α = acos(clamp(1 - 2f, -1, 1))`,
  `β = π - α`, `k_ax = (1.5β + 0.75 sin β - 0.75 sin 2β - 0.25 sin 3β) / π`
  (leading term `2β³/π` below `β = 0.05`), and `k_tr` is Catmull–Rom
  interpolated from a 5° table (`0°..180°`, clamped to `[0, 1.5]`) computed by
  spherical-harmonic Galerkin in `tests/comparison/added_mass_reference.py`.
  Both factors equal `1.5` at `α = 0`. The opening axis is `a = -S / ‖S‖`
  from the oriented area sum `S` of the surviving film; when
  `‖S‖ ≤ 1e-12 R²`, the isotropic tensor `ρ_air V k_ax I` is used.
- Added-mass tensor (kg), constant-coefficient mode (`CS184_FILM_AIR_CA`
  set): `A = ρ_air C_a R Σ(dS n nᵀ)` (positive semidefinite; tends to
  `C_a ρ_air V I` for an intact sphere).
- Normal drag force (N): `D(U) = -½ ρ_air C_d Σ(dS |n·U| (n·U) n)` (always
  dissipative, `D·U ≤ 0`)

The reduced momentum closure `d(P_liq + A U)/dt = M g + D` is integrated with
`J = ∫ D dt` (kg·m/s) and `B = ∫ (J - A U) dt` (kg·m), both zero at `t = 0`:
- Liquid momentum target: `P_liq = M g t + J - A U`
- Liquid first-moment target: `F_liq = Q0 + ½ M g t² + B`

Instantaneous velocity solves the symmetric positive definite system
`(m I + A) U = M g t + J - Σ(m_i v_i) - Qdot` via 3×3 Cholesky factorization,
and position reuses the existing first-moment solve with `B` included. Between
droplet birth events, a deterministic grid (`k · Δt`) advances `J` and `B`
using midpoint element geometry, mean `(Q_end - Q_start)/Δt`, analytic old-drop
momentum, and a damped Newton implicit midpoint solve for `W` with exact SPD
Jacobian. At birth events, the pre-event denominator is used with `A` added to
the velocity matrix and `B`, `J` held continuous; newborns inherit immutable
inertial states and no added impulse is double-counted.

**Diagnostics:** Each enabled sphere prints a parseable `[Air]` line at 17
significant digits reporting `active`, coefficients (`ca=0` in opening mode),
step count, physical area, all 6 symmetric tensor components (`A_xx..A_zz` in
kg), `A U`, `drag` (N), `drag_work_j` (J), `J`, `B`, normalized combined
momentum residual `mom_err_norm`, and appended opening-model fields `opening`
(`1` for opening-dependent mode, `0` for constant mode), `alpha_rad`, `k_ax`,
and `k_tr` (the last three are `0` in constant mode). `[Recoil]` reports liquid
targets shifted by `J`, `B`, and `-A U`.

**Assumptions, limits, and runtime cost:** The opening-dependent added-mass
model assumes a rigid shell, inviscid potential flow with no separation at the
rim, an equal-area circular opening for irregular holes, no rotation, and no
coupling to the venting flow beyond the existing impulse. The drag
coefficient `C_d` and optional constant `C_a` are sensitivity-experiment
assumptions, not fitted to experiment. Only the surviving film loads the air;
rim and shed droplets carry no added mass or aerodynamic drag, and there is no
volume grid, gas discharge, air pressure jet, wind, viscosity, or boundary
wall. The puncture surface remains frozen in the body frame, and the rupture
front speed law is unchanged. Host integration is capped at `2048` steps per
sphere (raising an actionable error if exceeded); typical runs use
`buildRim=false` clipped geometry samples on the fixed integration grid.

```powershell
$exe = "./build/Release/pathtracer.exe"
python tests/air.py $exe build/air/air-checks.csv
python tests/air.py $exe build/air/air-fine.csv --fine
python tests/comparison/air_sequence.py $exe build/air
```

The uniform test uses a 15 mm radius, 550 nm film, zero gravity and no
droplets. The CSV compares measured translation with the geometric shift
at the measured aperture and a continuous spherical reference at the same
time. The latter assumes an ideal front moving at constant speed. The
animation uses 950 nm film with gravity and shedding enabled, so its
displacements differ from the controlled test.

## Momentum and recoil during rupture (opt-in)

Use `CS184_FILM_RECOIL=1` together with `fluid` or `inertial` film,
`CS184_FILM_DEFORM=1`, and `CS184_FILM_RUPTURE=1` to replace the fixed bubble
center with a per-bubble free-body translation constraint that enforces linear
momentum and center-of-mass (first-moment) conservation for the liquid phase.
Leave it unset (default `0`) to preserve exact previous renders, diagnostics,
and tests. It works both **without** droplets (`CS184_FILM_DROPLETS=0`) and
with droplets (`CS184_FILM_DROPLETS=1`), including zero fraction, `t = 0`, and
pre-first-emission frames. Incompatible modes (`perlin`, `constant`, missing
`CS184_FILM_DEFORM=1` or `CS184_FILM_RUPTURE=1`, `CS184_FILM_SHAPE=1`) fail
fast before early returns.

| Environment variable | Default | Meaning |
|---|---:|---|
| CS184_FILM_RECOIL | 0 | Enable free-body translation recoil constraint (`0`/`off` or `1`/`on`) |

All physical quantities are computed in double SI with `t = CS184_FILM_RUPTURE_MS * 1e-3`
(seconds), `g = (0, -CS184_FILM_GRAVITY, 0)` (m/s²), and the original bubble
center as the inertial origin. Mesh vertices are dimensionless and scaled by
physical radius `R` (m); outputs convert back to scene units with `scaleW / R`.
Displacement `X` is added once to the clipped film and rim tube, never to
already inertial droplet positions.

**Equations:** From the pre-cut mesh triangles (using conserved face thickness
`h`), let `M` be the original liquid mass (kg) and `Q0` the initial first
moment (kg·m). Target first moment and linear momentum are
`F(t) = Q0 + ½ M g t²` and `P(t) = M g t`. For a mesh snapshot at time `t` with
cumulative already-shed mass `D` held fixed, the local attached first moment is
`Q(t, D) = Q_film + (m_raw_rim - D) * c_rim`, where `Q_film` sums
`ρ A h centroid` over surviving triangles and `c_rim` is the arc-length-weighted
midpoint average of the ordered boundary loop. Away from births, `Qdot(t, D)` is
estimated using a 2nd-order backward finite difference (`~1 µs` step, bounded by
time since the last event, with one-sided fallbacks near limits). At a
simultaneous cohort birth time `b` (with `D_old` prior shed mass, `D_plus`
including the new cohort, relative detachment positions `y_i`, and relative
launch velocities `w_i`), the post-event forward derivative `Qdot(b, D_plus)` is
evaluated at fixed `D_plus` and the shared frame `(Xb, Ub)` solves:
- `Xb = (F(b) - sum_old(m_i x_i) - Q(b, D_plus) - sum_new(m_i y_i)) / (M - D_old)`
- `Ub = (P(b) - sum_old(m_i v_i) - Qdot(b, D_plus) - sum_new(m_i w_i)) / (M - D_old)`

Each newborn inherits immutable inertial birth state `x0_i = Xb + y_i`,
`v0_i = Ub + w_i` and propagates ballistically thereafter. Between births:
- `X = (F(t) - sum(m_i x_i) - Q(t, D)) / (M - D)`
- `U = (P(t) - sum(m_i v_i) - Qdot(t, D)) / (M - D)`

**Diagnostics:** Each enabled bubble emits a `[Recoil]` line with 17 significant
digits reporting `M`, attached/detached/film/rim masses, `X`, `U`, `Q0`, `Q`,
`Qdot`, attached/detached/target/total momentum and first moment, absolute and
normalized vector residuals (`M · v_char` and `M · R`), and the `Qdot` stencil
used. Birth cohorts emit `[RecoilEvent]` lines with `Xb`, `Ub`, and the
pre-to-post-event jump magnitude. When `CS184_FILM_DROP_LOG=1` and recoil is
enabled, `[Drop]` records are printed at 17 significant digits for independent
reconstruction. When `CS184_FILM_DROP_DRAG=1` is also enabled, `detached_mom`
and `total_mom` in `[Recoil]` continue to describe the ballistic drops, since
air drag on detached droplets does not act back on the bubble.

**Assumptions and limitations:** This model has **not** been validated against
real bubble footage. It enforces only linear momentum and center-of-mass
translation of the liquid phase; it makes no promise of energy or angular
momentum conservation. The film still deforms only before puncture and follows
the prescribed front law, rim mixing, growth rule, and emission fraction. It
excludes gas pressure impulses, entrained air, aerodynamic drag, torque, spin,
contacts, local rim momentum PDEs, neck pinch-off, and two-way fluid feedback.

```powershell
$exe = "./build/Release/pathtracer.exe"
python tests/recoil.py $exe build/recoil/recoil-checks.csv
python tests/comparison/recoil_sequence.py $exe build/recoil
```

## Rim fragmentation and droplet transport (opt-in)

Use `CS184_FILM_DROPLETS=1` together with `fluid` or `inertial` film,
`CS184_FILM_DEFORM=1`, and `CS184_FILM_RUPTURE=1` to shed discrete liquid
droplets from the retracting rim and transport them along deterministic
ballistic trajectories (or with optional still-air drag via
`CS184_FILM_DROP_DRAG=1`). Leave it unset (default `0`) to preserve exact
milestone 5 images and logs. Conflicts (`perlin`, `constant`, missing
`CS184_FILM_DEFORM=1` or `CS184_FILM_RUPTURE=1`, `CS184_FILM_SHAPE=1`) fail
fast before early returns.

| Environment variable | Default | Meaning |
|---|---:|---|
| CS184_FILM_DROPLETS | 0 | Enable rim fragmentation and droplet transport (`0`/`off` or `1`/`on`) |
| CS184_FILM_DROP_FRACTION | 0.12 | Fraction of currently available rim liquid and soap shed per event (`[0, 0.5]`; `0` is a no-op) |
| CS184_FILM_DROP_SEED | 1 | Nonnegative bounded integer (`0..2147483647`) for deterministic angular phase only |
| CS184_FILM_DROP_LOG | 0 | Emit individual `[Drop]` records with SI birth and current state (`0`/`off` or `1`/`on`) |
| CS184_FILM_DROP_DRAG | 0 | Enable still-air Schiller–Naumann drag on detached droplets (`0`/`off` or `1`/`on`; requires `CS184_FILM_DROPLETS=1`) |
| CS184_FILM_DROP_DRAG_SCALE | 1 | Drag force multiplier, finite, in `[0, 2]` (validated only when drag is enabled; `0` is a no-op) |

Reuses `CS184_FILM_RUPTURE_MS` as the only post-puncture clock and
`CS184_FILM_GRAVITY` (m/s² along world `-Y`) for gravity acceleration.
Drainage is never evolved during replay.

**Emission rule and modelling choices:** Replay uses a fixed physical clock
with `0.1 ms` ticks starting at a `0.3 ms` warm-up sample (where growth is
initialized to `0`). Only complete integer ticks are evaluated; decimal inputs
within `1e-9` tick below a tick boundary round to that tick to absorb
floating-point representation noise, and incomplete ticks never advance. At
each subsequent tick `k`, the unmodified rupture state is reconstructed on the
immutable pre-puncture mesh using a cached arrival-time field. From available
rim volume `V` (swept minus previously shed), surfactant `S`, and loop
perimeter `L`:
- Effective rim radius: `a = sqrt(V / (π L))`
- Inviscid cylindrical Rayleigh–Plateau scale: `λ = 2 π a / 0.697`, `τ = sqrt(ρ a³ / σ)`
- Dimensionless growth proxy: `G += 0.34 dt / τ`, shedding one cohort at `G ≥ 4.0` and resetting `G = 0`

Here `0.3 ms` warm-up, `0.1 ms` tick step, `0.34` rounded growth coefficient,
`G ≥ 4.0` threshold, and `0.25` outward normal launch factor are modelling
choices. The cylinder estimate is a scale, not validated instability theory for
a stretching, attached rim (see MIT 18.357 Lecture Notes, p. 44).

Each event places `N = max(3, round(L / λ))` sites at equal physical arc
lengths with a stateless SplitMix64 phase derived from `(seed, sphere, tick)`.
For a well-mixed rim, each droplet receives volume `v = f V / N`, surfactant
`s = f S / N`, mass `m = ρ v`, and physical radius `d = cbrt(3 v / (4 π))` (no
visual radius multipliers). Launch velocity combines the local Taylor–Culick
speed along the surface tangent pointing toward the surviving film with an
outward normal component `0.25 sqrt(σ / (ρ a))`. Centers are offset outward by
`a + d` to clear the rim tube. For age `u ≥ 0` in seconds, ballistic state is
evaluated analytically in SI metres relative to the bubble center (or in the
inertial frame when recoil is on):
`x = x0 + v0 u + ½ g u²`, `v = v0 + g u`, then converted once to scene units
by `world_radius / physical_radius`.

When `CS184_FILM_DROP_DRAG=1` and `CS184_FILM_DROP_DRAG_SCALE > 0`, each
detached droplet is integrated in double-precision SI from its immutable birth
state `(x0, v0)` at `birth_s` to `t_req` with classic RK4 using still-air
constants `ρ_air = 1.2 kg/m³` and `μ = 1.81e-5 Pa·s` (independent of
`CS184_FILM_AIR_DENSITY` and `CS184_FILM_GAS_DENSITY`) and Schiller–Naumann
drag:
- `Re = 2 ρ_air r |v| / μ` (rejected above `800`)
- `F = -scale · 6 π μ r (1 + 0.15 Re^0.687) v`
- `dv/dt = g + F / m`, `dx/dt = v`

Steps are equal with `h = min(20 µs, 0.1 τ0)` where
`τ0 = m / (scale · 6 π μ r (1 + 0.15 Re0^0.687))`, capped at `100000` steps per
particle. Air drag runs after `recoil::apply` (when enabled) and never alters
`[Recoil]` or `[RecoilEvent]`, whose `detached_mom` and `total_mom` describe
ballistic drops.

At the requested time, individual droplet volumes (`4 π d³ / 3`) and soap are
subtracted once from the raw swept inventory, the rim tube is rebuilt via
`buildRimTube` with only the remaining volume, and `[Rupture]` reports the
post-shedding state. Droplets are emitted as analytic `gpu::Primitive` spheres
with scale `(1, 1, 1)` and the existing water `Glass` material (`ior = 1.333`,
no thin-film shading) and appended before `deform::buildBvh`. Replay is
bounded to `512` ticks and `8192` particles per sphere; over-budget frames fail
with an actionable error.

**Diagnostics:** `[DropEvent]` logs each shedding cohort (`tick`, `time_ms`,
`perimeter_m`, `pre_vol_m3`, `rim_radius_m`, `growth`, `count`, `shed_vol_m3`,
`shed_soap`). `[Droplets]` logs per-sphere counts, last birth time, shed
volume/mass/soap, liquid and soap residuals, and replay time. When drag is
enabled, `[DropDrag]` logs per-sphere `active`, `scale`, `particles`, `max_re`,
`mean_shortfall_m`, `max_shortfall_m`, `mean_speed_ratio`, and `impulse`
(`sum m (v_drag - v_ballistic)` in kg·m/s) at 17 significant digits.
`[DropletsScene]` logs rebuilt primitive and BVH node counts. Optional `[Drop]`
lines report stable IDs, birth times, radii, volumes, soap, and SI
birth/current positions and velocities.

**Assumptions and limitations:** This is a reduced-order model of partial rim
shedding, not resolved neck pinch-off. It retains a single connected rim and
omits droplet collisions, coalescence, post-puncture evaporation, back
reaction, satellite drops, and airborne breakup. The optional drag model
assumes still air, rigid spheres, no wake or drop interaction, no evaporation
or breakup, no reaction on the bubble, and is not calibrated against footage.
Liquid and surfactant are conserved; momentum and energy are **not** globally
conserved by this prescribed motion.

```powershell
$exe = "./build/Release/pathtracer.exe"
python tests/droplets.py $exe build/droplets/droplet-checks.csv
python tests/drop_drag.py $exe build/drop_drag/drop-drag-checks.csv
python tests/comparison/droplet_sequence.py $exe build/droplets
```

## Seeded rupture and moving liquid rim (opt-in)

Use `CS184_FILM_RUPTURE=1` together with `fluid` or `inertial` film and
`CS184_FILM_DEFORM=1` to puncture each deformed bubble mesh at a deterministic
seed vertex and advance a single opening over the frozen pre-puncture surface.
Leave it unset (default `0`) to keep all existing modes unchanged. It rejects
`perlin`, `constant`, `CS184_FILM_SHAPE=1`, and invalid or unsupported inputs.

| Environment variable | Default | Meaning |
|---|---:|---|
| CS184_FILM_RUPTURE | 0 | Enable seeded rupture and mass-carrying rim (`0`/`off` or `1`/`on`) |
| CS184_FILM_RUPTURE_MS | 0 | Elapsed time since seeding in ms (independent of `CS184_FILM_SECONDS`) |
| CS184_FILM_RUPTURE_X | 0 | X component of seed direction (normalized before nearest vertex lookup) |
| CS184_FILM_RUPTURE_Y | 0 | Y component of seed direction |
| CS184_FILM_RUPTURE_Z | 1 | Z component of seed direction |

At `CS184_FILM_RUPTURE_MS=0`, the intact deformed mesh is returned with zero
rim, preserving exact pixel equality with rupture disabled. For positive
elapsed times, surface arrival times are solved with triangle fast marching
(Kimmel–Sethian style update across faces with edge fallback) using the local
Taylor–Culick sheet retraction speed `U = sqrt(2 σ / (ρ h))` (two interfaces,
`ρ = 1000 kg/m³`, one-interface tension `σ` in N/m, local thickness `h` in m).
For `h = 550 nm` and `σ = 0.03 N/m`, `U ≈ 10.44 m/s`.

Triangles are linearly clipped against the arrival-time contour with cut
vertices cached by undirected edge, preserving winding, smooth normals, and
optical thickness. Surviving and removed sub-triangle areas are summed directly
to avoid catastrophic cancellation for small holes. The ordered boundary loop is
validated as a single connected cycle with exact degree-2 vertices, nonzero
segment lengths, and matching surviving-mesh boundary incidence; disconnected
fronts, cracks, and overrun times beyond full retraction fail with an error.

All swept liquid volume (`A·h`) and surfactant (`A·g`) are transferred into a
uniformly mixed, mass-carrying rim allocated around the loop by arc length. The
rim is emitted as a continuous closed tube of physical radius
`r = sqrt(V / (π L))` (never inflated for display) with outward normals and a
separate water/glass material (`ior = 1.333`, no thin-film interference). Both
film and rim triangles are traced through the same rebuilt CUDA BVH.

Diagnostics are emitted per bubble in `[Rupture]` stdout lines reporting seed
vertex and coordinates, boundary loop counts, surviving film and rim face
counts, measured removed area, perimeter, equivalent geodesic distance
`R acos(1 - A/(2πR²))`, rim radius, initial/retained/rim liquid volume (m³),
rim mass (kg), surfactant inventory, relative conservation residuals, segment
tube volume residual, mean predicted speed, spatial edge resolution, and timing.

**Assumptions and limitations:** This is a prescribed front-speed early
retraction model over a frozen deformed substrate, not a coupled rim-momentum,
gas-discharge, self-collision, breakup, or droplet-generation solver. The
second clock (`CS184_FILM_RUPTURE_MS`) never advances grid drainage. The rim
uses a uniformly mixed inventory, constant refractive index `n = 1.333`, and
a 16-sided polygonal cross-section. Only single closed early fronts are
supported.

```powershell
$exe = "./build/Release/pathtracer.exe"
python tests/rupture.py $exe build/rupture/rupture-checks.csv
python tests/comparison/rupture_sequence.py $exe build/rupture
```

## Large non-ellipsoidal deformation (opt-in evolving mesh)

Use `CS184_FILM_DEFORM=1` (or `mesh`) with the `fluid` or `inertial` film
solver to replace each thin-film sphere with an evolving closed manifold
triangulated mesh supporting large non-ellipsoidal deformations, exact volume
projection, and conservative liquid/surfactant transfer across real remeshing
(edge splits, collapses, valence flips, and tangential smoothing). Leave it
unset (default `0`) to keep fixed spheres (or `CS184_FILM_SHAPE=1` ellipsoids)
unchanged. `CS184_FILM_DEFORM` and `CS184_FILM_SHAPE` are mutually exclusive.

| Environment variable | Default | Meaning |
|---|---:|---|
| CS184_FILM_DEFORM | 0 | Enable evolving triangle mesh (`0`/`off` or `1`/`mesh`) |
| CS184_FILM_DEFORM_SUBDIV | 3 | Icosphere subdivision level (`2`..`4`: 320, 1280, or 5120 faces) |
| CS184_FILM_DEFORM_MODE | lobe | Deformation shape mode: `lobe`, `pear`, or `peanut` |
| CS184_FILM_DEFORM_AMP | 0.35 | Initial non-ellipsoidal amplitude (`-0.6` to `0.6`) |
| CS184_FILM_DEFORM_DAMPING | 0.05 | Dimensionless linear velocity damping ratio (`0` to `1`) |
| CS184_FILM_DEFORM_REMESH_ITERS | 3 | Max remeshing passes per episode (`0` disables remeshing) |
| CS184_FILM_DEFORM_SUBSTEPS | 1 | Integer multiplier (`1` to `16`) on the deformation time-loop step count; keeps the remesh interval fixed in physical time |

The mesh initializes face-centered film thickness `h` and surfactant `g` from
the evolved cubed-sphere film state on the undeformed unit sphere. The CPU
mesh solver normalizes each sampled field to its original grid integral.
The moving mesh receives the film fields once per render. Its motion does
not feed back into the CUDA grid solver. Each triangle owns
extensive liquid `A*h` and surfactant `A*g`:
- Edge **splits** partition parent face mass proportionally to child areas.
- Edge **collapses** enforce the topological link condition (preserving strict
  2-manifoldness) and redistribute removed face mass across the surviving
  1-ring weighted by new triangle area.
- Edge **flips** check quad convexity and redistribute mass using exact 2D
  diagonal-intersection sub-triangle overlap fractions.
- Tangential **smoothing** moves vertices deterministically along the surface
  (up to `0.2` times the smallest incident face altitude, rejecting turns with
  `dot(old, new) < 0.25`, new areas at or below `1e-12`, or predicted areas at
  or below `0.1 * A`), transfers area, liquid, and surfactant across edges with
  an upwind flux using the old face values (keeping uniform fields uniform and
  creating no new extremes), and globally rescales `h` and `g` to match
  pre-smoothing totals on the new areas. Global **volume projection** rescales
  `h` and `g` by `1 / s²` under uniform volume scaling, preserving both total
  liquid and total surfactant to near machine precision.

The dynamics evolve under exact discrete two-sided surface tension (`2σ` area
gradient), lumped thin-shell plus added gas inertia, linear damping, and
volume-flux velocity projection. After the volume-flux correction, only the
normal velocity component is retained: the discrete area gradient leaves a
small unresisted in-plane part that clusters vertices, whereas surfactant
elasticity resists in-plane stretching and the model's added gas mass applies
only to normal motion. Each evolved mesh replaces its sphere in the CUDA scene
with smooth area-weighted vertex normals, barycentrically interpolated vertex
film thicknesses, and a rebuilt median-split BVH. The tracer uses the same mesh
for primary rays, reflections, and shadow visibility.

Diagnostics are emitted per bubble in `[Deform]` stdout lines covering vertex,
face, and edge counts, `nonmanifold` count, remeshing ops (`splits`,
`collapses`, `flips`), `vol_ratio`/`vol_err`, `area_ratio`, `sphericity`,
non-ellipsoidal residual `non_ellip` (area-weighted RMS deviation from the
best-fit principal-axis ellipsoid), edge lengths, `min_quality`, `liquid_err`,
`soap_err`, thickness range, and simulation time in ms.

**Assumptions and limitations:** This is an explicit thin-shell surface
tension mesh model with uniform gas added mass (`(5/6) ρ_g R_0`), not a full
3D coupled Navier–Stokes free-boundary solver. It omits ambient airflow
coupling, self-contact/self-collision detection, in-plane film flow
(including Marangoni-driven tangential flow on the remeshed surface),
breakup/rupture, and droplets. Per-frame runs restart from `t=0` and integrate
to `CS184_FILM_SECONDS`. Remeshing runs in physical time every
`0.25 / omegaChar` (rounded up to at least one step, one pass per episode,
disabled by `CS184_FILM_DEFORM_REMESH_ITERS=0`, and skipped after the last
step), using deterministic edge-length bounds (`[0.65, 1.35]` of initial mean
edge length), quality guards, fresh adjacency tracking during collapses, and
per-pass operation caps to bound runtime.

**Breakdown guard:** After initial deformation and remeshing, after each
scheduled remesh pass, and on the final mesh, the solver checks that all areas
are positive and finite, `max_h / mean_h <= 20.0`, and `min_quality >= 0.01`.
Violations throw an error containing `Deformable bubble mesh broke down` along
with the elapsed time in ms, thickness ratio, minimum quality, and advice to
reduce `CS184_FILM_SECONDS` or `CS184_FILM_DEFORM_AMP`. There is no flag to
disable this check. The default settings (`CS184_FILM_SECONDS=0.1`,
`CS184_FILM_DEFORM_AMP=0.35`, `lobe`, subdivision `3`, remesh `3`) now
complete. Deep dents (`pear` or `peanut` near amplitude `-0.6`) can still stop
about `1 ms` in at subdivisions `3` and `4`, where the initial dent holds film
at 6 to 9 times the mean thickness and normal motion focuses it further.

```powershell
$exe = "./build/Release/pathtracer.exe"
python tests/deform.py $exe build/deform/deform-checks.csv
python tests/comparison/deform_sequence.py $exe build/deform
```

To run the convergence and sensitivity study suite (deformation mesh and time
step, hole growth, bubble motion, droplets, film grid, image noise, and
assumed-input perturbations), saving one CSV per study and printing a summary
table:

```powershell
python tests/comparison/convergence_study.py $exe build/convergence
```

## Small shape changes (opt-in quadrupole ellipsoid)

Use `CS184_FILM_SHAPE=1` (or `quadrupole`) with the `fluid` or `inertial` film
solver to enable small-amplitude axisymmetric oscillations of each thin-film
sphere about world Y. Leave it unset (default `0`) to keep fixed spheres
unchanged.

| Environment variable | Default | Meaning |
|---|---:|---|
| CS184_FILM_SHAPE | 0 | Enable ellipsoid shape oscillation (`0`/`off` or `1`/`quadrupole`) |
| CS184_FILM_SHAPE_AMP | 0 | Initial quadrupole amplitude q(0), dimensionless (-0.25 to 0.25) |
| CS184_FILM_BREATH_AMP | 0 | Initial breathing amplitude b(0), dimensionless (-0.05 to 0.05) |
| CS184_FILM_GAS_DENSITY | 1.2 | Interior/exterior gas density in kg/m³ (0 for pure thin-shell inertia) |
| CS184_FILM_GAS_GAMMA | 1.4 | Polytropic gas exponent (1.0 isothermal, 1.4 adiabatic air) |
| CS184_FILM_ATM_PA | 101325 | Ambient gas pressure in Pa |
| CS184_FILM_SHAPE_DAMPING | 0 | Dimensionless linear damping ratio for both shape modes |

The deformed surface is an exact volume-normalized spheroid with semi-axes
`s_y = (1 + b)(1 + q) / λ(q)` and `s_x = s_z = (1 + b)(1 - q/2) / λ(q)`, where
`λ(q) = ((1 + q)(1 - q/2)²)^(1/3)`. This guarantees exact enclosed volume
`V = V_0 (1 + b)³` and polytropic gas pressure `P = P_0 (1 + b)^(-3γ)` around
the Young–Laplace rest state `P_0 = P_atm + 4σ/R_0`. The ODE uses the exact
spheroid surface area (two-sided tension `2σ`) and Rayleigh–Lamb added gas mass
`Σ_0 = ρ_f h_0 + ρ_g R_0` and `Σ_2 = ρ_f h_0 + (5/6) ρ_g R_0`, yielding
small-amplitude frequencies `ω_0 = sqrt((3γ P_0 - 4σ/R_0) / (Σ_0 R_0))` and
`ω_2 = sqrt(8σ / (Σ_2 R_0²))`. The CUDA tracer intersects the ellipsoid
analytically, shades with the true geometric normal, queries the cubed-sphere
film using the undeformed material unit-sphere coordinate, and refits BVH
bounds bottom-up.

**Assumptions and limitations:** This is a low-order (ℓ=0, ℓ=2) reduced model,
not a coupled 3D fluid–structure solver. It uses uniform initial thickness `h_0`
for inertia, omits higher spherical harmonics, non-axisymmetric modes, gravity
sagging, acoustic radiation, rupture, and two-way coupling between tangential
film velocity and radial shape velocity. The small-amplitude envelope rejects
`|q| > 0.25` or `|b| > 0.05` at initialization.

```powershell
$exe = "../work/alt/Release/pathtracer.exe"
python tests/shape.py $exe ../work/shape/shape-checks.csv
python tests/comparison/shape_sequence.py $exe ../work/shape
```

The regression script verifies rest radius, exact volume conservation,
analytic quadrupole and breathing frequencies, polytropic gas pressure,
thin-shell limit (`GAS_DENSITY=0`), amplitude reversal, damping, energy
conservation, and rendered pixel differences. The demo renders 12 spectral
frames at 1,600 spp over one quadrupole period of the largest sphere
(`400×400` studio and `480×360` original scene), saving PNGs, looping GIFs,
and `shape.csv`.

## Local vortices and prescribed air shear

Use the inertial solver with these optional settings. Unset them to return
to the original spin test. Positive vortex spin follows the right-hand rule
around the outward axis. The studio camera looks along negative Z.

| Environment variable | Default | Meaning |
|---|---:|---|
| CS184_FILM_VORTEX | 0 | Central angular speed in radians per second |
| CS184_FILM_WIDTH | 0.25 | Gaussian core width in unit-sphere chord lengths |
| CS184_FILM_PAIR | 0 | Set to 1 for two opposite cores instead of one at +Z |
| CS184_FILM_SHEAR | 0 | Prescribed air speed gradient in inverse seconds |
| CS184_FILM_DRAG | 0.003 with shear, otherwise 0 | Linear traction coefficient in kg/(m² s) |

For a core with unit axis a and surface normal n, initial velocity is
R Ω (a × n) exp((a · n − 1)/width²). Only the initial condition is seeded.
Whole-sphere spin defaults to zero when vortex spin or shear is nonzero.
Air moves along X with speed equal to shear times height above the equator.
The solver projects this velocity onto the tangent plane and relaxes the
film toward it with time constant ρh/drag. This is one-way forcing. It
does not solve the surrounding gas. Set an explicit drag in both runs
when comparing still and moving air.

```powershell
$exe = "./build/Release/pathtracer.exe"
python tests/vortices.py $exe build/vortex-checks.csv
python tests/comparison/vortex_sequence.py $exe build/vortices
python tests/comparison/vortex_viewer.py build/vortices build/vortices.html
```

The demo starts two cores at ±36 rad/s and compares 0 and 8 s⁻¹ shear,
both with drag 0.003. It also renders the four original spheres. The plots
integrate tangential velocity over 128 points on a fixed circular loop of
angular radius equal to the width setting. Circulation is in m²/s.
The CSV also reports a local signed peak within two widths of each seed
and its angular drift. This is a peak search, not a tracked particle.
Crossflow and other vortices affect the result. Peak drift near the search
limit is unreliable. Numerical damping depends strongly on grid resolution.

## Inertial film on fixed spheres

The opt-in `inertial` mode carries a three-component velocity tangent to each
cell on the cubed sphere. Unlike the overdamped mode it transports momentum
between steps. Use a CUDA build with NVRTC on PATH. From the checkout root:

```powershell
$env:CS184_RENDERER = "spectral"
$env:CS184_FILM_MODEL = "inertial"
$env:CS184_FILM_SECONDS = "0.2"
$env:CS184_FILM_SPIN = "8"
./build/Release/pathtracer.exe -s 2400 -a 2400 0 -m 6 -l 1 -r 400 400 -c tests/comparison/bubble.cam -f spin.png tests/comparison/bubble.dae
Remove-Item Env:CS184_FILM_MODEL, Env:CS184_FILM_SECONDS, Env:CS184_FILM_SPIN
python tests/inertial.py ./build/Release/pathtracer.exe
python tests/comparison/inertial_sequence.py ./build/Release/pathtracer.exe build/inertial
```

Spin initializes solid rotation about world Y in rad/s. No torque maintains
that rotation. The defaults are 4 rad/s, 0.1 seconds and elasticity 0.00025
N/m. Other settings follow the table below. Start with short times. Surface
waves require smaller steps than the overdamped model. Every frame integrates
from the initial state. The demo shows 0.2 simulated seconds in nine frames.

The finite-volume scheme advects liquid and insoluble surfactant with a shared
face speed. The momentum update uses upwind mass flux, a linearized Marangoni
wave flux, gravity, capillary pressure and projected graph viscosity. It
projects velocity back onto the tangent plane after each explicit step.
Film thickness can change under surface compression. This is a reduced
depth-integrated model. The optional shape oscillator changes the rendered
geometry. The film grid remains spherical and has no rupture or ambient airflow solver.
Numerical damping and the approximate viscous operator can slow even rigid
rotation. Angular momentum is monitored, not enforced exactly.

The test-only variable `CS184_FILM_MARKER` initializes a smooth thickness
marker for measuring angular displacement. The regression suite compares
three grid sizes, reverses spin, changes viscosity, and checks rest, gravity,
tangency and conservation. It tests the solver rather than agreement with
experimental footage.

## Surface film simulation

The optional CUDA solver in `src/film` evolves each thin-film sphere separately.
After building the CUDA target below and putting NVRTC on PATH, run from the
repository root in PowerShell.

```powershell
$env:CS184_RENDERER = "spectral"
$env:CS184_FILM_MODEL = "fluid"
$env:CS184_FILM_SECONDS = "30"
./build/Release/pathtracer.exe -s 1600 -a 1600 0 -m 6 -l 1 -r 480 360 -c tests/comparison/original.cset -f bubbles.png dae/sky/CBbubbles.dae
Remove-Item Env:CS184_FILM_MODEL, Env:CS184_FILM_SECONDS
```

The choices are `perlin` (default), `constant`, `fluid` and `inertial`. The last three
require full-frame `cuda` or `spectral` rendering. Their thickness replaces
the XML film thickness. Both scattering and shadow rays query the same field.
After a straight transmission through a thin film, the GPU (`src/cuda/trace.cu`)
and CPU path tracers preserve the prior
direct-emission flag (except under hemisphere sampling, which has no film-aware
shadow rays) so lamp light already carried by shadow rays is not counted twice
while reflected film light keeps counting. Verify with
`python tests/film_light.py ./build/Release/pathtracer.exe`.
Each render starts from the same initial coating and advances to the specified
time once before tracing. The solver uses a cubed sphere with six square faces
and seam-aware bilinear lookup. The camera stays fixed in the example viewer.

| Environment variable | Default | Meaning |
|---|---:|---|
| CS184_FILM_SECONDS | 30 | Simulated time in seconds |
| CS184_FILM_GRID | 32 | Cells per face edge, 8 through 256 |
| CS184_FILM_RADIUS_MM | 15 | Largest physical radius in mm, others scaled proportionally |
| CS184_FILM_NM | 550 | Initial thickness scale in nm, or exact constant film thickness |
| CS184_FILM_VARIATION | 0.35 | Initial coating and surfactant perturbation amplitude |
| CS184_FILM_GRAVITY | 9.81 | Acceleration toward negative Y in m/s² |
| CS184_FILM_VISCOSITY | 0.001 | Dynamic viscosity in Pa·s |
| CS184_FILM_TENSION | 0.03 | Reference surface tension in N/m |
| CS184_FILM_ELASTICITY | 0.000025 | Surface tension response to relative surfactant concentration in N/m |
| CS184_FILM_DIFFUSION | 1e-9 | Surfactant diffusivity in m²/s |
| CS184_FILM_EVAP_NM_S | 1 | Water thickness lost per second in nm |

The `fluid` model is an overdamped, depth-averaged approximation on a fixed sphere. A
finite-volume update transports thickness and insoluble surfactant. The edge
speed follows the local hydrostatic and linearized capillary pressure gradients
plus Marangoni stress. It uses water density 1,000 kg/m³, an assumed effective
slip length of 10 µm and a linear surface tension law. Velocity is calculated
from the force balance each step. There is no inertial momentum evolution,
remeshing, rupture or air coupling. The parameters are illustrative, not
fitted to a specific soap solution. The smooth initial perturbation is synthetic.
The solver rejects dry cells and states outside its stability bounds.

The log gives per-sphere thickness, vertical shift of the liquid centroid in
units of radius, relative conservation errors accounting for evaporation, and
time for stepping and state readback. Tests and the offline viewer require
Python with NumPy and Pillow.

```powershell
python tests/film.py ./build/Release/pathtracer.exe
python tests/comparison/fluid_sequence.py ./build/Release/pathtracer.exe build/filmframes build/film.html
```

## Optional CUDA renderer

The C++ application uploads the CPU BVH, geometry, materials, lights and camera.
NVRTC compiles `src/cuda/trace.cu` for the first CUDA device at render time.
Keep the source checkout available at its build location. No Python code runs
in the application. The demo in `experiments/spectral` is independent.

### Windows build and smoke test

Tested on an RTX 5080 with Visual Studio 2022 x64, CMake, FreeType and
CUDA 12.8 NVRTC. Put the directory containing both the NVRTC DLL and its
builtins DLL on PATH. Set CMAKE_PREFIX_PATH to the FreeType installation
prefix if CMake cannot find it. Run from the repository root in PowerShell.

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DENABLE_CUDA_RENDERER=ON
cmake --build build --config Release --parallel 8
./tests/cuda-smoke.ps1 -Exe ./build/Release/pathtracer.exe
$env:CS184_RENDERER = "spectral"
./build/Release/pathtracer.exe -s 400 -l 4 -m 5 -r 512 512 -f film.png dae/sky/CBspheres_thinfilm.dae
```

Choose `cpu` (default), `cuda` (RGB), or `spectral` (40 wavelengths).
Look for `[CUDA] ... ms tracing` to verify GPU execution. This timer excludes
compilation, transfers and saving. RGB mode can fall back to CPU. A failed
full-frame spectral file render returns an error. Cell renders use the CPU.
Rough materials are covered [below](#rough-thin-films-and-metals).

### Spectral transport

Each camera sample traces one wavelength through lighting, shadow transmission,
reflection, refraction and interference. Every group of 40 samples visits the
385–775 nm band centers once in 10 nm steps, in a rotated order. Use a multiple
of 40 samples per pixel. Partial cycles can have substantial color noise.
Adaptive sampling tests complete cycles at batch boundaries. Set `-a 400 0`
with `-s 400` for a fixed ten samples per band.

The renderer reconstructs smooth spectra from existing linear RGB inputs,
including HDR environment texels. Reflectance and transmittance are bounded
to [0,1]. Radiance may exceed 1. RGB cannot uniquely identify the original
spectrum. For measured data, supply samples directly. The output uses analytic
CIE 1931 fits with equal-energy white normalization and the existing PNG
exposure and gamma. Transport is elastic. There is no fluorescence.

### Native spectra and per-pixel output

With `CS184_RENDERER=spectral`, set `$env:CS184_SPECTRA = "list"` and run
the scene to print zero-based light and material IDs. Check IDs again when
the scene or BVH changes. Set the variable to a text file to override selected
inputs. Each line contains a field, index and exactly 40 whitespace-separated
values in ascending wavelength order. Comments begin with `#`.

| Field | Index | Values |
|---|---|---|
| light | Non-environment light | Nonnegative radiance |
| emission | Emissive material | Nonnegative radiance |
| reflectance | Diffuse, mirror or glass material | 0 to 1 |
| transmittance | Glass or refraction material | 0 to 1 |
| ior | Glass, refraction or film material | Positive index of refraction |

Area lights and visible emitters are separate scene objects. Give both the
same spectrum for consistent direct and specular lighting.

```powershell
$env:CS184_SPECTRA = "tests/green.spd"
$env:CS184_SPECTRAL_OUTPUT = "green.npy"
./build/Release/pathtracer.exe -s 400 -a 400 0 -m 5 -l 4 -r 256 256 -f green.png dae/sky/CBspheres_thinfilm.dae
Remove-Item Env:CS184_SPECTRA, Env:CS184_SPECTRAL_OUTPUT
```

The optional NumPy file contains linear, unexposed spectral radiance estimates
as float32 with shape (height, width, 40), top row first. Bin 16 is 545 nm.
The cube requires another 160 bytes per pixel on the GPU. With partial cycles
the stored estimator includes the wavelength sampling weight, so unvisited
bins are zero. Leave the output variable unset for normal rendering.

### Validation

With Python, NumPy and Pillow installed, run these from the repository root.

```powershell
python tests/generate_spectrum.py --check
python tests/spectral_transport.py ./build/Release/pathtracer.exe
```

The tests verify RGB reconstruction, PNG integration from the spectral cube,
single-band isolation, indirect lighting and invalid input rejection. They
also compare metameric white lights through a wavelength-selective filter.

### Reproduce the RGB and spectral comparison

The scenes in `tests/comparison` are ready to run from the checkout root.
Use the CUDA-enabled Release executable with NVRTC on PATH, plus Python,
NumPy and Pillow. The two commands produce an offline viewer and measurements.

```powershell
python tests/comparison/render.py ./build/Release/pathtracer.exe build/renders
python tests/comparison/report.py build/renders build/results
```

The runner uses 480 × 360 for the original bubbles and 512 × 512 elsewhere,
with six path levels. All three integrators
render 400 samples per pixel for the controls. The CUDA pairs also render at
1,600 samples for the prism and 6,400 for the other scenes, twice with different
random seeds. The viewer compares mean absolute display differences after
16 × 16 block averaging. This is a noise check, not a reference accuracy score.

* `original.cset` is frame 4 from the original eight-camera orbit. The four spheres come from `dae/sky/CBbubbles.dae`.
* `bubble.py` generates a separate studio test using five emissive panels.
  Both bubble scenes use the alternative branch's triplanar Perlin profile.
* `prism.py` generates a 32-degree glass wedge, slit and synthetic Cauchy data.
  The RGB refractive index matches the value at 555 nm.
* `cornell.py` reads [Cornell wall measurements](https://bowers.cornell.edu/computer-graphics/data)
  and generates matched RGB and spectral surfaces. It selects three wavelength
  bins that reproduce equal-energy white while emphasizing wall color differences.
  The fixture uses the project's box geometry. If BVH ordering changes, check
  material IDs with `CS184_SPECTRA=list` before comparing results.

### Alternative branch reference

This checkout builds on `188c832`. It keeps the alternative film PDF, camera
orbit and thinfilm material format, with an alias for the older thin_film tag.
It fixes the CPU shadow segment after each film crossing and accepts planar
BVH boxes. CPU environment lighting covers the background and matte surfaces only. None of
the comparison scenes requires an environment map.

The CUDA film uses the branch defaults for noise and gravity. If those
constants change, update the GPU noise code too (not in this copy). Set
`$env:CS184_CHECK_PERLIN = "1"` for a CUDA render to check 4,096 positions
against the double-precision CPU implementation. Remove the variable after
testing. The check rejects errors above 0.01 nm.

To reproduce the camera orbit, use Pillow and run the following from the
checkout root. Each mode saves lossless PNGs and a looping GIF. The CPU
uses the original adaptive 128-sample budget. CUDA uses 3,200 samples per
pixel to reduce noise. For equal-sample controls use the viewer above.

```powershell
foreach ($mode in 'cpu','cuda','spectral') {
  python tests/comparison/orbit.py ./build/Release/pathtracer.exe build/orbit $mode
}
```

## Rough thin films and metals

Check with `python tests/rough_film.py EXE`. Render examples with
`python tests/comparison/rough_gallery.py EXE OUT_DIR`,
`python tests/comparison/petrol_puddle.py EXE OUT_DIR` and
`python tests/comparison/ar_coating.py EXE OUT_DIR`.

Rough coated surfaces, free-standing films, semi-transparent metal leaves, and
bare rough metals share one GGX microfacet model carrying an ambient-air /
layer / substrate stack (`src/cuda/rough.h`), or up to eight coating layers. Absorption is
`A = 1 - R - T`. Because the model uses single scattering, some energy is lost
at high roughness (`alpha`). None of the `CS184_FILM_*` settings affect rough
materials.

| Object | Layer | Substrate |
|---|---|---|
| Rough soap-like shell | real index | air (`1.0`): free-standing |
| Coated frosted glass | real index | real index, e.g. `1.5` |
| Metal leaf, partly transparent | metal, 10–50 nm | air |
| Metallised glass | metal | real index |
| Oxide on metal (heat tint) | real index | metal: opaque |
| Bare rough metal (existing `microfacet`) | thickness `0` | metal: opaque |
| Petrol film on water | `petrol` | `water` |
| Antireflective coating | 1–8 `coating_layer` elements | real index (`!= 1`), liquid, or dielectric |

### Scene XML

In a material's `<extra><technique profile="CGL">` block:

```xml
<rough_film>
  <alpha>0.2</alpha>
  <thickness_nm>400</thickness_nm>
  <thickness_swing_nm>0</thickness_swing_nm>      <!-- optional, default 0 -->
  <film_ior>1.33</film_ior>        <!-- or film_metal, film_liquid, or film_eta + film_k -->
  <substrate_ior>1</substrate_ior> <!-- or substrate_metal, substrate_liquid, or substrate_eta + substrate_k; default 1 -->
  <spill_center>0 0</spill_center> <!-- optional, world horizontal (x z), y is up -->
  <spill_radius>0.5</spill_radius> <!-- optional, world units, > 0; required with spill_center -->
  <spill_swirl>0.4</spill_swirl>   <!-- optional, default 0, in [0, 2]; requires both above -->
</rough_film>
```

Example petrol spill on water:

```xml
<rough_film>
  <alpha>0.02</alpha>
  <thickness_nm>600</thickness_nm>
  <film_liquid>petrol</film_liquid>
  <substrate_liquid>water</substrate_liquid>
  <spill_center>0 0</spill_center>
  <spill_radius>0.8</spill_radius>
  <spill_swirl>0.3</spill_swirl>
</rough_film>
```

Example antireflective coating on glass:

```xml
<rough_film>
  <alpha>0.001</alpha>
  <coating_layer nm="107">silica</coating_layer>   <!-- outermost, touches the air -->
  <coating_layer nm="30">tantala</coating_layer>
  <coating_layer nm="42">silica</coating_layer>
  <coating_layer nm="21">tantala</coating_layer>   <!-- touches the glass -->
  <substrate_dielectric>bk7</substrate_dielectric>
</rough_film>
```

Existing `<microfacet>` elements with `alpha`, `eta`, and `k` continue to work
as zero-thickness opaque rough metals.

- **Units and limits:** `alpha` in `[0.001, 1]`; `thickness_nm` in
  `[0, 100000]` nm; `thickness_swing_nm` in `[0, 100000]` nm (default `0`).
  Local thickness is `max(0, thickness + swing * m)` using the existing
  triplanar mix `m`. Optional spill elements localize the film to a warped
  horizontal disk: `spill_center` takes two world coordinates `x z` (with `y`
  up), `spill_radius` is in world units (`> 0`), and `spill_swirl` is in
  `[0, 2]` (default `0`). `spill_center` and `spill_radius` must be given
  together, and `spill_swirl` requires both. Outside the spill the thickness
  is `0`.
- **Multilayer coatings:** `coating_layer` repeats `1` to `8` times, ordered
  from the air side (outermost first, substrate side last). Each layer requires
  only the `nm` attribute (thickness in `[0, 1000]` nm; any other attribute is
  rejected). Its text is either a named dielectric from `src/cuda/dielectrics.h`
  or a real index in `[1, 5]`. All coating layers are lossless (`k = 0`) and
  evenly thick. `coating_layer` cannot be combined with `thickness_nm`,
  `thickness_swing_nm`, any `film_*` element, or any `spill_*` element, and
  requires a transparent solid substrate (`substrate_ior` other than `1`,
  `substrate_liquid`, or `substrate_dielectric`).
- **Optical constants:** a constant real index (`*_ior`, positive), an RGB
  triple at 620 / 550 / 460 nm (`*_eta` positive and `*_k` nonnegative, linear
  between bands and constant outside), a named metal (`*_metal`: `gold`,
  `silver`, `copper`, `titanium`, `aluminium`, or `aluminum`, linearly
  interpolated from `src/cuda/metals.h`), a named liquid (`*_liquid`:
  `water` or `petrol`, linearly interpolated from `src/cuda/liquids.h` with
  `k = 0`), or a named dielectric (`*_dielectric` or `coating_layer`, linearly
  interpolated from `src/cuda/dielectrics.h` with `k = 0`). `petrol` is a model
  blend (65% octane, 35% toluene by volume); see `tests/generate_liquids.py`.
  Dielectric sources (from refractiveindex.info, CC0 1.0; see
  `tests/generate_dielectrics.py`):
  - `mgf2`: Dodge, Appl. Opt. 23, 1980 (1984), bulk crystal, ordinary ray.
  - `silica`: Malitson, J. Opt. Soc. Am. 55, 1205 (1965), bulk fused silica.
  - `alumina`: Boidin et al., Ceram. Int. 42, 1177 (2016), amorphous film.
  - `tantala`: Gao et al., Opt. Express 20, 15734 (2012), 400 nm film (its `k`, below `0.0005`, is neglected).
  - `bk7`: SCHOTT N-BK7 catalogue formula (2017).
- **Substrate rules:** real substrate index `1` (exact) is free-standing; real
  substrate indices strictly between `0.99` and `1.01` other than `1` are
  rejected; `*_liquid` and `*_dielectric` substrates are transparent solids (not
  opaque, not free-standing); `*_metal` and `*_eta`+`*_k` substrates are opaque.
  Malformed values, trailing text, missing/duplicate definitions, unknown
  metals, liquids, or dielectrics, and `eta` without `k` (or vice versa)
  terminate parsing with a fatal error naming the material and field.

### Renderer support

The CUDA RGB (`CS184_RENDERER=cuda`) and spectral (`CS184_RENDERER=spectral`)
backends support opaque, free-standing, and solid-substrate rough films. The
CPU renderer supports opaque rough materials (including bare rough metals) at
the three RGB wavelengths using the shared header, with no transmission. If a
scene contains any non-opaque rough material and the CPU renderer would run
(including after a failed RGB GPU attempt), rendering stops with an error
stating that `CS184_RENDERER=cuda` or `spectral` is required.

Scenes without any rough material compile without `-DROUGH=1` and execute the
unchanged shader code. Scenes without a spill compile without `-DSPILL=1`.
Scenes without a coating compile without `-DCOATING=1`.

Set `CS184_ROUGH_SPLIT` to a number in `[0.05, 0.5]` to clamp the
reflect/transmit choice probability on non-opaque rough films to
`[q, 1 - q]` (with matching sampling weight and PDF) and disable the `0.7`
Russian roulette on rough microfacet bounces (the depth limit still stops
paths). It is off when unset or empty; invalid, non-finite, or out-of-range
values fail with an error naming `CS184_ROUGH_SPLIT`. When enabled on a
scene with a rough material, the shader compiles with `-DROUGH_SPLIT=1`;
otherwise the shader compiles unchanged. The setting changes variance
(noise), not the expected mean.

### Numerical check (`CS184_CHECK_ROUGH`)

Set `CS184_CHECK_ROUGH` to an output file path with `CS184_RENDERER=spectral`
on a scene containing at least one rough material to run an extra verification
kernel and write a CSV before rendering (fails in RGB mode or when no rough
material is present). For each rough material and side (`0` outside, `1` inside
for solids only):

- `S,material,side,cos,band,R,T` at nominal thickness for cosines
  `0.02, 0.1, 0.2, ..., 1.0` and all 40 bands.
- `L,material,side,cos,band,probR,probT,probS,meanR,meanT,meanS,pdfR,pdfT,valR,valT,maxErr`
  for cosines `0.1, 0.3, 0.6, 0.95` and bands `7, 16, 25` over `2^20` samples
  accumulated in double precision.

## Optical instruments

Use `CS184_OPTICS` to load exact spherical lens caps, flat triangles, coated or
uncoated optical interfaces, internal metals, and a distant image target into
the spectral CUDA renderer (`CS184_RENDERER=spectral`). Leave it unset or empty
to disable the feature and keep existing shader code and renders unchanged.

| Environment variable | Default | Range | Meaning |
|---|---|---|---|
| `CS184_OPTICS` | unset | file path | Text file describing optical media, surfaces, caps, triangles, and optional picture; requires `CS184_RENDERER=spectral` |
| `CS184_OPTICS_SPLIT` | unset (`0`, off) | `[0.01, 0.5]` | Clamp reflection probability to `[q, 1-q]` (unless `R` itself is larger) when `0 < R < 1`, reducing grain on faint ghost reflections |

One statement per line; `#` starts a comment and blank lines are ignored. Names
are single words and must be defined before use. Unknown words, wrong counts,
non-finite numbers, trailing text, duplicate or unknown names, and out-of-range
values fail with `<path>:<line>: <reason>`.

| Statement | Meaning |
|---|---|
| `index NAME v*40` | Real refractive index at 385, 395, ..., 775 nm, each in `[1, 5]` |
| `metal NAME n*40 k*40` | Complex index `n + ik`, `n` in `(0, 20]`, `k` in `[0, 20]` |
| `surface NAME FRONT BACK [LAYER nm]...` | Smooth interface; `FRONT` is on the normal side (`index`), `BACK` is `index` or `metal`, followed by 0 to 8 lossless coating layers from the `FRONT` side with thickness in `[0, 1000]` nm (layers are disallowed with a metal back) |
| `diffuse NAME r` | Matte grey surface with reflectance `r` in `[0, 1]` |
| `haze NAME direct*40 w*2600` | Thin scattering surface usable by `cap` and `tri` (same name space as `surface`); `direct[b]` in `[0, 1]` is the straight-through probability at band `b`, and `w` is a band-major table of 65 values of `1 - cos(theta)` in `[0, 2]` (non-decreasing per band) at probabilities `0, 1/64, ..., 1` |
| `mist z0 z1 sigma*40 w*2600` | Optional (at most once) uniform scattering volume in gas between planes `z = z0` and `z = z1` (`z0 < z1`), with extinction `sigma[b]` in `[0, 1000]` per world unit and the same band-major `w` table as `haze` |
| `cap SURFACE cx cy cz R ax ay az half` | Spherical cap centred at `(cx, cy, cz)` with radius `R > 0`, non-zero axis `(ax, ay, az)`, and half-aperture `0 < half < R`; normal points away from the centre |
| `tri SURFACE x y z x y z x y z` | Flat triangle with right-hand-rule normal (zero area rejected) |
| `picture FILE.pfm tanx tany` | Optional (at most once) little-endian colour PFM (`PF`, negative scale, rows bottom to top, nonnegative finite RGB) mapped over `d.z > 0`, `|d.x/d.z| < tanx`, `|d.y/d.z| < tany`, clamped at borders; relative paths resolve against the optics file's folder |

Thin haze surfaces (`haze`) and uniform mist (`mist`) model water droplets on
a lens face or floating in the air inside the barrel. Haze transmits a ray
unchanged with probability `direct[b]` and otherwise deflects it using the
inverse-CDF table `w`, leaving throughput unchanged. Mist uses exact
exponential free flights with rate `sigma[b]` along segments in gas inside
the slab `z0 < z < z1` (where the ray misses, hits a non-`Optic` material, or
hits an `Optic` material from a side with refractive index `1`). Both are
opaque to shadow rays and require at least one `picture`, `cap`, or `surface`
in the file.

Example of a single lens (using a placeholder 40-value index table):

```text
index air   1.0 1.0 ... # 40 values
index glass 1.5 1.5 ... # 40 values
surface front air glass
cap front 0 0 99 100 0 0 -1 12
cap front 0 0 -99 100 0 0 1 12
```

By default light is treated as unpolarised; set `CS184_POLARIZATION=1` to
carry polarization along each path. Interference between separate paths
and diffraction are not traced. Lengths are world units (millimetres for
typical optical prescriptions).

`tools/housing_air.py` works out what the gas and water inside a sealed barrel
do. Humid air, dry air and nitrogen differ by about 1e-5 in index, which moves
the focus by about 0.01 dioptres, so gas is ray traced in double precision and
left out of the renderer. When the housing cools below the dew point, droplets
on the inner glass become a `haze`, and droplets floating in the gas a `mist`.
Neither needs ray marching. A mist that varies from place to place would need it,
or delta tracking, and is not supported. Verify with the `scatter` and `housing`
groups of `tests/optics.py` and make the pictures with
`python tests/comparison/housing_air.py EXE OUT_DIR [gas view mist cooling]`.

A Porro prism version of the same 8x25 barrel lives in `tools/porro.py`,
reusing the objective and eyepiece of `tools/binocular.py` with a pair of
45-90-45 prisms whose glass path (`8a`) matches the roof prism pair and whose
bare legs rely on total internal reflection instead of a silvered face or a
roof phase coating. Verify it with the `porro` group of `tests/optics.py` and
render the comparison figures with
`python tests/comparison/porro_prism.py EXE OUT_DIR [layout view pupil light ...]`.

An Abbe-Koenig roof prism version lives in `tools/abbe_koenig.py`, with the same
lenses moved back to keep the focus. All four of its reflections are total, and
`PHASE` is a phase coating fitted for its roof angle (52.2 degrees).

Interchangeable eyepieces (`CLASSIC`, `CONTROL`, and field-flattened `FLAT`)
live in `tools/binocular.py` as `Eyepiece` namedtuples passed to
`barrel(..., eyepiece=...)`, `binocular_scene.write(..., eyepiece=...)`, and
`porro.write(..., eyepiece=...)`, defaulting to `CLASSIC` with byte-identical
scene output. Bulk glass absorption (`Lossy`, SCHOTT 2017-01-20b extinction
tables), the broadband AR recipe (`BROADBAND`), and the 80-layer dielectric
mirror stack (`DIELECTRIC`, calculated only) live in `tools/transmission.py`;
`binocular.index` also includes Rakic 1995 `aluminium`, and
`binocular_scene.prism_pair` rejects `mirror_layers` because the renderer caps
per-surface stacks at 8 layers. Check with the `flat` and `losses` groups of
`tests/optics.py`, and generate figures with
`python tests/comparison/flat_field.py EXE OUT_DIR [curves view]` and
`python tests/comparison/transmission.py EXE OUT_DIR`.

An air-spaced low-dispersion objective (`ED_OBJECTIVE`, Schott N-FK51A and
N-KZFS2) and matching eyepiece (`FLAT_ED`) live in `tools/binocular.py`, with
extinction tables in `tools/transmission.py`. `barrel`, `transmission`,
`binocular_scene.write`, and `porro.write` accept `objective=` defaulting to
`OBJECTIVE`. Check with the `ed` and `colour` groups of `tests/optics.py`, and
generate the figures and table with
`python tests/comparison/fringing.py EXE OUT_DIR [curves distortion branches grid table]`.

`python tests/comparison/lantern.py EXE OUT_DIR [scene views page]` renders a dark glossy
lantern in low sun to a float picture (`CS184_HDR_OUTPUT`), then looks at it through both
objectives, and once with the picture clipped at white first. The sun is a COLLADA
directional light, because rough materials do not sample `CS184_SUN`. `CS184_ROW=n` renders
one view, and `page` redraws the figures without the GPU. Finished renders in `OUT_DIR/data`
are kept, so delete them after changing the scene.

## Polarized light

Set `CS184_POLARIZATION=1` with the spectral CUDA renderer to carry
polarization along each path (Stokes vector in the camera-to-light adjoint
form). When unset, empty or `0`, renders are unchanged.

| Environment variable | Default | Accepted values | Meaning |
|---|---|---|---|
| `CS184_POLARIZATION` | unset (`0`, off) | `0` or `1` | Enable polarized light transport (spectral CUDA only; incompatible with `CS184_CHECK_ROUGH`) |
| `CS184_POLARIZER` | unset (off) | degrees in `[0, 180)` | Linear polarizer in front of the camera, angle measured from camera right towards camera up |
| `CS184_SKY_POLARIZATION` | unset (off) | number in `(0, 1]` | Rayleigh sky polarization with peak degree at 90 degrees from the sun; requires `CS184_SUN` |
| `CS184_LIGHT_POLARIZER` | unset (off) | nonzero `x,y,z` | Ideal linear polarizing sheet over the environment along the normalized axis; cannot be combined with `CS184_SKY_POLARIZATION` |

The last three settings require `CS184_POLARIZATION=1`.

What is modelled: thin films, glass, multilayer coatings, metals, rough
microfacet surfaces, and prisms (including total internal reflection phase
shifts). What is not: lamps, sun and clouds are treated as unpolarized or as
sky, diffuse surfaces depolarize fully, interference between separate paths
(the split star of a roof prism without phase coating) is not traced, and the
CPU renderer is unsupported. The sky setting treats everything above the
horizon as clear sky, including clouds and trees in the picture.

Verify with `python tests/polarization.py EXE [--base OLD_EXE]`. Generate the
comparison pictures with
`python tests/comparison/polarization.py EXE FILM.npy OUT_DIR`.
