# Milestones

> This public copy leaves out the CPU renderer, the course scene files and parts of the GPU
> renderer. Commands that use `pathtracer.exe` need the full version. See the
> [README](README.md#what-is-left-out).

Track outstanding assumptions, runtime limits and regression checks in the [limitations register](LIMITATIONS.md).

Work on one milestone at a time. Keep the Perlin and overdamped CUDA modes as baselines.

1. [x] **Inertial transport on fixed spheres.** Evolve tangential momentum, liquid and surfactant. Check equilibrium, rotation across cube seams, viscous decay, gravity, conservation and grid refinement. Render the original and studio scenes.
2. [x] **Vortices and external forcing.** Add localized vortices and air shear. Measure circulation, vortex drift and decay against a controlled reference. Initial circulation converges under refinement. Decay still shows grid-dependent damping.
3. [x] **Small shape changes.** Couple radial displacement to surface tension and gas pressure. Check rest radius, enclosed volume and oscillation frequencies. Update ray intersections and normals.
4. [x] **Large deformation.** Evolve a closed triangle mesh with conservative field transfer. Check volume, film mass and surfactant during remeshing. The grid-to-mesh transfer is one-way.
5. [x] **Rupture and rim motion.** Introduce a seeded puncture and track a moving boundary. Check hole expansion against Taylor–Culick speed and account for rim mass.
6. [x] **Droplets.** Model partial rim shedding, ballistic particle transport and rendering. Track liquid and surfactant in the film, rim and droplets together.
6b. [x] **Bubble recoil.** Conserve liquid linear momentum and center-of-mass motion during rupture, including the rim and airborne droplets. Air forces and rotation remain outside the model.
6c. [x] **Ambient air loading.** Compare added mass, quadratic drag and their combined effect on rupture recoil. The coefficients remain uncalibrated against footage.
6d. [x] **Pressure discharge.** Test the signed effect of a transient reservoir pressure on recoil. Gas flow and acoustic propagation remain unresolved.
6e. [x] **Droplet drag and breakdown stop.** Slow detached drops with optional still-air drag. Reject deformed meshes that have broken down.
6f. [x] **Venting limits.** Refine the mesh around the puncture, which cuts the 0.1 ms impulse error from 15.0% to 1.0% at level 4. Estimate gas inertia and flow-solver cost. A Navier–Stokes solver is not planned. See the [study](LIMITATIONS.md#venting-study-and-flow-solver-decision).
6g. [x] **Mesh breakdown fix.** Keep only normal film motion, move liquid correctly when the mesh is smoothed, and remesh on a fixed physical schedule. The default 0.1 s run ends with its thickest spot at 1.6 times the mean.
7a. [x] **Convergence studies.** Measure mesh, time-step, film-grid and sampling error, and compare it with the uncertain inputs. The [largest error found](LIMITATIONS.md#convergence-study) was the added-mass coefficient, not resolution.
7b. [x] **Opening-dependent added mass.** Include the air inside the bubble and follow the hole as it opens. Air-loaded recoil at 1.8 ms falls about fourfold.
7c. [x] **Footage comparison.** Compare recoil and opening rate with an 18,000 fps burst and published measurements. The corrected air model [fits best](LIMITATIONS.md#comparison-with-real-bursts). Late recoil remains too large.
7d. [x] **Profiling.** Time each stage and record the [accuracy and runtime trade-offs](LIMITATIONS.md#where-the-time-goes).
7. [x] **Validation and performance.** Covered by 7a to 7d.
8. [x] **GPU optimization.** Reuse the compiled shader between images and trace mesh bubbles [8 to 16 times faster](LIMITATIONS.md#where-the-time-goes), with images unchanged apart from rounding.
9. [x] **Several bubbles popping.** Give each bubble its own rupture spot and start time and let pops finish. Render the four-bubble Cornell box as animations. The last drops fall and land on the floor.
10. [x] **Rough thin films and metals.** One analytic microfacet model for rough films, coated glass, semi-transparent metal and rough or tinted metals, with absorption. Replaces the microfacet stubs. See [the material](docs/REFERENCE.md#rough-thin-films-and-metals) and [its limits](LIMITATIONS.md#rendering).
11. [x] **Petrol on water.** Wavelength-dependent petrol and water indices and a spill-shaped film, using the same layered model. Checked against a separate matrix method and against theory pixel by pixel. See `tests/comparison/petrol_puddle.py`.
12. [x] **Antireflective coatings.** Up to eight thin layers on glass, with measured or catalogue indices. A four-layer design reflects green straight on and wine red when tilted. Checked against a separate matrix method and against rendered spectra at two angles. See `tests/comparison/ar_coating.py`.
13. [x] **Films on any closed shape.** Drainage and rupture on a closed mesh such as the Lucy statue. See `tests/surface.py`.
14. [x] **Sunlit bubble.** Sun disc, HDR output and a fast swirling flow solver for longer animations. See `tests/sunlight.py` and `tests/film_swirl.py`.
15. [x] **Optical instruments.** Exact lens surfaces, coated prisms and a roof prism binocular with and without phase coating. See `tests/optics.py`.
16. [x] **One version.** Combine all branches, and check environment lighting on the CPU against the GPU.
17. [x] **Porro prisms, field flattening and transmission.** A Porro barrel with the roof barrel's lenses, a flattened eyepiece, and transmission curves with glass absorption for several coatings, mirrors and glasses. See `tests/optics.py`.
18. [x] **Purple fringing and pincushion.** Focus error and sideways shift by colour, distortion against field angle, and a low-dispersion objective with a matching flattened eyepiece. See `tests/comparison/fringing.py`.
19. [x] **Fringing at a very bright edge.** A dark glossy lantern in low sun, seen through both objectives at several exposures, and what is lost when the light is clipped before the lens. See `tests/comparison/lantern.py`.
