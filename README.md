# Spectral Pathtracer for Thin Films and Optical Instruments

A path tracer that follows light one wavelength at a time on an NVIDIA GPU. It is used
for two things:

- **[Thin films](#thin-films):** soap bubbles that flow, wobble and burst, petrol on
  water, and coated glass and metal.
- **[Optical instruments](#optical-instruments):** binoculars traced through every lens,
  prism and coating, with an [interactive demo](#binoculars-and-the-interactive-demo).

It grew out of a four-person final project for CS 184 at UC Berkeley, which ended with soap
bubbles drawn in RGB on the CPU, with Perlin noise for the film thickness. Everything after
that is independent work by [sigmundr6](https://github.com/sigmundr6): the GPU and spectral
renderer, the film and burst simulation, and the optical instruments. The base CPU renderer
was [Scotty3D](https://github.com/cmu462/Scotty3D), from Carnegie Mellon University, in the
version adapted for CS 184.

**This is a partial copy.** Coursework code is left out, so the renderer cannot be built from
here. The binocular program, the film flow solver, the browser demo and the Blender add-on
work. See [what is left out](#what-is-left-out).

| Thin films | |
|---|---|
| ![Lucy statue made of soap film](results/final/lucy-soap-film.png) | ![Bubble in sunlight](results/final/sunlit-bubble.png) |
| ![Petrol on a puddle](results/final/petrol-puddle.png) | ![Rough films and metals](results/final/rough-films-and-metals.png) |

| Optical instruments | |
|---|---|
| ![View through roof and Porro prism binoculars, with and without coatings](results/final/porro-view.png) | ![Lenses with no coating, one layer and four layers](results/final/antireflective-lenses.png) |

More pictures and animations are in [results](results/README.md).

## The renderer

It traces 40 wavelengths from 385 to 775 nm, in CUDA, and has an RGB mode. Scenes can be lit by lamps, sky maps and a sun disc, and
saved in HDR. Spectral mode can also follow the polarisation of light, shown below for
[bubbles](#bubbles-in-polarised-light) and [prisms](#a-roof-prism-between-crossed-polarisers).
This is off by default. Turn it on with:

```powershell
$env:CS184_POLARIZATION = "1"
```

## Thin films

- **Soap film simulation.** Drainage, swirling flow, evaporation and vortices on a
  sphere, small wobbles, and large deformation of a triangle mesh.
- **Bursting.** A hole opens at a chosen spot, the rim collects liquid and sheds
  droplets, and the bubble recoils against the air. Several bubbles can burst in one
  scene, each at its own time.
- **Films on any closed shape**, such as the Lucy statue.
- **Sunlit animations.** A film flow solver fast enough for 10-second animations.
- **More materials.** Rough thin films, semi-transparent and heat-tinted metals, and
  petrol on water.

### Bubbles in polarised light

![The sunlit bubble without polarisation, with it, and through a polarising filter turned two ways](results/final/polarization-bubble.png)

A slanted film reflects light polarised one way more strongly than the other. Without the
polarisation mode, the renderer averages the two at every surface. That is exact for one
reflection of ordinary light, but not for several in a row. For a film 150 to 500 nm thick
seen at 55 degrees, the reflection from the back wall comes out 13 to 29% too bright.

In a whole picture the change is small. The outer part of this bubble gets about 2% darker,
or about 5% when the blue sky is polarised as well. A polarising filter in front of the
camera makes it obvious: dark patches appear where the film reflects mostly the light that
the filter blocks.

Lamps and the sun count as unpolarised, and the polarised sky also covers any clouds and
trees above the horizon. The filter and sky settings are in the
[reference](docs/REFERENCE.md#polarized-light), and the pictures come from
[polarization.py](tests/comparison/polarization.py).

## Optical instruments

The renderer traces exact lens surfaces, prisms and their coatings. The main subject is
an 8x25 binocular. Most comparisons below use one barrel with Schmidt-Pechan roof prisms
and one with Porro prisms. Both have the same lenses, so differences come from the
prisms. [Eight complete pairs](#binoculars-and-the-interactive-demo) are also modelled,
and a test shows [what nitrogen filling does](#nitrogen-filling-and-fog).

| Topic | What it shows | Pictures |
|---|---|---|
| **Roof and Porro prisms** | Both turn the image upright. Porro prisms work by total internal reflection and need no mirror. The Schmidt-Pechan roof prism needs one mirrored face. | [Roof layout](results/final/binocular-layout.png), [Porro layout](results/final/porro-layout.png), [views](results/final/porro-view.png) |
| **Antireflective coatings** | Up to eight thin layers on glass. A four-layer design reflects green straight on and wine red when tilted. | [Lenses](results/final/antireflective-lenses.png), [tint chart](results/final/antireflective-tint-chart.png) |
| **Phase coating** | The two halves of a roof prism put light out of step, which blurs fine detail. A coating on the roof faces corrects most of it. | [Test chart](results/final/binocular-chart.png), [star](results/final/binocular-point.png) |
| **Light transmission** | From 400 to 700 nm the Porro barrel passes 55% of the light uncoated, 85% with one layer and 92% with four. With four layers, a Schmidt-Pechan roof prism passes 90% with a silver mirror and 80% with aluminium. An Abbe-Koenig roof prism needs no mirror and passes 92.4%. | [Coatings](results/final/transmission-coatings.png), [prisms](results/final/transmission-prisms.png), [table](results/final/transmission.csv) |
| **Field flattener** | An extra lens group in the eyepiece keeps the edge of the view sharper and grid lines straighter, but adds some colour fringing. | [View](results/final/flat-field-view.png), [curves](results/final/flat-field-curves.png) |
| **Purple fringing** | A low-dispersion objective removes most of the purple edge in the centre of the view. Some colour remains towards the edge. | [Twigs against the sky](results/final/fringing-branches.png), [curves](results/final/fringing-colour.png) |
| **Pincushion** | How much straight lines bend towards the edge, for three eyepieces. | [Grid](results/final/pincushion-grid.png), [curves](results/final/pincushion-curves.png) |
| **Exit pupil and stray light** | With BK7 glass in the Porro prisms, part of the exit pupil goes dim towards the edge of the view. With BaK4 it stays bright. Blackened grooves in the prisms block much of the stray light, but one bright patch remains. | [Exit pupil](results/final/porro-exit-pupil.png), [stray light](results/final/porro-stray-light.png) |
| **Nitrogen filling** | Dry nitrogen keeps the inside from fogging in the cold. The gas itself makes no visible difference to the view. | [Cooling animation](results/final/housing-cooling.gif), [views](results/final/housing-view.png), [table](results/final/housing-air.csv) |

Phase coating and light transmission are calculated beside the renderer, for the centre
of the view. The lens shapes were fitted for this project and are not a
manufacturer's design.

### Purple fringing on a sunlit lantern

![A dark glossy lantern in low sun, seen directly and through a standard and a low-dispersion objective](results/final/lantern.png)

This is a hard case for a lens. The low sun hits one side of a dark, glossy lantern, and at
the measured edge that side is about 1,500 times brighter than the shaded side beside it. The
standard objective draws a purple line along the edge. The low-dispersion objective removes it
in the centre of the view. Away from the centre, both still show thin coloured edges, weaker
with low dispersion.

![The same edge with full brightness kept, and with brightness clipped before the lens](results/final/lantern-hdr.png)

The scene needs HDR light. The purple is a faint blur of a very bright surface, so it nearly
disappears if the brightness is cut off at white before the lens, as in an ordinary photo.
With full brightness, the ratio of violet to green light beside the edge peaks at 112 times
that of the shaded metal, against 6 times when clipped first. The renderer keeps full
brightness until it writes the final image.

See also the [exposures](results/final/lantern-exposures.png) and the
[measured edge](results/final/lantern-profile.png). The pictures come from
[lantern.py](tests/comparison/lantern.py). They leave out the eye's own colour error, and a
small pupil in bright sun would shrink the fringe.

### A roof prism between crossed polarisers

![A bare roof prism in plain light and between crossed polarisers, with and without a phase coating](results/final/polarization-prism.png)

In plain light the prism looks the same with and without its phase coating. Between two
crossed polarising filters, the uncoated prism is bright and the coated one nearly black in
the middle, because the coating keeps the light's polarisation almost unchanged. The
renderer traces this directly with the polarisation mode on.

Ordinary views through binoculars do not need the mode. With coated lenses, the light
passed changes by less than 0.02%. The blur that a missing phase coating causes is
interference between the two halves of the prism. The mode does not include that, so it is
still calculated beside the renderer.

### Nitrogen filling and fog

![A barrel with humid air fogs as it cools, one with dry nitrogen stays clear](results/final/housing-cooling.gif)

The same Porro barrel is closed at 20 °C, once with air at 60% humidity and once with dry
nitrogen, and then cooled. At 20 °C the two views look the same: the focus differs by less
than 0.01 dioptres. Below about 12 °C, water from the humid air condenses on the inner
glass and fogs the view. The nitrogen stays clear because it is dry, not because it is
nitrogen. Equally dry air would do the same.

How bad the fog gets depends on where the water lands, which is assumed. At 5 °C, 61% of
the light still passes straight through if the water spreads over every inner surface,
and 3% if it all lands on the two outer lenses. The animation shows that worst case. The
size and number of droplets, the amount of gas and the nitrogen's dew point (-40 °C) are
also assumed. The fog is drawn as a thin scattering layer on the glass, and an even mist in the
gas can be added too. Neither needs ray marching. The pictures come from
[housing_air.py](tests/comparison/housing_air.py).

### Binoculars and the interactive demo

[![Binocular collimation demo](demo/binoculars/preview.png)](demo/binoculars/index.html)

Beyond single barrels, complete pairs can be built on a hinge, edited in Blender and
lined up so both eyes see the same picture. There are four prism types, each in
8x25 and 8x40: Porro, reverse Porro, and Schmidt-Pechan and Abbe-Koenig roof prisms.

| Prism | Light passed | Length, 8x25 | Length, 8x40 | Mirror | Phase coating |
|---|---:|---:|---:|---|---|
| Porro | 91.9% | 117 mm | 188 mm | None | Not needed |
| Reverse Porro | 91.9% | 117 mm | 207 mm | None | Not needed |
| Schmidt-Pechan | 89.9% with silver | 149 mm | 239 mm | One face | Needed |
| Abbe-Koenig | 92.4% | 192 mm | 308 mm | None | Needed |

Light passed is calculated for the centre of the view in the 8x25, averaged from 400 to
700 nm, with four-layer coatings and the eyepiece without a flattener. The pairs include
the flattener, which takes about another 1%. The 8x40 passes a little less, because its
glass is thicker. Length is that of the whole model.

The Schmidt-Pechan makes a shorter barrel than the Abbe-Koenig, but it needs a mirrored
face. In the Abbe-Koenig every reflection is total, so it passes slightly more light.

A reverse Porro has its objectives closer together than its eyepieces. Two 40 mm
objectives do not fit side by side between the eyes, so on the 8x40 they sit above the
eyepieces, 56 mm apart. Its prisms are also a sixth smaller, which dims the edge of the
view by about 8%.

**Try the demo.** Download or clone this repository and open
`demo/binoculars/index.html` in a browser. There is nothing to build. It needs an
internet connection, because it loads its 3D library and fonts from the web. GitHub
shows the page's code and does not run it.

Turn any of the eight models around, follow the light through the glass and change
the eye spacing. Then knock a barrel, prism or objective out of line, compare what
each eye sees, and press **Collimate**. The demo covers the hinged layout in green
light only and leaves out blur, colour fringing and brightness.

**Collimation.** This means making both barrels point the same way, so the eyes see one
image and not two. The program `optics_assemble` builds the pair, traces rays through
every glass surface and tilts each barrel until its light leaves parallel to the
hinge. The images then stay together at every eye spacing from 60 to 75 mm.

**Errors inside a barrel.** The second prism can be turned or tilted and the objective
shifted. Tilting the barrel brings the images back together, but it cannot level an
image that leans. A Porro prism turned by 10 arcminutes leans the image by 20. The
same turn of the Schmidt-Pechan's second prism leans it by about 3. Only setting the
prism straight fixes that. The Abbe-Koenig is one solid block, and turning it does not
lean the image at all.

**Blender add-on.** It edits the same models in Blender 4.5: lenses, glass, prisms,
housing, eye spacing and alignment errors. It shows the light paths and the results
of collimation, and exports scenes for the renderer. Build the program, zip the add-on
and install the ZIP as described in [docs/ASSEMBLY.md](docs/ASSEMBLY.md). The add-on
and program must come from the same version.

```powershell
cmake --build build --config Release --target optics_assemble
./build/Release/optics_assemble.exe --design porro --pair --hinge --ipd 64 --yaw-arcmin 3 --collimate --out pair.optics
```

Left and right are the viewer's own sides. The first command needs the `build` folder
from [Build and run](#build-and-run).

## How it works

**Colour from thickness.** Light reflects off both faces of a film. The two
reflections add up or cancel depending on the film's thickness, the angle and the
wavelength. The renderer evaluates the Fresnel equations with this interference and
decides at random, in proportion, whether a ray reflects or passes through. Each
sample follows one wavelength. The 40 results are combined into a colour at the end,
so narrow interference bands survive that three RGB values would blur.

**Light transport.** Paths bounce through the scene until they leave it or are ended
at random. Matte surfaces also send shadow rays to the lamps. Shadow rays pass
through smooth films and pick up their colour.

**The film.** Thickness and surfactant (the soap at the surface) live on a grid over
the bubble. Gravity, surface tension and differences in surfactant move the liquid.
Thickness then feeds straight into the colour calculation.

**The burst.** The hole's edge moves at the Taylor-Culick speed, which follows from
surface tension and thickness. Liquid from the vanished film collects in the rim and
droplets. Momentum is tracked for film, rim, droplets and nearby air, and that gives
the recoil.

**Optical instruments.** Every lens is an exact piece of a sphere, not a mesh of
triangles. At each surface the ray refracts or reflects by the same Fresnel equations,
including any coating layers.

**On the GPU.** The program loads the scene, runs the film simulation, builds a
search tree over the geometry and sends it all to the GPU. The GPU code is compiled
the first time it is needed and stored for later runs.

## Speed

Measured on one PC: Ryzen 7 9800X3D (8 cores, 16 threads) and GeForce RTX 5080. The
baseline is the original CPU renderer, using all 16 threads. All builds rendered the same view at 480x360 in RGB with the same
number of samples and light bounces.

Rendering time, without loading and saving:

| Scene | Samples per pixel | Original CPU | First GPU version | Now | Now against CPU |
|---|---:|---:|---:|---:|---:|
| Four bubbles (spheres) | 1024 | 32.4 s | 1.06 s | 0.37 s | **88x** |
| Bunny (28,000 triangles) | 128 | 7.29 s | 0.57 s | 0.068 s | **107x** |
| Dragon (100,000 triangles) | 512 | 39.4 s | 4.40 s | 0.26 s | **152x** |

Whole run, from starting the program to the saved image:

| Scene | Samples per pixel | Original CPU | First GPU version | Now | Now against CPU |
|---|---:|---:|---:|---:|---:|
| Four bubbles | 1024 | 32.5 s | 1.99 s | 0.57 s | **57x** |
| Bunny | 128 | 7.6 s | 1.75 s | 0.52 s | **15x** |
| Dragon | 512 | 40.4 s | 6.29 s | 1.51 s | **27x** |

The whole-run gain is smaller because starting up, reading the scene file and
building the tree still take a fixed time on the CPU. Short renders gain least: four
bubbles at 128 samples go from 4.1 s to 0.23 s, or 18x.

Is the comparison fair?

- The bunny and dragon images match in average brightness to within 0.01 of 255.
- The bubble images do not match exactly. Two lighting errors behind films have been
  fixed since the original, so its image is about 3% brighter on average.
- The CPU calculates in double precision and the GPU in single precision.
- Spectral mode costs the same as RGB on the GPU: 0.35 s for four bubbles at 1040
  samples. The original CPU renderer has no spectral mode to compare with.
- The original was built with the same compiler and optimisation settings, without
  changing its code.

### Where the speedup comes from

**1. Moving from CPU to GPU: 9 to 31x.** Every pixel can be traced on its own, and the
GPU traces many thousands at once where the CPU runs 16 threads. Single precision and
one compact program, in place of double precision and a tree of C++ objects, also
suit the GPU. We measured only the total here, not each part. Spheres gained
31x, but large meshes only 9 to 13x, because searching the geometry was still slow.

**2. Better GPU code: a further 3x for spheres and 8 to 17x for meshes.** These steps
were measured one after another on a bursting bubble (512x512, 800 samples,
spectral):

| Step | Rendering time | Gain from this step |
|---|---:|---:|
| Before | 2.32 s | |
| Give the GPU all 262,144 pixels at once, not 32,768 | 1.10 s | 2.1x |
| Search tree that splits by surface area, with at most 4 triangles per group | 0.50 s | 2.2x |
| Test both child boxes together and visit the nearer first | 0.20 s | 2.5x |
| Trace pixels in small tiles, so neighbouring rays do similar work | 0.16 s | 1.2x |

Together that is 14x. These figures come from the prototype in which the changes
were tried out one by one. The finished version takes 0.19 s on the same frame.

**3. Reusing compiled GPU code: about 0.9 s off each run.** The first GPU version
compiled its code again for every image. For a typical frame of a bursting bubble
(384x384, 800 samples), the last two groups together cut the whole run from 2.52 s to
0.42 s, or 6x.

More timings are in
[where the time goes](LIMITATIONS.md#where-the-time-goes).

## Limitations

The full list, with how to check each one, is in [LIMITATIONS.md](LIMITATIONS.md).
The main ones:

- **Not calibrated.** The physics is checked against theory and for conservation, not
  against measured bubbles. Compared with one high-speed video, the recoil is close
  early in the burst but too large late: 11% of the radius against about 4%.
- **The burst is simplified.** The hole's speed is set by a formula. The film ahead of
  the rim stays still, the air is a simple added mass and drag, and bubbles do not
  affect each other. Droplets do not splash.
- **Polarisation is optional and diffraction is missing.** Unless
  `CS184_POLARIZATION=1` is set, light reflected from the back wall of a bubble is up to
  about 30% too bright. The blur that a phase coating removes from binoculars is
  calculated separately, for the centre of the view only.
- **Binocular alignment is idealised.** The hinge is rigid and has no play, and the
  measurement uses four rays per barrel in green light. The numbers are not
  manufacturing tolerances.
- **Fog in a barrel rests on assumptions.** The amount of water follows from the sealed
  gas, but where it lands and the droplets' size and number are assumed. Frost, leaks and
  drying out are left out.
- **Rough materials lose energy.** Light that would bounce twice between facets is
  dropped, so very rough metals look too dark.
- **A lamp formula from the original is still off.** Matte surfaces weight area lamps
  by one factor of distance too much, so brightness falls off wrongly with distance.
- **Some shapes are art.** Nothing would hold a real soap film in the shape of Lucy,
  and the petrol's outline is a drawn pattern.
- **Tested on one PC only.** Windows 11, Visual Studio 2022 and an RTX 5080.

## Build and run

You need CMake and a C++17 compiler. The tests also need Python with NumPy.

```
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

This builds `optics_assemble`, which models and lines up binoculars, and `film_swirl`, the
film flow solver. With Visual Studio they are in `build/Release`, otherwise in `build`.
Check them with:

```
python tests/assembly.py build/optics_assemble
python tests/pair.py build/optics_assemble
python tests/film_swirl.py build/film_swirl
```

The [demo](demo/binoculars/index.html) needs no build. The Blender add-on is described in
[docs/ASSEMBLY.md](docs/ASSEMBLY.md).

## What is left out

The renderer began as coursework, and the course asks students not to publish their code.
These parts are therefore missing:

- The CPU renderer, scene loader, viewer and support library, which are Scotty3D-based course
  starter code and solutions to it.
- The course's scene files.
- The search tree builder, and the parts of [trace.cu](src/cuda/trace.cu) that do the same
  job as an assignment: ray intersection, tree traversal, light sampling, basic materials,
  path termination, camera rays and adaptive sampling. Each gap is marked `Withheld`.
- The Perlin noise for film thickness, which came from the team's project.

What remains of the GPU renderer is thin films, rough layered materials, polarisation, lens
surfaces, fog, and the loop that spreads samples over wavelengths. It is there to read and
does not compile. The documents still describe the full version, including its commands and
settings.

If you are taking a graphics course, follow its rules on outside code.

## Credits

The original CPU bubble renderer, up to the Perlin noise film, was a CS 184 final project by a
team of four. It was built on
[Scotty3D](https://github.com/cmu462/Scotty3D), the graphics teaching software from Carnegie
Mellon University, as adapted by UC Berkeley for CS 184.
Two things here still come from the team's project:

- [original.cset](tests/comparison/original.cset) is one frame of the team's camera move.
- [01-cpu-four-bubbles.gif](results/intermediate/01-cpu-four-bubbles.gif) shows the CPU renderer's output.

Everything else was made afterwards by sigmundr6.

The Lucy, dragon and bunny models in the pictures are from the
[Stanford 3D Scanning Repository](https://graphics.stanford.edu/data/3Dscanrep/).
The sources of the optical constants are listed in the `tests/generate_*.py` scripts.

## Where things are

| Path | Contents |
|---|---|
| [docs/REFERENCE.md](docs/REFERENCE.md) | Every setting, scene format and mode |
| [docs/ASSEMBLY.md](docs/ASSEMBLY.md) | Binocular models, collimation, the command line and the Blender add-on |
| [demo/binoculars](demo/binoculars/index.html) | Interactive collimation demo; open `index.html` in a browser |
| [blender/binocular_optics](blender/binocular_optics) | Blender add-on for the binoculars |
| [LIMITATIONS.md](LIMITATIONS.md) | Known limits, accuracy studies, troubleshooting |
| [ROADMAP.md](ROADMAP.md) | Milestones |
| [results](results/README.md) | Final and intermediate renders |
| [src/cuda](src/cuda) | GPU renderer, partly withheld |
| [src/film](src/film) | Film and burst simulation |
| [src/optics](src/optics) | Binocular models, ray tracing and collimation |
| [tools](tools) | Film flow solver, sky, and the design of lenses, prisms and coatings |
| [tests](tests) | Tests, and scripts that make the renders in [tests/comparison](tests/comparison). Those that call `pathtracer.exe` need the full version |

## License

The independent work is under the [MIT License](LICENSE). The two items from the team's
project listed under [Credits](#credits) are not covered by it. Third-party material keeps its
own terms:
the scanned models shown in the pictures, the
[Cornell Box measurements](https://bowers.cornell.edu/computer-graphics/data) in
`tests/comparison`, and the libraries and fonts that the demo loads from the web.
