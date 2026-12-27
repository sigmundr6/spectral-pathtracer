# Results

Selected renders. `final` holds the finished pictures and animations.
`intermediate` follows the work in order, including images with known faults, which
are marked. Scripts are in [tests/comparison](../tests/comparison) unless a path is
given. Everything was rendered on an RTX 5080.

## Final

### Thin films

| File | What it shows | Made with |
|---|---|---|
| [four-bubbles.gif](final/four-bubbles.gif) | The project's original scene and camera move, now spectral | `orbit.py` |
| [four-bubbles-popping.gif](final/four-bubbles-popping.gif) | The four bubbles burst one after another, 200 times slower than real time | `popping_cornell.py` |
| [popping-close-up.gif](final/popping-close-up.gif) | The first of those bursts up close | `popping_cornell.py` |
| [last-drop.gif](final/last-drop.gif) | The liquid left after a burst falls and lands | `popping_cornell.py` |
| [lucy-soap-film.png](final/lucy-soap-film.png), [lucy-burst.gif](final/lucy-burst.gif) | The Lucy statue as a drained soap film, and its burst | Scene from `lucy_scene.py` with dark walls and a brighter lamp |
| [sunlit-bubble.mp4](final/sunlit-bubble.mp4), [still](final/sunlit-bubble.png) | Film colours swirling in direct sunlight | `sunlit_sequence.py` and [film_swirl.cpp](../tools/film_swirl.cpp) |
| [polarization-bubble.png](final/polarization-bubble.png) | The sunlit bubble with and without polarised light, and through a polarising filter | `polarization.py` |
| [rough-films-and-metals.png](final/rough-films-and-metals.png) | Rough soap films, coated glass and metals | `rough_gallery.py` |
| [dragon-heat-tint.png](final/dragon-heat-tint.png) | Titanium coloured by a thin oxide layer | `rough_gallery.py` |
| [lucy-gold-leaf.png](final/lucy-gold-leaf.png) | Lucy in gold leaf thin enough to let light through | `rough_gallery.py` |
| [petrol-puddle.png](final/petrol-puddle.png), [petrol-close.png](final/petrol-close.png) | A petrol film on a puddle | `petrol_puddle.py` |
| [petrol-colour-chart.png](final/petrol-colour-chart.png) | Colour against thickness for petrol on water and for soap | `petrol_puddle.py` |
| [recoil-against-footage.png](final/recoil-against-footage.png) | Simulated recoil against positions read from a high-speed video | `footage_study.py` |

### Optical instruments

| File | What it shows | Made with |
|---|---|---|
| [antireflective-lenses.png](final/antireflective-lenses.png), [.gif](final/antireflective-lenses.gif) | Uncoated, single-layer and four-layer lenses at different angles | `ar_coating.py` with `CS184_ROUGH_SPLIT=0.2` |
| [antireflective-tint-chart.png](final/antireflective-tint-chart.png) | Calculated reflection colour against angle | `ar_coating.py` |
| [binocular-view.png](final/binocular-view.png) | The view through the binocular, with and without coatings | `roof_prism.py` |
| [binocular-chart.png](final/binocular-chart.png), [binocular-point.png](final/binocular-point.png) | A test chart and a star, with and without phase coating | `roof_prism.py` |
| [binocular-layout.png](final/binocular-layout.png) | Lenses, prism and rays in one barrel | `roof_prism.py` |
| [binocular-angles-outside.png](final/binocular-angles-outside.png), [binocular-angles-through.png](final/binocular-angles-through.png) | The bare prism from several angles, including between crossed polarisers | `roof_prism_angles.py` |
| [polarization-prism.png](final/polarization-prism.png) | A bare roof prism between crossed polarisers, path traced, with and without its phase coating | `polarization.py` |
| [porro-view.png](final/porro-view.png), [porro-layout.png](final/porro-layout.png) | A Porro prism barrel with the same lenses, next to the roof prism one, and its layout | `porro_prism.py` |
| [porro-exit-pupil.png](final/porro-exit-pupil.png), [porro-stray-light.png](final/porro-stray-light.png) | Exit pupil with BaK4 and BK7 prisms, and stray light with and without grooves in the prisms | `porro_prism.py` |
| [flat-field-view.png](final/flat-field-view.png), [one colour](final/flat-field-view-green.png), [curves](final/flat-field-curves.png) | Sharpness from centre to edge with and without a field flattener | `flat_field.py` |
| [transmission-coatings.png](final/transmission-coatings.png), [prisms](final/transmission-prisms.png), [flattener](final/transmission-flattener.png), [table](final/transmission.csv) | Light passed from 400 to 700 nm for different coatings, prisms and glasses | `transmission.py` |
| [fringing-branches.png](final/fringing-branches.png), [colour](final/fringing-colour.png) | Purple fringing on twigs against a bright sky with three lens sets, and the colour errors behind it | `fringing.py` |
| [lantern.png](final/lantern.png), [exposures](final/lantern-exposures.png), [HDR](final/lantern-hdr.png), [edge](final/lantern-profile.png) | Purple fringing on a dark glossy lantern in low sun with two objectives, at several exposures, and with the light clipped before the lens | `lantern.py` |
| [pincushion-grid.png](final/pincushion-grid.png), [curves](final/pincushion-curves.png) | A straight grid through three eyepieces, and distortion against field angle | `fringing.py` |
| [Interactive demo](../demo/binoculars/index.html), [preview](../demo/binoculars/preview.png) | Eight binocular pairs: Porro, reverse Porro, Schmidt-Pechan and Abbe-Koenig, each in 8x25 and 8x40. Download the repository and open the page in a browser | [demo/binoculars](../demo/binoculars) |
| [housing-cooling.gif](final/housing-cooling.gif), [views](final/housing-view.png), [table](final/housing-air.csv) | A barrel closed with humid air fogs inside as it cools, one filled with dry nitrogen stays clear. The animation puts all the water on the two outer lenses, the worst case | `housing_air.py` |

## Intermediate

| File | What it shows |
|---|---|
| [01-cpu-four-bubbles.gif](intermediate/01-cpu-four-bubbles.gif) | The CPU renderer in RGB, 128 samples. Grainy, and lamp light behind the bubbles is counted twice |
| [02-first-cuda-prototype.png](intermediate/02-first-cuda-prototype.png) | The first spectral GPU test, a separate program in [experiments/spectral](../experiments/spectral) |
| [03-spectral-transport.png](intermediate/03-spectral-transport.png) | First full spectral render. The bright pool under the bubble is the lamp light counted twice, fixed later |
| [04-film-drainage.gif](intermediate/04-film-drainage.gif) | Liquid draining down a fixed bubble |
| [05-inertial-film.gif](intermediate/05-inertial-film.gif) | The same with inertia, so the film can swing |
| [06-vortices.gif](intermediate/06-vortices.gif) | Swirls added to the film |
| [07-small-wobble.gif](intermediate/07-small-wobble.gif) | Small shape changes |
| [08-rupture.gif](intermediate/08-rupture.gif) | First burst, with a rim |
| [09-droplets.gif](intermediate/09-droplets.gif) | Droplets leaving the rim |
| [10-recoil.gif](intermediate/10-recoil.gif) | Held in place against free to recoil |
| [11-air-and-venting.gif](intermediate/11-air-and-venting.gif) | Effect of the gas escaping through the hole |
| [12-droplet-drag.gif](intermediate/12-droplet-drag.gif) | Effect of air drag on the droplets |
| [13-mesh-breakdown-fix.gif](intermediate/13-mesh-breakdown-fix.gif) | A wobbling bubble whose mesh broke down, before and after the fix |
| [14-air-model-fix.gif](intermediate/14-air-model-fix.gif) | Recoil before and after the air model was corrected |
| [15-speedup-before-after.png](intermediate/15-speedup-before-after.png) | The same frame before and after the GPU speedup |
| [16-coating-noise-before.png](intermediate/16-coating-noise-before.png) | The coated lenses before the grain was reduced |
| [17-sunlit-dark-band.png](intermediate/17-sunlit-dark-band.png) | Trial backgrounds for the sunlit bubble. The dark band is the treeline mirrored in the film, so the final trees are low and hazy |
