"""Render examples of the rough thin film materials.

Run from the checkout root: python tests/comparison/rough_gallery.py EXE OUT_DIR [samples]
"""
import os
from pathlib import Path
import re
import subprocess
import sys

exe, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
spp = sys.argv[3] if len(sys.argv) > 3 else "4000"
out.mkdir(parents=True, exist_ok=True)
sky = Path(__file__).resolve().parents[2] / "dae/sky"


def film(alpha, nm, layer, under="", swing=0):
    return (f"<rough_film><alpha>{alpha}</alpha><thickness_nm>{nm}</thickness_nm>"
            f"<thickness_swing_nm>{swing}</thickness_swing_nm>{layer}{under}</rough_film>")


soap, glass = "<film_ior>1.33</film_ior>", "<substrate_ior>1.5</substrate_ior>"
gold, silver = ("<film_metal>%s</film_metal>" % m for m in ("gold", "silver"))
tint = film(.2, 20, "<film_ior>2.4</film_ior>", "<substrate_metal>titanium</substrate_metal>", 90)
# Back row: films. Front row: metals.
spheres = [
    film(.01, 200, soap, swing=500), film(.12, 200, soap, swing=500), film(.35, 200, soap, swing=500),
    film(.12, 350, "<film_ior>2.2</film_ior>", glass),
    film(.12, 20, gold), film(.12, 15, silver, glass), tint,
    film(.3, 0, soap, "<substrate_metal>gold</substrate_metal>"),
]


def gallery():
    text = (sky / "CBspheres_microfacet_al_ag.dae").read_text()
    effect = re.search(r'    <effect id="microfacet-effect">.*?</effect>\n', text, re.S).group()
    material = re.search(r'    <material id="lambertian".*?</material>\n', text, re.S).group()
    node = re.search(r'      <node id="Sphere2".*?</node>\n', text, re.S).group()
    effects = materials = nodes = ""
    for i, m in enumerate(spheres):
        effects += re.sub(r"<microfacet>.*?</microfacet>", m, effect, flags=re.S).replace("microfacet-effect", f"g{i}-effect")
        materials += re.sub(r'url="#[^"]*"', f'url="#g{i}-effect"', material).replace("lambertian", f"g{i}")
        x, z, y = .69 - .46 * (i % 4), .98 if i < 4 else .3, .3 if i < 4 else -.25
        n = re.sub(r"(<matrix[^>]*>)[^<]*", rf"\g<1>1 0 0 {x} 0 1 0 {y} 0 0 1 {z} 0 0 0 1", node)
        nodes += n.replace("Sphere2", f"G{i}").replace("lambertian", f"g{i}")
    text = re.sub(r'      <node id="Sphere[12]".*?</node>\n', "", text, flags=re.S)
    text = text.replace("<radius>.3</radius>", "<radius>.2</radius>")
    text = text.replace("  </library_effects>", effects + "  </library_effects>")
    text = text.replace("  </library_materials>", materials + "  </library_materials>")
    return text.replace('      <node id="Camera"', nodes + '      <node id="Camera"', 1)


def mesh(name, material):
    text = (sky / name).read_text()
    text, n = re.subn(r"<microfacet>.*?</microfacet>", material, text, flags=re.S)
    assert n == 1, name
    return text


def render(name, text, width, height, camera=None):
    scene = out / f"{name}.dae"
    scene.write_text(text)
    env = {k: v for k, v in os.environ.items() if not k.startswith("CS184_") or k == "CS184_NVRTC"}
    env["CS184_RENDERER"] = "spectral"
    cam = []
    if camera:
        (out / f"{name}.cam").write_text(camera)
        cam = ["-c", (out / f"{name}.cam").as_posix()]
    log = subprocess.run([str(exe), "-s", spp, "-a", spp, "0", "-l", "1", "-m", "12", "-r", str(width), str(height), *cam,
                          "-f", (out / f"{name}.png").as_posix(), scene.as_posix()],
                         env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert log.returncode == 0 and "ms tracing" in log.stdout, log.stdout
    print(name, [s for s in log.stdout.splitlines() if "ms tracing" in s][0])


def front(fov_x, fov_y, target, distance, w, h):
    return (f"{fov_x} {fov_y} {w / h} 0.01 100\n0 {target} {distance} 0 {target} 0\n1.5707963 0 {distance} 0.01 100\n"
            f"1 0 0 0 1 0 0 0 1\n{w} {h} 837.3\n{distance} 0\n")


view = front(36.2, 27.6, .68, 3.2, 960, 720)
render("gallery", gallery(), 960, 720, view)
render("dragon-heat-tint", mesh("CBdragon_microfacet_au.dae", tint), 960, 720, view)
render("lucy-gold-leaf", mesh("CBlucy_hg.dae", film(.12, 20, gold)), 960, 720, view)
