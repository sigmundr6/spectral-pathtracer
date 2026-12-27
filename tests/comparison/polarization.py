"""The sunlit bubble and a bare roof prism with and without polarized light.

Run from the checkout root: python tests/comparison/polarization.py EXE FILM.npy OUT_DIR [--size 360] [--samples 3200]
FILM.npy is one film frame from tools/film_swirl.cpp. Writes polarization-bubble.png and polarization-prism.png.
"""
import argparse
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

root = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(root / "tests"), str(root / "tools")]
import binocular as b
import binocular_scene as bs
import scene_files
from develop import develop

ap = argparse.ArgumentParser()
ap.add_argument("exe", type=Path)
ap.add_argument("film", type=Path)
ap.add_argument("out", type=Path)
ap.add_argument("--size", type=int, default=360)
ap.add_argument("--samples", type=int, default=3200)
a = ap.parse_args()
out, data = a.out.resolve(), a.out.resolve() / "data"
data.mkdir(parents=True, exist_ok=True)
FONT = lambda size: ImageFont.truetype("arial.ttf", size)
INK, SOFT, PAPER = "#0b0b0b", "#52514e", "#fcfcfb"


def shoot(tag, scene, cam, sky, depth, **settings):
    env = {k: v for k, v in os.environ.items() if not k.startswith("CS184_") or k == "CS184_NVRTC"}
    env.update(CS184_RENDERER="spectral", CS184_SEED="1", CS184_HDR_OUTPUT=str(data / f"{tag}.npy"), **{k: str(v) for k, v in settings.items()})
    log = subprocess.run([str(a.exe.resolve()), "-s", str(a.samples), "-a", str(a.samples), "0", "-o", "0", "-l", "1", "-m", str(depth),
                          "-r", str(a.size), str(a.size), "-e", sky.as_posix(), "-c", cam.as_posix(), "-f", (data / "preview.png").as_posix(), scene.as_posix()],
                         cwd=data, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert log.returncode == 0 and "ms tracing" in log.stdout, log.stdout
    print(tag, [t for t in log.stdout.splitlines() if "ms tracing" in t][0], flush=True)
    return np.load(data / f"{tag}.npy").astype(float)


def sheet(path, title, tiles, foot):
    gap, top = 14, 112
    page = Image.new("RGB", (len(tiles) * (a.size + gap) + gap, top + a.size + 44), PAPER)
    draw = ImageDraw.Draw(page)
    draw.text((gap, 14), title, INK, FONT(24))
    for k, (label, image) in enumerate(tiles):
        x = gap + k * (a.size + gap)
        draw.text((x, 58), label, INK, FONT(17))
        page.paste(image, (x, top))
    draw.text((gap, page.height - 32), foot, SOFT, FONT(15))
    page.save(path)


def bubble():
    subprocess.run([sys.executable, root / "tools/sunny_sky.py", data / "scene"], check=True)
    s = data / "scene"
    on = dict(CS184_POLARIZATION=1)
    real = dict(on, CS184_SKY_POLARIZATION=.75)
    hdr = {tag: shoot(f"bubble-{tag}", s / "bubble.dae", s / "bubble.cam", s / "sky.exr", 10, CS184_FILM_MODEL="state",
                      CS184_FILM_STATE=a.film.resolve().as_posix(), CS184_SUN=(s / "sun.txt").as_posix(), **more)
           for tag, more in (("off", {}), ("on", on), ("sky", real), ("filter0", dict(real, CS184_POLARIZER=0)), ("filter90", dict(real, CS184_POLARIZER=90)))}
    luma = np.array([.2126, .7152, .0722])
    y, x = np.mgrid[:a.size, :a.size] + .5
    r = np.hypot(x - a.size / 2, y - a.size / 2) / (a.size / 2)
    edge = math.asin(1 / 13.5) and math.tan(math.asin(1 / 13.5)) / math.tan(math.radians(5.5))
    ring = (r > .7 * edge) & (r < .95 * edge)
    for tag, v in hdr.items():
        print(tag, "median change against off, 0.70 to 0.95 of the radius: %+.1f%%" % (100 * (np.median((v @ luma)[ring] / (hdr["off"] @ luma)[ring]) - 1)))
    names = dict(off="Before: averaged at\neach surface", on="Polarization on,\nunpolarized sky", sky="Polarization on,\nblue sky polarized", filter0="Same, through a level\npolarizing filter",
                 filter90="Same, through an upright\npolarizing filter")
    sheet(out / "polarization-bubble.png", "The sunlit bubble with polarized light",
          [(names[t], develop(v * (2 if "filter" in t else 1), 2.6, .12)) for t, v in hdr.items()],
          "Same film, sun and exposure. The filter pictures are doubled in brightness, because a filter halves ordinary light. Sky up to 75% polarized.")


def prism():
    middle = np.array([0, 0, b.PRISM["z0"] + 14.])
    eye = middle - (0, 0, 250.)
    h, w = 512, 1024
    th = np.pi * np.arange(h) / h
    ph = 2 * np.pi * np.arange(w) / w - np.pi
    z = -np.sin(th)[:, None] * np.sin(ph)
    scene_files.exr(data / "panel.exr", np.where(z > math.cos(math.radians(24)), .5, .02)[..., None] * np.ones(3))
    cam = data / "prism.cam"
    scene_files.camera(cam, eye, middle, 7.4, a.size, a.size)
    lines = cam.read_text().splitlines()  # Far clip beyond the prism, in millimetres
    for i in (0, 2):
        lines[i] = lines[i].rsplit(" ", 1)[0] + " 5000"
    cam.write_text("\n".join(lines) + "\n")
    far = 90000.
    scene_files.collada(data / "speck.dae", [(np.array([(far, far, -far), (far + 1, far, -far), (far, far + 1, -far), (far, far, -far - 1)]),
                                              np.array([(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]), (0, 0, 0), "")])
    tiles = []
    crossed = dict(CS184_POLARIZATION=1, CS184_POLARIZER=90, CS184_LIGHT_POLARIZER="1,0,0")
    for head, more in (("Plain light", {}), ("Crossed polarizers", crossed)):
        for tag, phase in (("no phase coating", ()), ("phase coating", b.PHASE)):
            o = bs.Optics(np.ones(3))
            for g in ("bak4", "mgf2", "tantala", "silver"):
                o.index(g)
            o.add("diffuse", "ground", .35)
            bs.prism_pair(o, b.Prism(phase=phase, **b.PRISM), b.MGF2, "ground")
            o.write(data / "prism.txt")
            v = shoot(f"prism-{head[:5]}-{tag[:2]}", data / "speck.dae", cam, data / "panel.exr", 40, CS184_OPTICS=data / "prism.txt", **more)
            c = a.size // 2
            print(head, tag, "middle", v[c - 25:c + 25, c - 25:c + 25, 1].mean().round(4))
            v = np.clip(v * (2 if more else 1), 0, 1)
            tiles.append((f"{head},\n{tag}", Image.fromarray((255 * np.where(v <= .0031308, 12.92 * v, 1.055 * v**(1 / 2.4) - .055)).round().astype("u1"))))
    sheet(out / "polarization-prism.png", "Looking through a bare roof prism at a lamp panel, path traced", tiles,
          "One filter lies in front of the lamp and one, turned by 90 degrees, in front of the camera. The crossed pictures are doubled in brightness.")


prism()
bubble()
