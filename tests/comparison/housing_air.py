"""Humid air, dry nitrogen, dew and mist inside the Porro barrel of tools/porro.py.

Run from the checkout root: python tests/comparison/housing_air.py EXE OUT_DIR [gas view mist cooling]
gas is calculated. The others are path traced. No name makes all of them.
"""
import csv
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
import housing_air as ha
import porro as pr
import scene_files
import sunny_sky

path = Path(__file__).with_name("roof_prism.py")  # Its helpers, without its main loop
rp = {"__file__": str(path), "__name__": "helpers"}
exec(compile(path.read_text().split("for name in names:")[0], str(path), "exec"), rp)
exe, out, data = rp["exe"], rp["out"], rp["data"]
FONT, INK, SOFT, PAPER = rp["FONT"], rp["INK"], rp["SOFT"], rp["PAPER"]
prism = pr.Porro()
HALF = .075

# Assumed: gas in one barrel, all surfaces around it, and how the barrel was filled.
VOLUME, SURFACE = 100., 200.  # cm^3, cm^2
GLASS = math.pi * (b.HALF_OBJECTIVE**2 + b.HALF_EYEPIECE**2) / 100  # cm^2, inner faces of the two outer lenses
AIR = ha.Fill(20, .6)
NITROGEN = ha.Fill(20, dew_point=-40, gas="nitrogen")


def film(fill, t, area):
    """Water as an even film in micrometres when all that condenses at t lands on `area` cm^2."""
    return fill.condensed(t) * VOLUME * 1e-6 / area * 1e4


def straight(film_um, faces=2, um=.555):
    """Share of light that crosses all dewy faces without being scattered."""
    return ha.dew(*ha.droplets(film_um), um)[0]**faces if film_um else 1.


def world():
    """The landscape, and a sky and ground of matching colours all around it, which feed the veil of scattered light."""
    rp["picture"]("landscape.pfm", rp["landscape"](4096, HALF) * .62)
    up = (90 - (np.arange(256) + .5) / 256 * 180)[:, None]  # Elevation of each row
    sky, glow, ground = np.array([.22, .36, .62]), np.array([.95, .62, .36]), np.array([.035, .055, .045])
    t = np.clip((np.radians(up) / HALF + .35) / 1.35, 0, 1)
    rows = np.where(up < -.42 * math.degrees(HALF), ground, glow * (1 - t)**1.5 + sky * (1 - (1 - t)**1.5)) * .62
    sunny_sky.write_exr(data / "world.exr", np.repeat(rows[:, None], 512, 1))


def shoot(tag, size, spp, **options):
    ha.write(data / f"{tag}.txt", picture="landscape.pfm", tan=(HALF, HALF), prism=prism, **options)
    eye = pr.eye(prism)
    scene_files.camera(data / f"{tag}.cam", eye, eye + (0, 0, 1), 60, size, size)
    scene_files.collada(data / "speck.dae", [(np.array([(900., 900, -900), (901, 900, -900), (900, 901, -900), (900, 900, -901)]),
                                              np.array([(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]), (0, 0, 0), "")])
    env = {k: v for k, v in os.environ.items() if not k.startswith("CS184_") or k == "CS184_NVRTC"}
    env.update(CS184_RENDERER="spectral", CS184_OPTICS=str(data / f"{tag}.txt"), CS184_SEED="1")
    log = subprocess.run([str(exe), "-s", str(spp), "-a", str(spp), "0", "-l", "1", "-m", "60", "-r", str(size), str(size),
                          "-b", "1.2", "-d", "1e6", "-e", (data / "world.exr").as_posix(), "-c", (data / f"{tag}.cam").as_posix(),
                          "-f", (data / f"{tag}.png").as_posix(), (data / "speck.dae").as_posix()],
                         cwd=data, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert log.returncode == 0 and "ms tracing" in log.stdout, log.stdout
    print(tag, [t for t in log.stdout.splitlines() if "ms tracing" in t][0], flush=True)
    return Image.open(data / f"{tag}.png").convert("RGB")


def page(name, title, notes, rows, size):
    """rows: lists of (picture, heading, line below it)."""
    width = max(len(r) for r in rows)
    head = 70 + 30 * len(notes)
    im = Image.new("RGB", (width * (size + 20) + 20, head + len(rows) * (size + 80)), PAPER)
    draw = ImageDraw.Draw(im)
    draw.text((20, 16), title, INK, FONT(32))
    for k, line in enumerate(notes):
        draw.text((20, 60 + 28 * k), line, SOFT, FONT(20))
    for j, row in enumerate(rows):
        for i, (shot, label, small) in enumerate(row):
            x, y = 20 + i * (size + 20), head + j * (size + 80)
            draw.text((x, y), label, INK, FONT(22))
            draw.text((x, y + 28), small, SOFT, FONT(18))
            im.paste(shot, (x, y + 58))
    im.save(out / f"{name}.png")


def gas():
    """Focus and brightness for each filling and temperature, against the same barrel with outside air in it."""
    rows = []
    fills = {"dry air": ha.Fill(20, 0), "humid air (60%)": AIR, "saturated air": ha.Fill(20, 1.), "dry nitrogen": NITROGEN}
    focus, light = ha.view(.55, 1., prism)
    for name, fill in fills.items():
        for t in (20, 5):
            outside = 1 + ha.refractivity(.55, t, ha.STANDARD, .5 * ha.saturation(t))
            inside = fill.n(.55, t)
            f, l = ha.view(.55, inside / outside, prism)
            water = ha.vapour_density(fill.vapour(t), t)
            rows.append([name, t, f"{inside - outside:.2e}", f"{f - focus:.5f}", f"{(l / light - 1) * 100:.5f}",
                         f"{ha.vapour_absorption(water, .2) * 100:.4f}", f"{fill.dew_point():.1f}", f"{fill.condensed(t):.2f}",
                         f"{straight(film(fill, t, SURFACE), ha.FACES) * 100:.1f}", f"{straight(film(fill, t, GLASS)) * 100:.1f}"])
    with open(out / "housing-air.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filling at 20 C", "housing C", "index minus outside air", "focus change (dioptres at the eye)", "brightness change %",
                    "vapour absorption at 724 nm %", "dew point C", "condensed g/m3", "straight light %, water on all surfaces",
                    "straight light %, all water on the two outer lenses"])
        w.writerows(rows)
    print((out / "housing-air.csv").read_text())


def view():
    size, spp = 560, 1600
    even, worst = film(AIR, 5, SURFACE), film(AIR, 5, GLASS)
    clear = shoot("clear", size, spp)
    page("housing-view", "One barrel closed at 20 °C, then cooled to 5 °C",
         [f"Humid air: 60% relative humidity, dew point {AIR.dew_point():.0f} °C. Nitrogen: dew point -40 °C (assumed).",
          f"Assumed: {VOLUME:.0f} cm³ of gas, {SURFACE:.0f} cm² of inner surfaces, droplets with a {ha.CONTACT:.0f}° contact angle, {ha.SEEDS * 100:.0f} million per cm²."],
         [[(clear, "Humid air or nitrogen, 20 °C", "The two differ too little to show in a picture"),
           (clear, "Dry nitrogen, 5 °C", "No water to condense"),
           (shoot("even", size, spp, film_um=even, everywhere=True), "Humid air, 5 °C, dew shared by every surface", f"{even * 1000:.0f} nm of water on each. Straight light {straight(even, ha.FACES):.0%}"),
           (shoot("worst", size, spp, film_um=worst), "Humid air, 5 °C, all dew on the outer lenses", f"{worst * 1000:.0f} nm of water. Straight light {straight(worst):.0%}")]], size)


def mist():
    """All condensed water floating as 5 um droplets, which is more than could ever stay in the air."""
    size, spp = 560, 1600
    g = AIR.condensed(5)
    speed = 2 * 1000 * 9.81 * (5e-6)**2 / (9 * 1.8e-5)
    print(f"mist {g:.2f} g/m3, {ha.mist(g, 5, .555)[0]:.2e} per mm, falls {speed * 1000:.1f} mm/s")
    page("housing-mist", "All the condensed water floating in the gas instead",
         [f"{g:.1f} g/m³ as 5 µm droplets (assumed), scattered evenly. They fall {speed * 1000:.0f} mm a second."],
         [[(shoot("clear", size, spp), "No mist", ""), (shoot("mist", size, spp, mist_g=g), "Mist", "")]], size)


def cooling():
    """Fog building up while the closed barrel cools. Every droplet lands on the outer lenses, the worst case."""
    size, frames = 360, []
    clear = shoot("clear-small", size, 800)
    for k, t in enumerate(np.linspace(20, 4, 25)):
        f = film(AIR, t, GLASS)
        shot = shoot(f"cool{k:02d}", size, 800, film_um=f) if f > 1e-6 else clear
        im = Image.new("RGB", (2 * size + 60, size + 110), PAPER)
        draw = ImageDraw.Draw(im)
        draw.text((20, 12), f"Housing at {t:4.1f} °C", INK, FONT(28))
        draw.text((20, 54), f"Humid air, 60% at 20 °C (dew point {AIR.dew_point():.0f} °C)", INK, FONT(18))
        draw.text((size + 40, 54), "Dry nitrogen (dew point -40 °C)", INK, FONT(18))
        im.paste(shot, (20, 90)), im.paste(clear, (size + 40, 90))
        frames.append(im)
    frames = [f.quantize(palette=f.quantize(256, kmeans=3), dither=Image.Dither.FLOYDSTEINBERG) for f in frames]
    frames[0].save(out / "housing-cooling.gif", save_all=True, append_images=frames[1:],
                   duration=[900] + [130] * (len(frames) - 2) + [2500], loop=0)


world()
for name in sys.argv[3:] or ["gas", "view", "mist", "cooling"]:
    globals()[name]()
