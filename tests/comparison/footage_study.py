"""Compare simulated recoil with positions measured from a real bubble burst.

Source: "Bubble bursting at 18,000fps", The Slow Mo Guys,
https://www.youtube.com/watch?v=ktvZ2Z_s4Bo (clip time 71 to 99 s, played at 25 fps).
Only hand-read pixel positions are stored here, no frames from the video.
Run from checkout root: python tests/comparison/footage_study.py EXE OUT_DIR
"""
import csv, math, os, re, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

MS_PER_CLIP_SECOND = 25 / 18.0
# Clip time (s), then rim ends on the bubble outline (px): right x, y, left x, y.
RIM = [(72, 839, 424, 725, 481), (73, 871, 392, 715, 479), (75, 889, 366, 695, 481),
       (77, 900, 331, 668, 481), (79, 903, 295, 637, 470), (81, 904, 258, 612, 447),
       (83, 905, 213, 591, 422), (85, 897, 181, 574, 381), (87, 878, 154, 553, 337),
       (89, 860, 117, 554, 303), (91, 831, 93, 543, 213), (93, 795, 73, 553, 173),
       (95, 754, 53, 571, 127), (97, 719, 55, 594, 115), (98, 703, 55, 603, 109),
       (99, 674, 63, 628, 89)]
# Clip time, then top edge height (px) in columns x = 660, 680, 700, 720. First row is the start.
TOP = [(71.5, 61.2, 51.1, 46.0, 42.8), (77.5, 59.4, 47.9, 43.9, 42.3), (79, 58.9, 48.2, 43.7, 43.0),
       (80.5, 57.7, 48.9, 44.4, 43.3), (82, 55.9, 49.2, 45.8, 44.4), (83.5, 55.7, 49.4, 46.9, 45.9),
       (85, 56.4, 49.5, 47.4, 47.4), (86.5, 57.8, 50.3, 47.9, 47.9), (88, 59.7, 51.8, 49.0, 47.9),
       (89.5, 60.7, 53.6, 49.9, 48.1), (91, 63.0, 55.3, 51.1, 48.4), (92.5, 63.6, 56.7, 52.1, 49.1),
       (94, 64.6, 58.5, 53.6, 49.6), (95.5, 65.0, 60.0, 54.6, 50.1)]
CX, CY, SEMI_X, SEMI_Y = 715.5, 267.0, 188.0, 222.0
R_PX = (SEMI_X**2 * SEMI_Y) ** (1 / 3)
AXIS_DOWN = 0.85          # Vertical part of the hole axis, from the rim line at 85 s.
SIGMA, RHO, RHO_AIR = 0.03, 1000.0, 1.2
RADII_M = (0.05, 0.07, 0.09)   # Assumed. 70 mm comes from the hand size in frame.
MODELS = (("none", "no air"), ("old", "constant Ca 0.5"), ("new", "follows the hole"))
ANGLES = (30, 45, 60, 72, 84, 95, 107, 120, 135, 150)


def hole_angles():
    """Half the outline arc between the rim ends, as an angle from 0 to 180 degrees."""
    u = np.linspace(0, 4 * math.pi, 200001)
    s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(SEMI_X * np.cos(u)), np.diff(SEMI_Y * np.sin(u))))])
    around = np.interp(2 * math.pi, u, s)
    out = []
    for t, xr, yr, xl, yl in RIM:
        r = math.atan2((yr - CY) / SEMI_Y, (xr - CX) / SEMI_X)
        l = math.atan2((yl - CY) / SEMI_Y, (xl - CX) / SEMI_X)
        l += 2 * math.pi if l < r else 0
        shift = 2 * math.pi if r < 0 else 0
        out.append((t, (np.interp(l + shift, u, s) - np.interp(r + shift, u, s)) / around * 180))
    return np.array(out)


def simulate(exe, job, tau):
    """X/R for a similar bubble: same hole angle and same air-to-film weight ratio."""
    radius, model, angle = job
    real_h = 2 * SIGMA / (RHO * (radius / tau) ** 2)
    h = 9e-7                                    # The engine accepts at most 1000 nm.
    r = radius * h / real_h
    speed = math.sqrt(2 * SIGMA / (RHO * h))
    env = {k: v for k, v in os.environ.items() if not k.startswith("CS184_")}
    env.update({"CS184_RENDERER": "spectral"}, **{"CS184_FILM_" + k: str(v) for k, v in dict(
        MODEL="inertial", GRID=16, SECONDS=0, GRAVITY=0, VARIATION=0, SPIN=0, NM=h * 1e9, TENSION=SIGMA,
        RADIUS_MM=f"{r * 1e3:.6g}", DEFORM=1, DEFORM_AMP=0, DEFORM_REMESH_ITERS=0, RUPTURE=1,
        RUPTURE_REFINE=3, RECOIL=1, RUPTURE_MS=f"{math.radians(angle) * r / speed * 1e3:.6f}").items()})
    if model != "none":
        env.update(CS184_FILM_AIR="1", CS184_FILM_AIR_STEP_US="50")
    if model == "old":
        env["CS184_FILM_AIR_CA"] = "0.5"
    with tempfile.TemporaryDirectory() as tmp:
        p = subprocess.run([str(exe), "-s", "4", "-a", "4", "0", "-r", "16", "16", "-m", "4", "-l", "1",
                            "-c", "tests/comparison/bubble.cam", "-f", (Path(tmp) / "x.png").as_posix(),
                            "tests/comparison/bubble.dae"], env=env, capture_output=True, text=True)
    m = re.search(r"\[Recoil\].* X=[^,]*,[^,]*,(\S+)", p.stdout)
    if p.returncode or not m:
        raise RuntimeError(p.stdout + p.stderr)
    return float(m[1]) / r


def main():
    exe, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rim = hole_angles()
    ms = rim[:, 0] * MS_PER_CLIP_SECOND
    rate = np.polyfit(ms, np.radians(rim[:, 1]), 1)[0]
    early, late = (np.polyfit(ms[s], np.radians(rim[s, 1]), 1)[0] for s in (slice(0, 8), slice(8, None)))
    tau = 1e-3 / rate
    print(f"Hole angle grows at {rate:.4f} rad/ms (first half {early:.4f}, second half {late:.4f})")
    for radius in RADII_M:
        h = 2 * SIGMA / (RHO * (radius / tau) ** 2)
        print(f"  R={radius * 1e3:.0f} mm: speed {radius / tau:.2f} m/s, film {h * 1e6:.2f} um, "
              f"air/film ratio {RHO_AIR * radius / (RHO * h):.1f}")

    base = np.array(TOP[0][1:])
    seen = []
    for t, *y in TOP[1:]:
        d = (np.array(y) - base) / AXIS_DOWN / R_PX
        seen.append((float(np.interp(t, rim[:, 0], rim[:, 1])), d.mean(), d.min(), d.max()))

    jobs = [(r, m, a) for r in RADII_M for m, _ in MODELS for a in ANGLES]
    with ThreadPoolExecutor(4) as pool:
        sim = dict(zip(jobs, pool.map(lambda j: simulate(exe, j, tau), jobs)))

    rows = [dict(source="footage", radius_mm="", angle_deg=a, x_over_r=m, low=lo, high=hi) for a, m, lo, hi in seen]
    rows += [dict(source=m, radius_mm=r * 1e3, angle_deg=a, x_over_r=x, low="", high="") for (r, m, a), x in sim.items()]
    with (out / "footage.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{'angle':>6} {'footage':>9} " + " ".join(f"{m:>9}" for m, _ in MODELS) + "   (X/R, model R=70 mm)")
    for a, m, lo, hi in seen:
        print(f"{a:6.1f} {m:9.4f} " + " ".join(
            f"{np.interp(a, ANGLES, [sim[(0.07, k, b)] for b in ANGLES]):9.4f}" for k, _ in MODELS))

    # Chart: shift in percent of the radius against hole angle, drawn at 2x.
    W, H, L, T, B, RT = 1600, 960, 130, 130, 110, 330
    top = 30.0
    im = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(im, "RGBA")
    from PIL import ImageFont
    font, small = ImageFont.load_default(30), ImageFont.load_default(24)
    X = lambda a: L + (a - 30) / 125 * (W - L - RT)
    Y = lambda v: H - B - (v + 5) / (top + 5) * (H - T - B)
    for v in range(0, 31, 10):
        d.line([(L, Y(v)), (W - RT, Y(v))], fill=(225, 225, 225), width=2)
        d.text((L - 14, Y(v)), f"{v}%", fill=(90, 90, 90), font=small, anchor="rm")
    for a in range(30, 151, 30):
        d.text((X(a), H - B + 14), f"{a}\N{DEGREE SIGN}", fill=(90, 90, 90), font=small, anchor="mt")
    colors = dict(none=(120, 120, 120), old=(200, 110, 30), new=(30, 110, 200))
    names = dict(none="No air", old="Old air model", new="Corrected model")
    for m, _ in MODELS:
        curve = lambda r: [(a, 100 * sim[(r, m, a)]) for a in ANGLES]
        if m != "none":
            band = curve(0.05), curve(0.09)
            d.polygon([(X(a), Y(min(v, top))) for a, v in band[0]] + [(X(a), Y(min(v, top))) for a, v in band[1][::-1]],
                      fill=colors[m] + (45,))
        fine = [(a, np.interp(a, ANGLES, [v for _, v in curve(0.07)])) for a in np.linspace(30, 150, 241)]
        pts = [(X(a), Y(v)) for a, v in fine if v <= top]
        d.line(pts, fill=colors[m], width=6)
        d.text((pts[-1][0] + 12, pts[-1][1] + (26 if m == "none" else 0)), names[m], fill=colors[m], font=small, anchor="lm")
    for a, m, lo, hi in seen:
        d.line([(X(a), Y(100 * lo)), (X(a), Y(100 * hi))], fill=(0, 0, 0), width=3)
        d.ellipse([X(a) - 8, Y(100 * m) - 8, X(a) + 8, Y(100 * m) + 8], fill=(0, 0, 0))
    d.text((X(seen[-1][0]) + 16, Y(100 * seen[-1][1])), "Footage", fill=(0, 0, 0), font=small, anchor="lm")
    d.text((L, 28), "Bubble shift toward the hole, as a share of its radius", fill=(20, 20, 20), font=font)
    d.text((L, 74), "Shading: assumed bubble radius 50 to 90 mm. Bars: spread across the film's top edge.",
           fill=(90, 90, 90), font=small)
    d.text(((L + W - RT) / 2, H - 22), "Hole opening angle", fill=(90, 90, 90), font=small, anchor="mb")
    im.save(out / "footage.png")
    print(f"Wrote footage.csv and footage.png to {out}")


if __name__ == "__main__":
    main()
