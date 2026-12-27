"""Axial transmission across 400 to 700 nm for coatings, prism types and eyepieces.

Run from the checkout root: python tests/comparison/transmission.py EXE OUT_DIR
Calculated only (no renderer). Writes coatings.png, prisms.png, lenses.png and table.csv.
"""
import csv
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

root = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(root / "tests"), str(root / "tools")]
import binocular as b
import binocular_scene as bs
import abbe_koenig as ak
import porro as pr
import transmission as tr

out = Path(sys.argv[2]).resolve()
out.mkdir(parents=True, exist_ok=True)
FONT = lambda size: ImageFont.truetype("arial.ttf", size)
INK, SOFT, PAPER = "#0b0b0b", "#52514e", "#fcfcfb"
SOURCE = "Sources: SCHOTT 2017-01-20b via refractiveindex.info (CC0); aluminium Rakic 1995; silver near Johnson and Christy."


def weights():
    text = (root / "src/cuda/spectrum.h").read_text()
    rows = re.findall(r"\{([^{}]*)f\}", text.split("weights[40] = {")[1].split("};")[0])
    return np.array([[float(v.strip().rstrip("f")) for v in row.split(",")] for row in rows])


def eye_weights(ums):
    w = weights()
    luma = 0.2126 * w[:, 0] + 0.7152 * w[:, 1] + 0.0722 * w[:, 2]
    luma = np.maximum(luma, 0.0)
    vals = np.interp(ums, bs.BANDS, luma)
    return vals / vals.sum()


def compute_curve(ums, prism, eyepiece, ar, swap=None):
    totals, surfs, glasses = [], [], []
    for um in ums:
        t, s, g = tr.transmission(float(um), prism, eyepiece, ar, swap=swap)
        totals.append(t)
        surfs.append(s)
        glasses.append(g)
    return np.array(totals), np.array(surfs), np.array(glasses)


def place_labels(ys, y0, y1, gap=19):
    """Spread label y positions at the right edge so none overlap."""
    order = np.argsort(ys)
    placed = np.array(ys, float)
    for i in range(1, len(order)):
        prev, cur = order[i - 1], order[i]
        if placed[cur] - placed[prev] < gap:
            placed[cur] = placed[prev] + gap
    over = placed[order[-1]] - (y1 - 8)
    if over > 0:
        placed -= over
    under = (y0 + 8) - placed[order[0]]
    if under > 0:
        placed += under
    return placed


def plot_figure(path, title, ums, series):
    W, H = 1040, 600
    page = Image.new("RGB", (W, H), PAPER)
    draw = ImageDraw.Draw(page)
    x0, x1, y0, y1 = 76, 760, 96, H - 92
    draw.text((40, 22), title, INK, FONT(25))
    draw.text((40, 56), "Calculated for the middle of the view, reflection and glass absorption included. Means over 400 to 700 nm in brackets.", SOFT, FONT(15))

    for t in range(0, 101, 20):
        y = y1 - (y1 - y0) * t / 100.0
        draw.line([(x0, y), (x1, y)], "#e4e3dc", 1)
        draw.text((x0 - 10, y), f"{t}%", SOFT, FONT(13), anchor="rm")
    for nm in range(400, 701, 50):
        x = x0 + (x1 - x0) * (nm - 400) / 300.0
        draw.line([(x, y0), (x, y1)], "#eeeee8", 1)
        draw.text((x, y1 + 10), f"{nm}", SOFT, FONT(13), anchor="mt")
    draw.text(((x0 + x1) / 2, y1 + 34), "Wavelength (nm)", SOFT, FONT(14), anchor="mt")

    raw_ys = [y1 - (y1 - y0) * vals[-1] for _, _, vals in series]
    label_ys = place_labels(raw_ys, y0, y1, gap=22)

    for (label, color, vals), ly in zip(series, label_ys):
        pts = [(x0 + (x1 - x0) * (um - 0.4) / 0.3, y1 - (y1 - y0) * v) for um, v in zip(ums, vals)]
        draw.line(pts, color, 3, joint="curve")
        draw.line([(x1 + 4, pts[-1][1]), (x1 + 14, ly)], color, 1)
        draw.text((x1 + 18, ly), f"{label} ({100 * vals.mean():.1f}%)", color, FONT(14), anchor="lm")

    draw.text((40, H - 28), SOURCE, SOFT, FONT(12))
    page.save(path)


def main():
    ums = np.linspace(0.40, 0.70, 61)
    ew = eye_weights(ums)

    configs = {
        "coatings.png": (
            "Coatings make the biggest difference to transmission",
            [
                ("No coating", "#8a8984", pr.Porro("bak4"), b.CLASSIC, (), None),
                ("One MgF2 layer", "#1f6fd1", pr.Porro("bak4"), b.CLASSIC, b.MGF2, None),
                ("Four layers", "#2f7a65", pr.Porro("bak4"), b.CLASSIC, tr.BROADBAND, None),
            ],
        ),
        "prisms.png": (
            "Prisms without a metal mirror pass the most light",
            [
                ("Porro BaK4", "#1f6fd1", pr.Porro("bak4"), b.CLASSIC, tr.BROADBAND, None),
                ("Porro BK7", "#3f8f78", pr.Porro("bk7"), b.CLASSIC, tr.BROADBAND, None),
                ("Abbe-Koenig", "#c2187a", ak.AbbeKoenig(phase=ak.PHASE), b.CLASSIC, tr.BROADBAND, None),
                ("Roof dielectric", "#c4501c", b.Prism(mirror_layers=tr.DIELECTRIC, phase=b.PHASE, **b.PRISM), b.CLASSIC, tr.BROADBAND, None),
                ("Roof silver", "#7a52a8", b.Prism(mirror="silver", phase=b.PHASE, **b.PRISM), b.CLASSIC, tr.BROADBAND, None),
                ("Roof aluminium", "#8a8984", b.Prism(mirror="aluminium", phase=b.PHASE, **b.PRISM), b.CLASSIC, tr.BROADBAND, None),
            ],
        ),
        "lenses.png": (
            "The flattener costs about one percent of the light",
            [
                ("No flattener", "#1f6fd1", pr.Porro("bak4"), b.CLASSIC, tr.BROADBAND, None),
                ("Flattener", "#c4501c", pr.Porro("bak4"), b.FLAT, tr.BROADBAND, None),
                ("Flattener, old lead SF10", "#2f7a65", pr.Porro("bak4"), b.FLAT, tr.BROADBAND, {"sf10": "sf10_lead"}),
            ],
        ),
    }

    rows = []
    for fname, (title, items) in configs.items():
        series = []
        for label, color, prism, ep, ar, swap in items:
            tot, surf, glass = compute_curve(ums, prism, ep, ar, swap=swap)
            series.append((label, color, tot))
            i420 = int(np.argmin(abs(ums - 0.42)))
            i550 = int(np.argmin(abs(ums - 0.55)))
            i680 = int(np.argmin(abs(ums - 0.68)))
            daylight = float((tot * ew).sum())
            surf_loss = float(1.0 - surf.mean())
            glass_loss = float(1.0 - glass.mean())
            row = {
                "figure": fname,
                "label": label,
                "mean_pct": round(100 * tot.mean(), 2),
                "nm420_pct": round(100 * tot[i420], 2),
                "nm550_pct": round(100 * tot[i550], 2),
                "nm680_pct": round(100 * tot[i680], 2),
                "daylight_pct": round(100 * daylight, 2),
                "surface_loss_pct": round(100 * surf_loss, 2),
                "glass_loss_pct": round(100 * glass_loss, 2),
            }
            rows.append(row)
            print(f"{fname:13s} | {label:16s} | mean {row['mean_pct']:5.2f}% | "
                  f"420 {row['nm420_pct']:5.2f}% | 550 {row['nm550_pct']:5.2f}% | 680 {row['nm680_pct']:5.2f}% | "
                  f"daylight {row['daylight_pct']:5.2f}% | surf -{row['surface_loss_pct']:5.2f}% | glass -{row['glass_loss_pct']:5.2f}%")
        plot_figure(out / fname, title, ums, series)

    csv_path = out / "table.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {csv_path}")


if __name__ == "__main__":
    main()
