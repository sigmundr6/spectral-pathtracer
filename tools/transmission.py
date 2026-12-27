"""Bulk glass absorption, broadband antireflective and dielectric mirror coatings, and axial transmission.

Extinction k values are from the SCHOTT catalogue 2017-01-20b through refractiveindex.info (CC0),
covering 0.38 to 0.70 um. Coefficients in binocular.GLASS are for the N-types except F2.
Linear interpolation is used between tabulated wavelengths.
"""
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import binocular as b

EXTINCTION = {
    "bk7": (
        (0.38, 2.074e-08), (0.39, 1.3731e-08), (0.4, 1.0227e-08), (0.405, 9.0558e-09),
        (0.42, 9.3912e-09), (0.436, 1.1147e-08), (0.46, 1.0286e-08), (0.5, 9.5781e-09),
        (0.546, 6.9658e-09), (0.58, 9.2541e-09), (0.62, 1.1877e-08), (0.66, 1.2643e-08),
        (0.7, 8.9305e-09),
    ),
    "bak4": (
        (0.38, 7.4843e-08), (0.39, 4.1658e-08), (0.4, 2.5723e-08), (0.405, 2.2104e-08),
        (0.42, 1.7494e-08), (0.436, 1.6755e-08), (0.46, 1.6196e-08), (0.5, 9.5781e-09),
        (0.546, 6.9658e-09), (0.58, 7.3996e-09), (0.62, 9.8924e-09), (0.66, 1.0531e-08),
        (0.7, 6.6946e-09),
    ),
    "f2": (
        (0.38, 4.5603e-08), (0.39, 2.8886e-08), (0.4, 1.9243e-08), (0.405, 1.6869e-08),
        (0.42, 1.2087e-08), (0.436, 9.749e-09), (0.46, 8.8118e-09), (0.5, 4.7818e-09),
        (0.546, 3.4794e-09), (0.58, 3.6961e-09), (0.62, 3.951e-09), (0.66, 6.312e-09),
        (0.7, 4.4608e-09),
    ),
    "sf10": (
        (0.38, 1.9467e-06), (0.39, 9.9127e-07), (0.4, 5.6823e-07), (0.405, 4.5981e-07),
        (0.42, 2.6531e-07), (0.436, 1.9327e-07), (0.46, 1.3809e-07), (0.5, 9.0035e-08),
        (0.546, 4.757e-08), (0.58, 4.107e-08), (0.62, 4.5921e-08), (0.66, 5.1035e-08),
        (0.7, 3.8205e-08),
    ),
    "sf10_lead": (
        (0.38, 3.403e-06), (0.39, 1.2343e-06), (0.4, 4.7245e-07), (0.405, 3.0388e-07),
        (0.42, 1.1147e-07), (0.436, 5.5209e-08), (0.46, 3.2573e-08), (0.5, 1.7604e-08),
        (0.546, 8.7117e-09), (0.58, 9.2541e-09), (0.62, 1.3863e-08), (0.66, 1.4758e-08),
        (0.7, 1.1169e-08),
    ),
    "fk51a": (
        (0.38, 1.4603e-08), (0.39, 9.9712e-09), (0.4, 8.944e-09), (0.405, 9.0558e-09),
        (0.42, 1.0738e-08), (0.436, 1.1147e-08), (0.46, 1.0286e-08), (0.5, 6.379e-09),
        (0.546, 5.2218e-09), (0.58, 5.5469e-09), (0.62, 7.9099e-09), (0.66, 1.0531e-08),
        (0.7, 1.1169e-08),
    ),
    "kzfs2": (
        (0.38, 8.778e-08), (0.39, 6.3676e-08), (0.4, 4.8004e-08), (0.405, 4.326e-08),
        (0.42, 3.3847e-08), (0.436, 2.6623e-08), (0.46, 1.916e-08), (0.5, 1.2784e-08),
        (0.546, 1.0459e-08), (0.58, 1.1111e-08), (0.62, 1.1877e-08), (0.66, 1.2643e-08),
        (0.7, 8.9305e-09),
    ),
}

BROADBAND = (("mgf2", 111.3), ("tantala", 28.9), ("mgf2", 37.7), ("tantala", 22.5))  # Air side first


def _dielectric_stack(centers=(0.42, 0.50, 0.60, 0.69), pairs=10, deg=22.5):
    """Quarter-wave tantala/silica pairs at `deg` inside BaK4, listed from the glass."""
    s = math.sin(math.radians(deg))
    layers = []
    for ctr in centers:
        kx2 = (float(b.index("bak4", ctr)) * s) ** 2
        for _ in range(pairs):
            for mat in ("tantala", "silica"):
                n = float(b.index(mat, ctr))
                d_nm = ctr * 1000.0 / 4.0 / math.sqrt(n * n - kx2)
                layers.append((mat, d_nm))
    return tuple(layers)


DIELECTRIC = _dielectric_stack()


def extinction(name, um):
    if name == "air":
        return 0.0
    table = EXTINCTION[name]
    wl = [p[0] for p in table]
    ks = [p[1] for p in table]
    return float(np.interp(um, wl, ks))


class Lossy(b.Rays):
    """Rays subclass that accumulates optical depth tau = sum(4 pi k t / lambda) in glass."""

    def __init__(self, o, d, um, medium="air", swap=None):
        super().__init__(o, d, um, medium)
        self.tau = np.zeros(len(self.o))
        self.swap = swap or {}

    def step(self, t):
        super().step(t)
        name = self.swap.get(self.medium, self.medium)
        k = extinction(name, self.um)
        if k:
            self.tau = self.tau + (4.0 * math.pi * k * t / (self.um * 1e-3))[:, 0]


def transmission(um, prism=None, eyepiece=b.CLASSIC, ar=b.MGF2, swap=None, n=16, objective=b.OBJECTIVE):
    """Axial beam transmission averaged over an n x n grid across the entrance aperture.

    Returns (total, surfaces, glass) where total = surfaces * glass.
    """
    g = (np.arange(n) + .5) / n * 2 - 1
    x, y = np.meshgrid(g, g)
    inside = (x * x + y * y <= 1).ravel()
    o = np.stack([x.ravel()[inside] * b.APERTURE, y.ravel()[inside] * b.APERTURE, np.full(inside.sum(), -5.)], -1)
    d = np.repeat([[0., 0., 1.]], len(o), 0)
    rays = Lossy(o, d, float(um), swap=swap)
    b.barrel(rays, ar=ar, polar=True, prism=prism, eyepiece=eyepiece, objective=objective)
    use = rays.ok
    if not use.any():
        return 0.0, 0.0, 0.0
    surf = (abs(rays.P[use, :2, :2]) ** 2).sum((1, 2)) / 2.0
    absorb = np.exp(-rays.tau[use])
    total = float((surf * absorb).mean())
    surfaces = float(surf.mean())
    glass = total / surfaces if surfaces > 0 else 0.0
    return total, surfaces, glass
