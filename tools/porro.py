"""One barrel of a small 8x25 Porro prism binocular using the lenses of tools/binocular.py.

Lengths are millimetres. Light travels along +z, y is up, and the objective axis is x = y = 0.
Both prisms are 45-90-45 with bare glass legs (total reflection) and AR-coated hypotenuses.
"""
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import binocular as b
import binocular_scene as bs


class Porro:
    """Porro prism pair with the same glass path as the roof prism pair.

    A blackened groove across the middle of each long face stops light that would bounce off that face.
    """

    def __init__(self, glass="bak4", a=None, z0=34., gap=2., groove=3.):
        self.a = a or (5 + 3 * math.sqrt(2)) * 11.5 / 8
        self.glass, self.z0, self.gap, self.groove = glass, z0, gap, groove
        self.z1, self.z2 = z0, z0 - gap
        self.path = 8 * self.a
        self.shift = np.array([
            2 * self.a, 2 * self.a,
            b.FOLD - self.path - 2 * gap + self.path * (1 / b.index("bak4", .55) - 1 / b.index(glass, .55)),
        ])
        # (axis, z) triangle corners for the two projections.
        self.first = np.array([(-self.a, self.z1), (3 * self.a, self.z1), (self.a, self.z1 + 2 * self.a)])
        self.second = np.array([(-self.a, self.z2), (3 * self.a, self.z2), (self.a, self.z2 - 2 * self.a)])

    def trace(self, rays, ar=(), polar=True):
        a, z1, z2, q = self.a, self.z1, self.z2, math.sqrt(.5)
        Z = np.array([0, 0, 1.])
        margin = 1e-6

        def go(p, n):
            rays.step(rays.plane_t(np.array(p, float), n))
            return n

        for i, (c, face, sg) in enumerate((((0, 0), z1, 1), ((2 * a, 0), z2, -1))):
            ax = i  # Fold axis: x for prism 1, y for prism 2.
            rays.turn(go((0, 0, face), Z), self.glass, ar, polar=polar)
            rays.ok &= (abs(rays.o[:, 0] - c[0]) <= a + margin) & (abs(rays.o[:, 1] - c[1]) <= a + margin)
            for k in (0, 1):
                p = np.array([a, a, 0.])
                p[1 - ax] = c[1 - ax]
                p[2] = face + sg * 2 * a
                n = np.zeros(3)
                n[ax] = (-q, q)[k]
                n[2] = sg * q
                before = rays.o
                g = go(p, n)
                if k and self.groove:  # Depth where the ray crosses the groove, halfway between the legs
                    f = (a - before[:, ax]) / (rays.o[:, ax] - before[:, ax])
                    rays.ok &= ((before[:, 2] - face) * (1 - f) + (rays.o[:, 2] - face) * f) * sg > self.groove
                depth = (rays.o[:, 2] - face) * sg
                rays.ok &= (abs(rays.o[:, 1 - ax] - c[1 - ax]) <= a + margin) & (depth >= -margin) & (depth <= 2 * a + margin)
                rays.turn(g, "air", (), True, polar)
            rays.turn(go((0, 0, face), Z), "air", ar[::-1], polar=polar)
            rays.ok &= (abs(rays.o[:, ax] - (c[ax] + 2 * a)) <= a + margin) & (abs(rays.o[:, 1 - ax] - c[1 - ax]) <= a + margin)
        rays.o = rays.o - self.shift


class Shifted(bs.Optics):
    """Optics writer that adds `shift` (barrel frame) to every triangle corner and cap centre."""

    def __init__(self, turn=bs.TURN):
        self.shift = np.zeros(3)
        super().__init__(turn)

    def triangle(self, name, p, q, r, normal=None):
        s = np.asarray(self.shift, float)
        super().triangle(name, np.asarray(p, float) + s, np.asarray(q, float) + s, np.asarray(r, float) + s, normal)

    def cap(self, name, vertex, radius, half):
        s = np.asarray(self.shift, float)
        centre = (np.array([0, 0, vertex + radius]) + s) * self.turn
        self.add("cap", name, *centre, abs(radius), 0., 0., -math.copysign(1, radius) * self.turn[2], half)


def prism_pair(o, prism, ar, sides="black"):
    """Both Porro prisms with AR-coated hypotenuses, bare legs and diffuse triangular ends."""
    o.surface("window", "air", prism.glass, ar)
    o.surface("leg", "air", prism.glass)
    a, z1, z2, q = prism.a, prism.z1, prism.z2, math.sqrt(.5)

    # Prism 1: hypotenuse at z1, x in [-a, 3a], y in [-a, a], edge at (a, y, z1 + 2a).
    o.polygon("window", [(-a, -a, z1), (3 * a, -a, z1), (3 * a, a, z1), (-a, a, z1)], (0, 0, -1))
    o.polygon("leg", [(-a, -a, z1), (a, -a, z1 + 2 * a), (a, a, z1 + 2 * a), (-a, a, z1)], (-q, 0, q))
    o.polygon("leg", [(a, -a, z1 + 2 * a), (3 * a, -a, z1), (3 * a, a, z1), (a, a, z1 + 2 * a)], (q, 0, q))
    for y in (-a, a):
        o.polygon(sides, [(-a, y, z1), (3 * a, y, z1), (a, y, z1 + 2 * a)], (0, y / a, 0))

    # Prism 2: hypotenuse at z2, x in [a, 3a], y in [-a, 3a], edge at (x, a, z2 - 2a).
    o.polygon("window", [(a, -a, z2), (3 * a, -a, z2), (3 * a, 3 * a, z2), (a, 3 * a, z2)], (0, 0, 1))
    o.polygon("leg", [(a, -a, z2), (3 * a, -a, z2), (3 * a, a, z2 - 2 * a), (a, a, z2 - 2 * a)], (0, -q, -q))
    o.polygon("leg", [(a, a, z2 - 2 * a), (3 * a, a, z2 - 2 * a), (3 * a, 3 * a, z2), (a, 3 * a, z2)], (0, q, -q))
    for x in (a, 3 * a):
        o.polygon(sides, [(x, -a, z2), (x, 3 * a, z2), (x, a, z2 - 2 * a)], ((x - 2 * a) / a, 0, 0))
    if prism.groove:
        d = prism.groove
        o.polygon(sides, [(a, -a, z1), (a, a, z1), (a, a, z1 + d), (a, -a, z1 + d)])
        o.polygon(sides, [(a, a, z2), (3 * a, a, z2), (3 * a, a, z2 - d), (a, a, z2 - d)])


def write(path, ar=b.MGF2, picture=None, tan=(.06, .06), housing=True, black=.03, prism=None, eyepiece=b.CLASSIC, objective=b.OBJECTIVE):
    """Write the Porro barrel as a CS184_OPTICS file. picture: PFM file seen over tan around the axis."""
    prism = prism or Porro()
    o = Shifted()
    base = ("bk7", "bak4", "f2", "sf10", "silica", "mgf2", "tantala", "silver")
    seen = set(base)
    for name in base:
        o.index(name)
    for _, _, g in objective:
        if g != "air" and g not in seen:
            o.index(g)
            seen.add(g)
    o.add("diffuse", "black", black)
    front = bs.lens_group(o, objective, b.HALF_OBJECTIVE, "objective", ar, "black")
    o.shift = prism.shift
    edges = bs.eyepiece_housing(o, eyepiece, ar, 0, 0, part="lenses")
    back = edges[1]
    o.shift = np.zeros(3)
    prism_pair(o, prism, ar)
    a = prism.a
    if housing:
        wide, inner = 6 * a, 13.15
        ho, tight = b.HALF_OBJECTIVE, .996
        z_shelf = prism.z0 - prism.gap / 2
        z_back = back[-1] + prism.shift[2]
        ring = lambda z, r0, r1=wide: o.cone("black", (z, r0), (z, r1))

        ring(front[0], ho * tight)
        ring(front[-1], ho * tight, inner)  # Prism 2 reaches z = 5.43 beside it.
        ring(-.5, b.APERTURE)
        o.tube("black", -.5, z_shelf, inner)

        # Shelf plate with three square holes at (0, 0), (2a, 0) and (2a, 2a).
        h = .995 * a
        cuts = [a - wide, -h, h, 2 * a - h, 2 * a + h, a + wide]
        holes = {(1, 1), (3, 1), (3, 3)}
        for i in range(5):
            for j in range(5):
                if (i, j) not in holes:
                    x0, x1, y0, y1 = cuts[i], cuts[i + 1], cuts[j], cuts[j + 1]
                    o.polygon("black", [(x0, y0, z_shelf), (x1, y0, z_shelf), (x1, y1, z_shelf), (x0, y1, z_shelf)])

        o.shift = np.array([2 * a, 2 * a, 0.])
        o.tube("black", z_shelf, z_back, inner)

        o.shift = prism.shift
        bs.eyepiece_housing(o, eyepiece, ar, inner, wide, tight=tight, part="rings", edges=edges)

        o.shift = np.array([a, a, 0.])
        o.tube("black", -.5, z_back, 4 * a)
        o.shift = np.zeros(3)
    if picture:
        o.add("picture", str(picture), *map(float, tan))
    o.write(path)
    return o


def eye(prism=None, z=b.EYE):
    """Camera position in the renderer, looking along +z."""
    prism = prism or Porro()
    return (prism.shift + (0, 0, z)) * bs.TURN
