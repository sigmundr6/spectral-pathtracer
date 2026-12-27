"""One barrel of a small 8x25 Abbe-Koenig roof prism binocular using the lenses of tools/binocular.py.

Lengths are millimetres. Light travels along +z, y is up. The prism is one cemented block: the light enters
square on, reflects from a face 30 degrees to the axis, from a roof whose ridge runs along the axis, and from
a second 30 degree face, then leaves on the line it came in on. Every reflection is total, so no face is silvered.
"""
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import binocular as b
import binocular_scene as bs
import porro as pr

ROOF_COS = math.sqrt(3 / 8)  # Incidence on each roof face along the axis: 52.2 degrees
# Phase coating for that angle, listed from the glass: the roof faces stay within 1.5 degrees of a perfect mirror, 420-680 nm.
PHASE = (("tantala", 19.3), ("mgf2", 70.1), ("tantala", 33.8), ("mgf2", 130.2), ("tantala", 75.5))


class AbbeKoenig:
    """`a` is the half height of the entrance face, z0 its position. The ridge lies 3 a below the axis."""

    def __init__(self, a=10.5, z0=50., glass="bak4", phase=()):
        self.a, self.z0, self.glass, self.phase = a, z0, glass, tuple(phase)
        self.length = 4 * math.sqrt(3) * a
        self.end = z0 + self.length
        self.path = 6 * math.sqrt(3) * a
        # Eyepiece shift that keeps the focus: air + glass / n is the same as with the Schmidt-Pechan pair,
        # whose 45 degree air gap counts too.
        ref = b.Prism(**b.PRISM)
        n = b.index("bak4", .55), b.index(glass, .55)
        self.shift = np.array([0, 0, self.length - (ref.end - ref.z0) + ref.gap * math.sqrt(2) + ref.path / n[0] - self.path / n[1]])
        r, q = math.sqrt(.5), math.sqrt(3) / 2
        at = lambda y, z: np.array([0, y, z])
        self.planes = dict(  # (point, outward normal)
            A=(at(0, z0), np.array([0, 0, -1.])), B=(at(a, z0), np.array([0, q, .5])),
            C=(at(a, self.end), np.array([0, q, -.5])), D=(at(0, self.end), np.array([0, 0, 1.])),
            R=(at(-3 * a, z0), np.array([r, -r, 0])), L=(at(-3 * a, z0), np.array([-r, -r, 0])))
        # Slanted ends, clear of the beam: from the lower edge of each window to the ridge.
        self.foot = z0 + 2 * a

    def outline(self):
        """(y, z) corners: entrance top, notch, exit top, exit bottom, ridge end, ridge start, entrance bottom."""
        a, z0, z1 = self.a, self.z0, self.end
        return [(a, z0), (-a, (z0 + z1) / 2), (a, z1), (-a, z1), (-3 * a, z0 + z1 - self.foot), (-3 * a, self.foot), (-a, z0)]

    def trace(self, rays, ar=(), polar=True):
        a, z0, z1, margin = self.a, self.z0, self.end, 1e-6

        def go(k):
            p, n = self.planes[k]
            rays.step(rays.plane_t(p, n))
            x, y, z = rays.o.T
            rays.ok &= (abs(x) <= a + margin) & (abs(y) <= a + margin)
            return n

        rays.turn(go("A"), self.glass, ar, polar=polar)
        rays.turn(go("B"), "air", (), True, polar)
        tr, tl = (rays.plane_t(*self.planes[k]) for k in "RL")
        self.right = (tr < tl)[:, 0]  # Which roof face each ray meets first
        for first in (True, False):
            n = np.where((self.right == first)[:, None], self.planes["R"][1], self.planes["L"][1])
            rays.step(rays.plane_t(self.planes["R"][0], n))
            x, y, z = rays.o.T
            rays.ok &= (abs(x) <= a + margin) & (z > self.foot) & (z < z0 + z1 - self.foot)
            rays.turn(n, "air", self.phase, True, polar)
        rays.turn(go("C"), "air", (), True, polar)
        rays.turn(go("D"), "air", ar[::-1], polar=polar)
        rays.o = rays.o - self.shift


def prism_block(o, prism, ar, sides="black"):
    """The prism with AR-coated windows, bare 30 degree faces, the roof and blackened sides."""
    o.surface("window", "air", prism.glass, ar)
    o.surface("leg", "air", prism.glass)
    o.surface("roof", prism.glass, "air", prism.phase)
    a, q = prism.a, math.sqrt(3) / 2
    top0, notch, top1, low1, foot1, foot0, low0 = prism.outline()
    p = lambda x, yz: (x, yz[0], yz[1])
    # A slanted end meets each roof face where y = -3 a + |x|.
    up = lambda low, foot: (-2 * a, foot[1] + (low[1] - foot[1]) / 2)
    side0, side1 = up(low0, foot0), up(low1, foot1)
    quad = lambda name, c, d, n: o.polygon(name, [p(-a, c), p(a, c), p(a, d), p(-a, d)], n)
    quad("window", low0, top0, (0, 0, -1))
    quad("leg", top0, notch, (0, q, .5))
    quad("leg", notch, top1, (0, q, -.5))
    quad("window", top1, low1, (0, 0, 1))
    for s in (-1, 1):
        o.polygon("roof", [p(0, foot0), p(0, foot1), p(s * a, side1), p(s * a, side0)], (-s, 1, 0))
        x = s * a  # Two convex halves, split at the notch
        middle = (-2 * a, notch[1])
        o.polygon(sides, [p(x, top0), p(x, notch), p(x, middle), p(x, side0), p(x, low0)], (s, 0, 0))
        o.polygon(sides, [p(x, notch), p(x, top1), p(x, low1), p(x, side1), p(x, middle)], (s, 0, 0))
    for low, foot, side, z in ((low0, foot0, side0, -1), (low1, foot1, side1, 1)):
        o.polygon(sides, [p(-a, low), p(a, low), p(a, side), p(0, foot), p(-a, side)], (0, -1, z))


def write(path, ar=b.MGF2, black=.03, prism=None, eyepiece=b.CLASSIC, objective=b.OBJECTIVE, housing=True):
    """Write the Abbe-Koenig barrel as a CS184_OPTICS file."""
    prism = prism or AbbeKoenig()
    o = pr.Shifted()
    for name in dict.fromkeys(("bk7", "bak4", "f2", "sf10", "silica", "mgf2", "tantala", "silver", *(g for _, _, g in objective if g != "air"))):
        o.index(name)
    o.add("diffuse", "black", black)
    front = bs.lens_group(o, objective, b.HALF_OBJECTIVE, "objective", ar, "black")
    o.shift = prism.shift
    edges = bs.eyepiece_housing(o, eyepiece, ar, 0, 0, part="lenses")
    o.shift = np.zeros(3)
    prism_block(o, prism, ar)
    if housing:
        a = prism.a
        wide, ho, tight = 4 * a, b.HALF_OBJECTIVE, .996
        ring = lambda z, r0, r1=wide: o.cone("black", (z, r0), (z, r1))
        ring(front[0], ho * tight), ring(front[-1], ho * tight)
        ring(-.5, b.APERTURE)
        o.tube("black", -12, edges[1][-1] + prism.shift[2], wide)
        ring(-12, ho + 2)
        square = [(-a, -a), (a, -a), (a, a), (-a, a)]
        for z in (prism.z0 - .01, prism.end + .01):
            for (x0, y0), (x1, y1) in zip(square, square[1:] + square[:1]):
                s, w = .995, wide * 1.45 / a
                o.polygon("black", [(x0 * s, y0 * s, z), (x1 * s, y1 * s, z), (x1 * w, y1 * w, z), (x0 * w, y0 * w, z)])
        o.shift = prism.shift
        bs.eyepiece_housing(o, eyepiece, ar, wide, wide, tight=tight, part="rings", edges=edges)
        o.shift = np.zeros(3)
    o.write(path)
    return o


def eye(prism=None, z=b.EYE):
    """Camera position in the renderer, looking along +z."""
    return (np.array([0, 0, z]) + (prism or AbbeKoenig()).shift) * bs.TURN
