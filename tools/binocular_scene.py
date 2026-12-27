"""Write the binocular barrel of tools/binocular.py as a CS184_OPTICS file for the spectral renderer.

The eye sits at the exit pupil and looks towards -z, so the outside world is met along -z of the barrel.
The renderer's picture lies along +z, so everything is turned half a turn about the y axis: (x, y, z) -> (-x, y, -z).
"""
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import binocular as b

BANDS = np.arange(385, 776, 10) / 1000
TURN = np.array([-1., 1., -1.])


def pfm(path, image):
    """Row 0 of image is the lowest, column 0 is at -x."""
    image = np.asarray(image, "<f4")
    with open(path, "wb") as f:
        f.write(f"PF\n{image.shape[1]} {image.shape[0]}\n-1.0\n".encode() + image.tobytes())


class Optics:
    def __init__(self, turn=TURN):
        self.lines, self.turn = [], turn
        self.index("air")

    def index(self, name):
        n = np.broadcast_to(b.index(name, BANDS), 40)
        if np.iscomplexobj(n):
            self.add("metal", name, *n.real, *n.imag)
        else:
            self.add("index", name, *n)

    def add(self, *words):
        self.lines.append(" ".join(w if isinstance(w, str) else f"{w:.9g}" for w in words))

    def surface(self, name, front, back, layers=()):
        """layers: from the front side."""
        self.add("surface", name, front, back, *(v for m, d in layers for v in (m, float(d))))

    def triangle(self, name, p, q, r, normal=None):
        p, q, r = (np.asarray(v, float) * self.turn for v in (p, q, r))
        if normal is not None and np.dot(np.cross(q - p, r - p), np.asarray(normal) * self.turn) < 0:
            q, r = r, q
        self.add("tri", name, *p, *q, *r)

    def polygon(self, name, points, normal=None):
        for i in range(1, len(points) - 1):
            self.triangle(name, points[0], points[i], points[i + 1], normal)

    def cap(self, name, vertex, radius, half):
        """A lens face on the z axis, bulging towards the outside world when radius > 0."""
        centre = np.array([0, 0, vertex + radius]) * self.turn
        self.add("cap", name, *centre, abs(radius), 0., 0., -math.copysign(1, radius) * self.turn[2], half)

    def tube(self, name, z0, z1, radius, n=96):
        self.cone(name, (z0, radius), (z1, radius), n)

    def cone(self, name, a, c, n=96):
        """Surface between two rings (z, radius). Equal z gives a flat ring."""
        t = 2 * np.pi * np.arange(n + 1) / n
        ring = lambda z, r: np.stack([r * np.cos(t), r * np.sin(t), 0 * t + z], -1)
        p, q = ring(*a), ring(*c)
        for i in range(n):
            self.polygon(name, [p[i], p[i + 1], q[i + 1], q[i]] if a[1] and c[1] else [p[i], p[i + 1], q[i]] if a[1] else [p[i], q[i + 1], q[i]])

    def write(self, path):
        Path(path).write_text("\n".join(self.lines) + "\n")


def lens_group(o, rows, half, tag, ar, black):
    before = "air"
    for k, (z, radius, glass) in enumerate(rows):
        # The normal of a cap points away from its centre: towards the world when radius > 0.
        stack = ar if before == "air" else ar[::-1] if glass == "air" else ()  # listed from the world side
        name = f"{tag}{k}"
        if radius > 0:
            o.surface(name, before, glass, stack)
        else:
            o.surface(name, glass, before, stack[::-1])
        o.cap(name, z, radius, half)
        before = glass
    sag = lambda r: r - math.copysign(math.sqrt(r * r - half * half), r)
    edges = [z + sag(r) for z, r, _ in rows]
    # Blackened rims, just inside the faces so that no ray slips past an edge.
    for (z0, z1, row) in zip(edges, edges[1:], rows):
        if row[2] != "air":
            o.tube(black, z0, z1, half * .998)
    return edges


def eyepiece_housing(o, eyepiece, ar, inner, outer, black="black", tight=.996, part="all", edges=None):
    """Write the eyepiece lens groups and housing rings (shared by roof and Porro writers).

    part="lenses" emits the lens groups (with flattener tagged "flattener" if present) and returns (before_edges, back_edges).
    part="rings" emits the stop ring and edge rings using `edges` from part="lenses".
    """
    if part in ("all", "lenses"):
        before_edges = lens_group(o, eyepiece.before, eyepiece.half_before, "flattener", ar, black) if eyepiece.before else None
        back_edges = lens_group(o, eyepiece.rows, eyepiece.half, "eyepiece", ar, black)
        edges = (before_edges, back_edges)
    if part in ("all", "rings"):
        before_edges, back_edges = edges
        ring = lambda z, r0, r1: o.cone(black, (z, r0), (z, r1))
        ring(eyepiece.stop[0], eyepiece.stop[1], inner)
        if before_edges:
            ring(before_edges[0], eyepiece.half_before * tight, inner)
            if abs(before_edges[-1] - eyepiece.stop[0]) > 1e-9:
                ring(before_edges[-1], eyepiece.half_before * tight, inner)
        ring(back_edges[0], eyepiece.half * tight, inner)
        ring(back_edges[-1], eyepiece.half * tight, outer)
    return edges


def prism_pair(o, prism, ar, sides="black"):
    """Both prisms, with ground flanks of the diffuse material `sides`."""
    if prism.mirror_layers:
        raise ValueError("prism_pair does not support mirror_layers (the renderer accepts at most 8 coating layers per surface)")
    o.surface("window", "air", prism.glass, ar)
    o.surface("silvered", prism.glass, "silver")
    o.surface("roof", prism.glass, "air", prism.phase)  # Its phase is handled outside the renderer.
    a = prism.a
    p3 = lambda x, yz: np.array([x, yz[0], yz[1]])

    # Pechan prism: corners 0 = A/B, 1 = A/C, 2 = B/C.
    c = prism.pechan
    for name, (i, j), key in (("window", (0, 1), "A"), ("window", (0, 2), "B"), ("silvered", (1, 2), "C")):
        n = prism.planes[key][1]
        o.polygon(name, [p3(-a, c[i]), p3(a, c[i]), p3(a, c[j]), p3(-a, c[j])], -n if name == "silvered" else n)
    for x in (-a, a):
        o.polygon(sides, [p3(x, q) for q in c], (x, 0, 0))

    # Schmidt prism: corners 0 = D/ridge, 1 = D/E, 2 = E/ridge. The roof falls away from the ridge on both sides.
    c, n = prism.schmidt, prism.planes
    def on(k1, k2, x):
        """Point at a given x on two planes."""
        (p, u), (q, v) = n[k1], n[k2]
        yz = np.linalg.solve(np.array([u[1:], v[1:]]), [u @ p - u[0] * x, v @ q - v[0] * x])
        return p3(x, yz)
    d0, e0 = p3(0, c[0]), p3(0, c[2])
    for face, x in (("R", a), ("L", -a)):
        o.polygon("roof", [d0, on(face, "D", x), on(face, "E", x), e0], -n[face][1])
        o.polygon(sides, [on(face, "D", x), p3(x, c[1]), on(face, "E", x)], (x, 0, 0))
    o.polygon("window", [d0, on("R", "D", a), p3(a, c[1]), p3(-a, c[1]), on("L", "D", -a)], n["D"][1])
    o.polygon("window", [e0, on("R", "E", a), p3(a, c[1]), p3(-a, c[1]), on("L", "E", -a)], n["E"][1])


def write(path, ar=b.MGF2, picture=None, tan=(.06, .06), housing=True, black=.03, prism=None, eyepiece=b.CLASSIC, objective=b.OBJECTIVE):
    """picture: a PFM file name, seen over the angles tan around the axis."""
    prism = prism or b.Prism(**b.PRISM)
    o = Optics()
    base = ("bk7", "bak4", "f2", "sf10", "silica", "mgf2", "tantala", "silver")
    seen = set(base)
    for name in base:
        o.index(name)
    for _, _, g in objective:
        if g != "air" and g not in seen:
            o.index(g)
            seen.add(g)
    o.add("diffuse", "black", black)
    front = lens_group(o, objective, b.HALF_OBJECTIVE, "objective", ar, "black")
    edges = eyepiece_housing(o, eyepiece, ar, 0, 0, part="lenses")
    back = edges[1]
    prism_pair(o, prism, ar)
    a = prism.a
    if housing:
        wide = 2.8 * a  # Clears the prism corners
        ho, tight = b.HALF_OBJECTIVE, .996
        ring = lambda z, inner, outer=wide: o.cone("black", (z, inner), (z, outer))
        ring(front[0], ho * tight), ring(front[-1], ho * tight)
        ring(-.5, b.APERTURE)  # Aperture stop just in front of the objective
        eyepiece_housing(o, eyepiece, ar, wide, wide, tight=tight, part="rings", edges=edges)
        o.tube("black", -12, back[-1], wide)
        ring(-12, ho + 2)
        # Mount around the prism pair: light may only enter through face A and leave through face E.
        square = [(-a, -a), (a, -a), (a, a), (-a, a)]
        for z, half in ((prism.z0 - .01, a * .995), (prism.end + .01, a * .995)):
            for (x0, y0), (x1, y1) in zip(square, square[1:] + square[:1]):
                s, w = half / a, wide * 1.45 / a
                o.polygon("black", [(x0 * s, y0 * s, z), (x1 * s, y1 * s, z), (x1 * w, y1 * w, z), (x0 * w, y0 * w, z)])
    if picture:
        o.add("picture", str(picture), *map(float, tan))
    o.write(path)
    return o


def eye(z=b.EYE):
    """Camera position in the renderer, looking along +z."""
    return np.array([0, 0, z]) * TURN
