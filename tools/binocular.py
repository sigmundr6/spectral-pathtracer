"""One barrel of a small 8x30 roof prism binocular: glass, shapes, coatings and a double precision ray trace.

Lengths are millimetres. Light travels along +z, y is up, and the axis is x = y = 0.
Rays carry optical path length and a 3 x 3 complex matrix for the electric field, so the two halves
of the roof keep their own polarisation and phase.
"""
from collections import namedtuple
import math
import numpy as np

# Schott catalogue Sellmeier terms (B, C in square micrometres).
GLASS = {
    "bk7": ((1.03961212, .00600069867), (.231792344, .0200179144), (1.01046945, 103.560653)),
    "bak4": ((1.28834642, .00779980626), (.132817724, .0315631177), (.945395373, 105.965875)),
    "f2": ((1.34533359, .00997743871), (.209073176, .0470450767), (.937357162, 111.886764)),
    "sf10": ((1.62153902, .0122241457), (.256287842, .0595736775), (1.64447552, 147.468793)),
    "fk51a": ((.971247817, .00472301995), (.216901417, .0153575612), (.904651666, 168.68133)),
    "kzfs2": ((1.23697554, .00747170505), (.153569376, .0308053556), (.903976272, 70.1731084)),
    "silica": ((.6961663, .0684043**2), (.4079426, .1162414**2), (.8974794, 9.896161**2)),
    "mgf2": ((.48755108, .04338408**2), (.39875031, .09461442**2), (2.3120353, 23.793604**2)),
}
TANTALA = np.array("""2.2996 2.2704 2.2469 2.2276 2.2116 2.1981 2.1866 2.1767 2.1681 2.1607 2.1541 2.1483 2.1431
2.1385 2.1343 2.1306 2.1272 2.1241 2.1214 2.1188 2.1165 2.1143 2.1124""".split(), float)


ALUMINIUM_N = np.array("""0.437 0.488 0.541 0.6 0.668 0.739 0.813 0.888 0.973 1.058 1.158
1.262 1.366 1.494 1.627 1.768 1.921 2.085 2.267 2.467 2.654 2.767""".split(), float)
ALUMINIUM_K = np.array("""4.587 4.836 5.084 5.333 5.575 5.815 6.048 6.281 6.512 6.743 6.965
7.185 7.406 7.61 7.804 7.982 8.142 8.288 8.388 8.447 8.465 8.354""".split(), float)


def index(name, um):
    if name == "air":
        return 1.
    if name == "tantala":
        return np.interp(um, np.arange(.36, .801, .02), TANTALA)
    if name == "silver":  # Close to Johnson and Christy near 550 nm, linear in between.
        return np.interp(um, (.4, .45, .5, .55, .6, .65, .7, .8), (.05, .04, .05, .06, .055, .05, .04, .035)) + \
            1j * np.interp(um, (.4, .45, .5, .55, .6, .65, .7, .8), (2.1, 2.65, 3.13, 3.59, 4.01, 4.41, 4.80, 5.45))
    if name == "aluminium":  # Rakic 1995 table, 0.38 to 0.80 um in steps of 0.02 um.
        wl = np.arange(.38, .801, .02)
        return np.interp(um, wl, ALUMINIUM_N) + 1j * np.interp(um, wl, ALUMINIUM_K)
    return np.sqrt(1 + sum(b * um**2 / (um**2 - c) for b, c in GLASS[name]))


def amplitudes(n0, n2, layers, c, um):
    """Field reflection and transmission (rs, rp, ts, tp) of a stack listed from the incident side.

    exp(-iwt), N = n + ik. The p axis is k x s before and after, so a perfect mirror has rs = -1, rp = +1.
    layers: (index, nanometres). Transmission is scaled so that |t|^2 is the transmitted power.
    """
    kx2 = (n0**2) * (1 - c**2)
    chain = [n0, *[n for n, _ in layers], n2]
    root = lambda n: (lambda q: np.where(q.imag < 0, -q, q))(np.sqrt(np.asarray(n**2 - kx2, complex)))
    q = [root(n) for n in chain]
    out = []
    for pol in "sp":
        y = [a if pol == "s" else n**2 / a for n, a in zip(chain, q)]
        A, B = 1 + 0j * c, y[-1] + 0j * c
        for (n, d), qj, yj in zip(layers[::-1], q[-2:0:-1], y[-2:0:-1]):
            phi = 2 * np.pi * qj * d / (1000 * um)
            A, B = np.cos(phi) * A - 1j / yj * np.sin(phi) * B, np.cos(phi) * B - 1j * yj * np.sin(phi) * A
        r = (y[0] * A - B) / (y[0] * A + B)
        t = 2 * np.sqrt(np.maximum(y[0].real, 0) * np.maximum(y[-1].real, 0)) / (y[0] * A + B)
        out += [r if pol == "s" else -r, t]
    return out[0], out[2], out[1], out[3]


dot = lambda a, b: (a * b).sum(-1, keepdims=True)


class Rays:
    def __init__(self, o, d, um, medium="air"):
        self.o, self.d, self.um = np.array(o, float), np.array(d, float), um
        self.opl, self.ok = np.zeros(len(self.o)), np.ones(len(self.o), bool)
        self.P = np.repeat(np.eye(3, dtype=complex)[None], len(self.o), 0)
        self.medium = medium

    def step(self, t):
        self.o = self.o + self.d * t
        self.opl = self.opl + (np.real(index(self.medium, self.um)) * t)[:, 0]

    def plane_t(self, point, normal):
        return dot(point - self.o, normal) / dot(self.d, normal)

    def turn(self, n, beyond, layers=(), reflect=False, polar=True):
        """Refract into `beyond`, or reflect from it. n points any way. Layers are listed from this side."""
        n = np.broadcast_to(n, self.d.shape)
        n = np.where(dot(n, self.d) > 0, n, -n)
        c = np.minimum(dot(n, self.d), 1)
        n0, n2 = index(self.medium, self.um), index(beyond, self.um)
        if reflect:
            out = self.d - 2 * c * n
        else:
            eta = n0 / n2
            root = 1 - eta**2 * (1 - c**2)
            self.ok &= root[:, 0] > 0
            out = eta * self.d + (np.sqrt(np.maximum(root, 0)) - eta * c) * n
        if polar:
            s = np.cross(self.d, n)
            size = np.linalg.norm(s, axis=-1, keepdims=True)
            other = np.cross(self.d, np.where(abs(self.d[:, :1]) < .7, [[1., 0, 0]], [[0, 1., 0]]))
            other /= np.linalg.norm(other, axis=-1, keepdims=True)
            s = np.where(size > 1e-9, s / np.maximum(size, 1e-30), other)
            rs, rp, ts, tp = amplitudes(n0, n2, [(index(m, self.um), d) for m, d in layers], c[:, 0], self.um)
            a, b = (rs, rp) if reflect else (ts, tp)
            p0, p1 = np.cross(self.d, s), np.cross(out, s)
            J = a[:, None, None] * s[:, :, None] * s[:, None, :] + b[:, None, None] * p1[:, :, None] * p0[:, None, :]
            self.P = J @ self.P
        self.d = out
        if not reflect:
            self.medium = beyond

    def sphere(self, vertex, radius, half, beyond, layers=(), polar=True):
        """A lens face with its vertex at z = vertex and its centre at vertex + radius."""
        if np.isinf(radius):
            t, n = self.plane_t(np.array([0, 0, vertex]), np.array([0, 0, 1.])), np.array([0, 0, 1.])
        else:
            s = self.o - [0, 0, vertex + radius]
            b = dot(s, self.d)
            q = b**2 - dot(s, s) + radius**2
            self.ok &= q[:, 0] > 0
            t = -b - np.sign(radius) * np.sqrt(np.maximum(q, 0))
            n = (s + self.d * t) / radius
        self.step(t)
        self.ok &= np.hypot(self.o[:, 0], self.o[:, 1]) <= half
        self.turn(n, beyond, layers, polar=polar)


class Prism:
    """Schmidt-Pechan pair. `a` is the half height of the entrance face, z0 its position, gap the air space."""

    def __init__(self, a, z0, gap=.05, glass="bak4", mirror="silver", phase=(), mirror_layers=()):
        self.a, self.z0, self.gap, self.glass, self.mirror = a, z0, gap, glass, mirror
        self.phase, self.mirror_layers = tuple(phase), tuple(mirror_layers)
        r, c, s = np.sqrt(.5), np.cos(np.pi / 8), np.sin(np.pi / 8)
        # This shift of the second prism opens the gap and keeps the exit beam on the axis.
        at = lambda y, z: np.array([0, y, z0 + z])
        moved = lambda y, z: at(y + gap * (np.sqrt(2) - 1), z + gap)
        self.planes = dict(  # (point, outward normal)
            A=(at(0, 0), np.array([0, 0, -1.])), B=(at(a, 0), np.array([0, r, r])), C=(at(-a, 0), np.array([0, -c, -s])),
            D=(moved(a, 0), np.array([0, -r, -r])), E=(moved(0, (1 + np.sqrt(2)) * a), np.array([0, 0, 1.])),
            R=(moved(a, 0), np.array([r, r * c, -r * s])), L=(moved(a, 0), np.array([-r, r * c, -r * s])))
        q = 1 + np.sqrt(2)
        self.pechan = np.array([(a, 0), (-a, 0), (-q * a, (q + 1) * a)]) + (0, z0)  # (y, z) corners
        self.schmidt = np.array([(a, 0), (-np.sqrt(2) * a, q * a), (2 * a, q * a)]) + (gap * (np.sqrt(2) - 1), z0 + gap)
        self.end = z0 + gap + q * a
        self.path = (2 + np.sqrt(2) + 4 + 2 * np.sqrt(2) - 1) * a  # Glass length: 3.414 a and 5.828 a

    def inside(self, rays, body, margin=1e-6):
        for k in body:
            p, n = self.planes[k]
            rays.ok &= dot(rays.o - p, n)[:, 0] < margin
        rays.ok &= abs(rays.o[:, 0]) <= self.a

    def trace(self, rays, ar=(), polar=True):
        def go(k, body):
            p, n = self.planes[k]
            rays.step(rays.plane_t(p, n))
            self.inside(rays, body)
            return n
        rays.turn(go("A", "BC"), self.glass, ar, polar=polar)
        rays.turn(go("B", "AC"), "air", ar[::-1], True, polar)
        if self.mirror_layers:
            rays.turn(go("C", "AB"), "air", self.mirror_layers, True, polar)
        else:
            rays.turn(go("C", "AB"), self.mirror, (), True, polar)
        rays.turn(go("B", "AC"), "air", ar[::-1], polar=polar)
        rays.turn(go("D", "ERL"), self.glass, ar, polar=polar)
        rays.turn(go("E", "DRL"), "air", ar[::-1], True, polar)
        tr, tl = (rays.plane_t(*self.planes[k]) for k in "RL")
        self.right = (tr < tl)[:, 0]  # Which roof face each ray meets first
        for first in (True, False):
            pick = self.right == first
            n = np.where(pick[:, None], self.planes["R"][1], self.planes["L"][1])
            p = self.planes["R"][0]  # Both faces pass through the ridge.
            rays.step(rays.plane_t(p, n))
            self.inside(rays, "DERL")
            rays.turn(n, "air", self.phase, True, polar)
        rays.turn(go("D", "ERL"), "air", ar[::-1], True, polar)
        rays.turn(go("E", "DRL"), "air", ar[::-1], polar=polar)

    def slab(self, rays, polar=False):
        """The same glass unfolded into a flat block, which gives the same image without the turns."""
        n = np.array([0, 0, 1.])
        rays.step(rays.plane_t(np.array([0, 0, self.z0]), n))
        rays.turn(n, self.glass, polar=polar)
        rays.step(rays.plane_t(np.array([0, 0, self.z0 + self.path]), n))
        rays.turn(n, "air", polar=polar)


# The barrel. Lens rows: vertex z, radius of curvature, glass behind the face. Fitted for sharp focus at 550 nm.
APERTURE, HALF_OBJECTIVE, HALF_EYEPIECE = 12.5, 13., 9.
OBJECTIVE = ((0., 85.77, "bk7"), (5., -53.16, "f2"), (7.5, -171.95, "air"))
ED_OBJECTIVE = ((0., 69.7, "fk51a"), (5.5, -50.03, "air"), (5.9, -49.43, "kzfs2"), (8.4, -262.16, "air"))
PRISM = dict(a=11.5, z0=30., gap=.05)
FOLD = 78.52691  # The folded prism and its air gap shorten the barrel by this much against a flat block of the same glass.
FOCUS = 95.06  # Where the objective forms its image at 550 nm
FIELD_STOP = 6.84  # Radius at the focus: 3 degrees either side.
EYEPIECE = tuple((185.22722 - FOLD + z, r, g) for z, r, g in (
    (0., 169.36, "sf10"), (1.5, 21.08, "bak4"), (7.1, -17.51, "air"), (7.5, 19.50, "bak4"), (13.1, -28.49, "sf10"), (14.6, -93.93, "air")))
EYE = EYEPIECE[-1][0] + 14.13  # Exit pupil
MGF2 = (("mgf2", 100.),)  # Listed from the air
# Roof coating, listed from the glass, in nanometres. Fitted for a half turn between s and p, see phase_error.
PHASE = (("tantala", 23.5), ("mgf2", 59.4), ("tantala", 38.1), ("mgf2", 141.9), ("tantala", 65.2))

Eyepiece = namedtuple("Eyepiece", ("before", "rows", "half", "half_before", "stop", "eye"))
CLASSIC = Eyepiece((), EYEPIECE, HALF_EYEPIECE, 0., (FOCUS, FIELD_STOP), EYE)
CONTROL = Eyepiece(
    (),
    tuple((FOCUS + z, r, g) for z, r, g in (
        (8.276, -127.55, "sf10"), (9.776, 28.17, "bak4"), (20.796, -16.11, "air"),
        (21.096, 18.09, "bak4"), (28.396, -20.02, "sf10"), (29.896, -126.23, "air"))),
    10.8, 0., (FOCUS, 6.86), FOCUS + 44.3)
_FLAT_BEFORE = tuple((FOCUS + z, r, g) for z, r, g in ((-3.603, -13.33, "bk7"), (-2.103, 17.54, "air")))
_FLAT_STOP_Z = _FLAT_BEFORE[-1][0] + _FLAT_BEFORE[-1][1] - math.sqrt(_FLAT_BEFORE[-1][1]**2 - 8.2**2)
# The image falls inside the glass of the first doublet, so the stop is the rim of the flattener (back edge, r = 8.2).
FLAT = Eyepiece(
    _FLAT_BEFORE,
    tuple((FOCUS + z, r, g) for z, r, g in (
        (-0.663, 52.36, "sf10"), (0.837, 289.26, "bak4"), (11.837, -12.61, "air"),
        (29.447, 25.47, "bak4"), (37.607, -13.87, "sf10"), (39.107, -27.7, "air"))),
    10.8, 8.2, (_FLAT_STOP_Z, 8.2), FOCUS + 56.6)
_FLAT_ED_BEFORE = tuple((FOCUS + z, r, g) for z, r, g in ((-3.704, -10.5, "bk7"), (-2.204, 20.02, "air")))
_FLAT_ED_STOP_Z = _FLAT_ED_BEFORE[-1][0] + _FLAT_ED_BEFORE[-1][1] - math.sqrt(_FLAT_ED_BEFORE[-1][1]**2 - 8.8**2)
FLAT_ED = Eyepiece(
    _FLAT_ED_BEFORE,
    tuple((FOCUS + z, r, g) for z, r, g in (
        (-0.741, 52.29, "sf10"), (0.759, 297.42, "bak4"), (9.218, -11.94, "air"),
        (29.128, 19.93, "bak4"), (38.511, -13.21, "sf10"), (40.011, -32.07, "air"))),
    10.8, 8.8, (_FLAT_ED_STOP_Z, 8.8), FOCUS + 57.0)


def barrel(rays, phase=(), ar=MGF2, polar=True, prism=None, eyepiece=CLASSIC, objective=OBJECTIVE):
    """Trace rays from in front of the objective to the plane of the exit pupil."""
    prism = prism or Prism(phase=phase, **PRISM)

    def trace_lenses(rows, half):
        before = "air"
        for z, radius, glass in rows:
            stack = ar if before == "air" else ar[::-1] if glass == "air" else ()
            rays.sphere(z, radius, half, glass, stack, polar)
            before = glass

    trace_lenses(objective, HALF_OBJECTIVE)
    prism.trace(rays, ar, polar)
    if eyepiece.before:
        trace_lenses(eyepiece.before, eyepiece.half_before)
    stop_z, stop_r = eyepiece.stop
    rays.step(rays.plane_t(np.array([0, 0, stop_z]), np.array([0, 0, 1.])))
    rays.ok &= np.hypot(rays.o[:, 0], rays.o[:, 1]) < stop_r * 1.05
    trace_lenses(eyepiece.rows, eyepiece.half)
    rays.step(rays.plane_t(np.array([0, 0, eyepiece.eye]), np.array([0, 0, 1.])))
    return prism


ROOF_COS = np.sqrt(.5) * np.cos(np.pi / 8)  # Incidence on each roof face along the axis: 49.2 degrees


def phase_error(layers, um, c=ROOF_COS, glass="bak4"):
    """How far, in degrees, the p - s phase difference of one roof face is from the half turn of a perfect mirror."""
    rs, rp, _, _ = amplitudes(index(glass, um), 1., [(index(m, um), d) for m, d in layers], np.asarray(c, float), um)
    return np.degrees(np.angle(-rp / rs))


def pupil_field(um, n=128, **options):
    """Field (n, n, 2 out, 2 in) across the entrance pupil for a distant point on the axis, zero outside it."""
    g = (np.arange(n) + .5) / n * 2 - 1
    x, y = np.meshgrid(g, g)
    o = np.stack([x.ravel() * APERTURE, y.ravel() * APERTURE, np.full(n * n, -5.)], -1)
    rays = Rays(o, np.repeat([[0, 0, 1.]], n * n, 0), um)
    barrel(rays, **options)
    use = rays.ok & (x.ravel()**2 + y.ravel()**2 <= 1)
    middle = rays.opl[use].mean()
    field = rays.P[:, :2, :2] * (use * np.exp(2j * np.pi * (rays.opl - middle) / (um * 1e-3)))[:, None, None]
    return np.where(use[:, None, None], field, 0).reshape(n, n, 2, 2)


def point_spread(field, pad=8):
    """Unpolarised image of a point. Pixels are um / (2 APERTURE pad) in object space. Energy sums to the throughput."""
    n = len(field)
    f = np.fft.fftshift(np.fft.fft2(field, (pad * n, pad * n), axes=(0, 1)), (0, 1))
    return (abs(f)**2).sum((2, 3)) / 2 / (pad * n)**2 / (abs(field) > 0).any((2, 3)).sum()
