"""What the gas and the water inside a sealed binocular barrel do to the light.

Three separate effects:
  gas       refractive index and absorption of humid air or nitrogen (measured formulas, ray traced)
  dew       droplets on the inner glass faces after cooling, as a thin surface that scatters light
  mist      droplets floating in the gas, as a uniform volume that scatters light
Lengths are millimetres unless a name says otherwise, wavelengths `um` are micrometres, pressures pascals.
"""
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import binocular as b
import binocular_scene as bs
import porro as pr

ZERO, STANDARD, GAS_R, WATER_M = 273.15, 101325., 8.314462618, .01801528
PROBABILITY = np.linspace(0, 1, 65)  # Columns of the scattering angle table in CS184_OPTICS files


# ---- Gas ----

def saturation(t):
    """Vapour pressure over liquid water at t Celsius (Magnus formula of Alduchov and Eskridge 1996)."""
    return 610.94 * math.exp(17.625 * t / (t + 243.04))


def vapour_density(e, t):
    """Grams per cubic metre."""
    return 1000 * e * WATER_M / (GAS_R * (t + ZERO))


def refractivity(um, t, p, e=0., gas="air"):
    """n - 1. Air and vapour: Ciddor 1996 (450 ppm CO2) with ideal gas densities. Nitrogen: Peck and Khanna 1966."""
    s2, k = 1 / um**2, t + ZERO
    if gas == "air":
        dry, ref = (5792105 / (238.0185 - s2) + 167917 / (57.362 - s2)) * 1e-8, STANDARD / 288.15
    else:
        dry, ref = (6497.378 + 3073864.9 / (144 - s2)) * 1e-8, STANDARD / 288.15
    wet = 1.022e-8 * (295.235 + 2.6422 * s2 - .032380 * s2**2 + .004028 * s2**3)
    return dry * (p - e) / k / ref + wet * e / k / (1333 / 293.15)


class Fill:
    """Gas sealed in at `t` Celsius, relative humidity `rh` and pressure p. Its amount stays the same on cooling."""

    def __init__(self, t=20., rh=0., p=STANDARD, gas="air", dew_point=None):
        self.t, self.p, self.gas = t, p, gas
        self.e = saturation(dew_point) if dew_point is not None else rh * saturation(t)

    def vapour(self, t):
        """Vapour pressure at t, no more than saturation."""
        return min(self.e * (t + ZERO) / (self.t + ZERO), saturation(t))

    def condensed(self, t):
        """Water that has left the gas, in grams per cubic metre of housing."""
        lost = vapour_density(self.e, self.t) - vapour_density(self.vapour(t), t)
        return lost if lost > 1e-9 else 0.

    def dew_point(self):
        lo, hi = -90., self.t
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (lo, mid) if self.condensed(mid) == 0 else (mid, hi)
        return hi

    def n(self, um, t):
        ratio = (t + ZERO) / (self.t + ZERO)
        dry = (self.p - self.e) * ratio
        e = self.vapour(t)
        return 1 + refractivity(um, t, dry + e, e, self.gas)


class Filled(b.Rays):
    """Rays through a barrel whose inside holds a gas of index `inside`, relative to the air outside."""
    LAST = b.EYEPIECE[-1][0] - 3

    def __init__(self, o, d, um, inside=1.):
        super().__init__(o, d, um)
        b.GLASS["gas"] = ((inside**2 - 1, 0.),)

    def turn(self, n, beyond, *args, **options):
        if beyond == "air" and self.o[:, 2].mean() < self.LAST:
            beyond = "gas"
        super().turn(n, beyond, *args, **options)


def view(um, inside, prism=None):
    """(focus at the eye in dioptres, brightness) of the Porro barrel along its axis."""
    y = np.linspace(-b.APERTURE, b.APERTURE, 34)
    r = Filled(np.stack([0 * y, y, 0 * y - 5], -1), np.repeat([[0, 0, 1.]], len(y), 0), um, inside)
    b.barrel(r, prism=prism or pr.Porro())
    h, a = r.o[r.ok, 1], r.d[r.ok, 1] / r.d[r.ok, 2]
    return 1000 * (h * a).sum() / (h * h).sum(), ((abs(r.P[r.ok, :2, :2])**2).sum((1, 2)) / 2).mean()


# Strongest visible water band, near 724 nm: Bird and Riordan 1986, coefficient 2.5 per cm of liquid water.
def vapour_absorption(grams_per_m3, metres, coefficient=2.5):
    x = coefficient * grams_per_m3 * metres * 1e-4  # g/m^2 to cm of water
    return 1 - math.exp(-.2385 * x / (1 + 20.07 * x)**.45)


# ---- Dew on glass ----

CONTACT, COVER, SEEDS = 60., .55, .1  # Assumed: contact angle, largest cover, droplets per square micrometre


def cap_shape(contact):
    """Mean height over base radius, and peak height over base radius, of a spherical cap."""
    t = math.radians(contact)
    peak = math.tan(t / 2)
    return peak * (3 + peak**2) / 6, peak


def droplets(film_um, contact=CONTACT, cover=COVER, seeds=SEEDS):
    """Base radius (um) and covered share of the glass, for water that would make an even film film_um thick.

    A fixed number of droplets grows until they cover `cover` of the glass. Then they merge at constant cover.
    """
    mean = cap_shape(contact)[0]
    a = (film_um / (seeds * math.pi * mean))**(1 / 3)
    share = seeds * math.pi * a * a
    return (a, share) if share <= cover else (film_um / (mean * cover), cover)


_X = np.linspace(0, 400, 40001)
_J0 = np.cos(_X[:, None] * np.sin((np.arange(256) + .5) * np.pi / 256)).mean(1)
j0 = lambda x: np.interp(x, _X, _J0)


def table(theta, power):
    """1 - cos(theta) at even steps of probability, for a scattered power per solid angle."""
    w = 2 * np.sin(theta / 2)**2
    c = np.concatenate([[0], np.cumsum((power[1:] + power[:-1]) / 2 * np.diff(w))])
    # Keep only the first of equal values, so that the inverse exists.
    keep = np.concatenate([[True], np.diff(c) > 1e-13 * c[-1]])
    return np.interp(PROBABILITY, c[keep] / c[-1], w[keep])


def dew(a_um, share, um, contact=CONTACT, spread=.25):
    """Share of light passing straight on, and the angle table, for droplets of base radius a_um.

    Each droplet is a thin phase plate with the shape of a spherical cap (water in air), sizes spread by `spread`.
    Droplets sit at random without overlapping. Good for angles well below 90 degrees.
    """
    n = math.sqrt(1 + sum(p * um**2 / (um**2 - q) for p, q in WATER))
    theta = np.linspace(0, math.pi / 2, 1500)
    size = np.linspace(-2, 2, 9)
    number = np.exp(-size**2 / 2)
    k, peak = 2 * math.pi / um, cap_shape(contact)[1]
    first, power, area = 0, 0, 0
    for s, weight in zip(size, number):
        a = a_um * (1 + spread * s)
        x = (np.arange(300) + .5) / 300 * a
        ball = (a * a + (peak * a)**2) / (2 * peak * a)
        height = np.sqrt(ball**2 - x * x) - (ball - peak * a)
        lost = 1 - np.exp(1j * k * (n - 1) * height)
        ring = 2 * math.pi * x * a / 300
        f = (lost * ring * j0(k * x * np.sin(theta)[:, None])).sum(1)
        first, power, area = first + weight * f[0], power + weight * abs(f)**2, area + weight * math.pi * a * a
    return abs(1 - share * first / area)**2, table(theta, power)


# ---- Mist ----

# Daimon and Masumura 2007, water at 20 C.
WATER = ((.5684027565, .005101829712), (.1726177391, .01821153936), (.02086189578, .02620722293), (.1130748688, 10.69792721))


def mie(x, m, mu):
    """Scattering efficiency and unpolarised |S|^2 at cosines mu, for a clear sphere (Bohren and Huffman)."""
    top = int(x + 4 * x**(1 / 3) + 2)
    deep = int(max(top, abs(m * x)) + 16)
    log = np.zeros(deep + 1)
    for i in range(deep, 0, -1):
        log[i - 1] = i / (m * x) - 1 / (log[i] + i / (m * x))
    psi0, psi1, chi0, chi1 = math.cos(x), math.sin(x), -math.sin(x), math.cos(x)
    pi0, pi1 = np.zeros_like(mu), np.ones_like(mu)
    s1, s2, q = 0, 0, 0
    for i in range(1, top + 1):
        psi, chi = (2 * i - 1) * psi1 / x - psi0, (2 * i - 1) * chi1 / x - chi0
        xi, xi1 = complex(psi, -chi), complex(psi1, -chi1)
        u, v = log[i] / m + i / x, m * log[i] + i / x
        a, c = (u * psi - psi1) / (u * xi - xi1), (v * psi - psi1) / (v * xi - xi1)
        tau = i * mu * pi1 - (i + 1) * pi0
        g = (2 * i + 1) / (i * (i + 1))
        s1, s2 = s1 + g * (a * pi1 + c * tau), s2 + g * (a * tau + c * pi1)
        q += (2 * i + 1) * (abs(a)**2 + abs(c)**2)
        pi0, pi1 = pi1, ((2 * i + 1) * mu * pi1 - (i + 1) * pi0) / i
        psi0, psi1, chi0, chi1 = psi1, psi, chi1, chi
    return 2 / x**2 * q, (abs(s1)**2 + abs(s2)**2) / 2


def mist(grams_per_m3, radius_um, um, spread=.15):
    """Scattering per millimetre, and the angle table, for floating droplets."""
    n = math.sqrt(1 + sum(p * um**2 / (um**2 - q) for p, q in WATER))
    theta = np.concatenate([np.linspace(0, .2, 800), np.linspace(.2, math.pi, 1200)[1:]])
    area, volume, power = 0, 0, 0
    for s in np.linspace(-2, 2, 9):
        r, weight = radius_um * (1 + spread * s), math.exp(-s * s / 2)
        q, i = mie(2 * math.pi * r / um, n, np.cos(theta))
        area, volume, power = area + weight * q * math.pi * r * r, volume + weight * 4 / 3 * math.pi * r**3, power + weight * i
    return area / volume * grams_per_m3 * 1e-6 * 1e3, table(theta, power)  # 1/um x volume share, to 1/mm


# ---- Scene ----

def numbers(first, tables):
    return [float(v) for v in first] + [float(v) for row in tables for v in row]


FACES = 8  # Glass faces inside the barrel that light passes through: objective 1, prisms 4, eyepiece 3


def write(path, film_um=0., everywhere=False, mist_g=0., mist_um=5., picture=None, tan=(.06, .06), prism=None, **options):
    """The Porro barrel with dew on the inner faces of its two outer lenses and mist between them.

    film_um: water on each of these faces as an even film. everywhere: dew on all FACES, not just the outer two.
    Dew on the prism legs, where light is totally reflected, is left out.
    """
    prism = prism or pr.Porro()
    o = pr.write(path, picture=picture, tan=tan, prism=prism, **options)
    gap = .02  # The droplets sit this far off the glass, so that no ray skips them.
    front, back = b.OBJECTIVE[-1], b.EYEPIECE[3]
    if film_um:
        rows = [dew(*droplets(film_um), um) for um in bs.BANDS]
        o.add("haze", "dew", *numbers([r[0] for r in rows], [r[1] for r in rows]))
        o.cap("dew", front[0] + gap, front[1], b.HALF_OBJECTIVE * .994)
        o.shift = prism.shift
        o.cap("dew", back[0] - gap, back[1], b.HALF_EYEPIECE * .994)
        if everywhere:
            o.cap("dew", b.EYEPIECE[0][0] - gap, b.EYEPIECE[0][1], b.HALF_EYEPIECE * .994)
            o.cap("dew", b.EYEPIECE[2][0] + gap, b.EYEPIECE[2][1], b.HALF_EYEPIECE * .994)
        o.shift = np.zeros(3)
        if everywhere:
            a, z1, z2 = prism.a, prism.z1 - gap, prism.z2 + gap
            o.polygon("dew", [(-a, -a, z1), (3 * a, -a, z1), (3 * a, a, z1), (-a, a, z1)])
            o.polygon("dew", [(a, -a, z2), (3 * a, -a, z2), (3 * a, 3 * a, z2), (a, 3 * a, z2)])
    if mist_g:
        rows = [mist(mist_g, mist_um, um) for um in bs.BANDS]
        ends = sorted(-z for z in (front[0], back[0] + prism.shift[2]))
        o.add("mist", *map(float, ends), *numbers([r[0] for r in rows], [r[1] for r in rows]))
    o.write(path)
    return o
