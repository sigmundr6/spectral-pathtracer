"""Viewport-only barrel trim. Never changes the C++ optical scene."""
from math import cos, sin, tau, hypot


from .bridge import ObjPart


def finish_housing(obj_mesh):
    """Fit oversized optical baffles inside the outer tube, then add a grip.

    Work in the OBJ frame. The Porro tube is offset from both lens axes.
    Infer its centre and sizes from the actual barrel, including the ends.
    """
    parts = {p.name: (p.vertices, p.faces) for p in obj_mesh.parts}
    if "housing_barrel" not in parts:
        return
    vertices, _ = parts["housing_barrel"]
    x, y, z = zip(*vertices)
    cx, cy = (max(x) + min(x)) / 2, (max(y) + min(y)) / 2
    radius = (max(x) - min(x)) / 2
    low, high = min(z), max(z)
    span = high - low
    if radius <= 0 or span <= 0:
        return
    for name, (verts, _) in parts.items():
        if name.startswith("housing_") and name != "housing_barrel":
            # Only bring the oversized outside edges inside the casing.
            # Leave all the clear apertures untouched.
            for i, (vx, vy, vz) in enumerate(verts):
                dx, dy = vx - cx, vy - cy
                length = hypot(dx, dy)
                if length > radius:
                    scale = radius * .999 / length
                    verts[i] = (cx + dx * scale, cy + dy * scale, vz)

    def lathe(name, profile):
        n = 96
        verts, faces = [], []
        for j, (position, ratio) in enumerate(profile):
            r = radius * ratio
            for i in range(n):
                a = tau * i / n
                verts.append((cx + r * cos(a), cy + r * sin(a), low + span * position))
                if j:
                    a0, a1 = (j - 1) * n + i, (j - 1) * n + (i + 1) % n
                    faces.append((a0, a1, a1 + n, a0 + n))
        obj_mesh.parts.append(ObjPart(name, verts, [], faces, []))

    lathe("housing_sleeve", [(0, 1), (0, 1.026), (.014, 1.05), (.986, 1.05),
                             (1, 1.026), (1, 1)])
    grip = [(.22, 1.049), (.235, 1.075)]
    for i in range(14):
        t = .25 + i * .035
        grip.extend([(t, 1.075), (t + .006, 1.086), (t + .022, 1.086),
                     (t + .028, 1.075)])
    lathe("housing_grip", grip + [(.75, 1.075), (.765, 1.049)])
    for key, start in (("rear", .045), ("front", .87)):
        lathe("housing_" + key + "_collar",
              [(start, 1.049), (start + .01, 1.079), (start + .073, 1.079),
               (start + .083, 1.049)])
