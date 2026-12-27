"""Write small COLLADA scenes, OpenEXR skies and camera files without extra libraries."""
import math
import struct

import numpy as np


def grid(size, n, height):
    """A square of n x n cells centred on the origin, y up. height(x, z) gives y."""
    s = np.linspace(-size / 2, size / 2, n + 1)
    x, z = np.meshgrid(s, s)
    points = np.stack([x, height(x, z) * np.ones_like(x), z], -1).reshape(-1, 3)
    i = (np.arange(n)[:, None] * (n + 1) + np.arange(n)).ravel()
    a, b, c, d = i, i + 1, i + n + 2, i + n + 1  # +x is next, +z is a row down
    return points, np.concatenate([np.stack([a, d, c], -1), np.stack([a, c, b], -1)])


def collada(path, objects):
    """objects: (points, triangles, diffuse RGB, CGL material XML or "")."""
    effects = materials = shapes = nodes = ""
    for k, (points, triangles, rgb, extra) in enumerate(objects):
        color = " ".join(map(str, rgb))
        effects += (f'<effect id="e{k}"><profile_COMMON><technique sid="common"><phong><diffuse><color sid="diffuse">{color} 1</color>'
                    f'</diffuse></phong></technique></profile_COMMON>'
                    + (f'<extra><technique profile="CGL">{extra}</technique></extra>' if extra else "") + '</effect>\n')
        materials += f'<material id="m{k}" name="m{k}"><instance_effect url="#e{k}"/></material>\n'
        text = " ".join(f"{v:.7g}" for v in np.ravel(points))
        index = " ".join(map(str, np.ravel(triangles)))
        shapes += (f'<geometry id="g{k}" name="g{k}"><mesh><source id="p{k}"><float_array id="a{k}" count="{3 * len(points)}">{text}'
                   f'</float_array></source><vertices id="v{k}"><input semantic="POSITION" source="#p{k}"/></vertices>'
                   f'<polylist material="m{k}" count="{len(triangles)}"><input semantic="VERTEX" source="#v{k}" offset="0"/>'
                   f'<vcount>{"3 " * len(triangles)}</vcount><p>{index}</p></polylist></mesh></geometry>\n')
        nodes += (f'<node id="n{k}" name="n{k}" type="NODE"><matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>'
                  f'<instance_geometry url="#g{k}"><bind_material><technique_common><instance_material symbol="m{k}" target="#m{k}"/>'
                  f'</technique_common></bind_material></instance_geometry></node>\n')
    path.write_text(f'''<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
<asset><unit name="meter" meter="1"/><up_axis>Y_UP</up_axis></asset>
<library_cameras><camera id="c" name="c"><optics><technique_common><perspective><xfov sid="xfov">40</xfov>
<aspect_ratio>1</aspect_ratio><znear sid="znear">0.01</znear><zfar sid="zfar">100</zfar></perspective></technique_common></optics></camera></library_cameras>
<library_effects>{effects}</library_effects>
<library_materials>{materials}</library_materials>
<library_geometries>{shapes}</library_geometries>
<library_visual_scenes><visual_scene id="Scene" name="Scene">
<node id="Camera" name="Camera" type="NODE"><matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 3 0 0 0 1</matrix><instance_camera url="#c"/></node>
{nodes}</visual_scene></library_visual_scenes>
<scene><instance_visual_scene url="#Scene"/></scene>
</COLLADA>
''')


def exr(path, image):
    """Uncompressed 32-bit float scanlines. Row 0 is straight up, image is height x width x RGB."""
    image = np.asarray(image, "<f4")
    h, w, _ = image.shape
    attribute = lambda name, kind, data: name + b"\0" + kind + b"\0" + struct.pack("<i", len(data)) + data
    channels = b"".join(c + b"\0" + struct.pack("<iiii", 2, 0, 1, 1) for c in (b"B", b"G", b"R")) + b"\0"
    window = struct.pack("<4i", 0, 0, w - 1, h - 1)
    head = (struct.pack("<ii", 20000630, 2) + attribute(b"channels", b"chlist", channels)
            + attribute(b"compression", b"compression", b"\0") + attribute(b"dataWindow", b"box2i", window)
            + attribute(b"displayWindow", b"box2i", window) + attribute(b"lineOrder", b"lineOrder", b"\0")
            + attribute(b"pixelAspectRatio", b"float", struct.pack("<f", 1))
            + attribute(b"screenWindowCenter", b"v2f", struct.pack("<ff", 0, 0))
            + attribute(b"screenWindowWidth", b"float", struct.pack("<f", 1)) + b"\0")
    line = 8 + 12 * w
    offsets = b"".join(struct.pack("<Q", len(head) + 8 * h + y * line) for y in range(h))
    rows = b"".join(struct.pack("<ii", y, 12 * w) + image[y][:, ::-1].T.tobytes() for y in range(h))
    path.write_bytes(head + offsets + rows)


def axes(eye, target, up=(0, 1, 0)):
    """Camera right, up and backward directions as rows."""
    eye, target = np.array(eye, float), np.array(target, float)
    z = eye - target
    z /= np.linalg.norm(z)
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z])


def camera(path, eye, target, vfov, width, height, up=(0, 1, 0)):
    m = axes(eye, target, up)
    r = math.dist(eye, target)
    tan = math.tan(math.radians(vfov / 2))
    hfov = 2 * math.degrees(math.atan(tan * width / height))
    row = lambda v: " ".join(f"{q:.9g}" for q in np.ravel(v))
    path.write_text(f"{hfov} {vfov} {width / height} 0.01 100\n{row(eye)} {row(target)}\n"
                    f"{math.acos(m[2, 1])} {math.atan2(m[2, 0], m[2, 2])} {r} 0.01 100\n{row(m.T)}\n"
                    f"{width} {height} {height / 2 / tan}\n{r} 0\n")
