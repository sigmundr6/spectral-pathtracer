"""End-to-end checks for HDR output, sun disc, and film state input."""
from pathlib import Path
import math
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image

root = Path(__file__).resolve().parents[1]
exe = Path(sys.argv[1]).resolve()
bubble_dae = root / "tests/comparison/bubble.dae"
bubble_cam = root / "tests/comparison/bubble.cam"


def clean_env(**extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("CS184_")}
    env.update({k: str(v) for k, v in extra.items()})
    return env


def run(scene, cam, png, res=(64, 64), spp=80, depth=6, renderer="spectral",
        extra_env=None, expect_error=None):
    env = clean_env(CS184_RENDERER=renderer, **(extra_env or {}))
    args = [exe, "-s", str(spp), "-a", str(spp), "0", "-l", "1",
            "-m", str(depth), "-r", str(res[0]), str(res[1]),
            "-c", str(cam), "-f", str(png), str(scene)]
    proc = subprocess.run(args, cwd=root, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True)
    if expect_error is not None:
        assert proc.returncode != 0 and expect_error in proc.stdout, proc.stdout
        return proc.stdout
    assert proc.returncode == 0 and "ms tracing" in proc.stdout, proc.stdout
    return proc.stdout


def write_sun(path, direction, radius_deg, radiances):
    vals = list(direction) + [radius_deg] + list(radiances)
    Path(path).write_text(" ".join(f"{v:.10g}" for v in vals) + "\n")


def write_cam(path, fov, pos_phi, pos_theta, r, target=(0.0, 0.0, 0.0)):
    tx, ty, tz = target
    px = tx + r * math.sin(pos_phi) * math.sin(pos_theta)
    py = ty + r * math.cos(pos_phi)
    pz = tz + r * math.sin(pos_phi) * math.cos(pos_theta)
    # Rows of the camera-to-world matrix, whose columns are right, up and back.
    back = np.array([px - tx, py - ty, pz - tz]) / r
    right = np.cross([0.0, 1.0, 0.0], back)
    right /= np.linalg.norm(right)
    c2w = np.column_stack([right, np.cross(back, right), back])
    Path(path).write_text(
        f"{fov} {fov} 1 0.01 100\n"
        f"{px} {py} {pz} {tx} {ty} {tz}\n"
        f"{pos_phi} {pos_theta} {r} 0.01 100\n"
        + " ".join(f"{v:.9g}" for v in c2w.ravel()) + "\n"
        "96 96 100\n"
        "4 0\n"
    )


def make_ground_scene(path):
    """One diffuse sphere of radius 100 around the origin and no lights.

    A flat quad would not do, the mesh loader tilts normals at open borders.
    """
    tree = ET.parse(bubble_dae)
    r = tree.getroot()
    ET.register_namespace("", r.tag[1:].split("}")[0])
    scene = r.find(".//{*}visual_scene")
    for node in list(scene):
        if node.get("id") not in ("Camera", "Sphere1"):
            scene.remove(node)
    r.find(".//{*}geometry[@id='Sphere1-data']//{*}radius").text = "100"
    ball = r.find(".//{*}node[@id='Sphere1']")
    ball.find(".//{*}instance_material").set("target", "#floor-material")
    tree.write(path, encoding="utf-8", xml_declaration=True)


def cubed_sphere_centers(n):
    i = np.arange(n, dtype=np.float32)
    u = (2 * i + 1 - n) / n
    uu, vv = np.meshgrid(u, u)
    inv = 1.0 / np.sqrt(1.0 + uu * uu + vv * vv)
    a, b, c = uu * inv, vv * inv, inv
    pts = np.empty((6, n, n, 3), dtype=np.float32)
    for f in range(6):
        w = -c if (f & 1) else c
        axis = f // 2
        if axis == 0:
            pts[f, ..., 0], pts[f, ..., 1], pts[f, ..., 2] = w, a, b
        elif axis == 1:
            pts[f, ..., 0], pts[f, ..., 1], pts[f, ..., 2] = b, w, a
        else:
            pts[f, ..., 0], pts[f, ..., 1], pts[f, ..., 2] = a, b, w
    return pts


def pixel_solid_angles(w, h, fov_deg):
    t = math.tan(math.radians(fov_deg) * 0.5)
    xs = (2.0 * (np.arange(w) + 0.5) / w - 1.0) * t
    ys = (2.0 * (np.arange(h) + 0.5) / h - 1.0) * t
    dx, dy = np.meshgrid(xs, ys)
    return (2.0 * t / w) * (2.0 * t / h) / np.power(1.0 + dx * dx + dy * dy, 1.5)


with tempfile.TemporaryDirectory() as directory:
    tmp = Path(directory)
    png = tmp / "out.png"
    hdr_path = tmp / "out.npy"
    cube_path = tmp / "cube.npy"

    # 1. HDR file format and PNG agreement. The PNG has a fixed exposure of sqrt(2).
    run(bubble_dae, bubble_cam, png, res=(64, 64), spp=80,
        extra_env=dict(CS184_HDR_OUTPUT=hdr_path, CS184_FILM_MODEL="constant",
                       CS184_FILM_NM=550))
    hdr = np.load(hdr_path)
    assert hdr.shape == (64, 64, 3) and hdr.dtype == np.dtype("<f4"), (hdr.shape, hdr.dtype)
    assert np.isfinite(hdr).all()
    img = np.asarray(Image.open(png).convert("RGB"), dtype=int)
    expected = (np.clip(math.sqrt(2) * hdr, 0.0, 1.0) ** (1.0 / 2.2) * 255.0).astype(int)
    assert np.max(np.abs(expected - img)) <= 1, "HDR to PNG mismatch"

    # 2. Direct sun disc: peak far above 1, integrated flux matches L * solidAngle.
    sun_rad = 100.0
    sun_deg = 0.5
    sun_half = math.radians(sun_deg)
    omega = 4.0 * math.pi * math.sin(0.5 * sun_half) ** 2
    sky_scene = tmp / "sky.dae"
    sky_cam = tmp / "sky.cam"
    sun_file = tmp / "sun.txt"
    make_ground_scene(sky_scene)
    write_cam(sky_cam, 10.0, math.pi * 0.5, 0.0, 4.0, target=(0.0, 150.0, 0.0))
    write_sun(sun_file, (0.0, 0.0, -1.0), sun_deg, [sun_rad] * 40)
    run(sky_scene, sky_cam, png, res=(96, 96), spp=40, depth=1,
        extra_env=dict(CS184_SUN=sun_file, CS184_HDR_OUTPUT=hdr_path,
                       CS184_SPECTRAL_OUTPUT=cube_path))
    hdr_sun = np.load(hdr_path)
    cube_sun = np.load(cube_path)
    assert hdr_sun.max() > 50.0, hdr_sun.max()
    domega = pixel_solid_angles(96, 96, 10.0)
    flux = float(np.sum(cube_sun.mean(axis=2) * domega))
    target_flux = sun_rad * omega
    assert abs(flux - target_flux) / target_flux < 0.03, (flux, target_flux)

    # 3. Diffuse ground lit only by the sun at two elevations.
    floor_scene = tmp / "floor.dae"
    floor_cam = tmp / "floor.cam"
    make_ground_scene(floor_scene)
    write_cam(floor_cam, 2.0, 0.05, 0.0, 2.0, target=(0.0, 100.0, 0.0))
    for elev_deg in (60.0, 30.0):
        elev = math.radians(elev_deg)
        write_sun(sun_file, (0.0, math.sin(elev), -math.cos(elev)), sun_deg,
                  [sun_rad] * 40)
        run(floor_scene, floor_cam, png, res=(32, 32), spp=80, depth=1,
            extra_env=dict(CS184_SUN=sun_file, CS184_SPECTRAL_OUTPUT=cube_path))
        cube = np.load(cube_path)
        measured = float(cube.mean())
        expected_L = (0.6 / math.pi) * sun_rad * omega * math.sin(elev)
        assert abs(measured - expected_L) / expected_L < 0.01, (elev_deg, measured, expected_L)

    # 4. Constant 550 nm state file matches constant film model.
    const_state = tmp / "const550.npy"
    np.save(const_state, np.full((6, 16, 16), 550.0, dtype="<f4"))
    cube_const = tmp / "cube_const.npy"
    cube_state = tmp / "cube_state.npy"
    run(bubble_dae, bubble_cam, png, res=(48, 48), spp=80,
        extra_env=dict(CS184_SEED=42, CS184_FILM_MODEL="constant", CS184_FILM_NM=550,
                       CS184_SPECTRAL_OUTPUT=cube_const))
    run(bubble_dae, bubble_cam, png, res=(48, 48), spp=80,
        extra_env=dict(CS184_SEED=42, CS184_FILM_MODEL="state", CS184_FILM_STATE=const_state,
                       CS184_SPECTRAL_OUTPUT=cube_state))
    c1 = np.load(cube_const)
    c2 = np.load(cube_state)
    rel = np.linalg.norm(c1 - c2) / max(float(np.linalg.norm(c1)), 1e-30)
    assert rel < 1e-3, rel

    # 5. State orientation and accepted resolutions (n=8, n=600).
    pts = cubed_sphere_centers(32)
    cubes = []
    for axis in range(3):
        state_path = tmp / f"axis{axis}.npy"
        np.save(state_path, (400.0 + 100.0 * pts[..., axis]).astype("<f4"))
        out_cube = tmp / f"axis{axis}_cube.npy"
        run(bubble_dae, bubble_cam, png, res=(48, 48), spp=40,
            extra_env=dict(CS184_SEED=7, CS184_FILM_MODEL="state",
                           CS184_FILM_STATE=state_path, CS184_SPECTRAL_OUTPUT=out_cube))
        cubes.append(np.load(out_cube))
    assert np.max(np.abs(cubes[0] - cubes[1])) > 1e-3
    assert np.max(np.abs(cubes[1] - cubes[2])) > 1e-3
    assert np.max(np.abs(cubes[0] - cubes[2])) > 1e-3

    for n in (8, 600):
        pts_n = cubed_sphere_centers(n)
        state_n = tmp / f"state_{n}.npy"
        np.save(state_n, (400.0 + 100.0 * pts_n[..., 1]).astype("<f4"))
        log = run(bubble_dae, bubble_cam, png, res=(16, 16), spp=40,
                  extra_env=dict(CS184_FILM_MODEL="state", CS184_FILM_STATE=state_n))
        assert f"[FilmState] n={n}" in log, log

    # 6. Error cases.
    bad_shape = tmp / "bad_shape.npy"
    np.save(bad_shape, np.full((6, 16, 17), 550.0, dtype="<f4"))
    run(bubble_dae, bubble_cam, png, res=(16, 16), spp=40,
        extra_env=dict(CS184_FILM_MODEL="state", CS184_FILM_STATE=bad_shape),
        expect_error="CS184_FILM_STATE")

    bad_nan = tmp / "bad_nan.npy"
    arr = np.full((6, 8, 8), 550.0, dtype="<f4")
    arr[0, 0, 0] = np.nan
    np.save(bad_nan, arr)
    run(bubble_dae, bubble_cam, png, res=(16, 16), spp=40,
        extra_env=dict(CS184_FILM_MODEL="state", CS184_FILM_STATE=bad_nan),
        expect_error="CS184_FILM_STATE")

    run(bubble_dae, bubble_cam, png, res=(16, 16), spp=40,
        extra_env=dict(CS184_FILM_MODEL="state", CS184_FILM_STATE=tmp / "missing.npy"),
        expect_error="CS184_FILM_STATE")

    bad_sun = tmp / "bad_sun.txt"
    write_sun(bad_sun, (0.0, 1.0, 0.0), 0.5, [10.0] * 39)
    run(bubble_dae, bubble_cam, png, res=(16, 16), spp=40,
        extra_env=dict(CS184_SUN=bad_sun), expect_error="CS184_SUN")

    write_sun(sun_file, (0.0, 1.0, 0.0), 0.5, [10.0] * 40)
    run(bubble_dae, bubble_cam, png, res=(16, 16), spp=40, renderer="cuda",
        extra_env=dict(CS184_SUN=sun_file), expect_error="CS184_SUN")

    print("Passed HDR output, sun disc, diffuse sun lighting, state film parity, orientation, resolutions, and error checks.")
