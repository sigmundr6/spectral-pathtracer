"""Verify that lamp light behind a transparent thin film is not double-counted.

Run from checkout root:
    python tests/film_light.py EXE
"""
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

exe = Path(sys.argv[1]).resolve()
BASE_SCENE = Path("dae/sky/CBspheres_microfacet_al_ag.dae")
THINFILM_XML = "<thinfilm><ior>1</ior><thickness_nm>400</thickness_nm></thinfilm>"


def base_env():
    return {k: v for k, v in os.environ.items() if not k.startswith("CS184_")}


def make_scenes(tmp_root):
    src = BASE_SCENE.read_text()
    film_src, mf_count = re.subn(
        r"<microfacet>.*?</microfacet>",
        THINFILM_XML,
        src,
        flags=re.DOTALL,
    )
    assert mf_count == 2, f"expected 2 <microfacet> replacements, got {mf_count}"

    ref_src, rad_count = re.subn(
        r"<radius>\.3</radius>",
        "<radius>.0001</radius>",
        film_src,
    )
    assert rad_count == 2, f"expected 2 <radius>.3</radius> replacements, got {rad_count}"

    film_path = tmp_root / "spheres_film_ior1.dae"
    ref_path = tmp_root / "spheres_ref_tiny.dae"
    film_path.write_text(film_src)
    ref_path.write_text(ref_src)
    return film_path, ref_path


def run_render(name, renderer, scene, res, spp, bounces, light_samples=2,
               hemisphere=False, spectral_output=False):
    env = base_env()
    env["CS184_RENDERER"] = renderer
    with tempfile.TemporaryDirectory() as tmp:
        out_png = Path(tmp) / "out.png"
        npy_path = Path(tmp) / "out.npy"
        if spectral_output:
            env["CS184_SPECTRAL_OUTPUT"] = str(npy_path)
        cmd = [
            str(exe),
            "-s", str(spp),
            "-a", str(spp), "0",
            "-r", str(res[0]), str(res[1]),
            "-m", str(bounces),
            "-l", str(light_samples),
        ]
        if hemisphere:
            cmd.append("-H")
        cmd += ["-f", out_png.as_posix(), str(scene)]
        p = subprocess.run(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        combined = (p.stdout or "") + "\n" + (p.stderr or "")
        assert p.returncode == 0, f"{name} failed (exit {p.returncode}):\n{combined}"
        if renderer != "cpu":
            assert "ms tracing" in combined, f"{name} did not run on GPU:\n{combined}"
        assert out_png.exists(), f"{name} did not produce PNG:\n{combined}"
        img = np.asarray(Image.open(out_png).convert("RGB"), dtype=np.uint8)
        npy = None
        if spectral_output:
            assert npy_path.exists(), f"{name} did not produce CS184_SPECTRAL_OUTPUT:\n{combined}"
            npy = np.load(npy_path)
    return img, npy


def check_spectral_pair(name, film_path, ref_path, spp, hemisphere,
                        total_limit, block_limit):
    _, film_cube = run_render(
        f"{name}_film", "spectral", film_path, (128, 128), spp, 40,
        light_samples=2, hemisphere=hemisphere, spectral_output=True,
    )
    _, ref_cube = run_render(
        f"{name}_ref", "spectral", ref_path, (128, 128), spp, 40,
        light_samples=2, hemisphere=hemisphere, spectral_output=True,
    )
    film_img = film_cube.sum(axis=2, dtype=np.float64)
    ref_img = ref_cube.sum(axis=2, dtype=np.float64)

    film_total = float(film_img.sum())
    ref_total = float(ref_img.sum())
    assert ref_total > 0.0, f"{name}: reference total is zero"
    total_err = abs(film_total - ref_total) / ref_total

    max_block_err = 0.0
    worst_block = (0, 0)
    h, w = ref_img.shape
    for y in range(0, h, 16):
        for x in range(0, w, 16):
            fb = float(film_img[y:y + 16, x:x + 16].sum())
            rb = float(ref_img[y:y + 16, x:x + 16].sum())
            assert rb > 0.0, f"{name}: reference block ({y},{x}) is zero"
            err = abs(fb - rb) / rb
            if err > max_block_err:
                max_block_err = err
                worst_block = (y, x)

    print(
        f"{name}: film_total={film_total:.6f} ref_total={ref_total:.6f} "
        f"total_err={total_err * 100:.4f}% (limit {total_limit * 100:.2f}%) "
        f"max_block_err={max_block_err * 100:.4f}% at {worst_block} "
        f"(limit {block_limit * 100:.2f}%)",
        flush=True,
    )
    assert total_err <= total_limit, (
        f"{name}: total error {total_err * 100:.4f}% exceeds {total_limit * 100:.2f}%"
    )
    assert max_block_err <= block_limit, (
        f"{name}: max 16x16 block error {max_block_err * 100:.4f}% at {worst_block} "
        f"exceeds {block_limit * 100:.2f}%"
    )
    print(f"PASS {name}", flush=True)


def srgb_to_linear(img_u8):
    c = img_u8.astype(np.float64) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def check_cpu_pair(film_path, ref_path):
    film_png, _ = run_render(
        "cpu_film", "cpu", film_path, (64, 64), 512, 16, light_samples=2,
    )
    ref_png, _ = run_render(
        "cpu_ref", "cpu", ref_path, (64, 64), 512, 16, light_samples=2,
    )
    film_lin = srgb_to_linear(film_png)
    ref_lin = srgb_to_linear(ref_png)
    h, w, _ = ref_lin.shape
    y0, y1 = int(h * 0.70), int(h * 0.95)
    x0, x1 = int(w * 0.15), int(w * 0.85)
    weights = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)
    film_mean = float((film_lin[y0:y1, x0:x1] * weights).sum(axis=2).mean())
    ref_mean = float((ref_lin[y0:y1, x0:x1] * weights).sum(axis=2).mean())
    assert ref_mean > 0.0, "cpu: reference floor brightness is zero"
    err = abs(film_mean - ref_mean) / ref_mean
    print(
        f"cpu_floor: film_mean={film_mean:.6f} ref_mean={ref_mean:.6f} "
        f"rel_err={err * 100:.4f}% (limit 2.00%)",
        flush=True,
    )
    assert err <= 0.02, f"cpu_floor: error {err * 100:.4f}% exceeds 2.00%"
    print("PASS cpu_floor", flush=True)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        film_path, ref_path = make_scenes(Path(tmp))
        check_spectral_pair(
            "spectral_importance", film_path, ref_path,
            spp=8000, hemisphere=False, total_limit=0.005, block_limit=0.03,
        )
        check_spectral_pair(
            "spectral_hemisphere", film_path, ref_path,
            spp=16000, hemisphere=True, total_limit=0.01, block_limit=0.06,
        )
        check_cpu_pair(film_path, ref_path)


if __name__ == "__main__":
    main()
