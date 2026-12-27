"""Verify wide BVH tracing, tiled launch order, and PTX shader cache.

Run from checkout root:
    python tests/tracing.py EXE
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

exe = Path(sys.argv[1]).resolve()

LAUNCH_SIZES = ("1", "7", "40", "1000", None)

PLAIN_BUBBLE_ENV = dict(
    CS184_FILM_MODEL="fluid",
    CS184_FILM_SECONDS="0.02",
    CS184_FILM_GRID="16",
)

FULL_RUPTURE_ENV = dict(
    CS184_FILM_MODEL="fluid",
    CS184_FILM_SECONDS="0.02",
    CS184_FILM_GRID="16",
    CS184_FILM_GRAVITY="0",
    CS184_FILM_EVAP_NM_S="0",
    CS184_FILM_DEFORM="1",
    CS184_FILM_DEFORM_SUBDIV="2",
    CS184_FILM_DEFORM_AMP="0",
    CS184_FILM_DEFORM_REMESH_ITERS="0",
    CS184_FILM_RUPTURE="1",
    CS184_FILM_RUPTURE_MS="1.8",
    CS184_FILM_DROPLETS="1",
    CS184_FILM_RECOIL="1",
    CS184_FILM_AIR="1",
    CS184_FILM_VENT="1",
    CS184_FILM_AIR_STEP_US="10",
    CS184_FILM_VENT_STEP_US="10",
    CS184_FILM_DROP_DRAG="1",
)


def base_env(cache_dir):
    env = {k: v for k, v in os.environ.items() if not k.startswith("CS184_")}
    if cache_dir is not None:
        env["CS184_SHADER_CACHE"] = str(cache_dir)
    return env


def build_cmd(out_png, scene, cam, res, spp, bounces=6, adaptive=None):
    if adaptive is None:
        a_args = ["-a", str(spp), "0"]
    else:
        a_args = ["-a", str(adaptive[0]), str(adaptive[1])]
    cmd = [
        str(exe),
        "-s", str(spp),
        *a_args,
        "-r", str(res[0]), str(res[1]),
        "-m", str(bounces),
        "-l", "1",
    ]
    if cam is not None:
        cmd += ["-c", str(cam)]
    cmd += ["-f", out_png.as_posix(), str(scene)]
    return cmd


def run_raw(env_overrides, cache_dir, scene="tests/comparison/bubble.dae",
            cam="tests/comparison/bubble.cam", res=(32, 32), spp=40,
            adaptive=None, spectral_output=False):
    env = base_env(cache_dir)
    for k, v in env_overrides.items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = str(v)
    with tempfile.TemporaryDirectory() as tmp:
        out_png = Path(tmp) / "out.png"
        rate_png = out_png.with_name(out_png.stem + "_rate.png")
        npy_path = Path(tmp) / "out.npy"
        if spectral_output:
            env["CS184_SPECTRAL_OUTPUT"] = str(npy_path)
        cmd = build_cmd(out_png, scene, cam, res, spp, adaptive=adaptive)
        p = subprocess.run(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        png_bytes = out_png.read_bytes() if (p.returncode == 0 and out_png.exists()) else None
        rate_bytes = rate_png.read_bytes() if (p.returncode == 0 and rate_png.exists()) else None
        npy_bytes = npy_path.read_bytes() if (p.returncode == 0 and spectral_output and npy_path.exists()) else None
        img = None
        if png_bytes is not None:
            img = np.asarray(Image.open(out_png).convert("RGB"), dtype=np.uint8)
    return p, png_bytes, img, rate_bytes, npy_bytes


def run_ok(name, env_overrides, cache_dir, **kwargs):
    p, png_bytes, img, rate_bytes, npy_bytes = run_raw(env_overrides, cache_dir, **kwargs)
    combined = (p.stdout or "") + "\n" + (p.stderr or "")
    assert p.returncode == 0 and "ms tracing" in combined, f"{name} failed:\n{combined}"
    assert png_bytes is not None, f"{name} did not produce PNG"
    if kwargs.get("spectral_output"):
        assert npy_bytes is not None, f"{name} did not produce CS184_SPECTRAL_OUTPUT file"
    return p.stdout, png_bytes, img, rate_bytes, npy_bytes


def parse_cache_status(stdout):
    hits = [ln.strip() for ln in stdout.splitlines() if ln.startswith("[ShaderCache] ")]
    assert len(hits) == 1, f"expected 1 [ShaderCache] line, got {hits!r}"
    return hits[0].split(" ", 1)[1]


def cache_files(cache_dir):
    return sorted(p for p in Path(cache_dir).iterdir() if p.is_file() and p.suffix == ".ptxcache")


def test_launch_sizes(name, renderer, film_env, cache_dir,
                      scene="tests/comparison/bubble.dae",
                      cam="tests/comparison/bubble.cam",
                      res=(32, 32), spp=40, check_not_black=False,
                      sizes=LAUNCH_SIZES, adaptive=None, spectral_output=False):
    ref_png = None
    ref_img = None
    ref_rate = None
    ref_npy = None
    for ls in sizes:
        env = dict(film_env)
        env["CS184_RENDERER"] = renderer
        env["CS184_LAUNCH_SAMPLES"] = ls
        _, png_bytes, img, rate_bytes, npy_bytes = run_ok(
            f"{name}_ls_{ls}", env, cache_dir,
            scene=scene, cam=cam, res=res, spp=spp,
            adaptive=adaptive, spectral_output=spectral_output,
        )
        if check_not_black:
            assert img.max() > 0, f"{name}_ls_{ls}: rendered image is completely black"
        if ref_png is None:
            ref_png = png_bytes
            ref_img = img
            ref_rate = rate_bytes
            ref_npy = npy_bytes
        else:
            assert png_bytes == ref_png, (
                f"{name}: PNG differs for CS184_LAUNCH_SAMPLES={ls!r}"
            )
            assert rate_bytes == ref_rate, (
                f"{name}: sample-rate PNG differs for CS184_LAUNCH_SAMPLES={ls!r}"
            )
            if spectral_output:
                assert npy_bytes == ref_npy, (
                    f"{name}: spectral output differs for CS184_LAUNCH_SAMPLES={ls!r}"
                )
    print(f"PASS {name}: identical across launch sizes {sizes}", flush=True)
    return ref_png, ref_img


def test_bad_launch_samples(cache_dir):
    for bad in ("0", "-1", "abc", "10x", "2000000"):
        env = dict(PLAIN_BUBBLE_ENV, CS184_RENDERER="spectral", CS184_LAUNCH_SAMPLES=bad)
        p, _, _, _, _ = run_raw(env, cache_dir, res=(16, 16), spp=4)
        combined = (p.stdout or "") + "\n" + (p.stderr or "")
        assert p.returncode != 0, f"CS184_LAUNCH_SAMPLES={bad!r} should have failed"
        assert "CS184_LAUNCH_SAMPLES" in combined, (
            f"CS184_LAUNCH_SAMPLES={bad!r} error did not name setting:\n{combined}"
        )
    print("PASS invalid CS184_LAUNCH_SAMPLES rejected with setting name", flush=True)


def test_image_sizes(cache_dir):
    for res in ((1, 1), (7, 3), (64, 64)):
        env = dict(PLAIN_BUBBLE_ENV, CS184_RENDERER="spectral")
        run_ok(f"size_{res[0]}x{res[1]}", env, cache_dir, res=res, spp=8)
    print("PASS image sizes 1x1, 7x3, 64x64 finished", flush=True)
    test_launch_sizes(
        "size_33x17_spectral", "spectral", PLAIN_BUBBLE_ENV, cache_dir,
        res=(33, 17), spp=8,
    )


def test_cache(tmp_root):
    # 1. Miss then hit, identical images; RGB and spectral get different files.
    cdir = tmp_root / "cache_main"
    spec_env = dict(PLAIN_BUBBLE_ENV, CS184_RENDERER="spectral", CS184_PROFILE="1")
    out1, png1, _, _, _ = run_ok("cache_spec_miss", spec_env, cdir, res=(32, 32), spp=8)
    assert parse_cache_status(out1) == "miss", f"expected miss, got {out1!r}"
    files_after_spec = cache_files(cdir)
    assert len(files_after_spec) == 1, f"expected 1 cache file, got {files_after_spec}"

    out2, png2, _, _, _ = run_ok("cache_spec_hit", spec_env, cdir, res=(32, 32), spp=8)
    assert parse_cache_status(out2) == "hit", f"expected hit, got {out2!r}"
    assert png2 == png1, "cached spectral PNG differs from compiled PNG"

    rgb_env = dict(PLAIN_BUBBLE_ENV, CS184_RENDERER="cuda", CS184_PROFILE="1")
    out3, _, _, _, _ = run_ok("cache_rgb_miss", rgb_env, cdir, res=(32, 32), spp=8)
    assert parse_cache_status(out3) == "miss", f"expected RGB miss, got {out3!r}"
    files_after_rgb = cache_files(cdir)
    assert len(files_after_rgb) == 2, f"expected 2 distinct cache files, got {files_after_rgb}"
    print("PASS cache miss/hit and distinct spectral/RGB files", flush=True)

    # 2. Corruption recovery: truncated, 1 PTX byte changed, 1 key byte changed.
    spec_file = files_after_spec[0]
    original = spec_file.read_bytes()
    nl = original.index(b"\n")
    header = original[:nl].decode("ascii")
    parts = header.split()
    key_len = int(parts[2])
    key_start = nl + 1
    ptx_start = key_start + key_len
    assert ptx_start < len(original) - 2, "unexpected cache file layout"

    corruptions = {
        "truncated": original[: len(original) // 2],
        "ptx_byte": original[:ptx_start] + bytes([original[ptx_start] ^ 0x01]) + original[ptx_start + 1 :],
        "key_byte": original[:key_start] + bytes([original[key_start] ^ 0x01]) + original[key_start + 1 :],
    }
    for label, bad_bytes in corruptions.items():
        spec_file.write_bytes(bad_bytes)
        out_m, png_m, _, _, _ = run_ok(f"corrupt_{label}", spec_env, cdir, res=(32, 32), spp=8)
        assert parse_cache_status(out_m) == "miss", f"corrupt {label}: expected miss"
        assert png_m == png1, f"corrupt {label}: image mismatch"
        out_h, png_h, _, _, _ = run_ok(f"repaired_{label}", spec_env, cdir, res=(32, 32), spp=8)
        assert parse_cache_status(out_h) == "hit", f"repaired {label}: expected hit"
        assert png_h == png1, f"repaired {label}: repaired image mismatch"
    print("PASS cache corruption recovery (truncated, PTX byte, key byte)", flush=True)

    # 3. off writes nothing.
    off_dir = tmp_root / "cache_off"
    off_env = dict(PLAIN_BUBBLE_ENV, CS184_RENDERER="spectral", CS184_PROFILE="1",
                   CS184_SHADER_CACHE="off")
    out_off, png_off, _, _, _ = run_ok("cache_off", off_env, None, res=(32, 32), spp=8)
    # Explicitly pass off with a fresh directory check.
    env_off = base_env(off_dir)
    env_off.update(PLAIN_BUBBLE_ENV, CS184_RENDERER="spectral", CS184_PROFILE="1",
                   CS184_SHADER_CACHE="off")
    with tempfile.TemporaryDirectory() as tmp:
        out_png = Path(tmp) / "out.png"
        p = subprocess.run(
            build_cmd(out_png, "tests/comparison/bubble.dae", "tests/comparison/bubble.cam", (32, 32), 8),
            env=env_off, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        assert p.returncode == 0, f"cache off failed:\n{p.stdout}\n{p.stderr}"
        assert parse_cache_status(p.stdout) == "off", f"expected off, got {p.stdout!r}"
        assert out_png.read_bytes() == png1, "cache off PNG mismatch"
    assert not off_dir.exists(), "CS184_SHADER_CACHE=off created cache folder"
    assert parse_cache_status(out_off) == "off"
    assert png_off == png1
    print("PASS cache off writes nothing", flush=True)

    # 4. Unusable folder path (existing regular file) still renders.
    blocker = tmp_root / "not_a_dir"
    blocker.write_bytes(b"blocker")
    out_bad, png_bad, _, _, _ = run_ok("cache_unusable", spec_env, blocker, res=(32, 32), spp=8)
    assert parse_cache_status(out_bad) == "miss"
    assert png_bad == png1
    print("PASS unusable cache path still renders", flush=True)

    # 5. Four concurrent processes on an empty folder all succeed with the same image.
    race_dir = tmp_root / "cache_race"
    procs = []
    out_files = []
    for i in range(4):
        out_png = tmp_root / f"race_{i}.png"
        out_files.append(out_png)
        env = base_env(race_dir)
        env.update(PLAIN_BUBBLE_ENV, CS184_RENDERER="spectral")
        p = subprocess.Popen(
            build_cmd(out_png, "tests/comparison/bubble.dae", "tests/comparison/bubble.cam", (32, 32), 8),
            env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        procs.append(p)
    for i, p in enumerate(procs):
        stdout, stderr = p.communicate()
        assert p.returncode == 0, f"race worker {i} failed:\n{stdout}\n{stderr}"
        assert out_files[i].read_bytes() == png1, f"race worker {i} PNG mismatch"
    assert len(cache_files(race_dir)) == 1, f"expected 1 cache file after race, got {cache_files(race_dir)}"
    print("PASS 4 concurrent processes on empty cache folder", flush=True)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        shared_cache = tmp_root / "shared_cache"

        # Plain bubble: spectral and RGB.
        test_launch_sizes("plain_bubble_spectral", "spectral", PLAIN_BUBBLE_ENV, shared_cache)
        test_launch_sizes("plain_bubble_rgb", "cuda", PLAIN_BUBBLE_ENV, shared_cache)

        # Full rupture with droplets: spectral and RGB.
        test_launch_sizes("full_rupture_spectral", "spectral", FULL_RUPTURE_ENV, shared_cache)
        test_launch_sizes("full_rupture_rgb", "cuda", FULL_RUPTURE_ENV, shared_cache)

        # Image sizes.
        test_image_sizes(shared_cache)

        # Adaptive sampling and CS184_SPECTRAL_OUTPUT.
        test_launch_sizes(
            "plain_bubble_spectral_adaptive_npy", "spectral", PLAIN_BUBBLE_ENV, shared_cache,
            res=(32, 32), spp=40, adaptive=(40, 0.05), spectral_output=True,
        )
        test_launch_sizes(
            "full_rupture_spectral_adaptive_npy", "spectral", FULL_RUPTURE_ENV, shared_cache,
            res=(32, 32), spp=40, adaptive=(40, 0.05), spectral_output=True,
        )
        test_launch_sizes(
            "full_rupture_rgb_adaptive", "cuda", FULL_RUPTURE_ENV, shared_cache,
            res=(32, 32), spp=40, adaptive=(40, 0.05),
        )

        # Multi-group frame (1040x1024 needs 2 groups).
        test_launch_sizes(
            "multigroup_1040x1024_spectral", "spectral", PLAIN_BUBBLE_ENV, shared_cache,
            res=(1040, 1024), spp=40, sizes=("7", None),
        )

        # Diffuse spheres and triangle mesh scenes.
        test_launch_sizes(
            "CBspheres_lambertian", "cuda", dict(CS184_FILM_MODEL="perlin"), shared_cache,
            scene="dae/sky/CBspheres_lambertian.dae", cam=None,
            res=(32, 32), spp=8, check_not_black=True,
        )
        test_launch_sizes(
            "CBbunny", "cuda", dict(CS184_FILM_MODEL="perlin"), shared_cache,
            scene="dae/sky/CBbunny.dae", cam=None,
            res=(32, 32), spp=8, check_not_black=True,
        )

        # Invalid CS184_LAUNCH_SAMPLES.
        test_bad_launch_samples(shared_cache)

        # Shader cache checks.
        test_cache(tmp_root)


if __name__ == "__main__":
    main()
