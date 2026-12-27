# Spectral bubble experiment

Run from the repository root on Windows with Python 3.12 and an RTX 5080.
The CUDA kernel is compiled at runtime using NVRTC for compute_120.

```powershell
python -m pip install nvidia-cuda-nvrtc-cu12==12.8.93 numpy pillow
python experiments/spectral/render.py
```

The launcher checks film reflectance against a double-precision reference,
compares 80 and 160 wavelength bands and saves bubble.png beside the script.
The procedural scene runs independently of the CMake application.
