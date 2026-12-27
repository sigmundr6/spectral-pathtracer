"""Turn linear HDR frames (CS184_HDR_OUTPUT) into display images.

    python tools/develop.py OUT.png IN.npy [--exposure 2.6] [--glare .06]

Glare spreads a small share of all light with a wide lens-like kernel, which is
what makes a glint thousands of times brighter than the film read as the sun.
The tone curve 1-exp(-x) then rolls highlights off into the sRGB range.
"""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image


def glare(rgb, share):
    h, w, _ = rgb.shape
    y = np.fft.fftfreq(2*h, 1/(2*h))[:, None]
    x = np.fft.fftfreq(2*w, 1/(2*w))[None]
    r2 = (x*x+y*y)*(1080/h)**2
    kernel = .7*np.exp(-r2/(2*2.2**2))/(2*np.pi*2.2**2)+.3/(2*np.pi)*14/(r2+196)**1.5
    kernel /= kernel.sum()
    spread = np.fft.irfft2(np.fft.rfft2(rgb, (2*h, 2*w), axes=(0, 1))
                           * np.fft.rfft2(kernel)[..., None], (2*h, 2*w), axes=(0, 1))[:h, :w]
    return rgb*(1-share)+np.maximum(spread, 0)*share


def develop(rgb, exposure=2.6, share=.06):
    # Move out-of-gamut colours towards grey at constant luminance.
    grey = np.maximum(rgb@np.array([.2126, .7152, .0722]), 0)[..., None]
    low = np.minimum(rgb.min(-1, keepdims=True), 0)
    rgb = grey+(rgb-grey)*np.where(low < 0, grey/np.maximum(grey-low, 1e-12), 1)
    x = 1-np.exp(-exposure*np.maximum(glare(rgb, share), 0))
    x = np.where(x <= .0031308, 12.92*x, 1.055*x**(1/2.4)-.055)
    return Image.fromarray((np.clip(x, 0, 1)*255+.5).astype('u1'))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=Path)
    ap.add_argument('source', type=Path)
    ap.add_argument('--exposure', type=float, default=2.6)
    ap.add_argument('--glare', type=float, default=.06)
    a = ap.parse_args()
    develop(np.load(a.source).astype(float), a.exposure, a.glare).save(a.out)
