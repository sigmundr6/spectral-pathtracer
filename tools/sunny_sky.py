"""Write an outdoor scene for the sunlit bubble: sky.exr, sun.txt, bubble.dae, bubble.cam.

    python tools/sunny_sky.py OUT_DIR [--elevation 42] [--azimuth 125]

Sky and sun come from one atmosphere model (single Rayleigh and aerosol scattering
in 40 bands, ozone, a constant factor for multiple scattering), so their brightness
ratio is computed. Clouds, trees and lawn are procedural scenery lit by that sun and
sky. The sun is not in the map. It is written as a separate disc for CS184_SUN.
Radiance is scaled so that the mean sky luminance is 1. Camera looks along -z.
"""
import argparse
import re
import struct
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[1]
bands = np.arange(385., 776., 10.)
table = (root/'src/cuda/spectrum.h').read_text().split('primaries')[0]
weights = np.array([[float(v) for v in m] for m in
                    re.findall(r'\{(-?[\d.e+-]+)f, (-?[\d.e+-]+)f, (-?[\d.e+-]+)f\}', table)])
assert weights.shape == (40, 3)
luma = np.array([.2126, .7152, .0722])
SUN_RADIUS = .2665      # degrees


def atmosphere(up, cosine, sun_up, steps=48):
    """Band radiance per unit solar irradiance for view elevation sine `up`."""
    um = bands/1000
    rayleigh = .008569/um**4*(1+.0113/um**2+.00013/um**4)       # vertical optical depth
    aerosol = .08*(um/.55)**-1.3
    ozone = .3*.12*np.exp(-((bands-600)/52)**2)                 # Chappuis band, 300 DU
    earth, scales = 6371., (8., 1.2)

    def depth(height, sine):
        # Kasten and Young air mass for the slant path towards the sun.
        angle = np.degrees(np.arcsin(np.clip(sine, 0, 1)))
        mass = (1/(sine+.50572*(angle+6.07995)**-1.6364))[..., None]
        out = 0
        for tau, scale in ((rayleigh, scales[0]), (aerosol, scales[1])):
            out = out+np.exp(-height/scale)[..., None]*tau*mass
        return out+ozone*mass

    up = np.maximum(up, .01)
    reach = np.minimum(60/up, np.sqrt((earth*up)**2+2*earth*60)-earth*up)
    edges = np.linspace(0, 1, steps+1)**2
    total = np.zeros(up.shape+(40,))
    tau_view = np.zeros_like(total)
    c = cosine
    phase_r = 3/(16*np.pi)*(1+c*c)
    g = .76
    phase_a = (1-g*g)/(4*np.pi*(1+g*g-2*g*c)**1.5)
    for a, b in zip(edges[:-1], edges[1:]):
        s, ds = reach*(a+b)/2, reach*(b-a)
        height = np.sqrt(earth**2+s*s+2*earth*s*up)-earth
        dr = (np.exp(-height/scales[0])/scales[0]*ds)[..., None]*rayleigh
        da = (np.exp(-height/scales[1])/scales[1]*ds)[..., None]*aerosol
        light = np.exp(-depth(height, np.full(up.shape, sun_up))-tau_view-(dr+da)/2)
        total += light*(dr*phase_r[..., None]+.92*da*phase_a[..., None])
        tau_view += dr+da
    multiple = 1+1.6*(rayleigh+aerosol)                         # crude higher orders
    direct = np.exp(-depth(np.zeros(1), np.full(1, sun_up)))[0]
    return total*multiple, direct


def noise(p, octaves, rng, gain=.5):
    """Smooth value noise on 3D points, roughly in [-1, 1]."""
    lattice = rng.uniform(-1, 1, (32, 32, 32))
    out, amplitude, norm = np.zeros(p.shape[:-1]), 1., 0.
    for _ in range(octaves):
        i = np.floor(p).astype(int)
        f = p-i
        f = f*f*(3-2*f)
        value = 0
        for k in range(8):
            o = np.array([k & 1, k >> 1 & 1, k >> 2])
            w = np.prod(np.where(o, f, 1-f), -1)
            q = (i+o) % 32
            value = value+w*lattice[q[..., 0], q[..., 1], q[..., 2]]
        out += amplitude*value
        norm += amplitude
        amplitude *= gain
        p = p*2.03+17.3
    return out/norm


def smooth(a, b, x):
    t = np.clip((x-a)/(b-a), 0, 1)
    return t*t*(3-2*t)


def write_exr(path, rgb):
    h, w, _ = rgb.shape
    def attribute(name, kind, data):
        return name.encode()+b'\0'+kind.encode()+b'\0'+struct.pack('<i', len(data))+data
    channels = b''.join(c+b'\0'+struct.pack('<iiii', 2, 0, 1, 1) for c in (b'B', b'G', b'R'))+b'\0'
    window = struct.pack('<iiii', 0, 0, w-1, h-1)
    head = struct.pack('<ii', 20000630, 2)+attribute('channels', 'chlist', channels) \
        + attribute('compression', 'compression', b'\0')+attribute('dataWindow', 'box2i', window) \
        + attribute('displayWindow', 'box2i', window)+attribute('lineOrder', 'lineOrder', b'\0') \
        + attribute('pixelAspectRatio', 'float', struct.pack('<f', 1)) \
        + attribute('screenWindowCenter', 'v2f', struct.pack('<ff', 0, 0)) \
        + attribute('screenWindowWidth', 'float', struct.pack('<f', 1))+b'\0'
    line = 8+12*w
    start = len(head)+8*h
    data = rgb[..., ::-1].transpose(0, 2, 1).astype('<f4')
    with open(path, 'wb') as f:
        f.write(head+struct.pack(f'<{h}Q', *(start+line*y for y in range(h))))
        for y in range(h):
            f.write(struct.pack('<ii', y, 12*w)+data[y].tobytes())


def camera(path, width, height, fov, distance, lens):
    wide = 2*np.degrees(np.arctan(np.tan(np.radians(fov/2))*width/height))
    path.write_text(f'{wide} {fov} {width/height} 0.01 1000\n0 0 {distance} 0 0 0\n'
                    f'{np.pi/2} 0 {distance} 0.01 1000\n1 0 0 0 1 0 0 0 1\n'
                    f'{width} {height} {height/2/np.tan(np.radians(fov/2))}\n{distance-.8} {lens}\n')


def scene(path):
    tree = ET.parse(root/'tests/comparison/bubble.dae')
    r = tree.getroot()
    ET.register_namespace('', r.tag[1:].split('}')[0])
    visual = r.find('.//{*}visual_scene')
    for node in list(visual):
        geometry = node.find('{*}instance_geometry')
        if geometry is None or geometry.get('url') != '#Sphere1-data':
            if node.find('{*}instance_camera') is None:
                visual.remove(node)
        else:
            node.find('{*}matrix').text = '1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1'
    tree.write(path, encoding='utf-8', xml_declaration=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=Path)
    ap.add_argument('--elevation', type=float, default=42)
    ap.add_argument('--azimuth', type=float, default=125, help='from the view direction, clockwise')
    ap.add_argument('--width', type=int, default=2048)
    ap.add_argument('--fov', type=float, default=11)
    ap.add_argument('--distance', type=float, default=13.5, help='bubble radii')
    ap.add_argument('--lens', type=float, default=.05, help='aperture radius, bubble radii')
    ap.add_argument('--seed', type=int, default=4)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    el, az = np.radians([a.elevation, a.azimuth])
    sun = np.array([np.cos(el)*np.sin(az), np.sin(el), -np.cos(el)*np.cos(az)])
    w, h = a.width, a.width//2
    # Sample positions used by environment() in src/cuda/trace.cu.
    phi = 2*np.pi*np.arange(w)/w-np.pi
    theta = np.pi*np.arange(h)/h
    d = np.empty((h, w, 3))
    d[..., 0] = np.sin(theta)[:, None]*np.cos(phi)
    d[..., 1] = np.cos(theta)[:, None]
    d[..., 2] = -np.sin(theta)[:, None]*np.sin(phi)
    solar = (550/bands)**5*(np.exp(14388/5778/.55)-1)/(np.exp(14388/5778/(bands/1000))-1)
    solid = 4*np.pi*np.sin(np.radians(SUN_RADIUS)/2)**2

    # The clear sky is smooth, evaluate it on a grid of elevation and sun angle.
    ups = np.linspace(0, 1, 97)**2
    cosines = np.linspace(-1, 1, 193)
    gu, gc = np.meshgrid(ups, cosines, indexing='ij')
    radiance, direct = atmosphere(gu, gc, sun[1])
    coarse = np.maximum((radiance*solar)@weights, 0)
    u = np.sqrt(np.clip(d[..., 1], 0, 1))*96
    v = np.clip((d@sun+1)*96, 0, 192)
    i, j = np.minimum(u.astype(int), 95), np.minimum(v.astype(int), 191)
    fu, fv = (u-i)[..., None], (v-j)[..., None]
    sky = (coarse[i, j]*(1-fu)+coarse[i+1, j]*fu)*(1-fv)+(coarse[i, j+1]*(1-fu)+coarse[i+1, j+1]*fu)*fv

    cell = np.sin(theta)[:, None]*(np.pi/h)*(2*np.pi/w)
    above = d[..., 1] > 0
    mean = ((sky@luma)*cell)[above].sum()/(cell*np.ones(w))[above].sum()
    sky /= mean
    irradiance = solar*direct/mean                 # facing the sun, per band
    disc = irradiance/solid
    sun_rgb = np.maximum(irradiance@weights, 0)
    sky_rgb = (sky*(cell*np.maximum(d[..., 1], 0))[..., None])[above].sum(0)

    rng = np.random.default_rng(a.seed)
    # Fair-weather clouds on a flat layer, denser cores are whiter.
    plane = d/np.maximum(d[..., 1:2], .04)
    field = noise(np.stack([plane[..., 0]*.75, plane[..., 2]*.75, np.full((h, w), 3.)], -1)+9, 7, rng, .55)
    cover = smooth(.16, .42, field)*smooth(.05, .2, d[..., 1])
    toward = (d@sun)[..., None]
    white = (sun_rgb*(.62+.35*np.maximum(toward, 0)**6)+sky_rgb)/np.pi*.75
    shade = 1-.45*smooth(.3, .65, field)[..., None]
    rgb = sky*(1-cover[..., None])+white*shade*cover[..., None]

    # Lawn, seen from 1.4 m.
    ground = d/np.maximum(-d[..., 1:2], .004)*1.4
    lawn = noise(np.stack([ground[..., 0], ground[..., 2], np.zeros((h, w))], -1)*.35+40, 5, rng)
    grass = np.array([.055, .095, .022])*(1+.45*lawn[..., None])
    rgb = np.where((d[..., 1:2] < 0), grass/np.pi*(sun_rgb*sun[1]+sky_rgb), rgb)

    # Trees all around, tallest behind the bubble. Faces towards the sun are lit.
    # Both film surfaces mirror the horizon across the middle of the bubble, so the
    # distant trees are low and hazy to avoid a black band there.
    flat = np.hypot(d[..., 0], d[..., 2])+1e-9
    ring = np.stack([d[..., 0]/flat, d[..., 1]/flat*1.2, d[..., 2]/flat], -1)
    facing = -ring[..., 2]                          # 1 straight behind the bubble
    crown = noise(np.stack([ring[..., 0], np.zeros((h, w)), ring[..., 2]], -1)*7+60, 5, rng, .6)
    top = np.radians(2+1.2*crown+15*smooth(.75, .97, facing))
    elevation = np.arcsin(np.clip(d[..., 1], -1, 1))
    leaves = noise(ring*22+80, 5, rng, .65)
    inside = smooth(-.004, .004, top+.012*leaves-elevation)*smooth(-.035, -.025, elevation)
    lit = np.maximum(-(ring[..., 0]*sun[0]+ring[..., 2]*sun[2]), 0)*.5
    gaps = np.clip(.55+.9*leaves, .06, 1.2)[..., None]
    tree = np.array([.030, .048, .016])/np.pi*gaps*(sun_rgb*lit[..., None]*np.maximum(gaps-.35, 0)*1.6+sky_rgb*.45)
    # The camera focuses on the bubble. Its backdrop is made of soft foliage patches.
    soft = noise(ring*13+80, 2, rng)
    back = (smooth(.93, .975, facing)*smooth(-.32, -.14, elevation))[..., None]
    dark = np.array([.014, .022, .009])/np.pi*sky_rgb*np.clip(.5+.6*soft, .12, 1.2)[..., None]
    haze = sky_rgb/np.pi*.35
    tree = (tree+haze)/2*(1-back)+dark*back
    rgb = rgb*(1-inside[..., None])+tree*inside[..., None]
    rgb = np.where((back > 0) & (elevation[..., None] < 0), rgb*(1-back)+dark*back, rgb)

    write_exr(a.out/'sky.exr', np.maximum(rgb, 0))
    (a.out/'sun.txt').write_text(' '.join(f'{v:.8g}' for v in (*sun, SUN_RADIUS, *disc))+'\n')
    camera(a.out/'bubble.cam', 720, 720, a.fov, a.distance, a.lens)
    scene(a.out/'bubble.dae')
    disc_y = (disc@weights)@luma
    print(f'disc / mean clear sky luminance: {disc_y:.4g}')
    print(f'horizontal illuminance sun / sky: {(sun_rgb@luma)*sun[1]/(sky_rgb@luma):.3g}')
    print(f'zenith {sky[0, 0].round(3)}  sun colour {(sun_rgb/(sun_rgb@luma)).round(3)}')


if __name__ == '__main__':
    main()
