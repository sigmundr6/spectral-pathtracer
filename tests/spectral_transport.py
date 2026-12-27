"""End-to-end spectral transport checks. Run with Python, NumPy and Pillow."""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import numpy as np
from PIL import Image
from generate_spectrum import weights

root = Path(__file__).resolve().parents[1]
exe = Path(sys.argv[1]).resolve()
w = weights()

def record(name, index, samples):
    return f"{name} {index} " + " ".join(map(str,samples)) + "\n"

def run(inputs, depth=5, expect_error=False):
    env = dict(os.environ, CS184_RENDERER="spectral", CS184_SPECTRA="list",
               CS184_SPECTRAL_OUTPUT=str(tmp/"cube.npy"))
    if inputs:
        (tmp/"scene.spd").write_text(inputs)
        env["CS184_SPECTRA"] = str(tmp/"scene.spd")
    proc = subprocess.run([exe,"-s","160","-a","160","0","-l","2","-m",str(depth),
        "-r","96","80","-f",tmp/"render.png","dae/sky/CBspheres_thinfilm.dae"],
        cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if expect_error:
        assert proc.returncode and "invalid or missing sample" in proc.stdout, proc.stdout
        return
    assert proc.returncode==0 and "[CUDA] spectral" in proc.stdout, proc.stdout
    cube=np.load(tmp/"cube.npy")
    assert cube.shape==(80,96,40) and np.isfinite(cube).all() and cube.min()>=0
    rgb=(np.clip((cube@w)*np.sqrt(2),0,1)**(1/2.2)*255).astype(int)
    png=np.asarray(Image.open(tmp/"render.png").convert("RGB"),dtype=int)
    assert np.max(abs(rgb-png))<=1, "spectral integration mismatch"
    return cube,proc.stdout

with tempfile.TemporaryDirectory() as directory:
    tmp=Path(directory)
    baseline,log=run("")
    emission=int(re.search(r"material (\d+) emission",log)[1])
    diffuse=re.findall(r"material (\d+) diffuse",log)
    def lamp(s):
        return record("light",0,s)+record("emission",emission,s)
    line=np.eye(40)[16]*10
    green,_=run(lamp(line))
    assert green[:,:,16].sum()>0 and np.count_nonzero(np.delete(green,16,axis=2))==0
    direct,_=run(lamp(line),depth=1)
    assert green.sum()>direct.sum()
    # Two metameric white sources, one continuous and one with three lines.
    # Diffuse surfaces pass only the 545 nm band. RGB-only path products
    # would predict identical images for both sources.
    lines=[6,16,23]
    triplet=np.zeros(40)
    triplet[lines]=np.linalg.solve(w[lines].T,np.ones(3))
    assert triplet.min()>=0 and np.allclose(triplet@w,np.ones(3))
    filters="".join(record("reflectance",i,line/10) for i in diffuse)
    broad,_=run(lamp(np.ones(40))+filters)
    narrow,_=run(lamp(triplet)+filters)
    mask=(broad[:,:,16]>0) & (broad[:,:,6]==0) & (broad[:,:,23]==0)
    assert mask.sum()>100
    ratio=narrow[:,:,16][mask].sum()/broad[:,:,16][mask].sum()
    assert np.isclose(ratio,triplet[16],rtol=1e-5), ratio
    run("light 0 1 2 3\n",expect_error=True)
    print(f"Passed PNG integration, wavelength isolation, indirect light, invalid input and metamer tests. Filtered ratio {ratio:.4f}.")
