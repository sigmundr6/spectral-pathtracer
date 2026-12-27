"""Reproduce the alternative camera orbit with CPU or CUDA. Requires Pillow."""
from pathlib import Path
import os, sys, subprocess
from PIL import Image

root=Path(__file__).resolve().parents[2]
exe=Path(sys.argv[1]).resolve()
out=Path(sys.argv[2]).resolve()
mode=sys.argv[3]
assert mode in ('cpu','cuda','spectral')
env={k:v for k,v in os.environ.items() if not k.startswith('CS184_')}
env['CS184_RENDERER']=mode
frames=out/mode
(frames/'csets').mkdir(exist_ok=True,parents=True)
subprocess.run([sys.executable,root/'gifGen/cmdGen.py'],cwd=frames,stdout=subprocess.DEVNULL,check=True)
assert (frames/'csets/frame4.cset').read_text().split()==(root/'tests/comparison/original.cset').read_text().split()
sequence=[]
for i in range(8):
    png=frames/f'frame{i}.png'
    spp,adaptive=('128',['64','0.05']) if mode=='cpu' else ('3200',['3200','0'])
    args=[exe,'-t','16','-s',spp,'-m','100','-r','480','360','-a',*adaptive,
          '-f',png.as_posix(),'-c',(frames/f'csets/frame{i}.cset').as_posix(),'dae/sky/CBbubbles.dae']
    proc=subprocess.run(args,cwd=root,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    if proc.returncode or 'Job completed' not in proc.stdout or (mode!='cpu' and 'ms tracing' not in proc.stdout):
        raise RuntimeError(proc.stdout)
    sequence.append(Image.open(png).convert('RGB'))
    print(mode,i,flush=True)
sequence[0].save(out/(mode+'.gif'),save_all=True,append_images=sequence[1:]+sequence[::-1],duration=250,loop=0)
