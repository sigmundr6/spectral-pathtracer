"""Run from checkout root: python tests/comparison/fluid_sequence.py EXE FRAME_DIR REPORT.html"""
from pathlib import Path
import os, sys, subprocess, csv
from PIL import Image

exe=Path(sys.argv[1]).resolve()
folder=Path(sys.argv[2]).resolve()
folder.mkdir(exist_ok=True,parents=True)
env={k:v for k,v in os.environ.items() if not k.startswith('CS184_')}
env['CS184_RENDERER']='spectral'
records=[]
for name,scene,camera,w,h in [
    ('studio','tests/comparison/bubble.dae','bubble.cam',400,400),
    ('original','dae/sky/CBbubbles.dae','original.cset',480,360)]:
    frames=[]
    for index in range(-1,11):
        model='perlin' if index<0 else 'fluid'
        env.update(CS184_FILM_MODEL=model,CS184_FILM_SECONDS=str(max(0,index)*6))
        suffix='perlin' if index<0 else f'{index:03d}'
        path=folder/f'{name}-{suffix}.png'
        args=[exe,'-s','3200','-a','3200','0','-l','1','-m','6','-o','1',
            '-r',str(w),str(h),'-c','tests/comparison/'+camera,'-f',path.as_posix(),scene]
        p=subprocess.run(args,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        if p.returncode or '[CUDA] spectral' not in p.stdout or not path.exists():
            raise RuntimeError(p.stdout)
        print(path.name,flush=True)
        if index>=0:
            frames.append(Image.open(path).convert('RGB'))
            for line in p.stdout.splitlines():
                if '[Film]' in line:
                    records.append(dict(scene=name,**dict(item.split('=') for item in line.split('[Film]')[1].split())))
    frames[0].save(folder/(name+'.gif'),save_all=True,append_images=frames[1:],duration=360,loop=0)
with (folder/'diagnostics.csv').open('w',newline='') as f:
    table=csv.DictWriter(f,fieldnames=records[0].keys())
    table.writeheader()
    table.writerows(records)
subprocess.run([sys.executable,Path(__file__).with_name('fluid_viewer.py'),folder,'6',sys.argv[3]],check=True)
