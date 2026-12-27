"""Generate paired spectral renders and diagnostic logs from the checkout root."""
from pathlib import Path
import csv, os, subprocess, sys
from PIL import Image

exe=Path(sys.argv[1]).resolve()
out=Path(sys.argv[2]).resolve()
out.mkdir(exist_ok=True,parents=True)
env={k:v for k,v in os.environ.items() if not k.startswith('CS184_')}
env.update(CS184_RENDERER='spectral',CS184_FILM_MODEL='inertial',CS184_FILM_SPIN='0',
           CS184_FILM_VORTEX='36',CS184_FILM_PAIR='1',CS184_FILM_DRAG='.003',
           CS184_FILM_WIDTH='.25',CS184_FILM_GRID='32')
records=[]
for name,wind,w,h,cam,scene in [
        ('driven',8,400,400,'bubble.cam','tests/comparison/bubble.dae'),
        ('still',0,400,400,'bubble.cam','tests/comparison/bubble.dae'),
        ('original',8,480,360,'original.cset','dae/sky/CBbubbles.dae')]:
    frames=[]
    for i in range(11):
        env.update(CS184_FILM_SECONDS=f'{i*.02:.2f}',CS184_FILM_SHEAR=str(wind))
        png=out/f'{name}-{i:02d}.png'
        p=subprocess.run([exe,'-s','3200','-a','3200','0','-m','6','-l','1','-o','1',
             '-c','tests/comparison/'+cam,'-r',str(w),str(h),'-f',png.as_posix(),scene],
             env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        if p.returncode or '[Vortex]' not in p.stdout or 'ms tracing' not in p.stdout:
            raise RuntimeError(p.stdout)
        probes=[]
        for line in p.stdout.splitlines():
            if '[Vortex]' in line:
                probes.append(dict(t.split('=') for t in line.split('[Vortex]')[1].split()))
            if '[Film]' in line:
                assert len(probes)==2
                summary=dict(t.split('=') for t in line.split('[Film]')[1].split())
                records.extend(dict(scene=name,**summary,**probe) for probe in probes)
                probes=[]
        frames.append(Image.open(png).convert('RGB'))
        print(name,i,flush=True)
    frames[0].save(out/(name+'.gif'),save_all=True,append_images=frames[1:],duration=180,loop=0)
with (out/'probes.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=records[0].keys())
    writer.writeheader()
    writer.writerows(records)
