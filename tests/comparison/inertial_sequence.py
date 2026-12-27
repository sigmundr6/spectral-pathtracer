"""Render fixed-camera inertial film sequences from the checkout root."""
import os, subprocess, sys
from pathlib import Path
from PIL import Image

exe=Path(sys.argv[1]).resolve()
out=Path(sys.argv[2]).resolve()
out.mkdir(exist_ok=True,parents=True)
env={k:v for k,v in os.environ.items() if not k.startswith('CS184_')}
env.update(CS184_RENDERER="spectral",CS184_FILM_MODEL="inertial",CS184_FILM_SPIN="8")
for name,w,h,cam,scene in [('studio',400,400,'bubble.cam','tests/comparison/bubble.dae'),
                            ('original',480,360,'original.cset','dae/sky/CBbubbles.dae')]:
    frames=[]
    for i in range(9):
        env['CS184_FILM_SECONDS']=str(i*.025)
        png=out/f'{name}-{i:02d}.png'
        result=subprocess.run([exe,'-s','2400','-a','2400','0','-l','1','-m','6',
            '-r',str(w),str(h),'-c','tests/comparison/'+cam,'-f',png.as_posix(),scene],
            env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        (out/f'{name}-{i:02d}.txt').write_text(result.stdout)
        if result.returncode or '[Momentum]' not in result.stdout or 'ms tracing' not in result.stdout:
            raise RuntimeError(result.stdout)
        frames.append(Image.open(png).convert('RGB'))
        print(name,i,flush=True)
    frames[0].save(out/(name+'.gif'),save_all=True,append_images=frames[1:],duration=180,loop=0)
