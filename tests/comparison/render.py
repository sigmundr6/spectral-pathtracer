"""From checkout root run python tests/comparison/render.py PATH_TO_EXE OUTPUT_DIR."""
from pathlib import Path
import os, sys, subprocess, time, json

exe=Path(sys.argv[1]).resolve()
out=Path(sys.argv[2]).resolve()
out.mkdir(exist_ok=True,parents=True)
folder=Path("tests/comparison")
def render(scene,mode,spp,repeat=False):
    key=scene+'-'+mode+('-repeat' if repeat else '-control' if spp==400 else '')
    png=out/(key+'.png')
    env={k:v for k,v in os.environ.items() if not k.startswith('CS184_')}
    env['CS184_RENDERER']='spectral' if mode in ['flat','lines','spectral'] else mode
    if repeat: env['CS184_SEED']='7793'
    if mode in ('flat','lines'): env['CS184_SPECTRA']=str(folder/f'cornell-{mode}.spd')
    if scene=='prism' and mode=='spectral': env['CS184_SPECTRA']=str(folder/'prism.spd')
    args=['-t','8','-s',str(spp),'-a',str(spp),'0','-o','1',
          '-m','6','-l','2' if scene=='cornell' else '1','-r','512','512']
    camera=folder/(scene+'.cam')
    if camera.exists(): args+=['-c',camera.as_posix()]
    if scene=='original':
        args[-2:]=['480','360']
        args+=['-c',(folder/'original.cset').as_posix()]
    dae='dae/sky/CBbubbles.dae' if scene=='original' else (folder/(scene+'.dae')).as_posix()
    args+=['-f',png.as_posix(),dae]
    print(key,flush=True)
    start=time.perf_counter()
    p=subprocess.run([exe,*args],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    elapsed=time.perf_counter()-start
    if p.returncode or not png.exists() or (mode!='cpu' and 'ms tracing' not in p.stdout):
        raise RuntimeError(p.stdout)
    info=dict(name=key,spp=spp,elapsed=elapsed,args=args,env={k:v for k,v in env.items() if k.startswith('CS184_')})
    (out/(key+'.json')).write_text(json.dumps(info,indent=2))
    print(round(elapsed,2),flush=True)

for scene in sys.argv[3:] or ['original','cornell','bubble','prism']:
    modes=['cuda','flat','lines'] if scene=='cornell' else ['cuda','spectral']
    for mode in (['cpu'] if os.getenv('CPU_ONLY') else ['cpu',*modes]):
        render(scene,mode,400)
    if os.getenv('CONTROLS_ONLY') or os.getenv('CPU_ONLY'): continue
    for repeat in [False,True]:
        for mode in modes:
            render(scene,mode,1600 if scene=='prism' else 6400,repeat)
