"""Exercise the film solver and both rendering paths. Run from checkout root."""
from pathlib import Path
import os, sys, subprocess, tempfile
import numpy as np
from PIL import Image

exe=Path(sys.argv[1]).resolve()
def run(mode="fluid",renderer="spectral",invalid=False,**settings):
    env={k:v for k,v in os.environ.items() if not k.startswith('CS184_')}
    env.update(CS184_RENDERER=renderer,CS184_FILM_MODEL=mode)
    env.update({'CS184_FILM_'+k:str(v) for k,v in settings.items()})
    png=Path(folder)/'test.png'
    args=[exe,'-s','80','-r','96','96','-l','1','-m','6','-c','tests/comparison/bubble.cam',
          '-f',png.as_posix(),'tests/comparison/bubble.dae']
    proc=subprocess.run(args,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    if invalid:
        assert proc.returncode and 'Invalid film setting' in proc.stdout,proc.stdout
        return
    assert not proc.returncode and 'ms tracing' in proc.stdout,proc.stdout
    image=np.asarray(Image.open(png).convert('RGB'),float)
    assert image.max()>0
    if mode!='fluid': return image
    line=next(line for line in proc.stdout.splitlines() if '[Film]' in line)
    stats={k:float(v) for k,v in (s.split('=') for s in line.split('[Film]')[1].split())}
    assert abs(stats['liquid_error'])<1e-6 and abs(stats['soap_error'])<1e-6,stats
    assert stats['min_nm']>0
    return image,stats

with tempfile.TemporaryDirectory() as folder:
    constant=run('constant')
    still,stats=run(VARIATION=0,GRAVITY=0,EVAP_NM_S=0)
    assert stats['min_nm']==stats['max_nm']==550
    assert abs(constant-still).mean()<0.01
    _,evap=run(VARIATION=0,GRAVITY=0,EVAP_NM_S=2,SECONDS=30)
    assert abs(evap['mean_nm']-490)<.001
    _,fall=run(VARIATION=0,EVAP_NM_S=0)
    _,rise=run(VARIATION=0,EVAP_NM_S=0,GRAVITY=-9.81)
    assert fall['delta_y']<-.01 and abs(fall['delta_y']+rise['delta_y'])<1e-5
    _,fine=run(VARIATION=0,EVAP_NM_S=0,GRID=64)
    assert abs(fine['delta_y']-fall['delta_y'])<.002
    print('Liquid centroid shift at grid sizes 32 and 64:',fall['delta_y'],fine['delta_y'])
    a,_=run(renderer='cuda',SECONDS=0)
    b,_=run(renderer='cuda',SECONDS=60)
    assert abs(a-b).mean()>1
    run(invalid=True,GRID=0)
    print('Passed film equilibrium, evaporation, conservation, drainage, grid refinement, RGB evolution and validation checks.')
