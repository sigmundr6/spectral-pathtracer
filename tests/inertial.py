"""Regression tests for the fixed-sphere momentum solver. Run from repo root."""
import os, sys, tempfile, subprocess
from pathlib import Path
exe=Path(sys.argv[1]).resolve()

def run(renderer='spectral',**settings):
    env={k:v for k,v in os.environ.items() if not k.startswith('CS184_')}
    env.update(CS184_RENDERER=renderer,CS184_FILM_MODEL='inertial',
               CS184_FILM_GRAVITY='0',CS184_FILM_EVAP_NM_S='0',CS184_FILM_SECONDS='.25')
    env.update({'CS184_FILM_'+key:str(value) for key,value in settings.items()})
    with tempfile.TemporaryDirectory() as tmp:
        p=subprocess.run([exe,'-r','64','64','-m','5','-s','40','-l','1','-c',
          'tests/comparison/bubble.cam','-f',(Path(tmp)/'out.png').as_posix(),
          'tests/comparison/bubble.dae'],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    assert not p.returncode and 'ms tracing' in p.stdout,p.stdout
    stats={}
    for name in ['[Film]','[Momentum]']:
        row=next(line for line in p.stdout.splitlines() if name in line)
        stats.update({k:float(v) for k,v in (pair.split('=') for pair in row.split(name)[1].split())})
    assert abs(stats['liquid_error'])<1e-7 and abs(stats['soap_error'])<1e-7,stats
    assert stats['radial']<1e-7 and stats['min_nm']>0,stats
    return stats

rest=run(SPIN=0,VARIATION=0)
assert rest['final_J']==0 and rest['min_nm']==rest['max_nm']==550,rest
spin=[run(MARKER=1,GRID=n) for n in (16,32,64)]
angles=[m['angle'] for m in spin]
print('Marker angles',angles)
assert .9<angles[0]<angles[1]<angles[2]<1.02 and abs(angles[2]-1)<.02
assert all(0<m['final_J']<m['initial_J'] and m['angular_y']>0 for m in spin)
reverse=run('cuda',MARKER=1,SPIN=-4)
assert abs(reverse['angle']+angles[1])<.001 and reverse['angular_y']<0
thick=run(MARKER=1,VISCOSITY=.01)
print('Retained kinetic energy, 1 and 10 mPa s:',spin[1]['final_J']/spin[1]['initial_J'],thick['final_J']/thick['initial_J'])
assert 0<thick['final_J']<spin[1]['final_J']
gravity=run(SPIN=0,GRAVITY=9.81,VARIATION=0,SECONDS=.025,EVAP_NM_S=1)
assert gravity['delta_y']<0 and abs(gravity['mean_nm']-549.975)<.002,gravity
print('Passed equilibrium, conservation, tangency, rotation, refinement, dissipation and gravity checks')
