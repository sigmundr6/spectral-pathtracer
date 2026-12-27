"""Run from checkout root: python tests/vortices.py EXE [output.csv]."""
import csv,math,os,subprocess,sys,tempfile
from pathlib import Path

exe=Path(sys.argv[1]).resolve()
rows=[]
def run(name,**params):
    env={k:v for k,v in os.environ.items() if not k.startswith('CS184_')}
    env.update(CS184_RENDERER='spectral',CS184_FILM_MODEL='inertial',
        CS184_FILM_SPIN='0',CS184_FILM_VARIATION='0',CS184_FILM_GRAVITY='0',
        CS184_FILM_EVAP_NM_S='0',CS184_FILM_SECONDS='.05',CS184_FILM_VORTEX='12')
    env.update({'CS184_FILM_'+k:str(v) for k,v in params.items()})
    with tempfile.TemporaryDirectory() as tmp:
        p=subprocess.run([exe,'-s','40','-r','64','64','-m','4','-l','1','-c',
          'tests/comparison/bubble.cam','-f',(Path(tmp)/'out.png').as_posix(),
          'tests/comparison/bubble.dae'],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    assert p.returncode==0 and 'ms tracing' in p.stdout,p.stdout
    def read(tag):
        return [dict((k,float(v)) for k,v in (t.split('=') for t in line.split(tag)[1].split()))
                for line in p.stdout.splitlines() if tag in line]
    film,=read('[Film]')
    motion,=read('[Momentum]')
    assert abs(film['soap_error'])<1e-7 and abs(film['liquid_error'])<1e-7
    assert motion['radial']<1e-7
    probes=read('[Vortex]') or read('[Wind]')
    for probe in probes:
        rows.append(dict(case=name,grid=env.get('CS184_FILM_GRID',32),seconds=film['seconds'],**probe))
    print(name,probes,flush=True)
    return probes

# On a geodesic circle of angular radius a, speed is R omega sin(a)
# times the Gaussian profile. Integrate round the circumference.
a=.25
exact=2*math.pi*(.015*math.sin(a))**2*12*math.exp((math.cos(a)-1)/a**2)
errors=[]
for n in (16,32,64):
    m,=run('single',GRID=n)
    errors.append(abs(m['initial']/exact-1))
    assert m['drift_rad']<.02 and 0<m['peak']<m['initial']
assert errors[0]>errors[1]>errors[2] and errors[2]<.01,errors
print('Initial circulation relative errors',errors)
reverse,=run('reverse',VORTEX=-12,GRID=64)
assert abs(reverse['peak']/m['peak']+1)<.001
# Drag alone gives du/dt = -drag*u/(rho*h). Divide by the unforced run
# to remove most grid-dependent viscous and transport losses.
dragged,=run('drag',DRAG=.003,GRID=64)
expected=math.exp(-.003*.05/(1000*550e-9))
assert abs(dragged['peak']/m['peak']-expected)<.02
left,right=run('pair',PAIR=1,VORTEX=32)
assert left['peak']>0>right['peak']
def wind(k,drag):
    return run('wind '+str(k)+' drag '+str(drag),SHEAR=k,DRAG=drag,VORTEX=0)[0]['equatorial_loop']
positive=wind(6,.003)
negative=wind(-6,.003)
assert positive<0<negative and abs(positive/negative+1)<.001
assert abs(wind(6,0))<1e-13
print('Passed analytic circulation, drift, reversal, drag, pair and shear checks')
if len(sys.argv)>2:
    with open(sys.argv[2],'w',newline='') as f:
        table=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        table.writeheader()
        table.writerows(rows)
