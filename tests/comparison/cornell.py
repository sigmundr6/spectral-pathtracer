"""Generate the matched RGB and spectral Cornell wall experiment. Run after checkout."""
from itertools import combinations
from pathlib import Path
import re
import sys
import numpy as np

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from generate_spectrum import weights

# Cornell University Program of Computer Graphics, Cornell Box, surface data
# https://bowers.cornell.edu/computer-graphics/data
# 400:4:700 nm columns white, green, red. Clamp outside measured interval.
table=np.loadtxt(here/'cornell-reflectance.txt')
assert np.array_equal(table[:,0],np.arange(400,701,4))
w=weights()
r=np.array([np.interp(385+10*np.arange(40),table[:,0],v) for v in table.T[1:]])
rgb=r@w
print("White/green/red RGB",rgb)
assert rgb.min()>=0 and rgb.max()<=1

# Search available three-line metamers of equal-energy white. Limit peak
# power and maximize the summed squared change after one colored bounce.
best=-1
for tri in combinations(range(2,32),3):
    idx=list(tri)
    v=np.linalg.solve(w[idx].T,np.ones(3))
    if v.min()<0 or v.max()>15: continue
    test=(r[:,idx]*v)@w[idx]
    score=np.square(test[1:]-rgb[1:]).sum()
    if score>best:
        best=score
        spd=np.zeros(40)
        spd[idx]=v
assert np.allclose(spd@w,np.ones(3))
print("Lines nm",385+10*np.flatnonzero(spd),"strength",spd[spd>0],"reflected RGB",(r*spd)@w)

scene=here.parents[1]/'dae/sky'
dae=(scene/'CBempty.dae').read_text()
area=re.search(r'<light id="Area-light".*?</light>',(scene/'CBspheres_thinfilm.dae').read_text(),re.S)[0]
dae=re.sub(r'<light id="Area-light".*?</light>',area,dae,flags=re.S)
dae=dae.replace('10 10 10<','4 4 4<')
def fmt(v):
    return ' '.join(f'{x:.9g}' for x in v)
for old,new in zip(['0.6 0.6 0.6','0.2 0.2 0.6','0.6 0.2 0.2'],rgb):
    dae=dae.replace('sid="diffuse">'+old+' 1','sid="diffuse">'+fmt(new)+' 1')
(here/'cornell.dae').write_text(dae)
for name,s in [('flat',np.ones(40)),('lines',spd)]:
    records=[f'light 0 {fmt(4*s)}',f'emission 4 {fmt(4*s)}']
    for mat,color in [(0,2),(1,0),(2,0),(3,0),(5,1)]:
        records.append(f'reflectance {mat} {fmt(r[color])}')
    (here/f'cornell-{name}.spd').write_text('\n'.join(records)+'\n')
