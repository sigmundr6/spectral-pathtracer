"""Package existing renders as an offline HTML viewer and CSV."""
import sys, base64, csv, json
from pathlib import Path
import numpy as np
from PIL import Image
from io import BytesIO
root=Path(sys.argv[1])
out=Path(sys.argv[2])
out.mkdir(exist_ok=True,parents=True)
images={}
metrics=[]
def image(key):
    return np.asarray(Image.open(root/(key+'.png')).convert("RGB"),float)
def blocks(key):
    a=image(key)
    h,w=a.shape[:2]
    return a[:h//16*16,:w//16*16].reshape(h//16,16,w//16,16,3).mean((1,3))
def diff(left,right):
    return float(np.abs(blocks(left)-blocks(right)).mean())
def encode(key):
    buf=BytesIO()
    Image.open(root/(key+'.png')).convert("RGB").save(buf,format='PNG')
    images[key]="data:image/png;base64,"+base64.b64encode(buf.getvalue()).decode()

for scene,modes in [('original',['cuda','spectral']),('prism',['cuda','spectral']),('bubble',['cuda','spectral']),('cornell',['cuda','flat','lines'])]:
    for mode in ['cpu']+modes:
        key=scene+'-'+mode
        encode(key+'-control')
        if mode!='cpu': encode(key)
    for left,right in [('cuda',m) for m in modes[1:]]+([('flat','lines')] if scene=='cornell' else []):
        a,b=scene+'-'+left,scene+'-'+right
        metrics.append([scene,left,right,json.loads((root/(a+'.json')).read_text())['spp'],
                        diff(a,b),diff(a,a+'-repeat'),diff(b,b+'-repeat')])
with (out/'measurements.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['scene','left','right','spp','pair_MAE','left_repeat_MAE','right_repeat_MAE'])
    writer.writerows(metrics)
print(metrics)
def centroid(key):
    rgb=image(key)[125:387].mean(0)
    return np.arange(512)@rgb/rgb.sum(0)
print('Prism centroids',centroid('prism-cuda'),centroid('prism-spectral'))
for mode in ['cuda','flat','lines']:
    print('Wall',mode,image('cornell-'+mode)[160:350,40:90].mean((0,1)))
# Single-interface reference. Same analytic observer for both resolutions.
def observer(nm):
    def g(mu,left,right):
        return np.exp(-.5*((nm-mu)*np.where(nm<mu,left,right))**2)
    x=.362*g(442,.0624,.0374)+1.056*g(599.8,.0264,.0323)-.065*g(501.1,.049,.0382)
    y=.821*g(568.8,.0213,.0247)+.286*g(530.9,.0613,.0322)
    z=1.217*g(437,.0845,.0278)+.681*g(459,.0385,.0725)
    w=np.stack([x,y,z],1)@np.array([[3.2406,-1.5372,-.4986],[-.9689,1.8758,.0415],[.0557,-.204,1.057]]).T
    return w/w.sum(0)
def film(nm):
    t,c=np.meshgrid(np.arange(170,911,10),np.linspace(.1,1,19))
    t,c=t.reshape(-1,1),c.reshape(-1,1)
    n=1.33
    q=np.sqrt(n*n-1+c*c)
    phase=np.exp(4j*np.pi*q*t/nm)
    def reflect(r):
        return abs(r*(1-phase)/(1-r*r*phase))**2
    return .5*(reflect((c-q)/(c+q))+reflect((n*n*c-q)/(n*n*c+q)))
def integrated(step):
    nm=np.arange(380+step/2,780,step)
    return film(nm)@observer(nm)
ref=integrated(1)
errors=[float(abs(v-ref).mean()) for v in (film(np.array([620,550,460])),integrated(10))]
print('Mean absolute reflectance errors',errors)

html="""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Light transport · CS184 alternative</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;max-width:1130px;padding:38px 24px 80px;background:#101215;color:#f6f6f5;font:16px/1.55 system-ui,sans-serif}
h1,h2,p{margin:0 0 14px}h1{font-size:clamp(32px,5vw,60px);font-weight:600;letter-spacing:-.045em;line-height:1.1}
h2{font-size:25px;letter-spacing:-.025em}p{color:#c3c7cc;max-width:82ch}
small,.tag{color:#94ded2;font:600 12px/1.6 monospace;letter-spacing:.08em;text-transform:uppercase}
nav,.toolbar{display:flex;gap:8px;flex-wrap:wrap;margin:24px 0 14px}
button,select{font:inherit;background:#22262d;color:#eee;border:1px solid #424750;padding:9px 14px;border-radius:7px;cursor:pointer}
button[aria-pressed=true]{background:#bbefe2;color:#102c26;border-color:#bbefe2}
.toolbar{justify-content:space-between;align-items:center;margin-top:16px}
#views{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}
figure{margin:0;min-width:0}img{display:block;width:100%;height:auto;background:#000;border-radius:5px}
figcaption{font-weight:550;margin:0 0 8px}section{margin-top:36px;padding-top:22px;border-top:1px solid #33383d}
a{color:#b8eddf}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
th,td{padding:10px 8px;border-bottom:1px solid #34383b;text-align:right}th:first-child,td:first-child{text-align:left}
th{color:#bbb;font-weight:500}#details{margin:18px 0}strong{color:#fff}#views.control{grid-template-columns:repeat(3,minmax(0,1fr))}
@media(max-width:650px){body{padding:24px 12px}#views,#views.control{grid-template-columns:1fr}table{font-size:12px}th,td{padding:7px 3px}nav button{flex:1}}
</style>
<small>CS184 &nbsp; / &nbsp; alternative · 188c832 &nbsp; / &nbsp; RTX 5080</small>
<h1>When does a spectrum matter?</h1>
<p>RGB captures the color of a light. Two lights with that same color can behave differently after passing through glass or reflecting off a wall.</p>
<nav id="tabs" aria-label="Scene"></nav>
<div class="toolbar"><label>Compare <select id="mode"><option>High-sample CUDA pair</option><option>400 samples · CPU and CUDA</option></select></label>
<span id="count" class="tag"></span></div>
<div id="views"></div><p id="details"></p>
<section><h2>How much changed?</h2>
<p>Each number is a mean absolute difference on the 0–255 display scale. We averaged complete 16 × 16 pixel blocks before comparing RGB channels. Smaller repeat differences indicate less sampling noise. These numbers measure change, not accuracy.</p>
<table><thead><tr><th>CUDA pair</th><th>Pair</th><th>Left repeat</th><th>Right repeat</th></tr></thead><tbody>ROWS</tbody></table>
<p style="margin-top:14px">The repeat uses a second random seed with the same camera sample positions. This checks Monte Carlo variation, but cannot detect systematic errors or prove convergence.</p></section>
<section><h2>Three checks against physical predictions</h2>
<p><strong>Dispersion.</strong> The prism uses an illustrative refractive index of 1.58 + 0.021/λ², with λ in µm. RGB uses its 555 nm value. The red and blue centers of intensity coincide in RGB. They separate by PRISMSEP pixels in the spectral image, measured across the central 262 rows. The visible bands reflect the 10 nm sampling interval.</p>
<p><strong>Interference.</strong> We calculated reflection from a single air–film–air layer at 1,425 combinations of thickness (170–910 nm) and incidence angle (cosine 0.1–1). Against a 1 nm numerical integral, mean absolute linear RGB error was ERRRGB for the three representative wavelengths and ERRSPEC for the 40-band integral. This tests the film model under white light, independently of noise in the full scene.</p>
<p><strong>Metamerism.</strong> The constant spectrum and the three-line spectrum both integrate to the same white under our analytic CIE observer. The latter uses 485, 505 and 625 nm, selected to accentuate differences on the colored walls. The red wall patch changes from WALL1 to WALL2 in displayed RGB. Negative and over-range display values are clipped.</p></section>
<section><h2>Reading the controls</h2>
<p>All three modes share framing, exposure, gamma 2.2, six path levels and fixed sample budgets. The original four-bubble scene uses camera 4 of 0–7 at 480 × 360 and one area-light sample per shading point. The studio, prism and Cornell scenes use 512 × 512. The Cornell scenes use two area-light samples. No denoising or individual color adjustments were applied.</p>
<p>The 400-sample view uses the alternative CPU integrator with corrections for shadow rays crossing multiple film surfaces and for flat light panels skipped by the bounding-box test. All three modes use the same world-space triplanar Perlin thickness and gravity bias. The two RGB modes model film at 620, 550 and 460 nm. Both receive the same white for either Cornell light.</p>
<p>The Cornell scenes use <a href="https://bowers.cornell.edu/computer-graphics/data">Cornell University’s measured wall reflectances</a> in the project’s box geometry. The data are interpolated from 400–700 nm and held constant beyond the endpoints. The lights, film profile and prism glass are synthetic. This study compares predictions and does not establish absolute realism against photographs.</p></section>
<script>
const pictures=PICTURES;
const cases=[
['Original bubbles','original','spectral','CUDA RGB · three wavelengths','Spectral · 40 wavelengths','The four spheres from CBbubbles.dae appear against a bright box. Look near the upper and lower reflections on the large bubble. The spectral version has more sampling noise. Use the studio scene to see the same film against black.'],
['Prism','prism','spectral','CUDA RGB · fixed index','Spectral · dispersive glass','The same white slit appears through a 32° wedge. Shorter wavelengths bend more, spreading blue to the right.'],
['Studio','bubble','spectral','CUDA RGB · three wavelengths','Spectral · 40 wavelengths','Five white panels illuminate a single bubble. Four octaves of triplanar Perlin noise vary the film with world position. The rectangular reflections come from the panels.'],
['Broadband','cornell','flat','CUDA RGB · white','Spectral · broadband white','The measured surfaces were projected to RGB under this light. The close match is expected. Small differences can remain after multiple reflections.'],
['Three lines','cornell','lines','CUDA RGB · white','Spectral · three-line white','The light still looks white to the observer. The spectral renderer predicts a more saturated red wall and a cooler green wall. RGB cannot distinguish this source from broadband white.'],
['Two whites','cornell','lines','Spectral · broadband white','Spectral · three-line white','Only the light spectrum changes in this pair. This is the clearest way to see the effect of metamerism.']];
const tabs=document.getElementById('tabs'),mode=document.getElementById('mode'),views=document.getElementById('views');
let active=0;
function draw(){
 const [name,scene,other,left,right,desc]=cases[active], control=mode.selectedIndex===1;
 const pair=[[name==='Two whites'?'flat':'cuda',left],[other,right]];
 if(control)pair.unshift(['cpu','CPU RGB · alternative']);
 views.className=control?'control':'';
 views.replaceChildren();
 for(const [key,label] of pair){
 const fig=document.createElement('figure'),cap=document.createElement('figcaption'),img=new Image();
 cap.textContent=label;img.alt=name+' — '+label;img.src=pictures[scene+'-'+key+(control?'-control':'')];fig.append(cap,img);views.append(fig)}
 document.getElementById('details').textContent=desc;
 document.getElementById('count').textContent=(control?'400':scene==='prism'?'1,600':'6,400')+' samples per pixel';
 [...tabs.children].forEach((b,i)=>b.setAttribute('aria-pressed',String(i===active)));
}
cases.forEach(([name],i)=>{const b=document.createElement('button');b.textContent=name;b.onclick=()=>{active=i;draw()};tabs.append(b)});
mode.onchange=draw;draw();
</script></html>"""
names=['Original bubbles','Prism','Studio','Broadband','Three lines','Two whites']
rows=''.join('<tr><td>'+n+'</td>'+''.join(f'<td>{v:.3f}</td>' for v in m[4:])+'</tr>' for n,m in zip(names,metrics))
def wall(k):
    return ' / '.join(str(round(v)) for v in image('cornell-'+k)[160:350,40:90].mean((0,1)))
html=html.replace('ROWS',rows).replace('PRISMSEP',f"{np.diff(centroid('prism-spectral')[[0,2]])[0]:.1f}")
html=html.replace('ERRRGB',f'{errors[0]:.5f}').replace('ERRSPEC',f'{errors[1]:.5f}')
html=html.replace('WALL1',wall('flat')).replace('WALL2',wall('lines'))
(out/'comparison.html').write_text(html.replace('PICTURES',json.dumps(images)),encoding='utf8')
