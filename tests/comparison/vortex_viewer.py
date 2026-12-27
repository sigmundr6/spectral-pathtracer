"""Build a standalone viewer from tests/comparison/vortex_sequence.py outputs."""
import sys,csv,base64,json
from pathlib import Path
root=Path(sys.argv[1])
with (root/'probes.csv').open() as f:
    rows=list(csv.DictReader(f))
images={}
values={}
for key in ('still','driven','original'):
    images[key]=[]
    values[key]=[]
    for i in range(11):
        raw=(root/f'{key}-{i:02d}.png').read_bytes()
        images[key].append("data:image/png;base64,"+base64.b64encode(raw).decode())
        probes=[p for p in rows if p['scene']==key and round(float(p['seconds'])*50)==i]
        assert len(probes)==(8 if key=='original' else 2)
        if key!='original':
            values[key].append([float(p['fixed'])*1e4 for p in probes])
assert images['still'][0]==images['driven'][0]
page="""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Vortex pair · CS184</title>
<style>
*{box-sizing:border-box}body{max-width:1020px;margin:auto;padding:32px 20px 64px;background:#101216;color:#faf9f4;font:16px/1.5 system-ui,sans-serif}
small,output{color:#99ebcf;font:13px monospace;letter-spacing:.08em}h1{font:normal clamp(30px,5vw,48px) Georgia;margin:10px 0}
p{margin:8px 0 18px;color:#bdc3cc;max-width:84ch}section,nav,header,figcaption{display:flex;align-items:center;gap:14px}
section{align-items:start}header,figcaption{justify-content:space-between}figure{margin:0;flex:1;min-width:0}
figcaption{margin-bottom:8px}img{width:100%;display:block;border-radius:6px}nav{position:sticky;top:0;background:#101216;padding:14px 0;z-index:1}
input{flex:1;min-width:0;accent-color:#99ebcf}button{color:#101216;background:#99ebcf;min-width:90px;font:inherit;border:none;border-radius:8px;padding:7px 14px;cursor:pointer}
svg{width:100%;display:block}h2{font-size:20px;margin:24px 0 8px}.legend{font:14px monospace;color:#99ebcf}.legend span{color:#ffaf78}
#original{max-width:600px}footer{font-size:14px;color:#bdc3cc;border-top:1px solid #383c44;margin-top:24px;padding-top:12px}
@media(max-width:620px){section{display:block}figure+figure{margin-top:20px}figcaption{font-size:14px}}
</style>
<small>CS184 &nbsp; / &nbsp; SURFACE FLOW &nbsp; / &nbsp; 02</small>
<h1>Two vortices in a soap film</h1>
<p>Both films start with the same counter-rotating pair. In the right view, air moves right above the equator and left below it. The camera and light panels stay fixed.</p>
<nav><button id="play">Play</button><input type="range" id="slider" aria-label="Time" min="0" max="10" step="1" value="6"><output id="time"></output></nav>
<section>
<figure><figcaption>Still air <small>0 s⁻¹</small></figcaption><img id="still" alt="Film in still air"><div id="stillPlot"></div></figure>
<figure><figcaption>Air shear <small>8 s⁻¹</small></figcaption><img id="driven" alt="Film in shearing air"><div id="drivenPlot"></div></figure>
</section>
<div class="legend">● Left starting point &nbsp; <span>● Right starting point</span></div>
<p>The plots show signed circulation around two fixed loops, in units of 10⁻⁴ m²/s. A change can reflect motion out of a loop, weakening of a vortex or the imposed shear itself.</p>
<h2>Original four-bubble scene</h2>
<img id="original" alt="Four bubbles with air shear">
<footer>Each frame uses 3,200 spectral samples per pixel. Playback slows 200 ms of simulated time into 11 frames. The model prescribes air velocity and linear drag on a fixed sphere. The 32 × 32 grid per face introduces numerical damping. Decay rates vary with resolution.</footer>
<script>
const frames=IMAGES,series=VALUES;
const el=id=>document.getElementById(id),slider=el('slider'),button=el('play');
const scale=Math.max(...Object.values(series).flat(2).map(Math.abs))*1.12;
const y=v=>70-54*v/scale;
function plot(key,i){
 let svg='<svg viewBox="0 0 400 158" role="img" aria-label="Signed circulation over time"><path d="M20 70H380" stroke="#656a74"/><path d="M'+(20+36*i)+' 9V128" stroke="#666b74" stroke-dasharray="3 3"/>';
 for(let k=0;k<2;k++){
  const points=series[key].map((a,j)=>[20+36*j,y(a[k])]);
  const color=k?'#ffaf78':'#99ebcf';
  svg+='<polyline points="'+points.join(' ')+'" fill="none" stroke="'+color+'" stroke-width="2"/><circle cx="'+points[i][0]+'" cy="'+points[i][1]+'" r="4" fill="'+color+'"/>';
  svg+='<text x="'+(k?210:20)+'" y="150" font-family="monospace" font-size="14" fill="'+color+'">'+(k?'Right ':'Left ')+series[key][i][k].toFixed(2)+'</text>';
 }
 el(key+'Plot').innerHTML=svg+'</svg>';
}
function show(i){
 slider.value=i;el('time').textContent=(20*i)+' ms';
 for(const key of Object.keys(frames))el(key).src=frames[key][i];
 plot('still',i);plot('driven',i);
}
let timer=null;
function stop(){clearInterval(timer);timer=null;button.textContent='Play'}
slider.oninput=()=>{stop();show(+slider.value)};
button.onclick=()=>{if(timer!==null){stop();return}button.textContent='Pause';timer=setInterval(()=>show((+slider.value+1)%11),230)};
show(+slider.value)
</script></html>"""
Path(sys.argv[2]).write_text(page.replace("IMAGES",json.dumps(images)).replace("VALUES",json.dumps(values)),encoding='utf-8')
