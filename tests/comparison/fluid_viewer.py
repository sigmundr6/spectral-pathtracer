"""Build a standalone comparison from the rendered PNG sequences.

python fluid_viewer.py FRAME_DIRECTORY SECONDS_PER_FRAME OUTPUT.html
"""
import argparse
import base64
from decimal import Decimal
import json
from pathlib import Path
import re
import struct


def scene(folder, name):
    sequence = {}
    for path in folder.glob(name + "-*.png"):
        match = re.fullmatch(name + r"-(\d+)\.png", path.name)
        if match:
            number = int(match[1])
            if number in sequence:
                raise ValueError(f"Duplicate frame {number} in {name}")
            sequence[number] = path
    if not sequence or sorted(sequence) != list(range(len(sequence))):
        raise ValueError(f"Expected consecutive {name} frames starting with 000")
    encoded = []
    size = None
    for path in [folder / (name + "-perlin.png"), *map(sequence.get, sorted(sequence))]:
        raw = path.read_bytes()
        if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError(f"Invalid PNG {path}")
        dimensions = struct.unpack(">II", raw[16:24])
        if size and dimensions != size:
            raise ValueError(f"Dimensions differ in {path}")
        size = dimensions
        encoded.append("data:image/png;base64," + base64.b64encode(raw).decode())
    return encoded


PAGE = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Bubble studies · CS 184</title>
<style>
*{box-sizing:border-box}
body{margin:auto;padding:clamp(16px,4vw,44px) 20px;max-width:1140px;background:#101114;color:#f7f6f2;font:16px/1.45 system-ui,sans-serif;color-scheme:dark}
header,nav,section,.controls,figcaption,button{display:flex;align-items:center}
header,figcaption{justify-content:space-between}
header{gap:16px;flex-wrap:wrap;border-bottom:1px solid #34353a;padding-bottom:20px}
h1{font:normal clamp(28px,4vw,48px)/1.12 Georgia,serif;letter-spacing:-.035em;margin:6px 0 0}
small,output,figcaption span{font:12px/1.4 ui-monospace,Consolas,monospace}
small{letter-spacing:.14em;color:#abeada}
nav{background:#222429;padding:4px;border-radius:24px}
button{border:none;background:transparent;font:500 14px system-ui;color:#bcc1c6;cursor:pointer;padding:10px 16px;border-radius:22px;justify-content:center;gap:8px}
button:hover{color:white}
button[aria-pressed=true]{background:#eeece6;color:#17181a}
section{gap:18px;margin:22px 0}
figure{margin:0;flex:1;min-width:0}
figcaption{font-weight:550;margin-bottom:10px}
figcaption span{color:#aaaeb7}
#time{color:#abeada}
.view{overflow:hidden;border-radius:6px;background:black;cursor:zoom-in}
img{display:block;width:100%}
.zoom .view{cursor:zoom-out}
.zoom img{transform:scale(2.5)}
.controls{gap:16px;border-top:1px solid #34353a;padding:18px 0}
#play{background:#abeada;color:#101114;min-width:104px}
#play:hover{background:#d9fcf4}
input{min-width:0;flex:1;accent-color:#abeada;cursor:pointer}
output{color:#e3e5e6}
p{margin:0;color:#a6abb3;font-size:14px}
@media(max-width:640px){section{display:block}figure+figure{margin-top:16px}.controls{gap:9px;position:sticky;bottom:0;background:#101114}#play{min-width:80px;padding:10px}body{padding:14px}}
</style>
<header><div><small>CS 184 &nbsp; / &nbsp; THIN FILM</small><h1>Bubble studies</h1></div>
<nav aria-label="Scene"><button aria-pressed="true" id="studio">Studio</button><button aria-pressed="false" id="original">Original scene</button></nav></header>
<main>
<section aria-label="Rendered comparison">
<figure><figcaption>Triplanar Perlin <span>Fixed</span></figcaption><div class="view"><img id="ref" alt="Perlin reference"></div></figure>
<figure><figcaption>Fluid film <span id="time"></span></figcaption><div class="view"><img id="film" alt="Evolving film"></div></figure>
</section>
<div class="controls">
<button id="play">▶ Play</button>
<input type="range" aria-label="Simulation time" id="slider" min="0" value="0" step="1">
<output for="slider" id="counter"></output></div>
<p>Drag the timeline to inspect the film. Click either render to magnify the same area in both views. Click again to reset.</p>
</main>
<script>
const data=__IMAGES__, labels=__TIMES__;
const byId=id=>document.getElementById(id);
const ref=byId('ref'),film=byId('film'),play=byId('play'),slider=byId('slider');
const panel=document.querySelector('section');
let scene, timer=null;
function show(i){
  slider.value=i;
  film.src=data[scene][i+1];
  byId('time').textContent=labels[i];
  slider.setAttribute('aria-valuetext',labels[i]);
  byId('counter').textContent=(i+1)+' / '+labels.length;
}
function select(key){
  scene=key;
  for(const k of Object.keys(data)) byId(k).setAttribute('aria-pressed',String(k===key));
  panel.classList.remove('zoom');
  ref.src=data[key][0];
  show(Number(slider.value));
}
function stop(){
  clearInterval(timer);
  timer=null;
  play.textContent='▶ Play';
}
slider.max=labels.length-1;
slider.oninput=()=>{stop();show(Number(slider.value))};
play.disabled=labels.length<2;
play.onclick=()=>{
  if(timer!==null){stop();return}
  play.textContent='Ⅱ Pause';
  timer=setInterval(()=>show((Number(slider.value)+1)%labels.length),250);
};
for(const key of Object.keys(data)) byId(key).onclick=()=>select(key);
for(const img of [ref,film]) img.onclick=e=>{
  const b=img.parentElement.getBoundingClientRect();
  const point=100*(e.clientX-b.left)/b.width+'% '+100*(e.clientY-b.top)/b.height+'%';
  ref.style.transformOrigin=film.style.transformOrigin=point;
  panel.classList.toggle('zoom');
};
select('studio');
</script></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("interval", type=Decimal)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if not args.interval.is_finite() or args.interval <= 0:
        parser.error("Frame interval must be finite and positive")
    images = {key: scene(args.directory, key) for key in ("studio", "original")}
    n = len(images["studio"]) - 1
    if len(images["original"]) != n + 1:
        parser.error("Scene frame counts differ")
    labels = [f"{i * args.interval:f} s" for i in range(n)]
    html = PAGE.replace("__TIMES__", json.dumps(labels)).replace("__IMAGES__", json.dumps(images))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
