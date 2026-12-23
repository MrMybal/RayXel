"""Generate a local, offline comparison page from benchmark_bvh.py captures."""
import argparse
import csv
import json
from pathlib import Path
import re
from statistics import median

import numpy as np
from PIL import Image

MODES = {"fidele": "ReSTIR PT Fidèle", "pt": "ReSTIR PT", "digi": "ReSTIR DI/GI"}
SCENES = {"sponza": "Sponza · Colorful Curtains", "jungle": "Jungle Ruins · Pyramide"}


def summary(folder):
    with (folder / "runs.csv").open(encoding="utf8") as file:
        rows = list(csv.DictReader(file))
    data = []
    for mode, title in MODES.items():
        for scene, name in SCENES.items():
            runs = [r for r in rows if r["scene"] == scene and r["mode"] == mode]
            if not runs:
                continue
            times, p95, images = [], [], []
            prefix = f"{scene}-{mode}"
            for build in ("before", "after"):
                selected = [r for r in runs if r["build"] == build]
                times.append([float(r["mean_ms"]) for r in selected])
                p95.append(median(float(r["p95_ms"]) for r in selected))
                with Image.open(folder / f"{prefix}-{build}.png") as im:
                    images.append(np.asarray(im.convert("RGB"), dtype=np.float32))
            if len(times[0]) != len(times[1]):
                raise ValueError(f"Incomplete comparison for {prefix}")
            before, after = map(median, times)
            log = (folder / f"{prefix}-after-1.log").read_text(encoding="utf8")
            bvh = re.search(r"builds=(\d+) refits=(\d+) reuse=(\d+) rebases=(\d+) BLAS=(\d+) resident=(\d+)", log)
            builds, refits, reuse, rebases, allocated, resident = map(int, bvh.groups())
            video = folder / f"{prefix}.mp4"
            motion = folder / f"{scene}-motion.json"
            moving = json.loads(motion.read_text()) if motion.exists() and video.exists() else []
            mae = float(np.mean(np.abs(images[0] - images[1])))
            data.append(dict(scene=name, mode=title, prefix=prefix, a=before, b=after, times=times,
                             p95=p95, mae=mae, video_error=sum(moving)/len(moving) if moving else None,
                             memory=[allocated/2**20, resident/2**20],
                             builds=builds, reuse=reuse, refits=refits, frames=int(runs[0]["frames"])))
            print(f"{prefix:15} {before:5.2f} -> {after:5.2f} ms  {1000/before:6.2f} -> {1000/after:6.2f} fps"
                  f"  {(1-after/before)*100:5.1f}%  MAE {mae:.2f}")
    return data


PAGE = """<!doctype html>
<html lang="fr"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>RayXel | Rendu en mouvement</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:1220px;padding:3vw;background:#101414;color:#eef3ed;font:16px/1.5 system-ui}
header,footer,.row{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
h1,h2,p{margin:0}h1{font-size:clamp(28px,4vw,48px);letter-spacing:-.05em}
h2{font-size:1.15rem}p,small,th{color:#b4bfbd}main{overflow-x:auto;margin:26px 0}
a,.up,strong{color:#8fe5c4}a{font-weight:550;text-underline-offset:4px}
table{width:100%;border-spacing:0;font-variant-numeric:tabular-nums;white-space:nowrap}
td,th{text-align:right;border-bottom:1px solid #35403e;padding:10px 12px}
td:first-child,th:first-child{text-align:left}th{font-size:13px;font-weight:550}
button{color:inherit;background:none;border:0;text-align:left;font:inherit;cursor:pointer;padding:0}
tbody tr:hover,tr.active{background:#20332f;cursor:pointer}tr.active td:first-child{box-shadow:inset 3px 0 #8fe5c4}
figure{margin:14px 0;position:relative;overflow:hidden;aspect-ratio:16/9;background:#080a0a}
figure img,figure input{position:absolute;width:100%;height:100%;margin:0;inset:0}
figure input{opacity:0;cursor:ew-resize}figure:focus-within{outline:2px solid #8fe5c4}
#edge{position:absolute;width:2px;height:100%;background:#fff;left:50%;box-shadow:0 0 6px #000}
#edge:after{position:absolute;content:'↔';top:48%;left:-17px;border-radius:20px;padding:3px 9px;background:#fff;color:#000;font-weight:700}
b{position:absolute;top:14px;background:#101414e6;padding:6px 12px;border-radius:6px}
#left{left:12px}#right{right:12px;color:#8fe5c4}#stats{margin:14px 0 24px;line-height:1.9}
section{padding:18px 0;border-top:1px solid #35403e}footer{margin-top:24px}
@media(max-width:720px){body{font-size:14px}td,th{padding:8px}main{margin:14px 0}}
</style>
<header><div><strong>RAYXEL &nbsp; / &nbsp; VULKAN</strong><h1>Caméra en mouvement</h1></div>
<div>1 280 × 720 &nbsp;·&nbsp; 1 spp &nbsp;·&nbsp; CyNKP 2×<br><small>Sans interpolation · Géométrie complète du fichier RXS</small></div></header>
<main><table><thead><tr><th>Scène et mode</th><th>Avant</th><th>Après</th><th>Temps gagné</th><th>FPS avant → après</th><th>Δ FPS</th></tr></thead><tbody id="rows"></tbody></table></main>
<div class="row"><h2 id="caption"></h2><p>Choisissez une ligne puis déplacez la séparation.</p></div>
<figure><img id="old" alt="Avant optimisation"><img id="fresh" alt="Après optimisation">
<div id="edge"></div><b id="left">Avant</b><b id="right">Après</b>
<input type="range" min="0" max="100" value="50" aria-label="Séparation avant et après" id="split"></figure>
<div id="stats"></div>
<section id="movie" hidden><div class="row"><h2>Trajectoire synchronisée</h2><a id="download">Ouvrir en MP4</a></div>
<video id="pair" style="width:100%;margin:12px 0" controls muted loop playsinline></video>
<p id="motion"></p></section>
<section><h2>Protocole</h2><p id="method"></p><p>Le temps inclut la synchronisation de la scène et la reconstruction CyNKP à partir de 640 × 360. Le chargement initial, la présentation à l’écran et les écritures PNG sont exclus. Les FPS correspondent à 1 000 divisé par le temps en ms. La charge d’autres applications peut varier. Le CSV donne les mesures par passage.</p></section>
<footer><a href="runs.csv">Mesures CSV</a><a href="sha256.txt">Empreintes des versions</a><a id="raw">PNG avant</a><a id="final">PNG après</a></footer>
<script>
const data=__DATA__, el=id=>document.getElementById(id);
const fmt=(x,n=2)=>x.toFixed(n).replace('.',','), signed=x=>(x>=0?'+':'')+fmt(x,1);
function divider(){
 const v=el('split').value;
 el('fresh').style.clipPath='inset(0 0 0 '+v+'%)';
 el('edge').style.left=v+'%';
}
function select(i){
 const d=data[i];
 [...el('rows').children].forEach((row,j)=>row.classList.toggle('active',i===j));
 el('caption').textContent=d.scene+' · '+d.mode;
 el('old').src=el('raw').href=d.prefix+'-before.png';
 el('fresh').src=el('final').href=d.prefix+'-after.png';
 el('left').textContent='Avant · '+fmt(d.a)+' ms';
 el('right').textContent='Après · '+fmt(d.b)+' ms';
 el('movie').hidden=d.video_error===null;
 el('pair').pause();
 if (!el('movie').hidden){
  el('pair').src=el('download').href=d.prefix+'.mp4';
  el('motion').textContent='Capture séparée de 114 images par version, en lecture synchronisée à 30 FPS pour comparer le même mouvement. Écart absolu moyen sur les canaux RVB avant compression vidéo de '+fmt(d.video_error)+' sur 255. Les chronométrages excluent cette capture.';
 }
 const pair=(a,n=2)=>a.map(v=>fmt(v,n)).join(' → ');
 el('stats').innerHTML='<strong>95ᵉ centile</strong> &nbsp;'+pair(d.p95)+' ms &nbsp; · &nbsp; <strong>BLAS</strong> &nbsp;'+pair(d.memory,1)+' Mio après compactage &nbsp; · &nbsp; <strong>TLAS</strong> &nbsp;'+d.builds+' construction, '+d.reuse+' réutilisations<br>'+
 'Temps moyens avant &nbsp; '+d.times[0].map(t=>fmt(t)).join(' / ')+' ms &nbsp; · &nbsp; Après &nbsp; '+d.times[1].map(t=>fmt(t)).join(' / ')+' ms'+
 '<p>Écart absolu moyen sur les canaux RVB de la dernière image du premier passage &nbsp; '+fmt(d.mae)+' sur 255.</p>';
 el('method').textContent=d.times[0].length+' passages par version, en alternant l’ordre. Chaque passage suit la même orbite pendant 12 images de chauffe et '+d.frames+' images mesurées. Le tableau donne la médiane des temps moyens. Les centiles sont également agrégés par médiane.';
}
data.forEach((d,i)=>{
 const r=el('rows').insertRow(), gain=d.a-d.b;
 r.innerHTML='<td><button>'+d.scene+'<br><small>'+d.mode+'</small></button></td><td>'+fmt(d.a)+' ms</td><td>'+fmt(d.b)+' ms</td><td>'+fmt(gain)+' ms · '+fmt(100*gain/d.a,1)+' %</td><td>'+fmt(1000/d.a,1)+' → '+fmt(1000/d.b,1)+'</td><td class="up">'+signed(1000/d.b-1000/d.a)+'</td>';
 r.onclick=()=>select(i);
});
el('split').oninput=divider;divider();select(0);
</script></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    values = summary(folder)
    if not values:
        raise SystemExit("No complete runs")
    (folder / "index.html").write_text(PAGE.replace("__DATA__", json.dumps(values)), encoding="utf8")
