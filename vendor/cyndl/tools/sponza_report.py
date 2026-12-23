# SPDX-License-Identifier: MIT
"""Standalone comparison from numeric RayXel readbacks. No external resources."""
import argparse
import base64
import json
from pathlib import Path
import struct
import zlib

import numpy as np


def png(rgb):
    # The exact fixed display transform used in game_metrics.py.
    x = np.maximum(0, rgb)
    image = np.rint(255*np.sqrt(x/(1+x))).astype("u1")
    h,w,_ = image.shape
    def chunk(tag, b):
        return struct.pack(">I",len(b))+tag+b+struct.pack(">I",zlib.crc32(tag+b))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR",struct.pack(">IIBBBBB",w,h,8,2,0,0,0)) +
            chunk(b"IDAT",zlib.compress(b"".join(b"\0"+row.tobytes() for row in image))) +
            chunk(b"IEND",b""))


def report(root, step):
    hd = root/"hd"
    run = json.loads((root/f"step{step}/report.json").read_text())
    data = json.loads((hd/"comparison.json").read_text())
    stats = json.loads((hd/"timings.json").read_text())
    meta = json.loads((root/"manifest.json").read_text())
    if run["config"]["scene"] != meta["scene"] or run["eval_split"] != "val":
        raise ValueError("unexpected training report")
    jungle = meta["scene"] == "jungle-pyramid-sun-v1"
    name = "Jungle" if jungle else "Sponza"
    title = "Jungle Ruins · Pyramide" if jungle else "Sponza · Colorful Curtains"
    for mode in ("online", "frozen", "hybrid"):
        data["timings"][mode+"1"] = stats["perf"][mode]
    best, error = min(run["mse"],key=lambda x:x[1])
    images = {}
    for frame in [1,30,120]:
        for mode in ["online1","frozen1","hybrid1","online0","frozen0","hybrid0","ref"]:
            path = hd/("online1" if mode=="ref" else mode)/f"{frame:04}.npz"
            with np.load(path) as a:
                raw = png(a["ref" if mode=="ref" else "hdr"])
            images[mode+str(frame)] = base64.b64encode(raw).decode()
            if frame==1 and mode in ["online1","hybrid1","frozen1","ref"]:
                (root/f"{mode}.png").write_bytes(raw)
    page = """<!doctype html><html lang="fr"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CyNDL · @@title@@</title>
<style>
*{box-sizing:border-box}body{background:#10141a;color:#ecf0f3;margin:0 auto;padding:32px 4vw;font:16px/1.45 system-ui;max-width:1510px}
header{color:#93ded1;font-weight:650;letter-spacing:2px;font-size:13px}h1{font-size:clamp(28px,4vw,48px);line-height:1.12;margin:12px 0}
p,small{color:#b4c0cd}nav{display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin:26px 0 16px}
button,select{padding:9px 16px;border:1px solid #495763;border-radius:6px;color:#e7f2ef;background:#1a222c;cursor:pointer;font:inherit}
button.on{color:#0a1a1b;background:#89ded2}input{accent-color:#89ded2}label{margin-left:auto}
section{display:grid;grid-template-columns:1fr 1fr;gap:16px}article{min-width:0}img{width:100%;display:block}
select{width:100%;margin-bottom:10px;font-weight:600}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;white-space:nowrap}td,th{padding:12px;text-align:right;border-bottom:1px solid #2e3742}
th{color:#b4c0cd;font-size:14px}td:first-child,th:first-child{text-align:left}div{overflow:auto}h2{font-size:20px;margin-top:28px}
@media(max-width:650px){body{padding:20px 12px}section{gap:6px}label{margin:0}select{font-size:14px;padding:8px 4px}}
</style>
<header>CYNDL &nbsp; / &nbsp; GAME BALANCED &nbsp; / &nbsp; QUALITY V5</header>
<h1>@@title@@</h1>
<p>Soleil seul &nbsp;·&nbsp; RayXel sur RTX 3090 &nbsp;·&nbsp; 640 × 640 &nbsp;·&nbsp; Référence à 256 chemins par pixel</p>
<nav>Image <button onclick="show(1)">1</button><button onclick="show(30)">30</button><button onclick="show(120)">120</button>
<label><input id="temporal" type="checkbox" checked onchange="show()"> Stabilisation temporelle</label></nav>
<section><article><select id="left" onchange="show()"></select><img id="a" alt="Rendu de gauche"></article>
<article><select id="right" onchange="show()"></select><img id="b" alt="Rendu de droite"></article></section>
<h2 id="heading"></h2><div><table><thead><tr><th>Mode</th><th>PSNR (dB)</th><th>SSIM</th><th>MAE HDR</th><th>Erreur temporelle</th><th>CyNDL (ms)</th><th>Image GPU (ms)</th></tr></thead><tbody id="metrics"></tbody></table></div>
<p id="foot"></p>
<small>La durée CyNDL comprend les mises à jour en ligne quand elles sont actives. Les temps sont les moyennes des images 6 à 120, avec la médiane de trois essais en mode stabilisé et un essai sans stabilisation. La durée GPU exclut le chargement, la lecture CPU et la présentation. Le modèle figé n’actualise pas ses sondes. Même transformation d’affichage pour tous les rendus.</small>
<h2>Validation sur huit vues distinctes</h2>
<p>Entraînement mixte sur L4 avec 64 vues à 128 chemins par pixel. Meilleure erreur quadratique logarithmique de <b>@@error@@</b> à l’étape <b>@@best@@</b>. Les images ci-dessus appartiennent à une autre trajectoire.</p>
<svg id="plot" viewBox="0 0 1000 185" style="width:100%;background:#151d25" aria-label="Erreur de validation en échelle logarithmique"></svg>
<script>
const data=@@data@@, pictures=@@pictures@@, historyPoints=@@history@@;
const names={online:"En ligne",frozen:"Préentraîné figé",hybrid:"Hybrid",ref:"Référence PT"};
const byId=id=>document.getElementById(id);
for(const id of ['left','right'])for(const [v,t] of Object.entries(names))byId(id).add(new Option(t,v));
byId('right').value='frozen';
let frame=1;
function fmt(x,n=4){return x==null?'—':x.toFixed(n).replace('.',',')}
function show(f=frame){
 frame=f;const flag=byId('temporal').checked?'1':'0';
 for(const el of document.querySelectorAll('button'))el.classList.toggle('on',+el.textContent===f);
 for(const [sel,id] of [['left','a'],['right','b']]){
  const mode=byId(sel).value;
  byId(id).src='data:image/png;base64,'+pictures[mode+(mode==='ref'?'':flag)+frame];
 }
 byId('heading').textContent='Mesures à l’image '+frame;
 const rows=data.metrics.filter(x=>x.frame===frame&&x.run.endsWith(flag));
 byId('metrics').innerHTML=rows.map(x=>'<tr>'+[names[x.run.slice(0,-1)],fmt(x.psnr,2),fmt(x.ssim),fmt(x.hdr_mae),fmt(x.temporal_mae),fmt(data.timings[x.run].ndl_ms,3),fmt(data.timings[x.run].gpu_ms,3)].map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('');
 byId('foot').textContent=frame===1?'La première image n’a pas de prédécesseur.':fmt(100*rows[0].coverage,1)+' % des pixels restent après rejet des désocclusions. L’erreur temporelle mesure la variation du résidu face au path tracing après reprojection.';
}
const scale=x=>7-65*Math.log10(x);
let graph='';
for(const level of [1,.1,.01])graph+='<path stroke="#33414d" d="M75 '+scale(level)+'H965"/><text x="12" y="'+(scale(level)+8)+'" fill="#bccedc">'+level+'</text>';
const end=historyPoints[historyPoints.length-1][0];
for(let step=0;step<=end;step+=1000)graph+='<text x="'+(75+890*step/end)+'" y="178" fill="#bccedc" text-anchor="middle">'+step+'</text>';
byId('plot').innerHTML=graph+'<polyline fill="none" stroke="#89ded2" stroke-width="3" points="'+historyPoints.map(([i,x])=>(75+890*i/end)+','+scale(x)).join(' ')+'"/>';
show();
</script></html>"""
    page = (page.replace("@@title@@",title).replace("@@data@@",json.dumps(data)).replace("@@history@@",json.dumps(run["mse"]))
            .replace("@@best@@",str(best)).replace("@@error@@",f"{error:.6f}".replace(".",","))
            .replace("@@pictures@@",json.dumps(images)))
    (root/f"{name}.html").write_text(page, encoding="utf-8")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("step",type=int)
    args = cli.parse_args()
    report(args.root,args.step)

