"""Package the lab's P6 display buffers as an offline, interactive comparison."""
from pathlib import Path
import base64,json
views=Path("build/views")
planes={p.stem:base64.b64encode(p.read_bytes()).decode() for p in views.glob("*.ppm")}
assert len(planes)==150,len(planes)
Path("results/compare.html").write_text("""<!doctype html>
<html lang="fr"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>CyNDOF · Banc optique</title>
<style>
*{box-sizing:border-box}body{background:#12181e;color:#eef3f6;font:16px/1.5 system-ui;margin:4vw auto;max-width:1250px;padding:0 24px}
h1{font-size:clamp(28px,4vw,48px);letter-spacing:-.04em;margin:8px 0}b,output{color:#7fe0c6}
p,small{color:#b4c3ce}section,nav{display:flex;flex-wrap:wrap;gap:14px;align-items:center}nav{padding:18px 0;border-block:1px solid #41505b}
select,button{padding:8px;background:#1f303c;color:white;border:1px solid #455763;border-radius:6px;font:inherit}
input{accent-color:#7fe0c6;vertical-align:middle}figcaption{margin-bottom:7px}figure{margin:0;flex:1;min-width:170px}
canvas{image-rendering:pixelated;width:100%;display:block;background:black}section{margin:26px 0}footer{margin-top:30px}
</style>
<b>CyNDOF &nbsp; / &nbsp; 0.1.0 &nbsp; / &nbsp; CPU</b>
<h1>Le fil et les lumières</h1>
<p>La caméra se déplace pendant trois images. Le point quitte le fil à la quatrième et atteint les lumières à la cinquième.</p>
<nav>
<select id="mode" aria-label="Mode"><option value="rt1">Realtime</option><option value="pt1">Lentille · 1 spp</option><option value="pt2">Lentille · 2 spp</option><option value="pt4">Lentille · 4 spp</option></select>
<label><input id="temporal" type="checkbox" checked> Temporel</label>
<label>Image <input id="time" type="range" min="0" max="5" value="3"></label><output id="pose"></output>
<select id="region" aria-label="Recadrage"><option value="8,8,32">Cadre évalué</option><option value="14,15,16">Fil</option><option value="24,16,16">Disques HDR</option><option value="8,12,16">Désoccultation</option></select>
</nav>
<section id="row"></section>
<h2>Comparer sur la même entrée</h2>
<p>Déplacez la séparation. À gauche, le témoin analytique ou le brut. À droite, le modèle expérimental.</p>
<nav><select id="left" aria-label="Témoin"><option value="1">Analytique</option><option value="0">Entrée</option><option value="3">Realtime RayXel CPU</option><option value="ref">Référence</option></select>
<label>Séparation <input type="range" id="split" min="0" max="100" value="50"></label></nav>
<section><canvas style="max-width:520px" width="512" height="512" id="detail"></canvas>
<figure><figcaption>Écart absolu × 4 dans l’aperçu</figcaption><canvas id="delta" style="max-width:340px"></canvas></figure></section>
<footer><small>Scène synthétique 4 · graine 711 · 48 × 48 · 8 px de marge · référence à 512 tirages par pixel · affichage fixe x/(1+x), gamma 2,2.
Les mesures de metrics.csv utilisent les valeurs HDR avant affichage. Realtime RayXel est une transcription CPU du filtre. La rangée de référence est indépendante de l’historique.</small></footer>
<script>
const files="""+json.dumps(planes,separators=(',',':'))+""";
const get=id=>document.getElementById(id);
function render(){
 const rt=get('mode').value==='rt1',t=Number(get('time').value),T=get('temporal').checked;
 const [x,y,w]=get('region').value.split(',').map(Number);
 get('pose').textContent=(t+1)+'/6  ·  '+(t<3?'1,00':t===3?'1,55':'5,00')+' m';
 get('left').options[2].disabled=!rt;if(!rt&&get('left').value==='3')get('left').value='0';
 const images={};
 function obtain(id){
   const key=get('mode').value+'-'+t+((id=='1'||id=='2')&&T?'-T':'')+'-'+id;
   const data=atob(files[key]),off=data.length-48*48*3;
   const img=new ImageData(w,w);
   for(let j=0;j<w*w;j++){
     let k=off+3*(48*(y+Math.floor(j/w))+x+j%w);
     for(let c=0;c<3;c++)img.data[4*j+c]=data.charCodeAt(k+c);
     img.data[4*j+3]=255;
   }
   images[id]=img;return img;
 }
 const list=rt?[['0','Net'],['3','Realtime RayXel CPU']]:[['0','Moyenne brute']];
 list.push(['1','Analytique'],['2','Neuronal'],['ref','Référence']);
 get('row').replaceChildren();
 for(const [id,title] of list){
   const fig=document.createElement('figure'),caption=document.createElement('figcaption'),canvas=document.createElement('canvas');
   caption.textContent=title;canvas.width=canvas.height=w;canvas.getContext('2d').putImageData(obtain(id),0,0);
   fig.append(caption,canvas);get('row').append(fig);
 }
 const a=images[get('left').value],b=images['2'],diff=new ImageData(w,w);
 for(let i=0;i<diff.data.length;i++)diff.data[i]=i%4===3?255:4*Math.abs(a.data[i]-b.data[i]);
 const d=get('delta');d.width=d.height=w;d.getContext('2d').putImageData(diff,0,0);
 const ctx=get('detail').getContext('2d'),s=512*get('split').value/100;
 ctx.imageSmoothingEnabled=false;
 const buffer=document.createElement('canvas');buffer.width=buffer.height=w;
 function paint(img){buffer.getContext('2d').putImageData(img,0,0);ctx.drawImage(buffer,0,0,512,512)}
 paint(b);ctx.save();ctx.beginPath();ctx.rect(0,0,s,512);ctx.clip();paint(a);ctx.restore();
 ctx.fillStyle='#7fe0c6';ctx.fillRect(s-1,0,2,512);
}
document.querySelectorAll('input,select').forEach(e=>e.oninput=render);render();
</script></html>""",encoding="utf-8",newline="\n")
