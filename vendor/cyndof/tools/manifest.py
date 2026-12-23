from pathlib import Path
import hashlib,csv,json,struct
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,doc):
    Path(p).write_bytes((json.dumps(doc,ensure_ascii=False,indent=2)+"\n").encode("utf-8"))
rows=list(csv.DictReader(open("results/metrics.csv")))
base=dict(version="0.1.0",qualification="expérimental synthétique uniquement",runtime="CyNNL 0.4.0",units="m, rad, px, HDR RGB linéaire",
          features=["CoC signé / 8","L(base)","L(alternative)","L(premier plan)","contraste","couverture ou protection nette","norme UV lentille (0 en RT)","spp / 4 (0.25 en RT)"],
          L="log1p(max(0,(R+G+B)/3))/4",weights="FP32 little endian, matrices sortie × entrée puis biais, ReLU cachée, sigmoïdes en décodage",
          outputs=["poids du noyau alternatif","correction de couverture","confiance temporelle"],
          generator_sha256=sha("src/data.cpp"),source_sha256={p.as_posix():sha(p) for p in (Path("src/session.cpp"),Path("src/train.cpp"),Path("shaders/CyNDOF.slang"))},
          network_seed=931,batch_seed=902,batch_pixels=96,train_scenes=[0,1,2],validation_scenes=[3],test_scenes=[4,5],
          data_seed=711,frame_size=[48,48],roi=[8,8,32,32],coc_px=[-7,7],bounces=1,
          exposure=1,jitter_px=[0,0],trajectory="shift_px = min(t,3) * (0.44 + 0.065 * scene) / z",
          aperture_by_scene_m="0.122 + 0.012 * scene",
          reference_train_spp=128,reference_test_spp=512,training_cap_px=7,training_aperture_m=[.122,.134,.146],
          shape="circle",vertical_fov_rad=1.05,focus_m=[1,1,1,1.55,5,5],
          limitations="Deux plans, visibilité analytique, translation, pas de verre, pas de transport indirect. Mesures Vulkan absentes.")
for mode in ['rt','pt']:
    path=Path(f"models/{mode}.cnd")
    magic,rev,mid,width,n,checksum=struct.unpack('<6I',path.read_bytes()[:24])
    assert magic==0x46444e43 and rev==1 and mid==(1 if mode=='rt' else 2) and n==width*(width+13)+3
    variants=list(csv.DictReader(open(str(path)+'.csv')))
    best=min((e for e in variants if int(e['variant'])<=1),key=lambda e:float(e['validation_loss']))
    assert width==int(best["width"])
    scores=[{k:r[k] for k in ("scene","spp","temporal","method","log_mae","median","p95","edge_mae")} for r in rows if r["mode"]==mode]
    save(path.with_suffix(".json"),dict(base,mode=mode,spp=[1,2,4] if mode=="pt" else [0],topology=[8,width,width,3],selected=best,scores=scores,file=path.name,sha256=sha(path)))
cap=Path("build/mini.cnf")
save("results/dataset.json",dict(version="CNF1",scene=4,frame=3,trajectory="caméra latérale + rack focus, src/data.cpp",
    frame_size=[48,48],roi=[8,8,32,32],exposure=1,units="m",rgb="linear float32",motion="previous-current UV, top left",jitter_px=[0,0],
    aperture_m=.17,vertical_fov_rad=1.05,focus_m=1.55,spp=4,ref_spp=512,seed=711,bounces=1,
    size_bytes=cap.stat().st_size,sha256=sha(cap),generator_sha256=sha("src/data.cpp"),file=cap.as_posix()))
files=[Path("models", mode+ext) for mode in ("rt", "pt") for ext in (".cnd", ".cnd.csv", ".json")]
files.extend(Path("results", name) for name in ("metrics.csv","half.csv","dataset.json","compare.html","crops.svg","crops.en.svg","convergence.csv"))
Path("results/delivery.sha256").write_bytes("".join(f"{sha(p)}  {p.as_posix()}\n" for p in sorted(files)).encode())
