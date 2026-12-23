# SPDX-License-Identifier: MIT
"""Plan views, validate local RayXel blocks and package train/val only."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import zlib

import numpy as np
from game import Dataset, POINT, check
from game_metrics import compare

SIDE = 96
SAVED = (1, 29, 30, 119, 120)
BOUNDS = [-16.2555752, -1.14113498, -9.41208744, 20.0113049, 18.7672291, 14.3739328]


# The first ten paths stay in the nave. A model trained on them alone shows
# blotches wherever the player walks next: these cover the side arcades, the
# ambulatories, the upper galleries and the nave seen from above.
WIDE = [
    ((-10,1.6,4.5),(-4,2.4,4.4),(10.5,1.7,4.6),(16.5,2.6,4.8)),
    ((10.5,1.7,4.4),(4.5,4.2,4.6),(-10,1.6,4.7),(-16,4,4.3)),
    ((-10,1.6,-5.2),(-4,2.5,-5),(10.5,1.7,-5.3),(16.5,2.2,-5.5)),
    ((10.5,1.8,-5.4),(4.5,4.3,-5.2),(-10,1.5,-5),(-16,4.1,-5.4)),
    ((-9,1.7,4.8),(-5,1,-2),(10,1.6,4.2),(14,.8,-1)),
    ((10,1.7,-5.6),(6,1.2,2),(-9,1.6,-4.6),(-13,.9,1)),
    ((-8,1.5,4),(-4,.5,6.5),(9,1.6,5),(13,3.5,6.3)),
    ((9,1.5,-4.4),(5,3.5,-7),(-8,1.6,-5.6),(-12,.5,-6.8)),
    ((-10.3,1.7,-5),(-4,2,-3),(-10.3,1.7,5),(-4,2.6,3)),
    ((12.3,1.7,-5),(6,2.4,-5.5),(12.3,1.7,5),(6,2,5.5)),
    ((-10,6.3,4.6),(-4,6.6,4.5),(11,6.3,4.6),(17,6.9,4.7)),
    ((11,6.3,-5.2),(5,6.8,-5.1),(-10,6.3,-5.2),(-16,6.4,-5.3)),
    ((-4,6.4,3.8),(-1,1,-1),(9,6.4,3.8),(12,2,-2)),
    ((9,6.4,-4.2),(6,1.5,1),(-4,6.4,-4.2),(-7,3,2)),
    ((-8.5,6.3,-5),(-2,6,-2),(-8.5,6.3,5),(-2,5,2)),
    ((-4,8,0),(4,1,1.5),(9,9,-.3),(1,2,-2)),
    ((9,7,.5),(0,6.5,-4),(-4,7.5,0),(-10,6,4)),
    # Validation only.
    ((-7,1.8,4.3),(-1,3,4.6),(8,1.7,4.8),(14,2.2,4.4)),
    ((9,1.6,-5),(3,2.8,-5.3),(-7,1.9,-5.4),(-13,3.2,-5.1)),
    ((-7,6.4,4.4),(-1,6,4),(8,6.4,4.8),(14,6.6,4.4))]


def cameras(wide=False):
    # Eye and target interpolate along separate, disjoint trajectories in metres.
    paths = [
        ((-8.6,1.54,-.32),(-2.3,2.58,-.15),(-1.4,1.65,-.18),(6,2.2,-.25)),
        ((8,1.68,.64),(1,1.6,.15),(.55,1.39,.45),(-6,2,.8)),
        ((-6,1.28,1.3),(-3,1,-1.7),(7,1.75,1.55),(9,2.6,-2.2)),
        ((6.5,1.35,-1.4),(4,.9,1.8),(-7,1.82,-1.55),(-9,2.8,2.1)),
        ((-7.5,2.3,.15),(-3,5.2,2),(5.5,2.4,-.23),(9,4.2,1.7)),
        ((7.8,2.35,.2),(3,5.4,-2),(-5.4,2.35,.11),(-9,4.7,-2.25)),
        ((-7.4,1.25,-.85),(-3,.5,-.4),(3.8,1.28,-1.1),(8,.42,-.75)),
        ((7.2,1.26,1.1),(3,.54,.41),(-3.9,1.35,.91),(-8,.45,.5)),
        ((-6.1,1.88,.9),(-.7,2.1,-.65),(.2,1.8,1.12),(6.3,1.8,.05)),
        ((5.8,1.65,-.75),(1.6,2.4,.51),(-1,1.84,-.86),(-7.3,2,.19))]
    for k, (p, q, r, s) in enumerate(paths + (WIDE if wide else [])):
        split = "train" if k < 8 or 10 <= k < len(paths) + len(WIDE) - 3 else "val"
        for j, t in enumerate(np.linspace(0, 1, 8 if split == "train" else 4)):
            eye = (1-t)*np.array(p) + t*np.array(r)
            target = (1-t)*np.array(q) + t*np.array(s)
            yield split, f"path{k}", f"{split}{k}_{j}", eye, target, 62


def test_camera(frame):
    t = (frame-1)/119
    # Off-axis dolly and turn toward the arcade, close to the occluding columns.
    e = np.array([-7.8+9.4*t, 1.52+.08*math.sin(4*t), -1.65-.55*math.sin(3*t)])
    q = e + np.array([4.9, .8-1.6*t, 1.5-3.4*t])
    return e, q, 62


def pyramid_views():
    eye = np.array([28.8,1.385,43.274])
    target = np.array([24.42,1.468,37.814])
    f = target-eye
    f[1] = 0
    f /= np.linalg.norm(f)
    side = np.array([-f[2],0,f[0]])
    for k in range(10):
        split = "train" if k<8 else "val"
        for j,t in enumerate(np.linspace(-1,1,8 if k<8 else 4)):
            lateral = (k%4-1.5)*.43 + .7*t
            p = eye + lateral*side + f*(.65*t + (k//4)*.24)
            p[1] += .20*(k%3) + .1*t
            q = target + ((k%4-1.5)*1.3 - .9*t)*side
            q[1] += (k//4)*1.1 + .85*t
            yield split,f"pyramid{k}",f"{split}{k}_{j}",p,q,46


def pyramid_test(frame):
    t=(frame-1)/119
    return ([28.8-.85*t,1.385+.12*t,43.274-.6*t],
            [24.42+.45*t,1.468+1.9*t,37.814-.7*t],46)


def scene_meta(jungle=False):
    meta = dict(format="CyNDL-Game-1", scene="sponza-colorful-curtains-sun-v1", bounds=BOUNDS,
                position="world", motion="prevUV-curUV", primaryEmission=False,
                sun=[.0993807986,-.993807971,.0496903993,31.,28.21,23.87], sunRadius=.012,
                views=[])
    if jungle:
        meta.update(scene="jungle-pyramid-sun-v1",
                    bounds=[-4031.17651,-63.0398254,-1421.91577,3973.59009,103.477776,1626.37732],
                    sun=[-.300909013,-.859740019,-.412675232,5,4.55,3.85])
    return meta


def view(key, trajectory, split, eye, aim, fov, side=SIDE, spp=128):
    direction = (aim-eye)/np.linalg.norm(aim-eye)
    up = np.cross(np.cross(direction, [0,1,0]), direction)
    up /= np.linalg.norm(up)
    return dict(id=key, trajectory=trajectory, split=split, size=[side,side],
                spp=spp, camera=[*eye,*direction,*up,fov], blocks=[key+".bin"])


def plan(root, jungle=False, wide=False):
    root.mkdir(exist_ok=True, parents=True)
    capture, movie = [f"{SIDE} {SIDE}\n"], [f"{SIDE} {SIDE}\n"]
    def line(key, samples, p, q, fov):
        return f"{key} {samples} " + " ".join(f"{v:.12g}" for v in [*p,*q,fov]) + "\n"

    meta = scene_meta(jungle)
    if wide:
        meta.update(scene="sponza-colorful-curtains-sun-wide-v1")
    test = pyramid_test if jungle else test_camera
    for split, trajectory, key, eye, aim, fov in (pyramid_views() if jungle else cameras(wide)):
        meta["views"].append(view(key, trajectory, split, eye, aim, fov))
        capture.append(line(key, 128, eye, aim, fov))
    views = len(capture)
    for f in range(1,121):
        key = f"{f:04}"
        movie.append(line(key, int(f in SAVED), *test(f)))
        if f in SAVED:
            capture.append(line(key, 256, *test(f)))
    for f in (1,30,120):
        capture.append(line(f"noise{f}", 256, *test(f)))
    (root/"capture.txt").write_text("".join(capture))
    (root/"movie.txt").write_text("".join(movie))
    (root/"manifest.json").write_text(json.dumps(meta, indent=2))
    hd = root/"hd"
    hd.mkdir(exist_ok=True)
    (hd/"capture.txt").write_text("640 640\n"+"".join(capture[views:views+5]))
    (hd/"movie.txt").write_text("640 640\n"+"".join(movie[1:]))
    (hd/"perf.txt").write_text("640 640\n"+"".join(row.replace(" 1 "," 0 ",1) if row[5]=="1" else row
                                                for row in movie[1:]))


def rgb(points):
    return points["light"][:, :9].reshape(-1,3,3).sum(1) + points["surface"][:, 15:18]


def prepare(root):
    ds = Dataset(root)
    check(np.array_equal(np.loadtxt(root/"bounds.txt").astype("f"), ds.bounds), "RXS bounds")
    chunks, stats = [], []
    for split in ("train", "val"):
        for block in ds.blocks[split]:
            pts, _, _ = ds.read(block, "cpu")
            s = pts["surface"]
            valid = s[:,3] > 0
            eye = np.array(block[1]["camera"][:3])
            delta = eye - s[valid,:3]
            check(np.allclose(delta/np.linalg.norm(delta,axis=1,keepdims=True), s[valid,8:11], atol=2e-4),
                  "position space mismatch")
            check(np.array_equal(pts["pixel"],np.arange(SIDE**2)), "misaligned IDs")
            stats.append([block[1]["id"],int(valid.sum()),float(np.median(s[valid,3])),
                          float(rgb(pts).mean()),float(pts["light"][:,9:].mean())])
            # Lossless byte shuffle. All 192 bytes per observation survive the round trip.
            chunks.append(pts.view("u1").reshape(len(pts),-1).T.tobytes())
    for f in (1,30,120):
        a,b = [np.fromfile(root/name, POINT) for name in (f"{f:04}.bin",f"noise{f}.bin")]
        check(np.allclose(a["surface"],b["surface"],atol=1e-5), "reference mismatch")
        print(f, "256 spp duplicate HDR MAE",float(np.abs(rgb(a)-rgb(b)).mean()))
    print("minimum hits, depth, radiance, direct", np.min([row[1:] for row in stats],axis=0))
    print("maximum hits, depth, radiance, direct", np.max([row[1:] for row in stats],axis=0))
    (root/"stats.json").write_text(json.dumps(stats))
    files = []
    for start in range(0,len(chunks),8):
        name = f"points{start//8}.z"
        data = zlib.compress(b"".join(chunks[start:start+8]), 3)
        (root/name).write_bytes(data)
        files.append([name,len(data),hashlib.sha256(data).hexdigest()])
    print("hash",ds.signature,"bytes",sum(row[1] for row in files))
    manifest = json.loads((root/"manifest.json").read_text())
    (root/"transfer.json").write_text(json.dumps(dict(files=files,manifest=manifest,signature=ds.signature)))


def evaluate(root, prefix=""):
    # Keep both the steps that update weights and the frozen inference-only timings.
    # gpuNdlMs includes the online optimizer where enabled.
    import torch
    torch.set_num_threads(4)
    w, h = map(int,(root/"movie.txt").read_text().splitlines()[0].split())
    surface_type = np.dtype([("surface", "<f4", 31), ("ids", "<u4", 2), ("motion", "<f4", 2)])
    modes = [root/f"{kind}{t}" for t in (1,0) for kind in ("online",prefix+"frozen",prefix+"hybrid")]
    results = {}
    for folder in modes:
        with (folder/"timing.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        check(len(rows)==120, "missing frames")
        trained = "frozen" not in folder.name
        check(int(rows[-1]["updates"]) == (240 if trained else 0), "model reset")
        results[folder.name] = {k:float(np.mean([float(r[k]) for r in rows[5:]]))
                                for k in ("gpu_ms","paths_ms","ndl_ms","step_ms")}
        for f in SAVED:
            key = f"{f:04}"
            row = rows[f-1]
            check(row["frame"]==key, "timing order")
            ref = np.fromfile(root/f"{key}.bin",POINT)
            hdr = np.fromfile(folder/f"{key}.rgba","<f4").reshape(h,w,4)[:,:,:3]
            surf = np.fromfile(folder/f"{key}.surface",surface_type).reshape(h,w)
            s = surf["surface"]
            check(np.abs(s[:,:,:3]-ref["surface"][:,:3].reshape(h,w,3)).max() < .01,
                  "PT and render geometry mismatch")
            np.savez(folder/f"{key}.npz", hdr=hdr, ref=rgb(ref).reshape(h,w,3), world=s[:,:,:3],
                     normal=s[:,:,4:7],depth=s[:,:,3],motion=surf["motion"],ids=surf["ids"],
                     capture_id="pilot-sun-"+key, frame_ms=float(row["gpu_ms"]),infer_ms=float(row["ndl_ms"]))
    data = list(compare(modes))
    for rec in data:
        rec["run"] = Path(rec["run"]).name
        rec["ndl_ms"] = rec.pop("infer_ms")
        print(rec["run"],rec["frame"],*(round(rec[k],5) for k in ("psnr","ssim","hdr_mae")),
              rec.get("temporal_mae"),rec.get("coverage"))
    (root/(prefix+"comparison.json")).write_text(json.dumps(dict(metrics=data, timings=results),indent=2,allow_nan=False))
    print(results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["plan","prepare","evaluate"])
    cli.add_argument("root", type=Path)
    cli.add_argument("--jungle",action="store_true")
    cli.add_argument("--wide",action="store_true",help="Sponza: also plan the arcades, galleries and high views")
    opt = cli.parse_args()
    check(not (opt.jungle and opt.wide), "--wide is for Sponza")
    if opt.action=="plan":
        plan(opt.root,opt.jungle,opt.wide)
    else:
        {"prepare":prepare,"evaluate":evaluate}[opt.action](opt.root)

