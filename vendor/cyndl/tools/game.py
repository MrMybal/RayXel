# SPDX-License-Identifier: MIT
"""Offline trainer for CyNDL Quality v5, Game Balanced. Requires NumPy and PyTorch."""
import argparse
import copy
import hashlib
import json
import math
import os
import random
import struct
import subprocess
import time
import zlib
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

# 140-byte QualitySurface, 40-byte QualitySample, 12-byte directDiffuse.
# Integer fields must never pass through floating-point conversion.
POINT = np.dtype([("surface", "<f4", 31), ("ids", "<u4", 2), ("motion", "<f4", 2),
                  ("pixel", "<u4"), ("light", "<f4", 12)])
MAGIC = b"CYGBv1\0\0"
LEVELS = [int(8 * 1.5**i) for i in range(10)]
ENTRIES = [min(16384, (n + 1)**3) for n in LEVELS]


def check(ok, what):
    if not ok:
        raise ValueError(what)


class Dataset:
    def __init__(self, root):
        data = (root / "manifest.json").read_bytes()
        m = self.meta = json.loads(data)
        check(m["format"] == "CyNDL-Game-1" and m["scene"] and m["position"] == "world"
              and m["motion"] == "prevUV-curUV" and m["primaryEmission"] is False, "conventions")
        self.bounds = np.array(m["bounds"], dtype="<f4")
        check(self.bounds.shape == (6,) and np.isfinite(self.bounds).all()
              and (self.bounds[:3] < self.bounds[3:]).all(), "bounds")
        check(len(m["sun"]) == 6 and np.isfinite(m["sun"]).all(), "sun")
        paths, views, groups = set(), set(), {}
        self.blocks = {k: [] for k in ("train", "val", "test", "control")}
        digest = hashlib.sha256(data)
        for v in m["views"]:
            split, group = v["split"], v["trajectory"]
            check(v["id"] not in views and groups.setdefault(group, split) == split, "split leak")
            views.add(v["id"])
            w, h = v["size"]
            check(min(w, h, v["spp"]) > 0 and len(v["camera"]) == 10
                  and np.isfinite(v["camera"]).all() and v["blocks"], "view")
            for name in v["blocks"]:
                path = (root / name).resolve()
                check(path.is_relative_to(root.resolve()) and path not in paths, "block path")
                paths.add(path)
                n, extra = divmod(path.stat().st_size, POINT.itemsize)
                check(not extra and 0 < n <= 65536, "block length")
                self.blocks[split].append((path, v, n))
                if split in ("train", "val"):
                    digest.update(hashlib.sha256(path.read_bytes()).digest())
        self.signature = digest.hexdigest()
        check(self.blocks["train"] and (m["scene"] == "synthetic-v1" or self.blocks["val"]),
              "missing train or validation data")

    @staticmethod
    def read(block, device):
        path, v, n = block
        points = np.fromfile(path, POINT)
        w, h = v["size"]
        check(len(points) == n and points["pixel"].max() < w * h, "point count or pixel")
        for field in ("surface", "motion", "light"):
            check(np.isfinite(points[field]).all(), f"nonfinite {field}")
        light = points["light"]
        check((light >= 0).all() and (light[:, 9:] <= light[:, :3] + 1e-5).all(), "directDiffuse")
        # Metadata, uint32 IDs and motion remain available in points for diagnostics.
        return points, torch.tensor(points["surface"].copy(), device=device), torch.tensor(
            light.copy(), device=device)


def pack(s, bounds):
    p = ((s[:, :3] - bounds[:3]) / (bounds[3:] - bounds[:3])).clamp(0, 1)
    return torch.cat((p, s[:, 8:11], s[:, 4:7], s[:, [7, 11]].clamp(0, 1),
                      s[:, 27:28] * .5, s[:, 28:31]), 1)


def factors(s):
    a = 1 - (s[:, 4:7] * s[:, 8:11]).sum(1, keepdim=True).clamp(0, 1)
    f0 = s[:, 21:24]
    f = f0 + (1 - f0) * (a*a*a*a*a)
    return s[:, 18:21], f.clamp_min(.001), s[:, 24:27]


def labels(s, light):
    kd, fr, kt = factors(s)
    d, spec, t, direct = light.clamp_min(0).chunk(4, 1)
    div = kd.clamp_min(.001)
    through = t / kt.clamp_min(.001)
    residual = (d - kd * (d / div)).relu() + (t - kt * through).relu()
    indirect = (d - direct).relu()
    rgb = torch.cat(((d - indirect) / div, indirect / div, (spec + residual) / fr, through), 1)
    visible = (s[:, 3:4] > 0) & (torch.cat((kd, kd, fr, kt), 1) > 0)
    return torch.where(visible, torch.log2(1 + rgb), -1.)


def gradient(z, t):
    return torch.where(t >= 0, .69314718 * (1 - (t-z).clamp_max(6).exp2()), 0.)


def hdr(s, z):
    kd, fr, kt = factors(s)
    d, ind, spec, t = (z.clamp(0, 60).exp2() - 1).chunk(4, 1)
    return torch.where(s[:, 3:4] > 0, torch.cat((kd*(d+ind), fr*spec, kt*t), 1), 0.)


def sh(v, degree):
    length = v.square().sum(1, keepdim=True).sqrt()
    x, y, z = (v * torch.where(length > 1e-8, length.reciprocal(), 0.)).unbind(1)
    c, b = .4886025119029199, 1.0925484305920792
    basis = [torch.full_like(x, .28209479177387814), -c*y, c*z, -c*x]
    if degree == 3:
        basis.extend([b*(x*y), -b*(y*z), .31539156525252005*(3*(z*z)-1),
                      -b*(x*z), .5462742152960396*(x*x-y*y)])
    return torch.stack(basis, 1)


def blob(r):
    u = (torch.arange(5, device=r.device)*.5 - 2*r).clamp(-1, 1)
    u2 = u*u
    u3 = u2*u
    cdf = .5 + .9375*(u - (2/3)*u3 + .2*(u3*u2))
    return torch.where(u <= -1, 0., torch.where(u >= 1, 1., cdf)).diff(dim=1)


class Game(nn.Module):
    def __init__(self):
        super().__init__()
        self.grids = nn.ParameterList([nn.Parameter(torch.empty(sum(ENTRIES), 2)) for _ in range(2)])
        self.heads = nn.ModuleList([
            nn.Sequential(nn.Linear(48, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(),
                          nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 6)) for _ in range(2)])
        self.register_buffer("res", torch.tensor(LEVELS).view(1, -1, 1))
        self.register_buffer("offset", torch.tensor([0] + np.cumsum(ENTRIES[:-1]).tolist()))
        self.register_buffer("corners", torch.tensor([[(c >> d) & 1 for d in range(3)]
                                                       for c in range(8)]))

    def ordered(self):
        for grid, head in zip(self.grids, self.heads):
            yield grid
            yield from head.parameters()

    @torch.no_grad()
    def load_flat(self, flat):
        pos = 0
        for param in self.ordered():
            end = pos + param.numel()
            param.copy_(torch.from_numpy(flat[pos:end].copy()).view_as(param))
            pos = end
        check(pos == flat.size and np.isfinite(flat).all(), "parameter count or value")

    def encode(self, x, shift=0):
        # shift selects one of several grid tables stored end to end, per point.
        p = x[:, None, :3] * self.res
        i = torch.minimum(p.long(), self.res - 1)
        frac = (p - i).unsqueeze(2)
        a, b, c = (i.unsqueeze(2) + self.corners).unbind(-1)
        side = self.res + 1
        dense = a + side * (b + side * c)
        hashed = (a ^ (b * 2654435761) ^ (c * 805459861)) & 16383
        indices = self.offset[:, None] + torch.where(side**3 <= 16384, dense, hashed) + shift
        wx, wy, wz = torch.where(self.corners.bool(), frac, 1-frac).unbind(-1)
        weights = (wx * (wy * wz)).unsqueeze(-1)
        common = torch.cat((sh(x[:, 6:9], 2), blob(x[:, 9:10]), x[:, 10:]), 1)
        enc = []
        for j, grid in enumerate(self.grids):
            features = (grid[indices] * weights).sum(2).flatten(1)
            parts = [features, common] if not j else [features, sh(x[:, 3:6], 3), common]
            enc.append(F.pad(torch.cat(parts, 1), (0, 6 if j else 15)))
        return enc

    def forward(self, x, amp=False):
        enc = self.encode(x)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            raw = [head(e) for head, e in zip(self.heads, enc)]
        return F.softplus(torch.cat(raw, 1).float()), enc


def report(name, actual, expected, tolerance=1e-5):
    err = (actual - expected).abs()
    stats = {"max": err.max().item(), "mean": err.mean().item()}
    check(torch.all(err <= tolerance * (1 + expected.abs())), f"{name}: {stats}")
    return stats


@torch.no_grad()
def parity(model, root, device):
    ds = Dataset(root)
    _, s, light = ds.read(ds.blocks["train"][0], device)
    x = pack(s, torch.tensor(ds.bounds, device=device))
    y = labels(s, light)
    z, enc = model(x)
    ref = torch.tensor(np.fromfile(root / "reference.bin", "<f4").reshape(len(s), 156), device=device)
    stats = {"pack": report("pack", x, ref[:, :15]), "labels": report("labels", y, ref[:, 15:27])}
    for j in range(2):
        k, cold = 27 + j*60, slice(j*6, j*6+6)
        stats[f"enc{j}"] = report("encoding", enc[j], ref[:, k:k+48])
        stats[f"head{j}"] = report("head", z[:, cold], ref[:, k+48:k+54])
        stats[f"grad{j}"] = report("gradient", gradient(z, y)[:, cold], ref[:, k+54:k+60])
    stats["hdr"] = report("hdr", hdr(s, z), ref[:, -9:])
    x[:, 3:6].neg_()
    check(torch.equal(model(x)[0][:, :6], z[:, :6]), "diffuse depends on view")
    return stats


def flat(model):
    return torch.cat([p.detach().flatten() for p in model.ordered()]).cpu().numpy()


def verify_snapshot(path, run, ds, model, bounds, device):
    data = path.read_bytes()
    header = struct.pack("<5I7f2I", 0x4c444e43, 5, 1, 0, 14, *ds.bounds, .985, 0, 42)
    check(data[:56] == header and zlib.crc32(data[:-4]) == int.from_bytes(data[-4:], "little"),
          "Quality v5 header or CRC")
    weights = (run / "ema.bin").read_bytes()
    check(weights[:32] == MAGIC + ds.bounds.tobytes() and
          np.frombuffer(weights[32:], "<f4").astype("<f2").tobytes() == data[56:-4], "FP16 payload")
    model.load_flat(np.frombuffer(data[56:-4], "<f2").astype("<f4"))
    _, s, _ = ds.read(ds.blocks["train"][0], device)
    with torch.no_grad():
        pred = hdr(s, model(pack(s, bounds))[0])
    truth = torch.tensor(np.fromfile(str(path)+".pred", "<f4").reshape(len(s), 9), device=device)
    stats = report("v5", pred, truth, 2e-5)
    print("C++ reload vs PyTorch", stats)
    (run / "parity.json").write_text(json.dumps(stats, indent=2))


def save_state(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def run(args):
    device = args.device
    cuda = device == "cuda"
    check(cuda or not args.amp, "FP16 requires CUDA")
    check(0 < args.steps and 0 < args.batch <= 65536 and args.interval > 0, "training parameters")
    gpu = "cpu"
    if cuda:
        smi = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                      text=True).strip()
        gpu = torch.cuda.get_device_name(0)
        check(torch.cuda.device_count() == 1 and gpu == smi and "L4" in gpu, "expected one L4")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        torch.cuda.reset_peak_memory_stats()
    else:
        torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    ds = Dataset(args.data or args.fixture)
    if args.bounds:
        # The engine must initialize CyNDL with these same bounds.
        ds.bounds = np.array(args.bounds, dtype="<f4")
        check(np.isfinite(ds.bounds).all() and (ds.bounds[:3] < ds.bounds[3:]).all(), "bounds")
        ds.meta["bounds"] = ds.bounds.tolist()
    bounds = torch.tensor(ds.bounds, device=device)
    model = Game().to(device)
    seed = (args.fixture / "seed.bin").read_bytes()
    check(seed[:8] == MAGIC, "seed header")
    model.load_flat(np.frombuffer(seed[32:], "<f4"))
    out = args.out
    if args.verify:
        verify_snapshot(args.verify, out, ds, model, bounds, device)
        return
    initial = parity(model, args.fixture, device)
    print(gpu, "C++ parity", initial, flush=True)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "resume.pt"
    check(args.resume or not checkpoint.exists(), "choose a fresh --out or pass --resume")
    ema = copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.AdamW([
        {"params": model.grids.parameters(), "lr": .008},
        {"params": [p for p in model.heads.parameters() if p.ndim == 2]},
        {"params": [p for p in model.heads.parameters() if p.ndim == 1], "weight_decay": 0.},
    ], lr=.006, betas=(.9, .99), eps=1e-8, weight_decay=1e-6, foreach=False)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp, init_scale=32.)
    config = dict(model="Game-Balanced-Quality-v5", scene=ds.meta["scene"], bounds=ds.meta["bounds"],
                  seed=42, ema=.985, batch=args.batch, amp=args.amp, device=gpu, shuffle=args.shuffle,
                  torch=str(torch.__version__), data=ds.signature, seed_sha256=hashlib.sha256(seed).hexdigest())
    start, seconds, history = 0, 0., []
    if args.resume:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        check(state["config"] == config, "incompatible dataset, precision or training configuration")
        start, seconds, history = state["step"], state["seconds"], state["history"]
        check(start < args.steps, "target step already reached")
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch_rng"])
        if cuda:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        del state
    train = ds.blocks["train"]
    validation = ds.blocks["val"] or train
    cumulative = np.cumsum([b[2] for b in train]).tolist()

    @torch.no_grad()
    def evaluate():
        total, count = torch.zeros((), device=device), 0
        for block in validation:
            _, s, l = ds.read(block, device)
            for a, b in zip(s.split(args.batch), l.split(args.batch)):
                z = ema(pack(a, bounds))[0]
                t = labels(a, b)
                total += torch.where(t >= 0, (z-t).square(), 0.).sum()
                count += t.numel()
        score = total.item()/count
        check(math.isfinite(score), "nonfinite validation")
        return score

    def sync():
        if cuda:
            torch.cuda.synchronize()

    if not start:
        history.append([0, evaluate()])
    print("start", start, "EMA MSE", history[-1][1], flush=True)
    previous = None
    if args.shuffle:
        # One view per step makes consecutive steps pull the shared MLP toward
        # different views. Draw every batch from all the training views instead.
        loaded = [ds.read(block, device)[1:] for block in train]
        packed = torch.cat([pack(s, bounds) for s, _ in loaded])
        target = torch.cat([labels(s, l) for s, l in loaded])
        del loaded
    sync()
    tick = time.perf_counter()
    for step in range(start+1, args.steps+1):
        if not args.shuffle:
            block = random.choices(train, cum_weights=cumulative)[0]
            if block != previous:
                _, surface, light = ds.read(block, device)
                packed, target = pack(surface, bounds), labels(surface, light)
                previous = block
        idx = torch.randint(len(packed), (args.batch,), device=device)
        x, t = packed[idx], target[idx]
        opt.zero_grad(set_to_none=True)
        z = model(x, args.amp)[0]
        # QualityModel::train divides each output gradient by 6 * sampleCount.
        # The reported masked MSE is a diagnostic, not the differentiated loss.
        grad = gradient(z.detach(), t) / (6 * args.batch)
        scaler.scale(z).backward(grad)
        scaler.unscale_(opt)
        norm = nn.utils.clip_grad_norm_(model.parameters(), math.inf, error_if_nonfinite=True)
        check(torch.isfinite(z).all().item(), "nonfinite prediction")
        scaler.step(opt)
        scaler.update()
        beta = min(.985, (1+step)/(10+step))
        with torch.no_grad():
            for a, b in zip(ema.parameters(), model.parameters()):
                a.mul_(beta).add_(b, alpha=1-beta)
        if step % args.interval == 0 or step == args.steps:
            sync()
            seconds += time.perf_counter() - tick
            score = evaluate()
            history.append([step, score])
            print("step", step, "EMA MSE", score, "grad", norm.item(), "scale", scaler.get_scale(),
                  "points/s", int(step*args.batch/seconds), flush=True)
            algorithm, keys, pos, gaussian, cached = np.random.get_state()
            save_state(checkpoint, dict(config=config, step=step, seconds=seconds, history=history,
                       model=model.state_dict(), ema=ema.state_dict(), optimizer=opt.state_dict(),
                       scaler=scaler.state_dict(), python=random.getstate(),
                       numpy=(algorithm, keys.tolist(), pos, gaussian, cached),
                       torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all() if cuda else []))
            if score < min(v for _, v in history[:-1]):
                (out / "best.bin").write_bytes(MAGIC + ds.bounds.tobytes() + flat(ema).astype("<f4").tobytes())
            tick = time.perf_counter()
    stats = dict(config=config, steps=args.steps, eval_split="val" if ds.blocks["val"] else "train",
                 parity=initial, mse=history, seconds=seconds, points_per_s=args.steps*args.batch/seconds,
                 peak_MiB=torch.cuda.max_memory_allocated()/2**20 if cuda else 0,
                 scale=scaler.get_scale(), resumed_at=start)
    (out / "report.json").write_text(json.dumps(stats, indent=2, allow_nan=False))
    (out / "ema.bin").write_bytes(MAGIC + ds.bounds.tobytes() + flat(ema).astype("<f4").tobytes())
    print(json.dumps({k: v for k, v in stats.items() if k not in ("config", "parity")}))
    if ds.meta["scene"] == "synthetic-v1":
        check(history[-1][1] < history[0][1], "no convergence")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fixture", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--data", type=Path)
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    cli.add_argument("--steps", type=int, default=128)
    cli.add_argument("--interval", type=int, default=32)
    cli.add_argument("--batch", type=int, default=4096)
    cli.add_argument("--amp", action="store_true")
    cli.add_argument("--shuffle", action="store_true", help="draw each batch from all training views")
    cli.add_argument("--bounds", type=float, nargs=6, metavar="V",
                     help="position bounds of the played area instead of the scene bounds of the manifest")
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--verify", type=Path)
    run(cli.parse_args())
