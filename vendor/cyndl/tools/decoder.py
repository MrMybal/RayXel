# SPDX-License-Identifier: MIT
"""Train the MLPs of Quality v5 as a decoder for scenes they have never seen.

The grids are fast weights: every episode starts them untrained and fits one view, as the engine
does online. The MLPs persist across episodes and scenes, so they learn to answer over empty grids
and to decode grids of every age. Load the result with QualityModel::loadDecoder."""
import argparse
import copy
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from game import Dataset, Game, ENTRIES, MAGIC, check, flat, gradient, labels, pack

TOTAL = sum(ENTRIES)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fixture", type=Path, required=True)
    cli.add_argument("--scene", type=Path, action="append", nargs="+", required=True,
                     help="the datasets of one scene; repeat for every scene")
    cli.add_argument("--bounds", type=float, action="append", nargs=6, metavar="V",
                     help="played area of a scene instead of its manifest bounds; one per --scene")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--steps", type=int, default=24000)
    cli.add_argument("--episode", type=int, default=120, help="steps before a grid starts over")
    cli.add_argument("--parallel", type=int, default=4, help="episodes trained side by side")
    cli.add_argument("--batch", type=int, default=1024, help="points per episode and step")
    cli.add_argument("--threads", type=int, default=8)
    a = cli.parse_args()
    check(not a.bounds or len(a.bounds) == len(a.scene), "one --bounds per --scene")
    check(min(a.steps, a.episode, a.parallel, a.batch) > 0, "training parameters")
    torch.set_num_threads(a.threads)
    torch.manual_seed(1)
    rng = np.random.default_rng(1)
    scenes, first = [], None
    for k, roots in enumerate(a.scene):
        groups, xs, ts, pos = [], [], [], 0
        for root in roots:
            ds = Dataset(root)
            bounds = np.array(a.bounds[k], "<f4") if a.bounds else ds.bounds
            first = bounds if first is None else first
            views = []
            for block in ds.blocks["train"]:
                _, s, light = ds.read(block, "cpu")
                xs.append(pack(s, torch.tensor(bounds)))
                ts.append(labels(s, light))
                views.append((pos, len(s)))
                pos += len(s)
            groups.append(views)
        scenes.append((torch.cat(xs), torch.cat(ts), groups))
        print("scene", [str(r) for r in roots], pos, "points", [len(g) for g in groups], flush=True)
    model = Game()
    seed = (a.fixture / "seed.bin").read_bytes()
    check(seed[:8] == MAGIC, "seed header")
    model.load_flat(np.frombuffer(seed[32:], "<f4"))
    result = copy.deepcopy(model)  # keeps the untrained grids of the seed
    heads = model.heads
    ema = copy.deepcopy(heads).requires_grad_(False)
    opt = torch.optim.AdamW([{"params": [p for p in heads.parameters() if p.ndim == 2]},
                             {"params": [p for p in heads.parameters() if p.ndim == 1], "weight_decay": 0.}],
                            lr=.002, betas=(.9, .99), eps=1e-8, weight_decay=1e-6)
    count = a.parallel
    grids = [torch.zeros(count * TOTAL, 2) for _ in range(2)]
    m = [torch.zeros_like(g) for g in grids]
    v = [torch.zeros_like(g) for g in grids]
    age = np.zeros(count, int)
    current = [None] * count

    def reset(e):
        # Scenes, then their datasets, then their views weigh the same whatever their size.
        scene = scenes[rng.integers(len(scenes))]
        views = scene[2][rng.integers(len(scene[2]))]
        current[e] = (scene, views[rng.integers(len(views))])
        age[e] = 0
        rows = slice(e * TOTAL, (e + 1) * TOTAL)
        for j in range(2):
            grids[j][rows] = torch.empty(TOTAL, 2).uniform_(-1e-4, 1e-4)
            m[j][rows] = 0
            v[j][rows] = 0

    for e in range(count):
        reset(e)
        age[e] = e * a.episode // count  # staggered, so every step mixes grid ages
    shift = (torch.arange(count).repeat_interleave(a.batch) * TOTAL)[:, None, None]
    tick = time.perf_counter()
    errors = {}
    for step in range(1, a.steps + 1):
        xs, ts = [], []
        for e in range(count):
            if age[e] >= a.episode:
                reset(e)
            (x, t, _), (start, n) = current[e]
            i = torch.from_numpy(rng.integers(start, start + n, a.batch))
            xs.append(x[i])
            ts.append(t[i])
        x, t = torch.cat(xs), torch.cat(ts)
        model.grids = torch.nn.ParameterList([g.clone() for g in grids])
        z = F.softplus(torch.cat([head(e) for head, e in zip(heads, model.encode(x, shift))], 1))
        with torch.no_grad():
            # OnlineLive hands the optimizer the gradient of the raw output. See qGradient.
            grad = gradient(z, t) / (1 - (-z).exp()).clamp_min(1e-4) / (6 * len(z))
            err = torch.where(t >= 0, (z - t).square(), 0.).view(count, -1).mean(1)
        for e in range(count):
            errors.setdefault(int(age[e]) * 4 // a.episode, []).append(err[e].item())
        opt.zero_grad(set_to_none=True)
        z.backward(grad)
        for group in opt.param_groups:
            group["lr"] = .002 * (.1 + .45 * (1 + math.cos(math.pi * step / a.steps)))
        opt.step()
        with torch.no_grad():
            for p, q in zip(ema.parameters(), heads.parameters()):
                p.mul_(.999).add_(q, alpha=.001)
            age += 1
            steps = torch.from_numpy(age).float().repeat_interleave(TOTAL)[:, None]
            for j in range(2):
                # Adam at the online grid rate, with the gradient scale of one episode alone.
                g = model.grids[j].grad * count
                m[j].mul_(.9).add_(g, alpha=.1)
                v[j].mul_(.99).addcmul_(g, g, value=.01)
                grids[j] -= .008 * (m[j] / (1 - .9**steps)) / ((v[j] / (1 - .99**steps)).sqrt() + 1e-8)
        if step % 2000 == 0 or step == a.steps:
            row = " ".join(f"{np.mean(errors[k]):.4f}" for k in sorted(errors))
            print("step", step, "MSE by quarter of an episode", row,
                  f"{(time.perf_counter() - tick) / step * 1000:.0f} ms/step", flush=True)
            errors = {}
    result.heads.load_state_dict(ema.state_dict())
    weights = flat(result)
    check(np.isfinite(weights).all(), "nonfinite decoder")
    a.out.mkdir(parents=True, exist_ok=True)
    # The grids are those of the seed and the bounds are never used: loadDecoder replaces both.
    (a.out / "decoder.bin").write_bytes(MAGIC + first.tobytes() + weights.astype("<f4").tobytes())


if __name__ == "__main__":
    main()
