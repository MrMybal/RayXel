# SPDX-License-Identifier: MIT
"""Offline study of the correction of VkQualitySession: the online cache corrected by traced samples.

    capture RAYXEL OUT          a 256 spp reference and 16 independent one-path captures per view
    run OUT SCENE [--points N]  cold start, view change and per-scene weights, PSNR at six frames

The cache trains as VkQualitySession does, 4096 pixels and two Adam steps per frame on one-path
labels, and its EMA is displayed. Each frame N pixels are traced, all of them with --points 0,
and the image is corrected as the passes QualityCollect, QualitySmooth, QualityGate and
QualityCorrect of shaders/quality.slang do, in demodulated linear light:

    image = cache + s * F(samples - cache) - (1 - a) * (cache - F(cache))

The samples are averaged over time in cells, in two independent halves. F is a fixed edge-aware
filter, with no learned part. s compares the two halves over a wide region to tell a real
difference from noise, so a prediction that is right is left alone. a drops the detail of the
cache where the correction is large against the light."""
import argparse
import copy
import os
import subprocess
from pathlib import Path

import numpy as np
import torch
from game import Game, POINT, check, factors, gradient, labels, pack

ROOT = Path(__file__).resolve().parents[1]
SIDE, POOL, FRAMES = 384, 16, (1, 5, 15, 30, 60, 120)
# As quality.slang and quality_vk.cpp: passes of the regional comparison, its margin, threshold on
# the detail, share of the earlier samples kept each frame.
REGION, MARGIN, DETAIL, KEEP = 3, 1., 1., 31 / 32
# Bounds of the grids, views as eye, target and vertical field of view, and view changes.
SCENES = {
    "sponza": dict(
        bounds=[-16.2555752, -1.14113498, -9.41208744, 20.0113049, 18.7672291, 14.3739328],
        views={"nave1": [-7, 1.82, -1.55, -9, 2.8, 2.1, 62], "arcade1": [-6, 1.7, 4.6, 0, 2.6, 4.6, 62],
               "nave2": [.2, 1.8, 1.12, 6.3, 1.8, .05, 62], "arcade2": [2, 1.7, -4.6, -4, 3.4, -4.9, 62]},
        cuts=[("nave1", "arcade1"), ("arcade1", "nave2"), ("nave2", "arcade2")], decoder="jungle"),
    "jungle": dict(
        bounds=[-89.08216, -4.9388695, -48.867367, 31.634504, 13.247321, 44.001774],
        views={"pyramid1": [28.4712294377, 1.485, 42.0890802064, 23.21095065, 4.518, 38.7838967313, 46],
               "pyramid2": [28.8284154456, 1.685, 44.0845045111, 25.62904935, .618, 36.8441032687, 46]},
        cuts=[("pyramid1", "pyramid2"), ("pyramid2", "pyramid1")], decoder="sponza"),
}


def capture(rayxel, out):
    env = os.environ.copy()
    env["PATH"] = str(rayxel / "build/win64-clang-release") + os.pathsep + env["PATH"]
    for scene, s in SCENES.items():
        work = out / scene
        work.mkdir(parents=True, exist_ok=True)
        rows = [f"{SIDE} {SIDE}\n"]
        for name, pose in s["views"].items():
            for tag, spp in [("r", 256)] + [(f"n{k}", 1) for k in range(POOL)]:
                rows.append(f"{tag}_{name} {spp} " + " ".join(f"{v:.12g}" for v in pose) + "\n")
        (work / "plan.txt").write_text("".join(rows))
        with open(work / "capture.log", "w") as log:
            subprocess.run([str(ROOT / "build/pilot/pilot.exe"), str(rayxel), str(work / "plan.txt"), str(work),
                            "capture"] + (["--jungle"] if scene == "jungle" else []),
                           stdout=log, stderr=subprocess.STDOUT, env=env, check=True)
        for name in s["views"]:
            def block(tag):
                points = np.fromfile(work / f"{tag}_{name}.bin", POINT)
                return points[np.argsort(points["pixel"])]
            ref = block("r")
            noisy = []
            for k in range(POOL):
                points = block(f"n{k}")
                check(np.array_equal(points["surface"], ref["surface"]), "the captures do not share one G-buffer")
                noisy.append(points["light"])
            np.savez(work / f"{name}.npz", surface=ref["surface"], material=ref["ids"][:, 0], ref=ref["light"],
                     noisy=np.stack(noisy))
        for path in work.glob("*.bin"):
            path.unlink()
        print(scene, "captured", flush=True)


def lobes(heads):
    """Diffuse, specular and transmitted light from the four heads of the model."""
    return torch.cat((heads[:, 0:3] + heads[:, 3:6], heads[:, 6:12]), 1)


def weight(a, b):
    """cellWeight: what surface b counts for a. Columns are position, depth, normal and material."""
    n = (a[..., 4:7] * b[..., 4:7]).sum(-1).clamp(0, 1) ** 8
    plane = ((b[..., :3] - a[..., :3]) * a[..., 4:7]).sum(-1).abs()
    return n * torch.exp(-plane / (.05 * a[..., 3] + 1e-4)) * (b[..., 3] > 0) * (a[..., 7] == b[..., 7])


class View:
    def __init__(self, path, bounds):
        d = np.load(path)
        self.s = torch.from_numpy(d["surface"])
        self.x = pack(self.s, torch.tensor(bounds))
        self.labels = torch.stack([labels(self.s, torch.from_numpy(n)) for n in d["noisy"]])
        ref = torch.from_numpy(d["ref"])
        self.ref = (ref[:, :9].view(-1, 3, 3).sum(1) + self.s[:, 15:18]).view(SIDE, SIDE, 3)
        self.factors = torch.cat(factors(self.s), 1) * (self.s[:, 3:4] > 0)
        self.key = torch.cat((self.s[:, :7], torch.from_numpy(d["material"].astype(np.float32))[:, None]), 1)

    def image(self, light):
        return ((light * self.factors).view(-1, 3, 3).sum(1) + self.s[:, 15:18]).view(SIDE, SIDE, 3)

    def samples(self, k, pixels):
        """The traced light of capture k at these pixels, demodulated."""
        t = self.labels[k][pixels]
        return lobes((t.clamp_min(0).exp2() - 1) * (t >= 0))


class Correction:
    """The state and the passes of the correction. Cells gather the samples. With very few of
    them they are larger. With one per pixel they are the pixels, and more passes reach as far."""

    def __init__(self, view, points):
        spacing = SIDE * SIDE // points
        side = self.side = 1 if spacing < 2 else 4 if spacing < 128 else 8
        self.passes = 5 if side == 1 else 3
        n = self.n = SIDE // side
        pixel = torch.arange(SIDE * SIDE)
        y, x = pixel // SIDE, pixel % SIDE
        centre = torch.arange(n) * side + side // 2
        self.view, self.cell, self.half = view, y // side * n + x // side, (x + y) & 1
        self.anchor = (centre[:, None] * SIDE + centre[None, :]).reshape(-1)
        self.key = view.key[self.anchor].view(n, n, 8)
        self.member = (weight(view.key[self.anchor][self.cell], view.key) >= .25) & (view.key[self.anchor][self.cell][:, 3] > 0)
        self.mean, self.count = torch.zeros(2, n * n, 9), torch.zeros(2, n * n)

    def collect(self, pixels, light, cache):
        """Add the traced light of these pixels. A sample is moved to the anchor of its cell with
        the difference the prediction makes between the two."""
        self.count *= KEEP
        moved = light - cache[pixels] + cache[self.anchor][self.cell[pixels]]
        for h in (0, 1):
            use = self.member[pixels] & (self.half[pixels] == h)
            cell = self.cell[pixels][use]
            total = (self.mean[h] * self.count[h][:, None]).index_add_(0, cell, moved[use])
            self.count[h].index_add_(0, cell, torch.ones(len(cell)))
            self.mean[h] = total / self.count[h].clamp_min(1e-12)[:, None]

    def smooth(self, v, w, first, passes, edge=True, carry=True):
        """Dilated 3x3 passes from dilation 2**first. w weights the cells and follows them."""
        n = self.n
        for k in range(first, first + passes):
            d = 1 << k
            total, den, norm = torch.zeros_like(v), torch.zeros(n, n), torch.zeros(n, n)
            for dy in (-d, 0, d):
                for dx in (-d, 0, d):
                    ys, yd = slice(max(0, dy), n + min(0, dy)), slice(max(0, -dy), n + min(0, -dy))
                    xs, xd = slice(max(0, dx), n + min(0, dx)), slice(max(0, -dx), n + min(0, -dx))
                    if ys.start >= ys.stop or xs.start >= xs.stop:
                        continue
                    kernel = (2 - abs(dy) // d) * (2 - abs(dx) // d) / 16.
                    e = kernel * w[ys, xs] * (weight(self.key[yd, xd], self.key[ys, xs]) if edge else 1.)
                    total[yd, xd] += e[..., None] * v[ys, xs]
                    den[yd, xd] += e
                    norm[yd, xd] += kernel
            v = torch.where(den[..., None] > 0, total / den.clamp_min(1e-12)[..., None], v)
            if carry:
                w = den / norm
        return v, w

    def correct(self, cache):
        """The lighting of every pixel, from its demodulated prediction."""
        n, side, passes = self.n, self.side, self.passes
        centre = cache[self.anchor]
        a, wa = self.smooth((self.mean[0] - centre).view(n, n, 9), self.count[0].view(n, n), 0, passes)
        b, wb = self.smooth((self.mean[1] - centre).view(n, n, 9), self.count[1].view(n, n), 0, passes)
        low, _ = self.smooth(centre.view(n, n, 9), torch.ones(n, n), 0, passes, carry=False)
        both = ((wa > 0) & (wb > 0) & (self.key[..., 3] > 0)).float()
        # One decision per region: the products of the two halves, averaged far beyond the filter.
        group = lambda v: v.view(*v.shape[:-1], 3, 3).sum(-1)
        signal, _ = self.smooth(group(a * b), both, passes, REGION, edge=False)
        noise, _ = self.smooth(group((a - b).square()) / 4, both, passes, REGION, edge=False)
        strength = (signal - MARGIN * noise).clamp_min(0) / (signal.clamp_min(0) + noise + 1e-12) * both[..., None]
        correction = (a * wa[..., None] + b * wb[..., None]) / (wa + wb).clamp_min(1e-12)[..., None] * both[..., None]
        # Back to pixels: four cells, each weighted against the surface of the pixel.
        g = (torch.arange(SIDE) - side // 2) / side
        base = g.floor().long()
        cells, key = torch.cat((correction, low, strength), -1), self.view.key.view(SIDE, SIDE, 8)
        total, den = torch.zeros(SIDE, SIDE, 21), torch.zeros(SIDE, SIDE)
        for oy in (0, 1):
            for ox in (0, 1):
                iy, ix = (base + oy).clamp(0, n - 1), (base + ox).clamp(0, n - 1)
                e = (1 - (g - base - oy).abs())[:, None] * (1 - (g - base - ox).abs())[None, :]
                e = e * weight(key, self.key[iy][:, ix])
                total += e[..., None] * cells[iy][:, ix]
                den += e
        cells = (total / den.clamp_min(1e-12)[..., None]).view(-1, 21)
        correction, low, strength = cells[:, :9], cells[:, 9:18], cells[:, 18:]
        relative = strength * group(correction.abs()) / (torch.maximum(group((low + correction).abs()), group(low.abs())) + 1e-3)
        keep = (1 - relative / DETAIL).clamp(0, 1).repeat_interleave(3, 1)
        fixed = (cache + strength.repeat_interleave(3, 1) * correction - (1 - keep) * (cache - low)).clamp_min(0)
        return torch.where(((den > 1e-6) & (key[..., 3] > 0)).view(-1, 1), fixed, cache)


class Cache:
    """The online model with the optimizer and EMA settings of OnlineLive."""

    def __init__(self, flat, train=True):
        self.model = Game()
        self.model.load_flat(flat)
        self.ema = copy.deepcopy(self.model).requires_grad_(False)
        self.train, self.warmup, self.step = train, True, 0
        self.opt = torch.optim.AdamW([
            {"params": self.model.grids.parameters(), "lr": .008},
            {"params": [p for p in self.model.heads.parameters() if p.ndim == 2]},
            {"params": [p for p in self.model.heads.parameters() if p.ndim == 1], "weight_decay": 0.}],
            lr=.006, betas=(.9, .99), eps=1e-8, weight_decay=1e-6, foreach=False)

    def frame(self, view, k, rng):
        if not self.train:
            return
        i = torch.from_numpy(rng.choice(SIDE * SIDE, 4096, replace=False))
        x, t = view.x[i], view.labels[k][i]
        for _ in range(2):
            self.opt.zero_grad(set_to_none=True)
            z = self.model(x)[0]
            raw = z.detach()
            z.backward(gradient(raw, t) / (1 - (-raw).exp()).clamp_min(1e-4) / (6 * len(z)))
            self.opt.step()
            self.step += 1
            beta = min(.985, (1 + self.step) / (10 + self.step)) if self.warmup else .985
            with torch.no_grad():
                for a, b in zip(self.ema.parameters(), self.model.parameters()):
                    a.mul_(beta).add_(b, alpha=1 - beta)

    @torch.no_grad()
    def predict(self, view):
        return lobes(torch.cat([self.ema(x)[0] for x in view.x.split(32768)]).clamp(0, 60).exp2() - 1)


def display(x):
    x = x.clamp_min(0)
    return (x / (1 + x)).sqrt()


def psnr(a, b):
    return (-10 * torch.log10((display(a) - display(b)).square().mean())).item()


def play(view, cache, rng, points):
    """PSNR of the cache alone and corrected, at the measured frames."""
    fix, pick, rows = Correction(view, points or SIDE * SIDE), np.random.default_rng(7), []
    for f in range(1, FRAMES[-1] + 1):
        k = int(rng.integers(POOL))
        cache.frame(view, k, rng)
        light = cache.predict(view)
        pixels = torch.from_numpy(pick.choice(SIDE * SIDE, points, replace=False)) if points else torch.arange(SIDE * SIDE)
        fix.collect(pixels, view.samples(k, pixels), light)
        if f in FRAMES:
            rows.append([psnr(view.image(v), view.ref) for v in (light, fix.correct(light))])
    return np.array(rows)


def run(out, scene, points):
    s = SCENES[scene]
    weights = lambda path: np.frombuffer(path.read_bytes()[32:], "<f4")
    decoder = weights(ROOT / "results/game/decoder" / s["decoder"] / "decoder.bin")
    own = weights(ROOT / "results/game" / scene / "selected/ema.bin")
    views = {name: View(out / scene / f"{name}.npz", s["bounds"]) for name in s["views"]}

    def show(case, rows):
        for j, kind in enumerate(("cache", "corrected")):
            print(f"{scene:7s}{case:20s}{kind:10s}" + " ".join(f"{v:5.2f}" for v in np.mean(rows, 0)[:, j]), flush=True)

    print(f"{points or SIDE * SIDE} traced pixels per frame of {SIDE * SIDE}, PSNR in dB at frames", *FRAMES)
    show("cold start", [play(v, Cache(decoder), np.random.default_rng(1), points) for v in views.values()])
    rows = []
    for first, second in s["cuts"]:
        cache, rng = Cache(decoder), np.random.default_rng(2)
        for _ in range(120):
            cache.frame(views[first], int(rng.integers(POOL)), rng)
        cache.warmup = False
        rows.append(play(views[second], cache, rng, points))
    show("after a view change", rows)
    show("per-scene weights", [play(v, Cache(own, train=False), np.random.default_rng(3), points) for v in views.values()])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("command", choices=["capture", "run"])
    cli.add_argument("paths", nargs=2, help="RAYXEL OUT for capture, OUT SCENE for run")
    cli.add_argument("--points", type=int, default=1475, help="traced pixels per frame, 0 for all (default: 1 %%)")
    cli.add_argument("--threads", type=int, default=8)
    args = cli.parse_args()
    torch.set_num_threads(args.threads)
    if args.command == "capture":
        capture(Path(args.paths[0]).resolve(), Path(args.paths[1]))
    else:
        check(args.paths[1] in SCENES, "unknown scene")
        run(Path(args.paths[0]), args.paths[1], args.points)
