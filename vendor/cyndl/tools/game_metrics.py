# SPDX-License-Identifier: MIT
"""Compare matched RayXel runs. See docs/pretraining.fr.md for capture fields."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def display(image):
    linear = np.maximum(0., image)
    return np.sqrt(linear / (1. + linear))


def ssim(a, b):
    # Per-channel 11x11 Gaussian with valid windows, averaged over RGB.
    x, y = [torch.as_tensor(v, dtype=torch.float64).permute(2, 0, 1)[:, None] for v in (a, b)]
    g = torch.exp(-.5 * (torch.arange(-5, 6, dtype=x.dtype) / 1.5)**2)
    g = g / g.sum()

    def blur(v):
        return F.conv2d(F.conv2d(v, g[None, None, None, :]), g[None, None, :, None])

    u, v = blur(x), blur(y)
    cov = blur(x*y) - u*v
    var = blur(x*x+y*y) - u*u - v*v
    return ((2*u*v+.01**2)/(u*u+v*v+.01**2) * (2*cov+.03**2)/(var+.03**2)).mean().item()


def temporal(current, previous):
    # Compare residuals so that real highlights moving in the PT reference are not flicker.
    h, w = current["depth"].shape
    y, x = np.indices((h, w))
    u, v = (current["motion"] * [w, h]).transpose(2, 0, 1)
    px, py = x+u, y+v
    i, j = np.floor(px).astype(int), np.floor(py).astype(int)
    valid = (current["depth"] > 0) & (px >= 0) & (py >= 0) & (px <= w-1) & (py <= h-1)
    dist = np.maximum(.01, .01 * current["depth"])
    delta = display(current["hdr"]) - display(current["ref"])
    old = display(previous["hdr"]) - display(previous["ref"])
    warped = np.zeros_like(delta)
    for dx in (0, 1):
        for dy in (0, 1):
            p = (np.clip(j+dy, 0, h-1), np.clip(i+dx, 0, w-1))
            weight = (1-abs(px-i-dx)) * (1-abs(py-j-dy))
            same = ((previous["ids"][p] == current["ids"]).all(-1) & (previous["depth"][p] > 0)
                    & ((previous["normal"][p] * current["normal"]).sum(-1) > .9)
                    & (np.linalg.norm(previous["world"][p] - current["world"], axis=-1) <= dist))
            valid &= same | (weight == 0)
            warped += old[p] * weight[:, :, None]
    error = float(np.abs((delta-warped)[valid]).mean()) if valid.any() else None
    return {"temporal_mae": error, "coverage": float(valid.mean())}


def load(folder, frame):
    with np.load(folder / f"{frame:04}.npz", allow_pickle=False) as archive:
        data = dict(archive)
    h, w = data["depth"].shape
    for name in ("hdr", "ref", "world", "normal", "depth", "motion", "ids"):
        shape = (h, w) if name == "depth" else (h, w, 2 if name in ("motion", "ids") else 3)
        if data[name].shape != shape or not np.isfinite(data[name]).all():
            raise ValueError(f"{folder} frame {frame}: {name}")
    return data


def compare(folders):
    for frame in (1, 30, 120):
        baseline = None
        for folder in folders:
            data = load(folder, frame)
            old = load(folder, frame-1) if frame > 1 else None
            if baseline is None:
                baseline = data, old
            for sample, ref in zip((data, old), baseline):
                if sample is not None:
                    for key in ("capture_id", "ref", "motion", "world", "ids", "normal", "depth"):
                        if not np.array_equal(sample[key], ref[key]):
                            raise ValueError(f"unmatched {key} in {folder} near {frame}")
            x, y = display(data["hdr"]), display(data["ref"])
            mse = float(np.mean((x-y)**2))
            ms, infer = float(data["frame_ms"]), float(data["infer_ms"])
            if not (0 < infer <= ms < math.inf):
                raise ValueError("invalid GPU timestamps")
            result = dict(run=str(folder), frame=frame, psnr=-10*math.log10(mse) if mse else "inf",
                          ssim=ssim(x, y), hdr_mae=float(np.abs(data["hdr"]-data["ref"]).mean()),
                          infer_ms=infer, frame_ms=ms, fps=1000/ms)
            if old:
                result.update(temporal(data, old))
            yield result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folders", type=Path, nargs="+")
    for row in compare(cli.parse_args().folders):
        print(json.dumps(row, allow_nan=False))

