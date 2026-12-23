# SPDX-License-Identifier: MIT
"""CPU smoke, deterministic restart, malformed inputs and evaluation metrics."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import game
import game_metrics as metrics


def reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("invalid input accepted")


def run(*args):
    subprocess.run(args, check=True)


def check_run(exe, root):
    fixture, split, full = [root / k for k in ("fixture", "split", "full")]
    run(exe, "fixture", fixture)
    run(exe, "fixture", root/"again")
    for path in fixture.iterdir():
        assert path.read_bytes() == (root/"again"/path.name).read_bytes()
    cli = [sys.executable, "-B", game.__file__, "--fixture", fixture, "--out"]
    run(*cli, split, "--steps", "32")
    run(*cli, split, "--steps", "64", "--resume")
    run(*cli, full, "--steps", "64")
    assert (split/"ema.bin").read_bytes() == (full/"ema.bin").read_bytes()
    a, b = [torch.load(folder/"resume.pt", weights_only=True) for folder in (split, full)]
    for key in ("model", "ema"):
        assert all(torch.equal(value, b[key][name]) for name, value in a[key].items())
    assert a["history"] == b["history"] and a["history"][-1][1] < a["history"][0][1]
    path = split/"snapshot.cyndl"
    run(exe, "convert", split/"ema.bin", path, fixture/"train.bin")
    run(*cli, split, "--verify", path)
    corrupt = bytearray(path.read_bytes())
    corrupt[84] ^= 1
    path.write_bytes(corrupt)
    ds = game.Dataset(fixture)
    reject(lambda: game.verify_snapshot(path, split, ds, None, None, "cpu"))
    block = ds.blocks["train"][0]
    points = ds.read(block, "cpu")[0]
    assert points["pixel"][1] == 37 and game.POINT.itemsize == 192
    assert points["ids"][1].tolist() == [1, 100]
    points["light"][2, 9] = 1000
    points.tofile(block[0])
    reject(lambda: ds.read(block, "cpu"))
    meta = ds.meta
    views = meta["views"]
    views.append(dict(views[0], id="second", split="val", blocks=["val.bin"]))
    (fixture/"val.bin").write_bytes((root/"again/train.bin").read_bytes())
    manifest = fixture/"manifest.json"
    manifest.write_text(json.dumps(meta))
    reject(lambda: game.Dataset(fixture))
    views[-1]["trajectory"] = "held-out"
    manifest.write_text(json.dumps(meta))
    assert len(game.Dataset(fixture).blocks["val"]) == 1
    meta["motion"] = "curUV-prevUV"
    manifest.write_text(json.dumps(meta))
    reject(lambda: game.Dataset(fixture))


def check_metrics(root):
    h = w = 16
    rgb = np.zeros((h, w, 3), np.float32)
    rgb[:, 5] = 2.
    data = dict(hdr=rgb, ref=rgb, world=np.zeros_like(rgb), normal=np.zeros_like(rgb),
                ids=np.zeros((h,w,2), np.uint32), depth=np.ones((h,w)), motion=np.zeros((h,w,2)),
                capture_id="same-view", frame_ms=10., infer_ms=3.)
    data["normal"][:, :, 2] = 1
    for i in [1, 29, 30, 119, 120]:
        np.savez(root/f"{i:04}.npz", **data)
    rows = list(metrics.compare([root]))
    assert rows[-1]["psnr"] == "inf" and abs(rows[-1]["ssim"]-1) < 1e-8
    assert rows[1]["coverage"] == 1 and rows[1]["temporal_mae"] == 0 and rows[0]["fps"] == 100
    prev = dict(data, ref=rgb*0)
    current = dict(prev, hdr=np.roll(rgb, 1, axis=1), motion=data["motion"].copy(), ids=data["ids"].copy())
    current["motion"][:, :, 0] = -1/w
    current["ids"][:, 2, 0] = 1
    reproj = metrics.temporal(current, prev)
    assert reproj == {"temporal_mae": 0., "coverage": 14/16}
    current["motion"] *= -1
    assert metrics.temporal(current, prev)["temporal_mae"] > 0
    current["ids"].fill(99)
    assert metrics.temporal(current, prev)["temporal_mae"] is None


if __name__ == "__main__":
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as folder:
        check_run(Path(sys.argv[1]).resolve(), Path(folder))
        check_metrics(Path(folder))
    print("Game fixture, replay, v5, data validation and metrics OK")

