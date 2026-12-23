# SPDX-License-Identifier: MIT
"""Place training cameras over all the free space reachable from a few seeds, then capture them.

Cheap probe captures give the surfaces around each camera. Every point between a camera and a
surface it sees is free space: new cameras are placed there, a fixed spacing apart, and probed in
turn until nothing new is reachable. Each position is then captured in six directions."""
import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
from game import Dataset, POINT, check
from sponza_pilot import scene_meta, view

FOV = 100  # Six square views this wide cover the sphere with some overlap, whatever their roll.
OFFSETS = np.array([[x, y, z] for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)])


def frame(rng):
    # A random orthonormal frame, kept off the vertical where the camera's up vector degenerates.
    while True:
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        faces = np.concatenate((q, -q))
        if np.abs(faces[:, 1]).max() < .97:
            return faces


def keys(points, size):
    c = np.floor(points / size).astype(np.int64) + (1 << 20)
    check((c >= 0).all() and (c < 1 << 21).all(), "position out of range")
    return c[..., 0] | c[..., 1] << 21 | c[..., 2] << 42


class Spheres:
    """Accepted positions with an exclusion radius each, in a hash grid of the largest radius."""

    def __init__(self, size):
        self.size, self.grid = size, {}

    def clear(self, p):
        c = np.floor(p / self.size).astype(int)
        for o in OFFSETS:
            for q, radius in self.grid.get(tuple(c + o), ()):
                if np.dot(p - q, p - q) < radius * radius:
                    return False
        return True

    def add(self, p, radius):
        entry = [p, radius]
        self.grid.setdefault(tuple(np.floor(p / self.size).astype(int)), []).append(entry)
        return entry


def capture(opt, out, name, rows, side):
    out.mkdir(parents=True, exist_ok=True)
    plan = out / name
    plan.write_text(f"{side} {side}\n" + "".join(rows))
    env = os.environ.copy()
    env["PATH"] = str(opt.rayxel / "build/win64-clang-release") + os.pathsep + env["PATH"]
    with open(plan.with_suffix(".log"), "w") as log:
        subprocess.run([str(opt.pilot), str(opt.rayxel), str(plan), str(out), "capture"]
                       + (["--jungle"] if opt.jungle else []),
                       stdout=log, stderr=subprocess.STDOUT, env=env, check=True)


def line(key, spp, eye, direction):
    return f"{key} {spp} " + " ".join(f"{v:.9g}" for v in [*eye, *(eye + direction), FOV]) + "\n"


def explore(opt, rng):
    """Flood the free space with cameras `spacing` apart. Returns positions and their frames."""
    probe = opt.out / "probe"
    taken = Spheres(opt.spacing)
    cameras, frames, spheres, kept, seen = [], [], [], [], np.empty(0, np.int64)
    fresh = []

    def place(p):
        cameras.append(p)
        frames.append(frame(rng))
        spheres.append(taken.add(p, opt.spacing))
        fresh.append(len(cameras) - 1)

    for seed in opt.seed:
        place(np.array(seed, float))
    rounds = 0
    while fresh:
        rounds += 1
        capture(opt, probe, "probe.txt", [line(f"p{i}_{f}", 32, cameras[i], frames[i][f])
                                          for i in fresh for f in range(6)], opt.probe)
        eyes, hits = [], []
        for i in fresh:
            s = np.concatenate([np.fromfile(probe / f"p{i}_{f}.bin", POINT)["surface"] for f in range(6)])
            hit = s[s[:, 3] > 0, :3].astype(float)
            # A camera inside or against a wall sees nothing useful. Free its surroundings again.
            if not len(hit) or np.linalg.norm(hit - cameras[i], axis=1).min() < opt.clearance:
                spheres[i][1] = 2 * opt.clearance
                continue
            kept.append(i)
            eyes.append(np.repeat(cameras[i][None], len(hit), 0))
            hits.append(hit)
        fresh = []
        if not hits or len(kept) >= opt.max:
            break
        eye, hit = np.concatenate(eyes), np.concatenate(hits)
        seen = np.union1d(seen, keys(hit, opt.clearance))
        # One point per ray, at least `clearance` from both ends, never past a surface.
        ray = hit - eye
        length = np.linalg.norm(ray, axis=1)
        usable = length > 2 * opt.clearance
        eye, ray, length = eye[usable], ray[usable], length[usable]
        t = opt.clearance + rng.uniform(size=len(eye)) * (length - 2 * opt.clearance)
        candidates = eye + ray * (t / length)[:, None]
        inside = ((candidates >= opt.box[:3]) & (candidates <= opt.box[3:])).all(1)
        candidates = candidates[inside]
        near = np.zeros(len(candidates), bool)
        for o in OFFSETS:
            near |= np.isin(keys(candidates + o * opt.clearance, opt.clearance), seen)
        candidates = candidates[~near]
        for p in candidates[rng.permutation(len(candidates))]:
            if len(kept) + len(fresh) >= opt.max:
                break
            if taken.clear(p):
                place(p)
        print(f"round {rounds}: {len(kept)} cameras kept, {len(fresh)} to probe, "
              f"{len(seen)} surface cells of {opt.clearance:g} m", flush=True)
    shutil.rmtree(probe, ignore_errors=True)
    return [cameras[i] for i in kept[:opt.max]], [frames[i] for i in kept[:opt.max]]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("rayxel", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--pilot", type=Path, default=Path("build/pilot/pilot.exe"))
    cli.add_argument("--jungle", action="store_true")
    cli.add_argument("--seed", type=float, nargs=3, action="append", metavar="V", required=True,
                     help="a position the player can stand at; repeat for disconnected areas")
    cli.add_argument("--box", type=float, nargs=6, metavar="V",
                     help="keep cameras inside this box; defaults to the scene bounds")
    cli.add_argument("--spacing", type=float, default=3, help="distance between cameras in metres")
    cli.add_argument("--clearance", type=float, default=.4, help="distance kept from surfaces in metres")
    cli.add_argument("--max", type=int, default=400, help="most camera positions")
    cli.add_argument("--side", type=int, default=48, help="pixels per side of a captured view")
    cli.add_argument("--spp", type=int, default=128)
    cli.add_argument("--probe", type=int, default=32, help="pixels per side of a probe view")
    cli.add_argument("--random", type=int, default=1, help="seed of the random placement")
    opt = cli.parse_args()
    check(opt.spacing > 2 * opt.clearance > 0 and opt.max > 1 and opt.spp % 32 == 0, "options")
    meta = scene_meta(opt.jungle)
    meta["scene"] = meta["scene"].replace("-v1", "-auto-v1")
    opt.box = np.array(opt.box or meta["bounds"], float)
    opt.out.mkdir(parents=True, exist_ok=True)
    cameras, frames = explore(opt, np.random.default_rng(opt.random))
    check(len(cameras) >= 2, "no reachable free space around the seeds")
    if len(cameras) == opt.max:
        print(f"Stopped at --max {opt.max}: the far end of the space may be missing. "
              "Raise --max or --spacing, or give a --box.")
    rows = []
    for i, (eye, faces) in enumerate(zip(cameras, frames)):
        # One position in ten is held out, with all its views.
        split = "val" if i % 10 == 9 or (len(cameras) < 10 and i == len(cameras) - 1) else "train"
        for f, direction in enumerate(faces):
            key = f"{split}{i}_{f}"
            meta["views"].append(view(key, f"auto{i}", split, eye, eye + direction, FOV, opt.side, opt.spp))
            rows.append(line(key, opt.spp, eye, direction))
    capture(opt, opt.out, "capture.txt", rows, opt.side)
    (opt.out / "manifest.json").write_text(json.dumps(meta, indent=2))
    data = Dataset(opt.out)
    print(f"{len(cameras)} positions, {len(data.blocks['train'])} training and {len(data.blocks['val'])} "
          f"validation views of {opt.side}x{opt.side} in {opt.out}")


if __name__ == "__main__":
    main()
