# SPDX-License-Identifier: MIT
"""Render six tracks and repeat timing-only passes on the same RayXel GPU."""
import argparse
import csv
import json
import os
from pathlib import Path
import statistics
import subprocess

GAME = "initial frozen online hybrid hybrid online frozen initial online initial hybrid frozen".split()
LOCKED = "warm frozen frozen warm warm frozen".split()


def timings(hd):
    summary = {}
    for folder, sequence in [("perf", GAME), ("infer", LOCKED)]:
        results = {}
        for i, mode in enumerate(sequence, 1):
            with (hd/folder/f"{mode}{i}/timing.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            for f, r in enumerate(rows, 1):
                expected = 2*f if mode in ("online", "hybrid") else 240 if mode == "warm" else 0
                if int(r["frame"]) != f or int(r["updates"]) != expected:
                    raise ValueError(f"{folder}/{mode}{i}: invalid frame {f}")
            if len(rows) != 120:
                raise ValueError("incomplete timing data")
            values = {k: statistics.mean(float(r[k]) for r in rows[5:])
                      for k in ("gpu_ms", "paths_ms", "ndl_ms", "step_ms")}
            results.setdefault(mode, []).append(values)
        summary[folder] = {}
        for mode, runs in results.items():
            med = {k: statistics.median(x[k] for x in runs) for k in runs[0]}
            med.update(gpu_fps=1000/med["gpu_ms"], step_fps=1000/med["step_ms"], runs=runs)
            summary[folder][mode] = med
            print(folder, mode, "GPU ms, CyNDL ms, GPU FPS, step FPS",
                  *(round(med[k], 4) for k in ["gpu_ms","ndl_ms","gpu_fps","step_fps"]))
    (hd/"timings.json").write_text(json.dumps(summary, indent=2, allow_nan=False))


def bench(root, rx, pilot):
    hd = root/"hd"
    metadata = json.loads((root/"manifest.json").read_text())
    scene = metadata["scene"]
    if scene not in ("jungle-pyramid-sun-v1","sponza-colorful-curtains-sun-v1"):
        raise ValueError("unknown scene")
    model = root/"selected/model.cyndl"
    if not model.is_file():
        raise FileNotFoundError(model)
    env = os.environ.copy()
    env["PATH"] = str(rx/"build/win64-clang-release") + os.pathsep + env["PATH"]
    extra = ["--jungle"] if scene.startswith("jungle-") else []
    gpu = None

    def render(plan, folder, kind, temporal):
        nonlocal gpu
        folder.parent.mkdir(exist_ok=True, parents=True)
        args = [pilot,rx,hd/plan,folder,kind,str(temporal),model,*extra]
        log = folder.with_suffix(".log")
        print(folder,flush=True)
        with log.open("w") as out:
            subprocess.run(args, stdout=out, env=env, check=True)
        name = log.read_text().splitlines()[0]
        if gpu is not None and name != gpu:
            raise ValueError("renderer GPU changed")
        gpu = name

    for kind in ("online","frozen","hybrid"):
        for t in (1,0):
            render("movie.txt", hd/f"{kind}{t}", kind, t)
    for folder, sequence in [("perf",GAME),("infer",LOCKED)]:
        for i, kind in enumerate(sequence, 1):
            render("perf.txt", hd/folder/f"{kind}{i}", kind, 1)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--rayxel", type=Path)
    cli.add_argument("--pilot", type=Path, default=Path("build/pilot/pilot.exe"))
    args = cli.parse_args()
    if args.rayxel:
        bench(args.root, args.rayxel.resolve(), args.pilot)
    timings(args.root/"hd")

