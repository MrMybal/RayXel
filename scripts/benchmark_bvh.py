"""Compare two self-contained sandbox builds with the same moving-camera benchmark."""
import argparse
import csv
from datetime import datetime
import hashlib
from pathlib import Path
import re
import shutil
from statistics import median
import subprocess

ROOT = Path(__file__).resolve().parents[1]
MODES = {
    "fidele": ["--mod", "mods/ReSTIR-PT-Fidele.rxmod"],
    "pt": ["--preset", "realtime-pt"],
    "digi": ["--preset", "realtime"],
}


def load_percent():
    if not shutil.which("nvidia-smi"):
        return ""
    result = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu",
                             "--format=csv,noheader,nounits"], capture_output=True, text=True)
    return result.stdout.strip().splitlines()[0] if result.stdout.strip() else ""


def run(exe, scene, mode, frames, dest, capture):
    cmd = [str(exe), "--benchmark", "--scene", scene, *MODES[mode],
           "--frames", str(frames), "--width", "1280", "--height", "720", "--no-validation"]
    if capture:
        cmd.extend(["--png", str(capture)])
    try:
        result = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                timeout=max(120, frames * .5))
    except subprocess.TimeoutExpired as exc:
        dest.write_text(subprocess.list2cmdline(cmd) + "\nTimeout\n", encoding="utf8")
        raise RuntimeError(f"Benchmark timed out, see {dest}") from exc
    log = result.stdout.decode("utf8", errors="replace").replace("\r\n", "\n")
    dest.write_text(subprocess.list2cmdline(cmd) + "\n" + log, encoding="utf8")
    fields = dict(re.findall(r"(\w+)=([\w.]+)", log))
    expected = dict(real=str(frames), intermediate="0", errors="0", spp="1", scale="2",
                    CyNKP="neural", CyNFI="off")
    if result.returncode or any(fields.get(k) != v for k, v in expected.items()):
        raise RuntimeError(f"Unexpected benchmark configuration or error, see {dest}")
    if "builds" in fields and (fields["builds"], fields["refits"], fields["reuse"]) != (
            "1", "0", str(frames + 11)):
        raise RuntimeError(f"Unexpected TLAS activity, see {dest}")
    return {k: float(fields[k]) for k in ("mean", "p50", "p95", "calculated")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, default=ROOT / "build/bvh/before")
    parser.add_argument("--after", type=Path, default=ROOT / "build/win64-clang-release")
    parser.add_argument("--out", type=Path,
                        default=ROOT / "results/bvh" / datetime.now().strftime("%Y%m%d-%H%M%S"))
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--frames", type=int, default=228)
    parser.add_argument("--scenes", choices=("sponza", "jungle"), nargs="+", default=["sponza", "jungle"])
    parser.add_argument("--modes", choices=list(MODES), nargs="+", default=list(MODES))
    args = parser.parse_args()
    if args.runs < 1 or args.frames < 1:
        parser.error("Expected positive frames and runs")
    bins = {key: folder.resolve() / "rayxel_sandbox.exe"
            for key, folder in (("before", args.before), ("after", args.after))}
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    print(f"Output: {out}", flush=True)
    hashes = []
    for key, exe in bins.items():
        shader_dir = exe.parent / "shaders/realtime"
        for p in (exe, *sorted(shader_dir.glob("Restir*.spv"))):
            hashes.append(f"{key} {p.name} {hashlib.sha256(p.read_bytes()).hexdigest()}")
    (out / "sha256.txt").write_text("\n".join(hashes) + "\n", encoding="utf8")
    with (out / "runs.csv").open("w", newline="", encoding="utf8") as file:
        csvout = csv.writer(file)
        csvout.writerow(["scene", "mode", "run", "build", "frames", "mean_ms", "p50_ms", "p95_ms", "fps", "gpu_before_process_pct"])
        for mode in args.modes:
            for scene in args.scenes:
                means = {k: [] for k in bins}
                for n in range(1, args.runs + 1):
                    for key in (bins if n % 2 else reversed(bins)):
                        base = out / f"{scene}-{mode}-{key}"
                        load = load_percent()
                        sample = run(bins[key], scene, mode, args.frames,
                                     Path(f"{base}-{n}.log"), base.with_suffix(".png") if n == 1 else None)
                        csvout.writerow([scene, mode, n, key, args.frames, *sample.values(), load])
                        file.flush()
                        means[key].append(sample["mean"])
                        print(scene, mode, n, key, sample["mean"], "ms", flush=True)
                a, b = [median(values) for values in means.values()]
                print(f"{scene} {mode}: {a:.2f} -> {b:.2f} ms, {1000/a:.2f} -> {1000/b:.2f} FPS", flush=True)


if __name__ == "__main__":
    main()
