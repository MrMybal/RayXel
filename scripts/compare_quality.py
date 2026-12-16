"""Render Showcase presets and mods, then compare their PNGs to cycles_reference.py."""
import base64
import json
from pathlib import Path
import re
from statistics import median
import subprocess
import sys

import numpy as np
from PIL import Image

root = Path(__file__).resolve().parents[1]
out = root / "build"
exe = out / "win64-clang-release" / "rayxel_cli.exe"
sandbox = exe.with_name("rayxel_sandbox.exe")
samples = (64, 128, 512)


def benchmark():
    result = {"timings": {}}
    for spp in samples:
        preset = "balanced" if spp == 128 else "quality"
        args = [str(exe), "--preset", preset, "--width", "512", "--height", "512", "--scene", "showcase",
                "--no-validation", "--spp", str(spp), "--repeat", "3", "--no-hdr", "--no-ppm",
                "--png", str(out / f"rayxel-{spp}.png")]
        if spp == 512:
            args += ["--exr", str(out / "rayxel-512.exr")]
        log = subprocess.check_output(args, cwd=root, text=True)
        print(log, flush=True)
        if f"512x512 @ {spp} spp" not in log or "OIDN RT high (CUDA," not in log:
            raise RuntimeError("Unexpected sample count or OIDN backend")
        result["gpu"] = re.search(r"GPU: (.+?) \(Vulkan", log).group(1)
        runs = re.findall(r"run=\d+ trace=([\d.]+) oidn=([\d.]+) total=([\d.]+)", log)
        if len(runs) != 3:
            raise RuntimeError("Incomplete benchmark")
        trace, oidn, total = [list(map(float, xs)) for xs in zip(*runs)]
        result["timings"][str(spp)] = {
            "ms": total, "median_ms": median(total), "trace_ms": trace, "oidn_ms": oidn,
            "warmup_ms": float(re.search(r"warmup=0 .*total=([\d.]+)", log).group(1)),
        }
        (out / "rayxel-benchmark.json").write_text(json.dumps(result, indent=2))


def pixels(name, spp):
    with Image.open(out / f"{name}-{spp}.png") as im:
        if name == "cycles" and int(im.info["cycles.ViewLayer.samples"]) != spp:
            raise ValueError(f"Cycles metadata mismatch at {spp} spp")
        if im.size != (512, 512):
            raise ValueError(im.size)
        return np.asarray(im, dtype=np.float32)[:, :, :3]


neural_modes = {
    "guide": ["--mod", "mods/Guided-128.rxmod"],
    "oidn": ["--quality", "--neural"],
    "full": ["--quality", "--neural", "--no-oidn", "--nkp", "--3dgne-model", "--nfi"],
}


def neural_benchmarks(keys):
    for key in keys:
        switches = neural_modes[key]
        name = "cyn" if key == "oidn" else key
        args = [str(exe), "--scene", "showcase", "--width", "512", "--height", "512",
                "--spp", "128", "--repeat", "3", "--no-validation", "--no-ppm", "--no-hdr",
                "--warmup", "32", *switches, "--png", str(out / f"rayxel-{name}-128.png")]
        log = subprocess.check_output(args, cwd=root, text=True)
        print(log, flush=True)
        (out / f"neural-{key}.log").write_text(log)


# The interactive configurations are rendered twice. Only the sandbox moves
# the camera. Its PNG and frame statistics come from the same camera loop.
interactive = {
    "realtime": ["--preset", "realtime"],
    "realtime-pt": ["--preset", "realtime-pt"],
    "Live-Wavefront": ["--mod", "mods/Live-Wavefront.rxmod"],
    "neural": ["--preset", "neural"],
    "cyndl": ["--preset", "cyndl"],
    "Live-Interpolation": ["--mod", "mods/Live-Interpolation.rxmod"],
    "progressive": ["--preset", "progressive"],
    "Neural-Lab": ["--mod", "mods/Neural-Lab.rxmod"],
}


def capture_modes(motion_only=False, keys=interactive):
    for key in keys:
        switches = interactive[key]
        extra = ["--spp", "48"]
        if key == "cyndl":
            extra = ["--frames", "256"]
        if key == "progressive":
            extra = []  # 64 spp, 8 samples per batch in the CLI
        if key == "Neural-Lab":
            extra = ["--warmup", "32"]  # 128 spp with frozen transport weights
        for prefix, app, options in [
                ("view", exe, ["--scene", "showcase", "--width", "512", "--height", "512",
                               "--no-ppm", "--no-hdr", *extra]),
                ("motion", sandbox, ["--benchmark", "--width", "1280", "--height", "720", "--frames", "96"])]:
            if motion_only and prefix != "motion":
                continue
            if prefix == "motion" and key in ("Live-Interpolation", "Neural-Lab"):
                options += ["--png-interpolated", str(out / f"middle-{key}.png")]
            path = out / f"{prefix}-{key}"
            args = [str(app), *switches, *options, "--no-validation", "--png", str(path.with_suffix(".png"))]
            log = subprocess.check_output(args, cwd=root, text=True)
            print(log, flush=True)
            path.with_suffix(".log").write_text(log, encoding="utf-8")
    if not motion_only and "Neural-Lab" in keys:
        neural_benchmarks(["guide"])


transport = ["CyNRC", "CyNPG", "CyNVC", "CyNCC", "CyBSSRDF"]
post = ["CyNKP", "Cy3DGNE", "CyNFI"]


def checked_modules(log, expected, key):
    states = dict(re.findall(r"\b(Cy\w+)=(ready|neural|model|analytical|missing|off)\b", log))
    for module in transport + post:
        active = "ready" if module in transport else "model" if module == "Cy3DGNE" else "neural"
        if states.get(module, "off") != (active if module in expected else "off"):
            raise ValueError(f"{key}: unexpected {module} state {states.get(module)}")
    if expected and not re.search(r"(?:Neural=ON infer=|CyNNL=)(?!off)\w+", log):
        raise ValueError(f"{key}: missing CyNNL backend")
    return [name for name in transport + post if name in expected]


def motion_stats(log, key, pipeline, scale, nfi):
    line = next((s for s in log.splitlines() if s.startswith(f"[Headless] {key} |")), "")
    match = re.search(r"\| (.+?) 1280x720 \| spp=1 CyNKP=\w+ scale=(\d+) CyNFI=\w+ \| "
                      r"real=96 intermediate=(\d+) first=([\d.]+) ms mean=([\d.]+) ms "
                      r"p50=([\d.]+) ms p95=([\d.]+) ms calculated=([\d.]+) fps validation=off errors=0\b", line)
    if not match or match[1] != pipeline or match[2] != scale or int(match[3]) != (96 if nfi else 0):
        raise ValueError(f"Unexpected motion benchmark for {key}")
    return dict(real=96, interpolated=int(match[3]), first_ms=float(match[4]), mean_ms=float(match[5]),
                p50_ms=float(match[6]), p95_ms=float(match[7]), fps=float(match[8]))


def read_interactive(gpu):
    results = {}
    # Optional historical results are never used to label a new capture as a
    # bake run unless all its measurements match the archived run.
    archives = {}
    for label, name in (("initial", "realtime-benchmark"), ("reference", "motion-reference"),
                        ("unreal", "motion-unreal")):
        path = out / (name + ".txt")
        if path.exists():
            archives[label] = path.read_text(encoding="utf-8-sig")
    for key, switches in interactive.items():
        if key == "cyndl" and not any((out / f"{prefix}-{key}.log").exists() for prefix in ("view", "motion")):
            continue  # Archived reports may predate the CyNDL preset.
        fixed = (out / f"view-{key}.log").read_text(encoding="utf-8-sig")
        moving = (out / f"motion-{key}.log").read_text(encoding="utf-8-sig")
        if gpu not in fixed or f"Mode {key}\n" not in fixed or f"[Headless] {key} |" not in moving:
            raise ValueError(f"Unexpected device or mode for {key}")
        if "Validation=off errors=0" not in fixed or "validation=off errors=0" not in moving:
            raise ValueError(f"Incomplete capture for {key}")
        expected = ["CyNKP"]
        if key in ("progressive", "cyndl"):
            expected = []
        elif key == "Neural-Lab":
            expected = transport + post
        elif key == "Live-Interpolation":
            expected.append("CyNFI")
        modules = checked_modules(fixed, expected, key)
        checked_modules(moving, expected, key)
        render = re.search(r"Rendered 512x512 @ (\d+) spp \((\d+) bounces, .*ReSTIR=(\S+)\) in ([\d.]+) ms", fixed)
        sequence = re.search(r"(\d+) steps, first=([\d.]+) ms, subsequent mean=([\d.]+) ms, "
                             r"interpolated=(\d+), NKP scale=(\d+)x", fixed)
        if key == "cyndl":
            result = re.search(r"CyNDL OnlineLive 512x512 scale=1/2 updates=512 training paths/frame=3933 learning in ([\d.]+) ms", fixed)
            # The sandbox learns for 12 warm-up frames plus 96 measured frames.
            if (not result or not sequence or sequence[1] != "256" or "Neural=ON" not in fixed or
                    "[CyNDL] OnlineLive scale=1/2 updates=216 training paths/frame=13824 learning" not in moving):
                raise ValueError("CyNDL capture missing or learning disabled")
            results[key] = dict(args=switches, pipeline="CyNDL Live", scale=2, modules=["CyNDL"],
                                bounces=6, spp=None, steps=256, interpolated=0,
                                total_ms=float(result[1]), first_ms=float(sequence[2]), subsequent_ms=float(sequence[3]),
                                preparation_ms=0, history={}, motion=motion_stats(moving, key, "CyNDL Live", "1", False))
            continue
        if not (render and sequence):
            raise ValueError(f"Missing measurements for {key}")
        spp, bounces, restir, total = render.groups()
        steps, first, mean, mid, scale = sequence.groups()
        pipeline = "Wavefront PT" if restir == "off" else "ReSTIR " + restir
        nfi = "CyNFI" in modules
        if int(mid) != (int(steps)-1 if nfi else 0):
            raise ValueError(f"Incomplete interpolation for {key}")
        if int(steps) != {"progressive": 8, "Neural-Lab": 128}.get(key, 48):
            raise ValueError(f"Unexpected step count for {key}")
        prep = re.search(r"32 warmup steps ([\d.]+) ms", fixed)
        history = {label: motion_stats(log, key, pipeline, scale, nfi)
                   for label, log in archives.items() if f"[Headless] {key} |" in log}
        results[key] = dict(args=switches, pipeline=pipeline, scale=int(scale), modules=modules,
                            bounces=int(bounces), spp=int(spp), steps=int(steps), interpolated=int(mid),
                            total_ms=float(total), first_ms=float(first), subsequent_ms=float(mean),
                            preparation_ms=float(prep[1]) if prep else 0,
                            history=history, motion=motion_stats(moving, key, pipeline, scale, nfi))
    return results


variants = {"ReSTIR-PT-Fidele": [], "ReSTIR-PT-Neural": [], "Neural-Lab-Fidele": ["--warmup", "32"]}


def capture_variant_motion(keys=variants):
    for key in keys:
        args = [str(sandbox), "--mod", f"mods/{key}.rxmod", "--benchmark", "--width", "1280",
                "--height", "720", "--frames", "96", "--no-validation", "--png", str(out / f"motion-{key}.png")]
        if key == "Neural-Lab-Fidele":
            args += ["--png-interpolated", str(out / f"middle-{key}.png")]
        log = subprocess.check_output(args, cwd=root, text=True)
        print(log, flush=True)
        (out / f"motion-{key}.log").write_text(log, encoding="utf-8")


def capture_variants(keys=variants):
    for key in keys:
        extra = variants[key]
        path = out / f"view-{key}"
        args = [str(exe), "--mod", f"mods/{key}.rxmod", "--scene", "showcase", "--width", "512",
                "--height", "512", "--no-validation", "--no-ppm", "--no-hdr", *extra,
                "--png", str(path.with_suffix(".png"))]
        log = subprocess.check_output(args, cwd=root, text=True)
        print(log, flush=True)
        path.with_suffix(".log").write_text(log, encoding="utf-8")


def read_variants(gpu):
    result = {}
    for key in variants:
        path = out / f"view-{key}.log"
        if not path.exists():
            continue  # Older reports can be rebuilt without running the GPU.
        log = path.read_text(encoding="utf-8-sig")
        pt = key.startswith("ReSTIR-PT-")
        neural_pt = key == "ReSTIR-PT-Neural"
        expected = ["CyNKP"] if pt else transport[:-1] + ["CyNKP", "CyNFI"]
        if neural_pt:
            expected += transport
        modules = checked_modules(log, expected, key)
        settings = (["PT candidates=4 MIS=1", "Indirect clamp 8.000", "ReSTIR=PT", "48 steps, first=",
                     "interpolated=0, NKP scale=2x", "@ 1 spp (6 bounces"] if pt else
                    ["NRC bounce=4", "Indirect clamp 6.000", "ReSTIR=off", "128 steps, first=",
                     "interpolated=127, NKP scale=1x", "@ 128 spp (12 bounces", "OIDN RT high",
                     "raw+albedo+normal", "weights now frozen"])
        if neural_pt:
            settings = ["PT candidates=1 MIS=1", "NRC bounce=3", "Indirect clamp 8.000", "ReSTIR=PT",
                        "Neural ReSTIR PT: batched path replay", "48 steps, first=", "interpolated=0, NKP scale=2x",
                        "@ 1 spp (5 bounces"]
        settings += [gpu, f"Mode {key}\n", "Validation=off errors=0", "Walk=0" if neural_pt else "Walk=1"]
        prep = re.search(r"32 warmup steps ([\d.]+) ms", log)
        render = re.search(r"Rendered 512x512 @ .* in ([\d.]+) ms", log)
        sequence = re.search(r"(\d+) steps, first=([\d.]+) ms, subsequent mean=([\d.]+) ms, interpolated=(\d+)", log)
        if not render or not sequence or (not pt and not prep) or not all(item in log for item in settings):
            raise ValueError(f"Unexpected {key} capture. Run --variants-only.")
        # CLI total already includes the idle OIDN pass.
        result[key] = dict(modules=modules, total_ms=float(render[1]), oidn=not pt,
                           first_ms=float(sequence[2]), subsequent_ms=float(sequence[3]), interpolated=int(sequence[4]),
                           preparation_ms=float(prep[1]) if prep else 0)
        motion = out / f"motion-{key}.log"
        if motion.exists():
            moving = motion.read_text(encoding="utf-8-sig")
            checked_modules(moving, expected, key)
            if "OIDN idle" in moving:
                raise ValueError(f"{key}: idle filter used in motion")
            result[key]["motion"] = motion_stats(moving, key, "ReSTIR PT" if pt else "Wavefront PT",
                                                 "2" if pt else "1", not pt)
    return result


def collect_images(data):
    # Keep original encoded PNG bytes. Compute errors only between matched views.
    fixed = {f"{name}{spp}": f"{name}-{spp}" for name in ("rayxel", "cycles") for spp in samples}
    for key in data["modes"]:
        fixed[key] = "rayxel-" + ("cyn" if key == "oidn" else key) + "-128"
    moving = {}
    for key, config in {**data["interactive"], **data["variants"]}.items():
        fixed[key] = f"view-{key}"
        if "motion" not in config:
            continue
        moving[f"motion-{key}"] = f"motion-{key}"
        if config["motion"]["interpolated"]:
            moving[f"middle-{key}"] = f"middle-{key}"
    images, errors = {}, {}
    for group, extent in ((fixed, (512, 512)), (moving, (1280, 720))):
        previous = {}
        for key, stem in group.items():
            path = out / (stem + ".png")
            with Image.open(path) as im:
                if im.size != extent or im.mode not in ("RGB", "RGBA"):
                    raise ValueError(f"Invalid frame {path}")
                rgb = np.asarray(im, dtype=np.int16)[:, :, :3]
            if rgb.min() == rgb.max():
                raise ValueError(f"Empty frame {path}")
            errors[key] = {other: round(float(np.abs(rgb - ref).mean()), 3)
                           for other, ref in previous.items()}
            previous[key] = rgb
            images[key] = "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()
    data["pair_errors"] = errors
    return images


def compare():
    rx, cy = [json.loads((out / f"{name}-benchmark.json").read_text()) for name in ("rayxel", "cycles")]
    if rx["gpu"] != cy["gpu"]:
        raise ValueError("GPU mismatch")
    data = {"rx": rx, "cy": cy, "diff": {}, "interactive": read_interactive(rx["gpu"])}
    data["bake_capture"] = all(m["motion"] == m["history"].get("unreal")
                               for m in data["interactive"].values() if m["pipeline"] != "CyNDL Live")
    for spp in samples:
        a, b = pixels("rayxel", spp), pixels("cycles", spp)
        diff = np.abs(a - b)
        data["diff"][str(spp)] = {
            "mean_absolute_rgb_8bit": round(float(diff.mean()), 3),
            "rayxel_to_512": round(float(np.abs(a - pixels("rayxel", 512)).mean()), 3),
            "cycles_to_512": round(float(np.abs(b - pixels("cycles", 512)).mean()), 3),
        }
    modes = data["modes"] = {}
    for key, switches in neural_modes.items():
        log_path = out / f"neural-{key}.log"
        if not log_path.exists():
            if key == "guide":
                raise ValueError("Missing Guided-128 capture. Run --modes-only.")
            continue
        log = log_path.read_text(encoding="utf-8-sig")
        name = "cyn" if key == "oidn" else key
        runs = re.findall(r"run=\d+ trace=([\d.]+) oidn=([\d.]+) total=([\d.]+)", log)
        if len(runs) != 3 or "512x512 @ 128 spp" not in log or rx["gpu"] not in log:
            raise RuntimeError(f"Incomplete neural benchmark for {key}")
        expected = ["CyNPG", "CyNVC"] if key == "guide" else transport + (post if key == "full" else [])
        modules = checked_modules(log, expected, key)
        if ("interpolated=127" if key == "full" else "OIDN RT high (CUDA,") not in log:
            raise RuntimeError(f"Missing model or fallback for {key}")
        if key == "guide" and "Mode Guided-128\n" not in log:
            raise ValueError("Re-render Guided-128 with --modes-only")
        total = [float(run[2]) for run in runs]
        prep = float(re.search(r"32 warmup steps ([\d.]+) ms", log).group(1))
        a = pixels(f"rayxel-{name}", 128)
        diff = np.abs(a - pixels("cycles", 128))
        modes[key] = dict(ms=total, median_ms=median(total), preparation_ms=prep,
                          args=switches, modules=modules, mean_absolute_rgb_8bit=round(float(diff.mean()), 3))
    data["variants"] = read_variants(rx["gpu"])
    images = collect_images(data)
    (out / "quality-comparison.json").write_text(json.dumps(data, indent=2))
    print(data["diff"])
    data["images"] = images
    template = (root / "scripts" / "quality_comparison.html").read_text(encoding="utf-8")
    (out / "quality-comparison.html").write_text(
        template.replace("__RESULTS__", json.dumps(data)), encoding="utf-8")


if __name__ == "__main__":
    if "--cyndl-only" in sys.argv:
        capture_modes(keys=["cyndl"])
    elif "--pt-neural-only" in sys.argv:
        capture_variants(["ReSTIR-PT-Neural"])
        capture_variant_motion(["ReSTIR-PT-Neural"])
    elif "--variant-motion-only" in sys.argv:
        capture_variant_motion()
    elif "--variants-only" in sys.argv:
        capture_variants()
        capture_variant_motion()
    elif "--motion-only" in sys.argv:
        capture_modes(motion_only=True)
        capture_variant_motion()
    elif "--modes-only" in sys.argv:
        capture_modes()
        capture_variants()
        capture_variant_motion()
    elif "--report-only" not in sys.argv:
        benchmark()
        capture_modes()
        capture_variants()
        capture_variant_motion()
        if "--neural" in sys.argv:
            neural_benchmarks(["oidn", "full"])
    if "--benchmark-only" not in sys.argv:
        compare()
