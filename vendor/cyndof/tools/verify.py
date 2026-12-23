"""Verify the frozen CPU delivery. --local also checks the built binaries and external hosts."""
import argparse
import csv
import hashlib
import json
import struct
from pathlib import Path
import xml.etree.ElementTree as ET

parser = argparse.ArgumentParser()
parser.add_argument("--local", action="store_true")
args = parser.parse_args()

def check(path, digest):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest.lower():
        raise ValueError(f"Hash mismatch: {path}")

def records(path):
    with open(path, encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))

def verify_layout(path):
    """Reflect the Slang member decorations without loading a Vulkan driver."""
    data = path.read_bytes()
    words = struct.unpack(f"<{len(data) // 4}I", data)
    if words[0] != 0x07230203:
        raise ValueError(f"Bad SPIR-V magic in {path}")
    offsets, names, strides = {}, {}, set()
    i = 5
    while i < len(words):
        size, op = divmod(words[i], 65536)
        if not size or i + size > len(words):
            raise ValueError(f"Bad SPIR-V instruction in {path}")
        a = words[i+1:i+size]
        if op == 72 and a[2] == 35:  # OpMemberDecorate Offset
            offsets.setdefault(a[0], {})[a[1]] = a[3]
        if op == 71 and a[1] == 6:  # OpDecorate ArrayStride
            strides.add(a[2])
        if op == 5:  # OpName
            names[a[0]] = data[4*(i+2):4*(i+size)].split(bytes(1))[0].decode()
        i += size
    layouts = {names.get(k): [v[j] for j in sorted(v)] for k, v in offsets.items()}
    if "cy-OFF" in path.parts:
        if "NdSample_natural" in layouts:
            raise ValueError("Unexpected CyNDOF shader in native configuration")
        return
    sample = "RxLensSample_natural" if "Wavefront" in path.name else "NdSample_natural"
    if layouts.get(sample) != [0, 12, 16, 24, 32, 36] or 40 not in strides:
        raise ValueError(f"Unexpected lens layout in {path}")
    if path.name == "Resolve.spv" and layouts.get("Params_natural") != [0, 8, 16, 24, *range(32, 76, 4), 80]:
        raise ValueError("Autonomous push constants")
    if "rx" in path.parts and path.name.startswith("DepthOfField"):
        expected = [*range(0, 48, 4), *range(48, 88, 8), *range(88, 120, 4)]
        if layouts.get("DofPush_natural") != expected:
            raise ValueError("RayXel push constants")

for line in Path("results/delivery.sha256").read_text().splitlines():
    sha, path = line.split("  ", 1)
    check(path, sha)
for mode in ("rt", "pt"):
    info = json.loads(Path(f"models/{mode}.json").read_text(encoding="utf-8"))
    check(Path("models") / info["file"], info["sha256"])
    check("src/data.cpp", info["generator_sha256"])
    for path, digest in info["source_sha256"].items():
        check(path, digest)

rows = records("results/metrics.csv")
if len(rows) != 42 or any(r["status"] != "cpu" for r in rows):
    raise ValueError("Missing or unexpected CPU observations")
if any(r[k] for r in rows for k in ("pt_ms","dof_ms","total_ms","reference_ms")):
    raise ValueError("Unexpected GPU measurement for a CPU row")
for scene in ("4", "5"):
    for spp in ("0", "1", "2", "4"):
        for history in ("0", "1"):
            subset = {r["method"]: r for r in rows if (r["scene"], r["spp"], r["temporal"]) == (scene, spp, history)}
            a, b = subset["analytic"], subset["neural"]
            gain = 1 - float(b["log_mae"]) / float(a["log_mae"])
            passes = gain >= .1 and float(b["median"]) <= float(a["median"])
            print(f"scene {scene} spp {spp} temporal {history}: {gain*100:6.2f}%  {'PASS' if passes else 'FAIL'}")
svg = ET.parse("results/crops.svg")
if len(svg.findall(".//{http://www.w3.org/2000/svg}rect")) != 3841:
    raise ValueError("Missing diagnostic pixels")
if args.local:
    cap = json.loads(Path("results/dataset.json").read_text(encoding="utf-8"))
    check(cap["file"], cap["sha256"])
    for name in ("binaries", "host-sources"):
        for item in records(f"results/{name}.csv"):
            check(item["Path"], item["Hash"])
            if item["Path"].endswith(".spv"):
                verify_layout(Path(item["Path"]))
    for line in Path("results/vendor.sha256").read_text().splitlines():
        sha, path = line.split(" ", 1)
        check(Path("build/rx") / path, sha)
print("File integrity OK. PASS/FAIL above refers to the experimental quality gates.")
