#!/usr/bin/env python3
"""Full CyTexyr validation: vendored-file SHA-256 manifest, Runtime dependency isolation,
Release/Debug builds with tests + examples + measurements, optional ASTC build, optional slangc
check, and a CMake install + find_package consumer smoke test."""

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

from build import ROOT, find_cmake, find_ctest, run

FORBIDDEN_IN_RUNTIME = re.compile(
    r'#\s*include\s*[<"](stb_|tinyexr|miniz|bc7enc|rgbcx|bcdec|astcenc|vulkan|d3d1|dxgi|Metal|GL/)')
GPU_API = re.compile(r'#\s*include\s*[<"](vulkan|d3d1[12]|dxgi|Metal/|GL/|OpenGL/)')


def verify_third_party_manifest() -> None:
    data = json.loads((ROOT / "third_party" / "manifest.json").read_text(encoding="utf-8"))
    checked = 0
    for comp in data["components"]:
        notice = ROOT / comp["noticePath"]
        if not notice.exists():
            raise RuntimeError(f"missing license notice: {notice}")
        if comp.get("noticeSha256") and hashlib.sha256(notice.read_bytes()).hexdigest() != comp["noticeSha256"]:
            raise RuntimeError(f"license notice modified: {notice}")
        for entry in comp.get("files", []) + comp.get("generatedFiles", []):
            path = ROOT / entry["archivePath"]
            if not path.exists():
                raise RuntimeError(f"missing vendored file: {path}")
            if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"].lower():
                raise RuntimeError(f"SHA-256 mismatch for {path}")
            checked += 1
    print(f"[OK] {checked} vendored files match third_party/manifest.json", flush=True)


def verify_runtime_isolation() -> None:
    """CyTexyr::Runtime sources never include third-party headers; nothing includes a GPU API."""
    runtime_dirs = [ROOT / "src" / "core", ROOT / "src" / "runtime", ROOT / "src" / "simd",
                    ROOT / "include" / "cytexyr" / "core", ROOT / "include" / "cytexyr" / "runtime",
                    ROOT / "include" / "cytexyr" / "shared"]
    for d in runtime_dirs:
        for f in d.rglob("*"):
            if f.suffix in (".h", ".cpp") and FORBIDDEN_IN_RUNTIME.search(f.read_text(encoding="utf-8", errors="ignore")):
                raise RuntimeError(f"Runtime file includes a third-party / GPU header: {f}")
    for f in list((ROOT / "include").rglob("*.h")) + list((ROOT / "src").rglob("*.*")) + list((ROOT / "cli").rglob("*.cpp")):
        if GPU_API.search(f.read_text(encoding="utf-8", errors="ignore")):
            raise RuntimeError(f"GPU API header included: {f}")
    print("[OK] CyTexyr::Runtime has no third-party dependency; no GPU API header anywhere", flush=True)


def verify_slang_if_available() -> None:
    slangc = shutil.which("slangc")
    if not slangc:
        print("[SKIP] slangc not on PATH: CyTexyrShared.slang syntax check skipped", flush=True)
        return
    run([slangc, ROOT / "shaders" / "cytexyr" / "CyTexyrShared.slang", "-I", ROOT / "include" / "cytexyr" / "shared",
         "-target", "spirv", "-o", os.devnull])
    print("[OK] CyTexyrShared.slang compiles with slangc", flush=True)


CONSUMER_CMAKE = """cmake_minimum_required(VERSION 3.24)
project(CyTexyrConsumer CXX)
find_package(CyTexyr 0.1 CONFIG REQUIRED)
add_executable(runtime_only main.cpp)
target_link_libraries(runtime_only PRIVATE CyTexyr::Runtime)
add_executable(full full.cpp)
target_link_libraries(full PRIVATE CyTexyr::CyTexyr)
if(NOT EXISTS "${CyTexyr_SHADERS_DIR}/cytexyr/CyTexyrShared.slang")
  message(FATAL_ERROR "CyTexyr_SHADERS_DIR is wrong: ${CyTexyr_SHADERS_DIR}")
endif()
if(NOT EXISTS "${CyTexyr_SHARED_HEADERS_DIR}/GpuSvtDesc.h")
  message(FATAL_ERROR "CyTexyr_SHARED_HEADERS_DIR is wrong")
endif()
message(STATUS "CyTexyr_SHADERS_DIR=${CyTexyr_SHADERS_DIR}")
"""

CONSUMER_MAIN = """#include <cytexyr/core/Version.h>
#include <cytexyr/runtime/CytexReader.h>
#include <cytexyr/runtime/MipStreamer.h>
#include <cytexyr/runtime/SvtPageTable.h>
#include <cstdio>
int main() {
    cytexyr::SvtPageTable table;
    cytexyr::MipStreamer streamer;
    std::printf("CyTexyr %s\\n", cytexyr::versionString());
    return table.gpuDesc().tileSize == 0 && streamer.residentBytes() == 0 ? 0 : 1;
}
"""

CONSUMER_FULL = """#include <cytexyr/CyTexyr.h>
int main() {
    cytexyr::TexCookSettings settings;
    return cytexyr::selectTextureFormat(cytexyr::TextureUsage::normalMap, settings.platform) ==
                   cytexyr::PixelFormat::bc5Unorm ? 0 : 1;
}
"""


def consumer_smoke(cmake: str, ctest_unused: str, prefix: Path, config: str) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "consumer"
        src.mkdir()
        (src / "CMakeLists.txt").write_text(CONSUMER_CMAKE, encoding="utf-8")
        (src / "main.cpp").write_text(CONSUMER_MAIN, encoding="utf-8")
        (src / "full.cpp").write_text(CONSUMER_FULL, encoding="utf-8")
        build = Path(tmp) / "build"
        run([cmake, "-S", src, "-B", build, f"-DCMAKE_PREFIX_PATH={prefix}", f"-DCMAKE_BUILD_TYPE={config}"])
        run([cmake, "--build", build, "--config", config])
        for exe in ("runtime_only", "full"):
            found = next((p for p in build.rglob(exe + "*") if p.suffix in ("", ".exe") and p.is_file()), None)
            if found is None:
                raise RuntimeError(f"consumer executable {exe} not built")
            run([found])
    print("[OK] installed package consumed through find_package(CyTexyr)", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate the CyTexyr repository")
    parser.add_argument("--configs", nargs="+", default=["Release", "Debug"])
    parser.add_argument("--astc", action="store_true", help="Also build/test with CYTEXYR_ENABLE_ASTC=ON")
    parser.add_argument("--run-measurements", action="store_true")
    parser.add_argument("--skip-build", action="store_true", help="Only run the static checks")
    args = parser.parse_args()

    verify_third_party_manifest()
    verify_runtime_isolation()
    verify_slang_if_available()
    if args.skip_build:
        return 0
    cmake = find_cmake()
    ctest = find_ctest(cmake)
    variants = [("validate", "OFF")] + ([("validate-astc", "ON")] if args.astc else [])
    for name, astc in variants:
        build_dir = ROOT / "build" / name
        run([cmake, "-S", ROOT, "-B", build_dir, "-DCYTEXYR_BUILD_TESTS=ON", "-DCYTEXYR_BUILD_EXAMPLES=ON",
             "-DCYTEXYR_BUILD_MEASUREMENTS=ON", "-DCYTEXYR_BUILD_CLI=ON", f"-DCYTEXYR_ENABLE_ASTC={astc}"])
        for config in args.configs:
            run([cmake, "--build", build_dir, "--config", config, "--parallel"])
            run([ctest, "--test-dir", build_dir, "-C", config, "--output-on-failure"])
        if args.run_measurements:
            exe = next((p for p in build_dir.rglob("cytexyr_measurements*") if p.suffix in ("", ".exe")), None)
            if exe:
                run([exe])
    prefix = ROOT / "build" / "install"
    run([cmake, "--install", ROOT / "build" / "validate", "--config", args.configs[0], "--prefix", prefix])
    consumer_smoke(cmake, ctest, prefix, args.configs[0])
    print("[OK] CyTexyr validation complete", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
