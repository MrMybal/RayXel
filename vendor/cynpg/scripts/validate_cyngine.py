#!/usr/bin/env python3
"""Build and test CyNPG (with CyNNL from ../CyNNL) the way Cyngine compiles it: the engine's pinned
Clang 23.1.7, CMake 4.5.1, Ninja 1.13.2 and slangc 2026.23.1, its toolchain file, its compiler
options (CYNPG_CYNGINE_STRICT) and its four build tiers (Debug, Development, Test, Shipping).
See docs/BuildManifest.md.

    python scripts/validate_cyngine.py                          # the four tiers on this host
    python scripts/validate_cyngine.py --wsl                    # (Windows) also on Linux, in WSL
    python scripts/validate_cyngine.py --tiers Test Shipping
    python scripts/validate_cyngine.py --cpu-only               # no Vulkan: cynpg_core only

Every tier runs the whole CTest suite: the CPU tests and, when a Vulkan device exists (CYNPG_VK_DEVICE
picks one; lavapipe under WSL), the Vulkan suite four times (default features, forced common path
without CoopVec/CoopMat, descriptor arenas without push descriptors, programs given from the SPIR-V
directories) plus the scene acceptance (skipped on software Vulkan). Set CYNPG_PIPELINE_CACHE to a
file to keep the driver's pipelines between runs.

The engine must have been prepared on this machine (Scripts/Setup.ps1): the script uses its toolchain
files and never downloads anything. Both engine layouts are understood: <engine>/Build/Toolchains +
<engine>/Engine/Intermediate (Cyngine) and <engine>/Toolchains + <engine>/Intermediate (CyngineCore).
Exit code 0 only if every tier passed.
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TIERS = ["Debug", "Development", "Test", "Shipping"]
CMAKE_VERSION = "4.5.1"
SLANG_VERSION = "2026.23.1"


def log(message: str) -> None:
    print(f"[cynpg-cyngine] {message}", flush=True)


def run(cmd: list[str], cwd: Path = ROOT) -> None:
    log("$ " + " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd), check=True)


def default_engine() -> Path:
    env = os.environ.get("CYNGINE_ROOT")
    if env:
        return Path(env)
    for name in ("Cyngine", "CyngineCore"):
        if (ROOT.parent / name).exists():
            return ROOT.parent / name
    return ROOT.parent / "Cyngine"


def first(*paths: Path) -> Path:
    for path in paths:
        if path.exists():
            return path
    return paths[0]


def windows_toolchains(engine: Path) -> Path:
    return first(engine / "Build" / "Toolchains", engine / "Toolchains")


def host_tools(engine: Path) -> tuple[Path, Path, Path, str]:
    """cmake, ctest, toolchain file, platform name."""
    if platform.system() == "Windows":
        bin_dir = windows_toolchains(engine) / "cmake" / CMAKE_VERSION / "Win64" / "bin"
        cmake, ctest = bin_dir / "cmake.exe", bin_dir / "ctest.exe"
        name = "Win64"
    elif platform.system() == "Linux":
        bin_dir = Path.home() / ".cyngine" / "toolchains" / "cmake" / CMAKE_VERSION / "Linux64" / "bin"
        cmake, ctest = bin_dir / "cmake", bin_dir / "ctest"
        name = "Linux64"
    else:
        raise SystemExit(f"error: Cyngine builds on Windows and Linux only (this is {platform.system()})")
    intermediate = first(engine / "Engine" / "Intermediate", engine / "Intermediate")
    chain = intermediate / "Build" / "CyngineServer" / name / "Development" / "Generated" / \
        f"toolchain-{name}.cmake"
    for path in (cmake, ctest, chain):
        if not path.exists():
            raise SystemExit(f"error: {path} is missing: prepare the engine first (Scripts/Setup.ps1)")
    return cmake, ctest, chain, name


def slangc_path(engine: Path, name: str) -> Path | None:
    """The engine's pinned slangc, when it is installed."""
    if name == "Win64":
        path = windows_toolchains(engine) / "slang" / SLANG_VERSION / "Win64" / "bin" / "slangc.exe"
    else:
        path = Path.home() / ".cyngine" / "toolchains" / "slang" / SLANG_VERSION / "Linux64" / "bin" / "slangc"
    return path if path.exists() else None


def run_tier(tier: str, engine: Path, cpu_only: bool) -> None:
    cmake, ctest, chain, name = host_tools(engine)
    build_dir = ROOT / "build" / "cyngine" / f"{name.lower()}-{tier.lower()}"
    cmd = [str(cmake), "-S", str(ROOT), "-B", str(build_dir), "-G", "Ninja",
           f"-DCMAKE_TOOLCHAIN_FILE={chain}",
           # The tier decides optimisation and NDEBUG; the build type only names the configuration.
           f"-DCMAKE_BUILD_TYPE={'Debug' if tier == 'Debug' else 'RelWithDebInfo'}",
           "-DCMAKE_CXX_STANDARD=20", "-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreadedDLL",
           "-DFETCHCONTENT_FULLY_DISCONNECTED=ON",
           "-DCYNPG_BUILD_TESTS=ON", "-DCYNPG_BUILD_BENCHMARKS=ON", "-DCYNPG_INSTALL=OFF",
           f"-DCYNPG_ENABLE_VULKAN={'OFF' if cpu_only else 'ON'}",
           f"-DCYNPG_CYNGINE_TIER={tier}"]
    slangc = slangc_path(engine, name)
    if not cpu_only:
        if slangc is None:
            raise SystemExit(f"error: slangc {SLANG_VERSION} of the engine is missing")
        cmd.append(f"-DCYNNL_SLANGC_PATH={slangc}")
    run(cmd)
    run([str(cmake), "--build", str(build_dir), "--parallel"])
    run([str(ctest), "--test-dir", str(build_dir), "--output-on-failure"])


def run_wsl(args: argparse.Namespace) -> None:
    wsl = shutil.which("wsl") or shutil.which("wsl.exe")
    if wsl is None:
        raise SystemExit("error: WSL is not available")
    linux_root = subprocess.run([wsl, "wslpath", "-a", ROOT.as_posix()], capture_output=True, text=True,
                                check=True).stdout.strip()
    linux_engine = subprocess.run([wsl, "wslpath", "-a", args.engine.resolve().as_posix()],
                                  capture_output=True, text=True, check=True).stdout.strip()
    cmd = [wsl, "--cd", linux_root, "--", "python3", "scripts/validate_cyngine.py",
           "--engine", linux_engine, "--tiers", *args.tiers]
    if args.cpu_only:
        cmd.append("--cpu-only")
    run(cmd)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build and test CyNPG under Cyngine's conditions")
    parser.add_argument("--engine", type=Path, default=default_engine(),
                        help="Cyngine checkout (default: $CYNGINE_ROOT, ../Cyngine or ../CyngineCore)")
    parser.add_argument("--tiers", nargs="+", default=TIERS, choices=TIERS)
    parser.add_argument("--cpu-only", action="store_true", help="build without Vulkan (cynpg_core only)")
    parser.add_argument("--wsl", action="store_true", help="Windows: also run the tiers on Linux in WSL")
    args = parser.parse_args()
    failed: list[str] = []
    for tier in args.tiers:
        start = time.monotonic()
        try:
            run_tier(tier, args.engine, args.cpu_only)
            log(f"PASS {platform.system()} {tier} ({time.monotonic() - start:.0f} s)")
        except subprocess.CalledProcessError as error:
            log(f"FAIL {platform.system()} {tier}: {error}")
            failed.append(f"{platform.system()} {tier}")
    if args.wsl and platform.system() == "Windows":
        try:
            run_wsl(args)
        except subprocess.CalledProcessError as error:
            log(f"FAIL Linux (WSL): {error}")
            failed.append("Linux (WSL)")
    if failed:
        log("FAILED: " + ", ".join(failed))
        return 1
    log("every tier passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
