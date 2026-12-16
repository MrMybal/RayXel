#!/usr/bin/env python3
"""Build and test CySokl the way Cyngine compiles it: the engine's pinned Clang 23.1.7, CMake and
Ninja, its toolchain file, its compiler options (CYSOKL_CYNGINE_STRICT) and its four build tiers
(Debug, Development, Test, Shipping). See docs/BuildManifest.md.

    python scripts/validate_cyngine.py                          # the four tiers on this host
    python scripts/validate_cyngine.py --wsl                    # (Windows) also on Linux, in WSL
    python scripts/validate_cyngine.py --tiers Test Shipping
    python scripts/validate_cyngine.py --cyinsight-source <CyInsightLib checkout>
        # trace on in Debug / Development / Test, as in the engine (Shipping keeps it off)

The engine must have been prepared on this machine (CyngineCore/Scripts/Setup.ps1): the script
uses its toolchain files and never downloads anything. Exit code 0 only if every tier passed.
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


def log(message: str) -> None:
    print(f"[cysokl-cyngine] {message}", flush=True)


def run(cmd: list[str], cwd: Path = ROOT) -> None:
    log("$ " + " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd), check=True)


def default_engine() -> Path:
    env = os.environ.get("CYNGINE_ROOT")
    return Path(env) if env else ROOT.parent / "CyngineCore"


def host_tools(engine: Path) -> tuple[Path, Path, Path, str]:
    """cmake, ctest, toolchain file, platform name."""
    if platform.system() == "Windows":
        bin_dir = engine / "Toolchains" / "cmake" / CMAKE_VERSION / "Win64" / "bin"
        cmake, ctest = bin_dir / "cmake.exe", bin_dir / "ctest.exe"
        name = "Win64"
    elif platform.system() == "Linux":
        bin_dir = Path.home() / ".cyngine" / "toolchains" / "cmake" / CMAKE_VERSION / "Linux64" / "bin"
        cmake, ctest = bin_dir / "cmake", bin_dir / "ctest"
        name = "Linux64"
    else:
        raise SystemExit(f"error: Cyngine builds on Windows and Linux only (this is {platform.system()})")
    chain = engine / "Intermediate" / "Build" / "CyngineServer" / name / "Development" / "Generated" / \
        f"toolchain-{name}.cmake"
    for path in (cmake, ctest, chain):
        if not path.exists():
            raise SystemExit(f"error: {path} is missing: prepare the engine first (Scripts/Setup.ps1)")
    return cmake, ctest, chain, name


def run_tier(tier: str, engine: Path, cyinsight: Path | None) -> None:
    cmake, ctest, chain, name = host_tools(engine)
    build_dir = ROOT / "build" / "cyngine" / f"{name.lower()}-{tier.lower()}"
    trace = cyinsight is not None and tier != "Shipping"
    cmd = [str(cmake), "-S", str(ROOT), "-B", str(build_dir), "-G", "Ninja",
           f"-DCMAKE_TOOLCHAIN_FILE={chain}",
           # The tier decides optimisation and NDEBUG; the build type only names the configuration.
           f"-DCMAKE_BUILD_TYPE={'Debug' if tier == 'Debug' else 'RelWithDebInfo'}",
           "-DCMAKE_CXX_STANDARD=20", "-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreadedDLL",
           "-DFETCHCONTENT_FULLY_DISCONNECTED=ON",
           "-DCYSOKL_BUILD_TESTS=ON", "-DCYSOKL_BUILD_EXAMPLES=OFF",
           f"-DCYSOKL_CYNGINE_TIER={tier}",
           f"-DCYSOKL_TRACE={'ON' if trace else 'OFF'}"]
    if trace:
        cmd += ["-DCYSOKL_TRACE_FETCH=ON", f"-DFETCHCONTENT_SOURCE_DIR_CYINSIGHTLIB={cyinsight}"]
    run(cmd)
    run([str(cmake), "--build", str(build_dir), "--parallel"])
    run([str(ctest), "--test-dir", str(build_dir), "--output-on-failure"])


def run_wsl(args: argparse.Namespace) -> None:
    wsl = shutil.which("wsl") or shutil.which("wsl.exe")
    if wsl is None:
        raise SystemExit("error: WSL is not available")
    linux_root = subprocess.run([wsl, "wslpath", "-a", ROOT.as_posix()], capture_output=True, text=True,
                                check=True).stdout.strip()
    linux_engine = subprocess.run([wsl, "wslpath", "-a", args.engine.resolve().as_posix()], capture_output=True,
                                  text=True, check=True).stdout.strip()
    cmd = [wsl, "--cd", linux_root, "--", "python3", "scripts/validate_cyngine.py",
           "--engine", linux_engine, "--tiers", *args.tiers]
    if args.cyinsight_source:
        cyinsight = subprocess.run([wsl, "wslpath", "-a", Path(args.cyinsight_source).resolve().as_posix()],
                                   capture_output=True, text=True, check=True).stdout.strip()
        cmd += ["--cyinsight-source", cyinsight]
    run(cmd)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build and test CySokl under Cyngine's conditions")
    parser.add_argument("--engine", type=Path, default=default_engine(),
                        help="CyngineCore checkout (default: $CYNGINE_ROOT or ../CyngineCore)")
    parser.add_argument("--tiers", nargs="+", default=TIERS, choices=TIERS)
    parser.add_argument("--cyinsight-source", default=None,
                        help="local CyInsightLib checkout: trace on in every tier but Shipping")
    parser.add_argument("--wsl", action="store_true", help="Windows: also run the tiers on Linux in WSL")
    args = parser.parse_args()
    cyinsight = Path(args.cyinsight_source).resolve() if args.cyinsight_source else None

    rows: list[tuple[str, bool, float]] = []

    def step(label: str, fn) -> None:
        log(f"=== {label}")
        start = time.monotonic()
        try:
            fn()
            ok = True
        except (subprocess.CalledProcessError, SystemExit) as exc:
            log(f"FAILED: {exc}")
            ok = False
        rows.append((label, ok, time.monotonic() - start))

    for tier in args.tiers:
        step(f"{platform.system()} {tier}", lambda t=tier: run_tier(t, args.engine, cyinsight))
    if args.wsl and platform.system() == "Windows":
        step("Linux (WSL), every requested tier", lambda: run_wsl(args))

    print("\n" + "=" * 70)
    for label, ok, seconds in rows:
        print(f"  {'PASS' if ok else 'FAIL'}  {label:<48} {seconds:7.1f}s")
    print("=" * 70)
    all_ok = all(ok for _, ok, _ in rows)
    print("CYNGINE VALIDATION " + ("PASSED" if all_ok else "FAILED"))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
