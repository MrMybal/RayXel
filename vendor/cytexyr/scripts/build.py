#!/usr/bin/env python3
"""Cross-platform CMake helper; optional tracing may fetch the private CyInsightLib repository."""

import argparse
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def find_cmake() -> str:
    found = shutil.which("cmake")
    if found:
        return found
    if platform.system() == "Windows":
        for edition in ("Community", "Professional", "Enterprise", "BuildTools"):
            c = Path(r"C:\Program Files\Microsoft Visual Studio\2022") / edition / \
                r"Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
            if c.exists():
                return str(c)
        c = Path(r"C:\Program Files\CMake\bin\cmake.exe")
        if c.exists():
            return str(c)
    raise RuntimeError("cmake executable not found on PATH or standard install locations")


def find_ctest(cmake_path: str) -> str:
    sibling = Path(cmake_path).with_name("ctest.exe" if platform.system() == "Windows" else "ctest")
    if sibling.exists():
        return str(sibling)
    return shutil.which("ctest") or "ctest"


def run(cmd: list, cwd: Path = ROOT) -> None:
    cmd = [str(c) for c in cmd]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build CyTexyr")
    parser.add_argument("--preset", default=None, help="CMake configure/build preset (see CMakePresets.json)")
    parser.add_argument("--build-dir", default=None, help="Explicit build directory")
    parser.add_argument("--config", default="Release", choices=["Debug", "Release", "RelWithDebInfo"])
    parser.add_argument("--tests", action="store_true", help="CYTEXYR_BUILD_TESTS=ON")
    parser.add_argument("--measurements", action="store_true", help="CYTEXYR_BUILD_MEASUREMENTS=ON")
    parser.add_argument("--examples", action="store_true", help="CYTEXYR_BUILD_EXAMPLES=ON")
    parser.add_argument("--scalar", action="store_true", help="CYTEXYR_ENABLE_SIMD=OFF")
    parser.add_argument("--astc", action="store_true", help="CYTEXYR_ENABLE_ASTC=ON (Apache-2.0 astc-encoder)")
    parser.add_argument("--asan", action="store_true", help="CYTEXYR_SANITIZE_ADDRESS=ON")
    parser.add_argument("--trace", action="store_true", help="CYTEXYR_TRACE=ON (shared CyInsightLib runtime)")
    parser.add_argument("--install", default=None, help="Install prefix after building")
    args = parser.parse_args()

    cmake = find_cmake()
    flags = [
        f"-DCYTEXYR_BUILD_TESTS={'ON' if args.tests else 'OFF'}",
        f"-DCYTEXYR_BUILD_MEASUREMENTS={'ON' if args.measurements else 'OFF'}",
        f"-DCYTEXYR_BUILD_EXAMPLES={'ON' if args.examples else 'OFF'}",
        f"-DCYTEXYR_ENABLE_SIMD={'OFF' if args.scalar else 'ON'}",
        f"-DCYTEXYR_ENABLE_ASTC={'ON' if args.astc else 'OFF'}",
        f"-DCYTEXYR_SANITIZE_ADDRESS={'ON' if args.asan else 'OFF'}",
        f"-DCYTEXYR_TRACE={'ON' if args.trace else 'OFF'}",
    ]
    if args.preset:
        run([cmake, "--preset", args.preset, *flags])
        run([cmake, "--build", "--preset", args.preset, "--config", args.config])
        return 0

    build_dir = Path(args.build_dir) if args.build_dir else ROOT / "build" / ("scalar" if args.scalar else "default")
    run([cmake, "-S", ROOT, "-B", build_dir, f"-DCMAKE_BUILD_TYPE={args.config}", *flags])
    run([cmake, "--build", build_dir, "--config", args.config, "--parallel"])
    if args.install:
        run([cmake, "--install", build_dir, "--config", args.config, "--prefix", args.install])
    return 0


if __name__ == "__main__":
    sys.exit(main())
