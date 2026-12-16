#!/usr/bin/env python3
"""Cross-compiles CyTexyr for Android ARM64 (arm64-v8a, NEON + scalable SVE kernels)."""

import argparse
import os
import shutil
import sys
from pathlib import Path

from build import ROOT, find_cmake, run


def find_ninja(cmake_path: str):
    found = shutil.which("ninja")
    if found:
        return found
    # Visual Studio ships Ninja next to its bundled CMake.
    candidate = Path(cmake_path).parent.parent.parent / "Ninja" / "ninja.exe"
    return str(candidate) if candidate.exists() else None


def find_ndk() -> str:
    for var in ("ANDROID_NDK_HOME", "ANDROID_NDK_ROOT"):
        if os.environ.get(var):
            return os.environ[var]
    sdk = os.environ.get("ANDROID_HOME") or os.environ.get("ANDROID_SDK_ROOT") or \
        str(Path.home() / "AppData" / "Local" / "Android" / "Sdk")
    ndk_dir = Path(sdk) / "ndk"
    if ndk_dir.is_dir():
        versions = sorted((p for p in ndk_dir.iterdir() if p.is_dir()), key=lambda p: p.name)
        if versions:
            return str(versions[-1])
    return ""


def main() -> int:
    parser = argparse.ArgumentParser(description="Build CyTexyr for Android ARM64")
    parser.add_argument("--ndk", default=find_ndk(), help="Android NDK (default: ANDROID_NDK_HOME or newest SDK NDK)")
    parser.add_argument("--api", default="26", help="Android API level (default: 26)")
    parser.add_argument("--config", default="Release", choices=["Debug", "Release"])
    parser.add_argument("--astc", action="store_true", help="Also build the ASTC encoder backend")
    args = parser.parse_args()
    if not args.ndk:
        print("error: specify --ndk or set ANDROID_NDK_HOME", file=sys.stderr)
        return 1

    cmake = find_cmake()
    ninja = find_ninja(cmake)
    build_dir = ROOT / "build" / "android-arm64"
    cmd = [cmake, "-S", ROOT, "-B", build_dir, "-G", "Ninja",
           f"-DCMAKE_TOOLCHAIN_FILE={ROOT / 'cmake' / 'toolchains' / 'android-arm64.cmake'}",
           f"-DANDROID_NDK_HOME={args.ndk}", f"-DANDROID_PLATFORM=android-{args.api}",
           f"-DCMAKE_BUILD_TYPE={args.config}", "-DCYTEXYR_ENABLE_SIMD=ON", "-DCYTEXYR_ENABLE_SVE=ON",
           f"-DCYTEXYR_ENABLE_ASTC={'ON' if args.astc else 'OFF'}",
           "-DCYTEXYR_BUILD_CLI=ON", "-DCYTEXYR_BUILD_TESTS=ON", "-DCYTEXYR_BUILD_EXAMPLES=ON",
           "-DCYTEXYR_BUILD_MEASUREMENTS=ON"]
    if ninja:
        cmd.append(f"-DCMAKE_MAKE_PROGRAM={ninja}")
    run(cmd)
    run([cmake, "--build", build_dir, "--parallel"])
    print(f"[OK] Android ARM64 build complete in {build_dir} (test binaries must run on a device)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
