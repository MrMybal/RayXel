#!/usr/bin/env python3
"""Cross-compiles CySokl for Android (arm64-v8a by default) with the NDK, installs the package and
optionally runs the test executables on a connected device / emulator through adb.

Examples:
    python scripts/build_android.py                       # NDK auto-detected
    python scripts/build_android.py --ndk C:/Android/ndk/27.2.12479018 --api 28
    python scripts/build_android.py --run-tests           # needs `adb devices` to list a device
    python scripts/build_android.py --shared --run-tests --measure
    python scripts/build_android.py --trace --cyinsight-source ../CyInsightLib --run-tests

NDK lookup order: --ndk, ANDROID_NDK_HOME, ANDROID_NDK_ROOT, newest <sdk>/ndk/* (ANDROID_HOME,
ANDROID_SDK_ROOT, or the default SDK location of the host).
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build as cy  # noqa: E402  (scripts/build.py)

ROOT = cy.ROOT
TEST_BINARIES = [
    "cysokl_contracts", "cysokl_cpu_and_hash_regression", "cysokl_types_and_diag_regression",
    "cysokl_containers_regression", "cysokl_foundation_regression", "cysokl_string_regression",
    "cysokl_parse_regression", "cysokl_filesystem_regression", "cysokl_thread_regression",
    "cysokl_no_exceptions_smoke", "cysokl_trace_disabled", "cysokl_shared_state_across_modules",
    "cysokl_trace_integration", "cysokl_example_CpuDetectAndHandles", "cysokl_example_InternedNamesAndUuid",
    "cysokl_example_ZeroAllocContainers", "cysokl_example_CyInsightCapture",
]
REMOTE_DIR = "/data/local/tmp/cysokl"


def default_sdk_dirs() -> list[Path]:
    dirs = [os.environ.get("ANDROID_HOME"), os.environ.get("ANDROID_SDK_ROOT")]
    if os.name == "nt":
        dirs.append(str(Path(os.environ.get("LOCALAPPDATA", "")) / "Android" / "Sdk"))
    elif sys.platform == "darwin":
        dirs.append(str(Path.home() / "Library" / "Android" / "sdk"))
    else:
        dirs.append(str(Path.home() / "Android" / "Sdk"))
    return [Path(d) for d in dirs if d]


def find_ndk(explicit: str | None) -> Path | None:
    for candidate in (explicit, os.environ.get("ANDROID_NDK_HOME"), os.environ.get("ANDROID_NDK_ROOT")):
        if candidate and (Path(candidate) / "build" / "cmake" / "android.toolchain.cmake").exists():
            return Path(candidate)
    for sdk in default_sdk_dirs():
        ndk_root = sdk / "ndk"
        if ndk_root.is_dir():
            versions = sorted((p for p in ndk_root.iterdir() if (p / "build" / "cmake").is_dir()),
                              key=lambda p: [int(x) if x.isdigit() else 0 for x in p.name.split(".")])
            if versions:
                return versions[-1]
    return None


def find_adb(env: dict[str, str]) -> str | None:
    path_key = next((k for k in env if k.upper() == "PATH"), "PATH")
    adb = shutil.which("adb", path=env.get(path_key))
    if adb is None:
        for sdk in default_sdk_dirs():
            candidate = sdk / "platform-tools" / ("adb.exe" if os.name == "nt" else "adb")
            if candidate.exists():
                return str(candidate)
    return adb


def run_on_device(build_dir: Path, env: dict[str, str], serial: str | None, measure: bool, keep: bool) -> int:
    """Pushes the tests (and the shared libraries, if any) to an isolated directory of the device,
    runs them, then removes the directory (unless keep=True)."""
    adb = find_adb(env)
    if adb is None:
        cy.log("adb not found: skipping on-device tests")
        return 0
    base = [adb] + (["-s", serial] if serial else [])
    devices = subprocess.run([adb, "devices"], capture_output=True, text=True, check=False).stdout
    connected = [line.split("	")[0] for line in devices.splitlines() if line.endswith("	device")]
    if not connected:
        cy.log("no Android device/emulator connected: skipping on-device tests")
        return 0
    if serial is None and len(connected) > 1:
        cy.log(f"several devices connected ({', '.join(connected)}): pass --serial")
        return 2
    info = subprocess.run(base + ["shell", "getprop ro.product.model; getprop ro.product.cpu.abi; "
                                           "getprop ro.build.version.release"],
                          capture_output=True, text=True, check=False).stdout.split()
    cy.log("device: " + " / ".join(info))

    names = [n for n in TEST_BINARIES if (build_dir / n).exists()]
    if measure and (build_dir / "cysokl_measurements").exists():
        names.append("cysokl_measurements")
    # CySokl, the test plugin and, in trace builds, the CyInsightLib runtime under _deps/.
    libraries = sorted({p.name: p for p in build_dir.rglob("lib*.so") if p.is_file()}.values())
    subprocess.run(base + ["shell", f"rm -rf {REMOTE_DIR} && mkdir -p {REMOTE_DIR}"], check=True)
    failures = 0
    try:
        for item in [build_dir / n for n in names] + libraries:
            subprocess.run(base + ["push", str(item), f"{REMOTE_DIR}/{item.name}"], check=True, capture_output=True)
        for name in names:
            cy.log(f"--- {name}")
            command = f"cd {REMOTE_DIR} && chmod 755 ./{name} && LD_LIBRARY_PATH={REMOTE_DIR} ./{name}"
            result = subprocess.run(base + ["shell", command], check=False)
            ok = result.returncode == 0
            cy.log(f"{name}: {'ok' if ok else f'FAILED (exit {result.returncode})'}")
            failures += 0 if ok else 1
    finally:
        if not keep:
            subprocess.run(base + ["shell", f"rm -rf {REMOTE_DIR}"], check=False)
            cy.log(f"removed {REMOTE_DIR} from the device")
    cy.log(f"on-device result: {len(names) - failures}/{len(names)} passed")
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Build CySokl for Android")
    parser.add_argument("--ndk", default=None)
    parser.add_argument("--api", default="28")
    parser.add_argument("--abi", default="arm64-v8a", choices=["arm64-v8a", "armeabi-v7a", "x86_64"])
    parser.add_argument("--config", default="Release", choices=["Debug", "Release", "RelWithDebInfo"])
    parser.add_argument("--build-dir", default=None)
    parser.add_argument("--install-prefix", default=None)
    parser.add_argument("--run-tests", action="store_true", help="push and run the tests through adb")
    parser.add_argument("--serial", default=None, help="adb device serial (when several are connected)")
    parser.add_argument("--measure", action="store_true", help="also run cysokl_measurements on the device")
    parser.add_argument("--keep", action="store_true", help=f"keep {REMOTE_DIR} on the device afterwards")
    parser.add_argument("--shared", action="store_true", help="build CySokl as a shared library (libcysokl.so)")
    parser.add_argument("--trace", action="store_true",
                        help="enable CyInsightLib tracing (own build directory; installs only with --install-prefix)")
    parser.add_argument("--cyinsight-source", default=None, help="use a local CyInsightLib checkout with --trace")
    args = parser.parse_args()

    ndk = find_ndk(args.ndk)
    if ndk is None:
        print("error: Android NDK not found (use --ndk or set ANDROID_NDK_HOME)", file=sys.stderr)
        return 2
    cy.log(f"NDK: {ndk}")
    env = cy.build_environment()
    suffix = f"{args.abi}-shared" if args.shared else args.abi
    build_dir = ROOT / (args.build_dir or f"build/android-{suffix}{'-trace' if args.trace else ''}")
    toolchain = ndk / "build" / "cmake" / "android.toolchain.cmake"
    extra = [f"-DCMAKE_TOOLCHAIN_FILE={toolchain}", f"-DANDROID_ABI={args.abi}", f"-DANDROID_PLATFORM=android-{args.api}",
             f"-DCYSOKL_TRACE={'ON' if args.trace else 'OFF'}"]
    if args.cyinsight_source:
        extra.append(f"-DFETCHCONTENT_SOURCE_DIR_CYINSIGHTLIB={Path(args.cyinsight_source).resolve().as_posix()}")
    cy.configure_build(build_dir, args.config, env, tests=True, examples=True, measurements=True,
                       shared=args.shared, extra=extra)
    # The standard prefixes hold the default (trace OFF) packages that the other libraries consume.
    if args.install_prefix or not args.trace:
        prefix = (ROOT / (args.install_prefix or f"build/install-android-{suffix}")).resolve()
        cy.install(build_dir, args.config, prefix, env)
        cy.log(f"installed Android {args.abi} package to {prefix}")
    if args.run_tests:
        return run_on_device(build_dir, env, args.serial, args.measure, args.keep)
    return 0


if __name__ == "__main__":
    sys.exit(main())
