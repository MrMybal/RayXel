#!/usr/bin/env python3
"""Cross-compiles CySkalyr for Android (arm64-v8a by default) with the NDK, installs the package,
checks the kernel object files on the host, builds the consumer project against the installed
package and optionally runs the test executables and that consumer on a connected device /
emulator through adb.

Examples:
    python scripts/build_android.py                       # NDK auto-detected
    python scripts/build_android.py --ndk C:/Android/ndk/27.2.12479018 --api 28
    python scripts/build_android.py --run-tests           # needs `adb devices` to list a device
    python scripts/build_android.py --shared --run-tests --measure

This is the only place where the NEON code paths (inline Float4 layer and NEON batch kernels) are
compiled AND linked by a real ARM64 toolchain; --run-tests is the only place where they run.

CySokl: the Android package installed by CySokl's own build_android.py is used when it exists
(<CySokl>/build/install-android-<abi>[-shared]); otherwise CySokl is built out of tree into
build/deps/ of CySkalyr. Nothing is ever written into the CySokl checkout.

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
    "cyskalyr_contracts", "cyskalyr_scalar_math_regression", "cyskalyr_simd_layer_regression",
    "cyskalyr_linear_algebra_regression", "cyskalyr_rotation_and_matrix_regression",
    "cyskalyr_conventions_regression", "cyskalyr_geometry_regression", "cyskalyr_lwc_regression",
    "cyskalyr_engine_tools_regression",
    "cyskalyr_physics_tools_regression",
    "cyskalyr_migration_tools_regression",
    "cyskalyr_random_and_extras_regression", "cyskalyr_kernel_parity_regression", "cyskalyr_array_math_regression",
    "cyskalyr_register_and_wide_regression",
    "cyskalyr_no_exceptions_smoke",
    "cyskalyr_example_CameraAndCulling", "cyskalyr_example_TransformsAndConventions",
    "cyskalyr_example_DeterministicRandomAndCurves",
]
REMOTE_DIR = "/data/local/tmp/cyskalyr"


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


def android_cysokl(env: dict[str, str], toolchain_args: list[str], abi: str, shared: bool,
                   source: str | None) -> Path:
    """The CySokl Android package to build against: the one CySokl installed, or one built here."""
    source_dir = cy.cysokl_source_dir(source)
    suffix = f"{abi}-shared" if shared else abi
    preinstalled = source_dir / "build" / f"install-android-{suffix}"
    version = cy.installed_package_version(preinstalled) if preinstalled.exists() else None
    if version is not None and version >= cy.REQUIRED_CYSOKL:
        return preinstalled
    variant_dir = ROOT / "build" / "deps" / f"cysokl-android-{suffix}"
    prefix = variant_dir / "prefix"
    cy.log(f"building CySokl (android-{suffix}) out of tree into {variant_dir.relative_to(ROOT)}")
    for stale in (variant_dir / "build", prefix):
        if stale.exists():
            shutil.rmtree(stale)
    cmake = cy.tool("cmake", env)
    cy.run([cmake, "-S", str(source_dir), "-B", str(variant_dir / "build"), "-DCMAKE_BUILD_TYPE=Release",
            "-DCYSOKL_BUILD_TESTS=OFF", "-DCYSOKL_BUILD_EXAMPLES=OFF", "-DCYSOKL_BUILD_MEASUREMENTS=OFF",
            "-DCYSOKL_INSTALL=ON", f"-DCYSOKL_BUILD_SHARED={'ON' if shared else 'OFF'}", *cy.generator_args(env),
            *toolchain_args], env)
    cy.run([cmake, "--build", str(variant_dir / "build"), "--config", "Release", "--parallel"], env)
    cy.run([cmake, "--install", str(variant_dir / "build"), "--config", "Release", "--prefix", str(prefix)], env)
    return prefix


def build_consumer(staging: Path, cysokl_config_dir: Path, toolchain_args: list[str], env: dict[str, str],
                   suffix: str) -> Path:
    """Cross-compiles tests/consumer against the INSTALLED package, as another library does: only
    the files of the prefix are used, never the build tree."""
    consumer_build = ROOT / "build" / f"android-{suffix}-consumer"
    if consumer_build.exists():
        shutil.rmtree(consumer_build)
    package_dir = next(staging.rglob("CySkalyrConfig.cmake")).parent
    # The manual's licence notices (share/doc/.../CySokl-MIT.txt) name CySokl; they are not a copy.
    copied = [p for p in staging.rglob("*cysokl*") if p.relative_to(staging).parts[:2] != ("share", "doc")]
    assert not copied, f"CySokl must not be copied into the CySkalyr package: {copied}"
    cmake = cy.tool("cmake", env)
    # The NDK toolchain restricts find_package to the sysroot: both packages are named directly.
    cy.run([cmake, "-S", str(ROOT / "tests" / "consumer"), "-B", str(consumer_build), "-DCMAKE_BUILD_TYPE=Release",
            *cy.generator_args(env), *toolchain_args, f"-DCySkalyr_DIR={package_dir.as_posix()}",
            f"-DCySokl_DIR={cysokl_config_dir.as_posix()}"], env)
    cy.run([cmake, "--build", str(consumer_build), "--config", "Release"], env)
    return consumer_build / "cyskalyr_consumer"


def run_on_device(build_dir: Path, cysokl: Path, env: dict[str, str], serial: str | None, measure: bool,
                  keep: bool, consumer: Path, staging: Path, shared: bool) -> int:
    """Pushes the tests (and the shared libraries, if any) to an isolated directory of the device,
    runs them, then the consumer of the installed package with the libraries of the prefix, and
    removes the directory (unless keep=True)."""
    adb = find_adb(env)
    if adb is None:
        cy.log("adb not found: on-device tests NOT run")
        return 0
    base = [adb] + (["-s", serial] if serial else [])
    devices = subprocess.run([adb, "devices"], capture_output=True, text=True, check=False).stdout
    connected = [line.split("\t")[0] for line in devices.splitlines() if line.endswith("\tdevice")]
    if not connected:
        cy.log("no Android device/emulator connected: on-device tests NOT run")
        return 0
    if serial is None and len(connected) > 1:
        cy.log(f"several devices connected ({', '.join(connected)}): pass --serial")
        return 2
    info = subprocess.run(base + ["shell", "getprop ro.product.model; getprop ro.product.cpu.abi; "
                                           "getprop ro.build.version.release"],
                          capture_output=True, text=True, check=False).stdout.split()
    cy.log("device: " + " / ".join(info))

    names = [n for n in TEST_BINARIES if (build_dir / n).exists()]
    if measure and (build_dir / "cyskalyr_measurements").exists():
        names.append("cyskalyr_measurements")
    libraries = sorted(p for p in [*build_dir.glob("lib*.so"), *cysokl.rglob("lib*.so")] if p.is_file())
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
        # The consumer runs in its own directory, beside the libraries of the PREFIX (not of the build tree).
        remote = f"{REMOTE_DIR}/consumer"
        subprocess.run(base + ["shell", f"mkdir -p {remote}"], check=True)
        installed = sorted(p for p in [*staging.rglob("lib*.so"), *cysokl.rglob("lib*.so")] if p.is_file())
        for item in [consumer, *installed]:
            subprocess.run(base + ["push", str(item), f"{remote}/{item.name}"], check=True, capture_output=True)
        names.append(consumer.name)
        cy.log(f"--- {consumer.name} (installed package)")
        flavour = "--expect-shared" if shared else "--expect-static"
        command = f"cd {remote} && chmod 755 ./{consumer.name} && LD_LIBRARY_PATH={remote} ./{consumer.name} {flavour}"
        result = subprocess.run(base + ["shell", command], check=False)
        ok = result.returncode == 0
        cy.log(f"{consumer.name}: {'ok' if ok else f'FAILED (exit {result.returncode})'}")
        failures += 0 if ok else 1
    finally:
        if not keep:
            subprocess.run(base + ["shell", f"rm -rf {REMOTE_DIR}"], check=False)
            cy.log(f"removed {REMOTE_DIR} from the device")
    cy.log(f"on-device result: {len(names) - failures}/{len(names)} passed")
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Build CySkalyr for Android")
    parser.add_argument("--ndk", default=None)
    parser.add_argument("--api", default="28")
    parser.add_argument("--abi", default="arm64-v8a", choices=["arm64-v8a", "x86_64"])
    parser.add_argument("--config", default="Release", choices=["Debug", "Release", "RelWithDebInfo"])
    parser.add_argument("--build-dir", default=None)
    parser.add_argument("--install-prefix", default=None)
    parser.add_argument("--cysokl-source", default=None, help="CySokl checkout (default: ../CySokl)")
    parser.add_argument("--run-tests", action="store_true", help="push and run the tests through adb")
    parser.add_argument("--serial", default=None, help="adb device serial (when several are connected)")
    parser.add_argument("--measure", action="store_true", help="also run cyskalyr_measurements on the device")
    parser.add_argument("--keep", action="store_true", help=f"keep {REMOTE_DIR} on the device afterwards")
    parser.add_argument("--shared", action="store_true", help="build CySkalyr and CySokl as shared libraries")
    parser.add_argument("--no-publish", action="store_true",
                        help="check the package in build/staging/ and leave the official prefix alone")
    parser.add_argument("--publish-only", action="store_true",
                        help="publish the package checked by an earlier --run-tests run (same sources)")
    args = parser.parse_args()
    if args.publish_only:
        name = f"{args.abi}-shared" if args.shared else args.abi
        official = (ROOT / (args.install_prefix or f"build/install-android-{name}")).resolve()
        cy.publish_validated(cy.staging_prefix(official), official)
        return 0

    ndk = find_ndk(args.ndk)
    if ndk is None:
        print("error: Android NDK not found (use --ndk or set ANDROID_NDK_HOME)", file=sys.stderr)
        return 2
    cy.log(f"NDK: {ndk}")
    env = cy.build_environment()
    suffix = f"{args.abi}-shared" if args.shared else args.abi
    build_dir = ROOT / (args.build_dir or f"build/android-{suffix}")
    prefix = (ROOT / (args.install_prefix or f"build/install-android-{suffix}")).resolve()
    toolchain = ndk / "build" / "cmake" / "android.toolchain.cmake"
    toolchain_args = [f"-DCMAKE_TOOLCHAIN_FILE={toolchain.as_posix()}", f"-DANDROID_ABI={args.abi}",
                      f"-DANDROID_PLATFORM=android-{args.api}"]
    cysokl = android_cysokl(env, toolchain_args, args.abi, args.shared, args.cysokl_source)
    cy.log(f"CySokl package: {cysokl}")
    # The NDK toolchain restricts find_package to the sysroot: point at the package directly.
    config_dir = next(cysokl.rglob("CySoklConfig.cmake")).parent
    cy.configure_build(build_dir, args.config, env, cysokl=cysokl, tests=True,
                       examples=(ROOT / "examples").is_dir(),
                       measurements=(ROOT / "tests" / "Measurements.cpp").exists(), shared=args.shared,
                       extra=[*toolchain_args, f"-DCySokl_DIR={config_dir.as_posix()}"])
    # Host-side checks of the cross-compiled objects: exported symbols and machine code of the kernels.
    cy.run([cy.tool("ctest", env), "--test-dir", str(build_dir), "-C", args.config, "--output-on-failure",
            "-R", "cyskalyr_kernel_symbols|cyskalyr_header_hygiene"], env)
    # Installed aside first: the official prefix is replaced file by file, and only once the
    # device has passed the tests when they were asked for (other projects build against it).
    staging = cy.staging_prefix(prefix)
    cy.clear_validated(staging)
    if staging.exists():
        shutil.rmtree(staging)
    cy.install(build_dir, args.config, staging, env)
    consumer = build_consumer(staging, config_dir, toolchain_args, env, suffix)
    if args.run_tests:
        result = run_on_device(build_dir, cysokl, env, args.serial, args.measure, args.keep, consumer, staging,
                               args.shared)
        if result != 0:
            cy.log(f"on-device tests failed: {prefix} is left as it was")
            return result
        cy.mark_validated(staging)
    else:
        cy.log("on-device tests NOT run (pass --run-tests with a device connected)")
    if args.no_publish:
        cy.log(f"package checked in {staging}; --publish-only makes it the official prefix")
        return 0
    cy.publish_prefix(staging, prefix)
    cy.log(f"installed Android {args.abi} package to {prefix}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
