#!/usr/bin/env python3
"""Portable build helper for CySokl (configure + build + optional test / install).

Examples:
    python scripts/build.py                                   # Release, tests on, run ctest
    python scripts/build.py --config Debug --asan             # Debug + sanitizers
    python scripts/build.py --install-prefix build/install    # also installs CySokl::CySokl
    python scripts/build.py --shared                          # shared library (DLL / .so / .dylib)

On Windows the Visual Studio developer environment (cl, clang-cl, CMake, Ninja shipped with
VS 2022) is loaded automatically when the compiler is not already on PATH.
Default builds use no network. --trace may fetch the pinned private CyInsightLib SDK;
--cyinsight-source selects an existing local checkout instead.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def log(message: str) -> None:
    print(f"[cysokl] {message}", flush=True)


# ---------------------------------------------------------------------------------------------------
# Toolchain environment
# ---------------------------------------------------------------------------------------------------
def _vswhere() -> Path | None:
    candidate = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / \
        "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    return candidate if candidate.exists() else None


def visual_studio_root() -> Path | None:
    vswhere = _vswhere()
    if vswhere is None:
        return None
    out = subprocess.run(
        [str(vswhere), "-latest", "-products", "*", "-requires",
         "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"],
        capture_output=True, text=True, check=False)
    path = out.stdout.strip().splitlines()
    return Path(path[0]) if path else None


def build_environment() -> dict[str, str]:
    """Current environment, extended with the VS x64 developer environment on Windows."""
    env = dict(os.environ)
    if os.name != "nt" or shutil.which("cl", path=env.get("PATH")):
        return env
    vs = visual_studio_root()
    if vs is None:
        log("warning: Visual Studio not found; relying on the current PATH")
        return env
    vcvars = vs / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
    out = subprocess.run(f'cmd /s /c ""{vcvars}" >nul && set"', capture_output=True, text=True,
                         shell=True, check=True)
    for line in out.stdout.splitlines():
        key, sep, value = line.partition("=")
        if sep:
            env[key] = value
    extra = [
        vs / "Common7" / "IDE" / "CommonExtensions" / "Microsoft" / "CMake" / "CMake" / "bin",
        vs / "Common7" / "IDE" / "CommonExtensions" / "Microsoft" / "CMake" / "Ninja",
        vs / "VC" / "Tools" / "Llvm" / "x64" / "bin",
    ]
    path_key = next((k for k in env if k.upper() == "PATH"), "PATH")
    env[path_key] = os.pathsep.join([str(p) for p in extra if p.exists()] + [env.get(path_key, "")])
    return env


def tool(name: str, env: dict[str, str]) -> str:
    path_key = next((k for k in env if k.upper() == "PATH"), "PATH")
    found = shutil.which(name, path=env.get(path_key))
    if not found:
        raise SystemExit(f"error: '{name}' not found (install it or run from a developer prompt)")
    return found


def run(cmd: list[str], env: dict[str, str], cwd: Path = ROOT) -> None:
    log("$ " + " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd), env=env, check=True)


# ---------------------------------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------------------------------
def configure_build(build_dir: Path, config: str, env: dict[str, str], *, compiler: str | None = None,
                    tests: bool = True, examples: bool = True, measurements: bool = False,
                    asan: bool = False, tsan: bool = False, werror: bool = True, shared: bool = False,
                    extra: list[str] | None = None) -> None:
    cmake = tool("cmake", env)
    cmd = [cmake, "-S", str(ROOT), "-B", str(build_dir), f"-DCMAKE_BUILD_TYPE={config}",
           f"-DCYSOKL_BUILD_TESTS={'ON' if tests else 'OFF'}",
           f"-DCYSOKL_BUILD_EXAMPLES={'ON' if examples else 'OFF'}",
           f"-DCYSOKL_BUILD_MEASUREMENTS={'ON' if measurements else 'OFF'}",
           f"-DCYSOKL_SANITIZE_ADDRESS={'ON' if asan else 'OFF'}",
           f"-DCYSOKL_SANITIZE_THREAD={'ON' if tsan else 'OFF'}",
           f"-DCYSOKL_WARNINGS_AS_ERRORS={'ON' if werror else 'OFF'}",
           f"-DCYSOKL_BUILD_SHARED={'ON' if shared else 'OFF'}"]
    path_key = next((k for k in env if k.upper() == "PATH"), "PATH")
    if shutil.which("ninja", path=env.get(path_key)):
        cmd += ["-G", "Ninja"]
    if compiler:
        cmd.append(f"-DCMAKE_CXX_COMPILER={compiler}")
    cmd += extra or []
    run(cmd, env)
    run([cmake, "--build", str(build_dir), "--config", config, "--parallel"], env)


def run_tests(build_dir: Path, config: str, env: dict[str, str]) -> None:
    run([tool("ctest", env), "--test-dir", str(build_dir), "-C", config, "--output-on-failure"], env)


def install(build_dir: Path, config: str, prefix: Path, env: dict[str, str]) -> None:
    run([tool("cmake", env), "--install", str(build_dir), "--config", config, "--prefix", str(prefix)], env)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build CySokl")
    parser.add_argument("--build-dir", default=None, help="default: build/<config lowercase>")
    parser.add_argument("--config", default="Release", choices=["Debug", "Release", "RelWithDebInfo"])
    parser.add_argument("--compiler", default=None, help="cl, clang-cl, g++, clang++ ...")
    parser.add_argument("--no-tests", action="store_true")
    parser.add_argument("--measurements", action="store_true")
    parser.add_argument("--asan", action="store_true", help="AddressSanitizer (+UBSan where supported)")
    parser.add_argument("--tsan", action="store_true", help="ThreadSanitizer (Linux/macOS)")
    parser.add_argument("--no-werror", action="store_true")
    parser.add_argument("--shared", action="store_true", help="build CySokl as a shared library")
    parser.add_argument("--trace", action="store_true", help="enable optional CyInsightLib tracing (may fetch CyInsightLib v0.1.1 from GitHub)")
    parser.add_argument("--cyinsight-source", default=None, help="use a local CyInsightLib source checkout with --trace")
    parser.add_argument("--install-prefix", default=None)
    args = parser.parse_args()

    env = build_environment()
    build_dir = ROOT / (args.build_dir or f"build/{args.config.lower()}")
    configure_build(build_dir, args.config, env, compiler=args.compiler, tests=not args.no_tests,
                    measurements=args.measurements, asan=args.asan, tsan=args.tsan, werror=not args.no_werror,
                    shared=args.shared,
                    extra=[f"-DCYSOKL_TRACE={'ON' if args.trace else 'OFF'}"] +
                          ([f"-DFETCHCONTENT_SOURCE_DIR_CYINSIGHTLIB={Path(args.cyinsight_source).resolve()}"]
                           if args.cyinsight_source else []))
    if not args.no_tests:
        run_tests(build_dir, args.config, env)
    if args.install_prefix:
        install(build_dir, args.config, (ROOT / args.install_prefix).resolve(), env)
    log("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
