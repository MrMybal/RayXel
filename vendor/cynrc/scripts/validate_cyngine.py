#!/usr/bin/env python3
"""Build and test CyNRC the way Cyngine compiles it: the engine's pinned Clang 23.1.7, CMake 4.5.1,
Ninja 1.13.2 and slangc 2026.23.1, its toolchain file, its compiler options (CYNRC_CYNGINE_STRICT,
which also sets CYNNL_CYNGINE_STRICT) and its four build tiers (Debug, Development, Test, Shipping).
See docs/BuildManifest.md.

    python scripts/validate_cyngine.py                          # the four tiers on this host
    python scripts/validate_cyngine.py --wsl                    # (Windows) also on Linux, in WSL
    python scripts/validate_cyngine.py --tiers Test Shipping
    python scripts/validate_cyngine.py --no-embed               # CYNRC_EMBED_SPIRV=OFF: programs from files
    python scripts/validate_cyngine.py --cpu-only               # no Vulkan: cynrc_core only

Every tier runs the CPU suite and the Vulkan suite twice: as the device allows (CoopVec / CoopMat
when present) and on the forced common path (CYNRC_VK_FORCE_COMMON=1: the context is created with
ExternalVkContext::disableCooperativeVector / disableCooperativeMatrix). The Vulkan suite uses the
first Vulkan device (CYNRC_VK_DEVICE picks another).

CyNNL is taken from the sibling checkout ../CyNNL (CYNNL_DIR), version 0.4.0 or later. The engine must
have been prepared on this machine (Cyngine/Scripts/Setup.ps1): the script uses its toolchain files and
never downloads anything (FETCHCONTENT_FULLY_DISCONNECTED=ON). Exit code 0 only if every step passed.

The first run on a machine compiles the CoopVec pipelines in the driver (several minutes on NVIDIA
with a cold driver cache); later runs hit the driver's cache.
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
    print(f"[cynrc-cyngine] {message}", flush=True)


def run(cmd: list[str], cwd: Path = ROOT, env: dict[str, str] | None = None) -> None:
    log("$ " + " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd), check=True, env=env)


def default_engine() -> Path:
    env = os.environ.get("CYNGINE_ROOT")
    return Path(env) if env else ROOT.parent / "Cyngine"


def toolchain_root(engine: Path) -> Path:
    if platform.system() == "Windows":
        return engine / "Build" / "Toolchains"
    return Path.home() / ".cyngine" / "toolchains"


def host_tools(engine: Path) -> tuple[Path, Path, Path, str]:
    """cmake, ctest, toolchain file, platform name."""
    tools = toolchain_root(engine)
    if platform.system() == "Windows":
        name, exe = "Win64", ".exe"
    elif platform.system() == "Linux":
        name, exe = "Linux64", ""
    else:
        raise SystemExit(f"error: Cyngine builds on Windows and Linux only (this is {platform.system()})")
    bin_dir = tools / "cmake" / CMAKE_VERSION / name / "bin"
    cmake, ctest = bin_dir / f"cmake{exe}", bin_dir / f"ctest{exe}"
    chain = engine / "Engine" / "Intermediate" / "Build" / "CyngineServer" / name / "Development" / "Generated" / \
        f"toolchain-{name}.cmake"
    for path in (cmake, ctest, chain):
        if not path.exists():
            raise SystemExit(f"error: {path} is missing: prepare the engine first (Scripts/Setup.ps1)")
    return cmake, ctest, chain, name


def slangc_path(engine: Path, name: str) -> Path | None:
    """The engine's pinned slangc, when it is installed."""
    exe = "slangc.exe" if name == "Win64" else "slangc"
    path = toolchain_root(engine) / "slang" / SLANG_VERSION / name / "bin" / exe
    return path if path.exists() else None


def build_tier(tier: str, engine: Path, cpu_only: bool, embed: bool) -> Path:
    cmake, _, chain, name = host_tools(engine)
    suffix = "" if embed else "-files"
    build_dir = ROOT / "build" / "cyngine" / f"{name.lower()}-{tier.lower()}{suffix}"
    cmd = [str(cmake), "-S", str(ROOT), "-B", str(build_dir), "-G", "Ninja",
           f"-DCMAKE_TOOLCHAIN_FILE={chain}",
           # The tier decides optimisation and NDEBUG; the build type only names the configuration.
           f"-DCMAKE_BUILD_TYPE={'Debug' if tier == 'Debug' else 'RelWithDebInfo'}",
           "-DCMAKE_CXX_STANDARD=20", "-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreadedDLL",
           "-DFETCHCONTENT_FULLY_DISCONNECTED=ON",
           f"-DCYNNL_DIR={(ROOT.parent / 'CyNNL').as_posix()}",
           "-DCYNRC_BUILD_TESTS=ON", "-DCYNRC_BUILD_BENCHMARKS=ON",
           f"-DCYNRC_ENABLE_VULKAN={'OFF' if cpu_only else 'ON'}",
           f"-DCYNRC_EMBED_SPIRV={'ON' if embed else 'OFF'}",
           f"-DCYNRC_CYNGINE_TIER={tier}"]
    if not cpu_only:
        slangc = slangc_path(engine, name)
        if slangc is None:
            raise SystemExit(f"error: slangc {SLANG_VERSION} is not installed under {toolchain_root(engine)}")
        cmd += [f"-DCYNNL_SLANGC_PATH={slangc.as_posix()}", f"-DCYNNL_SLANG_VERSION={SLANG_VERSION}",
                "-DCYNNL_FETCH_SLANG=OFF"]
    run(cmd)
    run([str(cmake), "--build", str(build_dir), "--parallel"])
    return build_dir


def test_tier(build_dir: Path, engine: Path, force_common: bool) -> None:
    _, ctest, _, _ = host_tools(engine)
    env = dict(os.environ)
    env.pop("CYNRC_VK_FORCE_COMMON", None)
    if force_common:
        env["CYNRC_VK_FORCE_COMMON"] = "1"
    # A cold driver cache compiles the CoopVec pipelines: allow it.
    run([str(ctest), "--test-dir", str(build_dir), "--output-on-failure", "--timeout", "3600"], env=env)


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
    if args.cpu_only:
        cmd.append("--cpu-only")
    if args.no_embed:
        cmd.append("--no-embed")
    run(cmd)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build and test CyNRC under Cyngine's conditions")
    parser.add_argument("--engine", type=Path, default=default_engine(),
                        help="Cyngine checkout (default: $CYNGINE_ROOT or ../Cyngine)")
    parser.add_argument("--tiers", nargs="+", default=TIERS, choices=TIERS)
    parser.add_argument("--cpu-only", action="store_true", help="build without Vulkan (cynrc_core only)")
    parser.add_argument("--no-embed", action="store_true",
                        help="CYNRC_EMBED_SPIRV=OFF: the tests load CyNRC's programs from the build's SPIR-V files")
    parser.add_argument("--wsl", action="store_true", help="Windows: also run the tiers on Linux in WSL")
    args = parser.parse_args()

    rows: list[tuple[str, bool, float]] = []

    def step(label: str, fn) -> bool:
        log(f"=== {label}")
        start = time.monotonic()
        try:
            fn()
            ok = True
        except (subprocess.CalledProcessError, SystemExit) as exc:
            log(f"FAILED: {exc}")
            ok = False
        rows.append((label, ok, time.monotonic() - start))
        return ok

    system = platform.system()
    for tier in args.tiers:
        holder: dict[str, Path] = {}
        built = step(f"{system} {tier}: build",
                     lambda t=tier: holder.setdefault("dir", build_tier(t, args.engine, args.cpu_only,
                                                                         not args.no_embed)))
        if not built:
            continue
        step(f"{system} {tier}: tests", lambda: test_tier(holder["dir"], args.engine, False))
        if not args.cpu_only:
            step(f"{system} {tier}: tests, forced common path", lambda: test_tier(holder["dir"], args.engine, True))
    if args.wsl and system == "Windows":
        step("Linux (WSL), every requested tier", lambda: run_wsl(args))

    print("\n" + "=" * 78)
    for label, ok, seconds in rows:
        print(f"  {'PASS' if ok else 'FAIL'}  {label:<56} {seconds:8.1f}s")
    print("=" * 78)
    all_ok = all(ok for _, ok, _ in rows)
    print("CYNGINE VALIDATION " + ("PASSED" if all_ok else "FAILED"))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
