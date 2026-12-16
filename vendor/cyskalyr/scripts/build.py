#!/usr/bin/env python3
"""Portable build helper for CySkalyr (configure + build + optional test / install).

Examples:
    python scripts/build.py                                   # Release, tests on, run ctest
    python scripts/build.py --config Debug --asan             # Debug + sanitizers
    python scripts/build.py --install-prefix build/install    # also installs CySkalyr::CySkalyr
    python scripts/build.py --shared                          # shared library (needs a shared CySokl)

CySokl (the required dependency) is located automatically:
  1. --cysokl-prefix / CYSOKL_PREFIX: an installed CySokl package, used as is;
  2. otherwise the pre-installed prefixes of the sibling checkout (../CySokl/build/install,
     install-shared, install-linux, install-linux-shared) when they match the configuration;
  3. otherwise (MSVC Debug CRT, sanitizers) a matching CySokl is built from the sibling sources
     (--cysokl-source / CYSOKL_SOURCE_DIR, default ../CySokl) into build/deps/ of THIS repository.
     Nothing is ever written inside the CySokl checkout.

On Windows the Visual Studio developer environment (cl, clang-cl, CMake, Ninja shipped with
VS 2022) is loaded automatically when the compiler is not already on PATH.
The default build has no network access. Explicit --trace may fetch the pinned CyInsightLib
unless a parent target, installed package, or --cyinsight-source is supplied.
"""

from __future__ import annotations

import argparse
import filecmp
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REQUIRED_CYSOKL = (0, 3, 1)
REQUIRED_CYSOKL_TEXT = ".".join(map(str, REQUIRED_CYSOKL))


def log(message: str) -> None:
    print(f"[cyskalyr] {message}", flush=True)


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


def path_key(env: dict[str, str]) -> str:
    return next((k for k in env if k.upper() == "PATH"), "PATH")


def build_environment() -> dict[str, str]:
    """Current environment, extended with the VS x64 developer environment on Windows."""
    env = dict(os.environ)
    if os.name != "nt" or shutil.which("cl", path=env.get(path_key(env))):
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
    key = path_key(env)
    env[key] = os.pathsep.join([str(p) for p in extra if p.exists()] + [env.get(key, "")])
    return env


def has_tool(name: str, env: dict[str, str]) -> bool:
    return shutil.which(name, path=env.get(path_key(env))) is not None


def tool(name: str, env: dict[str, str]) -> str:
    found = shutil.which(name, path=env.get(path_key(env)))
    if not found:
        raise SystemExit(f"error: '{name}' not found (install it or run from a developer prompt)")
    return found


def run(cmd: list[str], env: dict[str, str], cwd: Path = ROOT) -> None:
    log("$ " + " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd), env=env, check=True)


def generator_args(env: dict[str, str]) -> list[str]:
    return ["-G", "Ninja"] if has_tool("ninja", env) else []


# ---------------------------------------------------------------------------------------------------
# CySokl: locate an installed package matching the configuration, or build one in build/deps/
# ---------------------------------------------------------------------------------------------------
def cysokl_source_dir(explicit: str | None = None) -> Path:
    candidate = explicit or os.environ.get("CYSOKL_SOURCE_DIR")
    path = Path(candidate).resolve() if candidate else (ROOT.parent / "CySokl")
    if not (path / "CMakeLists.txt").exists():
        raise SystemExit(f"error: CySokl sources not found at {path} (use --cysokl-source or CYSOKL_SOURCE_DIR)")
    return path


def installed_package_version(prefix: Path) -> tuple[int, ...] | None:
    for version_file in prefix.rglob("CySoklConfigVersion.cmake"):
        for line in version_file.read_text(encoding="utf-8").splitlines():
            if line.startswith('set(PACKAGE_VERSION "'):
                return tuple(int(x) for x in line.split('"')[1].split("."))
    return None


def _host_tag() -> str:
    return {"Windows": "windows", "Linux": "linux", "Darwin": "macos"}.get(platform.system(), platform.system().lower())


def _source_fingerprint(source: Path) -> str:
    digest = hashlib.sha256()
    files = [source / "CMakeLists.txt", *sorted((source / "cmake").rglob("*")),
             *sorted((source / "include").rglob("*.h")),
             *sorted(p for p in (source / "src").rglob("*") if p.suffix in {".cpp", ".h", ".inl"})]
    for path in files:
        if path.is_file():
            digest.update(path.relative_to(source).as_posix().encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def cysokl_prefix(env: dict[str, str], *, config: str, compiler: str | None = None, shared: bool = False,
                  asan: bool = False, tsan: bool = False, explicit_prefix: str | None = None,
                  source: str | None = None) -> Path:
    """Returns the prefix of a CySokl package usable for this configuration (building it if needed)."""
    explicit = explicit_prefix or os.environ.get("CYSOKL_PREFIX")
    if explicit:
        prefix = Path(explicit).resolve()
        version = installed_package_version(prefix)
        if version is None or version < REQUIRED_CYSOKL:
            raise SystemExit(f"error: no CySokl >= {REQUIRED_CYSOKL_TEXT} package in {prefix}")
        return prefix

    source_dir = cysokl_source_dir(source)
    windows = platform.system() == "Windows"
    # The MSVC debug CRT (/MDd) cannot link a release (/MD) static library, and sanitizer builds
    # want an instrumented CySokl: those configurations need their own package.
    debug_crt = windows and config == "Debug"
    if not (debug_crt or asan or tsan):
        name = "install" if windows else f"install-{_host_tag()}"
        preinstalled = source_dir / "build" / (name + ("-shared" if shared else ""))
        version = installed_package_version(preinstalled) if preinstalled.exists() else None
        if version is not None and version >= REQUIRED_CYSOKL:
            return preinstalled

    cysokl_config = config if (debug_crt or asan or tsan) else "Release"
    parts = ["cysokl", _host_tag()]
    if asan or tsan or not windows:
        parts.append((compiler or "default").replace("+", "x"))
    parts.append(cysokl_config.lower())
    parts += [flag for flag, on in (("shared", shared), ("asan", asan), ("tsan", tsan)) if on]
    variant_dir = ROOT / "build" / "deps" / "-".join(parts)
    prefix = variant_dir / "prefix"
    stamp = variant_dir / "fingerprint.txt"
    fingerprint = _source_fingerprint(source_dir)
    if stamp.exists() and stamp.read_text(encoding="utf-8").strip() == fingerprint and installed_package_version(prefix):
        return prefix

    log(f"building CySokl ({'-'.join(parts[1:])}) out of tree into {variant_dir.relative_to(ROOT)}")
    for stale in (variant_dir / "build", prefix):
        if stale.exists():
            shutil.rmtree(stale)
    cmake = tool("cmake", env)
    cmd = [cmake, "-S", str(source_dir), "-B", str(variant_dir / "build"), f"-DCMAKE_BUILD_TYPE={cysokl_config}",
           "-DCYSOKL_BUILD_TESTS=OFF", "-DCYSOKL_BUILD_EXAMPLES=OFF", "-DCYSOKL_BUILD_MEASUREMENTS=OFF",
           "-DCYSOKL_INSTALL=ON", f"-DCYSOKL_BUILD_SHARED={'ON' if shared else 'OFF'}",
           f"-DCYSOKL_SANITIZE_ADDRESS={'ON' if asan else 'OFF'}",
           f"-DCYSOKL_SANITIZE_THREAD={'ON' if tsan else 'OFF'}", *generator_args(env)]
    if compiler:
        cmd.append(f"-DCMAKE_CXX_COMPILER={compiler}")
    run(cmd, env)
    run([cmake, "--build", str(variant_dir / "build"), "--config", cysokl_config, "--parallel"], env)
    run([cmake, "--install", str(variant_dir / "build"), "--config", cysokl_config, "--prefix", str(prefix)], env)
    version = installed_package_version(prefix)
    if version is None or version < REQUIRED_CYSOKL:
        raise SystemExit(f"error: the CySokl sources in {source_dir} are older than "
                         f"{REQUIRED_CYSOKL_TEXT}")
    stamp.write_text(fingerprint + "\n", encoding="utf-8")
    return prefix


# ---------------------------------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------------------------------
def configure_build(build_dir: Path, config: str, env: dict[str, str], *, cysokl: Path, compiler: str | None = None,
                    tests: bool = True, examples: bool = True, measurements: bool = False,
                    asan: bool = False, tsan: bool = False, werror: bool = True, shared: bool = False,
                    force_scalar: bool = False, trace: bool = False, cyinsight_source: str | None = None,
                    cyinsight_prefix: str | None = None, trace_fetch: bool = True, extra: list[str] | None = None) -> None:
    cmake = tool("cmake", env)
    prefixes = [cysokl.as_posix()]
    if cyinsight_prefix:
        prefixes.append(Path(cyinsight_prefix).resolve().as_posix())
    cmd = [cmake, "-S", str(ROOT), "-B", str(build_dir), f"-DCMAKE_BUILD_TYPE={config}",
           f"-DCMAKE_PREFIX_PATH={';'.join(prefixes)}",
           f"-DCYSKALYR_TRACE={'ON' if trace else 'OFF'}",
           f"-DCYSKALYR_TRACE_FETCH={'ON' if trace_fetch else 'OFF'}",
           f"-DCYSKALYR_BUILD_TESTS={'ON' if tests else 'OFF'}",
           f"-DCYSKALYR_BUILD_EXAMPLES={'ON' if examples else 'OFF'}",
           f"-DCYSKALYR_BUILD_MEASUREMENTS={'ON' if measurements else 'OFF'}",
           f"-DCYSKALYR_SANITIZE_ADDRESS={'ON' if asan else 'OFF'}",
           f"-DCYSKALYR_SANITIZE_THREAD={'ON' if tsan else 'OFF'}",
           f"-DCYSKALYR_WARNINGS_AS_ERRORS={'ON' if werror else 'OFF'}",
           f"-DCYSKALYR_BUILD_SHARED={'ON' if shared else 'OFF'}",
           f"-DCYSKALYR_SIMD_FORCE_SCALAR={'ON' if force_scalar else 'OFF'}", *generator_args(env)]
    if compiler:
        cmd.append(f"-DCMAKE_CXX_COMPILER={compiler}")
    if cyinsight_source:
        cmd.append(f"-DFETCHCONTENT_SOURCE_DIR_CYINSIGHTLIB={Path(cyinsight_source).resolve().as_posix()}")
    cmd += extra or []
    run(cmd, env)
    run([cmake, "--build", str(build_dir), "--config", config, "--parallel"], env)


def run_tests(build_dir: Path, config: str, env: dict[str, str]) -> None:
    run([tool("ctest", env), "--test-dir", str(build_dir), "-C", config, "--output-on-failure"], env)


def install(build_dir: Path, config: str, prefix: Path, env: dict[str, str]) -> None:
    run([tool("cmake", env), "--install", str(build_dir), "--config", config, "--prefix", str(prefix)], env)


def staging_prefix(official: Path) -> Path:
    """Where a package is installed and checked before it replaces the official prefix."""
    return ROOT / "build" / "staging" / official.name


def _validated_stamp(staging: Path) -> Path:
    return staging.with_name(staging.name + ".validated")


def clear_validated(staging: Path) -> None:
    _validated_stamp(staging).unlink(missing_ok=True)


def mark_validated(staging: Path) -> None:
    """Records which sources the checked package in `staging` was built from."""
    _validated_stamp(staging).write_text(_source_fingerprint(ROOT), encoding="utf-8")


def publish_validated(staging: Path, official: Path) -> None:
    """Publishes a package that an earlier run checked, if the sources are still the same."""
    stamp = _validated_stamp(staging)
    if not staging.is_dir() or not stamp.exists() or stamp.read_text(encoding="utf-8").strip() != _source_fingerprint(ROOT):
        raise SystemExit(f"error: {staging} was not validated from the current sources: run the validation again")
    publish_prefix(staging, official)


def _retry_while_in_use(action, what: Path, seconds: float = 120.0) -> None:
    """Runs `action`; while another process holds the file open (Windows), waits and tries again."""
    deadline = time.monotonic() + seconds
    while True:
        try:
            action()
            return
        except PermissionError:
            if time.monotonic() >= deadline:
                raise SystemExit(f"error: {what} stays open in another process; the prefix is partly "
                                 f"updated, run the script again to finish")
            time.sleep(0.25)


def _same_entry(source: Path, target: Path) -> bool:
    if source.is_symlink() or target.is_symlink():
        return source.is_symlink() and target.is_symlink() and os.readlink(source) == os.readlink(target)
    return target.is_file() and filecmp.cmp(source, target, shallow=False)


def publish_prefix(staging: Path, official: Path) -> None:
    """Makes `official` the same tree as `staging`, one file at a time.

    Other projects build against the official prefixes while this runs. The directory is therefore
    never removed: each file is replaced in one step (headers first, the package version last), a
    file that a compiler holds open is retried, and a file that does not change is not touched, so
    that its timestamp does not make those projects rebuild."""
    entries = sorted((p.relative_to(staging) for p in staging.rglob("*") if p.is_file() or p.is_symlink()),
                     key=lambda rel: (rel.parts[0] != "include", "cmake" in rel.parts, rel.as_posix()))
    if not entries:
        raise SystemExit(f"error: nothing to publish in {staging}")
    replaced = 0
    for rel in entries:
        source, target = staging / rel, official / rel
        if _same_entry(source, target):
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".publishing")
        if temporary.is_symlink() or temporary.exists():
            _retry_while_in_use(temporary.unlink, temporary)
        if source.is_symlink():
            os.symlink(os.readlink(source), temporary)
        else:
            shutil.copy2(source, temporary)
        _retry_while_in_use(lambda: os.replace(temporary, target), target)
        replaced += 1
    wanted = set(entries)
    removed = 0
    for existing in sorted(official.rglob("*"), reverse=True):
        if existing.is_dir() and not existing.is_symlink():
            if not any(existing.iterdir()):
                existing.rmdir()
        elif existing.relative_to(official) not in wanted:
            _retry_while_in_use(existing.unlink, existing)
            removed += 1
    log(f"published {official}: {replaced} file(s) replaced, {removed} removed, "
        f"{len(entries) - replaced} unchanged")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build CySkalyr")
    parser.add_argument("--build-dir", default=None, help="default: build/<config lowercase>")
    parser.add_argument("--config", default="Release", choices=["Debug", "Release", "RelWithDebInfo"])
    parser.add_argument("--compiler", default=None, help="cl, clang-cl, g++, clang++ ...")
    parser.add_argument("--no-tests", action="store_true")
    parser.add_argument("--measurements", action="store_true")
    parser.add_argument("--asan", action="store_true", help="AddressSanitizer (+UBSan where supported)")
    parser.add_argument("--tsan", action="store_true", help="ThreadSanitizer (Linux/macOS)")
    parser.add_argument("--no-werror", action="store_true")
    parser.add_argument("--shared", action="store_true", help="build CySkalyr (and use CySokl) as shared libraries")
    parser.add_argument("--force-scalar", action="store_true", help="scalar fallback of the inline SIMD layer")
    parser.add_argument("--trace", action="store_true", help="enable optional CyInsightLib tracing")
    parser.add_argument("--cyinsight-source", default=None, help="use a local CyInsightLib checkout with --trace")
    parser.add_argument("--cyinsight-prefix", default=None, help="use an installed shared CyInsightLib package")
    parser.add_argument("--no-trace-fetch", action="store_true", help="require a supplied trace target/package; never fetch")
    parser.add_argument("--install-prefix", default=None)
    parser.add_argument("--cysokl-prefix", default=None, help="installed CySokl package to use as is")
    parser.add_argument("--cysokl-source", default=None, help="CySokl checkout (default: ../CySokl)")
    args = parser.parse_args()

    env = build_environment()
    cysokl = cysokl_prefix(env, config=args.config, compiler=args.compiler, shared=args.shared, asan=args.asan,
                           tsan=args.tsan, explicit_prefix=args.cysokl_prefix, source=args.cysokl_source)
    log(f"CySokl package: {cysokl}")
    build_dir = ROOT / (args.build_dir or f"build/{args.config.lower()}")
    configure_build(build_dir, args.config, env, cysokl=cysokl, compiler=args.compiler, tests=not args.no_tests,
                    measurements=args.measurements, asan=args.asan, tsan=args.tsan, werror=not args.no_werror,
                    shared=args.shared, force_scalar=args.force_scalar, trace=args.trace,
                    cyinsight_source=args.cyinsight_source, cyinsight_prefix=args.cyinsight_prefix,
                    trace_fetch=not args.no_trace_fetch)
    if not args.no_tests:
        run_tests(build_dir, args.config, env)
    if args.install_prefix:
        # Installed aside, then published file by file: the prefix may be in use (see publish_prefix).
        official = (ROOT / args.install_prefix).resolve()
        staging = staging_prefix(official)
        clear_validated(staging)
        if staging.exists():
            shutil.rmtree(staging)
        install(build_dir, args.config, staging, env)
        publish_prefix(staging, official)
    log("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
