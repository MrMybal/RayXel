#!/usr/bin/env python3
"""Full CySkalyr validation: static policy checks, the build/test matrix available on this host
(sanitizers included), an install + out-of-tree find_package() consumer check in static and in
shared flavour, and a quick measurement run.

    python scripts/validate.py                 # everything available on this host
    python scripts/validate.py --quick         # policy + one Release config + install check
    python scripts/validate.py --wsl           # (Windows) also run the Linux matrix inside WSL
    python scripts/validate.py --only msvc     # only the configurations whose name contains "msvc"

Exit code 0 only if every step passed. Zero network access. CySokl is never modified: the
variants that its installed prefixes do not provide are built in build/deps/ of this repository
(see scripts/build.py).

The official prefixes (build/install, build/install-shared, and their -linux twins) are what the
other Cyngine libraries build against, possibly while this script runs. The packages are therefore
installed and checked in build/staging/, and they replace the official prefixes only at the end,
file by file, when every step has passed.

    python scripts/validate.py --wsl --no-publish     # check everything, leave the prefixes alone
    python scripts/validate.py --wsl --publish-only   # later: publish what that run checked
                                                      # (refused if the sources changed since)
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build as cy  # noqa: E402  (scripts/build.py)

ROOT = cy.ROOT
DEFAULT_WSL_DISTRO = "Ubuntu-24.04"

FORBIDDEN_BUILD_PATTERNS = [
    (re.compile(r"-march=native|-mtune=native"), "-march=native"),
    (re.compile(r"-ffast-math|-Ofast|/fp:fast"), "fast-math"),
    (re.compile(r"\bFetchContent\b|\bExternalProject_Add\b|file\s*\(\s*DOWNLOAD", re.IGNORECASE), "network download"),
]
OS_INCLUDES = re.compile(
    r'#\s*include\s*[<"](windows\.h|winnt\.h|windef\.h|winbase\.h|cpuid\.h|unistd\.h|'
    r'pthread\.h|dlfcn\.h|fcntl\.h|sched\.h|sys/[a-z_]+\.h|mach/[a-z_]+\.h)[>"]')
INTRINSIC_INCLUDES = re.compile(r'#\s*include\s*[<"](intrin\.h|[a-z0-9]+intrin\.h|arm_neon\.h|arm64_neon\.h|arm_sve\.h)[>"]')
CY_MACRO_DEFINITION = re.compile(r"^\s*#\s*(define|undef)\s+(CY_[A-Z0-9_]+|CYSOKL_[A-Z0-9_]+)\b")
# Intrinsics are confined to the public SIMD layer and to the per-ISA kernel translation units.
INTRINSIC_DIRS = ("include/cyskalyr/simd/", "src/kernels/")


class Report:
    def __init__(self) -> None:
        self.rows: list[tuple[str, bool, float, str]] = []

    def step(self, name: str, fn) -> bool:
        cy.log(f"=== {name}")
        start = time.monotonic()
        try:
            fn()
            ok, detail = True, ""
        except subprocess.CalledProcessError as exc:
            ok, detail = False, f"command failed ({exc.returncode})"
        except SystemExit as exc:
            ok, detail = False, str(exc)
        except AssertionError as exc:
            ok, detail = False, str(exc)
        self.rows.append((name, ok, time.monotonic() - start, detail))
        return ok

    def passed(self) -> bool:
        return all(ok for _, ok, _, _ in self.rows)

    def print(self) -> bool:
        print("\n" + "=" * 78)
        for name, ok, seconds, detail in self.rows:
            print(f"  {'PASS' if ok else 'FAIL'}  {name:<52} {seconds:7.1f}s  {detail}")
        print("=" * 78)
        all_ok = self.passed()
        print("VALIDATION " + ("PASSED" if all_ok else "FAILED"))
        return all_ok


# ---------------------------------------------------------------------------------------------------
# Static policy checks
# ---------------------------------------------------------------------------------------------------
def check_policies() -> None:
    problems: list[str] = []
    build_files = [ROOT / "CMakeLists.txt", ROOT / "CMakePresets.json", *sorted((ROOT / "cmake").rglob("*.cmake*"))]
    for path in build_files:
        text = path.read_text(encoding="utf-8")
        for regex, label in FORBIDDEN_BUILD_PATTERNS:
            # This resolver is explicitly opt-in and returns before finding/fetching an SDK in OFF mode.
            if label == "network download" and path == ROOT / "cmake/CySkalyrTrace.cmake":
                continue
            for line_no, line in enumerate(text.splitlines(), 1):
                stripped = line.strip()
                if stripped.startswith("#") or "MATCHES" in line or "message(" in line:
                    continue  # comments and the guard that rejects these flags
                if regex.search(line):
                    problems.append(f"{path.relative_to(ROOT)}:{line_no}: {label}: {stripped}")

    sources = [*sorted((ROOT / "include").rglob("*.h")), *sorted((ROOT / "src").rglob("*.*"))]
    for path in sources:
        relative = path.relative_to(ROOT).as_posix()
        public = relative.startswith("include/")
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if public and OS_INCLUDES.search(line):
                problems.append(f"{relative}:{line_no}: OS header in public API: {line.strip()}")
            if INTRINSIC_INCLUDES.search(line) and not relative.startswith(INTRINSIC_DIRS):
                problems.append(f"{relative}:{line_no}: intrinsics outside the SIMD layer: {line.strip()}")
            match = CY_MACRO_DEFINITION.match(line)
            if match:
                problems.append(f"{relative}:{line_no}: CySokl macro {match.group(2)} must not be (re)defined")

    manifest = json.loads((ROOT / "third_party" / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("dependencies"):
        problems.append("third_party/manifest.json lists dependencies")
    if problems:
        raise AssertionError("; ".join(problems))
    cy.log("policies OK: no OS header in include/, intrinsics confined to the SIMD layer, no CY_* macro "
           "redefined, no -march=native, no fast-math; optional tracing is isolated from default builds")


def check_generated_files(env: dict[str, str]) -> None:
    """The generated tables must match their generators (skipped when mpmath is not installed)."""
    probe = subprocess.run([sys.executable, "-c", "import mpmath"], capture_output=True, check=False)
    if probe.returncode != 0:
        cy.log("mpmath not installed: generated tables not re-checked on this host")
        return
    cy.run([sys.executable, str(ROOT / "scripts" / "gen_math_tables.py"), "--check"], env)
    cy.run([sys.executable, str(ROOT / "scripts" / "gen_math_reference.py"), "--check"], env)


# ---------------------------------------------------------------------------------------------------
# Matrix
# ---------------------------------------------------------------------------------------------------
def host_matrix(env: dict[str, str]) -> list[dict]:
    m: list[dict] = []
    if platform.system() == "Windows":
        m += [dict(name="msvc-debug", config="Debug", compiler="cl"),
              dict(name="msvc-release", config="Release", compiler="cl", measurements=True),
              dict(name="msvc-asan", config="Debug", compiler="cl", asan=True),
              dict(name="msvc-shared-debug", config="Debug", compiler="cl", shared=True),
              # The scalar fallback of the inline SIMD layer, on a machine that has SSE2.
              dict(name="msvc-release-scalar", config="Release", compiler="cl", force_scalar=True)]
        if cy.has_tool("clang-cl", env):
            m += [dict(name="clangcl-release", config="Release", compiler="clang-cl"),
                  dict(name="clangcl-asan-ubsan", config="RelWithDebInfo", compiler="clang-cl", asan=True),
                  dict(name="clangcl-shared-asan-ubsan", config="RelWithDebInfo", compiler="clang-cl", asan=True,
                       shared=True)]
    else:
        cxx = "g++" if cy.has_tool("g++", env) else "c++"
        m += [dict(name=f"{cxx}-debug", config="Debug", compiler=cxx),
              dict(name=f"{cxx}-release", config="Release", compiler=cxx, measurements=True),
              dict(name=f"{cxx}-asan-ubsan", config="Debug", compiler=cxx, asan=True),
              dict(name=f"{cxx}-tsan", config="RelWithDebInfo", compiler=cxx, tsan=True),
              dict(name=f"{cxx}-shared-asan-ubsan", config="Debug", compiler=cxx, asan=True, shared=True),
              dict(name=f"{cxx}-shared-tsan", config="RelWithDebInfo", compiler=cxx, tsan=True, shared=True),
              dict(name=f"{cxx}-release-scalar", config="Release", compiler=cxx, force_scalar=True)]
        if cy.has_tool("clang++", env) and cxx != "clang++" and platform.system() == "Linux":
            m += [dict(name="clang-release", config="Release", compiler="clang++"),
                  dict(name="clang-asan-ubsan", config="Debug", compiler="clang++", asan=True)]
    return m


def cysokl_for(cfg: dict, env: dict[str, str]) -> Path:
    return cy.cysokl_prefix(env, config=cfg["config"], compiler=cfg.get("compiler"), shared=cfg.get("shared", False),
                            asan=cfg.get("asan", False), tsan=cfg.get("tsan", False))


def run_config(cfg: dict, env: dict[str, str]) -> None:
    build_dir = ROOT / "build" / "validate" / cfg["name"]
    has_measurements = cfg.get("measurements", False) and (ROOT / "tests" / "Measurements.cpp").exists()
    has_examples = (ROOT / "examples").is_dir()
    cy.configure_build(build_dir, cfg["config"], env, cysokl=cysokl_for(cfg, env), compiler=cfg.get("compiler"),
                       examples=has_examples, measurements=has_measurements, asan=cfg.get("asan", False),
                       tsan=cfg.get("tsan", False), shared=cfg.get("shared", False),
                       force_scalar=cfg.get("force_scalar", False))
    cy.run_tests(build_dir, cfg["config"], env)
    if has_measurements:
        exe = build_dir / ("cyskalyr_measurements.exe" if platform.system() == "Windows" else "cyskalyr_measurements")
        cy.run([str(exe), "--quick"], env)


def cpu_runs_avx2_fma() -> bool:
    """True when this machine runs code built for x86-64-v3 (AVX2 + FMA)."""
    if platform.machine().lower() not in ("amd64", "x86_64"):
        return False
    if platform.system() == "Windows":
        import ctypes
        return bool(ctypes.windll.kernel32.IsProcessorFeaturePresent(40))  # PF_AVX2_INSTRUCTIONS_AVAILABLE
    if platform.system() == "Linux":
        flags = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").split()
        return "avx2" in flags and "fma" in flags
    return False


def consume_with_every_compiler(env: dict[str, str], prefix: Path, cysokl: Path) -> None:
    """The no-contraction option of the package is spelled for the CONSUMER's compiler driver:
    configures the consumer with each compiler of this host, checks the option in its compile
    command, and, where the CPU allows, builds it for AVX2 + FMA and runs it (its
    floatEnvironmentIsStrict() check fails if the option was lost)."""
    host = platform.system().lower()
    if host == "windows":
        compilers = {"cl": None, "clang-cl": "/clang:-ffp-contract=off", "clang++": "-ffp-contract=off"}
        fma_flags = {"cl": "/arch:AVX2", "clang-cl": "/arch:AVX2", "clang++": "-march=x86-64-v3"}
    else:
        compilers = {"g++": "-ffp-contract=off", "clang++": "-ffp-contract=off"}
        fma_flags = {"g++": "-march=x86-64-v3", "clang++": "-march=x86-64-v3"}
    run_fma = cpu_runs_avx2_fma()
    cmake = cy.tool("cmake", env)
    for compiler, expected in compilers.items():
        if not cy.has_tool(compiler, env):
            continue
        build_dir = ROOT / "build" / "validate" / f"consumer-{compiler.replace('+', 'x')}-{host}"
        if build_dir.exists():
            shutil.rmtree(build_dir)
        cmd = [cmake, "-S", str(ROOT / "tests" / "consumer"), "-B", str(build_dir),
               f"-DCMAKE_PREFIX_PATH={prefix.as_posix()};{cysokl.as_posix()}", "-DCMAKE_BUILD_TYPE=Release",
               f"-DCMAKE_CXX_COMPILER={compiler}", "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON", *cy.generator_args(env)]
        if run_fma:
            cmd.append(f"-DCMAKE_CXX_FLAGS={fma_flags[compiler]}")
        cy.run(cmd, env)
        commands = json.loads((build_dir / "compile_commands.json").read_text(encoding="utf-8"))
        line = next(c["command"] for c in commands if c["file"].endswith("main.cpp"))
        found = [flag for flag in ("/clang:-ffp-contract=off", "-ffp-contract=off")
                 if re.search(r"(^|\s)" + re.escape(flag) + r"(\s|$)", line)]
        assert found == ([expected] if expected else []), \
            f"{compiler}: expected {expected or 'no -ffp-contract option'}, compile command has {found}:\n{line}"
        if run_fma:
            cy.run([cmake, "--build", str(build_dir), "--config", "Release"], env)
            exe = next(p for p in build_dir.rglob("cyskalyr_consumer*") if p.suffix in ("", ".exe") and p.is_file())
            cy.run([str(exe), "--expect-static"], env)
        cy.log(f"consumer built by {compiler}: {expected or 'no option'}" + (" (AVX2 + FMA, run)" if run_fma else ""))


def install_and_consume(env: dict[str, str], prefix: Path, shared: bool = False) -> None:
    """Installs the package into `prefix` (a staging directory, emptied first) and builds the
    consumer project against it."""
    kind = "shared" if shared else "static"
    host = platform.system().lower()
    build_dir = ROOT / "build" / "validate" / f"install-release-{kind}-{host}"
    cy.clear_validated(prefix)
    if prefix.exists():
        shutil.rmtree(prefix)
    cysokl = cy.cysokl_prefix(env, config="Release", shared=shared)
    cy.configure_build(build_dir, "Release", env, cysokl=cysokl, tests=False, examples=False, shared=shared)
    cy.install(build_dir, "Release", prefix, env)
    config = next(prefix.rglob("CySkalyrConfig.cmake"), None)
    assert config is not None, "CySkalyrConfig.cmake not installed"
    assert (prefix / "include" / "cyskalyr" / "CySkalyr.h").exists(), "headers not installed"
    assert not list((prefix / "include").rglob("*.cpp")), "sources leaked into the install tree"
    # The manual's licence notices (share/doc/.../CySokl-MIT.txt) name CySokl; they are not a copy.
    copied = [p for p in prefix.rglob("cysokl*") if p.relative_to(prefix).parts[:2] != ("share", "doc")]
    assert not copied, f"CySokl must not be copied into the CySkalyr package: {copied}"
    if shared:
        libs = [p for p in prefix.rglob("*")
                if p.is_file() and re.search(r"cyskalyr\w*\.(dll|so(\.[0-9]+)*|dylib)$", p.name)]
        assert libs, "shared library not installed"
        cy.log("shared library installed: " + ", ".join(str(p.relative_to(prefix)) for p in libs))
        if platform.system() == "Linux":
            # The library finds its own dependencies (CySokl), without the help of an executable.
            for lib in libs:
                listing = subprocess.run(["ldd", str(lib)], env=env, check=True, capture_output=True, text=True).stdout
                assert "not found" not in listing, f"{lib.name} does not find its dependencies:\n{listing}"
    consumer_build = ROOT / "build" / "validate" / f"consumer-{kind}-{host}"
    if consumer_build.exists():
        shutil.rmtree(consumer_build)
    cmake = cy.tool("cmake", env)
    # The consumer only names CySkalyr; CySokl is found through the package's find_dependency().
    cmd = [cmake, "-S", str(ROOT / "tests" / "consumer"), "-B", str(consumer_build),
           f"-DCMAKE_PREFIX_PATH={prefix.as_posix()};{cysokl.as_posix()}", "-DCMAKE_BUILD_TYPE=Release",
           *cy.generator_args(env)]
    cy.run(cmd, env)
    cy.run([cmake, "--build", str(consumer_build), "--config", "Release"], env)
    exe = next(p for p in consumer_build.rglob("cyskalyr_consumer*") if p.suffix in ("", ".exe") and p.is_file())
    run_env = dict(env)
    if shared and platform.system() == "Windows":  # the DLLs live in <prefix>/bin
        key = cy.path_key(run_env)
        run_env[key] = os.pathsep.join([str(prefix / "bin"), str(cysokl / "bin"), run_env.get(key, "")])
    cy.run([str(exe), "--expect-shared" if shared else "--expect-static"], run_env)
    if not shared:
        consume_with_every_compiler(env, prefix, cysokl)
    cy.log(f"installed package OK: {config.parent}")


def windows_arm64_syntax_check(env: dict[str, str]) -> None:
    """Compiles every source for aarch64-pc-windows-msvc in syntax-only mode (clang-cl): covers the
    Windows ARM64 / NEON code paths without needing the ARM64 MSVC libraries."""
    clang_cl = cy.tool("clang-cl", env)
    cysokl_include = cy.cysokl_prefix(env, config="Release") / "include"
    x86_kernels = {"KernelsSse2.cpp", "KernelsSse42.cpp", "KernelsAvx2.cpp", "KernelsAvx512.cpp",
                   "KernelsAvx2Fma.cpp", "KernelsAvx512Fma.cpp"}
    sources = sorted(s for s in [*(ROOT / "src").rglob("*.cpp"), *(ROOT / "tests").glob("*.cpp"),
                                 *(ROOT / "examples").glob("*.cpp")] if s.name not in x86_kernels)
    failures = []
    for source in sources:
        cmd = [clang_cl, "--target=aarch64-pc-windows-msvc", "/std:c++20", "/EHsc", "/W4", "/WX",
               "-Wconversion", "-Wsign-conversion", "-Wshadow", "/clang:-ffp-contract=off", "/Zs",
               f"/I{ROOT / 'include'}", f"/I{ROOT / 'tests'}", f"/I{cysokl_include}", str(source)]
        if "NoExceptions" in source.name or source.is_relative_to(ROOT / "src"):
            cmd[cmd.index("/EHsc")] = "/EHs-c-"
            cmd += ["/GR-", "/clang:-fno-rtti", "/D_HAS_EXCEPTIONS=0", "/DCYSKALYR_KERNELS_NEON=1"]
        result = subprocess.run(cmd, cwd=str(ROOT), env=env, check=False)
        if result.returncode != 0:
            failures.append(source.name)
    if failures:
        raise AssertionError("Windows ARM64 syntax check failed: " + ", ".join(failures))
    cy.log(f"Windows ARM64 syntax check OK ({len(sources)} files)")


def run_wsl(args: argparse.Namespace, publishing: str) -> None:
    """`publishing`: "" (publish when everything passes), "--no-publish" or "--publish-only"."""
    wsl = shutil.which("wsl") or shutil.which("wsl.exe")
    if wsl is None:
        raise SystemExit("WSL not available")
    cmd = [wsl, "-d", args.wsl_distro, "--cd", str(ROOT), "--", "python3", "scripts/validate.py",
           "--install-prefix", "build/install-linux"]
    if publishing:
        cmd.append(publishing)
    if args.quick:
        cmd.append("--quick")
    if args.only:
        cmd += ["--only", args.only]
    cy.run(cmd, dict(os.environ))


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate CySkalyr")
    parser.add_argument("--quick", action="store_true", help="policies + one Release config + install")
    parser.add_argument("--only", default=None, help="run only the matrix configurations whose name contains this")
    parser.add_argument("--no-install", action="store_true", help="skip the install/consumer step")
    parser.add_argument("--install-prefix", default="build/install", help="install prefix (default build/install)")
    parser.add_argument("--no-publish", action="store_true",
                        help="check the packages in build/staging/ and leave the official prefixes alone")
    parser.add_argument("--publish-only", action="store_true",
                        help="publish the packages checked by an earlier run (same sources), and nothing else")
    parser.add_argument("--wsl", action="store_true", help="Windows: also run the Linux matrix in WSL")
    parser.add_argument("--wsl-distro", default=DEFAULT_WSL_DISTRO)
    args = parser.parse_args()

    if args.publish_only:
        prefix = (ROOT / args.install_prefix).resolve()
        for official in (prefix, prefix.with_name(prefix.name + "-shared")):
            cy.publish_validated(cy.staging_prefix(official), official)
        if args.wsl and platform.system() == "Windows":
            run_wsl(args, "--publish-only")
        return 0

    env = cy.build_environment()
    report = Report()
    report.step("policies (headers, flags, macros, dependencies)", check_policies)
    report.step("generated tables are up to date", lambda: check_generated_files(env))
    matrix = host_matrix(env)
    if args.quick:
        matrix = [c for c in matrix if c["config"] == "Release"][:1]
    if args.only:
        matrix = [c for c in matrix if args.only in c["name"]]
    for cfg in matrix:
        report.step(f"build+test {cfg['name']}", lambda c=cfg: run_config(c, env))
    pending: list[tuple[Path, Path]] = []  # (staging, official)
    if not args.no_install:
        prefix = (ROOT / args.install_prefix).resolve()
        shared_prefix = prefix.with_name(prefix.name + "-shared")
        for official, shared in ((prefix, False), (shared_prefix, True)):
            staging = cy.staging_prefix(official)
            pending.append((staging, official))
            report.step(f"install {'shared ' if shared else ''}({official.name}) + find_package consumer",
                        lambda s=staging, sh=shared: install_and_consume(env, s, shared=sh))
    if platform.system() == "Windows" and cy.has_tool("clang-cl", env) and not args.quick and not args.only:
        report.step("Windows ARM64 syntax check (clang-cl, all sources)", lambda: windows_arm64_syntax_check(env))
    if args.wsl and platform.system() == "Windows":
        # The Linux run publishes its own prefixes, unless something already failed here.
        publish_linux = report.passed() and not args.no_publish
        report.step(f"WSL Linux matrix ({args.wsl_distro})",
                    lambda: run_wsl(args, "" if publish_linux else "--no-publish"))
    complete = not args.quick and not args.only
    if pending and report.passed() and complete:
        for staging, _ in pending:
            cy.mark_validated(staging)
        if not args.no_publish:
            report.step("publish the validated packages",
                        lambda: [cy.publish_prefix(staging, official) for staging, official in pending])
        else:
            cy.log("packages checked in build/staging/; --publish-only makes them the official prefixes")
    elif pending:
        cy.log("partial or failed run: the official prefixes are left as they were")
    return 0 if report.print() else 1


if __name__ == "__main__":
    sys.exit(main())
