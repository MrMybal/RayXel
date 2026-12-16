#!/usr/bin/env python3
"""Full CySokl validation: static policy checks, the build/test matrix available on this host
(sanitizers included), an install + out-of-tree find_package() consumer check, and a quick
measurement run.

    python scripts/validate.py                 # everything available on this host
    python scripts/validate.py --quick         # policy + one Release config + install check
    python scripts/validate.py --wsl           # (Windows) also run the Linux matrix inside WSL
    python scripts/validate.py --android       # also Android arm64 (NDK), static and shared prefixes,
                                               # tests run on a connected device

Exit code 0 only if every step passed. Zero network access.
"""

from __future__ import annotations

import argparse
import json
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

FORBIDDEN_BUILD_PATTERNS = [
    (re.compile(r"-march=native|-mtune=native"), "-march=native"),
    (re.compile(r"-ffast-math|-Ofast|/fp:fast"), "fast-math"),
    (re.compile(r"\bFetchContent\b|\bExternalProject_Add\b|file\s*\(\s*DOWNLOAD", re.IGNORECASE), "network download"),
]
FORBIDDEN_INCLUDES = re.compile(
    r'#\s*include\s*[<"](windows\.h|winnt\.h|windef\.h|winbase\.h|intrin\.h|immintrin\.h|cpuid\.h|unistd\.h|'
    r'pthread\.h|dlfcn\.h|fcntl\.h|sched\.h|sys/[a-z_]+\.h|mach/[a-z_]+\.h)[>"]')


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

    def print(self) -> bool:
        print("\n" + "=" * 78)
        for name, ok, seconds, detail in self.rows:
            print(f"  {'PASS' if ok else 'FAIL'}  {name:<52} {seconds:7.1f}s  {detail}")
        print("=" * 78)
        all_ok = all(ok for _, ok, _, _ in self.rows)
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
            for line_no, line in enumerate(text.splitlines(), 1):
                stripped = line.strip()
                if stripped.startswith("#") or "MATCHES" in line or "message(" in line:
                    continue  # comments and the guard that rejects these flags
                if label == "network download" and path == ROOT / "cmake" / "CySoklTrace.cmake":
                    continue  # Explicitly opt-in SDK acquisition, guarded before resolving dependencies.
                if regex.search(line):
                    problems.append(f"{path.relative_to(ROOT)}:{line_no}: {label}: {stripped}")
    for header in sorted((ROOT / "include" / "cysokl").rglob("*.h")):
        for line_no, line in enumerate(header.read_text(encoding="utf-8").splitlines(), 1):
            if FORBIDDEN_INCLUDES.search(line):
                problems.append(f"{header.relative_to(ROOT)}:{line_no}: OS header in public API: {line.strip()}")
    manifest = json.loads((ROOT / "third_party" / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("dependencies"):
        problems.append("third_party/manifest.json lists dependencies")
    if problems:
        raise AssertionError("; ".join(problems))
    trace_module = (ROOT / "cmake" / "CySoklTrace.cmake").read_text(encoding="utf-8")
    if not trace_module.startswith("# Optional instrumentation.") or "if(NOT CYSOKL_TRACE)\n    return()\nendif()" not in trace_module:
        raise AssertionError("optional tracing must return before dependency resolution when OFF")
    cy.log("policies OK: no OS header, native ISA or fast-math; default build has no download/dependency")


# ---------------------------------------------------------------------------------------------------
# Matrix
# ---------------------------------------------------------------------------------------------------
def host_matrix(env: dict[str, str]) -> list[dict]:
    path = env.get(next((k for k in env if k.upper() == "PATH"), "PATH"))
    has = lambda exe: shutil.which(exe, path=path) is not None  # noqa: E731
    m: list[dict] = []
    if platform.system() == "Windows":
        m += [dict(name="msvc-debug", config="Debug", compiler="cl"),
              dict(name="msvc-release", config="Release", compiler="cl", measurements=True),
              dict(name="msvc-asan", config="Debug", compiler="cl", asan=True),
              dict(name="msvc-shared-debug", config="Debug", compiler="cl", shared=True)]
        if has("clang-cl"):
            m += [dict(name="clangcl-release", config="Release", compiler="clang-cl"),
                  dict(name="clangcl-asan-ubsan", config="RelWithDebInfo", compiler="clang-cl", asan=True),
                  dict(name="clangcl-shared-asan-ubsan", config="RelWithDebInfo", compiler="clang-cl", asan=True,
                       shared=True)]
    else:
        cxx = "g++" if has("g++") else "c++"
        m += [dict(name=f"{cxx}-debug", config="Debug", compiler=cxx),
              dict(name=f"{cxx}-release", config="Release", compiler=cxx, measurements=True),
              dict(name=f"{cxx}-asan-ubsan", config="Debug", compiler=cxx, asan=True),
              dict(name=f"{cxx}-tsan", config="RelWithDebInfo", compiler=cxx, tsan=True),
              dict(name=f"{cxx}-shared-asan-ubsan", config="Debug", compiler=cxx, asan=True, shared=True),
              dict(name=f"{cxx}-shared-tsan", config="RelWithDebInfo", compiler=cxx, tsan=True, shared=True)]
        if has("clang++") and cxx != "clang++" and platform.system() == "Linux":
            m += [dict(name="clang-release", config="Release", compiler="clang++")]
    return m


def run_config(cfg: dict, env: dict[str, str]) -> None:
    build_dir = ROOT / "build" / "validate" / cfg["name"]
    cy.configure_build(build_dir, cfg["config"], env, compiler=cfg.get("compiler"),
                       measurements=cfg.get("measurements", False), asan=cfg.get("asan", False),
                       tsan=cfg.get("tsan", False), shared=cfg.get("shared", False))
    cy.run_tests(build_dir, cfg["config"], env)
    if cfg.get("measurements"):
        exe = build_dir / ("cysokl_measurements.exe" if platform.system() == "Windows" else "cysokl_measurements")
        cy.run([str(exe), "--quick"], env)


def install_and_consume(env: dict[str, str], prefix: Path, shared: bool = False) -> None:
    kind = "shared" if shared else "static"
    build_dir = ROOT / "build" / "validate" / f"install-release-{kind}-{platform.system().lower()}"
    if prefix.exists():
        shutil.rmtree(prefix)
    cy.configure_build(build_dir, "Release", env, tests=False, examples=False, shared=shared)
    cy.install(build_dir, "Release", prefix, env)
    config = next(prefix.rglob("CySoklConfig.cmake"), None)
    assert config is not None, "CySoklConfig.cmake not installed"
    assert (prefix / "include" / "cysokl" / "CySokl.h").exists(), "headers not installed"
    assert not list((prefix / "include").rglob("*.cpp")), "sources leaked into the install tree"
    if shared:
        libs = [p for p in prefix.rglob("*")
                if p.is_file() and re.search(r"cysokl\w*\.(dll|so(\.[0-9]+)*|dylib)$", p.name)]
        assert libs, "shared library not installed"
        cy.log("shared library installed: " + ", ".join(str(p.relative_to(prefix)) for p in libs))
    consumer_build = ROOT / "build" / "validate" / f"consumer-{kind}-{platform.system().lower()}"
    if consumer_build.exists():
        shutil.rmtree(consumer_build)
    cmake = cy.tool("cmake", env)
    cmd = [cmake, "-S", str(ROOT / "tests" / "consumer"), "-B", str(consumer_build),
           f"-DCMAKE_PREFIX_PATH={prefix}", "-DCMAKE_BUILD_TYPE=Release"]
    path = env.get(next((k for k in env if k.upper() == "PATH"), "PATH"))
    if shutil.which("ninja", path=path):
        cmd += ["-G", "Ninja"]
    cy.run(cmd, env)
    cy.run([cmake, "--build", str(consumer_build), "--config", "Release"], env)
    exe = next(p for p in consumer_build.rglob("cysokl_consumer*") if p.suffix in ("", ".exe") and p.is_file())
    run_env = dict(env)
    if shared and platform.system() == "Windows":  # the DLL lives in <prefix>/bin
        path_key = next((k for k in run_env if k.upper() == "PATH"), "PATH")
        run_env[path_key] = str(prefix / "bin") + ";" + run_env.get(path_key, "")
    cy.run([str(exe), "--expect-shared" if shared else "--expect-static"], run_env)
    cy.log(f"installed package OK: {config.parent}")


def windows_arm64_syntax_check(env: dict[str, str]) -> None:
    """Compiles every source for aarch64-pc-windows-msvc in syntax-only mode (clang-cl): covers the
    Windows ARM64 code paths without needing the ARM64 MSVC libraries."""
    clang_cl = cy.tool("clang-cl", env)
    # TraceIntegration.cpp needs the optional CyInsightLib SDK headers; the trace build covers it.
    sources = sorted([*(ROOT / "src").rglob("*.cpp"),
                      *(p for p in (ROOT / "tests").glob("*.cpp") if p.name != "TraceIntegration.cpp"),
                      *(ROOT / "examples").glob("*.cpp")])
    failures = []
    for source in sources:
        cmd = [clang_cl, "--target=aarch64-pc-windows-msvc", "/std:c++20", "/EHsc", "/W4", "/WX",
               "-Wconversion", "-Wsign-conversion", "-Wshadow", "/Zs",
               f"/I{ROOT / 'include'}", f"/I{ROOT / 'tests'}", str(source)]
        if "NoExceptions" in source.name:
            cmd[cmd.index("/EHsc")] = "/EHs-c-"
            cmd.append("/D_HAS_EXCEPTIONS=0")
        if "SharedStateAcrossModules" in source.name:
            cmd.append("/DCYSOKL_SHARED=1")
        if source.name == "SharedPlugin.cpp":  # same definitions as the CMake target
            cmd += ["/DCYSOKL_SHARED=1", "/DCYSOKL_TEST_PLUGIN_BUILDING=1"]
        result = subprocess.run(cmd, cwd=str(ROOT), env=env, check=False)
        if result.returncode != 0:
            failures.append(source.name)
    if failures:
        raise AssertionError("Windows ARM64 syntax check failed: " + ", ".join(failures))
    cy.log(f"Windows ARM64 syntax check OK ({len(sources)} files)")


def run_wsl(args: argparse.Namespace) -> None:
    wsl = shutil.which("wsl") or shutil.which("wsl.exe")
    if wsl is None:
        raise SystemExit("WSL not available")
    cmd = [wsl]
    if args.wsl_distro:
        cmd += ["-d", args.wsl_distro]
    cmd += ["--cd", str(ROOT), "--", "python3", "scripts/validate.py", "--install-prefix", "build/install-linux"]
    if args.quick:
        cmd.append("--quick")
    cy.run(cmd, dict(__import__("os").environ))


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate CySokl")
    parser.add_argument("--quick", action="store_true", help="policies + one Release config + install")
    parser.add_argument("--no-install", action="store_true", help="skip the install/consumer step")
    parser.add_argument("--install-prefix", default="build/install", help="install prefix (default build/install)")
    parser.add_argument("--wsl", action="store_true", help="Windows: also run the Linux matrix in WSL")
    parser.add_argument("--wsl-distro", default=None)
    parser.add_argument("--android", action="store_true", help="also cross-compile for Android (NDK)")
    args = parser.parse_args()

    env = cy.build_environment()
    report = Report()
    report.step("policies (headers, flags, dependencies)", check_policies)
    matrix = host_matrix(env)
    if args.quick:
        matrix = [c for c in matrix if c["config"] == "Release"][:1]
    for cfg in matrix:
        report.step(f"build+test {cfg['name']}", lambda c=cfg: run_config(c, env))
    if not args.no_install:
        prefix = (ROOT / args.install_prefix).resolve()
        shared_prefix = prefix.with_name(prefix.name + "-shared")
        report.step(f"install ({args.install_prefix}) + find_package consumer", lambda: install_and_consume(env, prefix))
        report.step(f"install shared ({shared_prefix.name}) + find_package consumer",
                    lambda: install_and_consume(env, shared_prefix, shared=True))
    path = env.get(next((k for k in env if k.upper() == "PATH"), "PATH"))
    if platform.system() == "Windows" and shutil.which("clang-cl", path=path) and not args.quick:
        report.step("Windows ARM64 syntax check (clang-cl, all sources)", lambda: windows_arm64_syntax_check(env))
    if args.wsl and platform.system() == "Windows":
        report.step("WSL Linux matrix", lambda: run_wsl(args))
    if args.android:
        # Both installed prefixes (static and shared); the tests run on a connected device, if any.
        android = [sys.executable, str(ROOT / "scripts" / "build_android.py"), "--run-tests"]
        report.step("Android arm64 static: build + install + on-device tests", lambda: cy.run(android, env))
        report.step("Android arm64 shared: build + install + on-device tests",
                    lambda: cy.run(android + ["--shared"], env))
    return 0 if report.print() else 1


if __name__ == "__main__":
    sys.exit(main())
