#!/usr/bin/env python3
"""Verify CyInsightLib captures, disabled mode and static/shared application integration."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import build

ROOT = Path(__file__).resolve().parent.parent
REVISION = "bc844721f2c1be0d037cc506be4f7d0d921329a4"


def run(command: list[str], env: dict[str, str], log: Path, cwd: Path = ROOT) -> str:
    with log.open("wb") as output:
        result = subprocess.run(command, cwd=cwd, env=env, stdout=output, stderr=subprocess.STDOUT)
    text = log.read_text(encoding="utf-8", errors="replace")
    if result.returncode:
        print("\n".join(text.splitlines()[-60:]), flush=True)
        raise SystemExit(f"Failed ({result.returncode}): {command[0]}; see {log}")
    return text


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cyinsight-source", type=Path, help="optional offline checkout of the pinned revision")
    parser.add_argument("--cyinsight-prefix", type=Path, help="installed shared CyInsightLib SDK")
    parser.add_argument("--compiler", default="cl" if os.name == "nt" else "c++")
    parser.add_argument("--cysokl-prefix", help="existing static CySokl installation")
    parser.add_argument("--cysokl-shared-prefix", help="existing shared CySokl installation")
    parser.add_argument("--cyskalyr-prefix", type=Path, help="test an installed CySkalyr package (select one configuration)")
    parser.add_argument("--build-root", type=Path, default=ROOT / "build/insight")
    parser.add_argument("--configurations", nargs="+", choices=["static-off", "static-on", "shared-on"],
                        default=["static-off", "static-on", "shared-on"])
    parser.add_argument("--quick", action="store_true", help="run integration checks without the full regression suite")
    args = parser.parse_args()
    if args.cyskalyr_prefix and len(args.configurations) != 1:
        parser.error("--cyskalyr-prefix requires exactly one --configurations value matching the package")
    env = build.build_environment()
    cmake, ctest = build.tool("cmake", env), build.tool("ctest", env)
    output = args.build_root.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.cyinsight_source:
        args.cyinsight_source = args.cyinsight_source.resolve()
        if not (args.cyinsight_source / "include/CyInsightLib/Macros.hpp").is_file():
            parser.error("--cyinsight-source must contain the CyInsightLib checkout")
        if (args.cyinsight_source / ".git").exists():
            revision = subprocess.check_output(
                ["git", "-c", "safe.directory=" + args.cyinsight_source.as_posix(),
                 "-C", str(args.cyinsight_source), "rev-parse", "HEAD"], text=True).strip()
            if revision != REVISION:
                parser.error(f"Expected CyInsightLib revision {REVISION}, got {revision}")
    results = []
    for name, trace, shared in [("static-off", False, False), ("static-on", True, False),
                                ("shared-on", True, True)]:
        if name not in args.configurations:
            continue
        print(f"[insight] {name}: configure, build and test", flush=True)
        binary = output / name
        prefix = build.cysokl_prefix(env, config="Release", compiler=args.compiler, shared=shared,
                                    explicit_prefix=args.cysokl_shared_prefix if shared else args.cysokl_prefix)
        prefixes = [prefix]
        if args.cyskalyr_prefix:
            prefixes.append(args.cyskalyr_prefix.resolve())
        if args.cyinsight_prefix:
            prefixes.append(args.cyinsight_prefix.resolve())
        command = [cmake, "-S", str(ROOT / "examples/insight"), "-B", str(binary), "-G", "Ninja",
                   "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CXX_COMPILER=" + args.compiler,
                   "-DCMAKE_PREFIX_PATH=" + ";".join(p.as_posix() for p in prefixes),
                   "-DCYSKALYR_TRACE=" + ("ON" if trace else "OFF"),
                   "-DCYSKALYR_BUILD_SHARED=" + ("ON" if shared else "OFF"),
                   "-DCYSKALYR_BUILD_TESTS=" + ("OFF" if args.quick else "ON"),
                   "-DCYSKALYR_BUILD_EXAMPLES=" + ("OFF" if args.quick else "ON"),
                   "-DCYSKALYR_WARNINGS_AS_ERRORS=ON"]
        if args.cyinsight_source:
            command.append("-DFETCHCONTENT_SOURCE_DIR_CYINSIGHTLIB=" + args.cyinsight_source.as_posix())
        if args.cyskalyr_prefix:
            command.append("-DCYSKALYR_INSIGHT_INSTALLED=ON")
        else:
            command.append("-DCYSKALYR_INSIGHT_INSTALLED=OFF")
        run(command, env, output / f"{name}-configure.log")
        run([cmake, "--build", str(binary), "--parallel"], env, output / f"{name}-build.log")
        tests = run([ctest, "--test-dir", str(binary), "--output-on-failure"], env,
                    output / f"{name}-tests.log")
        executable = binary / ("cyskalyr_insight.exe" if os.name == "nt" else "cyskalyr_insight")
        capture = "verified.cytrace"
        text = run([str(executable), "--file", capture], env, output / f"{name}-capture.log", binary)
        digest = re.search(r"digest=([0-9a-f]+)", text)
        if not digest or "work_ok=1 trace_ok=1" not in text:
            raise SystemExit(f"Invalid workload output: {text}")
        if (binary / capture).exists() != trace:
            raise SystemExit("Trace OFF must not create a capture; trace ON must create one")
        if os.name == "nt":
            imports = run([build.tool("dumpbin", env), "/DEPENDENTS", str(executable)], env,
                          output / f"{name}-imports.log")
            if ("cyinsightlib.dll" in imports.lower()) != trace:
                raise SystemExit("Unexpected CyInsightLib runtime dependency")
            deps = run([build.tool("ninja", env), "-C", str(binary), "-t", "deps",
                        "CMakeFiles/cyskalyr_insight.dir/main.cpp.obj"], env, output / f"{name}-headers.log")
            if not re.search(r"#deps [1-9][0-9]*", deps):
                raise SystemExit("Ninja failed to record application header dependencies")
        count = re.search(r"100% tests passed, 0 tests failed out of (\d+)", tests)
        if not count:
            raise SystemExit("CTest did not report a nonempty successful suite")
        item = {"configuration": name, "tests": int(count[1]), "digest": digest[1], "trace": trace}
        results.append(item)
        print(f"[insight] {name}: {item['tests']} tests passed, digest={digest[1]}", flush=True)
    if len({item["digest"] for item in results}) != 1:
        raise SystemExit("The workload changed between tracing modes or linkage configurations")
    (output / "results.json").write_text(json.dumps({"cyinsight_revision": REVISION, "results": results},
                                                   indent=2) + "\n", encoding="utf-8")
    print(f"[insight] All selected modes preserve the same result bits; logs and captures: {output}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
