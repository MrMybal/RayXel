#!/usr/bin/env python3
"""Checks the isolation rule of the batch kernels on their object files.

A kernel translation unit is compiled with flags the rest of the library does not have (-mavx2,
/arch:AVX512, ...). If such a unit emitted an inline function that other units also emit
(a template instantiation, an inline helper of a header), the linker would keep ONE copy, possibly
the AVX-encoded one, and baseline code would execute it on a CPU without AVX.

So every object file src/kernels/Kernels<Tier>.cpp must define exactly one external symbol: its
table accessor cyskalyr::kernels::<tier>::table(). Everything else has internal linkage.
Compiler-generated constants (MSVC __real@ / __xmm@ ...) and sanitizer bookkeeping are tolerated:
they are data, identical wherever they are emitted.

With --disassembler (objdump, or dumpbin itself), the machine code is checked too:
  - no fused multiply-add in the exact units (their results must be the same bits on every tier),
    and fused multiply-adds present in the fused units Kernels<Tier>Fma.cpp (KernelArithmetic::Fused):
    the two families must not be mixed up by the build;
  - 256-bit registers only in the AVX2 and AVX-512 units, 512-bit registers only in the AVX-512
    units, and each of those units does use its registers (the per-file flags reached the right
    files).

Usage: check_kernel_symbols.py --tool nm|dumpbin [--tool-path PATH] [--disassembler PATH] OBJECT...
Objects that are not kernel units are ignored, so the whole object list of the library can be given.

Copyright (c) 2026 MrMybal CyberAlien - MIT License
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

KERNEL_OBJECT = re.compile(r"^Kernels(Scalar|Sse2|Sse42|Avx2Fma|Avx512Fma|NeonFma|Avx2|Avx512|Neon)\.cpp\.(o|obj)$")

# Data the compilers emit on their own, with a name derived from its content.
TOLERATED_PREFIXES = (
    "__real@", "__xmm@", "__ymm@", "__zmm@", "__mask@",  # MSVC floating-point / vector constants
    "__asan", "___asan", "__odr_asan", "__tsan", "__ubsan", "__sancov", "__msan",  # sanitizers
    "asan.module", "tsan.module",
)


def expected_fragments(tier: str) -> tuple[str, str]:
    """The parts of a mangled name that prove a symbol lives in cyskalyr::kernels::<tier>, in the
    Microsoft and in the Itanium scheme. Both are accepted whatever the tool: clang++ targeting
    Windows is listed with nm and mangles like MSVC."""
    return f"@{tier}@kernels@cyskalyr@@", f"8cyskalyr7kernels{len(tier)}{tier}"


def external_definitions_nm(tool_path: str, obj: Path) -> list[str]:
    out = subprocess.run([tool_path, "-g", "--defined-only", str(obj)], check=True, capture_output=True,
                         text=True).stdout
    names = []
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 2:
            names.append(parts[-1])
    return names


def external_definitions_dumpbin(tool_path: str, obj: Path) -> list[str]:
    out = subprocess.run([tool_path, "/NOLOGO", "/SYMBOLS", str(obj)], check=True, capture_output=True,
                         text=True, errors="replace").stdout
    names = []
    for line in out.splitlines():
        if "|" not in line:
            continue
        left, right = line.split("|", 1)
        fields = left.split()
        # index value section type... storage-class
        if len(fields) < 4 or not fields[2].startswith("SECT"):
            continue  # UNDEF (a reference) or ABS
        if "External" not in fields and "WeakExternal" not in fields:
            continue
        names.append(right.split()[0])
    return names


FMA = re.compile(r"\bvf(n?m)(add|sub)(132|213|231)?[ps][sd]\b|\bfmadd\b|\bfmsub\b|\bfnmadd\b|\bfnmsub\b|\bfml[as]\b",
                 re.IGNORECASE)


def is_llvm_bitcode(obj: Path) -> bool:
    """An object compiled with -flto / -flto=thin holds LLVM bitcode, not machine code: its
    symbols can be listed (llvm-nm), but there is nothing to disassemble before the link."""
    with obj.open("rb") as f:
        magic = f.read(4)
    return magic in (b"BC\xc0\xde", b"\xde\xc0\x17\x0b")


def check_machine_code(disassembler: str, tool: str, obj: Path, tier: str, x86: bool) -> list[str]:
    if tool == "dumpbin":
        cmd = [disassembler, "/NOLOGO", "/DISASM", str(obj)]
    else:
        cmd = [disassembler, "-d", "--no-show-raw-insn", str(obj)]
    text = subprocess.run(cmd, check=True, capture_output=True, text=True, errors="replace").stdout
    problems = []
    fused = FMA.findall(text)
    if tier.endswith("fma"):
        if not fused:
            problems.append(f"{obj.name}: no fused multiply-add instruction in a fused unit")
    elif fused:
        problems.append(f"{obj.name}: {len(fused)} fused multiply-add instruction(s) in an exact unit")
    if x86:
        ymm = len(re.findall(r"\bymm\d+", text))
        zmm = len(re.findall(r"\bzmm\d+", text))
        if tier in ("scalar", "sse2", "sse42") and (ymm or zmm):
            problems.append(f"{obj.name}: wide registers in a baseline unit (ymm {ymm}, zmm {zmm})")
        if tier in ("avx2", "avx2fma") and (zmm or not ymm):
            problems.append(f"{obj.name}: expected ymm and no zmm (ymm {ymm}, zmm {zmm})")
        if tier in ("avx512", "avx512fma") and not zmm:
            problems.append(f"{obj.name}: expected zmm registers")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tool", choices=("nm", "dumpbin"), required=True)
    parser.add_argument("--tool-path", default=None)
    parser.add_argument("--disassembler", default=None, help="objdump (with --tool nm) or dumpbin")
    parser.add_argument("objects", nargs="+")
    args = parser.parse_args()
    tool_path = args.tool_path or args.tool

    checked = 0
    fused_units = 0
    bitcode_units = 0
    failures: list[str] = []
    # Neon is alone in its family: its presence tells the objects are not x86.
    x86 = not any(KERNEL_OBJECT.match(Path(n).name) and "Neon" in Path(n).name for n in args.objects)
    for name in args.objects:
        obj = Path(name)
        match = KERNEL_OBJECT.match(obj.name)
        if not match:
            continue
        tier = match.group(1).lower()
        if args.tool == "nm":
            symbols = external_definitions_nm(tool_path, obj)
        else:
            symbols = external_definitions_dumpbin(tool_path, obj)
        fragments = expected_fragments(tier)
        own = [s for s in symbols if any(fragment in s for fragment in fragments)]
        accessors = [s for s in own if "table" in s]
        foreign = [s for s in symbols
                   if s not in own and not s.lstrip("_").startswith(tuple(p.lstrip("_") for p in TOLERATED_PREFIXES))
                   and not s.startswith(TOLERATED_PREFIXES)]
        if len(accessors) != 1:
            failures.append(f"{obj.name}: expected exactly one accessor in cyskalyr::kernels::{tier}, found {accessors}")
        if foreign:
            failures.append(f"{obj.name}: defines external symbols outside cyskalyr::kernels::{tier}: {foreign}")
        extra = [s for s in own if s not in accessors]
        if extra:
            failures.append(f"{obj.name}: more than the table accessor is exported: {extra}")
        if args.disassembler and is_llvm_bitcode(obj):
            bitcode_units += 1
        elif args.disassembler:
            failures += check_machine_code(args.disassembler, args.tool, obj, tier, x86)
        checked += 1
        print(f"  {obj.name}: {len(symbols)} external definition(s), accessor {accessors[0] if accessors else '-'}")
        fused_units += tier.endswith("fma")

    if checked == 0:
        failures.append("no kernel object file was given (expected Kernels<Tier>.cpp.o / .obj)")
    elif checked > 1 and fused_units == 0:
        failures.append("no fused kernel unit was given (expected Kernels<Tier>Fma.cpp.o / .obj)")
    for failure in failures:
        print("ERROR: " + failure, file=sys.stderr)
    if not failures:
        if bitcode_units:
            code = f", LLVM bitcode (link-time optimisation): machine code not checked in {bitcode_units}"
        elif args.disassembler:
            code = ", machine code checked"
        else:
            code = ""
        print(f"[check_kernel_symbols] OK ({checked} kernel object files{code})")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
