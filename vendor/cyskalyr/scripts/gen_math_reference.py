#!/usr/bin/env python3
"""Generates tests/MathReferenceVectors.h: inputs of the elementary functions with their exact
results (computed with mpmath at 3000 bits, then correctly rounded to f64 / f32).

The C library is not a reliable reference everywhere (MSVC's pow is off by thousands of ulps when
the base is next to 1 and the exponent is huge), and long double is no wider than double on
MSVC: these vectors give every platform the same exact reference, hard cases included.

    python scripts/gen_math_reference.py            # rewrites the header
    python scripts/gen_math_reference.py --check    # fails if the checked-in header is out of date

Development-time tool only: needs mpmath. The build never runs it.
"""

from __future__ import annotations

import math
import random
import struct
import sys
from fractions import Fraction
from pathlib import Path

import mpmath

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "tests" / "MathReferenceVectors.h"
COUNT = 240

mpmath.mp.prec = 3000


def frac(x: mpmath.mpf) -> Fraction:
    sign, man, exp, _ = x._mpf_
    value = Fraction(int(man)) * (Fraction(2) ** int(exp))
    return -value if sign else value


def round_to_format(x: Fraction, bits: int, min_exponent: int) -> Fraction:
    """Nearest-even rounding to a binary format with `bits` of mantissa whose smallest subnormal
    is 2^min_exponent (f64: 53, -1074; f32: 24, -149)."""
    if x == 0:
        return Fraction(0)
    sign = -1 if x < 0 else 1
    x = abs(x)
    exponent = x.numerator.bit_length() - x.denominator.bit_length()
    if Fraction(2) ** exponent > x:
        exponent -= 1
    quantum_exponent = max(exponent - (bits - 1), min_exponent)
    scale = Fraction(2) ** (-quantum_exponent)
    scaled = x * scale
    integer = scaled.numerator // scaled.denominator
    remainder = scaled - integer
    if remainder > Fraction(1, 2) or (remainder == Fraction(1, 2) and integer % 2 == 1):
        integer += 1
    return sign * Fraction(integer) / scale


def to_f64(value: mpmath.mpf) -> float | None:
    rounded = round_to_format(frac(value), 53, -1074)
    if abs(rounded) > Fraction(sys.float_info.max):
        return None
    return float(rounded)


def to_f32(value: mpmath.mpf) -> float | None:
    rounded = round_to_format(frac(value), 24, -149)
    if abs(rounded) > Fraction(2) ** 128 - Fraction(2) ** 104:
        return None
    return float(rounded)


def out_of_range(value: mpmath.mpf) -> bool:
    """True for results far beyond the f64 range (a pow can have 10^12 binary digits)."""
    magnitude = abs(value)
    return magnitude > mpmath.mpf(2) ** 1100 or (magnitude != 0 and magnitude < mpmath.mpf(2) ** -1200)


def as_f32(x: float) -> float:
    return struct.unpack("f", struct.pack("f", x))[0]


def lit64(x: float) -> str:
    return x.hex()


def lit32(x: float) -> str:
    assert as_f32(x) == x
    return x.hex().replace("0000000p", "p") + "f"


def next_after(x: float, steps: int) -> float:
    for _ in range(abs(steps)):
        x = math.nextafter(x, math.inf if steps > 0 else -math.inf)
    return x


class Inputs:
    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)

    def log_uniform(self, low: int, high: int) -> float:
        value = math.ldexp(1.0 + self.rng.random(), self.rng.randrange(low, high))
        return -value if self.rng.random() < 0.5 else value

    def trig(self) -> float:
        kind = self.rng.randrange(6)
        if kind == 0:
            return self.rng.uniform(-math.pi, math.pi)
        if kind == 1:
            return self.log_uniform(-40, 4)
        if kind == 2:
            return self.log_uniform(4, 30)
        if kind == 3:
            return self.log_uniform(30, 1024)
        if kind == 4:  # next to a multiple of pi/2
            x = next_after(self.rng.randrange(1, 1 << 22) * (math.pi / 2), self.rng.randrange(-3, 4))
            return -x if self.rng.random() < 0.5 else x
        return self.rng.uniform(-100.0, 100.0)

    def unit(self) -> float:
        kind = self.rng.randrange(4)
        if kind == 0:
            return self.rng.uniform(-1.0, 1.0)
        if kind == 1:
            x = 1.0 - math.ldexp(self.rng.random(), -self.rng.randrange(53))
            return -x if self.rng.random() < 0.5 else x
        if kind == 2:
            return self.log_uniform(-60, 0)
        return self.rng.uniform(-0.75, 0.75)


# Known hard inputs: closest f64 values to multiples of pi/2 (the worst cases of argument
# reduction), and the neighbourhood of the constants.
TRIG_HARD = [float.fromhex("0x1.6ac5b262ca1ffp+849"), float.fromhex("0x1.921fb54442d18p+0"),
             float.fromhex("0x1.921fb54442d18p+1"), float.fromhex("0x1.921fb54442d18p+2"), 1.0e22, 1.0e300,
             float.fromhex("0x1.d8a4f9bdb2e1ap+270"), 0.5, -0.5, 1.0, 100.0, 1048576.0, 1048577.5,
             float.fromhex("0x1.921fb54442d19p-1"), float.fromhex("0x1.921fb54442d17p-1"), 1.0e-10, sys.float_info.max]


def unary_vectors(name: str, fn, inputs: list[float], single: bool) -> list[str]:
    lines = []
    for x in inputs:
        if single:
            x = as_f32(x)
        try:
            exact = fn(mpmath.mpf(x))
        except (ValueError, ZeroDivisionError):
            continue
        if isinstance(exact, mpmath.mpc) or not mpmath.isfinite(exact) or out_of_range(exact):
            continue
        rounded = to_f32(exact) if single else to_f64(exact)
        if rounded is None:
            continue
        lines.append(f"    {{{lit32(x)}, {lit32(rounded)}}}," if single else f"    {{{lit64(x)}, {lit64(rounded)}}},")
    kind = "UnaryVectorF32" if single else "UnaryVectorF64"
    return [f"inline constexpr {kind} k{name}Vectors{'F32' if single else 'F64'}[] = {{", *lines, "};", ""]


def binary_vectors(name: str, fn, inputs: list[tuple[float, float]], single: bool) -> list[str]:
    lines = []
    for a, b in inputs:
        if single:
            a, b = as_f32(a), as_f32(b)
        try:
            exact = fn(mpmath.mpf(a), mpmath.mpf(b))
        except (ValueError, ZeroDivisionError):
            continue
        if isinstance(exact, mpmath.mpc) or not mpmath.isfinite(exact) or out_of_range(exact):
            continue
        rounded = to_f32(exact) if single else to_f64(exact)
        if rounded is None:
            continue
        lit = lit32 if single else lit64
        lines.append(f"    {{{lit(a)}, {lit(b)}, {lit(rounded)}}},")
    kind = "BinaryVectorF32" if single else "BinaryVectorF64"
    return [f"inline constexpr {kind} k{name}Vectors{'F32' if single else 'F64'}[] = {{", *lines, "};", ""]


def emit() -> str:
    out = [
        "// CySkalyr - MathReferenceVectors.h",
        "// GENERATED by scripts/gen_math_reference.py - do not edit by hand.",
        "// Exact results of the elementary functions (mpmath, 3000 bits), correctly rounded.",
        "//",
        "// Copyright (c) 2026 MrMybal CyberAlien - MIT License",
        "#pragma once",
        "",
        '#include "cyskalyr/core/Config.h"',
        "",
        "namespace cyskalyr::test::reference {",
        "",
        "struct UnaryVectorF64 {",
        "    f64 input;",
        "    f64 expected;",
        "};",
        "struct UnaryVectorF32 {",
        "    f32 input;",
        "    f32 expected;",
        "};",
        "struct BinaryVectorF64 {",
        "    f64 a;",
        "    f64 b;",
        "    f64 expected;",
        "};",
        "struct BinaryVectorF32 {",
        "    f32 a;",
        "    f32 b;",
        "    f32 expected;",
        "};",
        "",
    ]
    for single in (False, True):
        gen = Inputs(0xC75CA17 + int(single))
        rng = gen.rng
        trig = TRIG_HARD + [gen.trig() for _ in range(COUNT)]
        if single:
            trig = [x for x in trig if abs(x) < 3.0e38]
        out += unary_vectors("Sin", mpmath.sin, trig, single)
        out += unary_vectors("Cos", mpmath.cos, trig, single)
        out += unary_vectors("Tan", mpmath.tan, trig, single)
        unit = [0.0, 0.5, -0.5, 1.0, -1.0, 0.75, 1.0e-9] + [gen.unit() for _ in range(COUNT)]
        out += unary_vectors("Asin", mpmath.asin, unit, single)
        out += unary_vectors("Acos", mpmath.acos, unit, single)
        limit = 120 if single else 1000
        wide = [1.0, -1.0, 0.5, 2.0, 1.0e10, 1.0e-10] + [gen.log_uniform(-60, 80) for _ in range(COUNT)]
        out += unary_vectors("Atan", mpmath.atan, wide, single)
        pairs = [(1.0, 1.0), (1.0, -1.0), (-1.0, -1.0), (1.0e-10, 1.0), (1.0, 1.0e-10), (3.0, -4.0)]
        for i in range(COUNT):
            if i % 3 == 0:
                pairs.append((rng.uniform(-10, 10), rng.uniform(-10, 10)))
            elif i % 3 == 1:
                pairs.append((gen.log_uniform(-limit, limit), gen.log_uniform(-limit, limit)))
            else:
                x = gen.log_uniform(-20, 20)
                pairs.append((next_after(x * rng.choice([-1.0, 1.0]), rng.randrange(-3, 4)), x))
        out += binary_vectors("Atan2", lambda y, x: mpmath.atan2(y, x), pairs, single)
        exp_range = (-103.0, 88.0) if single else (-744.0, 709.0)
        exps = [0.0, 1.0, -1.0, 0.5, 1.0e-10, -1.0e-10] + [
            rng.uniform(*exp_range) if i % 2 else gen.log_uniform(-40, 6) for i in range(COUNT)]
        out += unary_vectors("Exp", mpmath.exp, exps, single)
        logs = [1.0, 2.0, 10.0, 0.5, math.e] + [
            abs(gen.log_uniform(-limit, limit)) if i % 3 == 0 else
            (1.0 + gen.log_uniform(-22 if single else -52, -1) if i % 3 == 1 else rng.uniform(1.0e-3, 4.0))
            for i in range(COUNT)]
        out += unary_vectors("Log", mpmath.log, logs, single)
        powers = [(2.0, 10.0), (3.0, 2.0), (10.0, -3.0), (0.5, 0.5), (1.5, 2.5), (2.0, 0.5)]
        for i in range(2 * COUNT):
            kind = i % 4
            if kind == 0:
                powers.append((abs(gen.log_uniform(-30, 30)), rng.uniform(-30.0, 30.0)))
            elif kind == 1:
                powers.append((rng.uniform(0.0, 4.0), rng.uniform(-8.0, 8.0)))
            elif kind == 2:
                powers.append((rng.uniform(-20.0, 20.0), float(rng.randrange(-40, 41))))
            else:  # base next to 1, huge exponent: the case that breaks naive implementations
                if single:
                    powers.append((1.0 + gen.log_uniform(-22, -4), gen.log_uniform(0, 22)))
                else:
                    powers.append((1.0 + gen.log_uniform(-40, -4), gen.log_uniform(0, 44)))
        out += binary_vectors("Pow", mpmath.power, powers, single)
        cube_rng = random.Random(0xCB27 + (1 if single else 0))
        cube_limit = 120 if single else 1000
        cubes = [1.0, 8.0, -27.0, 0.001, 2.0, -2.0, 1.0e-40 if single else 1.0e-310]
        for i in range(COUNT):
            if i % 2:
                magnitude = math.ldexp(1.0 + cube_rng.random(), cube_rng.randrange(-cube_limit, cube_limit))
                cubes.append(magnitude * cube_rng.choice([-1.0, 1.0]))
            else:
                cubes.append(cube_rng.uniform(-10.0, 10.0))
        out += unary_vectors("Cbrt", lambda v: mpmath.sign(v) * mpmath.cbrt(abs(v)), cubes, single)
        more = random.Random(0xE2 + (1 if single else 0))

        def spread(low: int, high: int) -> float:
            return math.ldexp(1.0 + more.random(), more.randrange(low, high)) * more.choice([-1.0, 1.0])

        power_range = (-148.0, 127.0) if single else (-1021.0, 1023.0)
        powers_of_two = [0.5, -0.5, 10.0, 1.0e-10] + [
            more.uniform(*power_range) if i % 2 else spread(-40, 6) for i in range(COUNT)]
        out += unary_vectors("Exp2", lambda v: mpmath.power(2, v), powers_of_two, single)
        positives = [abs(spread(-cube_limit, cube_limit)) if i % 2 else more.uniform(1.0e-3, 4.0)
                     for i in range(COUNT)]
        out += unary_vectors("Log2", lambda v: mpmath.log(v, 2), [2.0, 0.5, 10.0] + positives, single)
        out += unary_vectors("Log10", mpmath.log10, [10.0, 1000.0, 0.1] + positives, single)
        near_zero = [spread(-60, 2) if i % 2 else more.uniform(-0.99, 4.0) for i in range(COUNT)]
        out += unary_vectors("Log1p", mpmath.log1p, [v for v in near_zero if v > -1.0], single)
        slopes = [spread(-40, 5) if i % 2 else more.uniform(-20.0, 20.0) for i in range(COUNT)]
        out += unary_vectors("Tanh", mpmath.tanh, slopes, single)
    out += ["} // namespace cyskalyr::test::reference", ""]
    return "\n".join(out)


def main() -> int:
    text = emit()
    if "--check" in sys.argv:
        current = OUTPUT.read_text(encoding="utf-8") if OUTPUT.exists() else ""
        if current != text:
            print(f"{OUTPUT.relative_to(ROOT)} is out of date: run scripts/gen_math_reference.py")
            return 1
        print("MathReferenceVectors.h is up to date")
        return 0
    OUTPUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {OUTPUT.relative_to(ROOT)} ({text.count('{0x') + text.count('{-0x')} vectors)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
