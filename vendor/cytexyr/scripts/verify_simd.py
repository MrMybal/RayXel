#!/usr/bin/env python3
"""Builds and tests CyTexyr with SIMD kernels and in pure-scalar mode.

Inside the regression tests every SIMD backend available on the host (SSE2, AVX2, AVX-512,
NEON, SVE) is also compared bit-for-bit with the scalar reference: sRGB transfer, gamut
matrices, u8 pack / unpack, separable mip filters and whole mip chains.
"""

import sys

from build import ROOT, find_cmake, find_ctest, run


def main() -> int:
    cmake = find_cmake()
    ctest = find_ctest(cmake)
    for mode, simd in (("simd", "ON"), ("scalar", "OFF")):
        build_dir = ROOT / "build" / f"verify-{mode}"
        run([cmake, "-S", ROOT, "-B", build_dir, "-DCMAKE_BUILD_TYPE=Release", "-DCYTEXYR_BUILD_TESTS=ON",
             "-DCYTEXYR_BUILD_CLI=ON", f"-DCYTEXYR_ENABLE_SIMD={simd}"])
        run([cmake, "--build", build_dir, "--config", "Release", "--parallel"])
        run([ctest, "--test-dir", build_dir, "-C", "Release", "--output-on-failure"])
    print("[OK] SIMD and scalar builds both passed (SIMD kernels are bit-exact vs scalar).", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
