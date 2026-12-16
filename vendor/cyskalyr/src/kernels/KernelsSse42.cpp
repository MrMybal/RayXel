// CySkalyr - kernels/KernelsSse42.cpp
// The SSE4.2 tier (SSE2 .. SSE4.2 + POPCNT), compiled with -msse4.2 -mpopcnt on GCC / Clang. The
// kernels need nothing beyond SSE2: this unit only lets the compiler use the newer encodings.
// MSVC has no such switch and builds the same code as KernelsSse2.cpp.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License

#if (defined(__GNUC__) || defined(__clang__)) && !defined(__SSE4_2__)
#error "KernelsSse42.cpp must be compiled with -msse4.2 (see cmake/KernelFlags.cmake)"
#endif

#define CYSKALYR_KERNEL_NAMESPACE sse42
#define CYSKALYR_KERNEL_ISA_SSE 1
#include "KernelsImpl.inl"
