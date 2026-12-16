// CySkalyr - kernels/KernelsAvx2.cpp
// The AVX2 tier: eight elements at a time. FMA is part of the tier but is never used (results
// must match the other instruction sets bit for bit).
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License

#if !defined(__AVX2__)
#error "KernelsAvx2.cpp must be compiled with AVX2 enabled (see cmake/KernelFlags.cmake)"
#endif

#define CYSKALYR_KERNEL_NAMESPACE avx2
#define CYSKALYR_KERNEL_ISA_AVX2 1
#include "KernelsImpl.inl"
