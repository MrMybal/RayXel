// CySkalyr - kernels/KernelsAvx512.cpp
// The AVX-512 tier (F, CD, BW, DQ, VL): sixteen elements at a time (matrix products stay on
// 256-bit vectors, see Wide.h).
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License

#if !defined(__AVX512F__)
#error "KernelsAvx512.cpp must be compiled with AVX-512 enabled (see cmake/KernelFlags.cmake)"
#endif

#define CYSKALYR_KERNEL_NAMESPACE avx512
#define CYSKALYR_KERNEL_ISA_AVX512 1
#include "KernelsImpl.inl"
