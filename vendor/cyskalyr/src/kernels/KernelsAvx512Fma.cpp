// CySkalyr - kernels/KernelsAvx512Fma.cpp
// The AVX-512 tier with fused multiply-add, for KernelArithmetic::Fused: the same kernels as
// KernelsAvx512.cpp where every a * b + c is one fused instruction (AVX-512F has it built in).
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License

#if !defined(__AVX512F__)
#error "KernelsAvx512Fma.cpp must be compiled with AVX-512 enabled (see cmake/KernelFlags.cmake)"
#endif
#if !defined(_MSC_VER) && !defined(__FMA__)
#error "KernelsAvx512Fma.cpp must be compiled with FMA enabled (see cmake/KernelFlags.cmake)"
#endif

#define CYSKALYR_KERNEL_NAMESPACE avx512fma
#define CYSKALYR_KERNEL_ISA_AVX512 1
#define CYSKALYR_KERNEL_FUSED 1
#include "KernelsImpl.inl"
