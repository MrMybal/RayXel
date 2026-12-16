// CySkalyr - kernels/KernelsAvx2Fma.cpp
// The AVX2 tier with fused multiply-add, for KernelArithmetic::Fused: the same kernels as
// KernelsAvx2.cpp where every a * b + c is one FMA3 instruction. FMA3 is part of cysokl's Avx2
// tier, so every CPU that runs the AVX2 kernels can run these.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License

#if !defined(__AVX2__)
#error "KernelsAvx2Fma.cpp must be compiled with AVX2 enabled (see cmake/KernelFlags.cmake)"
#endif
#if !defined(_MSC_VER) && !defined(__FMA__)
#error "KernelsAvx2Fma.cpp must be compiled with FMA enabled (see cmake/KernelFlags.cmake)"
#endif

#define CYSKALYR_KERNEL_NAMESPACE avx2fma
#define CYSKALYR_KERNEL_ISA_AVX2 1
#define CYSKALYR_KERNEL_FUSED 1
#include "KernelsImpl.inl"
