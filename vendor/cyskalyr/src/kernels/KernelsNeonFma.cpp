// CySkalyr - kernels/KernelsNeonFma.cpp
// NEON with fused multiply-add, for KernelArithmetic::Fused: the same kernels as KernelsNeon.cpp where
// every a * b + c is one FMLA instruction (part of the ARM64 baseline).
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#define CYSKALYR_KERNEL_NAMESPACE neonfma
#define CYSKALYR_KERNEL_ISA_NEON 1
#define CYSKALYR_KERNEL_FUSED 1
#include "KernelsImpl.inl"
