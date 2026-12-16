#include "simd/SimdDispatch.h"

namespace cytexyr::simd {
namespace {

// clang-format off
#define CYTEXYR_MAKE_TABLE(Backend, Suffix)                                                        \
    KernelTable{Backend, &scaleRgba##Suffix, &decodeSrgbRgba##Suffix, &encodeSrgbRgba##Suffix,     \
                &transformRgb##Suffix, &unpackUnorm8##Suffix, &packUnorm8##Suffix,                 \
                &weightedSumRows##Suffix, &resampleRowRgba##Suffix}
// clang-format on

const KernelTable kScalarTable = CYTEXYR_MAKE_TABLE(CpuBackend::scalar, Scalar);
#if defined(CYTEXYR_HAS_SSE2) && CYTEXYR_HAS_SSE2
const KernelTable kSse2Table = CYTEXYR_MAKE_TABLE(CpuBackend::sse2, Sse2);
#endif
#if defined(CYTEXYR_HAS_AVX2) && CYTEXYR_HAS_AVX2
const KernelTable kAvx2Table = CYTEXYR_MAKE_TABLE(CpuBackend::avx2, Avx2);
#endif
#if defined(CYTEXYR_HAS_AVX512) && CYTEXYR_HAS_AVX512
const KernelTable kAvx512Table = CYTEXYR_MAKE_TABLE(CpuBackend::avx512, Avx512);
#endif
#if defined(CYTEXYR_HAS_NEON) && CYTEXYR_HAS_NEON
const KernelTable kNeonTable = CYTEXYR_MAKE_TABLE(CpuBackend::neon, Neon);
#endif
#if defined(CYTEXYR_HAS_SVE) && CYTEXYR_HAS_SVE
const KernelTable kSveTable = CYTEXYR_MAKE_TABLE(CpuBackend::sve, Sve);
#endif

} // namespace

const KernelTable& kernels(CpuBackend backend) noexcept {
    // if-chain instead of a switch: a scalar-only build would otherwise have a case-less switch.
    [[maybe_unused]] const CpuBackend b = resolveBackend(backend);
#if defined(CYTEXYR_HAS_SSE2) && CYTEXYR_HAS_SSE2
    if (b == CpuBackend::sse2) {
        return kSse2Table;
    }
#endif
#if defined(CYTEXYR_HAS_AVX2) && CYTEXYR_HAS_AVX2
    if (b == CpuBackend::avx2) {
        return kAvx2Table;
    }
#endif
#if defined(CYTEXYR_HAS_AVX512) && CYTEXYR_HAS_AVX512
    if (b == CpuBackend::avx512) {
        return kAvx512Table;
    }
#endif
#if defined(CYTEXYR_HAS_NEON) && CYTEXYR_HAS_NEON
    if (b == CpuBackend::neon) {
        return kNeonTable;
    }
#endif
#if defined(CYTEXYR_HAS_SVE) && CYTEXYR_HAS_SVE
    if (b == CpuBackend::sve) {
        return kSveTable;
    }
#endif
    return kScalarTable;
}

} // namespace cytexyr::simd
