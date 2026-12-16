#ifndef CYTEXYR_SHARED_GPU_COMMON_H
#define CYTEXYR_SHARED_GPU_COMMON_H

// Compatibility layer shared by C++20 and Slang. Every struct declared through these macros has
// the exact same memory layout on both sides (scalar 32-bit members, explicit 16-byte padding).

#if defined(__SLANG__)
    #define CYTEXYR_SHARED_NAMESPACE_BEGIN namespace cytexyr { namespace gpu {
    #define CYTEXYR_SHARED_NAMESPACE_END } }
    #define CYTEXYR_ALIGN16
    #define CYTEXYR_U32 uint
    #define CYTEXYR_I32 int
    #define CYTEXYR_F32 float
    #define CYTEXYR_FN
    #define CYTEXYR_STATIC_ASSERT(cond, msg)
#else
    #include <cstddef>
    #include <cstdint>

    #define CYTEXYR_SHARED_NAMESPACE_BEGIN namespace cytexyr::gpu {
    #define CYTEXYR_SHARED_NAMESPACE_END }
    #define CYTEXYR_ALIGN16 alignas(16)
    #define CYTEXYR_U32 std::uint32_t
    #define CYTEXYR_I32 std::int32_t
    #define CYTEXYR_F32 float
    #define CYTEXYR_FN [[nodiscard]] inline constexpr
    #define CYTEXYR_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
#endif

#endif // CYTEXYR_SHARED_GPU_COMMON_H
