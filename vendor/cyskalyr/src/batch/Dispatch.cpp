// CySkalyr - batch/Dispatch.cpp
// Public entry points of the batch kernels: they pick the table of the active instruction set
// (once, lazily) and hand it plain arrays. This file is compiled for the baseline of the
// architecture; the kernels themselves live in src/kernels/, one translation unit per tier.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#include "cyskalyr/batch/Dispatch.h"

#include "cyskalyr/batch/ArrayMath.h"
#include "cyskalyr/batch/Kernels.h"
#include "cyskalyr/core/FastMath.h"
#include "cyskalyr/core/Math.h"
#include "cyskalyr/core/detail/MathTables.h"

#include "../kernels/KernelTable.h"
#include "../core/Insight.h"

#include "cysokl/diag/Assert.h"

#include <atomic>
#include <bit>

// CYSKALYR_KERNELS_X64 / CYSKALYR_KERNELS_NEON are set by cmake/KernelFlags.cmake together with
// the list of kernel sources, so that this file and the build always agree.
#if !defined(CYSKALYR_KERNELS_X64)
#define CYSKALYR_KERNELS_X64 0
#endif
#if !defined(CYSKALYR_KERNELS_NEON)
#define CYSKALYR_KERNELS_NEON 0
#endif

namespace cyskalyr {

namespace {

using cysokl::CpuBackend;
using kernels::KernelTable;

CYSKALYR_TRACE_VALUE_DEFINE(kBatchElements, "CySkalyr/BatchElements", "elements", UInt64);

// The kernels see the public types as plain arrays of their components.
static_assert(sizeof(Vec3) == 3 * sizeof(f32) && sizeof(Vec4) == 4 * sizeof(f32) && sizeof(DVec3) == 3 * sizeof(f64));
static_assert(sizeof(Mat3x4) == 12 * sizeof(f32) && sizeof(Mat4) == 16 * sizeof(f32));
static_assert(sizeof(std::uint64_t) == sizeof(u64) && sizeof(std::size_t) == sizeof(usize));

struct Selection {
    const KernelTable* table; ///< KernelArithmetic::Exact
    const KernelTable* fused; ///< KernelArithmetic::Fused: `table` again on a tier without fused multiply-add
    CpuBackend backend;
};

/// The kernels of one tier, or nullptr when the library has none for it.
[[nodiscard]] const KernelTable* tableOf(CpuBackend backend) noexcept {
    switch (backend) {
    case CpuBackend::Scalar: return &kernels::scalar::table();
#if CYSKALYR_KERNELS_X64
    case CpuBackend::Sse2: return &kernels::sse2::table();
    case CpuBackend::Sse42: return &kernels::sse42::table();
    case CpuBackend::Avx2: return &kernels::avx2::table();
    case CpuBackend::Avx512: return &kernels::avx512::table();
#endif
#if CYSKALYR_KERNELS_NEON
    case CpuBackend::Neon: return &kernels::neon::table();
#endif
    default: return nullptr;
    }
}

/// The fused multiply-add kernels of one tier, or nullptr when the tier has none.
[[nodiscard]] const KernelTable* fusedTableOf(CpuBackend backend) noexcept {
    switch (backend) {
#if CYSKALYR_KERNELS_X64
    case CpuBackend::Avx2: return &kernels::avx2fma::table();
    case CpuBackend::Avx512: return &kernels::avx512fma::table();
#endif
#if CYSKALYR_KERNELS_NEON
    case CpuBackend::Neon: return &kernels::neonfma::table();
#endif
    default: return nullptr;
    }
}

/// The best tier with kernels that `active` allows. cysokl only reports tiers the CPU and the
/// operating system support, and its tiers are ordered inside one family.
[[nodiscard]] Selection selectionFor(CpuBackend active) noexcept {
#if CYSKALYR_KERNELS_NEON
    if (active == CpuBackend::Sve) {
        active = CpuBackend::Neon;
    }
#endif
    if (const KernelTable* table = tableOf(active)) {
        const KernelTable* fused = fusedTableOf(active);
        return {table, fused != nullptr ? fused : table, active};
    }
    return {&kernels::scalar::table(), &kernels::scalar::table(), CpuBackend::Scalar};
}

// The table and its tier are published as one pointer to an immutable Selection, so a reader
// never sees one without the other.
[[nodiscard]] const Selection* storedSelection(CpuBackend active) noexcept {
    static const Selection kSelections[] = {
        selectionFor(CpuBackend::Scalar), selectionFor(CpuBackend::Sse2),   selectionFor(CpuBackend::Sse42),
        selectionFor(CpuBackend::Avx2),   selectionFor(CpuBackend::Avx512), selectionFor(CpuBackend::Neon),
        selectionFor(CpuBackend::Sve),
    };
    const usize index = static_cast<usize>(active);
    return &kSelections[index < sizeof(kSelections) / sizeof(kSelections[0]) ? index : 0];
}

std::atomic<const Selection*> gSelection{nullptr};

[[nodiscard]] const Selection& select() noexcept {
    const Selection* selection = storedSelection(cysokl::activeCpuBackend());
    gSelection.store(selection, std::memory_order_release);
    return *selection;
}

[[nodiscard]] const Selection& current() noexcept {
    if (const Selection* selection = gSelection.load(std::memory_order_acquire)) {
        return *selection;
    }
    return select();
}

[[nodiscard]] const KernelTable& active(KernelArithmetic arithmetic = KernelArithmetic::Exact) noexcept {
    const Selection& selection = current();
    return arithmetic == KernelArithmetic::Fused ? *selection.fused : *selection.table;
}

[[nodiscard]] const f32* floats(const Vec3* p) noexcept {
    return reinterpret_cast<const f32*>(p);
}
[[nodiscard]] f32* floats(Vec3* p) noexcept {
    return reinterpret_cast<f32*>(p);
}
[[nodiscard]] const f32* floats(const Mat3x4* p) noexcept {
    return reinterpret_cast<const f32*>(p);
}
[[nodiscard]] f32* floats(Mat3x4* p) noexcept {
    return reinterpret_cast<f32*>(p);
}
[[nodiscard]] const f32* floats(const Mat4* p) noexcept {
    return reinterpret_cast<const f32*>(p);
}
[[nodiscard]] f32* floats(Mat4* p) noexcept {
    return reinterpret_cast<f32*>(p);
}

/// The top three rows of an affine Mat4, in the row layout of a Mat3x4.
struct Rows {
    f32 m[12];
};
[[nodiscard]] Rows rowsOf(const Mat4& m) noexcept {
    return {{m.c0.x, m.c1.x, m.c2.x, m.c3.x, m.c0.y, m.c1.y, m.c2.y, m.c3.y, m.c0.z, m.c1.z, m.c2.z, m.c3.z}};
}

/// The six planes as 6 x (normal.x, normal.y, normal.z, d).
struct Planes {
    f32 p[4 * kFrustumPlaneCount];
};
[[nodiscard]] Planes planesOf(const Frustum& frustum) noexcept {
    Planes planes;
    for (usize i = 0; i < kFrustumPlaneCount; ++i) {
        planes.p[4 * i] = frustum.planes[i].normal.x;
        planes.p[4 * i + 1] = frustum.planes[i].normal.y;
        planes.p[4 * i + 2] = frustum.planes[i].normal.z;
        planes.p[4 * i + 3] = frustum.planes[i].d;
    }
    return planes;
}

// The constants of the exact f32 elementary functions, for the array kernels (ArrayMath.inl).
[[nodiscard]] constexpr kernels::ElementaryConstants makeElementaryConstants() noexcept {
    namespace t = detail::tables;
    kernels::ElementaryConstants c{};
    c.twoOverPi = t::kTwoOverPiF64;
    c.pio2[0] = t::kPio2_1;
    c.pio2[1] = t::kPio2_2;
    c.pio2[2] = t::kPio2_3;
    for (usize i = 0; i < 6; ++i) {
        c.sinCoefficients[i] = t::kSinCoefficients[i];
        c.cosCoefficients[i] = t::kCosCoefficients[i];
    }
    c.invLn2 = t::kInvLn2F64;
    c.ln2Hi = t::kLn2Hi;
    c.ln2Lo = t::kLn2Lo;
    for (usize i = 0; i < 12; ++i) {
        c.expCoefficients[i] = t::kExpCoefficients[i];
    }
    for (usize i = 0; i < 13; ++i) {
        c.logCoefficients[i] = t::kLogCoefficients[i];
    }
    c.ln2PairHi = t::kLn2PairHi;
    c.ln2PairLo = t::kLn2PairLo;
    c.invLn2PairHi = t::kInvLn2PairHi;
    return c;
}

constexpr kernels::ElementaryConstants kElementary = makeElementaryConstants();

// The scalar functions the array kernels hand their out-of-domain elements to.
f32 scalarSin(f32 x) noexcept {
    return cyskalyr::sin(x);
}
f32 scalarCos(f32 x) noexcept {
    return cyskalyr::cos(x);
}
void scalarSinCos(f32 x, f32* sine, f32* cosine) noexcept {
    const SinCos<f32> result = cyskalyr::sinCos(x);
    *sine = result.sin;
    *cosine = result.cos;
}
f32 scalarExp(f32 x) noexcept {
    return cyskalyr::exp(x);
}
f32 scalarExp2(f32 x) noexcept {
    return cyskalyr::exp2(x);
}
f32 scalarLog(f32 x) noexcept {
    return cyskalyr::log(x);
}
f32 scalarLog2(f32 x) noexcept {
    return cyskalyr::log2(x);
}
f32 fastSin(f32 x) noexcept {
    return fast::sin(x);
}
f32 fastCos(f32 x) noexcept {
    return fast::cos(x);
}
void fastSinCos(f32 x, f32* sine, f32* cosine) noexcept {
    const SinCos<f32> result = fast::sinCos(x);
    *sine = result.sin;
    *cosine = result.cos;
}
f32 fastExp(f32 x) noexcept {
    return fast::exp(x);
}
f32 fastExp2(f32 x) noexcept {
    return fast::exp2(x);
}
f32 fastLog(f32 x) noexcept {
    return fast::log(x);
}
f32 fastLog2(f32 x) noexcept {
    return fast::log2(x);
}

[[nodiscard]] usize countBits(const u64* bits, usize count) noexcept {
    usize total = 0;
    for (usize word = 0; word < visibilityWordCount(count); ++word) {
        total += static_cast<usize>(std::popcount(bits[word]));
    }
    return total;
}

} // namespace

// ---------------------------------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------------------------------
cysokl::CpuBackend selectKernels() noexcept {
    return select().backend;
}

cysokl::CpuBackend activeKernelBackend() noexcept {
    return current().backend;
}

bool hasKernelBackend(cysokl::CpuBackend backend) noexcept {
    return tableOf(backend) != nullptr && cysokl::cpuInfo().supports(backend);
}

bool fusedKernelsAvailable() noexcept {
    const Selection& selection = current();
    return selection.fused != selection.table;
}

// ---------------------------------------------------------------------------------------------------
// Points and directions
// ---------------------------------------------------------------------------------------------------
void transformPoints(const Mat3x4& m, const Vec3* in, Vec3* out, usize count, KernelArithmetic arithmetic) noexcept {
    CYSKALYR_TRACE_SCOPE("CySkalyr/transformPoints/Mat3x4.AoS");
    CYSKALYR_TRACE_VALUE_SET(kBatchElements, count);
    CY_ASSERT_MSG(count == 0 || (in != nullptr && out != nullptr), "transformPoints: null array");
    active(arithmetic).transformPoints(floats(&m), floats(in), floats(out), count);
}

void transformVectors(const Mat3x4& m, const Vec3* in, Vec3* out, usize count, KernelArithmetic arithmetic) noexcept {
    CYSKALYR_TRACE_SCOPE("CySkalyr/transformVectors/Mat3x4.AoS");
    CYSKALYR_TRACE_VALUE_SET(kBatchElements, count);
    CY_ASSERT_MSG(count == 0 || (in != nullptr && out != nullptr), "transformVectors: null array");
    active(arithmetic).transformVectors(floats(&m), floats(in), floats(out), count);
}

void transformPoints(const Mat4& m, const Vec3* in, Vec3* out, usize count, KernelArithmetic arithmetic) noexcept {
    CYSKALYR_TRACE_SCOPE("CySkalyr/transformPoints/Mat4.AoS");
    CYSKALYR_TRACE_VALUE_SET(kBatchElements, count);
    CY_ASSERT_MSG(count == 0 || (in != nullptr && out != nullptr), "transformPoints: null array");
    const Rows rows = rowsOf(m);
    active(arithmetic).transformPoints(rows.m, floats(in), floats(out), count);
}

void transformVectors(const Mat4& m, const Vec3* in, Vec3* out, usize count, KernelArithmetic arithmetic) noexcept {
    CYSKALYR_TRACE_SCOPE("CySkalyr/transformVectors/Mat4.AoS");
    CYSKALYR_TRACE_VALUE_SET(kBatchElements, count);
    CY_ASSERT_MSG(count == 0 || (in != nullptr && out != nullptr), "transformVectors: null array");
    const Rows rows = rowsOf(m);
    active(arithmetic).transformVectors(rows.m, floats(in), floats(out), count);
}

void transformPoints(const Mat3x4& m, const ConstVec3Soa& in, const Vec3Soa& out, usize count,
                     KernelArithmetic arithmetic) noexcept {
    CYSKALYR_TRACE_SCOPE("CySkalyr/transformPoints/Mat3x4.SoA");
    CYSKALYR_TRACE_VALUE_SET(kBatchElements, count);
    CY_ASSERT_MSG(count == 0 || (in.x != nullptr && in.y != nullptr && in.z != nullptr && out.x != nullptr &&
                                 out.y != nullptr && out.z != nullptr),
                  "transformPoints: null array");
    active(arithmetic).transformPointsSoa(floats(&m), in.x, in.y, in.z, out.x, out.y, out.z, count);
}

void transformVectors(const Mat3x4& m, const ConstVec3Soa& in, const Vec3Soa& out, usize count,
                      KernelArithmetic arithmetic) noexcept {
    CYSKALYR_TRACE_SCOPE("CySkalyr/transformVectors/Mat3x4.SoA");
    CYSKALYR_TRACE_VALUE_SET(kBatchElements, count);
    CY_ASSERT_MSG(count == 0 || (in.x != nullptr && in.y != nullptr && in.z != nullptr && out.x != nullptr &&
                                 out.y != nullptr && out.z != nullptr),
                  "transformVectors: null array");
    active(arithmetic).transformVectorsSoa(floats(&m), in.x, in.y, in.z, out.x, out.y, out.z, count);
}

void transformPointsToClip(const Mat4& m, const Vec3* in, Vec4* out, usize count, KernelArithmetic arithmetic) noexcept {
    CYSKALYR_TRACE_SCOPE("CySkalyr/transformPointsToClip/Mat4.AoS");
    CYSKALYR_TRACE_VALUE_SET(kBatchElements, count);
    CY_ASSERT_MSG(count == 0 || (in != nullptr && out != nullptr), "transformPointsToClip: null array");
    active(arithmetic).transformPointsToClip(floats(&m), floats(in), reinterpret_cast<f32*>(out), count);
}

void translatePoints(const ConstVec3Soa& in, const Vec3& offset, const Vec3Soa& out, usize count) noexcept {
    CYSKALYR_TRACE_SCOPE("CySkalyr/translatePoints/SoA");
    CYSKALYR_TRACE_VALUE_SET(kBatchElements, count);
    CY_ASSERT_MSG(count == 0 || (in.x != nullptr && in.y != nullptr && in.z != nullptr && out.x != nullptr &&
                                 out.y != nullptr && out.z != nullptr),
                  "translatePoints: null array");
    const f32 fixed[3] = {offset.x, offset.y, offset.z};
    active().translatePointsSoa(in.x, in.y, in.z, fixed, out.x, out.y, out.z, count);
}

// ---------------------------------------------------------------------------------------------------
// Matrix products
// ---------------------------------------------------------------------------------------------------
void multiply(const Mat4* a, const Mat4* b, Mat4* out, usize count, KernelArithmetic arithmetic) noexcept {
    CYSKALYR_TRACE_SCOPE("CySkalyr/multiply/Mat4.ArrayArray");
    CYSKALYR_TRACE_VALUE_SET(kBatchElements, count);
    CY_ASSERT_MSG(count == 0 || (a != nullptr && b != nullptr && out != nullptr), "multiply: null array");
    active(arithmetic).multiplyMat4(floats(a), 16, floats(b), 16, floats(out), count);
}

void multiply(const Mat4& a, const Mat4* b, Mat4* out, usize count, KernelArithmetic arithmetic) noexcept {
    CYSKALYR_TRACE_SCOPE("CySkalyr/multiply/Mat4.FixedArray");
    CYSKALYR_TRACE_VALUE_SET(kBatchElements, count);
    CY_ASSERT_MSG(count == 0 || (b != nullptr && out != nullptr), "multiply: null array");
    const Mat4 fixed = a; // `a` may be an element of `out`
    active(arithmetic).multiplyMat4(floats(&fixed), 0, floats(b), 16, floats(out), count);
}

void multiply(const Mat4* a, const Mat4& b, Mat4* out, usize count, KernelArithmetic arithmetic) noexcept {
    CYSKALYR_TRACE_SCOPE("CySkalyr/multiply/Mat4.ArrayFixed");
    CYSKALYR_TRACE_VALUE_SET(kBatchElements, count);
    CY_ASSERT_MSG(count == 0 || (a != nullptr && out != nullptr), "multiply: null array");
    const Mat4 fixed = b;
    active(arithmetic).multiplyMat4(floats(a), 16, floats(&fixed), 0, floats(out), count);
}

void multiply(const Mat3x4* a, const Mat3x4* b, Mat3x4* out, usize count, KernelArithmetic arithmetic) noexcept {
    CYSKALYR_TRACE_SCOPE("CySkalyr/multiply/Mat3x4.ArrayArray");
    CYSKALYR_TRACE_VALUE_SET(kBatchElements, count);
    CY_ASSERT_MSG(count == 0 || (a != nullptr && b != nullptr && out != nullptr), "multiply: null array");
    active(arithmetic).multiplyMat3x4(floats(a), 12, floats(b), 12, floats(out), count);
}

void multiply(const Mat3x4& a, const Mat3x4* b, Mat3x4* out, usize count, KernelArithmetic arithmetic) noexcept {
    CYSKALYR_TRACE_SCOPE("CySkalyr/multiply/Mat3x4.FixedArray");
    CYSKALYR_TRACE_VALUE_SET(kBatchElements, count);
    CY_ASSERT_MSG(count == 0 || (b != nullptr && out != nullptr), "multiply: null array");
    const Mat3x4 fixed = a;
    active(arithmetic).multiplyMat3x4(floats(&fixed), 0, floats(b), 12, floats(out), count);
}

void multiply(const Mat3x4* a, const Mat3x4& b, Mat3x4* out, usize count, KernelArithmetic arithmetic) noexcept {
    CYSKALYR_TRACE_SCOPE("CySkalyr/multiply/Mat3x4.ArrayFixed");
    CYSKALYR_TRACE_VALUE_SET(kBatchElements, count);
    CY_ASSERT_MSG(count == 0 || (a != nullptr && out != nullptr), "multiply: null array");
    const Mat3x4 fixed = b;
    active(arithmetic).multiplyMat3x4(floats(a), 12, floats(&fixed), 0, floats(out), count);
}

// ---------------------------------------------------------------------------------------------------
// Large world coordinates
// ---------------------------------------------------------------------------------------------------
void worldToCameraRelative(const DVec3* world, const DVec3& origin, Vec3* out, usize count) noexcept {
    CYSKALYR_TRACE_SCOPE("CySkalyr/worldToCameraRelative/AoS");
    CYSKALYR_TRACE_VALUE_SET(kBatchElements, count);
    CY_ASSERT_MSG(count == 0 || (world != nullptr && out != nullptr), "worldToCameraRelative: null array");
    const f64 fixed[3] = {origin.x, origin.y, origin.z};
    active().worldToCameraRelative(reinterpret_cast<const f64*>(world), fixed, floats(out), count);
}

void worldToCameraRelative(const ConstDVec3Soa& world, const DVec3& origin, const Vec3Soa& out, usize count) noexcept {
    CYSKALYR_TRACE_SCOPE("CySkalyr/worldToCameraRelative/SoA");
    CYSKALYR_TRACE_VALUE_SET(kBatchElements, count);
    CY_ASSERT_MSG(count == 0 || (world.x != nullptr && world.y != nullptr && world.z != nullptr && out.x != nullptr &&
                                 out.y != nullptr && out.z != nullptr),
                  "worldToCameraRelative: null array");
    const f64 fixed[3] = {origin.x, origin.y, origin.z};
    active().worldToCameraRelativeSoa(world.x, world.y, world.z, fixed, out.x, out.y, out.z, count);
}

// ---------------------------------------------------------------------------------------------------
// Frustum culling
// ---------------------------------------------------------------------------------------------------
usize cullAabbs(const Frustum& frustum, const ConstAabbSoa& boxes, u64* visibleBits, usize count,
                KernelArithmetic arithmetic) noexcept {
    CYSKALYR_TRACE_SCOPE("CySkalyr/cullAabbs/SoA");
    CYSKALYR_TRACE_VALUE_SET(kBatchElements, count);
    CY_ASSERT_MSG(count == 0 || (boxes.centerX != nullptr && boxes.centerY != nullptr && boxes.centerZ != nullptr &&
                                 boxes.extentX != nullptr && boxes.extentY != nullptr && boxes.extentZ != nullptr &&
                                 visibleBits != nullptr),
                  "cullAabbs: null array");
    const Planes planes = planesOf(frustum);
    active(arithmetic).cullAabbs(planes.p, boxes.centerX, boxes.centerY, boxes.centerZ, boxes.extentX, boxes.extentY,
                       boxes.extentZ, visibleBits, count);
    return countBits(visibleBits, count);
}

usize cullSpheres(const Frustum& frustum, const ConstSphereSoa& spheres, u64* visibleBits, usize count,
                  KernelArithmetic arithmetic) noexcept {
    CYSKALYR_TRACE_SCOPE("CySkalyr/cullSpheres/SoA");
    CYSKALYR_TRACE_VALUE_SET(kBatchElements, count);
    CY_ASSERT_MSG(count == 0 || (spheres.centerX != nullptr && spheres.centerY != nullptr &&
                                 spheres.centerZ != nullptr && spheres.radius != nullptr && visibleBits != nullptr),
                  "cullSpheres: null array");
    const Planes planes = planesOf(frustum);
    active(arithmetic).cullSpheres(planes.p, spheres.centerX, spheres.centerY, spheres.centerZ, spheres.radius, visibleBits,
                         count);
    return countBits(visibleBits, count);
}

usize cullSpheresAndCones(const Frustum& frustum, const ConstSphereSoa& spheres, const ConstConeSoa& cones,
                          const Vec3& viewpoint, u64* visibleBits, usize count,
                          KernelArithmetic arithmetic) noexcept {
    CYSKALYR_TRACE_SCOPE("CySkalyr/cullSpheresAndCones/SoA");
    CYSKALYR_TRACE_VALUE_SET(kBatchElements, count);
    CY_ASSERT_MSG(count == 0 || (spheres.centerX != nullptr && spheres.centerY != nullptr &&
                                 spheres.centerZ != nullptr && spheres.radius != nullptr && cones.axisX != nullptr &&
                                 cones.axisY != nullptr && cones.axisZ != nullptr && cones.cutoff != nullptr &&
                                 visibleBits != nullptr),
                  "cullSpheresAndCones: null array");
    const Planes planes = planesOf(frustum);
    const f32 eye[3] = {viewpoint.x, viewpoint.y, viewpoint.z};
    active(arithmetic).cullSpheresAndCones(planes.p, spheres.centerX, spheres.centerY, spheres.centerZ, spheres.radius,
                                           cones.axisX, cones.axisY, cones.axisZ, cones.cutoff, eye, visibleBits,
                                           count);
    return countBits(visibleBits, count);
}

usize cullSpheres(const Frustum& frustum, const ConstFloat4Records& spheres, u64* visibleBits, usize count,
                  KernelArithmetic arithmetic) noexcept {
    CYSKALYR_TRACE_SCOPE("CySkalyr/cullSpheres/Records");
    CYSKALYR_TRACE_VALUE_SET(kBatchElements, count);
    CY_ASSERT_MSG(count == 0 || (spheres.first != nullptr && visibleBits != nullptr), "cullSpheres: null array");
    CY_ASSERT_MSG(spheres.stride % alignof(f32) == 0, "cullSpheres: the stride must be a multiple of 4 bytes");
    const Planes planes = planesOf(frustum);
    active(arithmetic).cullSphereRecords(planes.p, spheres.first, spheres.stride, visibleBits, count);
    return countBits(visibleBits, count);
}

usize cullSpheresAndCones(const Frustum& frustum, const ConstFloat4Records& spheres, const ConstFloat4Records& cones,
                          const Vec3& viewpoint, u64* visibleBits, usize count,
                          KernelArithmetic arithmetic) noexcept {
    CYSKALYR_TRACE_SCOPE("CySkalyr/cullSpheresAndCones/Records");
    CYSKALYR_TRACE_VALUE_SET(kBatchElements, count);
    CY_ASSERT_MSG(count == 0 || (spheres.first != nullptr && cones.first != nullptr && visibleBits != nullptr),
                  "cullSpheresAndCones: null array");
    CY_ASSERT_MSG(spheres.stride % alignof(f32) == 0 && cones.stride % alignof(f32) == 0,
                  "cullSpheresAndCones: the strides must be multiples of 4 bytes");
    const Planes planes = planesOf(frustum);
    const f32 eye[3] = {viewpoint.x, viewpoint.y, viewpoint.z};
    active(arithmetic).cullSphereAndConeRecords(planes.p, spheres.first, spheres.stride, cones.first, cones.stride,
                                                eye, visibleBits, count);
    return countBits(visibleBits, count);
}

// ---------------------------------------------------------------------------------------------------
// Bounds of a cloud of points
// ---------------------------------------------------------------------------------------------------
Aabb boundsOfPoints(const ConstVec3Soa& points, usize count) noexcept {
    CYSKALYR_TRACE_SCOPE("CySkalyr/boundsOfPoints/SoA");
    CYSKALYR_TRACE_VALUE_SET(kBatchElements, count);
    CY_ASSERT_MSG(count == 0 || (points.x != nullptr && points.y != nullptr && points.z != nullptr),
                  "boundsOfPoints: null array");
    // Lower x, y, z then upper x, y, z; the last value carries +infinity into the kernel.
    f32 bounds[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, Constants<f32>::infinity};
    active().boundsOfPoints(points.x, points.y, points.z, count, bounds);
    return Aabb{Vec3{bounds[0], bounds[1], bounds[2]}, Vec3{bounds[3], bounds[4], bounds[5]}};
}

f32 maxDistanceSquared(const ConstVec3Soa& points, usize count, const Vec3& center) noexcept {
    CYSKALYR_TRACE_SCOPE("CySkalyr/maxDistanceSquared/SoA");
    CYSKALYR_TRACE_VALUE_SET(kBatchElements, count);
    CY_ASSERT_MSG(count == 0 || (points.x != nullptr && points.y != nullptr && points.z != nullptr),
                  "maxDistanceSquared: null array");
    const f32 fixed[3] = {center.x, center.y, center.z};
    return active().maxDistanceSquared(points.x, points.y, points.z, count, fixed);
}

void boundsOfPointRanges(const ConstVec3Soa& points, const u32* offsets, const u32* counts, usize rangeCount,
                         Aabb* outBoxes, f32* outRadiusSquared) noexcept {
    CYSKALYR_TRACE_SCOPE("CySkalyr/boundsOfPointRanges/SoA");
    CYSKALYR_TRACE_VALUE_SET(kBatchElements, rangeCount);
    CY_ASSERT_MSG(rangeCount == 0 || (offsets != nullptr && counts != nullptr && outBoxes != nullptr &&
                                      outRadiusSquared != nullptr),
                  "boundsOfPointRanges: null array");
    // A box is six f32: lower x, y, z then upper x, y, z, as the kernel writes them.
    static_assert(sizeof(Aabb) == 6 * sizeof(f32) && alignof(Aabb) == alignof(f32));
    const f32 infinity = Constants<f32>::infinity;
    active().boundsOfPointRanges(points.x, points.y, points.z, offsets, counts, rangeCount, &infinity,
                                 reinterpret_cast<f32*>(outBoxes), outRadiusSquared);
}

// ---------------------------------------------------------------------------------------------------
// Elementary functions over arrays
// ---------------------------------------------------------------------------------------------------
void sin(const f32* in, f32* out, usize count) noexcept {
    CYSKALYR_TRACE_SCOPE("CySkalyr/sin/Array");
    CYSKALYR_TRACE_VALUE_SET(kBatchElements, count);
    CY_ASSERT_MSG(count == 0 || (in != nullptr && out != nullptr), "sin: null array");
    active().sinArray(kElementary, in, out, count, &scalarSin);
}

void cos(const f32* in, f32* out, usize count) noexcept {
    CYSKALYR_TRACE_SCOPE("CySkalyr/cos/Array");
    CYSKALYR_TRACE_VALUE_SET(kBatchElements, count);
    CY_ASSERT_MSG(count == 0 || (in != nullptr && out != nullptr), "cos: null array");
    active().cosArray(kElementary, in, out, count, &scalarCos);
}

void sinCos(const f32* in, f32* sines, f32* cosines, usize count) noexcept {
    CYSKALYR_TRACE_SCOPE("CySkalyr/sinCos/Array");
    CYSKALYR_TRACE_VALUE_SET(kBatchElements, count);
    CY_ASSERT_MSG(count == 0 || (in != nullptr && sines != nullptr && cosines != nullptr), "sinCos: null array");
    CY_ASSERT_MSG(count == 0 || sines != cosines, "sinCos: sines and cosines must be different arrays");
    active().sinCosArray(kElementary, in, sines, cosines, count, &scalarSinCos);
}

void exp(const f32* in, f32* out, usize count) noexcept {
    CYSKALYR_TRACE_SCOPE("CySkalyr/exp/Array");
    CYSKALYR_TRACE_VALUE_SET(kBatchElements, count);
    CY_ASSERT_MSG(count == 0 || (in != nullptr && out != nullptr), "exp: null array");
    active().expArray(kElementary, in, out, count, &scalarExp);
}

void exp2(const f32* in, f32* out, usize count) noexcept {
    CYSKALYR_TRACE_SCOPE("CySkalyr/exp2/Array");
    CYSKALYR_TRACE_VALUE_SET(kBatchElements, count);
    CY_ASSERT_MSG(count == 0 || (in != nullptr && out != nullptr), "exp2: null array");
    active().exp2Array(kElementary, in, out, count, &scalarExp2);
}

void log(const f32* in, f32* out, usize count) noexcept {
    CYSKALYR_TRACE_SCOPE("CySkalyr/log/Array");
    CYSKALYR_TRACE_VALUE_SET(kBatchElements, count);
    CY_ASSERT_MSG(count == 0 || (in != nullptr && out != nullptr), "log: null array");
    active().logArray(kElementary, in, out, count, &scalarLog);
}

void log2(const f32* in, f32* out, usize count) noexcept {
    CYSKALYR_TRACE_SCOPE("CySkalyr/log2/Array");
    CYSKALYR_TRACE_VALUE_SET(kBatchElements, count);
    CY_ASSERT_MSG(count == 0 || (in != nullptr && out != nullptr), "log2: null array");
    active().log2Array(kElementary, in, out, count, &scalarLog2);
}

// The fast variants run in the fused units where the CPU has them (a fused multiply-add per step).
void fast::sin(const f32* in, f32* out, usize count) noexcept {
    CYSKALYR_TRACE_SCOPE("CySkalyr/fast::sin/Array");
    CYSKALYR_TRACE_VALUE_SET(kBatchElements, count);
    CY_ASSERT_MSG(count == 0 || (in != nullptr && out != nullptr), "fast::sin: null array");
    active(KernelArithmetic::Fused).fastSinArray(in, out, count, &fastSin);
}

void fast::cos(const f32* in, f32* out, usize count) noexcept {
    CYSKALYR_TRACE_SCOPE("CySkalyr/fast::cos/Array");
    CYSKALYR_TRACE_VALUE_SET(kBatchElements, count);
    CY_ASSERT_MSG(count == 0 || (in != nullptr && out != nullptr), "fast::cos: null array");
    active(KernelArithmetic::Fused).fastCosArray(in, out, count, &fastCos);
}

void fast::sinCos(const f32* in, f32* sines, f32* cosines, usize count) noexcept {
    CYSKALYR_TRACE_SCOPE("CySkalyr/fast::sinCos/Array");
    CYSKALYR_TRACE_VALUE_SET(kBatchElements, count);
    CY_ASSERT_MSG(count == 0 || (in != nullptr && sines != nullptr && cosines != nullptr),
                  "fast::sinCos: null array");
    CY_ASSERT_MSG(count == 0 || sines != cosines, "fast::sinCos: sines and cosines must be different arrays");
    active(KernelArithmetic::Fused).fastSinCosArray(in, sines, cosines, count, &fastSinCos);
}

void fast::exp(const f32* in, f32* out, usize count) noexcept {
    CYSKALYR_TRACE_SCOPE("CySkalyr/fast::exp/Array");
    CYSKALYR_TRACE_VALUE_SET(kBatchElements, count);
    CY_ASSERT_MSG(count == 0 || (in != nullptr && out != nullptr), "fast::exp: null array");
    active(KernelArithmetic::Fused).fastExpArray(in, out, count, &fastExp);
}

void fast::exp2(const f32* in, f32* out, usize count) noexcept {
    CYSKALYR_TRACE_SCOPE("CySkalyr/fast::exp2/Array");
    CYSKALYR_TRACE_VALUE_SET(kBatchElements, count);
    CY_ASSERT_MSG(count == 0 || (in != nullptr && out != nullptr), "fast::exp2: null array");
    active(KernelArithmetic::Fused).fastExp2Array(in, out, count, &fastExp2);
}

void fast::log(const f32* in, f32* out, usize count) noexcept {
    CYSKALYR_TRACE_SCOPE("CySkalyr/fast::log/Array");
    CYSKALYR_TRACE_VALUE_SET(kBatchElements, count);
    CY_ASSERT_MSG(count == 0 || (in != nullptr && out != nullptr), "fast::log: null array");
    active(KernelArithmetic::Fused).fastLogArray(in, out, count, &fastLog);
}

void fast::log2(const f32* in, f32* out, usize count) noexcept {
    CYSKALYR_TRACE_SCOPE("CySkalyr/fast::log2/Array");
    CYSKALYR_TRACE_VALUE_SET(kBatchElements, count);
    CY_ASSERT_MSG(count == 0 || (in != nullptr && out != nullptr), "fast::log2: null array");
    active(KernelArithmetic::Fused).fastLog2Array(in, out, count, &fastLog2);
}

// ---------------------------------------------------------------------------------------------------
// Bounding-volume queries
// ---------------------------------------------------------------------------------------------------
namespace detail {

usize intersectAabbsKernel(const RaySlabs& slabs, f32 maxDistance, const ConstBoundsSoa& boxes, f32* entryOut,
                           u64* hitBits, usize count) noexcept {
    CYSKALYR_TRACE_SCOPE("CySkalyr/intersectAabbsKernel/SoA");
    CYSKALYR_TRACE_VALUE_SET(kBatchElements, count);
    CY_ASSERT_MSG(count == 0 || (hasArrays(boxes) && entryOut != nullptr && hitBits != nullptr),
                  "intersectAabbs: null array");
    // Origin, inverse direction, maximum distance, and the entry stored for a box that is missed.
    const f32 ray[8] = {slabs.origin.x,
                        slabs.origin.y,
                        slabs.origin.z,
                        slabs.inverseDirection.x,
                        slabs.inverseDirection.y,
                        slabs.inverseDirection.z,
                        maxDistance,
                        Constants<f32>::infinity};
    active().intersectAabbs(ray, boxes.lowerX, boxes.lowerY, boxes.lowerZ, boxes.upperX, boxes.upperY, boxes.upperZ,
                            entryOut, hitBits, count);
    return countBits(hitBits, count);
}

usize overlapAabbsKernel(const Aabb& query, const ConstBoundsSoa& boxes, u64* overlapBits, usize count) noexcept {
    CYSKALYR_TRACE_SCOPE("CySkalyr/overlapAabbsKernel/SoA");
    CYSKALYR_TRACE_VALUE_SET(kBatchElements, count);
    CY_ASSERT_MSG(count == 0 || (hasArrays(boxes) && overlapBits != nullptr), "overlapAabbs: null array");
    if (query.isEmpty()) { // overlaps() is false for an empty box, whatever the other one
        for (usize word = 0; word < visibilityWordCount(count); ++word) {
            overlapBits[word] = 0;
        }
        return 0;
    }
    const f32 lower[3] = {query.lower.x, query.lower.y, query.lower.z};
    const f32 upper[3] = {query.upper.x, query.upper.y, query.upper.z};
    active().overlapAabbs(lower, upper, boxes.lowerX, boxes.lowerY, boxes.lowerZ, boxes.upperX, boxes.upperY,
                          boxes.upperZ, overlapBits, count);
    return countBits(overlapBits, count);
}

} // namespace detail

} // namespace cyskalyr
