// CySkalyr - batch/Kernels.h
// Batch kernels: the same operation on a whole array, with the widest instruction set of the
// machine (SSE2, SSE4.2, AVX2, AVX-512 on x86-64; NEON on ARM64; scalar elsewhere).
//
//   transformPoints(worldFromLocal, localPositions, worldPositions, count);        // Mat3x4 * Vec3[]
//   multiply(viewProjection, worldMatrices, clipMatrices, count);                  // Mat4 * Mat4[]
//   worldToCameraRelative(worldPositions, cameraOrigin, renderPositions, count);   // f64 -> f32
//   u64 bits[64];                                                                  // 4096 boxes
//   const usize visible = cullAabbs(frustum, boxes, bits, 4096);
//   if (isVisible(bits, i)) { ... }
//   const usize hits = intersectAabbs(raySlabs(ray), nearest, nodeBoxes, entries, &mask, 8);   // BVH node
//   const usize near = overlapAabbs(queryBox, nodeBoxes, &mask, 8);
//
// The instruction set is chosen once, at the first call, from cysokl::activeCpuBackend() (see
// batch/Dispatch.h). The library is built for the baseline of its architecture: only the kernel
// translation units use the wider instructions, and only on machines that have them.
//
// Results are IDENTICAL on every instruction set, bit for bit, and identical to the one-element
// functions (transformPoint, operator*, toCameraRelative, overlaps ...) applied in a loop: the
// kernels perform the same IEEE operations in the same order, with no fused multiply-add. The
// only exception is the payload and sign of a NaN result, which may differ.
//
// That is KernelArithmetic::Exact, the default. Every kernel that multiplies also accepts
// KernelArithmetic::Fused as its last argument, for work whose result does not have to be reproduced
// elsewhere (what is only drawn: culling, particles, debug shapes):
//
//   const usize visible = cullAabbs(frustum, boxes, bits, count, KernelArithmetic::Fused);
//
// See `KernelArithmetic` below for what it changes and what it keeps.
//
// Arrays: any length (0 included), any alignment, nothing is read or written past `count`
// elements. `out` may be exactly `in` (in-place) where the element types match; partially
// overlapping arrays are not supported. The kernels are thread-safe and never allocate.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cyskalyr/core/Config.h"
#include "cyskalyr/core/Constants.h"
#include "cyskalyr/geom/Aabb.h"
#include "cyskalyr/geom/Frustum.h"
#include "cyskalyr/geom/NormalCone.h"
#include "cyskalyr/geom/Ray.h"
#include "cyskalyr/geom/Sphere.h"
#include "cyskalyr/linear/Forward.h"
#include "cyskalyr/linear/Mat3x4.h"
#include "cyskalyr/linear/Mat4.h"
#include "cyskalyr/linear/Vec3.h"
#include "cyskalyr/linear/Vec4.h"
#include "cyskalyr/simd/Float4.h"

#include "cysokl/diag/Assert.h"

#include <bit>
#include <cstddef>
#include <cstring>
#include <type_traits>

namespace cyskalyr {

// ---------------------------------------------------------------------------------------------------
// Exact or fused arithmetic
// ---------------------------------------------------------------------------------------------------
/// How a kernel computes its "a * b + c" steps. Chosen per call: both can be used at the same
/// time, from different threads, in the same program.
enum class KernelArithmetic : u8 {
    /// A multiplication, then an addition, each rounded: the same bits on every CPU, every
    /// instruction set and every compiler, and the same bits as the one-element functions.
    /// Use it for anything that must be reproduced: simulation, networking, replays, saved data.
    Exact = 0,
    /// One fused multiply-add where the CPU has it (AVX2, AVX-512 and NEON tiers; see
    /// fusedKernelsAvailable() in batch/Dispatch.h), rounded once: slightly faster and slightly
    /// more accurate. The result differs from Exact by a rounding error (about one unit in the
    /// last place per fused step), and a box or a sphere exactly on the edge of a frustum may be
    /// classified the other way.
    /// It is still reproducible among the fused tiers: the fusions are written by hand at fixed
    /// places (documented with each formula in src/kernels/KernelsImpl.inl), so AVX2, AVX-512 and
    /// NEON machines return the same bits as each other, whatever the compiler. On a tier
    /// without the instruction (Scalar, Sse2, Sse42) the call runs the Exact kernel.
    Fused = 1,
};

// ---------------------------------------------------------------------------------------------------
// Structure-of-arrays views (non-owning: three or more parallel arrays of `count` elements)
// ---------------------------------------------------------------------------------------------------
/// Read-only positions or directions as three arrays.
struct ConstVec3Soa {
    const f32* x = nullptr;
    const f32* y = nullptr;
    const f32* z = nullptr;
};
/// Writable positions or directions as three arrays.
struct Vec3Soa {
    f32* x = nullptr;
    f32* y = nullptr;
    f32* z = nullptr;

    [[nodiscard]] constexpr operator ConstVec3Soa() const noexcept { return {x, y, z}; } // NOLINT: by design
};
/// Read-only f64 world positions as three arrays.
struct ConstDVec3Soa {
    const f64* x = nullptr;
    const f64* y = nullptr;
    const f64* z = nullptr;
};
/// Read-only boxes given by their centres and half extents (Aabb::center() / Aabb::extents()).
struct ConstAabbSoa {
    const f32* centerX = nullptr;
    const f32* centerY = nullptr;
    const f32* centerZ = nullptr;
    const f32* extentX = nullptr;
    const f32* extentY = nullptr;
    const f32* extentZ = nullptr;
};
/// Read-only spheres.
struct ConstSphereSoa {
    const f32* centerX = nullptr;
    const f32* centerY = nullptr;
    const f32* centerZ = nullptr;
    const f32* radius = nullptr;
};
/// Read-only cones of normals (NormalCone::axis / NormalCone::cutoff), one per cluster.
struct ConstConeSoa {
    const f32* axisX = nullptr;
    const f32* axisY = nullptr;
    const f32* axisZ = nullptr;
    const f32* cutoff = nullptr;
};
/// Read-only boxes given by their two extreme corners (Aabb::lower / Aabb::upper), the layout of
/// the nodes of a bounding-volume hierarchy. (ConstAabbSoa, centre and half extents, is the
/// layout frustum culling wants.)
struct ConstBoundsSoa {
    const f32* lowerX = nullptr;
    const f32* lowerY = nullptr;
    const f32* lowerZ = nullptr;
    const f32* upperX = nullptr;
    const f32* upperY = nullptr;
    const f32* upperZ = nullptr;
};

// ---------------------------------------------------------------------------------------------------
// Points and directions
// ---------------------------------------------------------------------------------------------------
/// out[i] = transformPoint(m, in[i]).
CYSKALYR_API void transformPoints(const Mat3x4& m, const Vec3* in, Vec3* out, usize count,
                                  KernelArithmetic arithmetic = KernelArithmetic::Exact) noexcept;
/// out[i] = transformVector(m, in[i]) (linear part only, not normalised).
CYSKALYR_API void transformVectors(const Mat3x4& m, const Vec3* in, Vec3* out, usize count,
                                   KernelArithmetic arithmetic = KernelArithmetic::Exact) noexcept;
/// Same through an affine Mat4 (its last row is ignored, as in transformPoint).
CYSKALYR_API void transformPoints(const Mat4& m, const Vec3* in, Vec3* out, usize count,
                                  KernelArithmetic arithmetic = KernelArithmetic::Exact) noexcept;
CYSKALYR_API void transformVectors(const Mat4& m, const Vec3* in, Vec3* out, usize count,
                                   KernelArithmetic arithmetic = KernelArithmetic::Exact) noexcept;
/// Same on separate x / y / z arrays; each output array may be the matching input array.
CYSKALYR_API void transformPoints(const Mat3x4& m, const ConstVec3Soa& in, const Vec3Soa& out, usize count,
                                  KernelArithmetic arithmetic = KernelArithmetic::Exact) noexcept;
CYSKALYR_API void transformVectors(const Mat3x4& m, const ConstVec3Soa& in, const Vec3Soa& out, usize count,
                                   KernelArithmetic arithmetic = KernelArithmetic::Exact) noexcept;
/// out[i] = m * Vec4(in[i], 1): homogeneous clip-space positions, without the perspective divide.
CYSKALYR_API void transformPointsToClip(const Mat4& m, const Vec3* in, Vec4* out, usize count,
                                        KernelArithmetic arithmetic = KernelArithmetic::Exact) noexcept;

/// out[i] = in[i] + offset on separate x / y / z arrays (each output array may be its input):
/// every position shifted at once when a floating origin moves (originShift() in
/// lwc/WorldCoords.h gives the offset). One addition per coordinate: always exact.
CYSKALYR_API void translatePoints(const ConstVec3Soa& in, const Vec3& offset, const Vec3Soa& out,
                                  usize count) noexcept;

// ---------------------------------------------------------------------------------------------------
// Matrix products
// ---------------------------------------------------------------------------------------------------
/// out[i] = a[i] * b[i]. `out` may be `a` or `b`.
CYSKALYR_API void multiply(const Mat4* a, const Mat4* b, Mat4* out, usize count,
                           KernelArithmetic arithmetic = KernelArithmetic::Exact) noexcept;
/// out[i] = a * b[i] (one parent, many children). `out` may be `b`.
CYSKALYR_API void multiply(const Mat4& a, const Mat4* b, Mat4* out, usize count,
                           KernelArithmetic arithmetic = KernelArithmetic::Exact) noexcept;
/// out[i] = a[i] * b. `out` may be `a`.
CYSKALYR_API void multiply(const Mat4* a, const Mat4& b, Mat4* out, usize count,
                           KernelArithmetic arithmetic = KernelArithmetic::Exact) noexcept;
CYSKALYR_API void multiply(const Mat3x4* a, const Mat3x4* b, Mat3x4* out, usize count,
                           KernelArithmetic arithmetic = KernelArithmetic::Exact) noexcept;
CYSKALYR_API void multiply(const Mat3x4& a, const Mat3x4* b, Mat3x4* out, usize count,
                           KernelArithmetic arithmetic = KernelArithmetic::Exact) noexcept;
CYSKALYR_API void multiply(const Mat3x4* a, const Mat3x4& b, Mat3x4* out, usize count,
                           KernelArithmetic arithmetic = KernelArithmetic::Exact) noexcept;

// ---------------------------------------------------------------------------------------------------
// Large world coordinates
// ---------------------------------------------------------------------------------------------------
/// out[i] = toCameraRelative(world[i], origin): subtracted in f64, rounded once to f32. (No
/// multiplication here, hence no KernelArithmetic argument: the result is always exact.)
CYSKALYR_API void worldToCameraRelative(const DVec3* world, const DVec3& origin, Vec3* out, usize count) noexcept;
CYSKALYR_API void worldToCameraRelative(const ConstDVec3Soa& world, const DVec3& origin, const Vec3Soa& out,
                                        usize count) noexcept;

// ---------------------------------------------------------------------------------------------------
// Frustum culling
// ---------------------------------------------------------------------------------------------------
/// Number of u64 words a visibility mask of `count` elements needs.
[[nodiscard]] constexpr usize visibilityWordCount(usize count) noexcept {
    return (count + 63) / 64;
}
/// Bit `index` of a visibility mask.
[[nodiscard]] constexpr bool isVisible(const u64* visibleBits, usize index) noexcept {
    return ((visibleBits[index / 64] >> (index % 64)) & 1u) != 0;
}

/// Bit i of `visibleBits` = overlapsBox(frustum, centre i, extents i): cleared only when the box
/// is entirely behind one plane. Writes visibilityWordCount(count) words (the unused bits of the
/// last one are 0) and returns the number of bits set.
CYSKALYR_API usize cullAabbs(const Frustum& frustum, const ConstAabbSoa& boxes, u64* visibleBits, usize count,
                             KernelArithmetic arithmetic = KernelArithmetic::Exact) noexcept;
/// Bit i of `visibleBits` = overlaps(frustum, sphere i). Same output contract as cullAabbs.
CYSKALYR_API usize cullSpheres(const Frustum& frustum, const ConstSphereSoa& spheres, u64* visibleBits, usize count,
                               KernelArithmetic arithmetic = KernelArithmetic::Exact) noexcept;

/// Frustum and back-face culling of clusters of triangles (meshlets) in one pass. Bit i of
/// `visibleBits` = overlaps(frustum, sphere i) && !facesAway(cone i, sphere i, viewpoint)
/// (geom/NormalCone.h). `viewpoint` is the camera position in the space of the spheres. Same
/// output contract as cullAabbs.
CYSKALYR_API usize cullSpheresAndCones(const Frustum& frustum, const ConstSphereSoa& spheres,
                                       const ConstConeSoa& cones, const Vec3& viewpoint, u64* visibleBits,
                                       usize count, KernelArithmetic arithmetic = KernelArithmetic::Exact) noexcept;

// The same two tests on bounds kept record after record (an array of structures), the layout of a
// GPU buffer: nothing is copied into separate arrays first. The same visibility bits as the
// functions above, on every instruction set.

/// Read-only records of four floats, `stride` bytes from one record to the next: an array of
/// structures, or one field of every structure of an array. A sphere is (centre x, y, z, radius),
/// the layout of `Sphere`; a cone is (axis x, y, z, cutoff), the layout of `NormalCone`. Any
/// alignment of four bytes; 16 bytes are read per record, never more.
struct ConstFloat4Records {
    const f32* first = nullptr;
    usize stride = 4 * sizeof(f32);
};

static_assert(sizeof(Sphere) == 4 * sizeof(f32) && offsetof(Sphere, radius) == 3 * sizeof(f32));
static_assert(sizeof(NormalCone) == 4 * sizeof(f32) && offsetof(NormalCone, cutoff) == 3 * sizeof(f32));

/// The records of an array of spheres.
[[nodiscard]] inline ConstFloat4Records recordsOf(const Sphere* spheres) noexcept {
    return {reinterpret_cast<const f32*>(spheres), sizeof(Sphere)};
}
/// The records of an array of cones of normals.
[[nodiscard]] inline ConstFloat4Records recordsOf(const NormalCone* cones) noexcept {
    return {reinterpret_cast<const f32*>(cones), sizeof(NormalCone)};
}

/// cullSpheres on records.
///   struct Bounds { float sphere[4]; float cone[4]; };                     // 32 bytes, as on the GPU
///   cullSpheres(frustum, {bounds[0].sphere, sizeof(Bounds)}, bits, count);
CYSKALYR_API usize cullSpheres(const Frustum& frustum, const ConstFloat4Records& spheres, u64* visibleBits,
                               usize count, KernelArithmetic arithmetic = KernelArithmetic::Exact) noexcept;
/// cullSpheresAndCones on records; `spheres` and `cones` may be two fields of the same structures.
///   cullSpheresAndCones(frustum, {bounds[0].sphere, sizeof(Bounds)}, {bounds[0].cone, sizeof(Bounds)},
///                       viewpoint, bits, count);
CYSKALYR_API usize cullSpheresAndCones(const Frustum& frustum, const ConstFloat4Records& spheres,
                                       const ConstFloat4Records& cones, const Vec3& viewpoint, u64* visibleBits,
                                       usize count, KernelArithmetic arithmetic = KernelArithmetic::Exact) noexcept;

// What a renderer does with a visibility mask.

/// outVisible[i] = 1 when bit i of the mask is set and 0 otherwise, for every i below `count`.
constexpr void visibilityToBytes(const u64* visibleBits, usize count, u8* outVisible) noexcept {
    for (usize i = 0; i < count; i += 8) {
        // Bit k of the byte goes to byte k: one multiplication spreads the eight bits.
        const u64 eight = (visibleBits[i / 64] >> (i % 64)) & 0xFFu;
        const u64 spread = (eight * 0x0101010101010101ull) & 0x8040201008040201ull;
        const u64 ones = ((spread + 0x7F7F7F7F7F7F7F7Full) >> 7) & 0x0101010101010101ull;
        if (count - i >= 8 && std::endian::native == std::endian::little && !std::is_constant_evaluated()) {
            std::memcpy(outVisible + i, &ones, 8); // one store of eight bytes
            continue;
        }
        const usize bytes = count - i >= 8 ? 8 : count - i;
        for (usize k = 0; k < bytes; ++k) {
            outVisible[i + k] = static_cast<u8>(ones >> (8 * k));
        }
    }
}
/// The indices of the bits set below `count`, in increasing order (the list a draw call consumes).
/// `outIndices` needs room for as many indices as there are bits set (at most `count`). Returns
/// how many were written.
constexpr usize visibleIndices(const u64* visibleBits, usize count, u32* outIndices) noexcept {
    usize written = 0;
    for (usize base = 0; base < count; base += 64) {
        u64 word = visibleBits[base / 64];
        if (count - base < 64) {
            word &= (u64{1} << (count - base)) - 1;
        }
        while (word != 0) {
            outIndices[written++] = static_cast<u32>(base + static_cast<usize>(std::countr_zero(word)));
            word &= word - 1;
        }
    }
    return written;
}

// ---------------------------------------------------------------------------------------------------
// Bounds of a cloud of points
// ---------------------------------------------------------------------------------------------------
// Results that are stored (the bounds of a refitted cluster): always exact, no KernelArithmetic.

/// The smallest box that contains the points. A NaN coordinate is skipped, coordinate by
/// coordinate (the other coordinates of that point still count); a bound equal to zero is +0.
/// The empty box when `count` is 0 or when a coordinate is NaN in every point. The same bits on
/// every instruction set: a minimum and a maximum do not depend on the order.
[[nodiscard]] CYSKALYR_API Aabb boundsOfPoints(const ConstVec3Soa& points, usize count) noexcept;
/// The largest squared distance from `center` to a point, (dx*dx + dy*dy) + dz*dz: the squared
/// radius of the sphere about `center` that contains the points. A point with a NaN coordinate
/// is skipped. 0 when `count` is 0.
[[nodiscard]] CYSKALYR_API f32 maxDistanceSquared(const ConstVec3Soa& points, usize count,
                                                  const Vec3& center) noexcept;
/// The two functions above for many small clouds in ONE call: the clusters of a mesh, the leaves
/// of a hierarchy. Range r is the `counts[r]` points that start at index `offsets[r]` of `points`
/// (ranges may overlap, or be empty), and
///     outBoxes[r]         == boundsOfPoints(range r)
///     outRadiusSquared[r] == maxDistanceSquared(range r, outBoxes[r].center())
/// bit for bit: the box, and the squared radius of the sphere about the centre of the box. An
/// empty range gives the empty box and 0. Use it whenever the clouds are small: a call to a
/// kernel costs about as much as the bounds of a hundred points, and here it is paid once.
CYSKALYR_API void boundsOfPointRanges(const ConstVec3Soa& points, const u32* offsets, const u32* counts,
                                      usize rangeCount, Aabb* outBoxes, f32* outRadiusSquared) noexcept;

// ---------------------------------------------------------------------------------------------------
// Bounding-volume queries: one ray, or one box, against many boxes
// ---------------------------------------------------------------------------------------------------
// Made for the nodes of a hierarchy (4 or 8 boxes per call) as much as for long arrays. Up to
// kInlineBoundsQueryCount boxes the test runs inline, on the 128-bit layer of simd/Float4.h: a
// call through the dispatch costs several times the test of a node. Longer arrays go to the
// kernels of the active instruction set. Both give the same bits, and the same as the one-box
// functions. Pass the count as a constant where it is one (8 for a node of eight): the loop is
// then unrolled.
// The two functions are forced inline: in a traversal loop the compiler then keeps the ray (or the
// query box) in registers across the nodes instead of loading it again at every call.
// The masks follow the contract of the visibility masks above (visibilityWordCount(count) words,
// unused bits 0; read with isVisible). Neither test has an "a * b + c" step, hence no
// KernelArithmetic argument: always exact.

/// Largest count that intersectAabbs / overlapAabbs handle inline, without a function call (one
/// word of mask).
inline constexpr usize kInlineBoundsQueryCount = 64;

namespace detail {

/// The out-of-line kernels behind intersectAabbs / overlapAabbs (any count).
CYSKALYR_API usize intersectAabbsKernel(const RaySlabs& slabs, f32 maxDistance, const ConstBoundsSoa& boxes,
                                        f32* entryOut, u64* hitBits, usize count) noexcept;
CYSKALYR_API usize overlapAabbsKernel(const Aabb& query, const ConstBoundsSoa& boxes, u64* overlapBits,
                                      usize count) noexcept;

[[nodiscard]] constexpr bool hasArrays(const ConstBoundsSoa& boxes) noexcept {
    return boxes.lowerX != nullptr && boxes.lowerY != nullptr && boxes.lowerZ != nullptr && boxes.upperX != nullptr &&
           boxes.upperY != nullptr && boxes.upperZ != nullptr;
}

/// Number of bits set in a value below 16 (the baseline x86-64 has no instruction for it).
inline constexpr u8 kBitsSetIn4[16] = {0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4};

/// The first `lanes` values at `p` (1 to 3) and zeros after them; nothing is read past them.
[[nodiscard]] CY_FORCEINLINE simd::Float4 loadLanes(const f32* p, usize lanes) noexcept {
    return simd::set(p[0], lanes > 1 ? p[1] : 0.0f, lanes > 2 ? p[2] : 0.0f, 0.0f);
}
/// The first `lanes` lanes to `p` (1 to 3); nothing is written past them.
CY_FORCEINLINE void storeLanes(f32* p, usize lanes, simd::Float4 value) noexcept {
    f32 all[4];
    simd::store4(all, value);
    for (usize k = 0; k < lanes; ++k) {
        p[k] = all[k];
    }
}

/// The prepared ray, each value repeated in the four lanes.
struct RayLanes {
    simd::Float4 originX;
    simd::Float4 originY;
    simd::Float4 originZ;
    simd::Float4 inverseX;
    simd::Float4 inverseY;
    simd::Float4 inverseZ;
    simd::Float4 limit;
    simd::Float4 missed;
};

/// Four boxes against the ray: the lanes that are hit, and their entry distances (+infinity in
/// the others). `first` / `last` are the corners the ray meets first and last on each axis. The
/// operations are those of intersect(RaySlabs, Aabb): simd::max(t, e) is "t > e ? t : e" and
/// simd::min(t, e) is "e > t ? t : e", so a NaN t (0 * infinity) leaves e unchanged here too.
[[nodiscard]] CY_FORCEINLINE u32 rayAgainst4(const RayLanes& ray, simd::Float4 firstX, simd::Float4 lastX,
                                             simd::Float4 firstY, simd::Float4 lastY, simd::Float4 firstZ,
                                             simd::Float4 lastZ, simd::Float4& entryOut) noexcept {
    using namespace simd;
    Float4 entry = zero();
    Float4 exit = ray.limit;
    entry = (max)((firstX - ray.originX) * ray.inverseX, entry);
    exit = (min)((lastX - ray.originX) * ray.inverseX, exit);
    entry = (max)((firstY - ray.originY) * ray.inverseY, entry);
    exit = (min)((lastY - ray.originY) * ray.inverseY, exit);
    entry = (max)((firstZ - ray.originZ) * ray.inverseZ, entry);
    exit = (min)((lastZ - ray.originZ) * ray.inverseZ, exit);
    const Mask4 hit = cmpGe(exit, entry);
    entryOut = select(hit, entry, ray.missed);
    return moveMask(hit);
}

/// intersectAabbs for count <= 64 (one word of mask), four boxes at a time.
CY_FORCEINLINE usize intersectAabbsInline(const RaySlabs& slabs, f32 maxDistance, const ConstBoundsSoa& boxes,
                                          f32* entryOut, u64* hitBits, usize count) noexcept {
    using namespace simd;
    if (count == 0) {
        return 0;
    }
    // The upper corner comes first on an axis the ray travels backwards.
    const bool backX = 0.0f > slabs.inverseDirection.x;
    const bool backY = 0.0f > slabs.inverseDirection.y;
    const bool backZ = 0.0f > slabs.inverseDirection.z;
    const f32* firstX = backX ? boxes.upperX : boxes.lowerX;
    const f32* lastX = backX ? boxes.lowerX : boxes.upperX;
    const f32* firstY = backY ? boxes.upperY : boxes.lowerY;
    const f32* lastY = backY ? boxes.lowerY : boxes.upperY;
    const f32* firstZ = backZ ? boxes.upperZ : boxes.lowerZ;
    const f32* lastZ = backZ ? boxes.lowerZ : boxes.upperZ;
    const RayLanes ray{splat(slabs.origin.x),           splat(slabs.origin.y),           splat(slabs.origin.z),
                       splat(slabs.inverseDirection.x), splat(slabs.inverseDirection.y), splat(slabs.inverseDirection.z),
                       splat(maxDistance),              splat(Constants<f32>::infinity)};
    u64 bits = 0;
    usize hits = 0;
    usize i = 0;
    for (; i + 4 <= count; i += 4) {
        Float4 entry;
        const u32 laneBits = rayAgainst4(ray, load4(firstX + i), load4(lastX + i), load4(firstY + i),
                                         load4(lastY + i), load4(firstZ + i), load4(lastZ + i), entry);
        store4(entryOut + i, entry);
        bits |= static_cast<u64>(laneBits) << i;
        hits += kBitsSetIn4[laneBits];
    }
    if (i < count) {
        const usize lanes = count - i;
        Float4 entry;
        const u32 laneBits =
            rayAgainst4(ray, loadLanes(firstX + i, lanes), loadLanes(lastX + i, lanes), loadLanes(firstY + i, lanes),
                        loadLanes(lastY + i, lanes), loadLanes(firstZ + i, lanes), loadLanes(lastZ + i, lanes),
                        entry) &
            ((1u << lanes) - 1u);
        storeLanes(entryOut + i, lanes, entry);
        bits |= static_cast<u64>(laneBits) << i;
        hits += kBitsSetIn4[laneBits];
    }
    hitBits[0] = bits;
    return hits;
}

/// The query box, each value repeated in the four lanes.
struct BoxLanes {
    simd::Float4 lowerX;
    simd::Float4 lowerY;
    simd::Float4 lowerZ;
    simd::Float4 upperX;
    simd::Float4 upperY;
    simd::Float4 upperZ;
};

/// Four boxes against the query box: the lanes that are not empty and share a point with it (the
/// comparisons of overlaps(Aabb, Aabb)).
[[nodiscard]] CY_FORCEINLINE u32 boxAgainst4(const BoxLanes& query, simd::Float4 lowerX, simd::Float4 lowerY,
                                             simd::Float4 lowerZ, simd::Float4 upperX, simd::Float4 upperY,
                                             simd::Float4 upperZ) noexcept {
    using namespace simd;
    const Mask4 x = cmpGe(query.upperX, lowerX) & cmpGe(upperX, query.lowerX);
    const Mask4 y = cmpGe(query.upperY, lowerY) & cmpGe(upperY, query.lowerY);
    const Mask4 z = cmpGe(query.upperZ, lowerZ) & cmpGe(upperZ, query.lowerZ);
    const Mask4 notEmpty = cmpGe(upperX, lowerX) & cmpGe(upperY, lowerY) & cmpGe(upperZ, lowerZ);
    return moveMask((x & y) & (z & notEmpty));
}

/// overlapAabbs for count <= 64, four boxes at a time.
CY_FORCEINLINE usize overlapAabbsInline(const Aabb& query, const ConstBoundsSoa& boxes, u64* overlapBits,
                                        usize count) noexcept {
    using namespace simd;
    if (count == 0) {
        return 0;
    }
    if (query.isEmpty()) { // overlaps() is false for an empty box, whatever the other one
        overlapBits[0] = 0;
        return 0;
    }
    const BoxLanes wide{splat(query.lower.x), splat(query.lower.y), splat(query.lower.z),
                        splat(query.upper.x), splat(query.upper.y), splat(query.upper.z)};
    u64 bits = 0;
    usize overlapping = 0;
    usize i = 0;
    for (; i + 4 <= count; i += 4) {
        const u32 laneBits =
            boxAgainst4(wide, load4(boxes.lowerX + i), load4(boxes.lowerY + i), load4(boxes.lowerZ + i),
                        load4(boxes.upperX + i), load4(boxes.upperY + i), load4(boxes.upperZ + i));
        bits |= static_cast<u64>(laneBits) << i;
        overlapping += kBitsSetIn4[laneBits];
    }
    if (i < count) {
        const usize lanes = count - i;
        const u32 laneBits =
            boxAgainst4(wide, loadLanes(boxes.lowerX + i, lanes), loadLanes(boxes.lowerY + i, lanes),
                        loadLanes(boxes.lowerZ + i, lanes), loadLanes(boxes.upperX + i, lanes),
                        loadLanes(boxes.upperY + i, lanes), loadLanes(boxes.upperZ + i, lanes)) &
            ((1u << lanes) - 1u);
        bits |= static_cast<u64>(laneBits) << i;
        overlapping += kBitsSetIn4[laneBits];
    }
    overlapBits[0] = bits;
    return overlapping;
}

} // namespace detail

/// Bit i of `hitBits` = intersect(slabs, box i, maxDistance).hit (geom/Intersections.h), and
/// entryOut[i] = its `entry` distance when the box is hit, +infinity when it is not (so the
/// nearest box is the smallest value). Empty boxes, as left in the unused slots of a node, are
/// never hit. Returns the number of boxes hit.
CY_FORCEINLINE usize intersectAabbs(const RaySlabs& slabs, f32 maxDistance, const ConstBoundsSoa& boxes,
                                    f32* entryOut, u64* hitBits, usize count) noexcept {
    CY_ASSERT_MSG(count == 0 || (detail::hasArrays(boxes) && entryOut != nullptr && hitBits != nullptr),
                  "intersectAabbs: null array");
    if (count <= kInlineBoundsQueryCount) {
        return detail::intersectAabbsInline(slabs, maxDistance, boxes, entryOut, hitBits, count);
    }
    return detail::intersectAabbsKernel(slabs, maxDistance, boxes, entryOut, hitBits, count);
}
/// Bit i of `overlapBits` = overlaps(query, box i) (geom/Aabb.h): touching boxes overlap, an empty
/// box overlaps nothing. Returns the number of boxes that overlap `query`.
CY_FORCEINLINE usize overlapAabbs(const Aabb& query, const ConstBoundsSoa& boxes, u64* overlapBits,
                                  usize count) noexcept {
    CY_ASSERT_MSG(count == 0 || (detail::hasArrays(boxes) && overlapBits != nullptr), "overlapAabbs: null array");
    if (count <= kInlineBoundsQueryCount) {
        return detail::overlapAabbsInline(query, boxes, overlapBits, count);
    }
    return detail::overlapAabbsKernel(query, boxes, overlapBits, count);
}

} // namespace cyskalyr
