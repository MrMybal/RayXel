// CySkalyr - linear/Vec3Wide.h
// Four 3-vectors, or four 3x3 matrices, side by side: Vec3Wide and Mat3Wide.
//
//   // Four contact rows at once (a wide solver): lane k belongs to row k.
//   Vec3Wide vA = Vec3Wide::gather(a0.linear, a1.linear, a2.linear, a3.linear);
//   Vec3Wide wA = Vec3Wide::gather(a0.angular, a1.angular, a2.angular, a3.angular);
//   simd::Float4 vn = dot(n, (vB + cross(wB, rB)) - (vA + cross(wA, rA)));
//   Vec3Wide dw = inverseInertia * cross(rA, n * lambda);       // Mat3Wide * Vec3Wide
//   dw.scatter(o0, o1, o2, o3);
//
// A structure of arrays four lanes wide, on the inline 128-bit layer (simd/Float4.h): `x` holds
// the four x components, `y` the four y, `z` the four z. One instruction then serves four
// vectors, where Vec3A serves one: the layout of a solver that processes independent rows
// together.
//
// - EVERY LANE HAS THE BITS OF THE SCALAR FUNCTION. Lane k of dot(a, b) is dot(a_k, b_k) of
//   linear/Vec3.h, lane k of cross, normalize or Mat3Wide * Vec3Wide likewise: the same operations
//   in the same order, on SSE2, NEON and the scalar fallback. A wide solver and a row-by-row
//   solver that apply the same rows in the same order give the same result.
// - Run time only, like simd::Float4 (no constexpr); f32 only.
// - Comparisons and selections are those of simd::Float4 (cmpGt, select ...) on the components.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cyskalyr/core/Config.h"
#include "cyskalyr/core/Scalar.h"
#include "cyskalyr/linear/Forward.h"
#include "cyskalyr/linear/Mat3.h"
#include "cyskalyr/linear/Vec3.h"
#include "cyskalyr/linear/Vec3A.h"
#include "cyskalyr/simd/Float4.h"

#include "cysokl/diag/Assert.h"

namespace cyskalyr {

/// Four 3-vectors: lane k of (x, y, z) is vector k.
struct Vec3Wide {
    simd::Float4 x;
    simd::Float4 y;
    simd::Float4 z;

    [[nodiscard]] static CY_FORCEINLINE Vec3Wide zero() noexcept { return {simd::zero(), simd::zero(), simd::zero()}; }
    /// The same vector in the four lanes.
    [[nodiscard]] static CY_FORCEINLINE Vec3Wide splat(const Vec3& v) noexcept {
        return {simd::splat(v.x), simd::splat(v.y), simd::splat(v.z)};
    }
    /// Lane 0 = a, lane 1 = b, lane 2 = c, lane 3 = d.
    [[nodiscard]] static CY_FORCEINLINE Vec3Wide gather(const Vec3& a, const Vec3& b, const Vec3& c,
                                                        const Vec3& d) noexcept {
        simd::Float4 r0 = simd::load3(&a.x);
        simd::Float4 r1 = simd::load3(&b.x);
        simd::Float4 r2 = simd::load3(&c.x);
        simd::Float4 r3 = simd::load3(&d.x);
        simd::transpose4(r0, r1, r2, r3);
        return {r0, r1, r2};
    }
    [[nodiscard]] static CY_FORCEINLINE Vec3Wide gather(const Vec3A& a, const Vec3A& b, const Vec3A& c,
                                                        const Vec3A& d) noexcept {
        simd::Float4 r0 = simd::load4a(&a.x);
        simd::Float4 r1 = simd::load4a(&b.x);
        simd::Float4 r2 = simd::load4a(&c.x);
        simd::Float4 r3 = simd::load4a(&d.x);
        simd::transpose4(r0, r1, r2, r3);
        return {r0, r1, r2};
    }
    /// Four vectors stored as three arrays: xs[0..3], ys[0..3], zs[0..3] (any alignment).
    [[nodiscard]] static CY_FORCEINLINE Vec3Wide load(const f32* xs, const f32* ys, const f32* zs) noexcept {
        return {simd::load4(xs), simd::load4(ys), simd::load4(zs)};
    }

    /// The inverse of gather(): vector k goes to the k-th argument.
    CY_FORCEINLINE void scatter(Vec3& a, Vec3& b, Vec3& c, Vec3& d) const noexcept {
        simd::Float4 r0 = x;
        simd::Float4 r1 = y;
        simd::Float4 r2 = z;
        simd::Float4 r3 = simd::zero();
        simd::transpose4(r0, r1, r2, r3);
        simd::store3(&a.x, r0);
        simd::store3(&b.x, r1);
        simd::store3(&c.x, r2);
        simd::store3(&d.x, r3);
    }
    /// As above; the padding of each Vec3A receives zero.
    CY_FORCEINLINE void scatter(Vec3A& a, Vec3A& b, Vec3A& c, Vec3A& d) const noexcept {
        simd::Float4 r0 = x;
        simd::Float4 r1 = y;
        simd::Float4 r2 = z;
        simd::Float4 r3 = simd::zero();
        simd::transpose4(r0, r1, r2, r3);
        simd::store4a(&a.x, r0);
        simd::store4a(&b.x, r1);
        simd::store4a(&c.x, r2);
        simd::store4a(&d.x, r3);
    }
    /// The inverse of load().
    CY_FORCEINLINE void store(f32* xs, f32* ys, f32* zs) const noexcept {
        simd::store4(xs, x);
        simd::store4(ys, y);
        simd::store4(zs, z);
    }
    /// Vector `index` (0..3). For tests and the tail of a loop: it goes through memory.
    [[nodiscard]] Vec3 lane(usize index) const noexcept {
        CY_ASSERT_MSG(index < 4, "Vec3Wide lane out of range");
        f32 xs[4];
        f32 ys[4];
        f32 zs[4];
        store(xs, ys, zs);
        return {xs[index], ys[index], zs[index]};
    }
};

// ---------------------------------------------------------------------------------------------------
// Arithmetic: each lane is the Vec3 operation.
// ---------------------------------------------------------------------------------------------------
[[nodiscard]] CY_FORCEINLINE Vec3Wide operator+(const Vec3Wide& a, const Vec3Wide& b) noexcept {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}
[[nodiscard]] CY_FORCEINLINE Vec3Wide operator-(const Vec3Wide& a, const Vec3Wide& b) noexcept {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
[[nodiscard]] CY_FORCEINLINE Vec3Wide operator*(const Vec3Wide& a, const Vec3Wide& b) noexcept {
    return {a.x * b.x, a.y * b.y, a.z * b.z};
}
[[nodiscard]] CY_FORCEINLINE Vec3Wide operator-(const Vec3Wide& a) noexcept {
    return {-a.x, -a.y, -a.z};
}
/// Each vector by its own scalar: lane k of `scalars` multiplies vector k.
[[nodiscard]] CY_FORCEINLINE Vec3Wide operator*(const Vec3Wide& a, simd::Float4 scalars) noexcept {
    return {a.x * scalars, a.y * scalars, a.z * scalars};
}
[[nodiscard]] CY_FORCEINLINE Vec3Wide operator*(simd::Float4 scalars, const Vec3Wide& a) noexcept {
    return {scalars * a.x, scalars * a.y, scalars * a.z};
}
/// One division per component (not a multiplication by the reciprocal).
[[nodiscard]] CY_FORCEINLINE Vec3Wide operator/(const Vec3Wide& a, simd::Float4 scalars) noexcept {
    return {a.x / scalars, a.y / scalars, a.z / scalars};
}

/// (a.x*b.x + a.y*b.y) + a.z*b.z in every lane.
[[nodiscard]] CY_FORCEINLINE simd::Float4 dot(const Vec3Wide& a, const Vec3Wide& b) noexcept {
    return (a.x * b.x + a.y * b.y) + a.z * b.z;
}
/// (a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x) in every lane.
[[nodiscard]] CY_FORCEINLINE Vec3Wide cross(const Vec3Wide& a, const Vec3Wide& b) noexcept {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
[[nodiscard]] CY_FORCEINLINE simd::Float4 lengthSquared(const Vec3Wide& v) noexcept {
    return dot(v, v);
}
[[nodiscard]] CY_FORCEINLINE simd::Float4 length(const Vec3Wide& v) noexcept {
    return simd::sqrt(lengthSquared(v));
}
/// v / length(v) in every lane. A lane of zero length holds NaN: test it with the squared length
/// and select() a fallback.
[[nodiscard]] CY_FORCEINLINE Vec3Wide normalize(const Vec3Wide& v) noexcept {
    return v / length(v);
}
[[nodiscard]] CY_FORCEINLINE Vec3Wide(min)(const Vec3Wide& a, const Vec3Wide& b) noexcept {
    return {(simd::min)(a.x, b.x), (simd::min)(a.y, b.y), (simd::min)(a.z, b.z)};
}
[[nodiscard]] CY_FORCEINLINE Vec3Wide(max)(const Vec3Wide& a, const Vec3Wide& b) noexcept {
    return {(simd::max)(a.x, b.x), (simd::max)(a.y, b.y), (simd::max)(a.z, b.z)};
}
[[nodiscard]] CY_FORCEINLINE Vec3Wide abs(const Vec3Wide& v) noexcept {
    return {simd::abs(v.x), simd::abs(v.y), simd::abs(v.z)};
}
/// Vector k of `a` where lane k of `mask` is true, of `b` elsewhere.
[[nodiscard]] CY_FORCEINLINE Vec3Wide select(simd::Mask4 mask, const Vec3Wide& a, const Vec3Wide& b) noexcept {
    return {simd::select(mask, a.x, b.x), simd::select(mask, a.y, b.y), simd::select(mask, a.z, b.z)};
}

/// Four 3x3 matrices by columns, like Mat3: lane k of (c0, c1, c2) is matrix k.
struct Mat3Wide {
    Vec3Wide c0;
    Vec3Wide c1;
    Vec3Wide c2;

    /// The same matrix in the four lanes.
    [[nodiscard]] static CY_FORCEINLINE Mat3Wide splat(const Mat3& m) noexcept {
        return {Vec3Wide::splat(m.c0), Vec3Wide::splat(m.c1), Vec3Wide::splat(m.c2)};
    }
    /// Lane 0 = a, lane 1 = b, lane 2 = c, lane 3 = d.
    [[nodiscard]] static CY_FORCEINLINE Mat3Wide gather(const Mat3& a, const Mat3& b, const Mat3& c,
                                                        const Mat3& d) noexcept {
        // The 36 bytes of each matrix as floats 0..3, 4..7 and 8 (see Mat3 * Vec3A).
        const f32* const pa = reinterpret_cast<const f32*>(&a);
        const f32* const pb = reinterpret_cast<const f32*>(&b);
        const f32* const pc = reinterpret_cast<const f32*>(&c);
        const f32* const pd = reinterpret_cast<const f32*>(&d);
        Mat3Wide result;
        simd::loadTransposed(pa, pb, pc, pd, result.c0.x, result.c0.y, result.c0.z, result.c1.x);
        simd::loadTransposed(pa + 4, pb + 4, pc + 4, pd + 4, result.c1.y, result.c1.z, result.c2.x, result.c2.y);
        result.c2.z = simd::set(a.c2.z, b.c2.z, c.c2.z, d.c2.z);
        return result;
    }
    /// Matrix `index` (0..3). For tests and the tail of a loop: it goes through memory.
    [[nodiscard]] Mat3 lane(usize index) const noexcept { return {c0.lane(index), c1.lane(index), c2.lane(index)}; }
};

/// (c0*v.x + c1*v.y) + c2*v.z in every lane: lane k is Mat3 k times Vec3 k.
[[nodiscard]] CY_FORCEINLINE Vec3Wide operator*(const Mat3Wide& m, const Vec3Wide& v) noexcept {
    return {(m.c0.x * v.x + m.c1.x * v.y) + m.c2.x * v.z, (m.c0.y * v.x + m.c1.y * v.y) + m.c2.y * v.z,
            (m.c0.z * v.x + m.c1.z * v.y) + m.c2.z * v.z};
}
/// The four transposes (no arithmetic).
[[nodiscard]] CY_FORCEINLINE Mat3Wide transpose(const Mat3Wide& m) noexcept {
    return {{m.c0.x, m.c1.x, m.c2.x}, {m.c0.y, m.c1.y, m.c2.y}, {m.c0.z, m.c1.z, m.c2.z}};
}

} // namespace cyskalyr
