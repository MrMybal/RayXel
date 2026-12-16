// CySkalyr - kernels/KernelTable.h (internal)
// The set of batch kernels of one instruction set, as a table of function pointers.
//
// This header is included by translation units compiled with AVX / AVX-512 flags: it must stay
// free of inline functions and of standard-library templates (see Wide.h), so it only uses
// built-in types. Layouts (all arrays are unaligned and may have any length):
//   points / vectors  x y z x y z ...                      (12 bytes per element)
//   clip positions    x y z w x y z w ...                  (16 bytes per element)
//   Mat3x4            3 rows of 4 floats   (r0, r1, r2)    (48 bytes)
//   Mat4              4 columns of 4 floats (c0 .. c3)     (64 bytes)
//   planes            6 x (normal.x, normal.y, normal.z, d)
//   visibility        bit i of word i / 64; the unused bits of the last word are 0
//   boxes by corners  six arrays: lower x, y, z and upper x, y, z
//   records           four floats each, `stride` bytes from one record to the next
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include <cstddef>
#include <cstdint>

namespace cyskalyr::kernels {

/// The constants of the exact f32 elementary functions (core/detail/MathTables.h), filled by
/// Dispatch.cpp: the kernel units include no public header (ArrayMath.inl).
struct ElementaryConstants {
    double twoOverPi;
    double pio2[3]; ///< pi/2 in three pieces (kPio2_1 .. kPio2_3)
    double sinCoefficients[6];
    double cosCoefficients[6];
    double invLn2;
    double ln2Hi;
    double ln2Lo;
    double expCoefficients[12];
    double logCoefficients[13];
    double ln2PairHi;
    double ln2PairLo;
    double invLn2PairHi;
};

/// The scalar function an array kernel hands the elements outside its domain to.
using UnaryF32 = float (*)(float) noexcept;
using SinCosF32 = void (*)(float x, float* sine, float* cosine) noexcept;

struct KernelTable {
    /// out_i = (m_i0*x + m_i1*y) + (m_i2*z + m_i3). `out` may be `in`.
    void (*transformPoints)(const float* mat3x4, const float* in, float* out, std::size_t count) noexcept;
    /// out_i = (m_i0*x + m_i1*y) + m_i2*z. `out` may be `in`.
    void (*transformVectors)(const float* mat3x4, const float* in, float* out, std::size_t count) noexcept;
    /// Same as transformPoints on separate x / y / z arrays. Each output may be its input.
    void (*transformPointsSoa)(const float* mat3x4, const float* x, const float* y, const float* z, float* outX,
                               float* outY, float* outZ, std::size_t count) noexcept;
    void (*transformVectorsSoa)(const float* mat3x4, const float* x, const float* y, const float* z, float* outX,
                                float* outY, float* outZ, std::size_t count) noexcept;
    /// out = (c0*x + c1*y) + (c2*z + c3), four components per point.
    void (*transformPointsToClip)(const float* mat4, const float* in, float* out, std::size_t count) noexcept;
    /// out[i] = a[i] * b[i]; aStep / bStep are 16 (array) or 0 (the same matrix every time).
    /// `out` may be `a` or `b` when that operand is an array.
    void (*multiplyMat4)(const float* a, std::size_t aStep, const float* b, std::size_t bStep, float* out,
                         std::size_t count) noexcept;
    /// Same for Mat3x4; the steps are 12 or 0.
    void (*multiplyMat3x4)(const float* a, std::size_t aStep, const float* b, std::size_t bStep, float* out,
                           std::size_t count) noexcept;
    /// out = float(world - origin), component by component; `world` is x y z x y z ... in f64.
    void (*worldToCameraRelative)(const double* world, const double* origin, float* out, std::size_t count) noexcept;
    void (*worldToCameraRelativeSoa)(const double* x, const double* y, const double* z, const double* origin,
                                     float* outX, float* outY, float* outZ, std::size_t count) noexcept;
    /// Bit i is set unless box i is entirely behind one plane:
    ///   0 > (((n.x*c.x + n.y*c.y) + n.z*c.z) + d) + ((|n.x|*e.x + |n.y|*e.y) + |n.z|*e.z)
    void (*cullAabbs)(const float* planes, const float* centerX, const float* centerY, const float* centerZ,
                      const float* extentX, const float* extentY, const float* extentZ, std::uint64_t* visibleBits,
                      std::size_t count) noexcept;
    /// Bit i is set unless sphere i is entirely behind one plane:
    ///   0 > (((n.x*c.x + n.y*c.y) + n.z*c.z) + d) + radius
    void (*cullSpheres)(const float* planes, const float* centerX, const float* centerY, const float* centerZ,
                        const float* radius, std::uint64_t* visibleBits, std::size_t count) noexcept;
    /// One ray against many boxes. `ray` has eight values: origin x y z, inverse x y z, maxDistance
    /// and the value stored for a miss. On each axis the ray meets first the lower corner, or the
    /// upper one when 0 > inverse:
    ///   entry = max over the axes of (first - origin) * inverse, starting from 0
    ///   exit  = min over the axes of (last - origin) * inverse, starting from maxDistance
    /// with max(t, e) = t > e ? t : e and min(t, e) = e > t ? t : e (a NaN t changes nothing).
    /// Bit i is set when exit >= entry; entryOut[i] is then `entry`, and the miss value otherwise.
    void (*intersectAabbs)(const float* ray, const float* lowerX, const float* lowerY, const float* lowerZ,
                           const float* upperX, const float* upperY, const float* upperZ, float* entryOut,
                           std::uint64_t* hitBits, std::size_t count) noexcept;
    /// One box against many. Bit i is set when, on the three axes,
    ///   queryUpper >= lower  and  upper >= queryLower  and  upper >= lower
    void (*overlapAabbs)(const float* queryLower, const float* queryUpper, const float* lowerX, const float* lowerY,
                         const float* lowerZ, const float* upperX, const float* upperY, const float* upperZ,
                         std::uint64_t* overlapBits, std::size_t count) noexcept;
    /// cullSpheres, and a cone of normals: bit i is also cleared when, with d = centre - viewpoint,
    ///   (d.x*a.x + d.y*a.y) + d.z*a.z >= cutoff * sqrt((d.x*d.x + d.y*d.y) + d.z*d.z) + radius
    /// `cones` are four arrays (axis x, y, z and cutoff); `viewpoint` has three values.
    void (*cullSpheresAndCones)(const float* planes, const float* centerX, const float* centerY, const float* centerZ,
                                const float* radius, const float* axisX, const float* axisY, const float* axisZ,
                                const float* cutoff, const float* viewpoint, std::uint64_t* visibleBits,
                                std::size_t count) noexcept;
    /// out = lower x, y, z then upper x, y, z of the points: minima and maxima that skip NaN
    /// values, +infinity / -infinity when there is none; a zero bound is +0.
    void (*boundsOfPoints)(const float* x, const float* y, const float* z, std::size_t count, float* out) noexcept;
    /// Largest (dx*dx + dy*dy) + dz*dz, d = point - center; NaN values skipped; 0 without points.
    float (*maxDistanceSquared)(const float* x, const float* y, const float* z, std::size_t count,
                                const float* center) noexcept;
    /// out = in + offset, array by array (`offset` has three values). Each output may be its input.
    void (*translatePointsSoa)(const float* x, const float* y, const float* z, const float* offset, float* outX,
                               float* outY, float* outZ, std::size_t count) noexcept;
    /// For every range r, the points [offsets[r], offsets[r] + counts[r]): outBoxes[6 r ..] as
    /// boundsOfPoints, then outRadiusSquared[r] as maxDistanceSquared from the centre of that box,
    /// (lower + upper) * 0.5 on each coordinate. `infinity` points to +infinity.
    void (*boundsOfPointRanges)(const float* x, const float* y, const float* z, const std::uint32_t* offsets,
                                const std::uint32_t* counts, std::size_t rangeCount, const float* infinity,
                                float* outBoxes, float* outRadiusSquared) noexcept;
    /// cullSpheres on records (centre x, y, z, radius): the same bits.
    void (*cullSphereRecords)(const float* planes, const float* spheres, std::size_t stride,
                              std::uint64_t* visibleBits, std::size_t count) noexcept;
    /// cullSpheresAndCones on records (centre x, y, z, radius) and (axis x, y, z, cutoff): the same
    /// bits. The two kinds of records may be two fields of the same structures.
    void (*cullSphereAndConeRecords)(const float* planes, const float* spheres, std::size_t sphereStride,
                                     const float* cones, std::size_t coneStride, const float* viewpoint,
                                     std::uint64_t* visibleBits, std::size_t count) noexcept;
    /// out[i] = f(in[i]) with the bits of the f32 function of core/Math.h; `scalar` is that
    /// function, called for the elements outside the kernel's domain. `out` may be `in`.
    void (*sinArray)(const ElementaryConstants& c, const float* in, float* out, std::size_t count,
                     UnaryF32 scalar) noexcept;
    void (*cosArray)(const ElementaryConstants& c, const float* in, float* out, std::size_t count,
                     UnaryF32 scalar) noexcept;
    void (*sinCosArray)(const ElementaryConstants& c, const float* in, float* sines, float* cosines,
                        std::size_t count, SinCosF32 scalar) noexcept;
    void (*expArray)(const ElementaryConstants& c, const float* in, float* out, std::size_t count,
                     UnaryF32 scalar) noexcept;
    void (*exp2Array)(const ElementaryConstants& c, const float* in, float* out, std::size_t count,
                      UnaryF32 scalar) noexcept;
    void (*logArray)(const ElementaryConstants& c, const float* in, float* out, std::size_t count,
                     UnaryF32 scalar) noexcept;
    void (*log2Array)(const ElementaryConstants& c, const float* in, float* out, std::size_t count,
                      UnaryF32 scalar) noexcept;
    /// The fast variants (cyskalyr::fast:: over arrays): a few ulps, f32 lanes, a fused multiply-add
    /// in the fused units; `scalar` is the cyskalyr::fast function.
    void (*fastSinArray)(const float* in, float* out, std::size_t count, UnaryF32 scalar) noexcept;
    void (*fastCosArray)(const float* in, float* out, std::size_t count, UnaryF32 scalar) noexcept;
    void (*fastSinCosArray)(const float* in, float* sines, float* cosines, std::size_t count,
                            SinCosF32 scalar) noexcept;
    void (*fastExpArray)(const float* in, float* out, std::size_t count, UnaryF32 scalar) noexcept;
    void (*fastExp2Array)(const float* in, float* out, std::size_t count, UnaryF32 scalar) noexcept;
    void (*fastLogArray)(const float* in, float* out, std::size_t count, UnaryF32 scalar) noexcept;
    void (*fastLog2Array)(const float* in, float* out, std::size_t count, UnaryF32 scalar) noexcept;
};

// One accessor per translation unit of src/kernels/. Only those of the target architecture exist.
namespace scalar {
const KernelTable& table() noexcept;
}
namespace sse2 {
const KernelTable& table() noexcept;
}
namespace sse42 {
const KernelTable& table() noexcept;
}
namespace avx2 {
const KernelTable& table() noexcept;
}
namespace avx512 {
const KernelTable& table() noexcept;
}
namespace neon {
const KernelTable& table() noexcept;
}
// The fused units (KernelArithmetic::Fused): the same kernels, with every a * b + c of the formulas
// above computed by one fused multiply-add (the exact formulas are in KernelsImpl.inl).
namespace avx2fma {
const KernelTable& table() noexcept;
}
namespace avx512fma {
const KernelTable& table() noexcept;
}
namespace neonfma {
const KernelTable& table() noexcept;
}

} // namespace cyskalyr::kernels
