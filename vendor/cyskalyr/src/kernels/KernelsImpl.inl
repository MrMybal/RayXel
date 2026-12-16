// CySkalyr - kernels/KernelsImpl.inl (internal)
// The batch kernels, written once on the types of Wide.h and compiled once per instruction set:
// each KernelsXxx.cpp defines its CYSKALYR_KERNEL_ISA_* macro and CYSKALYR_KERNEL_NAMESPACE, then
// includes this file. The operations and their order are the contract documented in
// batch/Kernels.h: every instruction set returns the same bits as the scalar build.
//
// Every "a * b + c" below goes through mulAddF / addMulF / mulAddQ (Wide.h). In the exact units
// they are a multiplication and an addition; in the fused units (KernelArithmetic::Fused) each of them
// is one fused instruction, which is the whole difference between the two families.
//
// Array tails (count not a multiple of the vector width) go through a zero-padded stack copy and
// the same vector code: nothing is read or written past the arrays.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License

#include "KernelTable.h"
#include "Wide.h"

namespace cyskalyr::kernels::CYSKALYR_KERNEL_NAMESPACE {
namespace {

// ---------------------------------------------------------------------------------------------------
// Points and vectors through a Mat3x4
// ---------------------------------------------------------------------------------------------------
/// The twelve coefficients of a Mat3x4, each repeated in every lane (row i at m[4 * i]), for the
/// vectors of separate arrays (WideF) and for those of interleaved arrays (WideA).
struct WideRows {
    WideF m[12];
};
struct WideRowsA {
    WideA m[12];
};

CYSKALYR_KERNEL_INLINE WideRows loadRows(const float* mat3x4) noexcept {
    WideRows rows;
    for (std::size_t k = 0; k < 12; ++k) {
        rows.m[k] = splatF(mat3x4[k]);
    }
    return rows;
}
CYSKALYR_KERNEL_INLINE WideRowsA loadRowsA(const float* mat3x4) noexcept {
    WideRowsA rows;
    for (std::size_t k = 0; k < 12; ++k) {
        rows.m[k] = splatA(mat3x4[k]);
    }
    return rows;
}

/// (m0*x + m1*y) + (m2*z + m3)                 fused: fma(m0, x, m1*y) + fma(m2, z, m3)
CYSKALYR_KERNEL_INLINE WideF pointRow(const WideF* row, WideF x, WideF y, WideF z) noexcept {
    return addF(mulAddF(row[0], x, mulF(row[1], y)), mulAddF(row[2], z, row[3]));
}
/// (m0*x + m1*y) + m2*z                        fused: fma(m2, z, fma(m0, x, m1*y))
CYSKALYR_KERNEL_INLINE WideF vectorRow(const WideF* row, WideF x, WideF y, WideF z) noexcept {
    return addMulF(mulAddF(row[0], x, mulF(row[1], y)), row[2], z);
}
#if CYSKALYR_KERNEL_WIDE_A_IS_DISTINCT
// The same two formulas on the vectors of interleaved arrays, where they are another type.
// (Overloads rather than templates: GCC warns when a vector type is a template argument.)
CYSKALYR_KERNEL_INLINE WideA pointRow(const WideA* row, WideA x, WideA y, WideA z) noexcept {
    return addF(mulAddF(row[0], x, mulF(row[1], y)), mulAddF(row[2], z, row[3]));
}
CYSKALYR_KERNEL_INLINE WideA vectorRow(const WideA* row, WideA x, WideA y, WideA z) noexcept {
    return addMulF(mulAddF(row[0], x, mulF(row[1], y)), row[2], z);
}
#endif

CYSKALYR_KERNEL_INLINE void copyFloats(float* to, const float* from, std::size_t count) noexcept {
    for (std::size_t k = 0; k < count; ++k) {
        to[k] = from[k];
    }
}

CYSKALYR_KERNEL_INLINE void pointsBlockAos(const WideRowsA& rows, const float* in, float* out) noexcept {
    WideA x;
    WideA y;
    WideA z;
    loadAos3(in, x, y, z);
    storeAos3(out, pointRow(rows.m, x, y, z), pointRow(rows.m + 4, x, y, z), pointRow(rows.m + 8, x, y, z));
}
CYSKALYR_KERNEL_INLINE void vectorsBlockAos(const WideRowsA& rows, const float* in, float* out) noexcept {
    WideA x;
    WideA y;
    WideA z;
    loadAos3(in, x, y, z);
    storeAos3(out, vectorRow(rows.m, x, y, z), vectorRow(rows.m + 4, x, y, z), vectorRow(rows.m + 8, x, y, z));
}

void transformPoints(const float* mat3x4, const float* in, float* out, std::size_t count) noexcept {
    const WideRowsA rows = loadRowsA(mat3x4);
    std::size_t i = 0;
    for (; i + kLanesA <= count; i += kLanesA) {
        pointsBlockAos(rows, in + 3 * i, out + 3 * i);
    }
    if (i < count) {
        float buffer[3 * kLanesA] = {};
        copyFloats(buffer, in + 3 * i, 3 * (count - i));
        pointsBlockAos(rows, buffer, buffer);
        copyFloats(out + 3 * i, buffer, 3 * (count - i));
    }
}

void transformVectors(const float* mat3x4, const float* in, float* out, std::size_t count) noexcept {
    const WideRowsA rows = loadRowsA(mat3x4);
    std::size_t i = 0;
    for (; i + kLanesA <= count; i += kLanesA) {
        vectorsBlockAos(rows, in + 3 * i, out + 3 * i);
    }
    if (i < count) {
        float buffer[3 * kLanesA] = {};
        copyFloats(buffer, in + 3 * i, 3 * (count - i));
        vectorsBlockAos(rows, buffer, buffer);
        copyFloats(out + 3 * i, buffer, 3 * (count - i));
    }
}

CYSKALYR_KERNEL_INLINE void pointsBlockSoa(const WideRows& rows, const float* x, const float* y, const float* z,
                                           float* outX, float* outY, float* outZ) noexcept {
    const WideF vx = loadF(x);
    const WideF vy = loadF(y);
    const WideF vz = loadF(z);
    storeF(outX, pointRow(rows.m, vx, vy, vz));
    storeF(outY, pointRow(rows.m + 4, vx, vy, vz));
    storeF(outZ, pointRow(rows.m + 8, vx, vy, vz));
}
CYSKALYR_KERNEL_INLINE void vectorsBlockSoa(const WideRows& rows, const float* x, const float* y, const float* z,
                                            float* outX, float* outY, float* outZ) noexcept {
    const WideF vx = loadF(x);
    const WideF vy = loadF(y);
    const WideF vz = loadF(z);
    storeF(outX, vectorRow(rows.m, vx, vy, vz));
    storeF(outY, vectorRow(rows.m + 4, vx, vy, vz));
    storeF(outZ, vectorRow(rows.m + 8, vx, vy, vz));
}

void transformPointsSoa(const float* mat3x4, const float* x, const float* y, const float* z, float* outX, float* outY,
                        float* outZ, std::size_t count) noexcept {
    const WideRows rows = loadRows(mat3x4);
    std::size_t i = 0;
    for (; i + kLanes <= count; i += kLanes) {
        pointsBlockSoa(rows, x + i, y + i, z + i, outX + i, outY + i, outZ + i);
    }
    if (i < count) {
        float bx[kLanes] = {};
        float by[kLanes] = {};
        float bz[kLanes] = {};
        copyFloats(bx, x + i, count - i);
        copyFloats(by, y + i, count - i);
        copyFloats(bz, z + i, count - i);
        pointsBlockSoa(rows, bx, by, bz, bx, by, bz);
        copyFloats(outX + i, bx, count - i);
        copyFloats(outY + i, by, count - i);
        copyFloats(outZ + i, bz, count - i);
    }
}

void transformVectorsSoa(const float* mat3x4, const float* x, const float* y, const float* z, float* outX, float* outY,
                         float* outZ, std::size_t count) noexcept {
    const WideRows rows = loadRows(mat3x4);
    std::size_t i = 0;
    for (; i + kLanes <= count; i += kLanes) {
        vectorsBlockSoa(rows, x + i, y + i, z + i, outX + i, outY + i, outZ + i);
    }
    if (i < count) {
        float bx[kLanes] = {};
        float by[kLanes] = {};
        float bz[kLanes] = {};
        copyFloats(bx, x + i, count - i);
        copyFloats(by, y + i, count - i);
        copyFloats(bz, z + i, count - i);
        vectorsBlockSoa(rows, bx, by, bz, bx, by, bz);
        copyFloats(outX + i, bx, count - i);
        copyFloats(outY + i, by, count - i);
        copyFloats(outZ + i, bz, count - i);
    }
}

// ---------------------------------------------------------------------------------------------------
// Points through a Mat4, homogeneous result
// ---------------------------------------------------------------------------------------------------
/// The sixteen coefficients of a Mat4, each repeated in every lane (column j at m[4 * j]).
struct WideColumns {
    WideA m[16];
};

/// Component r of (c0*x + c1*y) + (c2*z + c3).   fused: fma(c0, x, c1*y) + fma(c2, z, c3)
CYSKALYR_KERNEL_INLINE WideA clipComponent(const WideColumns& c, std::size_t r, WideA x, WideA y, WideA z) noexcept {
    return addF(mulAddF(c.m[r], x, mulF(c.m[4 + r], y)), mulAddF(c.m[8 + r], z, c.m[12 + r]));
}

CYSKALYR_KERNEL_INLINE void clipBlock(const WideColumns& columns, const float* in, float* out) noexcept {
    WideA x;
    WideA y;
    WideA z;
    loadAos3(in, x, y, z);
    storeAos4(out, clipComponent(columns, 0, x, y, z), clipComponent(columns, 1, x, y, z),
              clipComponent(columns, 2, x, y, z), clipComponent(columns, 3, x, y, z));
}

void transformPointsToClip(const float* mat4, const float* in, float* out, std::size_t count) noexcept {
    WideColumns columns;
    for (std::size_t k = 0; k < 16; ++k) {
        columns.m[k] = splatA(mat4[k]);
    }
    std::size_t i = 0;
    for (; i + kLanesA <= count; i += kLanesA) {
        clipBlock(columns, in + 3 * i, out + 4 * i);
    }
    if (i < count) {
        float padded[3 * kLanesA] = {};
        float result[4 * kLanesA];
        copyFloats(padded, in + 3 * i, 3 * (count - i));
        clipBlock(columns, padded, result);
        copyFloats(out + 4 * i, result, 4 * (count - i));
    }
}

// ---------------------------------------------------------------------------------------------------
// Matrix products
// ---------------------------------------------------------------------------------------------------
inline constexpr std::size_t kQuadFloats = 4 * kQuads;
inline constexpr std::size_t kMat4Steps = 4 / kQuads;

/// Column j of a * b = (a.c0*b_j.x + a.c1*b_j.y) + (a.c2*b_j.z + a.c3*b_j.w). The columns of `a`
/// are repeated in every group; each group of `b` is one of its columns.
/// Fused: fma(a.c0, b_j.x, a.c1*b_j.y) + fma(a.c2, b_j.z, a.c3*b_j.w).
void multiplyMat4(const float* a, std::size_t aStep, const float* b, std::size_t bStep, float* out,
                  std::size_t count) noexcept {
    for (std::size_t i = 0; i < count; ++i) {
        const QuadsF a0 = broadcastQ(a);
        const QuadsF a1 = broadcastQ(a + 4);
        const QuadsF a2 = broadcastQ(a + 8);
        const QuadsF a3 = broadcastQ(a + 12);
        QuadsF result[kMat4Steps];
        for (std::size_t s = 0; s < kMat4Steps; ++s) {
            const QuadsF columns = loadQ(b + s * kQuadFloats);
            result[s] = addQ(mulAddQ(a0, splatQ0(columns), mulQ(a1, splatQ1(columns))),
                             mulAddQ(a2, splatQ2(columns), mulQ(a3, splatQ3(columns))));
        }
        // Stored only now: `out` may be `a` or `b`.
        for (std::size_t s = 0; s < kMat4Steps; ++s) {
            storeQ(out + s * kQuadFloats, result[s]);
        }
        a += aStep;
        b += bStep;
        out += 16;
    }
}

/// Row i of a * b: (a_i0*b.r0 + a_i1*b.r1) + a_i2*b.r2, plus a_i3 on the last element, grouped as
/// (a_i0*b_03 + a_i1*b_13) + (a_i2*b_23 + a_i3). The rows of `b` are repeated in every group; each
/// group of `a` is one of its rows.
/// Fused: fma(a_i0, b.r0, a_i1*b.r1) + a_i2*b.r2, the last element being
/// fma(a_i0, b_03, a_i1*b_13) + fma(a_i2, b_23, a_i3).
void multiplyMat3x4(const float* a, std::size_t aStep, const float* b, std::size_t bStep, float* out,
                    std::size_t count) noexcept {
    for (std::size_t i = 0; i < count; ++i) {
        const QuadsF b0 = broadcastQ(b);
        const QuadsF b1 = broadcastQ(b + 4);
        const QuadsF b2 = broadcastQ(b + 8);
        QuadsF result[kMat3x4Steps];
        for (std::size_t s = 0; s < kMat3x4Steps; ++s) {
            const QuadsF rows = loadRowsQ(a, s);
            const QuadsF third = mulQ(splatQ2(rows), b2);
            // The translation joins element 3 only: the others must stay `third` exactly (adding
            // +0 would turn a -0 into +0).
            const QuadsF tail = blendLane3Q(third, mulAddQ(splatQ2(rows), b2, splatQ3(rows)));
            result[s] = addQ(mulAddQ(splatQ0(rows), b0, mulQ(splatQ1(rows), b1)), tail);
        }
        for (std::size_t s = 0; s < kMat3x4Steps; ++s) {
            storeRowsQ(out, s, result[s]);
        }
        a += aStep;
        b += bStep;
        out += 12;
    }
}

// ---------------------------------------------------------------------------------------------------
// World (f64) to camera-relative (f32)
// ---------------------------------------------------------------------------------------------------
/// The interleaved array is processed as one flat stream of doubles: the origin to subtract
/// repeats every three values, so three vectors of it cover every alignment of the pattern.
void worldToCameraRelative(const double* world, const double* origin, float* out, std::size_t count) noexcept {
    double pattern[3 * kLanesD];
    for (std::size_t k = 0; k < 3 * kLanesD; ++k) {
        pattern[k] = origin[k % 3];
    }
    const WideD origin0 = loadD(pattern);
    const WideD origin1 = loadD(pattern + kLanesD);
    const WideD origin2 = loadD(pattern + 2 * kLanesD);
    std::size_t i = 0;
    for (; i + kLanesD <= count; i += kLanesD) {
        const double* p = world + 3 * i;
        float* q = out + 3 * i;
        storeNarrowD(q, subD(loadD(p), origin0));
        storeNarrowD(q + kLanesD, subD(loadD(p + kLanesD), origin1));
        storeNarrowD(q + 2 * kLanesD, subD(loadD(p + 2 * kLanesD), origin2));
    }
    for (; i < count; ++i) {
        out[3 * i] = static_cast<float>(world[3 * i] - origin[0]);
        out[3 * i + 1] = static_cast<float>(world[3 * i + 1] - origin[1]);
        out[3 * i + 2] = static_cast<float>(world[3 * i + 2] - origin[2]);
    }
}

CYSKALYR_KERNEL_INLINE void relativeStream(const double* in, double origin, float* out, std::size_t count) noexcept {
    const WideD wideOrigin = splatD(origin);
    std::size_t i = 0;
    for (; i + kLanesD <= count; i += kLanesD) {
        storeNarrowD(out + i, subD(loadD(in + i), wideOrigin));
    }
    for (; i < count; ++i) {
        out[i] = static_cast<float>(in[i] - origin);
    }
}

void worldToCameraRelativeSoa(const double* x, const double* y, const double* z, const double* origin, float* outX,
                              float* outY, float* outZ, std::size_t count) noexcept {
    relativeStream(x, origin[0], outX, count);
    relativeStream(y, origin[1], outY, count);
    relativeStream(z, origin[2], outZ, count);
}

// ---------------------------------------------------------------------------------------------------
// Frustum culling
// ---------------------------------------------------------------------------------------------------
inline constexpr unsigned kLaneBits = static_cast<unsigned>((std::uint64_t{1} << kLanes) - 1);

/// The six planes, each coefficient repeated in every lane, and the absolute values of the normals.
struct WidePlanes {
    WideF nx[6];
    WideF ny[6];
    WideF nz[6];
    WideF d[6];
    WideF ax[6];
    WideF ay[6];
    WideF az[6];
};

CYSKALYR_KERNEL_INLINE float absolute(float v) noexcept {
    return 0.0f > v ? -v : v;
}

CYSKALYR_KERNEL_INLINE WidePlanes loadPlanes(const float* planes) noexcept {
    WidePlanes wide;
    for (std::size_t p = 0; p < 6; ++p) {
        wide.nx[p] = splatF(planes[4 * p]);
        wide.ny[p] = splatF(planes[4 * p + 1]);
        wide.nz[p] = splatF(planes[4 * p + 2]);
        wide.d[p] = splatF(planes[4 * p + 3]);
        wide.ax[p] = splatF(absolute(planes[4 * p]));
        wide.ay[p] = splatF(absolute(planes[4 * p + 1]));
        wide.az[p] = splatF(absolute(planes[4 * p + 2]));
    }
    return wide;
}

CYSKALYR_KERNEL_INLINE void clearBits(std::uint64_t* bits, std::size_t count) noexcept {
    const std::size_t words = (count + 63) / 64;
    for (std::size_t w = 0; w < words; ++w) {
        bits[w] = 0;
    }
}

/// ((n.x*c.x + n.y*c.y) + n.z*c.z) + d           fused: fma(n.z, c.z, fma(n.x, c.x, n.y*c.y)) + d
CYSKALYR_KERNEL_INLINE WideF planeDistance(const WidePlanes& planes, std::size_t p, WideF cx, WideF cy,
                                           WideF cz) noexcept {
    return addF(addMulF(mulAddF(planes.nx[p], cx, mulF(planes.ny[p], cy)), planes.nz[p], cz), planes.d[p]);
}

/// One bit per lane: set unless the box is entirely behind a plane.
/// reach = (|n.x|*e.x + |n.y|*e.y) + |n.z|*e.z   fused: fma(|n.z|, e.z, fma(|n.x|, e.x, |n.y|*e.y))
CYSKALYR_KERNEL_INLINE unsigned visibleBoxes(const WidePlanes& planes, const float* centerX, const float* centerY,
                                             const float* centerZ, const float* extentX, const float* extentY,
                                             const float* extentZ) noexcept {
    const WideF cx = loadF(centerX);
    const WideF cy = loadF(centerY);
    const WideF cz = loadF(centerZ);
    const WideF ex = loadF(extentX);
    const WideF ey = loadF(extentY);
    const WideF ez = loadF(extentZ);
    const WideF zero = splatF(0.0f);
    MaskF culled = cmpGtF(zero, zero);
    for (std::size_t p = 0; p < 6; ++p) {
        const WideF reach = addMulF(mulAddF(planes.ax[p], ex, mulF(planes.ay[p], ey)), planes.az[p], ez);
        culled = orM(culled, cmpGtF(zero, addF(planeDistance(planes, p, cx, cy, cz), reach)));
    }
    return ~bitsM(culled) & kLaneBits;
}

/// One bit per lane: set unless the sphere is entirely behind a plane.
CYSKALYR_KERNEL_INLINE unsigned sphereBits(const WidePlanes& planes, WideF cx, WideF cy, WideF cz, WideF r) noexcept {
    const WideF zero = splatF(0.0f);
    MaskF culled = cmpGtF(zero, zero);
    for (std::size_t p = 0; p < 6; ++p) {
        culled = orM(culled, cmpGtF(zero, addF(planeDistance(planes, p, cx, cy, cz), r)));
    }
    return ~bitsM(culled) & kLaneBits;
}

CYSKALYR_KERNEL_INLINE unsigned visibleSpheres(const WidePlanes& planes, const float* centerX, const float* centerY,
                                               const float* centerZ, const float* radius) noexcept {
    return sphereBits(planes, loadF(centerX), loadF(centerY), loadF(centerZ), loadF(radius));
}

void cullAabbs(const float* planes, const float* centerX, const float* centerY, const float* centerZ,
               const float* extentX, const float* extentY, const float* extentZ, std::uint64_t* visibleBits,
               std::size_t count) noexcept {
    const WidePlanes wide = loadPlanes(planes);
    clearBits(visibleBits, count);
    std::size_t i = 0;
    // kLanes divides 64: the bits of one block never straddle two words.
    for (; i + kLanes <= count; i += kLanes) {
        const unsigned visible =
            visibleBoxes(wide, centerX + i, centerY + i, centerZ + i, extentX + i, extentY + i, extentZ + i);
        visibleBits[i >> 6] |= static_cast<std::uint64_t>(visible) << (i & 63);
    }
    if (i < count) {
        const std::size_t rest = count - i;
        float cx[kLanes] = {};
        float cy[kLanes] = {};
        float cz[kLanes] = {};
        float ex[kLanes] = {};
        float ey[kLanes] = {};
        float ez[kLanes] = {};
        copyFloats(cx, centerX + i, rest);
        copyFloats(cy, centerY + i, rest);
        copyFloats(cz, centerZ + i, rest);
        copyFloats(ex, extentX + i, rest);
        copyFloats(ey, extentY + i, rest);
        copyFloats(ez, extentZ + i, rest);
        const unsigned visible = visibleBoxes(wide, cx, cy, cz, ex, ey, ez) & ((1u << rest) - 1u);
        visibleBits[i >> 6] |= static_cast<std::uint64_t>(visible) << (i & 63);
    }
}

void cullSpheres(const float* planes, const float* centerX, const float* centerY, const float* centerZ,
                 const float* radius, std::uint64_t* visibleBits, std::size_t count) noexcept {
    const WidePlanes wide = loadPlanes(planes);
    clearBits(visibleBits, count);
    std::size_t i = 0;
    for (; i + kLanes <= count; i += kLanes) {
        const unsigned visible = visibleSpheres(wide, centerX + i, centerY + i, centerZ + i, radius + i);
        visibleBits[i >> 6] |= static_cast<std::uint64_t>(visible) << (i & 63);
    }
    if (i < count) {
        const std::size_t rest = count - i;
        float cx[kLanes] = {};
        float cy[kLanes] = {};
        float cz[kLanes] = {};
        float r[kLanes] = {};
        copyFloats(cx, centerX + i, rest);
        copyFloats(cy, centerY + i, rest);
        copyFloats(cz, centerZ + i, rest);
        copyFloats(r, radius + i, rest);
        const unsigned visible = visibleSpheres(wide, cx, cy, cz, r) & ((1u << rest) - 1u);
        visibleBits[i >> 6] |= static_cast<std::uint64_t>(visible) << (i & 63);
    }
}

// ---------------------------------------------------------------------------------------------------
// Boxes given by their corners: one ray, or one box, against many
// ---------------------------------------------------------------------------------------------------
// These two have no "a * b + c" step: the exact and the fused units compile the same code.
//
// A node of a bounding-volume hierarchy has 4 or 8 boxes, fewer than the lanes of the wide tiers:
// the last, partial vector is loaded and stored with loadPartialF / storePartialF (masked on AVX2
// and AVX-512), not through a padded copy of the six arrays.

/// The ray, each value repeated in every lane.
struct WideRay {
    WideF origin[3];
    WideF inverse[3];
    WideF maxDistance;
    WideF zero;
    WideF miss;
};

/// Lanes where the ray meets the box, and where it enters it (the miss value in the other lanes).
/// `first` / `last` are the corners the ray meets first and last on each axis.
///   entry = max((first - origin) * inverse, entry), from 0, axis after axis
///   exit  = min((last - origin) * inverse, exit), from maxDistance
/// A NaN product (0 * infinity: the ray is parallel to a face and starts on it) leaves `entry` or
/// `exit` unchanged, because maxF and minF return their second operand then.
CYSKALYR_KERNEL_INLINE MaskF rayEntry(const WideRay& ray, WideF first0, WideF last0, WideF first1, WideF last1,
                                      WideF first2, WideF last2, WideF& entryOut) noexcept {
    WideF entry = ray.zero;
    WideF exit = ray.maxDistance;
    entry = maxF(mulF(subF(first0, ray.origin[0]), ray.inverse[0]), entry);
    exit = minF(mulF(subF(last0, ray.origin[0]), ray.inverse[0]), exit);
    entry = maxF(mulF(subF(first1, ray.origin[1]), ray.inverse[1]), entry);
    exit = minF(mulF(subF(last1, ray.origin[1]), ray.inverse[1]), exit);
    entry = maxF(mulF(subF(first2, ray.origin[2]), ray.inverse[2]), entry);
    exit = minF(mulF(subF(last2, ray.origin[2]), ray.inverse[2]), exit);
    const MaskF hit = cmpGeF(exit, entry);
    entryOut = selectF(hit, entry, ray.miss);
    return hit;
}

void intersectAabbs(const float* rayValues, const float* lowerX, const float* lowerY, const float* lowerZ,
                    const float* upperX, const float* upperY, const float* upperZ, float* entryOut,
                    std::uint64_t* hitBits, std::size_t count) noexcept {
    const float* origin = rayValues;
    const float* inverse = rayValues + 3;
    // The upper corner comes first on an axis the ray travels backwards.
    const float* first[3] = {0.0f > inverse[0] ? upperX : lowerX, 0.0f > inverse[1] ? upperY : lowerY,
                             0.0f > inverse[2] ? upperZ : lowerZ};
    const float* last[3] = {0.0f > inverse[0] ? lowerX : upperX, 0.0f > inverse[1] ? lowerY : upperY,
                            0.0f > inverse[2] ? lowerZ : upperZ};
    WideRay ray;
    for (std::size_t axis = 0; axis < 3; ++axis) {
        ray.origin[axis] = splatF(origin[axis]);
        ray.inverse[axis] = splatF(inverse[axis]);
    }
    ray.maxDistance = splatF(rayValues[6]);
    ray.zero = splatF(0.0f);
    ray.miss = splatF(rayValues[7]);

    clearBits(hitBits, count);
    std::size_t i = 0;
    for (; i + kLanes <= count; i += kLanes) {
        WideF entry;
        const MaskF hit = rayEntry(ray, loadF(first[0] + i), loadF(last[0] + i), loadF(first[1] + i),
                                   loadF(last[1] + i), loadF(first[2] + i), loadF(last[2] + i), entry);
        storeF(entryOut + i, entry);
        hitBits[i >> 6] |= static_cast<std::uint64_t>(bitsM(hit) & kLaneBits) << (i & 63);
    }
    if (i < count) {
        const std::size_t rest = count - i;
        WideF entry;
        const MaskF hit =
            rayEntry(ray, loadPartialF(first[0] + i, rest), loadPartialF(last[0] + i, rest),
                     loadPartialF(first[1] + i, rest), loadPartialF(last[1] + i, rest),
                     loadPartialF(first[2] + i, rest), loadPartialF(last[2] + i, rest), entry);
        storePartialF(entryOut + i, rest, entry);
        hitBits[i >> 6] |= static_cast<std::uint64_t>(bitsM(hit) & ((1u << rest) - 1u)) << (i & 63);
    }
}

/// The query box, each value repeated in every lane.
struct WideBox {
    WideF lower[3];
    WideF upper[3];
};

/// Lanes where the box [lower, upper] is not empty and shares a point with the query box.
CYSKALYR_KERNEL_INLINE MaskF overlapMask(const WideBox& query, WideF lowerX, WideF lowerY, WideF lowerZ, WideF upperX,
                                         WideF upperY, WideF upperZ) noexcept {
    const MaskF x = andM(cmpGeF(query.upper[0], lowerX), cmpGeF(upperX, query.lower[0]));
    const MaskF y = andM(cmpGeF(query.upper[1], lowerY), cmpGeF(upperY, query.lower[1]));
    const MaskF z = andM(cmpGeF(query.upper[2], lowerZ), cmpGeF(upperZ, query.lower[2]));
    const MaskF notEmpty = andM(cmpGeF(upperX, lowerX), andM(cmpGeF(upperY, lowerY), cmpGeF(upperZ, lowerZ)));
    return andM(andM(x, y), andM(z, notEmpty));
}

void overlapAabbs(const float* queryLower, const float* queryUpper, const float* lowerX, const float* lowerY,
                  const float* lowerZ, const float* upperX, const float* upperY, const float* upperZ,
                  std::uint64_t* overlapBits, std::size_t count) noexcept {
    WideBox query;
    for (std::size_t axis = 0; axis < 3; ++axis) {
        query.lower[axis] = splatF(queryLower[axis]);
        query.upper[axis] = splatF(queryUpper[axis]);
    }
    clearBits(overlapBits, count);
    std::size_t i = 0;
    for (; i + kLanes <= count; i += kLanes) {
        const MaskF overlap = overlapMask(query, loadF(lowerX + i), loadF(lowerY + i), loadF(lowerZ + i),
                                          loadF(upperX + i), loadF(upperY + i), loadF(upperZ + i));
        overlapBits[i >> 6] |= static_cast<std::uint64_t>(bitsM(overlap) & kLaneBits) << (i & 63);
    }
    if (i < count) {
        const std::size_t rest = count - i;
        const MaskF overlap =
            overlapMask(query, loadPartialF(lowerX + i, rest), loadPartialF(lowerY + i, rest),
                        loadPartialF(lowerZ + i, rest), loadPartialF(upperX + i, rest),
                        loadPartialF(upperY + i, rest), loadPartialF(upperZ + i, rest));
        overlapBits[i >> 6] |= static_cast<std::uint64_t>(bitsM(overlap) & ((1u << rest) - 1u)) << (i & 63);
    }
}

// ---------------------------------------------------------------------------------------------------
// Clusters of triangles: frustum and cone of normals, bounds of a cloud of points
// ---------------------------------------------------------------------------------------------------
/// The viewpoint, each coordinate repeated in every lane.
struct WideViewpoint {
    WideF x;
    WideF y;
    WideF z;
};

/// One bit per lane: set when the sphere is not entirely behind a plane AND its cone of normals
/// does not face away from the viewpoint. With d = centre - viewpoint:
///   along    = (d.x*a.x + d.y*a.y) + d.z*a.z       fused: fma(d.z, a.z, fma(d.x, a.x, d.y*a.y))
///   distance = sqrt((d.x*d.x + d.y*d.y) + d.z*d.z) fused: sqrt(fma(d.z, d.z, fma(d.x, d.x, d.y*d.y)))
///   away when along >= cutoff * distance + radius  fused: fma(cutoff, distance, radius)
CYSKALYR_KERNEL_INLINE unsigned visibleClusters(const WidePlanes& planes, const WideViewpoint& eye, WideF cx, WideF cy,
                                                WideF cz, WideF r, WideF ax, WideF ay, WideF az,
                                                WideF cutoff) noexcept {
    const WideF zero = splatF(0.0f);
    MaskF culled = cmpGtF(zero, zero);
    for (std::size_t p = 0; p < 6; ++p) {
        culled = orM(culled, cmpGtF(zero, addF(planeDistance(planes, p, cx, cy, cz), r)));
    }
    const WideF dx = subF(cx, eye.x);
    const WideF dy = subF(cy, eye.y);
    const WideF dz = subF(cz, eye.z);
    const WideF along = addMulF(mulAddF(dx, ax, mulF(dy, ay)), dz, az);
    const WideF distance = sqrtF(addMulF(mulAddF(dx, dx, mulF(dy, dy)), dz, dz));
    culled = orM(culled, cmpGeF(along, mulAddF(cutoff, distance, r)));
    return ~bitsM(culled) & kLaneBits;
}

/// One bit per lane: set when the cone of normals faces away from the viewpoint (the last line of
/// visibleClusters, alone).
CYSKALYR_KERNEL_INLINE unsigned awayBits(const WideViewpoint& eye, WideF cx, WideF cy, WideF cz, WideF r, WideF ax,
                                         WideF ay, WideF az, WideF cutoff) noexcept {
    const WideF dx = subF(cx, eye.x);
    const WideF dy = subF(cy, eye.y);
    const WideF dz = subF(cz, eye.z);
    const WideF along = addMulF(mulAddF(dx, ax, mulF(dy, ay)), dz, az);
    const WideF distance = sqrtF(addMulF(mulAddF(dx, dx, mulF(dy, dy)), dz, dz));
    return bitsM(cmpGeF(along, mulAddF(cutoff, distance, r))) & kLaneBits;
}

void cullSpheresAndCones(const float* planes, const float* centerX, const float* centerY, const float* centerZ,
                         const float* radius, const float* axisX, const float* axisY, const float* axisZ,
                         const float* cutoff, const float* viewpoint, std::uint64_t* visibleBits,
                         std::size_t count) noexcept {
    const WidePlanes wide = loadPlanes(planes);
    const WideViewpoint eye = {splatF(viewpoint[0]), splatF(viewpoint[1]), splatF(viewpoint[2])};
    clearBits(visibleBits, count);
    std::size_t i = 0;
    for (; i + kLanes <= count; i += kLanes) {
        const unsigned visible =
            visibleClusters(wide, eye, loadF(centerX + i), loadF(centerY + i), loadF(centerZ + i), loadF(radius + i),
                            loadF(axisX + i), loadF(axisY + i), loadF(axisZ + i), loadF(cutoff + i));
        visibleBits[i >> 6] |= static_cast<std::uint64_t>(visible) << (i & 63);
    }
    if (i < count) {
        const std::size_t rest = count - i;
        const unsigned visible =
            visibleClusters(wide, eye, loadPartialF(centerX + i, rest), loadPartialF(centerY + i, rest),
                            loadPartialF(centerZ + i, rest), loadPartialF(radius + i, rest),
                            loadPartialF(axisX + i, rest), loadPartialF(axisY + i, rest),
                            loadPartialF(axisZ + i, rest), loadPartialF(cutoff + i, rest)) &
            ((1u << rest) - 1u);
        visibleBits[i >> 6] |= static_cast<std::uint64_t>(visible) << (i & 63);
    }
}

// ---------------------------------------------------------------------------------------------------
// The same two tests on records of four floats (an array of structures)
// ---------------------------------------------------------------------------------------------------
// Bounds stored record after record, as a GPU buffer wants them: (x, y, z, radius) for a sphere and
// (axis x, y, z, cutoff) for a cone, `stride` bytes from one record to the next. Each record is
// read by one unaligned load of 16 bytes and kLanes of them are turned into four vectors in the
// registers (loadRecords4): no copy into separate arrays. The tests are those of cullSpheres and
// cullSpheresAndCones, operation for operation, hence the same visibility bits.

/// The `rest` (fewer than kLanes) records at `first`, the missing lanes being zeros.
CYSKALYR_KERNEL_INLINE void loadRecordsPartial(const float* first, std::size_t stride, std::size_t rest, WideF& a,
                                               WideF& b, WideF& c, WideF& d) noexcept {
    float padded[4 * kLanes] = {};
    for (std::size_t k = 0; k < rest; ++k) {
        const float* record = recordAt(first, stride, k);
        padded[4 * k] = record[0];
        padded[4 * k + 1] = record[1];
        padded[4 * k + 2] = record[2];
        padded[4 * k + 3] = record[3];
    }
    loadRecords4(padded, 4 * sizeof(float), a, b, c, d);
}

void cullSphereRecords(const float* planes, const float* spheres, std::size_t stride, std::uint64_t* visibleBits,
                       std::size_t count) noexcept {
    const WidePlanes wide = loadPlanes(planes);
    clearBits(visibleBits, count);
    WideF cx;
    WideF cy;
    WideF cz;
    WideF r;
    std::size_t i = 0;
    for (; i + kLanes <= count; i += kLanes) {
        loadRecords4(recordAt(spheres, stride, i), stride, cx, cy, cz, r);
        visibleBits[i >> 6] |= static_cast<std::uint64_t>(sphereBits(wide, cx, cy, cz, r)) << (i & 63);
    }
    if (i < count) {
        const std::size_t rest = count - i;
        loadRecordsPartial(recordAt(spheres, stride, i), stride, rest, cx, cy, cz, r);
        const unsigned visible = sphereBits(wide, cx, cy, cz, r) & ((1u << rest) - 1u);
        visibleBits[i >> 6] |= static_cast<std::uint64_t>(visible) << (i & 63);
    }
}

void cullSphereAndConeRecords(const float* planes, const float* spheres, std::size_t sphereStride, const float* cones,
                              std::size_t coneStride, const float* viewpoint, std::uint64_t* visibleBits,
                              std::size_t count) noexcept {
    const WidePlanes wide = loadPlanes(planes);
    const WideViewpoint eye = {splatF(viewpoint[0]), splatF(viewpoint[1]), splatF(viewpoint[2])};
    clearBits(visibleBits, count);
    WideF cx;
    WideF cy;
    WideF cz;
    WideF r;
    WideF ax;
    WideF ay;
    WideF az;
    WideF cutoff;
    std::size_t i = 0;
    for (; i + kLanes <= count; i += kLanes) {
        loadRecords4(recordAt(spheres, sphereStride, i), sphereStride, cx, cy, cz, r);
        // The cones of a block that is entirely outside the frustum are not even read: in a scene
        // sorted in space, most blocks are either all in or all out.
        const unsigned inFrustum = sphereBits(wide, cx, cy, cz, r);
        if (inFrustum == 0) {
            continue;
        }
        loadRecords4(recordAt(cones, coneStride, i), coneStride, ax, ay, az, cutoff);
        const unsigned visible = inFrustum & ~awayBits(eye, cx, cy, cz, r, ax, ay, az, cutoff);
        visibleBits[i >> 6] |= static_cast<std::uint64_t>(visible) << (i & 63);
    }
    if (i < count) {
        const std::size_t rest = count - i;
        loadRecordsPartial(recordAt(spheres, sphereStride, i), sphereStride, rest, cx, cy, cz, r);
        loadRecordsPartial(recordAt(cones, coneStride, i), coneStride, rest, ax, ay, az, cutoff);
        const unsigned visible = visibleClusters(wide, eye, cx, cy, cz, r, ax, ay, az, cutoff) & ((1u << rest) - 1u);
        visibleBits[i >> 6] |= static_cast<std::uint64_t>(visible) << (i & 63);
    }
}

// minF(v, m) and maxF(v, m) return `m` when `v` is NaN: NaN values are skipped, and the running
// minima and maxima never hold one. The order in which the values are combined then does not
// matter (the only values that compare equal with different bits are the two zeros, and a zero
// bound is turned into +0 by positiveZero). Two things follow: the lanes are folded by
// reduceMinF / reduceMaxF, and the last, partial vector of an array is replaced by its last FULL
// vector, which reads some elements a second time. Arrays shorter than a vector are walked
// element by element.
//
// Where a comparison and a selection are two instructions (NEON), the loop is bounded by their
// number: the running bounds are then kept by minNumberF / maxNumberF, one instruction each, which
// are wrong only for a signalling NaN. The coordinates are also summed: a NaN among them, of
// either kind, makes the sum a NaN, and the cloud is then walked again with minF / maxF. So is a
// cloud that holds infinities of both signs: slower, never different.
/// `v`, a zero of either sign becoming +0. Deliberately not "v + 0.0f": MSVC 19.40 drops that
/// addition when it merges the stores of a box into a packed one (it takes the sum with a vector
/// of zeros for the vector itself), and the sign of a zero bound then depended on the caller.
CYSKALYR_KERNEL_INLINE float positiveZero(float v) noexcept {
    return v == 0.0f ? 0.0f : v;
}

struct WideBounds {
    WideF lowX;
    WideF lowY;
    WideF lowZ;
    WideF highX;
    WideF highY;
    WideF highZ;
};

/// One vector of points into the running bounds. `everyNaN`: with minF / maxF, which skip every
/// NaN; otherwise with minNumberF / maxNumberF, the coordinates being added to `sum`.
CYSKALYR_KERNEL_INLINE void growBounds(WideBounds& box, WideF& sum, const float* x, const float* y, const float* z,
                                       bool everyNaN) noexcept {
    const WideF vx = loadF(x);
    const WideF vy = loadF(y);
    const WideF vz = loadF(z);
    if (everyNaN) {
        box.lowX = minF(vx, box.lowX);
        box.lowY = minF(vy, box.lowY);
        box.lowZ = minF(vz, box.lowZ);
        box.highX = maxF(vx, box.highX);
        box.highY = maxF(vy, box.highY);
        box.highZ = maxF(vz, box.highZ);
    } else {
        box.lowX = minNumberF(vx, box.lowX);
        box.lowY = minNumberF(vy, box.lowY);
        box.lowZ = minNumberF(vz, box.lowZ);
        box.highX = maxNumberF(vx, box.highX);
        box.highY = maxNumberF(vy, box.highY);
        box.highZ = maxNumberF(vz, box.highZ);
        sum = addF(sum, addF(addF(vx, vy), vz));
    }
}

/// out = lower x, y, z then upper x, y, z of `count` points. Returns false, `out` being then
/// unspecified, when `everyNaN` is false and a coordinate may have been a NaN.
CYSKALYR_KERNEL_INLINE bool boxOfPointsPass(const float* x, const float* y, const float* z, std::size_t count,
                                            float infinity, float* out, bool everyNaN) noexcept {
    float lowX = infinity;
    float lowY = infinity;
    float lowZ = infinity;
    float highX = -infinity;
    float highY = -infinity;
    float highZ = -infinity;
    std::size_t i = 0;
    if (count >= kLanes) {
        WideBounds box = {splatF(lowX), splatF(lowY), splatF(lowZ), splatF(highX), splatF(highY), splatF(highZ)};
        WideF sum = splatF(0.0f);
        for (; i + kLanes <= count; i += kLanes) {
            growBounds(box, sum, x + i, y + i, z + i, everyNaN);
        }
        if (i < count) {
            const std::size_t last = count - kLanes;
            growBounds(box, sum, x + last, y + last, z + last, everyNaN);
            i = count;
        }
        if (!everyNaN && bitsM(cmpGeF(sum, sum)) != kLaneBits) {
            return false;
        }
        lowX = reduceMinF(box.lowX);
        lowY = reduceMinF(box.lowY);
        lowZ = reduceMinF(box.lowZ);
        highX = reduceMaxF(box.highX);
        highY = reduceMaxF(box.highY);
        highZ = reduceMaxF(box.highZ);
    }
    for (; i < count; ++i) {
        lowX = lowX > x[i] ? x[i] : lowX;
        lowY = lowY > y[i] ? y[i] : lowY;
        lowZ = lowZ > z[i] ? z[i] : lowZ;
        highX = x[i] > highX ? x[i] : highX;
        highY = y[i] > highY ? y[i] : highY;
        highZ = z[i] > highZ ? z[i] : highZ;
    }
    out[0] = positiveZero(lowX);
    out[1] = positiveZero(lowY);
    out[2] = positiveZero(lowZ);
    out[3] = positiveZero(highX);
    out[4] = positiveZero(highY);
    out[5] = positiveZero(highZ);
    return true;
}

/// out = lower x, y, z then upper x, y, z of `count` points.
CYSKALYR_KERNEL_INLINE void boxOfPoints(const float* x, const float* y, const float* z, std::size_t count,
                                        float infinity, float* out) noexcept {
    if constexpr (kNumberMinSkipsEveryNaN) {
        (void)boxOfPointsPass(x, y, z, count, infinity, out, true);
    } else {
        if (!boxOfPointsPass(x, y, z, count, infinity, out, false)) {
            (void)boxOfPointsPass(x, y, z, count, infinity, out, true);
        }
    }
}

CYSKALYR_KERNEL_INLINE WideF squaredDistances(const float* x, const float* y, const float* z, WideF cx, WideF cy,
                                              WideF cz) noexcept {
    const WideF dx = subF(loadF(x), cx);
    const WideF dy = subF(loadF(y), cy);
    const WideF dz = subF(loadF(z), cz);
    return addF(addF(mulF(dx, dx), mulF(dy, dy)), mulF(dz, dz));
}

/// Always a multiplication then an addition, in the fused units too: the radius of a refitted
/// bound is stored, and must be the same on every machine. A squared distance is the result of an
/// addition, never a signalling NaN and never -0: maxNumberF is maxF here.
CYSKALYR_KERNEL_INLINE float farthestSquared(const float* x, const float* y, const float* z, std::size_t count,
                                             const float* center) noexcept {
    float result = 0.0f;
    std::size_t i = 0;
    if (count >= kLanes) {
        const WideF cx = splatF(center[0]);
        const WideF cy = splatF(center[1]);
        const WideF cz = splatF(center[2]);
        WideF farthest = splatF(0.0f);
        for (; i + kLanes <= count; i += kLanes) {
            farthest = maxNumberF(squaredDistances(x + i, y + i, z + i, cx, cy, cz), farthest);
        }
        if (i < count) {
            const std::size_t last = count - kLanes;
            farthest = maxNumberF(squaredDistances(x + last, y + last, z + last, cx, cy, cz), farthest);
            i = count;
        }
        result = reduceMaxF(farthest);
    }
    for (; i < count; ++i) {
        const float dx = x[i] - center[0];
        const float dy = y[i] - center[1];
        const float dz = z[i] - center[2];
        const float squared = (dx * dx + dy * dy) + dz * dz;
        result = squared > result ? squared : result;
    }
    return result;
}

void boundsOfPoints(const float* x, const float* y, const float* z, std::size_t count, float* out) noexcept {
    // out[5] holds +infinity on entry: this file has no floating-point constant of its own.
    const float infinity = out[5];
    boxOfPoints(x, y, z, count, infinity, out);
}

float maxDistanceSquared(const float* x, const float* y, const float* z, std::size_t count,
                         const float* center) noexcept {
    return farthestSquared(x, y, z, count, center);
}

/// Many small clouds in one call (the clusters of a mesh): the two functions above for each range,
/// the distances being taken from the centre of the box, (lower + upper) * 0.5 as Aabb::center().
void boundsOfPointRanges(const float* x, const float* y, const float* z, const std::uint32_t* offsets,
                         const std::uint32_t* counts, std::size_t rangeCount, const float* infinity, float* outBoxes,
                         float* outRadiusSquared) noexcept {
    const float unbounded = *infinity;
    for (std::size_t range = 0; range < rangeCount; ++range) {
        const std::size_t first = offsets[range];
        const std::size_t count = counts[range];
        float* box = outBoxes + 6 * range;
        boxOfPoints(x + first, y + first, z + first, count, unbounded, box);
        const float center[3] = {(box[0] + box[3]) * 0.5f, (box[1] + box[4]) * 0.5f, (box[2] + box[5]) * 0.5f};
        outRadiusSquared[range] = farthestSquared(x + first, y + first, z + first, count, center);
    }
}

// ---------------------------------------------------------------------------------------------------
// Translation of separate arrays (a floating origin that moves)
// ---------------------------------------------------------------------------------------------------
CYSKALYR_KERNEL_INLINE void translateStream(const float* in, float offset, float* out, std::size_t count) noexcept {
    const WideF wide = splatF(offset);
    std::size_t i = 0;
    for (; i + kLanes <= count; i += kLanes) {
        storeF(out + i, addF(loadF(in + i), wide));
    }
    for (; i < count; ++i) {
        out[i] = in[i] + offset;
    }
}

void translatePointsSoa(const float* x, const float* y, const float* z, const float* offset, float* outX, float* outY,
                        float* outZ, std::size_t count) noexcept {
    translateStream(x, offset[0], outX, count);
    translateStream(y, offset[1], outY, count);
    translateStream(z, offset[2], outZ, count);
}

// ---------------------------------------------------------------------------------------------------
// Elementary functions over arrays
// ---------------------------------------------------------------------------------------------------
#include "ArrayMath.inl"

constexpr KernelTable kTable = {
    &transformPoints,          &transformVectors, &transformPointsSoa, &transformVectorsSoa,
    &transformPointsToClip,    &multiplyMat4,     &multiplyMat3x4,     &worldToCameraRelative,
    &worldToCameraRelativeSoa, &cullAabbs,        &cullSpheres,        &intersectAabbs,
    &overlapAabbs,             &cullSpheresAndCones, &boundsOfPoints,  &maxDistanceSquared,
    &translatePointsSoa,       &boundsOfPointRanges, &cullSphereRecords, &cullSphereAndConeRecords,
    &sinArray,                 &cosArray,         &sinCosArray,        &expArray,
    &exp2Array,                &logArray,         &log2Array,          &fastSinArray,
    &fastCosArray,             &fastSinCosArray,  &fastExpArray,       &fastExp2Array,
    &fastLogArray,             &fastLog2Array,
};

} // namespace

const KernelTable& table() noexcept {
    return kTable;
}

} // namespace cyskalyr::kernels::CYSKALYR_KERNEL_NAMESPACE
