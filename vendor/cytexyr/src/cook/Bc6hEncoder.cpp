// Original CyTexyr BC6H encoder (MIT). Single-region modes 11-14 (10-bit plain endpoints and
// 11/12/16-bit base + delta endpoints), PCA endpoint fit, least-squares refinement and a
// quantized coordinate descent. The error metric is the squared error of the decoded half-float
// bit patterns, i.e. a log-like metric suited to HDR content. Bit layouts follow the D3D11
// specification (cross-checked against the bcdec reference decoder in the tests).

#include "cytexyr/cook/BlockEncoder.h"

#include "cytexyr/core/Half.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace cytexyr {
namespace {

constexpr int kWeights4[16] = {0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64};

struct ModeDesc {
    std::uint32_t modeBits;
    int endpointBits;
    int deltaBits; // 0 -> endpoints stored explicitly
};

constexpr ModeDesc kModes[4] = {
    {0x03u, 10, 0}, // mode 11
    {0x07u, 11, 9}, // mode 12
    {0x0Bu, 12, 8}, // mode 13
    {0x0Fu, 16, 4}, // mode 14
};

int unquantize(int val, int bits, bool sgn) noexcept {
    if (!sgn) {
        if (bits >= 15) {
            return val;
        }
        if (val == 0) {
            return 0;
        }
        if (val == (1 << bits) - 1) {
            return 0xFFFF;
        }
        return ((val << 16) + 0x8000) >> bits;
    }
    if (bits >= 16) {
        return val;
    }
    const bool neg = val < 0;
    int m = neg ? -val : val;
    int unq = 0;
    if (m == 0) {
        unq = 0;
    } else if (m >= (1 << (bits - 1)) - 1) {
        unq = 0x7FFF;
    } else {
        unq = ((m << 15) + 0x4000) >> (bits - 1);
    }
    return neg ? -unq : unq;
}

/// Decoder output as a signed integer (sign-magnitude half bits mapped to +-magnitude).
int finishUnquantize(int v, bool sgn) noexcept {
    if (!sgn) {
        return (v * 31) >> 6;
    }
    return v < 0 ? -(((-v) * 31) >> 5) : (v * 31) >> 5;
}

int interpolate(int a, int b, int index) noexcept {
    const int w = kWeights4[index];
    return (a * (64 - w) + b * w + 32) >> 6;
}

struct Endpoints {
    int e0[3];
    int e1[3];
};

struct BlockTarget {
    int t[16][3];    // target decoder outputs (signed half-bit integers)
    float u[16][3];  // targets in the interpolation (unquantized) domain
    bool sgn;
};

int quantizeEndpoint(float u, int bits, bool sgn) noexcept {
    if (!sgn) {
        if (bits >= 15) {
            return std::clamp(static_cast<int>(std::lround(u)), 0, 65535);
        }
        const int maxV = (1 << bits) - 1;
        const int guess = static_cast<int>(std::floor(u * static_cast<float>(1 << bits) / 65536.0f));
        int best = 0;
        float bestErr = std::numeric_limits<float>::max();
        for (int e = guess - 1; e <= guess + 1; ++e) {
            const int c = std::clamp(e, 0, maxV);
            const float err = std::fabs(static_cast<float>(unquantize(c, bits, false)) - u);
            if (err < bestErr) {
                bestErr = err;
                best = c;
            }
        }
        return best;
    }
    if (bits >= 16) {
        return std::clamp(static_cast<int>(std::lround(u)), -32768, 32767);
    }
    const int maxM = (1 << (bits - 1)) - 1;
    const float m = std::fabs(u);
    const int guess = static_cast<int>(std::floor(m * static_cast<float>(1 << (bits - 1)) / 32768.0f));
    int best = 0;
    float bestErr = std::numeric_limits<float>::max();
    for (int e = guess - 1; e <= guess + 1; ++e) {
        const int c = std::clamp(e, 0, maxM);
        const float err = std::fabs(static_cast<float>(unquantize(c, bits, true)) - m);
        if (err < bestErr) {
            bestErr = err;
            best = c;
        }
    }
    return u < 0.0f ? -best : best;
}

int endpointMin(int bits, bool sgn) noexcept {
    return sgn ? -((1 << (bits - 1)) - 1) : 0;
}
int endpointMax(int bits, bool sgn) noexcept {
    return sgn ? (1 << (bits - 1)) - 1 : (1 << bits) - 1;
}

/// Evaluates endpoints in a mode: fills indices (anchor-fixed, possibly swapping endpoints) and
/// returns the squared error, or max() when the endpoints are not representable.
std::int64_t evaluate(const BlockTarget& bt, const ModeDesc& mode, Endpoints& ep, int idx[16]) noexcept {
    const int bits = mode.endpointBits;
    if (mode.deltaBits > 0) {
        const int lo = -(1 << (mode.deltaBits - 1));
        const int hi = (1 << (mode.deltaBits - 1)) - 1;
        for (int c = 0; c < 3; ++c) {
            const int d = ep.e1[c] - ep.e0[c];
            if (d < lo || d > hi) {
                return std::numeric_limits<std::int64_t>::max();
            }
        }
    }
    int palette[3][16];
    for (int c = 0; c < 3; ++c) {
        const int a = unquantize(ep.e0[c], bits, bt.sgn);
        const int b = unquantize(ep.e1[c], bits, bt.sgn);
        for (int i = 0; i < 16; ++i) {
            palette[c][i] = finishUnquantize(interpolate(a, b, i), bt.sgn);
        }
    }
    std::int64_t total = 0;
    for (int p = 0; p < 16; ++p) {
        std::int64_t best = std::numeric_limits<std::int64_t>::max();
        int bestI = 0;
        for (int i = 0; i < 16; ++i) {
            std::int64_t e = 0;
            for (int c = 0; c < 3; ++c) {
                const std::int64_t d = palette[c][i] - bt.t[p][c];
                e += d * d;
            }
            if (e < best) {
                best = e;
                bestI = i;
            }
        }
        idx[p] = bestI;
        total += best;
    }
    if (idx[0] >= 8) { // anchor texel index must have its MSB clear: swap endpoints
        for (int c = 0; c < 3; ++c) {
            std::swap(ep.e0[c], ep.e1[c]);
        }
        for (int p = 0; p < 16; ++p) {
            idx[p] = 15 - idx[p];
        }
        if (mode.deltaBits > 0) {
            const int lo = -(1 << (mode.deltaBits - 1));
            const int hi = (1 << (mode.deltaBits - 1)) - 1;
            for (int c = 0; c < 3; ++c) {
                const int d = ep.e1[c] - ep.e0[c];
                if (d < lo || d > hi) {
                    return std::numeric_limits<std::int64_t>::max();
                }
            }
        }
    }
    return total;
}

Endpoints quantizePair(const float a[3], const float b[3], const ModeDesc& mode, bool sgn) noexcept {
    Endpoints ep{};
    for (int c = 0; c < 3; ++c) {
        ep.e0[c] = quantizeEndpoint(a[c], mode.endpointBits, sgn);
        ep.e1[c] = quantizeEndpoint(b[c], mode.endpointBits, sgn);
        if (mode.deltaBits > 0) {
            const int lo = -(1 << (mode.deltaBits - 1));
            const int hi = (1 << (mode.deltaBits - 1)) - 1;
            const int d = std::clamp(ep.e1[c] - ep.e0[c], lo, hi);
            ep.e1[c] = std::clamp(ep.e0[c] + d, endpointMin(mode.endpointBits, sgn),
                                  endpointMax(mode.endpointBits, sgn));
        }
    }
    return ep;
}

/// Least-squares endpoints (interpolation domain) for fixed indices.
bool refitEndpoints(const BlockTarget& bt, const int idx[16], float a[3], float b[3]) noexcept {
    double s00 = 0;
    double s01 = 0;
    double s11 = 0;
    double r0[3] = {0, 0, 0};
    double r1[3] = {0, 0, 0};
    for (int p = 0; p < 16; ++p) {
        const double w = kWeights4[idx[p]] / 64.0;
        const double iw = 1.0 - w;
        s00 += iw * iw;
        s01 += iw * w;
        s11 += w * w;
        for (int c = 0; c < 3; ++c) {
            r0[c] += iw * bt.u[p][c];
            r1[c] += w * bt.u[p][c];
        }
    }
    const double det = s00 * s11 - s01 * s01;
    if (std::fabs(det) < 1e-9) {
        return false;
    }
    for (int c = 0; c < 3; ++c) {
        a[c] = static_cast<float>((r0[c] * s11 - r1[c] * s01) / det);
        b[c] = static_cast<float>((r1[c] * s00 - r0[c] * s01) / det);
    }
    return true;
}

struct BitWriter {
    std::uint8_t bytes[16]{};
    int pos = 0;
    void put(std::uint32_t value, int count) noexcept {
        for (int i = 0; i < count; ++i, ++pos) {
            if (((value >> i) & 1u) != 0u) {
                bytes[pos >> 3] = static_cast<std::uint8_t>(bytes[pos >> 3] | (1u << (pos & 7)));
            }
        }
    }
    /// Writes bits [hiBit .. loBit] of value, highest first (reversed fields of modes 13/14).
    void putReversed(std::uint32_t value, int hiBit, int loBit) noexcept {
        for (int b = hiBit; b >= loBit; --b) {
            put((value >> b) & 1u, 1);
        }
    }
};

void writeBlock(const ModeDesc& mode, const Endpoints& ep, const int idx[16], std::uint8_t out[16]) noexcept {
    BitWriter w;
    const std::uint32_t bitsMask = (mode.endpointBits >= 32) ? 0xFFFFFFFFu : ((1u << mode.endpointBits) - 1u);
    std::uint32_t e0[3];
    std::uint32_t x[3];
    for (int c = 0; c < 3; ++c) {
        e0[c] = static_cast<std::uint32_t>(ep.e0[c]) & bitsMask;
        if (mode.deltaBits > 0) {
            x[c] = static_cast<std::uint32_t>(ep.e1[c] - ep.e0[c]) & ((1u << mode.deltaBits) - 1u);
        } else {
            x[c] = static_cast<std::uint32_t>(ep.e1[c]) & bitsMask;
        }
    }
    w.put(mode.modeBits, 5);
    w.put(e0[0] & 0x3FFu, 10);
    w.put(e0[1] & 0x3FFu, 10);
    w.put(e0[2] & 0x3FFu, 10);
    for (int c = 0; c < 3; ++c) {
        switch (mode.endpointBits) {
        case 10:
            w.put(x[c], 10);
            break;
        case 11:
            w.put(x[c], 9);
            w.put((e0[c] >> 10) & 1u, 1);
            break;
        case 12:
            w.put(x[c], 8);
            w.putReversed(e0[c], 11, 10);
            break;
        case 16:
        default:
            w.put(x[c], 4);
            w.putReversed(e0[c], 15, 10);
            break;
        }
    }
    w.put(static_cast<std::uint32_t>(idx[0]), 3);
    for (int p = 1; p < 16; ++p) {
        w.put(static_cast<std::uint32_t>(idx[p]), 4);
    }
    std::memcpy(out, w.bytes, 16);
}

} // namespace

void encodeBc6hBlock(const float rgb[48], bool isSigned, EncodeQuality quality,
                     std::uint8_t outBlock[16]) noexcept {
    BlockTarget bt{};
    bt.sgn = isSigned;
    const float limit = 65504.0f;
    for (int p = 0; p < 16; ++p) {
        for (int c = 0; c < 3; ++c) {
            float v = rgb[p * 3 + c];
            if (!(v == v)) { // NaN
                v = 0.0f;
            }
            v = std::clamp(v, isSigned ? -limit : 0.0f, limit);
            const std::uint16_t h = floatToHalf(v);
            const int t = (h & 0x8000u) != 0u ? -static_cast<int>(h & 0x7FFFu) : static_cast<int>(h & 0x7FFFu);
            bt.t[p][c] = t;
            bt.u[p][c] = static_cast<float>(t) * (isSigned ? 32.0f / 31.0f : 64.0f / 31.0f);
        }
    }

    // PCA in the interpolation domain.
    float mean[3] = {0, 0, 0};
    for (int p = 0; p < 16; ++p) {
        for (int c = 0; c < 3; ++c) {
            mean[c] += bt.u[p][c] / 16.0f;
        }
    }
    double cov[6] = {0, 0, 0, 0, 0, 0};
    for (int p = 0; p < 16; ++p) {
        const double d0 = bt.u[p][0] - mean[0];
        const double d1 = bt.u[p][1] - mean[1];
        const double d2 = bt.u[p][2] - mean[2];
        cov[0] += d0 * d0;
        cov[1] += d0 * d1;
        cov[2] += d0 * d2;
        cov[3] += d1 * d1;
        cov[4] += d1 * d2;
        cov[5] += d2 * d2;
    }
    double axis[3] = {1.0, 1.0, 1.0};
    for (int it = 0; it < 12; ++it) {
        const double nx = cov[0] * axis[0] + cov[1] * axis[1] + cov[2] * axis[2];
        const double ny = cov[1] * axis[0] + cov[3] * axis[1] + cov[4] * axis[2];
        const double nz = cov[2] * axis[0] + cov[4] * axis[1] + cov[5] * axis[2];
        const double len = std::sqrt(nx * nx + ny * ny + nz * nz);
        if (len < 1e-12) {
            break;
        }
        axis[0] = nx / len;
        axis[1] = ny / len;
        axis[2] = nz / len;
    }
    {
        const double len = std::sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]);
        for (double& a : axis) {
            a /= len;
        }
    }
    double tMin = std::numeric_limits<double>::max();
    double tMax = -std::numeric_limits<double>::max();
    for (int p = 0; p < 16; ++p) {
        const double t = (bt.u[p][0] - mean[0]) * axis[0] + (bt.u[p][1] - mean[1]) * axis[1] +
                         (bt.u[p][2] - mean[2]) * axis[2];
        tMin = std::min(tMin, t);
        tMax = std::max(tMax, t);
    }
    float a0[3];
    float b0[3];
    const float uMin = isSigned ? -32767.0f : 0.0f;
    const float uMax = isSigned ? 32767.0f : 65535.0f;
    for (int c = 0; c < 3; ++c) {
        a0[c] = std::clamp(static_cast<float>(mean[c] + axis[c] * tMin), uMin, uMax);
        b0[c] = std::clamp(static_cast<float>(mean[c] + axis[c] * tMax), uMin, uMax);
    }

    const int refits = quality == EncodeQuality::fast ? 1 : (quality == EncodeQuality::normal ? 2 : 4);
    const int descentPasses = quality == EncodeQuality::fast ? 0 : (quality == EncodeQuality::normal ? 1 : 3);

    std::int64_t bestErr = std::numeric_limits<std::int64_t>::max();
    int bestMode = 0;
    Endpoints bestEp{};
    int bestIdx[16]{};
    for (int m = 0; m < 4; ++m) {
        const ModeDesc& mode = kModes[m];
        float a[3] = {a0[0], a0[1], a0[2]};
        float b[3] = {b0[0], b0[1], b0[2]};
        for (int r = 0; r < refits; ++r) {
            Endpoints ep = quantizePair(a, b, mode, isSigned);
            int idx[16];
            const std::int64_t err = evaluate(bt, mode, ep, idx);
            if (err < bestErr) {
                bestErr = err;
                bestMode = m;
                bestEp = ep;
                std::memcpy(bestIdx, idx, sizeof(idx));
            }
            if (err == std::numeric_limits<std::int64_t>::max() || !refitEndpoints(bt, idx, a, b)) {
                break;
            }
            for (int c = 0; c < 3; ++c) {
                a[c] = std::clamp(a[c], uMin, uMax);
                b[c] = std::clamp(b[c], uMin, uMax);
            }
        }
    }
    // Coordinate descent on the quantized endpoints of the best mode.
    const ModeDesc& mode = kModes[bestMode];
    for (int pass = 0; pass < descentPasses && bestErr > 0; ++pass) {
        bool improved = false;
        for (int coord = 0; coord < 6; ++coord) {
            for (int step : {-1, 1, -2, 2}) {
                Endpoints ep = bestEp;
                int* v = coord < 3 ? &ep.e0[coord] : &ep.e1[coord - 3];
                const int nv = *v + step;
                if (nv < endpointMin(mode.endpointBits, isSigned) || nv > endpointMax(mode.endpointBits, isSigned)) {
                    continue;
                }
                *v = nv;
                int idx[16];
                const std::int64_t err = evaluate(bt, mode, ep, idx);
                if (err < bestErr) {
                    bestErr = err;
                    bestEp = ep;
                    std::memcpy(bestIdx, idx, sizeof(idx));
                    improved = true;
                }
            }
        }
        if (!improved) {
            break;
        }
    }
    writeBlock(kModes[bestMode], bestEp, bestIdx, outBlock);
}

} // namespace cytexyr
