// CySkalyr - kernels/ArrayMath.inl (internal)
// The exact elementary functions over arrays (batch/ArrayMath.h), included by KernelsImpl.inl
// inside the kernel namespace of each instruction set.
//
// Every f32 function of core/Math.h computes in f64 with additions, subtractions,
// multiplications (and one division for the logarithms), then rounds once to f32. The kernels below
// perform the SAME operations in the same order, in kLanesD f64 lanes: each element gets the bits
// of the scalar function, on every instruction set. The formulas are copied from core/Math.h and
// must stay in step with it (tests/ArrayMathRegression.cpp compares them on every tier).
//
// An element outside the domain a kernel handles (|x| > 2^20 for sin / cos, NaN, infinities,
// arguments whose result over- or underflows f64 scaling) is replaced by a harmless value in its
// lane, then recomputed by the scalar function itself, which the caller passes as a pointer. The
// input of those lanes is saved before the store, so `out` may be `in`.
//
// The constants (coefficients, pieces of pi/2 and ln 2) come from Dispatch.cpp, which takes them
// from core/detail/MathTables.h: the kernel units include no public header.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License

inline constexpr unsigned kLaneBitsD = static_cast<unsigned>((1u << kLanesD) - 1u);

/// c[0] + z (c[1] + z (c[2] + ...)): horner() of core/Math.h.
CYSKALYR_KERNEL_INLINE WideD hornerD(const WideD* c, int count, WideD z) noexcept {
    WideD result = c[count - 1];
    for (int i = count - 2; i >= 0; --i) {
        result = addD(c[i], mulD(z, result));
    }
    return result;
}

CYSKALYR_KERNEL_INLINE WideD absD(WideD a) noexcept {
    return xorD(a, andD(a, splatD(-0.0))); // the sign bit cleared
}
CYSKALYR_KERNEL_INLINE WideD negD(WideD a) noexcept {
    return xorD(a, splatD(-0.0));
}
/// The lanes of `ok` cleared, as one bit per lane.
CYSKALYR_KERNEL_INLINE unsigned outsideBits(MaskD ok) noexcept {
    return ~bitsMD(ok) & kLaneBitsD;
}
/// 2^k for an integer-valued kd in [-1022, 1023]: pow2() of core/detail/FloatBits.h. kd + 2^52 + 1023
/// holds k + 1023 in its low mantissa bits, which the shift moves to the exponent field.
CYSKALYR_KERNEL_INLINE WideD pow2D(WideD kd) noexcept {
    return shiftLeft52D(addD(kd, splatD(0x1.0p52 + 1023.0)));
}
/// static_cast<int>(0.0 > v ? v - 0.5 : v + 0.5), as an f64: the nearest integer, halves away
/// from zero (|v| < 2^31).
CYSKALYR_KERNEL_INLINE WideD roundHalfAwayD(WideD v) noexcept {
    return truncD(addD(v, selectD(cmpLtD(v, splatD(0.0)), splatD(-0.5), splatD(0.5))));
}

// ---------------------------------------------------------------------------------------------------
// Streams: kLanesD elements at a time, the tail through a zero-padded copy
// ---------------------------------------------------------------------------------------------------
/// out[i] = f32(op(in[i])). `op(x, outside)` evaluates kLanesD elements widened to f64 and sets
/// `outside` to the lanes it cannot compute; `scalar` computes those.
///
/// `ScalarOnTwoLanes`: exp, exp2, log and log2 of f32 first try a short kernel with a table
/// (core/Math.h, Jalon 18), and fall back to the algorithm these kernels evaluate only when the
/// rounding could differ. With two f64 lanes (SSE2, SSE4.2, NEON) that algorithm in lanes is
/// slower than the scalar function (measured: x0.5 to x0.9 on x86-64 and ARM64), so those tiers
/// call it; its bits are the contract.
template <bool ScalarOnTwoLanes = false, typename Op>
CYSKALYR_KERNEL_INLINE void unaryStream(const float* in, float* out, std::size_t count, UnaryF32 scalar,
                                        const Op& op) noexcept {
#if CYSKALYR_KERNEL_ISA_SCALAR
    // One lane: the scalar function itself is faster than the kernel (no lane to fill), and its bits
    // are the contract.
    (void)op;
    for (std::size_t i = 0; i < count; ++i) {
        out[i] = scalar(in[i]);
    }
#else
    if constexpr (ScalarOnTwoLanes && kLanesD <= 2) {
        (void)op;
        for (std::size_t i = 0; i < count; ++i) {
            out[i] = scalar(in[i]);
        }
    } else {
        std::size_t i = 0;
        for (; i + kLanesD <= count; i += kLanesD) {
            unsigned outside = 0;
            const WideD v = op(loadWidenD(in + i), outside);
            if (outside == 0) {
                storeNarrowD(out + i, v);
                continue;
            }
            float saved[kLanesD];
            for (std::size_t k = 0; k < kLanesD; ++k) {
                saved[k] = in[i + k];
            }
            storeNarrowD(out + i, v);
            for (std::size_t k = 0; k < kLanesD; ++k) {
                if (((outside >> k) & 1u) != 0) {
                    out[i + k] = scalar(saved[k]);
                }
            }
        }
        if (i < count) {
            const std::size_t n = count - i;
            float lanes[kLanesD] = {};
            for (std::size_t k = 0; k < n; ++k) {
                lanes[k] = in[i + k];
            }
            unsigned outside = 0;
            const WideD v = op(loadWidenD(lanes), outside);
            float results[kLanesD];
            storeNarrowD(results, v);
            for (std::size_t k = 0; k < n; ++k) {
                out[i + k] = ((outside >> k) & 1u) != 0 ? scalar(lanes[k]) : results[k];
            }
        }
    }
#endif
}

/// The same with two results per element (sinCos).
template <typename Op>
CYSKALYR_KERNEL_INLINE void binaryStream(const float* in, float* outA, float* outB, std::size_t count,
                                         SinCosF32 scalar, const Op& op) noexcept {
#if CYSKALYR_KERNEL_ISA_SCALAR
    (void)op;
    for (std::size_t i = 0; i < count; ++i) {
        const float x = in[i]; // read before the stores: `outA` may be `in`
        scalar(x, outA + i, outB + i);
    }
#else
    std::size_t i = 0;
    for (; i + kLanesD <= count; i += kLanesD) {
        unsigned outside = 0;
        WideD b;
        const WideD a = op(loadWidenD(in + i), b, outside);
        if (outside == 0) {
            storeNarrowD(outA + i, a);
            storeNarrowD(outB + i, b);
            continue;
        }
        float saved[kLanesD];
        for (std::size_t k = 0; k < kLanesD; ++k) {
            saved[k] = in[i + k];
        }
        storeNarrowD(outA + i, a);
        storeNarrowD(outB + i, b);
        for (std::size_t k = 0; k < kLanesD; ++k) {
            if (((outside >> k) & 1u) != 0) {
                scalar(saved[k], outA + i + k, outB + i + k);
            }
        }
    }
    if (i < count) {
        const std::size_t n = count - i;
        float lanes[kLanesD] = {};
        for (std::size_t k = 0; k < n; ++k) {
            lanes[k] = in[i + k];
        }
        unsigned outside = 0;
        WideD b;
        const WideD a = op(loadWidenD(lanes), b, outside);
        float resultsA[kLanesD];
        float resultsB[kLanesD];
        storeNarrowD(resultsA, a);
        storeNarrowD(resultsB, b);
        for (std::size_t k = 0; k < n; ++k) {
            if (((outside >> k) & 1u) != 0) {
                scalar(lanes[k], outA + i + k, outB + i + k);
            } else {
                outA[i + k] = resultsA[k];
                outB[i + k] = resultsB[k];
            }
        }
    }
#endif
}

// ---------------------------------------------------------------------------------------------------
// sin, cos, sinCos: reduceFast, sinKernelFast and cosKernelFast of core/Math.h
// ---------------------------------------------------------------------------------------------------
struct TrigD {
    WideD twoOverPi;
    WideD pio2[3];
    WideD sinC[6];
    WideD cosC[6];
};
CYSKALYR_KERNEL_INLINE TrigD trigConstants(const ElementaryConstants& c) noexcept {
    TrigD t;
    t.twoOverPi = splatD(c.twoOverPi);
    for (int k = 0; k < 3; ++k) {
        t.pio2[k] = splatD(c.pio2[k]);
    }
    for (int k = 0; k < 6; ++k) {
        t.sinC[k] = splatD(c.sinCoefficients[k]);
        t.cosC[k] = splatD(c.cosCoefficients[k]);
    }
    return t;
}

/// For 0 <= ax <= 2^20: the sine and cosine kernels of the reduced argument and the quadrant.
/// With ax <= pi/4 the multiple of pi/2 is 0 and r is ax itself, as in the scalar functions, which
/// skip the reduction there.
struct TrigParts {
    WideD s;
    WideD c;
    // The two bits of the quadrant as 0.0 or 1.0, compared only where they are used: MSVC 19.4x
    // without /EH, AVX-512, overwrote one live mask register with the other when both were kept
    // here as __mmask8 (a "kmovb k2, k1" after the comparison that set k2).
    WideD low;  ///< 1 in quadrants 1 and 3
    WideD high; ///< 1 in quadrants 2 and 3
};
CYSKALYR_KERNEL_INLINE TrigParts trigParts(const TrigD& t, WideD ax) noexcept {
    const WideD kd = truncD(addD(mulD(ax, t.twoOverPi), splatD(0.5)));
    const WideD r = subD(subD(subD(ax, mulD(kd, t.pio2[0])), mulD(kd, t.pio2[1])), mulD(kd, t.pio2[2]));
    const WideD z = mulD(r, r);
    TrigParts parts;
    parts.s = addD(r, mulD(mulD(r, z), hornerD(t.sinC, 6, z)));
    parts.c = addD(splatD(1.0), mulD(z, addD(splatD(-0.5), mulD(z, hornerD(t.cosC, 6, z)))));
    // kd & 3, exactly: kd - 4 trunc(kd / 4), then its two bits.
    const WideD quadrant = subD(kd, mulD(splatD(4.0), truncD(mulD(kd, splatD(0.25)))));
    parts.high = truncD(mulD(quadrant, splatD(0.5)));             // bit 1: 0 or 1
    parts.low = subD(quadrant, mulD(splatD(2.0), parts.high)); // bit 0: 0 or 1
    return parts;
}
/// sin: s, c, -s, -c by quadrant, then the sign of x.
CYSKALYR_KERNEL_INLINE WideD sineOf(const TrigParts& p, WideD x) noexcept {
    const WideD v = selectD(cmpEqD(p.low, splatD(1.0)), p.c, p.s);
    return xorD(selectD(cmpEqD(p.high, splatD(1.0)), negD(v), v), andD(x, splatD(-0.0)));
}
/// cos: c, -s, -c, s by quadrant (negative in quadrants 1 and 2).
CYSKALYR_KERNEL_INLINE WideD cosineOf(const TrigParts& p) noexcept {
    const WideD v = selectD(cmpEqD(p.low, splatD(1.0)), p.s, p.c);
    // quadrant 1: low and not high; quadrant 2: high and not low.
    return selectD(cmpEqD(addD(p.low, p.high), splatD(1.0)), negD(v), v);
}

void sinArray(const ElementaryConstants& c, const float* in, float* out, std::size_t count,
              UnaryF32 scalar) noexcept {
    const TrigD t = trigConstants(c);
    unaryStream(in, out, count, scalar, [&](WideD x, unsigned& outside) noexcept {
        WideD ax = absD(x);
        const MaskD ok = cmpLeD(ax, splatD(0x1.0p20)); // false for NaN and infinities
        outside = outsideBits(ok);
        ax = selectD(ok, ax, splatD(0.0));
        const WideD v = sineOf(trigParts(t, ax), x);
        return selectD(cmpLtD(ax, splatD(0x1.0p-12)), x, v); // sin x rounds to x; keeps -0
    });
}

void cosArray(const ElementaryConstants& c, const float* in, float* out, std::size_t count,
              UnaryF32 scalar) noexcept {
    const TrigD t = trigConstants(c);
    unaryStream(in, out, count, scalar, [&](WideD x, unsigned& outside) noexcept {
        WideD ax = absD(x);
        const MaskD ok = cmpLeD(ax, splatD(0x1.0p20));
        outside = outsideBits(ok);
        ax = selectD(ok, ax, splatD(0.0));
        const WideD v = cosineOf(trigParts(t, ax));
        return selectD(cmpLtD(ax, splatD(0x1.0p-13)), splatD(1.0), v);
    });
}

void sinCosArray(const ElementaryConstants& c, const float* in, float* sines, float* cosines, std::size_t count,
                 SinCosF32 scalar) noexcept {
    const TrigD t = trigConstants(c);
    binaryStream(in, sines, cosines, count, scalar, [&](WideD x, WideD& cosine, unsigned& outside) noexcept {
        WideD ax = absD(x);
        const MaskD ok = cmpLeD(ax, splatD(0x1.0p20));
        outside = outsideBits(ok);
        ax = selectD(ok, ax, splatD(0.0));
        const TrigParts parts = trigParts(t, ax);
        // sinCos() keeps x and 1 below 2^-13 (sin() alone below 2^-12).
        const MaskD tiny = cmpLtD(ax, splatD(0x1.0p-13));
        cosine = selectD(tiny, splatD(1.0), cosineOf(parts));
        return selectD(tiny, x, sineOf(parts, x));
    });
}

// ---------------------------------------------------------------------------------------------------
// exp, exp2: expCore and exp2Finite of core/Math.h
// ---------------------------------------------------------------------------------------------------
struct ExpD {
    WideD invLn2;
    WideD ln2Hi;
    WideD ln2Lo;
    WideD coefficients[12];
};
CYSKALYR_KERNEL_INLINE ExpD expConstants(const ElementaryConstants& c) noexcept {
    ExpD e;
    e.invLn2 = splatD(c.invLn2);
    e.ln2Hi = splatD(c.ln2Hi);
    e.ln2Lo = splatD(c.ln2Lo);
    for (int k = 0; k < 12; ++k) {
        e.coefficients[k] = splatD(c.expCoefficients[k]);
    }
    return e;
}
/// exp(x + xLo) for |x| <= 709 (the multiple of ln 2 stays in the normal range of pow2D).
/// `xLo` is subtracted from kd * ln2Lo; pass null for none (expCore's xLo == 0: a - 0 == a).
CYSKALYR_KERNEL_INLINE WideD expCoreD(const ExpD& e, WideD x, const WideD* xLo) noexcept {
    const WideD kd = roundHalfAwayD(mulD(x, e.invLn2));
    const WideD hi = subD(x, mulD(kd, e.ln2Hi)); // exact
    WideD lo = mulD(kd, e.ln2Lo);
    if (xLo != nullptr) {
        lo = subD(lo, *xLo);
    }
    const WideD r = subD(hi, lo);
    const WideD correction = subD(subD(hi, r), lo); // rounding error of r
    const WideD p = mulD(mulD(r, r), hornerD(e.coefficients, 12, r));
    // twoSum(1, r)
    const WideD one = splatD(1.0);
    const WideD sumHi = addD(one, r);
    const WideD bb = subD(sumHi, one);
    const WideD sumLo = addD(subD(one, subD(sumHi, bb)), subD(r, bb));
    return mulD(addD(sumHi, addD(sumLo, addD(p, correction))), pow2D(kd));
}

void expArray(const ElementaryConstants& c, const float* in, float* out, std::size_t count,
              UnaryF32 scalar) noexcept {
    const ExpD e = expConstants(c);
    unaryStream<true>(in, out, count, scalar, [&](WideD x, unsigned& outside) noexcept {
        const MaskD ok = cmpLeD(absD(x), splatD(700.0)); // beyond: the scaling leaves the normal range
        outside = outsideBits(ok);
        x = selectD(ok, x, splatD(0.0));
        const WideD v = expCoreD(e, x, nullptr);
        return selectD(cmpLtD(absD(x), splatD(0x1.0p-28)), addD(splatD(1.0), x), v);
    });
}

void exp2Array(const ElementaryConstants& c, const float* in, float* out, std::size_t count,
               UnaryF32 scalar) noexcept {
    const ExpD e = expConstants(c);
    const WideD ln2PairHi = splatD(c.ln2PairHi);
    const WideD ln2PairLo = splatD(c.ln2PairLo);
    unaryStream<true>(in, out, count, scalar, [&](WideD x, unsigned& outside) noexcept {
        const MaskD ok = cmpLeD(absD(x), splatD(1000.0));
        outside = outsideBits(ok);
        x = selectD(ok, x, splatD(0.0));
        const WideD kd = roundHalfAwayD(x);
        const WideD fraction = subD(x, kd); // exact, |fraction| <= 0.5
        // twoProd(fraction, ln2PairHi): Veltkamp splitting, as in core/detail/DoubleDouble.h.
        const WideD splitter = splatD(134217729.0);
        const WideD product = mulD(fraction, ln2PairHi);
        const WideD ta = mulD(splitter, fraction);
        const WideD aHi = subD(ta, subD(ta, fraction));
        const WideD aLo = subD(fraction, aHi);
        const WideD tb = mulD(splitter, ln2PairHi);
        const WideD bHi = subD(tb, subD(tb, ln2PairHi));
        const WideD bLo = subD(ln2PairHi, bHi);
        const WideD productLo = addD(addD(addD(subD(mulD(aHi, bHi), product), mulD(aHi, bLo)), mulD(aLo, bHi)),
                                     mulD(aLo, bLo));
        const WideD xLo = addD(productLo, mulD(fraction, ln2PairLo));
        const WideD v = mulD(expCoreD(e, product, &xLo), pow2D(kd));
        return selectD(cmpEqD(fraction, splatD(0.0)), pow2D(kd), v); // an integer: exactly 2^k
    });
}

// ---------------------------------------------------------------------------------------------------
// log, log2: logDecompose and logPositive of core/Math.h
// ---------------------------------------------------------------------------------------------------
struct LogD {
    WideD ln2Hi;
    WideD ln2Lo;
    WideD coefficients[13];
};
CYSKALYR_KERNEL_INLINE LogD logConstants(const ElementaryConstants& c) noexcept {
    LogD l;
    l.ln2Hi = splatD(c.ln2Hi);
    l.ln2Lo = splatD(c.ln2Lo);
    for (int k = 0; k < 13; ++k) {
        l.coefficients[k] = splatD(c.logCoefficients[k]);
    }
    return l;
}
/// log(x) for a positive finite normal f64 x.
CYSKALYR_KERNEL_INLINE WideD logPositiveD(const LogD& l, WideD x) noexcept {
    // x == m * 2^k, m in [1, 2): the exponent field as an f64 (2^52 + field - 2^52, exact), and the
    // mantissa under the exponent of 1.0.
    const WideD field = subD(orD(shiftRight52D(x), splatD(0x1.0p52)), splatD(0x1.0p52));
    WideD kd = subD(field, splatD(1023.0));
    WideD m = orD(andD(x, splatD(0x0.fffffffffffffp-1022)), splatD(1.0));
    // mantissa > 0x6A09E667F3BCD, i.e. m > sqrt(2) (rounded down): halve m, increment k.
    const MaskD above = cmpLtD(splatD(0x1.6a09e667f3bcdp+0), m);
    m = selectD(above, mulD(m, splatD(0.5)), m);
    kd = selectD(above, addD(kd, splatD(1.0)), kd);
    const WideD f = subD(m, splatD(1.0));
    const WideD s = divD(f, addD(splatD(2.0), f));
    const WideD z = mulD(s, s);
    const WideD r = mulD(z, hornerD(l.coefficients, 13, z));
    const WideD halfSquare = mulD(mulD(splatD(0.5), f), f);
    return subD(mulD(kd, l.ln2Hi),
                subD(subD(halfSquare, addD(mulD(s, addD(halfSquare, r)), mulD(kd, l.ln2Lo))), f));
}
/// The lanes holding a positive finite f32 (every one is a normal f64).
CYSKALYR_KERNEL_INLINE MaskD positiveFinite(WideD x) noexcept {
    return andMD(cmpLtD(splatD(0.0), x), cmpLeD(x, splatD(0x1.fffffep+127)));
}

void logArray(const ElementaryConstants& c, const float* in, float* out, std::size_t count,
              UnaryF32 scalar) noexcept {
    const LogD l = logConstants(c);
    unaryStream<true>(in, out, count, scalar, [&](WideD x, unsigned& outside) noexcept {
        const MaskD ok = positiveFinite(x);
        outside = outsideBits(ok);
        return logPositiveD(l, selectD(ok, x, splatD(1.0)));
    });
}

void log2Array(const ElementaryConstants& c, const float* in, float* out, std::size_t count,
               UnaryF32 scalar) noexcept {
    const LogD l = logConstants(c);
    const WideD invLn2 = splatD(c.invLn2PairHi);
    unaryStream<true>(in, out, count, scalar, [&](WideD x, unsigned& outside) noexcept {
        const MaskD ok = positiveFinite(x);
        outside = outsideBits(ok);
        return mulD(logPositiveD(l, selectD(ok, x, splatD(1.0))), invLn2);
    });
}

// ===================================================================================================
// The fast elementary functions (cyskalyr::fast:: over arrays)
// ===================================================================================================
// f32 lanes (kLanes: 4, 8 or 16), short polynomials, and a fused multiply-add in the fused units
// (mulAddF). Accuracy, not bits, is the contract: a few ulps (tests/ArrayMathRegression.cpp
// measures the worst case on the whole domain of each kernel); the results may differ between
// tiers. The argument reductions are exact by construction (Cody-Waite pieces whose products with
// the quotient are exact) or keep their rounding error, whatever the tier. Elements outside a
// kernel's domain go to the scalar function passed in (cyskalyr::fast::, the C library), like in
// the exact kernels; their lanes are computed anyway (whatever they hold is replaced), which
// spares a selection at the head of the dependency chain.
//
// The polynomials are those of Cephes (S. L. Moshier, public domain) for single precision.

inline constexpr unsigned kLaneBitsF = static_cast<unsigned>((1ull << kLanes) - 1u);

/// The lanes of `ok` cleared, as one bit per lane.
CYSKALYR_KERNEL_INLINE unsigned outsideBitsF(MaskF ok) noexcept {
    return ~bitsM(ok) & kLaneBitsF;
}
CYSKALYR_KERNEL_INLINE WideF absF(WideF a) noexcept {
    return andF(a, splatF(__builtin_bit_cast(float, 0x7FFFFFFFu)));
}
/// The nearest integer (ties to even), for |v| < 2^22: v + 1.5 * 2^23 drops the fraction.
CYSKALYR_KERNEL_INLINE WideF roundMagicF(WideF v, WideF& shifted) noexcept {
    shifted = addF(v, splatF(0x1.8p23f));
    return subF(shifted, splatF(0x1.8p23f));
}

/// The rare half of unaryStreamF, out of line so that the main loop holds no call (and no register
/// saved around one): `n` <= kLanes elements, either the tail of the array or a vector with lanes
/// outside the domain. The inputs are copied first, so `out` may be `in`.
template <typename Op>
CYSKALYR_KERNEL_NOINLINE void unaryPartialF(const float* in, float* out, std::size_t n, UnaryF32 scalar,
                                            const Op& op) noexcept {
    float lanes[kLanes] = {};
    for (std::size_t k = 0; k < n; ++k) {
        lanes[k] = in[k];
    }
    unsigned outside = 0;
    float results[kLanes];
    storeF(results, op(loadF(lanes), outside));
    for (std::size_t k = 0; k < n; ++k) {
        out[k] = ((outside >> k) & 1u) != 0 ? scalar(lanes[k]) : results[k];
    }
}

/// out[i] = op(in[i]) in kLanes f32 lanes; `op(x, outside)` sets `outside` to the lanes it cannot
/// compute, which `scalar` computes.
template <typename Op>
CYSKALYR_KERNEL_INLINE void unaryStreamF(const float* in, float* out, std::size_t count, UnaryF32 scalar,
                                         const Op& op) noexcept {
    std::size_t i = 0;
    for (; i + kLanes <= count; i += kLanes) {
        unsigned outside = 0;
        const WideF v = op(loadF(in + i), outside);
        if (outside != 0) {
            unaryPartialF(in + i, out + i, kLanes, scalar, op);
            continue;
        }
        storeF(out + i, v);
    }
    if (i < count) {
        unaryPartialF(in + i, out + i, count - i, scalar, op);
    }
}

/// The rare half of binaryStreamF (see unaryPartialF).
template <typename Op>
CYSKALYR_KERNEL_NOINLINE void binaryPartialF(const float* in, float* outA, float* outB, std::size_t n,
                                             SinCosF32 scalar, const Op& op) noexcept {
    float lanes[kLanes] = {};
    for (std::size_t k = 0; k < n; ++k) {
        lanes[k] = in[k];
    }
    unsigned outside = 0;
    WideF b;
    float resultsA[kLanes];
    float resultsB[kLanes];
    storeF(resultsA, op(loadF(lanes), b, outside));
    storeF(resultsB, b);
    for (std::size_t k = 0; k < n; ++k) {
        if (((outside >> k) & 1u) != 0) {
            scalar(lanes[k], outA + k, outB + k);
        } else {
            outA[k] = resultsA[k];
            outB[k] = resultsB[k];
        }
    }
}

template <typename Op>
CYSKALYR_KERNEL_INLINE void binaryStreamF(const float* in, float* outA, float* outB, std::size_t count,
                                          SinCosF32 scalar, const Op& op) noexcept {
    std::size_t i = 0;
    for (; i + kLanes <= count; i += kLanes) {
        unsigned outside = 0;
        WideF b;
        const WideF a = op(loadF(in + i), b, outside);
        if (outside != 0) {
            binaryPartialF(in + i, outA + i, outB + i, kLanes, scalar, op);
            continue;
        }
        storeF(outA + i, a);
        storeF(outB + i, b);
    }
    if (i < count) {
        binaryPartialF(in + i, outA + i, outB + i, count - i, scalar, op);
    }
}

// ---------------------------------------------------------------------------------------------------
// sin, cos, sinCos: |x| <= 2^13
// ---------------------------------------------------------------------------------------------------
/// x = q pi/2 + r + lo with |r| <~ pi/4 and lo tiny, so that r + lo is x - q pi/2 to about 2^-48
/// relative, whether r is large or close to zero.
///
/// q is rounded in `shifted` = q + 1.5 * 2^23, whose low bits hold q (also negative): they give the
/// quadrant without converting q to an integer. pi/2 is cut into exact pieces and a last f32 one:
///  - fused units: (pi/2)_f32 (24 bits), then a 9-bit piece. In the fused multiply-add,
///    x - q (pi/2)_f32 is exact: both are multiples of 2^-24 and the difference is below 1;
///  - other units: an 8-bit and an 11-bit piece, whose products with q and differences are exact,
///    then an 11-bit piece.
/// The product of q (|q| <= 2^13 * 2/pi) with the next-to-last piece is exact; its addition is
/// rounded, and its error is kept with Fast2Sum (Dekker), which assumes the first operand the
/// larger: the other case occurs only near a multiple of pi/2, where the sum is exact and the
/// error found is zero, as it should be. The last piece (q times it is at most 2^-26) goes into lo
/// with that error, not into r: r then carries a single rounding. The accuracy is measured on
/// every f32 of the domain, on every tier (batch/ArrayMath.h gives the worst cases).
struct FastTrigParts {
    WideF sine;    ///< sin(r + lo)
    WideF cosine;  ///< cos(r + lo)
    WideF shifted; ///< q + 1.5 * 2^23
};
CYSKALYR_KERNEL_INLINE FastTrigParts fastTrigParts(WideF x) noexcept {
    const WideF shifted = mulAddF(x, splatF(0x1.45f306p-1f), splatF(0x1.8p23f));
    const WideF negQ = subF(splatF(0x1.8p23f), shifted);
#if CYSKALYR_KERNEL_FUSED
    const WideF hi = mulAddF(negQ, splatF(0x1.921fb6p+0f), x);
    const WideF third = mulF(negQ, splatF(-0x1.778p-25f));
#else
    WideF hi = mulAddF(negQ, splatF(0x1.92p+0f), x);
    hi = mulAddF(negQ, splatF(0x1.fb4p-12f), hi);
    const WideF third = mulF(negQ, splatF(0x1.444p-24f));
#endif
    const WideF r = addF(hi, third);
    // -lo: the rounding error of r (Fast2Sum), negated, minus q times the last piece.
    const WideF negLo = mulAddF(negQ, splatF(-0x1.68c234p-39f), subF(subF(r, hi), third));
    const WideF z = mulF(r, r);
    FastTrigParts p;
    // sin(r + lo) = r + lo + r^3 s(z): s negated, so that -lo enters as it is.
    WideF s = mulAddF(splatF(1.9515295891e-4f), z, splatF(-8.3321608736e-3f));
    s = mulAddF(s, z, splatF(1.6666654611e-1f));
    p.sine = subF(r, mulAddF(mulF(s, z), r, negLo));
    // cos(r + lo) = 1 + z c(z) - lo r, c(z) = -1/2 + z (...).
    WideF c = mulAddF(splatF(2.443315711809948e-5f), z, splatF(-1.388731625493765e-3f));
    c = mulAddF(c, z, splatF(4.166664568298827e-2f));
    c = mulAddF(c, z, splatF(-0.5f));
    p.cosine = addF(mulAddF(c, z, mulF(negLo, r)), splatF(1.0f));
    p.shifted = shifted;
    return p;
}
/// The sign of the quadrant held in `shifted`: bit 1 of q (q = 2 or 3 modulo 4) in the sign bit.
CYSKALYR_KERNEL_INLINE WideF quadrantSignF(WideF shifted) noexcept {
    return andF(shiftLeft30F(shifted), splatF(-0.0f));
}
/// sin(x) from the parts: sin(r), cos(r), -sin(r), -cos(r) for the quadrants 0, 1, 2, 3.
CYSKALYR_KERNEL_INLINE WideF fastSineOf(const FastTrigParts& p) noexcept {
    return xorF(selectF(oddBitsF(p.shifted), p.cosine, p.sine), quadrantSignF(p.shifted));
}
/// cos(x): cos(r), -sin(r), -cos(r), sin(r), the sign of the quadrant q + 1.
CYSKALYR_KERNEL_INLINE WideF fastCosineOf(const FastTrigParts& p) noexcept {
    const WideF next = addBitsF(p.shifted, splatF(__builtin_bit_cast(float, 1u)));
    return xorF(selectF(oddBitsF(p.shifted), p.sine, p.cosine), quadrantSignF(next));
}
/// Both, with one select: MSVC 19.4x can mix up an AVX-512 mask that serves two selects (Jalon 19,
/// in fastLogParts). The value not taken for the sine is the cosine's: cosine ^ sine ^ that one.
CYSKALYR_KERNEL_INLINE WideF fastSineAndCosineOf(const FastTrigParts& p, WideF& cosine) noexcept {
    const WideF forSine = selectF(oddBitsF(p.shifted), p.cosine, p.sine);
    const WideF forCosine = xorF(xorF(p.cosine, p.sine), forSine);
    const WideF next = addBitsF(p.shifted, splatF(__builtin_bit_cast(float, 1u)));
    cosine = xorF(forCosine, quadrantSignF(next));
    return xorF(forSine, quadrantSignF(p.shifted));
}
/// |x| <= 2^13 (NaN excluded).
CYSKALYR_KERNEL_INLINE MaskF fastTrigDomain(WideF x) noexcept {
    return cmpGeF(splatF(0x1.0p13f), absF(x));
}

void fastSinArray(const float* in, float* out, std::size_t count, UnaryF32 scalar) noexcept {
    unaryStreamF(in, out, count, scalar, [](WideF x, unsigned& outside) noexcept {
        const MaskF ok = fastTrigDomain(x);
        outside = outsideBitsF(ok);
        return fastSineOf(fastTrigParts(x));
    });
}

void fastCosArray(const float* in, float* out, std::size_t count, UnaryF32 scalar) noexcept {
    unaryStreamF(in, out, count, scalar, [](WideF x, unsigned& outside) noexcept {
        const MaskF ok = fastTrigDomain(x);
        outside = outsideBitsF(ok);
        return fastCosineOf(fastTrigParts(x));
    });
}

void fastSinCosArray(const float* in, float* sines, float* cosines, std::size_t count, SinCosF32 scalar) noexcept {
    binaryStreamF(in, sines, cosines, count, scalar, [](WideF x, WideF& cosine, unsigned& outside) noexcept {
        const MaskF ok = fastTrigDomain(x);
        outside = outsideBitsF(ok);
        return fastSineAndCosineOf(fastTrigParts(x), cosine);
    });
}

// ---------------------------------------------------------------------------------------------------
// exp: |x| <= 86, exp2: |x| <= 124 (the result and 2^k are normal)
// ---------------------------------------------------------------------------------------------------
/// p * 2^k, `shifted` = k + 1.5 * 2^23 (roundMagicF): k is added to the exponent field of p.
CYSKALYR_KERNEL_INLINE WideF scaleByPow2F(WideF p, WideF shifted) noexcept {
    return addBitsF(p, shiftLeft23F(shifted));
}

void fastExpArray(const float* in, float* out, std::size_t count, UnaryF32 scalar) noexcept {
    unaryStreamF(in, out, count, scalar, [](WideF x, unsigned& outside) noexcept {
        outside = outsideBitsF(cmpGeF(splatF(86.0f), absF(x)));
        // x = k ln 2 + r, |r| <~ ln 2 / 2; k * 0x1.63p-1 is exact (9 significant bits). k is rounded
        // in `shifted` = k + 1.5 * 2^23 (with the fused units, x / ln 2 is not rounded before).
        const WideF shifted = mulAddF(x, splatF(0x1.715476p+0f), splatF(0x1.8p23f));
        const WideF negK = subF(splatF(0x1.8p23f), shifted);
        WideF r = mulAddF(negK, splatF(0x1.63p-1f), x);
        r = mulAddF(negK, splatF(-0x1.bd0106p-13f), r);
        const WideF z = mulF(r, r);
        WideF p = mulAddF(splatF(1.9875691500e-4f), r, splatF(1.3981999507e-3f));
        p = mulAddF(p, r, splatF(8.3334519073e-3f));
        p = mulAddF(p, r, splatF(4.1665795894e-2f));
        p = mulAddF(p, r, splatF(1.6666665459e-1f));
        p = mulAddF(p, r, splatF(5.0000001201e-1f));
        p = addF(mulAddF(p, z, r), splatF(1.0f));
        return scaleByPow2F(p, shifted);
    });
}

void fastExp2Array(const float* in, float* out, std::size_t count, UnaryF32 scalar) noexcept {
    unaryStreamF(in, out, count, scalar, [](WideF x, unsigned& outside) noexcept {
        outside = outsideBitsF(cmpGeF(splatF(124.0f), absF(x)));
        WideF shifted;
        const WideF r = subF(x, roundMagicF(x, shifted)); // exact, |r| <= 1/2
        WideF p = mulAddF(splatF(1.535336188319500e-4f), r, splatF(1.339887440266574e-3f));
        p = mulAddF(p, r, splatF(9.618437357674640e-3f));
        p = mulAddF(p, r, splatF(5.550332471162809e-2f));
        p = mulAddF(p, r, splatF(2.402264791363012e-1f));
        p = mulAddF(p, r, splatF(6.931472028550421e-1f));
        p = mulAddF(p, r, splatF(1.0f));
        return scaleByPow2F(p, shifted);
    });
}

// ---------------------------------------------------------------------------------------------------
// log, log2: normal positive finite x
// ---------------------------------------------------------------------------------------------------
/// x = 2^e (1 + f), f in [sqrt(1/2) - 1, sqrt(2) - 1): e as an f32, f, and log(1 + f) - f.
CYSKALYR_KERNEL_INLINE WideF fastLogParts(WideF x, WideF& e, WideF& f) noexcept {
    // The significand m in (0x1.6a09e6p-1, 0x1.6a09e6p+0] without a mask: adding the bits of 1
    // minus those of 0x1.6a09e8p-1 carries into the exponent exactly when m would be halved
    // (above 0x1.6a09e6p+0); the low 23 bits plus those of 0x1.6a09e8p-1 are then m. MSVC
    // 19.4x mixed up two AVX-512 masks when one served two selects here (Jalon 19).
    const WideF moved = addBitsF(x, splatF(__builtin_bit_cast(float, 0x3F800000u - 0x3F3504F4u)));
    const WideF field = subF(orF(shiftRight23F(moved), splatF(0x1.0p23f)), splatF(0x1.0p23f)); // exact
    const WideF m = addBitsF(andF(moved, splatF(__builtin_bit_cast(float, 0x007FFFFFu))),
                             splatF(__builtin_bit_cast(float, 0x3F3504F4u)));
    e = subF(field, splatF(127.0f));
    f = subF(m, splatF(1.0f));
    const WideF z = mulF(f, f);
    WideF p = mulAddF(splatF(7.0376836292e-2f), f, splatF(-1.1514610310e-1f));
    p = mulAddF(p, f, splatF(1.1676998740e-1f));
    p = mulAddF(p, f, splatF(-1.2420140846e-1f));
    p = mulAddF(p, f, splatF(1.4249322787e-1f));
    p = mulAddF(p, f, splatF(-1.6668057665e-1f));
    p = mulAddF(p, f, splatF(2.0000714765e-1f));
    p = mulAddF(p, f, splatF(-2.4999993993e-1f));
    p = mulAddF(p, f, splatF(3.3333331174e-1f));
    return mulAddF(splatF(-0.5f), z, mulF(mulF(p, z), f));
}
/// FLT_MIN <= x <= FLT_MAX (NaN excluded).
CYSKALYR_KERNEL_INLINE MaskF fastLogDomain(WideF x) noexcept {
    return andM(cmpGeF(x, splatF(0x1.0p-126f)), cmpGeF(splatF(0x1.fffffep+127f), x));
}

void fastLogArray(const float* in, float* out, std::size_t count, UnaryF32 scalar) noexcept {
    unaryStreamF(in, out, count, scalar, [](WideF x, unsigned& outside) noexcept {
        const MaskF ok = fastLogDomain(x);
        outside = outsideBitsF(ok);
        WideF e;
        WideF f;
        const WideF y = fastLogParts(x, e, f);
        // e ln 2 + f + y, ln 2 = 0x1.63p-1 - 0x1.bd0106p-13 (e * 0x1.63p-1 is exact).
        const WideF low = mulAddF(e, splatF(-0x1.bd0106p-13f), y);
        return mulAddF(e, splatF(0x1.63p-1f), addF(f, low));
    });
}

void fastLog2Array(const float* in, float* out, std::size_t count, UnaryF32 scalar) noexcept {
    unaryStreamF(in, out, count, scalar, [](WideF x, unsigned& outside) noexcept {
        const MaskF ok = fastLogDomain(x);
        outside = outsideBitsF(ok);
        WideF e;
        WideF f;
        const WideF y = fastLogParts(x, e, f);
        // e + (f + y) / ln 2, 1 / ln 2 = 0x1.715476p+0 + 0x1.4ae0cp-26. f is exact: it is scaled on its
        // own (f + y would be rounded first), the small terms are summed before it.
        const WideF invLn2Hi = splatF(0x1.715476p+0f);
        const WideF small = mulAddF(y, invLn2Hi, mulF(f, splatF(0x1.4ae0cp-26f)));
        return addF(e, mulAddF(f, invLn2Hi, small));
    });
}
