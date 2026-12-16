// CySkalyr - extra/Color.h
// Colours: linear floating-point RGBA for computation, 8-bit sRGB for storage, and the exact
// conversions between the two.
//
//   Color tint = toLinear(Color8::fromRgb(0xFF8800));     // decode sRGB bytes
//   Color mixed = lerp(tint, Color::white(), 0.25f);      // blend in LINEAR space
//   Color8 pixel = toSrgb8(mixed);                        // encode for an 8-bit target
//
// `Color` holds LINEAR light values (what lighting and blending must be computed with), alpha not
// premultiplied unless stated. `Color8` holds sRGB-ENCODED bytes (what image files, UI palettes
// and R8G8B8A8_SRGB textures contain); its alpha is linear, as everywhere.
//
// The transfer functions are the piecewise sRGB curves (IEC 61966-2-1), evaluated in f64 with
// CySkalyr's deterministic pow and rounded once: the same bits on every platform, exactly 0 at 0
// and 1 at 1, and toSrgb8(toLinear(c)) == c for all 256 values of each channel. They cost a pow
// each: to convert whole images, build a 256-entry table from toLinear() once.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cyskalyr/core/Approx.h"
#include "cyskalyr/core/Config.h"
#include "cyskalyr/core/Math.h"
#include "cyskalyr/core/Scalar.h"
#include "cyskalyr/core/detail/FloatBits.h"
#include "cyskalyr/linear/Forward.h"
#include "cyskalyr/linear/Vec3.h"
#include "cyskalyr/linear/Vec4.h"

#include "cysokl/hash/Hasher.h"
#include "cysokl/types/TypeId.h"

#include <type_traits>

namespace cyskalyr {

// ---------------------------------------------------------------------------------------------------
// Transfer functions
// ---------------------------------------------------------------------------------------------------
/// sRGB-encoded value in [0, 1] to linear light. Values outside [0, 1] follow the same curve
/// (negative values are mirrored), as extended sRGB does.
[[nodiscard]] constexpr f32 srgbToLinear(f32 encoded) noexcept {
    if (0.0f > encoded) {
        return -srgbToLinear(-encoded);
    }
    if (0.04045f >= encoded) {
        return encoded / 12.92f;
    }
    return detail::narrowToF32(pow((static_cast<f64>(encoded) + 0.055) / 1.055, 2.4));
}
/// Linear light to its sRGB encoding (the inverse of srgbToLinear).
[[nodiscard]] constexpr f32 linearToSrgb(f32 linear) noexcept {
    if (0.0f > linear) {
        return -linearToSrgb(-linear);
    }
    if (0.0031308f >= linear) {
        return linear * 12.92f;
    }
    return detail::narrowToF32(1.055 * pow(static_cast<f64>(linear), 1.0 / 2.4) - 0.055);
}

// ---------------------------------------------------------------------------------------------------
// Color: linear RGBA, 32-bit float per channel
// ---------------------------------------------------------------------------------------------------
struct Color {
    f32 r = 0.0f;
    f32 g = 0.0f;
    f32 b = 0.0f;
    f32 a = 1.0f;

    /// Opaque black.
    constexpr Color() noexcept = default;
    constexpr Color(f32 red, f32 green, f32 blue, f32 alpha = 1.0f) noexcept : r(red), g(green), b(blue), a(alpha) {}
    /// From (r, g, b, a) in a vector.
    constexpr explicit Color(const Vec4& rgba) noexcept : r(rgba.x), g(rgba.y), b(rgba.z), a(rgba.w) {}
    constexpr Color(const Vec3& rgb, f32 alpha) noexcept : r(rgb.x), g(rgb.y), b(rgb.z), a(alpha) {}

    /// From sRGB-encoded components in [0, 1] (alpha is linear).
    [[nodiscard]] static constexpr Color fromSrgb(f32 red, f32 green, f32 blue, f32 alpha = 1.0f) noexcept {
        return {srgbToLinear(red), srgbToLinear(green), srgbToLinear(blue), alpha};
    }

    [[nodiscard]] static constexpr Color black() noexcept { return {0.0f, 0.0f, 0.0f, 1.0f}; }
    [[nodiscard]] static constexpr Color white() noexcept { return {1.0f, 1.0f, 1.0f, 1.0f}; }
    [[nodiscard]] static constexpr Color transparent() noexcept { return {0.0f, 0.0f, 0.0f, 0.0f}; }
    [[nodiscard]] static constexpr Color red() noexcept { return {1.0f, 0.0f, 0.0f, 1.0f}; }
    [[nodiscard]] static constexpr Color green() noexcept { return {0.0f, 1.0f, 0.0f, 1.0f}; }
    [[nodiscard]] static constexpr Color blue() noexcept { return {0.0f, 0.0f, 1.0f, 1.0f}; }
    [[nodiscard]] static constexpr Color yellow() noexcept { return {1.0f, 1.0f, 0.0f, 1.0f}; }
    [[nodiscard]] static constexpr Color cyan() noexcept { return {0.0f, 1.0f, 1.0f, 1.0f}; }
    [[nodiscard]] static constexpr Color magenta() noexcept { return {1.0f, 0.0f, 1.0f, 1.0f}; }
    /// A grey of the given linear intensity.
    [[nodiscard]] static constexpr Color gray(f32 intensity) noexcept {
        return {intensity, intensity, intensity, 1.0f};
    }

    [[nodiscard]] constexpr Vec3 rgb() const noexcept { return {r, g, b}; }
    [[nodiscard]] constexpr Vec4 toVec4() const noexcept { return {r, g, b, a}; }
    [[nodiscard]] constexpr Color withAlpha(f32 alpha) const noexcept { return {r, g, b, alpha}; }

    [[nodiscard]] constexpr u64 hash() const noexcept { return cysokl::hashOfAll(r, g, b, a); }

    friend constexpr bool operator==(const Color& x, const Color& y) noexcept {
        return x.r == y.r && x.g == y.g && x.b == y.b && x.a == y.a;
    }
};

static_assert(sizeof(Color) == 16 && alignof(Color) == 4 && std::is_trivially_copyable_v<Color>);

/// Component-wise sum, product and scaling, alpha included.
[[nodiscard]] constexpr Color operator+(const Color& x, const Color& y) noexcept {
    return {x.r + y.r, x.g + y.g, x.b + y.b, x.a + y.a};
}
[[nodiscard]] constexpr Color operator*(const Color& x, const Color& y) noexcept {
    return {x.r * y.r, x.g * y.g, x.b * y.b, x.a * y.a};
}
[[nodiscard]] constexpr Color operator*(const Color& x, f32 scale) noexcept {
    return {x.r * scale, x.g * scale, x.b * scale, x.a * scale};
}
/// x + (y - x) * t on every channel, alpha included. Exact at t = 0 and t = 1.
[[nodiscard]] constexpr Color lerp(const Color& x, const Color& y, f32 t) noexcept {
    return {lerp(x.r, y.r, t), lerp(x.g, y.g, t), lerp(x.b, y.b, t), lerp(x.a, y.a, t)};
}
/// Every channel clamped to [0, 1].
[[nodiscard]] constexpr Color saturate(const Color& x) noexcept {
    return {saturate(x.r), saturate(x.g), saturate(x.b), saturate(x.a)};
}
/// Relative luminance of a linear colour (Rec. 709 / sRGB primaries).
[[nodiscard]] constexpr f32 luminance(const Color& x) noexcept {
    return (0.2126f * x.r + 0.7152f * x.g) + 0.0722f * x.b;
}
/// RGB multiplied by alpha (the form compositing and texture filtering need).
[[nodiscard]] constexpr Color premultiplied(const Color& x) noexcept {
    return {x.r * x.a, x.g * x.a, x.b * x.a, x.a};
}
/// The inverse of premultiplied(); a fully transparent colour becomes transparent black.
[[nodiscard]] constexpr Color unpremultiplied(const Color& x) noexcept {
    if (x.a == 0.0f) {
        return Color::transparent();
    }
    return {x.r / x.a, x.g / x.a, x.b / x.a, x.a};
}
[[nodiscard]] constexpr bool nearlyEqual(const Color& x, const Color& y, f32 absTolerance = 1.0e-5f,
                                         f32 relTolerance = 1.0e-5f) noexcept {
    return nearlyEqual(x.r, y.r, absTolerance, relTolerance) && nearlyEqual(x.g, y.g, absTolerance, relTolerance) &&
           nearlyEqual(x.b, y.b, absTolerance, relTolerance) && nearlyEqual(x.a, y.a, absTolerance, relTolerance);
}

// ---------------------------------------------------------------------------------------------------
// Color8: sRGB-encoded RGBA, 8 bits per channel (the memory layout of R8G8B8A8)
// ---------------------------------------------------------------------------------------------------
struct Color8 {
    u8 r = 0;
    u8 g = 0;
    u8 b = 0;
    u8 a = 255;

    constexpr Color8() noexcept = default;
    constexpr Color8(u8 red, u8 green, u8 blue, u8 alpha = 255) noexcept : r(red), g(green), b(blue), a(alpha) {}

    /// From 0xRRGGBB (opaque), the usual way to write a colour: Color8::fromRgb(0xFF8800).
    [[nodiscard]] static constexpr Color8 fromRgb(u32 rgb) noexcept {
        return {static_cast<u8>(rgb >> 16), static_cast<u8>(rgb >> 8), static_cast<u8>(rgb), 255};
    }
    /// From 0xRRGGBBAA.
    [[nodiscard]] static constexpr Color8 fromRgba(u32 rgba) noexcept {
        return {static_cast<u8>(rgba >> 24), static_cast<u8>(rgba >> 16), static_cast<u8>(rgba >> 8),
                static_cast<u8>(rgba)};
    }
    /// 0xRRGGBBAA.
    [[nodiscard]] constexpr u32 toRgba() const noexcept {
        return (static_cast<u32>(r) << 24) | (static_cast<u32>(g) << 16) | (static_cast<u32>(b) << 8) |
               static_cast<u32>(a);
    }

    [[nodiscard]] constexpr u64 hash() const noexcept { return cysokl::hashOfAll(toRgba()); }

    friend constexpr bool operator==(const Color8& x, const Color8& y) noexcept = default;
};

static_assert(sizeof(Color8) == 4 && alignof(Color8) == 1 && std::is_trivially_copyable_v<Color8>);

namespace detail {

/// [0, 1] to a byte, rounded to nearest; NaN gives 0.
[[nodiscard]] constexpr u8 unormToByte(f32 value) noexcept {
    const f32 clamped = saturate(value);
    return clamped > 0.0f ? static_cast<u8>(clamped * 255.0f + 0.5f) : u8{0};
}

} // namespace detail

/// Decodes sRGB bytes to linear light (alpha / 255, not gamma-decoded).
[[nodiscard]] constexpr Color toLinear(Color8 encoded) noexcept {
    return {srgbToLinear(static_cast<f32>(encoded.r) / 255.0f), srgbToLinear(static_cast<f32>(encoded.g) / 255.0f),
            srgbToLinear(static_cast<f32>(encoded.b) / 255.0f), static_cast<f32>(encoded.a) / 255.0f};
}
/// Encodes a linear colour to sRGB bytes: clamped to [0, 1], rounded to the nearest byte.
[[nodiscard]] constexpr Color8 toSrgb8(const Color& linear) noexcept {
    return {detail::unormToByte(linearToSrgb(saturate(linear.r))),
            detail::unormToByte(linearToSrgb(saturate(linear.g))),
            detail::unormToByte(linearToSrgb(saturate(linear.b))), detail::unormToByte(linear.a)};
}
/// The four channels as bytes WITHOUT gamma encoding (for R8G8B8A8_UNORM data such as masks).
[[nodiscard]] constexpr Color8 toUnorm8(const Color& values) noexcept {
    return {detail::unormToByte(values.r), detail::unormToByte(values.g), detail::unormToByte(values.b),
            detail::unormToByte(values.a)};
}
/// The inverse of toUnorm8: every channel / 255, no gamma decoding.
[[nodiscard]] constexpr Color fromUnorm8(Color8 bytes) noexcept {
    return {static_cast<f32>(bytes.r) / 255.0f, static_cast<f32>(bytes.g) / 255.0f, static_cast<f32>(bytes.b) / 255.0f,
            static_cast<f32>(bytes.a) / 255.0f};
}

// ---------------------------------------------------------------------------------------------------
// HSV
// ---------------------------------------------------------------------------------------------------
/// Hue in DEGREES in [0, 360), saturation and value in [0, 1]. The conversion is purely
/// arithmetic: apply it to sRGB-encoded components to get the HSV of colour pickers.
struct Hsv {
    f32 hue = 0.0f;
    f32 saturation = 0.0f;
    f32 value = 0.0f;

    friend constexpr bool operator==(const Hsv& x, const Hsv& y) noexcept = default;
};

/// The colour of the given hue, saturation and value. The hue is wrapped to [0, 360).
[[nodiscard]] constexpr Color fromHsv(const Hsv& hsv, f32 alpha = 1.0f) noexcept {
    const f32 sector = wrap(hsv.hue, 0.0f, 360.0f) / 60.0f; // [0, 6)
    const f32 chroma = hsv.value * hsv.saturation;
    const f32 low = hsv.value - chroma;
    // Distance to the nearest even sector boundary, in [0, 1].
    const f32 position = 1.0f - abs(fmod(sector, 2.0f) - 1.0f);
    const f32 middle = low + chroma * position;
    switch (static_cast<int>(sector)) {
    case 0: return {hsv.value, middle, low, alpha};
    case 1: return {middle, hsv.value, low, alpha};
    case 2: return {low, hsv.value, middle, alpha};
    case 3: return {low, middle, hsv.value, alpha};
    case 4: return {middle, low, hsv.value, alpha};
    default: return {hsv.value, low, middle, alpha};
    }
}
/// Hue, saturation and value of the RGB components (alpha is ignored). A grey has hue 0; black
/// has saturation 0.
[[nodiscard]] constexpr Hsv toHsv(const Color& color) noexcept {
    const f32 highest = (max)((max)(color.r, color.g), color.b);
    const f32 lowest = (min)((min)(color.r, color.g), color.b);
    const f32 chroma = highest - lowest;
    if (!(chroma > 0.0f)) {
        return {0.0f, 0.0f, highest};
    }
    f32 sector = 0.0f;
    if (highest == color.r) {
        sector = (color.g - color.b) / chroma; // [-1, 1]
        if (0.0f > sector) {
            sector += 6.0f;
        }
    } else if (highest == color.g) {
        sector = (color.b - color.r) / chroma + 2.0f;
    } else {
        sector = (color.r - color.g) / chroma + 4.0f;
    }
    const f32 hue = sector * 60.0f;
    return {hue >= 360.0f ? 0.0f : hue, chroma / highest, highest};
}

} // namespace cyskalyr

CY_STABLE_TYPE_NAME(cyskalyr::Color, "CySkalyr.Color");
CY_STABLE_TYPE_NAME(cyskalyr::Color8, "CySkalyr.Color8");
CY_STABLE_TYPE_NAME(cyskalyr::Hsv, "CySkalyr.Hsv");
