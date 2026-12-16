#pragma once
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <stdexcept>
namespace cyndof {
using U = std::uint32_t;
struct Vec2 {
    float x = 0, y = 0;
};
struct RGB {
    float r = 0, g = 0, b = 0;
    RGB operator+(RGB v) const { return {r + v.r, g + v.g, b + v.b}; }
    RGB operator-(RGB v) const { return {r - v.r, g - v.g, b - v.b}; }
    RGB operator*(float f) const { return {r * f, g * f, b * f}; }
    RGB operator/(float f) const { return *this * (1.f / f); }
    float mean() const { return (r + g + b) / 3; }
    bool valid() const { return std::isfinite(r) && std::isfinite(g) && std::isfinite(b); }
};
inline RGB mix(RGB a, RGB b, float k) { return a + (b - a) * k; }
inline float sat(float x) { return std::clamp(x, 0.f, 1.f); }
struct LensParams {
    float focus = 2, aperture = .02f, verticalFov = 1.57079633f, cap = 12;
    U blades = 0;
    float rotation = 0;
    float scale(U height) const;
    float coc(float z, U height) const;
    float support(float angle) const;
    Vec2 sample(float u, float v) const;
};
float axial(float t, float x, float y);
LensParams thinLens(float focusCm, float focalMm, float fNumber, float cap);
float reversedZ(float depth, float nearCm);
} // namespace cyndof
