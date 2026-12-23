// SPDX-License-Identifier: MIT
#pragma once
#include <algorithm>
#include <cmath>
#include <numbers>
namespace cynm {
inline constexpr float pi = std::numbers::pi_v<float>;
struct Vec2 {
    float x = 0, y = 0;
};
struct Vec3 {
    float x = 0, y = 0, z = 0;
    constexpr Vec3() = default;
    constexpr Vec3(float a, float b, float c) : x(a), y(b), z(c) {}
    explicit constexpr Vec3(float a) : x(a), y(a), z(a) {}
};
constexpr Vec3 operator+(Vec3 a, Vec3 b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}
constexpr Vec3 operator-(Vec3 a, Vec3 b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
constexpr Vec3 operator-(Vec3 a) {
    return {-a.x, -a.y, -a.z};
}
constexpr Vec3 operator*(Vec3 a, float b) {
    return {a.x * b, a.y * b, a.z * b};
}
constexpr Vec3 operator*(float b, Vec3 a) {
    return a * b;
}
constexpr Vec3 operator*(Vec3 a, Vec3 b) {
    return {a.x * b.x, a.y * b.y, a.z * b.z};
}
constexpr Vec3 operator/(Vec3 a, float b) {
    return a * (1 / b);
}
constexpr float dot(Vec3 a, Vec3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
constexpr Vec3 cross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline Vec3 normalize(Vec3 a) {
    float q = dot(a, a);
    return q > 1e-20f ? a / std::sqrt(q) : Vec3{0, 0, 1};
}
inline float saturate(float x) {
    return std::clamp(x, 0.f, 1.f);
}
inline Vec3 clamp01(Vec3 a) {
    return {saturate(a.x), saturate(a.y), saturate(a.z)};
}
inline float maxComponent(Vec3 a) {
    return std::max({a.x, a.y, a.z});
}
inline float luminance(Vec3 a) {
    return .2126f * a.x + .7152f * a.y + .0722f * a.z;
}
inline Vec3 abs(Vec3 a) {
    return {std::abs(a.x), std::abs(a.y), std::abs(a.z)};
}
inline Vec3 lerp(Vec3 a, Vec3 b, float t) {
    return a * (1 - t) + b * t;
}
inline Vec3 cosineHemisphere(Vec2 u) {
    float r = std::sqrt(u.x), p = 2 * pi * u.y;
    return {r * std::cos(p), r * std::sin(p), std::sqrt(std::max(0.f, 1 - u.x))};
}
inline Vec3 uniformSphere(Vec2 u) {
    float z = 1 - 2 * u.x, r = std::sqrt(std::max(0.f, 1 - z * z)), p = 2 * pi * u.y;
    return {r * std::cos(p), r * std::sin(p), z};
}
struct Rusinkiewicz {
    Vec3 half, difference;
};
inline Rusinkiewicz toRusinkiewicz(Vec3 wi, Vec3 wo) {
    Vec3 h = normalize(wi + wo);
    float p = std::atan2(h.y, h.x), ct = h.z, st = std::sqrt(std::max(0.f, 1 - ct * ct));
    Vec3 a{std::cos(p) * wi.x + std::sin(p) * wi.y, -std::sin(p) * wi.x + std::cos(p) * wi.y, wi.z};
    return {h, {ct * a.x - st * a.z, a.y, st * a.x + ct * a.z}};
}
inline Vec3 fromRusinkiewicz(const Rusinkiewicz &r) {
    float p = std::atan2(r.half.y, r.half.x), ct = r.half.z, st = std::sqrt(std::max(0.f, 1 - ct * ct));
    Vec3 a{ct * r.difference.x + st * r.difference.z, r.difference.y,
           -st * r.difference.x + ct * r.difference.z};
    return {std::cos(p) * a.x - std::sin(p) * a.y, std::sin(p) * a.x + std::cos(p) * a.y, a.z};
}
} // namespace cynm
