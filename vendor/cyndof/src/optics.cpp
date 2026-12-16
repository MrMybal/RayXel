#include <cyndof/core/optics.hpp>
#include <numbers>
namespace cyndof {
constexpr float pi = std::numbers::pi_v<float>;
float LensParams::scale(U h) const {
    if (!(focus >= .001f && aperture >= 0 && verticalFov > 0 && verticalFov < pi && cap > 0 && cap <= 64 &&
          h > 0) ||
        !std::isfinite(focus + aperture + rotation) || (blades && (blades < 3 || blades > 32)))
        throw std::invalid_argument("lens");
    float k = aperture * h / (2 * std::tan(verticalFov * .5f));
    if (!std::isfinite(k / focus))
        throw std::invalid_argument("lens scale");
    return k;
}
float LensParams::coc(float z, U h) const {
    if (!(z > 0))
        throw std::invalid_argument("depth");
    return std::clamp(scale(h) * (1 / focus - 1 / z), -cap, cap);
}
float LensParams::support(float a) const {
    if (!blades)
        return 1;
    const float h = pi / blades;
    return std::cos(h) / std::cos(std::remainder(a - rotation, 2 * h));
}
Vec2 LensParams::sample(float u, float v) const {
    float angle = 2 * pi * u, r = std::sqrt(v);
    if (blades) {
        const float h = pi / blades, sector = std::floor(u * blades);
        angle = rotation + 2 * h * sector + std::atan((2 * (u * blades - sector) - 1) * std::tan(h));
        r *= support(angle);
    }
    return {r * std::cos(angle), r * std::sin(angle)};
}
float axial(float t, float x, float y) { return t / std::sqrt(1 + x * x + y * y); }
LensParams thinLens(float cm, float mm, float n, float cap) {
    const float s = cm * .01f, f = mm * .001f;
    if (!(s > f && f > 0 && n > 0 && std::isfinite(n)))
        throw std::invalid_argument("thin lens");
    LensParams l{s, f / (2 * n), 2 * std::atan(.012f * (s - f) / (s * f)), cap};
    (void)l.scale(1);
    return l;
}
float reversedZ(float depth, float nearCm) {
    if (!(depth >= 0 && depth <= 1 && nearCm > 0))
        throw std::invalid_argument("reversed Z");
    return depth == 0 ? INFINITY : .01f * nearCm / depth;
}
} // namespace cyndof
