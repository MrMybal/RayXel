// SPDX-License-Identifier: MIT
// Deterministic CPU sensitivity test. Analytic probe values, not rendered images.
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <stdexcept>

namespace {
// A cell centred on the evaluation point, in metres. N=(-1,0,0).
// Eight probes at (+/-1,+/-1,+/-1), emitter on the far (+X) side.
// In the wall case x=0 blocks every far probe. In the gradient case the
// surface is a tiny patch and all probes have a clear line of sight.
double irradiance(int degrees, double viewBias, double minVisibility, bool wall) {
    const double theta = degrees * std::numbers::pi / 180.;
    const double bx = -.18 - viewBias * std::cos(theta);
    const double by = viewBias * std::sin(theta);
    double sum = 0, weights = 0;
    for (double x : {-1., 1.})
        for (double y : {-1., 1.})
            for (double z : {-1., 1.}) {
                const double trilinear = (1 + x * bx) * (1 + y * by) / 8;
                const double facing = (1 - x / std::sqrt(3.)) * .5;
                double w = std::max(trilinear, 1e-4) * std::max(.05, facing * facing);
                if (wall && x > 0) {
                    // Perfect directional moments up to a wall, with the
                    // shader's variance floor. Ignore atlas filtering and noise.
                    const double d = std::hypot(x - bx, y - by, z);
                    const double mean = d * x / (x - bx);
                    const double delta = d - mean;
                    const double cheb = 1e-4 / (1e-4 + delta * delta);
                    w *= std::max(cheb * cheb * cheb, minVisibility);
                }
                sum += w * (wall ? (x > 0 ? 16. : 1.) : 1. + y * .5);
                weights += w;
            }
    return sum / weights;
}
int responseFrames(double history, bool rising) {
    double encoded = rising ? 0. : 1.;
    for (int n = 1; n <= 200; ++n) {
        encoded = std::lerp(rising ? 1. : 0., encoded, history);
        const double power = encoded * encoded;
        if (rising ? power >= .9 : power <= .1)
            return n;
    }
    throw std::runtime_error("Unbounded response");
}
} // namespace

int main() {
    std::cout << std::fixed << std::setprecision(7)
              << "scene,view_bias_m,visibility_floor,min_irr,max_irr,range,peak_abs_error\n";
    for (bool wall : {false, true})
        for (double bias : {.12, 0.})
            for (double floor : {.05, 0.}) {
                if (!wall && floor == 0.)
                    continue;
                double lo = 100, hi = 0;
                for (int theta = -80; theta <= 80; ++theta) {
                    const double v = irradiance(theta, bias, floor, wall);
                    if (!std::isfinite(v))
                        throw std::runtime_error("Invalid weight");
                    lo = std::min(lo, v);
                    hi = std::max(hi, v);
                }
                const double error = std::max(std::abs(lo - 1), std::abs(hi - 1));
                if ((bias == 0 && hi - lo > 1e-10) || (wall && floor == 0 && error > 1e-6))
                    throw std::runtime_error("Analytic reference failed");
                std::cout << (wall ? "wall" : "gradient") << ',' << bias << ',' << floor << ','
                          << lo << ',' << hi << ',' << hi - lo << ',' << error << '\n';
            }
    for (double h : {.88, .6}) {
        std::cerr << "history=" << h << " rise90=" << responseFrames(h, true)
                  << " fall10=" << responseFrames(h, false) << " updates\n";
    }
}
