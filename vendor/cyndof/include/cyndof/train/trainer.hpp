#pragma once
#include "data.hpp"
namespace cyndof {
struct Example {
    Kernel k[4]{};
    RGB target, previousResidual;
    U count = 1;
    float edge = 0;
};
struct Loss {
    float log = 1, linear = .15f, edge = .5f, temporal = .2f;
};
float gradient(const Example &, std::span<const float>, std::span<float>, Loss = {});
std::vector<Example> examples(Mode, U firstScene, U lastScene);
void train(const std::filesystem::path &, Mode);
} // namespace cyndof
