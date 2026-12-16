// SPDX-License-Identifier: MIT
#include <cyndl/bake.hpp>
#include <iostream>
#include <charconv>
using namespace cyndl;
int main(int argc, char** argv) try {
    BakeOptions opt;
    std::filesystem::path file = "scene.cyndl";
    for (int i = 1; i < argc; ++i) {
        std::string_view k = argv[i];
        if (k == "--help") {
            std::cout << "cyndl-bake [--backend auto|cpu|gpu] [--device substring] [--preset "
                         "ultra|balanced|lite] [--steps N] [--batch N] [--spp N] [--output file.cyndl]\n";
            return 0;
        }
        if (++i == argc)
            throw std::invalid_argument("Missing value");
        std::string_view v = argv[i];
        auto number = [&]() {
            uint n = 0;
            auto [end, err] = std::from_chars(v.data(), v.data() + v.size(), n);
            if (err != std::errc{} || end != v.data() + v.size() || !n)
                throw std::invalid_argument("Expected a positive integer");
            return n;
        };
        if (k == "--backend")
            opt.backend = v == "auto"  ? Backend::Auto
                          : v == "gpu" ? Backend::Gpu
                          : v == "cpu" ? Backend::Cpu
                                       : throw std::invalid_argument("Unknown backend");
        else if (k == "--preset")
            opt.config.preset = v == "lite"       ? Preset::Lite
                                : v == "balanced" ? Preset::Balanced
                                : v == "ultra"    ? Preset::Ultra
                                                  : throw std::invalid_argument("Unknown preset");
        else if (k == "--steps")
            opt.steps = number();
        else if (k == "--batch")
            opt.batch = number();
        else if (k == "--spp")
            opt.spp = number();
        else if (k == "--device")
            opt.device = v;
        else if (k == "--output")
            file = v;
        else
            throw std::invalid_argument("Unknown option");
    }
    auto result = bake(opt);
    result.model.save(file);
    std::cout << result.device << " steps=" << opt.steps << " loss=" << result.lastLoss
              << " bytes=" << std::filesystem::file_size(file) << " " << file << "\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
