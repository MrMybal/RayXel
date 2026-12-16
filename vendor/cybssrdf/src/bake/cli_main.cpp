// Copyright (c) 2026 CyBSSRDF Contributors
// SPDX-License-Identifier: MIT

#include "cybssrdf/bake/baker.hpp"
#include "cybssrdf/core/serializer.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <string_view>

namespace {

void printUsage(const char* argv0) {
    std::printf(
        "Usage: %s [options]\n"
        "  --backend auto|gpu|cpu                    Baker backend (default: auto)\n"
        "  --preset tiny|balanced|ultra              MLP preset (default: balanced)\n"
        "  --material skin|wax|marble|jade|leaf|universal (default: universal)\n"
        "  --steps <N>                               Training iterations (default: 400)\n"
        "  --batch <N>                               Samples per step (default: 4096)\n"
        "  --walks <N>                               Random-Walk paths per sample (default: 32)\n"
        "  --lr <float>                              Adam learning rate (default: 0.003)\n"
        "  --seed <N>                                Deterministic RNG seed (default: 42)\n"
        "  --device <substring>                      Vulkan GPU name filter (GPU mode)\n"
        "  --output <path.cybssrdf>                  Output model path (default: model.cybssrdf)\n",
        argv0);
}

} // namespace

int main(int argc, char** argv) {
    cybssrdf::BakeConfig cfg{};
    cfg.logInterval = 50u;
    std::filesystem::path outputPath = "model.cybssrdf";

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        auto needVal = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", flag);
                std::exit(2);
            }
            return argv[++i];
        };

        if (arg == "-h" || arg == "--help") {
            printUsage(argv[0]);
            return 0;
        } else if (arg == "--backend") {
            const std::string_view v = needVal("--backend");
            if (v == "auto") cfg.backend = cybssrdf::BakeBackend::Auto;
            else if (v == "cpu") cfg.backend = cybssrdf::BakeBackend::Cpu;
            else if (v == "gpu") cfg.backend = cybssrdf::BakeBackend::Gpu;
            else {
                std::fprintf(stderr, "Unknown --backend '%s'\n", std::string(v).c_str());
                return 2;
            }
        } else if (arg == "--preset") {
            const std::string_view v = needVal("--preset");
            if (v == "tiny") cfg.preset = cybssrdf::ModelPreset::Tiny;
            else if (v == "balanced") cfg.preset = cybssrdf::ModelPreset::Balanced;
            else if (v == "ultra") cfg.preset = cybssrdf::ModelPreset::Ultra;
            else {
                std::fprintf(stderr, "Unknown --preset '%s'\n", std::string(v).c_str());
                return 2;
            }
        } else if (arg == "--material") {
            const std::string_view v = needVal("--material");
            if (!cybssrdf::parseMaterialPreset(v, cfg.material)) {
                std::fprintf(stderr, "Unknown --material '%s'\n", std::string(v).c_str());
                return 2;
            }
        } else if (arg == "--steps") {
            cfg.steps = static_cast<uint32_t>(std::strtoul(needVal("--steps"), nullptr, 10));
        } else if (arg == "--batch") {
            cfg.batchSize = static_cast<uint32_t>(std::strtoul(needVal("--batch"), nullptr, 10));
        } else if (arg == "--walks") {
            cfg.walksPerSample = static_cast<uint32_t>(std::strtoul(needVal("--walks"), nullptr, 10));
        } else if (arg == "--lr") {
            cfg.learningRate = std::strtof(needVal("--lr"), nullptr);
        } else if (arg == "--seed") {
            cfg.seed = static_cast<uint64_t>(std::strtoull(needVal("--seed"), nullptr, 10));
        } else if (arg == "--device") {
            cfg.deviceFilter = needVal("--device");
        } else if (arg == "--output" || arg == "-o") {
            outputPath = needVal("--output");
        } else {
            std::fprintf(stderr, "Unknown argument '%s'\n", argv[i]);
            printUsage(argv[0]);
            return 2;
        }
    }

    auto res = cybssrdf::bakeModel(cfg);
    if (!res.ok()) {
        std::fprintf(stderr, "Baking failed: %s\n", res.status().message.c_str());
        return 1;
    }

    const auto& br = res.value();
    if (auto st = cybssrdf::saveModelToFile(br.model, outputPath); !st.ok()) {
        std::fprintf(stderr, "Save failed: %s\n", st.message.c_str());
        return 1;
    }

    std::printf("CyBSSRDF bake complete (%s | preset=%s | material=%s)\n"
                "  steps=%u  walks=%llu (%.2f M walks/s)  time=%.2f s\n"
                "  loss: %.5f -> %.5f (front=%.5f back=%.5f nll=%.5f)\n"
                "  saved: %s\n",
                br.stats.deviceName.c_str(),
                cybssrdf::modelPresetName(cfg.preset),
                cybssrdf::materialPresetName(cfg.material),
                br.stats.stepsCompleted,
                static_cast<unsigned long long>(br.stats.totalWalksTraced),
                br.stats.walksPerSecond * 1e-6,
                br.stats.elapsedSeconds,
                br.stats.initialLoss,
                br.stats.finalLoss,
                br.stats.finalBreakdown.frontRelL2,
                br.stats.finalBreakdown.backRelL2,
                br.stats.finalBreakdown.nll,
                outputPath.string().c_str());
    return 0;
}
