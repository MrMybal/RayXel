// SPDX-License-Identifier: MIT
#include <chrono>
#include <cynpg/core/scene.hpp>
#include <iostream>
#include <string>
#ifdef CYNPG_HAS_VULKAN
int vulkanBenchmark(int argc, char** argv);
#endif
int main(int argc, char** argv) {
    try {
#ifdef CYNPG_HAS_VULKAN
        for (int i = 1; i < argc; ++i)
            if (std::string(argv[i]) == "--vulkan")
                return vulkanBenchmark(argc, argv);
#endif
        uint32_t size = 64, gtSpp = 1024, frames = 45;
        bool analyticLight = false;
        std::filesystem::path dump;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--analytic-light") {
                analyticLight = true;
                continue;
            }
            if (a == "--dump-images" && i + 1 < argc)
                dump = argv[++i];
            else if (a == "--size" && i + 1 < argc)
                size = uint32_t(std::stoul(argv[++i]));
            else if (a == "--gt-spp" && i + 1 < argc)
                gtSpp = uint32_t(std::stoul(argv[++i]));
            else if (a == "--frames" && i + 1 < argc)
                frames = uint32_t(std::stoul(argv[++i]));
            else if (a == "--help") {
                std::cout << "cynpg-bench [--vulkan] [--size 64] [--gt-spp 1024] [--frames 45] "
                             "[--dump-images DIR] [--analytic-light]\n"
                             "Vulkan: --preset Lite|Balanced|Ultra --alpha 0.25..0.75 "
                             "--train-batch 16384 --train-steps 1|2 --triangle-wave "
                             "--all-bounces --throughput --sample-count N\n";
                return 0;
            } else
                throw std::runtime_error("unknown argument: " + a);
        }
        if (!size || !gtSpp || frames < 30)
            throw std::runtime_error("size/spp must be positive and frames >= 30");
        if (!dump.empty())
            std::filesystem::create_directories(dump);
        cynpg::scene::DoorScene scene;
        scene.analyticLight = analyticLight;
        cynpg::scene::RenderConfig rc;
        rc.width = size;
        rc.height = size;
        rc.spp = gtSpp;
        auto gt = cynpg::scene::render(scene, rc, {}, 0).image;
        rc.spp = 4;
        rc.seed = 71;
        auto base = cynpg::scene::render(scene, rc, {}, 0).image;
        if (!dump.empty()) {
            cynpg::scene::writePpm(dump / "gt.ppm", gt);
            cynpg::scene::writePpm(dump / "bsdf_4spp.ppm", base);
        }
        cynpg::NpgConfig cfg;
        cfg.preset = cynpg::Preset::Lite;
        cfg.maxInferBatchSize = size * size;
        cfg.maxTrainBatchSize = std::min(16384u, size * size);
        auto sessionResult = cynpg::CpuNpgSession::create(cfg);
        if (!sessionResult)
            throw std::runtime_error(sessionResult.status().message);
        auto session = std::move(sessionResult).value();
        auto queries = cynpg::scene::cameraQueries(scene, size, size);
        std::vector<cynpg::VmfMixture> guides(queries.size());
        for (uint32_t frame = 1; frame <= frames; ++frame) {
            if (frame == 31) {
                scene.moveDoor();
                queries = cynpg::scene::cameraQueries(scene, size, size);
                auto referenceConfig = rc;
                referenceConfig.spp = gtSpp;
                referenceConfig.seed = 8903;
                gt = cynpg::scene::render(scene, referenceConfig, {}, 0).image;
                referenceConfig.spp = 4;
                referenceConfig.seed = 71;
                base = cynpg::scene::render(scene, referenceConfig, {}, 0).image;
                if (!dump.empty())
                    cynpg::scene::writePpm(dump / "gt_dynamic.ppm", gt);
            }
            auto begin = std::chrono::steady_clock::now();
            auto status = session.queryGuide(queries, guides);
            if (!status)
                throw std::runtime_error(status.message);
            auto queried = std::chrono::steady_clock::now();
            rc.seed = frame * 11 + 57;
            auto result = cynpg::scene::render(scene, rc, guides, cfg.maxTrainBatchSize);
            auto rendered = std::chrono::steady_clock::now();
            auto stats = session.trainStep(result.samples);
            if (!stats)
                throw std::runtime_error(stats.status().message);
            auto trained = std::chrono::steady_clock::now();
            if (frame == 1 || frame == 10 || frame == 30 || frame == 45) {
                std::cout << "CPU frame=" << frame << " query_ms="
                          << std::chrono::duration<double, std::milli>(queried - begin).count()
                          << " render_ms="
                          << std::chrono::duration<double, std::milli>(rendered - queried).count()
                          << " train_ms="
                          << std::chrono::duration<double, std::milli>(trained - rendered).count();
                std::cout << " relMSE=" << cynpg::scene::relativeMse(result.image, gt)
                          << " psnr=" << cynpg::scene::psnr(result.image, gt) << " mse_gain="
                          << cynpg::scene::relativeMse(base, gt) /
                                 cynpg::scene::relativeMse(result.image, gt);
                std::cout << '\n';
            }
            if (!dump.empty() && frame == 30)
                cynpg::scene::writePpm(dump / "guided_4spp_f30.ppm", result.image);
            if (!dump.empty() && frame == 45)
                cynpg::scene::writePpm(dump / "guided_dynamic_f45.ppm", result.image);
        }
        if (!dump.empty()) {
            cynpg::scene::Image viz{size, size, {}};
            viz.pixels.resize(guides.size());
            for (size_t i = 0; i < guides.size(); ++i) {
                auto best = guides[i].lobes[0];
                for (uint32_t k = 1; k < guides[i].count; ++k)
                    if (guides[i].lobes[k].weight > best.weight)
                        best = guides[i].lobes[k];
                viz.pixels[i] = (best.direction + cynpg::Vec3{1, 1, 1}) * .5f;
            }
            cynpg::scene::writePpm(dump / "lobe_direction_viz.ppm", viz);
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
