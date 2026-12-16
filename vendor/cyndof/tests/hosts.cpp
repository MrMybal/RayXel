#include <rayxel/render/RenderMode.h>
#include <rayxel/c_api.h>
#include "../integration/cyveyl/adapter.hpp"
#include <iostream>
#include <fstream>
using namespace rayxel::render;
#define CHECK(v)                                                                                             \
    do {                                                                                                     \
        if (!(v))                                                                                            \
            throw std::runtime_error(#v);                                                                    \
    } while (false)
int main() {
    // Independent scalar check of the weight indexing used in ndPredict.
    for (auto mode : {cyndof::Mode::Realtime, cyndof::Mode::Sampled}) {
        auto net = cyndof::loadModel(mode == cyndof::Mode::Realtime ? "models/rt.cnd" : "models/pt.cnd", mode);
        const auto &w = net.mlpMasterParams();
        const auto width = net.config().mlp.hiddenWidth;
        for (int j = 0; j < 16; ++j) {
            cyndof::Features input{(j - 8) * .1f, .3f, j * .1f, .2f, .1f, j / 16.f, .2f, .25f};
            cyndof::Prediction actual{};
            net.infer(input, actual, 1, false);
            std::vector<float> state(input.begin(), input.end());
            size_t start = 0;
            for (int l = 0; l < 3; ++l) {
                size_t rows = l == 2 ? 3 : width, cols = state.size();
                std::vector<float> next(rows);
                for (size_t r = 0; r < rows; ++r) {
                    float v = w[start + cols * rows + r];
                    for (size_t c = 0; c < cols; ++c)
                        v += w[start + r * cols + c] * state[c];
                    next[r] = l == 2 ? v : std::max(v, 0.f);
                }
                state = std::move(next);
                start += (cols + 1) * rows;
            }
            CHECK(start == w.size());
            for (int i = 0; i < 3; ++i)
                CHECK(std::abs(actual[i] - state[i]) < 1e-4f);
        }
    }
    static_assert(RX_DOF_OFF == 0 && RX_DOF_PHYSICAL == 1 && RX_DOF_REALTIME == 2);
    for (auto &path : std::filesystem::directory_iterator("../../Rayxel/mods")) {
        if (path.path().extension() == ".rxmod") {
            auto mod = RenderMode::loadMod(path.path());
            CHECK(mod && mod.value().dof == 0);
        }
    }
    for (auto dof : {"neural-realtime", "neural-pt"}) {
        auto example = RenderMode::loadMod(std::string_view(dof) == "neural-pt"
                                            ? "integration/rayxel/pt.rxmod" : "integration/rayxel/rt.rxmod");
        CHECK(example && example.value().pipeline() == Pipeline::Wavefront &&
              example.value().dof == (std::string_view(dof) == "neural-pt" ? 4 : 3) &&
              example.value().settings.dofStrict && example.value().settings.dofDebug == 1);
        auto mode = RenderMode::preset("progressive").takeValue();
        CHECK(mode.setDofOption("dof", dof));
        CHECK(mode.setDofOption("focus", "3.25"));
        CHECK(mode.setDofOption("f_stop", "0.35"));
        CHECK(mode.setDofOption("dof_debug", "6"));
        CHECK(mode.setDofOption("dof_temporal", "0"));
        CHECK(mode.setDofOption("dof_strict", "1"));
        CHECK(mode.setDofOption("dof_cap", "6"));
        CHECK(mode.setDofOption("dof_blades", mode.dof==4?"0":"6"));
        CHECK(mode.setDofOption("dof_rotation", "1.2"));
        CHECK(mode.setDofOption("dof_model", "test.cnd"));
        auto file = std::filesystem::path("build") / (std::string(dof) + "-test.rxmod");
        if (std::filesystem::exists(file))
            throw std::runtime_error("temp file in use");
        CHECK(mode.saveMod(file));
        auto r = RenderMode::loadMod(file);
        std::filesystem::remove(file);
        CHECK(r && r.value().dof == mode.dof && r.value().focus == 3.25f && r.value().fStop == .35f);
        auto &s = r.value().settings;
        CHECK(s.dofDebug == 6 && !s.dofTemporal && s.dofStrict && s.dofCap == 6 && s.dofBlades == (mode.dof==4?0:6) &&
              s.dofRotation == 1.2f && s.dofModel == "test.cnd");
        CHECK(!mode.setDofOption("dof", "foo") && !mode.setDofOption("dof_debug", "8") &&
              !mode.setDofOption("dof_temporal", "2"));
    }
    cyndof::cyveyl_host::Settings settings;
    auto lens = cyndof::cyveyl_host::lens(settings);
    CHECK(lens.focus == 4 && std::abs(lens.aperture - .05f / 5.6f) < 1e-6f);
    CHECK(std::abs(lens.coc(5, 1080) * 4 / 3 - lens.coc(5, 1440)) < 1e-5f);
    cyndof::cyveyl_host::attach(settings, "models/rt.cnd", [](std::span<const float> w) {
        CHECK(w.size() == 1443);
        auto net = cyndof::loadModel("models/rt.cnd", cyndof::Mode::Realtime);
        auto padded = cyndof::makeNetwork(32);
        std::copy(w.begin(), w.end(), padded.mlpMasterParams().begin());
        padded.syncDerivedWeights();
        cyndof::Features input{-.4f, .3f, 1, .2f, .1f, 1.f, 0, .25f};
        cyndof::Prediction a{}, b{};
        net.infer(input, a, 1, false);
        padded.infer(input, b, 1, false);
        for (int i = 0; i < 3; ++i)
            CHECK(std::abs(a[i] - b[i]) < 1e-5f);
        return 0x1000ull;
    });
    CHECK(settings.cyndofWeights == 0x1000ull);
    std::cout << "RayXel mods and Cyveyl settings OK\n";
}

