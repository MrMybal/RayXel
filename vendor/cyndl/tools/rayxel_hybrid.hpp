// SPDX-License-Identifier: MIT
#pragma once
#include "rayxel/neural/NeuralHub.h"
#include <cstdlib>
#include <filesystem>
#include <string_view>

// The Win32 sandbox uses a single render thread and one active scene.
namespace hybrid_viewer {
// Hybrid loads the weights trained on the scene. Decoder starts any scene from
// MLPs trained on other scenes, with untrained grids. Live is the cold start.
enum class Start { Hybrid, Decoder, Live };
inline Start start = Start::Hybrid;
inline std::filesystem::path models;
inline std::filesystem::path snapshot, decoder;
// Correct the image with the traced samples. Enter toggles it.
inline bool correction = true;
// One traced sample per `dense` pixels for the correction, 0 for the training
// points alone. Backspace steps through 16, 4 and 0.
inline unsigned dense = 16;

inline void configure() {
    const char* v = std::getenv("CYNDL_START");
    const std::string_view mode = v ? v : "";
    start = mode == "decoder" ? Start::Decoder : mode == "live" ? Start::Live : Start::Hybrid;
    if (const char* c = std::getenv("CYNDL_CORRECTION"))
        correction = c[0] != '0';
    if (const char* d = std::getenv("CYNDL_DENSE"))
        dense = unsigned(std::strtoul(d, nullptr, 10));
}

inline bool trained(std::string_view key) {
    return key == "sponza" || key == "jungle";
}

inline void selectScene(std::string_view key) {
    snapshot = trained(key) ? models / key / "selected" / "model.cyndl" : std::filesystem::path{};
    // Sponza and Jungle each get the decoder that never saw them.
    decoder = models / "decoder" / (key == "sponza" ? "jungle" : key == "jungle" ? "sponza" : "sponza-jungle") /
              "model.cyndl";
}

inline bool game(const rayxel::neural::NdlSettings& cfg) {
    return cfg.profile == 3 && cfg.model == rayxel::neural::NdlModel::Balanced && cfg.logHDR && cfg.seed == 42;
}

inline bool enabled(const rayxel::neural::NdlSettings& cfg) {
    return start == Start::Hybrid && !snapshot.empty() && game(cfg);
}

inline bool decoding(const rayxel::neural::NdlSettings& cfg) {
    return start == Start::Decoder && game(cfg);
}
} // namespace hybrid_viewer
