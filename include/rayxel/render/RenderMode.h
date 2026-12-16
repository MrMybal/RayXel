#pragma once

#include "rayxel/render/RenderSession.h"
#include <array>
#include <filesystem>

namespace rayxel::render {

enum class Pipeline { Wavefront, RestirDiGi, RestirPt, CyNdl };

// A preset or a user mod selects a pipeline and its independent post passes.
// Both apps consume the same settings. Samples is a frame count for real-time modes.
struct RenderMode {
    static constexpr std::array presets{"realtime", "realtime-pt", "progressive", "neural", "balanced", "quality", "cyndl"};
    std::string name = "progressive";
    RenderSettings settings{};
    u32 samples = 64;
    u32 dof = 0, dofSpp = 1;
    bool focusOverride=false, apertureOverride=false;
    float focus = 2.25f, fStop = .7f;
    Status setDofOption(std::string_view key,std::string_view value);
    bool finalFrame = false;
    bool oidn = false;
    bool oidnFast = false;
    bool oidnIdle = false; // Finish native Wavefront previews from raw HDR once stationary.

    [[nodiscard]] static Result<RenderMode> preset(std::string_view name);
    [[nodiscard]] static Result<RenderMode> loadMod(const std::filesystem::path& path);
    [[nodiscard]] Status saveMod(const std::filesystem::path& path) const;
    [[nodiscard]] Pipeline pipeline() const noexcept;
    [[nodiscard]] const char* pipelineName() const noexcept;
    void selectPipeline(Pipeline pipeline);
    [[nodiscard]] Status setNdlOption(std::string_view key, std::string_view value);
    [[nodiscard]] Status validate() const;
};

} // namespace rayxel::render
