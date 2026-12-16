#pragma once

#include "cytexyr/runtime/TextureAsset.h"

#include <cstdint>
#include <vector>

namespace cytexyr {

using StreamHandle = std::uint32_t;
inline constexpr StreamHandle kInvalidStreamHandle = 0xFFFFFFFFu;

struct MipStreamerConfig {
    std::uint64_t budgetBytes = 256ull << 20; ///< GPU memory budget (mip tails included).
    std::uint32_t maxLoadsPerUpdate = 16;
};

/// Exact byte range of one layer of a mip inside the `.cytex` (feed it to CyPakyr::ReadRange).
struct MipByteRange {
    std::uint32_t layer = 0;
    std::uint64_t offset = 0;
    std::uint64_t size = 0;
};

struct MipLoadRequest {
    StreamHandle texture = kInvalidStreamHandle;
    std::uint32_t mip = 0;
    std::uint64_t gpuBytes = 0;          ///< Upload size (raw) for every layer of the mip.
    std::vector<MipByteRange> ranges;     ///< One range per layer (stored size).
};

struct MipEviction {
    StreamHandle texture = kInvalidStreamHandle;
    std::uint32_t mip = 0;
    std::uint64_t gpuBytes = 0;
};

/// Mip residency planner for classic (non-SVT) `.cytex` textures under a GPU memory budget.
///
/// * The mip tail of every texture is resident from `addTexture` on and never evicted, so a
///   texture is always drawable.
/// * Detail is streamed one level at a time, coarse to fine, keeping a contiguous resident
///   chain [residentFirstMip, mipCount) (min-LOD clamp friendly).
/// * Under budget pressure, finer mips of lower-priority textures are evicted first.
/// Fully deterministic: the same call sequence always yields the same requests.
class MipStreamer {
public:
    explicit MipStreamer(const MipStreamerConfig& config = {});

    [[nodiscard]] StreamHandle addTexture(const TextureAsset& asset);
    void removeTexture(StreamHandle handle);

    /// Desired LOD (0 = full resolution; fractional values round down) and priority (higher first).
    void setDesiredMip(StreamHandle handle, float desiredMip, float priority = 1.0f);

    /// LOD needed to display a `texWidth x texHeight` texture over `screenWidth x screenHeight`
    /// pixels: log2(max(texWidth / screenWidth, texHeight / screenHeight)), clamped at 0.
    [[nodiscard]] static float computeDesiredMip(std::uint32_t texWidth, std::uint32_t texHeight,
                                                 float screenWidth, float screenHeight) noexcept;

    /// Plans evictions (to apply immediately) and new loads (to fetch, then `onMipLoaded`).
    void update(std::vector<MipLoadRequest>& loads, std::vector<MipEviction>& evictions);

    void onMipLoaded(StreamHandle handle, std::uint32_t mip);
    void onMipLoadFailed(StreamHandle handle, std::uint32_t mip);

    /// Finest resident mip (== mipTailFirstLevel when only the tail is resident).
    [[nodiscard]] std::uint32_t residentFirstMip(StreamHandle handle) const noexcept;
    [[nodiscard]] bool isLoadPending(StreamHandle handle) const noexcept;
    [[nodiscard]] std::uint64_t residentBytes() const noexcept {
        return m_residentBytes;
    }
    [[nodiscard]] std::uint64_t pendingBytes() const noexcept {
        return m_pendingBytes;
    }
    [[nodiscard]] std::uint64_t budgetBytes() const noexcept {
        return m_config.budgetBytes;
    }
    void setBudget(std::uint64_t budgetBytes) noexcept {
        m_config.budgetBytes = budgetBytes;
    }

private:
    struct Texture {
        bool alive = false;
        std::uint32_t mipCount = 0;
        std::uint32_t tailFirst = 0;
        std::uint32_t residentFirst = 0;
        std::uint32_t desired = 0;
        std::uint32_t pendingMip = 0xFFFFFFFFu;
        float priority = 1.0f;
        std::vector<std::uint64_t> mipBytes;             // raw bytes, all layers
        std::vector<std::vector<MipByteRange>> ranges;  // per mip, per layer
    };

    void evictFinest(StreamHandle h, std::vector<MipEviction>& evictions);

    MipStreamerConfig m_config;
    std::vector<Texture> m_textures;
    std::uint64_t m_residentBytes = 0;
    std::uint64_t m_pendingBytes = 0;
};

} // namespace cytexyr
