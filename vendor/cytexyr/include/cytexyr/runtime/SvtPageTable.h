#pragma once

#include "cytexyr/core/Status.h"
#include "cytexyr/runtime/TextureAsset.h"
#include "cytexyr/shared/GpuSvtDesc.h"

#include <cstdint>
#include <span>
#include <vector>

namespace cytexyr {

struct SvtPageTableConfig {
    std::uint32_t physicalTilesX = 16; ///< Physical cache slots (each tilePayload^2 texels).
    std::uint32_t physicalTilesY = 16;
    std::uint32_t maxRequestsPerUpdate = 32;
    std::uint32_t textureSlot = 0; ///< Feedback words with another slot are ignored.
    std::uint32_t layer = 0;       ///< Array layer / cube face served by this page table.
};

/// One tile to fetch (exact `.cytex` range) and upload into physical slot (slotX, slotY).
struct SvtTileRequest {
    std::uint32_t tileIndex = 0; ///< Index into TextureAsset::tiles.
    std::uint32_t mip = 0;
    std::uint32_t tileX = 0;
    std::uint32_t tileY = 0;
    std::uint32_t slotX = 0;
    std::uint32_t slotY = 0;
    std::uint64_t offset = 0;
    std::uint32_t storedSize = 0;
    /// The init() this request belongs to (unique in the process). Give the request back unchanged:
    /// one of a previous init(), or of another table, is ignored. 0 = not checked.
    std::uint32_t generation = 0;
};

/// CPU side of Sparse Virtual Texturing for one virtual texture:
///   feedback decoding -> wanted tiles (+ ancestors) -> coarse-first requests -> slot allocation
///   with LRU eviction (tiles used during the current frame are never evicted) -> page table
///   entries pointing every virtual tile at its finest resident ancestor.
/// The page table / mip infos / descriptor are exactly the buffers read by
/// `shaders/cytexyr/CyTexyrShared.slang` (svtTranslate). Deterministic.
class SvtPageTable {
public:
    [[nodiscard]] Status init(const TextureAsset& asset, const SvtPageTableConfig& config = {});

    [[nodiscard]] const gpu::GpuSvtTextureDesc& gpuDesc() const noexcept {
        return m_descStorage[0];
    }
    [[nodiscard]] std::span<const gpu::GpuSvtMipInfo> mipInfos() const noexcept {
        return m_mipInfos;
    }
    /// Flat page table (one packed entry per virtual tile, see GpuSvtDesc.h).
    [[nodiscard]] std::span<const std::uint32_t> pageEntries() const noexcept {
        ensureEntries();
        return m_entries;
    }

    /// Starts a new frame (LRU clock).
    void beginFrame() noexcept {
        ++m_frame;
    }
    [[nodiscard]] std::uint64_t frame() const noexcept {
        return m_frame;
    }

    /// Packed 32-bit feedback words (CYTEXYR_SVT_FEEDBACK_EMPTY words are skipped).
    void addFeedback(std::span<const std::uint32_t> words);
    /// Wide feedback records (textureId must match the configured slot).
    void addFeedback(std::span<const gpu::GpuSvtFeedbackEntry> entries);
    /// Marks a tile (and its ancestors) as needed this frame.
    void requestTile(std::uint32_t mip, std::uint32_t tileX, std::uint32_t tileY);

    /// Emits up to `maxRequestsPerUpdate` loads, coarsest mips first.
    void update(std::vector<SvtTileRequest>& requests);
    void onTileLoaded(const SvtTileRequest& request);
    void onTileLoadFailed(const SvtTileRequest& request);

    [[nodiscard]] bool isResident(std::uint32_t mip, std::uint32_t tileX, std::uint32_t tileY) const noexcept;
    [[nodiscard]] std::uint32_t residentTileCount() const noexcept {
        return m_residentCount;
    }
    [[nodiscard]] std::uint64_t evictionCount() const noexcept {
        return m_evictions;
    }
    /// Page-table entry indices changed since the last call (sorted, for partial uploads).
    void takeDirtyEntries(std::vector<std::uint32_t>& out);

    /// CPU mirror of the Slang `svtTranslate`.
    struct Translation {
        float physicalU = 0.0f;
        float physicalV = 0.0f;
        std::uint32_t mappedMip = 0;
        bool mapped = false;
    };
    [[nodiscard]] Translation translate(float u, float v, std::uint32_t mip) const noexcept;

    /// Isotropic mip selection from UV derivatives (matches svtComputeMipFromGradients).
    [[nodiscard]] float computeMipLevel(float dUdx, float dVdx, float dUdy, float dVdy) const noexcept;

private:
    enum class TileState : std::uint8_t { absent, pending, resident };
    struct Tile {
        TileState state = TileState::absent;
        std::uint32_t slot = 0xFFFFFFFFu;
        std::uint64_t lastWanted = 0;
        std::uint64_t lastUsed = 0;
    };

    [[nodiscard]] std::uint32_t tileNode(std::uint32_t mip, std::uint32_t x, std::uint32_t y) const noexcept {
        return m_mipInfos[mip].entryOffset + y * m_mipInfos[mip].tilesX + x;
    }
    /// Tile of a request that this table is waiting for, nullptr otherwise.
    [[nodiscard]] Tile* pendingTile(const SvtTileRequest& request) noexcept;
    void wantTile(std::uint32_t mip, std::uint32_t x, std::uint32_t y);
    /// Page entries are rebuilt lazily (once per batch of loads / evictions).
    void ensureEntries() const noexcept;
    void rebuildEntries() const noexcept;

    SvtPageTableConfig m_config{};
    // Heap storage keeps the 16-byte aligned GPU struct out of this class layout.
    std::vector<gpu::GpuSvtTextureDesc> m_descStorage = std::vector<gpu::GpuSvtTextureDesc>(1);
    std::vector<gpu::GpuSvtMipInfo> m_mipInfos;
    mutable std::vector<std::uint32_t> m_entries;
    mutable bool m_entriesStale = false;
    std::vector<std::uint32_t> m_tileIndex; // node -> TextureAsset::tiles index
    std::vector<std::uint64_t> m_tileOffset;
    std::vector<std::uint32_t> m_tileStored;
    std::vector<std::uint32_t> m_nodeMip;
    std::vector<Tile> m_tiles;
    std::vector<std::uint32_t> m_slotOwner; // slot -> node (0xFFFFFFFF = free)
    mutable std::vector<std::uint32_t> m_dirty;
    std::uint64_t m_frame = 1;
    std::uint32_t m_generation = 0;
    std::uint32_t m_residentCount = 0;
    std::uint64_t m_evictions = 0;
};

} // namespace cytexyr
