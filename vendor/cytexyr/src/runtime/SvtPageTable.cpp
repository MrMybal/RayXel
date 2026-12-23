#include "cytexyr/runtime/SvtPageTable.h"
#include "detail/Trace.h"

#include <algorithm>
#include <atomic>
#include <cmath>

namespace cytexyr {

namespace {
constexpr std::uint32_t kNone = 0xFFFFFFFFu;

/// Never 0, which means "not checked" in a request.
std::uint32_t nextGeneration() noexcept {
    static std::atomic<std::uint32_t> last{0};
    std::uint32_t g = 0;
    while (g == 0) {
        g = last.fetch_add(1, std::memory_order_relaxed) + 1;
    }
    return g;
}
} // namespace

Status SvtPageTable::init(const TextureAsset& asset, const SvtPageTableConfig& config) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::SvtPageTable::init");
    if (!asset.isSvt() || asset.svtTiledMipCount() == 0) {
        return Status(StatusCode::invalidArgument, "asset has no SVT tiles");
    }
    if (config.physicalTilesX == 0 || config.physicalTilesY == 0 || config.physicalTilesX > 4096 ||
        config.physicalTilesY > 4096 || config.layer >= asset.layers) {
        return Status(StatusCode::invalidArgument, "invalid SVT physical cache configuration");
    }
    if (asset.svtTiledMipCount() > CYTEXYR_SVT_MAX_MIPS) {
        return Status(StatusCode::unsupported, "too many tiled mips");
    }
    *this = SvtPageTable{};
    m_config = config;
    m_generation = nextGeneration();
    const std::uint32_t tiled = asset.svtTiledMipCount();
    const std::uint32_t t = asset.svtTileSize;
    std::uint32_t offset = 0;
    m_mipInfos.resize(tiled);
    for (std::uint32_t m = 0; m < tiled; ++m) {
        gpu::GpuSvtMipInfo& mi = m_mipInfos[m];
        mi.mipWidth = mipExtent(asset.width, m);
        mi.tilesX = gpu::svtTileCount(mi.mipWidth, t);
        mi.tilesY = gpu::svtTileCount(mipExtent(asset.height, m), t);
        mi.entryOffset = offset;
        offset += mi.tilesX * mi.tilesY;
    }
    m_entries.assign(offset, gpu::svtPackPageEntry(0, 0, 0, 0));
    m_tiles.assign(offset, Tile{});
    m_tileIndex.assign(offset, kNone);
    m_tileOffset.assign(offset, 0);
    m_tileStored.assign(offset, 0);
    m_nodeMip.assign(offset, 0);
    for (std::uint32_t m = 0; m < tiled; ++m) {
        for (std::uint32_t n = 0; n < m_mipInfos[m].tilesX * m_mipInfos[m].tilesY; ++n) {
            m_nodeMip[m_mipInfos[m].entryOffset + n] = m;
        }
    }
    for (std::uint32_t i = 0; i < asset.tiles.size(); ++i) {
        const CytexSvtTileEntry& e = asset.tiles[i];
        if (e.layer != config.layer || e.mip >= tiled) {
            continue;
        }
        const gpu::GpuSvtMipInfo& mi = m_mipInfos[e.mip];
        if (e.tileX >= mi.tilesX || e.tileY >= mi.tilesY) {
            return Status(StatusCode::corruptData, "SVT tile outside its mip grid");
        }
        const std::uint32_t node = tileNode(e.mip, e.tileX, e.tileY);
        m_tileIndex[node] = i;
        m_tileOffset[node] = e.offset;
        m_tileStored[node] = e.storedSize;
    }
    for (std::uint32_t node = 0; node < offset; ++node) {
        if (m_tileIndex[node] == kNone) {
            return Status(StatusCode::corruptData, "SVT tile set is incomplete");
        }
    }
    m_slotOwner.assign(static_cast<std::size_t>(config.physicalTilesX) * config.physicalTilesY, kNone);
    gpu::GpuSvtTextureDesc& desc = m_descStorage[0];

    desc.virtualWidth = asset.width;
    desc.virtualHeight = asset.height;
    desc.mipCount = asset.mipCount;
    desc.tiledMipCount = tiled;
    desc.tileSize = t;
    desc.borderSize = asset.svtBorder;
    desc.tilePayloadSize = asset.svtTilePayloadSize();
    desc.pageEntryCount = offset;
    desc.physicalTilesX = config.physicalTilesX;
    desc.physicalTilesY = config.physicalTilesY;
    desc.physicalWidth = config.physicalTilesX * desc.tilePayloadSize;
    desc.physicalHeight = config.physicalTilesY * desc.tilePayloadSize;
    desc.invPhysicalWidth = 1.0f / static_cast<float>(desc.physicalWidth);
    desc.invPhysicalHeight = 1.0f / static_cast<float>(desc.physicalHeight);
    desc.tailWidth = mipExtent(asset.width, tiled);
    desc.tailHeight = mipExtent(asset.height, tiled);
    rebuildEntries(); // every entry starts pointing at the resident mip tail
    return Status::success();
}

void SvtPageTable::wantTile(std::uint32_t mip, std::uint32_t x, std::uint32_t y) {
    if (mip >= m_mipInfos.size()) {
        return;
    }
    for (std::uint32_t m = mip; m < m_mipInfos.size(); ++m) {
        // Clamped at every mip, not only at the first. A mip of an odd number of pixels is rounded
        // down while its tile count is rounded up: for a texture of 2*k*tileSize + 1 pixels (257,
        // 513, 1025...), the last tile of a mip has no tile of its own in the next, and x >> 1
        // would name one past the row (another tile's node, or past the table on the last row).
        x = std::min(x, m_mipInfos[m].tilesX - 1);
        y = std::min(y, m_mipInfos[m].tilesY - 1);
        Tile& t = m_tiles[tileNode(m, x, y)];
        t.lastWanted = m_frame;
        x >>= 1;
        y >>= 1;
    }
}

void SvtPageTable::requestTile(std::uint32_t mip, std::uint32_t tileX, std::uint32_t tileY) {
    if (mip >= m_mipInfos.size() || tileX >= m_mipInfos[mip].tilesX || tileY >= m_mipInfos[mip].tilesY) {
        return;
    }
    wantTile(mip, tileX, tileY);
    ensureEntries();
    const std::uint32_t entry = m_entries[tileNode(mip, tileX, tileY)];
    if (gpu::svtPageEntryResident(entry) != 0u) {
        const std::uint32_t slot = gpu::svtPageEntrySlotY(entry) * m_config.physicalTilesX + gpu::svtPageEntrySlotX(entry);
        const std::uint32_t owner = m_slotOwner[slot];
        if (owner != kNone) {
            m_tiles[owner].lastUsed = m_frame;
        }
    }
}

void SvtPageTable::addFeedback(std::span<const std::uint32_t> words) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::SvtPageTable::addFeedback");
    for (std::uint32_t w : words) {
        if (w == CYTEXYR_SVT_FEEDBACK_EMPTY || gpu::svtFeedbackTextureSlot(w) != (m_config.textureSlot & 0xFu)) {
            continue;
        }
        requestTile(gpu::svtFeedbackMip(w), gpu::svtFeedbackTileX(w), gpu::svtFeedbackTileY(w));
    }
}

void SvtPageTable::addFeedback(std::span<const gpu::GpuSvtFeedbackEntry> entries) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::SvtPageTable::addFeedback");
    for (const gpu::GpuSvtFeedbackEntry& e : entries) {
        if (e.textureId != m_config.textureSlot) {
            continue;
        }
        requestTile(e.mipLevel, e.tileX, e.tileY);
    }
}

void SvtPageTable::update(std::vector<SvtTileRequest>& requests) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::SvtPageTable::update");
    requests.clear();
    // Wanted, absent tiles of this frame, coarsest mip first, then row-major.
    for (std::uint32_t m = static_cast<std::uint32_t>(m_mipInfos.size()); m-- > 0;) {
        const gpu::GpuSvtMipInfo& mi = m_mipInfos[m];
        for (std::uint32_t y = 0; y < mi.tilesY; ++y) {
            for (std::uint32_t x = 0; x < mi.tilesX; ++x) {
                if (requests.size() >= m_config.maxRequestsPerUpdate) {
                    return;
                }
                const std::uint32_t node = tileNode(m, x, y);
                Tile& t = m_tiles[node];
                if (t.state != TileState::absent || t.lastWanted != m_frame) {
                    continue;
                }
                // Free slot first, else least recently used slot not used this frame.
                std::uint32_t slot = kNone;
                for (std::uint32_t s = 0; s < m_slotOwner.size(); ++s) {
                    if (m_slotOwner[s] == kNone) {
                        slot = s;
                        break;
                    }
                }
                if (slot == kNone) {
                    std::uint64_t oldest = m_frame;
                    for (std::uint32_t s = 0; s < m_slotOwner.size(); ++s) {
                        const Tile& owner = m_tiles[m_slotOwner[s]];
                        if (owner.state == TileState::resident && owner.lastUsed < oldest &&
                            owner.lastWanted < m_frame) {
                            oldest = owner.lastUsed;
                            slot = s;
                        }
                    }
                    if (slot == kNone) {
                        return; // cache full of tiles needed this frame
                    }
                    Tile& victim = m_tiles[m_slotOwner[slot]];
                    victim.state = TileState::absent;
                    victim.slot = kNone;
                    --m_residentCount;
                    ++m_evictions;
                    m_slotOwner[slot] = kNone;
                    m_entriesStale = true;
                }
                t.state = TileState::pending;
                t.slot = slot;
                m_slotOwner[slot] = node;
                SvtTileRequest r;
                r.tileIndex = m_tileIndex[node];
                r.mip = m;
                r.tileX = x;
                r.tileY = y;
                r.slotX = slot % m_config.physicalTilesX;
                r.slotY = slot / m_config.physicalTilesX;
                r.offset = m_tileOffset[node];
                r.storedSize = m_tileStored[node];
                r.generation = m_generation;
                requests.push_back(r);
                CYTEXYR_TRACE_ADD(tileRequests, 1);
            }
        }
    }
}

SvtPageTable::Tile* SvtPageTable::pendingTile(const SvtTileRequest& r) noexcept {
    if ((r.generation != 0 && r.generation != m_generation) || r.mip >= m_mipInfos.size() ||
        r.tileX >= m_mipInfos[r.mip].tilesX || r.tileY >= m_mipInfos[r.mip].tilesY) {
        return nullptr;
    }
    Tile& t = m_tiles[tileNode(r.mip, r.tileX, r.tileY)];
    return t.state == TileState::pending ? &t : nullptr;
}

void SvtPageTable::onTileLoaded(const SvtTileRequest& r) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::SvtPageTable::onTileLoaded");
    Tile* t = pendingTile(r);
    if (t == nullptr) {
        return;
    }
    t->state = TileState::resident;
    t->lastUsed = m_frame;
    ++m_residentCount;
    m_entriesStale = true;
}

void SvtPageTable::onTileLoadFailed(const SvtTileRequest& r) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::SvtPageTable::onTileLoadFailed");
    Tile* t = pendingTile(r);
    if (t == nullptr) {
        return;
    }
    m_slotOwner[t->slot] = kNone;
    t->state = TileState::absent;
    t->slot = kNone;
}

void SvtPageTable::ensureEntries() const noexcept {
    if (m_entriesStale) {
        rebuildEntries();
    }
}

void SvtPageTable::rebuildEntries() const noexcept {
    CYTEXYR_TRACE_SCOPE("CyTexyr::SvtPageTable::rebuildEntries");
    m_entriesStale = false;
    const std::uint32_t tiled = static_cast<std::uint32_t>(m_mipInfos.size());
    for (std::uint32_t m = tiled; m-- > 0;) {
        const gpu::GpuSvtMipInfo& mi = m_mipInfos[m];
        for (std::uint32_t y = 0; y < mi.tilesY; ++y) {
            for (std::uint32_t x = 0; x < mi.tilesX; ++x) {
                const std::uint32_t node = tileNode(m, x, y);
                const Tile& t = m_tiles[node];
                std::uint32_t entry = 0;
                if (t.state == TileState::resident) {
                    entry = gpu::svtPackPageEntry(t.slot % m_config.physicalTilesX, t.slot / m_config.physicalTilesX, m, 1);
                } else if (m + 1 < tiled) {
                    // The parent tile, clamped to the grid of its mip (see wantTile).
                    const gpu::GpuSvtMipInfo& up = m_mipInfos[m + 1];
                    entry = m_entries[tileNode(m + 1, std::min(x >> 1, up.tilesX - 1), std::min(y >> 1, up.tilesY - 1))];
                } else {
                    entry = gpu::svtPackPageEntry(0, 0, tiled, 0); // fall back to the mip tail
                }
                if (m_entries[node] != entry) {
                    m_entries[node] = entry;
                    m_dirty.push_back(node);
                }
            }
        }
    }
}

bool SvtPageTable::isResident(std::uint32_t mip, std::uint32_t x, std::uint32_t y) const noexcept {
    if (mip >= m_mipInfos.size() || x >= m_mipInfos[mip].tilesX || y >= m_mipInfos[mip].tilesY) {
        return false;
    }
    return m_tiles[tileNode(mip, x, y)].state == TileState::resident;
}

void SvtPageTable::takeDirtyEntries(std::vector<std::uint32_t>& out) {
    ensureEntries();
    std::sort(m_dirty.begin(), m_dirty.end());
    m_dirty.erase(std::unique(m_dirty.begin(), m_dirty.end()), m_dirty.end());
    out = std::move(m_dirty);
    m_dirty.clear();
}

SvtPageTable::Translation SvtPageTable::translate(float u, float v, std::uint32_t mip) const noexcept {
    const gpu::GpuSvtTextureDesc& desc = m_descStorage[0];
    Translation r;
    r.mappedMip = mip;
    if (mip >= desc.tiledMipCount) {
        return r;
    }
    const auto sat = [](float x) { return std::clamp(x, 0.0f, 1.0f); };
    const gpu::GpuSvtMipInfo& mi = m_mipInfos[mip];
    const float mipW = static_cast<float>(std::max(desc.virtualWidth >> mip, 1u));
    const float mipH = static_cast<float>(std::max(desc.virtualHeight >> mip, 1u));
    const float ts = static_cast<float>(desc.tileSize);
    const std::uint32_t tx = std::min(static_cast<std::uint32_t>(sat(u) * mipW / ts), mi.tilesX - 1);
    const std::uint32_t ty = std::min(static_cast<std::uint32_t>(sat(v) * mipH / ts), mi.tilesY - 1);
    ensureEntries();
    const std::uint32_t entry = m_entries[mi.entryOffset + ty * mi.tilesX + tx];
    if (gpu::svtPageEntryResident(entry) == 0u) {
        return r;
    }
    const std::uint32_t held = gpu::svtPageEntryMip(entry);
    const float heldW = static_cast<float>(std::max(desc.virtualWidth >> held, 1u));
    const float heldH = static_cast<float>(std::max(desc.virtualHeight >> held, 1u));
    // The tile the entry names is the ancestor of (tx, ty), which is not always the one under the UV:
    // a mip of odd size is rounded down, so the UV can fall up to one texel before its ancestor. From
    // the origin of the ancestor that is a texel of the border, which holds the right value.
    const std::uint32_t heldX = std::min(tx >> (held - mip), m_mipInfos[held].tilesX - 1);
    const std::uint32_t heldY = std::min(ty >> (held - mip), m_mipInfos[held].tilesY - 1);
    const float inX = sat(u) * heldW - static_cast<float>(heldX) * ts;
    const float inY = sat(v) * heldH - static_cast<float>(heldY) * ts;
    const float payload = static_cast<float>(desc.tilePayloadSize);
    const float border = static_cast<float>(desc.borderSize);
    const float px = static_cast<float>(gpu::svtPageEntrySlotX(entry)) * payload + border + inX;
    const float py = static_cast<float>(gpu::svtPageEntrySlotY(entry)) * payload + border + inY;
    r.physicalU = px * desc.invPhysicalWidth;
    r.physicalV = py * desc.invPhysicalHeight;
    r.mappedMip = held;
    r.mapped = true;
    return r;
}

float SvtPageTable::computeMipLevel(float dUdx, float dVdx, float dUdy, float dVdy) const noexcept {
    const gpu::GpuSvtTextureDesc& desc = m_descStorage[0];
    const float w = static_cast<float>(desc.virtualWidth);
    const float h = static_cast<float>(desc.virtualHeight);
    const float dxu = dUdx * w;
    const float dxv = dVdx * h;
    const float dyu = dUdy * w;
    const float dyv = dVdy * h;
    const float rho2 = std::max(dxu * dxu + dxv * dxv, dyu * dyu + dyv * dyv);
    return std::max(0.0f, 0.5f * std::log2(std::max(rho2, 1e-12f)));
}

} // namespace cytexyr
