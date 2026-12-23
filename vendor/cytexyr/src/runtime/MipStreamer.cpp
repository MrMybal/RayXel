#include "cytexyr/runtime/MipStreamer.h"
#include "detail/Trace.h"

#include <algorithm>
#include <cmath>

namespace cytexyr {

MipStreamer::MipStreamer(const MipStreamerConfig& config) : m_config(config) {}

StreamHandle MipStreamer::addTexture(const TextureAsset& asset) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::MipStreamer::addTexture");
    Texture t;
    t.alive = true;
    t.mipCount = asset.mipCount;
    t.tailFirst = std::min(asset.mipTailFirstLevel, asset.mipCount);
    t.residentFirst = t.tailFirst;
    t.desired = t.tailFirst;
    t.kept = t.tailFirst;
    t.mipBytes.assign(asset.mipCount, 0);
    t.ranges.resize(asset.mipCount);
    for (std::uint32_t m = 0; m < asset.mipCount; ++m) {
        for (std::uint32_t layer = 0; layer < asset.layers; ++layer) {
            const CytexMipEntry& e = asset.mipEntry(layer, m);
            t.mipBytes[m] += e.rawSize;
            t.ranges[m].push_back(MipByteRange{layer, e.offset, e.storedSize});
        }
    }
    for (std::uint32_t m = t.tailFirst; m < t.mipCount; ++m) {
        m_residentBytes += t.mipBytes[m]; // tail: resident immediately
    }
    for (std::size_t i = 0; i < m_textures.size(); ++i) {
        // A slot whose last read is still running stays unused until it is reported: its end could
        // not be told from the end of a read of the new texture.
        if (!m_textures[i].alive && m_textures[i].pendingMip == kNoMip) {
            m_textures[i] = std::move(t);
            return static_cast<StreamHandle>(i);
        }
    }
    m_textures.push_back(std::move(t));
    return static_cast<StreamHandle>(m_textures.size() - 1);
}

void MipStreamer::removeTexture(StreamHandle h) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::MipStreamer::removeTexture");
    if (h >= m_textures.size() || !m_textures[h].alive) {
        return;
    }
    Texture& t = m_textures[h];
    for (std::uint32_t m = t.residentFirst; m < t.mipCount; ++m) {
        m_residentBytes -= t.mipBytes[m];
    }
    const std::uint32_t pending = t.pendingMip;
    if (pending != kNoMip) {
        m_pendingBytes -= t.mipBytes[pending];
    }
    t = Texture{};
    t.pendingMip = pending; // see addTexture()
}

void MipStreamer::setDesiredMip(StreamHandle h, float desiredMip, float priority) {
    if (h >= m_textures.size() || !m_textures[h].alive) {
        return;
    }
    Texture& t = m_textures[h];
    const float lod = desiredMip > 0.0f ? std::min(desiredMip, static_cast<float>(t.tailFirst)) : 0.0f; // NaN: 0
    t.desired = static_cast<std::uint32_t>(lod);
    const bool integral = lod == std::floor(lod);
    t.kept = integral ? t.desired : static_cast<std::uint32_t>(std::max(0.0f, lod - std::max(0.0f, m_config.releaseMargin)));
    t.priority = priority;
}

float MipStreamer::computeDesiredMip(std::uint32_t texWidth, std::uint32_t texHeight, float screenWidth,
                                     float screenHeight) noexcept {
    const float sw = std::max(screenWidth, 1e-3f);
    const float sh = std::max(screenHeight, 1e-3f);
    const float ratio = std::max(static_cast<float>(texWidth) / sw, static_cast<float>(texHeight) / sh);
    return ratio <= 1.0f ? 0.0f : std::log2(ratio);
}

void MipStreamer::evictFinest(StreamHandle h, std::vector<MipEviction>& evictions) {
    Texture& t = m_textures[h];
    evictions.push_back(MipEviction{h, t.residentFirst, t.mipBytes[t.residentFirst]});
    m_residentBytes -= t.mipBytes[t.residentFirst];
    ++t.residentFirst;
}

StreamHandle MipStreamer::findVictim(StreamHandle forTexture) const noexcept {
    StreamHandle victim = kInvalidStreamHandle;
    bool victimUnwanted = false;
    for (StreamHandle v = 0; v < m_textures.size(); ++v) {
        const Texture& tv = m_textures[v];
        if (v == forTexture || !tv.alive || tv.residentFirst >= tv.tailFirst) {
            continue;
        }
        const bool unwanted = tv.residentFirst < tv.desired;
        if (!unwanted && (forTexture == kInvalidStreamHandle || tv.priority >= m_textures[forTexture].priority)) {
            continue;
        }
        if (victim != kInvalidStreamHandle) {
            const Texture& best = m_textures[victim];
            const bool better = unwanted != victimUnwanted      ? unwanted
                                : tv.priority != best.priority ? tv.priority < best.priority
                                                               : tv.residentFirst < best.residentFirst;
            if (!better) {
                continue;
            }
        }
        victim = v;
        victimUnwanted = unwanted;
    }
    return victim;
}

void MipStreamer::update(std::vector<MipLoadRequest>& loads, std::vector<MipEviction>& evictions) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::MipStreamer::update");
    loads.clear();
    evictions.clear();
    // 1. Drop detail that is no longer wanted, and what the margin keeps when over the budget.
    for (StreamHandle h = 0; h < m_textures.size(); ++h) {
        Texture& t = m_textures[h];
        while (t.alive && t.residentFirst < t.kept) {
            evictFinest(h, evictions);
        }
    }
    while (m_residentBytes + m_pendingBytes > m_config.budgetBytes) {
        const StreamHandle victim = findVictim(kInvalidStreamHandle);
        if (victim == kInvalidStreamHandle) {
            break;
        }
        evictFinest(victim, evictions);
    }
    // 2. Candidates for one more level of detail.
    std::vector<StreamHandle> candidates;
    for (StreamHandle h = 0; h < m_textures.size(); ++h) {
        const Texture& t = m_textures[h];
        if (t.alive && t.pendingMip == kNoMip && t.residentFirst > t.desired) {
            candidates.push_back(h);
        }
    }
    std::sort(candidates.begin(), candidates.end(), [&](StreamHandle a, StreamHandle b) {
        const Texture& ta = m_textures[a];
        const Texture& tb = m_textures[b];
        if (ta.priority != tb.priority) {
            return ta.priority > tb.priority;
        }
        const std::uint32_t ga = ta.residentFirst - ta.desired;
        const std::uint32_t gb = tb.residentFirst - tb.desired;
        if (ga != gb) {
            return ga > gb;
        }
        return a < b;
    });
    for (StreamHandle h : candidates) {
        if (loads.size() >= m_config.maxLoadsPerUpdate) {
            break;
        }
        Texture& t = m_textures[h];
        const std::uint32_t next = t.residentFirst - 1;
        const std::uint64_t need = t.mipBytes[next];
        // Make room with the mips that only the margin keeps, then with the finer mips of strictly
        // lower-priority textures, but only when that is enough: detail evicted for a load that does not happen would be loaded back at the
        // next update, and evicted again.
        std::uint64_t reclaimable = 0;
        if (m_residentBytes + m_pendingBytes + need > m_config.budgetBytes) {
            for (StreamHandle v = 0; v < m_textures.size(); ++v) {
                const Texture& tv = m_textures[v];
                if (v == h || !tv.alive) {
                    continue;
                }
                const std::uint32_t end = tv.priority < t.priority ? tv.tailFirst : tv.desired;
                for (std::uint32_t m = tv.residentFirst; m < end; ++m) {
                    reclaimable += tv.mipBytes[m];
                }
            }
        }
        if (m_residentBytes + m_pendingBytes + need > m_config.budgetBytes + reclaimable) {
            continue;
        }
        while (m_residentBytes + m_pendingBytes + need > m_config.budgetBytes) {
            evictFinest(findVictim(h), evictions);
        }
        t.pendingMip = next;
        m_pendingBytes += need;
        loads.push_back(MipLoadRequest{h, next, need, t.ranges[next]});
    }
    CYTEXYR_TRACE_ADD(mipRequests, loads.size());
    CYTEXYR_TRACE_VALUE(residentBytes, m_residentBytes);
}

void MipStreamer::onMipLoaded(StreamHandle h, std::uint32_t mip) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::MipStreamer::onMipLoaded");
    if (h >= m_textures.size() || mip == kNoMip || m_textures[h].pendingMip != mip) {
        return;
    }
    Texture& t = m_textures[h];
    t.pendingMip = kNoMip;
    if (!t.alive) {
        return; // removed meanwhile: its handle can serve again
    }
    m_pendingBytes -= t.mipBytes[mip];
    if (mip + 1 == t.residentFirst) {
        t.residentFirst = mip;
        m_residentBytes += t.mipBytes[mip];
    }
}

void MipStreamer::onMipLoadFailed(StreamHandle h, std::uint32_t mip) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::MipStreamer::onMipLoadFailed");
    if (h >= m_textures.size() || mip == kNoMip || m_textures[h].pendingMip != mip) {
        return;
    }
    Texture& t = m_textures[h];
    t.pendingMip = kNoMip;
    if (t.alive) {
        m_pendingBytes -= t.mipBytes[mip];
    }
}

std::uint32_t MipStreamer::residentFirstMip(StreamHandle h) const noexcept {
    return h < m_textures.size() && m_textures[h].alive ? m_textures[h].residentFirst : 0u;
}

bool MipStreamer::isLoadPending(StreamHandle h) const noexcept {
    return h < m_textures.size() && m_textures[h].alive && m_textures[h].pendingMip != kNoMip;
}

} // namespace cytexyr
