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
        if (!m_textures[i].alive) {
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
    if (t.pendingMip != 0xFFFFFFFFu) {
        m_pendingBytes -= t.mipBytes[t.pendingMip];
    }
    t = Texture{};
}

void MipStreamer::setDesiredMip(StreamHandle h, float desiredMip, float priority) {
    if (h >= m_textures.size() || !m_textures[h].alive) {
        return;
    }
    Texture& t = m_textures[h];
    const float clamped = std::max(0.0f, desiredMip);
    t.desired = std::min(t.tailFirst, static_cast<std::uint32_t>(std::floor(clamped)));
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

void MipStreamer::update(std::vector<MipLoadRequest>& loads, std::vector<MipEviction>& evictions) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::MipStreamer::update");
    loads.clear();
    evictions.clear();
    // 1. Drop detail that is no longer wanted.
    for (StreamHandle h = 0; h < m_textures.size(); ++h) {
        Texture& t = m_textures[h];
        while (t.alive && t.residentFirst < t.desired) {
            evictFinest(h, evictions);
        }
    }
    // 2. Candidates for one more level of detail.
    std::vector<StreamHandle> candidates;
    for (StreamHandle h = 0; h < m_textures.size(); ++h) {
        const Texture& t = m_textures[h];
        if (t.alive && t.pendingMip == 0xFFFFFFFFu && t.residentFirst > t.desired) {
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
        // Make room by evicting finer mips of strictly lower-priority textures.
        while (m_residentBytes + m_pendingBytes + need > m_config.budgetBytes) {
            StreamHandle victim = kInvalidStreamHandle;
            for (StreamHandle v = 0; v < m_textures.size(); ++v) {
                const Texture& tv = m_textures[v];
                if (v == h || !tv.alive || tv.residentFirst >= tv.tailFirst || tv.priority >= t.priority) {
                    continue;
                }
                if (victim == kInvalidStreamHandle) {
                    victim = v;
                    continue;
                }
                const Texture& best = m_textures[victim];
                if (tv.priority < best.priority ||
                    (tv.priority == best.priority && tv.residentFirst < best.residentFirst)) {
                    victim = v;
                }
            }
            if (victim == kInvalidStreamHandle) {
                break;
            }
            evictFinest(victim, evictions);
        }
        if (m_residentBytes + m_pendingBytes + need > m_config.budgetBytes) {
            continue;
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
    if (h >= m_textures.size() || !m_textures[h].alive || m_textures[h].pendingMip != mip) {
        return;
    }
    Texture& t = m_textures[h];
    m_pendingBytes -= t.mipBytes[mip];
    t.pendingMip = 0xFFFFFFFFu;
    if (mip + 1 == t.residentFirst) {
        t.residentFirst = mip;
        m_residentBytes += t.mipBytes[mip];
    }
}

void MipStreamer::onMipLoadFailed(StreamHandle h, std::uint32_t mip) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::MipStreamer::onMipLoadFailed");
    if (h >= m_textures.size() || !m_textures[h].alive || m_textures[h].pendingMip != mip) {
        return;
    }
    m_pendingBytes -= m_textures[h].mipBytes[mip];
    m_textures[h].pendingMip = 0xFFFFFFFFu;
}

std::uint32_t MipStreamer::residentFirstMip(StreamHandle h) const noexcept {
    return h < m_textures.size() && m_textures[h].alive ? m_textures[h].residentFirst : 0u;
}

bool MipStreamer::isLoadPending(StreamHandle h) const noexcept {
    return h < m_textures.size() && m_textures[h].alive && m_textures[h].pendingMip != 0xFFFFFFFFu;
}

} // namespace cytexyr
