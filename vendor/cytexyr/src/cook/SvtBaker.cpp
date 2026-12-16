#include "cytexyr/cook/SvtBaker.h"
#include "detail/Trace.h"

#include <algorithm>
#include <cstring>
#include <string>

namespace cytexyr {

std::uint32_t svtTiledMipCount(std::uint32_t width, std::uint32_t height, std::uint32_t mipCount,
                               std::uint32_t tileSize) noexcept {
    std::uint32_t count = 0;
    while (count < mipCount && std::max(mipExtent(width, count), mipExtent(height, count)) > tileSize) {
        ++count;
    }
    return count;
}

Status bakeSvtTiles(const Image& chain, PixelFormat format, const SvtBakeSettings& settings, CytexSvtPayload& out) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::bakeSvtTiles");
    if (chain.format() != PixelFormat::rgba32Float) {
        return Status(StatusCode::invalidArgument, "bakeSvtTiles expects the rgba32Float mip chain");
    }
    if (chain.dimension() == TextureDimension::texture3D) {
        return Status(StatusCode::unsupported, "SVT is not supported for 3D textures");
    }
    const std::uint32_t t = settings.tileSize;
    const std::uint32_t b = settings.border;
    if ((t != 128 && t != 256) || (b != 4 && b != 8)) {
        return Status(StatusCode::invalidArgument, "SVT tile size must be 128 or 256, border 4 or 8");
    }
    const PixelFormatInfo& info = pixelFormatInfo(format);
    if (t % info.blockWidth != 0 || b % info.blockWidth != 0 || t % info.blockHeight != 0 || b % info.blockHeight != 0) {
        return Status(StatusCode::unsupported, std::string("tile / border not aligned to the blocks of ") + pixelFormatName(format));
    }
    const std::uint32_t tiled = svtTiledMipCount(chain.width(), chain.height(), chain.mipLevels(), t);
    const std::uint32_t payload = t + 2 * b;

    struct Job {
        std::uint16_t layer, mip, x, y;
    };
    std::vector<Job> jobs;
    for (std::uint32_t layer = 0; layer < chain.layers(); ++layer) {
        for (std::uint32_t m = 0; m < tiled; ++m) {
            const Extent3D e = chain.mipExtent(m);
            const std::uint32_t tx = (e.width + t - 1) / t;
            const std::uint32_t ty = (e.height + t - 1) / t;
            for (std::uint32_t y = 0; y < ty; ++y) {
                for (std::uint32_t x = 0; x < tx; ++x) {
                    jobs.push_back({static_cast<std::uint16_t>(layer), static_cast<std::uint16_t>(m),
                                    static_cast<std::uint16_t>(x), static_cast<std::uint16_t>(y)});
                }
            }
        }
    }
    CytexSvtPayload result;
    result.tileSize = t;
    result.border = b;
    result.tiledMipCount = tiled;
    result.tiles.resize(jobs.size());
    std::vector<Status> statuses(jobs.size());
    BlockEncodeSettings perTile = settings.encode;
    perTile.jobs = nullptr; // parallelism is across tiles
    const auto encodeOne = [&](std::uint32_t i) {
        const Job& j = jobs[i];
        const Extent3D e = chain.mipExtent(j.mip);
        const float* src = chain.pixelsF(j.layer, j.mip);
        std::vector<float> texels(static_cast<std::size_t>(payload) * payload * 4);
        const long long ox = static_cast<long long>(j.x) * t - b;
        const long long oy = static_cast<long long>(j.y) * t - b;
        const auto mapCoord = [&](long long v, std::uint32_t size) {
            if (settings.wrapBorders) {
                const long long n = static_cast<long long>(size);
                return static_cast<std::uint32_t>(((v % n) + n) % n);
            }
            return static_cast<std::uint32_t>(std::clamp<long long>(v, 0, static_cast<long long>(size) - 1));
        };
        for (std::uint32_t py = 0; py < payload; ++py) {
            const std::uint32_t sy = mapCoord(oy + py, e.height);
            for (std::uint32_t px = 0; px < payload; ++px) {
                const std::uint32_t sx = mapCoord(ox + px, e.width);
                std::memcpy(texels.data() + (static_cast<std::size_t>(py) * payload + px) * 4,
                            src + (static_cast<std::size_t>(sy) * e.width + sx) * 4, 16);
            }
        }
        CytexSvtTileData& tile = result.tiles[i];
        tile.layer = j.layer;
        tile.mip = j.mip;
        tile.tileX = j.x;
        tile.tileY = j.y;
        if (isCompressedFormat(format)) {
            statuses[i] = encodeSurface(texels.data(), payload, payload, format, perTile, tile.bytes);
        } else {
            ImageDesc d;
            d.format = PixelFormat::rgba32Float;
            d.width = payload;
            d.height = payload;
            d.colorSpace = chain.colorSpace();
            Image f(d);
            std::memcpy(f.pixelsF(), texels.data(), texels.size() * sizeof(float));
            Image converted;
            statuses[i] = convertImageFormat(f, format, converted);
            if (statuses[i].ok()) {
                const auto bytes = converted.data();
                tile.bytes.assign(bytes.begin(), bytes.end());
            }
        }
    };
    IJobSystem& js = settings.encode.jobs != nullptr ? *settings.encode.jobs : serialJobSystem();
    js.parallelFor(static_cast<std::uint32_t>(jobs.size()), encodeOne);
    for (const Status& s : statuses) {
        CYTEXYR_RETURN_IF_ERROR(s);
    }
    out = std::move(result);
    return Status::success();
}

} // namespace cytexyr
