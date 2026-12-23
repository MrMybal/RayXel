// Copyright (c) 2026 CyNCC Contributors
// SPDX-License-Identifier: MIT
//
// Files of CpuNccSession: the weights with the scene box and the configuration they were learned with.
//
//   offset 0   char[8] "CYNCC\0\r\n"
//          8   u32 format version
//         12   u32 number of configuration fields (n)
//         16   u64 byte size of the network
//         24   u64[n] configuration, one little-endian word per field, in the order of eachField()
//      24+8n   u32 CRC32 of all bytes before, u32 zero
//      32+8n   the network as a .cynnl image, which has checksums of its own
//
// A field that is added, removed or moved in eachField() needs a new format version.

#include "cyncc/core/cpu_session.hpp"

#include "cynnl/core/serializer.hpp"

#include <atomic>
#include <bit>
#include <chrono>
#include <cstring>
#include <exception>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>

namespace cyncc {

namespace {

constexpr char kMagic[8] = {'C', 'Y', 'N', 'C', 'C', '\0', '\r', '\n'};
constexpr uint32_t kFormatVersion = 1u;
constexpr size_t kFixedBytes = 24u;
constexpr uint64_t kMaxFileBytes = cynnl::kCynnlMaxFileSize + 4096u;

static_assert(std::endian::native == std::endian::little, "CyNCC files are written as they are in memory");

template <typename Config, typename Fn>
void eachField(Config& c, Fn&& f) {
    f(c.preset);
    f(c.space.aabbMin.x), f(c.space.aabbMin.y), f(c.space.aabbMin.z);
    f(c.space.aabbMax.x), f(c.space.aabbMax.y), f(c.space.aabbMax.z);
    f(c.space.maxCausticIrradiance), f(c.space.irradianceFloor), f(c.space.flags), f(c.space.causticScale);
    f(c.density.fineTableSize), f(c.density.coarseTableSize), f(c.density.fineCellSize), f(c.density.minFinePhotons);
    f(c.density.maxIrradianceClamp), f(c.density.maxTrainSamples), f(c.density.targetNegativeSamples);
    f(c.density.boundaryNegativesPerCell), f(c.density.negativeTargetFloor);
    f(c.hashLevels), f(c.hashFeaturesPerLevel), f(c.hashBaseResolution), f(c.hashPerLevelScale), f(c.log2HashmapSize);
    f(c.useSphericalHarmonicsNormal);
    f(c.hiddenLayers), f(c.hiddenWidth), f(c.hiddenActivation), f(c.outputActivation);
    f(c.softplusBeta), f(c.safeExpMaxLog), f(c.outputLayerInitScale);
    f(c.lossType), f(c.lossEpsilon), f(c.learningRate), f(c.encodingLearningRate), f(c.weightDecay);
    f(c.adamBeta1), f(c.adamBeta2), f(c.useEma), f(c.emaDecay), f(c.emaBiasCorrectedWarmup);
    f(c.trainBatchSize), f(c.trainStepsPerFrame), f(c.seed);
}

template <typename T>
uint64_t toWord(T v) noexcept {
    if constexpr (std::is_same_v<T, float>) {
        return std::bit_cast<uint32_t>(v);
    } else {
        return static_cast<uint64_t>(v);
    }
}

template <typename T>
T fromWord(uint64_t word) noexcept {
    if constexpr (std::is_same_v<T, float>) {
        return std::bit_cast<float>(static_cast<uint32_t>(word));
    } else {
        return static_cast<T>(word);
    }
}

uint32_t fieldCount() {
    uint32_t n = 0u;
    const NccConfig cfg{};
    eachField(cfg, [&](const auto&) { ++n; });
    return n;
}

uint32_t crc32(std::span<const uint8_t> bytes) noexcept {
    uint32_t crc = 0xFFFFFFFFu;
    for (const uint8_t b : bytes) {
        crc ^= b;
        for (int bit = 0; bit < 8; ++bit) {
            crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
        }
    }
    return ~crc;
}

std::string printable(const std::filesystem::path& path) {
    const std::u8string text = path.u8string();
    return {text.begin(), text.end()};
}

template <typename T>
void append(std::vector<uint8_t>& out, const T& v) {
    const size_t at = out.size();
    out.resize(at + sizeof(T));
    std::memcpy(out.data() + at, &v, sizeof(T));
}

template <typename T>
T readAt(std::span<const uint8_t> bytes, size_t at) noexcept {
    T v{};
    std::memcpy(&v, bytes.data() + at, sizeof(T));
    return v;
}

// Writes beside `path`, then renames over it: an interrupted save never damages the file that was there.
Status replaceFile(const std::filesystem::path& path, std::span<const uint8_t> bytes) {
    static std::atomic<uint32_t> counter{0u};
    std::filesystem::path temp = path;
    temp += "." + std::to_string(std::random_device{}()) + "-" + std::to_string(counter.fetch_add(1u)) + ".tmp";
    std::error_code ec;
    {
        std::ofstream out(temp, std::ios::binary | std::ios::trunc);
        if (!out) {
            return Status::error(StatusCode::IoError, "saveNetwork: cannot write " + printable(temp));
        }
        out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        out.close();
        if (out.fail()) {
            std::filesystem::remove(temp, ec);
            return Status::error(StatusCode::IoError, "saveNetwork: write failed for " + printable(temp));
        }
    }
    std::filesystem::rename(temp, path, ec);
#ifdef _WIN32
    // Windows refuses while another program (antivirus, indexer) holds the file, most often for a moment
    for (uint32_t delayMs = 1u; ec && delayMs <= 256u; delayMs *= 2u) {
        std::this_thread::sleep_for(std::chrono::milliseconds(delayMs));
        std::filesystem::rename(temp, path, ec);
    }
#endif
    if (ec) {
        const std::string why = ec.message();
        std::filesystem::remove(temp, ec);
        return Status::error(StatusCode::IoError, "saveNetwork: cannot replace " + printable(path) + " (" + why + ")");
    }
    return Status::success();
}

Result<std::vector<uint8_t>> readFile(const std::filesystem::path& path, uint64_t maxBytes) {
    std::error_code ec;
    const uintmax_t size = std::filesystem::file_size(path, ec);
    std::ifstream in(path, std::ios::binary);
    if (ec || !in) {
        return Status::error(StatusCode::IoError, "CyNCC: cannot open " + printable(path));
    }
    if (size > kMaxFileBytes) {
        return Status::error(StatusCode::OutOfRange, "CyNCC: file too large: " + printable(path));
    }
    std::vector<uint8_t> bytes(static_cast<size_t>(std::min<uint64_t>(size, maxBytes)));
    if (!bytes.empty() && !in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()))) {
        return Status::error(StatusCode::IoError, "CyNCC: cannot read " + printable(path));
    }
    return bytes;
}

bool hasMagic(std::span<const uint8_t> bytes) noexcept {
    return bytes.size() >= sizeof(kMagic) && std::memcmp(bytes.data(), kMagic, sizeof(kMagic)) == 0;
}

struct FileHead {
    NccConfig config{};
    uint64_t networkOffset = 0u;
    uint64_t networkBytes = 0u;
};

size_t headBytes() {
    return kFixedBytes + size_t(fieldCount()) * 8u + 8u;
}

// Everything before the network. `bytes` may stop there.
Result<FileHead> parseHead(std::span<const uint8_t> bytes) {
    const auto bad = [](const char* what) { return Status::error(StatusCode::InvalidFormat, std::string("CyNCC file: ") + what); };
    if (!hasMagic(bytes)) {
        return bad("not a file of saveNetwork(), or one from before the scene box was saved");
    }
    if (bytes.size() < kFixedBytes) {
        return bad("truncated");
    }
    if (readAt<uint32_t>(bytes, 8u) != kFormatVersion || readAt<uint32_t>(bytes, 12u) != fieldCount()) {
        return Status::error(StatusCode::Unsupported, "CyNCC file: written by another version of the format");
    }
    if (bytes.size() < headBytes()) {
        return bad("truncated");
    }
    const size_t crcAt = headBytes() - 8u;
    if (readAt<uint32_t>(bytes, crcAt) != crc32(bytes.first(crcAt))) {
        return Status::error(StatusCode::ChecksumMismatch, "CyNCC file: damaged configuration");
    }

    FileHead head{};
    head.networkOffset = headBytes();
    head.networkBytes = readAt<uint64_t>(bytes, 16u);
    size_t at = kFixedBytes;
    bool inRange = true;
    eachField(head.config, [&](auto& field) {
        using Field = std::remove_reference_t<decltype(field)>;
        const uint64_t word = readAt<uint64_t>(bytes, at);
        at += 8u;
        field = fromWord<Field>(word);
        inRange = inRange && toWord(field) == word;
    });
    if (!inRange) {
        return bad("configuration value out of range");
    }
    if (Status st = validateNccConfig(head.config); !st.ok()) {
        return st;
    }
    return head;
}

// The weights are functions of the position within the box. A difference that moves nothing by more than
// a hundred thousandth of it comes from the arithmetic of the host.
bool sameBox(const NccSpaceParams& a, const NccSpaceParams& b) noexcept {
    const Vec3 e = a.aabbMax - a.aabbMin;
    const Vec3 lo = a.aabbMin - b.aabbMin;
    const Vec3 hi = a.aabbMax - b.aabbMax;
    const auto near = [](float d, float extent) { return std::abs(d) <= 1e-5f * extent; };
    return near(lo.x, e.x) && near(lo.y, e.y) && near(lo.z, e.z) && near(hi.x, e.x) && near(hi.y, e.y) && near(hi.z, e.z);
}

// Allocations, paths and streams may throw; the API reports a Status
template <typename Fn>
auto guarded(Fn&& fn) -> decltype(fn()) {
    try {
        return fn();
    } catch (const std::exception& e) {
        return Status::error(StatusCode::IoError, std::string("CyNCC file: ") + e.what());
    }
}

} // namespace

Status CpuNccSession::saveNetwork(const std::filesystem::path& path) const {
    return guarded([&]() -> Status {
        if (!network_) {
            return Status::error(StatusCode::InvalidArgument, "CpuNccSession: not initialized");
        }
        // A file that loadNetwork() would refuse must not replace a good one
        if (Status st = validateNccConfig(config_); !st.ok()) {
            return st;
        }
        const auto network = cynnl::serializeNetwork(*network_);
        if (!network.ok()) {
            return network.status();
        }

        std::vector<uint8_t> bytes;
        bytes.reserve(headBytes() + network.value().size());
        bytes.insert(bytes.end(), std::begin(kMagic), std::end(kMagic));
        append(bytes, kFormatVersion);
        append(bytes, fieldCount());
        append(bytes, uint64_t(network.value().size()));
        eachField(config_, [&](const auto& field) { append(bytes, toWord(field)); });
        append(bytes, crc32(bytes));
        append(bytes, uint32_t(0u));
        bytes.insert(bytes.end(), network.value().begin(), network.value().end());
        return replaceFile(path, bytes);
    });
}

Status CpuNccSession::loadNetwork(const std::filesystem::path& path) {
    return guarded([&]() -> Status {
        const auto file = readFile(path, kMaxFileBytes);
        if (!file.ok()) {
            return file.status();
        }
        std::span<const uint8_t> image = file.value();
        NccConfig config = config_;
        if (hasMagic(image)) {
            const auto head = parseHead(image);
            if (!head.ok()) {
                return head.status();
            }
            image = image.subspan(static_cast<size_t>(head.value().networkOffset));
            if (image.size() != head.value().networkBytes) {
                return Status::error(StatusCode::InvalidFormat, "CyNCC file: truncated, or followed by other data");
            }
            if (!network_) {
                config = head.value().config;
            } else if (!sameBox(head.value().config.space, config_.space)) {
                return Status::error(StatusCode::InvalidArgument,
                                     "loadNetwork: the weights were learned in another scene box (see readSavedConfig())");
            }
        }

        auto net = cynnl::deserializeNetwork(image);
        if (!net.ok()) {
            return net.status();
        }
        if (Status st = cynnl::checkCompatible(net.value().config(), network_ ? network_->config() : buildNetworkConfig(config));
            !st.ok()) {
            return st;
        }
        network_ = std::make_unique<cynnl::CpuNetwork>(std::move(net.value()));
        config_ = config;
        return Status::success();
    });
}

Result<NccConfig> CpuNccSession::readSavedConfig(const std::filesystem::path& path) {
    return guarded([&]() -> Result<NccConfig> {
        const auto file = readFile(path, headBytes());
        if (!file.ok()) {
            return file.status();
        }
        const auto head = parseHead(file.value());
        if (!head.ok()) {
            return head.status();
        }
        return head.value().config;
    });
}

} // namespace cyncc
