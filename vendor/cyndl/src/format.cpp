// SPDX-License-Identifier: MIT
#include <cyndl/core.hpp>
#include <bit>
#include <fstream>
#include <stdexcept>
namespace cyndl {
namespace {
constexpr uint magic = 0x4c444e43; // CNDL
constexpr uint limit = 4 * 1024 * 1024;
void require(bool ok) {
    if (!ok)
        throw std::runtime_error("Invalid .cyndl file");
}
} // namespace
void CpuNdlSession::save(const std::filesystem::path& path) const {
    Vector<uint8_t> data;
    auto word = [&](uint v) {
        for (int i = 0; i < 4; i++)
            data.push_back(uint8_t(v >> (8 * i)));
    };
    word(magic);
    // Keep exporting the legacy format for view-space models. Old readers
    // must reject reflected-direction weights even if their dimensions match.
    bool v2 = cfg_.direction != DirectionEncoding::View;
    word(v2 ? 2 : 1);
    word(uint(cfg_.preset));
    word(uint(cfg_.mode));
    word(uint(cfg_.contract) | (uint(cfg_.ema) << 1));
    auto b = cfg_.bounds;
    for (float f : {b.lo.x, b.lo.y, b.lo.z, b.hi.x, b.hi.y, b.hi.z, cfg_.emaDecay})
        word(std::bit_cast<uint>(f));
    word(uint(net_.encParamsPerNetwork()));
    word(net_.mlpParamsPerNetwork());
    if (v2)
        word(uint(cfg_.direction));
    auto weights = [&](const Vector<float>& a) {
        for (float f : a) {
            auto h = cynnl::floatToHalfBits(f);
            if (!std::isfinite(cynnl::halfBitsToFloat(h)))
                throw std::runtime_error("Invalid FP16 weight");
            data.push_back(uint8_t(h));
            data.push_back(uint8_t(h >> 8));
        }
    };
    weights(cfg_.ema ? net_.encEmaParams() : net_.encMasterParams());
    weights(cfg_.ema ? net_.mlpEmaParams() : net_.mlpMasterParams());
    word(cynnl::crc32(data));
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(data.data()), data.size());
    out.close();
    if (!out)
        throw std::runtime_error("Cannot write .cyndl");
}
CpuNdlSession CpuNdlSession::load(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    auto bytes = in.tellg();
    require(bytes >= 60 && bytes <= limit);
    Vector<uint8_t> data(static_cast<size_t>(bytes));
    in.seekg(0);
    require(bool(in.read(reinterpret_cast<char*>(data.data()), bytes)));
    size_t i = data.size() - 4;
    auto word = [&]() {
        uint v = 0;
        for (int j = 0; j < 4; j++)
            v |= uint(data[i++]) << (8 * j);
        return v;
    };
    auto crc = cynnl::crc32({data.data(), i});
    require(crc == word()); // CRC covers header and payload
    i = 0;
    require(word() == magic);
    uint version = word();
    require(version == 1 || (version == 2 && bytes >= 64));
    Config c;
    c.preset = Preset(word());
    c.mode = Mode(word());
    auto flags = word();
    require(flags < 4);
    c.contract = flags & 1;
    c.ema = (flags & 2) != 0;
    auto f = [&]() { return std::bit_cast<float>(word()); };
    c.bounds = {{f(), f(), f()}, {f(), f(), f()}};
    c.emaDecay = f();
    uint enc = word(), mlp = word();
    if (version == 2) {
        c.direction = DirectionEncoding(word());
        require(uint(c.direction) <= 1);
    }
    require(i + 2 * (uint64_t(enc) + mlp) + 4 == data.size());
    CpuNdlSession session(c);
    auto& n = session.net_;
    require(enc == n.encParamsPerNetwork() && mlp == n.mlpParamsPerNetwork());
    auto restore = [&](Vector<float>& a) {
        for (auto& weight : a) {
            weight = cynnl::halfBitsToFloat(uint16_t(data[i] | (uint(data[i + 1]) << 8)));
            i += 2;
            require(std::isfinite(weight));
        }
    };
    restore(n.encMasterParams());
    restore(n.mlpMasterParams());
    n.encEmaParams() = n.encMasterParams();
    n.mlpEmaParams() = n.mlpMasterParams();
    n.syncDerivedWeights();
    session.setWeightsFrozen(true);
    return session;
}
CpuNdlSession CpuNdlSession::load(const std::filesystem::path& path, const Config& expected) {
    auto session = load(path);
    if (session.config() != expected)
        throw std::invalid_argument("Incompatible CyNDL model configuration");
    return session;
}
} // namespace cyndl
