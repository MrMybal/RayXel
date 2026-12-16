#include <cyndof/core/session.hpp>
#include <bit>
#include <cynnl/version.hpp>
static_assert(CYNNL_VERSION_MAJOR == 0 && CYNNL_VERSION_MINOR == 4, "CyNDOF requires CyNNL 0.4.x");
#include <fstream>
namespace cyndof {
cynnl::CpuNetwork makeNetwork(U width) {
    cynnl::NetworkConfig c;
    c.seed = 931;
    c.encoding = cynnl::EncodingConfig::makeIdentity(8);
    c.mlp.hiddenWidth = width;
    c.mlp.hiddenLayers = 2;
    c.mlp.outputDim = 3;
    c.loss = cynnl::LossType::External;
    c.ema.enabled = false;
    c.optimizer.learningRate = .006f;
    c.optimizer.epsilon = 1e-8f;
    auto r = cynnl::CpuNetwork::create(c);
    if (!r)
        throw std::runtime_error(r.status().message);
    return std::move(r).value();
}
namespace {
struct Header {
    U magic, version, mode, width, count, checksum;
};
U checksum(std::span<const float> data, U mode) {
    U h = 2166136261u ^ mode;
    for (float a : data) {
        if (!std::isfinite(a) || std::abs(a) > 100)
            throw std::runtime_error("invalid weights");
        h = (h ^ std::bit_cast<U>(a)) * 16777619u;
    }
    return h;
}
} // namespace
void saveModel(const std::filesystem::path &path, Mode m, const cynnl::CpuNetwork &net) {
    auto &p = net.mlpMasterParams();
    Header h{0x46444e43, 1, U(m), net.config().mlp.hiddenWidth, U(p.size()), checksum(p, U(m))};
    std::ofstream out(path, std::ios::binary);
    out.write((const char *)&h, sizeof(h)).write((const char *)p.data(), p.size() * 4);
    if (!out.flush())
        throw std::runtime_error("model write");
}
cynnl::CpuNetwork loadModel(const std::filesystem::path &path, Mode m) {
    std::ifstream in(path, std::ios::binary);
    if (!in)
        throw std::runtime_error("missing model");
    Header h{};
    if (!in.read((char *)&h, sizeof(h)) || h.magic != 0x46444e43 || h.version != 1 || h.mode != U(m) ||
        m == Mode::Off || (h.width != 16 && h.width != 32))
        throw std::runtime_error("incompatible model");
    auto net = makeNetwork(h.width);
    auto &p = net.mlpMasterParams();
    if (h.count != p.size() || !in.read((char *)p.data(), p.size() * 4) || in.peek() != EOF ||
        h.checksum != checksum(p, h.mode))
        throw std::runtime_error("corrupt model");
    net.syncDerivedWeights();
    return net;
}
} // namespace cyndof

