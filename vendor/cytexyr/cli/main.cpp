// cytexyr_cli: cook, inspect, pack-orm, hdri-to-cubemap, export-png, psnr (+ synth for demos).

#include "cytexyr/CyTexyr.h"
#include "detail/Trace.h"
#if defined(CYTEXYR_TRACE) && CYTEXYR_TRACE
#include <CyInsightLib/CyInsight.hpp>
#endif

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

using namespace cytexyr;
namespace fs = std::filesystem;

namespace {

int usage() {
    std::printf(
        "cytexyr_cli %s - CyTexyr texture tool\n\n"
        "Commands:\n"
        "  cook <in> <out.cytex|.ktx2|.dds> [options]   Cook an image (mips + block compression)\n"
        "      --usage albedo|normal|orm|hdr_environment|mask|ui|lut3d|roughness|generic\n"
        "      --format <pixel format>   e.g. bc7_srgb, bc5_unorm, bc6h_ufloat, astc_4x4_srgb\n"
        "      --platform pc|android|apple   --quality fast|normal|high\n"
        "      --filter kaiser|box|triangle|lanczos3   --wrap   --no-mips   --max-size N\n"
        "      --alpha-coverage <cutoff>   --toksvig <normal map>   --roughness-channel N\n"
        "      --no-alpha-weight   albedo / ui whose colors are premultiplied or whose alpha is no opacity\n"
        "      --svt 128|256   --svt-border 4|8   --tail-max N   --threads N\n"
        "  inspect <file>                         Print .cytex / KTX2 / DDS / image metadata\n"
        "  pack-orm <ao|-> <roughness|-> <metallic|-> <out> [cook options]\n"
        "  hdri-to-cubemap <equirect.hdr|.exr> <out> [--size N] [cook options]\n"
        "  export-png <in> <out.png> [--mip N] [--layer N]\n"
        "  psnr <reference> <test> [--mip N] [--alpha]\n"
        "  synth <out> [--kind gradient|normal|hdr|foliage] [--size N]\n"
        "  version\n",
        versionString());
    std::printf("\nCommon option: --trace <capture.cytrace> (requires CYTEXYR_TRACE=ON)\n");
    return 1;
}

int fail(const Status& s, const char* what) {
    CYTEXYR_TRACE_ERROR(s.message().c_str());
    std::fprintf(stderr, "error: %s: %s (%s)\n", what, s.message().c_str(), statusCodeName(s.code()));
    return 2;
}

struct Args {
    std::vector<std::string> positional;
    std::vector<std::pair<std::string, std::string>> options;

    [[nodiscard]] bool has(const char* name) const {
        for (const auto& o : options) {
            if (o.first == name) {
                return true;
            }
        }
        return false;
    }
    [[nodiscard]] std::string get(const char* name, const char* def = "") const {
        for (const auto& o : options) {
            if (o.first == name) {
                return o.second;
            }
        }
        return def;
    }
    [[nodiscard]] std::uint32_t getU(const char* name, std::uint32_t def) const {
        const std::string v = get(name);
        return v.empty() ? def : static_cast<std::uint32_t>(std::strtoul(v.c_str(), nullptr, 10));
    }
};

bool isFlag(const std::string& name) {
    return name == "--no-mips" || name == "--wrap" || name == "--alpha" || name == "--no-alpha-weight";
}

Args parseArgs(int argc, char** argv, int first) {
    Args a;
    for (int i = first; i < argc; ++i) {
        std::string s = argv[i];
        if (s.rfind("--", 0) == 0) {
            if (isFlag(s) || i + 1 >= argc) {
                a.options.emplace_back(s, "1");
            } else {
                a.options.emplace_back(s, argv[++i]);
            }
        } else {
            a.positional.push_back(s);
        }
    }
    return a;
}

std::unique_ptr<ThreadPoolJobSystem> gPool;

bool parseCookSettings(const Args& a, TexCookSettings& s, TextureUsage& usage, bool& usageSet) {
    if (a.has("--usage")) {
        if (!parseTextureUsageName(a.get("--usage").c_str(), usage)) {
            std::fprintf(stderr, "error: unknown usage '%s'\n", a.get("--usage").c_str());
            return false;
        }
        usageSet = true;
    }
    if (a.has("--format")) {
        s.format = pixelFormatFromName(a.get("--format").c_str());
        if (s.format == PixelFormat::unknown) {
            std::fprintf(stderr, "error: unknown format '%s'\n", a.get("--format").c_str());
            return false;
        }
    }
    const std::string platform = a.get("--platform", "pc");
    s.platform = platform == "android" ? TargetPlatform::android : platform == "apple" ? TargetPlatform::apple : TargetPlatform::pc;
    const std::string q = a.get("--quality", "normal");
    s.quality = q == "fast" ? EncodeQuality::fast : q == "high" ? EncodeQuality::high : EncodeQuality::normal;
    const std::string f = a.get("--filter", "kaiser");
    s.mips.filter = f == "box" ? MipFilter::box : f == "triangle" ? MipFilter::triangle : f == "lanczos3" ? MipFilter::lanczos3 : MipFilter::kaiser;
    s.mips.wrap = a.has("--wrap") ? MipWrap::wrap : MipWrap::clamp;
    s.generateMips = !a.has("--no-mips");
    s.maxDimension = a.getU("--max-size", 0);
    if (a.has("--alpha-coverage")) {
        s.mips.preserveAlphaCoverage = true;
        s.mips.alphaCutoff = static_cast<float>(std::atof(a.get("--alpha-coverage").c_str()));
    }
    if (a.has("--no-alpha-weight")) {
        s.mips.alphaWeighting = AlphaWeighting::off;
    }
    s.mips.roughnessChannel = static_cast<std::uint8_t>(a.getU("--roughness-channel", 1));
    s.svtTileSize = a.getU("--svt", 0);
    s.svtBorder = a.getU("--svt-border", 4);
    s.mipTailMaxDimension = a.getU("--tail-max", 64);
    const std::uint32_t threads = a.getU("--threads", 0);
    gPool = std::make_unique<ThreadPoolJobSystem>(threads);
    s.jobs = gPool.get();
    return true;
}

Status writeCooked(const CookedTexture& cooked, const TexCookSettings& s, const fs::path& out) {
    const ImageFileFormat fmt = imageFileFormatFromPath(out);
    if (fmt == ImageFileFormat::cytex) {
        std::vector<std::uint8_t> bytes;
        CYTEXYR_RETURN_IF_ERROR(writeCookedCytex(cooked, s, bytes));
        return writeFileBytes(out, bytes);
    }
    if (fmt == ImageFileFormat::ktx2 || fmt == ImageFileFormat::dds) {
        return saveImage(out, cooked.image);
    }
    return Status(StatusCode::invalidArgument, "cooked output must be .cytex, .ktx2 or .dds");
}

void printCooked(const CookedTexture& c, const fs::path& out) {
    std::printf("cooked %s: %ux%u x%u layers, %u mips, %s, %s, %s%s\n", out.string().c_str(), c.image.width(),
                c.image.height(), c.image.layers(), c.image.mipLevels(), pixelFormatName(c.image.format()),
                colorSpaceName(c.image.colorSpace()), textureUsageName(c.image.usage()),
                c.svt.tileSize != 0 ? (" (SVT " + std::to_string(c.svt.tiles.size()) + " tiles)").c_str() : "");
}

int cmdCook(const Args& a) {
    if (a.positional.size() != 2) {
        return usage();
    }
    TexCookSettings s;
    TextureUsage u = TextureUsage::albedo;
    bool usageSet = false;
    if (!parseCookSettings(a, s, u, usageSet)) {
        return 1;
    }
    ImageLoadOptions lo;
    lo.usage = u;
    Image src;
    Status st = loadImage(a.positional[0], src, lo);
    if (!st.ok()) {
        return fail(st, "load");
    }
    if (usageSet || src.usage() == TextureUsage::generic) {
        src.setUsage(u);
    }
    Image toksvig;
    if (a.has("--toksvig")) {
        st = loadImage(a.get("--toksvig"), toksvig);
        if (!st.ok()) {
            return fail(st, "load toksvig normal map");
        }
        s.mips.toksvigNormalMap = &toksvig;
    }
    CookedTexture cooked;
    st = cookTexture(src, s, cooked);
    if (!st.ok()) {
        return fail(st, "cook");
    }
    st = writeCooked(cooked, s, a.positional[1]);
    if (!st.ok()) {
        return fail(st, "write");
    }
    printCooked(cooked, a.positional[1]);
    return 0;
}

int cmdInspect(const Args& a) {
    if (a.positional.size() != 1) {
        return usage();
    }
    std::unique_ptr<FileReadSource> file;
    Status st = FileReadSource::open(a.positional[0], file);
    if (!st.ok()) {
        return fail(st, "open");
    }
    std::uint8_t prefix[16]{};
    const std::uint64_t n = std::min<std::uint64_t>(file->size(), sizeof(prefix));
    st = file->read(0, prefix, n);
    if (!st.ok()) {
        return fail(st, "read");
    }
    const ContainerKind kind = detectContainerKind(prefix, n);
    if (kind == ContainerKind::cytex) {
        CytexReader reader;
        st = reader.open(*file);
        if (!st.ok()) {
            return fail(st, "parse .cytex");
        }
        const TextureAsset& t = reader.asset();
        std::printf(".cytex v%u.%u  %ux%ux%u  layers %u  mips %u  %s  %s  %s  %s\n", t.versionMajor, t.versionMinor,
                    t.width, t.height, t.depth, t.layers, t.mipCount, pixelFormatName(t.format),
                    colorSpaceName(t.colorSpace), textureDimensionName(t.dimension), textureUsageName(t.usage));
        std::printf("  file %llu bytes, header+directory %llu bytes, hash %016llx\n",
                    static_cast<unsigned long long>(t.fileSize), static_cast<unsigned long long>(t.headerAndDirectorySize()),
                    static_cast<unsigned long long>(t.contentHash));
        std::printf("  mip tail: mips >= %u, %llu bytes at %llu (single read)\n", t.mipTailFirstLevel,
                    static_cast<unsigned long long>(t.mipTailSize), static_cast<unsigned long long>(t.mipTailOffset));
        if (t.isSvt()) {
            std::printf("  SVT: tile %u + border %u, %u tiled mips, %zu tiles\n", t.svtTileSize, t.svtBorder,
                        t.svtTiledMipCount(), t.tiles.size());
        }
        for (std::uint32_t m = 0; m < t.mipCount; ++m) {
            const CytexMipEntry& e = t.mipEntry(0, m);
            std::printf("  mip %2u %5ux%-5u %10llu bytes @ %10llu %s\n", m, e.width, e.height,
                        static_cast<unsigned long long>(e.storedSize), static_cast<unsigned long long>(e.offset),
                        (e.flags & kCytexEntryTiled) != 0 ? "[svt tiles]" : (e.flags & kCytexEntryInTail) != 0 ? "[tail]" : "[4K aligned]");
        }
        st = reader.verifyContentHash();
        std::printf("  content hash: %s\n", st.ok() ? "OK" : "MISMATCH");
        return st.ok() ? 0 : 3;
    }
    if (kind == ContainerKind::dds || kind == ContainerKind::ktx2) {
        ContainerInfo info;
        st = readContainerInfo(*file, info);
        if (!st.ok()) {
            return fail(st, "parse container");
        }
        std::printf("%s  %ux%ux%u  layers %u  mips %u  %s  %s  %s\n", kind == ContainerKind::dds ? "DDS" : "KTX2",
                    info.extent.width, info.extent.height, info.extent.depth, info.layers, info.mipLevels,
                    pixelFormatName(info.format), colorSpaceName(info.colorSpace), textureDimensionName(info.dimension));
        if (!info.colorSpaceStated) {
            std::printf("  color space not stated by the file: sRGB is assumed for the usages albedo and ui\n");
        }
        return 0;
    }
    Image img;
    st = loadImage(a.positional[0], img);
    if (!st.ok()) {
        return fail(st, "load");
    }
    std::printf("image %ux%u  %s  %s\n", img.width(), img.height(), pixelFormatName(img.format()), colorSpaceName(img.colorSpace()));
    return 0;
}

Status loadOptional(const std::string& path, Image& img, const Image*& ptr) {
    ptr = nullptr;
    if (path == "-") {
        return Status::success();
    }
    CYTEXYR_RETURN_IF_ERROR(loadImage(path, img));
    ptr = &img;
    return Status::success();
}

int cmdPackOrm(const Args& a) {
    if (a.positional.size() != 4) {
        return usage();
    }
    Image ao;
    Image rough;
    Image metal;
    const Image* pa = nullptr;
    const Image* pr = nullptr;
    const Image* pm = nullptr;
    Status st = loadOptional(a.positional[0], ao, pa);
    if (st.ok()) {
        st = loadOptional(a.positional[1], rough, pr);
    }
    if (st.ok()) {
        st = loadOptional(a.positional[2], metal, pm);
    }
    if (!st.ok()) {
        return fail(st, "load");
    }
    Image orm;
    st = packOrm(pa, pr, pm, orm);
    if (!st.ok()) {
        return fail(st, "pack");
    }
    const fs::path out = a.positional[3];
    const ImageFileFormat fmt = imageFileFormatFromPath(out);
    if (fmt == ImageFileFormat::cytex || fmt == ImageFileFormat::ktx2 || fmt == ImageFileFormat::dds) {
        TexCookSettings s;
        TextureUsage u = TextureUsage::ormMetallicRoughness;
        bool set = false;
        if (!parseCookSettings(a, s, u, set)) {
            return 1;
        }
        CookedTexture cooked;
        st = cookTexture(orm, s, cooked);
        if (st.ok()) {
            st = writeCooked(cooked, s, out);
        }
        if (!st.ok()) {
            return fail(st, "cook");
        }
        printCooked(cooked, out);
        return 0;
    }
    st = saveImage(out, orm);
    if (!st.ok()) {
        return fail(st, "save");
    }
    std::printf("packed ORM %ux%u -> %s\n", orm.width(), orm.height(), out.string().c_str());
    return 0;
}

int cmdHdriToCubemap(const Args& a) {
    if (a.positional.size() != 2) {
        return usage();
    }
    Image equi;
    Status st = loadImage(a.positional[0], equi);
    if (!st.ok()) {
        return fail(st, "load");
    }
    TexCookSettings s;
    TextureUsage u = TextureUsage::hdrEnvironment;
    bool set = false;
    if (!parseCookSettings(a, s, u, set)) {
        return 1;
    }
    const std::uint32_t size = a.getU("--size", std::max(4u, equi.width() / 4));
    CubemapConversionOptions co;
    co.jobs = s.jobs;
    Image cube;
    st = equirectToCubemap(equi, size, cube, co);
    if (!st.ok()) {
        return fail(st, "convert");
    }
    cube.setUsage(TextureUsage::hdrEnvironment);
    const fs::path out = a.positional[1];
    const ImageFileFormat fmt = imageFileFormatFromPath(out);
    if (fmt == ImageFileFormat::cytex || fmt == ImageFileFormat::ktx2 || fmt == ImageFileFormat::dds) {
        CookedTexture cooked;
        st = cookTexture(cube, s, cooked);
        if (st.ok()) {
            st = writeCooked(cooked, s, out);
        }
        if (!st.ok()) {
            return fail(st, "cook");
        }
        printCooked(cooked, out);
        return 0;
    }
    return fail(Status(StatusCode::invalidArgument, "output must be .cytex, .ktx2 or .dds"), "write");
}

Status loadDecoded(const std::string& path, std::uint32_t mip, std::uint32_t layer, Image& out) {
    Image img;
    CYTEXYR_RETURN_IF_ERROR(loadImage(path, img));
    if (mip >= img.mipLevels() || layer >= img.layers()) {
        return Status(StatusCode::outOfRange, "mip / layer out of range");
    }
    Image dec;
    CYTEXYR_RETURN_IF_ERROR(decodeImage(img, dec));
    ImageDesc d = dec.desc();
    const Extent3D e = dec.mipExtent(mip);
    d.dimension = TextureDimension::texture2D;
    d.width = e.width;
    d.height = e.height;
    d.depth = 1;
    d.layers = 1;
    d.mipLevels = 1;
    Image surface(d);
    std::memcpy(surface.pixelsF(), dec.pixelsF(layer, mip), surface.data().size());
    out = std::move(surface);
    return Status::success();
}

int cmdExportPng(const Args& a) {
    if (a.positional.size() != 2) {
        return usage();
    }
    Image s;
    Status st = loadDecoded(a.positional[0], a.getU("--mip", 0), a.getU("--layer", 0), s);
    if (!st.ok()) {
        return fail(st, "load");
    }
    // Linear / HDR content is clamped and sRGB-encoded for display; sRGB and data are kept.
    if (s.colorSpace() != ColorSpace::data && transferFunctionOf(s.colorSpace()) == TransferFunction::linear) {
        st = convertColorSpace(s, ColorSpace::srgb);
        if (!st.ok()) {
            return fail(st, "color");
        }
    }
    st = saveImage(a.positional[1], s);
    if (!st.ok()) {
        return fail(st, "save");
    }
    std::printf("exported %ux%u -> %s\n", s.width(), s.height(), a.positional[1].c_str());
    return 0;
}

int cmdPsnr(const Args& a) {
    if (a.positional.size() != 2) {
        return usage();
    }
    const std::uint32_t mip = a.getU("--mip", 0);
    Image ref;
    Image test;
    Status st = loadDecoded(a.positional[0], mip, 0, ref);
    if (st.ok()) {
        st = loadDecoded(a.positional[1], mip, 0, test);
    }
    if (!st.ok()) {
        return fail(st, "load");
    }
    if (ref.width() != test.width() || ref.height() != test.height()) {
        return fail(Status(StatusCode::invalidArgument, "size mismatch"), "psnr");
    }
    const ErrorMetrics m = computeErrorMetrics(ref, test, a.has("--alpha") ? 0xFu : 0x7u, 1.0);
    std::printf("PSNR %.3f dB  RMSE %.6f  max %.6f  (%llu samples)\n", m.psnr, m.rmse, m.maxAbs,
                static_cast<unsigned long long>(m.samples));
    return 0;
}

int cmdSynth(const Args& a) {
    if (a.positional.size() != 1) {
        return usage();
    }
    const std::string kind = a.get("--kind", "gradient");
    const std::uint32_t n = a.getU("--size", 256);
    ImageDesc d;
    d.width = kind == "hdr" ? n * 2 : n;
    d.height = n;
    d.format = PixelFormat::rgba32Float;
    d.colorSpace = kind == "hdr" ? ColorSpace::linear : (kind == "normal" ? ColorSpace::data : ColorSpace::srgb);
    Image img(d);
    float* p = img.pixelsF();
    for (std::uint32_t y = 0; y < d.height; ++y) {
        for (std::uint32_t x = 0; x < d.width; ++x) {
            float* q = p + (static_cast<std::size_t>(y) * d.width + x) * 4;
            const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(d.width);
            const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(d.height);
            if (kind == "normal") {
                const float nx = 0.4f * std::sin(u * 40.0f);
                const float ny = 0.4f * std::cos(v * 33.0f);
                const float nz = std::sqrt(std::max(0.0f, 1.0f - nx * nx - ny * ny));
                q[0] = nx * 0.5f + 0.5f;
                q[1] = ny * 0.5f + 0.5f;
                q[2] = nz * 0.5f + 0.5f;
                q[3] = 1.0f;
            } else if (kind == "hdr") {
                const Direction dir = equirectToDirection(u, v);
                const float sun = std::pow(std::max(0.0f, dir.x * 0.6f + dir.y * 0.8f), 256.0f) * 200.0f;
                q[0] = 0.2f + 0.8f * std::max(0.0f, dir.y) + sun;
                q[1] = 0.3f + 0.6f * std::max(0.0f, dir.y) + sun;
                q[2] = 0.5f + 0.9f * std::max(0.0f, dir.y) + sun * 0.9f;
                q[3] = 1.0f;
            } else {
                q[0] = u;
                q[1] = v;
                q[2] = 0.5f + 0.5f * std::sin((u + v) * 12.0f);
                q[3] = kind == "foliage" ? ((std::sin(u * 90.0f) * std::sin(v * 70.0f) > 0.2f) ? 1.0f : 0.0f) : 1.0f;
            }
        }
    }
    const Status st = saveImage(a.positional[0], img);
    if (!st.ok()) {
        return fail(st, "save");
    }
    std::printf("wrote %s (%ux%u %s)\n", a.positional[0].c_str(), d.width, d.height, kind.c_str());
    return 0;
}

} // namespace

int runCommand(const std::string& cmd, const Args& args) {
    if (cmd == "cook") {
        return cmdCook(args);
    }
    if (cmd == "inspect") {
        return cmdInspect(args);
    }
    if (cmd == "pack-orm") {
        return cmdPackOrm(args);
    }
    if (cmd == "hdri-to-cubemap") {
        return cmdHdriToCubemap(args);
    }
    if (cmd == "export-png") {
        return cmdExportPng(args);
    }
    if (cmd == "psnr") {
        return cmdPsnr(args);
    }
    if (cmd == "synth") {
        return cmdSynth(args);
    }
    if (cmd == "version") {
        std::printf("cytexyr_cli %s (cpu backend %s, astc %s)\n", versionString(), backendName(resolveBackend()),
                    isAstcEncoderAvailable() ? "on" : "off");
        return 0;
    }
    return usage();
}

int main(int argc, char** argv) {
    if (argc < 2) {
        return usage();
    }
    // Validate the common option before the permissive command-specific parser.
    bool traceRequested = false;
    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--trace") == 0) {
            if (traceRequested || i + 1 >= argc || argv[i + 1][0] == '\0' ||
                std::strncmp(argv[i + 1], "--", 2) == 0) {
                std::fprintf(stderr, "error: --trace requires one capture path\n");
                return 2;
            }
            traceRequested = true;
            ++i;
        }
    }
    const Args args = parseArgs(argc, argv, 2);
#if defined(CYTEXYR_TRACE) && CYTEXYR_TRACE
    cyi::Session session;
    bool tracing = false;
    if (traceRequested) {
        cyi::Config config;
        config.file = args.get("--trace");
        config.max_threads = 128;
        config.events_per_thread = 8192;
        std::string error;
        tracing = session.Start(config, error);
        if (!tracing) {
            std::fprintf(stderr, "warning: cannot start trace: %s\n", error.c_str());
        }
    }
#else
    if (traceRequested) {
        std::fprintf(stderr, "error: tracing requires a build with CYTEXYR_TRACE=ON\n");
        return 2;
    }
#endif
    int result;
    {
        CYTEXYR_TRACE_THREAD("CyTexyr CLI");
        CYTEXYR_TRACE_SCOPE("CyTexyr.CLI.Command");
        result = runCommand(argv[1], args);
        // Workers must exit before the application's session is stopped.
        gPool.reset();
    }
#if defined(CYTEXYR_TRACE) && CYTEXYR_TRACE
    if (tracing) {
        session.Stop();
        const cyi::Snapshot snapshot = session.Read();
        if (!snapshot.error.empty()) {
            std::fprintf(stderr, "warning: trace: %s\n", snapshot.error.c_str());
        }
        std::fprintf(stderr, "trace: %llu events, %llu dropped\n",
                     static_cast<unsigned long long>(snapshot.events),
                     static_cast<unsigned long long>(snapshot.dropped));
    }
#endif
    return result;
}
