#include "cytexyr/imageio/ImageCodec.h"
#include "detail/PathText.h"
#include "detail/Trace.h"

#include "cytexyr/core/Half.h"
#include "cytexyr/runtime/CytexReader.h"
#include "imageio/ContainerWriter.h"

#include "stb_image.h"
#include "stb_image_write.h"
#include "tinyexr.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace cytexyr {

const char* imageFileFormatName(ImageFileFormat f) noexcept {
    switch (f) {
    case ImageFileFormat::automatic:
        return "auto";
    case ImageFileFormat::png:
        return "png";
    case ImageFileFormat::jpg:
        return "jpg";
    case ImageFileFormat::tga:
        return "tga";
    case ImageFileFormat::bmp:
        return "bmp";
    case ImageFileFormat::hdr:
        return "hdr";
    case ImageFileFormat::exr:
        return "exr";
    case ImageFileFormat::dds:
        return "dds";
    case ImageFileFormat::ktx2:
        return "ktx2";
    case ImageFileFormat::cytex:
        return "cytex";
    }
    return "unknown";
}

ImageFileFormat imageFileFormatFromPath(const std::filesystem::path& path) noexcept {
    const std::filesystem::path extension = path.extension();
    std::string ext;
    for (const auto c : extension.native()) {
        if (static_cast<std::uint32_t>(c) > 127u) { // none of ours, and maybe not in the code page
            return ImageFileFormat::automatic;
        }
        ext.push_back(static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c));
    }
    if (ext == ".png") {
        return ImageFileFormat::png;
    }
    if (ext == ".jpg" || ext == ".jpeg") {
        return ImageFileFormat::jpg;
    }
    if (ext == ".tga") {
        return ImageFileFormat::tga;
    }
    if (ext == ".bmp") {
        return ImageFileFormat::bmp;
    }
    if (ext == ".hdr") {
        return ImageFileFormat::hdr;
    }
    if (ext == ".exr") {
        return ImageFileFormat::exr;
    }
    if (ext == ".dds") {
        return ImageFileFormat::dds;
    }
    if (ext == ".ktx2") {
        return ImageFileFormat::ktx2;
    }
    if (ext == ".cytex") {
        return ImageFileFormat::cytex;
    }
    return ImageFileFormat::automatic;
}

ImageFileFormat detectImageFileFormat(std::span<const std::uint8_t> b) noexcept {
    const ContainerKind kind = detectContainerKind(b.data(), b.size());
    if (kind == ContainerKind::dds) {
        return ImageFileFormat::dds;
    }
    if (kind == ContainerKind::ktx2) {
        return ImageFileFormat::ktx2;
    }
    if (kind == ContainerKind::cytex) {
        return ImageFileFormat::cytex;
    }
    if (b.size() >= 8 && b[0] == 0x89 && b[1] == 'P' && b[2] == 'N' && b[3] == 'G') {
        return ImageFileFormat::png;
    }
    if (b.size() >= 3 && b[0] == 0xFF && b[1] == 0xD8 && b[2] == 0xFF) {
        return ImageFileFormat::jpg;
    }
    if (b.size() >= 4 && b[0] == 0x76 && b[1] == 0x2F && b[2] == 0x31 && b[3] == 0x01) {
        return ImageFileFormat::exr;
    }
    if (b.size() >= 2 && b[0] == 'B' && b[1] == 'M') {
        return ImageFileFormat::bmp;
    }
    if (b.size() >= 2 && b[0] == '#' && b[1] == '?') {
        return ImageFileFormat::hdr;
    }
    if (b.size() >= 18) {
        // TGA has no magic: validate the header loosely (color map type 0/1, known image type).
        const std::uint8_t cmap = b[1];
        const std::uint8_t type = b[2];
        if (cmap <= 1 && (type == 1 || type == 2 || type == 3 || type == 9 || type == 10 || type == 11)) {
            return ImageFileFormat::tga;
        }
    }
    return ImageFileFormat::automatic;
}

Status readFileBytes(const std::filesystem::path& path, std::vector<std::uint8_t>& out) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::readFileBytes");
    std::unique_ptr<FileReadSource> src;
    CYTEXYR_RETURN_IF_ERROR(FileReadSource::open(path, src));
    out.resize(static_cast<std::size_t>(src->size()));
    return src->read(0, out.data(), out.size());
}

Status writeFileBytes(const std::filesystem::path& path, std::span<const std::uint8_t> bytes) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::writeFileBytes");
    std::FILE* f = nullptr;
#if defined(_WIN32)
    if (_wfopen_s(&f, path.c_str(), L"wb") != 0) {
        f = nullptr;
    }
#else
    f = std::fopen(path.c_str(), "wb");
#endif
    if (f == nullptr) {
        return Status(StatusCode::ioError, "cannot create file: " + detail::pathText(path));
    }
    const bool ok = bytes.empty() || std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
    const bool closed = std::fclose(f) == 0;
    if (!ok || !closed) {
        return Status(StatusCode::ioError, "short write: " + detail::pathText(path));
    }
    CYTEXYR_TRACE_ADD(writtenBytes, bytes.size());
    return Status::success();
}

namespace {

Status loadWithStb(std::span<const std::uint8_t> bytes, Image& out, const ImageLoadOptions& opt,
                   ImageFileFormat format) {
    if (bytes.size() > static_cast<std::size_t>(INT32_MAX)) {
        return Status(StatusCode::unsupported, "image file too large for stb");
    }
    const auto* data = bytes.data();
    const int len = static_cast<int>(bytes.size());
    int w = 0;
    int h = 0;
    int comp = 0;
    if (stbi_info_from_memory(data, len, &w, &h, &comp) == 0) {
        return Status(StatusCode::corruptData,
                      std::string("cannot decode image: ") + stbi_failure_reason());
    }
    const int want = (comp == 1 && !opt.forceRgba) ? 1 : 4;
    ImageDesc desc;
    desc.width = static_cast<std::uint32_t>(w);
    desc.height = static_cast<std::uint32_t>(h);
    desc.usage = opt.usage;
    void* pixels = nullptr;
    std::size_t bytesPerChannel = 1;
    if (format == ImageFileFormat::hdr || stbi_is_hdr_from_memory(data, len) != 0) {
        pixels = stbi_loadf_from_memory(data, len, &w, &h, &comp, want);
        desc.format = want == 1 ? PixelFormat::r32Float : PixelFormat::rgba32Float;
        desc.colorSpace = ColorSpace::linear;
        bytesPerChannel = 4;
    } else if (stbi_is_16_bit_from_memory(data, len) != 0) {
        pixels = stbi_load_16_from_memory(data, len, &w, &h, &comp, want);
        desc.format = want == 1 ? PixelFormat::r16Unorm : PixelFormat::rgba16Unorm;
        desc.colorSpace = ColorSpace::srgb;
        bytesPerChannel = 2;
    } else {
        pixels = stbi_load_from_memory(data, len, &w, &h, &comp, want);
        desc.format = want == 1 ? PixelFormat::r8Unorm : PixelFormat::rgba8Unorm;
        desc.colorSpace = ColorSpace::srgb;
    }
    if (pixels == nullptr) {
        return Status(StatusCode::corruptData,
                      std::string("cannot decode image: ") + stbi_failure_reason());
    }
    Image image;
    Status st = Image::create(desc, image);
    if (st.ok()) {
        const std::size_t size = static_cast<std::size_t>(w) * static_cast<std::size_t>(h) *
                                 static_cast<std::size_t>(want) * bytesPerChannel;
        std::memcpy(image.data().data(), pixels, size);
    }
    stbi_image_free(pixels);
    CYTEXYR_RETURN_IF_ERROR(st);
    out = std::move(image);
    return Status::success();
}

Status exrError(const char* what, const char* err) {
    std::string msg = what;
    if (err != nullptr) {
        msg += ": ";
        msg += err;
        FreeEXRErrorMessage(err);
    }
    return Status(StatusCode::corruptData, msg);
}

Status loadExr(std::span<const std::uint8_t> bytes, Image& out, const ImageLoadOptions& opt) {
    EXRVersion version{};
    if (ParseEXRVersionFromMemory(&version, bytes.data(), bytes.size()) != TINYEXR_SUCCESS) {
        return Status(StatusCode::corruptData, "invalid OpenEXR version header");
    }
    if (version.multipart != 0 || version.non_image != 0) {
        return Status(StatusCode::unsupported, "multipart / deep OpenEXR files are not supported");
    }
    EXRHeader header;
    InitEXRHeader(&header);
    const char* err = nullptr;
    if (ParseEXRHeaderFromMemory(&header, &version, bytes.data(), bytes.size(), &err) !=
        TINYEXR_SUCCESS) {
        return exrError("cannot parse OpenEXR header", err);
    }
    bool allHalf = header.num_channels > 0;
    for (int c = 0; c < header.num_channels; ++c) {
        allHalf = allHalf && header.pixel_types[c] == TINYEXR_PIXELTYPE_HALF;
    }
    const int channels = header.num_channels;
    FreeEXRHeader(&header);

    float* rgba = nullptr;
    int w = 0;
    int h = 0;
    if (LoadEXRFromMemory(&rgba, &w, &h, bytes.data(), bytes.size(), &err) != TINYEXR_SUCCESS) {
        return exrError("cannot decode OpenEXR image", err);
    }
    const bool single = channels == 1;
    ImageDesc desc;
    desc.width = static_cast<std::uint32_t>(w);
    desc.height = static_cast<std::uint32_t>(h);
    desc.format = single ? (allHalf ? PixelFormat::r16Float : PixelFormat::r32Float)
                         : (allHalf ? PixelFormat::rgba16Float : PixelFormat::rgba32Float);
    desc.colorSpace = ColorSpace::linear;
    desc.usage = opt.usage;
    Image image;
    Status st = Image::create(desc, image);
    if (st.ok()) {
        const std::size_t texels = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
        std::uint8_t* dst = image.data().data();
        for (std::size_t i = 0; i < texels; ++i) {
            const float* px = rgba + 4 * i;
            if (single) {
                if (allHalf) {
                    const std::uint16_t v = floatToHalf(px[0]);
                    std::memcpy(dst + 2 * i, &v, 2);
                } else {
                    std::memcpy(dst + 4 * i, px, 4);
                }
            } else if (allHalf) {
                for (int c = 0; c < 4; ++c) {
                    const std::uint16_t v = floatToHalf(px[c]);
                    std::memcpy(dst + 8 * i + 2 * static_cast<std::size_t>(c), &v, 2);
                }
            } else {
                std::memcpy(dst + 16 * i, px, 16);
            }
        }
    }
    std::free(rgba);
    CYTEXYR_RETURN_IF_ERROR(st);
    out = std::move(image);
    return Status::success();
}

Status saveExr(const Image& image, std::vector<std::uint8_t>& out, const ImageSaveOptions& opt) {
    const PixelFormatInfo& info = pixelFormatInfo(image.format());
    const bool single = info.channelCount == 1;
    Image f;
    CYTEXYR_RETURN_IF_ERROR(toRgba32f(image, f));
    const std::size_t texels = static_cast<std::size_t>(image.width()) * image.height();
    const float* src = f.pixelsF();
    // tinyexr expects channels sorted by name: A, B, G, R (or a single Y).
    const int numChannels = single ? 1 : 4;
    std::vector<std::vector<float>> planes(static_cast<std::size_t>(numChannels),
                                           std::vector<float>(texels));
    static constexpr int kOrder[4] = {3, 2, 1, 0}; // A B G R
    for (std::size_t i = 0; i < texels; ++i) {
        if (single) {
            planes[0][i] = src[4 * i];
        } else {
            for (int c = 0; c < 4; ++c) {
                planes[static_cast<std::size_t>(c)][i] = src[4 * i + static_cast<std::size_t>(kOrder[c])];
            }
        }
    }
    std::vector<unsigned char*> ptrs(static_cast<std::size_t>(numChannels));
    for (int c = 0; c < numChannels; ++c) {
        ptrs[static_cast<std::size_t>(c)] =
            reinterpret_cast<unsigned char*>(planes[static_cast<std::size_t>(c)].data());
    }
    EXRHeader header;
    InitEXRHeader(&header);
    EXRImage exr;
    InitEXRImage(&exr);
    exr.num_channels = numChannels;
    exr.images = ptrs.data();
    exr.width = static_cast<int>(image.width());
    exr.height = static_cast<int>(image.height());
    std::vector<EXRChannelInfo> channelInfo(static_cast<std::size_t>(numChannels));
    std::vector<int> pixelTypes(static_cast<std::size_t>(numChannels), TINYEXR_PIXELTYPE_FLOAT);
    std::vector<int> requested(static_cast<std::size_t>(numChannels),
                               opt.exrPixelType == ExrPixelType::half ? TINYEXR_PIXELTYPE_HALF
                                                                      : TINYEXR_PIXELTYPE_FLOAT);
    static const char* kNames[4] = {"A", "B", "G", "R"};
    for (int c = 0; c < numChannels; ++c) {
        std::memset(&channelInfo[static_cast<std::size_t>(c)], 0, sizeof(EXRChannelInfo));
        const char* name = single ? "Y" : kNames[c];
        std::memcpy(channelInfo[static_cast<std::size_t>(c)].name, name, std::strlen(name) + 1);
    }
    header.num_channels = numChannels;
    header.channels = channelInfo.data();
    header.pixel_types = pixelTypes.data();
    header.requested_pixel_types = requested.data();
    header.compression_type =
        opt.exrCompress ? TINYEXR_COMPRESSIONTYPE_ZIP : TINYEXR_COMPRESSIONTYPE_NONE;
    unsigned char* memory = nullptr;
    const char* err = nullptr;
    const std::size_t size = SaveEXRImageToMemory(&exr, &header, &memory, &err);
    if (size == 0 || memory == nullptr) {
        return exrError("cannot encode OpenEXR image", err);
    }
    out.assign(memory, memory + size);
    std::free(memory);
    return Status::success();
}

void stbWriteCallback(void* context, void* data, int size) {
    auto* out = static_cast<std::vector<std::uint8_t>*>(context);
    const auto* p = static_cast<const std::uint8_t*>(data);
    out->insert(out->end(), p, p + size);
}

Status saveWithStb(const Image& image, ImageFileFormat format, std::vector<std::uint8_t>& out,
                   const ImageSaveOptions& opt) {
    const PixelFormatInfo& info = pixelFormatInfo(image.format());
    out.clear();
    int ok = 0;
    const int w = static_cast<int>(image.width());
    const int h = static_cast<int>(image.height());
    if (format == ImageFileFormat::hdr) {
        Image f;
        CYTEXYR_RETURN_IF_ERROR(toRgba32f(image, f));
        ok = stbi_write_hdr_to_func(stbWriteCallback, &out, w, h, 4, f.pixelsF());
    } else {
        const bool gray = info.channelCount == 1;
        Image u8;
        CYTEXYR_RETURN_IF_ERROR(
            convertImageFormat(image, gray ? PixelFormat::r8Unorm : PixelFormat::rgba8Unorm, u8));
        const int comp = gray ? 1 : 4;
        const void* px = u8.data().data();
        switch (format) {
        case ImageFileFormat::png:
            ok = stbi_write_png_to_func(stbWriteCallback, &out, w, h, comp, px, w * comp);
            break;
        case ImageFileFormat::jpg:
            ok = stbi_write_jpg_to_func(stbWriteCallback, &out, w, h, comp, px,
                                        std::clamp(opt.jpegQuality, 1, 100));
            break;
        case ImageFileFormat::tga:
            ok = stbi_write_tga_to_func(stbWriteCallback, &out, w, h, comp, px);
            break;
        case ImageFileFormat::bmp:
            ok = stbi_write_bmp_to_func(stbWriteCallback, &out, w, h, comp, px);
            break;
        default:
            break;
        }
    }
    if (ok == 0) {
        return Status(StatusCode::ioError, "stb image encoder failed");
    }
    return Status::success();
}

} // namespace

namespace {

/// Colors that a file without color space stores in sRGB: albedo and ui, except in the formats of
/// linear or non-color data (float, BC4, BC5).
bool isColorTexture(TextureUsage usage, PixelFormat format) noexcept {
    if (usage != TextureUsage::albedo && usage != TextureUsage::ui) {
        return false;
    }
    const PixelFormatInfo& info = pixelFormatInfo(format);
    return !info.floatingPoint && info.family != BlockFamily::bc4 && info.family != BlockFamily::bc5;
}

} // namespace

Status loadImageFromMemory(std::span<const std::uint8_t> bytes, Image& out,
                           const ImageLoadOptions& opt) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::loadImageFromMemory");
    ImageFileFormat format = opt.format;
    if (format == ImageFileFormat::automatic) {
        format = detectImageFileFormat(bytes);
    }
    Image image;
    switch (format) {
    case ImageFileFormat::png:
    case ImageFileFormat::jpg:
    case ImageFileFormat::tga:
    case ImageFileFormat::bmp:
    case ImageFileFormat::hdr:
        CYTEXYR_RETURN_IF_ERROR(loadWithStb(bytes, image, opt, format));
        break;
    case ImageFileFormat::exr:
        CYTEXYR_RETURN_IF_ERROR(loadExr(bytes, image, opt));
        break;
    case ImageFileFormat::dds:
    case ImageFileFormat::ktx2: {
        MemoryReadSource src(bytes.data(), bytes.size());
        ContainerInfo info;
        CYTEXYR_RETURN_IF_ERROR(format == ImageFileFormat::dds ? readDdsInfo(src, info)
                                                               : readKtx2Info(src, info));
        CYTEXYR_RETURN_IF_ERROR(detail::imageFromContainer(src, info, image));
        if (format == ImageFileFormat::dds || info.usage == TextureUsage::generic) {
            image.setUsage(opt.usage);
        }
        if (!info.colorSpaceStated && isColorTexture(opt.usage, info.format)) {
            image.setColorSpace(ColorSpace::srgb);
        }
        break;
    }
    case ImageFileFormat::cytex: {
        MemoryReadSource src(bytes.data(), bytes.size());
        CYTEXYR_RETURN_IF_ERROR(detail::imageFromCytex(src, image));
        break;
    }
    default:
        return Status(StatusCode::unsupported, "unrecognized image file format");
    }
    if (opt.overrideColorSpace) {
        image.setColorSpace(opt.colorSpace);
    }
    out = std::move(image);
    return Status::success();
}

Status loadImage(const std::filesystem::path& path, Image& out, const ImageLoadOptions& opt) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::loadImage");
    std::vector<std::uint8_t> bytes;
    CYTEXYR_RETURN_IF_ERROR(readFileBytes(path, bytes));
    ImageLoadOptions o = opt;
    if (o.format == ImageFileFormat::automatic) {
        o.format = detectImageFileFormat(bytes);
        if (o.format == ImageFileFormat::automatic) {
            o.format = imageFileFormatFromPath(path);
        }
    }
    return loadImageFromMemory(bytes, out, o);
}

Status saveImageToMemory(const Image& image, ImageFileFormat format, std::vector<std::uint8_t>& out,
                         const ImageSaveOptions& opt) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::saveImageToMemory");
    if (image.empty()) {
        return Status(StatusCode::invalidArgument, "cannot save an empty image");
    }
    switch (format) {
    case ImageFileFormat::dds:
        return detail::writeDds(image, out);
    case ImageFileFormat::ktx2:
        return detail::writeKtx2(image, out);
    case ImageFileFormat::png:
    case ImageFileFormat::jpg:
    case ImageFileFormat::tga:
    case ImageFileFormat::bmp:
    case ImageFileFormat::hdr:
    case ImageFileFormat::exr: {
        if (isCompressedFormat(image.format())) {
            return Status(StatusCode::unsupported,
                          "decode block-compressed images before saving to PNG/JPG/TGA/BMP/HDR/EXR");
        }
        // Single 2D surface: mip 0 of layer 0.
        ImageDesc d = image.desc();
        d.dimension = TextureDimension::texture2D;
        d.layers = 1;
        d.depth = 1;
        d.mipLevels = 1;
        Image surface(d);
        const auto src = image.data(0, 0);
        std::memcpy(surface.data().data(), src.data(), surface.data().size());
        return format == ImageFileFormat::exr ? saveExr(surface, out, opt)
                                              : saveWithStb(surface, format, out, opt);
    }
    case ImageFileFormat::cytex:
        return Status(StatusCode::unsupported, "use CytexWriter / TextureCooker to write .cytex");
    default:
        return Status(StatusCode::invalidArgument, "unknown output image format");
    }
}

Status saveImage(const std::filesystem::path& path, const Image& image, const ImageSaveOptions& opt) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::saveImage");
    ImageFileFormat format = opt.format;
    if (format == ImageFileFormat::automatic) {
        format = imageFileFormatFromPath(path);
    }
    std::vector<std::uint8_t> bytes;
    CYTEXYR_RETURN_IF_ERROR(saveImageToMemory(image, format, bytes, opt));
    return writeFileBytes(path, bytes);
}

} // namespace cytexyr
