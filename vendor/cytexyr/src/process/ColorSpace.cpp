#include "cytexyr/process/ColorSpace.h"
#include "detail/FiniteValues.h"
#include "detail/Trace.h"

#include "simd/SimdDispatch.h"

#include <cmath>

namespace cytexyr {

float srgbToLinearReference(float encoded) noexcept {
    const float a = std::fabs(encoded);
    const float r = a <= 0.04045f ? a / 12.92f
                                  : static_cast<float>(std::pow((static_cast<double>(a) + 0.055) / 1.055, 2.4));
    return std::copysign(r, encoded);
}

float linearToSrgbReference(float linear) noexcept {
    const float a = std::fabs(linear);
    const float r = a <= 0.0031308f
                        ? a * 12.92f
                        : static_cast<float>(1.055 * std::pow(static_cast<double>(a), 1.0 / 2.4) - 0.055);
    return std::copysign(r, linear);
}

namespace {

struct Chromaticities {
    double rx, ry, gx, gy, bx, by, wx, wy;
};

Chromaticities chromaticitiesOf(ColorPrimaries p) noexcept {
    switch (p) {
    case ColorPrimaries::acesAp1:
        return {0.713, 0.293, 0.165, 0.830, 0.128, 0.044, 0.32168, 0.33767};
    case ColorPrimaries::rec2020:
        return {0.708, 0.292, 0.170, 0.797, 0.131, 0.046, 0.3127, 0.3290};
    case ColorPrimaries::displayP3:
        return {0.680, 0.320, 0.265, 0.690, 0.150, 0.060, 0.3127, 0.3290};
    case ColorPrimaries::rec709:
    default:
        return {0.640, 0.330, 0.300, 0.600, 0.150, 0.060, 0.3127, 0.3290};
    }
}

struct M3d {
    double a[9];
};

M3d mul(const M3d& x, const M3d& y) noexcept {
    M3d r{};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            r.a[i * 3 + j] =
                x.a[i * 3 + 0] * y.a[0 * 3 + j] + x.a[i * 3 + 1] * y.a[1 * 3 + j] + x.a[i * 3 + 2] * y.a[2 * 3 + j];
        }
    }
    return r;
}

M3d inverse(const M3d& m) noexcept {
    const double* a = m.a;
    const double det = a[0] * (a[4] * a[8] - a[5] * a[7]) - a[1] * (a[3] * a[8] - a[5] * a[6]) +
                       a[2] * (a[3] * a[7] - a[4] * a[6]);
    const double inv = 1.0 / det;
    M3d r{};
    r.a[0] = (a[4] * a[8] - a[5] * a[7]) * inv;
    r.a[1] = (a[2] * a[7] - a[1] * a[8]) * inv;
    r.a[2] = (a[1] * a[5] - a[2] * a[4]) * inv;
    r.a[3] = (a[5] * a[6] - a[3] * a[8]) * inv;
    r.a[4] = (a[0] * a[8] - a[2] * a[6]) * inv;
    r.a[5] = (a[2] * a[3] - a[0] * a[5]) * inv;
    r.a[6] = (a[3] * a[7] - a[4] * a[6]) * inv;
    r.a[7] = (a[1] * a[6] - a[0] * a[7]) * inv;
    r.a[8] = (a[0] * a[4] - a[1] * a[3]) * inv;
    return r;
}

void xyFromWhite(double x, double y, double out[3]) noexcept {
    out[0] = x / y;
    out[1] = 1.0;
    out[2] = (1.0 - x - y) / y;
}

M3d rgbToXyzD(ColorPrimaries p) noexcept {
    const Chromaticities c = chromaticitiesOf(p);
    // Columns = XYZ of each primary with Y = 1.
    M3d prim{{c.rx / c.ry, c.gx / c.gy, c.bx / c.by, 1.0, 1.0, 1.0, (1.0 - c.rx - c.ry) / c.ry,
              (1.0 - c.gx - c.gy) / c.gy, (1.0 - c.bx - c.by) / c.by}};
    double w[3];
    xyFromWhite(c.wx, c.wy, w);
    const M3d inv = inverse(prim);
    double s[3];
    for (int i = 0; i < 3; ++i) {
        s[i] = inv.a[i * 3 + 0] * w[0] + inv.a[i * 3 + 1] * w[1] + inv.a[i * 3 + 2] * w[2];
    }
    M3d r{};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            r.a[i * 3 + j] = prim.a[i * 3 + j] * s[j];
        }
    }
    return r;
}

M3d bradford(ColorPrimaries from, ColorPrimaries to) noexcept {
    const Chromaticities cf = chromaticitiesOf(from);
    const Chromaticities ct = chromaticitiesOf(to);
    if (cf.wx == ct.wx && cf.wy == ct.wy) {
        return M3d{{1, 0, 0, 0, 1, 0, 0, 0, 1}};
    }
    const M3d b{{0.8951, 0.2664, -0.1614, -0.7502, 1.7135, 0.0367, 0.0389, -0.0685, 1.0296}};
    double ws[3];
    double wd[3];
    xyFromWhite(cf.wx, cf.wy, ws);
    xyFromWhite(ct.wx, ct.wy, wd);
    double cs[3];
    double cd[3];
    for (int i = 0; i < 3; ++i) {
        cs[i] = b.a[i * 3 + 0] * ws[0] + b.a[i * 3 + 1] * ws[1] + b.a[i * 3 + 2] * ws[2];
        cd[i] = b.a[i * 3 + 0] * wd[0] + b.a[i * 3 + 1] * wd[1] + b.a[i * 3 + 2] * wd[2];
    }
    const M3d scale{{cd[0] / cs[0], 0, 0, 0, cd[1] / cs[1], 0, 0, 0, cd[2] / cs[2]}};
    return mul(inverse(b), mul(scale, b));
}

Matrix3 toFloat(const M3d& m) noexcept {
    Matrix3 r;
    for (int i = 0; i < 9; ++i) {
        r.m[i] = static_cast<float>(m.a[i]);
    }
    return r;
}

} // namespace

Matrix3 rgbToXyzMatrix(ColorPrimaries primaries) noexcept {
    return toFloat(rgbToXyzD(primaries));
}

Matrix3 colorConversionMatrix(ColorPrimaries from, ColorPrimaries to) noexcept {
    if (from == to) {
        return Matrix3{};
    }
    const M3d m = mul(inverse(rgbToXyzD(to)), mul(bradford(from, to), rgbToXyzD(from)));
    return toFloat(m);
}

void decodeTransfer(float* rgba, std::size_t pixels, TransferFunction tf, CpuBackend backend) noexcept {
    if (tf == TransferFunction::srgb) {
        simd::kernels(backend).decodeSrgbRgba(rgba, pixels);
    }
}

void encodeTransfer(float* rgba, std::size_t pixels, TransferFunction tf, CpuBackend backend) noexcept {
    if (tf == TransferFunction::srgb) {
        simd::kernels(backend).encodeSrgbRgba(rgba, pixels);
    }
}

void applyColorMatrix(float* rgba, std::size_t pixels, const Matrix3& m, CpuBackend backend) noexcept {
    simd::kernels(backend).transformRgb(rgba, pixels, m.m);
}

void convertColorSpacePixels(float* rgba, std::size_t pixels, ColorSpace from, ColorSpace to,
                             CpuBackend backend) noexcept {
    if (from == to || from == ColorSpace::data || to == ColorSpace::data) {
        return;
    }
    decodeTransfer(rgba, pixels, transferFunctionOf(from), backend);
    const ColorPrimaries pf = colorPrimariesOf(from);
    const ColorPrimaries pt = colorPrimariesOf(to);
    if (pf != pt) {
        detail::makeFinite(rgba, pixels * 4); // the matrix has negative terms: inf would give NaN
        applyColorMatrix(rgba, pixels, colorConversionMatrix(pf, pt), backend);
    }
    encodeTransfer(rgba, pixels, transferFunctionOf(to), backend);
}

Status convertColorSpace(Image& image, ColorSpace target, CpuBackend backend) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::convertColorSpace");
    if (image.format() != PixelFormat::rgba32Float) {
        return Status(StatusCode::invalidArgument, "convertColorSpace requires an rgba32Float image");
    }
    const ColorSpace from = image.colorSpace();
    if (from == target || from == ColorSpace::data || target == ColorSpace::data) {
        // Non-color data is never converted; relabeling color data as `data` is allowed.
        image.setColorSpace(from == ColorSpace::data ? from : target);
        return Status::success();
    }
    for (std::uint32_t layer = 0; layer < image.layers(); ++layer) {
        for (std::uint32_t mip = 0; mip < image.mipLevels(); ++mip) {
            const std::size_t pixels = image.data(layer, mip).size() / 16;
            convertColorSpacePixels(image.pixelsF(layer, mip), pixels, from, target, backend);
        }
    }
    image.setColorSpace(target);
    return Status::success();
}

Status convertToColorSpace(const Image& src, ColorSpace target, Image& out, CpuBackend backend) {
    CYTEXYR_TRACE_SCOPE("CyTexyr::convertToColorSpace");
    Image f;
    CYTEXYR_RETURN_IF_ERROR(toRgba32f(src, f));
    CYTEXYR_RETURN_IF_ERROR(convertColorSpace(f, target, backend));
    out = std::move(f);
    return Status::success();
}

} // namespace cytexyr
