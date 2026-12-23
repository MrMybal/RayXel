// Copyright (c) 2026 CyBSSRDF Contributors
// SPDX-License-Identifier: MIT

#include "cybssrdf/core/scene.hpp"

#include "cybssrdf/core/burley.hpp"
#include "cybssrdf/core/features.hpp"
#include "cybssrdf/core/lobes.hpp"
#include "cybssrdf/core/model.hpp"
#include "cybssrdf/core/random_walk.hpp"
#include "cybssrdf/core/session_cpu.hpp"

#include "cynnl/core/thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace cybssrdf {

namespace {

// ACES Narkowicz filmic tone map + sRGB OETF
inline float acesChannel(float x) noexcept {
    const float a = 2.51f;
    const float b = 0.03f;
    const float c = 2.43f;
    const float d = 0.59f;
    const float e = 0.14f;
    return std::clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0f, 1.0f);
}

inline uint8_t linearToSrgb8(float v) noexcept {
    const float c = std::clamp(v, 0.0f, 1.0f);
    const float s = (c <= 0.0031308f) ? (12.92f * c) : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
    return static_cast<uint8_t>(std::clamp(std::lround(s * 255.0f), 0l, 255l));
}

inline uint32_t hashU32(uint32_t x) noexcept {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

inline float rngNext(uint32_t& s) noexcept {
    s = hashU32(s + 0x9e3779b9u);
    return static_cast<float>(s & 0x00ffffffu) * (1.0f / 16777216.0f);
}

struct SceneHit {
    bool hit = false;
    float t = 1e30f;
    Vec3 p{};
    Vec3 n{0.0f, 1.0f, 0.0f};
    SceneObjectId obj = SceneObjectId::None;
    OpticalParams optical{};
    LocalGeometryDescriptor geom{};
    GeometryParams rwGeom{};
};

// Backlit validation scene geometry, in metres (matches shaders/kernels/bssrdf_render_scene.slang identically):
//   Y up, camera at (0, 0.06, 0.34) looking at (0, 0.045, 0)
//   Object 0: SkinSphere centered at (-0.095, 0.046, 0.0), R = 0.046
//   Object 1: SkinEarWedge centered at (0.0, 0.052, 0.0), thin fin/wedge (X in [-0.036, 0.036], Y in [0.002, 0.102])
//             Front plane z = +0.004, sloped back plane z = -0.004 + 0.08 * (0.036 - x) => thickness varies smoothly
//             from ~0.0014 m at thin left/top rim to ~0.011 m at thick base!
//   Object 2: WaxCylinder centered at (+0.095, y in [0.0, 0.095], 0.0), R = 0.032
//   Object 3: MarblePedestal plane y = 0.0
SceneHit traceScene(const Vec3& ro, const Vec3& rd) noexcept {
    SceneHit best{};

    // 0. SkinSphere at (-0.095, 0.046, 0.0), R = 0.046
    {
        const Vec3 center{-0.095f, 0.046f, 0.0f};
        const float r = 0.046f;
        const Vec3 oc = ro - center;
        const float b = dot(oc, rd);
        const float c = dot(oc, oc) - r * r;
        const float disc = b * b - c;
        if (disc >= 0.0f) {
            const float t = -b - std::sqrt(disc);
            if (t > 1e-5f && t < best.t) {
                best.hit = true;
                best.t = t;
                best.p = ro + rd * t;
                best.n = normalize(best.p - center);
                best.obj = SceneObjectId::SkinSphere;
                best.optical = getMaterialPreset(MaterialPreset::HumanSkin, kMeterUnits);
                best.rwGeom = GeometryParams{};
                best.rwGeom.shape = static_cast<uint32_t>(GeometryShape::Sphere);
                best.rwGeom.radius = r;
                best.geom = describeGeometry(best.rwGeom);
            }
        }
    }

    // 1. SkinEarWedge: tapered thin ear/fin box with sloped back face
    //    X in [-0.038, 0.038], Y in [0.001, 0.102], front z <= zFront(x)=0.002, back z >= zBack(x)
    //    Thickness h(x) = 0.0012 + 0.14 * (x + 0.038) => 1.2 mm (very thin ear tip) to 11.8 mm (base)!
    {
        const float xMin = -0.038f, xMax = 0.038f;
        const float yMin = 0.001f, yMax = 0.102f;
        const float zFront = 0.002f;
        const float slope = 0.14f;
        // Back plane: z - (zFront - (0.0012 + slope * (x - xMin))) >= 0
        // => z + slope * x >= zFront - 0.0012 + slope * xMin = 0.0008 - 0.00532 = -0.00452
        const float backC = zFront - 0.0012f + slope * xMin;
        const float invNBack = 1.0f / std::sqrt(1.0f + slope * slope);
        const Vec3 nBack{-slope * invNBack, 0.0f, -invNBack};

        // Slab intersection of 6 half-spaces
        float tEnter = 1e-5f;
        float tExit = best.t;
        Vec3 enterN{0.0f, 0.0f, 1.0f};
        auto clipPlane = [&](const Vec3& nOut, float dPlane) -> bool {
            // Inside: dot(nOut, p) <= dPlane
            const float num = dPlane - dot(nOut, ro);
            const float den = dot(nOut, rd);
            if (std::abs(den) < 1e-8f) {
                return num >= 0.0f;
            }
            const float t = num / den;
            if (den < 0.0f) {
                if (t > tEnter) {
                    tEnter = t;
                    enterN = nOut;
                }
            } else {
                if (t < tExit) {
                    tExit = t;
                }
            }
            return tEnter <= tExit;
        };

        bool ok = clipPlane({-1.0f, 0.0f, 0.0f}, -xMin)
               && clipPlane({ 1.0f, 0.0f, 0.0f},  xMax)
               && clipPlane({ 0.0f,-1.0f, 0.0f}, -yMin)
               && clipPlane({ 0.0f, 1.0f, 0.0f},  yMax)
               && clipPlane({ 0.0f, 0.0f, 1.0f},  zFront)
               && clipPlane(nBack, -backC * invNBack);
        if (ok && tEnter > 1e-5f && tEnter < best.t) {
            const Vec3 hp = ro + rd * tEnter;
            // Elliptical ear silhouette mask inside the wedge box for clean organic look
            const float u = hp.x / 0.038f;
            const float v = (hp.y - 0.0515f) / 0.0505f;
            if (u * u + v * v <= 1.0f) {
                best.hit = true;
                best.t = tEnter;
                best.p = hp;
                best.n = enterN;
                best.obj = SceneObjectId::SkinEarWedge;
                best.optical = getMaterialPreset(MaterialPreset::HumanSkin, kMeterUnits);
                const float localThick = std::max(0.0010f, 0.0012f + slope * (hp.x - xMin));
                best.rwGeom = GeometryParams{};
                best.rwGeom.shape = static_cast<uint32_t>(GeometryShape::ThinWedge);
                best.rwGeom.thickness = localThick;
                best.rwGeom.wedgeSlope = slope;
                best.geom = describeGeometry(best.rwGeom);
            }
        }
    }

    // 2. WaxCylinder at (+0.095, y in [0, 0.095], 0.0), R = 0.032
    {
        const float cx = 0.095f;
        const float r = 0.032f;
        const float yMax = 0.095f;
        const float ox = ro.x - cx;
        const float oz = ro.z;
        const float a = rd.x * rd.x + rd.z * rd.z;
        if (a > 1e-10f) {
            const float b = ox * rd.x + oz * rd.z;
            const float c = ox * ox + oz * oz - r * r;
            const float disc = b * b - a * c;
            if (disc >= 0.0f) {
                const float t = (-b - std::sqrt(disc)) / a;
                if (t > 1e-5f && t < best.t) {
                    const Vec3 hp = ro + rd * t;
                    if (hp.y >= 0.0f && hp.y <= yMax) {
                        best.hit = true;
                        best.t = t;
                        best.p = hp;
                        best.n = normalize(Vec3{hp.x - cx, 0.0f, hp.z});
                        best.obj = SceneObjectId::WaxCylinder;
                        best.optical = getMaterialPreset(MaterialPreset::CandleWax, kMeterUnits);
                        best.rwGeom = GeometryParams{};
                        best.rwGeom.shape = static_cast<uint32_t>(GeometryShape::Cylinder);
                        best.rwGeom.radius = r;
                        best.geom = describeGeometry(best.rwGeom);
                    }
                }
            }
        }
        // Top cap y = yMax
        if (std::abs(rd.y) > 1e-6f) {
            const float tCap = (yMax - ro.y) / rd.y;
            if (tCap > 1e-5f && tCap < best.t) {
                const Vec3 hp = ro + rd * tCap;
                const float dx = hp.x - cx;
                if (dx * dx + hp.z * hp.z <= r * r) {
                    best.hit = true;
                    best.t = tCap;
                    best.p = hp;
                    best.n = {0.0f, 1.0f, 0.0f};
                    best.obj = SceneObjectId::WaxCylinder;
                    best.optical = getMaterialPreset(MaterialPreset::CandleWax, kMeterUnits);
                    best.rwGeom = GeometryParams{};
                    best.rwGeom.shape = static_cast<uint32_t>(GeometryShape::ThinSlab);
                    best.rwGeom.thickness = 0.025f;
                    best.geom = describeGeometry(best.rwGeom);
                }
            }
        }
    }

    // 3. MarblePedestal plane y = 0
    if (rd.y < -1e-6f) {
        const float t = -ro.y / rd.y;
        if (t > 1e-5f && t < best.t) {
            const Vec3 hp = ro + rd * t;
            if (hp.x * hp.x + hp.z * hp.z < 0.45f * 0.45f) {
                best.hit = true;
                best.t = t;
                best.p = hp;
                best.n = {0.0f, 1.0f, 0.0f};
                best.obj = SceneObjectId::MarblePedestal;
                best.optical = getMaterialPreset(MaterialPreset::WhiteMarble, kMeterUnits);
                best.rwGeom = GeometryParams{};
                best.rwGeom.shape = static_cast<uint32_t>(GeometryShape::SemiInfiniteSlab);
                best.geom = describeGeometry(best.rwGeom);
            }
        }
    }

    return best;
}

// Evaluates analytical backlit lighting irradiance at a surface point (p, n).
// Strong warm backlight from behind (0, 0.08, -0.35) + soft front-top key + ambient sky.
Vec3 evalIrradiance(const Vec3& p, const Vec3& n) noexcept {
    const Vec3 backLightDir = normalize(Vec3{0.0f, 0.08f, -0.35f} - p);
    const Vec3 backLightRad{5.8f, 4.1f, 2.7f};

    const Vec3 frontLightDir = normalize(Vec3{0.18f, 0.25f, 0.35f} - p);
    const Vec3 frontLightRad{1.15f, 1.12f, 1.18f};

    const Vec3 ambient{0.08f, 0.09f, 0.11f};

    const float ndlBack = std::max(0.0f, dot(n, backLightDir));
    const float ndlFront = std::max(0.0f, dot(n, frontLightDir));
    return ambient + backLightRad * ndlBack + frontLightRad * ndlFront;
}

Vec3 evalBackground(const Vec3& rd) noexcept {
    const float t = std::clamp(0.5f * (rd.y + 1.0f), 0.0f, 1.0f);
    Vec3 sky = Vec3{0.03f, 0.035f, 0.045f} * (1.0f - t) + Vec3{0.07f, 0.09f, 0.13f} * t;
    const Vec3 sunDir = normalize(Vec3{0.0f, 0.08f, -0.35f});
    const float sun = std::pow(std::max(0.0f, dot(rd, sunDir)), 48.0f);
    return sky + Vec3{3.0f, 2.1f, 1.3f} * sun;
}

} // namespace

SceneImageMetrics computeImageMetrics(std::span<const float> refRgb,
                                      std::span<const float> testRgb,
                                      uint32_t width,
                                      uint32_t height,
                                      std::span<const uint8_t> backlitMask) noexcept {
    const size_t nPix = static_cast<size_t>(width) * static_cast<size_t>(height);
    if (nPix == 0u || refRgb.size() < nPix * 3u || testRgb.size() < nPix * 3u) {
        return {};
    }

    double sumSq = 0.0;
    double sumRelSq = 0.0;
    double backSq = 0.0;
    double backRelSq = 0.0;
    uint32_t backCount = 0u;
    const bool hasMask = (backlitMask.size() >= nPix);

    for (size_t i = 0u; i < nPix; ++i) {
        double pixSq = 0.0;
        double pixRelSq = 0.0;
        for (size_t c = 0u; c < 3u; ++c) {
            const double r = static_cast<double>(refRgb[i * 3u + c]);
            const double t = static_cast<double>(testRgb[i * 3u + c]);
            const double diff = t - r;
            const double rTm = static_cast<double>(acesChannel(static_cast<float>(r)));
            const double tTm = static_cast<double>(acesChannel(static_cast<float>(t)));
            const double diffTm = tTm - rTm;
            pixSq += diffTm * diffTm;
            pixRelSq += (diff * diff) / (r * r + 0.01);
        }
        pixSq /= 3.0;
        pixRelSq /= 3.0;
        sumSq += pixSq;
        sumRelSq += pixRelSq;
        if (hasMask && backlitMask[i] != 0u) {
            backSq += pixSq;
            backRelSq += pixRelSq;
            ++backCount;
        }
    }

    SceneImageMetrics m{};
    const double mse = sumSq / static_cast<double>(nPix);
    m.psnrDb = (mse > 1e-12) ? (10.0 * std::log10(1.0 / mse)) : 99.0;
    m.relMse = sumRelSq / static_cast<double>(nPix);
    m.backlitPixelCount = backCount;
    if (backCount > 0u) {
        const double bMse = backSq / static_cast<double>(backCount);
        m.backlitPsnrDb = (bMse > 1e-12) ? (10.0 * std::log10(1.0 / bMse)) : 99.0;
        m.backlitRelMse = backRelSq / static_cast<double>(backCount);
    }
    return m;
}

Status writeHdrPpm(const std::filesystem::path& path,
                   std::span<const float> linearRgb,
                   uint32_t width,
                   uint32_t height,
                   float exposure) {
    const size_t nPix = static_cast<size_t>(width) * static_cast<size_t>(height);
    if (nPix == 0u || linearRgb.size() < nPix * 3u) {
        return Status::error(StatusCode::InvalidArgument, "writeHdrPpm: invalid dimensions or buffer");
    }
    std::error_code ec;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        return Status::error(StatusCode::IoError, "writeHdrPpm: cannot open " + path.string());
    }
    const std::string header = "P6\n" + std::to_string(width) + " " + std::to_string(height) + "\n255\n";
    ofs.write(header.data(), static_cast<std::streamsize>(header.size()));

    std::vector<uint8_t> rgb8(nPix * 3u);
    for (size_t i = 0u; i < nPix * 3u; ++i) {
        rgb8[i] = linearToSrgb8(acesChannel(std::max(0.0f, linearRgb[i] * exposure)));
    }
    ofs.write(reinterpret_cast<const char*>(rgb8.data()), static_cast<std::streamsize>(rgb8.size()));
    if (!ofs.good()) {
        return Status::error(StatusCode::IoError, "writeHdrPpm: write error");
    }
    return Status::success();
}

Status writeErrorHeatmapPpm(const std::filesystem::path& path,
                            std::span<const float> refRgb,
                            std::span<const float> testRgb,
                            uint32_t width,
                            uint32_t height,
                            float scale) {
    const size_t nPix = static_cast<size_t>(width) * static_cast<size_t>(height);
    if (nPix == 0u || refRgb.size() < nPix * 3u || testRgb.size() < nPix * 3u) {
        return Status::error(StatusCode::InvalidArgument, "writeErrorHeatmapPpm: invalid inputs");
    }
    std::vector<float> heat(nPix * 3u, 0.0f);
    for (size_t i = 0u; i < nPix; ++i) {
        float err = 0.0f;
        for (size_t c = 0u; c < 3u; ++c) {
            const float r = refRgb[i * 3u + c];
            const float t = testRgb[i * 3u + c];
            err += std::abs(t - r) / (std::abs(r) + 0.05f);
        }
        const float v = std::clamp((err / 3.0f) * scale, 0.0f, 1.0f);
        // Inferno-inspired false color ramp (dark blue -> purple -> orange -> bright yellow)
        heat[i * 3u + 0u] = std::clamp(1.6f * v, 0.0f, 1.0f);
        heat[i * 3u + 1u] = std::clamp(2.0f * (v - 0.35f), 0.0f, 1.0f);
        heat[i * 3u + 2u] = std::clamp(1.2f * (0.65f - std::abs(v - 0.35f)), 0.0f, 1.0f);
    }
    return writeHdrPpm(path, heat, width, height, 1.0f);
}

void renderBacklitSceneCpu(const SceneRenderParams& params,
                           SceneRenderMethod method,
                           const BssrdfModel* model,
                           std::span<float> outLinearRgb,
                           std::span<uint8_t> outBacklitMask) {
    const uint32_t w = params.width;
    const uint32_t h = params.height;
    const uint32_t nPix = w * h;
    if (nPix == 0u || outLinearRgb.size() < static_cast<size_t>(nPix) * 3u) {
        return;
    }

    const Vec3 camPos = params.closeupEar ? Vec3{0.0f, 0.052f, 0.145f} : Vec3{0.0f, 0.062f, 0.33f};
    const Vec3 camTarget = params.closeupEar ? Vec3{0.0f, 0.052f, 0.0f} : Vec3{0.0f, 0.048f, 0.0f};
    const Vec3 fwd = normalize(camTarget - camPos);
    const Vec3 right = normalize(cross(fwd, Vec3{0.0f, 1.0f, 0.0f}));
    const Vec3 up = cross(right, fwd);
    const float aspect = static_cast<float>(w) / static_cast<float>(h);
    const float fovScale = params.closeupEar ? 0.42f : 0.48f;

    RandomWalkConfig rwCfg{};
    rwCfg.maxBounces = params.maxRwBounces;

    cynnl::parallelFor(h, [&](uint32_t yBegin, uint32_t yEnd, uint32_t) {
        // Per-thread CPU workspace if neural
        CpuBssrdfSession sess;
        if ((method == SceneRenderMethod::CyBssrdfMode1 || method == SceneRenderMethod::CyBssrdfMode2) && model && model->valid()) {
            auto sRes = CpuBssrdfSession::create(model, CpuBssrdfSessionCreateInfo{Backend::NeuralCpu, 16u});
            if (sRes.ok()) {
                sess = std::move(sRes.value());
            }
        }

        for (uint32_t y = yBegin; y < yEnd; ++y) {
            for (uint32_t x = 0u; x < w; ++x) {
                const uint32_t pixIdx = y * w + x;
                uint32_t rng = hashU32(pixIdx * 1664525u ^ params.seed);

                const float ndcX = ((static_cast<float>(x) + 0.5f) / static_cast<float>(w) * 2.0f - 1.0f) * aspect * fovScale;
                const float ndcY = (1.0f - (static_cast<float>(y) + 0.5f) / static_cast<float>(h) * 2.0f) * fovScale;
                const Vec3 rd = normalize(fwd + right * ndcX + up * ndcY);

                const SceneHit hit = traceScene(camPos, rd);
                if (outBacklitMask.size() >= nPix) {
                    outBacklitMask[pixIdx] = (hit.hit && (hit.obj == SceneObjectId::SkinEarWedge || hit.obj == SceneObjectId::WaxCylinder)) ? 1u : 0u;
                }

                if (!hit.hit) {
                    const Vec3 bg = evalBackground(rd);
                    outLinearRgb[pixIdx * 3u + 0u] = bg.x;
                    outLinearRgb[pixIdx * 3u + 1u] = bg.y;
                    outLinearRgb[pixIdx * 3u + 2u] = bg.z;
                    continue;
                }

                Vec3 t{}, b{};
                buildOrthonormalBasis(hit.n, t, b);
                const Vec3 woWorld = -rd;
                const LocalSurfaceQuery q = makeSurfaceQuery(
                    hit.optical, hit.n, t, b, woWorld,
                    hit.geom.kappa1, hit.geom.kappa2, hit.geom.thickness, hit.geom.thicknessAvg);

                // Specular dielectric reflection (energy-conserving complement of Fresnel T12)
                const float fSpec = fresnelDielectric(std::max(0.0f, dot(hit.n, woWorld)), hit.optical.ior);
                const Vec3 reflDir = normalize(rd - hit.n * (2.0f * dot(rd, hit.n)));
                const Vec3 specRad = evalBackground(reflDir) * fSpec;

                Vec3 sssRad{};
                if (method == SceneRenderMethod::RandomWalkGt) {
                    uint64_t rwRng = (static_cast<uint64_t>(rng) << 32) | static_cast<uint64_t>(pixIdx + 1u);
                    const uint32_t spp = std::max(params.spp, 1u);
                    for (uint32_t s = 0u; s < spp; ++s) {
                        const RandomWalkPathResult path = traceRandomWalkSingle(
                            hit.optical, hit.rwGeom, q.viewLocal, rwRng, rwCfg);
                        if (path.exited) {
                            const Vec3 entryPosWorld = hit.p + t * path.exitPosition.x + b * path.exitPosition.y + hit.n * path.exitPosition.z;
                            const Vec3 entryNWorld = normalize(t * path.exitNormal.x + b * path.exitNormal.y + hit.n * path.exitNormal.z);
                            sssRad += path.throughput * evalIrradiance(entryPosWorld, entryNWorld);
                        }
                    }
                    sssRad = sssRad / static_cast<float>(spp);
                } else {
                    DecodedBssrdfParams dec{};
                    if (method == SceneRenderMethod::AnalyticalBurley || !sess.valid()) {
                        dec = evalBurleyFallback(q);
                    } else {
                        const LocalSurfaceQuery qa[1] = {q};
                        DecodedBssrdfParams da[1] = {};
                        (void)sess.evalDecodedBatch(qa, da);
                        dec = da[0];
                    }

                    const Vec3 backPos = hit.p - hit.n * std::min(hit.geom.thickness, 0.25f);
                    const Vec3 irrBack = evalIrradiance(backPos, -hit.n);

                    if (method == SceneRenderMethod::CyBssrdfMode2) {
                        const RealTimeEvalResult rt = evalRealTimeMode(dec, hit.optical.referenceMfp());
                        const Vec3 irrFront = evalIrradiance(hit.p, hit.n);
                        sssRad = rt.frontReflectance * irrFront + rt.backlitTransmittance * irrBack;
                    } else {
                        // Mode 1 (1 probe per sample) or Burley baseline
                        const uint32_t spp = std::max(params.spp, 1u);
                        for (uint32_t s = 0u; s < spp; ++s) {
                            const float u0 = rngNext(rng);
                            const float u1 = rngNext(rng);
                            const float u2 = rngNext(rng);
                            const float u3 = rngNext(rng);
                            const PathTraceSample pts = samplePathTraceSurrogate(dec, hit.optical.referenceMfp(), u0, u1, u2, u3);
                            const Vec3 frontPos = hit.p + t * pts.tangentOffsetWorld.x + b * pts.tangentOffsetWorld.y;
                            const Vec3 irrFront = evalIrradiance(frontPos, hit.n);
                            sssRad += pts.frontTransmittance * irrFront + pts.backlitTransmittance * irrBack;
                        }
                        sssRad = sssRad / static_cast<float>(spp);
                    }
                }

                const Vec3 total = specRad + sssRad;
                outLinearRgb[pixIdx * 3u + 0u] = total.x;
                outLinearRgb[pixIdx * 3u + 1u] = total.y;
                outLinearRgb[pixIdx * 3u + 2u] = total.z;
            }
        }
    });
}

} // namespace cybssrdf
