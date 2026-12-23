#include "rayxel/render/RenderSession.h"

#ifdef RAYXEL_HAS_OIDN
#include <OpenImageDenoise/oidn.hpp>
#include <algorithm>
#include <cmath>
#endif

namespace rayxel::render {

#ifndef RAYXEL_HAS_OIDN

bool RenderSession::hasOidn() noexcept { return false; }
Status RenderSession::denoiseOidn(bool, bool, bool) {
    return Status::error(StatusCode::UnsupportedFeature, "Build RayXel with RAYXEL_ENABLE_OIDN=ON");
}

#else

// Scope the device, network and buffers to one session and resolution.
// Repeated still frames reuse model weights but never reuse image content.
struct RenderSession::OidnState {
    oidn::DeviceRef device;
    oidn::BufferRef color, albedo, normal;
    oidn::FilterRef beauty, preAlbedo, preNormal;
    std::string backend;
    bool cpuOnly = false;
    bool fast = false;
    bool rawNative = false;
    usize bytes = 0;

    Status check(bool valid = true) {
        const char* message = nullptr;
        auto error = device ? device.getError(message) : oidn::getError(message);
        if (error == oidn::Error::None && valid) return Status::ok();
        return Status::error(StatusCode::InternalError, std::string("OIDN: ") +
                             (message ? message : "resource creation failed"));
    }

    Status initialize(u32 width, u32 height, bool guides, bool cpu, bool useFast) {
        cpuOnly = cpu;
        fast = useFast;
        bytes = static_cast<usize>(width) * height * 4 * sizeof(f32);
        device = oidn::newDevice(cpu ? oidn::DeviceType::CPU : oidn::DeviceType::Default);
        if (!device) return check(false);
        device.commit();
        if (auto st = check(); !st) return st;
        switch (device.get<oidn::DeviceType>("type")) {
        case oidn::DeviceType::CPU: backend = "CPU"; break;
        case oidn::DeviceType::CUDA: backend = "CUDA"; break;
        case oidn::DeviceType::HIP: backend = "HIP"; break;
        case oidn::DeviceType::SYCL: backend = "SYCL"; break;
        case oidn::DeviceType::Metal: backend = "Metal"; break;
        default: backend = "default"; break;
        }

        auto bind = [&](oidn::FilterRef& filter, const char* name, const oidn::BufferRef& buf) {
            filter.setImage(name, buf, oidn::Format::Float3, width, height, 0, 4 * sizeof(f32));
        };
        auto make = [&](oidn::FilterRef& filter, oidn::BufferRef& buffer, const char* name) {
            buffer = device.newBuffer(bytes);
            if (!buffer) return check(false);
            filter = device.newFilter("RT");
            if (!filter) return check(false);
            bind(filter, name, buffer);
            bind(filter, "output", buffer);
            filter.set("quality", fast ? oidn::Quality::Fast : oidn::Quality::High);
            return check();
        };
        if (auto st = make(beauty, color, "color"); !st) return st;
        beauty.set("hdr", true);
        if (guides) {
            if (fast) {
                // Raw guides go straight into the beauty network. No two auxiliary networks.
                albedo = device.newBuffer(bytes);
                normal = device.newBuffer(bytes);
                if (auto st = check(albedo && normal); !st) return st;
            } else {
                if (auto st = make(preAlbedo, albedo, "albedo"); !st) return st;
                if (auto st = make(preNormal, normal, "normal"); !st) return st;
                preAlbedo.commit();
                preNormal.commit();
                if (auto st = check(); !st) return st;
            }
            bind(beauty, "albedo", albedo);
            bind(beauty, "normal", normal);
            beauty.set("cleanAux", !fast);
        }
        beauty.commit();
        return check();
    }

    Status run(std::vector<f32>& rgba, const std::vector<f32>& alb, const std::vector<f32>& nrm) {
        color.write(0, bytes, rgba.data());
        if (auto st = check(); !st) return st;
        if (albedo) {
            albedo.write(0, bytes, alb.data());
            normal.write(0, bytes, nrm.data());
            if (auto st = check(); !st) return st;
            if (!fast) {
                preAlbedo.execute();
                preNormal.execute();
                if (auto st = check(); !st) return st;
            }
        }
        beauty.execute();
        if (auto st = check(); !st) return st;
        color.read(0, bytes, rgba.data());
        return check();
    }
};

bool RenderSession::hasOidn() noexcept { return true; }

Status RenderSession::denoiseOidn(bool forceCpu, bool fast, bool rawNative) {
    if (!initialized_ || forceReset_ || !texturesInitialized_ || stats_.accumulatedSamples == 0)
        return Status::error(StatusCode::GraphInvalidState, "OIDN requires a completed render step");
    if (rawNative && (traceWidth_ != allocWidth_ || traceHeight_ != allocHeight_))
        return Status::error(StatusCode::GraphInvalidState, "Raw OIDN needs native-resolution color and guides");
    const auto source = rawNative ? AovType::RawCombined : AovType::Combined;
    if (!oidnBackend_.empty()) {
        if (oidnState_ && fast == oidnState_->fast && rawNative == oidnState_->rawNative) return Status::ok();
        return Status::error(StatusCode::GraphInvalidState, "Render a new frame before changing OIDN quality or input");
    }

    std::vector<f32> rgba, albedo, normal;
    if (auto st = readRawAov(source, rgba, true); !st) return st;
    // Do not feed replicated half-resolution guides to the native-resolution RT filter.
    if (traceWidth_ == allocWidth_ && traceHeight_ == allocHeight_) {
        if (auto st = readRawAov(AovType::Albedo, albedo); !st) return st;
        if (auto st = readRawAov(AovType::Normal, normal); !st) return st;
        for (usize i = 0; i < rgba.size(); ++i) {
            albedo[i] = std::clamp(albedo[i], 0.0f, 1.0f);
            normal[i] = std::clamp(normal[i], -1.0f, 1.0f);
        }
    }

    auto apply = [&](bool cpu) {
        if (!oidnState_ || cpu != oidnState_->cpuOnly || fast != oidnState_->fast ||
            static_cast<bool>(oidnState_->albedo) != !albedo.empty()) {
            oidnState_ = std::make_shared<OidnState>();
            if (auto st = oidnState_->initialize(allocWidth_, allocHeight_, !albedo.empty(), cpu, fast); !st)
                return st;
        }
        return oidnState_->run(rgba, albedo, normal);
    };
    forceCpu |= oidnGpuFailed_;
    auto st = apply(forceCpu);
    if (!st && !forceCpu && oidnState_->backend != "CPU") {
        oidnState_.reset();
        oidnGpuFailed_ = true;
        if (auto read = readRawAov(source, rgba, true); !read) return read;
        st = apply(true);
    }
    if (!st) {
        oidnState_.reset();
        return st;
    }
    for (auto& v : rgba) {
        if (!std::isfinite(v)) return Status::error(StatusCode::ValidationError, "Non-finite OIDN output");
        v = std::max(v, 0.0f);
    }
    if (auto publish = publishOidn(rgba); !publish) return publish;
    oidnState_->rawNative = rawNative;
    oidnBackend_ = oidnState_->backend;
    hasInterpolatedFrame_ = false;
    return Status::ok();
}

#endif
} // namespace rayxel::render
