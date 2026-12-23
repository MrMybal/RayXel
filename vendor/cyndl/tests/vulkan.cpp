// SPDX-License-Identifier: MIT
#include "../tools/lab.hpp"
#include "images.hpp"
using namespace lab;
using B = cynnl::ExecutionBackend;
// Poles of one pixel in front of the sky, away from every low-resolution point:
// each of their pixels needs a prediction of its own.
void poles(Lab& lab, VkNdlSession& session, const CpuNdlSession& model, LightCond light,
           InferPath inlined, float tolerance) {
    const auto scene = read<GBuffer>(lab.g);
    Vector<GBuffer> g(lab.n);
    for (uint i = 0; i < lab.n; i += i % lab.size.width == 48 ? 1 : 8)
        g[i] = scene[lab.n / 2];
    check(lab.g.uploadHost(g.data(), lab.g.size()));
    const auto full = model.renderLighting(lab.size, g, light);
    for (auto scale : {Resolution::Half, Resolution::Quarter})
        for (auto path : {InferPath::Batch, inlined}) {
            const auto cpu = model.renderLighting(lab.size, g, light, {scale});
            const auto gpu = lab.render(session, light, scale, path);
            for (uint i = 0; i < lab.n; ++i) {
                const auto want = full.pixels[i].litHDR;
                const auto d = gpu[i].litHDR - want, e = cpu.pixels[i].litHDR - want;
                ensure(dot(d, d) < tolerance * tolerance && dot(e, e) < 1e-10f,
                       "Thin object against the sky");
            }
        }
    if (session.network().activeInferBackend() == B::GpuFp16) {
        // Room for eight of these pixels only: the others stay black. The last
        // column holds low-resolution points, which light it.
        const uint room = 8;
        auto o = lab.options(model.config());
        o.inferBackend = B::GpuFp16;
        o.maxInferBatchSize = reduced(lab.size, Resolution::Quarter).count() + room;
        VkNdlSession tight(lab.ctx, o);
        lab.device.upload(tight, model);
        const auto gpu = lab.render(tight, light, Resolution::Quarter);
        uint lit = 0;
        for (uint i = 0; i < lab.n; ++i) {
            const auto d = gpu[i].litHDR - full.pixels[i].litHDR, black = gpu[i].litHDR - g[i].emissive;
            const bool right = dot(d, d) < tolerance * tolerance;
            ensure(right || dot(black, black) == 0, "Thin pixel beyond the capacity");
            lit += g[i].depth > 0 && i % lab.size.width != 48 && right;
        }
        ensure(lit == room, "Thin pixels within the capacity");
    }
    check(lab.g.uploadHost(scene.data(), lab.g.size()));
}
void parity(Headless& device) {
    Lab lab(device, {49, 27});
    auto caps = lab.ctx.capabilities();
    Config c{Preset::Lite};
    CpuNdlSession model(c);
    auto g = scene::gbuffer(lab.size);
    auto l = scene::lighting(.5f);
    for (uint i = 0; i < 24; i++)
        model.train(scene::samples(g, l, 256, i));
    for (auto backend : {B::GpuFp16, B::GpuDp4a, B::GpuCoopMat, B::GpuCoopVec}) {
        if ((backend == B::GpuDp4a && !caps.supportsDp4a) ||
            (backend == B::GpuCoopMat && !caps.canUseCoopMat16x16x16) ||
            (backend == B::GpuCoopVec && !caps.supportsCoopVec)) {
            std::cout << "unavailable " << cynnl::executionBackendName(backend) << std::endl;
            continue;
        }
        auto o = lab.options(c);
        o.inferBackend = backend;
        o.imageInference = backend == B::GpuFp16 && caps.supportsStorageImageWriteWithoutFormat &&
                           caps.limits.maxPushConstantsSize >= 224;
        o.inlineBda = (backend == B::GpuFp16 || backend == B::GpuCoopVec) && caps.supportsInt64 &&
                      caps.supportsBufferDeviceAddress;
        std::cout << "creating " << cynnl::executionBackendName(backend) << std::endl;
        VkNdlSession session(lab.ctx, o);
        lab.prepare(session, model);
        auto surfaces = read<GBuffer>(lab.g);
        ensure(session.network().activeInferBackend() == backend &&
                   session.network().isFusedInferenceActive(),
               "Backend fallback");
        for (auto scale : {Resolution::Full, Resolution::Half, Resolution::Quarter}) {
            auto cpu = model.renderLighting(lab.size, surfaces, l, {scale, true});
            auto gpu = lab.render(session, l, scale);
            auto error = rmse(cpu.pixels, gpu, false);
            std::cout << "parity " << cynnl::executionBackendName(backend) << " x" << uint(scale)
                      << " HDR RMSE=" << error << std::endl;
            ensure(error < (backend == B::GpuDp4a ? .05 : .01), "Batch parity");
            if (o.inlineBda && scale == Resolution::Full) {
                auto path = backend == B::GpuFp16 ? InferPath::InlineFp16 : InferPath::InlineCoopVec;
                double e = rmse(cpu.pixels, lab.render(session, l, scale, path), false);
                std::cout << "inline BDA HDR RMSE=" << e << std::endl;
                ensure(e < .01, "Inline BDA parity");
            }
        }
        poles(lab, session, model, l,
              !o.inlineBda ? InferPath::Batch
              : backend == B::GpuFp16 ? InferPath::InlineFp16
                                      : InferPath::InlineCoopVec,
              backend == B::GpuDp4a ? .1f : .02f);
        if (backend == B::GpuFp16) {
            auto reference = lab.reference(session, l);
            Image zeros(lab.n);
            check(lab.out.uploadHost(zeros.data(), lab.out.size()));
            session.beginFrame(0);
            device.submit([&](auto cmd) {
                session.recordReference(cmd, lab.size, lab.g.slice(), lab.out.slice(), l, 256, 8, 3, 5);
                lab.ctx.barrierToHost(cmd);
            });
            auto strip = read<Pixel>(lab.out);
            for (uint i = 0; i < lab.n; ++i) {
                auto row = i / lab.size.width;
                if (row < 3 || row >= 8)
                    reference[i] = zeros[i];
            }
            ensure(rmse(strip, reference, false) < 1e-6, "Reference row bounds or seeds");
            if (o.imageInference)
                imageParity(lab, session, model, surfaces[lab.n / 2], l);
            else
                std::cout << "unavailable recordInferImages" << std::endl;
            uint n = lab.batch;
            auto count = buffer(lab.ctx, 4, true);
            check(count.uploadHost(&n, 4));
            auto input = buffer(lab.ctx, n * 11 * 4, true), output = buffer(lab.ctx, n * sizeof(Lobes), true);
            Vector<float> x;
            for (uint i = 0; i < n; ++i) {
                auto a = pack(c, surfaces[i], l);
                x.insert(x.end(), a.begin(), a.begin() + 11);
            }
            check(input.uploadHost(x.data(), input.size()));
            session.beginFrame(0);
            device.submit([&](auto cmd) {
                session.recordInferIndirect(cmd, input.slice(), output.slice(), count.slice(), n);
                session.recordTrace(cmd, lab.size, lab.g.slice(), lab.samples.slice(), {l, n});
                session.recordTrain(cmd, lab.samples.slice(), n, 1, count.slice());
                lab.ctx.barrierToHost(cmd);
            });
            auto y = read<Lobes>(output);
            auto ref = model.renderLighting(lab.size, surfaces, l, {Resolution::Full, true});
            for (uint i = 0; i < n; ++i) {
                auto e = y[i].diffuseIncident - ref.split[i].diffuseIncident;
                ensure(dot(e, e) < .001f, "Indirect inference");
            }
            auto state =
                take(session.network().readTrainState(device.host().queue(), device.host().commandPool()));
            ensure(state.lastStepApplied && state.lastSampleCount == n, "Indirect training");
        }
    }
}
int main(int argc, char** argv) try {
    Headless device(argc > 1 ? argv[1] : "");
    std::cout << device.context().capabilities().deviceName << std::endl;
    parity(device);
    Lab lab(device, {240, 144});
    auto on = live(lab, true), off = live(lab, false);
    ensure(on.stable < on.first && on.finalError < on.jump, "Online convergence");
    ensure(on.flicker < off.flicker, "EMA stability");
    auto file = "test-baked-" + std::to_string(device.context().capabilities().vendorId) + ".cyndl";
    bakeScene(device, lab.size, 640, file);
    conditioned(lab, file);
    std::filesystem::remove(file);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
