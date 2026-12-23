# SPDX-License-Identifier: MIT
"""Compile a local, instrumented headless RayXel client. The host checkout is read-only."""
import argparse
import json
from pathlib import Path
import subprocess

cli = argparse.ArgumentParser()
cli.add_argument("rayxel", type=Path)
args = cli.parse_args()
root = Path(__file__).resolve().parents[1]
rx = args.rayxel.resolve()
build = rx / "build/win64-clang-release"
out = root / "build/pilot"
out.mkdir(exist_ok=True, parents=True)
commands = json.loads((build / "compile_commands.json").read_text())
libs = (build / "build.ninja").read_text().split("build rayxel_cli.exe:",1)[1].split(
    "LINK_LIBRARIES = ",1)[1].splitlines()[0].split()


def rewrite(code, key, new):
    if code.count(key) != 1:
        raise ValueError(f"RayXel source changed near {key}")
    return code.replace(key, new)


session = (rx / "src/render/RenderSession.cpp").read_text(encoding="utf-8-sig")
session = rewrite(session, "d.usage = extra | rhi::BufferUsage::Storage",
                  "d.usage = extra | rhi::BufferUsage::TransferSrc | rhi::BufferUsage::Storage")
session = rewrite(session, "if (ndlPoints) dispatchNdl(pipeNdlTargets_", """
        extern neural::NdlBuffers pilotBuffers;
        pilotBuffers = ndlBuffers_;
        if (ndlPoints) dispatchNdl(pipeNdlTargets_""")
# Change the PT random stream for the held-out reference captures only.
session = rewrite(session, "p.sampleIndex = ndlFrame;",
                  "extern u32 pilotSalt; p.sampleIndex = ndlFrame + pilotSalt;")
session = rewrite(session, "if (auto st = neuralHub_->selectNdl(*cmd, ndlBuffers_, settings.width, settings.height, ndlPoints,",
    """extern std::vector<u32> pilotTile;
        if (auto st = neuralHub_->selectNdl(*cmd, ndlBuffers_, settings.width, settings.height, pilotTile.empty()? ndlPoints : 0u,""")
session = rewrite(session, "// Transition all AOV + display textures to General layout", """
    extern std::vector<u32> pilotTile;
    if (!pilotTile.empty()) {
        if (auto st = device_.uploadBuffer(ndlBuffers_.lobes,pilotTile.data(),pilotTile.size()*4); !st) return st;
        rhi::BarrierBatch sync{};
        sync.memoryBarriers.push_back({rhi::PipelineStage::Transfer,rhi::AccessFlags::TransferWrite,
                                      rhi::PipelineStage::ComputeShader,rhi::AccessFlags::ShaderRead});
        cmd->pipelineBarrier(sync);
    }
    // Transition all AOV + display textures to General layout""")
# More samples than training points, for the correction: one per pilotDense pixels.
session = rewrite(session, "const auto points = std::min<u64>({pixels, requested, neural::NdlSettings::maxPoints});",
    """extern u32 pilotDense;
        const auto trained = std::min<u64>({pixels, requested, neural::NdlSettings::maxPoints});
        const auto points = pilotDense ? std::max<u64>(trained, pixels / pilotDense) : trained;""")
session = rewrite(session, "makeBuf(std::min(ndlPaths, neural::NdlSettings::maxPoints) * (quality",
                  "makeBuf(u64(ndlPaths) * (quality")
session = rewrite(session, "makeBuf(neural::NdlSettings::maxPoints * sizeof(cyndl::Vec3)",
                  "makeBuf(std::max<u64>(neural::NdlSettings::maxPoints, ndlPaths) * sizeof(cyndl::Vec3)")
(out / "RenderSession.cpp").write_text(session, encoding="utf-8")
hub = (rx / "src/neural/NeuralHub.cpp").read_text(encoding="utf-8-sig")
# Experiments only: train and run with the bounds of the played area.
hub = rewrite(hub, "        switch (model) {\n        case NdlModel::Lite: options.config.preset",
              """        if (const char* v = std::getenv("CYNDL_BOUNDS")) {
            auto& b = options.config.bounds;
            std::sscanf(v, "%f %f %f %f %f %f", &b.lo.x, &b.lo.y, &b.lo.z, &b.hi.x, &b.hi.y, &b.hi.z);
        }
        switch (model) {
        case NdlModel::Lite: options.config.preset""")
hub = rewrite(hub, "q.seed = cfg.seed;", """q.seed = cfg.seed;
            extern std::string pilotModel;
            extern bool pilotHybrid;
            extern float pilotMlpRate;
            extern bool pilotDecoder;
            q.emaWarmup = !pilotHybrid;
            if (pilotHybrid) q.rawGradient = false;
            else if (const char* v = std::getenv("CYNDL_RAW_GRADIENT")) q.rawGradient = v[0] != '0';
            if (const char* v = std::getenv("CYNDL_EMA_DECAY")) q.base.emaDecay = std::stof(v);
            if (pilotHybrid) q.gridRate = cyndl::QualityModel::hybridGridRate;
            if (const char* v = std::getenv("CYNDL_GRID_RATE")) q.gridRate = std::stof(v);
            if (pilotHybrid) q.mlpRate = pilotMlpRate;
            if (const char* v = std::getenv("CYNDL_MLP_RATE")) q.mlpRate = std::stof(v);
            if (!pilotModel.empty() && !pilotDecoder) {
                static const auto trained = cyndl::QualityModel::snapshotBounds(pilotModel);
                q.base.bounds = trained;
            }""")
hub = rewrite(hub, "            impl_->quality->recordLighting(vkCmd, frame);", """
            if (const char* path = std::getenv("CYNDL_TIMINGS")) {
                static std::FILE* log = std::fopen(path, "w");
                impl_->quality->setProfiling(true);
                const auto& t = impl_->quality->timings();
                std::fprintf(log, "%g,%g,%g,%g,%g,%g,%g,%g,%g\\n", t.prepare, t.train, t.pack, t.infer, t.resolve,
                             t.gather, t.filter, t.correct, t.residual);
                std::fflush(log);
            }
            // Correct the image with the traced samples. With CYNDL_DENSE there are
            // more of them than the training points of the profile.
            if (const char* v = std::getenv("CYNDL_CORRECTION"); v && v[0] != '0')
                frame.correction = trainingSamples;
            const u64 asked = impl_->ndlCfg.points ? impl_->ndlCfg.points : (u64(width) * height * 15ull + 999ull) / 1000ull;
            frame.points = static_cast<u32>(std::min<u64>({frame.points, asked, NdlSettings::maxPoints}));
            impl_->quality->recordLighting(vkCmd, frame);""")
hub = rewrite(hub, "cyndl::QualityModel initial(q);", """
            extern bool pilotDecoder;
            auto initial = pilotModel.empty() ? cyndl::QualityModel(q) :
                pilotDecoder ? cyndl::QualityModel::loadDecoder(pilotModel, q) :
                (pilotHybrid ? cyndl::QualityModel::loadHybrid(pilotModel, q, pilotMlpRate, q.gridRate)
                             : cyndl::QualityModel::load(pilotModel, q));""")
(out / "NeuralHub.cpp").write_text("#include <cstdio>\n#include <cstdlib>\n#include <string>\n" + hub, encoding="utf-8")
src = root / "tools/rayxel_pilot.cpp"
cmd = next(e["command"] for e in commands if e["file"].endswith("RenderSession.cpp"))
# Reuse the include paths and just the macros needed for this local build.
flags = [v for v in cmd.split() if v.startswith(("-I", "-imsvc", "-D"))]
flags = [v.replace('\\"','"') for v in flags]
common = [cmd.split()[0], "/nologo", "/std:c++20", "/EHsc", "/O2", "/MD", "/DNDEBUG",
          "/utf-8", "/clang:-ffp-contract=off", "-I"+str(root/"include"), "-I"+str(rx/"apps"), *flags]
objects = []
for path in (out/"RenderSession.cpp", out/"NeuralHub.cpp", src):
    obj = out / (path.stem + ".obj")
    subprocess.run([*common, "/c", str(path), "/Fo"+str(obj)], check=True, cwd=out)
    objects.append(obj)

def library(name):
    if name.startswith("vendor\\cyndl\\"):
        return root / "build/pretrain" / Path(name).name
    return build/name if (build/name).exists() else name

subprocess.run(["lld-link", "/out:"+str(out/"pilot.exe"), "/subsystem:console", "/machine:x64",
                *objects, *(library(k) for k in libs)], cwd=out, check=True)

