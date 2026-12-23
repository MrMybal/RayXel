#include "rayxel/render/RenderMode.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <map>
#include <sstream>

namespace rayxel::render {
namespace {
Status invalid(std::string message) { return Status::error(StatusCode::InvalidArgument, std::move(message)); }

std::string trim(std::string s) {
    auto first = s.find_first_not_of(" \t\r\n");
    return first == s.npos ? "" : s.substr(first, s.find_last_not_of(" \t\r\n") - first + 1);
}

template<class T> bool number(std::string_view value, T& dest) {
    const char* end = value.data() + value.size();
    auto r = std::from_chars(value.data(), end, dest);
    return r.ec == std::errc{} && r.ptr == end;
}
} // namespace

Pipeline RenderMode::pipeline() const noexcept {
    if (settings.profile == RenderProfile::NeuralDeferred) return Pipeline::CyNdl;
    if (settings.enableRestirPt) return Pipeline::RestirPt;
    if (settings.enableRestir || settings.profile == RenderProfile::RealtimePreview) return Pipeline::RestirDiGi;
    return Pipeline::Wavefront;
}

const char* RenderMode::pipelineName() const noexcept {
    switch (pipeline()) {
    case Pipeline::CyNdl: return "CyNDL Live";
    case Pipeline::RestirDiGi: return "ReSTIR DI/GI";
    case Pipeline::RestirPt: return "ReSTIR PT";
    default: return "Wavefront PT";
    }
}

void RenderMode::selectPipeline(Pipeline next) {
    auto& s = settings;
    s.enableRestir = next == Pipeline::RestirDiGi;
    s.enableRestirPt = next == Pipeline::RestirPt;
    if (next != Pipeline::RestirPt) {
        s.ptCandidates = 1u;
        s.ptMis = false;
    }
    if (next != Pipeline::Wavefront) {
        s.profile = next == Pipeline::CyNdl ? RenderProfile::NeuralDeferred : RenderProfile::RealtimePreview;
        if (next == Pipeline::CyNdl) {
            s.neural.enableNrc = s.neural.enableNpg = s.neural.enableNvc = false;
            s.neural.enableNcc = s.neural.enableBssrdf = false;
            s.neural.enableNkp = s.neural.nkpUpscale = s.neural.nkpFast = s.stabilize = false;
            s.neural.freezeWeights = false;
            s.indirectClamp = 0;
        }
        s.samplesPerStep = 1;
        if (next == Pipeline::RestirDiGi) {
            s.neural.enableNrc = s.neural.enableNpg = s.neural.enableNvc = false;
            s.neural.enableNcc = s.neural.enableBssrdf = s.randomWalkSss = false;
            s.indirectClamp = 0;
        }
        s.adaptiveThreshold = 0;
        finalFrame = oidn = oidnFast = oidnIdle = false;
    } else {
        if (!s.neural.nkpUpscale) s.stabilize = false;
        s.profile = finalFrame ? RenderProfile::OfflineUnbiased : RenderProfile::InteractiveViewport;
    }
}

Result<RenderMode> RenderMode::preset(std::string_view value) {
    if (std::find(presets.begin(), presets.end(), value) == presets.end())
        return invalid("Unknown render preset: " + std::string(value));
    RenderMode mode;
    mode.name = value;
    auto& s = mode.settings;
    if (value == "realtime" || value == "realtime-pt") {
        mode.selectPipeline(value == "realtime" ? Pipeline::RestirDiGi : Pipeline::RestirPt);
        s.maxBounces = 4;
        s.neural.enableNkp = s.neural.nkpUpscale = true;
        s.stabilize = true;
        mode.samples = 48;
    } else if (value == "cyndl") {
        mode.selectPipeline(Pipeline::CyNdl);
        s.maxBounces = 6;
        s.randomWalkSss = true;
        mode.samples = 256;
    } else if (value == "neural") {
        s.profile = RenderProfile::InteractiveViewport;
        s.maxBounces = 4;
        s.neural.enableNkp = true;
        s.indirectClamp = 10;
    } else if (value == "quality" || value == "balanced") {
        s = RenderSettings::highQuality();
        mode.samples = value == "quality" ? s.qualitySamples : 128u;
        mode.finalFrame = true;
        mode.oidn = RenderSession::hasOidn();
    }
    return mode;
}

Status RenderMode::setNdlOption(std::string_view key, std::string_view value) {
    if (pipeline() != Pipeline::CyNdl) return invalid("CyNDL settings require the cyndl pipeline");
    auto candidate = settings.ndl;
    auto scale = settings.ndlScale;
    if (key == "profile") {
        if (value == "classic") candidate.profile = 0;
        else if (value == "quality") candidate.profile = 1;
        else if (value == "split") candidate.profile = 2;
        else if (value == "game") candidate.profile = 3;
        else return invalid("CyNDL profile must be classic, quality, split or game");
    } else if (key == "mixed" || key == "temporal" || key == "log" || key == "grid" ||
               key == "gtao" || key == "ssgi") {
        if (value != "0" && value != "1") return invalid("CyNDL switches require 0 or 1");
        if (key == "mixed") candidate.mixed = value == "1";
        else if (key == "grid") candidate.grid = value == "1";
        else if (key == "gtao") candidate.gtao = value == "1";
        else if (key == "ssgi") candidate.ssgi = value == "1";
        else if (key == "temporal") candidate.temporal = value == "1";
        else candidate.logHDR = value == "1";
    } else if (key == "model") {
        if (value == "lite") candidate.model = neural::NdlModel::Lite;
        else if (value == "balanced") candidate.model = neural::NdlModel::Balanced;
        else if (value == "ultra") candidate.model = neural::NdlModel::Ultra;
        else return invalid("CyNDL model must be lite, balanced or ultra");
    } else if (key == "start") {
        if (value == "cold") candidate.start = neural::NdlStart::Cold;
        else if (value == "decoder") candidate.start = neural::NdlStart::Decoder;
        else if (value == "trained") candidate.start = neural::NdlStart::Trained;
        else return invalid("CyNDL start must be cold, decoder or trained");
    } else if (key == "correction") {
        if (value == "0" || value == "off") candidate.correction = 0;
        else if (value == "points" || value == "1") candidate.correction = 1;
        else if (value == "4") candidate.correction = 4;
        else if (value == "16") candidate.correction = 16;
        else return invalid("CyNDL correction must be off, points, 16 or 4");
    } else if (key == "points" && value == "auto") candidate.points = 0;
    else if (!((key == "scale" && number(value, scale)) ||
               (key == "seed" && number(value, candidate.seed)) ||
               (key == "spp" && number(value, candidate.spp)) ||
               (key == "points" && number(value, candidate.points)) ||
               (key == "steps" && number(value, candidate.steps))))
        return invalid("Unknown or invalid CyNDL setting: " + std::string(key));
    if (!candidate.valid() || (scale != 1 && scale != 2 && scale != 4))
        return invalid("CyNDL requires scale 1/2/4, spp 1..32, points auto/0..16384, steps 1/2");
    settings.ndl = candidate;
    settings.ndlScale = scale;
    return Status::ok();
}

Status RenderMode::setDofOption(std::string_view key,std::string_view v) {
    auto& s=settings;
    if(key=="focus")focusOverride=true;
    if(key=="f_stop")apertureOverride=true;
    if(key=="dof"){
        constexpr std::string_view names[]={"off","physical","realtime","neural-realtime","neural-pt"};
        for(u32 i=0;i<5;i++)if(v==names[i]){dof=i;return Status::ok();}
    }else if(key=="dof_temporal"&&(v=="0"||v=="1")){s.dofTemporal=v=="1";return Status::ok();}
    else if(key=="dof_strict"&&(v=="0"||v=="1")){s.dofStrict=v=="1";return Status::ok();}
    else if(key=="dof_model"&&!v.empty()&&v.find_first_of("\r\n#")==v.npos){s.dofModel=v;return Status::ok();}
    else if((key=="dof_spp"&&number(v,dofSpp)&&(dofSpp==1||dofSpp==2||dofSpp==4))||(key=="dof_debug"&&number(v,s.dofDebug)&&s.dofDebug<=7)||
            (key=="dof_cap"&&number(v,s.dofCap)&&s.dofCap>0&&s.dofCap<=24)||
            (key=="dof_blades"&&number(v,s.dofBlades)&&(s.dofBlades==0||(s.dofBlades>=3&&s.dofBlades<=32)))||
            (key=="dof_rotation"&&number(v,s.dofRotation)&&std::isfinite(s.dofRotation))||
            (key=="focus"&&number(v,focus)&&std::isfinite(focus)&&focus>=.01f)||
            (key=="f_stop"&&number(v,fStop)&&std::isfinite(fStop)&&fStop>=.01f))return Status::ok();
    return invalid("Invalid DOF option "+std::string(key));
}

Status RenderMode::validate() const {
    if(dof>4)return invalid("DOF mode");
    if(dof==4&&settings.dofBlades)return invalid("Neural PT requires the circular aperture");
    const auto& s = settings;
    const auto& n = s.neural;
    if (!samples || !s.maxBounces || s.maxBounces > 32 || !std::isfinite(s.indirectClamp) || s.indirectClamp < 0)
        return invalid("Invalid sample count, bounce limit or indirect clamp");
    if (!s.ndl.valid()) return invalid("Invalid CyNDL model, path count, point count or optimizer steps");
    if (s.ndlScale != 1 && s.ndlScale != 2 && s.ndlScale != 4)
        return invalid("CyNDL scale must be 1, 2 or 4");
    if (pipeline() == Pipeline::CyNdl && (n.enableNrc || n.enableNpg || n.enableNvc || n.enableNcc ||
        n.enableBssrdf || n.enableNkp || s.indirectClamp > 0 || s.enableRestir || s.enableRestirPt))
        return invalid("CyNDL replaces transport and uses its own reconstruction");
    if (s.ptCandidates < 1u || s.ptCandidates > 4u ||
        ((s.ptCandidates != 1u || s.ptMis) && pipeline() != Pipeline::RestirPt))
        return invalid("pt_candidates (1..4) and pt_mis require ReSTIR PT");
    if (n.nrcCacheBounce < 1u || n.nrcCacheBounce > 32u)
        return invalid("nrc_bounce must be between 1 and 32");
    if (s.stabilize && (!n.enableNkp || n.enableNfi || (pipeline() == Pipeline::Wavefront && !n.nkpUpscale)))
        return invalid("Static stabilization requires CyNKP with ReSTIR or upscaling, without CyNFI");
    if (n.nkpUpscale && !n.enableNkp) return invalid("Upscaling requires CyNKP");
    if (n.nkpFast && !n.enableNkp) return invalid("Fast NKP requires CyNKP");
    if (oidnFast && !oidn) return invalid("Fast OIDN requires OIDN");
    if (s.randomWalkSss && n.enableBssrdf) return invalid("Choose random walk or CyBSSRDF");
    if (oidnIdle && (finalFrame || pipeline() != Pipeline::Wavefront || n.nkpUpscale))
        return invalid("oidn-idle requires a native Wavefront preview");
    if (oidn && !finalFrame) return invalid("OIDN requires a final frame");
    if (finalFrame && (pipeline() != Pipeline::Wavefront || n.nkpUpscale))
        return invalid("Final frames require native progressive Wavefront");
    if (s.adaptiveThreshold > 0 && (pipeline() != Pipeline::Wavefront || n.nkpUpscale))
        return invalid("Adaptive sampling requires native progressive Wavefront");
    if (pipeline() == Pipeline::RestirDiGi && (n.enableNrc || n.enableNpg || n.enableNvc ||
        n.enableNcc || n.enableBssrdf || s.randomWalkSss || s.indirectClamp > 0))
        return invalid("DI/GI excludes neural transport, random walk and indirect clamping");
    return Status::ok();
}

Result<RenderMode> RenderMode::loadMod(const std::filesystem::path& path) {
    // Mods are declarative, no code, path expansion, includes or dynamic linking.
    std::ifstream file(path);
    if (!file) return Status::error(StatusCode::IoError, "Cannot read render mod: " + pathText(path));
    std::map<std::string,std::string> fields;
    std::string line;
    while (std::getline(file, line)) {
        if (line.starts_with("\xef\xbb\xbf")) line.erase(0, 3);
        line = trim(line.substr(0, line.find('#')));
        if (line.empty()) continue;
        auto eq = line.find('=');
        if (eq == line.npos) return invalid("Expected key=value in " + pathText(path));
        auto key = trim(line.substr(0, eq));
        if (!fields.emplace(key, trim(line.substr(eq + 1))).second) return invalid("Duplicate key: " + key);
    }
    if (file.bad() || !fields.contains("preset")) return invalid("Missing preset in " + pathText(path));
    auto base = preset(fields.at("preset"));
    if (!base) return base.status();
    auto mode = base.takeValue();
    mode.name = pathText(path.stem());
    auto& s = mode.settings;
    if (fields.contains("pipeline")) {
        const auto& v = fields.at("pipeline");
        if (v == "cyndl") mode.selectPipeline(Pipeline::CyNdl);
        else if (v == "wavefront") mode.selectPipeline(Pipeline::Wavefront);
        else if (v == "restir-di-gi") mode.selectPipeline(Pipeline::RestirDiGi);
        else if (v == "restir-pt") mode.selectPipeline(Pipeline::RestirPt);
        else return invalid("Unknown pipeline: " + v);
    }
    for (const auto& [key,v] : fields) {
        if (key == "preset" || key == "pipeline" || key == "nrc_bounce") continue;
        if (key=="dof"||key.starts_with("dof_")||key=="focus"||key=="f_stop"){
            if(auto st=mode.setDofOption(key,v);!st)return st;
            continue;
        }
        if (key == "bounces" && number(v, s.maxBounces)) continue;
        if (key == "samples" && number(v, mode.samples)) continue;
        if (key.starts_with("ndl_")) {
            if (auto st = mode.setNdlOption(std::string_view(key).substr(4), v); !st) return st;
            continue;
        }
        if (key == "pt_candidates" && number(v, s.ptCandidates)) continue;
        if (key == "pt_mis" && (v == "0" || v == "1")) { s.ptMis = v == "1"; continue; }
        if (key == "clamp_indirect" && number(v, s.indirectClamp)) continue;
        if (key != "modules") return invalid("Unknown or invalid setting: " + key);
        auto& n = s.neural;
        n = {};
        mode.oidn = mode.oidnFast = mode.oidnIdle = s.randomWalkSss = s.stabilize = false;
        std::istringstream names(v);
        std::string token;
        while (std::getline(names, token, ',')) {
            token = trim(token);
            if (token == "nrc") n.enableNrc = true;
            else if (token == "npg") n.enableNpg = true;
            else if (token == "nvc") n.enableNvc = true;
            else if (token == "ncc") n.enableNcc = true;
            else if (token == "bssrdf") n.enableBssrdf = true;
            else if (token == "nkp") n.enableNkp = true;
            else if (token == "nkp-fast") n.enableNkp = n.nkpFast = true;
            else if (token == "upscale") n.enableNkp = n.nkpUpscale = true;
            else if (token == "3dgne") n.enable3dgne = true;
            else if (token == "3dgne-model") n.enable3dgne = n.g3dUseNeuralModel = true;
            else if (token == "nfi") n.enableNfi = true;
            else if (token == "steady") s.stabilize = true;
            else if (token == "walk") s.randomWalkSss = true;
            else if (token == "oidn-idle") mode.oidnIdle = true;
            else if (token == "oidn") mode.oidn = true;
            else if (token == "oidn-fast") mode.oidn = mode.oidnFast = true;
            else return invalid("Unknown module: " + token);
        }
    }
    // Apply after the modules list, which resets NeuralSettings.
    if (fields.contains("nrc_bounce") && !number(fields.at("nrc_bounce"), s.neural.nrcCacheBounce))
        return invalid("Invalid nrc_bounce");
    if (auto st = mode.validate(); !st) return st;
    return mode;
}

Status RenderMode::saveMod(const std::filesystem::path& path) const {
    if (auto st = validate(); !st) return st;
    std::error_code ec;
    if (std::filesystem::exists(path, ec) || ec) return Status::error(StatusCode::IoError, "Choose an unused mod name");
    std::ofstream file(path);
    const auto& n = settings.neural;
    file << "preset=" << (finalFrame ? "quality" : "progressive")
         << "\npipeline=" << (pipeline() == Pipeline::Wavefront ? "wavefront" :
                               pipeline() == Pipeline::CyNdl ? "cyndl" : pipeline() == Pipeline::RestirPt ? "restir-pt" : "restir-di-gi")
         << "\nsamples=" << samples << "\nbounces=" << settings.maxBounces
         << "\nclamp_indirect=" << settings.indirectClamp;
    if (pipeline() == Pipeline::CyNdl) {
        const auto& ndl = settings.ndl;
        file << "\nndl_scale=" << settings.ndlScale << "\nndl_model=" << ndl.modelName()
             << "\nndl_profile=" << ndl.profileName() << "\nndl_seed=" << ndl.seed
             << "\nndl_mixed=" << int(ndl.mixed) << "\nndl_temporal=" << int(ndl.temporal)
             << "\nndl_log=" << int(ndl.logHDR)
             << "\nndl_spp=" << ndl.spp << "\nndl_points=" << ndl.points << "\nndl_steps=" << ndl.steps;
        if (ndl.profile == 3)
            file << "\nndl_grid=" << int(ndl.grid) << "\nndl_gtao=" << int(ndl.gtao)
                 << "\nndl_ssgi=" << int(ndl.ssgi) << "\nndl_start=" << ndl.startName()
                 << "\nndl_correction=" << (ndl.correction == 1 ? "points" : ndl.correction == 0 ? "off" :
                                            ndl.correction == 4 ? "4" : "16");
    }
    if(dof){
        constexpr const char* names[]={"off","physical","realtime","neural-realtime","neural-pt"};
        file<<"\ndof="<<names[dof]<<"\ndof_spp="<<dofSpp;
        if(focusOverride)file<<"\nfocus="<<focus;
        if(apertureOverride)file<<"\nf_stop="<<fStop;
        file
            <<"\ndof_cap="<<settings.dofCap<<"\ndof_temporal="<<settings.dofTemporal
            <<"\ndof_strict="<<settings.dofStrict<<"\ndof_debug="<<settings.dofDebug
            <<"\ndof_blades="<<settings.dofBlades<<"\ndof_rotation="<<settings.dofRotation;
        if(!settings.dofModel.empty())file<<"\ndof_model="<<settings.dofModel;
    }
    if (settings.enableRestirPt)
        file << "\npt_candidates=" << settings.ptCandidates << "\npt_mis=" << settings.ptMis;
    if (n.nrcCacheBounce != 1u) file << "\nnrc_bounce=" << n.nrcCacheBounce;
    file << "\nmodules=";
    bool first = true;
    auto emit = [&](bool enabled, const char* text) {
        if (enabled) {
            if (!first) file << ',';
            file << text;
            first = false;
        }
    };
    emit(n.enableNrc, "nrc"); emit(n.enableNpg, "npg"); emit(n.enableNvc, "nvc"); emit(n.enableNcc, "ncc");
    emit(n.enableBssrdf, "bssrdf"); emit(settings.randomWalkSss, "walk");
    emit(n.nkpUpscale, "upscale");
    emit(n.enableNkp && (!n.nkpUpscale || n.nkpFast), n.nkpFast ? "nkp-fast" : "nkp");
    emit(n.enable3dgne, n.g3dUseNeuralModel ? "3dgne-model" : "3dgne");
    emit(settings.stabilize, "steady");
    emit(n.enableNfi, "nfi"); emit(oidn, oidnFast ? "oidn-fast" : "oidn");
    emit(oidnIdle, "oidn-idle");
    file << '\n';
    file.close();
    if (!file) return Status::error(StatusCode::IoError, "Failed to write mod " + pathText(path));
    return Status::ok();
}

} // namespace rayxel::render
