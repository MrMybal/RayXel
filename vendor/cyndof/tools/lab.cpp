#include <cyndof/train/trainer.hpp>
#include "../integration/rayxel/reference.hpp"
#include <fstream>
#include <iostream>
#include <numeric>
using namespace cyndof;
namespace fs = std::filesystem;
RGB logColor(RGB a) { return {std::log1p(a.r), std::log1p(a.g), std::log1p(a.b)}; }
float norm(RGB a) { return (std::abs(a.r) + std::abs(a.g) + std::abs(a.b)) / 3; }
float percentile(std::vector<float> v, float t) {
    if (v.empty())
        return 0;
    std::sort(v.begin(), v.end());
    return v[size_t(t * (v.size() - 1))];
}
void crop(fs::path path, const std::vector<RGB> &img, U w, U h) {
    std::ofstream out(path, std::ios::binary);
    out << "P6\n" << w << " " << h << "\n255\n";
    for (auto c : img)
        for (float x : {c.r, c.g, c.b})
            out.put(char(255 * std::pow(sat(x / (1 + std::abs(x))), 1 / 2.2f)));
}
#include "half.hpp"
// Fixed diagnostic view rendered directly from the HDR samples in the comparison.
void panel(std::ostream &svg, const std::vector<RGB> &image, U row, U column) {
    int x0 = row == 0 ? 14 : row == 1 ? 24 : 8;
    int y0 = row == 0 ? 15 : row == 1 ? 16 : 12;
    auto channel = [](float x) { return int(255 * std::pow(sat(x / (1 + std::abs(x))), 1 / 2.2f)); };
    for (int j = 0; j < 16; ++j) {
        for (int i = 0; i < 16; ++i) {
            RGB c = image[(y0 + j) * 48 + x0 + i];
            svg << "<rect x='" << 155 + column * 172 + i * 10 << "' y='" << 58 + row * 172 + j * 10
                << "' width='10' height='10' fill='rgb(" << channel(c.r) << ',' << channel(c.g) << ','
                << channel(c.b) << ")'/>";
        }
    }
}
void compare() {
    compareHalf();
    std::ofstream svg("results/crops.svg"), english("results/crops.en.svg");
    for (auto *out : {&svg, &english})
        *out << "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1020 580' width='1020' height='580'>"
           "<rect width='100%' height='100%' fill='#12181e'/><g font-family='Segoe UI,sans-serif' font-size='16' fill='#eef3f6'>"
           "<text x='20' y='34' fill='#7fe0c6'>Realtime CPU</text>";
    english << "<text x='155' y='34'>Sharp</text>"
           "<text x='327' y='34'>RayXel CPU</text><text x='499' y='34'>Analytic</text>"
           "<text x='671' y='34'>Neural</text><text x='843' y='34'>Ref. 512 spp</text>"
           "<text x='20' y='140'>Wire &#183; 1 m</text><text x='20' y='312'>HDR &#183; 1.55 m</text>"
           "<text x='20' y='484'>Revealed &#183; t3</text></g>";
    svg << "<text x='155' y='34'>Net</text>"
           "<text x='327' y='34'>RayXel CPU</text><text x='499' y='34'>Analytique</text>"
           "<text x='671' y='34'>Neuronal</text><text x='843' y='34'>R&#233;f. 512 spp</text>"
           "<text x='20' y='140'>Fil &#183; 1 m</text><text x='20' y='312'>HDR &#183; 1,55 m</text>"
           "<text x='20' y='484'>Fond r&#233;v&#233;l&#233; &#183; t3</text></g>";
    fs::create_directories("build/views");
    std::ofstream out("results/metrics.csv", std::ios::binary);
    out << "status,scene,seed,mode,spp,temporal,method,frames,bounces,ref_spp,log_mae,median,p95,excluded,"
           "disocclusion_mae,focus_mae,edge_mae,persistent_bytes,temp_bytes,pt_ms,dof_ms,total_ms,reference_"
           "ms,near_edge_mae,far_edge_mae,revealed_mae,revealed_count\n";
    for (U scene : {4u, 5u})
        for (U spp : {1u, 2u, 4u}) {
            std::vector<Capture> seq;
            for (U t = 0; t < 6; t++)
                seq.push_back(miniature(scene, t, spp, 512));
            for (auto mode : {Mode::Realtime, Mode::Sampled}) {
                bool pt = mode == Mode::Sampled;
                if (!pt && spp > 1)
                    continue;
                for (bool temporal : {false, true})
                    for (int method = 0; method < 4; method++) {
                        if ((!method && temporal) || (method == 3 && (pt || temporal)))
                            continue;
                        CpuSession session;
                        if (method == 2 && !session.load(pt ? "models/pt.cnd" : "models/rt.cnd", mode))
                            throw std::runtime_error("load");
                        std::vector<float> diff;
                        std::vector<RGB> prev;
                        double mae = 0, occ = 0, focus = 0, edge = 0;
                        U count = 0, occN = 0, edgeN = 0;
                        double nearEdge = 0, revealed = 0;
                        U nearN = 0, revealedN = 0;
                        size_t bytes = 0, temp = 0;
                        for (auto &a : seq) {
                            U t = a.frame.frame;
                            a.frame.temporal = temporal;
                            a.frame.strict = method == 2;
                            Outputs o;
                            if (method == 3)
                                o.hdr = rayxelReference(a);
                            else if (method)
                                o = session.process(a.inputs(mode));
                            auto &image = method ? o.hdr : pt ? a.raw : a.sharp;
                            bytes = o.persistentBytes;
                            temp = o.temporaryBytes;
                            if (scene == 4) {
                                if (!pt && (t == 1 || t == 3) && (temporal || !method || method == 3)) {
                                    for (U row = t == 1 ? 0 : 1; row < (t == 1 ? 1u : 3u); ++row) {
                                        for (auto *view : {&svg, &english}) {
                                            panel(*view, image, row, method == 3 ? 1 : method == 0 ? 0 : method + 1);
                                            if (!method) panel(*view, a.target, row, 4);
                                        }
                                    }
                                }
                                auto name = std::string("build/views/") + (pt ? "pt" : "rt") +
                                            std::to_string(spp) + "-" + std::to_string(t);
                                if (temporal)
                                    name += "-T";
                                crop(name + "-" + std::to_string(method) + ".ppm", image, 48, 48);
                                if (!method)
                                    crop(name + "-ref.ppm", a.target, 48, 48);
                            }
                            std::vector<RGB> err(48 * 48);
                            for (U i = 0; i < err.size(); ++i)
                                err[i] = logColor(image[i]) - logColor(a.target[i]);
                            for (U y = 8; y < 40; ++y)
                                for (U x = 8; x < 40; ++x) {
                                    U i = y * 48 + x;
                                    float e = norm(err[i]);
                                    mae += e;
                                    count++;
                                    if (t == 3 || t == 4)
                                        focus += e;
                                    if (a.guide[i - 1].id != a.guide[i + 1].id) {
                                        edge += e;
                                        ++edgeN;
                                        if (a.guide[i].z == 1) {
                                            nearEdge += e;
                                            ++nearN;
                                        }
                                    }
                                    if (t) {
                                        U q = i + U(std::round(a.guide[i].motion.x * 48));
                                        if (seq[t - 1].guide[q].id == a.guide[i].id)
                                            diff.push_back(norm(err[i] - prev[q]));
                                        else {
                                            occ += e;
                                            occN++;
                                            if (a.guide[i].z > seq[t - 1].guide[q].z) {
                                                revealed += e;
                                                ++revealedN;
                                            }
                                        }
                                    }
                                }
                            prev = std::move(err);
                        }
                        out << "cpu," << scene << ",711," << (pt ? "pt" : "rt") << "," << (pt ? spp : 0)
                            << "," << temporal << ","
                            << (method == 0   ? "input"
                                : method == 1 ? "analytic"
                                : method == 2 ? "neural"
                                              : "rayxel_cpu")
                            << ",6,1,512," << mae / count << "," << percentile(diff, .5f) << ","
                            << percentile(diff, .95f) << "," << occN / 5120.f << ","
                            << occ / std::max(1u, occN) << "," << focus / 2048 << "," << edge / edgeN << ","
                            << bytes << "," << temp << ",,,,," << nearEdge / std::max(nearN, 1u) << ","
                            << (edge - nearEdge) / std::max(edgeN - nearN, 1u) << ","
                            << revealed / std::max(revealedN, 1u) << "," << revealedN << "\n";
                    }
            }
        }
    svg << "</svg>";
    english << "</svg>";
}
int main(int argc, char **argv) try {
    cynnl::setThreadCount(1);
    fs::create_directories("results");
    fs::create_directories("models");
    std::string action = argc > 1 ? argv[1] : "";
    if (action == "train" && argc == 3) {
        std::string mode = argv[2];
        if (mode != "rt" && mode != "pt")
            return 2;
        train("models/" + mode + ".cnd", mode == "pt" ? Mode::Sampled : Mode::Realtime);
    } else if (action == "generate" && argc == 3) {
        auto a = miniature(4, 3, 4, 512);
        writeCapture(argv[2], a);
        std::ofstream out("results/convergence.csv", std::ios::binary);
        out << "scene,frame,spp,seed_a,seed_b,full_log_mae,roi_log_mae\n";
        for (U scene : {4u, 5u})
            for (U ref : {64u, 128u, 256u, 512u, 1024u}) {
                auto first = miniature(scene, 3, 4, ref, 711);
                auto second = miniature(scene, 3, 4, ref, 189);
                double mae = 0, roi = 0;
                for (U i = 0; i < first.target.size(); ++i) {
                    float e = norm(logColor(first.target[i]) - logColor(second.target[i]));
                    mae += e;
                    if (i % 48 >= 8 && i % 48 < 40 && i / 48 >= 8 && i / 48 < 40)
                        roi += e;
                }
                out << scene << ",3," << ref << ",711,189," << mae / first.target.size() << ","
                    << roi / 1024 << "\n";
            }
        std::cout << "Independent reference checks in results/convergence.csv\n";
    } else if (action == "replay" && argc >= 3) {
        auto a = readCapture(argv[2]);
        auto in = a.inputs(Mode::Sampled);
        auto p = prepare(in);
        float worst = 0, rel = 0;
        for (U i = 0; i < p.raw.size(); ++i) {
            auto d = p.raw[i] - a.raw[i];
            if (!d.valid())
                return 1;
            for (auto [v, t] : {std::pair{d.r, a.raw[i].r}, {d.g, a.raw[i].g}, {d.b, a.raw[i].b}}) {
                worst = std::max(worst, std::abs(v));
                rel = std::max(rel, std::abs(v) / (1 + std::abs(t)));
            }
        }
        CpuSession s;
        if (argc == 4) {
            in.frame.strict = true;
            if (!s.load(argv[3], in.mode))
                return 1;
        }
        auto result = s.process(in);
        crop("build/replay.ppm", result.hdr, in.frame.width, in.frame.height);
        std::ofstream dump("build/replay.rgb32f", std::ios::binary);
        dump.write((const char *)result.hdr.data(), result.hdr.size() * sizeof(RGB));
        std::cout << result.status << " " << a.spp << " spp max reduction " << worst << " normalized " << rel
                  << "\n";
        if (rel > 1e-5f)
            return 1;
    } else if (action == "compare")
        compare();
    else {
        std::cerr << "generate FILE | train rt|pt | replay FILE [MODEL] | compare\n";
        return 2;
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
