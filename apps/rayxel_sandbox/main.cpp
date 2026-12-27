#include "rayxel/RayXel.hpp"
#include "../DisplayPng.h"
#include "FrameMeter.h"
#include "StudioScenes.h"
#include "../RxsScene.h"
#include <memory>

#include <algorithm>
#include <cmath>
#include <cwchar>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <optional>
#include <vector>
#include <chrono>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <shellapi.h>
#include <shlobj.h>
#include <shlwapi.h>
#endif

namespace {

using rayxel::render::RenderMode;
using rayxel::render::Pipeline;
using rayxel::render::RenderSession;
using rayxel::render::RenderSettings;

constexpr float focusMeters[] = {0, 1, 1.5f, 2.25f, 2.5f, 2.75f, 3, 3.25f, 3.5f, 3.75f, 4, 4.25f, 5, 10, 100};
constexpr float fStops[] = {.35f, .7f, 1, 1.4f, 2, 2.8f, 4, 5.6f, 8, 11, 16, 22};
namespace rxs = rayxel::app::rxs;
std::vector<rayxel::app::Shot> shots(std::begin(rayxel::app::shots), std::end(rayxel::app::shots));
rayxel::u32 shotCount = 0;

// Keep captures and custom presets outside the files replaced by CyInstaller.
std::filesystem::path userDir;
#if defined(_WIN32)
std::filesystem::path updater;
void findInstallation() {
    wchar_t exe[32768]{};
    const DWORD n = GetModuleFileNameW(nullptr, exe, static_cast<DWORD>(std::size(exe)));
    if (!n || n >= std::size(exe)) return;
    const auto root = std::filesystem::path(exe).parent_path();
    const auto engine = root / "_cyinstall";
    std::error_code ec;
    if (!std::filesystem::is_regular_file(engine / "app-install.json", ec)) return;
    updater = engine / "cyinstall-ui.exe";
    if (std::filesystem::is_regular_file(engine / "portable.json", ec)) {
        userDir = root / "UserData" / "data";
    } else {
        wchar_t local[MAX_PATH]{};
        if (SUCCEEDED(SHGetFolderPathW(nullptr, CSIDL_LOCAL_APPDATA, nullptr, 0, local)))
            userDir = std::filesystem::path(local) / "RayXel";
    }
}

void checkUpdates(HWND hwnd) {
    const auto args = L"update ui --wait-pid " + std::to_wstring(GetCurrentProcessId()) + L" --relaunch";
    if (reinterpret_cast<INT_PTR>(ShellExecuteW(hwnd, L"open", updater.c_str(), args.c_str(),
                                               updater.parent_path().c_str(), SW_SHOWNORMAL)) <= 32)
        MessageBoxW(hwnd, L"Impossible de lancer CyInstaller. R\u00e9parez RayXel avec le programme d'installation.",
                    L"RayXel", MB_OK | MB_ICONWARNING);
}
#endif

std::filesystem::path bundledMods() {
#if defined(RAYXEL_DISTRIBUTION) && defined(_WIN32)
    wchar_t exe[32768]{};
    const DWORD n = GetModuleFileNameW(nullptr, exe, static_cast<DWORD>(std::size(exe)));
    if (n && n < std::size(exe)) return std::filesystem::path(exe).parent_path() / "mods";
#elif defined(RAYXEL_MODS_DIR)
    if (!std::filesystem::is_directory("mods")) return RAYXEL_MODS_DIR;
#endif
    return "mods";
}

std::filesystem::path intelFile(const rayxel::app::Shot& shot) {
    auto relative = std::filesystem::path("scenes") / "intel" / (std::string(shot.key) + ".rxs");
    std::error_code ec;
    if (std::filesystem::is_regular_file(relative, ec)) return relative;
    return bundledMods().parent_path() / relative;
}

// CyNDL weights baked for a scene, used by the "trained" start mode.
std::string trainedWeights(const rayxel::app::Shot& shot) {
    using rayxel::app::Set;
    return shot.id == Set::Sponza || shot.id == Set::Jungle ? "cyndl/scene-" + std::string(shot.key) + ".cyndl" : std::string{};
}

rayxel::Status loadShot(rayxel::scene::Scene& scene, const rayxel::app::Shot& shot,
                        rxs::Textures& textures, rxs::Bounds& bounds, bool useLod,
                        std::unique_ptr<rxs::GeometryStream>& stream) {
    if (!shot.imported()) {
        bounds = {{-1.2f,-.2f,-1.2f}, {1.2f,2.2f,1.2f}};
        return rayxel::app::loadSet(scene, shot.id);
    }
    try {
        auto file = intelFile(shot);
        if (useLod) stream = std::make_unique<rxs::GeometryStream>(file);
        bounds = rxs::load(scene, textures, file, stream.get());
        if (stream) {
            auto cam = scene.camera();
            const auto eye = shot.eye * shot.unit();
            cam.position = {eye.x, eye.y, eye.z};
            scene.setCamera(cam);
            rxs::check(stream->update(scene, true));
        }
        return rayxel::Status::ok();
    } catch (const std::exception& e) {
        return rayxel::Status::error(rayxel::StatusCode::IoError, e.what());
    }
}

constexpr rayxel::u32 frontMark=std::size(focusMeters), backMark=frontMark+1;

struct OrbitController {
    rayxel::u32 index=0;
    void frame(rayxel::u32 i) {
        index=i;
        const auto& shot=shots[i];
        auto aim=shot.aim*shot.unit(), delta=(shot.eye-shot.aim)*shot.unit();
        targetX=aim.x; targetY=aim.y; targetZ=aim.z;
        distance=rayxel::scene::length(delta);
        yaw=std::atan2(delta.x,delta.z);
        pitch=std::asin(delta.y/distance);
    }
    double targetX = 0.0;
    double targetY = 0.96;
    double targetZ = 0.0;
    float yaw = 0.0f;
    float pitch = 0.02f;
    float distance = 3.35f;

    rayxel::scene::CameraDesc toCamera(rayxel::Extent2D output, rayxel::u32 dof,
                                      rayxel::u32 focus, rayxel::u32 aperture, const RenderMode& options) const noexcept {
        rayxel::scene::CameraDesc c{};
        const float cp = std::cos(pitch);
        const float sp = std::sin(pitch);
        const float cy = std::cos(yaw);
        const float sy = std::sin(yaw);
        c.target = {targetX, targetY, targetZ};
        c.position = {
            targetX + static_cast<double>(distance * cp * sy),
            targetY + static_cast<double>(distance * sp),
            targetZ + static_cast<double>(distance * cp * cy),
        };
        c.up = {0.0f, 1.0f, 0.0f};
        c.verticalFovDeg = 39.0f;
        const auto& shot=shots[index];
        // Keep the entire 16:9 composition when switching to a square viewport.
        if (shot.lensMm>0) {
            const float aspect=float(output.width)/float(std::max(output.height,1u));
            const float sensorHeight=36.f/std::clamp(aspect,.1f,16.f/9.f);
            c.verticalFovDeg=114.591559f*std::atan(.5f*sensorHeight/shot.lensMm);
        }
        c.dofMode=static_cast<rayxel::scene::DofMode>(dof);
        if (dof) {
            if (focus==frontMark || focus==backMark) {
                const auto mark=(focus==frontMark ? shot.front : shot.back)*shot.unit();
                const rayxel::scene::Vec3f eye{float(c.position.x),float(c.position.y),float(c.position.z)};
                c.focusDistance=std::max(.01f,rayxel::scene::dot(mark-eye,{-cp*sy,-sp,-cp*cy}));
            } else c.focusDistance=focus ? focusMeters[focus] : distance;
            const float lens=shot.lensMm>0 ? shot.lensMm : 12.f/std::tan(c.verticalFovDeg*.00872664626f);
            c.apertureRadius=.0005f*lens/(options.apertureOverride?options.fStop:fStops[aperture]);
            if(options.focusOverride)c.focusDistance=options.focus;
        }
        c.exposure = 1.0f;
        return c;
    }
};

const char* aovName(rayxel::render::AovType aov) noexcept {
    switch (aov) {
        case rayxel::render::AovType::Combined: return "Combined";
        case rayxel::render::AovType::Albedo:   return "Albedo";
        case rayxel::render::AovType::Normal:   return "Normal";
        case rayxel::render::AovType::Depth:    return "Depth";
        case rayxel::render::AovType::Emission: return "Emission";
        case rayxel::render::AovType::Motion:      return "Motion";
        case rayxel::render::AovType::Variance:    return "Variance";
        case rayxel::render::AovType::Diffuse:     return "Diffuse";
        case rayxel::render::AovType::Specular:    return "Specular";
        case rayxel::render::AovType::DiffuseDirect: return "DiffuseDirect";
        case rayxel::render::AovType::DiffuseIndirect: return "DiffuseIndirect";
        case rayxel::render::AovType::SpecularDirect: return "SpecularDirect";
        case rayxel::render::AovType::SpecularIndirect: return "SpecularIndirect";
        case rayxel::render::AovType::DiffuseAlbedo: return "DiffuseAlbedo";
        case rayxel::render::AovType::SpecularAlbedo: return "SpecularAlbedo";
        case rayxel::render::AovType::RawCombined: return "RawCombined";
        case rayxel::render::AovType::Cryptomatte: return "Cryptomatte";
    }
    return "Combined";
}

// Index zero follows the client area. All other sizes are independent of the window.
struct Resolution {
    rayxel::Extent2D extent;
    const wchar_t* label;
};
constexpr Resolution resolutions[]{
    {{}, L"Automatique (taille de la fen\u00eatre)"},
    {{640, 640}, L"640 \u00d7 640"},
    {{1024, 1024}, L"1024 \u00d7 1024"},
    {{1536, 1536}, L"1536 \u00d7 1536"},
    {{2048, 2048}, L"2048 \u00d7 2048"},
    {{1280, 720}, L"1280 \u00d7 720  (HD)"},
    {{1920, 1080}, L"1920 \u00d7 1080  (Full HD)"},
    {{2560, 1440}, L"2560 \u00d7 1440  (QHD)"},
    {{3840, 2160}, L"3840 \u00d7 2160  (4K UHD)"},
};

#if defined(_WIN32)
struct SandboxState {
    OrbitController orbit{};
    rayxel::render::AovType aov = rayxel::render::AovType::Combined;
    rayxel::render::ToneMapOperator toneMap = rayxel::render::ToneMapOperator::AgX;
    int stops = 0; // exposure
    RenderMode mode{};
    std::optional<RenderMode> previous;
    // Keep the last working selection until the new pipeline produces its first frame.
    struct Selection {
        RenderMode mode;
        std::optional<RenderMode> previous;
        rayxel::render::AovType aov;
        UINT dof, ndlRemaining;
        bool modified, compare;
    };
    std::optional<Selection> pendingReturn;
    bool hasHub = false;
    bool modified = false;
    std::filesystem::path modDir;
    std::vector<std::filesystem::path> mods;
    HMENU bar{}, presets{};
    UINT selected=0;
    bool focusChosen=false, apertureChosen=false;
    UINT dof = 0, focus = 3, aperture = 1;
    UINT resolution = 0;
    UINT ndlRemaining = 0;
    bool requestResetNdl = false, captureNdl = false;
    RenderSettings lastNdlSettings{};
    rayxel::render::RenderStats lastNdl{};
    bool running = true;
    bool resized = false;

    bool requestSave = false;
    bool requestReset = false;
    bool requestResetNeural = false;
    bool dragging = false;
    bool movingSplit = false, compare = false;
    bool paused = false, limitFps = false, showTime = true;
    rayxel::app::FrameMeter meter;
    float split = 0.5f;
    int lastMouseX = 0;
    int lastMouseY = 0;
    rayxel::u32 width = 1280u;
    rayxel::u32 height = 720u;

    rayxel::Extent2D outputSize(rayxel::Extent2D window) const {
        return resolution ? resolutions[resolution].extent : window;
    }

    // 40 bytes per LensSample. Respect RenderSession's 512 MiB allocation
    // limit on resize and restore the requested budget when the view shrinks.
    static constexpr UINT maxLensSpp(rayxel::Extent2D size) {
        const auto bytes=40ull*size.width*size.height;
        constexpr auto limit=512ull*1024*1024;
        return bytes<=limit/4 ? 4u : bytes<=limit/2 ? 2u : 1u;
    }

    // What the window shows of the rendered frame. A change needs no new sample.
    struct Display {
        rayxel::render::AovType aov;
        rayxel::render::ToneMapOperator toneMap;
        int stops;
        bool compare;
        float split;
        bool operator==(const Display&) const = default;
        float exposure() const { return std::exp2(static_cast<float>(stops)); }
    };
    Display display() const { return {aov, toneMap, stops, compare, split}; }

    void moveSplit(int x) {
        const rayxel::Extent2D window{width, height};
        const auto view = rayxel::render::fittedRenderArea(outputSize(window), window);
        if (view.extent.width)
            split = std::clamp(static_cast<float>(x - view.offset.x) / view.extent.width, 0.01f, 0.99f);
    }
};

enum : UINT { SceneBase=22100, SceneNext=22120, ScenePrev, SceneHome, DofBase=22000, FocusBase=22010, ApertureBase=22040 };
// Below PipelineBase a command is the key that does the same thing. Every identifier appears once in the
// whole menu bar, so that items are found from the bar without knowing their submenu.
enum : UINT { PipelineBase = 1000, PresetBase = 1100, ResolutionBase = 1150, SaveMod = 1200, ReloadMods, ModBase = 1300,
              PtMis = 2400, PtCandidatesBase = 2410, NrcBounceBase = 2420, NdlScaleBase = 2500,
              NdlDefault = 2510, NdlStats, NdlFreeze, NdlReset, NdlAdvance, NdlCapture, NdlGrid,
              NdlGtao, NdlSsgi, NdlTemporal,
              NdlModelBase = 2520, NdlStepsBase = 2530, NdlProfileBase = 2540, NdlStartBase = 2550,
              NdlCorrectionBase = 2560, NdlSppBase = 2600,
              BounceBase = 2700, ToneBase = 2800, ExposureBase = 2810, ModulesHint = 2900, SplitHint, Shortcuts, GpuName,
              CheckUpdates, NdlRunBase = 3000, NdlPointsBase = 5000 };
constexpr int kMaxStops = 3; // exposure offset, in stops

std::wstring widen(std::string_view utf8) {
    std::wstring text(static_cast<size_t>(MultiByteToWideChar(CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), nullptr, 0)), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), text.data(), static_cast<int>(text.size()));
    return text;
}

void warn(HWND hwnd, std::string_view text, const wchar_t* title = L"RayXel") {
    MessageBoxW(hwnd, widen(text).c_str(), title, MB_OK | MB_ICONWARNING);
}

void addItem(HMENU menu, UINT id, const std::wstring& text) { AppendMenuW(menu, MF_STRING, id, text.c_str()); }
void addNote(HMENU menu, UINT id, const std::wstring& text) { AppendMenuW(menu, MF_STRING | MF_GRAYED, id, text.c_str()); }
void addSeparator(HMENU menu) { AppendMenuW(menu, MF_SEPARATOR, 0, nullptr); }
HMENU addPopup(HMENU menu, const wchar_t* text) {
    auto popup = CreatePopupMenu();
    AppendMenuW(menu, MF_POPUP, reinterpret_cast<UINT_PTR>(popup), text);
    return popup;
}

void refreshMods(SandboxState& s) {
    auto menu = s.presets;
    while (GetMenuItemCount(menu) > static_cast<int>(RenderMode::presets.size())) DeleteMenu(menu, RenderMode::presets.size(), MF_BYPOSITION);
    s.mods.clear();
    auto scan = [&](const std::filesystem::path& dir) {
        std::error_code ec;
        for (std::filesystem::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
            if (it->is_regular_file(ec) && it->path().extension() == ".rxmod" && s.mods.size() < 1024)
                s.mods.push_back(it->path());
        }
    };
    if (!userDir.empty()) scan(bundledMods());
    scan(s.modDir);
    std::sort(s.mods.begin(), s.mods.end(), [](const auto& a, const auto& b) { return a.stem() < b.stem(); });
    addSeparator(menu);
    addNote(menu, 0, L"Configurations du dossier mods");
    for (size_t i = 0; i < s.mods.size(); ++i) addItem(menu, static_cast<UINT>(ModBase + i), s.mods[i].stem().wstring());
    addSeparator(menu);
    addItem(menu, SaveMod, L"Enregistrer les r\u00e9glages actuels");
    addItem(menu, ReloadMods, L"Actualiser la liste");
}

HMENU makeMenu(SandboxState& s) {
    auto bar = s.bar = CreateMenu();
    auto decimal = [](const wchar_t* format, float value) {
        wchar_t text[32];
        std::swprintf(text, std::size(text), format, value);
        std::replace(text, text + std::wcslen(text), L'.', L',');
        return std::wstring(text);
    };

    auto scenes = addPopup(bar, L"Sc\u00e8ne");
    auto family = [](const rayxel::app::Shot& shot) {
        return shot.imported() ? 3 : shot.id == rayxel::app::Set::Materials ? 2 : shot.lensMm > 0 ? 1 : 0;
    };
    for (UINT i = 0; i < shotCount; ++i) {
        if (i && family(shots[i]) != family(shots[i-1])) addSeparator(scenes);
        addItem(scenes, SceneBase+i, shots[i].label);
    }
    addSeparator(scenes);
    addItem(scenes, ScenePrev, L"Sc\u00e8ne pr\u00e9c\u00e9dente\tPage haut");
    addItem(scenes, SceneNext, L"Sc\u00e8ne suivante\tPage bas");
    addItem(scenes, SceneHome, L"Revenir au cadrage initial\tD\u00e9but");

    s.presets = addPopup(bar, L"Pr\u00e9r\u00e9glages");
    const wchar_t* names[] = {L"Temps r\u00e9el  /  ReSTIR DI + GI", L"Temps r\u00e9el  /  ReSTIR PT", L"Progressif  /  r\u00e9f\u00e9rence sans filtre",
                              L"Neuronal  /  CyNKP natif", L"\u00c9quilibr\u00e9  /  image finale \u00e0 128 spp",
                              L"Qualit\u00e9  /  image finale \u00e0 512 spp\tH", L"CyNDL Live  /  \u00e9clairage neuronal"};
    static_assert(std::size(names) == RenderMode::presets.size());
    for (UINT i = 0; i < std::size(names); ++i) addItem(s.presets, PresetBase+i, names[i]);
    refreshMods(s);

    auto render = addPopup(bar, L"Rendu");
    addItem(render, PipelineBase, L"Path tracing progressif (Wavefront)");
    addItem(render, PipelineBase+1, L"ReSTIR DI / GI  /  temps r\u00e9el, 1 rebond indirect\tP");
    addItem(render, PipelineBase+2, L"ReSTIR PT  /  temps r\u00e9el, chemins complets\tO");
    addItem(render, PipelineBase+3, L"CyNDL  /  \u00e9clairage neuronal");
    addSeparator(render);
    auto bounces = addPopup(render, L"Rebonds maximum");
    for (UINT v : {1, 2, 4, 6, 8, 12, 16, 24, 32}) addItem(bounces, BounceBase+v, std::to_wstring(v));
    auto candidates = addPopup(render, L"R\u00e9glages ReSTIR PT");
    addItem(candidates, PtMis, L"\u00c9chantillonnage multiple (MIS)");
    addSeparator(candidates);
    for (UINT i = 1; i <= 4; ++i)
        addItem(candidates, PtCandidatesBase + i, std::to_wstring(i) + (i == 1 ? L" chemin candidat" : L" chemins candidats"));
    auto sizes = addPopup(render, L"R\u00e9solution de rendu");
    for (UINT i = 0; i < std::size(resolutions); ++i) {
        if (i == 1 || i == 5) addSeparator(sizes);
        addItem(sizes, ResolutionBase+i, resolutions[i].label);
    }
    addSeparator(render);
    addItem(render, 'R', L"Recommencer l'image\tR");
    addItem(render, VK_SPACE, L"Pause\tEspace");
    addItem(render, VK_F9, L"Limiter \u00e0 30 images/s\tF9");

    auto modules = addPopup(bar, L"Modules neuronaux");
    addNote(modules, ModulesHint, L"");
    addSeparator(modules);
    addItem(modules, 'N', L"CyNRC  /  cache de radiance\tN");
    auto cache = addPopup(modules, L"CyNRC  /  premier rebond lu dans le cache");
    for (UINT i = 1; i <= 6; ++i) addItem(cache, NrcBounceBase+i, L"Rebond " + std::to_wstring(i));
    addItem(modules, 'G', L"CyNPG  /  guidage des chemins\tG");
    addItem(modules, 'V', L"CyNVC  /  choix des lumi\u00e8res par visibilit\u00e9\tV");
    addItem(modules, 'C', L"CyNCC  /  caustiques\tC");
    addSeparator(modules);
    addItem(modules, 'B', L"CyBSSRDF  /  diffusion sous la surface\tB");
    addItem(modules, 'J', L"Diffusion par marche al\u00e9atoire (r\u00e9f\u00e9rence)\tJ");
    addSeparator(modules);
    addItem(modules, 'E', L"Cy3DGNE  /  rehaut des d\u00e9tails\tE");
    addItem(modules, 'L', L"Cy3DGNE  /  utiliser le r\u00e9seau (exp\u00e9rimental)\tL");
    addItem(modules, 'I', L"CyNFI  /  images interm\u00e9diaires\tI");
    addSeparator(modules);
    addItem(modules, 'F', L"Figer l'apprentissage\tF");
    addItem(modules, 'X', L"R\u00e9initialiser les r\u00e9seaux\tX");

    auto ndl = addPopup(bar, L"CyNDL");
    auto numbers = [&](const wchar_t* name, UINT base, std::initializer_list<UINT> values, const wchar_t* unit) {
        auto m = addPopup(ndl, name);
        for (auto v : values) addItem(m, base+v, std::to_wstring(v) + unit);
    };
    auto choices = [&](const wchar_t* name, UINT base, std::initializer_list<std::pair<UINT, const wchar_t*>> values) {
        auto m = addPopup(ndl, name);
        for (auto [v, text] : values) addItem(m, base+v, text);
    };
    addItem(ndl, NdlDefault, L"Passer \u00e0 CyNDL avec les r\u00e9glages par d\u00e9faut");
    addNote(ndl, NdlStats, L"CyNDL Live");
    addSeparator(ndl);
    choices(L"Profil  /  red\u00e9marre l'apprentissage", NdlProfileBase,
        {{0, L"Classique (6 couches)"}, {1, L"Qualit\u00e9 (9 couches)"}, {2, L"Deux r\u00e9seaux (3 + 6 couches)"},
         {3, L"Jeu : GI par sondes (6 + 6 couches)"}});
    choices(L"R\u00e9seau  /  red\u00e9marre l'apprentissage", NdlModelBase, {{0, L"L\u00e9ger"}, {1, L"\u00c9quilibr\u00e9"}, {2, L"Ultra"}});
    choices(L"D\u00e9part du profil Jeu", NdlStartBase,
        {{0, L"\u00c0 froid : rien d'appris"}, {1, L"D\u00e9codeur appris sur d'autres sc\u00e8nes"},
         {2, L"Poids de la sc\u00e8ne s'ils existent (Sponza, Jungle), sinon d\u00e9codeur"}});
    addSeparator(ndl);
    choices(L"R\u00e9solution d'inf\u00e9rence", NdlScaleBase, {{1, L"Native"}, {2, L"1/2"}, {4, L"1/4"}});
    choices(L"Correction du profil Jeu par des chemins trac\u00e9s", NdlCorrectionBase,
        {{0, L"Aucune"}, {1, L"Aux points d'apprentissage"}, {16, L"1 pixel sur 16"}, {4, L"1 pixel sur 4"}});
    auto points = addPopup(ndl, L"Points d'apprentissage par image");
    addItem(points, NdlPointsBase, L"Auto  /  1,5 % des pixels");
    for (UINT v = 256; v <= rayxel::neural::NdlSettings::maxPoints; v *= 2)
        addItem(points, NdlPointsBase+v, std::to_wstring(v) + L" points");
    numbers(L"\u00c9chantillons par point", NdlSppBase, {1, 2, 4, 8, 16, 32}, L" spp");
    numbers(L"Mises \u00e0 jour par image", NdlStepsBase, {1, 2}, L"");
    addSeparator(ndl);
    addItem(ndl, NdlTemporal, L"Stabilit\u00e9 temporelle\tZ");
    addItem(ndl, NdlGrid, L"Profil Jeu : grille de sondes GI");
    addItem(ndl, NdlGtao, L"Profil Jeu : ombres de contact GTAO\tF1");
    addItem(ndl, NdlSsgi, L"Profil Jeu : rebonds diffus SSGI\tF2");
    addSeparator(ndl);
    addItem(ndl, NdlFreeze, L"Figer les poids\tF");
    addItem(ndl, NdlAdvance, L"Apprendre une image de plus puis figer");
    numbers(L"Repartir de z\u00e9ro puis figer apr\u00e8s", NdlRunBase, {8, 32, 64, 128, 256, 512, 1024}, L" images");
    addItem(ndl, NdlReset, L"Repartir de z\u00e9ro et apprendre en continu\tX");
    addSeparator(ndl);
    addItem(ndl, NdlCapture, L"Enregistrer cet essai en PNG");

    auto denoise = addPopup(bar, L"D\u00e9bruitage");
    addItem(denoise, 'K', L"CyNKP  /  d\u00e9bruitage temporel\tK");
    addItem(denoise, 'M', L"CyNKP  /  mode rapide\tM");
    addItem(denoise, 'U', L"CyNKP  /  super-r\u00e9solution 2\u00d7\tU");
    addItem(denoise, 'Z', L"Stabiliser la vue fixe\tZ");
    addSeparator(denoise);
    addItem(denoise, 'Y', L"OIDN  /  image finale ou vue fixe\tY");
    addItem(denoise, VK_F8, L"OIDN  /  mode rapide\tF8");

    auto image = addPopup(bar, L"Image");
    auto dof = addPopup(image, L"Profondeur de champ");
    const wchar_t* lenses[] = {L"D\u00e9sactiv\u00e9e", L"Physique  /  trac\u00e9e, r\u00e9f\u00e9rence", L"Temps r\u00e9el  /  post-traitement",
                               L"CyNDOF temps r\u00e9el  /  neuronal", L"CyNDOF path tracing  /  neuronal, Wavefront natif"};
    for (UINT i = 0; i < std::size(lenses); ++i) addItem(dof, DofBase+i, lenses[i]);
    addSeparator(dof);
    auto focus = addPopup(dof, L"Mise au point");
    addItem(focus, FocusBase, L"Cible de la cam\u00e9ra");
    addItem(focus, FocusBase+frontMark, L"Premier plan");
    addItem(focus, FocusBase+backMark, L"Arri\u00e8re-plan");
    addSeparator(focus);
    for (UINT i = 1; i < std::size(focusMeters); ++i) addItem(focus, FocusBase+i, decimal(L"%.3g m", focusMeters[i]));
    auto aperture = addPopup(dof, L"Ouverture");
    for (UINT i = 0; i < std::size(fStops); ++i) addItem(aperture, ApertureBase+i, decimal(L"f/%.3g", fStops[i]));
    addSeparator(dof);
    addItem(dof, 22060, L"CyNDOF  /  stabilit\u00e9 temporelle");
    auto optics = addPopup(dof, L"CyNDOF  /  optique");
    constexpr const wchar_t* controls[] = {L"Flou limit\u00e9 \u00e0 4 px", L"Flou limit\u00e9 \u00e0 7 px", L"Flou limit\u00e9 \u00e0 12 px",
        L"Diaphragme rond", L"Diaphragme hexagonal", L"Diaphragme droit", L"Diaphragme tourn\u00e9 de 30\u00b0", L"1 spp", L"2 spp", L"4 spp"};
    for (UINT i = 0; i < std::size(controls); ++i) {
        if (i == 3 || i == 5 || i == 7) addSeparator(optics);
        addItem(optics, 22070+i, controls[i]);
    }
    auto diagnostics = addPopup(dof, L"CyNDOF  /  diagnostic");
    constexpr const wchar_t* labels[] = {L"Image", L"Avant / apr\u00e8s", L"Cercle de confusion", L"Couverture", L"Historique",
                                         L"Confiance", L"Diff\u00e9rence \u00d78", L"\u00c9chantillons"};
    for (UINT i = 0; i < std::size(labels); ++i) addItem(diagnostics, 22061+i, labels[i]);
    auto tone = addPopup(image, L"Rendu des tons\tT");
    for (UINT i = 0; const wchar_t* name : {L"AgX", L"ACES", L"Lin\u00e9aire", L"Filmique"}) addItem(tone, ToneBase + i++, name);
    auto exposure = addPopup(image, L"Exposition");
    for (int i = kMaxStops; i >= -kMaxStops; --i)
        addItem(exposure, static_cast<UINT>(ExposureBase + kMaxStops + i), (i > 0 ? L"+" : L"") + std::to_wstring(i) + L" IL");
    addSeparator(image);
    addItem(image, 'S', L"Enregistrer en PPM, HDR et EXR\tS");

    auto view = addPopup(bar, L"Affichage");
    addItem(view, '1', L"Image trait\u00e9e\t1");
    addItem(view, VK_F7, L"Image brute\tF7");
    addItem(view, VK_TAB, L"Brut \u00e0 gauche, trait\u00e9 \u00e0 droite\tTab");
    addNote(view, SplitHint, L"D\u00e9placer la s\u00e9paration avec le bouton droit");
    addSeparator(view);
    auto light = addPopup(view, L"Passes de lumi\u00e8re");
    addItem(light, '8', L"Diffus\t8");
    addItem(light, VK_F1, L"Diffus direct\tF1");
    addItem(light, VK_F2, L"Diffus indirect\tF2");
    addSeparator(light);
    addItem(light, '9', L"Sp\u00e9culaire\t9");
    addItem(light, VK_F3, L"Sp\u00e9culaire direct\tF3");
    addItem(light, VK_F4, L"Sp\u00e9culaire indirect\tF4");
    addSeparator(light);
    addItem(light, '5', L"\u00c9mission\t5");
    addItem(light, '7', L"Variance\t7");
    auto surface = addPopup(view, L"Passes de surface");
    addItem(surface, '2', L"Couleur de base\t2");
    addItem(surface, VK_F5, L"Alb\u00e9do diffus\tF5");
    addItem(surface, VK_F6, L"Alb\u00e9do sp\u00e9culaire\tF6");
    addSeparator(surface);
    addItem(surface, '3', L"Normales\t3");
    addItem(surface, '4', L"Profondeur\t4");
    addItem(surface, '6', L"Mouvement\t6");
    addItem(surface, '0', L"Objets (Cryptomatte)\t0");
    addSeparator(view);
    addItem(view, VK_F11, L"Temps de rendu et images/s dans le titre\tF11");

    auto help = addPopup(bar, L"Aide");
    addItem(help, VK_F12, L"Ouvrir le manuel\tF12");
    addItem(help, Shortcuts, L"Raccourcis clavier et souris");
    if (!updater.empty()) addItem(help, CheckUpdates, L"Rechercher des mises \u00e0 jour...");
    addSeparator(help);
    addNote(help, GpuName, L"");
    return bar;
}

void showShortcuts(HWND hwnd) {
    MessageBoxW(hwnd,
        L"Cam\u00e9ra\n"
        L"  Bouton gauche : tourner    Molette, W, Q : distance\n"
        L"  A, D : tourner    Fl\u00e8ches : d\u00e9placer (Maj : plus vite)\n"
        L"  D\u00e9but : cadrage initial    Page haut, Page bas : changer de sc\u00e8ne\n\n"
        L"Rendu\n"
        L"  P : ReSTIR DI/GI    O : ReSTIR PT    H : image finale \u00e0 512 spp\n"
        L"  R : recommencer    Espace : pause    F9 : limiter \u00e0 30 images/s\n\n"
        L"Modules\n"
        L"  N : CyNRC    G : CyNPG    V : CyNVC    C : CyNCC\n"
        L"  B : CyBSSRDF    J : marche al\u00e9atoire    E, L : Cy3DGNE    I : CyNFI\n"
        L"  F : figer    X : r\u00e9initialiser les r\u00e9seaux\n\n"
        L"D\u00e9bruitage\n"
        L"  K : CyNKP    M : rapide    U : super-r\u00e9solution 2\u00d7    Z : stabilit\u00e9\n"
        L"  Y : OIDN    F8 : OIDN rapide\n\n"
        L"Affichage\n"
        L"  1 : image trait\u00e9e    F7 : image brute    Tab ou bouton droit : comparer\n"
        L"  0, 2 \u00e0 9, F1 \u00e0 F6 : passes    F11 : temps de rendu\n"
        L"  Avec CyNDL Jeu, F1 et F2 commandent GTAO et SSGI\n"
        L"  T : rendu des tons    S : enregistrer    F12 : manuel    \u00c9chap : quitter",
        L"Raccourcis de RayXel", MB_OK);
}

void openManual(HWND hwnd) {
    wchar_t exe[32768]{};
    const DWORD n = GetModuleFileNameW(nullptr, exe, static_cast<DWORD>(std::size(exe)));
    if (n && n < std::size(exe)) {
        auto root = std::filesystem::path(exe).parent_path();
        const auto manual = root / L"Documentation" / L"Documentation.html";
        std::error_code ec;
        wchar_t url[32768]{};
        DWORD length = static_cast<DWORD>(std::size(url));
        if (std::filesystem::is_regular_file(manual, ec) &&
            SUCCEEDED(UrlCreateFromPathW(manual.c_str(), url, &length, 0))) {
            const auto link = std::wstring(url) + L"#/fr/overview";
            if (reinterpret_cast<INT_PTR>(ShellExecuteW(hwnd, L"open", link.c_str(), nullptr, nullptr, SW_SHOWNORMAL)) > 32)
                return;
        }
    }
    MessageBoxW(hwnd, L"Ouvrez Documentation\\Documentation.html dans le dossier RayXel.",
                L"Aide RayXel", MB_OK | MB_ICONINFORMATION);
}

bool allowed(const SandboxState& s, UINT key) {
    if (s.dof == 4 && (key == 'K' || key == 'U' || key == 'I' || key == 'E' || key == 'Y')) return false;
    if (s.mode.pipeline() == Pipeline::CyNdl)
        return s.hasHub && (key == 'Z' || key == 'F' || key == 'X' || key == 'J' || key == 'E' || key == 'I' ||
                            (key == 'L' && s.mode.settings.neural.enable3dgne));
    const bool wf = s.mode.pipeline() == Pipeline::Wavefront;
    if (key == 'Z') return s.mode.settings.neural.enableNkp && (!wf || s.mode.settings.neural.nkpUpscale);
    if (key == 'Y') return wf && !s.mode.settings.neural.nkpUpscale && RenderSession::hasOidn();
    if (key == VK_F8) return s.mode.finalFrame && RenderSession::hasOidn();
    if (key == 'M') return s.hasHub && s.mode.settings.neural.enableNkp;
    if (key == 'J') return wf || s.mode.pipeline() == Pipeline::RestirPt;
    if (key == 'N' && s.mode.settings.maxBounces < 2 && !s.mode.settings.neural.enableNrc) return false;
    if (!s.hasHub || (key == 'U' && s.mode.finalFrame)) return false;
    if (key == 'L') return s.mode.settings.neural.enable3dgne;
    return wf || s.mode.pipeline() == Pipeline::RestirPt || key == 'K' || key == 'U' || key == 'E' || key == 'I';
}

struct ItemState { bool on = false, enabled = true, radio = false; };

// Check mark and availability of one menu command.
ItemState itemState(const SandboxState& s, UINT id) {
    const auto& cfg = s.mode.settings;
    const auto& n = cfg.neural;
    const bool ndl = s.mode.pipeline() == Pipeline::CyNdl, game = ndl && cfg.ndl.profile == 3;
    auto choice = [](bool on, bool enabled = true) { return ItemState{on, enabled, true}; };
    auto in = [id](UINT base, UINT count) { return id >= base && id < base+count; };
    auto view = [&](rayxel::render::AovType aov, bool available = true) { return choice(!s.compare && s.aov == aov, available); };
    using Aov = rayxel::render::AovType;
    switch (id) {
        case 0: case ModulesHint: case SplitHint: case GpuName: case NdlStats: return {false, false};
        case 'N': return {n.enableNrc, allowed(s, id)};
        case 'G': return {n.enableNpg, allowed(s, id)};
        case 'V': return {n.enableNvc, allowed(s, id)};
        case 'C': return {n.enableNcc, allowed(s, id)};
        case 'B': return {n.enableBssrdf, allowed(s, id)};
        case 'J': return {cfg.randomWalkSss, allowed(s, id)};
        case 'E': return {n.enable3dgne, allowed(s, id)};
        case 'L': return {n.g3dUseNeuralModel, allowed(s, id)};
        case 'I': return {n.enableNfi, allowed(s, id)};
        case 'F': return {n.freezeWeights, allowed(s, id)};
        case 'X': return {false, allowed(s, id)};
        case 'K': return {n.enableNkp, allowed(s, id)};
        case 'M': return {n.nkpFast, allowed(s, id)};
        case 'U': return {n.nkpUpscale, allowed(s, id)};
        case 'Z': return {!ndl && cfg.stabilize, !ndl && allowed(s, id)}; // CyNDL has its own entry
        case 'Y': return {s.mode.oidn || s.mode.oidnIdle, allowed(s, id)};
        case VK_F8: return {s.mode.oidnFast, allowed(s, id)};
        case VK_SPACE: return {s.paused};
        case VK_F9: return {s.limitFps};
        case VK_F11: return {s.showTime};
        case VK_TAB: return choice(s.compare);
        case '1': return view(Aov::Combined);
        case '2': return view(Aov::Albedo);
        case '3': return view(Aov::Normal);
        case '4': return view(Aov::Depth);
        case '5': return view(Aov::Emission);
        case '6': return view(Aov::Motion);
        case '7': return view(Aov::Variance, !ndl);
        case '8': return view(Aov::Diffuse);
        case '9': return view(Aov::Specular);
        case '0': return view(Aov::Cryptomatte);
        case VK_F1: return view(Aov::DiffuseDirect, !ndl);
        case VK_F2: return view(Aov::DiffuseIndirect, !ndl);
        case VK_F3: return view(Aov::SpecularDirect, !ndl);
        case VK_F4: return view(Aov::SpecularIndirect, !ndl);
        case VK_F5: return view(Aov::DiffuseAlbedo);
        case VK_F6: return view(Aov::SpecularAlbedo);
        case VK_F7: return view(Aov::RawCombined);
        case PtMis: return {cfg.ptMis, s.mode.pipeline() == Pipeline::RestirPt};
        case NdlDefault: return {false, s.hasHub};
        case NdlTemporal: return {ndl && cfg.ndl.temporal, ndl && s.hasHub};
        case NdlGrid: return {game && cfg.ndl.grid, game};
        case NdlGtao: return {game && cfg.ndl.gtao, game};
        case NdlSsgi: return {game && cfg.ndl.ssgi, game};
        case NdlFreeze: return {ndl && n.freezeWeights, ndl};
        case NdlAdvance: case NdlReset: return {false, ndl};
        case NdlCapture: return {false, ndl && s.lastNdl.width != 0};
        case 22060: return {cfg.dofTemporal, s.dof >= 3};
        default: break;
    }
    if (in(SceneBase, shotCount)) return choice(id-SceneBase == s.selected);
    if (in(PipelineBase, 4)) return choice(id-PipelineBase == static_cast<UINT>(s.mode.pipeline()), id != PipelineBase+3 || s.hasHub);
    if (in(PresetBase, static_cast<UINT>(RenderMode::presets.size()))) {
        const std::string_view name = RenderMode::presets[id-PresetBase];
        return choice(!s.modified && s.mode.name == name,
                      s.hasHub || name == "progressive" || name == "balanced" || name == "quality");
    }
    if (in(ModBase, static_cast<UINT>(s.mods.size())))
        return choice(!s.modified && s.mode.name == rayxel::pathText(s.mods[id-ModBase].stem()));
    if (in(ResolutionBase, static_cast<UINT>(std::size(resolutions)))) return choice(id-ResolutionBase == s.resolution);
    if (in(PtCandidatesBase, 5)) return choice(cfg.ptCandidates == id-PtCandidatesBase, s.mode.pipeline() == Pipeline::RestirPt);
    // The camera surface is bounce zero: the last bounce cannot read the cache.
    if (in(NrcBounceBase, 33)) return choice(n.nrcCacheBounce == id-NrcBounceBase, n.enableNrc && id-NrcBounceBase < cfg.maxBounces);
    if (in(BounceBase, 33)) return choice(cfg.maxBounces == id-BounceBase);
    if (in(ToneBase, 4)) return choice(static_cast<UINT>(s.toneMap) == id-ToneBase);
    if (in(ExposureBase, 2*kMaxStops+1)) return choice(s.stops == static_cast<int>(id-ExposureBase) - kMaxStops);
    // Mods accept values outside the suggested choices.
    if (in(NdlScaleBase, 5)) return choice(cfg.ndlScale == id-NdlScaleBase, ndl);
    if (in(NdlModelBase, 3)) return choice(static_cast<UINT>(cfg.ndl.model) == id-NdlModelBase, ndl);
    if (in(NdlStepsBase, 3)) return choice(cfg.ndl.steps == id-NdlStepsBase, ndl);
    if (in(NdlProfileBase, 4)) return choice(cfg.ndl.profile == id-NdlProfileBase, ndl);
    if (in(NdlStartBase, 3)) {
        auto trained = cfg.ndl;
        trained.start = rayxel::neural::NdlStart::Trained;
        const auto start = trained.pretrained() ? cfg.ndl.start : rayxel::neural::NdlStart::Cold;
        return choice(static_cast<UINT>(start) == id-NdlStartBase, game && (id == NdlStartBase || trained.pretrained()));
    }
    if (in(NdlCorrectionBase, 17)) return choice(cfg.ndl.correction == id-NdlCorrectionBase, game && (id <= NdlCorrectionBase+1 || cfg.ndl.spp == 1));
    if (in(NdlSppBase, 33)) return choice(cfg.ndl.spp == id-NdlSppBase, ndl);
    if (in(NdlPointsBase, rayxel::neural::NdlSettings::maxPoints+1)) return choice(cfg.ndl.points == id-NdlPointsBase, ndl);
    if (in(NdlRunBase, 1025)) return {false, ndl};
    if (in(DofBase, 5)) return choice(s.dof == id-DofBase, id < DofBase+3 || s.hasHub);
    if (in(FocusBase, backMark+1)) return choice(s.focus == id-FocusBase, s.dof != 0);
    if (in(ApertureBase, static_cast<UINT>(std::size(fStops)))) return choice(s.aperture == id-ApertureBase, s.dof != 0);
    if (in(22061, 8)) return choice(cfg.dofDebug == id-22061, s.dof >= 3);
    if (in(22070, 3)) return choice(cfg.dofCap == (id == 22070 ? 4.f : id == 22071 ? 7.f : 12.f), s.dof >= 3);
    if (in(22073, 2)) return choice(cfg.dofBlades == (id == 22073 ? 0u : 6u), s.dof == 3);
    if (in(22075, 2)) return choice(cfg.dofRotation == (id == 22075 ? 0.f : .52359878f), s.dof == 3);
    if (in(22077, 3)) {
        const auto cap = SandboxState::maxLensSpp(s.outputSize({s.width, s.height}));
        const UINT spp = 1u << (id-22077);
        return choice(std::min(s.mode.dofSpp, cap) == spp, s.dof == 4 && spp <= cap);
    }
    return {};
}

// Returns whether the menu offers anything. A submenu that offers nothing is grayed.
bool updateItems(const SandboxState& s, HMENU menu) {
    bool any = false;
    for (int i = 0; i < GetMenuItemCount(menu); ++i) {
        MENUITEMINFOW info{};
        info.cbSize = sizeof(info);
        info.fMask = MIIM_FTYPE | MIIM_STATE | MIIM_ID | MIIM_SUBMENU;
        if (!GetMenuItemInfoW(menu, i, TRUE, &info) || (info.fType & MFT_SEPARATOR)) continue;
        ItemState state;
        if (info.hSubMenu) state.enabled = updateItems(s, info.hSubMenu) || menu == s.bar;
        else state = itemState(s, info.wID);
        any |= state.enabled;
        info.fMask = MIIM_FTYPE | MIIM_STATE;
        info.fType = state.radio ? MFT_RADIOCHECK : MFT_STRING;
        info.fState = (state.on ? MFS_CHECKED : MFS_UNCHECKED) | (state.enabled ? MFS_ENABLED : MFS_GRAYED);
        SetMenuItemInfoW(menu, i, TRUE, &info);
    }
    return any;
}

void checkMenu(const SandboxState& s) {
    auto rename = [&](UINT id, const std::wstring& text) { ModifyMenuW(s.bar, id, MF_BYCOMMAND | MF_STRING, id, text.c_str()); };
    const auto& cfg = s.mode.settings;
    const auto& n = cfg.neural;
    const auto pipeline = s.mode.pipeline();
    const bool ndl = pipeline == Pipeline::CyNdl;

    std::wstring hint;
    if (!s.hasHub) hint = L"Indisponibles : CyNNL n'a pas d\u00e9marr\u00e9 sur ce GPU";
    else if (ndl) hint = L"CyNDL remplace le transport : seuls quelques modules s'ajoutent";
    else if (pipeline == Pipeline::RestirDiGi) hint = L"Transport neuronal : choisir Wavefront ou ReSTIR PT dans Rendu";
    else {
        for (auto [on, name] : {std::pair{n.enableNrc, L"CyNRC"}, {n.enableNpg, L"CyNPG"}, {n.enableNvc, L"CyNVC"},
                                {n.enableNcc, L"CyNCC"}, {n.enableBssrdf, L"CyBSSRDF"}, {n.enable3dgne, L"Cy3DGNE"}, {n.enableNfi, L"CyNFI"}})
            if (on) hint += (hint.empty() ? L"Actifs : " : L", ") + std::wstring(name);
        if (hint.empty()) hint = L"Aucun module actif";
    }
    rename(ModulesHint, hint);

    wchar_t summary[180]{};
    if (ndl && cfg.ndl.profile == 3)
        std::swprintf(summary, std::size(summary), L"%llu images  /  %u chemins + %u pour les sondes",
                      static_cast<unsigned long long>(s.lastNdl.ndlFrames), s.lastNdl.ndlTracedPaths, s.lastNdl.ndlProbePaths);
    else if (ndl)
        std::swprintf(summary, std::size(summary), L"%llu images  /  %llu mises \u00e0 jour  /  %u chemins par image",
                      static_cast<unsigned long long>(s.lastNdl.ndlFrames),
                      static_cast<unsigned long long>(s.lastNdl.ndlUpdates), s.lastNdl.ndlTracedPaths);
    rename(NdlStats, ndl ? summary : L"CyNDL inactif : les r\u00e9glages ci-dessous sont indisponibles");
    rename(VK_TAB, ndl && cfg.ndl.profile == 3 && cfg.ndl.screenLighting() ? L"Sans effets \u00e0 gauche, avec effets \u00e0 droite\tTab"
                                                                         : L"Brut \u00e0 gauche, trait\u00e9 \u00e0 droite\tTab");
    updateItems(s, s.bar);
}

void changeMode(HWND hwnd, SandboxState& s, rayxel::Result<RenderMode> result, bool modified = false) {
    if (!result) {
        warn(hwnd, result.status().message);
        return;
    }
    auto next = result.takeValue();
    const auto& n = next.settings.neural;
    if (!s.hasHub && (next.pipeline() == Pipeline::CyNdl || n.enableNrc || n.enableNpg || n.enableNvc || n.enableNcc || n.enableBssrdf ||
                      n.enableNkp || n.enable3dgne || n.enableNfi)) {
        warn(hwnd, "CyNNL indisponible sur ce GPU.");
        return;
    }
    if (auto st = next.validate(); !st) {
        warn(hwnd, st.message);
        return;
    }
    if (!s.pendingReturn)
        s.pendingReturn = SandboxState::Selection{s.mode, s.previous, s.aov, s.dof, s.ndlRemaining,
                                                  s.modified, s.compare};
    if (!s.mode.finalFrame && next.finalFrame) s.previous = s.mode;
    if (s.mode.pipeline() != next.pipeline() && next.pipeline() == Pipeline::CyNdl) {
        s.aov = rayxel::render::AovType::Combined;
        s.compare = false;
    }
    s.ndlRemaining = 0;
    s.requestResetNdl = s.captureNdl = false;
    s.lastNdl = {};
    s.mode = std::move(next);
    s.dof=s.mode.dof;
    s.modified = modified;
    s.requestReset = true;
}

void restoreSelection(SandboxState& s) {
    auto& saved = *s.pendingReturn;
    s.mode = std::move(saved.mode);
    s.previous = std::move(saved.previous);
    s.aov = saved.aov;
    s.dof = saved.dof;
    s.ndlRemaining = saved.ndlRemaining;
    s.modified = saved.modified;
    s.compare = saved.compare;
    s.pendingReturn.reset();
    s.requestReset = true;
    s.meter.reset();
}

void menuCommand(HWND hwnd, SandboxState& s, UINT command) {
    auto in = [command](UINT base, UINT count) { return command >= base && command < base+count; };
    if (command < PipelineBase) {
        SendMessageW(hwnd, WM_KEYDOWN, command, 0);
    } else if ((command>=SceneBase && command<SceneBase+shotCount) ||
               command==SceneNext || command==ScenePrev || command==SceneHome) {
        if (command==SceneNext) s.selected=(s.selected+1)%shotCount;
        else if (command==ScenePrev) s.selected=(s.selected+shotCount-1)%shotCount;
        else if (command!=SceneHome) s.selected=command-SceneBase;
        if (s.orbit.index!=s.selected) {
            const bool studio=shots[s.selected].lensMm>0;
            if (!s.focusChosen) s.focus=studio ? frontMark : 3u;
            if (!s.apertureChosen) s.aperture=studio ? 0u : 1u;
        }
        s.orbit.frame(s.selected);
        s.paused=false;
        s.requestReset=true;
        s.meter.reset();
    } else if (command <= PipelineBase+3) {
        auto next = s.mode;
        next.selectPipeline(static_cast<Pipeline>(command - PipelineBase));
        if (next.dof==4 && next.pipeline()!=Pipeline::Wavefront) {
            next.dof=3;
            next.settings.dofModel.clear();
        }
        next.name = "Custom";
        changeMode(hwnd, s, std::move(next), true);
    } else if (command >= PresetBase && command < PresetBase + RenderMode::presets.size()) {
        changeMode(hwnd, s, RenderMode::preset(RenderMode::presets[command - PresetBase]));
    } else if (command >= ResolutionBase && command < ResolutionBase + std::size(resolutions)) {
        const auto index = command - ResolutionBase;
        if (s.resolution == index) return;
        s.resolution = index;
        s.requestReset = true;
        s.meter.reset();
        s.captureNdl = false;
        s.lastNdl = {};
    } else if(command>=22070&&command<=22079){
        auto& optical=s.mode.settings;
        if(command<=22072)optical.dofCap=command==22070?4.f:command==22071?7.f:12.f;
        else if(command<=22074)optical.dofBlades=command==22073||s.dof==4?0u:6u;
        else if(command<=22076)optical.dofRotation=command==22075?0.f:.52359878f;
        else if(s.dof==4&&s.mode.pipeline()==Pipeline::Wavefront&&!s.mode.finalFrame)s.mode.dofSpp=1u<<(command-22077);
        s.requestReset=true;
    } else if(command>=22060&&command<=22068){
        if(command==22060)s.mode.settings.dofTemporal=!s.mode.settings.dofTemporal;
        else s.mode.settings.dofDebug=command-22061;
        s.requestReset=true;
    } else if (command>=DofBase && command<ApertureBase+std::size(fStops)) {
        if (command<=DofBase+4) {
            auto next=s.mode;
            next.dof=command-DofBase;
            if (next.dof!=s.dof) next.settings.dofModel.clear();
            if (next.dof==4) {
                // PT needs the complete lens batch, before any denoising or upscaling.
                next.finalFrame=next.oidn=next.oidnFast=next.oidnIdle=false;
                next.selectPipeline(Pipeline::Wavefront);
                next.settings.dofBlades=0;
                next.settings.adaptiveThreshold=0;
                next.settings.stabilize=false;
                auto& n=next.settings.neural;
                n.enableNkp=n.nkpUpscale=n.nkpFast=n.enableNfi=n.enable3dgne=n.g3dUseNeuralModel=false;
                next.name="Wavefront";
            }
            changeMode(hwnd,s,std::move(next),true);
        }
        else if (command>=ApertureBase) { s.aperture = command-ApertureBase; s.apertureChosen=true; }
        else if (command>=FocusBase && command<=FocusBase+backMark) { s.focus = command-FocusBase; s.focusChosen=true; }
        if(command>=ApertureBase){s.mode.fStop=fStops[s.aperture];s.mode.apertureOverride=true;}
        else if(command>=FocusBase){
            s.mode.focusOverride=s.focus>0&&s.focus<frontMark;
            if(s.mode.focusOverride)s.mode.focus=focusMeters[s.focus];
        }
        s.requestReset = true;
        s.meter.reset();
    } else if (command == NdlDefault) {
        changeMode(hwnd, s, RenderMode::preset("cyndl"));
    } else if (command == Shortcuts) {
        showShortcuts(hwnd);
    } else if (command == CheckUpdates && !updater.empty()) {
        checkUpdates(hwnd);
    } else if (in(ToneBase, 4)) {
        s.toneMap = static_cast<rayxel::render::ToneMapOperator>(command - ToneBase);
    } else if (in(ExposureBase, 2*kMaxStops+1)) {
        s.stops = static_cast<int>(command - ExposureBase) - kMaxStops;
    } else if (in(BounceBase+1, 32)) {
        s.mode.settings.maxBounces = command - BounceBase;
        s.modified = s.requestReset = true;
    } else if (in(NdlScaleBase, 100) || in(NdlSppBase, 100) || in(NdlRunBase, 1025) ||
               in(NdlPointsBase, rayxel::neural::NdlSettings::maxPoints+1)) {
        if (s.mode.pipeline() != Pipeline::CyNdl) return;
        auto& cfg = s.mode.settings;
        auto& ndl = cfg.ndl;
        if (command == NdlCapture) {
            s.captureNdl = s.lastNdl.width != 0;
            return;
        }
        if (command == NdlGrid || command == NdlGtao || command == NdlSsgi) {
            if (ndl.profile != 3) return;
            if (command == NdlGrid) ndl.grid = !ndl.grid;
            if (command == NdlGtao) ndl.gtao = !ndl.gtao;
            if (command == NdlSsgi) ndl.ssgi = !ndl.ssgi;
            s.modified = true;
            s.paused = false;
            s.meter.reset();
            return;
        }
        if (command == NdlFreeze || command == NdlReset || command == NdlTemporal) {
            SendMessageW(hwnd, WM_KEYDOWN, command == NdlFreeze ? 'F' : command == NdlReset ? 'X' : 'Z', 0);
            return;
        }
        if (command == NdlAdvance || in(NdlRunBase+1, 1024)) {
            s.ndlRemaining = command == NdlAdvance ? 1u : command - NdlRunBase;
            cfg.neural.freezeWeights = false;
            if (command != NdlAdvance) s.requestResetNdl = true;
            s.requestReset = true;
            s.paused = false;
            return;
        }
        // These choices restart the training: a frozen network would keep its previous weights.
        auto restart = [&](auto& value, auto next) {
            if (value == next) return false;
            value = next;
            cfg.neural.freezeWeights = false;
            s.ndlRemaining = 0;
            return true;
        };
        if (in(NdlScaleBase+1, 4)) cfg.ndlScale = command - NdlScaleBase;
        else if (in(NdlPointsBase, rayxel::neural::NdlSettings::maxPoints+1)) ndl.points = command - NdlPointsBase;
        else if (in(NdlSppBase+1, 32)) ndl.spp = command - NdlSppBase;
        else if (in(NdlStepsBase+1, 2)) ndl.steps = command - NdlStepsBase;
        else if (in(NdlCorrectionBase, 17)) ndl.correction = command - NdlCorrectionBase;
        else if (in(NdlProfileBase, 4)) { if (!restart(ndl.profile, command - NdlProfileBase)) return; }
        else if (in(NdlModelBase, 3)) { if (!restart(ndl.model, static_cast<rayxel::neural::NdlModel>(command - NdlModelBase))) return; }
        else if (in(NdlStartBase, 3)) { if (!restart(ndl.start, static_cast<rayxel::neural::NdlStart>(command - NdlStartBase))) return; }
        else return;
        s.modified = s.requestReset = true;
    } else if (command == PtMis || (command > PtCandidatesBase && command <= PtCandidatesBase+4)) {
        if (s.mode.pipeline() != Pipeline::RestirPt) return;
        auto& cfg = s.mode.settings;
        if (command == PtMis) cfg.ptMis = !cfg.ptMis;
        else cfg.ptCandidates = command - PtCandidatesBase;
        s.modified = s.requestReset = true;
    } else if (command > NrcBounceBase && command < NrcBounceBase + s.mode.settings.maxBounces) {
        if (!s.mode.settings.neural.enableNrc) return;
        s.mode.settings.neural.nrcCacheBounce = command - NrcBounceBase;
        s.modified = s.requestReset = true;
    } else if (command == SaveMod) {
        std::error_code ec;
        std::filesystem::create_directories(s.modDir, ec);
        unsigned index = 1;
        std::filesystem::path file;
        do {
            file = s.modDir / ("Custom-" + std::to_string(index++) + ".rxmod");
        } while (!ec && std::filesystem::exists(file, ec));
        if (auto st = s.mode.saveMod(file); !st)
            warn(hwnd, st.message);
        else {
            s.mode.name = rayxel::pathText(file.stem());
            s.modified = false;
            refreshMods(s);
        }
    } else if (command == ReloadMods) refreshMods(s);
    else if (command >= ModBase && command - ModBase < s.mods.size())
        changeMode(hwnd, s, RenderMode::loadMod(s.mods[command - ModBase]));
}

LRESULT CALLBACK sandboxWndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    auto* st = reinterpret_cast<SandboxState*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    switch (msg) {
        case WM_EXITMENULOOP:
        case WM_EXITSIZEMOVE:
            if (st) st->meter.reset();
            return 0;
        case WM_INITMENU:
            if (st) checkMenu(*st);
            return 0;
        case WM_COMMAND:
            if (st) menuCommand(hwnd, *st, LOWORD(wParam));
            return 0;
        case WM_CLOSE:
        case WM_DESTROY:
            if (st) st->running = false;
            PostQuitMessage(0);
            return 0;
        case WM_SIZE:
            if (st && wParam != SIZE_MINIMIZED) {
                const rayxel::u32 w = LOWORD(lParam);
                const rayxel::u32 h = HIWORD(lParam);
                if (w > 0u && h > 0u) {
                    st->width = w;
                    st->height = h;
                    st->resized = true;
                }
            }
            return 0;
        case WM_RBUTTONDOWN:
            if (st && !st->dragging) {
                st->aov = rayxel::render::AovType::Combined;
                st->movingSplit = st->compare = true;
                st->moveSplit(static_cast<short>(LOWORD(lParam)));
                SetCapture(hwnd);
            }
            return 0;
        case WM_RBUTTONUP:
            if (st && st->movingSplit) { st->movingSplit = false; ReleaseCapture(); }
            return 0;
        case WM_CAPTURECHANGED:
            if (st) st->movingSplit = st->dragging = false;
            return 0;
        case WM_LBUTTONDOWN:
            if (st && !st->movingSplit) {
                st->dragging = true;
                st->lastMouseX = static_cast<short>(LOWORD(lParam));
                st->lastMouseY = static_cast<short>(HIWORD(lParam));
                SetCapture(hwnd);
            }
            return 0;
        case WM_LBUTTONUP:
            if (st && st->dragging) {
                st->dragging = false;
                ReleaseCapture();
            }
            return 0;
        case WM_MOUSEMOVE:
            if (st && st->movingSplit)
                st->moveSplit(static_cast<short>(LOWORD(lParam)));
            if (st && st->dragging) {
                const int x = static_cast<short>(LOWORD(lParam));
                const int y = static_cast<short>(HIWORD(lParam));
                const int dx = x - st->lastMouseX;
                const int dy = y - st->lastMouseY;
                st->lastMouseX = x;
                st->lastMouseY = y;
                st->orbit.yaw -= static_cast<float>(dx) * 0.006f;
                st->orbit.pitch = std::clamp(st->orbit.pitch + static_cast<float>(dy) * 0.006f, -1.45f, 1.45f);
            }
            return 0;
        case WM_MOUSEWHEEL:
            if (st) {
                const short delta = GET_WHEEL_DELTA_WPARAM(wParam);
                st->orbit.distance = std::clamp(st->orbit.distance * (delta > 0 ? 0.92f : 1.08f), 0.5f, 15.0f);
            }
            return 0;
        case WM_KEYDOWN:
            if (st) {
                auto& n = st->mode.settings.neural;
                const auto key = static_cast<UINT>(wParam);
                if (key==VK_LEFT || key==VK_RIGHT || key==VK_UP || key==VK_DOWN) {
                    auto& orbit=st->orbit;
                    const float step=(GetKeyState(VK_SHIFT)&0x8000) ? .65f : .15f;
                    const float forward=step*float((key==VK_UP)-(key==VK_DOWN));
                    const float side=step*float((key==VK_RIGHT)-(key==VK_LEFT));
                    orbit.targetX+=std::cos(orbit.yaw)*side-std::sin(orbit.yaw)*forward;
                    orbit.targetZ-=std::sin(orbit.yaw)*side+std::cos(orbit.yaw)*forward;
                    st->paused=false;
                    return 0;
                }
                if (key==VK_NEXT || key==VK_PRIOR || key==VK_HOME) {
                    if (!(lParam & (1L<<30))) menuCommand(hwnd,*st,key==VK_HOME ? SceneHome :
                                                         key==VK_NEXT ? SceneNext : ScenePrev);
                    return 0;
                }
                if (st->mode.pipeline() == Pipeline::CyNdl && st->mode.settings.ndl.profile == 3 &&
                    (key == VK_F1 || key == VK_F2)) {
                    if (!(lParam & (1L << 30))) menuCommand(hwnd, *st, key == VK_F1 ? NdlGtao : NdlSsgi);
                    return 0;
                }
                if (key == VK_F8 || (key >= 'A' && key <= 'Z' && std::string_view("NGVCBJKUMLEIYFXZ").find(static_cast<char>(key)) != std::string_view::npos)) {
                    if (!allowed(*st, key) || (lParam & (1L << 30))) return 0;
                    st->modified = true;
                    st->requestReset = true;
                }
                if (st->mode.pipeline() == Pipeline::CyNdl &&
                    ((key >= VK_F1 && key <= VK_F4) || key == '7')) return 0;
                const bool viewKey = (key >= '0' && key <= '9') || (key >= VK_F1 && key <= VK_F7);
                if (viewKey) st->compare = false;
                if ((key == VK_SPACE || key == VK_TAB || key == VK_F9 || key == VK_F11) && (lParam & (1L << 30))) return 0;
                switch (wParam) {
                    case VK_ESCAPE: st->running = false; break;
                    case VK_SPACE: st->paused = !st->paused; break;
                    case VK_F9: st->limitFps = !st->limitFps; st->meter.reset(); break;
                    case VK_F12: if (!(lParam & (1L << 30))) openManual(hwnd); break;
                    case VK_F11: st->showTime = !st->showTime; break;
                    case VK_TAB:
                        st->aov = rayxel::render::AovType::Combined;
                        st->compare = !st->compare;
                        break;
                    case VK_F1: st->aov = rayxel::render::AovType::DiffuseDirect; break;
                    case VK_F2: st->aov = rayxel::render::AovType::DiffuseIndirect; break;
                    case VK_F3: st->aov = rayxel::render::AovType::SpecularDirect; break;
                    case VK_F4: st->aov = rayxel::render::AovType::SpecularIndirect; break;
                    case VK_F5: st->aov = rayxel::render::AovType::DiffuseAlbedo; break;
                    case VK_F6: st->aov = rayxel::render::AovType::SpecularAlbedo; break;
                    case VK_F7: st->aov = rayxel::render::AovType::RawCombined; break;
                    case '1': st->aov = rayxel::render::AovType::Combined; break;
                    case '2': st->aov = rayxel::render::AovType::Albedo; break;
                    case '3': st->aov = rayxel::render::AovType::Normal; break;
                    case '4': st->aov = rayxel::render::AovType::Depth; break;
                    case '5': st->aov = rayxel::render::AovType::Emission; break;
                    case '6': st->aov = rayxel::render::AovType::Motion; break;
                    case '7': st->aov = rayxel::render::AovType::Variance; break;
                    case '8': st->aov = rayxel::render::AovType::Diffuse; break;
                    case '9': st->aov = rayxel::render::AovType::Specular; break;
                    case '0': st->aov = rayxel::render::AovType::Cryptomatte; break;
                    case 'T':
                        st->toneMap = static_cast<rayxel::render::ToneMapOperator>(
                            (static_cast<rayxel::u32>(st->toneMap) + 1u) % 4u);
                        break;
                    case 'H':
                        if (!(lParam & (1L << 30))) {
                            if (!st->mode.finalFrame) changeMode(hwnd, *st, RenderMode::preset("quality"));
                            else if (st->previous) changeMode(hwnd, *st, *st->previous);
                            else changeMode(hwnd, *st, RenderMode::preset(st->hasHub ? "realtime" : "progressive"));
                        }
                        break;
                    case 'R': st->requestReset = true; break;
                    case 'N': n.enableNrc = !n.enableNrc; break;
                    case 'G': n.enableNpg = !n.enableNpg; break;
                    case 'V': n.enableNvc = !n.enableNvc; break;
                    case 'C': n.enableNcc = !n.enableNcc; break;
                    case 'B':
                        n.enableBssrdf = !n.enableBssrdf;
                        if (n.enableBssrdf) st->mode.settings.randomWalkSss = false;
                        break;
                    case 'J':
                        st->mode.settings.randomWalkSss = !st->mode.settings.randomWalkSss;
                        if (st->mode.settings.randomWalkSss) n.enableBssrdf = false;
                        break;
                    case 'Y':
                        if (!st->mode.finalFrame) {
                            st->mode.oidnIdle = !st->mode.oidnIdle;
                            break;
                        }
                        st->mode.oidn = !st->mode.oidn;
                        if (!st->mode.oidn) st->mode.oidnFast = false;
                        break;
                    case VK_F8:
                        st->mode.oidn = true;
                        st->mode.oidnFast = !st->mode.oidnFast;
                        break;
                    case 'M': n.nkpFast = !n.nkpFast; break;
                    case 'K':
                        n.enableNkp = !n.enableNkp;
                        if (!n.enableNkp) n.nkpFast = n.nkpUpscale = st->mode.settings.stabilize = false;
                        break;
                    case 'U':
                        n.nkpUpscale = !n.nkpUpscale;
                        if (n.nkpUpscale) st->mode.oidnIdle = false;
                        n.enableNkp = true;
                        if (!n.nkpUpscale && st->mode.pipeline() == Pipeline::Wavefront) st->mode.settings.stabilize = false;
                        break;
                    case 'L': n.g3dUseNeuralModel = !n.g3dUseNeuralModel; break;
                    case 'E': n.enable3dgne = !n.enable3dgne; break;
                    case 'I':
                        n.enableNfi = !n.enableNfi;
                        if (n.enableNfi) st->mode.settings.stabilize = false;
                        break;
                    case 'Z':
                        if (st->mode.pipeline() == Pipeline::CyNdl) {
                            auto& ndl = st->mode.settings.ndl;
                            ndl.temporal = !ndl.temporal;
                            break;
                        }
                        st->mode.settings.stabilize = !st->mode.settings.stabilize;
                        if (st->mode.settings.stabilize) n.enableNfi = false;
                        break;
                    case 'P': case 'O': {
                        Pipeline next = key == 'P' ? Pipeline::RestirDiGi : Pipeline::RestirPt;
                        if (next == st->mode.pipeline()) next = Pipeline::Wavefront;
                        menuCommand(hwnd, *st, PipelineBase + static_cast<UINT>(next));
                        break;
                    }
                    case 'F':
                        st->ndlRemaining = 0;
                        n.freezeWeights = !n.freezeWeights;
                        break;
                    case 'X':
                        if (st->mode.pipeline() == Pipeline::CyNdl) {
                            st->ndlRemaining = 0;
                            n.freezeWeights = false;
                            st->requestResetNdl = true;
                        } else st->requestResetNeural = true;
                        break;
                    case 'S': st->requestSave = true; break;
                    case 'A': st->orbit.yaw -= 0.08f; break;
                    case 'D': st->orbit.yaw += 0.08f; break;
                    case 'W': st->orbit.distance = std::max(0.5f, st->orbit.distance - 0.15f); break;
                    case 'Q': st->orbit.distance = std::min(15.0f, st->orbit.distance + 0.15f); break;
                    default: break;
                }
            }
            return 0;
        default:
            return DefWindowProcW(hwnd, msg, wParam, lParam);
    }
}
#endif

} // namespace

int main(int argc, char** argv) {
#if defined(_WIN32)
    findInstallation();
#endif
    for (const auto& shot : rayxel::app::intelShots) {
        std::error_code ec;
        if (std::filesystem::is_regular_file(intelFile(shot), ec)) shots.push_back(shot);
    }
    shotCount = static_cast<rayxel::u32>(shots.size());
    bool headless = false;
    bool presentTest = false, sceneTest=false, modTest=false;
    rayxel::u32 selected=0, dofMode=0;
    std::vector<std::pair<std::string,std::string>> lensOptions;
    bool live = false, split = false, fastNkp = false, fastOidn = false;
    bool validation = true, explicitMode = false, explicitFrames = false;
    bool benchmark = false;
    bool streamLod = false;
    auto mode = RenderMode::preset("realtime").takeValue();
    if (argc == 1 && !userDir.empty()) {
        selected = static_cast<rayxel::u32>(rayxel::app::Set::Jade);
        mode = RenderMode::preset("balanced").takeValue();
        validation = false;
    }
    rayxel::u32 headlessFrames = 8u;
    rayxel::u32 width = 1280u;
    rayxel::u32 height = 720u;
    rayxel::u32 resolution = 0;
    std::string shaderDir, outPng, interpolatedPng;
    std::vector<std::pair<std::string, std::string>> ndlOptions;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto nextVal = [&]() -> const char* { return (i + 1 < argc) ? argv[++i] : ""; };
        if (arg == "--present-test") presentTest = true;
        else if (arg == "--scene-test") presentTest=sceneTest=true;
        else if (arg == "--mod-test") presentTest=modTest=true;
        else if (arg == "--scene") {
            std::string name=nextVal();
            selected=0;
            while (selected<shotCount && name!=shots[selected].key) ++selected;
            if (selected==shotCount) { std::fprintf(stderr,"Unknown or missing scene. Prepare Intel samples with scripts/intel_scenes.py. See --help.\n"); return 1; }
        }
        else if(arg=="--dof"||arg=="--focus"||arg=="--f-stop"||arg.starts_with("--dof-")){
            auto key=arg.substr(2);std::replace(key.begin(),key.end(),'-','_');
            lensOptions.emplace_back(key,nextVal());
        }
        else if (arg == "--live") live = true;
        else if (arg.starts_with("--ndl-")) ndlOptions.emplace_back(arg.substr(6), nextVal());
        else if (arg == "--split") split = true;
        else if (arg == "--nkp-fast") fastNkp = true;
        else if (arg == "--oidn-fast") fastOidn = true;
        else if (arg == "--quality" || arg == "--preset" || arg == "--mod") {
            if (explicitMode) { std::fprintf(stderr, "Choose one preset or mod\n"); return 1; }
            explicitMode = true;
            auto result = arg == "--mod" ? RenderMode::loadMod(nextVal())
                                         : RenderMode::preset(arg == "--quality" ? "quality" : nextVal());
            if (!result) { std::fprintf(stderr, "%s\n", result.status().message.c_str()); return 1; }
            mode = result.takeValue();
        }
        else if (arg == "--no-validation") validation = false;
        else if (arg == "--stream-lod") streamLod = true;
        else if (arg == "--benchmark") benchmark = headless = true;
        else if (arg == "--headless") headless = true;
        else if (arg == "--png" || arg == "--png-interpolated") {
            auto& destination = arg == "--png" ? outPng : interpolatedPng;
            destination = nextVal();
            if (destination.empty() || destination.starts_with("--")) {
                std::fprintf(stderr, "Expected a PNG output path\n"); return 1;
            }
        }
        else if (arg == "--frames") { explicitFrames = true; headlessFrames = static_cast<rayxel::u32>(std::strtoul(nextVal(), nullptr, 10)); }
        else if (arg == "--width") width = static_cast<rayxel::u32>(std::strtoul(nextVal(), nullptr, 10));
        else if (arg == "--height") height = static_cast<rayxel::u32>(std::strtoul(nextVal(), nullptr, 10));
        else if (arg == "--render-size") {
            const std::string size = nextVal();
            resolution = 0;
            for (rayxel::u32 j = 1; j < std::size(resolutions); ++j) {
                const auto e = resolutions[j].extent;
                if (size == std::to_string(e.width) + "x" + std::to_string(e.height)) resolution = j;
            }
            if (!resolution && size != "auto") {
                std::fprintf(stderr, "Unknown --render-size '%s'. See --help for available sizes.\n", size.c_str());
                return 1;
            }
        }
        else if (arg == "--shaders") shaderDir = nextVal();
        else if (arg == "--help") {
            std::puts("rayxel_sandbox [--preset realtime|realtime-pt|progressive|neural|balanced|quality|cyndl | --mod file.rxmod]\n"
                      "  [--stream-lod] [--scene showcase|cornell|jade|ambre|porcelaine|orbites|focus|sponza|sponza-base|jungle] [--dof off|physical|realtime|neural-realtime|neural-pt] [--dof-debug 0..7 --dof-temporal 0|1]\n"
                      "  [--live] [--split] [--nkp-fast] [--oidn-fast] [--width W --height H] [--no-validation]\n"
                      "  [--render-size auto|640x640|1024x1024|1536x1536|2048x2048|1280x720|1920x1080|2560x1440|3840x2160]\n"
                      "  [--ndl-spp 1..32 --ndl-points auto|1..16384 --ndl-steps 1|2]\n"
                      "  [--ndl-scale 1|2|4 --ndl-model lite|balanced|ultra]\n"
                      "  [--ndl-profile game --ndl-gtao 0|1 --ndl-ssgi 0|1]\n"
                      "  [--benchmark | --headless | --present-test | --scene-test | --mod-test] [--frames N]\n"
                      "  [--png file.png] [--png-interpolated middle.png] save the last frames after timing");
            return 0;
        } else { std::fprintf(stderr, "Unknown option: %s\n", arg.c_str()); return 1; }
    }

    if (modTest && (sceneTest || headless)) return 1;
    if (sceneTest) {
        if (headless || mode.finalFrame) return 1;
        headlessFrames=2*shotCount+2;
        explicitFrames=true;
    }
    for(auto& [key,v]:lensOptions)if(auto st=mode.setDofOption(key,v);!st){
        std::fprintf(stderr,"%s\n",st.message.c_str());return 1;
    }
    dofMode=mode.dof;
    const auto initialFocus=shots[selected].lensMm>0 ? frontMark : 3u;
    const auto initialAperture=shots[selected].lensMm>0 ? 0u : 1u;
    if (headless && (live || split)) {
        std::fprintf(stderr, "--live and --split require the interactive viewer\n"); return 1;
    }
    for (const auto& [key, value] : ndlOptions) {
        if (auto st = mode.setNdlOption(key, value); !st) {
            std::fprintf(stderr, "%s\n", st.message.c_str()); return 1;
        }
    }
    if (fastNkp) mode.settings.neural.enableNkp = mode.settings.neural.nkpFast = true;
    if (fastOidn) mode.oidn = mode.oidnFast = true;
    if (auto st = mode.validate(); !st) { std::fprintf(stderr, "%s\n", st.message.c_str()); return 1; }
    if ((!outPng.empty() || !interpolatedPng.empty()) && !headless) {
        std::fprintf(stderr, "PNG export requires --benchmark or --headless\n"); return 1;
    }
    if (!interpolatedPng.empty() && (!mode.settings.neural.enableNfi || interpolatedPng == outPng)) {
        std::fprintf(stderr, "An interpolated PNG requires CyNFI and a distinct path\n"); return 1;
    }
    if (shaderDir.empty()) {
        std::filesystem::path exeDir = std::filesystem::path(argv[0]).parent_path();
        shaderDir = std::filesystem::exists(exeDir / "shaders") ? (exeDir / "shaders").string() : "shaders";
    }

    if (!explicitFrames && (mode.finalFrame || ((mode.oidnIdle || mode.pipeline() == Pipeline::CyNdl) && headless)))
        headlessFrames = (mode.samples - 1) / mode.settings.samplesPerStep + 1;
    if (!explicitFrames && benchmark) headlessFrames = 96;
    // Render the initial mode first, then exercise the actual Mods menu in the same session.
    const auto switchAt = headlessFrames;
    if (modTest) {
        if (!switchAt || switchAt > 0xfffffff0u) return 1;
        headlessFrames += 4;
    }
    if (benchmark && mode.finalFrame) {
        std::fprintf(stderr, "Use rayxel_cli --repeat for final frames\n"); return 1;
    }
    if (!width || !height || !headlessFrames) return 1;
    if (headless && resolution) {
        width = resolutions[resolution].extent.width;
        height = resolutions[resolution].extent.height;
    }
    if (headless) {
        rayxel::neural::NeuralDeviceRequest request{};
        rayxel::rhi::DeviceDesc dd{};
        dd.applicationName = "RayXel Sandbox (Headless)";
        dd.enableValidation = validation;
        dd.headless = true;
        dd.hostDeviceRequest = request.callback();
        dd.pipelineCachePath = (std::filesystem::path(argv[0]).parent_path() / "rayxel_sandbox.vkcache").string();
        auto devRes = rayxel::rhi::createVulkanDevice(dd);
        if (!devRes) {
            std::fprintf(stderr, "Device init failed: %s\n", devRes.status().message.c_str());
            return 1;
        }
        auto device = devRes.takeValue();
        rxs::Textures textures(*device);
        rxs::Bounds bounds;
        rayxel::scene::Scene scene(*device);
        std::unique_ptr<rxs::GeometryStream> stream;
        if (auto st = loadShot(scene, shots[selected], textures, bounds, streamLod, stream); !st) {
            std::fprintf(stderr,"Scene error: %s\n",st.message.c_str()); return 1;
        }
        rayxel::neural::NeuralHub hub;
        if (request.usable()) {
            if (auto st = hub.initialize(*device, request, bounds.lo, bounds.hi); !st) {
                std::fprintf(stderr, "%s\n", st.message.c_str()); return 1;
            }
        }
        RenderSession session(*device);
        if (auto st = session.initialize(shaderDir); !st) { std::fprintf(stderr, "%s\n", st.message.c_str()); return 1; }
        if (hub.isInitialized()) session.setNeuralHub(&hub);
        auto rs = mode.settings;
        if(mode.dof==4&&!mode.finalFrame)rs.samplesPerStep=mode.dofSpp;
        rs.width = width;
        rs.height = height;
        rs.ndl.weights = trainedWeights(shots[selected]);
        OrbitController orbit;
        orbit.frame(selected);
        const auto homeYaw=orbit.yaw;
        scene.setCamera(orbit.toCamera({width,height},dofMode,initialFocus,initialAperture,mode));
        std::printf("[Scene] %s | %u instances | %u lights\n",shots[selected].key,scene.instanceCount(),scene.lightCount());
        std::vector<double> times;
        double total = 0, first = 0;
        const rayxel::u32 warm = benchmark ? 12 : 0;
        rayxel::u32 intermediate = 0;
        for (rayxel::u32 f = 0; f < headlessFrames + warm; ++f) {
            if (benchmark) {
                orbit.yaw = homeYaw + 0.18f * std::sin(0.055f * static_cast<float>(f));
                scene.setCamera(orbit.toCamera({width,height},dofMode,initialFocus,initialAperture,mode));
            }
            // Charge the page read and GPU replacement to the frame in streaming tests.
            double streamMs = 0;
            if (stream) {
                const auto start = std::chrono::steady_clock::now();
                if (auto st = stream->update(scene); !st) {
                    std::fprintf(stderr, "LOD error: %s\n", st.message.c_str());
                    return 1;
                }
                streamMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-start).count();
            }
            if (mode.finalFrame)
                rs.samplesPerStep = std::min(rs.samplesPerStep, mode.samples - session.stats().accumulatedSamples);
            if (auto st = session.renderStep(scene, rs); !st) {
                std::fprintf(stderr, "renderStep failed: %s\n", st.message.c_str());
                return 1;
            }
            if (f == 0) first = session.stats().lastStepMs;
            if (f >= warm) {
                times.push_back(session.stats().lastStepMs + streamMs);
                total += times.back();
                if (session.hasInterpolatedFrame()) ++intermediate;
            }
            if ((mode.finalFrame || (mode.oidnIdle && !benchmark)) && session.stats().accumulatedSamples >= mode.samples) break;
        }
        if (times.empty()) return 1;
        if (benchmark) {
            if (stream) std::printf("[LOD] switches=%u (including initial load)\n", stream->switches);
            const auto& b = scene.bvhStats();
            std::printf("[BVH] builds=%llu refits=%llu reuse=%llu rebases=%llu BLAS=%llu resident=%llu\n",
                static_cast<unsigned long long>(b.builds), static_cast<unsigned long long>(b.refits),
                static_cast<unsigned long long>(b.reuses), static_cast<unsigned long long>(b.rebases),
                static_cast<unsigned long long>(b.blasBuildBytes), static_cast<unsigned long long>(b.blasResidentBytes));
        }
        // Publishing OIDN invalidates the last intermediate. Export it first.
        if (!interpolatedPng.empty() && !rayxel::app::saveDisplayPng(session, width, height, interpolatedPng, true)) {
            std::fprintf(stderr, "No CyNFI frame or PNG export failed: %s\n", interpolatedPng.c_str()); return 1;
        }
        if (mode.oidn || (mode.oidnIdle && !benchmark && session.stats().accumulatedSamples >= mode.samples)) {
            if (auto st = session.denoiseOidn(false, mode.oidnFast, mode.oidnIdle); !st) { std::fprintf(stderr, "%s\n", st.message.c_str()); return 1; }
        }
        // Keep readback and encoding outside the timed camera loop.
        if (!outPng.empty() && !rayxel::app::saveDisplayPng(session, width, height, outPng)) {
            std::fprintf(stderr, "PNG export failed: %s\n", outPng.c_str()); return 1;
        }
        std::sort(times.begin(), times.end());
        const auto info = hub.info();
        const auto& n = rs.neural;
        if (mode.pipeline() == Pipeline::CyNdl)
            std::printf("[CyNDL] OnlineLive scale=1/%u updates=%llu training paths/frame=%u %s\n", rs.ndlScale,
                        static_cast<unsigned long long>(session.stats().ndlUpdates), session.stats().ndlTrainingPaths,
                        n.freezeWeights ? "frozen" : "learning");
        if (mode.pipeline() == Pipeline::CyNdl) {
            std::printf("[CyNDL] model=%s training frames=%llu points/frame=%u spp/point=%u steps/frame=%u bounces=%u\n",
                        rs.ndl.modelName(), static_cast<unsigned long long>(session.stats().ndlFrames),
                        session.stats().ndlPoints, rs.ndl.spp, rs.ndl.steps, rs.maxBounces);
            if (rs.ndl.profile == 3)
                std::printf("  CyNDL game: probe paths=%u/frame, grid blend=%d, GTAO=%d SSGI=%d\n",
                            session.stats().ndlProbePaths, int(rs.ndl.grid), int(rs.ndl.gtao), int(rs.ndl.ssgi));
        }
        if (n.nkpFast) std::puts("[Modules] CyNKP fast: temporal only, no A-Trous refinement");
        if (mode.oidnFast) std::puts("[Modules] OIDN fast");
        if (mode.oidnIdle && !session.oidnBackend().empty())
            std::printf("[Modules] OIDN idle from raw HDR (%s)\n", session.oidnBackend().data());
        auto state = [](bool enabled, bool ready) { return !enabled ? "off" : ready ? "ready" : "missing"; };
        std::printf("[Modules] CyNNL=%s CyNRC=%s CyNPG=%s CyNVC=%s CyNCC=%s CyBSSRDF=%s Cy3DGNE=%s\n",
                    info.available ? info.inferBackend.c_str() : "off",
                    state(n.enableNrc, info.nrcReady), state(n.enableNpg, info.npgReady),
                    state(n.enableNvc, info.nvcReady), state(n.enableNcc, info.nccReady),
                    state(n.enableBssrdf, info.bssrdfReady),
                    !n.enable3dgne ? "off" : n.g3dUseNeuralModel && info.g3dModelLoaded ? "model" : "analytical");
        std::printf("[Headless] %s | %s %ux%u | spp=%u CyNKP=%s scale=%u CyNFI=%s | real=%zu intermediate=%u "
                    "first=%.2f ms mean=%.2f ms p50=%.2f ms p95=%.2f ms calculated=%.2f fps validation=%s errors=%llu warnings=%llu\n",
                    mode.name.c_str(), mode.pipelineName(), width, height, session.stats().accumulatedSamples,
                    !rs.neural.enableNkp ? "off" : info.nkpNeural ? "neural" : "analytical", rs.neural.nkpUpscale ? 2 : 1,
                    !rs.neural.enableNfi ? "off" : info.nfiNeural ? "neural" : "analytical", times.size(), intermediate,
                    first, total / times.size(), times[times.size()/2], times[(times.size()*95-1)/100],
                    times.size()*1000.0/total, device->validationEnabled() ? "on" : "off",
                    static_cast<unsigned long long>(device->validationErrorCount()),
                    static_cast<unsigned long long>(device->validationWarningCount()));
        return device->validationErrorCount() == 0 ? 0 : 2;
    }

#if defined(_WIN32)
    SandboxState state{};
    state.mode = mode;
    state.selected=selected;
    state.orbit.frame(selected);
    state.dof=dofMode;
    state.focus=initialFocus;
    state.aperture=initialAperture;
    state.limitFps = live;
    state.compare = split;
    if (presentTest && !sceneTest && !modTest && !explicitMode) {
        state.mode.settings.neural.enableNfi = true;
        state.mode.settings.stabilize = false;
    }
    state.modDir = userDir.empty() ? bundledMods() : userDir / "mods";
    state.resolution = resolution;
    state.width = width;
    state.height = height;

    HINSTANCE hInst = GetModuleHandleW(nullptr);
    WNDCLASSW wc{};
    wc.lpfnWndProc = sandboxWndProc;
    wc.hInstance = hInst;
    wc.lpszClassName = L"RayXelSandboxWnd";
    wc.hCursor = LoadCursorW(nullptr, MAKEINTRESOURCEW(32512));
    RegisterClassW(&wc);

    RECT rc{0, 0, static_cast<LONG>(width), static_cast<LONG>(height)};
    AdjustWindowRect(&rc, WS_OVERLAPPEDWINDOW, TRUE);
    HWND hwnd = CreateWindowExW(
        0, wc.lpszClassName, L"RayXel", WS_OVERLAPPEDWINDOW | (presentTest ? 0u : WS_VISIBLE),
        CW_USEDEFAULT, CW_USEDEFAULT, rc.right - rc.left, rc.bottom - rc.top,
        nullptr, nullptr, hInst, nullptr);
    if (!hwnd) {
        std::fprintf(stderr, "CreateWindowExW failed (%lu)\n", GetLastError());
        return 1;
    }
    SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(&state));
    SetMenu(hwnd, makeMenu(state));

    rayxel::neural::NeuralDeviceRequest neuralReq{};
    rayxel::rhi::DeviceDesc dd{};
    dd.applicationName = "RayXel Sandbox";
    dd.pipelineCachePath = (std::filesystem::path(argv[0]).parent_path() / "rayxel_sandbox.vkcache").string();
    dd.enableValidation = validation;
    dd.headless = false;
    dd.hostDeviceRequest = neuralReq.callback();
    auto devRes = rayxel::rhi::createVulkanDevice(dd);
    if (!devRes) {
        std::fprintf(stderr, "Device init failed: %s\n", devRes.status().message.c_str());
        return 1;
    }
    auto device = devRes.takeValue();

    rayxel::neural::NeuralHub neuralHub{};
    if (neuralReq.usable()) {
        if (auto st = neuralHub.initialize(*device, neuralReq, {-1.2f, -0.2f, -1.2f}, {1.2f, 2.2f, 1.2f}); !st) {
            std::fprintf(stderr, "Warning: NeuralHub unavailable (%s)\n", st.message.c_str());
        }
    }

    state.hasHub = neuralHub.isInitialized();
    ModifyMenuW(state.bar, GpuName, MF_BYCOMMAND | MF_STRING | MF_GRAYED, GpuName, widen(device->capabilities().deviceName).c_str());
    if (presentTest) {
        for (UINT i = 0; i < std::size(resolutions); ++i) {
            SendMessageW(hwnd, WM_COMMAND, ResolutionBase + i, 0);
            checkMenu(state);
            if (state.resolution != i || !(GetMenuState(state.bar, ResolutionBase+i, MF_BYCOMMAND) & MF_CHECKED))
                return 1;
        }
        SendMessageW(hwnd, WM_COMMAND, ResolutionBase + resolution, 0);
        std::puts("[Present] Resolution menu OK");
        static_assert(SandboxState::maxLensSpp({1920,1080})==4);
        static_assert(SandboxState::maxLensSpp({2560,1440})==2);
        static_assert(SandboxState::maxLensSpp({3840,2160})==1);
        const auto initialMode=state.mode;
        SendMessageW(hwnd, WM_COMMAND, FocusBase + 5, 0);
        SendMessageW(hwnd, WM_COMMAND, ApertureBase + 2, 0);
        for (auto id : {DofBase+1, DofBase+2, DofBase+3, DofBase+4, DofBase+0}) {
            SendMessageW(hwnd, WM_COMMAND, id, 0);
            checkMenu(state);
            if (id==DofBase+4 && (state.mode.pipeline()!=Pipeline::Wavefront || state.mode.finalFrame ||
                                  state.mode.settings.neural.enableNkp || state.mode.oidn)) return 1;
            if (state.dof != UINT(id-DofBase) || !(GetMenuState(state.bar,id,MF_BYCOMMAND) & MF_CHECKED) ||
                state.focus != 5 || state.aperture != 2) return 1;
        }
        // Every command appears once and is found from the bar.
        std::vector<UINT> ids;
        auto collect = [&](auto&& self, HMENU menu) -> bool {
            for (int i = 0; i < GetMenuItemCount(menu); ++i) {
                if (auto sub = GetSubMenu(menu, i)) {
                    if (!GetMenuItemCount(sub) || !self(self, sub)) return false;
                } else if (const UINT id = GetMenuItemID(menu, i)) {
                    if (std::find(ids.begin(), ids.end(), id) != ids.end() || !GetMenuStringW(menu, i, nullptr, 0, MF_BYPOSITION)) {
                        std::fprintf(stderr, "Menu command %u is duplicated or has no text\n", id);
                        return false;
                    }
                    ids.push_back(id);
                }
            }
            return true;
        };
        if (!collect(collect, state.bar)) return 1;
        const auto initialView = state.display();
        for (const UINT id : {UINT(VK_F7), UINT('3'), UINT(VK_F5), UINT('1'), ToneBase+3u, ToneBase+0u, ExposureBase+5u,
                              ExposureBase+3u, BounceBase+2u, BounceBase+6u}) {
            SendMessageW(hwnd, WM_COMMAND, id, 0);
            checkMenu(state);
            if (!(GetMenuState(state.bar, id, MF_BYCOMMAND) & MF_CHECKED)) {
                std::fprintf(stderr, "Menu command %u is not checked\n", id);
                return 1;
            }
        }
        state.aov = initialView.aov;
        state.toneMap = initialView.toneMap;
        state.compare = initialView.compare;
        state.stops = initialView.stops;
        std::printf("[Present] %zu menu commands OK\n", ids.size());
        state.mode=initialMode;
        state.modified=false;
        state.pendingReturn.reset();
        state.dof=dofMode;
        state.focus=initialFocus;
        state.aperture=initialAperture;
        state.focusChosen=state.apertureChosen=false;
        std::puts("[Present] DOF menu OK");
    }
    if (presentTest && !sceneTest && !modTest && state.hasHub && state.mode.pipeline() == Pipeline::CyNdl) {
        const auto initial = state.mode;
        for (int step = 0; step < 2; ++step) {
            SendMessageW(hwnd, step ? WM_KEYDOWN : WM_COMMAND, 'Z', 0);
            checkMenu(state);
            const auto& cfg = state.mode.settings;
            const bool enabled = step ? initial.settings.ndl.temporal : !initial.settings.ndl.temporal;
            if (cfg.ndl.temporal != enabled || cfg.stabilize || cfg.neural.enableNkp ||
                state.requestResetNdl || cfg.neural.enableNfi != initial.settings.neural.enableNfi ||
                cfg.neural.freezeWeights != initial.settings.neural.freezeWeights || !state.mode.validate()) return 1;
            const auto flags = GetMenuState(state.bar, NdlTemporal, MF_BYCOMMAND);
            if (flags == UINT(-1) || (flags & (MF_GRAYED | MF_DISABLED)) || bool(flags & MF_CHECKED) != enabled ||
                !(GetMenuState(state.bar, 'Z', MF_BYCOMMAND) & MF_GRAYED)) return 1;
        }
        std::puts("[Present] CyNDL temporal menu and shortcut OK");
        if (initial.settings.ndl.profile == 3) {
            const auto prior = initial.settings.ndl;
            const bool reset = state.requestReset;
            for (int step=0; step<4; ++step) {
                const bool ao = step%2 == 0;
                if (step < 2) SendMessageW(hwnd, WM_KEYDOWN, ao ? VK_F1 : VK_F2, 0);
                else SendMessageW(hwnd, WM_COMMAND, ao ? NdlGtao : NdlSsgi, 0);
                checkMenu(state);
                const auto& active = state.mode.settings;
                const auto& live = active.ndl;
                if (live.gtao != (prior.gtao != (step < 2)) ||
                    live.ssgi != (prior.ssgi != (step == 1 || step == 2)) ||
                    live.temporal != prior.temporal || live.grid != prior.grid ||
                    state.requestReset != reset || state.requestResetNdl ||
                    active.neural.freezeWeights != initial.settings.neural.freezeWeights) return 1;
                for (auto id : {NdlGtao, NdlSsgi}) {
                    const UINT flags = GetMenuState(state.bar, id, MF_BYCOMMAND);
                    if (flags == UINT(-1) || (flags & (MF_GRAYED | MF_DISABLED)) ||
                        bool(flags & MF_CHECKED) != (id == NdlGtao ? live.gtao : live.ssgi)) return 1;
                }
            }
            std::puts("[Present] Independent GTAO and SSGI controls OK");
        }
        SendMessageW(hwnd, WM_COMMAND, PipelineBase+2, 0);
        if (state.mode.pipeline() != Pipeline::RestirPt) return 1;
        SendMessageW(hwnd, WM_COMMAND, PipelineBase+3, 0);
        SendMessageW(hwnd, WM_COMMAND, NdlScaleBase+4, 0);
        SendMessageW(hwnd, WM_COMMAND, 'F', 0);
        SendMessageW(hwnd, WM_COMMAND, 'K', 0);
        checkMenu(state);
        if (state.mode.pipeline() != Pipeline::CyNdl || state.mode.settings.ndlScale != 4 ||
            !state.mode.settings.neural.freezeWeights || state.mode.settings.neural.enableNkp ||
            !(GetMenuState(state.bar, NdlScaleBase+4, MF_BYCOMMAND) & MF_CHECKED)) return 1;
        for (auto id : {NdlSppBase+4, NdlPointsBase+2048, NdlStepsBase+1, BounceBase+12, NdlModelBase+2})
            SendMessageW(hwnd, WM_COMMAND, id, 0);
        checkMenu(state);
        const auto& cfg = state.mode.settings;
        if (cfg.ndl.spp != 4 || cfg.ndl.points != 2048 || cfg.ndl.steps != 1 || cfg.maxBounces != 12 ||
            cfg.ndl.model != rayxel::neural::NdlModel::Ultra || cfg.neural.freezeWeights ||
            !(GetMenuState(state.bar, NdlSppBase+4, MF_BYCOMMAND) & MF_CHECKED)) return 1;
        state.mode = initial;
        state.modified = false;
        if (headlessFrames >= 10) SendMessageW(hwnd, WM_COMMAND, NdlRunBase+8, 0);
        checkMenu(state);
        std::puts("[Present] CyNDL menu OK");
    }
    if (presentTest && !modTest && state.hasHub && state.mode.pipeline() == Pipeline::RestirPt && state.mode.settings.maxBounces > 1u) {
        // Exercise the real Win32 commands from the running menu in the hidden
        // presentation test, then render with the exact originally requested mod.
        const auto initial = state.mode;
        checkMenu(state);
        for (const char key : std::string_view("NGVCB")) {
            UINT before = GetMenuState(state.bar, key, MF_BYCOMMAND);
            SendMessageW(hwnd, WM_COMMAND, key, 0);
            checkMenu(state);
            UINT after = GetMenuState(state.bar, key, MF_BYCOMMAND);
            if ((before & (MF_GRAYED | MF_DISABLED)) || !((before ^ after) & MF_CHECKED)) {
                std::fprintf(stderr, "PT menu did not toggle %c\n", key);
                return 1;
            }
        }
        SendMessageW(hwnd, WM_COMMAND, PtCandidatesBase+3, 0);
        SendMessageW(hwnd, WM_COMMAND, PtMis, 0);
        if (state.mode.settings.ptCandidates != 3u || state.mode.settings.ptMis == initial.settings.ptMis)
            return 1;
        state.mode = initial;
        state.modified = false;
        state.requestReset = true;
        checkMenu(state);
        std::puts("[Present] ReSTIR PT module menu OK");
    }
    if (!state.hasHub && !explicitMode) {
        state.mode = RenderMode::preset("progressive").takeValue();
        std::fprintf(stderr, "CyNNL unavailable, using progressive mode\n");
    }
    rayxel::rhi::SwapchainDesc scDesc{};
    scDesc.window.platform = rayxel::rhi::NativeWindowPlatform::Win32;
    scDesc.window.handle = hwnd;
    scDesc.window.connection = hInst;
    scDesc.extent = {width, height};
    scDesc.preferredFormat = rayxel::rhi::Format::BGRA8_UNORM;
    scDesc.vsync = true;
    auto scRes = device->createSwapchain(scDesc);
    if (!scRes) {
        std::fprintf(stderr, "Swapchain init failed: %s\n", scRes.status().message.c_str());
        return 1;
    }
    auto swapchain = scRes.takeValue();

    std::unique_ptr<rxs::Textures> textures;
    std::unique_ptr<rxs::GeometryStream> stream;
    std::unique_ptr<rayxel::scene::Scene> scene;
    UINT loaded=shotCount;

    rayxel::render::RenderSession session(*device);
    if (auto st = session.initialize(shaderDir); !st) {
        std::fprintf(stderr, "Session init failed: %s\n", st.message.c_str());
        return 1;
    }
    if (neuralHub.isInitialized()) {
        session.setNeuralHub(&neuralHub);
    }

    std::printf("[RayXel Sandbox] Controls: H=Final quality | LMB=Orbit | Wheel=Zoom | 1-0=AOV | T=ToneMap | N=NRC G=NPG V=NVC C=NCC B=SSS | K=NKP U=2x L=Look E=3DGNE I=NFI P=DI/GI O=ReSTIR-PT F1-F7=Passes | F=Freeze R=Reset S=Save(PPM/HDR/EXR) ESC=Quit\n");

    std::puts("[RayXel] Tab=Raw / processed | RMB=Move split | M=Fast CyNKP | F8=Fast OIDN (final) | Space=Pause | F9=30 fps limit | F11=Render ms and FPS");
    rayxel::u32 realCount = 0, midCount = 0, attempts = 0;
    bool failed = false;
    bool qualityReady = false;
    rayxel::u64 qualityVersion = 0;
    double totalRenderMs = 0.0;
    SandboxState::Display shown{};
    bool previousFrozen = false, previousSplit = false;
    auto nextFrame = std::chrono::steady_clock::now();
    bool switched = false;
    rayxel::u32 midBeforeSwitch = 0;
    while (state.running) {
        if (presentTest && realCount >= headlessFrames) break;
        MSG msg{};
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        if (!state.running) break;
        if (modTest && !switched && realCount == switchAt) {
            const auto mod = std::find_if(state.mods.begin(), state.mods.end(),
                [](const auto& file) { return file.stem() == "Neural-Lab"; });
            if (mod == state.mods.end() || !state.hasHub) return 1;
            std::fprintf(stderr, "[Mods] %s -> Neural-Lab after %u frames (final=%d)\n",
                         state.mode.name.c_str(), realCount, int(qualityReady));
            const UINT command = ModBase + static_cast<UINT>(mod - state.mods.begin());
            const auto prior = state.mode.name;
            SendMessageW(hwnd, WM_COMMAND, command, 0);
            if (state.mode.name != "Neural-Lab" || !state.pendingReturn) return 1;
            restoreSelection(state);
            if (state.mode.name != prior || state.pendingReturn || !state.requestReset) return 1;
            SendMessageW(hwnd, WM_COMMAND, command, 0);
            if (state.mode.name != "Neural-Lab" || !state.requestReset) return 1;
            midBeforeSwitch = midCount;
            switched = true;
        }
        if (sceneTest && realCount && realCount%2==0 && loaded==(selected+realCount/2-1)%shotCount) {
            if (realCount==2) {
                SendMessageW(hwnd,WM_KEYDOWN,VK_PRIOR,0);
                if (state.selected!=(loaded+shotCount-1)%shotCount) return 1;
                SendMessageW(hwnd,WM_COMMAND,SceneBase+loaded,0);
                const auto initialYaw=state.orbit.yaw;
                state.orbit.yaw+=.5f;
                SendMessageW(hwnd,WM_KEYDOWN,VK_HOME,0);
                if (state.orbit.yaw!=initialYaw) return 1;
            }
            SendMessageW(hwnd,WM_KEYDOWN,VK_NEXT,0);
        }
        if (loaded!=state.selected) {
            // Complete the scene before retiring the previous TLAS. Reuse the
            // renderer and pipelines but never reuse a previous scene's training.
            auto nextTextures=std::make_unique<rxs::Textures>(*device);
            rxs::Bounds bounds;
            auto next=std::make_unique<rayxel::scene::Scene>(*device);
            const auto& shot=shots[state.selected];
            std::unique_ptr<rxs::GeometryStream> nextStream;
            if (auto st=loadShot(*next,shot,*nextTextures,bounds,streamLod,nextStream); !st) {
                std::fprintf(stderr,"Cannot load %s: %s\n",shot.key,st.message.c_str());
                if (presentTest || !scene) { failed=true; break; }
                warn(hwnd, st.message);
                state.selected=loaded;
                state.orbit.frame(loaded);
                continue;
            }
            if (scene) {
                if (!device->waitIdle()) { failed=true; break; }
                state.requestResetNeural=true;
                state.mode.settings.neural.freezeWeights=false;
                state.ndlRemaining=0;
                state.lastNdl={};
                state.captureNdl=state.requestResetNdl=false;
            }
            if (shot.imported() || (scene && shots[loaded].imported())) {
                // Invalidate only after loading succeeded. The cache's world domain changes too.
                if (auto st = neuralHub.setSceneBounds(bounds.lo, bounds.hi); !st) {
                    std::fprintf(stderr, "Scene bounds: %s\n", st.message.c_str());
                    failed=true;
                    break;
                }
                state.requestResetNeural=false;
            }
            scene=std::move(next);
            textures=std::move(nextTextures);
            stream=std::move(nextStream);
            loaded=state.selected;
            state.requestReset=true;
            qualityReady=false;
            totalRenderMs=0;
            state.meter.reset();
            checkMenu(state);
            std::printf("[Scene] %s | %u instances | %u lights\n",shot.key,scene->instanceCount(),scene->lightCount());
            if (sceneTest && !(GetMenuState(state.bar,SceneBase+loaded,MF_BYCOMMAND)&MF_CHECKED)) return 1;
        }
        // Read the displayed frame before rendering again, including while paused.
        if (state.captureNdl) {
            state.captureNdl = false;
            state.meter.reset();
            const auto& cfg = state.lastNdlSettings;
            const auto& stats = state.lastNdl;
            char name[192]{};
            std::snprintf(name, sizeof(name), "%s-%ux%u-%uspp-%upt-%ub-%ustep-div%u-%lluimg-%s",
                          cfg.ndl.modelName(), stats.width, stats.height, cfg.ndl.spp, stats.ndlPoints, cfg.maxBounces,
                          cfg.ndl.steps, cfg.ndlScale, static_cast<unsigned long long>(stats.ndlFrames),
                          aovName(cfg.displayAov));
            const auto dir = presentTest ? std::filesystem::path(argv[0]).parent_path() / "test-captures"
                                         : userDir / "captures" / "CyNDL";
            std::error_code ec;
            std::filesystem::create_directories(dir, ec);
            auto file = dir / (std::string(name) + ".png");
            for (unsigned index = 2; !ec && std::filesystem::exists(file, ec); ++index)
                file = dir / (std::string(name) + "-" + std::to_string(index) + ".png");
            const bool saved = !ec && rayxel::app::saveDisplayPng(session, stats.width, stats.height, file.string());
            std::printf("[CyNDL] %s %s\n", saved ? "Saved" : "Cannot save", file.string().c_str());
            if (!presentTest) MessageBoxW(hwnd, file.c_str(), saved ? L"PNG enregistr\u00e9" : L"Erreur PNG",
                                          MB_OK | (saved ? MB_ICONINFORMATION : MB_ICONERROR));
            else if (!saved) return 1;
        }
        const auto wanted = state.display();
        if (!presentTest && (state.paused || IsIconic(hwnd))) {
            state.meter.reset();
            const bool ready = !IsIconic(hwnd) && scene && session.stats().accumulatedSamples && !state.requestReset;
            // The window can still be resized: fit the finished image to it.
            const bool refit = ready && (state.resized || swapchain->needsResize());
            if (refit) {
                (void)device->waitIdle();
                (void)swapchain->resize({state.width, state.height});
                state.resized = false;
            }
            if (ready && (refit || !(wanted == shown)) &&
                session.setDisplay(wanted.aov, wanted.toneMap, wanted.exposure()) &&
                session.presentToSwapchain(*swapchain, wanted.compare ? wanted.split : 0.0f))
                shown = wanted;
            if (state.paused) SetWindowTextW(hwnd, L"RayXel | Pause : Espace pour reprendre");
            WaitMessage();
            continue;
        }
        if (state.limitFps) {
            const auto now = std::chrono::steady_clock::now();
            if (now < nextFrame) {
                const auto wait = std::chrono::ceil<std::chrono::milliseconds>(nextFrame - now);
                MsgWaitForMultipleObjectsEx(0, nullptr, static_cast<DWORD>(wait.count()), QS_ALLINPUT, MWMO_INPUTAVAILABLE);
                continue;
            }
            nextFrame = now + std::chrono::microseconds(33334);
        }

        if (presentTest && ++attempts > headlessFrames + 8u) break;
        if (state.resized || swapchain->needsResize()) {
            state.meter.reset();
            if (!state.resolution) qualityReady = false;
            (void)device->waitIdle();
            (void)swapchain->resize({state.width, state.height});
            state.resized = false;
        }

        if (state.requestResetNdl) {
            state.requestResetNdl = false;
            neuralHub.resetNdl();
        }
        if (state.requestResetNeural && neuralHub.isInitialized()) {
            state.requestResetNeural = false;
            (void)neuralHub.resetNetworks(42ull);
        }

        const auto& active = state.mode;
        if (presentTest && !active.finalFrame) state.orbit.yaw += 0.008f;
        auto rs = active.settings;
        const auto output = state.outputSize(swapchain->extent());
        if (state.dof==4 && !active.finalFrame)
            rs.samplesPerStep=std::min(active.dofSpp,SandboxState::maxLensSpp(output));
        scene->setCamera(state.orbit.toCamera(output,state.dof,state.focus,state.aperture,state.mode));
        if (stream) {
            if (auto st = stream->update(*scene); !st) {
                std::fprintf(stderr,"LOD error: %s\n",st.message.c_str());
                failed = true;
                break;
            }
        }
        rs.ndl.weights = trainedWeights(shots[loaded]);
        rs.width = output.width;
        rs.height = output.height;
        rs.toneMap = state.toneMap;
        rs.exposure = wanted.exposure();
        rs.displayAov = state.aov;
        rs.resetAccumulation = state.requestReset;
        if (state.requestReset || previousFrozen != rs.neural.freezeWeights || previousSplit != state.compare)
            state.meter.reset();
        previousFrozen = rs.neural.freezeWeights;
        previousSplit = state.compare;
        const bool idleFinish = active.oidnIdle && RenderSession::hasOidn() && !presentTest;
        const bool finish = active.finalFrame || idleFinish;
        if (state.requestReset || qualityVersion != scene->version() || !finish ||
            session.stats().width != rs.width || session.stats().height != rs.height) {
            qualityReady = false;
            if (active.finalFrame) rs.resetAccumulation = true;
        }
        qualityVersion = scene->version();
        if (active.finalFrame && !qualityReady) {
            const auto prior = rs.resetAccumulation ? 0u : session.stats().accumulatedSamples;
            rs.samplesPerStep = std::min(rs.samplesPerStep, active.samples - std::min(prior,active.samples));
        }
        state.requestReset = false;
        const bool rendered = !qualityReady;
        if (rendered) {
            const auto renderStart = std::chrono::steady_clock::now();
            if (auto st = session.renderStep(*scene, rs); !st) {
                if (!presentTest && state.pendingReturn && st.code != rayxel::StatusCode::DeviceLost) {
                    const auto rejected = active.name;
                    restoreSelection(state);
                    const auto message = rejected + " : " + st.message + "\n\nRetour au mode " + state.mode.name + ".";
                    std::fprintf(stderr, "%s\n", message.c_str());
                    warn(hwnd, message, L"RayXel - Mode indisponible");
                    continue;
                }
                if (!presentTest && state.resolution && st.code != rayxel::StatusCode::DeviceLost &&
                    output != swapchain->extent()) {
                    menuCommand(hwnd, state, ResolutionBase);
                    warn(hwnd, st.message, L"RayXel - Retour \u00e0 la taille de la fen\u00eatre");
                    continue;
                }
                failed = true;
                std::fprintf(stderr, "renderStep error: %s\n", st.message.c_str());
                break;
            }
            state.pendingReturn.reset();
            if (active.pipeline() == Pipeline::CyNdl) {
                state.lastNdl = session.stats();
                state.lastNdlSettings = rs;
                if (state.ndlRemaining && session.stats().ndlTrainingPaths && --state.ndlRemaining == 0)
                    state.mode.settings.neural.freezeWeights = true;
            }
            if (finish && session.stats().accumulatedSamples >= active.samples) {
                if (auto st = (active.oidn || idleFinish) ? session.denoiseOidn(false, active.oidnFast, idleFinish) : rayxel::Status::ok(); !st) {
                    std::fprintf(stderr, "Final OIDN pass unavailable: %s\n", st.message.c_str());
                    failed = presentTest;
                }
                qualityReady = true;
                qualityVersion = scene->version();
            }
            if (finish) {
                if (session.stats().accumulatedSamples <= rs.samplesPerStep) totalRenderMs = 0.0;
                // Include the final OIDN pass, excluding waits between progressive steps.
                totalRenderMs += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - renderStart).count();
            }
        }
        else if (!(wanted == shown)) {
            if (auto st = session.setDisplay(wanted.aov, wanted.toneMap, wanted.exposure()); !st) {
                failed = true;
                std::fprintf(stderr, "display error: %s\n", st.message.c_str());
                break;
            }
        }
        // A generated frame has no corresponding raw path trace.
        const bool presentExtra = session.hasInterpolatedFrame() && !state.compare;
        if (presentExtra) {
            if (auto st = session.presentInterpolatedToSwapchain(*swapchain); !st) {
                if (st.code == rayxel::StatusCode::SwapchainOutOfDate) {
                    state.resized = true;
                    continue;
                }
                failed = true;
                std::fprintf(stderr, "intermediate present error: %s\n", st.message.c_str());
                break;
            }
            ++midCount;
        }
        if (auto st = session.presentToSwapchain(*swapchain, state.compare ? state.split : 0.0f); !st) {
            if (st.code == rayxel::StatusCode::SwapchainOutOfDate) {
                state.resized = true;
                continue;
            }
            failed = true;
            std::fprintf(stderr, "present error: %s\n", st.message.c_str());
            break;
        }

        if (rendered)
            state.meter.present(std::chrono::steady_clock::now(), session.stats().lastStepMs, presentExtra);
        ++realCount;
        if (presentTest && !sceneTest && !modTest && headlessFrames >= 10 && active.pipeline() == Pipeline::CyNdl) {
            if (realCount == 9) {
                if (session.stats().ndlFrames != 8 || session.stats().ndlTrainingPaths ||
                    !active.settings.neural.freezeWeights) return 1;
                SendMessageW(hwnd, WM_COMMAND, NdlCapture, 0);
                SendMessageW(hwnd, WM_COMMAND, NdlAdvance, 0);
            } else if (realCount == 10) {
                if (session.stats().ndlFrames != 9 || !active.settings.neural.freezeWeights) return 1;
                std::puts("[Present] CyNDL finite training and single step OK");
            }
        }
        char timing[96]{};
        state.meter.format(timing, state.showTime, qualityReady, totalRenderMs);
        if (state.requestSave && (!active.finalFrame || qualityReady)) {
            state.requestSave = false;
            state.meter.reset();
            std::error_code ec;
            if (!userDir.empty()) std::filesystem::create_directories(userDir, ec);
            auto st = session.saveDisplayPpm(userDir / "rayxel_capture.ppm");
            if (st) st = session.saveCombinedHdr(userDir / "rayxel_capture.hdr");
            if (st) st = session.saveMultiLayerExr(userDir / "rayxel_capture.exr");
            if (st) std::printf("[RayXel Sandbox] Saved rayxel_capture.{ppm,hdr,exr} (%u spp)\n",
                                session.stats().accumulatedSamples);
            else std::fprintf(stderr, "Capture failed: %s\n", st.message.c_str());
        }

        char title[384]{};
        const auto& n = rs.neural;
        const auto& stats = session.stats();
        char progress[128]{};
        if (active.pipeline() == Pipeline::CyNdl) {
            char status[40]{};
            if (state.ndlRemaining) std::snprintf(status, sizeof(status), " | reste %u", state.ndlRemaining);
            else if (active.settings.neural.freezeWeights) std::snprintf(status, sizeof(status), " | Fig\u00e9");
            std::snprintf(progress, sizeof(progress), "%s | %llu img%s | %u spp x %u pts | %u MAJ/img | 1/%u",
                          rs.ndl.modelName(), static_cast<unsigned long long>(stats.ndlFrames), status,
                          rs.ndl.spp, stats.ndlPoints, rs.ndl.steps, rs.ndlScale);
        }
        else std::snprintf(progress, sizeof(progress), "%u spp", stats.accumulatedSamples);
        if (active.pipeline() != Pipeline::CyNdl) std::snprintf(title, sizeof(title),
                      "RayXel | %s | %s%ux%u | %s%s | %s | %s | %s | %s%s%s%s%s%s%s%s%s%s%s",
                      shots[loaded].key, timing, stats.width, stats.height, active.name.c_str(), state.modified ? "*" : "", active.pipelineName(),
                      progress, state.compare ? "Brut | Trait\u00e9" : aovName(state.aov),
                      n.nkpUpscale ? (n.nkpFast ? "NKP 2x rapide " : "NKP 2x ") :
                          n.enableNkp ? (n.nkpFast ? "NKP rapide " : "NKP ") : "",
                      n.enable3dgne ? "3DGNE " : "", n.enableNfi ? "NFI " : "",
                      n.enableNrc ? "NRC " : "", n.enableNpg ? "NPG " : "", n.enableNvc ? "NVC " : "",
                      n.enableNcc ? "NCC " : "", n.enableBssrdf ? "BSSRDF " : rs.randomWalkSss ? "Walk " : "",
                      n.freezeWeights && active.pipeline() != Pipeline::CyNdl ? "[Fig\u00e9] " : "",
                      !active.finalFrame ? (idleFinish && !session.oidnBackend().empty() ? "OIDN fixe" : "") : !qualityReady ? "Calcul" : session.oidnBackend().empty() ? "Brut" :
                          active.oidnFast ? "OIDN rapide" : "OIDN",
                      state.requestSave ? " [Enregistrement en attente]" : "");
        else std::snprintf(title, sizeof(title), "RayXel | %s | %s%ux%u | CyNDL %s %s | Temporel %s%s%s | %s%s%s",
                          shots[loaded].key, timing, stats.width, stats.height, rs.ndl.profileName(), progress,
                          rs.ndl.temporal ? "ON" : "OFF",
                          rs.ndl.profile == 3 ? (rs.ndl.gtao ? " | GTAO ON" : " | GTAO OFF") : "",
                          rs.ndl.profile == 3 ? (rs.ndl.ssgi ? " | SSGI ON" : " | SSGI OFF") : "",
                          state.compare ? (rs.ndl.screenLighting() ? "Sans | Avec" : "Brut | Trait\u00e9") : aovName(state.aov),
                          n.enable3dgne ? " 3DGNE" : "", n.enableNfi ? " NFI" : "");
        auto captionDof=std::string(title);
        if(!session.stats().dofStatus.empty())captionDof+=" | "+session.stats().dofStatus;
        SetWindowTextW(hwnd, widen(captionDof).c_str());
        if (sceneTest && (loaded!=(selected+(realCount-1)/2)%shotCount ||
            (active.pipeline()==Pipeline::CyNdl && session.stats().ndlFrames!=(realCount-1)%2+1))) return 1;
        if (presentTest && realCount == headlessFrames) {
            char shown[sizeof(title)]{};
            GetWindowTextA(hwnd, shown, static_cast<int>(sizeof(shown)));
            std::printf("[Present] %s\n", shown);
            const std::string_view caption(shown);
            if (active.pipeline() == Pipeline::CyNdl &&
                caption.find(rs.ndl.temporal ? "Temporel ON" : "Temporel OFF") == caption.npos) failed = true;
            if (stats.width != output.width || stats.height != output.height ||
                caption.find(std::to_string(output.width) + "x" + std::to_string(output.height)) == caption.npos)
                failed = true;
            if (!caption.starts_with("RayXel | ") || (state.showTime &&
                (caption.find(" ms") == caption.npos || caption.find(" FPS") == caption.npos))) failed = true;
        }
        shown = wanted;
        if (qualityReady && !presentTest) WaitMessage();
    }

    (void)device->waitIdle();
    swapchain.reset();
    DestroyWindow(hwnd);
    if (presentTest) {
        std::printf("[Present] real=%u intermediate=%u validation=%s errors=%llu warnings=%llu\n",
                    realCount, midCount, device->validationEnabled() ? "on" : "off",
                    static_cast<unsigned long long>(device->validationErrorCount()),
                    static_cast<unsigned long long>(device->validationWarningCount()));
        const auto expectedMid = modTest ? midBeforeSwitch + (state.compare ? 0u : 3u) :
            state.mode.settings.neural.enableNfi && !state.compare ? headlessFrames - (sceneTest ? shotCount+1u : 1u) : 0u;
        if (modTest) {
            const auto info = neuralHub.info();
            failed |= !switched || state.pendingReturn.has_value() || !info.npgReady || !info.nvcReady;
        }
        failed |= realCount != headlessFrames || (state.mode.finalFrame && !qualityReady) ||
                  midCount != expectedMid ||
                  device->validationErrorCount() || device->validationWarningCount();
    }
    return failed ? 1 : 0;
#else
    std::fprintf(stderr, "Interactive window only implemented for Win32; pass --headless.\n");
    return 1;
#endif
}
