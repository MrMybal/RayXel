#include "rayxel/RayXel.hpp"
#include "../DisplayPng.h"
#include "FrameMeter.h"
#include "StudioScenes.h"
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
#include <shlwapi.h>
#endif

namespace {

using rayxel::render::RenderMode;
using rayxel::render::Pipeline;
using rayxel::render::RenderSession;
using rayxel::render::RenderSettings;

constexpr float focusMeters[] = {0, 1, 1.5f, 2.25f, 2.5f, 2.75f, 3, 3.25f, 3.5f, 3.75f, 4, 4.25f, 5, 10, 100};
constexpr float fStops[] = {.35f, .7f, 1, 1.4f, 2, 2.8f, 4, 5.6f, 8, 11, 16, 22};
using rayxel::app::shots;
constexpr rayxel::u32 shotCount=static_cast<rayxel::u32>(std::size(shots));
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
    HMENU sceneMenu{};
    UINT selected=0;
    bool focusChosen=false, apertureChosen=false;
    HMENU resolutionMenu{}, dofMenu{}, focusMenu{}, apertureMenu{}, opticsMenu{}, diagnostics{};
    UINT dof = 0, focus = 3, aperture = 1;
    UINT resolution = 0;
    HMENU pipelines{}, presets{}, modules{}, denoise{}, image{}, modList{}, ptOptions{}, nrcOptions{}, ndlOptions{};
    HMENU ndlMenu{}, ndlProfile{}, ndlModel{}, ndlSpp{}, ndlPoints{}, ndlSteps{}, ndlBounce{}, ndlScale{}, ndlRun{};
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

    void moveSplit(int x) {
        const rayxel::Extent2D window{width, height};
        const auto view = rayxel::render::fittedRenderArea(outputSize(window), window);
        if (view.extent.width)
            split = std::clamp(static_cast<float>(x - view.offset.x) / view.extent.width, 0.01f, 0.99f);
    }
};

enum : UINT { SceneBase=22100, SceneNext=22120, ScenePrev, SceneHome, DofBase=22000, FocusBase=22010, ApertureBase=22040 };
enum : UINT { PipelineBase = 1000, PresetBase = 1100, ResolutionBase = 1150, SaveMod = 1200, ReloadMods, ModBase = 1300,
              PtMis = 2400, PtCandidatesBase = 2410, NrcBounceBase = 2420, NdlScaleBase = 2500,
              NdlDefault = 2510, NdlStats, NdlFreeze, NdlReset, NdlAdvance, NdlCapture, NdlGrid,
              NdlGtao, NdlSsgi,
              NdlModelBase = 2520, NdlStepsBase = 2530, NdlProfileBase = 2540, NdlSppBase = 2600,
              NdlBounceBase = 2700, NdlRunBase = 3000, NdlPointsBase = 5000 };

void refreshMods(SandboxState& s) {
    auto menu = s.modList;
    while (GetMenuItemCount(menu) > 0) DeleteMenu(menu, 0, MF_BYPOSITION);
    AppendMenuA(menu, MF_STRING, SaveMod, "Enregistrer la configuration");
    AppendMenuA(menu, MF_STRING, ReloadMods, "Actualiser la liste");
    s.mods.clear();
    std::error_code ec;
    for (std::filesystem::directory_iterator it(s.modDir, ec), end; !ec && it != end; it.increment(ec)) {
        if (it->is_regular_file(ec) && it->path().extension() == ".rxmod" && s.mods.size() < 1024)
            s.mods.push_back(it->path());
    }
    std::sort(s.mods.begin(), s.mods.end());
    if (!s.mods.empty()) AppendMenuA(menu, MF_SEPARATOR, 0, nullptr);
    for (size_t i = 0; i < s.mods.size(); ++i)
        AppendMenuW(menu, MF_STRING, ModBase + i, s.mods[i].stem().c_str());
}

HMENU makeMenu(SandboxState& s) {
    auto bar = CreateMenu();
    auto popup = [&](const char* title) {
        auto m = CreatePopupMenu();
        AppendMenuA(bar, MF_POPUP, reinterpret_cast<UINT_PTR>(m), title);
        return m;
    };
    s.sceneMenu=CreatePopupMenu();
    AppendMenuW(bar,MF_POPUP,reinterpret_cast<UINT_PTR>(s.sceneMenu),L"Sc\u00e8nes");
    for (UINT i=0;i<shotCount;++i) {
        if (i==2) AppendMenuW(s.sceneMenu,MF_SEPARATOR,0,nullptr);
        AppendMenuW(s.sceneMenu,MF_STRING,SceneBase+i,shots[i].label);
    }
    AppendMenuW(s.sceneMenu,MF_SEPARATOR,0,nullptr);
    AppendMenuW(s.sceneMenu,MF_STRING,ScenePrev,L"Sc\u00e8ne pr\u00e9c\u00e9dente\tPage haut");
    AppendMenuW(s.sceneMenu,MF_STRING,SceneNext,L"Sc\u00e8ne suivante\tPage bas");
    AppendMenuW(s.sceneMenu,MF_STRING,SceneHome,L"Revenir au cadrage initial\tD\u00e9but");
    s.pipelines = popup("Pipeline");
    AppendMenuA(s.pipelines, MF_STRING, PipelineBase, "Wavefront PT");
    AppendMenuA(s.pipelines, MF_STRING, PipelineBase+1, "ReSTIR DI / GI\tP");
    AppendMenuA(s.pipelines, MF_STRING, PipelineBase+2, "ReSTIR PT\tO");
    AppendMenuA(s.pipelines, MF_STRING, PipelineBase+3, "CyNDL Live");
    s.presets = popup("Presets");
    const wchar_t* names[] = {L"Temps r\u00e9el  /  DI + GI", L"Temps r\u00e9el  /  PT", L"Progressif",
                           L"Neural  /  CyNKP natif", L"\u00c9quilibr\u00e9  /  128 spp", L"Qualit\u00e9  /  512 spp\tH",
                           L"CyNDL Live  /  \u00c9clairage neuronal"};
    static_assert(std::size(names) == RenderMode::presets.size());
    for (size_t i = 0; i < RenderMode::presets.size(); ++i)
        AppendMenuW(s.presets, MF_STRING, PresetBase+i, names[i]);
    s.modules = popup("Modules");
    auto item = [&](UINT key, const char* label) { AppendMenuA(s.modules, MF_STRING, key, label); };
    item('N', "CyNRC  /  Radiance\tN"); item('G', "CyNPG  /  Guidage\tG");
    item('V', "CyNVC  /  Visibilite\tV"); item('C', "CyNCC  /  Caustiques\tC");
    item('B', "CyBSSRDF  /  Diffusion\tB"); item('J', "Diffusion par marche aleatoire\tJ");
    AppendMenuA(s.modules, MF_SEPARATOR, 0, nullptr);
    item('E', "Cy3DGNE  /  Details\tE"); item('L', "Cy3DGNE  /  Modele neuronal\tL");
    item('Z', "Stabiliser la vue fixe\tZ");
    item('I', "CyNFI  /  Interpolation\tI");
    AppendMenuA(s.modules, MF_SEPARATOR, 0, nullptr);
    item('F', "Figer les poids\tF"); item('X', "Reinitialiser les poids\tX");
    AppendMenuA(s.modules, MF_SEPARATOR, 0, nullptr);
    s.ndlOptions = CreatePopupMenu();
    AppendMenuW(s.modules, MF_POPUP, reinterpret_cast<UINT_PTR>(s.ndlOptions), L"CyNDL  /  R\u00e9solution");
    AppendMenuA(s.ndlOptions, MF_STRING, NdlScaleBase+1, "Native");
    AppendMenuA(s.ndlOptions, MF_STRING, NdlScaleBase+2, "1/2");
    AppendMenuA(s.ndlOptions, MF_STRING, NdlScaleBase+4, "1/4");
    s.ptOptions = CreatePopupMenu();
    AppendMenuW(s.modules, MF_POPUP, reinterpret_cast<UINT_PTR>(s.ptOptions), L"R\u00e9glages ReSTIR PT");
    AppendMenuW(s.ptOptions, MF_STRING, PtMis, L"\u00c9chantillonnage multiple (MIS)");
    AppendMenuA(s.ptOptions, MF_SEPARATOR, 0, nullptr);
    for (UINT i = 1; i <= 4; ++i) {
        const auto text = std::to_wstring(i) + (i == 1 ? L" chemin candidat" : L" chemins candidats");
        AppendMenuW(s.ptOptions, MF_STRING, PtCandidatesBase + i, text.c_str());
    }
    s.nrcOptions = CreatePopupMenu();
    AppendMenuW(s.modules, MF_POPUP, reinterpret_cast<UINT_PTR>(s.nrcOptions), L"CyNRC  /  Premier rebond du cache");
    s.ndlMenu = popup("CyNDL");
    auto ndlSubmenu = [&](const wchar_t* name) {
        auto m = CreatePopupMenu();
        AppendMenuW(s.ndlMenu, MF_POPUP, reinterpret_cast<UINT_PTR>(m), name);
        return m;
    };
    auto numericMenu = [&](const wchar_t* name, UINT base, std::initializer_list<UINT> values, const wchar_t* unit) {
        auto m = ndlSubmenu(name);
        for (auto v : values)
            AppendMenuW(m, MF_STRING, base+v, (std::to_wstring(v) + unit).c_str());
        return m;
    };
    AppendMenuW(s.ndlMenu, MF_STRING, NdlDefault, L"Charger les r\u00e9glages par d\u00e9faut");
    AppendMenuW(s.ndlMenu, MF_STRING | MF_GRAYED, NdlStats, L"CyNDL Live");
    AppendMenuW(s.ndlMenu, MF_SEPARATOR, 0, nullptr);
    s.ndlSpp = numericMenu(L"Samples par point", NdlSppBase, {1, 2, 4, 8, 16, 32}, L" spp");
    s.ndlPoints = ndlSubmenu(L"Points d'apprentissage par image");
    AppendMenuW(s.ndlPoints, MF_STRING, NdlPointsBase, L"Auto  /  1,5 % des pixels");
    for (UINT v = 256; v <= rayxel::neural::NdlSettings::maxPoints; v *= 2)
        AppendMenuW(s.ndlPoints, MF_STRING, NdlPointsBase+v, (std::to_wstring(v) + L" points").c_str());
    s.ndlBounce = numericMenu(L"Rebonds maximum", NdlBounceBase, {1, 2, 4, 6, 8, 12, 16, 24, 32}, L"");
    s.ndlSteps = numericMenu(L"Mises \u00e0 jour par image", NdlStepsBase, {1, 2}, L"");
    s.ndlModel = ndlSubmenu(L"R\u00e9seau  /  red\u00e9marre l'apprentissage");
    AppendMenuA(s.ndlModel, MF_STRING, NdlModelBase, "Lite");
    AppendMenuA(s.ndlModel, MF_STRING, NdlModelBase+1, "Balanced");
    AppendMenuA(s.ndlModel, MF_STRING, NdlModelBase+2, "Ultra");
    s.ndlProfile = ndlSubmenu(L"Profil  /  red\u00e9marre l'apprentissage");
    AppendMenuW(s.ndlProfile, MF_STRING, NdlProfileBase, L"Classique (6)");
    AppendMenuW(s.ndlProfile, MF_STRING, NdlProfileBase+1, L"Qualit\u00e9 (9)");
    AppendMenuW(s.ndlProfile, MF_STRING, NdlProfileBase+2, L"Deux r\u00e9seaux (3 + 6)");
    AppendMenuW(s.ndlProfile, MF_STRING, NdlProfileBase+3, L"Jeu : GI par sondes (6 + 6)");
    s.ndlScale = ndlSubmenu(L"R\u00e9solution d'inf\u00e9rence");
    AppendMenuA(s.ndlScale, MF_STRING, NdlScaleBase+1, "Native");
    AppendMenuA(s.ndlScale, MF_STRING, NdlScaleBase+2, "1/2");
    AppendMenuA(s.ndlScale, MF_STRING, NdlScaleBase+4, "1/4");
    AppendMenuW(s.ndlMenu, MF_SEPARATOR, 0, nullptr);
    s.ndlRun = numericMenu(L"Repartir de z\u00e9ro puis figer", NdlRunBase, {8, 32, 64, 128, 256, 512, 1024}, L" images");
    AppendMenuW(s.ndlMenu, MF_STRING, NdlAdvance, L"Apprendre une image de plus puis figer");
    AppendMenuW(s.ndlMenu, MF_STRING, NdlFreeze, L"Figer les poids\tF");
    AppendMenuW(s.ndlMenu, MF_STRING, 'Z', L"Stabilit\u00e9 temporelle\tZ");
    AppendMenuW(s.ndlMenu, MF_STRING, NdlGrid, L"Jeu : appliquer la grille GI");
    AppendMenuW(s.ndlMenu, MF_STRING, NdlGtao, L"GTAO  /  Ombres de contact\tF1");
    AppendMenuW(s.ndlMenu, MF_STRING, NdlSsgi, L"SSGI  /  Rebonds diffus\tF2");
    AppendMenuW(s.ndlMenu, MF_STRING, NdlReset, L"R\u00e9initialiser et apprendre en continu\tX");
    AppendMenuW(s.ndlMenu, MF_SEPARATOR, 0, nullptr);
    AppendMenuW(s.ndlMenu, MF_STRING, NdlCapture, L"Enregistrer cet essai en PNG");
    s.denoise = CreatePopupMenu();
    AppendMenuW(bar, MF_POPUP, reinterpret_cast<UINT_PTR>(s.denoise), L"D\u00e9bruitage");
    AppendMenuW(s.denoise, MF_STRING, VK_TAB, L"Brut \u00e0 gauche, trait\u00e9 \u00e0 droite\tTab");
    AppendMenuW(s.denoise, MF_STRING | MF_GRAYED, 0, L"D\u00e9placer la s\u00e9paration avec le bouton droit");
    AppendMenuW(s.denoise, MF_STRING, VK_F7, L"Image brute\tF7");
    AppendMenuW(s.denoise, MF_STRING, '1', L"Image trait\u00e9e\t1");
    AppendMenuW(s.denoise, MF_SEPARATOR, 0, nullptr);
    AppendMenuW(s.denoise, MF_STRING, 'Z', L"CyNDL  /  Stabilit\u00e9 temporelle\tZ");
    AppendMenuW(s.denoise, MF_STRING, 'K', L"CyNKP  /  D\u00e9bruitage temporel\tK");
    AppendMenuW(s.denoise, MF_STRING, 'M', L"CyNKP  /  Mode rapide\tM");
    AppendMenuW(s.denoise, MF_STRING, 'U', L"CyNKP  /  Super-r\u00e9solution 2\u00d7\tU");
    AppendMenuW(s.denoise, MF_SEPARATOR, 0, nullptr);
    AppendMenuW(s.denoise, MF_STRING, 'Y', L"OIDN  /  Fin ou vue fixe native\tY");
    AppendMenuW(s.denoise, MF_STRING, VK_F8, L"OIDN  /  Mode rapide\tF8");
    s.modList = popup("Mods");
    refreshMods(s);
    auto image = s.image = popup("Image");
    s.dofMenu = CreatePopupMenu();
    s.focusMenu = CreatePopupMenu();
    s.apertureMenu = CreatePopupMenu();
    AppendMenuW(image, MF_POPUP, reinterpret_cast<UINT_PTR>(s.dofMenu), L"Profondeur de champ");
    AppendMenuW(s.dofMenu, MF_STRING, DofBase, L"D\u00e9sactiv\u00e9e");
    AppendMenuW(s.dofMenu, MF_STRING, DofBase+1, L"Physical DOF");
    AppendMenuW(s.dofMenu, MF_STRING, DofBase+2, L"Realtime DOF");
    AppendMenuW(s.dofMenu, MF_STRING, DofBase+3, L"CyNDOF RT / Neural Realtime");
    AppendMenuW(s.dofMenu, MF_STRING, DofBase+4, L"CyNDOF PT / Wavefront natif");
    AppendMenuW(s.dofMenu, MF_STRING, 22060, L"Temporel CyNDOF");
    auto opticsMenu=s.opticsMenu=CreatePopupMenu();
    AppendMenuW(s.dofMenu,MF_POPUP,reinterpret_cast<UINT_PTR>(opticsMenu),L"Optique CyNDOF");
    constexpr const wchar_t* controls[]={L"Rayon 4 px",L"Rayon 7 px",L"Rayon 12 px",L"Cercle",L"Hexagone",L"Rotation 0",L"Rotation 30 deg",L"1 spp",L"2 spp",L"4 spp"};
    for(UINT i=0;i<10;i++)AppendMenuW(opticsMenu,MF_STRING,22070+i,controls[i]);
    auto diagnostics=s.diagnostics=CreatePopupMenu();
    AppendMenuW(s.dofMenu, MF_POPUP,reinterpret_cast<UINT_PTR>(diagnostics),L"Diagnostic CyNDOF");
    constexpr const wchar_t* labels[]={L"Image",L"A/B",L"CoC",L"Couverture",L"Historique",L"Confiance",L"Diff x8",L"Samples"};
    for(UINT i=0;i<8;i++)AppendMenuW(diagnostics,MF_STRING,22061+i,labels[i]);
    AppendMenuW(s.dofMenu, MF_SEPARATOR, 0, nullptr);
    AppendMenuW(s.dofMenu, MF_POPUP, reinterpret_cast<UINT_PTR>(s.focusMenu), L"Mise au point");
    AppendMenuW(s.dofMenu, MF_POPUP, reinterpret_cast<UINT_PTR>(s.apertureMenu), L"Ouverture");
    AppendMenuW(s.focusMenu, MF_STRING, FocusBase, L"Cible de la cam\u00e9ra");
    char label[32];
    AppendMenuW(s.focusMenu, MF_STRING, FocusBase+frontMark, L"Premier plan");
    AppendMenuW(s.focusMenu, MF_STRING, FocusBase+backMark, L"Arri\u00e8re-plan");
    AppendMenuW(s.focusMenu, MF_SEPARATOR, 0, nullptr);
    for (UINT i=1; i<std::size(focusMeters); ++i) {
        std::snprintf(label,sizeof(label),"%.3g m",focusMeters[i]);
        AppendMenuA(s.focusMenu, MF_STRING, FocusBase+i, label);
    }
    for (UINT i=0; i<std::size(fStops); ++i) {
        std::snprintf(label,sizeof(label),"f/%.3g",fStops[i]);
        AppendMenuA(s.apertureMenu, MF_STRING, ApertureBase+i, label);
    }
    s.resolutionMenu = CreatePopupMenu();
    for (UINT i = 0; i < std::size(resolutions); ++i) {
        if (i == 1 || i == 5) AppendMenuW(s.resolutionMenu, MF_SEPARATOR, 0, nullptr);
        AppendMenuW(s.resolutionMenu, MF_STRING, ResolutionBase+i, resolutions[i].label);
    }
    AppendMenuW(image, MF_POPUP, reinterpret_cast<UINT_PTR>(s.resolutionMenu), L"R\u00e9solution de rendu");
    AppendMenuW(image, MF_SEPARATOR, 0, nullptr);
    AppendMenuW(image, MF_STRING, VK_SPACE, L"Pause\tEspace");
    AppendMenuW(image, MF_STRING, VK_F9, L"Limiter \u00e0 30 images/s\tF9");
    AppendMenuW(image, MF_STRING, VK_F11, L"Afficher le temps de rendu (ms) et les FPS\tF11");
    AppendMenuW(image, MF_SEPARATOR, 0, nullptr);
    AppendMenuA(image, MF_STRING, 'R', "Recommencer\tR");
    AppendMenuA(image, MF_STRING, 'T', "Changer de tone mapping\tT");
    AppendMenuA(image, MF_STRING, 'S', "Enregistrer PPM, HDR et EXR\tS");
    AppendMenuW(bar, MF_STRING, VK_F12, L"Aide (F12)");
    return bar;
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

void checkMenu(const SandboxState& s) {
    CheckMenuRadioItem(s.sceneMenu, SceneBase, SceneBase+shotCount-1, SceneBase+s.selected, MF_BYCOMMAND);
    CheckMenuItem(s.dofMenu,22060,s.mode.settings.dofTemporal?MF_CHECKED:MF_UNCHECKED);
    CheckMenuRadioItem(s.diagnostics,22061,22068,22061+s.mode.settings.dofDebug,MF_BYCOMMAND);
    const auto& lens=s.mode.settings;
    const auto maxSpp=SandboxState::maxLensSpp(s.outputSize({s.width,s.height}));
    const UINT cap=lens.dofCap==4 ? 22070 : lens.dofCap==7 ? 22071 : lens.dofCap==12 ? 22072 : 0;
    for (UINT id=22070; id<=22079; ++id) {
        const bool active=id<=22072 ? id==cap :
            id<=22074 ? lens.dofBlades==(id==22073 ? 0u : 6u) :
            id<=22076 ? lens.dofRotation==(id==22075 ? 0.f : .52359878f) :
                        std::min(s.mode.dofSpp,maxSpp)==(1u<<(id-22077));
        const bool enabled=id>=22077 ? s.dof==4 && (1u<<(id-22077))<=maxSpp : id>=22073 ? s.dof==3 : s.dof>=3;
        CheckMenuItem(s.opticsMenu,id,MF_BYCOMMAND|(active?MF_CHECKED:MF_UNCHECKED));
        EnableMenuItem(s.opticsMenu,id,MF_BYCOMMAND|(enabled?MF_ENABLED:MF_GRAYED));
    }
    CheckMenuRadioItem(s.dofMenu, DofBase, DofBase+4, DofBase+s.dof, MF_BYCOMMAND);
    CheckMenuRadioItem(s.focusMenu, FocusBase, FocusBase+backMark, FocusBase+s.focus, MF_BYCOMMAND);
    CheckMenuRadioItem(s.apertureMenu, ApertureBase, ApertureBase+std::size(fStops)-1, ApertureBase+s.aperture, MF_BYCOMMAND);
    CheckMenuRadioItem(s.resolutionMenu, ResolutionBase, ResolutionBase + std::size(resolutions) - 1,
                       ResolutionBase + s.resolution, MF_BYCOMMAND);
    CheckMenuRadioItem(s.pipelines, PipelineBase, PipelineBase+3,
                       PipelineBase + static_cast<UINT>(s.mode.pipeline()), MF_BYCOMMAND);
    for (UINT i = 0; i < RenderMode::presets.size(); ++i)
        CheckMenuItem(s.presets, PresetBase+i, !s.modified && s.mode.name == RenderMode::presets[i] ? MF_CHECKED : MF_UNCHECKED);
    auto mark = [&](UINT key, bool active) {
        const auto menu = key == 'K' || key == 'M' || key == 'U' || key == 'Y' || key == VK_F8 ? s.denoise : s.modules;
        CheckMenuItem(menu, key, active ? MF_CHECKED : MF_UNCHECKED);
        EnableMenuItem(menu, key, allowed(s, key) ? MF_ENABLED : MF_GRAYED);
    };
    const auto& n = s.mode.settings.neural;
    mark('N', n.enableNrc); mark('G', n.enableNpg); mark('V', n.enableNvc); mark('C', n.enableNcc);
    mark('B', n.enableBssrdf); mark('K', n.enableNkp); mark('U', n.nkpUpscale);
    mark('E', n.enable3dgne); mark('L', n.g3dUseNeuralModel); mark('I', n.enableNfi);
    mark('J', s.mode.settings.randomWalkSss); mark('Y', s.mode.oidn || s.mode.oidnIdle);
    mark('M', n.nkpFast); mark(VK_F8, s.mode.oidnFast);
    CheckMenuItem(s.denoise, VK_TAB, s.compare ? MF_CHECKED : MF_UNCHECKED);
    CheckMenuItem(s.denoise, VK_F7, s.aov == rayxel::render::AovType::RawCombined ? MF_CHECKED : MF_UNCHECKED);
    CheckMenuItem(s.denoise, '1', !s.compare && s.aov == rayxel::render::AovType::Combined ? MF_CHECKED : MF_UNCHECKED);
    CheckMenuItem(s.image, VK_SPACE, s.paused ? MF_CHECKED : MF_UNCHECKED);
    CheckMenuItem(s.image, VK_F9, s.limitFps ? MF_CHECKED : MF_UNCHECKED);
    CheckMenuItem(s.image, VK_F11, s.showTime ? MF_CHECKED : MF_UNCHECKED);
    mark('F', n.freezeWeights); mark('X', false);
    const auto& cfg = s.mode.settings;
    const bool ndl = s.mode.pipeline() == Pipeline::CyNdl;
    for (int i = 3; i < GetMenuItemCount(s.ndlMenu); ++i)
        EnableMenuItem(s.ndlMenu, i, MF_BYPOSITION | (ndl ? MF_ENABLED : MF_GRAYED));
    ModifyMenuW(s.modules, 'Z', MF_BYCOMMAND | MF_STRING, 'Z',
                ndl ? L"CyNDL  /  Stabilit\u00e9 temporelle\tZ" : L"Stabiliser la vue fixe\tZ");
    mark('Z', ndl ? cfg.ndl.temporal : cfg.stabilize);
    for (auto menu : {s.denoise, s.ndlMenu}) {
        EnableMenuItem(menu, 'Z', (ndl && s.hasHub) ? MF_ENABLED : MF_GRAYED);
        CheckMenuItem(menu, 'Z', ndl && cfg.ndl.temporal ? MF_CHECKED : MF_UNCHECKED);
    }
    EnableMenuItem(s.ndlMenu, NdlCapture, ndl && s.lastNdl.width ? MF_ENABLED : MF_GRAYED);
    EnableMenuItem(s.ndlMenu, NdlGrid, ndl && cfg.ndl.profile == 3 ? MF_ENABLED : MF_GRAYED);
    CheckMenuItem(s.ndlMenu, NdlGrid, cfg.ndl.profile == 3 && cfg.ndl.grid ? MF_CHECKED : MF_UNCHECKED);
    const bool game = ndl && cfg.ndl.profile == 3;
    for (auto id : {NdlGtao, NdlSsgi}) {
        EnableMenuItem(s.ndlMenu, id, game ? MF_ENABLED : MF_GRAYED);
        const bool on = id == NdlGtao ? cfg.ndl.gtao : cfg.ndl.ssgi;
        CheckMenuItem(s.ndlMenu, id, game && on ? MF_CHECKED : MF_UNCHECKED);
    }
    ModifyMenuW(s.denoise, VK_TAB, MF_BYCOMMAND | MF_STRING | (s.compare ? MF_CHECKED : MF_UNCHECKED),
                VK_TAB, game && cfg.ndl.screenLighting() ? L"Sans effets / avec effets\tTab"
                                                        : L"Brut \u00e0 gauche, trait\u00e9 \u00e0 droite\tTab");
    wchar_t summary[180]{};
    if (ndl) {
        std::swprintf(summary, std::size(summary), L"%llu images  /  %llu mises \u00e0 jour  /  %u chemins par image",
                      static_cast<unsigned long long>(s.lastNdl.ndlFrames),
                      static_cast<unsigned long long>(s.lastNdl.ndlUpdates), s.lastNdl.ndlTrainingPaths);
        if (cfg.ndl.profile == 3)
            std::swprintf(summary, std::size(summary), L"%llu images  /  %u chemins + %u pour les sondes",
                          static_cast<unsigned long long>(s.lastNdl.ndlFrames),
                          s.lastNdl.ndlTrainingPaths, s.lastNdl.ndlProbePaths);
    }
    ModifyMenuW(s.ndlMenu, NdlStats, MF_BYCOMMAND | MF_STRING | MF_GRAYED, NdlStats,
                ndl ? summary : L"Charger CyNDL Live pour acc\u00e9der aux options");
    CheckMenuItem(s.ndlMenu, NdlFreeze, n.freezeWeights && ndl ? MF_CHECKED : MF_UNCHECKED);
    auto radio = [](HMENU menu, UINT base, UINT value) {
        // Mods accept values outside the suggested menu choices.
        for (int i = 0; i < GetMenuItemCount(menu); ++i)
            CheckMenuItem(menu, i, MF_BYPOSITION | (GetMenuItemID(menu, i) == base+value ? MF_CHECKED : MF_UNCHECKED));
    };
    radio(s.ndlSpp, NdlSppBase, cfg.ndl.spp);
    radio(s.ndlPoints, NdlPointsBase, cfg.ndl.points);
    radio(s.ndlBounce, NdlBounceBase, cfg.maxBounces);
    radio(s.ndlSteps, NdlStepsBase, cfg.ndl.steps);
    radio(s.ndlModel, NdlModelBase, static_cast<UINT>(cfg.ndl.model));
    radio(s.ndlProfile, NdlProfileBase, cfg.ndl.profile);
    radio(s.ndlScale, NdlScaleBase, cfg.ndlScale);
    const bool pt = s.mode.pipeline() == Pipeline::RestirPt;
    const auto count = GetMenuItemCount(s.modules);
    EnableMenuItem(s.modules, count-3, MF_BYPOSITION | (s.mode.pipeline() == Pipeline::CyNdl ? MF_ENABLED : MF_GRAYED));
    CheckMenuRadioItem(s.ndlOptions, NdlScaleBase+1, NdlScaleBase+4,
                       NdlScaleBase+s.mode.settings.ndlScale, MF_BYCOMMAND);
    EnableMenuItem(s.modules, count-2, MF_BYPOSITION | (pt ? MF_ENABLED : MF_GRAYED));
    EnableMenuItem(s.modules, count-1, MF_BYPOSITION | (n.enableNrc && s.mode.settings.maxBounces > 1u ? MF_ENABLED : MF_GRAYED));
    CheckMenuItem(s.ptOptions, PtMis, s.mode.settings.ptMis ? MF_CHECKED : MF_UNCHECKED);
    CheckMenuRadioItem(s.ptOptions, PtCandidatesBase+1, PtCandidatesBase+4,
                       PtCandidatesBase+s.mode.settings.ptCandidates, MF_BYCOMMAND);
    const auto bounces = s.mode.settings.maxBounces;
    // The camera surface is bounce zero. Offer only reachable cache queries.
    if (GetMenuItemCount(s.nrcOptions) != static_cast<int>(bounces)-1) {
        while (GetMenuItemCount(s.nrcOptions) > 0) DeleteMenu(s.nrcOptions, 0, MF_BYPOSITION);
        for (UINT i = 1; i < bounces; ++i) {
            const auto text = L"Rebond " + std::to_wstring(i);
            AppendMenuW(s.nrcOptions, MF_STRING, NrcBounceBase+i, text.c_str());
        }
    }
    if (bounces > 1)
        CheckMenuRadioItem(s.nrcOptions, NrcBounceBase+1, NrcBounceBase+bounces-1,
                           NrcBounceBase+n.nrcCacheBounce, MF_BYCOMMAND);
}

void changeMode(HWND hwnd, SandboxState& s, rayxel::Result<RenderMode> result, bool modified = false) {
    if (!result) {
        MessageBoxA(hwnd, result.status().message.c_str(), "RayXel", MB_OK | MB_ICONWARNING);
        return;
    }
    auto next = result.takeValue();
    const auto& n = next.settings.neural;
    if (!s.hasHub && (next.pipeline() == Pipeline::CyNdl || n.enableNrc || n.enableNpg || n.enableNvc || n.enableNcc || n.enableBssrdf ||
                      n.enableNkp || n.enable3dgne || n.enableNfi)) {
        MessageBoxA(hwnd, "CyNNL indisponible sur ce GPU.", "RayXel", MB_OK | MB_ICONWARNING);
        return;
    }
    if (auto st = next.validate(); !st) {
        MessageBoxA(hwnd, st.message.c_str(), "RayXel", MB_OK | MB_ICONWARNING);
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
    if (command < PipelineBase) {
        SendMessageA(hwnd, WM_KEYDOWN, command, 0);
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
    } else if (command >= NdlScaleBase && command <= NdlPointsBase + rayxel::neural::NdlSettings::maxPoints) {
        if (s.mode.pipeline() != Pipeline::CyNdl) return;
        auto& cfg = s.mode.settings;
        auto& ndl = cfg.ndl;
        auto selected = [command](HMENU menu) { return GetMenuState(menu, command, MF_BYCOMMAND) != UINT(-1); };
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
        if (command == NdlFreeze || command == NdlReset) {
            SendMessageA(hwnd, WM_KEYDOWN, command == NdlFreeze ? 'F' : 'X', 0);
            return;
        }
        if (command == NdlAdvance || selected(s.ndlRun)) {
            s.ndlRemaining = command == NdlAdvance ? 1u : command - NdlRunBase;
            cfg.neural.freezeWeights = false;
            if (command != NdlAdvance) s.requestResetNdl = true;
            s.requestReset = true;
            s.paused = false;
            return;
        }
        if (selected(s.ndlScale)) cfg.ndlScale = command - NdlScaleBase;
        else if (selected(s.ndlPoints)) ndl.points = command - NdlPointsBase;
        else if (selected(s.ndlSpp)) ndl.spp = command - NdlSppBase;
        else if (selected(s.ndlSteps)) ndl.steps = command - NdlStepsBase;
        else if (selected(s.ndlBounce)) cfg.maxBounces = command - NdlBounceBase;
        else if (selected(s.ndlProfile)) {
            if (ndl.profile == command - NdlProfileBase) return;
            ndl.profile = command - NdlProfileBase;
            cfg.neural.freezeWeights = false;
            s.ndlRemaining = 0;
        }
        else if (selected(s.ndlModel)) {
            const auto model = static_cast<rayxel::neural::NdlModel>(command - NdlModelBase);
            if (model == ndl.model) return;
            ndl.model = model;
            cfg.neural.freezeWeights = false;
            s.ndlRemaining = 0;
        } else return;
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
            MessageBoxA(hwnd, st.message.c_str(), "RayXel", MB_OK | MB_ICONWARNING);
        else {
            s.mode.name = file.stem().string();
            s.modified = false;
            refreshMods(s);
        }
    } else if (command == ReloadMods) refreshMods(s);
    else if (command >= ModBase && command - ModBase < s.mods.size())
        changeMode(hwnd, s, RenderMode::loadMod(s.mods[command - ModBase]));
}

LRESULT CALLBACK sandboxWndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    auto* st = reinterpret_cast<SandboxState*>(GetWindowLongPtrA(hwnd, GWLP_USERDATA));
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
                if (st->aov != rayxel::render::AovType::Combined && (st->mode.finalFrame || st->mode.oidnIdle)) st->requestReset = true;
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
                if ((st->mode.finalFrame || st->mode.oidnIdle) && (viewKey || key == 'T'))
                    st->requestReset = true;
                if ((key == VK_SPACE || key == VK_TAB || key == VK_F9 || key == VK_F11) && (lParam & (1L << 30))) return 0;
                switch (wParam) {
                    case VK_ESCAPE: st->running = false; break;
                    case VK_SPACE: st->paused = !st->paused; break;
                    case VK_F9: st->limitFps = !st->limitFps; st->meter.reset(); break;
                    case VK_F12: if (!(lParam & (1L << 30))) openManual(hwnd); break;
                    case VK_F11: st->showTime = !st->showTime; break;
                    case VK_TAB:
                        if (st->aov != rayxel::render::AovType::Combined && (st->mode.finalFrame || st->mode.oidnIdle)) st->requestReset = true;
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
                            (static_cast<rayxel::u32>(st->toneMap) + 1u) % 3u);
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
            return DefWindowProcA(hwnd, msg, wParam, lParam);
    }
}
#endif

} // namespace

int main(int argc, char** argv) {
    bool headless = false;
    bool presentTest = false, sceneTest=false, modTest=false;
    rayxel::u32 selected=0, dofMode=0;
    std::vector<std::pair<std::string,std::string>> lensOptions;
    bool live = false, split = false, fastNkp = false, fastOidn = false;
    bool validation = true, explicitMode = false, explicitFrames = false;
    bool benchmark = false;
    auto mode = RenderMode::preset("realtime").takeValue();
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
            if (selected==shotCount) { std::fprintf(stderr,"Unknown scene. See --help.\n"); return 1; }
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
                      "  [--scene showcase|cornell|jade|ambre|porcelaine|orbites|focus] [--dof off|physical|realtime|neural-realtime|neural-pt] [--dof-debug 0..7 --dof-temporal 0|1]\n"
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
        rayxel::neural::NeuralHub hub;
        if (request.usable()) {
            if (auto st = hub.initialize(*device, request, {-1.2f,-0.2f,-1.2f}, {1.2f,2.2f,1.2f}); !st) {
                std::fprintf(stderr, "%s\n", st.message.c_str()); return 1;
            }
        }
        rayxel::scene::Scene scene(*device);
        if (auto st = rayxel::app::loadSet(scene,shots[selected].id); !st) {
            std::fprintf(stderr,"Scene error: %s\n",st.message.c_str()); return 1;
        }
        RenderSession session(*device);
        if (auto st = session.initialize(shaderDir); !st) { std::fprintf(stderr, "%s\n", st.message.c_str()); return 1; }
        if (hub.isInitialized()) session.setNeuralHub(&hub);
        auto rs = mode.settings;
        if(mode.dof==4&&!mode.finalFrame)rs.samplesPerStep=mode.dofSpp;
        rs.width = width;
        rs.height = height;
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
            if (mode.finalFrame)
                rs.samplesPerStep = std::min(rs.samplesPerStep, mode.samples - session.stats().accumulatedSamples);
            if (auto st = session.renderStep(scene, rs); !st) {
                std::fprintf(stderr, "renderStep failed: %s\n", st.message.c_str());
                return 1;
            }
            if (f == 0) first = session.stats().lastStepMs;
            if (f >= warm) {
                times.push_back(session.stats().lastStepMs);
                total += times.back();
                if (session.hasInterpolatedFrame()) ++intermediate;
            }
            if ((mode.finalFrame || (mode.oidnIdle && !benchmark)) && session.stats().accumulatedSamples >= mode.samples) break;
        }
        if (times.empty()) return 1;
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
    state.modDir = std::filesystem::is_directory("mods") ? std::filesystem::path("mods") :
                   std::filesystem::path(RAYXEL_MODS_DIR);
    state.resolution = resolution;
    state.width = width;
    state.height = height;

    HINSTANCE hInst = GetModuleHandleA(nullptr);
    WNDCLASSA wc{};
    wc.lpfnWndProc = sandboxWndProc;
    wc.hInstance = hInst;
    wc.lpszClassName = "RayXelSandboxWnd";
    wc.hCursor = LoadCursorA(nullptr, IDC_ARROW);
    RegisterClassA(&wc);

    RECT rc{0, 0, static_cast<LONG>(width), static_cast<LONG>(height)};
    AdjustWindowRect(&rc, WS_OVERLAPPEDWINDOW, TRUE);
    HWND hwnd = CreateWindowExA(
        0, wc.lpszClassName, "RayXel Sandbox", WS_OVERLAPPEDWINDOW | (presentTest ? 0u : WS_VISIBLE),
        CW_USEDEFAULT, CW_USEDEFAULT, rc.right - rc.left, rc.bottom - rc.top,
        nullptr, nullptr, hInst, nullptr);
    if (!hwnd) {
        std::fprintf(stderr, "CreateWindowExA failed (%lu)\n", GetLastError());
        return 1;
    }
    SetWindowLongPtrA(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(&state));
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
    if (presentTest) {
        for (UINT i = 0; i < std::size(resolutions); ++i) {
            SendMessageA(hwnd, WM_COMMAND, ResolutionBase + i, 0);
            checkMenu(state);
            if (state.resolution != i || !(GetMenuState(state.resolutionMenu, ResolutionBase+i, MF_BYCOMMAND) & MF_CHECKED))
                return 1;
        }
        SendMessageA(hwnd, WM_COMMAND, ResolutionBase + resolution, 0);
        std::puts("[Present] Resolution menu OK");
        static_assert(SandboxState::maxLensSpp({1920,1080})==4);
        static_assert(SandboxState::maxLensSpp({2560,1440})==2);
        static_assert(SandboxState::maxLensSpp({3840,2160})==1);
        const auto initialMode=state.mode;
        SendMessageA(hwnd, WM_COMMAND, FocusBase + 5, 0);
        SendMessageA(hwnd, WM_COMMAND, ApertureBase + 2, 0);
        for (auto id : {DofBase+1, DofBase+2, DofBase+3, DofBase+4, DofBase+0}) {
            SendMessageA(hwnd, WM_COMMAND, id, 0);
            checkMenu(state);
            if (id==DofBase+4 && (state.mode.pipeline()!=Pipeline::Wavefront || state.mode.finalFrame ||
                                  state.mode.settings.neural.enableNkp || state.mode.oidn)) return 1;
            if (state.dof != UINT(id-DofBase) || !(GetMenuState(state.dofMenu,id,MF_BYCOMMAND) & MF_CHECKED) ||
                state.focus != 5 || state.aperture != 2) return 1;
        }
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
            SendMessageA(hwnd, step ? WM_KEYDOWN : WM_COMMAND, 'Z', 0);
            checkMenu(state);
            const auto& cfg = state.mode.settings;
            const bool enabled = step ? initial.settings.ndl.temporal : !initial.settings.ndl.temporal;
            if (cfg.ndl.temporal != enabled || cfg.stabilize || cfg.neural.enableNkp ||
                state.requestResetNdl || cfg.neural.enableNfi != initial.settings.neural.enableNfi ||
                cfg.neural.freezeWeights != initial.settings.neural.freezeWeights || !state.mode.validate()) return 1;
            for (auto menu : {state.denoise, state.ndlMenu, state.modules}) {
                const auto flags = GetMenuState(menu, 'Z', MF_BYCOMMAND);
                if (flags == UINT(-1) || (flags & (MF_GRAYED | MF_DISABLED)) ||
                    bool(flags & MF_CHECKED) != enabled) return 1;
            }
        }
        std::puts("[Present] CyNDL temporal menu and shortcut OK");
        if (initial.settings.ndl.profile == 3) {
            const auto prior = initial.settings.ndl;
            const bool reset = state.requestReset;
            for (int step=0; step<4; ++step) {
                const bool ao = step%2 == 0;
                if (step < 2) SendMessageA(hwnd, WM_KEYDOWN, ao ? VK_F1 : VK_F2, 0);
                else SendMessageA(hwnd, WM_COMMAND, ao ? NdlGtao : NdlSsgi, 0);
                checkMenu(state);
                const auto& active = state.mode.settings;
                const auto& live = active.ndl;
                if (live.gtao != (prior.gtao != (step < 2)) ||
                    live.ssgi != (prior.ssgi != (step == 1 || step == 2)) ||
                    live.temporal != prior.temporal || live.grid != prior.grid ||
                    state.requestReset != reset || state.requestResetNdl ||
                    active.neural.freezeWeights != initial.settings.neural.freezeWeights) return 1;
                for (auto id : {NdlGtao, NdlSsgi}) {
                    const UINT flags = GetMenuState(state.ndlMenu, id, MF_BYCOMMAND);
                    if (flags == UINT(-1) || (flags & (MF_GRAYED | MF_DISABLED)) ||
                        bool(flags & MF_CHECKED) != (id == NdlGtao ? live.gtao : live.ssgi)) return 1;
                }
            }
            std::puts("[Present] Independent GTAO and SSGI controls OK");
        }
        SendMessageA(hwnd, WM_COMMAND, PipelineBase+2, 0);
        if (state.mode.pipeline() != Pipeline::RestirPt) return 1;
        SendMessageA(hwnd, WM_COMMAND, PipelineBase+3, 0);
        SendMessageA(hwnd, WM_COMMAND, NdlScaleBase+4, 0);
        SendMessageA(hwnd, WM_COMMAND, 'F', 0);
        SendMessageA(hwnd, WM_COMMAND, 'K', 0);
        checkMenu(state);
        if (state.mode.pipeline() != Pipeline::CyNdl || state.mode.settings.ndlScale != 4 ||
            !state.mode.settings.neural.freezeWeights || state.mode.settings.neural.enableNkp ||
            !(GetMenuState(state.ndlOptions, NdlScaleBase+4, MF_BYCOMMAND) & MF_CHECKED)) return 1;
        for (auto id : {NdlSppBase+4, NdlPointsBase+2048, NdlStepsBase+1, NdlBounceBase+12, NdlModelBase+2})
            SendMessageA(hwnd, WM_COMMAND, id, 0);
        checkMenu(state);
        const auto& cfg = state.mode.settings;
        if (cfg.ndl.spp != 4 || cfg.ndl.points != 2048 || cfg.ndl.steps != 1 || cfg.maxBounces != 12 ||
            cfg.ndl.model != rayxel::neural::NdlModel::Ultra || cfg.neural.freezeWeights ||
            !(GetMenuState(state.ndlSpp, NdlSppBase+4, MF_BYCOMMAND) & MF_CHECKED)) return 1;
        state.mode = initial;
        state.modified = false;
        if (headlessFrames >= 10) SendMessageA(hwnd, WM_COMMAND, NdlRunBase+8, 0);
        checkMenu(state);
        std::puts("[Present] CyNDL menu OK");
    }
    if (presentTest && !modTest && state.hasHub && state.mode.pipeline() == Pipeline::RestirPt && state.mode.settings.maxBounces > 1u) {
        // Exercise the real Win32 commands from the running menu in the hidden
        // presentation test, then render with the exact originally requested mod.
        const auto initial = state.mode;
        checkMenu(state);
        for (const char key : std::string_view("NGVCB")) {
            UINT before = GetMenuState(state.modules, key, MF_BYCOMMAND);
            SendMessageA(hwnd, WM_COMMAND, key, 0);
            checkMenu(state);
            UINT after = GetMenuState(state.modules, key, MF_BYCOMMAND);
            if ((before & (MF_GRAYED | MF_DISABLED)) || !((before ^ after) & MF_CHECKED)) {
                std::fprintf(stderr, "PT menu did not toggle %c\\n", key);
                return 1;
            }
        }
        SendMessageA(hwnd, WM_COMMAND, PtCandidatesBase+3, 0);
        SendMessageA(hwnd, WM_COMMAND, PtMis, 0);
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
    bool previousFrozen = false, previousSplit = false;
    auto nextFrame = std::chrono::steady_clock::now();
    bool switched = false;
    rayxel::u32 midBeforeSwitch = 0;
    while (state.running) {
        if (presentTest && realCount >= headlessFrames) break;
        MSG msg{};
        while (PeekMessageA(&msg, nullptr, 0, 0, PM_REMOVE)) {
            TranslateMessage(&msg);
            DispatchMessageA(&msg);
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
            SendMessageA(hwnd, WM_COMMAND, command, 0);
            if (state.mode.name != "Neural-Lab" || !state.pendingReturn) return 1;
            restoreSelection(state);
            if (state.mode.name != prior || state.pendingReturn || !state.requestReset) return 1;
            SendMessageA(hwnd, WM_COMMAND, command, 0);
            if (state.mode.name != "Neural-Lab" || !state.requestReset) return 1;
            midBeforeSwitch = midCount;
            switched = true;
        }
        if (sceneTest && realCount && realCount%2==0 && loaded==(selected+realCount/2-1)%shotCount) {
            if (realCount==2) {
                SendMessageA(hwnd,WM_KEYDOWN,VK_PRIOR,0);
                if (state.selected!=(loaded+shotCount-1)%shotCount) return 1;
                SendMessageA(hwnd,WM_COMMAND,SceneBase+loaded,0);
                const auto initialYaw=state.orbit.yaw;
                state.orbit.yaw+=.5f;
                SendMessageA(hwnd,WM_KEYDOWN,VK_HOME,0);
                if (state.orbit.yaw!=initialYaw) return 1;
            }
            SendMessageA(hwnd,WM_KEYDOWN,VK_NEXT,0);
        }
        if (loaded!=state.selected) {
            // Complete the scene before retiring the previous TLAS. Reuse the
            // renderer and pipelines but never reuse a previous scene's training.
            auto next=std::make_unique<rayxel::scene::Scene>(*device);
            const auto& shot=shots[state.selected];
            if (auto st=rayxel::app::loadSet(*next,shot.id); !st) {
                std::fprintf(stderr,"Cannot load %s: %s\n",shot.key,st.message.c_str());
                if (presentTest || !scene) { failed=true; break; }
                MessageBoxA(hwnd,st.message.c_str(),"RayXel",MB_ICONWARNING);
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
            scene=std::move(next);
            loaded=state.selected;
            state.requestReset=true;
            qualityReady=false;
            totalRenderMs=0;
            state.meter.reset();
            checkMenu(state);
            std::printf("[Scene] %s | %u instances | %u lights\n",shot.key,scene->instanceCount(),scene->lightCount());
            if (sceneTest && !(GetMenuState(state.sceneMenu,SceneBase+loaded,MF_BYCOMMAND)&MF_CHECKED)) return 1;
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
                                         : std::filesystem::path("captures") / "CyNDL";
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
        if (!presentTest && (state.paused || IsIconic(hwnd))) {
            state.meter.reset();
            if (state.paused) SetWindowTextA(hwnd, "RayXel | Pause - Espace pour reprendre");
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
        rs.width = output.width;
        rs.height = output.height;
        rs.toneMap = state.toneMap;
        rs.displayAov = state.aov;
        rs.resetAccumulation = state.requestReset;
        if (state.requestReset || previousFrozen != rs.neural.freezeWeights || previousSplit != state.compare)
            state.meter.reset();
        previousFrozen = rs.neural.freezeWeights;
        previousSplit = state.compare;
        const bool idleFinish = active.oidnIdle && RenderSession::hasOidn() && !presentTest &&
                                state.aov == rayxel::render::AovType::Combined;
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
                    MessageBoxA(hwnd, message.c_str(), "RayXel - Mode indisponible", MB_OK | MB_ICONWARNING);
                    continue;
                }
                if (!presentTest && state.resolution && st.code != rayxel::StatusCode::DeviceLost &&
                    output != swapchain->extent()) {
                    menuCommand(hwnd, state, ResolutionBase);
                    MessageBoxA(hwnd, st.message.c_str(), "RayXel - Retour a la taille de la fenetre",
                                MB_OK | MB_ICONWARNING);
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
                SendMessageA(hwnd, WM_COMMAND, NdlCapture, 0);
                SendMessageA(hwnd, WM_COMMAND, NdlAdvance, 0);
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
            auto st = session.saveDisplayPpm("rayxel_capture.ppm");
            if (st) st = session.saveCombinedHdr("rayxel_capture.hdr");
            if (st) st = session.saveMultiLayerExr("rayxel_capture.exr");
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
            else if (active.settings.neural.freezeWeights) std::snprintf(status, sizeof(status), " | Fige");
            std::snprintf(progress, sizeof(progress), "%s | %llu img%s | %u spp x %u pts | %u MAJ/img | 1/%u",
                          rs.ndl.modelName(), static_cast<unsigned long long>(stats.ndlFrames), status,
                          rs.ndl.spp, stats.ndlPoints, rs.ndl.steps, rs.ndlScale);
        }
        else std::snprintf(progress, sizeof(progress), "%u spp", stats.accumulatedSamples);
        if (active.pipeline() != Pipeline::CyNdl) std::snprintf(title, sizeof(title),
                      "RayXel | %s | %s%ux%u | %s%s | %s | %s | %s | %s%s%s%s%s%s%s%s%s%s%s",
                      shots[loaded].key, timing, stats.width, stats.height, active.name.c_str(), state.modified ? "*" : "", active.pipelineName(),
                      progress, state.compare ? "Brut | Traite" : aovName(state.aov),
                      n.nkpUpscale ? (n.nkpFast ? "NKP 2x rapide " : "NKP 2x ") :
                          n.enableNkp ? (n.nkpFast ? "NKP rapide " : "NKP ") : "",
                      n.enable3dgne ? "3DGNE " : "", n.enableNfi ? "NFI " : "",
                      n.enableNrc ? "NRC " : "", n.enableNpg ? "NPG " : "", n.enableNvc ? "NVC " : "",
                      n.enableNcc ? "NCC " : "", n.enableBssrdf ? "BSSRDF " : rs.randomWalkSss ? "Walk " : "",
                      n.freezeWeights && active.pipeline() != Pipeline::CyNdl ? "[FROZEN] " : "",
                      !active.finalFrame ? (idleFinish && !session.oidnBackend().empty() ? "OIDN fixe" : "") : !qualityReady ? "Rendering" : session.oidnBackend().empty() ? "Raw" :
                          active.oidnFast ? "OIDN rapide" : "OIDN",
                      state.requestSave ? " [Save queued]" : "");
        else std::snprintf(title, sizeof(title), "RayXel | %s | %s%ux%u | CyNDL %s %s | Temporel %s%s%s | %s%s%s",
                          shots[loaded].key, timing, stats.width, stats.height, rs.ndl.profileName(), progress,
                          rs.ndl.temporal ? "ON" : "OFF",
                          rs.ndl.profile == 3 ? (rs.ndl.gtao ? " | GTAO ON" : " | GTAO OFF") : "",
                          rs.ndl.profile == 3 ? (rs.ndl.ssgi ? " | SSGI ON" : " | SSGI OFF") : "",
                          state.compare ? (rs.ndl.screenLighting() ? "Sans | Avec" : "Brut | Traite") : aovName(state.aov),
                          n.enable3dgne ? " 3DGNE" : "", n.enableNfi ? " NFI" : "");
        auto captionDof=std::string(title);
        if(!session.stats().dofStatus.empty())captionDof+=" | "+session.stats().dofStatus;
        SetWindowTextA(hwnd,captionDof.c_str());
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
