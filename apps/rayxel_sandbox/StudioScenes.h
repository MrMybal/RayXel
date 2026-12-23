#pragma once
#include "rayxel/scene/BuiltinScenes.h"

namespace rayxel::app {
enum class Set : u32 { Showcase, Cornell, Jade, Amber, Porcelain, Orbits, Focus, Materials, Sponza, SponzaBase, Jungle };

struct Shot {
    Set id;
    const char* key;
    const wchar_t* label;
    // Camera and focus marks in set coordinates. The native Cornell cameras use metres.
    scene::Vec3f eye, aim, front, back;
    float lensMm;
    static constexpr float studioUnit = .24f;
    bool imported() const { return id==Set::Sponza || id==Set::SponzaBase || id==Set::Jungle; }
    float unit() const { return lensMm==0 || imported() ? 1.f : studioUnit; }
};

inline constexpr Shot shots[]{
    {Set::Showcase,"showcase",L"Cornell  /  Cire et verre",
        {0,1.027f,3.34933f},{0,.96f,0},{-.38f,.2f,.42f},{-.36f,.6f,-.32f},0},
    {Set::Cornell,"cornell",L"Cornell  /  Classique",
        {0,1,3.35f},{0,.96f,0},{.38f,.8f,.2f},{-.36f,.6f,-.32f},0},
    {Set::Jade,"jade",L"Jade  /  Or, verre et laque",
        {3.25f,4.2f,9.6f},{0,1.16f,-.24f},{-.37f,.43f,.92f},{.08f,1.89f,-.72f},55},
    {Set::Amber,"ambre",L"Ambre  /  Flacons et contre-jour",
        {2.2f,3.05f,9.65f},{0,1.10f,0},{-1.6f,.68f,1.31f},{-.55f,1.25f,-.33f},53},
    {Set::Porcelain,"porcelaine",L"Porcelaine  /  Terre cuite et \u00e9mail",
        {2.95f,3.7f,9.15f},{0,1.16f,0},{.16f,.56f,1.05f},{-.55f,1.45f,-.89f},54},
    {Set::Orbits,"orbites",L"Orbites  /  N\u00e9ons et chrome",
        {1.2f,3.9f,9.4f},{0,1.13f,0},{1.63f,.29f,1.05f},{0,1.45f,0},52},
    {Set::Focus,"focus",L"Focus  /  \u00c9chiquier et bokeh",
        {-.42f,1.72f,6.35f},{0,.61f,0},{-.83f,.898f,.83f},{1.66f,.898f,-1.66f},49},
    {Set::Materials,"materiaux",L"Mat\u00e9riaux neuronaux  /  Vernis, velours, m\u00e9tal et tissage",
        {.35f,2.75f,9.3f},{0,.98f,0},{-.62f,.62f,1.45f},{.05f,1.5f,-.95f},52}
};

// External assets are optional. Both framing and focus marks are in metres.
inline constexpr Shot intelShots[]{
    {Set::Sponza,"sponza",L"Intel  /  Sponza  /  Colorful Curtains",
        {-8.6f,1.54f,-.32f},{-2.3f,2.58f,-.15f},
        {-5.f,1.f,0.f},{6.f,2.f,1.f},16.5f},
    {Set::SponzaBase,"sponza-base",L"Intel  /  Sponza  /  Sans rideaux",
        {-8.6f,1.54f,-.32f},{-2.3f,2.58f,-.15f},
        {-5.f,1.f,0.f},{6.f,2.f,1.f},16.5f},
    {Set::Jungle,"jungle",L"Intel  /  Jungle Ruins (zone de la pyramide)",
        {28.8f,1.385f,43.274f},{24.42f,1.468f,37.814f},
        {26.f,1.f,40.f},{0.f,7.f,0.f},30.f}
};

[[nodiscard]] Status loadSet(scene::Scene&, Set);
} // namespace rayxel::app
