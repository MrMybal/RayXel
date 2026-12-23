#include "StudioScenes.h"
#include "rayxel/neural/NeuralHub.h"
#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

namespace rayxel::app {
namespace {
using namespace scene;
constexpr float pi = 3.14159265359f;
constexpr float unit = Shot::studioUnit;

// Sweep a radius/height profile around +Y. The profile runs from base to lip.
// A closed profile produces rings, an open one can end on the axis at both ends.
MeshDesc turn(const char* name, const std::vector<Vec2f>& profile, bool closed=false) {
    MeshDesc m;
    m.debugName = name;
    constexpr u32 slices=96;
    const auto n = static_cast<u32>(profile.size());
    for (u32 j=0; j<n; ++j) {
        const auto a=profile[j ? j-1 : closed ? n-1 : 0];
        const auto b=profile[j+1<n ? j+1 : closed ? 0 : n-1];
        const auto normal=normalize(Vec3f{b.y-a.y,a.x-b.x,0});
        for (u32 i=0; i<slices; ++i) {
            const float u=float(i)/slices, cs=std::cos(u*2*pi), sn=std::sin(u*2*pi);
            const auto v=profile[j];
            m.vertices.push_back({v.x*cs,v.y,v.x*sn,u,normal.x*cs,normal.y,normal.x*sn,float(j)/(n-1),
                                  -sn,0,cs,-1});
            if (!closed && j+1==n) continue;
            const u32 at=j*slices+i, next=j*slices+(i+1)%slices;
            const u32 row=(j+1)%n*slices;
            const u32 above=row+i, diagonal=row+(i+1)%slices;
            if (v.x>0) m.indices.insert(m.indices.end(),{at,above,next});
            if (profile[(j+1)%n].x>0) m.indices.insert(m.indices.end(),{next,above,diagonal});
        }
    }
    return m;
}

// Corner cutting gives the pottery a continuous silhouette in close-ups.
MeshDesc pottery(const char* name, std::vector<Vec2f> curve) {
    for (int step=0;step<2;++step) {
        std::vector<Vec2f> rounded{curve.front()};
        for (size_t i=1;i<curve.size();++i) {
            Vec2f a=curve[i-1], b=curve[i];
            rounded.push_back({.75f*a.x+.25f*b.x,.75f*a.y+.25f*b.y});
            rounded.push_back({.25f*a.x+.75f*b.x,.25f*a.y+.75f*b.y});
        }
        rounded.push_back(curve.back());
        curve=std::move(rounded);
    }
    return turn(name,curve);
}

// The same unit sphere, box and rounded plinth are instanced throughout a set.
struct Studio {
    Scene& scene;
    Status status = Status::ok();
    MeshHandle ball{}, block{}, base{};
    u32 nextId = 1;

    template<class T> T add(Result<T> result) {
        if (!result) {
            if (status) status=result.status();
            return {};
        }
        return result.value();
    }
    explicit Studio(Scene& s) : scene(s) {
        ball=add(s.addMesh(makeUvSphereMesh(1,96,64,"Studio sphere")));
        block=add(s.addMesh(makeBoxMesh({.5f,.5f,.5f})));
        std::vector<Vec2f> path{{0,0},{.955f,0}};
        for (int j=0;j<=8;++j) {
            float t=(j-8)*pi/16;
            path.push_back({.975f+.025f*std::cos(t),.05f+.05f*std::sin(t)});
        }
        for (int j=0;j<=8;++j) {
            float t=j*pi/16;
            path.push_back({.975f+.025f*std::cos(t),.95f+.05f*std::sin(t)});
        }
        path.push_back({.955f,1});
        path.push_back({0,1});
        base=add(s.addMesh(turn("Rounded plinth",path)));
    }
    MaterialHandle surface(Vec3f color, float rough=.35f, float metal=0, float coat=0, float transmit=0) {
        MaterialDesc m;
        m.baseColor=color; m.roughness=rough; m.metallic=metal;
        m.coatWeight=coat; m.coatRoughness=.03f; m.transmissionWeight=transmit;
        m.transmissionColor=color;
        return add(scene.addMaterial(m));
    }
    // CyNM network from models/cynm. Without the file, a plain material of the same colour.
    MaterialHandle network(const char* name, float tiling, Vec3f color, float rough, float metal=0) {
        auto found=neural::addNeuralMaterial(scene,std::string("cynm/")+name+".cynm",tiling);
        return found ? found.value() : surface(color,rough,metal);
    }
    MaterialHandle glow(Vec3f color, float strength) {
        MaterialDesc m;
        m.baseColor={0,0,0}; m.emissionColor=color; m.emissionStrength=strength;
        return add(scene.addMaterial(m));
    }
    void place(MeshHandle mesh, MaterialHandle mat, Vec3f p, Vec3f size,
               Vec3f axis={0,1,0}) {
        if (!status) return;
        InstanceDesc item;
        item.mesh=mesh; item.material=mat; item.objectId=nextId++;
        const auto y=normalize(axis);
        const auto x=normalize(cross(y,std::abs(y.z)<.99f ? Vec3f{0,0,1} : Vec3f{0,-1,0}));
        const auto z=cross(x,y);
        item.transform.m={x.x*size.x,x.y*size.x,x.z*size.x,0,
                          y.x*size.y,y.y*size.y,y.z*size.y,0,
                          z.x*size.z,z.y*size.z,z.z*size.z,0,
                          p.x,p.y,p.z,1};
        for (int j=0;j<16;++j) if (j%4!=3) item.transform.m[j]*=unit;
        add(scene.addInstance(item));
    }
    void sphere(Vec3f p,float r,MaterialHandle mat) { place(ball,mat,p,{r,r,r}); }
    void box(Vec3f p,Vec3f size,MaterialHandle mat) { place(block,mat,p,size); }
    void cylinder(Vec3f bottom,float r,float h,MaterialHandle mat) { place(base,mat,bottom,{r,h,r}); }
    void ring(Vec3f p, float r, float tube, Vec3f axis, MaterialHandle mat) {
        std::vector<Vec2f> path;
        for (int i=0;i<32;++i) {
            float angle=i*pi/16;
            path.push_back({r+tube*std::cos(angle),tube*std::sin(angle)});
        }
        place(add(scene.addMesh(turn("Torus",path,true))),mat,p,{1,1,1},axis);
    }
    void room(MaterialHandle floor, MaterialHandle wall, Vec3f ambient) {
        box({0,-.15f,0},{30,.3f,30},floor);
        box({0,4,-3.8f},{28,9,.25f},wall);
        EnvironmentDesc env;
        env.zenithColor=env.horizonColor=env.groundColor=ambient;
        scene.setEnvironment(env);
    }
    void light(Vec3f p,Vec3f target,float w,float h,float power,Vec3f rgb) {
        LightDesc l;
        l.position={p.x*unit,p.y*unit,p.z*unit};
        l.direction=normalize(target-p);
        l.tangent=normalize(cross(l.direction,Vec3f{0,1,0}));
        l.width=w*unit; l.height=h*unit; l.color=rgb;
        l.intensity=power/(pi*w*h);
        l.radius=0;
        add(scene.addLight(l));
    }
    void softboxes() {
        light({-3.8f,5.7f,3.3f},{0,.9f,0},3,3,900,{1,.84f,.69f});
        light({2.3f,4.5f,-2.6f},{0,.9f,0},2.6f,1.2f,780,{.67f,.88f,1});
        light({4.8f,2.8f,1.7f},{0,.9f,0},.6f,3,175,{1,.94f,.87f});
    }
};

void jade(Studio& s) {
    auto slate=s.surface({.04f,.066f,.085f},.39f);
    auto ivory=s.surface({.75f,.68f,.53f});
    auto brass=s.surface({.86f,.43f,.12f},.21f,1);
    auto enamel=s.surface({.018f,.28f,.21f},.24f,0,.7f);
    auto glass=s.surface({.96f,.97f,1},.065f,0,0,1);
    auto clay=s.surface({.56f,.105f,.041f},.6f);
    s.room(slate,slate,{.08f,.09f,.13f});
    for (int i=0;i<23;++i) s.box({-6.1f+i*.265f,2.4f,-3.54f},{.15f,5,.25f},slate);
    auto podium=[&](float x,float z,float h,float r,MaterialHandle mat) {
        s.cylinder({x,0,z},r+.11f,h,ivory);
        s.cylinder({x,h-.12f,z},r+.118f,.038f,brass);
        s.sphere({x,h+r,z},r,mat);
    };
    podium(-1.5f,-.4f,.48f,.72f,brass);
    podium(.08f,-.72f,1.03f,.86f,enamel);
    podium(1.72f,-.24f,.31f,.64f,glass);
    s.sphere({-.37f,.43f,.92f},.43f,clay);
    s.cylinder({.44f,0,.89f},.29f,.12f,brass);
    s.sphere({.44f,.38f,.89f},.26f,ivory);
    s.softboxes();
}

void amber(Studio& s) {
    auto stone=s.surface({.51f,.31f,.18f},.43f);
    auto cream=s.surface({.8f,.68f,.48f},.37f);
    auto bronze=s.surface({.82f,.47f,.17f},.23f,1);
    auto ebony=s.surface({.019f,.012f,.008f},.26f,0,.7f);
    auto glass=s.surface({1,.71f,.31f},.08f,0,0,1);
    auto honey=s.surface({.47f,.12f,.018f},.18f,.18f,.9f);
    auto mint=s.surface({.055f,.16f,.12f},.32f,0,.8f);
    s.room(stone,stone,{.16f,.092f,.046f});
    for(int i=0;i<10;++i) s.box({1.4f+.32f*i,3,-3.48f},{.115f,6,.45f},cream);
    s.cylinder({-.62f,0,-.32f},1.28f,.31f,cream);
    s.cylinder({-.62f,.058f,-.32f},1.29f,.036f,bronze);
    const auto bottle=s.add(s.scene.addMesh(turn("Flacon",{{0,0},{.44f,0},{.5f,0},{.54f,.03f},{.55f,.08f},
        {.55f,1.12f},{.55f,1.18f},{.53f,1.25f},{.47f,1.31f},{.34f,1.35f},{.19f,1.39f},
        {.17f,1.42f},{.17f,1.48f},{.14f,1.5f},{0,1.5f}})));
    auto flacon=[&](Vec3f p,float h,MaterialHandle mat,MaterialHandle cap) {
        s.place(bottle,mat,p,{h,h,h});
        s.cylinder(p+Vec3f{0,1.43f*h,0},.205f*h,.12f*h,bronze);
        s.cylinder(p+Vec3f{0,1.55f*h,0},.307f*h,.35f*h,cap);
        s.cylinder(p+Vec3f{0,1.59f*h,0},.311f*h,.026f*h,bronze);
        s.cylinder(p+Vec3f{0,.21f*h,0},.554f*h,.024f*h,bronze);
    };
    flacon({-.55f,.31f,-.33f},1.21f,glass,ebony);
    flacon({1.17f,0,.21f},.96f,mint,bronze);
    flacon({-1.6f,0,1.31f},.65f,honey,ebony);
    s.cylinder({.12f,0,1.41f},.46f,.15f,bronze);
    s.cylinder({.12f,.15f,1.41f},.435f,.12f,ebony);
    s.light({-5.8f,4.0f,-2.45f},{0,.9f,0},2.2f,3.3f,1610,{1,.72f,.42f});
    s.light({3.7f,4.65f,3.8f},{0,1,0},2.8f,3.4f,530,{1,.93f,.83f});
    s.light({-3.5f,2.5f,2.6f},{0,1,0},.42f,3.5f,160,{1,.94f,.72f});
}

void porcelain(Studio& s) {
    auto mist=s.surface({.36f,.42f,.395f},.6f);
    auto ivory=s.surface({.82f,.755f,.64f},.27f,0,.32f);
    auto clay=s.surface({.47f,.115f,.06f},.77f);
    auto ink=s.surface({.024f,.062f,.068f},.24f,0,.8f);
    auto gold=s.surface({.89f,.51f,.21f},.22f,1);
    s.room(mist,mist,{.12f,.15f,.17f});
    s.cylinder({-.65f,0,-.8f},1.51f,.29f,ivory);
    s.cylinder({-.65f,.21f,-.8f},1.514f,.018f,gold);
    auto vase=s.add(s.scene.addMesh(pottery("Porcelain vase",{{0,0},{.36f,0},{.4f,0},{.41f,.045f},{.44f,.13f},
        {.55f,.29f},{.65f,.5f},{.685f,.75f},{.65f,1},{.55f,1.19f},{.39f,1.38f},{.275f,1.54f},
        {.247f,1.71f},{.247f,1.94f},{.25f,2},{.245f,2.025f},{.205f,2.025f},{.2f,2},
        {.2f,1.74f},{.222f,1.54f},{.35f,1.34f},{.54f,1.11f},{.619f,.88f},{.62f,.62f},
        {.53f,.36f},{.36f,.14f},{.25f,.1f},{0,.1f}})));
    s.place(vase,ivory,{-.55f,.29f,-.89f},{1.07f,1.18f,1.07f});
    s.ring({-.55f,2.57f,-.89f},.268f,.016f,{0,1,0},gold);
    s.place(vase,clay,{-1.74f,0,.77f},{.825f,.73f,.825f});
    auto bowl=s.add(s.scene.addMesh(pottery("Tea bowl",{{0,0},{.32f,0},{.33f,.05f},{.34f,.1f},
        {.54f,.19f},{.7f,.36f},{.78f,.56f},{.79f,.69f},{.78f,.71f},{.74f,.71f},{.725f,.56f},
        {.64f,.38f},{.5f,.24f},{.3f,.16f},{0,.16f}})));
    s.place(bowl,ink,{.16f,0,1.05f},{1,1,1});
    s.ring({.16f,.69f,1.05f},.772f,.02f,{0,1,0},gold);
    s.ring({1.35f,.86f,-.22f},.6f,.26f,{.4f,0,1},clay);
    s.sphere({1.55f,.29f,.92f},.29f,gold);
    s.sphere({2.01f,.16f,.57f},.16f,ivory);
    s.light({-3,5,2},{0,.9f,0},3.4f,4.2f,850,{1,.84f,.67f});
    s.light({3,4,-2},{0,1,0},2,3,510,{.63f,.83f,1});
}

void orbits(Studio& s) {
    auto basalt=s.surface({.021f,.029f,.055f},.26f,.26f);
    auto wall=s.surface({.004f,.007f,.019f},.55f);
    auto chrome=s.surface({.85f,.9f,.99f},.13f,1);
    auto blue=s.surface({.008f,.07f,.43f},.26f,.32f,.9f);
    auto copper=s.surface({.9f,.32f,.15f},.26f,1);
    auto cyan=s.glow({.025f,.72f,1},4);
    auto pink=s.glow({1,.055f,.16f},5);
    s.room(basalt,wall,{.014f,.019f,.04f});
    s.cylinder({0,0,0},1.54f,.24f,basalt);
    s.cylinder({0,.082f,0},1.542f,.023f,cyan);
    s.cylinder({0,.24f,0},1.17f,.17f,basalt);
    s.ring({0,1.45f,0},1.02f,.034f,{.43f,.15f,1},chrome);
    s.ring({0,1.45f,0},1.35f,.085f,{-.27f,.92f,.51f},copper);
    s.ring({0,1.45f,0},1.58f,.023f,{.43f,.96f,-.22f},cyan);
    s.sphere({0,1.45f,0},.69f,blue);
    s.sphere({.91f,1.86f,.72f},.25f,chrome);
    s.sphere({-1.11f,.86f,.14f},.21f,copper);
    s.sphere({-1.83f,.41f,.6f},.41f,chrome);
    s.sphere({1.63f,.29f,1.05f},.29f,copper);
    for(int i=0;i<5;++i) {
        float x=2.2f+.31f*i;
        s.box({x,1.1f,-3.54f},{.052f,4,.06f},pink);
        s.box({-x,1.1f,-3.54f},{.052f,4,.06f},cyan);
    }
    s.light({-4.25f,2.3f,.6f},{0,1,0},.6f,3.8f,750,{.035f,.56f,1});
    s.light({4.7f,2.75f,-.56f},{0,1,0},.85f,3.5f,940,{1,.045f,.115f});
    s.light({-.6f,5.25f,2.4f},{0,1,0},3,.38f,295,{.72f,.87f,1});
}

void focus(Studio& s) {
    auto wood=s.surface({.158f,.056f,.025f},.32f);
    auto dark=s.surface({.022f,.036f,.042f},.38f);
    auto gold=s.surface({.87f,.49f,.11f},.24f,1);
    auto glaze=s.surface({.01f,.25f,.22f},.27f,0,.65f);
    auto ivory=s.surface({.75f,.63f,.43f},.25f,0,.24f);
    auto warm=s.glow({1,.45f,.13f},6);
    auto cool=s.glow({.24f,.72f,1},4);
    s.room(wood,dark,{.038f,.04f,.05f});
    for (int i=0;i<9;++i) for(int j=0;j<9;++j)
        s.box({(i-4)*.83f,-.01f,(j-4)*.83f},{.825f,.036f,.825f},(i+j)%2 ? wood : dark);
    auto piece=s.add(s.scene.addMesh(turn("Pawn",{{0,0},{.26f,0},{.3f,.025f},{.314f,.064f},{.31f,.1f},
        {.26f,.14f},{.265f,.19f},{.231f,.225f},{.192f,.25f},{.135f,.39f},{.115f,.51f},
        {.12f,.59f},{.18f,.625f},{.19f,.653f},{.17f,.68f},{.105f,.695f},{.1f,.74f},{0,.74f}})));
    auto pawn=[&](int i,int j,MaterialHandle mat) {
        Vec3f p={.83f*i,.008f,.83f*j};
        s.place(piece,mat,p,{1,1,1});
        s.sphere(p+Vec3f{0,.89f,0},.21f,mat);
        s.cylinder(p+Vec3f{0,.163f,0},.269f,.018f,gold);
    };
    pawn(-1,1,glaze); pawn(0,0,gold); pawn(1,-1,ivory); pawn(2,-2,glaze);
    pawn(-2,-2,ivory); pawn(2,0,dark);
    for(int i=0;i<21;++i)
        s.sphere({-4.f+.4f*i,1.24f+.28f*std::sin(i*.79f),-3.31f},.033f+.012f*(i%3),i%4?warm:cool);
    s.light({-2.8f,3.4f,2.4f},{0,.48f,0},2.1f,2.4f,500,{1,.84f,.62f});
    s.light({2.2f,3.9f,-2.5f},{0,.6f,0},.67f,2.8f,540,{.48f,.78f,1});
}
// Four CyNM networks on forms that show grazing light, curvature and folds.
void materials(Studio& s) {
    auto wall=s.surface({.075f,.078f,.09f},.62f);
    auto floor=s.surface({.13f,.125f,.12f},.33f);
    auto stand=s.surface({.7f,.67f,.61f},.4f);
    auto paint=s.network("car-paint",3,{.45f,.03f,.03f},.25f,.4f);
    auto velvet=s.network("velvet",4,{.2f,.02f,.05f},.9f);
    auto metal=s.network("brushed-metal",2,{.7f,.7f,.72f},.3f,1);
    auto cloth=s.network("woven-cloth",5,{.25f,.3f,.4f},.7f);
    s.room(floor,wall,{.1f,.105f,.12f});
    s.cylinder({.05f,0,-.95f},1.02f,.42f,stand);
    s.sphere({.05f,1.44f,-.95f},1.02f,paint);
    s.cylinder({-1.95f,0,-.15f},.8f,.2f,stand);
    auto vase=s.add(s.scene.addMesh(pottery("Material vase",{{0,0},{.36f,0},{.42f,.02f},{.52f,.14f},
        {.66f,.42f},{.7f,.72f},{.62f,1.02f},{.44f,1.28f},{.3f,1.5f},{.28f,1.68f},{.34f,1.84f},
        {.32f,1.86f},{.24f,1.7f},{.25f,1.5f},{.38f,1.26f},{.2f,.3f},{0,.3f}})));
    s.place(vase,metal,{-1.95f,.2f,-.15f},{1,1,1});
    s.cylinder({2.0f,0,-.05f},.84f,.14f,stand);
    s.ring({2.0f,.9f,-.05f},.5f,.27f,{.45f,.35f,1},cloth);
    s.sphere({-.62f,.62f,1.45f},.62f,velvet);
    s.sphere({.95f,.36f,1.6f},.36f,cloth);
    s.sphere({1.72f,.23f,1.5f},.23f,paint);
    s.sphere({.28f,.17f,2.05f},.17f,metal);
    s.softboxes();
}
} // namespace

Status loadSet(scene::Scene& scene, Set id) {
    if (id==Set::Showcase) return scene::populateNeuralShowcaseScene(scene);
    if (id==Set::Cornell) return scene::populateCornellBoxScene(scene);
    scene.clear();
    Studio s(scene);
    switch (id) {
        case Set::Jade: jade(s); break;
        case Set::Amber: amber(s); break;
        case Set::Porcelain: porcelain(s); break;
        case Set::Orbits: orbits(s); break;
        case Set::Focus: focus(s); break;
        case Set::Materials: materials(s); break;
        default: return Status::error(StatusCode::InvalidArgument, "Invalid studio scene");
    }
    return s.status;
}
} // namespace rayxel::app
