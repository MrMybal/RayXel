// Compiled into RayXelLab only. Start from /Engine/Maps/Entry, without editing a user's level.
#include "Engine/RectLight.h"
#include "Components/RectLightComponent.h"
#include "SceneManagement.h"
#include "SceneViewExtension.h"

namespace RayXelStudio
{
static UMaterial* Finish(FLinearColor Color,float Roughness,float Metal=0)
{
    auto* Mat=NewObject<UMaterial>(GetTransientPackage(),NAME_None,RF_Transient);
    auto* Graph=Mat->GetEditorOnlyData();
    Graph->BaseColor.UseConstant=true;
    Graph->BaseColor.Constant=Color.ToFColorSRGB();
    Graph->Roughness.UseConstant=true;
    Graph->Roughness.Constant=Roughness;
    Graph->Metallic.UseConstant=true;
    Graph->Metallic.Constant=Metal;
    Mat->PostEditChange();
    return Mat;
}

static bool Build(UWorld* W)
{
    auto* Cube=LoadObject<UStaticMesh>(nullptr,TEXT("/Engine/BasicShapes/Cube.Cube"));
    auto* Ball=LoadObject<UStaticMesh>(nullptr,TEXT("/Engine/BasicShapes/Sphere.Sphere"));
    auto* Drum=LoadObject<UStaticMesh>(nullptr,TEXT("/Engine/BasicShapes/Cylinder.Cylinder"));
    if (!W || !Cube || !Ball || !Drum) return false;
    auto* Plaster=Finish({.65f,.59f,.51f},.84f);
    auto* Limestone=Finish({.59f,.52f,.42f},.38f);
    auto* Ivory=Finish({.82f,.79f,.70f},.25f);
    auto* Clay=Finish({.55f,.088f,.036f},.58f);
    auto* Copper=Finish({.91f,.42f,.18f},.21f,1);
    auto* Teal=Finish({.017f,.145f,.16f},.18f);
    auto* Ink=Finish({.024f,.041f,.055f},.32f);
    auto* Oak=Finish({.38f,.16f,.064f},.47f);
    auto* Chrome=Finish({.91f,.91f,.92f},.075f,1);
    FAssetCompilingManager::Get().FinishAllCompilation();
    auto Shape=[W](UStaticMesh* Mesh,UMaterial* M,FVector P,FVector Size,FRotator R=FRotator(0,0,0))
    {
        auto* A=W->SpawnActor<AStaticMeshActor>(P,R);
        auto* C=A->GetStaticMeshComponent();
        C->SetMobility(EComponentMobility::Movable);
        C->SetStaticMesh(Mesh);
        C->SetMaterial(0,M);
        A->SetActorScale3D(Size*.01);
    };
    // A real enclosure receives secondary rays. The ribbed wall and arch
    // leave the recess behind the central plinth in indirect light.
    Shape(Cube,Limestone,{0,0,-6},{1100,600,12});
    Shape(Cube,Plaster,{185,0,155},{10,600,310});
    Shape(Cube,Plaster,{0,0,314},{1100,600,8});
    Shape(Cube,Plaster,{0,-304,155},{1100,8,310});
    Shape(Cube,Ink,{0,304,155},{1100,8,310});
    Shape(Cube,Ink,{-503,0,155},{6,600,310});
    Shape(Cube,Ink,{173,171,150},{8,250,300});
    for (int I=0;I<32;++I) Shape(Cube,Oak,{164,50.+I*7,150},{10,3.8,300});
    Shape(Cube,Plaster,{125,-179,125},{84,114,250});
    Shape(Cube,Plaster,{95,-141,125},{30,50,250});
    // A terracotta vault built from individual voussoirs.
    constexpr double Radius=65., Rise=84., Axis=-28.;
    Shape(Cube,Clay,{66,Axis-Radius,Rise/2},{42,28,Rise});
    Shape(Cube,Clay,{66,Axis+Radius,Rise/2},{42,28,Rise});
    for(int I=0;I<48;++I)
    {
        const double A=UE_DOUBLE_PI*(I+.5)/48.;
        Shape(Cube,Clay,{66,Axis+Radius*FMath::Cos(A),Rise+Radius*FMath::Sin(A)},
              {42,28,5.22},FRotator(0,0,-FMath::RadiansToDegrees(A)));
    }
    Shape(Drum,Ivory,{6,-34,18},{96,96,36});
    Shape(Drum,Copper,{6,-34,37},{95,95,2});
    Shape(Drum,Ivory,{6,-34,40},{96,96,4});
    Shape(Ball,Teal,{6,-34,80},{76,76,76});
    Shape(Cube,Ink,{24,81,35},{67,67,70},FRotator(0,20,0));
    Shape(Ball,Chrome,{24,81,99},{58,58,58});
    Shape(Ball,Copper,{-59,31,24},{48,48,48});
    Shape(Ball,Ivory,{-77,-67,12},{24,24,24});
    auto Source=[W](FVector P,FVector Aim,float Width,float Height,float Lumens,FLinearColor Color)
    {
        auto* A=W->SpawnActor<ARectLight>(P,(Aim-P).Rotation());
        auto* C=A->FindComponentByClass<URectLightComponent>();
        C->SetMobility(EComponentMobility::Movable);
        C->SetIntensityUnits(ELightUnits::Lumens);
        C->SetSourceWidth(Width); C->SetSourceHeight(Height);
        C->SetAttenuationRadius(2000.f);
        C->SetLightColor(Color);
        C->SetIntensity(Lumens);
    };
    Source({-122,-181,216},{5,-10,44},109,135,2800,{1,.87f,.73f});
    Source({32,167,196},{0,0,55},44,112,950,{.74f,.85f,1});
    W->SendAllEndOfFrameUpdates();
    FlushRenderingCommands();
    return true;
}

static bool Courtyard(UWorld* W);
static void Start()
{
    const bool Test=FParse::Param(FCommandLine::Get(),TEXT("RayXelStudioTest"));
    if (!Test && !FParse::Param(FCommandLine::Get(),TEXT("RayXelStudioOpen"))) return;
    const bool Court=FParse::Param(FCommandLine::Get(),TEXT("RayXelCourtyard"));
    if (!(Court ? Courtyard:Build)(GEditor->GetEditorWorldContext().World()))
    {
        UE_LOG(LogTemp,Error,TEXT("RayXel studio setup failed"));
        if (Test) FPlatformMisc::RequestExit(false);
        return;
    }
    auto Tab=FGlobalTabmanager::Get()->TryInvokeTab(FTabId("RayXelPreview"));
    TSharedPtr<FReference,ESPMode::ThreadSafe> Reference;
    if (Test) Reference=FSceneViewExtensions::NewExtension<FReference>();
    const double Started=FPlatformTime::Seconds();
    FTSTicker::GetCoreTicker().AddTicker(FTickerDelegate::CreateLambda([Tab,Test,Court,Started,Reference,Stage=0,At=0.,Last=0u](float) mutable {
        const double T=FPlatformTime::Seconds()-Started;
        auto* V=GCurrentLevelEditingViewportClient;
        if (T>210 || !Tab)
        {
            UE_LOG(LogTemp,Error,TEXT("RayXel studio timeout at stage %d"),Stage);
            if (Test) FPlatformMisc::RequestExit(false);
            return false;
        }
        if (!V || !V->Viewport) return true;
        TSharedPtr<SButton> Action;
        auto Text=ReadPanel(Tab->GetContent(),Action);
        if (!Stage)
        {
            V->SetGameView(true);
            V->SetRealtime(true);
            V->ViewFOV=Court ? 69.f:43.f;
            const FVector Camera=Court ? FVector(-645,-144,178):FVector(-409,-46,139);
            V->SetViewLocation(Camera);
            V->SetViewRotation(((Court ? FVector(3,0,155):FVector(5,0,72))-Camera).Rotation());
            V->ExposureSettings.bFixed=true;
            V->ExposureSettings.FixedEV100=Court ? 2.f:5.f;
            V->Invalidate(false,false);
            if (!Test) return false;
            V->SetViewMode(VMI_PathTracing);
            Stage=1;
        }
        if (Stage==1)
        {
            V->Invalidate(false,false);
            const uint32 Spp=Samples(V);
            if (Last!=Spp) UE_LOG(LogTemp,Display,TEXT("RayXel native PT %u spp"),Spp);
            Last=Spp;
            if (Spp>=64 && V->GetViewMode()==VMI_PathTracing && Action)
            {
                if (Capture(V->Viewport,Court ? TEXT("CourtyardUnreal.png"):TEXT("StudioUnreal.png"))<=1) return true;
                Reference.Reset();
                Action->SimulateClick();
                Stage=2;
                At=T;
            }
        }
        else if (Stage==2 && T-At>.8 && Text.Contains(TEXT("64 / 64 spp")) && Text.Contains(TEXT("Wavefront PT")))
        {
            const float Mean=Capture(V->Viewport,Court ? TEXT("CourtyardRayXel.png"):TEXT("StudioRayXel.png"));
            UE_LOG(LogTemp,Display,TEXT("RayXel studio mean %.3f"),Mean);
            if (Mean>1 && StopRender(Tab->GetContent())) { Stage=3; At=T; }
        }
        else if (Stage==3 && T-At>.5 && V->GetViewMode()==VMI_PathTracing)
        {
            UE_LOG(LogTemp,Display,TEXT("RayXel studio passed"));
            FPlatformMisc::RequestExit(false);
            return false;
        }
        return true;
    }),.15f);
}
static FAutoConsoleCommand Open(TEXT("RayXel.Studio"),TEXT("RayXelLab studio"),FConsoleCommandDelegate::CreateStatic(&Start));
}
