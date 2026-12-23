// Optional smoke test compiled into RayXelLab only. It never ships with the plugin.
#include "CoreMinimal.h"
#include "Modules/ModuleManager.h"
#include "HAL/IConsoleManager.h"
#include "Containers/Ticker.h"
#include "Framework/Docking/TabManager.h"
#include "Widgets/Docking/SDockTab.h"
#include "Widgets/Input/SButton.h"
#include "InputCoreTypes.h"
#include "Widgets/Text/STextBlock.h"
#include "Editor.h"
#include "LevelEditorViewport.h"
#include "Engine/StaticMeshActor.h"
#include "AssetCompilingManager.h"
#include "SEditorViewport.h"
#include "ToolMenus.h"
#include "ViewportToolbar/UnrealEdViewportToolbarContext.h"
#include "Widgets/Input/SSpinBox.h"
#include "ImageUtils.h"
#include "Misc/FileHelper.h"
#include "Materials/Material.h"
#include "Materials/MaterialExpressionConstant3Vector.h"
#include "Materials/MaterialExpressionMultiply.h"
#include "Components/SkyAtmosphereComponent.h"
#include "Components/DirectionalLightComponent.h"
#include "Engine/DirectionalLight.h"
#include "Landscape.h"
#include "EngineUtils.h"
#include "Components/VolumetricCloudComponent.h"
#include "Components/PoseableMeshComponent.h"
#include "Engine/SkeletalMesh.h"
#include "NiagaraSystem.h"
#include "NiagaraComponent.h"
#include "LandscapeProxy.h"
#include "RenderingThread.h"
#include "SceneManagement.h"
#include "SceneViewExtension.h"

namespace RayXelStudio
{
// Both test cameras are static. Give its reference the offline accumulation policy
// used by MRQ so editor updates cannot reset the counter between samples.
struct FReference final : FSceneViewExtensionBase
{
    explicit FReference(const FAutoRegister& Init) : FSceneViewExtensionBase(Init) {}
    void SetupViewFamily(FSceneViewFamily&) override {}
    void BeginRenderViewFamily(FSceneViewFamily&) override {}
    void SetupView(FSceneViewFamily& Family,FSceneView& View) override
    {
        if (View.bIsSceneCapture || !Family.EngineShowFlags.PathTracing || Family.EngineShowFlags.HitProxies) return;
        View.bIsOfflineRender=true;
        View.FinalPostProcessSettings.PathTracingSamplesPerPixel=64;
        View.FinalPostProcessSettings.PathTracingMaxBounces=6;
    }
};

static uint32 Samples(FLevelEditorViewportClient* V)
{
    uint32 Spp=0;
    if (auto* S=V->ViewState.GetReference())
    {
        ENQUEUE_RENDER_COMMAND(RayXelReadSpp)([S,&Spp](FRHICommandListImmediate&){ Spp=S->GetPathTracingSampleIndex(); });
        FlushRenderingCommands();
    }
    return Spp;
}
}

IMPLEMENT_PRIMARY_GAME_MODULE(FDefaultGameModuleImpl, RayXelLab, "RayXelLab");

static FString ReadPanel(const TSharedRef<SWidget>& W, TSharedPtr<SButton>& Button)
{
    if (W->GetType()==FName("STextBlock")) return StaticCastSharedRef<STextBlock>(W)->GetText().ToString();
    FString Text;
    if (FChildren* Kids=W->GetChildren())
        for (int32 I=0; I<Kids->Num(); ++I)
            Text+=ReadPanel(Kids->GetChildAt(I),Button)+TEXT(" ");
    if (W->GetType()==FName("SButton") && Text.Contains(TEXT("Render / Sync level")))
        Button=StaticCastSharedRef<SButton>(W);
    return Text;
}

// Select the next real menu entry through keyboard navigation.
static bool AdvanceLens(const TSharedRef<SWidget>& W,bool Reverse=false)
{
    auto* Kids=W->GetChildren();
    if (!Kids) return false;
    if (W->GetType()==FName("STextComboBox") && Kids->Num())
    {
        TSharedPtr<SButton> Unused;
        if (ReadPanel(W,Unused).Contains(TEXT("DOF")))
        {
            auto Combo=Kids->GetChildAt(0);
            FKeyEvent Key(Reverse ? EKeys::Up:EKeys::Down,FModifierKeysState(),0,false,0,0);
            return Combo->OnKeyDown(Combo->GetCachedGeometry(),Key).IsEventHandled();
        }
    }
    for (int32 I=0;I<Kids->Num();++I)
        if (AdvanceLens(Kids->GetChildAt(I),Reverse)) return true;
    return false;
}

// Sample the Open World grid at projected metre lines and just beside them.
// The foreground excludes the props, horizon, axis widget and status text.
static double GridContrast(const TArray<FColor>& Pixels,FIntPoint Size)
{
    double Lines=0,Adjacent=0;
    int32 NL=0,NA=0;
    const auto Camera=FRotator(-15,-22,0).Quaternion();
    const double Focal=Size.X*.5;
    for (int32 Y=int32(Size.Y*.76);Y<int32(Size.Y*.94);++Y)
        for (int32 X=int32(Size.X*.08);X<int32(Size.X*.91);++X)
        {
            const FVector Ray=Camera.RotateVector(FVector(Focal,X+.5-Size.X*.5,Size.Y*.5-Y-.5));
            const FVector P=FVector(-235,95,118)-Ray*(118./Ray.Z);
            const double D=FMath::Min(FMath::Abs(P.X-FMath::GridSnap(P.X,100.)),FMath::Abs(P.Y-FMath::GridSnap(P.Y,100.)));
            const FColor C=Pixels[Y*Size.X+X];
            const double L=.299*C.R+.587*C.G+.114*C.B;
            if (D<.62) { Lines+=L; ++NL; }
            if (D>2.5 && D<5) { Adjacent+=L; ++NA; }
        }
    return NL && NA ? Adjacent/NA-Lines/NL : 0.;
}

// Read the actual editor viewport, not the plugin's display texture.
static float Capture(FViewport* Viewport,const TCHAR* File)
{
    TArray<FColor> Pixels;
    const FIntPoint Size=Viewport->GetSizeXY();
    if (!Viewport->ReadPixels(Pixels) || !Pixels.Num() || Pixels.Num()!=Size.X*Size.Y) return -1;
    // Sample small patches, away from silhouettes, to reject a washed-out
    // red face, an internally reflecting back face and a white pool on the floor.
    auto Patch=[&](double X,double Y) {
        FVector Sum=FVector::ZeroVector;
        const int32 Radius=FMath::Max(1,Size.X/160);
        int32 Count=0;
        for(int32 J=-Radius;J<=Radius;++J)
            for(int32 I=-Radius;I<=Radius;++I)
            {
                const FColor C=Pixels[FMath::Clamp(int32(Y*Size.Y)+J,0,Size.Y-1)*Size.X+
                    FMath::Clamp(int32(X*Size.X)+I,0,Size.X-1)];
                Sum+=FVector(C.R,C.G,C.B);
                ++Count;
            }
        return Sum/double(Count);
    };
    static double NativeGrid=0;
    if (FCString::Strcmp(File,TEXT("RayXelNative.png"))==0) NativeGrid=GridContrast(Pixels,Size);
    if (FCString::Strcmp(File,TEXT("RayXelViewport.png"))==0)
    {
        const double Grid=GridContrast(Pixels,Size);
        UE_LOG(LogTemp,Display,TEXT("RayXel ground line contrast UE %.2f RayXel %.2f"),NativeGrid,Grid);
        if (NativeGrid>10 && Grid<NativeGrid*.30) return -1;
        const FColor Center=Pixels[(Size.Y/2)*Size.X+Size.X/2];
        UE_LOG(LogTemp,Display,TEXT("RayXel baked center RGB %d %d %d"),Center.R,Center.G,Center.B);
        const FVector Front=Patch(.5,.46),Side=Patch(.591,.5),Floor=Patch(.22,.82),Foot=Patch(.411,.748);
        UE_LOG(LogTemp,Display,TEXT("RayXel material patches front %s side %s floor %s foot %s"),
               *Front.ToString(),*Side.ToString(),*Floor.ToString(),*Foot.ToString());
        if (Front.X<Front.Y+85 || Front.X<Front.Z+110 || Side.X>Front.X*.72 ||
            Side.Y>80 || Side.Z>80 || Foot.Y>Floor.Y+24 || Foot.Z>Floor.Z+24) return -1;
    }
    double Mean=0;
    for (auto& P:Pixels) { Mean+=(P.R+P.G+P.B)/3.; P.A=255; }
    TArray64<uint8> Png;
    FImageUtils::PNGCompressImageArray(Size.X,Size.Y,Pixels,Png);
    FFileHelper::SaveArrayToFile(Png,*(FPaths::ProjectSavedDir()/File));
    return float(Mean/Pixels.Num());
}

static bool SetExposure(const TSharedRef<SWidget>& W,bool& Found)
{
    if (W->GetType()==FName("STextBlock") &&
        StaticCastSharedRef<STextBlock>(W)->GetText().ToString()==TEXT("Exposure multiplier")) Found=true;
    if (Found && W->GetTypeAsString().StartsWith(TEXT("SSpinBox")))
    {
        StaticCastSharedRef<SSpinBox<float>>(W)->SetValue(.001f);
        return true;
    }
    if (FChildren* Kids=W->GetChildren())
        for (int32 I=0;I<Kids->Num();++I)
            if (SetExposure(Kids->GetChildAt(I),Found)) return true;
    return false;
}

static void AddIntegrationScene(UWorld* World,AStaticMeshActor* Actor)
{
    // All assets are transient, in the RayXelLab test world only.
    auto* Mat=NewObject<UMaterial>(GetTransientPackage(),NAME_None,RF_Transient);
    auto* Red=NewObject<UMaterialExpressionConstant3Vector>(Mat);
    Red->Constant=FLinearColor(.95f,.032f,.009f);
    auto* Multiply=NewObject<UMaterialExpressionMultiply>(Mat);
    Multiply->ConstB=.65f;
    Multiply->A.Connect(0,Red);
    Mat->GetExpressionCollection().AddExpression(Red);
    Mat->GetExpressionCollection().AddExpression(Multiply);
    Mat->GetEditorOnlyData()->BaseColor.Connect(0,Multiply);
    Mat->PostEditChange();
    Actor->GetStaticMeshComponent()->SetMaterial(0,Mat);

    TActorIterator<ADirectionalLight> Suns(World);
    auto* Sun=Suns ? *Suns:World->SpawnActor<ADirectionalLight>();
    auto* Light=Sun->FindComponentByClass<UDirectionalLightComponent>();
    Light->SetAtmosphereSunLight(true);
    Light->SetIntensity(4.f);
    Sun->SetActorRotation(FRotator(-32,35,0));
    if (!TActorIterator<ASkyAtmosphere>(World)) World->SpawnActor<ASkyAtmosphere>();

    if (!TActorIterator<AVolumetricCloud>(World)) World->SpawnActor<AVolumetricCloud>();
    auto* Glass=NewObject<UMaterial>(GetTransientPackage(),NAME_None,RF_Transient);
    Glass->BlendMode=BLEND_Translucent;
    auto* Input=Glass->GetEditorOnlyData();
    Input->BaseColor.UseConstant=true;
    Input->BaseColor.Constant=FColor(85,201,245);
    Input->Opacity.UseConstant=true;
    Input->Opacity.Constant=.18f;
    Input->Roughness.UseConstant=true;
    Input->Roughness.Constant=.06f;
    Glass->PostEditChange();
    auto* Pane=World->SpawnActor<AStaticMeshActor>();
    Pane->GetStaticMeshComponent()->SetStaticMesh(Actor->GetStaticMeshComponent()->GetStaticMesh());
    Pane->GetStaticMeshComponent()->SetMaterial(0,Glass);
    Pane->SetActorLocation(FVector(10,125,44));
    Pane->SetActorScale3D(FVector(.3,.74,.94));

    auto* Shape=LoadObject<USkeletalMesh>(nullptr,TEXT("/Engine/EngineMeshes/SkeletalCube.SkeletalCube"));
    auto* Pose=NewObject<UPoseableMeshComponent>(Actor);
    Actor->AddInstanceComponent(Pose);
    Pose->SetSkinnedAssetAndUpdate(Shape);
    Pose->RegisterComponent();
    Pose->SetWorldLocation(FVector(0,-120,48));
    Pose->RefreshBoneTransforms();
    const float Radius=Pose->Bounds.SphereRadius;
    if (Radius>0) Pose->SetWorldScale3D(FVector(48.f/Radius));

    auto* System=LoadObject<UNiagaraSystem>(nullptr,TEXT("/Niagara/DefaultAssets/Templates/Systems/RadialBurst.RadialBurst"));
    auto* FX=NewObject<UNiagaraComponent>(Actor);
    Actor->AddInstanceComponent(FX);
    if (System) System->WaitForCompilationComplete(true,false);
    FX->SetForceSolo(true);
    FX->SetAsset(System);
    FX->RegisterComponent();
    FX->SetWorldLocation(FVector(0,-65,135));
    FAssetCompilingManager::Get().FinishAllCompilation();
    FX->Activate(true);
    FX->AdvanceSimulation(5,1.f/60.f);
    FX->SetComponentTickEnabled(false);
    UE_LOG(LogTemp,Display,TEXT("RayXel Niagara active=%d ready=%d complete=%d"),int(FX->IsActive()),
        int(System && System->IsReadyToRun()),int(FX->IsComplete()));

    // The Open World template already has a Landscape. Never lay another
    // surface across it. Keep the synthetic patch only for empty test maps.
    if (!TActorIterator<ALandscapeProxy>(World))
    {
        auto* Land=World->SpawnActor<ALandscape>(FVector(-620,-620,-52),FRotator::ZeroRotator);
        Land->SetActorRelativeScale3D(FVector(40,40,30));
        TMap<FGuid,TArray<uint16>> Heights;
        auto& H=Heights.Add(FGuid());
        for (int Y=0;Y<32;++Y)
            for (int X=0;X<32;++X)
                H.Add(uint16(32768+FMath::Max(0,X-18)*FMath::Max(0,X-18)*3));
        TMap<FGuid,TArray<FLandscapeImportLayerInfo>> Layers;
        Layers.Add(FGuid());
        Land->Import(FGuid::NewGuid(),0,0,31,31,1,31,Heights,TEXT(""),Layers,
            ELandscapeImportAlphamapType::Additive,TArrayView<const FLandscapeLayer>());
    }
    FAssetCompilingManager::Get().FinishAllCompilation();
    World->SendAllEndOfFrameUpdates();
    FlushRenderingCommands();
}

static bool StopRender(const TSharedRef<SWidget>& W)
{
    if (W->GetType()==FName("SButton"))
    {
        TSharedPtr<SButton> Unused;
        if (ReadPanel(W,Unused).TrimStartAndEnd()==TEXT("Stop"))
        {
            StaticCastSharedRef<SButton>(W)->SimulateClick();
            return true;
        }
    }
    if (auto* Kids=W->GetChildren())
        for(int I=0;I<Kids->Num();++I)
            if (StopRender(Kids->GetChildAt(I))) return true;
    return false;
}

static void TestPanel()
{
    if (!FParse::Param(FCommandLine::Get(),TEXT("RayXelPanelTest"))) return;
    auto* World=GEditor->GetEditorWorldContext().World();
    auto* Mesh=LoadObject<UStaticMesh>(nullptr,TEXT("/Engine/BasicShapes/Cube.Cube"));
    FAssetCompilingManager::Get().FinishAllCompilation();
    auto* Actor=World->SpawnActor<AStaticMeshActor>();
    Actor->GetStaticMeshComponent()->SetStaticMesh(Mesh);
    Actor->SetActorLocation(FVector(0,0,50));
    Actor->GetStaticMeshComponent()->SetMobility(EComponentMobility::Movable);
    AddIntegrationScene(World,Actor);
    auto Tab=FGlobalTabmanager::Get()->TryInvokeTab(FTabId("RayXelPreview"));
    if (!Tab) {UE_LOG(LogTemp,Error,TEXT("RayXel tab missing")); FPlatformMisc::RequestExit(false); return;}
    const double Start=FPlatformTime::Seconds();
    TSharedPtr<RayXelStudio::FReference,ESPMode::ThreadSafe> Reference;
    FTSTicker::GetCoreTicker().AddTicker(FTickerDelegate::CreateLambda([Tab,Actor,Start,Reference,Stage=0,Mean=0.f,ChangedAt=0.](float) mutable {
        double Elapsed=FPlatformTime::Seconds()-Start;
        TSharedPtr<SButton> Action;
        auto Text=ReadPanel(Tab->GetContent(),Action);
        if (Stage==0 && Action && GCurrentLevelEditingViewportClient && Text.Contains(TEXT("DOF off")))
        {
            auto* Context=NewObject<UUnrealEdViewportToolbarContext>();
            Context->Viewport=GCurrentLevelEditingViewportClient->GetEditorViewportWidget();
            auto* Menu=UToolMenus::Get()->GenerateMenu("LevelEditor.LevelViewportToolbar.View",FToolMenuContext(Context));
            auto* Section=Menu ? Menu->FindSection("RayXel") : nullptr;
            if (!Section || !Section->FindEntry("RayXelViewport"))
            {
                UE_LOG(LogTemp,Error,TEXT("RayXel missing from View Modes"));
                FPlatformMisc::RequestExit(false);
                return false;
            }
            GCurrentLevelEditingViewportClient->ViewFOV=90.f;
            GCurrentLevelEditingViewportClient->SetViewLocation(FVector(-235,95,118));
            GCurrentLevelEditingViewportClient->SetViewRotation(FRotator(-15,-22,0));
            GCurrentLevelEditingViewportClient->Invalidate(false,false);
            Stage=11;
            ChangedAt=Elapsed;
        }
        if (Stage==11 && Elapsed>ChangedAt+1.5 && Action)
        {
            if (Capture(GCurrentLevelEditingViewportClient->Viewport,TEXT("RayXelNative.png"))<=0)
            {
                UE_LOG(LogTemp,Error,TEXT("RayXel native reference unavailable"));
                FPlatformMisc::RequestExit(false);
                return false;
            }
            if (FParse::Param(FCommandLine::Get(),TEXT("RayXelOutdoorPT")))
            {
                Reference=FSceneViewExtensions::NewExtension<RayXelStudio::FReference>();
                GCurrentLevelEditingViewportClient->SetViewMode(VMI_PathTracing);
                Stage=13;
                return true;
            }
            Stage=14;
        }
        if (Stage==13)
        {
            auto* V=GCurrentLevelEditingViewportClient;
            V->Invalidate(false,false);
            if (RayXelStudio::Samples(V)>=64 && V->GetViewMode()==VMI_PathTracing)
            {
                if (Capture(V->Viewport,TEXT("RayXelOutdoorPT.png"))<=1) return true;
                UE_LOG(LogTemp,Display,TEXT("RayXel Outdoor native PT 64 spp"));
                Reference.Reset();
                Stage=14;
            }
        }
        if (Stage==14 && Action)
        {
            if (AdvanceLens(Tab->GetContent())) {
                Action->SimulateClick();
                Stage=1;
            }
        }
        bool Ready=Text.Contains(TEXT("ms/step")) && Text.Contains(TEXT("FPS"));
        if (Ready && Stage==1 && Text.Contains(TEXT("Physical DOF")) && Action) {
            UE_LOG(LogTemp,Display,TEXT("Physical DOF panel rendered"));
            if (AdvanceLens(Tab->GetContent())) {
                Action->SimulateClick();
                Stage=2;
            }
        }
        if (Ready && Stage==2 && Text.Contains(TEXT("Realtime DOF")) && Text.Contains(TEXT("64 / 64")))
        {
            // Exercise both lens modes, then restore the pinhole projection
            // of the native reference on the same worker and camera.
            if (AdvanceLens(Tab->GetContent(),true) && AdvanceLens(Tab->GetContent(),true))
            {
                Stage=12;
                ChangedAt=Elapsed;
            }
        }
        if (Stage==12 && Elapsed>ChangedAt+1.5 && Text.Contains(TEXT("DOF off")) && Text.Contains(TEXT("64 / 64")))
        {
            Mean=Capture(GCurrentLevelEditingViewportClient->Viewport,TEXT("RayXelViewport.png"));
            auto* V=GCurrentLevelEditingViewportClient->Viewport;
            const auto XY=V->GetSizeXY();
            const bool Picked=V->GetHitProxy(XY.X/2,XY.Y/2)!=nullptr;
            const bool Exported=Text.Contains(TEXT("2 baked")) && Text.Contains(TEXT(" terrain (")) && !Text.Contains(TEXT("terrain (0 textured)")) &&
                Text.Contains(TEXT("HDR sky")) && Text.Contains(TEXT("1 translucent")) &&
                Text.Contains(TEXT("1 skinned")) && !Text.Contains(TEXT("/   0 particles")) &&
                Text.Contains(TEXT("1 cloud layers"));
            UE_LOG(LogTemp,Display,TEXT("RayXel pick=%d export=%d"),int(Picked),int(Exported));
            if (Mean<0 || !Picked || !Exported)
            {
                UE_LOG(LogTemp,Error,TEXT("RayXel integration failed %s"),*Text);
                FPlatformMisc::RequestExit(false);
                return false;
            }
            Actor->SetActorLocation(FVector(0,0,168));
            GEngine->BroadcastOnActorMoved(Actor);
            Stage=6;
            ChangedAt=Elapsed;
        }
        if (Stage==6 && Elapsed>ChangedAt+1.5 && Text.Contains(TEXT("64 / 64")))
        {
            Capture(GCurrentLevelEditingViewportClient->Viewport,TEXT("RayXelMoved.png"));
            auto* Pose=Actor->FindComponentByClass<UPoseableMeshComponent>();
            Pose->SetBoneLocationByName(Pose->GetBoneName(0),FVector(0,0,36),EBoneSpaces::ComponentSpace);
            Pose->RefreshBoneTransforms();
            Stage=7;
            ChangedAt=Elapsed;
        }
        if (Stage==7 && Elapsed>ChangedAt+1.5 && Text.Contains(TEXT("64 / 64")))
        {
            auto* FX=Actor->FindComponentByClass<UNiagaraComponent>();
            FX->AdvanceSimulation(3,1.f/60.f);
            FX->SetComponentTickEnabled(false);
            Stage=8;
            ChangedAt=Elapsed;
        }
        if (Stage==8 && Elapsed>ChangedAt+1.5 && Text.Contains(TEXT("64 / 64")))
        {
            Capture(GCurrentLevelEditingViewportClient->Viewport,TEXT("RayXelAnimated.png"));
            Actor->GetStaticMeshComponent()->SetMaterial(0,nullptr);
            GEngine->BroadcastOnActorMoved(Actor);
            Stage=9;
            ChangedAt=Elapsed;
        }
        if (Stage==9 && Elapsed>ChangedAt+1.5 && Text.Contains(TEXT("64 / 64")))
        {
            auto* Sun=*TActorIterator<ADirectionalLight>(Actor->GetWorld());
            Sun->SetActorRotation(FRotator(-45,20,0));
            GEngine->BroadcastOnActorMoved(Sun);
            Stage=10;
            ChangedAt=Elapsed;
        }
        if (Stage==10 && Elapsed>ChangedAt+1.5 && Text.Contains(TEXT("64 / 64")))
        {
            bool Found=false;
            if (Mean>2 && SetExposure(Tab->GetContent(),Found))
            {
                Stage=3;
                ChangedAt=Elapsed;
            }
        }
        if (Stage==3 && Elapsed>ChangedAt+1.)
        {
            float Dark=Capture(GCurrentLevelEditingViewportClient->Viewport,TEXT("RayXelDark.png"));
            UE_LOG(LogTemp,Display,TEXT("RayXel viewport mean %.2f -> %.2f"),Mean,Dark);
            if (Dark>=0 && Dark<Mean*.75f && StopRender(Tab->GetContent())) Stage=4;
            ChangedAt=Elapsed;
        }
        if (Stage==4 && Elapsed>ChangedAt+1.)
        {
            float Restored=Capture(GCurrentLevelEditingViewportClient->Viewport,TEXT("RayXelRestored.png"));
            UE_LOG(LogTemp,Display,TEXT("RayXel restored viewport mean %.2f"),Restored);
            if (Restored>2) Stage=5;
        }
        Ready=Stage==5;
        if (Ready || Elapsed>210)
        {
            UE_LOG(LogTemp,Display,TEXT("RayXel UI %s | Stage=%d | %s"),Ready?TEXT("passed"):TEXT("timeout"),Stage,*Text);
            FPlatformMisc::RequestExit(false);
            return false;
        }
        return true;
    }),.2f);
}
static FAutoConsoleCommand PanelCheck(TEXT("RayXel.TestPanel"),TEXT("RayXelLab only"),FConsoleCommandDelegate::CreateStatic(&TestPanel));
