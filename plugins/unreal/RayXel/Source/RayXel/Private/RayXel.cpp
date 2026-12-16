#include "CoreMinimal.h"
#include "RayXelView.h"
#include "SRayXelPanel.h"
#include "Framework/Docking/TabManager.h"
#include "Widgets/Docking/SDockTab.h"
#include "ToolMenus.h"
#include "Editor.h"
#include "LevelEditorViewport.h"
#include "Engine/StaticMeshActor.h"
#include "Engine/DirectionalLight.h"
#include "AssetCompilingManager.h"
#include "HAL/IConsoleManager.h"
#include "Modules/ModuleManager.h"
#include "Misc/CommandLine.h"
#include "Misc/ScopeExit.h"

namespace RayXelEditor
{
static void Smoke()
{
    if (!FParse::Param(FCommandLine::Get(),TEXT("RayXelSmoke"))) return;
    ON_SCOPE_EXIT { FPlatformMisc::RequestExit(false); };
    UWorld* World=GEditor->GetEditorWorldContext().World();
    if (!World) return;
    auto* Cube=LoadObject<UStaticMesh>(nullptr,TEXT("/Engine/BasicShapes/Cube.Cube"));
    FAssetCompilingManager::Get().FinishAllCompilation();
    AStaticMeshActor* Actor=World->SpawnActor<AStaticMeshActor>();
    Actor->GetStaticMeshComponent()->SetStaticMesh(Cube);
    Actor->Tags.Add(TEXT("RayXelTest"));
    auto* Sun=World->SpawnActor<ADirectionalLight>();
    Sun->Tags.Add(TEXT("RayXelTest"));
    Sun->SetActorRotation(FRotator(-45,20,0));
    FView V;
    FOptions O;
    O.TestScene=true;
    O.Width=320; O.Height=180; O.Mode=0; O.Target=4; O.Denoise=false;
    const auto Fail=[&](){ UE_LOG(LogTemp,Error,TEXT("RayXel smoke failed %s"),*V.Error); };
    if (!V.Start(World,O)) { Fail(); return; }
    UE_LOG(LogTemp,Display,TEXT("RayXel %s"),*V.Summary);
    V.Request(FVector(-220,0,85),FRotator(-20,0,0),65,1);
    auto Wait=[&V]() {
        while (V.Poll()==1) FPlatformProcess::Sleep(.02f);
        return V.Error.IsEmpty() && V.Control->State==2;
    };
    if (!Wait()) { Fail(); return; }
    TArray<uint8> Copy(V.Pixels(),O.Width*O.Height*4);
    FFileHelper::SaveArrayToFile(Copy,*(FPaths::ProjectSavedDir()/TEXT("RayXelSmoke.rgba")));
    V.Request(FVector(-220,80,85),FRotator(-20,0,0),65,1);
    if (!Wait()) { Fail(); return; }
    if (!FMemory::Memcmp(Copy.GetData(),V.Pixels(),Copy.Num()))
    {
        V.Error=TEXT("Camera move did not change image");
        Fail(); return;
    }
    TArray<uint8> Sharp(V.Pixels(),Copy.Num());
    for (uint32 Lens : {1u,2u,3u,4u,0u}) {
        if (!V.Request(FVector(-220,80,85),FRotator(-20,0,0),65,1,Lens,Lens?.045f:0,Lens?.65f:0,Lens==4 ? 2u : 0u) ||
            !Wait() || V.Control->Frame!=(Lens==4 ? 1u : O.Target) ||
            (Lens>=3 && !FString(UTF8_TO_TCHAR(V.Control->Message)).Contains(TEXT("CyNDOF")))) { Fail(); return; }
        const bool Changed=FMemory::Memcmp(Sharp.GetData(),V.Pixels(),Sharp.Num())!=0;
        if (Changed!=(Lens!=0)) { V.Error=TEXT("DOF toggle mismatch"); Fail(); return; }
        UE_LOG(LogTemp,Display,TEXT("RayXel DOF mode %u passed"),Lens);
    }
    V.Save();
    if (!Wait()) { Fail(); return; }
    if (IFileManager::Get().FileSize(*(V.Job/TEXT("RayXel.exr")))<=0)
    { V.Error=TEXT("EXR missing"); Fail(); return; }
    UE_LOG(LogTemp,Display,TEXT("RayXel smoke passed on %s"),UTF8_TO_TCHAR(V.Control->Message));
}
class FPlugin final : public IModuleInterface
{
    IConsoleObject* Test = nullptr;
    TWeakPtr<SDockTab> Tab;
    TSharedRef<SDockTab> Spawn(const FSpawnTabArgs&)
    {
        auto NewTab = SNew(SDockTab).TabRole(ETabRole::NomadTab)[SNew(SRayXelPanel)];
        Tab=NewTab;
        return NewTab;
    }
    void RegisterMenu()
    {
        FToolMenuOwnerScoped Owner(this);
        auto* Menu=UToolMenus::Get()->ExtendMenu("LevelEditor.MainMenu.Window");
        Menu->FindOrAddSection("RayXel").AddMenuEntry("RayXelPreview",
            FText::FromString(TEXT("RayXel")),FText::FromString(TEXT("Open RayXel level preview")),FSlateIcon(),
            FUIAction(FExecuteAction::CreateLambda([](){
                FGlobalTabmanager::Get()->TryInvokeTab(FTabId("RayXelPreview"));
            })));
    }
public:
    void StartupModule() override
    {
        if (IsRunningCommandlet()) return;
        FGlobalTabmanager::Get()->RegisterNomadTabSpawner("RayXelPreview",FOnSpawnTab::CreateRaw(this,&FPlugin::Spawn))
            .SetDisplayName(FText::FromString(TEXT("RayXel"))).SetMenuType(ETabSpawnerMenuType::Hidden);
        UToolMenus::RegisterStartupCallback(FSimpleMulticastDelegate::FDelegate::CreateRaw(this,&FPlugin::RegisterMenu));
        if (FParse::Param(FCommandLine::Get(),TEXT("RayXelSmoke")))
            Test=IConsoleManager::Get().RegisterConsoleCommand(TEXT("RayXel.Smoke"),TEXT("Validate test scene"),
                FConsoleCommandDelegate::CreateStatic(&Smoke), ECVF_Default);
    }
    void ShutdownModule() override
    {
        if (IsRunningCommandlet()) return;
        UToolMenus::UnRegisterStartupCallback(this);
        UToolMenus::UnregisterOwner(this);
        if (auto Open=Tab.Pin()) Open->RequestCloseTab();
        FGlobalTabmanager::Get()->UnregisterNomadTabSpawner("RayXelPreview");
        if (Test) IConsoleManager::Get().UnregisterConsoleObject(Test);
    }
};
}
IMPLEMENT_MODULE(RayXelEditor::FPlugin, RayXel)
