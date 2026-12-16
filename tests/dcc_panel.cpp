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
static bool AdvanceLens(const TSharedRef<SWidget>& W)
{
    auto* Kids=W->GetChildren();
    if (!Kids) return false;
    if (W->GetType()==FName("STextComboBox") && Kids->Num())
    {
        TSharedPtr<SButton> Unused;
        if (ReadPanel(W,Unused).Contains(TEXT("DOF")))
        {
            auto Combo=Kids->GetChildAt(0);
            FKeyEvent Key(EKeys::Down,FModifierKeysState(),0,false,0,0);
            return Combo->OnKeyDown(Combo->GetCachedGeometry(),Key).IsEventHandled();
        }
    }
    for (int32 I=0;I<Kids->Num();++I)
        if (AdvanceLens(Kids->GetChildAt(I))) return true;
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
    auto Tab=FGlobalTabmanager::Get()->TryInvokeTab(FTabId("RayXelPreview"));
    if (!Tab) {UE_LOG(LogTemp,Error,TEXT("RayXel tab missing")); FPlatformMisc::RequestExit(false); return;}
    const double Start=FPlatformTime::Seconds();
    FTSTicker::GetCoreTicker().AddTicker(FTickerDelegate::CreateLambda([Tab,Start,Stage=0](float) mutable {
        double Elapsed=FPlatformTime::Seconds()-Start;
        TSharedPtr<SButton> Action;
        auto Text=ReadPanel(Tab->GetContent(),Action);
        if (Stage==0 && Action && GCurrentLevelEditingViewportClient && Text.Contains(TEXT("DOF off")))
        {
            GCurrentLevelEditingViewportClient->SetViewLocation(FVector(-220,0,85));
            GCurrentLevelEditingViewportClient->SetViewRotation(FRotator(-20,0,0));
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
        Ready=Ready && Stage==2 && Text.Contains(TEXT("Realtime DOF"));
        if (Ready || Elapsed>60)
        {
            UE_LOG(LogTemp,Display,TEXT("RayXel UI %s | Stage=%d | %s"),Ready?TEXT("passed"):TEXT("timeout"),Stage,*Text);
            FPlatformMisc::RequestExit(false);
            return false;
        }
        return true;
    }),.2f);
}
static FAutoConsoleCommand PanelCheck(TEXT("RayXel.TestPanel"),TEXT("RayXelLab only"),FConsoleCommandDelegate::CreateStatic(&TestPanel));
