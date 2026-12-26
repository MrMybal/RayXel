#pragma once

#include "RayXelView.h"
#include "RayXelViewport.h"
#include "SceneManagement.h"
#include "RenderingThread.h"
#include "CineCameraComponent.h"
#include "Engine/Texture2D.h"
#include "UObject/StrongObjectPtr.h"
#include "SLevelViewport.h"
#include "Widgets/Layout/SBorder.h"
#include "Widgets/Text/STextBlock.h"
#include "Framework/Notifications/NotificationManager.h"
#include "Widgets/Notifications/SNotificationList.h"

namespace RayXelEditor
{
// Owned by the editor module. Closing the settings tab must not disable the renderer.
class FSession : public TSharedFromThis<FSession>
{
    TWeakPtr<FLevelEditorViewportClient> Client;
    TWeakObjectPtr<UWorld> World;
    TSharedPtr<FViewportOutput,ESPMode::ThreadSafe> Output;
    TSharedPtr<SWidget> Badge;
    TWeakPtr<SLevelViewport> BadgeHost;
    TStrongObjectPtr<UTexture2D> Preview;
    FOptions Active;
    float ViewExposure=1.f;
    EViewModeIndex PreviousMode=VMI_Lit;
    double Start=0, SyncAt=0, WaitStart=0;
    FSceneEdits Edits;
    double NextEdit=0,NextPose=0,NextFX=0;
    int32 Presents=0;
    bool bPending=false, bStartPreview=false;

    void Fail(const FString& Reason)
    {
        Status=Reason;
        Stop();
        UE_LOG(LogTemp,Warning,TEXT("RayXel: %s"),*Status);
        FNotificationInfo Info(FText::FromString(TEXT("RayXel: ")+Status));
        Info.ExpireDuration=6;
        FSlateNotificationManager::Get().AddNotification(Info);
    }

    void StartWorker()
    {
        bPending=bSave=bSaving=false;
        SyncAt=0;
        Meter.Reset();
        Edits=FSceneEdits();
        NextEdit=NextPose=NextFX=0;
        if (Output)
        {
            const auto Size=Output->Size;
            // The worker has a one-dimensional dispatch limit of 65535 * 128 pixels.
            const double Scale=FMath::Min(1.,FMath::Sqrt(8294400./(double(Size.X)*Size.Y)));
            Active.Width=FMath::Max(1,FMath::FloorToInt(Size.X*Scale));
            Active.Height=FMath::Max(1,FMath::FloorToInt(Size.Y*Scale));
        }
        auto V=Client.Pin();
        if (!V) { Stop(); return; }
        Status=TEXT("Preparing terrain and materials");
        if (!View.Start(World.Get(),Active,Output ? Output->Location : V->GetViewLocation())) { Fail(View.Error); return; }
        if (Output) Output->SetImage(nullptr);
        Preview.Reset(UTexture2D::CreateTransient(Active.Width,Active.Height,PF_R8G8B8A8));
        if (!Preview.IsValid()) { Fail(TEXT("Cannot allocate the viewport texture.")); return; }
        Preview->SRGB=true;
        Preview->NeverStream=true;
        Preview->UpdateResource();
        Brush.SetResourceObject(Preview.Get());
        Brush.ImageSize=FVector2D(Active.Width,Active.Height);
        Status=TEXT("Starting Vulkan   /   ")+View.Summary;
        Start=FPlatformTime::Seconds();
        Presents=0;
    }

    void Upload(FLevelEditorViewportClient& V)
    {
        const auto& C=*View.Control;
        {
            const uint32 Bytes=C.Width*C.Height*4;
            auto* Dest=static_cast<uint8*>(FMemory::Malloc(Bytes));
            FMemory::Memcpy(Dest,View.Pixels(),Bytes);
            auto* R=new FUpdateTextureRegion2D(0,0,0,0,C.Width,C.Height);
            Preview->UpdateTextureRegions(0,1,R,C.Width*4,4,Dest,
                [](uint8* P,const FUpdateTextureRegion2D* Region){ FMemory::Free(P); delete Region; });
        }
        if (Output)
        {
            Output->SetImage(Preview.Get());
            V.Invalidate(false,false);
        }
        Status=FString::Printf(TEXT("%s   /   %s"),UTF8_TO_TCHAR(C.Message),*View.Summary);
        const double Now=FPlatformTime::Seconds();
        ++Presents;
        if (C.Frame>=C.Target || Now-Start>=.4 || Presents==1)
        {
            Meter=FString::Printf(TEXT("%u x %u    |    %u / %u %s    |    %.2f ms/step    |    %.1f FPS    |    %.1f ms total"),
                C.Width,C.Height,C.Frame,C.Target,(C.Mode || C.Dof==4) ? TEXT("frames"):TEXT("spp"),C.Ms,Presents/FMath::Max(.001,Now-Start),C.TotalMs);
            if (Now-Start>=.4) { Start=Now; Presents=0; }
        }
    }
public:
    FView View;
    FOptions Options;
    FSlateBrush Brush;
    FString Status=TEXT("Select RayXel in the level viewport's View Modes menu.");
    FString Meter;
    bool bPanelOnly=false, bPaused=false, bSave=false, bSaving=false, bAutoSync=true;
    bool InViewport() const { return Output.IsValid(); }
    const FSlateBrush* PreviewBrush() const { return Preview.IsValid() ? &Brush : nullptr; }
    bool IsTarget(const FEditorViewportClient* V) const { return Output && V && Client.Pin().Get()==V; }
    void Stop()
    {
        if (Output)
        {
            UE_LOG(LogTemp,Display,TEXT("RayXel viewport bypass: %u draws, %u base passes"),Output->Skipped,Output->BasePasses.Load());
            Output->Detach();
            Output.Reset();
            if (auto V=Client.Pin())
            {
                if (V->GetViewMode()==VMI_Lit && PreviousMode!=VMI_Lit && V->IsPerspective())
                    V->SetViewMode(PreviousMode);
                V->Invalidate(false,false);
            }
        }
        if (auto Host=BadgeHost.Pin()) if (Badge) Host->RemoveOverlayWidget(Badge.ToSharedRef());
        Badge.Reset();
        BadgeHost.Reset();
        View.Close();
        View.ResetCache();
        Client.Reset();
        World.Reset();
        Brush.SetResourceObject(nullptr);
        Preview.Reset();
        Meter.Reset();
        Edits=FSceneEdits();
        bStartPreview=bPending=bSave=bSaving=bPaused=false;
        SyncAt=0;
    }
    void Render(TSharedPtr<FEditorViewportClient> Selected=nullptr)
    {
        if (!Selected && Output && !bPanelOnly) Selected=Client.Pin();
        if (!Selected && GCurrentLevelEditingViewportClient)
            if (auto Widget=GCurrentLevelEditingViewportClient->GetEditorViewportWidget())
                Selected=Widget->GetViewportClient();
        Stop();
        if (!Selected || !Selected->IsLevelEditorClient() || !Selected->IsPerspective() ||
            GEditor->PlayWorld || Selected->GetWorld()!=GEditor->GetEditorWorldContext().World())
        {
            Fail(TEXT("Activate a perspective level viewport outside PIE."));
            return;
        }
        auto V=StaticCastSharedPtr<FLevelEditorViewportClient>(Selected);
        Client=V;
        World=V->GetWorld();
        Active=Options;
        // Meter only once, before suppressing the UE color pass. The native
        // view state belongs to the render thread, never the RayXel worker.
        ViewExposure=1.f;
        if (Active.MatchExposure)
        {
            if (auto* State=V->ViewState.GetReference())
            {
                float Measured=1.f;
                ENQUEUE_RENDER_COMMAND(RayXelReadExposure)([State,&Measured](FRHICommandListImmediate&)
                {
                    Measured=State->GetLastEyeAdaptationExposure();
                    if (!(Measured>0)) Measured=State->GetPreExposure();
                });
                FlushRenderingCommands();
                if (FMath::IsFinite(Measured) && Measured>0) ViewExposure=Measured;
                UE_LOG(LogTemp,Display,TEXT("RayXel viewport exposure %.6g"),ViewExposure);
            }
        }
        if (bPanelOnly) { bStartPreview=true; return; }
        PreviousMode=V->GetViewMode();
        if (PreviousMode!=VMI_Lit) V->SetViewMode(VMI_Lit);
        Output=FSceneViewExtensions::NewExtension<FViewportOutput>(V);
        WaitStart=FPlatformTime::Seconds();
        Status=TEXT("Waiting for the level viewport");
        auto Widget=V->GetEditorViewportWidget();
        if (Widget && Widget->GetType()==FName("SLevelViewport"))
        {
            auto Host=StaticCastSharedPtr<SLevelViewport>(Widget);
            BadgeHost=Host;
            Badge=SNew(SHorizontalBox).Visibility(EVisibility::HitTestInvisible)
                +SHorizontalBox::Slot().HAlign(HAlign_Center).VAlign(VAlign_Bottom).Padding(0,0,0,8)
                [SNew(SBorder).Padding(FMargin(8,3))
                    [SNew(STextBlock).Text_Lambda([Weak=TWeakPtr<FSession>(AsShared())](){
                        auto S=Weak.Pin();
                        if (!S || !S->Output) return FText::GetEmpty();
                        FString Label=TEXT("RayXel   |   ");
                        if (S->bPaused) Label+=TEXT("Paused");
                        else if (S->SyncAt) Label+=TEXT("Syncing level");
                        else if (!S->Output->bPresented) Label+=TEXT("Starting");
                        else if (const auto* C=S->View.Control)
                            Label+=FString::Printf(TEXT("%u / %u %s"),C->Frame,C->Target,
                                (C->Mode || C->Dof==4) ? TEXT("frames"):TEXT("spp"));
                        return FText::FromString(Label);
                    })]];
            Host->AddOverlayWidget(Badge.ToSharedRef());
        }
        V->Invalidate(false,false);
    }

    void ActorChanged(AActor* Actor)
    {
        if (!bAutoSync || !View.Control || !Actor || Actor->GetWorld()!=World.Get()) return;
        const double Now=FPlatformTime::Seconds();
        Edits.Actors.Add(Actor);
        if (Actor->FindComponentByClass<ULandscapeComponent>() && Active.Export.Landscape)
        {
            View.Forget(Actor); // its baked layers are out of date
            SyncAt=Now+.45;
        }
        if (Actor->FindComponentByClass<ULightComponentBase>()) Edits.Lights=true;
        if (Actor->FindComponentByClass<USkyAtmosphereComponent>() ||
            Actor->FindComponentByClass<UVolumetricCloudComponent>() ||
            Actor->FindComponentByClass<USkyLightComponent>() ||
            Actor->FindComponentByClass<UDirectionalLightComponent>()) Edits.Sky=true;
        if (!NextEdit || Edits.Sky) NextEdit=Now+(Edits.Sky ? .2:.035);
    }
    void PropertyChanged(UObject* Object,FPropertyChangedEvent& Event)
    {
        if (!Object || !bAutoSync || !View.Control || !IsInGameThread()) return;
        if (auto* C=Cast<USceneComponent>(Object)) ActorChanged(C->GetOwner());
        else if (auto* A=Cast<AActor>(Object)) ActorChanged(A);
        else if (auto* M=Cast<UMaterialInterface>(Object))
        {
            Edits.Materials.Add(M);
            NextEdit=FPlatformTime::Seconds()+.35;
        }
    }

    // MaterialBaking pumps FTSTicker while streaming textures. Running here,
    // outside that ticker, prevents recursive ticks during a bake.
    void BeginFrame()
    {
        if (!Output && !View.Control && !bStartPreview) return;
        auto V=Client.Pin();
        if (!V || !V->Viewport || !V->IsPerspective() || !GEditor || GEditor->PlayWorld ||
            !World.IsValid() || World.Get()!=GEditor->GetEditorWorldContext().World() ||
            (Output && V->GetViewMode()!=VMI_Lit))
        {
            Stop();
            Status=TEXT("Stopped");
            return;
        }
        const double Now=FPlatformTime::Seconds();
        if (bStartPreview)
        {
            bStartPreview=false;
            StartWorker();
            if (!View.Control) return;
        }
        if (Output)
        {
            if (Output->Size.X<=0 || Output->Size.Y<=0)
            {
                if (Now-WaitStart>10) Fail(TEXT("Level viewport unavailable. Make it visible and try again."));
                return;
            }
            if (LastSize!=Output->Size)
            {
                LastSize=Output->Size;
                if (View.Control) SyncAt=Now+.35;
            }
            if (!View.Control || (SyncAt && Now>=SyncAt && !bPaused && !bSaving && !bSave))
            {
                StartWorker();
                if (!View.Control) return;
            }
        }
        const int32 State=View.Poll();
        if (State<0) { Fail(View.Error); return; }
        if (State==1) return;
        if (bPending && State==2)
        {
            bPending=false;
            if (bSaving)
            {
                bSaving=false;
                const bool Failed=View.Control->Save==2;
                View.Control->Save=0;
                Status=Failed ? FString(TEXT("Save failed   /   "))+UTF8_TO_TCHAR(View.Control->Message)
                              : FString(TEXT("Saved   /   "))+(View.Job/TEXT("RayXel.exr"));
            }
            else Upload(*V);
        }
        if (bSave && State==2)
        {
            bSave=false; bPending=bSaving=true;
            View.Save();
        }
        else if (!bPaused && !SyncAt)
        {
            const bool Update=bAutoSync && Edits.Any() && Now>=NextEdit;
            const bool Animate=bAutoSync && View.HasAnimation() && Now>=NextPose;
            if (Update || Animate)
            {
                FSceneEdits Batch;
                if (Update) { Batch=MoveTemp(Edits); Edits=FSceneEdits(); NextEdit=0; }
                if (Animate) NextPose=Now+1./30.;
                const bool ReadFX=Animate && Now>=NextFX;
                if (ReadFX) NextFX=Now+1./15.;
                if (!View.Patch(World.Get(),Batch,Animate,ReadFX,Output ? Output->Location : V->GetViewLocation()))
                {
                    UE_LOG(LogTemp,Display,TEXT("RayXel refreshing scene after update capacity reached"));
                    StartWorker();
                    return;
                }
            }
            const auto* Locked=V->GetActiveActorLock().Get();
            const auto* Cine=(Options.UseCine && Locked) ? Locked->FindComponentByClass<UCineCameraComponent>() : nullptr;
            const float Fov=Output ? Output->HorizontalFov : V->ViewFOV;
            const float Lens=Cine ? Cine->CurrentFocalLength :
                .5f*Options.SensorWidth / FMath::Tan(FMath::DegreesToRadians(FMath::Clamp(Fov,1.f,175.f)*.5f));
            const float StopValue=Cine ? Cine->CurrentAperture : Options.FStop;
            const float Focus=(Cine && Cine->CurrentFocusDistance>0) ? Cine->CurrentFocusDistance : Options.FocusCm;
            const float Radius=.0005f*FMath::Max(.01f,Lens)/FMath::Max(.01f,StopValue);
            bPending=View.Request(Output ? Output->Location : V->GetViewLocation(),
                                  Output ? Output->Rotation : V->GetViewRotation(),Fov,Options.Exposure*ViewExposure,
                                  Options.Dof,Options.Dof ? Radius : 0,Options.Dof ? FMath::Max(.01f,Focus*.01f) : 0,
                                  (Options.Dof==4 ? Options.LensSpp : 0u) |
                                  (Options.Dof>=3 && !Options.LensTemporal ? 8u : 0u));
        }
    }
private:
    FIntPoint LastSize=FIntPoint::ZeroValue;
};
}
