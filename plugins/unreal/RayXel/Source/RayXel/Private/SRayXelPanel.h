#pragma once
#include "CoreMinimal.h"
#include "RayXelView.h"
#include "Editor.h"
#include "CineCameraComponent.h"
#include "LevelEditorViewport.h"
#include "Engine/Texture2D.h"
#include "UObject/StrongObjectPtr.h"
#include "Widgets/SCompoundWidget.h"
#include "Widgets/Layout/SBox.h"
#include "Widgets/Layout/SBorder.h"
#include "Widgets/Layout/SScaleBox.h"
#include "Widgets/Layout/SScrollBox.h"
#include "Widgets/Layout/SSplitter.h"
#include "Widgets/Images/SImage.h"
#include "Widgets/Input/SButton.h"
#include "Widgets/Input/SCheckBox.h"
#include "Widgets/Input/SSpinBox.h"
#include "Widgets/Input/STextComboBox.h"
#include "Widgets/Text/STextBlock.h"
#include "Styling/AppStyle.h"

namespace RayXelEditor
{
class SRayXelPanel : public SCompoundWidget
{
    using FChoice=TSharedPtr<FString>;
    TArray<FChoice> Modes, Sizes, DofModes, LensBudgets;
    TSharedPtr<STextComboBox> ModePicker, LensPicker;
    FOptions Options;
    FView View;
    FSlateBrush Brush;
    TStrongObjectPtr<UTexture2D> Texture;
    TSharedPtr<SImage> Image;
    FString Status=TEXT("Select a perspective viewport, then render the level.");
    FString Meter;
    bool bPending=false, bSave=false, bSaving=false, bPaused=false;
    double Start=0;
    int32 Presents=0;
    static FText Txt(const TCHAR* T) { return FText::FromString(T); }
    TSharedRef<SWidget> Number(const TCHAR* Label,uint32& Value,int32 Lo,int32 Hi)
    {
        return SNew(SHorizontalBox)
            +SHorizontalBox::Slot().VAlign(VAlign_Center)[SNew(STextBlock).Text(Txt(Label))]
            +SHorizontalBox::Slot().MaxWidth(98)
            [SNew(SSpinBox<int32>).MinValue(Lo).MaxValue(Hi).Value(int32(Value))
                .OnValueChanged_Lambda([&Value](int32 X){ Value=uint32(X); })];
    }
    TSharedRef<SWidget> Flag(const TCHAR* Label, bool& Value)
    {
        return SNew(SCheckBox).IsChecked(Value ? ECheckBoxState::Checked:ECheckBoxState::Unchecked)
            .OnCheckStateChanged_Lambda([&Value](ECheckBoxState V){ Value=V==ECheckBoxState::Checked; })
            [SNew(STextBlock).Text(Txt(Label))];
    }
    TSharedRef<SWidget> LensValue(const TCHAR* Label,float& Value,float Lo,float Hi)
    {
        return SNew(SHorizontalBox)
            +SHorizontalBox::Slot().VAlign(VAlign_Center)[SNew(STextBlock).Text(Txt(Label))]
            +SHorizontalBox::Slot().MaxWidth(100)
            [SNew(SSpinBox<float>).MinValue(Lo).MaxValue(Hi).Value(Value)
                .OnValueChanged_Lambda([&Value](float X){ Value=X; })];
    }
    static FLevelEditorViewportClient* Camera()
    {
        return GCurrentLevelEditingViewportClient;
    }
    void Stop()
    {
        View.Close();
        bPending=bSave=bSaving=bPaused=false;
    }
    FReply Render()
    {
        Stop();
        if (!Camera() || !Camera()->IsPerspective())
        {
            Status=TEXT("Activate a perspective level viewport first.");
            return FReply::Handled();
        }
        Meter.Reset();
        if (!View.Start(GEditor->GetEditorWorldContext().World(), Options))
        {
            Status=View.Error;
            Stop();
            return FReply::Handled();
        }
        Texture.Reset(UTexture2D::CreateTransient(Options.Width,Options.Height,PF_R8G8B8A8));
        Texture->SRGB=true;
        Texture->NeverStream=true;
        Texture->UpdateResource();
        Brush.SetResourceObject(Texture.Get());
        Brush.ImageSize=FVector2D(Options.Width,Options.Height);
        Image->Invalidate(EInvalidateWidgetReason::Layout);
        Status=TEXT("Starting Vulkan   /   ")+View.Summary;
        Start=FPlatformTime::Seconds();
        Presents=0;
        return FReply::Handled();
    }
    void Upload()
    {
        const auto& C=*View.Control;
        const uint32 Bytes=C.Width*C.Height*4;
        auto* Dest=static_cast<uint8*>(FMemory::Malloc(Bytes));
        FMemory::Memcpy(Dest, View.Pixels(), Bytes);
        auto* R=new FUpdateTextureRegion2D(0,0,0,0,C.Width,C.Height);
        Texture->UpdateTextureRegions(0,1,R,C.Width*4,4,Dest,
            [](uint8* P, const FUpdateTextureRegion2D* Region){ FMemory::Free(P); delete Region; });
        Image->Invalidate(EInvalidateWidgetReason::Paint);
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

    EActiveTimerReturnType Pump(double, float)
    {
        if (!View.Control) return EActiveTimerReturnType::Continue;
        const int32 State=View.Poll();
        if (State<0)
        {
            Status=View.Error;
            Stop();
            return EActiveTimerReturnType::Continue;
        }
        if (State==1) return EActiveTimerReturnType::Continue;
        if (bPending && State==2)
        {
            bPending=false;
            if (bSaving) { bSaving=false; Status=FString(TEXT("Saved   /   "))+(View.Job/TEXT("RayXel.exr")); }
            else Upload();
        }
        if (bSave && State==2)
        {
            bSave=false; bPending=bSaving=true;
            View.Save();
        }
        else if (!bPaused && Camera() && Camera()->IsPerspective())
        {
            auto* V=Camera();
            const auto* Locked=V->GetActiveActorLock().Get();
            const auto* Cine=(Options.UseCine && Locked) ? Locked->FindComponentByClass<UCineCameraComponent>() : nullptr;
            const float Lens=Cine ? Cine->CurrentFocalLength :
                .5f*Options.SensorWidth / FMath::Tan(FMath::DegreesToRadians(FMath::Clamp(V->ViewFOV,1.f,175.f)*.5f));
            const float StopValue=Cine ? Cine->CurrentAperture : Options.FStop;
            const float Focus=(Cine && Cine->CurrentFocusDistance>0) ? Cine->CurrentFocusDistance : Options.FocusCm;
            const float Radius=.0005f*FMath::Max(.01f,Lens)/FMath::Max(.01f,StopValue);
            bPending=View.Request(V->GetViewLocation(), V->GetViewRotation(), V->ViewFOV, Options.Exposure,
                                  Options.Dof,Options.Dof ? Radius : 0,Options.Dof ? FMath::Max(.01f,Focus*.01f) : 0,
                                  (Options.Dof==4 ? Options.LensSpp : 0u) |
                                  (Options.Dof>=3 && !Options.LensTemporal ? 8u : 0u));
        }
        return EActiveTimerReturnType::Continue;
    }
public:
    SLATE_BEGIN_ARGS(SRayXelPanel) {}
    SLATE_END_ARGS()
    ~SRayXelPanel() { Stop(); }
    void Construct(const FArguments&)
    {
        for (auto S:{TEXT("Wavefront PT"),TEXT("ReSTIR DI / GI"),TEXT("ReSTIR PT"),TEXT("CyNDL Classic"),
                     TEXT("CyNDL Quality"),TEXT("CyNDL Split"),TEXT("CyNDL Game")}) Modes.Add(MakeShared<FString>(S));
        for (auto S:{TEXT("640 x 360"),TEXT("960 x 540"),TEXT("1280 x 720"),TEXT("1920 x 1080"),
                     TEXT("2560 x 1440"),TEXT("3840 x 2160")}) Sizes.Add(MakeShared<FString>(S));
        for (auto S:{TEXT("1 spp"),TEXT("2 spp"),TEXT("4 spp")}) LensBudgets.Add(MakeShared<FString>(S));
        for (auto S:{TEXT("DOF off"),TEXT("Physical DOF"),TEXT("Realtime DOF"),
                     TEXT("CyNDOF RT"),TEXT("CyNDOF PT (Wavefront)")})
            DofModes.Add(MakeShared<FString>(S));
        Brush.DrawAs=ESlateBrushDrawType::Image;
        Brush.TintColor=FSlateColor(FLinearColor::White);
        auto Visibility=[this](uint32 First,uint32 Last){
            return Options.Mode>=First && Options.Mode<=Last ? EVisibility::Visible:EVisibility::Collapsed;
        };
        ChildSlot
        [SNew(SVerticalBox)
         +SVerticalBox::Slot().FillHeight(1)
         [SNew(SHorizontalBox)
          +SHorizontalBox::Slot().AutoWidth().Padding(10)
          [SNew(SBox).WidthOverride(240)
           [SNew(SScrollBox)
            +SScrollBox::Slot().Padding(0,6)[SNew(STextBlock).Text(Txt(TEXT("RAYXEL    /    LEVEL PREVIEW"))).Font(FAppStyle::GetFontStyle("BoldFont"))]
            +SScrollBox::Slot().Padding(0,4)
            [SAssignNew(ModePicker,STextComboBox).OptionsSource(&Modes).InitiallySelectedItem(Modes[2])
             .OnSelectionChanged_Lambda([this](FChoice Choice,ESelectInfo::Type){Options.Mode=Modes.IndexOfByKey(Choice);
                if (Options.Mode && Options.Dof==4) LensPicker->SetSelectedItem(DofModes[3]);
             })]
            +SScrollBox::Slot().Padding(0,4)
            [SNew(STextComboBox).OptionsSource(&Sizes).InitiallySelectedItem(Sizes[1])
             .OnSelectionChanged_Lambda([this](FChoice Choice,ESelectInfo::Type){
                static constexpr uint32 Widths[]={640,960,1280,1920,2560,3840};
                const int32 Index=Sizes.IndexOfByKey(Choice);
                if (Index!=INDEX_NONE) { Options.Width=Widths[Index]; Options.Height=Options.Width*9/16; }
             })]
            +SScrollBox::Slot().Padding(0,4)
            [SAssignNew(LensPicker,STextComboBox).OptionsSource(&DofModes).InitiallySelectedItem(DofModes[0])
             .OnSelectionChanged_Lambda([this](FChoice Choice,ESelectInfo::Type){
                Options.Dof=uint32(FMath::Max(0,DofModes.IndexOfByKey(Choice)));
                if (Options.Dof==4) {
                    ModePicker->SetSelectedItem(Modes[0]);
                    if (View.Control && View.Control->Mode) {
                        Stop();
                        Status=TEXT("CyNDOF PT uses Wavefront. Click Render to start.");
                    }
                }
             })]
            +SScrollBox::Slot()
            [SNew(SVerticalBox).Visibility_Lambda([this](){return Options.Dof>=3 ? EVisibility::Visible:EVisibility::Collapsed;})
             +SVerticalBox::Slot().AutoHeight()[Flag(TEXT("CyNDOF temporal (experimental)"),Options.LensTemporal)]
             +SVerticalBox::Slot().AutoHeight()[SNew(STextComboBox).OptionsSource(&LensBudgets)
              .Visibility_Lambda([this](){return Options.Dof==4 ? EVisibility::Visible:EVisibility::Collapsed;})
              .InitiallySelectedItem(LensBudgets[0])
              .OnSelectionChanged_Lambda([this](FChoice Choice,ESelectInfo::Type){
                  Options.LensSpp=1u<<FMath::Max(0,LensBudgets.IndexOfByKey(Choice));
              })]]
            +SScrollBox::Slot()
            [SNew(SVerticalBox).Visibility_Lambda([this](){ return Options.Dof ? EVisibility::Visible:EVisibility::Collapsed; })
             +SVerticalBox::Slot().AutoHeight().Padding(0,3)[Flag(TEXT("Use piloted Cine Camera"),Options.UseCine)]
             +SVerticalBox::Slot().AutoHeight().Padding(0,3)[LensValue(TEXT("Focus (cm)"),Options.FocusCm,1,10000000)]
             +SVerticalBox::Slot().AutoHeight().Padding(0,3)[LensValue(TEXT("Aperture f/"),Options.FStop,.1f,64)]
             +SVerticalBox::Slot().AutoHeight().Padding(0,3)[LensValue(TEXT("Sensor (mm)"),Options.SensorWidth,1,200)]]
            +SScrollBox::Slot().Padding(0,4)[Number(TEXT("Samples / frames"),Options.Target,1,4096)]
            +SScrollBox::Slot().Padding(0,4)[Number(TEXT("Bounces"),Options.Bounces,1,32)]
            +SScrollBox::Slot().Padding(0,4)
            [SNew(STextBlock).Text(Txt(TEXT("Ambient light")))]
            +SScrollBox::Slot()[SNew(SSpinBox<float>).MinValue(0).MaxValue(5).Value(Options.Sky)
                .OnValueChanged_Lambda([this](float X){ Options.Sky=X; })]
            +SScrollBox::Slot().Padding(0,4)[SNew(STextBlock).Text(Txt(TEXT("Exposure multiplier")))]
            +SScrollBox::Slot()[SNew(SSpinBox<float>).MinValue(.001f).MaxValue(32).Value(Options.Exposure)
                .OnValueChanged_Lambda([this](float X){ Options.Exposure=X; })]
            +SScrollBox::Slot().Padding(0,6)
            [SNew(SBox).Visibility_Lambda([this,Visibility](){return Options.Dof==4 ? EVisibility::Collapsed : Visibility(0,0);})[Flag(TEXT("Open Image Denoise"),Options.Denoise)]]
            +SScrollBox::Slot().Padding(0,4)
            [SNew(SBox).Visibility_Lambda([Visibility](){return Visibility(1,2);})[Flag(TEXT("CyNKP native (off = 2x)"),Options.Native)]]
            +SScrollBox::Slot()
            [SNew(SVerticalBox).Visibility_Lambda([Visibility](){return Visibility(3,6);})
             +SVerticalBox::Slot().AutoHeight().Padding(0,4)[Number(TEXT("Training points"),Options.Points,1,16384)]
             +SVerticalBox::Slot().AutoHeight().Padding(0,4)[Number(TEXT("Samples / point"),Options.Spp,1,32)]
             +SVerticalBox::Slot().AutoHeight().Padding(0,4)
             [SNew(SCheckBox).IsChecked(ECheckBoxState::Unchecked)
               .OnCheckStateChanged_Lambda([this](ECheckBoxState S){Options.Scale=S==ECheckBoxState::Checked?1u:2u;})
               [SNew(STextBlock).Text(Txt(TEXT("Native inference (off = 1/2)")))]]
             +SVerticalBox::Slot().AutoHeight().Padding(0,4)[Flag(TEXT("Temporal stability"),Options.Temporal)]]
            +SScrollBox::Slot().Padding(0,4)
            [SNew(SBox).Visibility_Lambda([Visibility](){return Visibility(1,6);})[Flag(TEXT("Cy3DGNE"),Options.Details)]]
            +SScrollBox::Slot().Padding(0,9)
            [SNew(SButton).Text(Txt(TEXT("Render / Sync level"))).HAlign(HAlign_Center)
              .ButtonStyle(FAppStyle::Get(),"PrimaryButton").OnClicked(this,&SRayXelPanel::Render)]
            +SScrollBox::Slot()
            [SNew(SHorizontalBox)
             +SHorizontalBox::Slot()[SNew(SButton).HAlign(HAlign_Center)
               .Text_Lambda([this](){ return Txt(bPaused?TEXT("Resume"):TEXT("Pause")); })
               .OnClicked_Lambda([this](){bPaused=!bPaused;return FReply::Handled();})]
             +SHorizontalBox::Slot()[SNew(SButton).HAlign(HAlign_Center).Text(Txt(TEXT("Stop")))
               .OnClicked_Lambda([this](){Stop();Status=TEXT("Stopped");return FReply::Handled();})]]
            +SScrollBox::Slot().Padding(0,4)
            [SNew(SButton).Text(Txt(TEXT("Save multilayer EXR"))).HAlign(HAlign_Center)
             .IsEnabled_Lambda([this](){return View.Control && View.Control->Frame>0 && !bSaving;})
             .OnClicked_Lambda([this](){bSave=true;return FReply::Handled();})]
            +SScrollBox::Slot().Padding(0,10)
            [SNew(STextBlock).AutoWrapText(true).Text(Txt(TEXT("Follows the perspective camera. Sync again after editing the level or changing settings.")))]
           ]]
          +SHorizontalBox::Slot().FillWidth(1).Padding(4)
          [SNew(SBorder).BorderImage(FAppStyle::GetBrush("WhiteBrush")).BorderBackgroundColor(FLinearColor(.009f,.009f,.009f))
           [SNew(SScaleBox).Stretch(EStretch::ScaleToFit)
            [SAssignNew(Image,SImage).Image(&Brush)]]]]
         +SVerticalBox::Slot().AutoHeight().Padding(10,4)
         [SNew(STextBlock).Text_Lambda([this](){return FText::FromString(Meter);})]
         +SVerticalBox::Slot().AutoHeight().Padding(10,4)
         [SNew(STextBlock).AutoWrapText(true).Text_Lambda([this](){return FText::FromString(Status);})]];
        RegisterActiveTimer(.016f,FWidgetActiveTimerDelegate::CreateSP(this,&SRayXelPanel::Pump));
    }
};
}
