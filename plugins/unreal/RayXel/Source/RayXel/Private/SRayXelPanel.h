#pragma once
#include "CoreMinimal.h"
#include "RayXelSession.h"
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
    TSharedPtr<FSession> Session;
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
    FReply Render()
    {
        Session->Render();
        Invalidate(EInvalidateWidgetReason::Layout);
        return FReply::Handled();
    }
public:
    SLATE_BEGIN_ARGS(SRayXelPanel) {}
    SLATE_END_ARGS()
    ~SRayXelPanel() { if (Session && !Session->InViewport()) Session->Stop(); }
    void Construct(const FArguments&,TSharedRef<FSession> InSession)
    {
        Session=InSession;
        for (auto S:{TEXT("Wavefront PT"),TEXT("ReSTIR DI / GI"),TEXT("ReSTIR PT"),TEXT("CyNDL Classic"),
                     TEXT("CyNDL Quality"),TEXT("CyNDL Split"),TEXT("CyNDL Game")}) Modes.Add(MakeShared<FString>(S));
        for (auto S:{TEXT("640 x 360"),TEXT("960 x 540"),TEXT("1280 x 720"),TEXT("1920 x 1080"),
                     TEXT("2560 x 1440"),TEXT("3840 x 2160")}) Sizes.Add(MakeShared<FString>(S));
        for (auto S:{TEXT("1 spp"),TEXT("2 spp"),TEXT("4 spp")}) LensBudgets.Add(MakeShared<FString>(S));
        for (auto S:{TEXT("DOF off"),TEXT("Physical DOF"),TEXT("Realtime DOF"),
                     TEXT("CyNDOF RT"),TEXT("CyNDOF PT (Wavefront)")})
            DofModes.Add(MakeShared<FString>(S));
        Session->Brush.DrawAs=ESlateBrushDrawType::Image;
        Session->Brush.TintColor=FSlateColor(FLinearColor::White);
        auto Visibility=[this](uint32 First,uint32 Last){
            return Session->Options.Mode>=First && Session->Options.Mode<=Last ? EVisibility::Visible:EVisibility::Collapsed;
        };
        ChildSlot
        [SNew(SVerticalBox)
         +SVerticalBox::Slot().FillHeight(1)
         [SNew(SHorizontalBox)
          +SHorizontalBox::Slot().AutoWidth().Padding(10)
          [SNew(SBox).WidthOverride(258)
           [SNew(SScrollBox)
            +SScrollBox::Slot().Padding(0,6)[SNew(STextBlock).Text(Txt(TEXT("RAYXEL    /    RENDER SETTINGS"))).Font(FAppStyle::GetFontStyle("BoldFont"))]
            +SScrollBox::Slot().Padding(0,4)
            [SAssignNew(ModePicker,STextComboBox).OptionsSource(&Modes).InitiallySelectedItem(Modes[Session->Options.Mode])
             .OnSelectionChanged_Lambda([this](FChoice Choice,ESelectInfo::Type){Session->Options.Mode=Modes.IndexOfByKey(Choice);
                if (Session->Options.Mode && Session->Options.Dof==4) LensPicker->SetSelectedItem(DofModes[3]);
             })]
            +SScrollBox::Slot().Padding(0,4)
            [SNew(SCheckBox).IsChecked_Lambda([this](){ return Session->bPanelOnly ? ECheckBoxState::Checked:ECheckBoxState::Unchecked; })
             .OnCheckStateChanged_Lambda([this](ECheckBoxState State){
                Session->Stop();
                Session->bPanelOnly=State==ECheckBoxState::Checked;
                Session->Status=TEXT("Click Render to start.");
             })[SNew(STextBlock).Text(Txt(TEXT("Separate preview only")))]]
            +SScrollBox::Slot().Padding(0,4)
            [SNew(STextComboBox).OptionsSource(&Sizes)
             .Visibility_Lambda([this](){return Session->bPanelOnly ? EVisibility::Visible:EVisibility::Collapsed;})
             .InitiallySelectedItem(Sizes[FMath::Max(0,Sizes.IndexOfByPredicate([this](FChoice Size){
                 return Size->StartsWith(FString::FromInt(Session->Options.Width)+TEXT(" x")); }))])
             .OnSelectionChanged_Lambda([this](FChoice Choice,ESelectInfo::Type){
                static constexpr uint32 Widths[]={640,960,1280,1920,2560,3840};
                const int32 Index=Sizes.IndexOfByKey(Choice);
                if (Index!=INDEX_NONE) { Session->Options.Width=Widths[Index]; Session->Options.Height=Session->Options.Width*9/16; }
             })]
            +SScrollBox::Slot().Padding(0,4)
            [SAssignNew(LensPicker,STextComboBox).OptionsSource(&DofModes).InitiallySelectedItem(DofModes[Session->Options.Dof])
             .OnSelectionChanged_Lambda([this](FChoice Choice,ESelectInfo::Type){
                Session->Options.Dof=uint32(FMath::Max(0,DofModes.IndexOfByKey(Choice)));
                if (Session->Options.Dof==4) {
                    ModePicker->SetSelectedItem(Modes[0]);
                    if (Session->View.Control && Session->View.Control->Mode) {
                        Session->Stop();
                        Session->Status=TEXT("CyNDOF PT uses Wavefront. Click Render to start.");
                    }
                }
             })]
            +SScrollBox::Slot()
            [SNew(SVerticalBox).Visibility_Lambda([this](){return Session->Options.Dof>=3 ? EVisibility::Visible:EVisibility::Collapsed;})
             +SVerticalBox::Slot().AutoHeight()[Flag(TEXT("CyNDOF temporal (experimental)"),Session->Options.LensTemporal)]
             +SVerticalBox::Slot().AutoHeight()[SNew(STextComboBox).OptionsSource(&LensBudgets)
              .Visibility_Lambda([this](){return Session->Options.Dof==4 ? EVisibility::Visible:EVisibility::Collapsed;})
              .InitiallySelectedItem(LensBudgets[FMath::FloorLog2(Session->Options.LensSpp)])
              .OnSelectionChanged_Lambda([this](FChoice Choice,ESelectInfo::Type){
                  Session->Options.LensSpp=1u<<FMath::Max(0,LensBudgets.IndexOfByKey(Choice));
              })]]
            +SScrollBox::Slot()
            [SNew(SVerticalBox).Visibility_Lambda([this](){ return Session->Options.Dof ? EVisibility::Visible:EVisibility::Collapsed; })
             +SVerticalBox::Slot().AutoHeight().Padding(0,3)[Flag(TEXT("Use piloted Cine Camera"),Session->Options.UseCine)]
             +SVerticalBox::Slot().AutoHeight().Padding(0,3)[LensValue(TEXT("Focus (cm)"),Session->Options.FocusCm,1,10000000)]
             +SVerticalBox::Slot().AutoHeight().Padding(0,3)[LensValue(TEXT("Aperture f/"),Session->Options.FStop,.1f,64)]
             +SVerticalBox::Slot().AutoHeight().Padding(0,3)[LensValue(TEXT("Sensor (mm)"),Session->Options.SensorWidth,1,200)]]
            +SScrollBox::Slot().Padding(0,4)[Number(TEXT("Samples / frames"),Session->Options.Target,1,4096)]
            +SScrollBox::Slot().Padding(0,4)[Number(TEXT("Bounces"),Session->Options.Bounces,1,32)]
            +SScrollBox::Slot().Padding(0,4)
            [SNew(STextBlock).Text(Txt(TEXT("Ambient light")))]
            +SScrollBox::Slot()[SNew(SSpinBox<float>).MinValue(0).MaxValue(5).Value(Session->Options.Sky)
                .OnValueChanged_Lambda([this](float X){ Session->Options.Sky=X; })]
            +SScrollBox::Slot().Padding(0,4)[Flag(TEXT("Use viewport exposure at start"),Session->Options.MatchExposure)]
            +SScrollBox::Slot().Padding(0,4)[SNew(STextBlock).Text(Txt(TEXT("Exposure multiplier")))]
            +SScrollBox::Slot()[SNew(SSpinBox<float>).MinValue(.001f).MaxValue(32).Value(Session->Options.Exposure)
                .OnValueChanged_Lambda([this](float X){ Session->Options.Exposure=X; })]
            +SScrollBox::Slot().Padding(0,6)
            [SNew(SBox).Visibility_Lambda([this,Visibility](){return Session->Options.Dof==4 ? EVisibility::Collapsed : Visibility(0,0);})[Flag(TEXT("Open Image Denoise"),Session->Options.Denoise)]]
            +SScrollBox::Slot().Padding(0,4)
            [SNew(SBox).Visibility_Lambda([Visibility](){return Visibility(1,2);})[Flag(TEXT("CyNKP native (off = 2x)"),Session->Options.Native)]]
            +SScrollBox::Slot()
            [SNew(SVerticalBox).Visibility_Lambda([Visibility](){return Visibility(3,6);})
             +SVerticalBox::Slot().AutoHeight().Padding(0,4)[Number(TEXT("Training points"),Session->Options.Points,1,16384)]
             +SVerticalBox::Slot().AutoHeight().Padding(0,4)[Number(TEXT("Samples / point"),Session->Options.Spp,1,32)]
             +SVerticalBox::Slot().AutoHeight().Padding(0,4)
             [SNew(SCheckBox).IsChecked(Session->Options.Scale==1 ? ECheckBoxState::Checked:ECheckBoxState::Unchecked)
               .OnCheckStateChanged_Lambda([this](ECheckBoxState S){Session->Options.Scale=S==ECheckBoxState::Checked?1u:2u;})
               [SNew(STextBlock).Text(Txt(TEXT("Native inference (off = 1/2)")))]]
             +SVerticalBox::Slot().AutoHeight().Padding(0,4)[Flag(TEXT("Temporal stability"),Session->Options.Temporal)]]
            +SScrollBox::Slot().Padding(0,4)
            [SNew(SBox).Visibility_Lambda([Visibility](){return Visibility(1,6);})[Flag(TEXT("Cy3DGNE"),Session->Options.Details)]]
            +SScrollBox::Slot().Padding(0,4)
            [SNew(SBox).Visibility_Lambda([this](){return Session->bPanelOnly ? EVisibility::Collapsed:EVisibility::Visible;})
             [Flag(TEXT("Sync actor edits automatically"),Session->bAutoSync)]]
            +SScrollBox::Slot().Padding(0,3)[Flag(TEXT("Bake complex materials"),Session->Options.Export.BakeMaterials)]
            +SScrollBox::Slot().Padding(0,3)[Number(TEXT("Bake size (px)"),Session->Options.Export.BakeSize,64,2048)]
            +SScrollBox::Slot().Padding(0,3)[Flag(TEXT("Landscape"),Session->Options.Export.Landscape)]
            +SScrollBox::Slot().Padding(0,3)[Flag(TEXT("Filmic display (off = AgX)"),Session->Options.Filmic)]
            +SScrollBox::Slot().Padding(0,3)[Flag(TEXT("Sky Atmosphere"),Session->Options.Export.Atmosphere)]
            +SScrollBox::Slot().Padding(0,3)[Flag(TEXT("Volumetric cloud sky"),Session->Options.Export.Clouds)]
            +SScrollBox::Slot().Padding(0,3)[Flag(TEXT("Animated skinned meshes"),Session->Options.Export.Skin)]
            +SScrollBox::Slot().Padding(0,3)[Flag(TEXT("Niagara sprites and ribbons"),Session->Options.Export.Particles)]
            +SScrollBox::Slot().Padding(0,9)
            [SNew(SButton).Text(Txt(TEXT("Render / Sync level"))).HAlign(HAlign_Center)
              .ButtonStyle(FAppStyle::Get(),"PrimaryButton").OnClicked(this,&SRayXelPanel::Render)]
            +SScrollBox::Slot()
            [SNew(SHorizontalBox)
             +SHorizontalBox::Slot()[SNew(SButton).HAlign(HAlign_Center)
               .Text_Lambda([this](){ return Txt(Session->bPaused?TEXT("Resume"):TEXT("Pause")); })
               .OnClicked_Lambda([this](){Session->bPaused=!Session->bPaused;return FReply::Handled();})]
             +SHorizontalBox::Slot()[SNew(SButton).HAlign(HAlign_Center).Text(Txt(TEXT("Stop")))
               .OnClicked_Lambda([this](){Session->Stop();Session->Status=TEXT("Stopped");return FReply::Handled();})]]
            +SScrollBox::Slot().Padding(0,4)
            [SNew(SButton).Text(Txt(TEXT("Save multilayer EXR"))).HAlign(HAlign_Center)
             .IsEnabled_Lambda([this](){return Session->View.Control && Session->View.Control->Frame>0 && !Session->bSaving;})
             .OnClicked_Lambda([this](){Session->bSave=true;return FReply::Handled();})]
            +SScrollBox::Slot().Padding(0,10)
            [SNew(STextBlock).AutoWrapText(true).Text(Txt(TEXT("Auto sync follows actor edits, skin poses and particles. Use Render / Sync level after changing import or render settings.")))]
           ]]
          +SHorizontalBox::Slot().FillWidth(1).Padding(4)
          [SNew(SBorder).Visibility_Lambda([this](){return Session->bPanelOnly ? EVisibility::Visible:EVisibility::Collapsed;})
           .BorderImage(FAppStyle::GetBrush("WhiteBrush")).BorderBackgroundColor(FLinearColor(.009f,.009f,.009f))
           [SNew(SScaleBox).Stretch(EStretch::ScaleToFit)
            [SNew(SImage).Image_Lambda([this](){return Session->PreviewBrush();})]]]]
         +SVerticalBox::Slot().AutoHeight().Padding(10,4)
         [SNew(STextBlock).AutoWrapText(true).Text_Lambda([this](){return FText::FromString(Session->Meter);})]
         +SVerticalBox::Slot().AutoHeight().Padding(10,4)
         [SNew(STextBlock).AutoWrapText(true).Text_Lambda([this](){return FText::FromString(Session->Status);})]];
    }
};
}
