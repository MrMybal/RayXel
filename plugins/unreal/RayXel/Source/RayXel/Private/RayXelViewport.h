#pragma once

#include "Editor.h"
#include "LevelEditorViewport.h"
#include "SceneViewExtension.h"
#include "CanvasTypes.h"
#include "CanvasItem.h"
#include "Engine/Texture2D.h"
#include "TextureResource.h"

namespace RayXelEditor
{
// Keep the original viewport client for input, picking, editor HUD and camera projection.
// The view-family flags are a per-draw copy. Never touch the global or client flags.
class FViewportOutput final : public FSceneViewExtensionBase
{
    TWeakPtr<FLevelEditorViewportClient> Target;
    TWeakObjectPtr<UTexture2D> Display;

    bool IsActiveThisFrame_Internal(const FSceneViewExtensionContext& Context) const override
    {
        auto Client=Target.Pin();
        return Client && Context.Viewport && Context.Viewport==Client->Viewport &&
            Context.Viewport->GetClient()==Client.Get() && Client->IsPerspective() &&
            GEditor && !GEditor->PlayWorld && Client->GetWorld()==GEditor->GetEditorWorldContext().World();
    }

    // HitProxyMap gets its own canvas. HitProxies may still be false during SetupView.
    bool IsColorTarget(const FSceneViewFamily& Family) const
    {
        auto V=Target.Pin();
        return V && V->Viewport && V->Viewport==Family.RenderTarget &&
               !Family.EngineShowFlags.HitProxies && V->GetViewMode()==VMI_Lit;
    }

    // The usual 3D widget is part of the disabled scene pass. Draw its screen-space
    // guides here. Native hit proxies and the editor still own the transformation.
    void DrawAxes(FCanvas& Canvas,const FSceneView& View,FLevelEditorViewportClient& V)
    {
        if (V.IsInGameView() || !GEditor || !GEditor->GetSelectedActorCount() ||
            !View.Family->EngineShowFlags.ModeWidgets || V.GetWidgetMode()==UE::Widget::WM_None) return;
        const FVector Pivot=V.GetWidgetLocation();
        FVector2D Center;
        if (!View.WorldToPixel(Pivot,Center)) return;
        const FMatrix Axes=V.GetWidgetCoordSystem();
        const double Scale=View.WorldToScreen(Pivot).W * 4.0 *
            FMath::Tan(FMath::DegreesToRadians(HorizontalFov*.5))/FMath::Max(1,Size.X);
        const FLinearColor Colors[]={FLinearColor(.94f,.035f,.025f),FLinearColor(.12f,.8f,.045f),FLinearColor(.035f,.29f,1.f)};
        const FVector Directions[]={Axes.GetUnitAxis(EAxis::X),Axes.GetUnitAxis(EAxis::Y),Axes.GetUnitAxis(EAxis::Z)};
        for(int I=0;I<3;++I)
        {
            const FLinearColor Color=(uint32(V.GetCurrentWidgetAxis())&(1u<<I)) ? FLinearColor::Yellow : Colors[I];
            auto Line=[&](FVector2D A,FVector2D B) {
                FCanvasLineItem Item(A,B);
                Item.SetColor(Color);
                Item.LineThickness=2.f;
                Canvas.DrawItem(Item);
            };
            FVector2D Tip;
            if (V.GetWidgetMode()==UE::Widget::WM_Rotate)
            {
                FVector2D Prev=FVector2D::ZeroVector;
                bool bValid=false;
                for(int Step=0;Step<=48;++Step)
                {
                    const double Angle=Step*UE_DOUBLE_PI/24.;
                    const FVector P=Pivot+Scale*48.*(Directions[(I+1)%3]*FMath::Cos(Angle)+Directions[(I+2)%3]*FMath::Sin(Angle));
                    const bool bNext=View.WorldToPixel(P,Tip);
                    if (bValid && bNext) Line(Prev,Tip);
                    bValid=bNext;
                    if (bNext) Prev=Tip;
                }
            }
            else if (View.WorldToPixel(Pivot+Scale*35.*Directions[I],Tip))
            {
                Line(Center,Tip);
                if (V.GetWidgetMode()==UE::Widget::WM_Scale)
                    Canvas.DrawTile(Tip.X-4,Tip.Y-4,8,8,0,0,1,1,Color,nullptr,false);
                else
                {
                    const FVector2D D=(Tip-Center).GetSafeNormal(), N(-D.Y,D.X);
                    Line(Tip,Tip-D*9+N*4);
                    Line(Tip,Tip-D*9-N*4);
                }
            }
        }
    }

public:
    FIntPoint Size=FIntPoint::ZeroValue;
    FVector Location=FVector::ZeroVector;
    FRotator Rotation=FRotator::ZeroRotator;
    float HorizontalFov=90;
    bool bPresented=false;
    uint32 Skipped=0;
    TAtomic<uint32> BasePasses{0};

    FViewportOutput(const FAutoRegister& Init, const TSharedPtr<FLevelEditorViewportClient>& Client)
        : FSceneViewExtensionBase(Init), Target(Client) {}
    void Detach() { Target.Reset(); Display.Reset(); }
    void SetImage(UTexture2D* Image) { Display=Image; }
#if ENGINE_MINOR_VERSION == 6
    // Run after the other extensions have read the scene during view setup.
    int32 GetPriority() const override { return MIN_int32; }
#endif
    void SetupViewFamily(FSceneViewFamily&) override {}
    void SetupView(FSceneViewFamily& Family, FSceneView& View) override
    {
        if (!IsColorTarget(Family) || View.bIsSceneCapture || !View.IsPerspectiveProjection() ||
            GEngine->IsStereoscopic3D(Target.Pin()->Viewport)) return;
        Family.EngineShowFlags.SetRendering(false);
        Size=View.UnscaledViewRect.Size();
        Location=View.ViewLocation;
        Rotation=View.ViewRotation;
#if ENGINE_MINOR_VERSION >= 8
        const auto& Projection=View.ViewMatrices.GetViewToClip();
#else
        const auto& Projection=View.ViewMatrices.GetProjectionMatrix();
#endif
        HorizontalFov=float(FMath::RadiansToDegrees(2.*FMath::Atan(1./Projection.M[0][0])));
#if ENGINE_MINOR_VERSION == 6
        // UE 5.6 SceneRenderBuilder reads ActiveRenderers[0] even when the
        // only family is disabled. Skip submission of this color family only.
        // BeginRenderViewFamily is normally called by that same builder.
        BeginRenderViewFamily(Family);
        Family.Scene=nullptr;
#endif
    }

    void BeginRenderViewFamily(FSceneViewFamily& Family) override
    {
        if (!IsColorTarget(Family) || Family.Views.Num()!=1 || Family.EngineShowFlags.Rendering) return;
        auto V=Target.Pin();
        const FSceneView& View=*Family.Views[0];
        const FIntRect Rect=View.UnscaledViewRect;
        if (!V || Rect.Width()<=0 || Rect.Height()<=0) return;
        ++Skipped;
        FCanvas Canvas(V->Viewport,nullptr,V->GetWorld(),View.GetFeatureLevel());
        Canvas.SetRenderTargetRect(FIntRect(FIntPoint::ZeroValue,V->Viewport->GetSizeXY()));
        UTexture2D* Image=Display.Get();
        if (!Image || !Image->GetResource() || Rect.Size()!=V->Viewport->GetSizeXY())
            Canvas.Clear(FLinearColor::Black);
        if (Image && Image->GetResource())
        {
            Canvas.DrawTile(Rect.Min.X,Rect.Min.Y,Rect.Width(),Rect.Height(),0,0,1,1,
                FLinearColor::White,Image->GetResource(),false);
            bPresented=true;
            DrawAxes(Canvas,View,*V);
        }
        Canvas.Flush_GameThread();
    }

    void PreRenderBasePass_RenderThread(FRDGBuilder&,bool) override { ++BasePasses; }
};
}
