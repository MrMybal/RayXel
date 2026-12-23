#pragma once

#include "Components/SceneCaptureComponent2D.h"
#include "Engine/TextureRenderTarget2D.h"
#include "UObject/StrongObjectPtr.h"
#include "TextureResource.h"
#include "UnrealClient.h"
#include "RHI.h"

namespace RayXelEditor
{
// One editor-only, scene-linear sky bake at import or when sky lighting is
// edited. No actor, tick, capture on movement or persistent renderer.
struct FSkyCapture
{
    static constexpr int32 Size=512;
    TArray<FFloat16Color> Faces[6];

    bool Read(UWorld* World,FVector Eye,bool Clouds)
    {
        if (!World || !World->Scene || GUsingNullRHI || !FApp::CanEverRender()) return false;
        TStrongObjectPtr<UTextureRenderTarget2D> Target(NewObject<UTextureRenderTarget2D>(
            GetTransientPackage(),NAME_None,RF_Transient));
        Target->InitCustomFormat(Size,Size,PF_FloatRGBA,true);
        Target->UpdateResourceImmediate(true);
        TStrongObjectPtr<USceneCaptureComponent2D> Capture(NewObject<USceneCaptureComponent2D>(
            GetTransientPackage(),NAME_None,RF_Transient));
        Capture->FOVAngle=90.f;
        Capture->bCaptureEveryFrame=false;
        Capture->bCaptureOnMovement=false;
        Capture->bAlwaysPersistRenderingState=false;
        Capture->CaptureSource=SCS_SceneColorHDR;
        Capture->TextureTarget=Target.Get();
        // Empty show-only list excludes all primitives, including terrain,
        // lights' editor icons, movable objects and any coincident geometry.
        Capture->PrimitiveRenderMode=ESceneCapturePrimitiveRenderMode::PRM_UseShowOnlyList;
        TArray<FEngineShowFlagsSetting> Flags;
        auto Set=[&Flags](const TCHAR* Name,bool Value)
        {
            FEngineShowFlagsSetting Flag;
            Flag.ShowFlagName=Name;
            Flag.Enabled=Value;
            Flags.Add(Flag);
        };
        Set(TEXT("Atmosphere"),true);
        Set(TEXT("Cloud"),Clouds);
        Set(TEXT("Fog"),false);
        Set(TEXT("DynamicShadows"),false);
        Set(TEXT("PostProcessing"),false);
        Capture->SetShowFlagSettings(Flags);
        Capture->SetWorldLocation(Eye);
        Capture->RegisterComponentWithWorld(World);
        if (!Capture->IsRegistered()) return false;
        Capture->SetComponentTickEnabled(false);
        // Cloud ray marching can use the first view's projection for the
        // entire tiled UE cube target. Give each face its own view family.
        const FVector X=FVector::ForwardVector,Y=FVector::RightVector,Z=FVector::UpVector;
        const FVector Forward[]={X,-X,Y,-Y,Z,-Z},Up[]={Y,Y,-Z,Z,Y,Y};
        FReadSurfaceDataFlags ReadFlags(RCM_MinMax);
        ReadFlags.SetLinearToGamma(false);
        bool Complete=true;
        for (int32 I=0;I<6 && Complete;++I)
        {
            Capture->SetWorldRotation(FRotationMatrix::MakeFromXZ(Forward[I],Up[I]).ToQuat());
            Capture->CaptureScene();
            auto* Resource=Target->GameThread_GetRenderTargetResource();
            Complete=Resource && Resource->ReadFloat16Pixels(Faces[I],ReadFlags) && Faces[I].Num()==Size*Size;
        }
        Capture->UnregisterComponent();
        if (!Complete) return false;
        // Reject empty captures (e.g. unavailable shaders).
        for (int32 I=0;I<Size*Size;I+=127)
        {
            const FLinearColor C=Faces[CubeFace_PosZ][I].GetFloats();
            if (C.R+C.G+C.B>1.e-6f) return true;
        }
        return false;
    }

    FVector Sample(FVector D) const
    {
        const FVector A=D.GetAbs();
        int32 Index;
        double U,V;
        if (A.X>=A.Y && A.X>=A.Z)
        {
            Index=D.X>0 ? CubeFace_PosX:CubeFace_NegX;
            U=-D.Z/D.X; V=-D.Y/A.X;
        }
        else if (A.Y>=A.Z)
        {
            Index=D.Y>0 ? CubeFace_PosY:CubeFace_NegY;
            U=D.X/A.Y; V=D.Z/D.Y;
        }
        else
        {
            Index=D.Z>0 ? CubeFace_PosZ:CubeFace_NegZ;
            U=D.X/D.Z; V=-D.Y/A.Z;
        }
        const double X=FMath::Clamp((U+1)*Size*.5-.5,0.,double(Size-1));
        const double Y=FMath::Clamp((V+1)*Size*.5-.5,0.,double(Size-1));
        const int32 I=FMath::Min(int32(X),Size-2),J=FMath::Min(int32(Y),Size-2);
        auto Pixel=[this,Index](int32 PX,int32 PY)
        {
            const FLinearColor C=Faces[Index][PY*Size+PX].GetFloats();
            return FVector(C.R,C.G,C.B);
        };
        return FMath::Lerp(FMath::Lerp(Pixel(I,J),Pixel(I+1,J),X-I),
            FMath::Lerp(Pixel(I,J+1),Pixel(I+1,J+1),X-I),Y-J);
    }
};
}
