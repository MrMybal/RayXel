#pragma once

#include "CoreMinimal.h"
#include "Engine/StaticMesh.h"
#include "EngineUtils.h"
#include "Components/InstancedStaticMeshComponent.h"
#include "Components/DirectionalLightComponent.h"
#include "Components/RectLightComponent.h"
#include "Components/SpotLightComponent.h"
#include "Materials/MaterialInterface.h"
#include "Materials/Material.h"
#include "Materials/MaterialExpressionConstant.h"
#include "Materials/MaterialExpressionConstant3Vector.h"
#include "Materials/MaterialExpressionTextureSample.h"
#include "Engine/Texture2D.h"
#include "StaticMeshResources.h"
#include "Serialization/BufferArchive.h"

namespace RayXelEditor
{
// UE (X forward, Z up, cm) -> RayXel (Y up, camera looking down -Z, metres).
inline FVector Basis(const FVector& V) { return FVector(V.Y, V.Z, -V.X); }

class FSceneWriter
{
    FArchive& File;
    int32 NextMesh = 0;
    TMap<UStaticMesh*, TArray<int32>> Cache;
    void UInt(uint32 X) { File << X; }
    void Real(double V) { float X = float(V); File << X; }
    void Vec(FVector V) { Real(V.X); Real(V.Y); Real(V.Z); }
    void RGB(FLinearColor C) { Real(C.R); Real(C.G); Real(C.B); }

    TMap<UTexture*, uint32> Images;
    uint32 Image(UMaterialInterface* M)
    {
        if (!M) return MAX_uint32;
        UTexture* Map = nullptr;
        for (const TCHAR* Name : {TEXT("BaseColor"),TEXT("Base Color"),TEXT("BaseColorTexture"),
                                  TEXT("Albedo"),TEXT("Diffuse"),TEXT("DiffuseTexture")})
            if (M->GetTextureParameterValue(FHashedMaterialParameterInfo(FName(Name)),Map) && Map) break;
        if (!Map && M->GetMaterial())
        {
            if (auto* Inputs=M->GetMaterial()->GetEditorOnlyData())
                if (auto* Sample=Cast<UMaterialExpressionTextureSample>(Inputs->BaseColor.Expression))
                    Map=Sample->Texture;
        }
        auto* Tex=Cast<UTexture2D>(Map);
        if (!Tex) return MAX_uint32;
        if (const auto* Cached=Images.Find(Map)) return *Cached;
        auto& Source=Tex->Source;
        const int32 W=Source.GetSizeX(), H=Source.GetSizeY();
        TArray64<uint8> Pixels;
        if (!Source.IsValid() || W<=0 || H<=0 || W>8192 || H>8192 || Source.GetFormat()!=TSF_BGRA8 ||
            !Source.GetMipData(Pixels,0) || Pixels.Num()!=int64(W)*H*4) return MAX_uint32;
        const int32 Step=FMath::DivideAndRoundUp(FMath::Max(W,H),2048);
        UInt(5); UInt(FMath::DivideAndRoundUp(W,Step)); UInt(FMath::DivideAndRoundUp(H,Step)); UInt(Tex->SRGB?1u:0u);
        int64 Dst=0;
        for (int32 Y=0; Y<H; Y+=Step)
            for (int32 X=0; X<W; X+=Step)
            {
                const int64 Src=(int64(Y)*W+X)*4;
                Swap(Pixels[Src],Pixels[Src+2]);
                if (Src!=Dst) FMemory::Memcpy(Pixels.GetData()+Dst,Pixels.GetData()+Src,4);
                Dst+=4;
            }
        File.Serialize(Pixels.GetData(),Dst);
        const uint32 Id=Images.Num();
        Images.Add(Map,Id);
        return Id;
    }
    void Material(UMaterialInterface* M, uint32 Texture)
    {
        FLinearColor Base(.54f, .54f, .54f), Emission(0,0,0);
        float Roughness = .5f, Metallic = 0, Power = 1;
        if (M)
        {
            if (auto* Root=M->GetMaterial())
            {
                if (auto* Inputs=Root->GetEditorOnlyData())
                {
                    if (Inputs->BaseColor.UseConstant) Base=FLinearColor(Inputs->BaseColor.Constant);
                    if (auto* Color=Cast<UMaterialExpressionConstant3Vector>(Inputs->BaseColor.Expression)) Base=Color->Constant;
                    if (auto* R=Cast<UMaterialExpressionConstant>(Inputs->Roughness.Expression)) Roughness=R->R;
                    if (auto* V=Cast<UMaterialExpressionConstant>(Inputs->Metallic.Expression)) Metallic=V->R;
                    if (auto* E=Cast<UMaterialExpressionConstant3Vector>(Inputs->EmissiveColor.Expression)) Emission=E->Constant;
                }
            }
            if (Texture!=MAX_uint32) Base=FLinearColor::White;
            for (const TCHAR* Name : {TEXT("BaseColor"), TEXT("Base Color"), TEXT("Color"), TEXT("Tint")})
                if (M->GetVectorParameterValue(FHashedMaterialParameterInfo(FName(Name)), Base)) break;
            M->GetScalarParameterValue(FHashedMaterialParameterInfo(TEXT("Roughness")), Roughness);
            M->GetScalarParameterValue(FHashedMaterialParameterInfo(TEXT("Metallic")), Metallic);
            M->GetVectorParameterValue(FHashedMaterialParameterInfo(TEXT("EmissiveColor")), Emission);
            M->GetScalarParameterValue(FHashedMaterialParameterInfo(TEXT("EmissiveStrength")), Power);
        }
        RGB(Base); Real(FMath::Clamp(Metallic,0.f,1.f)); Real(FMath::Clamp(Roughness,.001f,1.f));
        Real(1.5); Real(0); Real(0); RGB(Emission * Power); Real(.05); UInt(Texture);
    }

    TArray<int32> Geometry(UStaticMesh* Mesh)
    {
        TArray<int32> Parts;
        const FStaticMeshRenderData* Data = Mesh->GetRenderData();
        if (!Data || !Data->LODResources.Num()) return Parts;
        const FStaticMeshLODResources& LOD = Data->LODResources[0];
        const auto& P = LOD.VertexBuffers.PositionVertexBuffer;
        const auto& V = LOD.VertexBuffers.StaticMeshVertexBuffer;
        if (!P.GetNumVertices() || !P.GetVertexData() || !LOD.IndexBuffer.GetNumIndices()) return Parts;
        const FIndexArrayView Indices = LOD.IndexBuffer.GetArrayView();
        if (!Indices.Num()) return Parts;
        for (const FStaticMeshSection& S : LOD.Sections)
        {
            if (!S.NumTriangles || S.FirstIndex + S.NumTriangles*3 > uint32(Indices.Num()))
            {
                Parts.Add(INDEX_NONE);
                continue;
            }
            const uint32 First = S.MinVertexIndex;
            const uint32 Count = S.MaxVertexIndex - First + 1;
            Parts.Add(NextMesh++);
            UInt(1); UInt(Count); UInt(S.NumTriangles*3);
            // Object space remains UE local here. The instance matrix below
            // applies the basis change and cm -> m conversion exactly once.
            for (uint32 I=First; I<=S.MaxVertexIndex; ++I)
            {
                Vec(FVector(P.VertexPosition(I)) * .01);
                Vec(FVector(V.VertexTangentZ(I)));
                const FVector2f UV = V.GetNumTexCoords() ? V.GetVertexUV(I,0) : FVector2f::ZeroVector;
                Real(UV.X); Real(UV.Y);
            }
            for (uint32 I=S.FirstIndex; I<S.FirstIndex + S.NumTriangles*3; I+=3)
            {
                uint32 A=Indices[I], B=Indices[I+1], C=Indices[I+2];
                FVector3f Face = FVector3f::CrossProduct(P.VertexPosition(B)-P.VertexPosition(A), P.VertexPosition(C)-P.VertexPosition(A));
                if (FVector3f::DotProduct(Face, V.VertexTangentZ(A)) > 0) Swap(B,C);
                UInt(A-First); UInt(B-First); UInt(C-First);
            }
            Triangles += S.NumTriangles;
        }
        return Parts;
    }

    void Instance(UStaticMeshComponent* Component, const FTransform& Xform)
    {
        UStaticMesh* Mesh = Component->GetStaticMesh();
        if (!Mesh || Mesh->IsCompiling() || FMath::Abs(Xform.GetDeterminant()) < 1.e-12) return;
        // Engine sky domes are unlit procedural backgrounds. Importing the
        // sphere as an opaque grey mesh would block all environmental light.
        const FString Name = Mesh->GetName();
        if (Name.Contains(TEXT("SkySphere")) || Name.Contains(TEXT("Sky_Sphere")) ||
            Name.Contains(TEXT("SkyDome")) || Name.Contains(TEXT("Sky_Dome"))) return;
        if (!Cache.Contains(Mesh)) Cache.Add(Mesh, Geometry(Mesh));
        const auto& Parts = Cache.FindChecked(Mesh);
        if (!Parts.Num()) return;
        const auto& LOD = Mesh->GetRenderData()->LODResources[0];
        const uint32 ObjectId = ++Instances;
        for (int32 Section=0; Section<Parts.Num(); ++Section)
        {
            if (Parts[Section] == INDEX_NONE) continue;
            UMaterialInterface* Mat=Component->GetMaterial(LOD.Sections[Section].MaterialIndex);
            if (Mat && Mat->GetMaterial() && Mat->GetMaterial()->bIsSky) continue;
            uint32 Texture=Image(Mat);
            UInt(2); UInt(Parts[Section]); UInt(ObjectId);
            for (EAxis::Type Axis : {EAxis::X, EAxis::Y, EAxis::Z})
            {
                Vec(Basis(Xform.GetScaledAxis(Axis))); Real(0);
            }
            Vec(Basis(Xform.GetTranslation()) * .01); Real(1);
            Material(Mat,Texture);
        }
    }

    void Light(ULightComponent* L)
    {
        auto* Sun = Cast<UDirectionalLightComponent>(L);
        auto* Spot = Cast<USpotLightComponent>(L);
        auto* Rect = Cast<URectLightComponent>(L);
        auto* Point = Cast<UPointLightComponent>(L);
        if (!Sun && !Rect && !Point) return;
        UInt(3); UInt(Sun ? 0 : Rect ? 2 : Spot ? 3 : 1);
        Vec(Basis(L->GetComponentLocation())*.01);
        Vec(Basis(L->GetForwardVector())); Vec(Basis(L->GetRightVector()));
        RGB(L->GetLightColor());
        float Width = Rect ? FMath::Max(.001f,Rect->SourceWidth*.01f) : 1;
        float Height = Rect ? FMath::Max(.001f,Rect->SourceHeight*.01f) : 1;
        float Outer = Spot ? FMath::Cos(FMath::DegreesToRadians(Spot->OuterConeAngle)) : .75f;
        float Intensity = L->Intensity;
        if (const auto* Local = Cast<ULocalLightComponent>(L))
        {
            if (Local->IntensityUnits == ELightUnits::Lumens)
                Intensity /= Rect ? PI : Spot ? FMath::Max(.001f,2*PI*(1-Outer)) : 4*PI;
            if (Rect) Intensity /= Width*Height;
        }
        Real(Intensity); Real(Sun ? FMath::DegreesToRadians(Sun->LightSourceAngle*.5f) :
                              Point ? Point->SourceRadius*.01f : 0);
        Real(Width); Real(Height);
        Real(Spot ? FMath::Cos(FMath::DegreesToRadians(Spot->InnerConeAngle)) : .9f);
        Real(Outer);
        ++Lights;
    }
public:
    uint32 Instances = 0, Lights = 0;
    uint64 Triangles = 0;
    explicit FSceneWriter(FArchive& Ar) : File(Ar) {}
    void Write(UWorld* World, float Sky, bool OnlyTestActors)
    {
        UInt(0x32445852u); UInt(4); RGB(FLinearColor(Sky,Sky,Sky));
        for (TActorIterator<AActor> It(World); It; ++It)
        {
            if (It->IsHiddenEd() || (OnlyTestActors && !It->Tags.Contains(TEXT("RayXelTest")))) continue;
            TInlineComponentArray<USceneComponent*> Components;
            It->GetComponents(Components);
            for (USceneComponent* C : Components)
            {
                if (!C->IsRegistered() || !C->IsVisible()) continue;
                if (auto* ISM = Cast<UInstancedStaticMeshComponent>(C))
                {
                    for (int32 I=0; I<ISM->GetInstanceCount(); ++I)
                    {
                        FTransform Transform;
                        if (ISM->GetInstanceTransform(I, Transform, true)) Instance(ISM,Transform);
                    }
                }
                else if (auto* Mesh = Cast<UStaticMeshComponent>(C)) Instance(Mesh, C->GetComponentTransform());
                else if (auto* L = Cast<ULightComponent>(C)) Light(L);
            }
        }
        UInt(0);
    }
};
}
