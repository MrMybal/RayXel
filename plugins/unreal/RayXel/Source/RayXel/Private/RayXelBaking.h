#pragma once

#include "MaterialDomain.h"
#include "StaticMeshAttributes.h"
#include "MeshDescription.h"
#include "IMaterialBakingModule.h"
#include "MaterialBakingStructures.h"
#include "MaterialUtilities.h"
#include "LandscapeComponent.h"
#include "LandscapeProxy.h"
#include "LandscapeDataAccess.h"
#include "Materials/Material.h"
#include "Materials/MaterialExpressionTextureSample.h"
#include "Materials/MaterialExpressionVectorParameter.h"
#include "Materials/MaterialExpressionScalarParameter.h"
#include "Materials/MaterialExpressionConstant.h"
#include "Materials/MaterialExpressionConstant3Vector.h"
#include "RHI.h"

namespace RayXelEditor
{
// These CPU images survive resizes and actor-only syncs. Explicit Render/Sync
// invalidates them, including edits to parent materials and landscape layers.
struct FBakedSurface
{
    int32 Size=0;
    TArray<FColor> Base,Normal,ORM,GlowMap;
    float Opacity=1.f;
    FLinearColor Emission=FLinearColor::Black;
    int64 Bytes() const { return int64(Base.Num()+Normal.Num()+ORM.Num()+GlowMap.Num())*sizeof(FColor); }
};

struct FBakeCache
{
    TMap<TWeakObjectPtr<UObject>,TSharedPtr<FBakedSurface>> Items;
    int64 Used=0;
    void Reset() { Items.Reset(); Used=0; }
    void Forget(UObject* Key)
    {
        TSharedPtr<FBakedSurface> Data;
        if (Items.RemoveAndCopyValue(Key,Data) && Data) Used-=Data->Bytes();
    }
    void Remember(UObject* Key,const TSharedPtr<FBakedSurface>& Data)
    {
        if (Data && Used+Data->Bytes()<=256ll*1024*1024)
        {
            Items.Add(Key,Data);
            Used+=Data->Bytes();
        }
    }

    static bool NeedsBake(UMaterial* Root)
    {
        const auto* Inputs=Root->GetEditorOnlyData();
        if (!Inputs || Root->MaterialDomain!=MD_Surface || Root->bIsSky) return false;
        if (Root->bUseMaterialAttributes || Inputs->MaterialAttributes.Expression ||
            Inputs->Opacity.Expression || Inputs->FrontMaterial.Expression || Inputs->OpacityMask.Expression ||
            Inputs->AmbientOcclusion.Expression) return true;
        auto Simple=[](const UMaterialExpression* E)
        {
            if (!E || E->IsA<UMaterialExpressionConstant>() || E->IsA<UMaterialExpressionScalarParameter>() ||
                E->IsA<UMaterialExpressionConstant3Vector>() || E->IsA<UMaterialExpressionVectorParameter>()) return true;
            auto* Sample=Cast<UMaterialExpressionTextureSample>(E);
            return Sample && !Sample->Coordinates.Expression && Sample->ConstCoordinate==0;
        };
        return !Simple(Inputs->BaseColor.Expression) || !Simple(Inputs->Normal.Expression) ||
            !Simple(Inputs->Roughness.Expression) || !Simple(Inputs->Metallic.Expression) ||
            Cast<UMaterialExpressionTextureSample>(Inputs->Roughness.Expression) ||
            Cast<UMaterialExpressionTextureSample>(Inputs->Metallic.Expression) ||
            (Inputs->EmissiveColor.Expression && !Inputs->EmissiveColor.Expression->IsA<UMaterialExpressionConstant3Vector>());
    }

    TSharedPtr<FBakedSurface> Material(UMaterialInterface* Material,int32 Size,double WorldPeriod=0,FMeshData* Section=nullptr)
    {
        if (!Section && WorldPeriod==0)
            if (auto* Cached=Items.Find(Material)) return *Cached;
        auto* Root=Material->GetMaterial();
        if (!Root || !NeedsBake(Root) || GUsingNullRHI || !FApp::CanEverRender()) return {};
        const bool Masked=Material->GetBlendMode()==BLEND_Masked;
        const bool Translucent=IsTranslucentBlendMode(Material->GetBlendMode());
        if (!Masked && !Translucent && Material->GetBlendMode()!=BLEND_Opaque) return {};
        auto& Module=FModuleManager::LoadModuleChecked<IMaterialBakingModule>("MaterialBaking");
        FMaterialData Request;
        Request.Material=Material;
        Request.bPerformShrinking=false;
        Request.bPerformBorderSmear=Section!=nullptr;
        Request.bTangentSpaceNormal=true;
        const FIntPoint Extent(Size,Size);
        for (auto P:{MP_BaseColor,MP_Normal,MP_Roughness,MP_Metallic,MP_AmbientOcclusion})
            Request.PropertySizes.Add(P,Extent);
        if (Translucent) Request.PropertySizes.Add(MP_Opacity,Extent);
        if (Masked) Request.PropertySizes.Add(MP_OpacityMask,Extent);
        if (Root->IsPropertyConnected(MP_EmissiveColor) || Root->bUseMaterialAttributes)
            Request.PropertySizes.Add(MP_EmissiveColor,Extent);
        // A UV0 quad evaluates material functions, texture operations, layer
        // blends and instance overrides without changing assets in the project.
        FMeshData Quad;
        FMeshDescription Tile;
        if (WorldPeriod>0)
        {
            // MaterialBaking reconstructs Absolute World Position from original
            // vertices only when given mesh data. A default UV quad loses it.
            FStaticMeshAttributes Attr(Tile);
            Attr.Register();
            auto UV=Attr.GetVertexInstanceUVs();
            UV.SetNumChannels(1);
            const auto Group=Tile.CreatePolygonGroup();
            TArray<FVertexInstanceID> Corners;
            for (const FVector2f P:{FVector2f(0,0),FVector2f(1,0),FVector2f(1,1),FVector2f(0,1)})
            {
                const auto Vertex=Tile.CreateVertex();
                Attr.GetVertexPositions()[Vertex]=FVector3f(P.X*float(WorldPeriod),P.Y*float(WorldPeriod),0);
                const auto Corner=Tile.CreateVertexInstance(Vertex);
                UV.Set(Corner,0,P);
                Attr.GetVertexInstanceNormals()[Corner]=FVector3f(0,0,1);
                Attr.GetVertexInstanceTangents()[Corner]=FVector3f(1,0,0);
                Attr.GetVertexInstanceBinormalSigns()[Corner]=1;
                Attr.GetVertexInstanceColors()[Corner]=FVector4f(1,1,1,1);
                Corners.Add(Corner);
            }
            Tile.CreatePolygon(Group,Corners);
            Quad.MeshDescription=&Tile;
            Quad.MaterialIndices.Add(Group.GetValue());
        }
        TArray<FBakeOutput> Results;
        Module.BakeMaterials(TArray<FMaterialData*>{&Request},TArray<FMeshData*>{Section ? Section:&Quad},Results);
        if (Results.Num()!=1) return {};
        FBakeOutput& Out=Results[0];
        const int32 Count=Size*Size;
        for (auto& Entry:Request.PropertySizes)
        {
            auto* Data=Out.PropertyData.Find(Entry.Key);
            // Border smearing may collapse a uniform channel to a single texel.
            if (Data && Data->Num()==1)
            {
                const FColor Constant=(*Data)[0];
                Data->Init(Constant,Count);
            }
            if (!Data || Data->Num()!=Count)
            {
                UE_LOG(LogTemp,Warning,TEXT("RayXel bake missing channel %d (%d pixels)"),int32(Entry.Key),Data ? Data->Num():0);
                return {};
            }
        }
        if (Section)
        {
            const auto& Pixels=Out.PropertyData.FindChecked(MP_BaseColor);
            const auto& Normals=Out.PropertyData.FindChecked(MP_Normal);
            auto Valid=[](FColor P){return P.R!=255 || P.G!=0 || P.B!=255;};
            if (!Pixels.ContainsByPredicate(Valid) && !Normals.ContainsByPredicate(Valid))
            {
                UE_LOG(LogTemp,Warning,TEXT("RayXel empty mesh bake %s"),*Material->GetName());
                return {};
            }
        }
        auto Surface=MakeShared<FBakedSurface>();
        Surface->Size=Size;
        Surface->Base=MoveTemp(Out.PropertyData.FindChecked(MP_BaseColor));
        Surface->Normal=MoveTemp(Out.PropertyData.FindChecked(MP_Normal));
        Surface->ORM.SetNumUninitialized(Count);
        const auto& AO=Out.PropertyData.FindChecked(MP_AmbientOcclusion);
        const auto& Rough=Out.PropertyData.FindChecked(MP_Roughness);
        const auto& Metal=Out.PropertyData.FindChecked(MP_Metallic);
        const auto* Alpha=Out.PropertyData.Find(MP_OpacityMask);
        const auto* Opacity=Out.PropertyData.Find(MP_Opacity);
        const bool LinearOpacity=Opacity && Module.IsLinearBake(MP_Opacity);
        int64 OpacitySum=0;
        const auto* Glow=Out.PropertyData.Find(MP_EmissiveColor);
        const bool bLinear=Module.IsLinearBake(MP_Roughness);
        const bool bBaseLinear=Module.IsLinearBake(MP_BaseColor);
        const float Clip=Material->GetOpacityMaskClipValue();
        FVector Sum=FVector::ZeroVector;
        for (int32 I=0;I<Count;++I)
        {
            auto& C=Surface->Base[I];
            if (bBaseLinear) C=C.ReinterpretAsLinear().ToFColorSRGB();
            C.A=(!Alpha || (*Alpha)[I].R>=255.f*Clip) ? 255:0;
            if (Opacity)
            {
                C.A=LinearOpacity ? (*Opacity)[I].R : FLinearColor((*Opacity)[I]).ToFColor(false).R;
                OpacitySum+=C.A;
            }
            FColor Channels(AO[I].R,Rough[I].R,Metal[I].R,255);
            Surface->ORM[I]=bLinear ? Channels:FLinearColor(Channels).ToFColor(false);
            if (Glow) Sum+=FVector((*Glow)[I].R,(*Glow)[I].G,(*Glow)[I].B);
        }
        if (Opacity) Surface->Opacity=float(OpacitySum/(255.*Count));
        Sum*=Out.EmissiveScale/(255.*Count);
        Surface->Emission=FLinearColor(float(Sum.X),float(Sum.Y),float(Sum.Z));
        if (Glow && Glow->Num()==Count && Out.EmissiveScale>0 &&
            Glow->ContainsByPredicate([&](FColor C){return C!=(*Glow)[0];}))
        {
            Surface->GlowMap=*Glow;
            Surface->Emission=FLinearColor::White*Out.EmissiveScale;
        }
        if (!Section && WorldPeriod==0) Remember(Material,Surface);
        return Surface;
    }

    TSharedPtr<FBakedSurface> Terrain(ALandscapeProxy* Proxy,int32 Size)
    {
        if (auto* Cached=Items.Find(Proxy)) return *Cached;
        if (GUsingNullRHI || !FApp::CanEverRender()) return {};
        // One top-down atlas per proxy. This also includes Nanite terrain in
        // the bake and avoids warming up a separate scene view for every patch.
        auto Surface=MakeShared<FBakedSurface>();
        Surface->Size=Size;
        using P=EFlattenMaterialProperties;
        FFlattenMaterial Atlas;
        Atlas.RenderSize=FIntPoint(Size,Size);
        for (auto Channel:{P::Diffuse,P::Roughness,P::Metallic})
            Atlas.SetPropertySize(Channel,Atlas.RenderSize);
        if (!FMaterialUtilities::ExportLandscapeMaterial(Proxy,Atlas)) return {};
        Surface->Base=MoveTemp(Atlas.GetPropertySamples(P::Diffuse));
        const auto& Rough=Atlas.GetPropertySamples(P::Roughness);
        const auto& Metal=Atlas.GetPropertySamples(P::Metallic);
        const int32 Count=Size*Size;
        if (Surface->Base.Num()!=Count) return {};
        for (auto& C:Surface->Base) C.A=255;
        if (Rough.Num()==Count && Metal.Num()==Count)
        {
            Surface->ORM.SetNumUninitialized(Count);
            for (int32 I=0;I<Count;++I)
                Surface->ORM[I]=FColor(255,Rough[I].R,Metal[I].R,255);
        }
        Remember(Proxy,Surface);
        return Surface;
    }
};
}
