#pragma once

#include "CoreMinimal.h"
#include "Engine/StaticMesh.h"
#include "EngineUtils.h"
#include "Components/InstancedStaticMeshComponent.h"
#include "Components/DirectionalLightComponent.h"
#include "Components/RectLightComponent.h"
#include "Components/SpotLightComponent.h"
#include "Components/SkyLightComponent.h"
#include "Materials/MaterialInterface.h"
#include "Materials/Material.h"
#include "Materials/MaterialExpressionConstant.h"
#include "Materials/MaterialExpressionConstant3Vector.h"
#include "Materials/MaterialExpressionTextureSample.h"
#include "Materials/MaterialExpressionTextureSampleParameter.h"
#include "Materials/MaterialExpressionVectorParameter.h"
#include "Materials/MaterialExpressionScalarParameter.h"
#include "Materials/MaterialExpressionMultiply.h"
#include "Engine/Texture2D.h"
#include "StaticMeshResources.h"
#include "Serialization/BufferArchive.h"
#include "RayXelAtmosphere.h"
#include "RayXelBaking.h"
#include "Components/SkinnedMeshComponent.h"
#include "Engine/SkinnedAsset.h"
#include "Rendering/SkeletalMeshRenderData.h"
#include "Rendering/SkeletalMeshLODRenderData.h"
#include "Rendering/SkinWeightVertexBuffer.h"
#include "NiagaraComponent.h"
#include "NiagaraSystem.h"
#include "NiagaraEmitter.h"
#include "NiagaraSpriteRendererProperties.h"
#include "NiagaraRibbonRendererProperties.h"
#include "NiagaraSimCache.h"
#include "NiagaraSimCacheFunctionLibrary.h"
#include "UObject/StrongObjectPtr.h"
#include "Misc/Crc.h"

namespace RayXelEditor
{
// UE (X forward, Z up, cm) -> RayXel (Y up, camera looking down -Z, metres).
inline FVector Basis(const FVector& V) { return FVector(V.Y, V.Z, -V.X); }

struct FExportSettings
{
    bool BakeMaterials=true, Landscape=true, Atmosphere=true;
    bool Skin=true,Particles=true,Clouds=true;
    uint32 BakeSize=512;
};

struct FSceneEdits
{
    TSet<TWeakObjectPtr<AActor>> Actors;
    TSet<TWeakObjectPtr<UMaterialInterface>> Materials;
    bool Lights=false,Sky=false;
    bool Any() const { return Actors.Num() || Materials.Num() || Lights || Sky; }
};

class FSceneWriter
{
    FArchive* File=nullptr;
    FBakeCache& Bakes;
    FExportSettings Settings;
    struct FPlacement
    {
        uint32 Id;
        FTransform Transform;
    };
    struct FPart
    {
        int32 Index,Slot;
        TWeakObjectPtr<UMaterialInterface> Material;
        bool Masked;
        bool CastShadow=true,Thin=false;
    };
    struct FFXBatch
    {
        uint32 Id=0,Mesh=0,Atlas=0,Hash=0,Profile=MAX_uint32;
        bool Visible=true;
        TWeakObjectPtr<UMaterialInterface> Material;
    };
    struct FTracked
    {
        TMap<TWeakObjectPtr<UObject>,FFXBatch> FX;
        TWeakObjectPtr<UObject> Asset;
        TArray<FPlacement> Placements;
        TArray<FPart> Parts;
        uint32 Hash=0,Atlas=0,Layout=0;
        bool Visible=true,Probed=false,Contextual=false;
    };
    TMap<TWeakObjectPtr<USceneComponent>,FTracked> Objects;
    TSet<TWeakObjectPtr<USceneComponent>> Animated;
    TStrongObjectPtr<UNiagaraSimCache> Capture;
    uint32 Retired=0;
    bool OnlyTestActors=false;
    float Sky=0;
    FVector Eye=FVector::ZeroVector;
    int32 NextMesh = 0;
    TMap<TWeakObjectPtr<UStaticMesh>, TArray<int32>> Cache[2];
    void UInt(uint32 X) { *File << X; }
    void Real(double V) { float X = float(V); *File << X; }
    void Vec(FVector V) { Real(V.X); Real(V.Y); Real(V.Z); }
    void RGB(FLinearColor C) { Real(C.R); Real(C.G); Real(C.B); }

    enum class EMap { Color, Normal, ORM };
    struct FMaps
    {
        uint32 Color=MAX_uint32, Normal=MAX_uint32, ORM=MAX_uint32, Glow=MAX_uint32;
        bool Masked=false, Baked=false, AlphaTransmission=false;
        float Opacity=1.f;
        FLinearColor Emission=FLinearColor::Black;
    };
    TMap<TWeakObjectPtr<UMaterialInterface>, FMaps> MaterialMaps;
    TMap<ALandscapeProxy*,FMaps> TerrainMaps;
    TMap<TWeakObjectPtr<UMaterialInterface>,FMaps> TiledGround;
    TMap<TWeakObjectPtr<UTexture>, uint32> Images[3];

    static UTexture* SampleTexture(UMaterialInterface* M, UMaterialExpression* Expression)
    {
        auto* Sample=Cast<UMaterialExpressionTextureSample>(Expression);
        if (!Sample) return nullptr;
        UTexture* Map=nullptr;
        if (auto* Param=Cast<UMaterialExpressionTextureSampleParameter>(Sample))
            if (M->GetTextureParameterValue(FHashedMaterialParameterInfo(Param->ParameterName),Map)) return Map;
        return Sample->Texture;
    }

    static UTexture* FindTexture(UMaterialInterface* M, UMaterialExpression* Expression,
                                 std::initializer_list<const TCHAR*> Names)
    {
        if (auto* Direct=SampleTexture(M,Expression)) return Direct;
        if (auto* Mul=Cast<UMaterialExpressionMultiply>(Expression))
        {
            if (auto* A=SampleTexture(M,Mul->A.Expression)) return A;
            if (auto* B=SampleTexture(M,Mul->B.Expression)) return B;
        }
        UTexture* Map=nullptr;
        for (const TCHAR* Name : Names)
            if (M->GetTextureParameterValue(FHashedMaterialParameterInfo(FName(Name)),Map) && Map) return Map;
        return nullptr;
    }

    uint32 Image(UTexture* Map,EMap Role)
    {
        auto* Tex=Cast<UTexture2D>(Map);
        if (!Tex) return MAX_uint32;
        auto& Lookup=Images[int32(Role)];
        if (const auto* Cached=Lookup.Find(Map)) return *Cached;
        auto& Source=Tex->Source;
        const int32 W=Source.GetSizeX(), H=Source.GetSizeY();
        TArray64<uint8> Pixels;
        if (!Source.IsValid() || W<=0 || H<=0 || W>8192 || H>8192 || Source.GetFormat()!=TSF_BGRA8 ||
            !Source.GetMipData(Pixels,0) || Pixels.Num()!=int64(W)*H*4) return MAX_uint32;
        const int32 Step=FMath::DivideAndRoundUp(FMath::Max(W,H),2048);
        const bool SRGB=Role==EMap::Color && Tex->SRGB;
        const bool FlipY=Role==EMap::Normal && Tex->bFlipGreenChannel;
        UInt(5); UInt(FMath::DivideAndRoundUp(W,Step)); UInt(FMath::DivideAndRoundUp(H,Step)); UInt(SRGB?1u:0u);
        int64 Dst=0;
        for (int32 Y=0; Y<H; Y+=Step)
            for (int32 X=0; X<W; X+=Step)
            {
                // Filter the full footprint instead of discarding all but its first texel.
                FColor Pixel;
                if (Step==1) FMemory::Memcpy(&Pixel,Pixels.GetData()+Dst,4);
                else
                {
                    FLinearColor Sum(0,0,0,0);
                    int32 N=0;
                    for (int32 J=Y; J<FMath::Min(Y+Step,H); ++J)
                        for (int32 I=X; I<FMath::Min(X+Step,W); ++I)
                        {
                            FColor Sample;
                            FMemory::Memcpy(&Sample,Pixels.GetData()+(int64(J)*W+I)*4,4);
                            Sum+=SRGB ? FLinearColor(Sample) : Sample.ReinterpretAsLinear();
                            ++N;
                        }
                    Pixel=(Sum/float(N)).ToFColor(SRGB);
                }
                Pixels[Dst]=Pixel.R; Pixels[Dst+1]=FlipY ? 255-Pixel.G : Pixel.G;
                Pixels[Dst+2]=Pixel.B; Pixels[Dst+3]=Pixel.A;
                Dst+=4;
            }
        File->Serialize(Pixels.GetData(),Dst);
        const uint32 Id=TextureCount++;
        Lookup.Add(Map,Id);
        return Id;
    }
    uint32 Pixels(const TArray<FColor>& Data,int32 Size,bool SRGB,bool Tile=false)
    {
        if (Data.Num()!=Size*Size) return MAX_uint32;
        UInt(Tile ? 23u:5u); UInt(Size); UInt(Size); UInt(SRGB ? 1:0);
        TArray<uint8> Bytes;
        Bytes.SetNumUninitialized(Data.Num()*4);
        for (int32 I=0;I<Data.Num();++I)
        {
            Bytes[4*I]=Data[I].R; Bytes[4*I+1]=Data[I].G;
            Bytes[4*I+2]=Data[I].B; Bytes[4*I+3]=Data[I].A;
        }
        File->Serialize(Bytes.GetData(),Bytes.Num());
        return TextureCount++;
    }

    FMaps UploadSurface(UMaterialInterface* M,const FBakedSurface& Snapshot)
    {
        FMaps Maps;
        Maps.Color=Pixels(Snapshot.Base,Snapshot.Size,true);
        Maps.Normal=Pixels(Snapshot.Normal,Snapshot.Size,false);
        Maps.ORM=Pixels(Snapshot.ORM,Snapshot.Size,false);
        Maps.Masked=M->GetBlendMode()==BLEND_Masked;
        Maps.Baked=true;
        Maps.AlphaTransmission=IsTranslucentBlendMode(M->GetBlendMode());
        Maps.Opacity=Snapshot.Opacity;
        Maps.Emission=Snapshot.Emission;
        if (Snapshot.GlowMap.Num()) Maps.Glow=Pixels(Snapshot.GlowMap,Snapshot.Size,false);
        ++BakedCount;
        return Maps;
    }
#include "RayXelProcedural.inl"
    FMaps MapsFor(UMaterialInterface* M)
    {
        // UE uses the engine surface material for an unassigned section.
        if (!M) M=UMaterial::GetDefaultMaterial(MD_Surface);
        if (!M || !M->GetMaterial()) return {};
        if (const auto* Known=MaterialMaps.Find(M)) return *Known;
        FMaps Maps;
        auto* Inputs=M->GetMaterial()->GetEditorOnlyData();
        if (!Inputs) return Maps;
        if (Settings.BakeMaterials && FBakeCache::NeedsBake(M->GetMaterial()))
        {
            if (auto Snapshot=Bakes.Material(M,Settings.BakeSize))
            {
                Maps=UploadSurface(M,*Snapshot);
                MaterialMaps.Add(M,Maps);
                return Maps;
            }
            ++Fallbacks;
        }
        auto* Color=Inputs->BaseColor.UseConstant || !Inputs->BaseColor.Expression ? nullptr : FindTexture(M,Inputs->BaseColor.Expression,
            {TEXT("BaseColor"),TEXT("Base Color"),TEXT("BaseColorTexture"),TEXT("Base Color Texture"),
             TEXT("Albedo"),TEXT("Diffuse"),TEXT("DiffuseTexture")});
        auto* Normal=FindTexture(M,Inputs->Normal.Expression,
            {TEXT("Normal"),TEXT("NormalMap"),TEXT("Normal Map"),TEXT("NormalTexture"),TEXT("Normal Texture")});
        auto* Packed=FindTexture(M,nullptr,{TEXT("ORM"),TEXT("ORMTexture"),TEXT("ORM Map"),
            TEXT("OcclusionRoughnessMetallic"),TEXT("Occlusion Roughness Metallic"),TEXT("AO_Roughness_Metallic")});
        // Unreal texture outputs 2 and 3 are G and B. Do not treat other packed layouts as ORM.
        if (!Packed && Inputs->Roughness.OutputIndex==2 && Inputs->Metallic.OutputIndex==3)
        {
            auto* R=SampleTexture(M,Inputs->Roughness.Expression);
            if (R && R==SampleTexture(M,Inputs->Metallic.Expression)) Packed=R;
        }
        Maps.Color=Image(Color,EMap::Color);
        Maps.Normal=Image(Normal,EMap::Normal);
        Maps.ORM=Image(Packed,EMap::ORM);
        Maps.Masked=M->GetBlendMode()==BLEND_Masked && Maps.Color!=MAX_uint32 &&
            Inputs->OpacityMask.OutputIndex==4 && SampleTexture(M,Inputs->OpacityMask.Expression)==Color;
        MaterialMaps.Add(M,Maps);
        return Maps;
    }

    static bool IsThin(UMaterialInterface* M)
    {
        return M && M->GetMaterial() && M->GetBlendMode()==BLEND_Translucent &&
               M->GetMaterial()->RefractionMethod==RM_None;
    }
    static uint32 SurfaceOptions(UMaterialInterface* M,const FMaps& Maps)
    {
        uint32 Flags=Maps.AlphaTransmission ? 1u:0u;
        if (Maps.Glow!=MAX_uint32) Flags|=32u;
        if (IsThin(M))
            Flags|=M->IsTwoSided() ? 2u:6u;
        return Flags;
    }
    void SurfaceTag(UMaterialInterface* M,const FMaps& Maps,bool CastShadow)
    {
        const uint32 Flags=SurfaceOptions(M,Maps) | (CastShadow ? 0u:8u);
        if (Flags&42u) { UInt(20); UInt(Flags | (Maps.Masked ? 16u:0u)); }
        else UInt(Maps.Masked ? 8 : Maps.AlphaTransmission ? 15 : 6);
    }
    void Material(UMaterialInterface* M, const FMaps& Maps)
    {
        if (!M) M=UMaterial::GetDefaultMaterial(MD_Surface);
        const auto* In=M && M->GetMaterial() ? M->GetMaterial()->GetEditorOnlyData():nullptr;
        // A disconnected Base Color is black. A missing slot instead uses
        // the engine's default surface, resolved identically in MapsFor().
        FLinearColor Base=FLinearColor::Black,Emission=FLinearColor::Black;
        auto Scalar=[M](const auto& Input,float& Value)
        {
            if (Input.UseConstant) { Value=Input.Constant; return true; }
            if (auto* C=Cast<UMaterialExpressionConstant>(Input.Expression)) { Value=C->R; return true; }
            if (auto* P=Cast<UMaterialExpressionScalarParameter>(Input.Expression))
            {
                Value=P->DefaultValue;
                M->GetScalarParameterValue(FHashedMaterialParameterInfo(P->ParameterName),Value);
                return true;
            }
            return false;
        };
        auto Color=[M](const auto& Input,FLinearColor& Value)
        {
            if (Input.UseConstant) { Value=FLinearColor(Input.Constant); return true; }
            if (auto* C=Cast<UMaterialExpressionConstant3Vector>(Input.Expression)) { Value=C->Constant; return true; }
            if (auto* P=Cast<UMaterialExpressionVectorParameter>(Input.Expression))
            {
                Value=P->DefaultValue;
                M->GetVectorParameterValue(FHashedMaterialParameterInfo(P->ParameterName),Value);
                return true;
            }
            float Grey=0;
            if (auto* K=Cast<UMaterialExpressionConstant>(Input.Expression)) Grey=K->R;
            else if (auto* P=Cast<UMaterialExpressionScalarParameter>(Input.Expression))
            {
                Grey=P->DefaultValue;
                M->GetScalarParameterValue(FHashedMaterialParameterInfo(P->ParameterName),Grey);
            }
            else return false;
            Value=FLinearColor(Grey,Grey,Grey);
            return true;
        };
        // The RayXel shader multiplies packed channels by these factors.
        float Roughness=Maps.ORM!=MAX_uint32 ? 1.f:.5f, Metallic=Maps.ORM!=MAX_uint32 ? 1.f:0.f, Power=1;
        if (Maps.Baked)
        {
            Base=FLinearColor::White;
            Emission=Maps.Emission;
            if (Maps.ORM==MAX_uint32) Roughness=.85f;
        }
        else if (In)
        {
            if (Maps.Color!=MAX_uint32) Base=FLinearColor::White;
            else if (!Color(In->BaseColor,Base) && In->BaseColor.Expression)
            {
                for (const TCHAR* Name : {TEXT("BaseColor"),TEXT("Base Color"),TEXT("Color"),TEXT("Tint")})
                    if (M->GetVectorParameterValue(FHashedMaterialParameterInfo(FName(Name)),Base)) break;
            }
            if (!Scalar(In->Roughness,Roughness) && In->Roughness.Expression)
                M->GetScalarParameterValue(FHashedMaterialParameterInfo(TEXT("Roughness")),Roughness);
            if (!Scalar(In->Metallic,Metallic) && In->Metallic.Expression)
                M->GetScalarParameterValue(FHashedMaterialParameterInfo(TEXT("Metallic")),Metallic);
            if (!Color(In->EmissiveColor,Emission) && In->EmissiveColor.Expression)
            {
                M->GetVectorParameterValue(FHashedMaterialParameterInfo(TEXT("EmissiveColor")),Emission);
                M->GetScalarParameterValue(FHashedMaterialParameterInfo(TEXT("EmissiveStrength")),Power);
            }
        }
        // Unreal's dielectric F0 is 0.08 * Specular. Convert it to the
        // equivalent OpenPBR index for constant and parameterized inputs.
        float Specular=.5f;
        if (In) Scalar(In->Specular,Specular);
        const float F0Root=FMath::Sqrt(.08f*FMath::Clamp(Specular,0.f,1.f));
        float Transmission=0,IOR=(1.f+F0Root)/(1.f-F0Root);
        if (M && IsTranslucentBlendMode(M->GetBlendMode()))
        {
            ++Translucent;
            if (M->GetMaterial() && M->GetMaterial()->RefractionMethod==RM_None) IOR=1.001f;
            float Opacity=Maps.AlphaTransmission ? Maps.Opacity : 1.f;
            bool HasOpacity=Maps.AlphaTransmission;
            if (In)
            {
                if (!HasOpacity) HasOpacity=Scalar(In->Opacity,Opacity);
                Scalar(In->Refraction,IOR);
            }
            if (!HasOpacity) M->GetScalarParameterValue(FHashedMaterialParameterInfo(TEXT("Opacity")),Opacity);
            for (auto Key:{TEXT("IOR"),TEXT("IndexOfRefraction"),TEXT("Refraction")})
                if (M->GetScalarParameterValue(FHashedMaterialParameterInfo(FName(Key)),IOR)) break;
            Transmission=1.f-FMath::Clamp(Opacity,0.f,1.f);
            IOR=FMath::Clamp(IOR,1.001f,3.f);
            Metallic=0;
            if (M->GetBlendMode()==BLEND_Additive)
            {
                IOR=1.001f;
                Transmission=1.f;
                Power*=Opacity;
            }
        }
        RGB(Base); Real(FMath::Clamp(Metallic,0.f,1.f)); Real(FMath::Clamp(Roughness,.001f,1.f));
        Real(IOR); Real(Transmission); Real(0); RGB(Emission * Power); Real(.05);
        UInt(Maps.Color); UInt(Maps.Normal); UInt(Maps.ORM);
        if (Maps.Glow!=MAX_uint32) UInt(Maps.Glow);
    }

    TArray<int32> Geometry(UStaticMesh* Mesh,bool AllowMask,const TMap<int32,int32>& Channels={})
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
            UInt(AllowMask ? 7 : 1); UInt(Count); UInt(S.NumTriangles*3);
            // Object space remains UE local here. The instance matrix below
            // applies the basis change and cm -> m conversion exactly once.
            for (uint32 I=First; I<=S.MaxVertexIndex; ++I)
            {
                Vec(FVector(P.VertexPosition(I)) * .01);
                Vec(FVector(V.VertexTangentZ(I)));
                const FVector2f UV = V.GetNumTexCoords() ? V.GetVertexUV(I,Channels.FindRef(Parts.Num()-1)) : FVector2f::ZeroVector;
                Real(UV.X); Real(UV.Y);
            }
            for (uint32 I=S.FirstIndex; I<S.FirstIndex + S.NumTriangles*3; I+=3)
            {
                uint32 A=Indices[I], B=Indices[I+1], C=Indices[I+2];
                FVector3f Face = FVector3f::CrossProduct(P.VertexPosition(B)-P.VertexPosition(A), P.VertexPosition(C)-P.VertexPosition(A));
                // Vulkan determines the front face in BLAS object space,
                // before the instance matrix changes handedness.
                if (FVector3f::DotProduct(Face, V.VertexTangentZ(A)) < 0) Swap(B,C);
                UInt(A-First); UInt(B-First); UInt(C-First);
            }
            Triangles += S.NumTriangles;
        }
        return Parts;
    }

    void Transform(const FTransform& Xform)
    {
        for (EAxis::Type Axis : {EAxis::X, EAxis::Y, EAxis::Z})
        {
            Vec(Basis(Xform.GetScaledAxis(Axis))); Real(0);
        }
        Vec(Basis(Xform.GetTranslation()) * .01); Real(1);
    }

    // The Open World grid is evaluated in world centimetres. A proxy atlas
    // spanning 252 m cannot resolve the thin lines separating metre squares.
    double GroundTile(UMaterialInterface* Material,FMaps& Maps)
    {
        if (!Settings.BakeMaterials || !Material || !Material->GetMaterial() ||
            Material->GetMaterial()->GetPathName()!=TEXT("/Engine/OpenWorldTemplate/LandscapeMaterial/M_ProcGrid.M_ProcGrid"))
            return 0;
        float Cell=0;
        if (!Material->GetScalarParameterValue(FHashedMaterialParameterInfo(TEXT("Tile Scale")),Cell) ||
            !FMath::IsFinite(Cell) || Cell<=UE_SMALL_NUMBER) return 0;
        const double Period=2.*Cell; // Both checker colours repeat after two cells.
        if (const auto* Known=TiledGround.Find(Material)) Maps=*Known;
        else
        {
            const int32 Size=int32(FMath::RoundUpToPowerOfTwo(Settings.BakeSize));
            if (auto Snapshot=Bakes.Material(Material,Size,Period))
            {
                Maps.Color=Pixels(Snapshot->Base,Size,true,true);
                Maps.ORM=Pixels(Snapshot->ORM,Size,false,true);
                Maps.Baked=true;
            }
            TiledGround.Add(Material,Maps);
        }
        return Maps.Baked ? Period:0.;
    }

    void Terrain(ULandscapeComponent* C)
    {
        const int32 Quads=C->ComponentSizeQuads, Stride=Quads+1;
        auto* Heightmap=C->GetHeightmap();
        if (!Heightmap || !Heightmap->Source.IsValid() || Quads<1 || Quads>1024 ||
            FMath::Abs(C->GetComponentTransform().GetDeterminant())<1.e-12) { ++Fallbacks; return; }
        FMaps Maps;
        auto* Proxy=C->GetLandscapeProxy();
        const FIntRect Bounds=Proxy ? Proxy->GetBoundingRect() : FIntRect(0,0,0,0);
        const int32 Tiles=FMath::Max(1,Bounds.Size().GetMax()/Quads);
        const int32 Resolution=FMath::Min(2048,int32(FMath::Min(Settings.BakeSize,256u))*Tiles);
        FIntPoint Offset=FIntPoint::ZeroValue;
        const double Period=GroundTile(C->GetLandscapeMaterial(),Maps);
        if (Period>0) ++TerrainColors;
        else if (Settings.BakeMaterials && Proxy && C->SceneProxy && Bounds.Size().GetMin()>0)
        {
#if ENGINE_MINOR_VERSION >= 7
            Offset=C->GetSectionBase()-Proxy->GetSectionBase()-Bounds.Min;
#else
            Offset=C->GetSectionBase()-Proxy->LandscapeSectionOffset-Bounds.Min;
#endif
            if (auto* Known=TerrainMaps.Find(Proxy)) Maps=*Known;
            else
            {
                if (auto Snapshot=Bakes.Terrain(Proxy,Resolution))
                {
                    Maps.Color=Pixels(Snapshot->Base,Resolution,true);
                    Maps.ORM=Pixels(Snapshot->ORM,Resolution,false);
                    Maps.Baked=true;
                }
                TerrainMaps.Add(Proxy,Maps);
            }
            if (Maps.Baked) ++TerrainColors;
            else ++Fallbacks;
        }
        // Resolved terrain data includes edits, subsection borders and XY offsets.
        FLandscapeComponentDataInterface Data(C,0,false);
        if (!Data.GetRawHeightData()) { ++Fallbacks; return; }
        TArray<uint8> Holes;
        if (auto* Visibility=C->GetVisibilityLayer())
            Data.GetWeightmapTextureData(Visibility,Holes,false,true);
        TArray<uint32> Index;
        Index.Reserve(6*Quads*Quads);
        for (int32 Y=0;Y<Quads;++Y)
            for (int32 X=0;X<Quads;++X)
            {
                const int32 A=Y*Stride+X, B=A+Stride;
                if (Holes.Num()==Stride*Stride &&
                    Holes[A]+Holes[B]+Holes[A+1]+Holes[B+1]>=4*128) continue;
                Index.Add(A); Index.Add(B+1); Index.Add(B);
                Index.Add(A); Index.Add(A+1); Index.Add(B+1);
            }
        if (!Index.Num()) return;
        UInt(1); UInt(Stride*Stride); UInt(Index.Num());
        const double Border=.5/Resolution;
        const auto& Xform=C->GetComponentTransform();
        const FVector Origin=Xform.GetTranslation();
        // Keep UVs small in large worlds. Subtract the same whole number
        // of repeats across the component so interpolation stays continuous.
        const FVector2D Phase=Period>0 ? FVector2D(FMath::Fmod(Origin.X,Period),FMath::Fmod(Origin.Y,Period))
                                       : FVector2D::ZeroVector;
        for (int32 Y=0;Y<Stride;++Y)
            for (int32 X=0;X<Stride;++X)
            {
                const FVector Local=Data.GetLocalVertex(X,Y);
                Vec(Local*.01);
                FVector TX,TY,TZ;
                Data.GetLocalTangentVectors(X,Y,TX,TY,TZ);
                // Landscape normals are pre-scaled. Undo the normal matrix once.
                Vec((TZ*C->GetComponentScale()).GetSafeNormal());
                if (Period>0)
                {
                    const FVector Delta=Xform.TransformVector(Local);
                    Real((Delta.X+Phase.X)/Period); Real((Delta.Y+Phase.Y)/Period);
                }
                else if (Maps.Baked)
                {
                    Real(FMath::Clamp(double(Offset.X+X)/Bounds.Width(),Border,1.-Border));
                    Real(FMath::Clamp(double(Offset.Y+Y)/Bounds.Height(),Border,1.-Border));
                }
                else { Real(double(X)/Quads); Real(double(Y)/Quads); }
            }
        File->Serialize(Index.GetData(),Index.Num()*sizeof(uint32));
        Triangles+=Index.Num()/3;
        UInt(6); UInt(NextMesh++); UInt(++Instances);
        Transform(C->GetComponentTransform());
        Material(C->GetLandscapeMaterial(),Maps);
        ++Terrains;
    }

    void Light(ULightComponent* L,USkyAtmosphereComponent* Atmosphere)
    {
        auto* Sun = Cast<UDirectionalLightComponent>(L);
        auto* Spot = Cast<USpotLightComponent>(L);
        auto* Rect = Cast<URectLightComponent>(L);
        auto* Point = Cast<UPointLightComponent>(L);
        if (!Sun && !Rect && !Point) return;
        UInt(21); UInt(Sun ? 0 : Rect ? 2 : Spot ? 3 : 1);
        Vec(Basis(L->GetComponentLocation())*.01);
        Vec(Basis(L->GetForwardVector())); Vec(Basis(L->GetRightVector()));
        // Includes the actual UE light unit conversion, temperature and IES brightness.
        FLinearColor Energy=L->GetColoredLightBrightness();
        if (Atmosphere && Sun && Sun->bAtmosphereSunLight)
        {
            // The component supplies illuminance above the atmosphere. Match
            // the directional light reaching the ground, including its tint.
            const FSkySnapshot Air(*Atmosphere,Sun,Eye);
            const FVector T=Air.SunTransmittance(Air.Observer);
            Energy*=FLinearColor(float(T.X),float(T.Y),float(T.Z));
        }
        const float Peak=FMath::Max3(Energy.R,Energy.G,Energy.B);
        RGB(Peak>0 ? Energy/Peak : FLinearColor::Black);
        float Width = Rect ? FMath::Max(.001f,Rect->SourceWidth*.01f) : 1;
        float Height = Rect ? FMath::Max(.001f,Rect->SourceHeight*.01f) : 1;
        float Outer = Spot ? FMath::Cos(FMath::DegreesToRadians(Spot->OuterConeAngle)) : .75f;
        float Intensity=Sun ? Peak : Peak*.0001f; // cm² -> m²
        // UE's rectangular light proxy normalizes by half the emitting area.
        if (Rect) Intensity/=(.5f*Width*Height);
        Real(Intensity); Real(Sun ? FMath::DegreesToRadians(Sun->LightSourceAngle*.5f) :
                              Point ? Point->SourceRadius*.01f : 0);
        Real(Width); Real(Height);
        Real(Spot ? FMath::Cos(FMath::DegreesToRadians(Spot->InnerConeAngle)) : .9f);
        Real(Outer);
        const auto* Local=Cast<ULocalLightComponent>(L);
        Real(FMath::Max(0.f,L->IndirectLightingIntensity));
        Real(Local ? FMath::Max(0.f,Local->AttenuationRadius*.01f):0.f);
        UInt(L->CastShadows ? 1u:0u);
        ++Lights;
    }
#include "RayXelAnimation.inl"
#include "RayXelChanges.inl"
public:
    uint32 Instances=0,Lights=0,TextureCount=0,Skins=0,Particles=0,Translucent=0,RibbonSegments=0,FXBaked=0,ContextBakes=0;
    uint64 Triangles=0;
    uint32 Terrains=0, TerrainColors=0, BakedCount=0, Fallbacks=0;
    bool HasAtmosphere=false,HasClouds=false;
    FSceneWriter(FBakeCache& InBakes,const FExportSettings& InSettings)
        : Bakes(InBakes), Settings(InSettings) {}
    void Write(FArchive& Ar,UWorld* World,float InSky,bool Test,FVector InEye)
    {
        File=&Ar;
        Sky=InSky;
        OnlyTestActors=Test;
        Eye=InEye;
        UInt(0x32445852u);
        for (TActorIterator<AActor> It(World); It; ++It)
        {
            if (!Included(*It)) continue;
            TInlineComponentArray<USceneComponent*> Components;
            It->GetComponents(Components);
            for (auto* C:Components)
                if (C->IsRegistered() && C->IsVisible()) Add(C);
        }
        Lighting(World,true);
        InitialTextures=TextureCount;
        UInt(0);
        File=nullptr;
    }
};
}
