    // UV-only bakes lose world coordinates, vertex colors and custom data.
    // Use the same render vertices as the BLAS, baking into the lightmap UVs.
    TMap<TWeakObjectPtr<UMaterial>,bool> Contexts;
    bool NeedsContext(UMaterialInterface* Material)
    {
        auto* Root=Material ? Material->GetMaterial():nullptr;
        if (!Root || !Settings.BakeMaterials || !FBakeCache::NeedsBake(Root)) return false;
        if (const auto* Known=Contexts.Find(Root)) return *Known;
        TArray<UMaterialExpression*> Nodes;
        // Ignore unused nodes in a parent material. Only connected properties
        // can require object-specific baking, including nested functions.
        Root->GetAllReferencedExpressions(Nodes,nullptr,ERHIFeatureLevel::Num,EMaterialQualityLevel::Num,ERHIShadingPath::Num,true);
        bool Found=false;
        for (auto* Node:Nodes)
        {
            if (!Node) continue;
            const auto Class=Node->GetClass()->GetName();
            if (Class.Contains(TEXT("WorldPosition")) || Class.Contains(TEXT("ObjectPosition")) ||
                Class.Contains(TEXT("ActorPosition")) || Class.Contains(TEXT("VertexColor")) ||
                Class.Contains(TEXT("VertexNormalWS")) || Class.Contains(TEXT("PixelNormalWS")) ||
                Class.Contains(TEXT("ObjectBounds")) || Class.Contains(TEXT("LocalPosition")) ||
                Class.Contains(TEXT("ObjectScale")) || Class.Contains(TEXT("ObjectRadius")) ||
                Class.Contains(TEXT("CustomPrimitiveData")))
            {
                Found=true;
                break;
            }
        }
        Contexts.Add(Root,Found);
        return Found;
    }

    bool BakeSection(UStaticMeshComponent* C,const FTransform& Xform,int32 Index,UMaterialInterface* M,FMaps& Maps,int32& Channel)
    {
        UStaticMesh* Mesh=C->GetStaticMesh();
        const auto& LOD=Mesh->GetRenderData()->LODResources[0];
        const auto& S=LOD.Sections[Index];
        const auto& V=LOD.VertexBuffers.StaticMeshVertexBuffer;
        const auto& P=LOD.VertexBuffers.PositionVertexBuffer;
        const auto& Colors=LOD.VertexBuffers.ColorVertexBuffer;
        const auto Indices=LOD.IndexBuffer.GetArrayView();
        if (!V.GetNumTexCoords() || !S.NumTriangles || !P.GetVertexData() ||
            S.FirstIndex+3*S.NumTriangles>uint32(Indices.Num())) return false;
        const int32 Target=FMath::Clamp(Mesh->GetLightMapCoordinateIndex(),0,int32(V.GetNumTexCoords())-1);
        FMeshDescription Tile;
        FStaticMeshAttributes Attr(Tile);
        Attr.Register();
        auto UV=Attr.GetVertexInstanceUVs();
        const int32 Channels=FMath::Min(int32(V.GetNumTexCoords()),6);
        if (Target>=Channels) return false;
        UV.SetNumChannels(Channels);
        const auto Group=Tile.CreatePolygonGroup();
        TArray<FVertexInstanceID> Tri;
        Tri.Reserve(3);
        TMap<uint32,FVertexID> Points;
        for (uint32 J=0;J<S.NumTriangles;++J)
        {
            Tri.Reset();
            for (uint32 K=0;K<3;++K)
            {
                const uint32 I=Indices[S.FirstIndex+J*3+K];
                auto* Point=Points.Find(I);
                if (!Point)
                {
                    Point=&Points.Add(I,Tile.CreateVertex());
                    Attr.GetVertexPositions()[*Point]=FVector3f(Xform.TransformPosition(FVector(P.VertexPosition(I))));
                }
                const auto Corner=Tile.CreateVertexInstance(*Point);
                for (int32 T=0;T<Channels;++T) UV.Set(Corner,T,V.GetVertexUV(I,T));
                const FVector3f X=V.VertexTangentX(I),Y=V.VertexTangentY(I),Z=V.VertexTangentZ(I);
                Attr.GetVertexInstanceNormals()[Corner]=FVector3f(Xform.TransformVectorNoScale(FVector(Z)*FTransform::GetSafeScaleReciprocal(Xform.GetScale3D())).GetSafeNormal());
                Attr.GetVertexInstanceTangents()[Corner]=FVector3f(Xform.TransformVector(FVector(X)).GetSafeNormal());
                Attr.GetVertexInstanceBinormalSigns()[Corner]=((X^Y)|Z)<0 ? -1.f:1.f;
                const auto Col=I<Colors.GetNumVertices() ? FLinearColor(Colors.VertexColor(I)):FLinearColor::White;
                Attr.GetVertexInstanceColors()[Corner]=FVector4f(Col.R,Col.G,Col.B,Col.A);
                Tri.Add(Corner);
            }
            Tile.CreateTriangle(Group,Tri);
        }
        FMeshData Input;
        Input.MeshDescription=&Tile;
        Input.MaterialIndices.Add(Group.GetValue());
        Input.TextureCoordinateIndex=Target;
        Input.PrimitiveData.Emplace(C);
        // Keep the UV rasterizer at z=0. Transforming the UV quad into
        // object space and back can clip the entire surface at the near plane.
        Input.PrimitiveData->LocalToWorld=FMatrix::Identity;
        Input.PrimitiveData->WorldBounds=Mesh->GetBounds().TransformBy(Xform);
        Input.bMirrored=Xform.GetDeterminant()<0;
        const double Span=Input.PrimitiveData->WorldBounds.BoxExtent.GetMax()*2.;
        const int32 Size=Span>1000 ? FMath::Min(2048,int32(Settings.BakeSize)*2):int32(Settings.BakeSize);
        auto Snapshot=Bakes.Material(M,Size,0,&Input);
        if (!Snapshot) return false;
        Maps=UploadSurface(M,*Snapshot);
        Channel=Target;
        ++ContextBakes;
        UE_LOG(LogTemp,Display,TEXT("RayXel procedural %s section %d UV%d baked at %s"),*M->GetPathName(),Index,Target,*Xform.GetLocation().ToString());
        return true;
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
        bool AllowMask=false;
        for (int32 I=0; I<Component->GetNumMaterials(); ++I)
            if (auto* Mat=Component->GetMaterial(I))
                if (Mat->GetBlendMode()==BLEND_Masked || IsThin(Mat)) { AllowMask=true; break; }
        const auto* Data=Mesh->GetRenderData();
        if (!Data || !Data->LODResources.Num()) return;
        const auto& LOD=Data->LODResources[0];
        TMap<int32,FMaps> Procedural;
        TMap<int32,int32> Channels;
        // A bake per placement also needs its own geometry and textures: not for thousands of instances.
        const auto* ISM=Cast<UInstancedStaticMeshComponent>(Component);
        for (int32 I=0;(!ISM || ISM->GetInstanceCount()<=16) && I<LOD.Sections.Num();++I)
        {
            auto* M=Component->GetMaterial(LOD.Sections[I].MaterialIndex);
            if (!NeedsContext(M)) continue;
            FMaps Result;
            int32 UV=0;
            if (BakeSection(Component,Xform,I,M,Result,UV))
            {
                Procedural.Add(I,Result);
                Channels.Add(I,UV);
            }
            else ++Fallbacks;
        }
        auto& MeshCache=Cache[AllowMask ? 1 : 0];
        if (!Channels.Num() && !MeshCache.Contains(Mesh)) MeshCache.Add(Mesh,Geometry(Mesh,AllowMask));
        const auto Parts=Channels.Num() ? Geometry(Mesh,AllowMask,Channels):MeshCache.FindChecked(Mesh);
        if (!Parts.Num()) return;
        auto& Track=Objects.FindOrAdd(Component);
        Track.Asset=Mesh;
        Track.Contextual|=Channels.Num()!=0;
        const uint32 ObjectId = ++Instances;
        const int64 Before=File->Tell();
        for (int32 Section=0; Section<Parts.Num(); ++Section)
        {
            if (Parts[Section] == INDEX_NONE) continue;
            UMaterialInterface* Mat=Component->GetMaterial(LOD.Sections[Section].MaterialIndex);
            if (Mat && Mat->GetMaterial() && Mat->GetMaterial()->bIsSky) continue;
            const FMaps Maps=Procedural.Contains(Section) ? Procedural.FindChecked(Section):MapsFor(Mat);
            const bool Shadow=Component->CastShadow;
            if (!Track.Placements.Num())
                Track.Parts.Add({Parts[Section],LOD.Sections[Section].MaterialIndex,Mat,Maps.Masked,Shadow,IsThin(Mat)});
            SurfaceTag(Mat,Maps,Shadow); UInt(Parts[Section]); UInt(ObjectId);
            Transform(Xform);
            Material(Mat,Maps);
        }
        if (Before!=File->Tell()) Track.Placements.Add({ObjectId,Xform});
    }
