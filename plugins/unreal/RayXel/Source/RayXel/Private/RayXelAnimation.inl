// FSceneWriter dynamic geometry. Only the game thread touches UE assets.
    void Skin(USkinnedMeshComponent* C,FTracked& Track)
    {
        auto* Asset=C->GetSkinnedAsset();
        if (!Asset || Asset->IsCompiling() || !C->GetNumBones()) return;
        auto* Data=C->GetSkeletalMeshRenderData();
        if (!Data || !Data->LODRenderData.Num()) return;
        const auto& L=Data->LODRenderData[0];
        const auto* W=C->GetSkinWeightBuffer(0);
        const auto& V=L.StaticVertexBuffers.StaticMeshVertexBuffer;
        if (!W || !W->GetDataVertexBuffer()->GetWeightData() ||
            W->GetNumVertices()!=L.GetNumVertices() || !L.GetNumVertices() ||
            !L.StaticVertexBuffers.PositionVertexBuffer.GetVertexData() ||
            !L.MultiSizeIndexContainer.GetIndexBuffer()) return;
        const FTransform X=C->GetComponentTransform();
        if (FMath::Abs(X.GetDeterminant())<1.e-12) return;
        TArray<FMatrix44f> Bones;
        C->GetCurrentRefToLocalMatrices(Bones,0);
        if (!Bones.Num()) return;
        uint32 Hash=FCrc::MemCrc32(Bones.GetData(),Bones.Num()*sizeof(FMatrix44f));
        TArray<int32> Sections;
        for (int32 I=0;I<L.RenderSections.Num();++I)
        {
            const auto& S=L.RenderSections[I];
            if (S.NumTriangles && S.NumVertices && !S.bDisabled && C->IsMaterialSectionShown(S.MaterialIndex,0))
                Sections.Add(I);
        }
        Hash=FCrc::MemCrc32(Sections.GetData(),Sections.Num()*sizeof(int32),Hash);
        const uint32 Layout=FCrc::MemCrc32(Sections.GetData(),Sections.Num()*sizeof(int32),L.GetNumVertices());
        if (Track.Asset!=Asset || Track.Layout!=Layout) Retire(Track);
        if (!Sections.Num()) return;
        bool Initial=Track.Placements.IsEmpty();
        if (!Initial)
        {
            Move(Track.Placements[0],X);
            if (Track.Hash==Hash) return;
        }
        TArray<FVector3f> Points;
        USkinnedMeshComponent::ComputeSkinnedPositions(C,Points,Bones,L,*W);
        if (Points.Num()!=int32(L.GetNumVertices())) return;
        TArray<uint32> Indices;
        if (Initial) L.MultiSizeIndexContainer.GetIndexBuffer(Indices);
        if (Initial) for (auto Id:Sections)
        {
            const auto& S=L.RenderSections[Id];
            if (S.BaseVertexIndex+S.NumVertices>L.GetNumVertices() ||
                S.BaseIndex+3*S.NumTriangles>uint32(Indices.Num())) return;
            for (uint32 I=0;I<3*S.NumTriangles;++I)
                if (Indices[S.BaseIndex+I]-S.BaseVertexIndex>=S.NumVertices) return;
        }
        if (Initial)
        {
            Track.Asset=Asset;
            Track.Layout=Layout;
            Track.Placements.Add({++Instances,X});
            ++Skins;
        }
        Track.Hash=Hash;
        for (int32 Part=0;Part<Sections.Num();++Part)
        {
            const auto& S=L.RenderSections[Sections[Part]];
            UMaterialInterface* Mat=C->GetMaterial(S.MaterialIndex);
            const auto Maps=MapsFor(Mat);
            const uint32 MeshId=Initial ? NextMesh++ : Track.Parts[Part].Index;
            if (Initial) { UInt(18); UInt(Maps.Masked || IsThin(Mat) ? 0:1); UInt(S.NumVertices); UInt(3*S.NumTriangles); }
            else { UInt(19); UInt(MeshId); UInt(S.NumVertices); }
            for (uint32 J=0;J<S.NumVertices;++J)
            {
                const uint32 I=J+S.BaseVertexIndex;
                const FVector3f N=V.VertexTangentZ(I);
                FVector3f Normal=FVector3f::ZeroVector;
                for (uint32 K=0;K<W->GetMaxBoneInfluences();++K)
                {
                    const uint16 Weight=W->GetBoneWeight(I,K);
                    if (!Weight) continue;
                    const int32 Local=W->GetBoneIndex(I,K);
                    if (S.BoneMap.IsValidIndex(Local) && Bones.IsValidIndex(S.BoneMap[Local]))
                        Normal+=FVector3f(Bones[S.BoneMap[Local]].TransformVector(N))*float(Weight);
                }
                Vec(FVector(Points[I])*.01);
                Vec(FVector(Normal.GetSafeNormal(UE_SMALL_NUMBER,N)));
                if (!Initial) continue;
                const FVector2f UV=V.GetNumTexCoords() ? V.GetVertexUV(I,0) : FVector2f::ZeroVector;
                Real(UV.X); Real(UV.Y);
            }
            if (Initial)
            {
                // Keep the outside in bind pose for the whole animation.
                const auto& Bind=L.StaticVertexBuffers.PositionVertexBuffer;
                for (uint32 J=0;J<S.NumTriangles*3;J+=3)
                {
                    uint32 A=Indices[S.BaseIndex+J],B=Indices[S.BaseIndex+J+1],D=Indices[S.BaseIndex+J+2];
                    const FVector3f Face=(Bind.VertexPosition(B)-Bind.VertexPosition(A)) ^
                        (Bind.VertexPosition(D)-Bind.VertexPosition(A));
                    if ((Face|V.VertexTangentZ(A))<0) Swap(B,D);
                    UInt(A-S.BaseVertexIndex); UInt(B-S.BaseVertexIndex); UInt(D-S.BaseVertexIndex);
                }
                const bool Shadow=C->CastShadow;
                Track.Parts.Add({int32(MeshId),int32(S.MaterialIndex),Mat,Maps.Masked,Shadow,IsThin(Mat)});
                SurfaceTag(Mat,Maps,Shadow);
                UInt(MeshId); UInt(Track.Placements[0].Id);
                Transform(X); Material(Mat,Maps);
                Triangles+=S.NumTriangles;
            }
        }
    }

#include "RayXelNiagara.inl"
