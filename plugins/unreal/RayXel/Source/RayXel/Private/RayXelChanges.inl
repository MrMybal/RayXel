// FSceneWriter keeps these IDs, baked maps and mesh handles across editor frames.
    bool Included(AActor* A) const
    {
        return IsValid(A) && !A->IsActorBeingDestroyed() && !A->IsHiddenEd() &&
            (!OnlyTestActors || A->Tags.Contains(TEXT("RayXelTest")));
    }
    void Lighting(UWorld* World,bool RebuildSky)
    {
        Lights=0;
        const FLinearColor AmbientColor(Sky,Sky,Sky);
        FLinearColor SkyScale=FLinearColor::White;
        USkyAtmosphereComponent* Atmosphere=nullptr;
        UVolumetricCloudComponent* Clouds=nullptr;
        UDirectionalLightComponent* Sun=nullptr;
        TArray<ULightComponent*,TInlineAllocator<16>> Sources;
        for (TActorIterator<AActor> It(World); It; ++It)
        {
            if (!Included(*It)) continue;
            TInlineComponentArray<USceneComponent*> Components;
            It->GetComponents(Components);
            for (auto* C:Components)
            {
                if (!C->IsRegistered() || !C->IsVisible()) continue;
                if (auto* Air=Cast<USkyAtmosphereComponent>(C)) Atmosphere=Air;
                else if (auto* Cloud=Cast<UVolumetricCloudComponent>(C)) Clouds=Cloud;
                else if (auto* L=Cast<ULightComponent>(C))
                {
                    if (!L->bAffectsWorld) continue;
                    if (auto* Directional=Cast<UDirectionalLightComponent>(C))
                        if (Directional->bAtmosphereSunLight &&
                            (!Sun || Directional->AtmosphereSunLightIndex<Sun->AtmosphereSunLightIndex))
                            Sun=Directional;
                    Sources.Add(L);
                }
                else if (auto* Ambient=Cast<USkyLightComponent>(C))
                {
                    SkyScale=Ambient->bAffectsWorld ? Ambient->GetLightColor()*(Ambient->Intensity*Ambient->IndirectLightingIntensity) : FLinearColor::Black;
                }
            }
        }
        for (auto* L:Sources) Light(L,Settings.Atmosphere ? Atmosphere:nullptr);
        if (!RebuildSky) return;
        HasAtmosphere=Settings.Atmosphere && Atmosphere && Sun;
        HasClouds=Settings.Clouds && Clouds;
        if (HasAtmosphere || HasClouds)
        {
            auto* Air=Atmosphere ? Atmosphere:GetMutableDefault<USkyAtmosphereComponent>();
            FSkyCapture Native;
            const bool Captured=HasAtmosphere && Native.Read(World,Eye,HasClouds);
            FSkyCapture Clear;
            const bool Volume=Captured && HasClouds && Clouds->LayerHeight>0;
            const bool Shadow=Volume && Sun && Sun->bCastCloudShadows && Clear.Read(World,Eye,false);
            FSkySnapshot(*Air,Sun,Eye).Write(*File,AmbientColor,HasClouds ? Clouds:nullptr,HasAtmosphere,
                Captured ? &Native:nullptr,Shadow ? &Clear:nullptr,Volume);
            RGB(SkyScale);
            if (Volume)
            {
                Vec(Basis(Eye)*.01);
                Real(Clouds->LayerBottomAltitude*1000.-Eye.Z*.01);
                Real(Clouds->LayerHeight*1000.);
                Real(Shadow ? FMath::Clamp(Sun->CloudShadowStrength*Sun->CloudShadowOnSurfaceStrength,0.f,1.f):0.f);
            }
        }
        else { UInt(4); RGB(AmbientColor); }
    }

    void Add(USceneComponent* C)
    {
        if (auto* Ground=Cast<ULandscapeComponent>(C))
        {
            if (Settings.Landscape) Terrain(Ground);
        }
        else if (auto* ISM=Cast<UInstancedStaticMeshComponent>(C))
        {
            for (int32 I=0;I<ISM->GetInstanceCount();++I)
            {
                FTransform X;
                if (ISM->GetInstanceTransform(I,X,true)) Instance(ISM,X);
            }
        }
        else if (auto* Mesh=Cast<UStaticMeshComponent>(C)) Instance(Mesh,C->GetComponentTransform());
        else if (auto* Skinned=Cast<USkinnedMeshComponent>(C))
        {
            if (!Settings.Skin) return;
            Animated.Add(C);
            Skin(Skinned,Objects.FindOrAdd(C));
        }
        else if (auto* System=Cast<UNiagaraComponent>(C))
        {
            if (!Settings.Particles) return;
            Animated.Add(C);
            Niagara(System,Objects.FindOrAdd(C));
        }
    }
    void Move(FPlacement& P,const FTransform& X)
    {
        if (P.Transform.Equals(X,1.e-6)) return;
        UInt(10); UInt(P.Id); Transform(X);
        P.Transform=X;
    }
    void Visibility(FTracked& Track,bool Visible)
    {
        if (Track.Visible==Visible) return;
        for (const auto& P:Track.Placements) { UInt(12); UInt(P.Id); UInt(Visible); }
        Track.Visible=Visible;
    }
    void Retire(FTracked& Track)
    {
        Visibility(Track,false);
        Retired+=Track.Placements.Num();
        Track=FTracked();
    }
    bool Materials(UMeshComponent* Mesh,FTracked& Track,const TSet<TWeakObjectPtr<UMaterialInterface>>& Changed)
    {
        for (int32 I=0;I<Track.Parts.Num();++I)
        {
            auto& Part=Track.Parts[I];
            auto* Mat=Mesh->GetMaterial(Part.Slot);
            const bool Shadow=Mesh->CastShadow;
            if (Part.Material==Mat && Part.CastShadow==Shadow && !Changed.Contains(Mat)) continue;
            const auto Maps=MapsFor(Mat);
            if (Maps.Masked!=Part.Masked || IsThin(Mat)!=Part.Thin || (Mat && Mat->GetMaterial() && Mat->GetMaterial()->bIsSky)) return false;
            for (const auto& P:Track.Placements)
            {
                UInt(14); UInt(P.Id); UInt(I); UInt(SurfaceOptions(Mat,Maps) | (Shadow ? 0u:8u));
                Material(Mat,Maps);
            }
            Part.Material=Mat;
            Part.CastShadow=Shadow;
        }
        return true;
    }
    bool Transforms(UStaticMeshComponent* C,FTracked& Track)
    {
        auto* ISM=Cast<UInstancedStaticMeshComponent>(C);
        const int32 Count=ISM ? ISM->GetInstanceCount():1;
        if (Track.Asset!=C->GetStaticMesh() || Track.Placements.Num()!=Count) return false;
        for (int32 I=0;I<Count;++I)
        {
            FTransform X=C->GetComponentTransform();
            if ((ISM && !ISM->GetInstanceTransform(I,X,true)) || FMath::Abs(X.GetDeterminant())<1.e-12) return false;
            Move(Track.Placements[I],X);
        }
        return true;
    }
public:
    bool HasAnimation() const { return Animated.Num()!=0; }
    bool Changes(FBufferArchive& Ar,UWorld* World,const FSceneEdits& Edits,bool Animate,bool ReadFX,FVector Location)
    {
        File=&Ar;
        Eye=Location;
        UInt(0x33445852u);
        TSet<TWeakObjectPtr<UMaterialInterface>> Changed;
        if (Edits.Materials.Num())
        {
            Contexts.Reset();
            Changed=Edits.Materials;
        }
        for (auto It=FXProfiles.CreateIterator();Edits.Materials.Num() && It;++It)
        {
            auto* Mat=It.Key().Get();
            if (!Mat || Edits.Materials.Contains(Mat) || Edits.Materials.Contains(Mat->GetMaterial())) It.RemoveCurrent();
        }
        for (auto It=MaterialMaps.CreateIterator();Edits.Materials.Num() && It;++It)
        {
            auto* Mat=It.Key().Get();
            if (!Mat || Edits.Materials.Contains(Mat) || Edits.Materials.Contains(Mat->GetMaterial()))
            {
                if (Mat)
                {
                    Changed.Add(Mat);
                    if (auto* Cached=Bakes.Items.Find(Mat)) Bakes.Used-=(*Cached)->Bytes();
                    Bakes.Items.Remove(Mat);
                }
                It.RemoveCurrent();
            }
        }
        if (Edits.Actors.Num() || Changed.Num())
        {
            TSet<USceneComponent*> Pending;
            for (auto It=Objects.CreateIterator();It;++It)
            {
                auto* C=It.Key().Get();
                auto& Track=It.Value();
                if (C && !Changed.Num() && IsValid(C->GetOwner()) && !Edits.Actors.Contains(C->GetOwner())) continue;
                bool Keep=C && C->IsRegistered() && C->IsVisible() && Included(C->GetOwner()) && C->GetWorld()==World;
                if (Keep && (Changed.Num() || Edits.Actors.Contains(C->GetOwner())))
                {
                    if (auto* Mesh=Cast<UStaticMeshComponent>(C))
                    {
                        bool Dependency=false;
                        for (const auto& Part:Track.Parts)
                        {
                            auto* M=Mesh->GetMaterial(Part.Slot);
                            if (Part.Material!=M || Changed.Contains(M) || (M && Changed.Contains(M->GetMaterial())))
                                Dependency|=Track.Contextual || NeedsContext(M);
                        }
                        Keep=!Dependency && !(Track.Contextual && Edits.Actors.Contains(C->GetOwner()));
                    }
                    if (Keep) if (auto* Mesh=Cast<UMeshComponent>(C)) Keep=Materials(Mesh,Track,Changed);
                    if (auto* SM=Cast<UStaticMeshComponent>(C)) Keep=Keep && Transforms(SM,Track);
                }
                if (!Keep)
                {
                    Retire(Track);
                    Animated.Remove(It.Key());
                    It.RemoveCurrent();
                    if (C && C->IsRegistered() && C->IsVisible() && Included(C->GetOwner()) && C->GetWorld()==World)
                        Pending.Add(C);
                }
            }
            for (const auto& Ref:Edits.Actors)
            {
                auto* A=Ref.Get();
                if (!Included(A)) continue;
                TInlineComponentArray<USceneComponent*> Components;
                A->GetComponents(Components);
                for (auto* C:Components)
                    if (C->IsRegistered() && C->IsVisible() && !Objects.Contains(C) && !C->IsA<ULandscapeComponent>())
                        Pending.Add(C);
            }
            for (auto* C:Pending) Add(C);
        }
        if (Edits.Lights || Edits.Sky) { UInt(13); Lighting(World,Edits.Sky); }
        if (Animate)
        {
            for (auto It=Animated.CreateIterator();It;++It)
            {
                auto* C=It->Get();
                auto& Track=Objects.FindChecked(*It);
                if (!C || !C->IsRegistered() || !C->IsVisible() || !Included(C->GetOwner()))
                {
                    Retire(Track);
                    Objects.Remove(*It);
                    It.RemoveCurrent();
                }
                else if (auto* Mesh=Cast<USkinnedMeshComponent>(C)) Skin(Mesh,Track);
                else if (ReadFX) Niagara(CastChecked<UNiagaraComponent>(C),Track);
            }
        }
        UInt(0);
        File=nullptr;
        // Bound retired GPU allocations. Reclaim them with a fresh snapshot.
        return Retired<2048 && TextureCount<InitialTextures+128;
    }
    uint32 InitialTextures=0;
