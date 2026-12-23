    struct FFXProfile
    {
        uint32 Map=MAX_uint32;
        float Scale=1;
    };
    TMap<TWeakObjectPtr<UMaterialInterface>,FFXProfile> FXProfiles;

    // Evaluate the renderer graph once per material. Particle color is applied
    // separately in the integrator so changing the simulation never rebakes UVs.
    FFXProfile FXMaterial(UMaterialInterface* Mat)
    {
        if (!Mat || !Settings.BakeMaterials || !Mat->GetMaterial() || GUsingNullRHI ||
            !FApp::CanEverRender() || Mat->GetMaterial()->MaterialDomain!=MD_Surface) return {};
        if (const auto* Cached=FXProfiles.Find(Mat)) return *Cached;
        auto& Module=FModuleManager::LoadModuleChecked<IMaterialBakingModule>("MaterialBaking");
        FMaterialData Request;
        Request.Material=Mat;
        Request.bPerformShrinking=false;
        Request.bPerformBorderSmear=false;
        const int32 Size=FMath::Clamp(int32(Settings.BakeSize),64,256);
        const auto Color=Mat->GetMaterial()->IsPropertyConnected(MP_EmissiveColor) ||
            Mat->GetMaterial()->GetShadingModels().HasShadingModel(MSM_Unlit) ? MP_EmissiveColor:MP_BaseColor;
        const auto Alpha=Mat->GetBlendMode()==BLEND_Masked ? MP_OpacityMask:MP_Opacity;
        Request.PropertySizes.Add(Color,FIntPoint(Size,Size));
        const bool HasAlpha=IsTranslucentBlendMode(Mat->GetBlendMode()) || Alpha==MP_OpacityMask;
        if (HasAlpha) Request.PropertySizes.Add(Alpha,FIntPoint(Size,Size));
        FMeshData Quad;
        TArray<FBakeOutput> Results;
        Module.BakeMaterials(TArray<FMaterialData*>{&Request},TArray<FMeshData*>{&Quad},Results);
        FFXProfile Profile;
        if (Results.Num()==1)
        {
            auto* Tint=Results[0].PropertyData.Find(Color);
            const auto* Mask=Results[0].PropertyData.Find(Alpha);
            if (Tint && Tint->Num()==Size*Size && (!HasAlpha || (Mask && Mask->Num()==Tint->Num())))
            {
                const bool Linear=Module.IsLinearBake(Alpha);
                bool Visible=false;
                for (int32 I=0;I<Tint->Num();++I)
                {
                    auto& Pixel=(*Tint)[I];
                    if (Color==MP_BaseColor && !Module.IsLinearBake(Color)) Pixel=FLinearColor(Pixel).ToFColor(false);
                    Pixel.A=Mask ? (Linear ? (*Mask)[I].R:FLinearColor((*Mask)[I]).ToFColor(false).R):255;
                    if (Alpha==MP_OpacityMask) Pixel.A=Pixel.A>=Mat->GetOpacityMaskClipValue()*255.f ? 255:0;
                    Visible|=Pixel.A && (Pixel.R || Pixel.G || Pixel.B);
                }
                if (Visible)
                {
                    Profile.Map=Pixels(*Tint,Size,false);
                    Profile.Scale=Color==MP_EmissiveColor ? Results[0].EmissiveScale:1.f;
                    ++FXBaked;
                }
            }
        }
        if (Profile.Map==MAX_uint32) ++Fallbacks;
        UE_LOG(LogTemp,Display,TEXT("RayXel Niagara material %s map %u scale %.3f"),*Mat->GetName(),Profile.Map,Profile.Scale);
        FXProfiles.Add(Mat,Profile);
        return Profile;
    }
    static FName AttrName(const FNiagaraVariableAttributeBinding& Binding,const TCHAR* Default)
    {
        const auto N=Binding.GetDataSetBindableVariable().GetName();
        return N.IsNone() ? FName(Default):N;
    }
    struct FFXQuad
    {
        FVector A,B,C,D;
        FLinearColor Left,Right;
        double U0=0,U1=1;
    };
    void ReadFXQuads(UNiagaraSimCache* Frame,FName Name,UNiagaraSpriteRendererProperties* Sprite,
        UNiagaraRibbonRendererProperties* Ribbon,TArray<FFXQuad>& Quads,int32 Capacity)
    {
        TArray<FVector> P;
        TArray<FLinearColor> Colors;
        Frame->ReadPositionAttribute(P,AttrName(Sprite ? Sprite->PositionBinding:Ribbon->PositionBinding,TEXT("Position")),Name,true);
        Frame->ReadColorAttribute(Colors,AttrName(Sprite ? Sprite->ColorBinding:Ribbon->ColorBinding,TEXT("Color")),Name);
        auto Tint=[&](int32 I)
        {
            const auto Color=Colors.IsValidIndex(I) ? Colors[I]:FLinearColor::White;
            return FMath::IsFinite(Color.R+Color.G+Color.B+Color.A) ? Color.GetClamped(0,65504):FLinearColor::Transparent;
        };
        if (Sprite)
        {
            TArray<FVector2D> Sizes;
            TArray<float> Angles;
            Frame->ReadVector2Attribute(Sizes,AttrName(Sprite->SpriteSizeBinding,TEXT("SpriteSize")),Name);
            Frame->ReadFloatAttribute(Angles,AttrName(Sprite->SpriteRotationBinding,TEXT("SpriteRotation")),Name);
            for (int32 I=0;I<P.Num() && Quads.Num()<Capacity;++I)
            {
                const auto Color=Tint(I);
                const FVector2D Size=Sizes.IsValidIndex(I) ? Sizes[I]:FVector2D(10,10);
                const float Angle=Angles.IsValidIndex(I) ? Angles[I]:0;
                if (P[I].ContainsNaN() || Color.A<=.002f || Size.ContainsNaN() || Size.X<=0 || Size.Y<=0 || !FMath::IsFinite(Angle)) continue;
                const FVector N=(Eye-P[I]).GetSafeNormal(UE_SMALL_NUMBER,FVector::ForwardVector);
                const FVector Right=(FVector::UpVector^N).GetSafeNormal(UE_SMALL_NUMBER,FVector::RightVector).RotateAngleAxis(Angle,N);
                Quads.Add({P[I],Right*(Size.X*.5),(N^Right)*(Size.Y*.5),FVector::ZeroVector,Color,Color});
            }
            return;
        }
        TArray<FNiagaraID> IDs;
        TArray<int32> Groups,OrderInt;
        TArray<float> Order,Widths,Twists;
        const FName IDName=AttrName(Ribbon->RibbonIdBinding,TEXT("RibbonID"));
        const FName Link=AttrName(Ribbon->RibbonLinkOrderBinding,TEXT("RibbonLinkOrder"));
        Frame->ReadIDAttribute(IDs,IDName,Name);
        if (!IDs.Num()) Frame->ReadIntAttribute(Groups,IDName,Name);
        Frame->ReadFloatAttribute(Order,Link,Name);
        if (!Order.Num()) Frame->ReadIntAttribute(OrderInt,Link,Name);
        if (!Order.Num() && !OrderInt.Num()) Frame->ReadFloatAttribute(Order,TEXT("NormalizedAge"),Name);
        Frame->ReadFloatAttribute(Widths,AttrName(Ribbon->RibbonWidthBinding,TEXT("RibbonWidth")),Name);
        Frame->ReadFloatAttribute(Twists,AttrName(Ribbon->RibbonTwistBinding,TEXT("RibbonTwist")),Name);
        TMap<uint64,TArray<int32>> Strips;
        for (int32 I=0;I<P.Num();++I)
        {
            if (P[I].ContainsNaN()) continue;
            uint64 Key=Groups.IsValidIndex(I) ? uint32(Groups[I]):0;
            if (IDs.IsValidIndex(I)) Key=uint64(uint32(IDs[I].Index)) | (uint64(uint32(IDs[I].AcquireTag))<<32);
            Strips.FindOrAdd(Key).Add(I);
        }
        auto Rank=[&](int32 I)->double {
            if (Order.IsValidIndex(I) && FMath::IsFinite(Order[I])) return Order[I];
            return OrderInt.IsValidIndex(I) ? OrderInt[I]:I;
        };
        for (auto& Pair:Strips)
        {
            auto& Strip=Pair.Value;
            if (Strip.Num()<2) continue;
            Strip.StableSort([&](int32 A,int32 B){return Rank(A)<Rank(B);});
            TArray<double> Arc;
            Arc.Add(0);
            for (int32 J=1;J<Strip.Num();++J)
                Arc.Add(Arc.Last()+FVector::Distance(P[Strip[J]],P[Strip[J-1]]));
            if (Arc.Last()<1.e-5) continue;
            const auto& UV=Ribbon->UV0Settings;
            auto Coord=[&](int32 J)
            {
                using Mode=ENiagaraRibbonUVDistributionMode;
                double T=Arc[J]/Arc.Last();
                if (UV.DistributionMode==Mode::ScaledUniformly) T=double(J)/(Strip.Num()-1);
                else if (UV.DistributionMode==Mode::TiledOverRibbonLength || UV.DistributionMode==Mode::TiledFromStartOverRibbonLength)
                    T=Arc[J]/FMath::Max(.001,double(UV.TilingLength));
                return T*UV.Scale.X+UV.Offset.X;
            };
            FVector PrevSide=FVector::ZeroVector,PrevOffset=FVector::ZeroVector;
            for (int32 J=0;J<Strip.Num() && Quads.Num()<Capacity;++J)
            {
                const int32 I=Strip[J],K=Strip[FMath::Max(0,J-1)];
                const FVector Tangent=(P[Strip[FMath::Min(J+1,Strip.Num()-1)]]-P[K]).GetSafeNormal(UE_SMALL_NUMBER,FVector::UpVector);
                FVector Side=(Tangent^(Eye-P[I])).GetSafeNormal(UE_SMALL_NUMBER,FVector::RightVector);
                if ((Side|PrevSide)<0) Side=-Side;
                PrevSide=Side;
                if (Twists.IsValidIndex(I) && FMath::IsFinite(Twists[I])) Side=Side.RotateAngleAxis(FMath::RadiansToDegrees(Twists[I]),Tangent);
                const double Width=Widths.IsValidIndex(I) && FMath::IsFinite(Widths[I]) ? FMath::Max(0.f,Widths[I]):1.f;
                const FVector Offset=Side*(Width*.5);
                if (J && Arc[J]-Arc[J-1]>1.e-5 && (!PrevOffset.IsNearlyZero() || !Offset.IsNearlyZero()))
                    Quads.Add({P[K]+PrevOffset,P[I]+Offset,P[I]-Offset,P[K]-PrevOffset,Tint(K),Tint(I),Coord(J-1),Coord(J)});
                PrevOffset=Offset;
            }
        }
    }
    void Niagara(UNiagaraComponent* C,FTracked& Track)
    {
        int32 Capacity=16384;
        TSet<TWeakObjectPtr<UObject>> Active;
        if (C->IsActive() && C->GetAsset() && !C->IsComplete())
        {
            if (!Capture.IsValid()) Capture.Reset(NewObject<UNiagaraSimCache>());
            UNiagaraSimCache* Frame=nullptr;
            FNiagaraSimCacheCreateParameters Params;
            Params.bAllowDataInterfaceCaching=false;
            const bool Captured=UNiagaraSimCacheFunctionLibrary::CaptureNiagaraSimCacheImmediate(
                Capture.Get(),Params,C,Frame,false);
            if (!Track.Probed && FParse::Param(FCommandLine::Get(),TEXT("RayXelPanelTest")))
                UE_LOG(LogTemp,Display,TEXT("RayXel Niagara capture=%d frames=%d emitters=%d"),int(Captured),
                    Frame ? Frame->GetNumFrames():0,Frame ? Frame->GetNumEmitters():0);
            if (!Captured || !Frame || Frame->GetNumFrames()<1) return;
            const auto Names=Frame->GetEmitterNames();
            for (const auto& Handle:C->GetAsset()->GetEmitterHandles())
            {
                if (!Handle.GetIsEnabled()) continue;
                FName Name(*Handle.GetUniqueInstanceName());
                if (!Names.Contains(Name)) Name=Handle.GetName();
                if (!Names.Contains(Name)) continue;
                const auto* Data=Handle.GetEmitterData();
                if (!Data) continue;
                for (auto* Renderer:Data->GetRenderers())
                {
                    if (!Renderer || !Renderer->GetIsEnabled() || Capacity<=0) continue;
                    auto* Sprite=Cast<UNiagaraSpriteRendererProperties>(Renderer);
                    auto* Ribbon=Cast<UNiagaraRibbonRendererProperties>(Renderer);
                    if (!Sprite && !Ribbon) continue;
                    TArray<FFXQuad> Quads;
                    ReadFXQuads(Frame,Name,Sprite,Ribbon,Quads,Capacity);
                    if (!Quads.Num()) continue;
                    Capacity-=Quads.Num();
                    Active.Add(Renderer);
                    TArray<UMaterialInterface*> Used;
                    Renderer->GetUsedMaterials(nullptr,Used);
                    auto* Mat=Used.Num() ? Used[0]:nullptr;
                    const auto& Binding=Sprite ? Sprite->MaterialUserParamBinding.Parameter:Ribbon->MaterialUserParamBinding.Parameter;
                    if (!Binding.GetName().IsNone() && Binding.GetType().IsUObject())
                        if (auto* Bound=Cast<UMaterialInterface>(C->GetOverrideParameters().GetUObject(Binding))) Mat=Bound;
                    const bool Additive=Mat && Mat->GetBlendMode()==BLEND_Additive;
                    auto& Batch=Track.FX.FindOrAdd(Renderer);
                    const auto Profile=FXMaterial(Mat);
                    if (Batch.Id && (Batch.Material!=Mat || Batch.Profile!=Profile.Map))
                    {
                        UInt(12); UInt(Batch.Id); UInt(0);
                        Track.Placements.RemoveAll([&](const FPlacement& P){return P.Id==Batch.Id;});
                        ++Retired;
                        Batch=FFXBatch();
                    }
                    const bool Initial=Batch.Id==0;
                    if (Initial)
                    {
                        Batch.Id=++Instances;
                        Batch.Mesh=NextMesh++;
                        Batch.Atlas=TextureCount++;
                        Batch.Profile=Profile.Map;
                        Batch.Material=Mat;
                        Track.Placements.Add({Batch.Id,FTransform::Identity});
                        if (Ribbon) RibbonSegments+=Quads.Num();
                        else Particles+=Quads.Num();
                        Triangles+=2*Quads.Num();
                        UE_LOG(LogTemp,Display,TEXT("RayXel emitter %s %s %d"),*Name.ToString(),Ribbon ? TEXT("segments"):TEXT("sprites"),Quads.Num());
                    }
                    if (!Batch.Visible) { UInt(12); UInt(Batch.Id); UInt(1); Batch.Visible=true; }
                    FBufferArchive Payload;
                    auto Point=[&](FVector V)
                    {
                        FVector3f Value(V*.01);
                        Payload.Serialize(&Value,sizeof(Value));
                    };
                    auto Half=[&](const FLinearColor& V)
                    {
                        FFloat16Color Value(V);
                        Payload.Serialize(&Value,sizeof(Value));
                    };
                    for (const auto& Q:Quads)
                    {
                        Point(Q.A); Point(Q.B); Point(Q.C);
                        if (Ribbon) Point(Q.D);
                        Half(Q.Left);
                        if (Ribbon) Half(Q.Right);
                        Half(FLinearColor(float(Q.U0),float(Q.U1),Ribbon ? 1.f:0.f,Additive ? 1.f:0.f));
                    }
                    const uint32 Hash=FCrc::MemCrc32(Payload.GetData(),Payload.Num());
                    if (!Initial && Hash==Batch.Hash) continue;
                    Batch.Hash=Hash;
                    UInt(24); UInt(Batch.Mesh); UInt(Batch.Atlas); UInt(Quads.Num()); UInt(Ribbon ? 1:0);
                    File->Serialize(Payload.GetData(),Payload.Num());
                    if (Initial)
                    {
                        UInt(17); UInt(Batch.Mesh); UInt(Batch.Id);
                        Transform(FTransform::Identity);
                        RGB(FLinearColor::White); Real(0); Real(.1); Real(1.001); Real(.5); Real(0);
                        RGB(FLinearColor::White*Profile.Scale); Real(.05);
                        UInt(Batch.Atlas); UInt(MAX_uint32); UInt(Profile.Map);
                    }
                }
            }
        }
        Track.Probed=true;
        for (auto& Pair:Track.FX)
            if (Pair.Value.Visible && !Active.Contains(Pair.Key))
            {
                UInt(12); UInt(Pair.Value.Id); UInt(0);
                Pair.Value.Visible=false;
            }
    }
