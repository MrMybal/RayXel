// RayXelLab only. Generated in /Engine/Maps/Entry with transient materials.
#include "Engine/SkyLight.h"
#include "Components/SkyLightComponent.h"
#include "Materials/MaterialExpressionNoise.h"
#include "Materials/MaterialExpressionWorldPosition.h"
#include "Materials/MaterialExpressionLinearInterpolate.h"
#include "NiagaraEmitter.h"
#include "NiagaraSpriteRendererProperties.h"
#include "NiagaraRibbonRendererProperties.h"
namespace RayXelStudio
{
static UMaterial* Stone()
{
    auto* M=NewObject<UMaterial>(GetTransientPackage(),NAME_None,RF_Transient);
    auto* Position=NewObject<UMaterialExpressionWorldPosition>(M);
    auto* Noise=NewObject<UMaterialExpressionNoise>(M);
    auto* A=NewObject<UMaterialExpressionConstant3Vector>(M);
    auto* B=NewObject<UMaterialExpressionConstant3Vector>(M);
    auto* Blend=NewObject<UMaterialExpressionLinearInterpolate>(M);
    auto& Nodes=M->GetExpressionCollection();
    Nodes.AddExpression(Position); Nodes.AddExpression(Noise);
    Nodes.AddExpression(A); Nodes.AddExpression(B); Nodes.AddExpression(Blend);
    Noise->Position.Connect(0,Position);
    Noise->Scale=.021f;
    Noise->Levels=4;
    Noise->OutputMin=0; Noise->OutputMax=1;
    Noise->bTurbulence=false;
    A->Constant=FLinearColor(.32f,.16f,.08f);
    B->Constant=FLinearColor(.71f,.54f,.34f);
    Blend->A.Connect(0,A); Blend->B.Connect(0,B); Blend->Alpha.Connect(0,Noise);
    auto* Inputs=M->GetEditorOnlyData();
    Inputs->BaseColor.Connect(0,Blend);
    Inputs->Roughness.UseConstant=true;
    Inputs->Roughness.Constant=.42f;
    M->PostEditChange();
    return M;
}

static bool Fountain(AActor* Base)
{
    auto* Template=LoadObject<UNiagaraSystem>(nullptr,TEXT("/Niagara/DefaultAssets/Templates/Systems/RadialBurst.RadialBurst"));
    if (!Template) return false;
    Template->WaitForCompilationComplete(true,false);
    auto* System=DuplicateObject<UNiagaraSystem>(Template,GetTransientPackage());
    System->SetFlags(RF_Transient);
    int32 Custom=0;
    for (const auto& H:System->GetEmitterHandles())
    {
        if (const auto* Data=H.GetEmitterData()) for (auto* R:Data->GetRenderers())
        {
            if (!R || !R->IsIn(System) || !R->GetIsEnabled()) continue;
            auto* Sprite=Cast<UNiagaraSpriteRendererProperties>(R);
            auto* Ribbon=Cast<UNiagaraRibbonRendererProperties>(R);
            if (!Sprite && !Ribbon) continue;
            UMaterialInterface* Source=Sprite ? Sprite->Material.Get():Ribbon->Material.Get();
            if (!Source || !Source->GetMaterial()) continue;
            auto* M=DuplicateObject<UMaterial>(Source->GetMaterial(),GetTransientPackage());
            M->SetFlags(RF_Transient);
            auto* Input=M->GetEditorOnlyData();
            auto* Tint=NewObject<UMaterialExpressionConstant3Vector>(M);
            Tint->Constant=Ribbon ? FLinearColor(.06f,2.4f,6.f):FLinearColor(.04f,1.3f,4.f);
            M->GetExpressionCollection().AddExpression(Tint);
            auto* Product=NewObject<UMaterialExpressionMultiply>(M);
            M->GetExpressionCollection().AddExpression(Product);
            if (Input->EmissiveColor.Expression)
                Product->A.Connect(Input->EmissiveColor.OutputIndex,Input->EmissiveColor.Expression);
            else Product->ConstA=1.f;
            Product->B.Connect(0,Tint);
            Input->EmissiveColor.UseConstant=false;
            Input->EmissiveColor.Connect(0,Product);
            M->PostEditChange();
            if (Sprite) Sprite->Material=M;
            else Ribbon->Material=M;
            ++Custom;
        }
    }
    UE_LOG(LogTemp,Display,TEXT("RayXel courtyard custom Niagara renderers %d"),Custom);
    if (!Custom) return false;
    auto* FX=NewObject<UNiagaraComponent>(Base);
    Base->AddInstanceComponent(FX);
    System->WaitForCompilationComplete(true,false);
    FX->SetForceSolo(true);
    FX->SetAsset(System);
    FX->RegisterComponent();
    FX->SetWorldLocation({-5,0,162});
    FAssetCompilingManager::Get().FinishAllCompilation();
    FX->Activate(true);
    FX->AdvanceSimulation(9,1.f/60.f);
    FX->SetComponentTickEnabled(false);
    return FX->IsActive();
}

static bool Courtyard(UWorld* W)
{
    auto* Cube=LoadObject<UStaticMesh>(nullptr,TEXT("/Engine/BasicShapes/Cube.Cube"));
    auto* Ball=LoadObject<UStaticMesh>(nullptr,TEXT("/Engine/BasicShapes/Sphere.Sphere"));
    auto* Drum=LoadObject<UStaticMesh>(nullptr,TEXT("/Engine/BasicShapes/Cylinder.Cylinder"));
    if (!W || !Cube || !Ball || !Drum) return false;
    auto* Sand=Stone();
    auto* Chalk=Finish({.76f,.63f,.44f},.65f);
    auto* Dark=Finish({.032f,.066f,.07f},.31f);
    auto* Brass=Finish({.96f,.55f,.21f},.19f,1);
    auto* Terra=Finish({.52f,.115f,.04f},.58f);
    auto* Pool=Finish({.012f,.136f,.15f},.095f,.49f);
    auto* Jade=Finish({.026f,.22f,.19f},.19f,.15f);
    FAssetCompilingManager::Get().FinishAllCompilation();
    auto Shape=[W](UStaticMesh* Mesh,UMaterial* M,FVector P,FVector Size,FRotator R=FRotator(0,0,0))
    {
        auto* A=W->SpawnActor<AStaticMeshActor>(P,R);
        auto* C=A->GetStaticMeshComponent();
        C->SetMobility(EComponentMobility::Movable);
        C->SetStaticMesh(Mesh); C->SetMaterial(0,M);
        A->SetActorScale3D(Size*.01);
        return A;
    };
    Shape(Cube,Sand,{0,0,-12},{2200,2000,22});
    for (int I=-7;I<=7;++I)
    {
        Shape(Cube,Dark,{0,100.*I,-1},{1600,1.3,.3});
        Shape(Cube,Dark,{100.*I,0,-1},{1.3,1600,.3});
    }
    // Three wings of stone arches with alternating reveals and roof screens.
    for (int Wall=-1;Wall<=1;++Wall)
    {
        const FRotator Yaw(0,Wall*90.,0);
        const auto World=[Yaw,Wall](FVector V){return Yaw.RotateVector(V+FVector(Wall ? 490:570,0,0));};
        auto Block=[&](UMaterial* M,FVector P,FVector Size,double Roll=0.)
        { Shape(Cube,M,World(P),Size,FRotator(0,Yaw.Yaw,Roll)); };
        for (int K=-2;K<=2;++K)
        {
            const double Axis=K*224.;
            Block(Terra,{0,Axis,115},{68,36,232});
            Block(Chalk,{0,Axis,15},{78,48,32});
            Block(Chalk,{0,Axis,222},{78,48,18});
            Block(Brass,{0,Axis,208},{71,38,5});
            if (K==2) break;
            for (int J=0;J<25;++J)
            {
                const double A=(J+.5)*UE_DOUBLE_PI/25;
                Block(Terra,{0,Axis+112+112*FMath::Cos(A),230+112*FMath::Sin(A)},
                      {68,36,16.75},-FMath::RadiansToDegrees(A));
            }
        }
        Block(Chalk,{0,0,365},{92,975,20});
        Block(Terra,{0,0,381},{72,965,13});
        Block(Chalk,{185,0,144},{15,1440,290});
        if (Wall) for (int K=-15;K<=15;++K)
            Block(Dark,{73,31.*K,388},{254,12,15});
    }
    for (int Side:{-1,1})
    {
        Shape(Cube,Chalk,{244,Side*349.,58},{290,165,118});
        Shape(Cube,Terra,{244,Side*349.,120},{301,173,10});
        Shape(Cube,Sand,{244,Side*349.,188},{280,144,127});
    }
    Shape(Drum,Chalk,{0,0,8},{520,520,18});
    Shape(Drum,Dark,{0,0,22},{492,492,14});
    Shape(Drum,Pool,{0,0,29},{472,472,3});
    for (int J=0;J<48;++J)
    {
        const double A=J*UE_DOUBLE_PI/24;
        Shape(Cube,Chalk,{242*FMath::Cos(A),242*FMath::Sin(A),33},
            {23,31,16},FRotator(0,FMath::RadiansToDegrees(A),0));
    }
    Shape(Drum,Brass,{0,0,34},{151,151,9});
    auto* Pedestal=Shape(Drum,Jade,{0,0,69},{120,120,67});
    Shape(Drum,Brass,{0,0,104},{132,132,7});
    Shape(Ball,Brass,{0,0,140},{71,71,71});
    for (int J=0;J<3;++J)
    {
        const double Radius=103.+J*14;
        for (int I=0;I<84;++I)
        {
            const double A=2*UE_DOUBLE_PI*I/84.;
            const FRotator R(0,30.*(J-1),0);
            Shape(Cube,J==1 ? Jade:Brass,R.RotateVector({0,Radius*FMath::Cos(A),Radius*FMath::Sin(A)})+FVector(0,0,165),
                {8,9,Radius*.082},FRotator(0,R.Yaw,-FMath::RadiansToDegrees(A)));
        }
    }
    auto* Sun=W->SpawnActor<ADirectionalLight>();
    auto* Light=Sun->FindComponentByClass<UDirectionalLightComponent>();
    Light->SetMobility(EComponentMobility::Movable);
    Light->SetAtmosphereSunLight(true);
    Light->SetIntensity(35.f);
    Light->bCastCloudShadows=true;
    Sun->SetActorRotation(FRotator(-42,52,0));
    W->SpawnActor<ASkyAtmosphere>();
    W->SpawnActor<AVolumetricCloud>();
    auto* Sky=W->SpawnActor<ASkyLight>()->FindComponentByClass<USkyLightComponent>();
    Sky->SetMobility(EComponentMobility::Movable);
    Sky->SetRealTimeCapture(true);
    Sky->RecaptureSky();
    W->SendAllEndOfFrameUpdates();
    FlushRenderingCommands();
    return Fountain(Pedestal);
}
}
