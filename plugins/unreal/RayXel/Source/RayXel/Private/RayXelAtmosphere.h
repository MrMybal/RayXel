#pragma once

#include "Components/SkyAtmosphereComponent.h"
#include "Components/VolumetricCloudComponent.h"
#include "Materials/MaterialInterface.h"
#include "Components/DirectionalLightComponent.h"
#include "Async/ParallelFor.h"
#include "Math/Float16Color.h"
#include "RayXelSkyCapture.h"

namespace RayXelEditor
{
// Compute the lat-long HDRI once per sky edit. The analytic fallback
// uses km and km^-1 for distances and extinction.
struct FSkySnapshot
{
    FVector R, M, MExt, Ozone, Sun, Energy, Ground, Tint, Observer;
    double Radius, Top, HR, HM, G, Peak, HalfWidth, Strength, Multiple;

    static FVector RGB(const FLinearColor& C) { return FVector(C.R,C.G,C.B); }
    static FVector Transmit(const FVector& Tau)
    {
        return FVector(FMath::Exp(-Tau.X),FMath::Exp(-Tau.Y),FMath::Exp(-Tau.Z));
    }

    FSkySnapshot(USkyAtmosphereComponent& A,UDirectionalLightComponent* Light,FVector Eye)
    {
        Radius=FMath::Max(.1f,A.BottomRadius);
        Top=Radius+FMath::Max(.1f,A.AtmosphereHeight);
        R=RGB(A.RayleighScattering)*A.RayleighScatteringScale;
        M=RGB(A.MieScattering)*A.MieScatteringScale;
        MExt=M+RGB(A.MieAbsorption)*A.MieAbsorptionScale;
        Ozone=RGB(A.OtherAbsorption)*A.OtherAbsorptionScale;
        Peak=A.OtherTentDistribution.TipAltitude;
        HalfWidth=FMath::Max(.01f,A.OtherTentDistribution.Width);
        Strength=A.OtherTentDistribution.TipValue;
        HR=FMath::Max(.01f,A.RayleighExponentialDistribution);
        HM=FMath::Max(.01f,A.MieExponentialDistribution);
        G=FMath::Clamp(A.MieAnisotropy,-.98f,.98f);
        Multiple=A.MultiScatteringFactor;
        Ground=RGB(FLinearColor(A.GroundAlbedo));
        Tint=RGB(A.SkyLuminanceFactor);
        Sun=Light ? -Light->GetForwardVector() : FVector::UpVector;
        Energy=Light ? RGB(Light->GetColoredLightBrightness()) : FVector::ZeroVector;
        if (Light && A.IsAtmosphereLightDirectionOverriden(Light->AtmosphereSunLightIndex))
            Sun=A.GetOverridenAtmosphereLightDirection(Light->AtmosphereSunLightIndex).GetSafeNormal();
        if (A.TransformMode!=ESkyAtmosphereTransformMode::PlanetTopAtAbsoluteWorldOrigin)
            Eye-=A.GetComponentLocation();
        Observer=Eye/100000.;
        if (A.TransformMode!=ESkyAtmosphereTransformMode::PlanetCenterAtComponentTransform)
            Observer.Z+=Radius;
        const double D=Observer.Size();
        Observer=(D>0 ? Observer/D : FVector::UpVector)*FMath::Clamp(D,Radius+.002,Top-.001);
    }

    double Distance(FVector P,FVector D,bool& GroundHit) const
    {
        const double B=FVector::DotProduct(P,D), C=P.SizeSquared()-B*B;
        GroundHit=B<0 && C<Radius*Radius;
        return GroundHit ? -B-FMath::Sqrt(Radius*Radius-C) :
            FMath::Sqrt(FMath::Max(0.,Top*Top-C))-B;
    }

    FVector Extinction(FVector P,double& Rayleigh,double& Mie) const
    {
        const double H=FMath::Max(0.,P.Size()-Radius);
        Rayleigh=FMath::Exp(-H/HR);
        Mie=FMath::Exp(-H/HM);
        return R*Rayleigh+MExt*Mie+Ozone*(Strength*FMath::Max(0.,1.-FMath::Abs(H-Peak)/HalfWidth));
    }

    FVector SunTransmittance(FVector P) const
    {
        bool Blocked;
        const double L=Distance(P,Sun,Blocked);
        if (Blocked) return FVector::ZeroVector;
        FVector Depth=FVector::ZeroVector;
        for(int I=0;I<8;++I)
        {
            double Rayleigh,Mie;
            const double T=(I+.5)/8.;
            Depth+=Extinction(P+Sun*(L*T*T),Rayleigh,Mie)*(2.*L*T/8.);
        }
        return Transmit(Depth);
    }

    FVector Radiance(FVector D) const
    {
        bool GroundHit;
        const double Length=Distance(Observer,D,GroundHit);
        const double Mu=FMath::Clamp(FVector::DotProduct(D,Sun),-1.,1.);
        const double PhaseR=3./(16.*UE_DOUBLE_PI)*(1.+Mu*Mu);
        const double PhaseM=(1.-G*G)/(4.*UE_DOUBLE_PI*FMath::Pow(1.+G*G-2.*G*Mu,1.5));
        FVector Depth=FVector::ZeroVector, Light=FVector::ZeroVector;
        for(int I=0;I<16;++I)
        {
            const double T=(I+.5)/16., Step=2.*Length*T/16.;
            const FVector P=Observer+D*(Length*T*T);
            double Rayleigh,Mie;
            const FVector Tau=Extinction(P,Rayleigh,Mie)*Step;
            const FVector Source=R*(PhaseR*Rayleigh)+M*(PhaseM*Mie);
            Light+=Transmit(Depth+Tau*.5)*SunTransmittance(P)*Source*Step;
            Depth+=Tau;
        }
        const FVector Tr=Transmit(Depth);
        if (GroundHit)
        {
            const FVector P=Observer+D*Length;
            Light+=Ground*Tr*SunTransmittance(P)*
                (FMath::Max(0.,FVector::DotProduct(P,Sun)/Radius)/UE_DOUBLE_PI);
        }
        // Approximate diffuse ground bounce. The direct sun stays a RayXel light.
        const double Elevation=FMath::Max(0.,FVector::DotProduct(Observer.GetSafeNormal(),Sun));
        Light+=Ground*(FVector::OneVector-Tr)*(Multiple*Elevation*.04);
        return Light*Energy*Tint;
    }

    // Snapshot the UObject on the game thread. The volume is integrated into
    // the same HDR dome seen by indirect rays and reflections.
    struct FCloudLayer
    {
        double Bottom=0,Height=0,Range=0,StartLimit=0;
        float Coverage=.54f,Density=1.f;
        explicit FCloudLayer(UVolumetricCloudComponent* C,double Radius)
        {
            if (!C) return;
            Bottom=Radius+C->LayerBottomAltitude;
            Height=FMath::Max(0.f,C->LayerHeight);
            Range=C->TracingMaxDistance;
            StartLimit=C->TracingStartMaxDistance;
            if (auto* Mat=C->GetMaterial())
            {
                for (auto Name:{TEXT("CloudCoverage"),TEXT("Coverage"),TEXT("Cloud Coverage")})
                    if (Mat->GetScalarParameterValue(FHashedMaterialParameterInfo(FName(Name)),Coverage)) break;
                for (auto Name:{TEXT("CloudDensity"),TEXT("Density"),TEXT("Cloud Density")})
                    if (Mat->GetScalarParameterValue(FHashedMaterialParameterInfo(FName(Name)),Density)) break;
            }
            Coverage=FMath::Clamp(Coverage,0.f,1.f);
            Density=FMath::Clamp(Density,0.f,50.f);
        }
        double ExtinctionAt(FVector P) const
        {
            const double H=(P.Size()-Bottom)/Height;
            if (H<=0 || H>=1) return 0;
            P.Z=P.Size()-Bottom;
            P=P*.36+FVector(37.1,15.2,6.8);
            const double N=FMath::PerlinNoise3D(P)+.46*FMath::PerlinNoise3D(P*2.15)+.21*FMath::PerlinNoise3D(P*4.4);
            return Density*3.*FMath::Clamp(N+Coverage-.48,0.,1.)*FMath::Min3(1.,H*8.,(1.-H)*3.);
        }
        FVector Composite(const FSkySnapshot& Sky,FVector D,FVector Background) const
        {
            if (Height<=0 || Coverage<=0 || Density<=0) return Background;
            const FVector O=Sky.Observer;
            const double B=O|D, C=O.SizeSquared()-B*B;
            const double Outer=(Bottom+Height)*(Bottom+Height)-C;
            if (Outer<=0) return Background;
            double A=FMath::Max(0.,-B-FMath::Sqrt(Outer)), End=-B+FMath::Sqrt(Outer);
            if (C<Bottom*Bottom)
            {
                const double Root=FMath::Sqrt(Bottom*Bottom-C);
                if (-B-Root>A) End=-B-Root;
                else if (-B+Root>A) A=-B+Root;
            }
            if (A>=End || A>StartLimit || (B<0 && C<Sky.Radius*Sky.Radius &&
                A>=-B-FMath::Sqrt(Sky.Radius*Sky.Radius-C))) return Background;
            const double Step=FMath::Min(Range,End-A)/20.;
            if (Step<=0) return Background;
            const double Cosine=D|Sky.Sun;
            const double Phase=.04+.035/FMath::Pow(1.36-1.2*Cosine,1.5);
            const FVector Direct=Sky.Energy*Sky.SunTransmittance(O+D*(A+.5*Step))*Phase;
            FVector Light=FVector::ZeroVector;
            double Tr=1;
            for (int I=0;I<20 && Tr>.005;++I)
            {
                const FVector P=O+D*(A+(I+.5)*Step);
                const double E=ExtinctionAt(P);
                if (E<=0) continue;
                const double Shadow=.35*ExtinctionAt(P+Sky.Sun*.2)+.8*ExtinctionAt(P+Sky.Sun*.8);
                const double Alpha=1.-FMath::Exp(-E*Step);
                Light+=(Background*.52+Direct*FMath::Exp(-Shadow))*(Tr*Alpha);
                Tr*=1.-Alpha;
            }
            return Light+Background*Tr;
        }
    };
    void Write(FArchive& Stream,FLinearColor Ambient,UVolumetricCloudComponent* Clouds,bool Atmosphere,const FSkyCapture* Native,const FSkyCapture* Clear,bool Volume) const
    {
        FCloudLayer Layer(Clouds,Radius);
        const int W=Native && Clouds ? 1024:512,H=W/2;
        uint32 Tag=Volume ? 25u:22u,Width=W,Height=H;
        TArray<float> PeakTau;
        PeakTau.Init(0,H);
        Stream << Tag << Width << Height;
        TArray<FFloat16Color> Pixels;
        Pixels.SetNumUninitialized(W*H);
        static_assert(sizeof(FFloat16Color)==8);
        ParallelFor(H,[&](int Y){
            const double Theta=UE_DOUBLE_PI*(Y+.5)/H;
            const double S=FMath::Sin(Theta), Up=FMath::Cos(Theta);
            for (int X=0;X<W;++X)
            {
                const double Phi=2.*UE_DOUBLE_PI*((X+.5)/W-.5);
                // Inverse of Basis(), matching RayXel evalEnvironment().
                const FVector Dir(-S*FMath::Sin(Phi),S*FMath::Cos(Phi),Up);
                FVector L;
                float Tau=0;
                if (Native)
                {
                    // The directional light already supplies the solar disk.
                    // Sample the nearby sky instead of counting the sun twice.
                    FVector Lookup=Dir;
                    if ((Dir|Sun)>.9998)
                    {
                        const FVector Tangent=(Dir-Sun*(Dir|Sun)).GetSafeNormal(UE_SMALL_NUMBER,FVector::RightVector);
                        Lookup=(Sun+Tangent*.022).GetSafeNormal();
                    }
                    L=Native->Sample(Lookup);
                    if (Clear && Up>.01)
                    {
                        // A paired capture isolates changes due to cloud scattering.
                        // Estimate optical depth from blue-sky desaturation and
                        // darkening. UE scene-capture alpha is opaque on DX12.
                        const FVector ClearSky=Clear->Sample(Lookup);
                        const double Blue=ClearSky.Z-ClearSky.X;
                        const double Chromatic=Blue>.02*ClearSky.Z && Blue>1.e-6 ? (L.Z-L.X)/Blue:1.;
                        const double Light=(L.X+L.Y+L.Z)/FMath::Max(1.e-6,ClearSky.X+ClearSky.Y+ClearSky.Z);
                        const double Tr=FMath::Clamp(FMath::Min(Chromatic,Light),.02,1.);
                        Tau=float(-FMath::Loge(Tr)*Up);
                        PeakTau[Y]=FMath::Max(PeakTau[Y],Tau);
                    }
                    L+=RGB(Ambient);
                }
                else L=Layer.Composite(*this,Dir,(Atmosphere ? Radiance(Dir):FVector::ZeroVector)+RGB(Ambient));
                Pixels[Y*W+X]=FFloat16Color(FLinearColor(float(L.X),float(L.Y),float(L.Z),Volume ? Tau:1.f).GetClamped(0,65504));
            }
        });
        if (Volume)
        {
            float MaxDepth=0;
            for (float V:PeakTau) MaxDepth=FMath::Max(MaxDepth,V);
            UE_LOG(LogTemp,Display,TEXT("RayXel cloud layer %dx%d shadow %d max optical depth %.3f"),W,H,int(Clear!=nullptr),MaxDepth);
        }
        Stream.Serialize(Pixels.GetData(),Pixels.Num()*sizeof(FFloat16Color));
    }
};
}
