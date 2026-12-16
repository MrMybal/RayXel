#pragma once
#include "RayXelScene.h"
#include "Interfaces/IPluginManager.h"
#include "HAL/PlatformProcess.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Windows/WindowsHWrapper.h"

namespace RayXelEditor
{
struct FControl
{
    volatile int32 State, Stop;
    uint32 Width, Height, Mode, Target, Bounces, Flags;
    uint32 Linear, Points, Scale, Spp, Parent, Frame, Samples, Save;
    float Camera[11], Ms, TotalMs;
    uint32 Model, Steps, Reserved;
    char Message[368];
    uint32 Dof;
    float Aperture, Focus;
    uint32 DofOptions;
};
static_assert(sizeof(FControl)==512 && offsetof(FControl,Camera)==64 && offsetof(FControl,Dof)==496);

struct FOptions
{
    uint32 Width=960, Height=540, Mode=2, Target=64, Bounces=6;
    uint32 Points=4096, Scale=2, Spp=1;
    bool TestScene=false, Temporal=true, Details=false, Denoise=true, Native=false;
    float Exposure=1, Sky=.08f;
    uint32 Dof=0, LensSpp=1;
    bool LensTemporal=true;
    float FocusCm=300, FStop=1.4f, SensorWidth=36;
    bool UseCine=true;
};

class FView
{
    HANDLE Mapping = nullptr;
    FProcHandle Process;
public:
    FControl* Control = nullptr;
    FString Job, Error, Summary;
    double StartTime = 0;
    FView() = default;
    FView(const FView&) = delete;
    FView& operator=(const FView&) = delete;
    ~FView() { Close(); }
    void Close()
    {
        if (Control)
        {
            FPlatformAtomics::InterlockedExchange(&Control->Stop,1);
            UnmapViewOfFile(Control);
            Control=nullptr;
        }
        if (Mapping) { CloseHandle(Mapping); Mapping=nullptr; }
        if (Process.IsValid()) FPlatformProcess::CloseProc(Process);
        if (!Job.IsEmpty())
        {
            IFileManager::Get().Delete(*(Job/TEXT("scene.rxs")),false,true,true);
            IFileManager::Get().DeleteDirectory(*Job,false,false);
            Job.Reset();
        }
    }
    bool Start(UWorld* World, const FOptions& Options)
    {
        Close();
        Error.Reset();
        const FString Runtime=FPaths::ConvertRelativePathToFull(
            IPluginManager::Get().FindPlugin(TEXT("RayXel"))->GetBaseDir()/TEXT("Resources/Runtime"));
        const FString Exe = Runtime/TEXT("rayxel_worker.exe");
        if (!FPaths::FileExists(Exe)) { Error=TEXT("Missing RayXel runtime"); return false; }
        const FString Key=TEXT("RayXel_")+FGuid::NewGuid().ToString(EGuidFormats::Digits);
        Job=FPaths::ConvertRelativePathToFull(FPaths::ProjectSavedDir()/TEXT("RayXel")/Key);
        IFileManager::Get().MakeDirectory(*Job,true);
        TUniquePtr<FArchive> Stream(IFileManager::Get().CreateFileWriter(*(Job/TEXT("scene.rxs"))));
        if (!Stream || !World) { Error=TEXT("Scene export unavailable"); return false; }
        FSceneWriter Writer(*Stream);
        Writer.Write(World,Options.Sky,Options.TestScene);
        if (!Stream->Close()) { Error=TEXT("Scene write failed"); return false; }
        if (!Writer.Triangles) { Error=TEXT("No visible static mesh triangles. Wait for mesh compilation."); return false; }
        Summary=FString::Printf(TEXT("%u instances   /   %llu triangles   /   %u lights"),Writer.Instances,Writer.Triangles,Writer.Lights);
        const uint32 Bytes = uint32(sizeof(FControl)) + Options.Width*Options.Height*4;
        Mapping=CreateFileMappingW(INVALID_HANDLE_VALUE,nullptr,PAGE_READWRITE,0,Bytes,*Key);
        if (Mapping) Control=static_cast<FControl*>(MapViewOfFile(Mapping,FILE_MAP_ALL_ACCESS,0,0,Bytes));
        if (!Control) { Error=TEXT("RayXel shared memory allocation failed"); return false; }
        auto& C=*Control;
        C.Width=Options.Width; C.Height=Options.Height; C.Mode=Options.Mode;
        C.Target=Options.Target; C.Bounces=Options.Bounces;
        C.Flags=(Options.Mode==0 && Options.Denoise ? 1u:0u) | (Options.Temporal?2u:0u) |
                (Options.Details && Options.Mode!=0 ? 4u:0u) | 8u | (Options.Native?16u:0u);
        C.Points=Options.Points; C.Scale=Options.Scale; C.Spp=Options.Spp;
        C.Model=1; C.Steps=2;
        C.Parent=FPlatformProcess::GetCurrentProcessId();
        FString Args=FString::Printf(TEXT("%s \"%s\""),*Key,*Job);
        Process=FPlatformProcess::CreateProc(*Exe,*Args,true,true,true,nullptr,0,*Runtime,nullptr);
        if (!Process.IsValid()) { Error=TEXT("Cannot start rayxel_worker.exe"); Close(); return false; }
        StartTime=FPlatformTime::Seconds();
        return true;
    }

    bool Request(const FVector& Location,const FRotator& Rotation,float Fov,float Exposure,uint32 Dof=0,float Radius=0,float Focus=0,uint32 DofOptions=0)
    {
        auto& C=*Control;
        FVector P=Basis(Location)*.01;
        FVector D=Basis(Rotation.Vector()), U=Basis(Rotation.RotateVector(FVector::UpVector));
        double VFov=FMath::RadiansToDegrees(2.*FMath::Atan(FMath::Tan(FMath::DegreesToRadians(double(Fov)*.5))*C.Height/C.Width));
        float Cam[]={float(P.X),float(P.Y),float(P.Z),float(D.X),float(D.Y),float(D.Z),float(U.X),float(U.Y),float(U.Z),float(VFov),Exposure};
        if (C.Frame>=C.Target && !FMemory::Memcmp(C.Camera,Cam,sizeof(Cam)) &&
            C.Dof==Dof && C.DofOptions==DofOptions && C.Aperture==Radius && C.Focus==Focus) return false;
        C.Dof=Dof;
        C.DofOptions=DofOptions;
        C.Aperture=Radius;
        C.Focus=Focus;
        FMemory::Memcpy(C.Camera,Cam,sizeof(Cam));
        FPlatformAtomics::InterlockedExchange(&C.State,1);
        StartTime=FPlatformTime::Seconds();
        return true;
    }
    int32 Poll()
    {
        int32 State=FPlatformAtomics::InterlockedCompareExchange(&Control->State,0,0);
        if (State == -1) Error=UTF8_TO_TCHAR(Control->Message);
        else if (!FPlatformProcess::IsProcRunning(Process)) Error=TEXT("RayXel worker stopped unexpectedly");
        else if (State==1 && FPlatformTime::Seconds()-StartTime>180.) Error=TEXT("RayXel GPU timeout");
        else return State;
        return -1;
    }
    uint8* Pixels() const { return reinterpret_cast<uint8*>(Control+1); }
    void Save()
    {
        Control->Save=1;
        FPlatformAtomics::InterlockedExchange(&Control->State,1);
        StartTime=FPlatformTime::Seconds();
    }
};
}
