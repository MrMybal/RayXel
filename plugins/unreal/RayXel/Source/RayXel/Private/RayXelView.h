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
    uint32 Width=1920, Height=1080, Mode=0, Target=64, Bounces=6;
    uint32 Points=4096, Scale=2, Spp=1;
    FExportSettings Export;
    bool MatchExposure=true,Filmic=true,TestScene=false, Temporal=true, Details=false, Denoise=true, Native=true;
    float Exposure=1, Sky=0.f;
    uint32 Dof=0, LensSpp=1;
    bool LensTemporal=true;
    float FocusCm=300, FStop=1.4f, SensorWidth=36;
    bool UseCine=true;
};

class FView
{
    FBakeCache Bakes;
    TUniquePtr<FSceneWriter> Scene;
    static constexpr uint32 Capacity=64u*1024*1024;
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
        Scene.Reset();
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
            IFileManager::Get().Delete(*(Job/TEXT("update.rxd")),false,true,true);
            IFileManager::Get().DeleteDirectory(*Job,false,false);
            Job.Reset();
        }
    }
    void ResetCache() { Bakes.Reset(); }
    void Forget(UObject* Source) { Bakes.Forget(Source); }
    // A worker still reading its scene keeps the file open and Close() cannot delete it.
    static void Purge()
    {
        const FString Root=FPaths::ConvertRelativePathToFull(FPaths::ProjectSavedDir()/TEXT("RayXel"));
        TArray<FString> Old;
        IFileManager::Get().FindFiles(Old,*(Root/TEXT("RayXel_*")),false,true);
        for (const auto& Name:Old)
        {
            const FString Dir=Root/Name;
            for (const TCHAR* File:{TEXT("scene.rxs"),TEXT("update.rxd")})
                if (IFileManager::Get().GetFileAgeSeconds(*(Dir/File))>3600.)
                    IFileManager::Get().Delete(*(Dir/File),false,true,true);
            IFileManager::Get().DeleteDirectory(*Dir,false,false); // keeps a folder with a saved EXR
        }
    }
    bool Start(UWorld* World, const FOptions& Options, FVector Eye=FVector::ZeroVector)
    {
        Close();
        Purge();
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
        Scene=MakeUnique<FSceneWriter>(Bakes,Options.Export);
        auto& Writer=*Scene;
        Writer.Write(*Stream,World,Options.Sky,Options.TestScene,Eye);
        if (!Stream->Close()) { Error=TEXT("Scene write failed"); return false; }
        if (!Writer.Triangles) { Error=TEXT("No visible triangles. Wait for mesh compilation."); return false; }
        Summary=FString::Printf(TEXT("%u instances   /   %llu triangles   /   %u lights   /   %u textures"),
            Writer.Instances,Writer.Triangles,Writer.Lights,Writer.TextureCount);
        Summary+=FString::Printf(TEXT("   /   %u baked   /   %u terrain (%u textured)   /   %s sky   /   %u fallbacks"),
            Writer.BakedCount,Writer.Terrains,Writer.TerrainColors,Writer.HasAtmosphere ? TEXT("HDR"):TEXT("flat"),Writer.Fallbacks);
        Summary+=FString::Printf(TEXT("   /   %u translucent   /   %u skinned   /   %u particles   /   %u cloud layers"),
            Writer.Translucent,Writer.Skins,Writer.Particles,uint32(Writer.HasClouds));
        Summary+=FString::Printf(TEXT("   /   %u ribbon segments   /   %u FX materials   /   %u procedural sections"),
            Writer.RibbonSegments,Writer.FXBaked,Writer.ContextBakes);
        UE_LOG(LogTemp,Display,TEXT("RayXel sync %s"),*Summary);
        const uint32 Bytes = uint32(sizeof(FControl)) + FMath::Max(Capacity,Options.Width*Options.Height*4);
        Mapping=CreateFileMappingW(INVALID_HANDLE_VALUE,nullptr,PAGE_READWRITE,0,Bytes,*Key);
        if (Mapping) Control=static_cast<FControl*>(MapViewOfFile(Mapping,FILE_MAP_ALL_ACCESS,0,0,Bytes));
        if (!Control) { Error=TEXT("RayXel shared memory allocation failed"); return false; }
        auto& C=*Control;
        C.Width=Options.Width; C.Height=Options.Height; C.Mode=Options.Mode;
        C.Target=Options.Target; C.Bounces=Options.Bounces;
        C.Flags=(Options.Mode==0 && Options.Denoise ? 1u:0u) | (Options.Temporal?2u:0u) |
                (Options.Details && Options.Mode!=0 ? 4u:0u) | 8u | 64u | (Options.Filmic?128u:0u) | (Options.Native?16u:0u);
        C.Points=Options.Points; C.Scale=Options.Scale; C.Spp=Options.Spp;
        C.Model=1; C.Steps=2;
        C.Parent=FPlatformProcess::GetCurrentProcessId();
        FString Args=FString::Printf(TEXT("%s \"%s\""),*Key,*Job);
        Process=FPlatformProcess::CreateProc(*Exe,*Args,true,true,true,nullptr,0,*Runtime,nullptr);
        if (!Process.IsValid()) { Error=TEXT("Cannot start rayxel_worker.exe"); Close(); return false; }
        StartTime=FPlatformTime::Seconds();
        return true;
    }

    bool HasAnimation() const { return Scene && Scene->HasAnimation(); }
    bool Patch(UWorld* World,const FSceneEdits& Edits,bool Animate,bool ReadFX,FVector Eye)
    {
        FBufferArchive Delta;
        if (!Scene->Changes(Delta,World,Edits,Animate,ReadFX,Eye))
            return false;
        if (Delta.Num()>8)
        {
            // Previous image has been copied to Slate. Request publishes this
            // payload atomically and the worker returns the next image here.
            if (uint32(Delta.Num())<=Capacity)
            {
                FMemory::Memcpy(Control+1,Delta.GetData(),Delta.Num());
                Control->Reserved=Delta.Num();
            }
            else
            {
                // Very large crowds still update without rewriting scene.rxs.
                if (!FFileHelper::SaveArrayToFile(Delta,*(Job/TEXT("update.rxd")))) return false;
                Control->Reserved=MAX_uint32;
            }
            UE_LOG(LogTemp,Verbose,TEXT("RayXel delta %d bytes"),Delta.Num());
            if (Edits.Any() || FParse::Param(FCommandLine::Get(),TEXT("RayXelPanelTest")))
                UE_LOG(LogTemp,Display,TEXT("RayXel live update %d bytes in %s"),Delta.Num(),*Job);
        }
        return true;
    }

    bool Request(const FVector& Location,const FRotator& Rotation,float Fov,float Exposure,uint32 Dof=0,float Radius=0,float Focus=0,uint32 DofOptions=0)
    {
        auto& C=*Control;
        FVector P=Basis(Location)*.01;
        FVector D=Basis(Rotation.Vector()), U=Basis(Rotation.RotateVector(FVector::UpVector));
        double VFov=FMath::RadiansToDegrees(2.*FMath::Atan(FMath::Tan(FMath::DegreesToRadians(double(Fov)*.5))*C.Height/C.Width));
        float Cam[]={float(P.X),float(P.Y),float(P.Z),float(D.X),float(D.Y),float(D.Z),float(U.X),float(U.Y),float(U.Z),float(VFov),Exposure};
        if (!C.Reserved && C.Frame>=C.Target && !FMemory::Memcmp(C.Camera,Cam,sizeof(Cam)) &&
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
