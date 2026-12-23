using UnrealBuildTool;

public class RayXel : ModuleRules
{
    public RayXel(ReadOnlyTargetRules Target) : base(Target)
    {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
        PrivateDependencyModuleNames.AddRange(new[] {
            "Core", "CoreUObject", "Engine", "UnrealEd", "LevelEditor", "CinematicCamera", "Projects", "ToolMenus",
            "Slate", "SlateCore", "InputCore", "RHI", "RenderCore", "Renderer", "Landscape", "Niagara",
            "MaterialUtilities", "MaterialBaking", "MeshDescription", "StaticMeshDescription"
        });
    }
}
