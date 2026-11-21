using UnrealBuildTool;

public class IdentityPythonBridge : ModuleRules
{
    public IdentityPythonBridge(ReadOnlyTargetRules Target) : base(Target)
    {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
        PublicDependencyModuleNames.AddRange(new[] {"Core", "CoreUObject", "Engine", "MetaHumanIdentity", "Projects", "StaticMeshDescription"});
        PrivateDependencyModuleNames.AddRange(new[] {"MetaHumanCore", "MetaHumanCoreTech", "MetaHumanCoreTechLib", "MetaHumanFaceContourTracker", "MetaHumanCharacter", "MetaHumanCharacterEditor", "RigLogicModule", "UnrealEd", "Json", "RHI", "RenderCore", "ImageCore", "MeshDescription"});
    }
}
