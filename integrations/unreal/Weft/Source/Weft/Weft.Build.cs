using UnrealBuildTool;

public class Weft : ModuleRules
{
    public Weft(ReadOnlyTargetRules Target) : base(Target)
    {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
        PublicDependencyModuleNames.AddRange(new string[] { "Core", "CoreUObject", "Engine" });
        PrivateDependencyModuleNames.AddRange(new string[] {
            "AssetTools", "AssetRegistry", "UnrealEd", "EditorScriptingUtilities"
        });
    }
}
