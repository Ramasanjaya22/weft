#include "WeftCommandlet.h"

#include "AssetImportTask.h"
#include "AssetRegistry/AssetRegistryModule.h"
#include "AssetToolsModule.h"
#include "EditorAssetLibrary.h"
#include "Engine/Texture2D.h"
#include "HAL/FileManager.h"
#include "HAL/PlatformProcess.h"
#include "Misc/Parse.h"
#include "Misc/Paths.h"
#include "UObject/UnrealType.h"

namespace
{
    enum class EWeftMap : uint8 { Base, Normal, Arm, Displacement, Other };

    EWeftMap MapKind(const FString& Name)
    {
        if (Name.EndsWith(TEXT("_normal"))) return EWeftMap::Normal;
        if (Name.EndsWith(TEXT("_arm"))) return EWeftMap::Arm;
        if (Name.EndsWith(TEXT("_displacement"))) return EWeftMap::Displacement;
        if (Name.EndsWith(TEXT("_base"))) return EWeftMap::Base;
        return EWeftMap::Other;
    }

    void SetPropertyByReflection(UObject* Object, const TCHAR* Name, bool bValue)
    {
        if (!Object) return;
        if (FBoolProperty* Prop = CastField<FBoolProperty>(Object->GetClass()->FindPropertyByName(Name)))
        {
            Prop->SetPropertyValue_InContainer(Object, bValue);
        }
    }

    void SetCompressionByReflection(UObject* Object, uint8 Value)
    {
        if (!Object) return;
        FProperty* Prop = Object->GetClass()->FindPropertyByName(TEXT("CompressionSettings"));
        if (FByteProperty* Byte = CastField<FByteProperty>(Prop))
        {
            Byte->SetPropertyValue_InContainer(Object, Value);
        }
        else if (FEnumProperty* Enum = CastField<FEnumProperty>(Prop))
        {
            if (FNumericProperty* Under = Enum->GetUnderlyingProperty())
            {
                Under->SetIntPropertyValue(Object, static_cast<int64>(Value));
            }
        }
    }

    bool RunWeft(const FString& Exe, const FString& Args)
    {
        uint32 ProcessId = 0;
        FProcHandle Proc = FPlatformProcess::CreateProc(*Exe, *Args, true, false, false, nullptr, 0, nullptr, nullptr);
        if (!Proc.IsValid())
        {
            UE_LOG(LogTemp, Error, TEXT("Weft: could not launch %s"), *Exe);
            return false;
        }
        int32 ReturnCode = 0;
        FPlatformProcess::WaitForProc(Proc);
        FPlatformProcess::GetProcReturnCode(Proc, &ReturnCode);
        FPlatformProcess::CloseProc(Proc);
        return ReturnCode == 0;
    }
}

UWeftCommandlet::UWeftCommandlet()
{
    IsClient = false;
    IsServer = false;
    IsEditor = true;
    LogToConsole = true;
}

int32 UWeftCommandlet::Main(const FString& Params)
{
    FString SourceDir, DestPath, WeftExe;
    FParse::Value(*Params, TEXT("Source="), SourceDir);
    FParse::Value(*Params, TEXT("Dest="), DestPath);
    FParse::Value(*Params, TEXT("Weft="), WeftExe);
    const bool bSave = !FParse::Param(*Params, TEXT("NoSave"));

    if (SourceDir.IsEmpty() || DestPath.IsEmpty())
    {
        UE_LOG(LogTemp, Error, TEXT("Weft: usage -Source=<dir> -Dest=/Game/Weft [-Weft=<weft>]"));
        return 1;
    }
    if (WeftExe.IsEmpty())
    {
        WeftExe = FPlatformMisc::GetEnvironmentVariable(TEXT("WEFT_EXE"));
    }
    if (WeftExe.IsEmpty())
    {
        WeftExe = TEXT("weft");
    }

    TArray<FString> Bundles;
    IFileManager::Get().FindFilesRecursive(Bundles, *SourceDir, TEXT("*.weft"), true, false);
    IFileManager::Get().FindFilesRecursive(Bundles, *SourceDir, TEXT("*.tsncx"), true, false);
    if (Bundles.Num() == 0)
    {
        UE_LOG(LogTemp, Warning, TEXT("Weft: no .weft or .tsncx under %s"), *SourceDir);
        return 0;
    }

    const FString TempRoot = FPaths::Combine(FPaths::ProjectIntermediateDir(), TEXT("Weft"));
    IAssetTools& AssetTools = FModuleManager::LoadModuleChecked<FAssetToolsModule>(TEXT("AssetTools")).Get();
    int32 Imported = 0;
    int32 Failed = 0;

    for (const FString& Bundle : Bundles)
    {
        const FString Name = FPaths::GetBaseFilename(Bundle);
        const FString DdsDir = FPaths::Combine(TempRoot, Name, TEXT("dds"));
        IFileManager::Get().MakeDirectory(*DdsDir, true);
        const FString Args = FString::Printf(TEXT("dds-cache \"%s\" \"%s\" --prefix \"%s\" --flip-normal-y"), *Bundle, *DdsDir, *Name);
        if (!RunWeft(WeftExe, Args))
        {
            UE_LOG(LogTemp, Error, TEXT("Weft: weft failed for %s"), *Bundle);
            ++Failed;
            continue;
        }

        TArray<FString> DdsFiles;
        IFileManager::Get().FindFiles(DdsFiles, *(DdsDir / TEXT("*.dds")), true, false);
        TArray<UAssetImportTask*> Tasks;
        TArray<FString> AssetNames;
        for (const FString& DdsFile : DdsFiles)
        {
            const FString Stem = FPaths::GetBaseFilename(DdsFile);
            const FString MapName = Stem.StartsWith(Name + TEXT("_")) ? Stem.RightChop(Name.Len() + 1) : Stem;
            UAssetImportTask* Task = NewObject<UAssetImportTask>();
            Task->Filename = FPaths::Combine(DdsDir, DdsFile);
            Task->DestinationPath = DestPath / Name;
            Task->DestinationName = MapName;
            Task->bAutomated = true;
            Task->bReplaceExisting = true;
            Task->bSave = bSave;
            Tasks.Add(Task);
            AssetNames.Add(Task->DestinationPath / MapName);
        }
        if (Tasks.Num() == 0)
        {
            UE_LOG(LogTemp, Warning, TEXT("Weft: no DDS produced for %s"), *Name);
            continue;
        }
        AssetTools.ImportAssetTasks(Tasks);
        for (int32 i = 0; i < AssetNames.Num(); ++i)
        {
            UTexture2D* Texture = Cast<UTexture2D>(StaticLoadObject(UTexture2D::StaticClass(), nullptr, *AssetNames[i]));
            if (!Texture)
            {
                UE_LOG(LogTemp, Warning, TEXT("Weft: imported asset not found: %s"), *AssetNames[i]);
                ++Failed;
                continue;
            }
            const EWeftMap Kind = MapKind(AssetNames[i]);
            // TextureCompressionSettings: 0 Default, 1 Normalmap, 2 Masks, 3 Grayscale.
            switch (Kind)
            {
                case EWeftMap::Normal:
                    SetPropertyByReflection(Texture, TEXT("SRGB"), false);
                    SetCompressionByReflection(Texture, 1);
                    break;
                case EWeftMap::Arm:
                    SetPropertyByReflection(Texture, TEXT("SRGB"), false);
                    SetCompressionByReflection(Texture, 2);
                    break;
                case EWeftMap::Displacement:
                    SetPropertyByReflection(Texture, TEXT("SRGB"), false);
                    SetCompressionByReflection(Texture, 3);
                    break;
                case EWeftMap::Base:
                    SetPropertyByReflection(Texture, TEXT("SRGB"), true);
                    break;
                default:
                    break;
            }
            Texture->MarkPackageDirty();
            if (bSave)
            {
                UEditorAssetLibrary::SaveLoadedAsset(Texture, false);
            }
            ++Imported;
        }
    }

    UE_LOG(LogTemp, Display, TEXT("Weft: %d bundles, %d textures imported, %d failures"), Bundles.Num(), Imported, Failed);
    return Failed == 0 ? 0 : 1;
}
