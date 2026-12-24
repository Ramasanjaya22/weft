#pragma once

#include "CoreMinimal.h"
#include "Commandlets/Commandlet.h"
#include "WeftCommandlet.generated.h"

/**
 * Batch import of .tsncx bundles into Unreal textures.
 *
 * UnrealEditor-Cmd Project.uproject -run=Weft -Source=<dir with .tsncx> -Dest=/Game/Weft
 *   [-Weft=/path/to/weft] [-NoSave]
 *
 * The commandlet runs `weft dds-cache <bundle> <tmp>/<name>/dds --prefix <name> --flip-normal-y`,
 * imports the resulting BC DDS files as Texture2D, applies sRGB/Normalmap/Masks/Grayscale by
 * map name and saves the assets. Prototype: not compiled or run inside Unreal here.
 */
UCLASS()
class UWeftCommandlet : public UCommandlet
{
    GENERATED_BODY()

public:
    UWeftCommandlet();

    virtual int32 Main(const FString& Params) override;
};
