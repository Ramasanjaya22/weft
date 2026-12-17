#pragma once

#include "CoreMinimal.h"
#include "Commandlets/Commandlet.h"
#include "RdnaLatentCommandlet.generated.h"

/**
 * Batch import of .tsncx bundles into Unreal textures.
 *
 * UnrealEditor-Cmd Project.uproject -run=RdnaLatent -Source=<dir with .tsncx> -Dest=/Game/RdnaLatent
 *   [-Rdtx=/path/to/rdtx] [-NoSave]
 *
 * The commandlet runs `rdtx dds-cache <bundle> <tmp>/<name>/dds --prefix <name> --flip-normal-y`,
 * imports the resulting BC DDS files as Texture2D, applies sRGB/Normalmap/Masks/Grayscale by
 * map name and saves the assets. Prototype: not compiled or run inside Unreal here.
 */
UCLASS()
class URdnaLatentCommandlet : public UCommandlet
{
    GENERATED_BODY()

public:
    URdnaLatentCommandlet();

    virtual int32 Main(const FString& Params) override;
};
