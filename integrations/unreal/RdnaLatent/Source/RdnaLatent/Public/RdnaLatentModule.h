#pragma once

#include "Modules/ModuleManager.h"

class FRdnaLatentModule : public IModuleInterface
{
public:
    virtual void StartupModule() override {}
    virtual void ShutdownModule() override {}
};
