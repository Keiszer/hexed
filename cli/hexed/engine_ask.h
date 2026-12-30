// Whether the universal loader, a part of hexed-engine (cli/engine/engine_main.c, cli/steps/steps_serve.h), can run a model. Its own plan says so; hexed has no list of its own.
#pragma once
extern "C" {
#include "../model_info.h"
}
#include <string>
namespace hexed {
// The engine program, one for all models: hexed-engine beside this program. HEXED_ENGINE names another one, for development and tests.
std::string engine_program();
// After mi_read(): every model that is not Quasar's gets run = MI_STEPS, or 0 and the reason in why. Does not touch the NPU; well under a second.
void ask_engine(model_info & m, const std::string & path, long long context = 32, long long batch = 32, const std::string & experts = "auto");
}
