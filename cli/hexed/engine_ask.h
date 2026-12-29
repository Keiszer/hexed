// Whether the universal loader (steps/hexed-engine, cli/steps/steps_serve.h) can run a model. Its own plan says so; hexed has no list of its own.
#pragma once
extern "C" {
#include "../model_info.h"
}
#include <string>
namespace hexed {
// The engine program for a family: hexed-engine beside this program, or steps/hexed-engine. HEXED_ENGINE names another one for both, for development and tests.
std::string engine_program(int family);
// After mi_read(): every model that is not Quasar's gets run = MI_STEPS, or 0 and the reason in why. Does not touch the NPU; well under a second.
void ask_engine(model_info & m, const std::string & path, long long context = 32, long long batch = 32);
}
