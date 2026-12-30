// What hexed itself needs to know from a model's files, without loading the model.
#pragma once
#include "settings.h"

namespace hexed {

struct ModelFile {
    std::string arch, name, base;          // base: the name of the model it was made from
    long long context = 0;                 // the model's own limit, 0: not given
    bool has_experts = false;
    bool has_template = false;
    std::map<std::string, Value> sampling; // temp, top-p, top-k, min-p, repeat-penalty, repeat-last-n, presence-penalty
    std::vector<std::string> ignored;      // sampling keys of the file that hexed cannot follow
};

// Reads the settings of a GGUF. Every count and length is checked against the file. Throws Refusal.
ModelFile read_model_file(const std::string & path);

// The name for the settings of a model: LFM3-1.7B-Q4_K_M.gguf is lfm3-1.7b-q4_k_m, gemma-4-26B_q4_0-it.gguf is gemma4-26b-a4b-q4_0.
std::string settings_name(const std::string & model);

// Replaces the built-in values by those that fit the model, and refuses what its part of the engine cannot do.
// A flag or a "models" entry that does not fit is refused; a value meant for all models is adapted, with a note.
// family: MI_STEPS or MI_QWEN4 of model_info.h; anything else changes nothing.
// Whether the model has layers that need an engram table. false also for a file that cannot be read.
std::string first_part(const std::string & path); // of a split model, whichever part is named: the first holds the settings
bool needs_table(const std::string & model);

void fit_to_model(Config & c, const ModelFile & m, int family);

// Fills the sampling settings that neither a flag nor the config file has set: from the GGUF, from generation_config.json
// next to it, from what the maker recommends for this kind of model, and otherwise from common values.
void complete_sampling(Config & c, const ModelFile & m, const std::string & model_path);

} // namespace hexed
