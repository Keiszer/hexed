// The part of "hexed brew" that makes the files hexed drafts with from a published DFlash2 drafter.
#pragma once
#include "options.h"

namespace hexed {

struct DrafterJob {
    std::string drafter, config;              // a folder or a .safetensors file; config: its config.json, if it lies elsewhere
    std::vector<std::string> main_model;      // all parts of the GGUF, and the engram table if the model needs one
    std::vector<std::string> samples;         // texts, not paths; empty: those built in
    std::string out;                          // without .df2 and .books
    std::string dump;                         // for tests: the sample tokens with their inner values; FILE.x: what the drafter made of them
    int threads = 4, rank = 0;                // rank 0: 512, or 1,024 where that misses too much
    bool dry = false;
};
bool looks_like_drafter(const std::string & path); // a folder or a .safetensors file: not something to quantize
int brew_drafter(const DrafterJob & job);
void drop_unfinished_drafter();

} // namespace hexed
