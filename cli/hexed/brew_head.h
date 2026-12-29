// The part of "hexed brew" that makes the small matrix of the output layer (--two-stage), NAME.ts.
#pragma once
#include "options.h"

namespace hexed {

struct HeadJob {
    std::string model;               // the file hexed gets with -m: its fingerprint goes into the result
    std::vector<std::string> parts;  // all parts of it that are there
    std::string out; int threads = 4; bool dry = false;
};
int brew_head(const HeadJob & job);

} // namespace hexed
