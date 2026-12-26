// The commands of hexed. Each has a plain name and may have a second one from witchcraft; both do exactly the same.
#pragma once
#include "settings.h"

namespace hexed {

struct CommandInfo {
    const char * plain;   // config sections and messages use this one
    const char * other;   // or nullptr
    const char * usage;
    const char * summary;
    const char * details;
    unsigned flags;       // the settings it takes, 0: none
    int (*run)(const std::vector<std::string> & args);
};

const std::vector<CommandInfo> & commands();
const CommandInfo * find_command(const std::string & name);

} // namespace hexed
