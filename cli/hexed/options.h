// Options of the small programs beside hexed (hexed-summon, hexed-brew).
#pragma once
#include "settings.h"
#include <functional>

namespace hexed {


struct Option { const char * name; std::string * value; bool * flag; std::vector<std::string> * many = nullptr; };

// Reads "--name value", "--name=value" and flags; returns the words without dashes.
inline std::vector<std::string> read_options(int argc, char ** argv, const std::vector<Option> & options) {
    std::vector<std::string> words, seen;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i]; if (a.empty() || a[0] != '-') { words.push_back(a); continue; }
        const size_t eq = a.find('='); const std::string name = a.substr(0, eq); const Option * o = nullptr;
        for (const auto & x : options) if (name == x.name) o = &x;
        if (!o) { std::vector<std::string> names; for (const auto & x : options) names.push_back(x.name); const std::string n = nearest(name, names); throw Refusal("unknown option " + printable(name) + (n.empty() ? "" : " (did you mean " + n + "?)")); }
        if (!o->many) for (const auto & s : seen) if (s == name) throw Refusal(name + " is given twice");
        seen.push_back(name);
        if (o->flag) { if (eq != std::string::npos) throw Refusal(name + " takes no value"); *o->flag = true; continue; }
        std::string v; if (eq != std::string::npos) v = a.substr(eq + 1); else if (i + 1 < argc) v = argv[++i];
        if (v.empty()) throw Refusal(name + " needs a value");
        if (o->many) o->many->push_back(v); else *o->value = v;
    }
    return words;
}
inline std::string gigabytes(uint64_t n) { char b[40]; if (n >= 100000000ull) snprintf(b, sizeof b, "%.1f GB", (double) n / 1e9); else if (n >= 100000ull) snprintf(b, sizeof b, "%.1f MB", (double) n / 1e6); else snprintf(b, sizeof b, "%.1f kB", (double) n / 1e3); return b; }

} // namespace hexed
