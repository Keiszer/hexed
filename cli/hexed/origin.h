// hexed-origin.json: the note summon leaves in each model's folder. "model": which model the folder is for, "from": what that was made from, nearest first,
// "files": where each came from, and of a drafter ("drafter") for which model it is ("for") and what that
// was made from ("from").
#pragma once
#include "settings.h"
#include <algorithm>
#include <cstdio>
#include <dirent.h>
#include <sys/stat.h>

namespace hexed {

inline std::string text_of(const json & o, const char * k) { return o.is_object() && o.contains(k) && o[k].is_string() ? o[k].get<std::string>() : std::string(); }
inline bool among(const std::vector<std::string> & v, const std::string & s) { return std::find(v.begin(), v.end(), s) != v.end(); }
inline json read_origin(const std::string & folder) { // an empty object if there is none
    json j = json::object(); struct stat st; const std::string p = folder + "/hexed-origin.json"; if (stat(p.c_str(), &st) || !S_ISREG(st.st_mode) || st.st_size > (16 << 20)) return j;
    if (FILE * f = fopen(p.c_str(), "rb")) { std::string s; char b[8192]; size_t n; while ((n = fread(b, 1, sizeof b, f)) > 0) s.append(b, n); fclose(f); j = json::parse(s, nullptr, false); if (!j.is_object()) j = json::object(); }
    return j;
}
inline std::vector<std::string> folders_in(const std::string & p) { std::vector<std::string> o; if (DIR * d = opendir(p.c_str())) { while (const dirent * e = readdir(d)) if (e->d_name[0] != '.') o.push_back(p + "/" + e->d_name); closedir(d); } std::sort(o.begin(), o.end()); return o; }

struct Kept { // a folder with such a note
    std::string path, model; std::vector<std::string> from, repos; bool weights = false; // weights: a model lies there, not only drafters
    struct Drafter { std::string file; std::vector<std::string> line; }; std::vector<Drafter> drafters; // line: the model it is for, then what that was made from
};
inline std::vector<std::string> names_in(const json & o, const char * k) { std::vector<std::string> v; if (o.is_object() && o.contains(k) && o[k].is_array()) for (const auto & x : o[k]) if (x.is_string()) v.push_back(x); return v; }
// How closely two models are related, each with what it was made from: steps up to the nearest one they share and down again. 0: the same; -1: not at all.
inline int steps_between(const std::vector<std::string> & a, const std::vector<std::string> & b) {
    int best = -1; for (size_t i = 0; i < a.size(); i++) for (size_t k = 0; k < b.size(); k++) if (!a[i].empty() && a[i] == b[k] && (best < 0 || (int) (i + k) < best)) best = (int) (i + k);
    return best;
}
inline Kept kept_at(const std::string & p) {
    const json j = read_origin(p); Kept k; if (!j.contains("files") || !j["files"].is_object()) return k;
    k.path = p; k.model = text_of(j, "model"); k.from = names_in(j, "from");
    for (const auto & [name, x] : j["files"].items()) { k.repos.push_back(text_of(x, "repository")); if (x.is_object() && x.contains("drafter")) { std::vector<std::string> line = names_in(x, "from"); line.insert(line.begin(), text_of(x, "for")); k.drafters.push_back({ name, line }); } else k.weights = true; }
    return k;
}
inline std::vector<Kept> kept_in(const std::string & root) { std::vector<Kept> out; for (const auto & up : folders_in(root)) for (const auto & p : folders_in(up)) if (Kept k = kept_at(p); !k.path.empty()) out.push_back(k); return out; }

} // namespace hexed
