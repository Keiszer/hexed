#include "../gguf_part.h"
#include "model_file.h"
#include "origin.h"
extern "C" {
#include "../model_info.h"
}
#include "../quasar/df2_head.h"
#include "../quasar/ts_tag.h"
#include <climits>
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <memory>
#include <regex>

namespace hexed {

namespace {

struct Reader {
    std::unique_ptr<FILE, int (*)(FILE *)> f; uint64_t left = 0; std::string path;
    [[noreturn]] void damaged() const { throw Refusal(printable(path) + " is cut short or damaged"); }
    void bytes(void * p, size_t n) { if (n > left || fread(p, 1, n, f.get()) != n) damaged(); left -= n; }
    void skip(uint64_t n) { if (n > left || fseeko(f.get(), (off_t) n, SEEK_CUR)) damaged(); left -= n; }
    template <class T> T one() { T v; bytes(&v, sizeof v); return v; }
    std::string text(size_t most) {
        const uint64_t n = one<uint64_t>(); if (n > left) damaged();
        std::string s((size_t) std::min<uint64_t>(n, most), 0);
        if (!s.empty()) bytes(&s[0], s.size());
        skip(n - s.size());
        return s;
    }
};

const int width[13] = { 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8 };

// One value: a text in s, or a number in d. Arrays are passed over.
void read_value(Reader & r, uint32_t type, double & d, std::string & s) {
    d = NAN; s.clear();
    if (type == 8) { s = r.text(4096); return; }
    if (type == 9) {
        const uint32_t e = r.one<uint32_t>(); const uint64_t n = r.one<uint64_t>();
        if (e > 12 || e == 9) r.damaged();
        if (e == 8) { if (n > r.left / 8) r.damaged(); for (uint64_t i = 0; i < n; i++) r.text(0); return; }
        if (n > r.left / (uint64_t) width[e]) r.damaged();
        r.skip(n * (uint64_t) width[e]); return;
    }
    switch (type) {
        case 0: case 7: d = r.one<uint8_t>(); break;
        case 1: d = r.one<int8_t>(); break;
        case 2: d = r.one<uint16_t>(); break;
        case 3: d = r.one<int16_t>(); break;
        case 4: d = r.one<uint32_t>(); break;
        case 5: d = r.one<int32_t>(); break;
        case 6: d = r.one<float>(); break;
        case 10: d = (double) r.one<uint64_t>(); break;
        case 11: d = (double) r.one<int64_t>(); break;
        case 12: d = r.one<double>(); break;
        default: r.damaged();
    }
}

// A float such as 0.95 is stored as 0.949999988; give back the short number that was meant.
double tidy(double d) { char b[32]; snprintf(b, sizeof b, "%.6g", d); return strtod(b, nullptr); }

// Takes a value only if the setting allows it, so that a strange file cannot upset the sampler.
void take(std::map<std::string, Value> & into, const char * name, double d, const std::string & origin) {
    const Setting * s = find_setting(name);
    if (!std::isfinite(d) || d < s->low || d > s->high || into.count(name)) return;
    if (s->type == Type::Int) { if (d == std::floor(d)) into[name] = { (long long) d, origin }; }
    else into[name] = { tidy(d), origin };
}

} // namespace

std::string first_part(const std::string & path) { char b[4096]; return gguf_first_part(path.c_str(), b, sizeof b); }
ModelFile read_model_file(const std::string & named) {
    const std::string path = first_part(named);
    Reader r{ { fopen(path.c_str(), "rbe"), fclose }, 0, path };
    if (!r.f) throw Refusal("cannot open the model " + printable(path) + ": " + strerror(errno));
    if (fseeko(r.f.get(), 0, SEEK_END)) throw Refusal(printable(path) + " is not a regular file");
    const off_t size = ftello(r.f.get()); rewind(r.f.get());
    if (size < 24) throw Refusal(printable(path) + " is not a GGUF file");
    r.left = (uint64_t) size;
    if (r.one<uint32_t>() != 0x46554747u) throw Refusal(printable(path) + " is not a GGUF file");
    const uint32_t version = r.one<uint32_t>();
    if (version < 2 || version > 3) throw Refusal(printable(path) + ": GGUF version " + std::to_string(version) + " is not supported");
    r.one<uint64_t>(); // tensors
    const uint64_t keys = r.one<uint64_t>(); if (keys > 1000000) r.damaged();
    ModelFile m; std::map<std::string, double> numbers;
    static const std::map<std::string, const char *> known = { { "temp", "temp" }, { "top_p", "top-p" }, { "top_k", "top-k" }, { "min_p", "min-p" }, { "penalty_repeat", "repeat-penalty" }, { "penalty_last_n", "repeat-last-n" } };
    for (uint64_t i = 0; i < keys; i++) {
        const std::string k = r.text(256); const uint32_t type = r.one<uint32_t>(); double d; std::string s;
        read_value(r, type, d, s);
        if (k == "general.architecture") m.arch = s;
        else if (k == "general.name") m.name = s;
        else if (k == "general.base_model.0.name") m.base = s;
        else if (k == "tokenizer.chat_template") m.has_template = !s.empty();
        else if (k.compare(0, 17, "general.sampling.") == 0) {
            const auto x = known.find(k.substr(17));
            if (x == known.end()) m.ignored.push_back(k); else take(m.sampling, x->second, d, "model (" + k + ")");
        }
        else if (std::isfinite(d)) numbers[k] = d;
    }
    const auto x = numbers.find(m.arch + ".context_length");
    if (x != numbers.end() && x->second >= 1 && x->second < 1e9) m.context = (long long) x->second;
    const auto n = numbers.find(m.arch + ".expert_count"); m.has_experts = n != numbers.end() && n->second > 0;
    return m;
}

std::string settings_name(const std::string & model) {
    std::string n = model.substr(model.rfind('/') + 1); unsigned part, of; if (gguf_part_numbers(n.c_str(), &part, &of)) n.resize(n.size() - GGUF_PART_TAIL); else if (n.size() > 5 && n.compare(n.size() - 5, 5, ".gguf") == 0) n.resize(n.size() - 5);
    const auto small = [](std::string s) { for (char & c : s) c = c >= 'A' && c <= 'Z' ? (char) (c + 32) : (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || strchr("._-", c) ? c : '-'; return s; };
    n = small(n); ModelFile m; try { m = read_model_file(model); } catch (const Refusal &) {}
    static const std::regex format("(^|[-_.])((i?q[1-9](_(0|1|k|nl|xxs|xs|s|m|l|xl))*)|bf16|fp?16|fp?32)(?=$|[-_.])"), it("-it(?=$|-)"), size("(^|-)([0-9]+(\\.[0-9]+)?b)(?=$|-)"), active("(^|[^a-z0-9])(a[0-9]+(\\.[0-9]+)?b)(?=$|[^a-z0-9])");
    std::smatch x; std::string end; if (std::regex_search(n, x, format)) { end = "-" + x[2].str(); n = x.prefix().str() + x.suffix().str(); } // the format comes last
    n = std::regex_replace(n, it, "", std::regex_constants::format_first_only);
    const size_t dash = n.find('-'); if (dash != std::string::npos && !m.arch.empty() && (n.substr(0, dash) + n.substr(dash + 1)).compare(0, m.arch.size(), m.arch) == 0 && m.arch.size() > dash && (n.size() == m.arch.size() + 1 || !isdigit((unsigned char) n[m.arch.size() + 1]))) n.erase(dash, 1); // gemma-4 is gemma4
    if (m.has_experts && !std::regex_search(n, active)) for (const std::string & from : { small(m.name), small(m.base) }) { std::smatch y, z; if (std::regex_search(from, y, active) && std::regex_search(n, z, size)) { n.insert((size_t) (z.position(2) + z.length(2)), "-" + y[2].str()); break; } }
    n += end; std::string out; for (char c : n) if (!(strchr("-._", c) && (out.empty() || (c == '-' && out.back() == '-')))) out += c;
    while (!out.empty() && strchr("-._", out.back())) out.pop_back();
    return out.empty() ? "model" : out.substr(0, 120);
}

bool needs_table(const std::string & model) {
    static model_info m; char err[4400]; if (model.empty() || mi_read(model.c_str(), &m, err, sizeof err)) return false;
    if (m.table) return false; // it is in the model's own files
    for (uint32_t i = 0; i < m.layers && i < 256; i++) if (m.part[i] & MI_ENGRAM) return true;
    return false;
}

// a draft layer behind the model's own layers, in the same file
static bool draft_layer_in(const std::string & model) {
    static model_info m; char err[4400]; return !model.empty() && !mi_read(model.c_str(), &m, err, sizeof err) && mi_draft_in(&m) == MI_DRAFT_INSIDE;
}

// The files made for a model often lie beside it: NAME.ts for its output layer and, for Quasar, a drafter (.df2 with its .books). Used if the settings say nothing about them, not even "".
static void look_beside(Config & c, bool general) {
    const bool head = !c.has("two-stage"), draft = !general && !c.has("model-draft") && c.integer("draft-max") > 0; if (!c.has("model") || (!head && !draft)) return;
    const std::string model = first_part(c.text("model")), folder = model.substr(0, model.rfind('/') + 1); std::string stem = model.substr(folder.size());
    unsigned part, of; if (gguf_part_numbers(stem.c_str(), &part, &of)) stem.resize(stem.size() - GGUF_PART_TAIL); else if (stem.size() > 5 && !strcasecmp(stem.c_str() + stem.size() - 5, ".gguf")) stem.resize(stem.size() - 5);
    const auto regular = [](const std::string & p, struct stat & st) { return !stat(p.c_str(), &st) && S_ISREG(st.st_mode) && !access(p.c_str(), R_OK); }; // a pipe of that name would be waited for
    std::vector<std::string> ts, df; struct stat st; std::unique_ptr<DIR, int (*)(DIR *)> d(opendir(folder.empty() ? "." : folder.c_str()), closedir); if (!d) return;
    while (const dirent * e = readdir(d.get())) { const std::string n = e->d_name; const auto ends = [&](const char * x) { const size_t k = strlen(x); return n.size() > k && n[0] != '.' && !n.compare(n.size() - k, k, x); }; if (head && ends(".ts")) ts.push_back(n); if (draft && ends(".df2")) df.push_back(n); }
    const auto first = [&](std::vector<std::string> & v, const std::string & own) { std::sort(v.begin(), v.end(), [&](const std::string & a, const std::string & b) { return (a != own) != (b != own) ? a == own : a < b; }); if (v.size() > 200) v.resize(200); };
    const auto use = [&](const char * name, const std::string & file, const char * what) { c.values[name] = { folder + file, "beside the model" }; c.beside.push_back(name); c.notes.push_back(std::string(what) + " " + printable(file) + ", found beside the model; --" + name + " \"\" leaves it out"); };
    if (!ts.empty()) { // it knows its model file; .ts is also the ending of programs and films
        first(ts, stem + ".ts"); const uint64_t tag = ts_model_tag(model.c_str());
        for (const auto & n : ts) { uint64_t t = 0; if (!tag || !regular(folder + n, st)) continue; if (std::ifstream f(folder + n, std::ios::binary); f.seekg(TS_TAG_AT) && f.read((char *) &t, 8) && t == tag) { use("two-stage", n, "shorter output layer:"); break; } }
    }
    if (!draft) return;
    // It only knows the size of its main model, so with several of them nobody can tell which is meant, unless one is named like the model.
    static model_info mi; char err[4400]; if (mi_read(model.c_str(), &mi, err, sizeof err)) return;
    const auto fitting = [&](const std::string & dir, std::vector<std::string> names) {
        std::vector<std::string> fit; first(names, stem + ".df2");
        for (const auto & n : names) {
            uint8_t page[4096] = { 0 }; uint32_t mask = 0; struct stat books; char why[200]; if (!regular(dir + n, st) || !regular(dir + n.substr(0, n.size() - 4) + ".books", books)) continue;
            std::ifstream f(dir + n, std::ios::binary); f.read((char *) page, sizeof page); if (df2_fit(page, (uint64_t) st.st_size, mi.vocab, 0, &mask, why, sizeof why)) fit.push_back(n);
        }
        return fit; };
    const auto several = [&](const std::vector<std::string> & v, const char * where) { std::string all; for (size_t i = 0; i < v.size() && i < 5; i++) all += (i ? ", " : "") + printable(v[i]); c.notes.push_back(std::string("no drafting: several drafters ") + where + " fit it (" + all + (v.size() > 5 ? ", ..." : "") + "); --model-draft FILE says which"); };
    const auto fit = fitting(folder, df);
    if (fit.size() == 1 || (!fit.empty() && fit[0] == stem + ".df2")) return use("model-draft", fit[0], "drafting with");
    if (!fit.empty()) return several(fit, "beside the model");
    // None there. summon notes for which model each drafter is and what each model was made from. A drafter for a related model does, too: for the original,
    // for a finetune of this one, or for another finetune of the same original. The nearest relative counts; its folder may be anywhere among the fetched ones.
    char real[PATH_MAX]; std::string at = realpath(folder.empty() ? "." : folder.c_str(), real) ? real : ""; Kept own = kept_at(at); if (own.path.empty() && at.rfind('/') != std::string::npos) own = kept_at(at = at.substr(0, at.rfind('/')));
    if (own.path.empty() || own.model.empty() || at.rfind('/') == std::string::npos) return;
    const std::string up = at.substr(0, at.rfind('/')); if (up.rfind('/') == std::string::npos) return;
    std::vector<std::string> line = own.from; line.insert(line.begin(), own.model);
    struct Near { int steps; std::string file, of; }; std::vector<Near> made, raw;
    for (const auto & k : kept_in(up.substr(0, up.rfind('/')))) {
        std::vector<std::string> theirs = k.from; theirs.insert(theirs.begin(), k.model); int steps = steps_between(line, theirs); std::string whose = k.model; bool noted = false;
        for (const auto & x : k.drafters) {
            const int n = steps_between(line, x.line); if (n < 0) continue;
            if (!noted || n < steps) { steps = n; whose = x.line[0]; noted = true; } // what is known of the drafter counts more than whose folder it is
            const std::string & w = x.file; if (w.find('/') != std::string::npos && w.size() > 12 && !strcasecmp(w.c_str() + w.size() - 12, ".safetensors") && regular(k.path + "/" + w, st)) raw.push_back({ n, k.path + "/" + w.substr(0, w.rfind('/')), x.line[0] });
        }
        if (steps < 0) continue;
        std::vector<std::string> names; for (const auto & p : folders_in(k.path)) if (p.size() > 4 && !p.compare(p.size() - 4, 4, ".df2")) names.push_back(p.substr(k.path.size() + 1));
        for (const auto & n : fitting(k.path + "/", names)) made.push_back({ steps, k.path + "/" + n, whose });
    }
    const auto nearer = [](const Near & a, const Near & b) { return a.steps < b.steps; }; std::stable_sort(made.begin(), made.end(), nearer); std::stable_sort(raw.begin(), raw.end(), nearer);
    if (!made.empty()) {
        const Near & use_it = made[0]; std::vector<std::string> same; for (const auto & x : made) if (x.steps == use_it.steps) same.push_back(x.file);
        if (same.size() > 1) return several(same, "for related models");
        c.values["model-draft"] = { use_it.file, "for " + use_it.of }; c.beside.push_back("model-draft");
        c.notes.push_back("drafting with " + printable(use_it.file) + ", made for " + printable(use_it.of) + (use_it.of == own.model ? "" : ", a relative of this model: the answers stay right, but fewer guesses may be accepted") + "; --model-draft \"\" leaves it out");
    }
    if (!raw.empty() && (made.empty() || raw[0].steps < made[0].steps)) c.notes.push_back(std::string(made.empty() ? "no drafting: a drafter" : "a closer drafter") + " for " + printable(raw[0].of) + " was fetched, but its files for hexed are not made yet: hexed brew " + printable(raw[0].file) + " --for " + printable(model));
}

void fit_to_model(Config & c, const ModelFile & m, int family) {
    if (family != MI_STEPS && family != MI_QWEN4) return;
    const bool general = family == MI_STEPS; const std::string who = general ? "the universal loader" : "Quasar";
    const long long engine = 1048576, unit = general ? 32 : 16, most = m.context ? std::min(engine, general ? std::max(unit, m.context / unit * unit) : (m.context + 15) / 16 * 16) : engine;
    const auto personal = [&](const std::string & name) { const std::string & o = c.values.at(name).origin; return o == "flag" || o.compare(0, 8, "variable") == 0 || o.compare(0, 6, "models") == 0; };
    const auto adapt = [&](const std::string & name, const json & fits, const std::string & why) {
        if (!c.has(name) || c[name] == fits) return;
        Value & v = c.values[name];
        if (v.origin != "built-in" && personal(name)) throw Refusal("--" + name + " " + v.value.dump() + " does not fit this model: " + why);
        if (v.origin != "built-in") c.notes.push_back("\"" + name + "\" is " + fits.dump() + " instead of " + v.value.dump() + ": " + why);
        v = { fits, "built-in for " + who };
    };
    if (c.integer("ctx-size") > most) adapt("ctx-size", most, std::string(most < engine ? "the model" : "the engine") + " holds at most " + std::to_string(most) + " tokens, prompt and answer together");
    const long long ctx = c.integer("ctx-size", most);
    half_the_context(c); // the context may just have become smaller
    if (c.integer("predict") >= ctx) adapt("predict", ctx / 2, "the context holds " + std::to_string(ctx) + " tokens in all");
    // on by default for files that have one; only who asks for it is told that there is none
    if (c.has("draft-mtp") && c.values.at("draft-mtp").origin == "built-in" && (!general || !c.has("model") || !draft_layer_in(c.text("model")))) c.values.erase("draft-mtp");
    if (general) { // what only Quasar's engine program has
        if (c.integer("ubatch-size") > 8192) adapt("ubatch-size", 8192, "the universal loader reads at most 8192 tokens at a time");
        adapt("threads", 0, "the universal loader packs the weights in its own way");
        const auto drop = [&](const char * k, const std::string & why) { if (!c.has(k)) return; const json v = c[k]; if (v != "" && v != false) c.notes.push_back(std::string(k) + " is ignored: " + why); c.values.erase(k); };
        drop("model-draft", "a drafter works with Quasar only; --draft-text guesses without one");
        drop("compact", "the universal loader has no smaller kernels");
        drop("load-power-mode", "the universal loader has no level of its own for loading"); drop("table", "this model has no engram layers");
        if (c.has("ssd-awake")) adapt("ssd-awake", "off", "the universal loader does not keep the SSD awake");
    }
    else {
        for (const char * k : { "cache-type-k", "cache-type-v" }) if (c.has(k) && c.text(k) == "f16") adapt(k, "q8_0", "Quasar caches keys and values in 8 bits at most");
        if (c.has("draft-mtp") && c.flag("draft-mtp")) { c.notes.push_back("draft-mtp is ignored: the engine for Quasar cannot use its draft layer yet; a DFlash2 drafter (model-draft) works with it"); c.values.erase("draft-mtp"); }
        if (c.has("cache-rotation")) { if (c.text("cache-rotation") == "off") c.notes.push_back("cache-rotation is ignored: Quasar's cached keys are never rotated"); c.values.erase("cache-rotation"); }
    }
    // the general settings can name one file, but each belongs to one model file
    if (c.has("two-stage") && c.has("model") && !personal("two-stage") && !access(c.text("two-stage").c_str(), R_OK) && !access(c.text("model").c_str(), R_OK) && !ts_fits(c.text("two-stage").c_str(), c.text("model").c_str())) { c.values.erase("two-stage"); look_beside(c, general); if (!c.has("two-stage")) c.notes.push_back("two-stage is ignored: the file was made for another model. hexed brew --two-stage makes one for this model"); }
    else look_beside(c, general);
    if (c.has("expert-ram") && (!general || !m.has_experts)) {
        if (c.values.at("expert-ram").origin != "built-in" && c["expert-ram"] != "auto") c.notes.push_back(std::string("expert-ram is ignored: ") + (general ? "this model has no experts" : "Quasar's experts always lie in memory, for now"));
        c.values.erase("expert-ram");
    }
    if (c.integer("ubatch-size") > ctx) adapt("ubatch-size", ctx / 2 * 2, "it cannot be larger than the context");
}

void complete_sampling(Config & c, const ModelFile & m, const std::string & model_path) {
    std::map<std::string, Value> found = m.sampling;
    std::ifstream f(model_path.substr(0, model_path.rfind('/') + 1) + "generation_config.json");
    if (f) {
        std::string t((size_t) 65536, 0); f.read(&t[0], (std::streamsize) t.size()); t.resize((size_t) f.gcount());
        const json j = json::parse(t, nullptr, false); const std::string origin = "generation_config.json";
        if (j.is_object()) {
            if (j.contains("do_sample") && j["do_sample"] == false) take(found, "temp", 0, origin);
            for (const auto & [theirs, ours] : std::vector<std::pair<const char *, const char *>>{ { "temperature", "temp" }, { "top_p", "top-p" }, { "top_k", "top-k" }, { "min_p", "min-p" }, { "repetition_penalty", "repeat-penalty" } })
                if (j.contains(theirs) && j[theirs].is_number()) take(found, ours, j[theirs].get<double>(), origin);
        }
    }
    const bool plain = c.text("reasoning-effort") == "off";
    struct Advice { const char * arch; bool plain; double temp, top_p, top_k, presence; };
    static const Advice advice[] = { // the makers' model pages, read on 2026-12-25
        { "qwen4exp", false, 1.0, 0.95, 20, 0 }, { "qwen4exp", true, 0.7, 0.8, 20, 1.5 },
        { "qwen3", false, 0.6, 0.95, 20, 0 },    { "qwen3", true, 0.7, 0.8, 20, 0 },
    };
    for (const auto & a : advice) if (m.arch == a.arch && plain == a.plain) {
        const std::string origin = std::string("maker's advice for ") + a.arch + (plain ? " without reasoning" : "");
        take(found, "temp", a.temp, origin); take(found, "top-p", a.top_p, origin); take(found, "top-k", a.top_k, origin); take(found, "presence-penalty", a.presence, origin);
    }
    const std::string origin = "built-in";
    take(found, "temp", plain ? 0.7 : 1.0, origin); take(found, "top-p", plain ? 0.8 : 0.95, origin); take(found, "top-k", 20, origin); take(found, "min-p", 0, origin);
    take(found, "repeat-penalty", 1, origin); take(found, "repeat-last-n", 64, origin); take(found, "presence-penalty", 0, origin);
    for (const auto & [name, v] : found) if (!c.has(name)) c.values[name] = v;
}

} // namespace hexed
