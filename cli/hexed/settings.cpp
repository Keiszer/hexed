#include "settings.h"
#include "../gguf_part.h"
#include "sandbox.h"
#include <algorithm>
#include <dirent.h>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <set>
#include <sstream>
#include <sys/stat.h>
#include <unistd.h>

namespace hexed {

// ---- the table ----

const std::vector<Setting> & settings() {
    static const std::vector<const char *> none;
    static const std::vector<const char *> power = { "burst", "high_performance", "sustained_high_performance", "balanced", "low_balanced", "high_power_saver", "power_saver", "low_power_saver" };
    static const std::vector<Setting> all = {
        { "model", { "-m", "--gguf" }, Type::Path, nullptr, 0, 0, none, MODEL_COMMANDS, true, nullptr, "GGUF file to load" },
        { "table", {}, Type::Path, nullptr, 0, 0, none, MODEL_COMMANDS, true, nullptr, "engram table, only for models with engram layers and only if it is not found by itself" },
        { "model-draft", { "-md", "--draft-model" }, Type::Path, nullptr, 0, 0, none, SERVE, true, nullptr, "drafter's file (.df2, with its .books beside it): a small second model guesses tokens, the model checks them; faster for most texts, the same probabilities. Not set: the one that lies beside the model, if there is one; \"\": none" },
        { "draft-text", {}, Type::Flag, "false", 0, 0, none, SERVE, true, nullptr, "guess from the conversation itself: text that comes again is written faster; needs no second model, and is always on with one" },
        { "draft-mtp", {}, Type::Flag, "true", 0, 0, none, SERVE, true, nullptr, "guess with the draft layer (MTP) that some model files hold, such as Qwen3.8-27B: faster writing, reading about 3 % slower, more memory by that layer's size; needs no second file, and guesses from the conversation, too. Without effect if the file has none, and with Quasar" },
        { "draft-max", { "--draft", "--draft-n" }, Type::Int, "5", 0, 7, none, SERVE, true, nullptr, "most tokens guessed at a time; 0: no drafting" },
        { "two-stage", {}, Type::Path, nullptr, 0, 0, none, SERVE, true, nullptr, "small matrix of the output layer (.ts), made for exactly one model file: scores only the tokens that can matter, about 1 ms less for every token written. hexed brew --two-stage makes it. Not set: the one that lies beside the model, if there is one; \"\": none. Used when top-k, plus the window of a repetition penalty, is 128 or less, or when only min-p cuts" },
        { "alias", { "-a" }, Type::Text, nullptr, 0, 0, none, SERVE, true, nullptr, "model name in the API; otherwise the file name without .gguf" },
        { "ctx-size", { "-c", "--context" }, Type::Int, "32768", 16, 1048576, none, SERVE | TUNE, true, nullptr, "tokens of context, prompt and answer together, rounded up to a multiple of 16; about 15 KB of memory each, 11 KB with q5_0 for keys and values" },
        { "predict", { "-n", "--n-predict", "--gen-tokens" }, Type::Int, nullptr, 1, 1048576, none, SERVE, true, nullptr, "most tokens of one answer; a request may ask for fewer. Default: half the context" },
        { "ubatch-size", { "-ub", "-b", "--batch-size" }, Type::Int, "4096", 0, 16384, none, SERVE | TUNE, true, nullptr, "prompt tokens read together, an even number from 4; 0 reads one at a time. A size you set is used or refused, with what would fit; without one hexed takes the largest that fits and says so" },
        { "cache-type-k", { "-ctk" }, Type::Name, "\"q8_0\"", 0, 0, { "f16", "q8_0", "q5_0", "q4_0" }, SERVE | TUNE, true, nullptr, "format of the cached keys, from exact to small; f16 is not rounded and only there for reference, to compare the others with; Quasar does not have it. The ones below q8_0 save more memory in long contexts; how much accuracy they cost depends on the model" },
        { "cache-type-v", { "-ctv" }, Type::Name, "\"q8_0\"", 0, 0, { "f16", "q8_0", "q5_0", "q4_0" }, SERVE | TUNE, true, nullptr, "format of the cached values; as for the keys" },
        { "cache-rotation", {}, Type::Name, "\"on\"", 0, 0, { "on", "off" }, SERVE | TUNE, true, nullptr, "with cached keys in q8_0, q5_0 or q4_0: rotates them before they are rounded, so that a few large numbers cost less accuracy. Not for f16, which is not rounded, and not for Quasar" },
        { "temp", { "--temperature" }, Type::Number, nullptr, 0, 100, none, SERVE, true, nullptr, "temperature; 0 always takes the most likely token; otherwise the model's own value" },
        { "top-p", {}, Type::Number, nullptr, 0, 1, none, SERVE, true, nullptr, "sample from the most likely tokens that together reach this share; otherwise the model's own value" },
        { "top-k", {}, Type::Int, nullptr, 0, 1000000, none, SERVE, true, nullptr, "sample from this many tokens at most, 0 for all; otherwise the model's own value" },
        { "min-p", {}, Type::Number, nullptr, 0, 1, none, SERVE, true, nullptr, "leave out tokens less likely than this share of the most likely one; otherwise the model's own value" },
        { "repeat-penalty", {}, Type::Number, nullptr, 0.01, 100, none, SERVE, true, nullptr, "above 1: make repeated tokens less likely; otherwise the model's own value" },
        { "repeat-last-n", {}, Type::Int, nullptr, 0, 1048576, none, SERVE, true, nullptr, "how many of the last tokens count as repeated" },
        { "presence-penalty", {}, Type::Number, nullptr, -2, 2, none, SERVE, true, nullptr, "above 0: make tokens that already occurred less likely" },
        { "seed", { "-s" }, Type::Int, nullptr, 0, 9007199254740991.0, none, SERVE, true, nullptr, "makes sampling repeatable; otherwise random" },
        { "reasoning-effort", { "--effort" }, Type::Name, nullptr, 0, 0, { "xhigh", "high", "low", "off" }, SERVE, true, nullptr, "how much the model reasons before it answers; otherwise its template decides" },
        { "chat-template-file", { "--chat-template" }, Type::Path, nullptr, 0, 0, none, SERVE, true, nullptr, "Jinja chat template instead of the model's own" },
        { "chat-template-kwargs", { "--template-vars" }, Type::Object, nullptr, 0, 0, none, SERVE, true, nullptr, "extra variables for the template, a JSON object" },
        { "host", {}, Type::Text, nullptr, 0, 0, none, SERVE, true, nullptr, "address to listen on: 0.0.0.0 for everywhere; here takes only 127.0.0.1" },
        { "port", {}, Type::Int, nullptr, 0, 65535, none, SERVE, true, nullptr, "port to listen on: 8642 for everywhere; 0 takes any free one, as here does" },
        { "api-key", {}, Type::Text, nullptr, 0, 0, none, EVERYWHERE, false, "HEXED_API_KEY", "key that clients must send; others can see it in the process list, so prefer the key file" },
        { "api-key-file", {}, Type::Path, nullptr, 0, 0, none, EVERYWHERE, true, nullptr, "file with the key; made on the first start" },
        { "no-auth", {}, Type::Flag, nullptr, 0, 0, none, EVERYWHERE, false, nullptr, "no key: everyone who can reach this machine can use the model" },
        { "no-monitor", {}, Type::Flag, nullptr, 0, 0, none, EVERYWHERE, true, nullptr, "log lines instead of the monitor" },
        { "network-access", {}, Type::Name, "\"listed\"", 0, 0, { "listed", "open", "off" }, HERE, false, nullptr, "websites for Pi in its sandbox: those listed in the config file, every public one, or none; wins over harness.network-access there" },
        { "sandbox-access", {}, Type::Text, nullptr, 0, 0, none, HERE, false, nullptr, "what of yours the sandbox may use, separated by commas: shell (shell settings), git (name and settings), ssh (your keys through the SSH agent), github (your login, as a token the model could read), or all; adds to harness.access in the config file" },
        { "fresh", {}, Type::Flag, nullptr, 0, 0, none, SERVE, false, nullptr, "leaves out the model's own settings and what was loaded last: only the config file and the options given now, and nothing is saved" },
        { "tui", {}, Type::Name, "\"last\"", 0, 0, { "last", "pi-bolt", "pi" }, HERE, true, nullptr, "the program in the terminal: Pi-Bolt or plain Pi; last: with both installed the one you started last" },
        { "no-sidebar", {}, Type::Flag, nullptr, 0, 0, none, HERE, true, nullptr, "Pi alone, without the tabs Monitor and Terminal beside it" },
        { "no-sandbox", {}, Type::Flag, nullptr, 0, 0, none, HERE, false, nullptr, "Pi sees all your files and the whole network" },
        { "power-mode", {}, Type::Name, "\"burst\"", 0, 0, power, SERVE | TUNE, true, "HOST_ENGINE_POWER_MODE", "clock and voltage of the DSP" },
        { "load-power-mode", {}, Type::Name, nullptr, 0, 0, power, SERVE | TUNE, true, nullptr, "the same while the model loads, for example low_power_saver against heat; otherwise power-mode counts there, too" },
        { "ram-headroom", {}, Type::Number, nullptr, 0, 64, none, SERVE | TUNE, true, nullptr, "GB of memory that stay free beside the model; idle memory of other programs goes to zram and swap for it. Given: at least that much, or no start; otherwise 1, or what the others can give up" },
        { "expert-ram", {}, Type::Memory, "\"auto\"", 0.1, 1024, none, SERVE | TUNE, true, nullptr, "for models with experts: how much of them lies in memory; the others are read from the SSD when an answer needs them, which makes it slower. auto: all, or as many as fit once other programs have given up idle memory; free: as many as fit without that; or a number of GB, to keep memory for other programs. Not for Quasar yet" },
        { "shared-memory", {}, Type::Name, "\"on\"", 0, 0, { "on", "off" }, SERVE | TUNE, true, "HOST_ENGINE_SHARED_MEMORY", "one work area for all DSP sessions, which never work at the same time: about 560 MB less with two sessions; off: one for each, as before" },
        { "compact", {}, Type::Flag, "false", 0, 0, none, SERVE | TUNE, true, nullptr, "smaller kernels: less memory, slower" },
        { "sessions", {}, Type::Int, "0", 0, 10, none, SERVE | TUNE, true, nullptr, "DSP sessions, 0 or 2 to 10; 0: as few as fit. More sessions are slower" },
        { "threads", { "-t", "--load-threads" }, Type::Int, "0", 0, 64, none, SERVE | TUNE, true, nullptr, "threads that pack the weights while loading; 0: all" },
        { "ssd-awake", {}, Type::Awake, "10", 0, 86400, none, SERVE, true, nullptr, "seconds the SSD stays awake after an answer, or always, or off; needs the helper" },
        { "log-file", {}, Type::Path, nullptr, 0, 0, none, SERVE, true, nullptr, "log of the engine and the server; new lines are added at the end" },
    };
    return all;
}

const Setting * find_setting(const std::string & name) {
    for (const auto & s : settings()) if (name == s.name) return &s;
    return nullptr;
}
const Setting * find_flag(const std::string & typed) {
    for (const auto & s : settings()) {
        if (typed == std::string("--") + s.name) return &s;
        for (const char * a : s.aliases) if (typed == a) return &s;
    }
    return nullptr;
}

const std::vector<Limit> & server_limits() {
    static const std::vector<Limit> all = {
        { "queue", 8, 0, 64, "requests that may wait while one is answered" },
        { "max-request-mb", 8, 1, 256, "largest request" },
        { "connections", 32, 2, 256, "open connections" },
        { "request-seconds", 30, 1, 600, "time a client has to send its whole request" },
        { "stall-seconds", 60, 5, 3600, "time a client may stop reading its answer before the answer is cancelled" },
        { "conversations", 2, 1, 2, "conversations kept in memory. The one you leave is only kept if 1 GB stays free beside it; the start says so if there is too little memory for that" },
        { "conversation-timeout", 300, 0, 604800, "seconds after which the conversation used less recently is forgotten; 0: never" },
        { "turn-minutes", 5, 0, 1440, "how long one conversation may go on while others wait; an answer is never cut off" },
    };
    return all;
}

// ---- small helpers ----

std::string printable(const std::string & s, size_t most) {
    std::string out;
    for (size_t i = 0; i < s.size() && out.size() < most; i++) {
        const unsigned char c = (unsigned char) s[i];
        if (c == '\n' || c == '\t') out += ' ';
        else if (c < 32 || c == 127) out += '?';
        else if (c == 0xC2 && i + 1 < s.size() && (unsigned char) s[i + 1] < 0xA0) { out += '?'; i++; } // the control characters U+0080 to U+009F
        else out += (char) c;
    }
    return out.size() >= most ? out + "..." : out;
}

std::string expand_home(const std::string & path) {
    if (path != "~" && path.compare(0, 2, "~/") != 0) return path;
    const char * home = getenv("HOME");
    if (!home || !*home) throw Refusal("cannot expand " + printable(path) + ": HOME is not set");
    return home + path.substr(1);
}

std::string nearest(const std::string & word, const std::vector<std::string> & words) {
    std::string best; size_t least = 1 + word.size() / 3;
    for (const auto & w : words) {
        std::vector<size_t> row(w.size() + 1);
        for (size_t j = 0; j <= w.size(); j++) row[j] = j;
        for (size_t i = 1; i <= word.size(); i++) {
            size_t corner = row[0]; row[0] = i;
            for (size_t j = 1; j <= w.size(); j++) {
                const size_t up = row[j];
                row[j] = std::min({ up + 1, row[j - 1] + 1, corner + (word[i - 1] != w[j - 1]) });
                corner = up;
            }
        }
        if (row[w.size()] <= least && (best.empty() || row[w.size()] < least)) { best = w; least = row[w.size()]; }
    }
    return best;
}

// Walks a JSON text with comments and calls back at every key, with the keys above it. The text has been parsed before, so it is well formed.
static void each_key(const std::string & s, const std::function<void(const std::vector<std::string> &, int)> & found) {
    std::vector<std::string> path; std::vector<bool> object; std::string last; int line = 1; bool is_key = false;
    for (size_t i = 0; i < s.size(); i++) {
        const char c = s[i];
        if (c == '\n') line++;
        else if (c == '/' && i + 1 < s.size() && s[i + 1] == '/') { while (i + 1 < s.size() && s[i + 1] != '\n') i++; }
        else if (c == '/' && i + 1 < s.size() && s[i + 1] == '*') { for (i += 2; i + 1 < s.size() && !(s[i] == '*' && s[i + 1] == '/'); i++) line += s[i] == '\n'; i++; }
        else if (c == '"') {
            const size_t from = i;
            for (i++; i < s.size() && s[i] != '"'; i++) if (s[i] == '\\') i++;
            const std::string raw = s.substr(from, i - from + 1);
            if (is_key && !object.empty() && object.back()) {
                last = json::parse(raw).get<std::string>(); is_key = false;
                auto at = path; at.push_back(last); found(at, line);
            }
        }
        else if (c == '{') { if (!object.empty()) path.push_back(last); object.push_back(true); is_key = true; }
        else if (c == '[') { if (!object.empty()) path.push_back(last); object.push_back(false); last = "[]"; }
        else if (c == '}' || c == ']') { object.pop_back(); if (!path.empty()) path.pop_back(); }
        else if (c == ',') is_key = !object.empty() && object.back();
    }
}

int line_of(const std::string & text, const std::vector<std::string> & path) {
    int at = 0;
    each_key(text, [&](const std::vector<std::string> & p, int line) { if (!at && p == path) at = line; });
    return at;
}

// ---- values ----

static std::string joined(const std::vector<const char *> & words) {
    std::string s;
    for (const char * w : words) s += (s.empty() ? "" : ", ") + std::string(w);
    return s;
}
static std::string shown(double v) {
    char b[40]; snprintf(b, sizeof b, v == std::floor(v) && std::fabs(v) < 1e15 ? "%.0f" : "%g", v); return b;
}

// Checks a value and gives it its final form. Throws a plain text without the setting's name.
static json checked(const Setting & s, const json & v) {
    switch (s.type) {
        case Type::Flag:
            if (!v.is_boolean()) throw std::runtime_error("takes true or false");
            return v;
        case Type::Object:
            if (!v.is_object()) throw std::runtime_error("takes a JSON object such as {\"enable_thinking\": false}");
            return v;
        case Type::Text: case Type::Path:
            if (v == "" && (std::string(s.name) == "model-draft" || std::string(s.name) == "two-stage")) return v; // no drafter, said in so many words
            if (!v.is_string() || v.get<std::string>().empty()) throw std::runtime_error("takes a text");
            if (v.get<std::string>().find('\0') != std::string::npos) throw std::runtime_error("holds a zero byte");
            return v;
        case Type::Name:
            if (v.is_string()) for (const char * c : s.choices) if (v.get<std::string>() == c) return v;
            throw std::runtime_error("is one of " + joined(s.choices));
        case Type::Awake:
            if (v.is_string() && (v == "always" || v == "off")) return v;
            if (!v.is_number()) throw std::runtime_error("is a number of seconds, always or off");
            break;
        case Type::Memory:
            if (v.is_string()) { // 10, 10G and 10GB are the same
                if (v == "auto" || v == "free") return v;
                std::string t = v.get<std::string>(); for (const char * u : { "GB", "G" }) { const size_t n = strlen(u); if (t.size() > n && t.compare(t.size() - n, n, u) == 0) { t.resize(t.size() - n); break; } }
                char * end = nullptr; if (!t.empty() && t.find_first_not_of("0123456789.") == std::string::npos) { const double d = strtod(t.c_str(), &end); if (!*end) return checked(s, d); }
            }
            if (!v.is_number()) throw std::runtime_error("is a number of GB, auto or free");
            break;
        default: break;
    }
    if (!v.is_number()) throw std::runtime_error("takes a number");
    const double d = v.get<double>();
    if (!std::isfinite(d) || d < s.low || d > s.high) throw std::runtime_error("is " + shown(s.low) + " to " + shown(s.high));
    if (s.type == Type::Number || s.type == Type::Memory) return d;
    if (d != std::floor(d)) throw std::runtime_error("takes a whole number");
    long long n = (long long) d; const std::string name = s.name;
    if (name == "ctx-size") n = (n + 15) / 16 * 16;
    if (name == "ubatch-size" && n && (n < 4 || n % 2)) throw std::runtime_error("is 0 or an even number from 4 to 16384");
    if (name == "sessions" && n == 1) throw std::runtime_error("is 0 or 2 to 10");
    return n;
}

// A value as typed on the command line or in a variable.
static json typed(const Setting & s, const std::string & t) {
    if (s.type == Type::Text || s.type == Type::Path || s.type == Type::Name || s.type == Type::Memory) return checked(s, t);
    if (s.type == Type::Awake && (t == "always" || t == "off")) return checked(s, t);
    if (s.type == Type::Object) {
        const json v = json::parse(t, nullptr, false);
        if (v.is_discarded()) throw std::runtime_error("is not valid JSON");
        return checked(s, v);
    }
    // strtod would also take hexadecimal numbers, nan and leading blanks
    if (t.empty() || t.find_first_not_of("0123456789+-.eE") != std::string::npos) throw std::runtime_error("takes a number");
    char * end = nullptr; const double d = strtod(t.c_str(), &end);
    if (*end) throw std::runtime_error("takes a number");
    return checked(s, d);
}

const json & Config::operator[](const std::string & name) const {
    const auto i = values.find(name);
    if (i == values.end()) throw std::logic_error("setting " + name + " has no value");
    return i->second.value;
}
std::string Config::text(const std::string & name, const std::string & otherwise) const { return has(name) ? (*this)[name].get<std::string>() : otherwise; }
long long Config::integer(const std::string & name, long long otherwise) const { return has(name) ? (*this)[name].get<long long>() : otherwise; }
double Config::number(const std::string & name, double otherwise) const { return has(name) ? (*this)[name].get<double>() : otherwise; }
bool Config::flag(const std::string & name) const { return has(name) && (*this)[name].get<bool>(); }

// ---- the config file ----

const std::string & deployed_folder() {
    static const std::string folder = [] { // asked once: the folder may be replaced by a newer one while this runs
        char self[PATH_MAX]; const ssize_t n = readlink("/proc/self/exe", self, sizeof self - 1); if (n <= 0) return std::string();
        const std::string f(self, (size_t) n), at = f.substr(0, f.rfind('/')); struct stat st;
        return lstat((at + "/configs").c_str(), &st) == 0 && S_ISDIR(st.st_mode) && st.st_uid == geteuid() && !(st.st_mode & 022) && access((at + "/configs").c_str(), W_OK | X_OK) == 0 ? at : std::string();
    }();
    return folder;
}
std::string default_config_path() {
    if (!deployed_folder().empty()) return deployed_folder() + "/configs/config.json";
    const char * x = getenv("XDG_CONFIG_HOME");
    return (x && *x == '/' ? std::string(x) : expand_home("~/.config")) + "/hexed/config.json";
}

// Websites Pi may reach unless the config file has a list of its own: search, documentation and packages.
const std::vector<std::string> & usual_sites() {
    static const std::vector<std::string> all = {
        "duckduckgo.com", "wikipedia.org", "github.com", "githubusercontent.com", "gitlab.com", "stackoverflow.com", "stackexchange.com",
        "python.org", "pypi.org", "pythonhosted.org", "npmjs.org", "npmjs.com", "nodejs.org", "mozilla.org",
        "crates.io", "rust-lang.org", "docs.rs", "golang.org", "go.dev", "cppreference.com", "gnu.org",
        "kernel.org", "llvm.org", "fedoraproject.org", "debian.org"
    };
    return all;
}
static std::string site_lines() {
    std::string s, line;
    for (const auto & x : usual_sites()) { const bool last = &x == &usual_sites().back(); line += (line.empty() ? "      \"" : " \"") + x + (last ? "\"" : "\","); if (line.size() > 100 || last) { s += line + (last ? "" : "\n"); line.clear(); } }
    return s;
}

std::string default_config_text(const Seed & seed) {
    const std::string model = "\"model\": " + json(seed.model).dump(), table = seed.engram || !seed.table.empty() ? ", \"table\": " + json(seed.table).dump() : "";
    return std::string(R"({
  "version": 1,

  // Flags by their long names that count for every model, for "hexed here" and "hexed everywhere". "hexed config list" shows all of them.
  // What belongs to one model, such as "ctx-size" or "temp", stands in the file of that model: see the end. Here it would only count for the model named below.
  "args": {
    // To set one of these, change it and take away the two slashes before it:
    // "ram-headroom": 2,
    // "ssd-awake": 30,
  },

  // Environment variables of the engine: HOST_ENGINE_POWER_MODE, HOST_ENGINE_SHARED_MEMORY, HOST_ENGINE_VERBOSE, HEXED_CORES and HEXED_API_KEY are allowed.
  // HEXED_CORES: the processor cores for the engine: "auto" (up to four fast ones, kept awake while answering), "off", how many at most ("2"),
  // or a list of cores ("3,4,5" or "6-9"; one particular core: "3-3"). When the power profile takes a listed core away, the engine chooses by itself until it is back.
  "env": {
    "HOST_ENGINE_POWER_MODE": "burst"
  },

  // Flags for one command only. "model" is the GGUF file for the first start; after that, the model loaded last is used again.
  // "table" is its engram table; "" where it is found by itself, in the model's folder.
  "here": { "args": { )") + model + table + R"(, "port": 0 } },
  "everywhere": { "args": { )" + model + table + R"(, "host": "0.0.0.0", "port": 8642 } },

  // Limits of the server.
  "server": { "queue": 8, "max-request-mb": 8, "conversations": 2, "conversation-timeout": 300 },

  // Pi-Bolt or Pi in "hexed here". These options are read from this file only, never from one given with --config.
  // Pi runs in a sandbox: it sees the folder you start it in and settings of its own.
  // "network-access": "listed" lets it reach the websites in "sites" and everything below them, "open" every public one, "off" none.
  //        --network-access does the same for one start. Your home network is never reachable.
  // "access": what of yours it may use: "shell", "git", "ssh", "github" or "all"; --sandbox-access adds to it for one start.
  // "extensions": the extensions of your own Pi (~/.pi/agent) are loaded here, too, except those you have switched off there. false: none of them.
  // "hexed extensions" lets you choose single ones.
  // "read" and "write": more files and folders for it, for example "read": ["~/notes"].
  "harness": {
    "args": [], "env": {}, "extensions": true, "panel-key": "alt+s", "network-access": "listed", "access": [], "read": [], "write": [],
    "sites": [
)" + site_lines() + R"(
    ]
  }

  // Settings for one model lie in a file of their own in the folder "models" beside this one. It is made when the model is loaded for the first time, options given
  // at a start are saved there, and it counts before this file. A new model starts with what fits it. --config NAME loads one of them. A drafter ("model-draft")
  // belongs there, too: docs/drafting.md.
}
)";
}

static void make_folders(const std::string & file) {
    for (size_t i = 1; (i = file.find('/', i)) != std::string::npos; i++)
        if (mkdir(file.substr(0, i).c_str(), 0700) && errno != EEXIST) throw Refusal("cannot make the folder " + printable(file.substr(0, i)) + ": " + strerror(errno));
}

bool write_default_config(const std::string & path, const Seed & seed) {
    make_folders(path);
    const int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0) {
        if (errno == EEXIST) return false;
        throw Refusal("cannot write " + printable(path) + ": " + strerror(errno));
    }
    const std::string t = default_config_text(seed); size_t done = 0;
    while (done < t.size()) {
        const ssize_t n = write(fd, t.data() + done, t.size() - done);
        if (n < 0) { const int e = errno; close(fd); unlink(path.c_str()); throw Refusal("cannot write " + printable(path) + ": " + strerror(e)); }
        done += (size_t) n;
    }
    close(fd);
    return true;
}

namespace {

struct File {
    std::string path, text, folder;
    json top = json::object();

    [[noreturn]] void refuse(const std::vector<std::string> & at, const std::string & why) const {
        std::string key;
        for (const auto & k : at) key += (key.empty() ? "" : ".") + k;
        const int line = line_of(text, at);
        throw Refusal(printable(path) + (line ? " line " + std::to_string(line) : "") + ": " + (key.empty() ? "" : "\"" + printable(key) + "\" ") + why);
    }
    [[noreturn]] void unknown(std::vector<std::string> at, const std::vector<std::string> & known) const {
        const std::string n = nearest(at.back(), known);
        refuse(at, "is not a known key" + (n.empty() ? "" : " (did you mean \"" + n + "\"?)"));
    }
    const json * object(const json & in, std::vector<std::string> at) const {
        if (!in.contains(at.back())) return nullptr;
        const json & v = in.at(at.back());
        if (!v.is_object()) refuse(at, "takes an object: { ... }");
        return &v;
    }
};

// A comma after the last entry is easily left over when a line is added or taken away: it becomes a blank, so all places stay what they are.
void drop_last_commas(std::string & t) {
    size_t comma = std::string::npos; char before = 0; // the last sign that counts
    for (size_t i = 0; i < t.size(); i++) {
        const char c = t[i];
        if (c == '"') { comma = std::string::npos; before = c; for (i++; i < t.size() && t[i] != '"'; i++) if (t[i] == '\\') i++; continue; }
        if (c == '/' && i + 1 < t.size() && t[i + 1] == '/') { while (i < t.size() && t[i] != '\n') i++; continue; }
        if (c == '/' && i + 1 < t.size() && t[i + 1] == '*') { i = t.find("*/", i + 2); if (i == std::string::npos) return; i++; continue; }
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') continue;
        if ((c == '}' || c == ']') && comma != std::string::npos) t[comma] = ' ';
        comma = c == ',' && before && !strchr("{[,:", before) ? i : std::string::npos; before = c;
    }
}

File read_file(const std::string & path) {
    File f; f.path = path;
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    struct stat st;
    if (fd < 0 || fstat(fd, &st)) { const int e = errno; if (fd >= 0) close(fd); throw Refusal("cannot read the config file " + printable(path) + ": " + strerror(e)); }
    if (!S_ISREG(st.st_mode) || st.st_size > 1 << 20) { close(fd); throw Refusal("the config file " + printable(path) + (S_ISREG(st.st_mode) ? " is larger than 1 MB" : " is not a regular file")); }
    char b[65536]; ssize_t n;
    while ((n = read(fd, b, sizeof b)) > 0 && f.text.size() <= 1 << 20) f.text.append(b, (size_t) n);
    close(fd);
    drop_last_commas(f.text);
    try { f.top = json::parse(f.text, nullptr, true, true); }
    catch (const json::parse_error & e) {
        const size_t at = std::min(e.byte ? e.byte - 1 : 0, f.text.size());
        throw Refusal(printable(path) + " line " + std::to_string(1 + std::count(f.text.begin(), f.text.begin() + (std::ptrdiff_t) at, '\n')) + ": not valid JSON (a comma too many or missing?)");
    }
    if (!f.top.is_object()) throw Refusal(printable(path) + ": the file has to hold one object: { ... }");
    std::set<std::vector<std::string>> seen;
    each_key(f.text, [&](const std::vector<std::string> & p, int line) {
        if (std::find(p.begin(), p.end(), "[]") == p.end() && !seen.insert(p).second) throw Refusal(printable(path) + " line " + std::to_string(line) + ": \"" + printable(p.back()) + "\" is given twice"); });
    char real[PATH_MAX]; const std::string full = realpath(path.c_str(), real) ? real : path;
    f.folder = full.substr(0, full.rfind('/'));
    if (f.top.contains("env") && f.top["env"].is_object() && f.top["env"].contains("HEXED_API_KEY") && ((st.st_mode & 077) || st.st_uid != geteuid()))
        f.refuse({ "env", "HEXED_API_KEY" }, "is in a file that others can read; run: chmod 600 " + printable(path));
    return f;
}

// The settings of one "args" object.
void take_args(const File & f, const json & args, std::vector<std::string> at, unsigned command, const std::string & origin, std::map<std::string, Value> & into) {
    for (const auto & [key, v] : args.items()) {
        auto here = at; here.push_back(key);
        const Setting * s = find_setting(key);
        if (!s) {
            std::vector<std::string> known;
            for (const auto & x : settings()) if (x.in_file) known.push_back(x.name);
            const Setting * alias = find_flag("--" + key);
            if (alias) f.refuse(here, "is written \"" + std::string(alias->name) + "\" here");
            f.unknown(here, known);
        }
        if (!s->in_file) f.refuse(here, key == "api-key" ? "does not belong into this file; use \"api-key-file\"" : "is only taken on the command line");
        if (v == "" && (key == "model" || key == "table")) continue; // still to be filled in
        if (v == "" && (key == "model-draft" || key == "two-stage")) { if (s->commands & command) into[key] = { v, origin }; continue; } // no drafting, said in so many words
        json value;
        try { value = checked(*s, v); } catch (const std::runtime_error & e) { f.refuse(here, e.what()); }
        if (!(s->commands & command)) continue; // checked all the same, but of no use to this command
        if (s->type == Type::Path) { const std::string p = expand_home(value.get<std::string>()); value = p[0] == '/' ? p : f.folder + "/" + p; }
        into[key] = { value, origin };
    }
}

const std::vector<std::string> & allowed_variables() {
    static const std::vector<std::string> all = { "HOST_ENGINE_POWER_MODE", "HOST_ENGINE_SHARED_MEMORY", "HOST_ENGINE_VERBOSE", "HEXED_CORES", "HEXED_API_KEY" };
    return all;
}

} // namespace

// Arguments of llama.cpp that appear in copied commands and mean nothing here. true: a value follows.
static const std::map<std::string, bool> & ignored_flags() {
    static const std::map<std::string, bool> all = { { "--jinja", false }, { "--metrics", false }, { "-ngl", true }, { "--n-gpu-layers", true }, { "--gpu-layers", true }, { "-fa", true }, { "--flash-attn", true }, { "--mlock", false }, { "--no-mmap", false } };
    return all;
}

// ---- a file for every model, and which one was loaded last ----

std::string state_file(const std::string & name) { if (!deployed_folder().empty()) return deployed_folder() + "/configs/" + name; const char * x = getenv("XDG_STATE_HOME"); return (x && *x == '/' ? std::string(x) : expand_home("~/.local/state")) + "/hexed/" + name; }
static std::string last_path() { return state_file("last-start.json"); }
std::string models_folder() { const std::string p = default_config_path(); return p.substr(0, p.rfind('/')) + "/models"; }
static std::string model_file_path(const std::string & name) { return models_folder() + "/" + name + ".json"; }
static bool can_be_saved(const Setting & s) { // nothing secret and nothing that opens something
    for (const char * n : { "api-key", "no-auth", "no-sandbox", "sandbox-access", "network-access", "fresh", "model" }) if (s.name == std::string(n)) return false;
    return s.in_file && (s.commands & SERVE) != 0;
}
// What belongs to a model and not to the machine or the server.
static bool of_a_model(const std::string & name) {
    static const std::set<std::string> all = { "table", "alias", "ctx-size", "predict", "ubatch-size", "cache-type-k", "cache-type-v", "cache-rotation", "compact", "sessions", "expert-ram", "model-draft", "draft-text", "draft-mtp", "draft-max", "two-stage",
        "temp", "top-p", "top-k", "min-p", "repeat-penalty", "repeat-last-n", "presence-penalty", "seed", "reasoning-effort", "chat-template-file", "chat-template-kwargs" };
    return all.count(name) != 0;
}
static json read_last() {
    const int fd = open(last_path().c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK); struct stat st; std::string t; if (fd < 0) return json::object();
    if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_uid == geteuid() && st.st_size < 1 << 20) { t.resize((size_t) st.st_size); const ssize_t n = read(fd, &t[0], t.size()); t.resize(n > 0 ? (size_t) n : 0); }
    close(fd); const json j = json::parse(t, nullptr, false); return j.is_object() ? j : json::object();
}
static const char * command_name(Command c) { return c == HERE ? "here" : "everywhere"; }
static std::string absolute(const std::string & p) { char w[PATH_MAX]; return p.empty() || p[0] == '/' || !getcwd(w, sizeof w) ? p : std::string(w) + "/" + p; }
static std::string real_model(const std::string & p) { char b[4096], r[PATH_MAX]; const std::string f = gguf_first_part(p.c_str(), b, sizeof b); return realpath(f.c_str(), r) ? r : absolute(f); }
static std::string lower(std::string s) { for (char & c : s) if (c >= 'A' && c <= 'Z') c = (char) (c + 32); return s; }
static std::string without_ending(std::string n) { for (const char * e : { ".json", ".gguf" }) { const size_t k = strlen(e); if (n.size() > k && lower(n.substr(n.size() - k)) == e) return n.substr(0, n.size() - k); } return n; }

static std::string (*naming)(const std::string &) = nullptr;
void set_model_naming(std::string (*f)(const std::string & model)) { naming = f; }

// The names in the folder, in order.
static std::vector<std::string> model_names() {
    std::vector<std::string> all; DIR * d = opendir(models_folder().c_str()); if (!d) return all;
    while (const dirent * e = readdir(d)) { const std::string n = e->d_name; if (n[0] != '.' && n.size() > 5 && n.compare(n.size() - 5, 5, ".json") == 0) all.push_back(n.substr(0, n.size() - 5)); }
    closedir(d); std::sort(all.begin(), all.end()); return all;
}
static std::string model_in(const File & f) { // the model a file names, or empty
    if (!f.top.contains("args") || !f.top["args"].is_object() || !f.top["args"].contains("model") || !f.top["args"]["model"].is_string()) return {};
    const std::string p = expand_home(f.top["args"]["model"].get<std::string>()); return p.empty() || p[0] == '/' ? p : f.folder + "/" + p;
}
// The name of the file that belongs to a model: the one loaded last if it is for this model, the one named after it, any other; otherwise a free name.
static std::string name_for(const std::string & model, const std::string & last) {
    const std::string own = real_model(model); std::vector<std::string> fit;
    for (const auto & n : model_names()) try { const std::string m = model_in(read_file(model_file_path(n))); if (!m.empty() && real_model(m) == own) fit.push_back(n); } catch (const Refusal &) {} // damaged: told when it is the one that counts
    const auto has = [&](const std::string & n) { return std::find(fit.begin(), fit.end(), n) != fit.end(); };
    if (has(last)) return last;
    if (fit.size() == 1) return fit[0];
    const std::string usual = naming ? naming(own) : lower(without_ending(own.substr(own.rfind('/') + 1)));
    if (has(usual) || fit.empty()) for (int i = 1;; i++) { // a name is free if its model is gone: it was moved, or a newer file took its place
        const std::string n = i == 1 ? usual : usual + "-" + std::to_string(i); if (has(n) || access(model_file_path(n).c_str(), F_OK)) return n;
        const std::string m = model_in(read_file(model_file_path(n))); if (m.empty() || access(m.c_str(), F_OK)) return n;
    }
    return fit[0];
}

// Changing one value in a JSON text without touching the rest, remarks above all.
static size_t past_blank(const std::string & t, size_t i) {
    for (; i < t.size(); i++) {
        if (t[i] == '/' && i + 1 < t.size() && t[i + 1] == '/') { while (i < t.size() && t[i] != '\n') i++; if (i >= t.size()) break; continue; }
        if (t[i] == '/' && i + 1 < t.size() && t[i + 1] == '*') { i = t.find("*/", i + 2); if (i == std::string::npos) return t.size(); i++; continue; }
        if (!strchr(" \t\r\n", t[i])) break;
    }
    return std::min(i, t.size());
}
static size_t past_text(const std::string & t, size_t i) { for (i++; i < t.size() && t[i] != '"'; i++) if (t[i] == '\\') i++; return std::min(i + 1, t.size()); }
static size_t past_value(const std::string & t, size_t i) {
    if (i < t.size() && t[i] == '"') return past_text(t, i);
    if (i < t.size() && (t[i] == '{' || t[i] == '[')) { for (int deep = 0; i < t.size();) { i = past_blank(t, i); if (i >= t.size()) break; if (t[i] == '"') { i = past_text(t, i); continue; } deep += t[i] == '{' || t[i] == '['; deep -= t[i] == '}' || t[i] == ']'; i++; if (!deep) return i; } return t.size(); }
    while (i < t.size() && !strchr(",}] \t\r\n/", t[i])) i++;
    return i;
}
static std::string with_value(std::string t, const std::vector<std::string> & path, const json & v) {
    size_t at = past_blank(t, 0);
    for (size_t k = 0; k < path.size(); k++) { // at: the brace of the object
        size_t i = at + 1, last = std::string::npos, from = std::string::npos, to = 0;
        for (;;) {
            i = past_blank(t, i); if (i >= t.size() || t[i] != '"') break;
            const size_t e = past_text(t, i); const json name = json::parse(t.substr(i, e - i), nullptr, false);
            i = past_blank(t, e); if (i >= t.size() || t[i] != ':') return t;
            const size_t b = past_blank(t, i + 1); last = i = past_value(t, b); if (name == path[k]) { from = b; to = i; break; }
            i = past_blank(t, i); if (i < t.size() && t[i] == ',') i++;
        }
        if (from != std::string::npos) { if (k + 1 == path.size()) return t.replace(from, to - from, v.dump()); at = from; if (t[at] != '{') return t; continue; }
        json rest = v; for (size_t j = path.size() - 1; j > k; j--) rest = json{ { path[j], rest } };
        const std::string pad(2 * k + 2, ' '); std::string x = json(path[k]).dump() + ": ", y = rest.dump(2); for (char c : y) { x += c; if (c == '\n') x += pad; }
        if (last != std::string::npos) return t.insert(last, t.find('\n', at) < last ? ",\n" + pad + x : ", " + x); // on one line it stays on one line
        const size_t e = past_blank(t, at + 1); return t.insert(at + 1, "\n" + pad + x + (t.find('\n', at) < e ? "" : "\n" + pad.substr(2)));
    }
    return t;
}
static bool write_whole(const std::string & named, const std::string & text, bool follow) {
    char r[PATH_MAX]; const std::string p = follow && realpath(named.c_str(), r) ? r : named, t = p + ".new"; try { make_folders(p); } catch (const Refusal &) { return false; }
    unlink(t.c_str()); const int fd = open(t.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600); if (fd < 0) return false;
    const bool ok = write(fd, text.data(), text.size()) == (ssize_t) text.size(); if (close(fd) || !ok || rename(t.c_str(), p.c_str())) { unlink(t.c_str()); return false; }
    return true;
}
static std::string shown_value(const Setting & s, const json & v) { return s.type == Type::Flag ? (v == true ? "" : " off") : " " + (v == "" ? "none" : printable(s.type == Type::Path ? v.get<std::string>().substr(v.get<std::string>().rfind('/') + 1) : v.is_string() ? v.get<std::string>() : v.dump(), 80)); }

std::string remember_start(Command command, const Config & c) {
    if (c.typed.contains("fresh") || (c.own.empty() && c.named_file.empty())) return {};
    json state = read_last(); state["last"] = c.own.empty() ? c.named_file : c.own; std::string say;
    if (c.own.empty()) { for (const auto & [k, v] : c.typed.items()) { (void) v; if (const Setting * s = find_setting(k); s && can_be_saved(*s)) say = "the options given now are not saved: " + printable(c.named_file) + " is never changed by hexed"; } }
    else {
        const std::string path = model_file_path(c.own), part = command_name(command); const bool there = access(path.c_str(), F_OK) == 0; std::string text; json top;
        if (there) try { File f = read_file(path); text = f.text; top = f.top; } catch (const Refusal & e) { return std::string("nothing is saved: ") + e.what(); } // changed while the model was loading
        else { text = "{\n  \"version\": 1,\n\n  // Settings of this model; they count before those in ../config.json. Options given at a start are saved here.\n  \"args\": {\n    \"model\": " + json(c.own_model).dump() + "\n  }\n}\n"; top = json::parse(text, nullptr, false, true); }
        const auto put = [&](const std::vector<std::string> & at, const json & v) { json * x = &top; for (const auto & k : at) { if (!x->is_object()) return false; if (!x->contains(k)) (*x)[k] = &k == &at.back() ? json(nullptr) : json::object(); x = &(*x)[k]; } if (*x == v) return false; *x = v; text = with_value(text, at, v); return true; };
        const std::string old = there ? [&] { File f; f.top = top; const size_t e = path.rfind('/'); f.folder = path.substr(0, e); return model_in(f); }() : c.own_model;
        if (old.empty() || real_model(old) != real_model(c.own_model)) put({ "args", "model" }, c.own_model);
        for (const json * from : { &c.entry, &c.last, &c.typed }) if (from != &c.entry || !there) for (const auto & [k, given] : from->items()) {
            const Setting * s = find_setting(k); if (!s || !can_be_saved(*s) || (from != &c.typed && (c.typed.contains(k) || !c.has(k)))) continue;
            const json v = from == &c.typed ? given : c[k]; // as it was made to fit the model: in this file it counts as wanted, and what does not fit would be refused
            const bool apart = k == "host" || k == "port" || (from == &c.entry && std::find(c.apart.begin(), c.apart.end(), k) != c.apart.end()) || (top.contains(part) && top[part].is_object() && top[part].contains("args") && top[part]["args"].is_object() && top[part]["args"].contains(k)); // "here" and "everywhere" listen in different places
            if (put(apart ? std::vector<std::string>{ part, "args", k } : std::vector<std::string>{ "args", k }, v) && from != &c.entry) say += (say.empty() ? "" : ", ") + k + shown_value(*s, v);
        }
        std::string plain = text; drop_last_commas(plain); if (const json now = json::parse(plain, nullptr, false, true); now.is_discarded() || now != top) text = top.dump(2) + "\n"; // never a file that says something else than meant. What cannot be read is not "unequal" to this library
        if ((!there || !say.empty() || old != model_in([&] { File f; f.top = top; f.folder = path.substr(0, path.rfind('/')); return f; }())) && !write_whole(path, text, true)) return "cannot write " + printable(path) + ": " + strerror(errno);
        say = say.empty() ? there ? "" : "settings of this model from now on: " + printable(path) : "saved for this model in " + printable(path) + ": " + say;
        if (!there && !c.entry.empty()) say += ". What the config file sets for this model is in there, too, and can be deleted in the config file";
        // What the version before noted is in the file now. What it noted for another model waits until that one is loaded.
        const json & noted = state.contains(part) ? state[part] : json(); if (!noted.is_object() || !noted.contains("model") || !noted["model"].is_string() || real_model(noted["model"].get<std::string>()) == real_model(c.own_model)) state.erase(part);
    }
    write_whole(last_path(), state.dump(2) + "\n", false); return say; // only a convenience: no reason to fail
}

Config read_config(Command command, const std::vector<std::string> & args, bool positional_model) {
    Config c; std::map<std::string, Value> flags; std::string named_file; bool named = false;
    auto give = [&](const Setting & s, const std::string & as, const json & v) {
        if (flags.count(s.name)) throw Refusal(as + " is given twice" + (as == std::string("--") + s.name ? "" : " (it is the same as --" + std::string(s.name) + ")"));
        flags[s.name] = { v, "flag" };
    };
    for (size_t i = 0; i < args.size(); i++) {
        const std::string & a = args[i];
        if (a == "--") { c.rest.assign(args.begin() + (std::ptrdiff_t) i + 1, args.end()); break; }
        if (a == "--config") {
            if (named) throw Refusal("--config is given twice");
            if (++i >= args.size()) throw Refusal("--config takes the name of a model's settings, or a file");
            named_file = args[i]; named = true; continue;
        }
        if (a.empty() || a[0] != '-') {
            if (!positional_model) throw Refusal("\"" + printable(a) + "\" is not an option; options start with a dash");
            give(*find_setting("model"), "the model", a); continue;
        }
        const Setting * s = find_flag(a);
        if (!s) {
            const auto x = ignored_flags().find(a);
            if (x != ignored_flags().end()) { c.notes.push_back(a + " has no meaning here and is ignored"); i += x->second; continue; }
            if (a == "-np" || a == "--parallel") { if (++i < args.size() && args[i] == "1") continue; throw Refusal(a + " can only be 1: one answer is written at a time"); }
            const size_t eq = a.find('=');
            if (eq != std::string::npos && find_flag(a.substr(0, eq))) throw Refusal("write \"" + a.substr(0, eq) + " VALUE\", without an equals sign");
            std::vector<std::string> known = { "--config" };
            for (const auto & k : settings()) if (k.commands & command) known.push_back(std::string("--") + k.name);
            const std::string n = nearest(a, known);
            throw Refusal("unknown option " + printable(a) + (n.empty() ? "" : " (did you mean " + n + "?)"));
        }
        if (!(s->commands & command)) throw Refusal(a + " does not belong to this command");
        if (s->type == Type::Flag) { give(*s, a, true); continue; }
        if (++i >= args.size()) throw Refusal(a + " takes a value");
        try { give(*s, a, typed(*s, args[i])); } catch (const Refusal &) { throw; } catch (const std::runtime_error & e) { throw Refusal(a + " " + e.what()); }
    }
    for (auto & [name, v] : flags) if (find_setting(name)->type == Type::Path) v.value = expand_home(v.value.get<std::string>());

    for (const auto & [name, v] : flags) c.typed[name] = find_setting(name)->type == Type::Path ? json(absolute(v.value.get<std::string>())) : v.value;

    // --config takes the name of a file in the folder "models", or a path: then that file stands alone. Without it: the file of the model that is named, otherwise the one loaded last.
    const bool serve = command == HERE || command == EVERYWHERE, fresh = flags.count("fresh") != 0; const char * from_env = getenv("HEXED_CONFIG"); const std::string usual = default_config_path();
    const json state = serve && !fresh ? read_last() : json::object(); std::string last = state.contains("last") && state["last"].is_string() ? state["last"].get<std::string>() : "";
    json before = state.contains(command_name(command)) ? state[command_name(command)] : json(); // as versions up to pre.5.1 noted a start
    if (!before.is_object() || !before.contains("model") || !before["model"].is_string() || !before.contains("set") || !before["set"].is_object() || !before.contains("file") || !before["file"].is_object()) before = json::object();
    if (last.empty() && before.contains("config") && before["config"].is_string()) last = before["config"].get<std::string>();
    if (named && named_file.empty()) throw Refusal("--config takes the name of a model's settings, or a file");
    if (named && (named_file.find('/') != std::string::npos || named_file[0] == '~')) {
        const std::string p = absolute(expand_home(named_file)); char x[PATH_MAX], y[PATH_MAX]; const std::string at = p.substr(0, p.rfind('/') + 1), n = p.substr(at.size());
        if (n != without_ending(n) && realpath(at.c_str(), x) && realpath(models_folder().c_str(), y) && !strcmp(x, y)) named_file = n; else c.named_file = p; // the folder's own files are the same by path
    }
    if (!last.empty() && last[0] == '/' && !named && !flags.count("model") && !(from_env && *from_env)) {
        if (access(last.c_str(), R_OK) == 0) { c.named_file = last; c.notes.push_back("using the config file of the last start, " + printable(last) + "; --fresh leaves it out"); } else c.notes.push_back("the config file of the last start is gone: " + printable(last));
    }
    const bool alone = !c.named_file.empty(), by_name = named && !alone; if (alone || (!last.empty() && last[0] == '/')) last.clear();
    if (by_name && fresh) throw Refusal("--fresh leaves the settings of a model out, and --config " + printable(named_file) + " asks for them; use one of the two");
    std::string own; File mine; bool have = false; // the model's file
    const auto open_own = [&] { have = access(model_file_path(own).c_str(), F_OK) == 0; if (have) mine = read_file(model_file_path(own)); };
    if (by_name) {
        const auto all = model_names(); const std::string n = without_ending(named_file); if (n[0] == '.' || n.size() > 200 || printable(n) != n) throw Refusal("--config " + printable(named_file) + " cannot be a name");
        const auto is = [&](const std::string & x) { return std::find(all.begin(), all.end(), x) != all.end(); }; own = is(n) || !is(lower(n)) ? n : lower(n);
        if (!is(own) && !flags.count("model")) {
            const std::string near = nearest(lower(n), all); std::string some; for (size_t i = 0; i < all.size() && i < 20; i++) some += "\n  " + printable(all[i]);
            throw Refusal("no settings named " + printable(n) + " in " + printable(models_folder()) + (near.empty() ? "" : " (did you mean " + printable(near) + "?)") + (some.empty() ? "" : "\nThere are:" + some) + "\nWith -m FILE they are made. A file elsewhere is given with its path, such as ./" + printable(named_file));
        }
        open_own();
    } else if (!last.empty() && !flags.count("model")) {
        if (access(model_file_path(last).c_str(), F_OK) == 0) { own = last; open_own(); } else c.notes.push_back("the settings loaded last are gone: " + printable(model_file_path(last)));
    }
    const std::string path = alone ? c.named_file : from_env && *from_env ? from_env : usual; named = alone || (from_env && *from_env);
    File f; const bool there = access(path.c_str(), F_OK) == 0;
    if (there || named) { f = read_file(path); c.file = path; }
    char a[PATH_MAX], b[PATH_MAX];
    c.file_is_default = !c.file.empty() && realpath(path.c_str(), a) && realpath(usual.c_str(), b) && !strcmp(a, b);

    static const std::vector<std::string> sections = { "version", "args", "env", "here", "everywhere", "server", "harness", "models" };
    for (const auto & [k, v] : f.top.items()) { (void) v; if (std::find(sections.begin(), sections.end(), k) == sections.end()) f.unknown({ k }, sections); }
    if (f.top.contains("version") && f.top["version"] != 1) f.refuse({ "version" }, "is not 1; this file belongs to another version of hexed");

    std::map<std::string, Value> values;
    for (const auto & s : settings()) if ((s.commands & command) && s.fallback) values[s.name] = { json::parse(s.fallback), "built-in" };
    if (command == EVERYWHERE) { values["host"] = { "0.0.0.0", "built-in" }; values["port"] = { 8642, "built-in" }; }
    if (command == HERE) { values["host"] = { "127.0.0.1", "built-in" }; values["port"] = { 0, "built-in" }; }

    if (const json * x = f.object(f.top, { "args" })) take_args(f, *x, { "args" }, command, "args in the config file", values);
    for (const auto & [name, bit] : std::vector<std::pair<std::string, unsigned>>{ { "here", HERE }, { "everywhere", EVERYWHERE } }) {
        const json * x = f.object(f.top, { name }); if (!x) continue;
        for (const auto & [k, v] : x->items()) { (void) v; if (k != "args") f.unknown({ name, k }, { "args" }); }
        std::map<std::string, Value> unused;
        if (const json * y = f.object(*x, { name, "args" })) take_args(f, *y, { name, "args" }, bit, name + " in the config file", bit & command ? values : unused);
    }

    // What an older version noted counts as long as the config file says about it what it said then.
    const auto from_file = [](const Value & v) { return v.origin.find("config file") != std::string::npos; };
    const std::map<std::string, Value> said = values;
    const auto still = [&](const std::string & name) {
        if (before.empty() || !before["set"].contains(name)) return false;
        return c.file.empty() || (before["file"].contains(name) && before["file"][name] == (said.count(name) && from_file(said.at(name)) ? said.at(name).value : json(nullptr)));
    };

    // The model decides which settings count, so it has to be known first: an option, its own file, or the config file.
    const std::string file_model = values.count("model") ? values["model"].value.get<std::string>() : ""; std::string model = have ? model_in(mine) : "";
    if (const auto typed_model = flags.find("model"); typed_model != flags.end()) {
        const std::string m = typed_model->second.value.get<std::string>();
        if (have && !model.empty() && access(model.c_str(), F_OK) == 0 && real_model(model) != real_model(m)) throw Refusal(printable(model_file_path(own)) + " belongs to another model, " + printable(model) + ".\n  Leave --config out for the settings of " + printable(m) + ", or give a new name");
        model = m;
    }
    else if (have && model.empty()) { std::map<std::string, Value> unused; if (const json * x = mine.object(mine.top, { "args" })) take_args(mine, *x, { "args" }, command, "", unused); /* a slip in a name is told first */ mine.refuse({ "args", "model" }, "is missing: the model these settings are for"); }
    else if (!have) { model = file_model; if (still("model") && before["set"]["model"].is_string()) { model = before["set"]["model"].get<std::string>(); values["model"] = { model, "last start" }; } }
    if (!alone && !fresh && own.empty() && !model.empty()) { own = name_for(model, state.contains("last") && state["last"].is_string() ? state["last"].get<std::string>() : ""); open_own(); if (have && !flags.count("model")) model = model_in(mine).empty() ? model : model_in(mine); }
    if (!own.empty()) { char first[4096]; c.own = own; c.own_model = absolute(gguf_first_part(model.c_str(), first, sizeof first)); }
    if (before.contains("model") && real_model(before["model"].get<std::string>()) != real_model(model)) before = json::object();
    // What the config file sets for a model was written for the one it names. Every other model starts with what fits it.
    if (!alone && !model.empty()) {
        const bool same = !file_model.empty() && real_model(file_model) == real_model(model); std::string left_out;
        for (const auto & [k, v] : said) if (from_file(v) && of_a_model(k)) {
            if (same) { c.entry[k] = v.value; if (k != "table" && v.origin.compare(0, 4, "args") != 0) c.apart.push_back(k); continue; }
            const Setting * s = find_setting(k); if (s->fallback) values[k] = { json::parse(s->fallback), "built-in" }; else values.erase(k);
            if (k != "table") left_out += (left_out.empty() ? "" : ", ") + k;
        }
        const bool one = left_out.find(',') == std::string::npos && left_out.find(" and ") == std::string::npos;
        if (!left_out.empty() && !have && serve) c.notes.push_back("this model starts with hexed's defaults: " + left_out + " in the config file " + (file_model.empty() ? std::string(one ? "belongs" : "belong") + " into the settings of a model" : (one ? "is for " : "are for ") + printable(file_model.substr(file_model.rfind('/') + 1))));
    }
    else if (!file_model.empty() && real_model(file_model) != real_model(model)) values.erase("table"); // that table belonged to the other model
    if (const json * x = f.object(f.top, { "models" })) for (const auto & [file, entry] : x->items()) {
        if (!entry.is_object()) f.refuse({ "models", file }, "takes an object: { ... }");
        for (const auto & [k, v] : entry.items()) { (void) v; if (k != "args") f.unknown({ "models", file, k }, { "args" }); }
        std::map<std::string, Value> unused;
        if (const json * y = f.object(entry, { "models", file, "args" })) {
            if (y->contains("model")) f.refuse({ "models", file, "args", "model" }, "cannot be set for one model");
            take_args(f, *y, { "models", file, "args" }, command, "models in the config file", unused);
            if (model.substr(model.rfind('/') + 1) == file) for (const auto & [k, v] : unused) { values[k] = v; c.entry[k] = v.value; c.apart.erase(std::remove(c.apart.begin(), c.apart.end(), k), c.apart.end()); }
        }
    }

    // Variables: only listed names, since others could start programs (LD_PRELOAD) or change results.
    if (const json * x = f.object(f.top, { "env" })) for (const auto & [k, v] : x->items()) {
        const auto & ok = allowed_variables();
        if (std::find(ok.begin(), ok.end(), k) == ok.end()) { const std::string n = nearest(k, ok); f.refuse({ "env", k }, "is not allowed here" + (n.empty() ? "; allowed are " + ok[0] + ", " + ok[1] + " and " + ok[2] : " (did you mean \"" + n + "\"?)")); }
        if (!v.is_string() || v.get<std::string>().find('\0') != std::string::npos) f.refuse({ "env", k }, "takes a text in quotes");
        for (const auto & s : settings()) if (s.variable && k == s.variable) {
            if (f.top.contains("args") && f.top["args"].contains(s.name)) f.refuse({ "env", k }, "and \"args." + std::string(s.name) + "\" set the same thing; keep one of them");
            json value;
            try { value = typed(s, v.get<std::string>()); } catch (const std::runtime_error & e) { f.refuse({ "env", k }, e.what()); }
            if (s.commands & command) values[s.name] = { value, "env in the config file" };
        }
        if (k != "HEXED_API_KEY") c.env[k] = v.get<std::string>();
    }
    // The model's own file, and beneath it what an older version noted, until it is saved there.
    std::map<std::string, Value> of_model;
    if (have) {
        static const std::vector<std::string> parts = { "version", "args", "here", "everywhere" }; const std::string origin = "models/" + own + ".json";
        for (const auto & [k, v] : mine.top.items()) { (void) v; if (std::find(parts.begin(), parts.end(), k) != parts.end()) continue; if (std::find(sections.begin(), sections.end(), k) != sections.end()) mine.refuse({ k }, "counts for all models and belongs into " + printable(usual)); mine.unknown({ k }, parts); }
        if (mine.top.contains("version") && mine.top["version"] != 1) mine.refuse({ "version" }, "is not 1; this file belongs to another version of hexed");
        if (const json * x = mine.object(mine.top, { "args" })) take_args(mine, *x, { "args" }, command, origin, of_model);
        for (const auto & [name, bit] : std::vector<std::pair<std::string, unsigned>>{ { "here", HERE }, { "everywhere", EVERYWHERE } }) {
            const json * x = mine.object(mine.top, { name }); if (!x) continue; std::map<std::string, Value> unused;
            for (const auto & [k, v] : x->items()) { (void) v; if (k != "args") mine.unknown({ name, k }, { "args" }); }
            if (const json * y = mine.object(*x, { name, "args" })) { if (y->contains("model")) mine.refuse({ name, "args", "model" }, "is one for both commands: \"args\""); take_args(mine, *y, { name, "args" }, bit, origin, bit & command ? of_model : unused); }
        }
    }
    if (!before.empty()) {
        std::map<std::string, Value> add; std::string told;
        for (const auto & [k, v] : before["set"].items()) {
            const Setting * s = find_setting(k); if (!s || !can_be_saved(*s) || !(s->commands & command) || flags.count(k) || of_model.count(k) || !still(k)) continue;
            try { add[k] = { checked(*s, v), "last start" }; } catch (const std::runtime_error &) { continue; }
            c.last[k] = v; told += (told.empty() ? "" : ", ") + k + shown_value(*s, v);
        }
        for (const auto & [k, v] : add) values[k] = v;
        if (!told.empty()) c.notes.push_back("as at the last start: " + told);
    }
    for (const auto & [k, v] : of_model) values[k] = v;
    if (have && !by_name && !flags.count("model")) c.notes.push_back("using the settings of " + printable(own) + ", as at the last start; --config NAME takes others" + (file_model.empty() || real_model(file_model) == real_model(model) ? "" : ". The model named in the config file is not used, " + printable(file_model.substr(file_model.rfind('/') + 1)) + ": load it once with -m"));
    for (const auto & s : settings()) if (s.variable && (s.commands & command)) if (const char * v = getenv(s.variable)) if (*v) {
        try { values[s.name] = { typed(s, v), std::string("variable ") + s.variable }; } catch (const std::runtime_error & e) { throw Refusal(std::string("the variable ") + s.variable + " " + e.what()); }
    }
    for (const auto & [name, v] : flags) values[name] = v;
    if (values.count("power-mode")) c.env["HOST_ENGINE_POWER_MODE"] = values["power-mode"].value.get<std::string>();
    if (values.count("shared-memory")) c.env["HOST_ENGINE_SHARED_MEMORY"] = values["shared-memory"].value.get<std::string>();

    // Limits of the server.
    for (const auto & l : server_limits()) c.server[l.name] = l.fallback;
    if (const json * x = f.object(f.top, { "server" })) for (const auto & [k, v] : x->items()) {
        const Limit * l = nullptr; std::vector<std::string> known;
        for (const auto & y : server_limits()) { known.push_back(y.name); if (k == y.name) l = &y; }
        if (!l) f.unknown({ "server", k }, known);
        const double d = v.is_boolean() ? (double) v.get<bool>() : v.is_number() ? v.get<double>() : NAN;
        if (!std::isfinite(d) || d < l->low || d > l->high || d != std::floor(d)) f.refuse({ "server", k }, "is a whole number from " + shown(l->low) + " to " + shown(l->high));
        c.server[k] = d;
    }

    // The harness gets commands to run, so only your own default file may set its options.
    if (const json * x = f.object(f.top, { "harness" })) {
        for (const auto & [k, v] : x->items()) {
            if (k == "panel-key") { if (!v.is_string() || v.get<std::string>().empty() || v.get<std::string>().find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789+") != std::string::npos) f.refuse({ "harness", k }, "takes a key such as \"alt+s\""); continue; }
            if (k == "extensions") { if (!v.is_boolean()) f.refuse({ "harness", k }, "takes true or false"); continue; }
            static const std::vector<std::string> usual_file = { "args", "env", "network-access", "sites", "read", "write", "access" };
            if (std::find(usual_file.begin(), usual_file.end(), k) == usual_file.end()) f.unknown({ "harness", k }, { "args", "env", "extensions", "panel-key", "network-access", "sites", "read", "write", "access" });
            if (k == "network-access") { if (v != "listed" && v != "open" && v != "off") f.refuse({ "harness", k }, "is one of listed, open, off"); if (!c.file_is_default) f.refuse({ "harness", k }, "is only taken from " + printable(usual)); continue; }
            const bool list = k != "env";
            if (list ? !v.is_array() : !v.is_object()) f.refuse({ "harness", k }, list ? "takes a list: [ ... ]" : "takes an object: { ... }");
            for (const auto & y : v) if (!y.is_string()) f.refuse({ "harness", k }, "holds only texts in quotes");
            if (!v.empty() && !c.file_is_default) f.refuse({ "harness", k }, "is only taken from " + printable(usual) + ", because it can run programs");
        }
        if (x->contains("sites")) for (const auto & y : (*x)["sites"]) if (!WebFilter::valid_site(y.get<std::string>())) f.refuse({ "harness", "sites" }, "holds \"" + printable(y.get<std::string>(), 80) + "\"; write names in small letters such as \"example.com\", or \"*\"");
        c.harness = *x;
    }

    if (command == HERE && values["host"].value != "127.0.0.1") throw Refusal("hexed here listens on 127.0.0.1 only; use hexed everywhere for other machines");
    if ((find_setting("predict")->commands & command) && !values.count("predict")) values["predict"] = { 1, HALF };
    c.values = std::move(values); half_the_context(c);
    return c;
}

void half_the_context(Config & c) {
    const auto x = c.values.find("predict"); if (x == c.values.end() || x->second.origin != HALF) return; // somebody chose a length, or the command writes nothing
    x->second.value = std::max(1ll, (long long) c.integer("ctx-size") / 2);
}

} // namespace hexed
