#include "engine_ask.h"
#include "commands.h"
#include "model_file.h"
#include "own_pi.h"
#include "sandbox.h"
#include "server.h"
#include "sidebar.h"
extern "C" {
#include "../model_info.h"
}
#include <climits>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <memory>
#include <unistd.h>

#ifndef HEXED_VERSION
#define HEXED_VERSION "development build"
#endif

namespace hexed {

static std::string origin_of(const Config & c, const Setting & s) {
    if (c.has(s.name)) return c.values.at(s.name).origin;
    for (const char * n : { "temp", "top-p", "top-k", "min-p", "repeat-penalty", "repeat-last-n", "presence-penalty", "reasoning-effort", "chat-template-file" }) if (s.name == std::string(n)) return "decided by the model";
    return "not set";
}
static std::string text_of(const json & v) { return v.is_string() ? printable(v.get<std::string>()) : v.dump(); }

static std::string flags_of(const Setting & s) {
    std::string a = std::string("--") + s.name;
    for (const char * x : s.aliases) if (x[1] != '-') a = std::string(x) + ", " + a;
    return a;
}
static const char * placeholder(const Setting & s) {
    switch (s.type) {
        case Type::Int: case Type::Number: return " N";
        case Type::Path: return " FILE";
        case Type::Name: return " NAME";
        case Type::Text: return " TEXT";
        case Type::Object: return " JSON";
        case Type::Awake: return " SECONDS";
        case Type::Memory: return " GB";
        default: return "";
    }
}

static int run_help(const std::vector<std::string> & args) {
    if (args.size() > 1) throw Refusal("help takes one command");
    if (args.empty()) {
        puts("hexed - runs language models on the Hexagon NPU\n\n"
             "  hexed COMMAND [options]\n");
        for (const auto & c : commands()) printf("  %-12s %-10s %s\n", c.plain, c.other ? c.other : "", c.summary);
        puts("\nBoth names of a command do the same. \"hexed help COMMAND\" shows its options.");
        return OK;
    }
    const CommandInfo * c = find_command(args[0]);
    if (!c) throw Refusal("there is no command " + printable(args[0]) + "; \"hexed help\" lists them");
    printf("hexed %s - %s\n\n  hexed %s\n", c->plain, c->summary, c->usage);
    if (c->other) printf("\nAlso: hexed %s\n", c->other);
    if (*c->details) printf("\n%s\n", c->details);
    if (c->flags) {
        puts("\nOptions:");
        printf("  %-32s %s\n", "--config NAME", "settings of a model, by their name in the folder \"models\" beside the config file; without it\n                                   those of the model given with -m, or those loaded last. With a path: that file alone,\n                                   instead of the config file and the settings of the model");
        for (const auto & s : settings()) if (s.commands & c->flags) {
            printf("  %-32s %s\n", (flags_of(s) + placeholder(s)).c_str(), s.help);
            std::string more;
            if (!s.choices.empty() && s.choices.size() > 1) { for (const char * x : s.choices) more += (more.empty() ? "" : ", ") + std::string(x); }
            if (s.fallback && s.type != Type::Flag) more += (more.empty() ? "default " : "; default ") + text_of(json::parse(s.fallback));
            if (!more.empty()) printf("  %-32s %s\n", "", more.c_str());
        }
    }
    return OK;
}

static int run_version(const std::vector<std::string> & args) {
    if (!args.empty()) throw Refusal("version takes no options");
    puts("hexed " HEXED_VERSION);
    return OK;
}

static int run_scry(const std::vector<std::string> & args) {
    Config c = read_config(SCRY, args, true);
    if (!c.has("model")) throw Refusal("which model? Give its file: hexed describe FILE");
    const std::string path = c.text("model");
    static struct model_info m; char err[4400];
    if (mi_read(path.c_str(), &m, err, sizeof err)) throw Refusal(printable(err, 1000));
    ask_engine(m, path);
    // names inside the file are somebody else's text
    for (char * s : { m.arch, m.name, m.odd_name, m.why }) { const std::string t = printable(s, 390); if (t != s) snprintf(s, s == m.arch ? sizeof m.arch : s == m.why ? sizeof m.why : sizeof m.name, "%s", t.c_str()); }
    mi_print(&m, stdout);
    const ModelFile f = read_model_file(path); complete_sampling(c, f, path);
    if (f.context) printf("context    up to %lld tokens by the model\n", f.context);
    printf("template   %s\n", f.has_template ? "in the file" : "none in the file; give one with --chat-template-file");
    puts("sampling");
    for (const char * n : { "temp", "top-p", "top-k", "min-p", "repeat-penalty", "presence-penalty" }) printf("  %-18s %-8s %s\n", n, text_of(c[n]).c_str(), printable(c.values.at(n).origin).c_str());
    for (const auto & k : f.ignored) printf("  not used: %s\n", printable(k).c_str());
    return m.run ? OK : UNSUPPORTED;
}

static int run_config(const std::vector<std::string> & args) {
    const std::string what = args.empty() || args[0][0] == '-' ? "show" : args[0];
    std::vector<std::string> rest(args.begin() + (args.empty() || args[0][0] == '-' ? 0 : 1), args.end());
    if (what == "path") {
        if (!rest.empty()) throw Refusal("config path takes no options");
        const char * e = getenv("HEXED_CONFIG"); puts((e && *e ? std::string(e) : default_config_path()).c_str()); return OK;
    }
    if (what == "init") {
        std::string p = default_config_path(); std::vector<std::string> model;
        for (size_t i = 0; i < rest.size(); i += 2) { const Setting * s = find_flag(rest[i]); const bool known = rest[i] == "--config" || (s && (s->name == std::string("model") || s->name == std::string("table"))); if (!known || i + 1 >= rest.size()) throw Refusal("config init takes -m FILE, --table FILE and --config FILE"); if (rest[i] == "--config") p = expand_home(rest[i + 1]); else { model.push_back(rest[i]); model.push_back(rest[i + 1]); } }
        Seed seed; for (Command k : { HERE, EVERYWHERE }) if (seed.model.empty()) { // the model named, or that of the last start
            const Config c = read_config(k, model); if (!c.has("model")) continue;
            char r[PATH_MAX]; const std::string m = c.text("model"), t = c.text("table"); if (c.typed.contains("model")) (void) read_model_file(m); seed.model = realpath(m.c_str(), r) ? r : m; seed.engram = needs_table(m); seed.table = !t.empty() && realpath(t.c_str(), r) ? r : t; }
        if (!write_default_config(p, seed)) throw Refusal(printable(p) + " is there already; nothing was changed");
        printf("wrote %s\n", printable(p).c_str()); return OK;
    }
    bool as_json = false;
    for (size_t i = 0; i < rest.size(); i++) if (rest[i] == "--json") { as_json = true; rest.erase(rest.begin() + (std::ptrdiff_t) i); break; }
    Command mode = EVERYWHERE;
    if (!rest.empty() && (rest[0] == "here" || rest[0] == "everywhere")) { mode = rest[0] == "here" ? HERE : EVERYWHERE; rest.erase(rest.begin()); }
    if (what != "show" && what != "list") {
        const std::string n = nearest(what, { "show", "list", "init", "path" });
        throw Refusal("config has show, list, init and path, not " + printable(what) + (n.empty() ? "" : " (did you mean " + n + "?)"));
    }
    Config c = read_config(mode, rest);
    if (c.has("model")) {
        const std::string path = c.text("model"); ModelFile m; static struct model_info mi; char err[4400]; bool there = true;
        try { m = read_model_file(path); if (mi_read(path.c_str(), &mi, err, sizeof err)) throw Refusal(printable(err)); }
        catch (const Refusal & e) { c.notes.push_back(std::string(e.what()) + "; the values do not take the model into account"); there = false; }
        if (there) { ask_engine(mi, path); fit_to_model(c, m, mi.run); complete_sampling(c, m, path); }
    }
    json out = json::array();
    for (const auto & s : settings()) if (s.commands & mode) {
        json v = c.has(s.name) ? c[s.name] : json(nullptr);
        if (s.name == std::string("api-key") && !v.is_null()) v = "(set, not shown)";
        if (what == "show" && v.is_null() && !as_json) continue;
        json x = { { "name", s.name }, { "value", v }, { "origin", origin_of(c, s) } };
        if (what == "list") {
            x["default"] = s.fallback ? json::parse(s.fallback) : json(nullptr); x["flags"] = flags_of(s); x["in_file"] = s.in_file; x["help"] = s.help;
            x["variable"] = s.variable ? json(s.variable) : json(nullptr);
            if (!s.choices.empty()) { x["choices"] = json::array(); for (const char * y : s.choices) x["choices"].push_back(y); }
            else if (s.type == Type::Int || s.type == Type::Number || s.type == Type::Awake || s.type == Type::Memory) { x["low"] = s.low; x["high"] = s.high; }
        }
        out.push_back(x);
    }
    if (as_json) puts(json({ { "file", c.file.empty() ? json(nullptr) : json(c.file) }, { "model_file", c.own.empty() ? json(nullptr) : json(models_folder() + "/" + c.own + ".json") }, { "command", mode == HERE ? "here" : "everywhere" }, { "settings", out }, { "server", c.server } }).dump(2, ' ', false, json::error_handler_t::replace).c_str());
    else {
        printf("config file: %s\n", c.file.empty() ? "none, built-in values only" : printable(c.file).c_str());
        if (!c.own.empty()) { const std::string p = models_folder() + "/" + c.own + ".json"; printf("of the model: %s%s\n", printable(p).c_str(), access(p.c_str(), F_OK) ? " (made when it is loaded)" : ""); }
        printf("for: hexed %s\n\n", mode == HERE ? "here" : "everywhere");
        for (const auto & x : out) {
            if (what == "list") { printf("%s\n    %s\n    value: %s, from: %s\n", x["flags"].get<std::string>().c_str(), x["help"].get<std::string>().c_str(), x["value"].is_null() ? "not set" : text_of(x["value"]).c_str(), printable(x["origin"].get<std::string>()).c_str()); if (!x["variable"].is_null()) printf("    variable: %s\n", x["variable"].get<std::string>().c_str()); if (!x["in_file"].get<bool>()) puts("    not allowed in the config file"); }
            else printf("%-20s %-28s %s\n", x["name"].get<std::string>().c_str(), text_of(x["value"]).c_str(), printable(x["origin"].get<std::string>()).c_str());
        }
        puts("\nserver limits");
        for (const auto & l : server_limits()) printf("%-24s %-10s %s\n", l.name, c.server[l.name].dump().c_str(), what == "list" ? l.help : "");
    }
    for (const auto & n : c.notes) fprintf(stderr, "hexed: %s\n", n.c_str());
    return OK;
}

static int run_everywhere(const std::vector<std::string> & args) { return run_server(EVERYWHERE, args); }
static int run_here(const std::vector<std::string> & args) { return run_server(HERE, args); }
// Commands that are programs of their own beside this one, so that the server holds none of their code.
static int run_beside(const char * name, const std::vector<std::string> & args) {
    char self[PATH_MAX]; const ssize_t n = readlink("/proc/self/exe", self, sizeof self - 1); if (n <= 0) throw Refusal("cannot find my own program", ENGINE_FAILED); self[n] = 0;
    const std::string p = std::string(self, (size_t) (strrchr(self, '/') + 1 - self)) + name; if (access(p.c_str(), X_OK)) throw Refusal("this build has no " + std::string(name), UNSUPPORTED);
    std::vector<char *> v = { const_cast<char *>(p.c_str()) }; for (const auto & a : args) v.push_back(const_cast<char *>(a.c_str())); v.push_back(nullptr);
    fflush(stdout); execv(p.c_str(), v.data()); throw Refusal("cannot start " + p + ": " + strerror(errno), ENGINE_FAILED);
}
static int run_summon(const std::vector<std::string> & args) { return run_beside("hexed-summon", args); }
static int run_brew(const std::vector<std::string> & args) {
    if (running_status().value("running", false)) fprintf(stderr, "hexed: note: a hexed server is running; both will be slower\n");
    return run_beside("hexed-brew", args);
}
static int not_yet(const std::vector<std::string> &) { throw Refusal("this command is not part of this build yet", UNSUPPORTED); }

const std::vector<CommandInfo> & commands() {
    static const std::vector<CommandInfo> all = {
        { "here", nullptr, "here [options] [-- PI_OPTIONS]", "a server for this machine only, with Pi-Bolt or Pi as the program to talk to", "Needs Pi-Bolt or plain Pi, which get settings and sessions of their own; your own ones are not touched. With both installed\nit takes the one you started last; --tui chooses. What follows -- goes to Pi,\nfor example: hexed here -- --continue\nAlt+S in Pi shows the server's figures. Everything ends when Pi ends.\n\nPi runs the commands the model asks for without asking first, so it runs in a sandbox: it sees the folder you start it in,\nits own settings and the websites listed in the config file. Look at its changes before you run them yourself.", HERE, run_here },
        { "everywhere", nullptr, "everywhere [options]", "a server that other machines can reach, protected by a key", "Everyone who can reach this machine can reach the server. The connection is not encrypted.", EVERYWHERE, run_everywhere },
        { "tune", "simmer", "tune MODEL [options]", "finds the best settings for this machine and writes a config file", "", TUNE, not_yet },
        { "describe", "scry", "describe MODEL", "shows what a model file holds and whether it can run", "", SCRY, run_scry },
        { "download", "summon", "summon --hf UPLOADER/MODEL [--target WHAT] [options]", "fetches a model from Hugging Face",
          "Without --target it only lists what the repository has.\n\n"
          "  --hf UPLOADER/MODEL   the repository\n"
          "  --target WHAT         a type such as Q4_K_M, or safetensors, or the full name of a file; of a split model all parts\n"
          "  --out FOLDER          where to; otherwise ~/.local/share/hexed/models/UPLOADER/MODEL. All sizes of a model and the\n"
          "                        drafters for it share the folder of the model they were made from, whatever they are called\n"
          "  --revision NAME       branch, tag or commit; otherwise main\n"
          "  --hf-token TOKEN      for private models and those with terms to accept. Better \"-\", which asks for it unseen,\n"
          "                        or the variable HF_TOKEN: a token typed here stays in the history of your shell\n"
          "  --dry-run             only shows files and sizes\n\n"
          "Every file is checked against the repository's checksum. After an interruption the same command goes on.\n"
          "Nothing that is there is overwritten, and nothing that was fetched is run.", 0, run_summon },
        { "quantize", "brew", "brew MODEL.gguf (--quant TYPE | --size SIZE) [options]\n  hexed brew MODEL.gguf --repack [--out FILE]\n  hexed brew MODEL.gguf --two-stage [--out FILE]\n  hexed brew DRAFTER.safetensors --for MODEL.gguf [options]\n  hexed brew DRAFTER.df2 --quant Q4", "makes a smaller GGUF from a model, or a drafter's files from its original weights",
          "  --quant TYPE               the format, such as Q4_K_M or IQ3_S\n"
          "  --size SIZE                the size to reach, such as 15G; chooses a format for every tensor and takes much longer\n"
          "  --imatrix FILE             importance matrix; one beside the model (imatrix.gguf) is used by itself\n"
          "  --out FILE                 otherwise beside the model, with the type in its name\n"
          "  --tensor-type NAME=TYPE    another format for tensors with this name; may be given again\n"
          "  --allow-requantize         takes a model that is quantized already; loses quality\n"
          "  --threads N                otherwise all\n"
          "  --max-buffer-size MIB      memory for one tensor, 8192\n"
          "  --dry-run                  only shows formats and size\n\n"
          "The result is the same as from llama.cpp's llama-quantize. Reads GGUF files; safetensors and --hf come later.\n\n"
          "  --repack                   for models with experts: a copy that holds them as the NPU reads them. Nothing is rounded again.\n"
          "                             Experts that stay on the SSD load faster from it. Only hexed can read it, and only on this kind of\n"
          "                             NPU; keep the original, since a later version of hexed may need the copy to be made again\n\n"
          "  --two-stage                NAME.ts beside the model, for any model hexed runs: with it hexed scores only the tokens that can matter, and\n"
          "                             finds it there by itself. The model runs over a few sample texts on the processor first\n\n"
          "A DFlash2 drafter becomes NAME.df2 and NAME.books. Its config.json defines it and has to lie beside it;\n"
          "of a drafter in several files, name the folder:\n\n"
          "  --for MODEL.gguf           the main model it drafts for; llama.cpp runs it over a few sample texts on the processor\n"
          "  --quant Q8 | Q4            bits a weight, otherwise Q8; Q4 is about half as large and gets \"-Q4\" in its name\n"
          "  --table FILE               the main model's engram table, if it needs one that is not in its folder\n"
          "  --samples FILE             a text to use instead of the built-in ones; may be given again\n"
          "  --config FILE              the drafter's config.json, if it lies elsewhere\n"
          "  --rank 512 | 1024          size of the short output matrix; otherwise 1024 only where 512 misses too much\n"
          "  --out NAME, --threads N, --dry-run   as above\n\n"
          "Everything about the drafter is read from its own files, so it may belong to any main model llama.cpp can run.", 0, run_brew },
        { "monitor", "haunt", "monitor [--once]", "watches the running server; leaving it does not stop the server", "", 0, run_monitor },
        { "status", "omen", "status [--json]", "one line about the running server", "Ends with 1 if none is running.", 0, run_status },
        { "stop", "banish", "stop", "ends the running server", "", 0, run_stop },
        { "config", "grimoire", "config [show | list | init | path] [here | everywhere] [--json] [options]", "shows the settings in force, or writes the config file",
          "show   the settings in force and where each one comes from\nlist   every setting with its meaning, limits and value\ninit   writes the usual config file, never over an existing one, with the model of -m FILE and --table FILE or of the last start\npath   where the usual config file is", 0, run_config },
        { "extensions", "familiars", "extensions", "chooses which extensions of your own Pi \"hexed here\" loads",
          "Shows a list to switch them on and off. Your own Pi keeps all of them. The menu after Ctrl+D in Pi leads to the same list.\nWithout a terminal it only prints which are on and off.", 0, run_extensions },
        { "help", nullptr, "help [COMMAND]", "this overview, or all about one command", "", 0, run_help },
        { "version", nullptr, "version", "the version of this program", "", 0, run_version },
    };
    return all;
}
const CommandInfo * find_command(const std::string & name) {
    for (const auto & c : commands()) if (name == c.plain || (c.other && name == c.other)) return &c;
    return nullptr;
}

static int run(std::vector<std::string> args) {
    if (args.empty()) return run_help({});
    const std::string first = args[0]; args.erase(args.begin());
    if (first == "-h" || first == "--help") return run_help(args);
    if (first == "--inside-box") return run_inside_box(args);
    if (first == "--inside-tunnel") return run_inside_tunnel(args);
    if (first == "--pane") return run_pane(args);
    if (first == "--version") return run_version(args);
    const CommandInfo * c = find_command(first);
    if (!c) {
        std::vector<std::string> known;
        for (const auto & x : commands()) { known.push_back(x.plain); if (x.other) known.push_back(x.other); }
        const std::string n = nearest(first, known);
        throw Refusal("there is no command " + printable(first) + (n.empty() ? "; \"hexed help\" lists them" : " (did you mean " + n + "?)"));
    }
    for (const auto & a : args) { if (a == "--") break; if (a == "-h" || a == "--help") return run_help({ c->plain }); }
    return c->run(args);
}

} // namespace hexed

// A token on the command line can be read by every program of this machine: it goes on in the environment, and its place is wiped.
static std::vector<std::string> take_token(int argc, char ** argv) {
    std::vector<std::string> v; const hexed::CommandInfo * c = argc > 1 ? hexed::find_command(argv[1]) : nullptr;
    if (!c || (strcmp(c->plain, "download") && strcmp(c->plain, "quantize"))) return std::vector<std::string>(argv + 1, argv + argc);
    for (int i = 1; i < argc; i++) {
        char * t = nullptr; if (!strcmp(argv[i], "--hf-token") && i + 1 < argc) t = argv[++i]; else if (!strncmp(argv[i], "--hf-token=", 11)) t = argv[i] + 11;
        if (!t) { v.push_back(argv[i]); continue; }
        setenv("HEXED_HF_TOKEN", t, 1); if (strcmp(t, "-")) memset(t, '*', strlen(t));
    }
    return v;
}

int main(int argc, char ** argv) {
    try {
        hexed::set_model_naming(hexed::settings_name); const int rc = hexed::run(take_token(argc, argv));
        return fflush(stdout) || ferror(stdout) ? hexed::ENGINE_FAILED : rc;
    } catch (const hexed::Refusal & e) {
        fflush(stdout); fprintf(stderr, "hexed: %s\n", e.what()); return e.code;
    } catch (const std::exception & e) {
        fflush(stdout); fprintf(stderr, "hexed: internal error: %s\n", e.what()); return hexed::ENGINE_FAILED;
    }
}
