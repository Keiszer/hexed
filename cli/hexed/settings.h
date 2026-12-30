// Every setting of hexed, in one table: flags, config keys, environment variables, help and the lists all come from it.
#pragma once
#include "nlohmann/json.hpp"
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace hexed {

using json = nlohmann::ordered_json;

// Exit codes, the same for every command.
enum Exit { OK = 0, ENGINE_FAILED = 1, REFUSED = 2, UNSUPPORTED = 3, UNCLEAN = 4, ALREADY_RUNNING = 5, NO_HARNESS = 6, INTERRUPTED = 130 };

// A reason to stop, for people to read. what() never needs a prefix: main() adds "hexed: ".
struct Refusal : std::runtime_error {
    int code;
    explicit Refusal(const std::string & why, int c = REFUSED) : std::runtime_error(why), code(c) {}
};

enum class Type { Int, Number, Text, Path, Name, Flag, Object, Awake, Memory };

enum Command : unsigned { HERE = 1, EVERYWHERE = 2, SERVE = HERE | EVERYWHERE, SCRY = 4, TUNE = 8, MODEL_COMMANDS = SERVE | SCRY | TUNE };

struct Setting {
    const char * name;                  // long name, without dashes; also the key in the config file
    std::vector<const char *> aliases;  // as typed: "-c", "--context"
    Type type;
    const char * fallback;              // built-in value as JSON, or nullptr: not set
    double low, high;                   // for numbers
    std::vector<const char *> choices;  // for names
    unsigned commands;                  // the commands that take it
    bool in_file;                       // allowed in the config file
    const char * variable;              // environment variable, or nullptr
    const char * help;
};

const std::vector<Setting> & settings();
const Setting * find_setting(const std::string & name);     // by long name
const Setting * find_flag(const std::string & typed);       // as typed on the command line

struct Value {
    json value;
    std::string origin;
};

struct Config {
    std::string file;                       // the config file that was read, or empty
    bool file_is_default = false;
    std::map<std::string, Value> values;    // by long name; settings without a value are missing
    std::map<std::string, std::string> env; // for the engine process
    json harness = json::object();
    json server = json::object();           // limits, checked and complete
    std::vector<std::string> notes;         // to be told once at the start
    std::vector<std::string> rest;          // what followed "--"
    // For remembering a start (remember_start):
    json typed = json::object(), last = json::object(), entry = json::object(); // values given as flags; noted by an older version at the last start; set for this model in the config file
    std::vector<std::string> beside;        // settings whose file was found beside the model: if the engine refuses to start with them, it starts without
    std::vector<std::string> apart;         // which of the last ones stand there for this command only
    std::string named_file;                 // a config file given by its path, now or at the last start: it stands alone and is never changed
    std::string own, own_model;             // otherwise: the name of the model's own settings (models/NAME.json), which may not exist yet, and the model

    bool has(const std::string & name) const { return values.count(name) != 0; }
    const json & operator[](const std::string & name) const;
    std::string text(const std::string & name, const std::string & otherwise = "") const;
    long long integer(const std::string & name, long long otherwise = 0) const;
    double number(const std::string & name, double otherwise = 0) const;
    bool flag(const std::string & name) const;
};

// Reads flags, the variables of this shell and the config file, checks everything, and says where each value came from.
// What the config file sets for a model (its context, sampling, drafter ...) only counts for the model named there; every other one starts with what fits it.
// Order, first wins: flag, shell variable, the model's own file, "env" of the config file, "models" entry there, the command's section, "args", built-in value.
// positional_model: a word without a dash is taken as the model.
Config read_config(Command command, const std::vector<std::string> & args, bool positional_model = false);
// "predict" that nobody set is half of the context. Again after every change of "ctx-size".
inline constexpr const char * HALF = "built-in: half of ctx-size";
void half_the_context(Config & c);

// The folder hexed lies in, if it is a deployed one that keeps its settings itself (it has a folder "configs" of yours); otherwise empty.
const std::string & deployed_folder();
std::string default_config_path();
std::string state_file(const std::string & name); // what hexed remembers: beside the config of a deployed folder, otherwise in ~/.local/state/hexed
// What a new config file says about the model, for both commands. engram: the model needs a table, or no model is known.
struct Seed { std::string model, table; bool engram = true; };
std::string default_config_text(const Seed & seed = {});
const std::vector<std::string> & usual_sites();
// Writes the default file, never over an existing one. true: written.
bool write_default_config(const std::string & path, const Seed & seed = {});
// Once the model is loaded: saves the options of this start in the model's own file, makes that if need be, and notes it as the one loaded last. Nothing secret
// and nothing that opens something is saved. Remarks in the file stay. Gives a line to tell, or nothing.
std::string remember_start(Command command, const Config & c);
// The folder with a settings file for every model, and how a new one is named.
std::string models_folder();
void set_model_naming(std::string (*f)(const std::string & model));

struct Limit { const char * name; double fallback, low, high; const char * help; };
const std::vector<Limit> & server_limits();

// The nearest of the given words, or empty if none is close.
std::string nearest(const std::string & word, const std::vector<std::string> & words);
// Text from files, models or clients, safe to print on a terminal.
std::string printable(const std::string & s, size_t most = 400);
std::string expand_home(const std::string & path);
// Line of a key in a JSON text with comments, 0 if it isn't there. path: the keys from the top.
int line_of(const std::string & text, const std::vector<std::string> & path);

} // namespace hexed
