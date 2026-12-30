#include "harness.h"
#include "sidebar.h"
#include "own_pi.h"
#include "panel.inc"
#include <algorithm>
#include <climits>
#include <csignal>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <linux/magic.h>
#include <poll.h>
#include <sstream>
#include <sys/socket.h>
#include <sys/ioctl.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/vfs.h>
#include <sys/wait.h>
#include <unistd.h>

extern char ** environ;

namespace hexed {

static std::string data_folder() { const char * x = getenv("XDG_DATA_HOME"); return (x && *x == '/' ? std::string(x) : expand_home("~/.local/share")) + "/hexed"; }

// The folder of the npm package that a program belongs to, if that is Pi's own; version: from its package.json.
static std::string pi_package(const std::string & file, std::string & version) {
    std::string d = file;
    for (int up = 0; up < 5 && d.rfind('/') != std::string::npos && d.rfind('/') > 0; up++) {
        d.resize(d.rfind('/')); std::ifstream f(d + "/package.json"); if (!f) continue;
        const json j = json::parse(f, nullptr, false); if (!j.is_object() || !j.contains("name") || !j["name"].is_string()) return "";
        const std::string n = j["name"]; if (n != "@earendil-works/pi-coding-agent" && n != "@mariozechner/pi-coding-agent") return "";
        version = j.contains("version") && j["version"].is_string() ? printable(j["version"].get<std::string>(), 40) : "of unknown version"; return d;
    }
    return "";
}
static bool can_run(const std::string & p, std::string & file) {
    char b[PATH_MAX]; struct stat st; if (!realpath(p.c_str(), b) || stat(b, &st) || !S_ISREG(st.st_mode) || access(b, X_OK)) return false;
    file = b; return true;
}
static std::vector<std::string> path_folders() {
    std::vector<std::string> l; const char * x = getenv("PATH"); std::istringstream in(x ? x : ""); for (std::string d; std::getline(in, d, ':');) if (!d.empty() && d[0] == '/') l.push_back(d);
    l.push_back(expand_home("~/.local/bin")); return l;
}
// What a file is: Pi-Bolt, plain Pi, or something else, such as a script of that name that starts Pi-Bolt. Nothing is run, and the program itself is not read: that would count as a use.
static bool known_pi(const std::string & p, Pi & pi) {
    std::string file; if (!can_run(p, file)) return false;
    const std::string folder = file.substr(0, file.rfind('/')); std::ifstream f(folder + "/pi-bolt.txt"); std::string line; std::getline(f, line);
    if (line.compare(0, 8, "Pi-Bolt ") == 0) { pi = { PI_BOLT, file, printable(line.substr(0, line.find(',')), 80), { file }, { folder } }; return true; }
    std::string version; const std::string package = pi_package(file, version); if (package.empty()) return false;
    pi = { PI_PLAIN, file, "Pi " + version, { file }, {} }; struct stat st;
    // Its libraries lie in the package or beside it.
    const size_t beside = package.rfind("/node_modules/"); pi.read.push_back(beside == std::string::npos || stat((package + "/node_modules").c_str(), &st) == 0 ? package : package.substr(0, beside + 13));
    if (file.size() > 3 && file.compare(file.size() - 3, 3, ".js") == 0) {
        const char * x = getenv("XDG_DATA_HOME"); std::vector<std::string> places = { (x && *x == '/' ? std::string(x) : expand_home("~/.local/share")) + "/pi-node/current/bin" }; for (const auto & d : path_folders()) places.push_back(d); // the first is where Pi's installer puts it
        std::string node; for (const auto & d : places) if (can_run(d + "/node", node)) break;
        if (node.empty()) return false;
        pi.start.insert(pi.start.begin(), node); pi.read.push_back(node);
    }
    return true;
}

static std::string used_mark(const Pi & pi) { return data_folder() + "/used-" + pi.kind; }
// When the user last started it: outside of hexed as the file system remembers it (often only once a day), in hexed by a mark of our own.
static timespec last_use(const Pi & pi) {
    struct stat a, b; const timespec x = stat(pi.program.c_str(), &a) == 0 ? a.st_atim : timespec{}; if (stat(used_mark(pi).c_str(), &b)) return x;
    return b.st_mtim.tv_sec > x.tv_sec || (b.st_mtim.tv_sec == x.tv_sec && b.st_mtim.tv_nsec > x.tv_nsec) ? b.st_mtim : x;
}
void mark_use(const Pi & pi) { const int fd = open(used_mark(pi).c_str(), O_WRONLY | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600); if (fd >= 0) { futimens(fd, nullptr); close(fd); } }

Pi find_pi(const std::string & wanted) {
    // HEXED_PI names another program, for tests.
    const char * own = getenv("HEXED_PI"); std::vector<std::string> bolt, plain; Pi a, b;
    if (own && *own) bolt = plain = { own };
    else {
        bolt = { data_folder() + "/pi-bolt/pi", expand_home("~/.pi-bolt/pi-bolt-linux-arm64/pi") };
        const char * x = getenv("PI_CODING_AGENT_DIR"); const std::string managed = (x && *x == '/' ? std::string(x) : expand_home("~/.pi/agent")) + "/install"; std::string v; std::ifstream f(managed + "/current-version"); std::getline(f, v);
        if (!v.empty() && v != "." && v != ".." && v.find('/') == std::string::npos) plain.push_back(managed + "/releases/" + v + "/node_modules/.bin/pi"); // Pi's own installer
        for (const auto & d : path_folders()) plain.push_back(d + "/pi");
    }
    for (const auto & p : bolt) if (known_pi(p, a) && a.kind == std::string(PI_BOLT)) break; else a = {};
    for (const auto & p : plain) if (known_pi(p, b) && b.kind == std::string(PI_PLAIN)) break; else b = {};
    if (wanted == PI_BOLT) b = {};
    if (wanted == PI_PLAIN) a = {};
    if (!a.program.empty() && !b.program.empty()) { const timespec s = last_use(a), t = last_use(b); return t.tv_sec > s.tv_sec || (t.tv_sec == s.tv_sec && t.tv_nsec > s.tv_nsec) ? b : a; }
    if (!a.program.empty()) return a;
    if (!b.program.empty()) return b;
    const std::string get_bolt = "Pi-Bolt: unpack a release for linux-arm64 from https://github.com/opensec-git/Pi-Bolt\n    so that the program is " + printable(expand_home("~/.pi-bolt/pi-bolt-linux-arm64/pi")), get_plain = "Pi: see https://pi.dev; it needs Node.js";
    throw Refusal(wanted == PI_BOLT || wanted == PI_PLAIN ? "\"--tui " + wanted + "\": this program is not installed.\n  " + (wanted == PI_BOLT ? get_bolt : get_plain) : "\"hexed here\" needs Pi-Bolt or Pi, and neither is installed.\n  " + get_bolt + ",\n  " + get_plain + ",\n  or use \"hexed everywhere\" and connect a program of your own.", NO_HARNESS);
}

void check_pi_arguments(const std::vector<std::string> & args) {
    for (const auto & a : args) {
        if (a == "--") return;
        for (const char * n : { "--agent-dir", "--provider", "--model", "--models", "--api-key" }) if (a == n || a.compare(0, strlen(n) + 1, std::string(n) + "=") == 0) throw Refusal(std::string(n) + " cannot be given to Pi: hexed sets it");
    }
}

static void write_pi_settings(const PiSetup & s, const OwnExtensions & own) { // what the user may change: settings.json and keybindings.json
    for (size_t i = 1; (i = s.folder.find('/', i)) != std::string::npos; i++) mkdir(s.folder.substr(0, i).c_str(), 0700);
    struct stat st;
    if ((mkdir(s.folder.c_str(), 0700) && errno != EEXIST) || lstat(s.folder.c_str(), &st) || !S_ISDIR(st.st_mode) || st.st_uid != geteuid()) throw Refusal("cannot use the folder " + printable(s.folder) + " for Pi's settings");
    // Ctrl-Z would stop Pi with nothing to wake it: beside the sidebar and in the sandbox there is no shell around it.
    if (access((s.folder + "/keybindings.json").c_str(), F_OK)) replace_file(s.folder + "/keybindings.json", "{\n  \"app.suspend\": []\n}\n");

    // Pi's own compaction keeps 20,000 tokens, too many for a small context. Only the entry for this model is set.
    const std::string path = s.folder + "/settings.json"; json j = read_pi_settings(path);
    json before = j; json & c = j["compaction"]; if (!c.is_object()) c = json::object(); const json keep = { { "reserveTokens", std::clamp(s.context / 4, 1024LL, 16384LL) }, { "keepRecentTokens", std::clamp(s.context / 4, 1024LL, 20000LL) } };
    if (s.plain) c.update(keep); // plain Pi knows one compaction for all models; this folder is for hexed's model only
    else { json & o = c["modelOverrides"]; if (!o.is_object()) o = json::object(); o["hexed/" + s.model] = keep; }
    merge_extensions(j, own);
    if (j != before) replace_file(path, j.dump(2, ' ', false, json::error_handler_t::replace) + "\n");
}

static void write_pi_model(const PiSetup & s, const std::string & to) { // what hexed makes anew at every start
    // Levels the model does not know are hidden in Pi (null).
    const json no = nullptr, levels = s.levels ? json{ { "off", "none" }, { "minimal", no }, { "low", "low" }, { "medium", no }, { "high", "high" }, { "xhigh", "xhigh" }, { "max", no } }
                                               : json{ { "off", "none" }, { "minimal", no }, { "low", no }, { "medium", no }, { "high", "high" }, { "xhigh", no }, { "max", no } };
    const json model = { { "id", s.model }, { "name", s.model + " (hexed)" }, { "reasoning", true }, { "input", json::array({ "text" }) }, { "contextWindow", s.context }, { "maxTokens", s.predict }, { "thinkingLevelMap", levels }, { "cost", { { "input", 0 }, { "output", 0 }, { "cacheRead", 0 }, { "cacheWrite", 0 } } } };
    const json provider = { { "baseUrl", s.url }, { "api", "openai-completions" }, { "apiKey", "$HEXED_API_KEY" },
        { "compat", { { "supportsDeveloperRole", false }, { "supportsReasoningEffort", true }, { "supportsUsageInStreaming", true }, { "supportsStore", false }, { "supportsStrictMode", false }, { "maxTokensField", "max_tokens" }, { "thinkingFormat", "openai" } } }, { "models", json::array({ model }) } };
    replace_file(to + "/models.json", json({ { "providers", { { "hexed", provider } } } }).dump(2, ' ', false, json::error_handler_t::replace) + "\n");
    replace_file(to + "/hexed-panel.ts", PANEL_TEXT);
}

static void own_folder(const std::string & p) {
    for (size_t i = 1; (i = p.find('/', i)) != std::string::npos; i++) mkdir(p.substr(0, i).c_str(), 0700);
    struct stat st; if ((mkdir(p.c_str(), 0700) && errno != EEXIST) || lstat(p.c_str(), &st) || !S_ISDIR(st.st_mode) || st.st_uid != geteuid()) throw Refusal("cannot use the folder " + printable(p));
}
static bool access_ok(const std::string & f) { struct stat st; return f[0] == '/' && stat(f.c_str(), &st) == 0 && S_ISREG(st.st_mode) && access(f.c_str(), X_OK) == 0; }

// A folder's name made from the project's path, as Pi names its folders of chats.
static std::string project_name(const std::string & path) {
    std::string n = "--"; for (size_t i = 1; i < path.size(); i++) n += path[i] == '/' ? '-' : path[i]; n += "--"; if (n.size() <= 200) return n;
    uint64_t h = 1469598103934665603ull; for (unsigned char c : path) h = (h ^ c) * 1099511628211ull; char b[20]; snprintf(b, sizeof b, "-%016llx", (unsigned long long) h); return n.substr(0, 180) + b;
}

// Pi's options for another start: without the ones that open a chat, and without messages.
static std::vector<std::string> without_chat(const std::vector<std::string> & v) {
    static const std::set<std::string> chat = { "--continue", "-c", "--resume", "-r" }, chat_of = { "--session", "--session-id", "--fork", "--name", "-n" };
    static const std::set<std::string> alone = { "--no-session", "--no-tools", "-nt", "--no-builtin-tools", "-nbt", "--no-extensions", "-ne", "--no-mcp", "--no-skills", "-ns", "--no-prompt-templates", "-np", "--no-themes", "--no-context-files", "-nc", "--verbose", "--approve", "-a", "--no-approve", "-na", "--offline" };
    std::vector<std::string> o; for (size_t i = 0; i < v.size(); i++) {
        const std::string & a = v[i], n = a.substr(0, a.find('=')); if (a == "--") break;
        if (chat.count(a)) continue;
        if (chat_of.count(n)) { if (n == a) i++; continue; }
        if (a.empty() || a[0] != '-') continue; // a message
        o.push_back(a); if (n == a && !alone.count(a) && i + 1 < v.size() && !v[i + 1].empty() && v[i + 1][0] != '-') o.push_back(v[++i]); // with its value
    }
    return o;
}

Harness::Harness(Pi p, PiSetup s, std::string k, const Config & c, std::function<void(const std::string &)> log) : pi(std::move(p)), setup(std::move(s)), key(std::move(k)) {
    const OwnExtensions own = c.harness.value("extensions", true) ? own_extensions() : OwnExtensions(); write_pi_settings(setup, own);
    for (const auto & x : own.left_out) log("not taken from your own Pi: " + x);
    args = pi.start; for (const std::string & a : std::vector<std::string>{ "--agent-dir", setup.folder, "--offline", "--provider", "hexed", "--model", setup.model, "--extension", setup.folder + "/hexed-panel.ts" }) args.push_back(a);
    if (!setup.effort.empty()) { args.push_back("--thinking"); args.push_back(setup.effort); }
    std::vector<std::string> given; if (c.harness.contains("args")) for (const auto & a : c.harness["args"]) given.push_back(a.get<std::string>());
    given.insert(given.end(), c.rest.begin(), c.rest.end());
    const std::string notes = setup.folder + "/hexed-notes.md"; const bool boxed = !c.flag("no-sandbox"); if (boxed) { args.push_back("--append-system-prompt"); args.push_back(notes); }
    again = args; for (const auto & a : without_chat(given)) again.push_back(a);
    pick = again; pick.push_back("--resume"); args.insert(args.end(), given.begin(), given.end());
    for (char ** e = environ; *e; e++) { const std::string x = *e; const size_t q = x.find('='); if (q != std::string::npos) env[x.substr(0, q)] = x.substr(q + 1); }
    for (const char * n : { "PI_CODING_AGENT_DIR", "PI_CODING_AGENT_SESSION_DIR", "HEXED_ENGINE", "HEXED_FAKE", "HEXED_PI", "HEXED_MEMINFO" }) env.erase(n); // your own Pi's folders are not touched
    env["PI_OFFLINE"] = "1"; if (c.harness.contains("env")) for (const auto & [n, v] : c.harness["env"].items()) env[n] = v.get<std::string>();
    env["HEXED_API_KEY"] = key; env["HEXED_URL"] = setup.url; env["HEXED_PANEL_KEY"] = c.harness.value("panel-key", "alt+s");
    // Beside Pi, if there is a terminal and Pi uses it: with these options it only prints something.
    talks = isatty(0) && isatty(1); shell = { "/usr/bin/bash", "-i" };
    for (const auto & a : args) for (const char * n : { "-p", "--print", "--mode", "--export", "--list-models", "-h", "--help", "-v", "--version" }) if (a == n) talks = false;
    beside = talks && !c.flag("no-sidebar") && have_tmux(); if (beside) { env["HEXED_PANEL_KEY"] = "alt+s"; env["HEXED_SIDE"] = setup.run_folder + "/window/side"; } // Alt+S is the sidebar's, which passes it on where it has no room
    env.erase("HEXED_NO_TMUX"); if (talks && !c.flag("no-sidebar") && !beside) env["HEXED_NO_TMUX"] = deployed_folder().empty() ? "Install it." : "Install it, or put a copy at " + printable(deployed_folder()) + "/lib/tmux."; // told inside Pi, which clears the screen when it starts
    const std::string with = own.count() ? " It loads " + std::to_string(own.count()) + " extensions of your own Pi" + (own.count() < own.items.size() ? " and skips " + std::to_string(own.items.size() - own.count()) : std::string()) + "." : "";
    if (talks) place = extension_place(own, (boxed ? data_folder() + "/box/" + project_name(real(".")) + "/pi" : setup.folder) + "/settings.json");
    if (!boxed) { write_pi_model(setup, setup.folder); told = "Pi has no sandbox: it runs the model's commands with your rights, without asking first." + with; return; }

    if (access("/usr/bin/bwrap", X_OK)) throw Refusal("the sandbox for Pi needs bubblewrap, which is not installed.\n  Install it (sudo dnf install bubblewrap), or start with --no-sandbox: then Pi can reach all your files.", NO_HARNESS);
    Box b; const std::string home = real("~"); b.project = real("."); b.port = setup.port; b.doors = setup.run_folder + "/doors"; const std::string mine = data_folder() + "/box/" + project_name(b.project); b.home = mine + "/home"; b.scratch = mine + "/tmp"; copy = mine + "/pi"; // for each project its own: what a program leaves there must not reach another one
    // The project folder is open to Pi, so it must not hold everything else.
    if (inside(home, b.project)) throw Refusal("start \"hexed here\" in the folder of a project, not in " + printable(b.project) + ":\n  Pi may read and change everything in the folder it is started in.");
    for (const std::string & x : { data_folder(), default_config_path().substr(0, default_config_path().rfind('/')), deployed_folder() }) if (!x.empty() && (inside(b.project, x) || inside(x, b.project))) throw Refusal("Pi cannot work in " + printable(b.project) + ", because hexed's own files are there");
    own_folder(b.home); own_folder(b.scratch); own_folder(b.doors); std::error_code ignored;
    for (const auto & x : std::filesystem::directory_iterator(b.scratch, ignored)) std::filesystem::remove_all(x.path(), ignored); // left over from the last run
    for (const char * n : { "read", "write" }) if (c.harness.contains(n)) for (const auto & x : c.harness[n]) { const std::string f = real(x.get<std::string>()); if (inside(home, f)) throw Refusal("\"" + std::string(n) + "\" in the config file would open all your files to Pi: " + printable(f)); (n[0] == 'r' ? b.read : b.write).push_back(f); }
    for (const auto & x : pi.read) b.read.push_back(x);
    for (const auto & x : own.read) if (!inside(b.project, x) && !inside(x, b.project)) b.read.push_back(x); // the project is open anyway

    std::vector<std::string> sites; const std::string how = c.has("network-access") && c.values.at("network-access").origin == "flag" ? c.text("network-access") : c.harness.value("network-access", "listed");
    if (how == "open") sites = { "*" }; else if (how == "listed" && !c.harness.contains("sites")) sites = usual_sites(); else if (how == "listed") for (const auto & x : c.harness["sites"]) sites.push_back(x.get<std::string>());
    b.web = !sites.empty(); const bool all = std::find(sites.begin(), sites.end(), "*") != sites.end(); std::string list; for (const auto & x : sites) list += (list.empty() ? "" : ", ") + x;
    told = "Pi runs in a sandbox. It can read and change " + printable(b.project) + "; " + (!b.web ? "it has no network" : all ? "it can reach every public website" : "it can reach " + std::to_string(sites.size()) + " listed websites") + "." + with;
    const std::string about = "You run in a sandbox. You can read and change files in " + b.project + ". Your home folder is empty and separate; /tmp is cleared at every start. .git/hooks and .git/config cannot be changed. Pi's own settings for the model (models.json) are written by hexed at every start and cannot be changed here; the context size is \"ctx-size\" in the configuration of hexed, which only the user can change. "
        "There is no display: programs with a window cannot start, and you cannot look at pictures, only the user can. Headless programs work; Firefox saves a picture of a page only under a full path: firefox --headless --screenshot \"$PWD/page.png\" \"file://$PWD/page.html\". "
        + (!b.web ? "There is no network access; do not try to download or search anything.\n" : "The web is reached only through a proxy that is already set (HTTP_PROXY, HTTPS_PROXY): http and https only, no ssh. " + std::string(all ? "Every public website can be opened, private networks cannot." : "Only these websites and those below them can be opened: " + list + ". A refusal (403) from hexed cannot be worked around; tell the user which website is missing.") + "\n");

    // Nothing of your environment goes in but what a terminal program needs: keys and tokens are often kept there.
    std::map<std::string, std::string> small; for (const auto & [n, v] : env) if (n == "TERM" || n == "COLORTERM" || n == "TERM_PROGRAM" || n == "LANG" || n == "TZ" || n == "USER" || n == "LOGNAME" || n.compare(0, 3, "LC_") == 0) small[n] = v;
    small["HOME"] = home; small["PATH"] = "/usr/local/bin:/usr/bin"; small["PI_OFFLINE"] = "1"; if (beside) small["HEXED_SIDE"] = "/run/hexed/side"; if (env.count("HEXED_NO_TMUX")) small["HEXED_NO_TMUX"] = env["HEXED_NO_TMUX"]; if (c.harness.contains("env")) for (const auto & [n, v] : c.harness["env"].items()) small[n] = v.get<std::string>();
    for (const char * n : { "HEXED_API_KEY", "HEXED_URL", "HEXED_PANEL_KEY" }) small[n] = env[n];

    // What of yours was allowed. Files go in read-only.
    std::set<std::string> access; const std::vector<std::string> kinds = { "shell", "git", "ssh", "github" };
    std::vector<std::string> asked; if (c.harness.contains("access")) for (const auto & x : c.harness["access"]) asked.push_back(x.get<std::string>());
    for (std::string t = c.text("sandbox-access"); !t.empty();) { const size_t e = t.find(','); asked.push_back(t.substr(0, e)); t = e == std::string::npos ? "" : t.substr(e + 1); }
    for (const auto & x : asked) { if (x == "all") access.insert(kinds.begin(), kinds.end()); else if (std::find(kinds.begin(), kinds.end(), x) != kinds.end()) access.insert(x); else throw Refusal("the sandbox access \"" + printable(x, 60) + "\" is unknown; it is shell, git, ssh, github or all"); }
    const auto lend = [&](std::initializer_list<const char *> l) { for (const char * n : l) { struct stat st; const std::string f = home + n; if (stat(f.c_str(), &st) == 0) b.lent.push_back(f); } };
    if (access.count("shell")) lend({ "/.bashrc", "/.bash_profile", "/.bash_aliases", "/.profile", "/.bashrc.d", "/.inputrc", "/.zshrc", "/.zprofile", "/.zshenv", "/.config/fish", "/.config/starship.toml" });
    if (access.count("git")) lend({ "/.gitconfig", "/.config/git" });
    if (access.count("ssh")) {
        // The agent signs with the keys and never gives them out, so they cannot be copied from inside.
        const char * sock = getenv("SSH_AUTH_SOCK"); struct stat st;
        if (!sock || stat(sock, &st) || !S_ISSOCK(st.st_mode)) throw Refusal("the sandbox access \"ssh\" works through your SSH agent, and none is running.\n  Start one and add your key: eval \"$(ssh-agent)\" && ssh-add");
        b.agent = sock; small["SSH_AUTH_SOCK"] = "/run/ssh-agent"; lend({ "/.ssh/known_hosts" }); small["GIT_SSH_COMMAND"] = "ssh -F none -o ProxyCommand='/run/hexed-inside --inside-tunnel %h %p'";
    }
    if (access.count("github")) {
        std::string token; if (FILE * f = popen("gh auth token 2>/dev/null", "re")) { char t[512]; const size_t n = fread(t, 1, sizeof t, f); token.assign(t, n); if (pclose(f)) token.clear(); }
        while (!token.empty() && strchr(" \r\n", token.back())) token.pop_back();
        if (token.empty()) throw Refusal("the sandbox access \"github\" uses the login of the program gh, and there is none. Log in first: gh auth login");
        std::string found; const char * path = getenv("PATH"); for (std::string t = path ? path : ""; found.empty() && !t.empty();) { const size_t e = t.find(':'); const std::string f = t.substr(0, e) + "/gh"; if (access_ok(f)) found = f; t = e == std::string::npos ? "" : t.substr(e + 1); }
        b.gh = real(found); small["PATH"] = "/run/bin:" + small["PATH"];
        small["GH_TOKEN"] = token; small["GIT_CONFIG_COUNT"] = "1"; small["GIT_CONFIG_KEY_0"] = "credential.https://github.com.helper"; small["GIT_CONFIG_VALUE_0"] = "!gh auth git-credential";
    }
    if (!access.empty()) { std::string l; for (const auto & x : access) l += (l.empty() ? "" : ", ") + x; told += " It may use of yours: " + l + "."; }
    const int port = setup.port; server = std::make_unique<Relay>(listen_unix(b.doors + "/server"), [port](Relay & r, int x) { const int up = connect_tcp(port); if (up >= 0) { r.pump(x, up); close(up); } });
    if (b.web) { filter = std::make_unique<WebFilter>(sites, log); filter->ssh = access.count("ssh") != 0; web = std::make_unique<Relay>(listen_unix(b.doors + "/web"), [this](Relay & r, int x) { filter->serve(r, x); }); } else unlink((b.doors + "/web").c_str());
    // Pi and the commands of the model cannot be told apart in the box. So Pi gets a copy of its settings, made anew at every start, and of the chats only
    // those of this project. What hexed has written cannot be changed even in the copy.
    const std::string chats = setup.chats + "/" + project_name(b.project), seen = setup.folder + "/sessions/" + project_name(b.project); own_folder(setup.chats); own_folder(chats); std::filesystem::remove_all(copy, ignored); own_folder(copy);
    for (const auto & x : std::filesystem::directory_iterator(setup.folder, ignored)) { const std::string n = x.path().filename().string(); if (n != "sessions" && n != "cache" && !x.is_symlink()) std::filesystem::copy(x.path(), copy + "/" + n, std::filesystem::copy_options::recursive | std::filesystem::copy_options::skip_symlinks, ignored); }
    write_pi_model(setup, copy); replace_file(copy + "/hexed-notes.md", about);
    own_folder(copy + "/sessions/" + project_name(b.project)); b.own = { { copy, setup.folder }, { chats, seen } };
    for (const char * n : { "/models.json", "/keybindings.json", "/hexed-panel.ts", "/hexed-notes.md" }) { if (::access((copy + n).c_str(), R_OK)) throw Refusal("cannot prepare Pi's settings in " + printable(copy)); b.fixed.push_back({ copy + n, setup.folder + n }); }
    if (std::none_of(args.begin(), args.end(), [](const std::string & a) { return a.compare(0, 13, "--session-dir") == 0; })) for (auto * v : { &args, &again, &pick }) v->insert(v->begin() + (long) pi.start.size() + 2, { "--session-dir", seen }); // after --agent-dir and its folder
    life = listen_unix(b.doors + "/life"); for (auto * v : { &args, &again, &pick }) *v = box_command(b, *v, small); shell = box_command(b, { "/usr/bin/bash", "-i" }, small);
    for (const char * n : { "XDG_STATE_HOME", "HEXED_SYS" }) if (env.count(n)) small[n] = env[n]; // for the monitor beside Pi, not for the box
    env = small;
}
// A few choices made in Pi's own settings are kept for the next start: plain values that can do no harm, nothing else from the copy.
static void keep_choices(const std::string & from, const std::string & to) {
    const auto load = [](const std::string & p) { json j; const int fd = open(p.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK); struct stat st; if (fd < 0) return j; std::string t; char b[4096]; ssize_t n; if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size < 1 << 20) while (t.size() < 1u << 20 && (n = read(fd, b, sizeof b)) > 0) t.append(b, (size_t) n); close(fd); return json::parse(t, nullptr, false, true); };
    const json a = load(from); json b = load(to); if (!a.is_object() || !b.is_object()) return; const json before = b;
    for (const char * k : { "theme", "lastChangelogVersion", "hideThinkingBlock", "quietStartup" }) if (a.contains(k)) { const json & v = a[k]; if (v.is_boolean() || (v.is_string() && v.get<std::string>().size() <= 60 && v.get<std::string>().find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._- ") == std::string::npos)) b[k] = v; }
    if (b != before) try { replace_file(to, b.dump(2, ' ', false, json::error_handler_t::replace) + "\n"); } catch (const Refusal &) {}
}
Harness::~Harness() { if (!copy.empty()) keep_choices(copy + "/settings.json", setup.folder + "/settings.json"); if (life >= 0) close(life); }

static bool is_stopped(int pid) {
    std::ifstream f("/proc/" + std::to_string(pid) + "/stat"); std::string t; std::getline(f, t); const size_t e = t.rfind(')');
    return e != std::string::npos && e + 2 < t.size() && t[e + 2] == 'T';
}

// /tmp often lies in memory. Pi's web tool puts whole projects from GitHub there, up to 350 MB each: beside a model that nearly fills the memory of an AYN Odin 3 they took half of what
// was left (2026-12-29). In the sandbox /tmp is a folder on the disk anyway. A TMPDIR of your own counts more.
static bool in_memory(const char * folder) { struct statfs s; return statfs(folder, &s) == 0 && (s.f_type == TMPFS_MAGIC || s.f_type == RAMFS_MAGIC); }
std::string Harness::spare_memory() {
    constexpr double ENOUGH = 4e9; const char * const disk = "/var/tmp"; const auto own = env.find("TMPDIR"); if (life >= 0 || (own != env.end() && !own->second.empty())) return "";
    const char * f = getenv("HEXED_MEMINFO"); std::ifstream m(f ? f : "/proc/meminfo"); double left = -1; for (std::string l; std::getline(m, l);) if (l.compare(0, 13, "MemAvailable:") == 0) left = atof(l.c_str() + 13) * 1024; // HEXED_MEMINFO: for tests
    if (left < 0 || left >= ENOUGH || !in_memory("/tmp") || in_memory(disk) || access(disk, W_OK | X_OK)) return "";
    env["TMPDIR"] = disk; char t[160]; snprintf(t, sizeof t, "Pi's temporary files go to %s: /tmp lies in memory, and with the model loaded only %.1f GB are free", disk, left / 1e9); return t;
}

int Harness::run() {
    if (!beside) return talk(args);
    winsize z = {}; ioctl(1, TIOCGWINSZ, &z); const std::string folder = setup.run_folder + "/window"; const int r = run(sidebar_command({ folder, args, shell, again, pick, place, z.ws_col ? z.ws_col : 80 })), code = sidebar_result(folder);
    if (code >= 0) { fputs("\x1b[1A\x1b[2K", stderr); fflush(stderr); } // tmux's own parting line
    { const std::lock_guard<std::mutex> hold(lock); if (code >= 0 || ended) return code >= 0 ? code : OK; }
    fprintf(stderr, "the window could not be split (tmux ended with %d); Pi starts without the sidebar\n", r); return talk(args);
}
// Pi on this terminal, and what the user wants after it.
int Harness::talk(const std::vector<std::string> & first) {
    const auto over = [this] { const std::lock_guard<std::mutex> hold(lock); return ended; };
    for (const std::vector<std::string> * next = &first;;) { const int code = run(*next); if (!talks || over()) return code; const After a = after_pi(code, over, place); if (a == CLOSE) return code; next = a == AGAIN ? &again : &pick; }
}
int Harness::run(std::vector<std::string> command) {
    std::vector<char *> argv; for (auto & a : command) argv.push_back(&a[0]); argv.push_back(nullptr);
    std::vector<std::string> lines; for (const auto & [n, v] : env) lines.push_back(n + "=" + v);
    std::vector<char *> envp; for (auto & l : lines) envp.push_back(&l[0]); envp.push_back(nullptr);
    termios before; const bool terminal = isatty(0) && tcgetattr(0, &before) == 0;
    int child = 0;
    {
        const std::lock_guard<std::mutex> hold(lock); if (ended) return OK;
        const pid_t parent = getpid(); child = fork();
        if (child == 0) {
            // Pi stays in our group, so the terminal is its own as well. It must not outlive the server.
            if (prctl(PR_SET_PDEATHSIG, SIGTERM) || getppid() != parent) _exit(126);
            for (int s : { SIGINT, SIGTERM, SIGHUP, SIGPIPE, SIGTTOU }) signal(s, SIG_DFL);
            sigset_t none; sigemptyset(&none); sigprocmask(SIG_SETMASK, &none, nullptr);
            execve(argv[0], argv.data(), envp.data()); _exit(127);
        }
        if (child < 0) throw Refusal("cannot start " + pi.version + ": " + std::string(strerror(errno)), NO_HARNESS);
        pid = child;
    }
    int status = 0;
    // Every box has a line to here and ends when it is cut: Pi's, one after the other, and that of the Terminal tab.
    std::atomic<bool> gone{ false }; std::thread watch; if (life >= 0) watch = std::thread([&] {
        while (!gone) {
            std::vector<pollfd> p = { { life, POLLIN, 0 } }; { const std::lock_guard<std::mutex> hold(lock); for (int x : boxes) p.push_back({ x, POLLIN, 0 }); }
            if (poll(p.data(), p.size(), 100) <= 0) continue;
            const std::lock_guard<std::mutex> hold(lock); char b; for (size_t i = 1; i < p.size(); i++) if (p[i].revents && recv(p[i].fd, &b, 1, MSG_DONTWAIT) <= 0) { boxes.erase(std::remove(boxes.begin(), boxes.end(), p[i].fd), boxes.end()); close(p[i].fd); }
            if (p[0].revents) { const int x = accept4(life, nullptr, nullptr, SOCK_CLOEXEC); if (x >= 0) { boxes.push_back(x); if (ended) shutdown(x, SHUT_RDWR); } }
        } });
    for (;;) {
        // Only looked at, not collected: until pid is cleared below, the number cannot belong to another process.
        siginfo_t i = {}; if (waitid(P_PID, (id_t) child, &i, WEXITED | WSTOPPED | WNOWAIT)) { if (errno == EINTR) continue; break; }
        if (i.si_code != CLD_STOPPED && i.si_code != CLD_TRAPPED) break;
        waitid(P_PID, (id_t) child, &i, WSTOPPED | WNOHANG);
        // Ctrl-Z in Pi: the shell gets its prompt back only if we stop as well. "fg" wakes both.
        usleep(50000); if (is_stopped(child)) kill(getpid(), SIGSTOP);
    }
    gone = true; if (watch.joinable()) watch.join();
    { const std::lock_guard<std::mutex> hold(lock); pid = 0; waitpid(child, &status, 0); for (int x : boxes) close(x); boxes.clear(); }
    if (terminal) {
        signal(SIGTTOU, SIG_IGN); tcsetattr(0, TCSADRAIN, &before);
        // Pi was killed and could not tidy up: leave its screen, show the cursor, switch off mouse, paste and key modes.
        if (WIFSIGNALED(status)) { const ssize_t n = write(2, TIDY, strlen(TIDY)); (void) n; }
    }
    return WIFSIGNALED(status) ? 128 + WTERMSIG(status) : WEXITSTATUS(status);
}

void Harness::end() {
    if (beside) close(open((setup.run_folder + "/window/over").c_str(), O_WRONLY | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600)); // no menu then
    for (int i = 0; i < 400; i++) {
        { const std::lock_guard<std::mutex> hold(lock); ended = true; if (!pid) return; if (i == 0) { for (int x : boxes) shutdown(x, SHUT_RDWR); if (boxes.empty()) kill(pid, SIGTERM); kill(pid, SIGCONT); } if (i == 60) kill(pid, SIGKILL); }
        usleep(50000);
    }
}

} // namespace hexed
