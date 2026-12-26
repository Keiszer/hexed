#include "harness.h"
#include "sidebar.h"
#include "panel.inc"
#include <algorithm>
#include <climits>
#include <csignal>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <poll.h>
#include <sys/socket.h>
#include <sys/ioctl.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

extern char ** environ;

namespace hexed {

static std::string data_folder() { const char * x = getenv("XDG_DATA_HOME"); return (x && *x == '/' ? std::string(x) : expand_home("~/.local/share")) + "/hexed"; }

PiBolt find_pi_bolt() {
    // HEXED_PI names another program, for tests.
    const char * own = getenv("HEXED_PI"); std::vector<std::string> places;
    if (own && *own) places = { own }; else places = { data_folder() + "/pi-bolt/pi", expand_home("~/.pi-bolt/pi-bolt-linux-arm64/pi") };
    for (const auto & p : places) {
        struct stat st; if (stat(p.c_str(), &st) || !S_ISREG(st.st_mode) || access(p.c_str(), X_OK)) continue;
        std::ifstream f(p.substr(0, p.rfind('/')) + "/pi-bolt.txt"); std::string line; std::getline(f, line);
        if (line.compare(0, 8, "Pi-Bolt ") == 0) return { p, printable(line.substr(0, line.find(',')), 80) };
    }
    throw Refusal("\"hexed here\" needs Pi-Bolt, which is not installed.\n  Unpack a release for linux-arm64 from https://github.com/opensec-git/Pi-Bolt\n  so that the program is " + printable(places.back()) + ",\n  or use \"hexed everywhere\" and connect a program of your own.", NO_HARNESS);
}

void check_pi_arguments(const std::vector<std::string> & args) {
    for (const auto & a : args) {
        if (a == "--") return;
        for (const char * n : { "--agent-dir", "--provider", "--model", "--models", "--api-key" }) if (a == n || a.compare(0, strlen(n) + 1, std::string(n) + "=") == 0) throw Refusal(std::string(n) + " cannot be given to Pi: hexed sets it");
    }
}

static void replace_file(const std::string & path, const std::string & text) {
    const std::string t = path + ".new"; unlink(t.c_str());
    const int fd = open(t.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
    bool ok = fd >= 0;
    for (size_t at = 0; ok && at < text.size();) { const ssize_t n = write(fd, text.data() + at, text.size() - at); if (n < 0) ok = false; else at += (size_t) n; }
    const int e = errno; if (fd >= 0) close(fd);
    if (!ok || rename(t.c_str(), path.c_str())) { const int why = ok ? errno : e; unlink(t.c_str()); throw Refusal("cannot write " + printable(path) + ": " + strerror(why)); }
}

void write_pi_files(const PiSetup & s) {
    for (size_t i = 1; (i = s.folder.find('/', i)) != std::string::npos; i++) mkdir(s.folder.substr(0, i).c_str(), 0700);
    struct stat st;
    if ((mkdir(s.folder.c_str(), 0700) && errno != EEXIST) || lstat(s.folder.c_str(), &st) || !S_ISDIR(st.st_mode) || st.st_uid != geteuid()) throw Refusal("cannot use the folder " + printable(s.folder) + " for Pi's settings");
    // Levels the model does not know are hidden in Pi (null).
    const json no = nullptr, levels = s.levels ? json{ { "off", "none" }, { "minimal", no }, { "low", "low" }, { "medium", no }, { "high", "high" }, { "xhigh", "xhigh" }, { "max", no } }
                                               : json{ { "off", "none" }, { "minimal", no }, { "low", no }, { "medium", no }, { "high", "high" }, { "xhigh", no }, { "max", no } };
    const json model = { { "id", s.model }, { "name", s.model + " (hexed)" }, { "reasoning", true }, { "input", json::array({ "text" }) }, { "contextWindow", s.context }, { "maxTokens", s.predict }, { "thinkingLevelMap", levels }, { "cost", { { "input", 0 }, { "output", 0 }, { "cacheRead", 0 }, { "cacheWrite", 0 } } } };
    const json provider = { { "baseUrl", s.url }, { "api", "openai-completions" }, { "apiKey", "$HEXED_API_KEY" },
        { "compat", { { "supportsDeveloperRole", false }, { "supportsReasoningEffort", true }, { "supportsUsageInStreaming", true }, { "supportsStore", false }, { "supportsStrictMode", false }, { "maxTokensField", "max_tokens" }, { "thinkingFormat", "openai" } } }, { "models", json::array({ model }) } };
    replace_file(s.folder + "/models.json", json({ { "providers", { { "hexed", provider } } } }).dump(2, ' ', false, json::error_handler_t::replace) + "\n");
    replace_file(s.folder + "/hexed-panel.ts", PANEL_TEXT);

    // Ctrl-Z would stop Pi with nothing to wake it: beside the sidebar and in the sandbox there is no shell around it.
    if (access((s.folder + "/keybindings.json").c_str(), F_OK)) replace_file(s.folder + "/keybindings.json", "{\n  \"app.suspend\": []\n}\n");

    // Pi's own compaction keeps 20,000 tokens, too many for a small context. Only the entry for this model is set.
    const std::string path = s.folder + "/settings.json"; json j = json::object(); std::ifstream f(path);
    if (f) { std::string t((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>()); j = t.empty() ? json::object() : json::parse(t, nullptr, false, true); if (!j.is_object()) throw Refusal("cannot read Pi's settings in " + printable(path) + "; repair or delete that file"); }
    json before = j; json & c = j["compaction"]; if (!c.is_object()) c = json::object(); json & o = c["modelOverrides"]; if (!o.is_object()) o = json::object();
    o["hexed/" + s.model] = { { "reserveTokens", std::clamp(s.context / 4, 1024LL, 16384LL) }, { "keepRecentTokens", std::clamp(s.context / 4, 1024LL, 20000LL) } };
    if (j != before) replace_file(path, j.dump(2, ' ', false, json::error_handler_t::replace) + "\n");
}

static void own_folder(const std::string & p) {
    for (size_t i = 1; (i = p.find('/', i)) != std::string::npos; i++) mkdir(p.substr(0, i).c_str(), 0700);
    struct stat st; if ((mkdir(p.c_str(), 0700) && errno != EEXIST) || lstat(p.c_str(), &st) || !S_ISDIR(st.st_mode) || st.st_uid != geteuid()) throw Refusal("cannot use the folder " + printable(p));
}
static std::string real(const std::string & p) { char b[PATH_MAX]; const std::string x = expand_home(p); if (!realpath(x.c_str(), b)) throw Refusal("the sandbox cannot use " + printable(x) + ": " + strerror(errno)); return b; }
static bool access_ok(const std::string & f) { struct stat st; return f[0] == '/' && stat(f.c_str(), &st) == 0 && S_ISREG(st.st_mode) && access(f.c_str(), X_OK) == 0; }
static bool inside(const std::string & p, const std::string & folder) { return p == folder || folder == "/" || p.compare(0, folder.size() + 1, folder + "/") == 0; }

Harness::Harness(PiBolt p, PiSetup s, std::string k, const Config & c, std::function<void(const std::string &)> log) : pi(std::move(p)), setup(std::move(s)), key(std::move(k)) {
    args = { pi.program, "--agent-dir", setup.folder, "--offline", "--provider", "hexed", "--model", setup.model, "--extension", setup.folder + "/hexed-panel.ts" };
    if (!setup.effort.empty()) { args.push_back("--thinking"); args.push_back(setup.effort); }
    if (c.harness.contains("args")) for (const auto & a : c.harness["args"]) args.push_back(a.get<std::string>());
    const std::string notes = setup.folder + "/hexed-notes.md"; const bool boxed = !c.flag("no-sandbox"); if (boxed) { args.push_back("--append-system-prompt"); args.push_back(notes); }
    args.insert(args.end(), c.rest.begin(), c.rest.end());
    for (char ** e = environ; *e; e++) { const std::string x = *e; const size_t q = x.find('='); if (q != std::string::npos) env[x.substr(0, q)] = x.substr(q + 1); }
    for (const char * n : { "PI_CODING_AGENT_DIR", "PI_CODING_AGENT_SESSION_DIR", "HEXED_ENGINE", "HEXED_FAKE", "HEXED_PI" }) env.erase(n); // your own Pi's folders are not touched
    env["PI_OFFLINE"] = "1"; if (c.harness.contains("env")) for (const auto & [n, v] : c.harness["env"].items()) env[n] = v.get<std::string>();
    env["HEXED_API_KEY"] = key; env["HEXED_URL"] = setup.url; env["HEXED_PANEL_KEY"] = c.harness.value("panel-key", "alt+s");
    // Beside Pi, if there is a terminal and Pi uses it: with these options it only prints something.
    beside = !c.flag("no-sidebar") && have_tmux() && isatty(0) && isatty(1); shell = { "/usr/bin/bash", "-i" };
    for (const auto & a : args) for (const char * n : { "-p", "--print", "--mode", "--export", "--list-models", "-h", "--help", "-v", "--version" }) if (a == n) beside = false;
    if (!boxed) { told = "Pi has no sandbox: it runs the model's commands with your rights, without asking first."; return; }

    if (access("/usr/bin/bwrap", X_OK)) throw Refusal("the sandbox for Pi needs bubblewrap, which is not installed.\n  Install it (sudo dnf install bubblewrap), or start with --no-sandbox: then Pi can reach all your files.", NO_HARNESS);
    Box b; const std::string home = real("~"); b.project = real("."); b.port = setup.port; b.doors = setup.run_folder + "/doors"; b.home = data_folder() + "/box/home"; b.scratch = data_folder() + "/box/tmp";
    // The project folder is open to Pi, so it must not hold everything else.
    if (inside(home, b.project)) throw Refusal("start \"hexed here\" in the folder of a project, not in " + printable(b.project) + ":\n  Pi may read and change everything in the folder it is started in.");
    for (const std::string & x : { data_folder(), default_config_path().substr(0, default_config_path().rfind('/')), deployed_folder() }) if (!x.empty() && (inside(b.project, x) || inside(x, b.project))) throw Refusal("Pi cannot work in " + printable(b.project) + ", because hexed's own files are there");
    own_folder(b.home); own_folder(b.scratch); own_folder(b.doors); std::error_code ignored;
    for (const auto & x : std::filesystem::directory_iterator(b.scratch, ignored)) std::filesystem::remove_all(x.path(), ignored); // left over from the last run
    for (const char * n : { "read", "write" }) if (c.harness.contains(n)) for (const auto & x : c.harness[n]) { const std::string f = real(x.get<std::string>()); if (inside(home, f)) throw Refusal("\"" + std::string(n) + "\" in the config file would open all your files to Pi: " + printable(f)); (n[0] == 'r' ? b.read : b.write).push_back(f); }
    pi.program = real(pi.program); args[0] = pi.program; b.read.push_back(pi.program.substr(0, pi.program.rfind('/'))); b.write.push_back(real(setup.folder));

    std::vector<std::string> sites; const std::string how = c.has("network-access") && c.values.at("network-access").origin == "flag" ? c.text("network-access") : c.harness.value("network-access", "listed");
    if (how == "open") sites = { "*" }; else if (how == "listed" && !c.harness.contains("sites")) sites = usual_sites(); else if (how == "listed") for (const auto & x : c.harness["sites"]) sites.push_back(x.get<std::string>());
    b.web = !sites.empty(); const bool all = std::find(sites.begin(), sites.end(), "*") != sites.end(); std::string list; for (const auto & x : sites) list += (list.empty() ? "" : ", ") + x;
    told = "Pi runs in a sandbox. It can read and change " + printable(b.project) + "; " + (!b.web ? "it has no network" : all ? "it can reach every public website" : "it can reach " + std::to_string(sites.size()) + " listed websites") + ".";
    replace_file(notes, "You run in a sandbox. You can read and change files in " + b.project + ". Your home folder is empty and separate; /tmp is cleared at every start. .git/hooks and .git/config cannot be changed. "
        + (!b.web ? "There is no network access; do not try to download or search anything.\n" : "The web is reached only through a proxy that is already set (HTTP_PROXY, HTTPS_PROXY): http and https only, no ssh. " + std::string(all ? "Every public website can be opened, private networks cannot." : "Only these websites and those below them can be opened: " + list + ". A refusal (403) from hexed cannot be worked around; tell the user which website is missing.") + "\n"));

    // Nothing of your environment goes in but what a terminal program needs: keys and tokens are often kept there.
    std::map<std::string, std::string> small; for (const auto & [n, v] : env) if (n == "TERM" || n == "COLORTERM" || n == "TERM_PROGRAM" || n == "LANG" || n == "TZ" || n == "USER" || n == "LOGNAME" || n.compare(0, 3, "LC_") == 0) small[n] = v;
    small["HOME"] = home; small["PATH"] = "/usr/local/bin:/usr/bin"; small["PI_OFFLINE"] = "1"; if (c.harness.contains("env")) for (const auto & [n, v] : c.harness["env"].items()) small[n] = v.get<std::string>();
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
    life = listen_unix(b.doors + "/life"); args = box_command(b, args, small); shell = box_command(b, { "/usr/bin/bash", "-i" }, small);
    for (const char * n : { "XDG_STATE_HOME", "HEXED_SYS" }) if (env.count(n)) small[n] = env[n]; // for the monitor beside Pi, not for the box
    env = small;
}
Harness::~Harness() { for (int fd : { life, life_client }) if (fd >= 0) close(fd); }

static bool is_stopped(int pid) {
    std::ifstream f("/proc/" + std::to_string(pid) + "/stat"); std::string t; std::getline(f, t); const size_t e = t.rfind(')');
    return e != std::string::npos && e + 2 < t.size() && t[e + 2] == 'T';
}

int Harness::run() {
    if (!beside) return run(args);
    winsize z = {}; ioctl(1, TIOCGWINSZ, &z); const std::string folder = setup.run_folder + "/window"; const int r = run(sidebar_command({ folder, args, shell, z.ws_col >= 110 })), code = sidebar_result(folder);
    if (code >= 0) { fputs("\x1b[1A\x1b[2K", stderr); fflush(stderr); } // tmux's own parting line
    { const std::lock_guard<std::mutex> hold(lock); if (code >= 0 || ended) return code >= 0 ? code : OK; }
    fprintf(stderr, "the window could not be split (tmux ended with %d); Pi starts without the sidebar\n", r); return run(args);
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
        if (child < 0) throw Refusal("cannot start Pi-Bolt: " + std::string(strerror(errno)), NO_HARNESS);
        pid = child;
    }
    int status = 0;
    if (life >= 0) { pollfd p = { life, POLLIN, 0 }; if (poll(&p, 1, 5000) > 0) { const int x = accept4(life, nullptr, nullptr, SOCK_CLOEXEC); const std::lock_guard<std::mutex> hold(lock); life_client = x; } }
    for (;;) {
        // Only looked at, not collected: until pid is cleared below, the number cannot belong to another process.
        siginfo_t i = {}; if (waitid(P_PID, (id_t) child, &i, WEXITED | WSTOPPED | WNOWAIT)) { if (errno == EINTR) continue; break; }
        if (i.si_code != CLD_STOPPED && i.si_code != CLD_TRAPPED) break;
        waitid(P_PID, (id_t) child, &i, WSTOPPED | WNOHANG);
        // Ctrl-Z in Pi: the shell gets its prompt back only if we stop as well. "fg" wakes both.
        usleep(50000); if (is_stopped(child)) kill(getpid(), SIGSTOP);
    }
    { const std::lock_guard<std::mutex> hold(lock); pid = 0; waitpid(child, &status, 0); }
    if (terminal) {
        signal(SIGTTOU, SIG_IGN); tcsetattr(0, TCSADRAIN, &before);
        // Pi was killed and could not tidy up: leave its screen, show the cursor, switch off mouse, paste and key modes.
        if (WIFSIGNALED(status)) { const char t[] = "\x1b[?1049l\x1b[?25h\x1b[?2004l\x1b[?1000l\x1b[?1002l\x1b[?1003l\x1b[?1006l\x1b[<u\x1b[>4;0m\x1b[0m\r\n"; const ssize_t n = write(2, t, sizeof t - 1); (void) n; }
    }
    return WIFSIGNALED(status) ? 128 + WTERMSIG(status) : WEXITSTATUS(status);
}

void Harness::end() {
    for (int i = 0; i < 400; i++) {
        { const std::lock_guard<std::mutex> hold(lock); ended = true; if (!pid) return; if (i == 0) { if (life_client >= 0) shutdown(life_client, SHUT_RDWR); else kill(pid, SIGTERM); kill(pid, SIGCONT); } if (i == 60) kill(pid, SIGKILL); }
        usleep(50000);
    }
}

} // namespace hexed
