// hexed everywhere, status and stop: one server at a time, found through a lock file that only its user can reach.
#include "engine_ask.h"
#include "server.h"
#include "api.h"
#include "harness.h"
#include "model_file.h"
extern "C" {
#include "../model_info.h"
}
#include <arpa/inet.h>
#include <chrono>
#include <climits>
#include <csignal>
#include <fcntl.h>
#include <ifaddrs.h>
#include <net/if.h>
#include <poll.h>
#include <spawn.h>
#include <sys/file.h>
#include <sys/random.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

namespace hexed {

using Clock = std::chrono::steady_clock;

static std::string folder_from(const char * variable, const char * otherwise) { const char * x = getenv(variable); return x && *x == '/' ? x : expand_home(otherwise); }
static void make_folder(const std::string & path) {
    for (size_t i = 1; i != std::string::npos + 1 && i <= path.size();) { size_t e = path.find('/', i); if (e == std::string::npos) e = path.size(); if (mkdir(path.substr(0, e).c_str(), 0700) && errno != EEXIST) throw Refusal("cannot make the folder " + printable(path.substr(0, e)) + ": " + strerror(errno)); i = e + 1; }
}
// The folder for the lock and the control socket: ours alone, never one that others can write to.
static std::string run_folder() {
    const std::string f = getenv("XDG_RUNTIME_DIR") && *getenv("XDG_RUNTIME_DIR") == '/' ? std::string(getenv("XDG_RUNTIME_DIR")) + "/hexed" : folder_from("XDG_STATE_HOME", "~/.local/state") + "/hexed/run";
    make_folder(f); struct stat st;
    if (lstat(f.c_str(), &st) || !S_ISDIR(st.st_mode) || st.st_uid != geteuid() || (st.st_mode & 077)) throw Refusal("the folder " + printable(f) + " has to be yours alone (run: chmod 700 " + printable(f) + ")");
    return f;
}

static std::string age(long long s) { return s < 120 ? std::to_string(s) + " s" : s < 7200 ? std::to_string(s / 60) + " min" : std::to_string(s / 3600) + " h"; }

// ---- finding the running server ----

struct Running { json info; std::string folder; bool there = false; };
static bool held(int fd) { if (flock(fd, LOCK_SH | LOCK_NB) == 0) { flock(fd, LOCK_UN); return false; } return errno == EWOULDBLOCK; }
static Running find_running(const std::string & folder = "") {
    Running r; r.folder = folder.empty() ? run_folder() : folder; const int fd = open((r.folder + "/lock").c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) return r;
    if (held(fd)) { char b[4096]; const ssize_t n = pread(fd, b, sizeof b, 0); r.info = json::parse(std::string(b, n > 0 ? (size_t) n : 0), nullptr, false); r.there = true; if (!r.info.is_object()) r.info = json::object(); }
    close(fd); return r;
}
// Asks the server over its local socket. Empty: no answer.
static std::string ask(const std::string & folder, const std::string & line, int milliseconds) {
    sockaddr_un a = {}; a.sun_family = AF_UNIX; const std::string p = folder + "/control"; if (p.size() >= sizeof a.sun_path) return "";
    memcpy(a.sun_path, p.c_str(), p.size()); const int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0); std::string out;
    if (fd >= 0 && connect(fd, (sockaddr *) &a, sizeof a) == 0 && send(fd, (line + "\n").data(), line.size() + 1, MSG_NOSIGNAL) > 0) {
        const auto end = Clock::now() + std::chrono::milliseconds(milliseconds);
        for (;;) { pollfd f = { fd, POLLIN, 0 }; const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(end - Clock::now()).count(); if (left <= 0 || poll(&f, 1, (int) left) <= 0) { out.clear(); break; } char b[4096]; const ssize_t n = recv(fd, b, sizeof b, 0); if (n <= 0) break; out.append(b, (size_t) n); }
    }
    if (fd >= 0) close(fd);
    return out;
}
static std::string described(const json & i) {
    const auto t = [&](const char * k) { return i.contains(k) ? i[k].is_string() ? printable(i[k].get<std::string>(), 100) : i[k].dump() : std::string("?"); };
    return t("mode") + ", " + t("model") + ", " + t("host") + ":" + t("port") + ", pid " + t("pid");
}

json running_status(const std::string & folder) {
    const Running r = find_running(folder); if (!r.there) return { { "running", false } };
    const json s = json::parse(ask(r.folder, "status", 3000), nullptr, false); json o = { { "running", true } };
    for (const auto & [k, v] : r.info.items()) o[k] = v;
    o["status"] = s.is_object() ? s : json(nullptr); return o;
}

// At the first start hexed makes itself known to the shell: a link in ~/.local/bin, which needs no root. true: it was made now.
static Seed seed_of(const Config & c) { // what a new config file is to say about the model; paths that hold from every folder
    Seed s; if (!c.has("model")) return s;
    char r[PATH_MAX]; const std::string m = c.text("model"), t = c.text("table"); s.model = realpath(m.c_str(), r) ? r : m; s.engram = needs_table(m); if (!t.empty()) s.table = realpath(t.c_str(), r) ? r : t;
    return s;
}
static bool link_to_path(FILE * say, const Config & c) {
    const char * path = getenv("PATH"); const std::string own = expand_home("~/.local/bin"); bool on_path = false;
    for (std::string t = path ? path : ""; !t.empty();) { const size_t e = t.find(':'); const std::string f = t.substr(0, e); if (!f.empty() && f[0] == '/' && access((f + "/hexed").c_str(), X_OK) == 0) return false; on_path |= f == own; t = e == std::string::npos ? "" : t.substr(e + 1); }
    const std::string link = own + "/hexed"; char self[PATH_MAX]; const ssize_t n = readlink("/proc/self/exe", self, sizeof self - 1); struct stat st;
    if (n <= 0 || access(link.c_str(), F_OK) == 0) return false;
    self[n] = 0; make_folder(own); if (lstat(link.c_str(), &st) == 0 && (!S_ISLNK(st.st_mode) || unlink(link.c_str()))) return false; // a dead link is replaced, anything else stays
    if (symlink(self, link.c_str())) { fprintf(say, "note: cannot make the link %s: %s\n", printable(link).c_str(), strerror(errno)); return false; }
    fprintf(say, "hexed has been added to your PATH (%s) and stops here, before loading a model.\n", printable(link).c_str());
    if (!on_path) fprintf(say, "  %s is not on your PATH yet. Add this line to the settings of your shell and open a new terminal:\n    export PATH=\"$HOME/.local/bin:$PATH\"\n", printable(own).c_str());
    const std::string p = default_config_path(); if (write_default_config(p, seed_of(c))) fprintf(say, c.has("model") ? "  Your settings are in %s, with this model for both commands.\n" : "  Your settings are in %s; set \"model\" there, or start with -m FILE.\n", printable(p).c_str());
    fprintf(say, "  From now on: hexed here        in the folder of a project, starts Pi there in its sandbox\n               hexed everywhere  starts a server for other machines\n"); return true;
}

int run_status(const std::vector<std::string> & args) {
    const bool as_json = args.size() == 1 && args[0] == "--json"; if (!args.empty() && !as_json) throw Refusal("status takes only --json");
    const Running r = find_running();
    if (!r.there) { puts(as_json ? "{\"running\": false}" : "not running"); return ENGINE_FAILED; }
    const json s = json::parse(ask(r.folder, "status", 3000), nullptr, false);
    if (as_json) { json o = { { "running", true } }; for (const auto & [k, v] : r.info.items()) o[k] = v; o["status"] = s.is_object() ? s : json(nullptr); puts(o.dump(2, ' ', false, json::error_handler_t::replace).c_str()); return OK; }
    std::string line = "running: " + described(r.info);
    if (s.is_object()) {
        const std::string state = s.value("state", "?"), phase = s["live"].value("phase", "?"); line += ", up " + age(s.value("uptime_seconds", 0LL)) + ", " + (state == "ready" ? phase : state);
        if (state == "ready" && phase != "idle") line += " (" + std::to_string(s["live"].value("read_tokens", 0)) + " of " + std::to_string(s["live"].value("prompt_tokens", 0)) + " prompt tokens read, " + std::to_string(s["live"].value("answer_tokens", 0)) + " written)";
        if (s.value("waiting", 0)) line += ", " + std::to_string(s.value("waiting", 0)) + " waiting";
    } else line += ", does not answer";
    puts(line.c_str()); return OK;
}

int run_stop(const std::vector<std::string> & args) {
    if (!args.empty()) throw Refusal("stop takes no options");
    const Running r = find_running(); if (!r.there) { puts("not running"); return OK; }
    const auto gone = [&](int seconds) { for (int i = 0; i < seconds * 10; i++) { if (!find_running().there) return true; usleep(100000); } return false; };
    if (ask(r.folder, "stop", 3000) != "ok\n") {
        // It does not answer. The number in the file can belong to another program by now, so hold on to that process first and look at the lock again.
        const int pid = r.info.value("pid", 0), fd = pid > 1 ? (int) syscall(SYS_pidfd_open, pid, 0) : -1;
        const Running again = find_running(); const bool same = again.there && again.info.value("pid", 0) == pid;
        if (fd < 0 || !same || syscall(SYS_pidfd_send_signal, fd, SIGTERM, nullptr, 0)) throw Refusal("the running server does not answer and could not be reached", ENGINE_FAILED);
    }
    puts("stopping ..."); if (!gone(60)) throw Refusal("the server is still running after a minute; see its log", ENGINE_FAILED);
    puts("stopped"); return OK;
}

// ---- the key ----

static std::string key_from_file(const std::string & path, bool usual, bool & made) {
    int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0 && errno == ENOENT) {
        if (usual) make_folder(path.substr(0, path.rfind('/')));
        unsigned char b[32]; if (getrandom(b, sizeof b, 0) != (ssize_t) sizeof b) throw Refusal("no random numbers for a key");
        std::string k; for (unsigned char c : b) { k += "0123456789abcdef"[c >> 4]; k += "0123456789abcdef"[c & 15]; }
        fd = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600); const std::string line = k + "\n";
        if (fd < 0 || write(fd, line.data(), line.size()) != (ssize_t) line.size() || fsync(fd)) { const int e = errno; if (fd >= 0) { close(fd); unlink(path.c_str()); } throw Refusal("cannot write the key file " + printable(path) + ": " + strerror(e)); }
        close(fd); made = true; return k;
    }
    struct stat st; if (fd < 0) throw Refusal("cannot read the key file " + printable(path) + ": " + (errno == ELOOP ? "it is a link" : strerror(errno)));
    if (fstat(fd, &st) || !S_ISREG(st.st_mode)) { close(fd); throw Refusal("the key file " + printable(path) + " is not a regular file"); }
    if (st.st_uid != geteuid() || (st.st_mode & 077)) { close(fd); throw Refusal("the key file " + printable(path) + " can be read by others; run: chmod 600 " + printable(path)); }
    char b[1024]; const ssize_t n = read(fd, b, sizeof b); close(fd); std::string k(b, n > 0 ? (size_t) n : 0);
    while (!k.empty() && strchr(" \r\n\t", k.back())) k.pop_back();
    if (k.size() < 32 || k.size() > 512) throw Refusal("the key in " + printable(path) + " has to have 32 to 512 characters; delete the file to get a new one");
    for (unsigned char c : k) if (c <= 32 || c >= 127) throw Refusal("the key in " + printable(path) + " holds characters that cannot be sent");
    return k;
}

static std::vector<std::string> own_addresses() {
    std::vector<std::string> out; ifaddrs * l = nullptr; if (getifaddrs(&l)) return out;
    for (ifaddrs * i = l; i; i = i->ifa_next) if (i->ifa_addr && i->ifa_addr->sa_family == AF_INET && (i->ifa_flags & IFF_UP) && !(i->ifa_flags & IFF_LOOPBACK)) { char b[64]; inet_ntop(AF_INET, &((sockaddr_in *) i->ifa_addr)->sin_addr, b, sizeof b); out.push_back(b); }
    freeifaddrs(l); return out;
}

// ---- the server ----

// Whether the user named a batch size: with an option, in the config file or at the last start.
static bool batch_asked(const Config & c) { return c.integer("ubatch-size") && c.values.at("ubatch-size").origin.compare(0, 8, "built-in") != 0; }

static std::string expert_ram(const Config & c) { return c["expert-ram"].is_string() ? c.text("expert-ram") : c["expert-ram"].dump(); }
static std::vector<std::string> engine_command(const Config & c, int family) {
    const std::string program = engine_program();
    if (access(program.c_str(), X_OK)) throw Refusal("this build has no engine program (" + printable(program) + ")", UNSUPPORTED);
    std::vector<std::string> a = { program, "--model", c.text("model"), "--ctx-size", std::to_string(c.integer("ctx-size")), "--conversations", std::to_string(c.server["conversations"].get<int>()), "--ubatch-size", std::to_string(c.integer("ubatch-size")) };
    if (batch_asked(c)) a.push_back("--ubatch-exact"); // that size or no start
    if (c.has("table")) { a.push_back("--table"); a.push_back(c.text("table")); }
    if (!c.text("model-draft").empty() && c.integer("draft-max")) {
        const std::string f = c.text("model-draft"); const bool fits = f.size() > 4 && f.compare(f.size() - 4, 4, ".df2") == 0;
        if (!fits) throw Refusal("model-draft takes the drafter's .df2 file, not " + printable(f) + "; docs/drafting.md says how it is made");
        for (const std::string & x : { f, f.substr(0, f.size() - 4) + ".books" }) if (access(x.c_str(), R_OK)) throw Refusal("cannot read the drafter's file " + printable(x) + ". Without drafting: --draft-max 0");
        a.push_back("--model-draft"); a.push_back(c.text("model-draft")); a.push_back("--draft-max"); a.push_back(std::to_string(c.integer("draft-max"))); 
    }
    if (!c.text("two-stage").empty()) { // whether it belongs to this model file is for the engine to find out; it starts without it then
        if (access(c.text("two-stage").c_str(), R_OK)) throw Refusal("cannot read the output layer's small matrix " + printable(c.text("two-stage")) + ". Without it: --two-stage \"\"");
        a.push_back("--two-stage"); a.push_back(c.text("two-stage"));
    }
    if (c.flag("draft-text") && c.integer("draft-max")) { a.push_back("--draft-text"); if (family != MI_QWEN4) { a.push_back("--draft-max"); a.push_back(std::to_string(c.integer("draft-max"))); } } // Quasar's has a length of its own for these
    if (c.flag("draft-mtp") && c.integer("draft-max") && family != MI_QWEN4) { a.push_back("--draft-mtp"); if (!c.flag("draft-text")) { a.push_back("--draft-max"); a.push_back(std::to_string(c.integer("draft-max"))); } }
    if (c.integer("sessions")) { a.push_back("--sessions"); a.push_back(std::to_string(c.integer("sessions"))); }
    if (c.integer("threads")) { a.push_back("--load-threads"); a.push_back(std::to_string(c.integer("threads"))); }
    if (c.has("ssd-awake") && family == MI_QWEN4) { a.push_back("--ssd-awake"); a.push_back(c["ssd-awake"].is_string() ? c.text("ssd-awake") : c["ssd-awake"].dump()); }
    if (c.flag("compact")) a.push_back("--compact");
    for (const char * k : { "cache-type-k", "cache-type-v" }) if (c.has(k) && c.text(k) != "q8_0") { a.push_back(std::string("--") + k); a.push_back(c.text(k)); }
    if (c.has("cache-rotation") && c.text("cache-rotation") == "off") { a.push_back("--cache-rotation"); a.push_back("off"); }
    if (c.has("load-power-mode")) { a.push_back("--load-power-mode"); a.push_back(c.text("load-power-mode")); }
    if (c.has("expert-ram") && family == MI_STEPS) { a.push_back("--expert-ram"); a.push_back(expert_ram(c)); }
    if (c.has("ram-headroom")) { a.push_back("--ram-headroom"); a.push_back(c["ram-headroom"].dump()); }
    return a;
}

static std::string read_text(const std::string & path, size_t most) {
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK); struct stat st; std::string s;
    if (fd < 0 || fstat(fd, &st) || !S_ISREG(st.st_mode) || (size_t) st.st_size > most) { if (fd >= 0) close(fd); throw Refusal("cannot use the file " + printable(path)); }
    char b[65536]; ssize_t n; while ((n = read(fd, b, sizeof b)) > 0) s.append(b, (size_t) n);
    close(fd); if (s.empty() || s.find('\0') != std::string::npos) throw Refusal("the file " + printable(path) + " is empty or not a text"); return s;
}

static std::string engine_library(const std::string & engine, const std::vector<std::string> & have) {
    int p[2]; if (pipe2(p, O_CLOEXEC)) return {}; posix_spawn_file_actions_t fa; posix_spawn_file_actions_init(&fa); posix_spawn_file_actions_adddup2(&fa, p[1], 1); posix_spawn_file_actions_addopen(&fa, 2, "/dev/null", O_WRONLY, 0);
    char * const argv[] = { const_cast<char *>(engine.c_str()), const_cast<char *>("--npu"), nullptr }; pid_t pid = -1; const int rc = posix_spawn(&pid, engine.c_str(), &fa, nullptr, argv, environ); posix_spawn_file_actions_destroy(&fa); close(p[1]);
    std::string out; char b[1024]; struct pollfd w = { p[0], POLLIN, 0 }; const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!rc) { const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(end - std::chrono::steady_clock::now()).count(); if (left <= 0 || poll(&w, 1, (int) left) <= 0) { kill(pid, SIGKILL); break; } const ssize_t n = read(p[0], b, sizeof b); if (n <= 0 || out.size() > 8192) break; out.append(b, (size_t) n); }
    close(p[0]); if (!rc) while (waitpid(pid, nullptr, 0) < 0 && errno == EINTR) {}
    for (const auto & f : have) if (out.find("with " + f + "\n") != std::string::npos) return f;
    return {};
}
int run_server(Command mode, const std::vector<std::string> & args) {
    if (geteuid() == 0) throw Refusal("hexed does not run as root");
    signal(SIGPIPE, SIG_IGN); setvbuf(stdout, nullptr, _IOLBF, 0);
    FILE * const say = mode == HERE ? stderr : stdout; // in "here" the output belongs to Pi
    Config c = read_config(mode, args); if (c.typed.contains("model")) (void) read_model_file(c.text("model")); // a wrong name is told before anything is written
    if (link_to_path(say, c)) return OK;
    if (c.file.empty()) { const std::string p = default_config_path(); if (write_default_config(p, seed_of(c))) { fprintf(say, "wrote default settings to %s\n", printable(p).c_str()); c = read_config(mode, args); } }
    if (!c.has("model")) throw Refusal("no model to load.\n  Give one with -m FILE,\n  or set \"model\" in " + printable(c.file.empty() ? default_config_path() : c.file));
    Pi pi; if (mode == HERE) { pi = find_pi(c.text("tui")); check_pi_arguments(c.rest); if (c.harness.contains("args")) { std::vector<std::string> a; for (const auto & x : c.harness["args"]) a.push_back(x.get<std::string>()); check_pi_arguments(a); } }
    else if (!c.rest.empty()) throw Refusal("only \"hexed here\" takes options after --");
    if (!c.typed.contains("model") && !c.own.empty() && access(c.text("model").c_str(), R_OK)) throw Refusal("cannot open the model " + printable(c.text("model")) + ", which the settings " + printable(c.own) + " name.\n  Give another with -m FILE or --config NAME");
    c.values["model"].value = first_part(c.text("model"));
    const std::string model = c.text("model"), name = mode == HERE ? "here" : "everywhere"; const ModelFile m = read_model_file(model);
    static struct model_info mi; char err[4400]; if (mi_read(model.c_str(), &mi, err, sizeof err)) throw Refusal(printable(err, 1000));
    const bool general = mi.run != MI_QWEN4; fit_to_model(c, m, general ? MI_STEPS : MI_QWEN4); complete_sampling(c, m, model);
    if (general) ask_engine(mi, model, c.integer("ctx-size"), c.integer("ubatch-size"), c.has("expert-ram") ? expert_ram(c) : "auto"); // with the sizes it is to have
    if (!mi.run) throw Refusal("cannot run this model: " + printable(mi.why) + ". See: hexed describe " + printable(model), UNSUPPORTED);
    if (mode == HERE && c.integer("ctx-size") < 8192) throw Refusal("Pi needs a context of at least 8192 tokens, this is " + std::to_string(c.integer("ctx-size")));
    const std::vector<std::string> command = engine_command(c, mi.run); std::vector<std::string> without; if (!c.beside.empty()) { Config x = c; for (const auto & n : x.beside) x.values.erase(n); without = engine_command(x, mi.run); }
    if (c.flag("no-auth") && (c.has("api-key") || c.has("api-key-file"))) throw Refusal("--no-auth and a key contradict each other");
    const std::string host = c.text("host"); in_addr v4; const bool loopback = host == "localhost" || host == "::1" || (inet_pton(AF_INET, host.c_str(), &v4) == 1 && (ntohl(v4.s_addr) >> 24) == 127);

    // One server at a time.
    const std::string folder = run_folder(); const int lock = open((folder + "/lock").c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (lock < 0) throw Refusal("cannot open the lock file in " + printable(folder) + ": " + strerror(errno));
    if (flock(lock, LOCK_EX | LOCK_NB)) { const Running r = find_running(); throw Refusal("a server is already running (" + described(r.info) + ").\n  hexed status  to see what it does      hexed stop  to end it", ALREADY_RUNNING); }
    if (ftruncate(lock, 0)) throw Refusal("cannot write the lock file");

    std::string key; bool made = false; std::string key_file;
    if (mode == HERE) { unsigned char b[32]; if (getrandom(b, sizeof b, 0) != (ssize_t) sizeof b) throw Refusal("no random numbers for a key"); for (unsigned char x : b) { key += "0123456789abcdef"[x >> 4]; key += "0123456789abcdef"[x & 15]; } } // for this run only, never written down
    else if (!c.flag("no-auth")) {
        if (c.has("api-key")) { key = c.text("api-key"); if (key.size() < 16) throw Refusal("the API key has to have at least 16 characters"); for (unsigned char x : key) if (x <= 32 || x >= 127) throw Refusal("the API key holds characters that cannot be sent"); if (c.values.at("api-key").origin == "flag") c.notes.push_back("the key given with --api-key can be seen by other users of this computer; --api-key-file is safer"); }
        else { key_file = c.has("api-key-file") ? c.text("api-key-file") : folder_from("XDG_CONFIG_HOME", "~/.config") + "/hexed/api-key"; key = key_from_file(key_file, !c.has("api-key-file"), made); }
    }
    const std::string log_path = c.has("log-file") ? c.text("log-file") : folder_from("XDG_STATE_HOME", "~/.local/state") + "/hexed/hexed.log"; if (!c.has("log-file")) make_folder(log_path.substr(0, log_path.rfind('/')));
    Log log(log_path); log.terminal_to = say;

    // Signals are taken by one thread, which ends everything in order.
    sigset_t set, before; sigemptyset(&set); for (int s : { SIGINT, SIGTERM, SIGHUP }) sigaddset(&set, s);
    pthread_sigmask(SIG_BLOCK, &set, &before);
    HttpServer::Limits l; const auto limit = [&](const char * n) { return c.server[n].get<double>(); }; l.connections = (size_t) limit("connections"); l.body = (size_t) limit("max-request-mb") << 20; l.bodies = std::max<size_t>(64u << 20, l.body); l.request_seconds = (int) limit("request-seconds"); l.stall_seconds = (int) limit("stall-seconds");
    HttpServer http(l); const int port = http.listen(host, (int) c.integer("port"));
    char ve[300] = ""; const std::unique_ptr<he_vocab, void (*)(he_vocab *)> vocab(he_vocab_open(model.c_str(), ve, sizeof ve), he_vocab_close); if (!vocab) throw Refusal("cannot read the vocabulary of " + printable(model) + ": " + printable(ve));

    Service::Options so; so.command = command; so.without = without; so.env = c.env; so.queue = (size_t) limit("queue"); so.conversations = (size_t) limit("conversations"); so.forget_after = limit("conversation-timeout"); so.turn = limit("turn-minutes") * 60;
    { // the engine's library, only to name places in a crash report. With several in the folder the engine takes the one that fits the NPU and says which with --npu
        const std::string at = command[0].substr(0, command[0].rfind('/') + 1); std::vector<std::string> have; for (const char * v : { "81", "79", "73" }) for (const std::string & d : { std::string(), std::string("v") + v + "/" }) if (const std::string f = at + d + "libsc3session-v" + v + ".so"; access(f.c_str(), R_OK) == 0) have.push_back(f);
        if (have.size() == 1) so.library = have[0]; else if (have.size() > 1) so.library = engine_library(command[0], have);
    }
    if (const char * x = getenv("HEXED_JOURNAL")) so.journal = x; // for tests
    if (const char * x = getenv("HEXED_ENGINE_SILENCE")) so.silence = std::max(1.0, atof(x)); // for tests
    Service service(so, log); Api::Options ao; ao.key = key; ao.power = c.text("power-mode"); ao.host = host; ao.port = port; ao.loopback = loopback; ao.context = (uint32_t) c.integer("ctx-size"); ao.predict = (uint32_t) c.integer("predict"); ao.effort = c.text("reasoning-effort");
    ao.model_id = c.text("alias"); if (ao.model_id.empty()) { ao.model_id = model.substr(model.rfind('/') + 1); if (ao.model_id.size() > 5 && ao.model_id.compare(ao.model_id.size() - 5, 5, ".gguf") == 0) ao.model_id.resize(ao.model_id.size() - 5); }
    if (c.has("chat-template-kwargs")) ao.vars = c["chat-template-kwargs"].dump();
    if (c.has("chat-template-file")) ao.chat_template = read_text(c.text("chat-template-file"), 1 << 20);
    Sampling & s = ao.sampling; s.temp = c.number("temp", 1); s.top_p = c.number("top-p", 1); s.top_k = (int) c.integer("top-k"); s.min_p = c.number("min-p"); s.repeat_penalty = c.number("repeat-penalty", 1); s.repeat_last_n = (int) c.integer("repeat-last-n", 64); s.presence_penalty = c.number("presence-penalty"); if (c.has("seed")) { s.seed = (uint64_t) c.integer("seed"); ao.random_seed = false; }
    Api api(ao, vocab.get(), service, log); api.attach(http);
    const std::string info = json({ { "pid", getpid() }, { "mode", name }, { "model", ao.model_id }, { "host", host }, { "port", port }, { "since", (long long) time(nullptr) }, { "log", log_path } }).dump(-1, ' ', false, json::error_handler_t::replace);
    if (pwrite(lock, info.data(), info.size(), 0) != (ssize_t) info.size()) throw Refusal("cannot write the lock file");
    std::unique_ptr<Harness> harness;
    if (mode == HERE) {
        PiSetup p; p.plain = pi.kind == std::string(PI_PLAIN); const std::string own = p.plain ? "/pi-plain" : "/pi"; /* settings and chats of its own for each */ const char * x = getenv("XDG_DATA_HOME"); const std::string data = (x && *x == '/' ? std::string(x) : expand_home("~/.local/share")) + "/hexed"; p.chats = data + own + "/sessions";
        p.folder = c.flag("no-sandbox") ? data + own + "-no-sandbox" : deployed_folder().empty() ? data + own : deployed_folder() + "/configs" + own; /* what commands in the sandbox could write is never loaded outside of it */ p.url = "http://127.0.0.1:" + std::to_string(port) + "/v1"; p.model = ao.model_id; p.context = c.integer("ctx-size"); p.predict = c.integer("predict"); p.levels = mi.run == MI_QWEN4; p.effort = c.text("reasoning-effort"); p.port = port; p.run_folder = folder;
        harness = std::make_unique<Harness>(pi, p, key, c, [&log](const std::string & t) { log.line(t); });
    }
    http.listen_local(folder + "/control", [&](const std::string & q) -> std::string { if (q == "status") return api.status().dump(-1, ' ', false, json::error_handler_t::replace) + "\n"; if (q == "stop") { kill(getpid(), SIGTERM); return "ok\n"; } return "?\n"; });

    for (const auto & n : c.notes) fprintf(say, "note: %s\n", n.c_str());
    fprintf(say, "model %s, context %lld, prompt batches of %s%lld\n", printable(ao.model_id).c_str(), c.integer("ctx-size"), batch_asked(c) || !c.integer("ubatch-size") ? "" : "up to ", c.integer("ubatch-size"));
    if (!loopback) {
        fprintf(say, "WARNING: everyone who can reach this machine can reach this server, and the connection is not encrypted.\n");
        if (key.empty()) fprintf(say, "WARNING: no key is needed (--no-auth), so all of them can use the model.\n");
        const bool any = host == "0.0.0.0" || host == "::"; for (const auto & a : any ? own_addresses() : std::vector<std::string>{ host }) fprintf(say, "  http://%s:%d/v1\n", a.find(':') == std::string::npos ? a.c_str() : ("[" + a + "]").c_str(), port);
        fprintf(say, "  if other machines cannot connect: sudo firewall-cmd --add-port=%d/tcp\n", port);
    } else fprintf(say, "  http://%s:%d/v1\n", host == "::1" ? "[::1]" : host.c_str(), port);
    if (made) { if (isatty(1)) fprintf(say, "API key, shown only now: %s\n", key.c_str()); fprintf(say, "the API key is in %s\n", printable(key_file).c_str()); }
    fprintf(say, "loading the model ...\n");

    const auto t0 = Clock::now(); std::atomic<int> code{ OK }; std::atomic<bool> told{ false }; std::string reason; // written once by the engine's thread, read after it has ended
    service.on_state = [&] {
        const auto st = service.state();
        if (st == Service::READY) { char b[120]; const bool again = told.exchange(true); const std::string saved = again ? "" : remember_start(mode, c); snprintf(b, sizeof b, again ? "ready again" : "ready in %.1f s", std::chrono::duration<double>(Clock::now() - t0).count());
            const uint32_t n = service.batch(); const long long most = c.integer("ubatch-size"); std::string t = b; if (n && !again && n < most) t += ", prompt batches of " + std::to_string(n) + ": the largest that fit"; log.line(t, true); const std::string note = again ? "" : service.aside_note(); if (!note.empty()) log.line(note, true); if (!saved.empty()) log.line(saved, true); }
        if (st == Service::BROKEN) { reason = printable(service.trouble(), 1000); code = ENGINE_FAILED; kill(getpid(), SIGTERM); }
    };
    std::atomic<bool> ending{ false }; std::atomic<int> pi_code{ OK };
    std::thread ender([&] {
        int got = 0; do sigwait(&set, &got); while (got == SIGINT && harness && harness->running()); // Ctrl-C is Pi's then
        ending = true; if (code == OK && got == SIGINT) code = INTERRUPTED;
        if (harness) harness->end();
        service.stop(); http.stop();
    });
    // Shows how far loading is, then runs Pi. The server lives exactly as long as Pi.
    std::thread front([&] {
        const bool line = isatty(fileno(say)); bool drawn = false;
        while (!ending && service.state() == Service::LOADING) {
            if (line) { const json s2 = service.status(); const double t = std::chrono::duration<double>(Clock::now() - t0).count(); const uint32_t all = s2["live"].value("load_total", 0u); char part[32] = ""; if (all) snprintf(part, sizeof part, " %u %%", 100 * s2["live"].value("loaded", 0u) / all); fprintf(say, "\rloading%s   %.0f s   (Ctrl-C cancels) ", part, t); fflush(say); drawn = true; }
            usleep(250000);
        }
        if (drawn) { fprintf(say, "\r\x1b[K"); fflush(say); }
        if (!harness || ending || service.state() != Service::READY) return;
        if (const std::string t = harness->spare_memory(); !t.empty()) log.line(t, true);
        fprintf(say, "starting %s. %s\n", pi.version.c_str(), harness->limits().c_str()); fflush(say); mark_use(pi);
        log.quiet = true; try { pi_code = harness->run(); } catch (const Refusal & e) { pi_code = e.code; log.line(e.what()); }
        log.quiet = false; log.line("Pi ended with " + std::to_string(pi_code)); if (!ending) kill(getpid(), SIGTERM);
    });
    service.start(); http.run(); ender.join(); front.join();
    if (code == ENGINE_FAILED) fprintf(stderr, "hexed: %s\n  log: %s\n", reason.c_str(), printable(log_path).c_str());
    if (code == OK) code = pi_code.load();
    unlink((folder + "/control").c_str()); if (ftruncate(lock, 0)) {} // the file stays: removing it could let two servers hold two locks
    const json t = api.status()["totals"]; fprintf(say, "stopped. %llu requests, %llu tokens written.\n", (unsigned long long) t["requests"].get<uint64_t>(), (unsigned long long) t["answer_tokens"].get<uint64_t>());
    log.line("stopped"); pthread_sigmask(SIG_SETMASK, &before, nullptr); return code;
}

} // namespace hexed
