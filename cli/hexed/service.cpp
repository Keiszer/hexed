#include "service.h"
#include <algorithm>
#include <cerrno>
#include <csignal>
#include <ctime>
#include <fcntl.h>
#include <poll.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

extern char ** environ;

#include <regex>
#include <sstream>

namespace hexed {

using Clock = std::chrono::steady_clock;
static double seconds(Clock::duration d) { return std::chrono::duration<double>(d).count(); }

Log::Log(const std::string & path) {
    if (path.empty()) return;
    file = open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK, 0600);
    struct stat st;
    if (file < 0 || fstat(file, &st) || !S_ISREG(st.st_mode)) { const int e = errno; if (file >= 0) close(file); throw Refusal("cannot write the log " + printable(path) + ": " + (file < 0 ? strerror(e) : "it is not a regular file")); }
}
Log::~Log() { if (file >= 0) close(file); }
void Log::line(const std::string & text, bool terminal) {
    char t[32]; const time_t s = time(nullptr); struct tm m; localtime_r(&s, &m); strftime(t, sizeof t, "%F %T ", &m);
    const std::string l = t + printable(text, 2000) + "\n"; const std::lock_guard<std::mutex> hold(lock);
    if (file >= 0) { const ssize_t n = write(file, l.data(), l.size()); (void) n; }
    if (terminal && !quiet) { fputs((l.substr(11)).c_str(), terminal_to); fflush(terminal_to); }
}

Service::Service(Options o, Log & l) : opt(std::move(o)), log(l), slots(std::max<size_t>(1, opt.conversations)) {}
Service::~Service() { stop(); }
void Service::start() { worker = std::thread([this] { work(); }); }

void Service::stop() {
    if (!worker.joinable()) return;
    { const std::lock_guard<std::mutex> hold(lock); ending = true; }
    changed.notify_all(); worker.join();
    if (reporter.joinable()) reporter.join();
}

Service::State Service::state() const { const std::lock_guard<std::mutex> hold(lock); return now; }
std::string Service::trouble() const { const std::lock_guard<std::mutex> hold(lock); return why; }
hx_ready Service::ready() const { const std::lock_guard<std::mutex> hold(lock); return info; }

void Service::set(State s, const std::string & reason) {
    { const std::lock_guard<std::mutex> hold(lock); now = s; why = reason; }
    if (on_state) on_state();
}

Service::Taken Service::add(std::unique_ptr<Job> job) {
    {
        const std::lock_guard<std::mutex> hold(lock);
        if (now != READY || ending) return NOT_READY;
        if (waiting.size() >= opt.queue + (live.running ? 0 : 1)) return FULL;
        waiting.push_back(std::move(job));
    }
    changed.notify_all(); return TAKEN;
}

// ---- the engine process ----

bool Service::launch() {
    int pair[2]; if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, pair)) { set(BROKEN, "cannot make a socket"); return false; }
    // Everything the child needs is prepared here: between fork and exec only a few calls are safe.
    std::vector<char *> argv; for (const auto & a : opt.command) argv.push_back(const_cast<char *>(a.c_str())); argv.push_back(nullptr);
    std::map<std::string, std::string> env;
    for (char ** e = environ; *e; e++) { const std::string s = *e; const size_t q = s.find('='); if (q != std::string::npos && s.compare(0, 14, "HEXED_API_KEY=")) env[s.substr(0, q)] = s.substr(q + 1); } // the engine has no use for the key
    for (const auto & [k, v] : opt.env) env[k] = v;
    env["HEXED_ENGINE_FD"] = "3"; std::vector<std::string> lines; for (const auto & [k, v] : env) lines.push_back(k + "=" + v);
    std::vector<char *> envp; for (auto & l : lines) envp.push_back(&l[0]); envp.push_back(nullptr);
    const int quiet = open("/dev/null", O_RDWR | O_CLOEXEC), out = log.fd() >= 0 ? log.fd() : quiet;
    const pid_t server = getpid(), child = fork();
    if (child == 0) {
        // If the server is killed, a hanging engine must not go on holding the DSP. This is tied to the thread that starts it, which lives as long as the engine.
        if (prctl(PR_SET_PDEATHSIG, SIGKILL) || getppid() != server) _exit(126);
        setpgid(0, 0); // Ctrl-C belongs to the server, which ends the engine in order
        signal(SIGINT, SIG_DFL); signal(SIGTERM, SIG_DFL); signal(SIGPIPE, SIG_DFL); sigset_t none; sigemptyset(&none); sigprocmask(SIG_SETMASK, &none, nullptr);
        if (dup2(quiet, 0) < 0 || dup2(out, 1) < 0 || dup2(out, 2) < 0) _exit(126);
        if (pair[1] == 3) { if (fcntl(3, F_SETFD, 0)) _exit(126); } else if (dup2(pair[1], 3) < 0) _exit(126);
        execve(argv[0], argv.data(), envp.data()); _exit(127);
    }
    close(pair[1]); if (quiet >= 0) close(quiet);
    if (child < 0) { close(pair[0]); set(BROKEN, "cannot start the engine"); return false; }
    fd = pair[0]; pid = child;
    { const std::lock_guard<std::mutex> hold(lock); live.phase = "loading"; live.loaded = live.load_total = 0; for (auto & s : slots) s = Slot(); }
    for (;;) {
        pollfd p = { fd, POLLIN, 0 };
        if (ending) return false;
        if (poll(&p, 1, 200) <= 0) continue;
        hx_head h; if (hx_read(fd, &h, sizeof h) || h.bytes > HX_MOST_BYTES) return true; // gone: counted by the caller
        std::string b(h.bytes, 0); if (h.bytes && hx_read(fd, &b[0], b.size())) return true;
        if (h.type == HX_FAILED && !opt.without.empty()) { log.line("starting without the files found beside the model: " + printable(b, 500), true); opt.command.swap(opt.without); opt.without.clear(); end_engine(false); return launch(); }
        if (h.type == HX_FAILED) { log.line("engine: " + b); set(BROKEN, b); return false; } // its own reason: trying again would not help
        if (h.type == HX_LOADING && b.size() == sizeof(hx_loading)) { hx_loading l; memcpy(&l, b.data(), sizeof l); const std::lock_guard<std::mutex> hold(lock); live.loaded = l.done; live.load_total = l.total; }
        if (h.type == HX_NOTE) log.line("note: " + printable(b, 500), true);
        if (h.type == HX_READY && b.size() == sizeof(hx_ready)) {
            hx_ready r; memcpy(&r, b.data(), sizeof r);
            if (r.version != HX_VERSION || !r.context || !r.slots) { set(BROKEN, "the engine program belongs to another version of hexed"); return false; }
            { const std::lock_guard<std::mutex> hold(lock); info = r; live.phase = "idle"; slots.assign(std::min<size_t>(std::max<size_t>(1, opt.conversations), r.slots), Slot()); }
            opt.without.clear(); log.line("engine ready: context " + std::to_string(r.context) + ", " + std::to_string(r.slots) + " conversations"); set(READY); return true;
        }
    }
}

void Service::end_engine(bool friendly) {
    if (pid < 0) return;
    if (friendly && fd >= 0) hx_send(fd, HX_QUIT, 0, nullptr, 0, nullptr, 0);
    if (fd >= 0) { close(fd); fd = -1; }
    // An engine whose DSP session has died may never end by itself.
    int status = 0; pid_t r = 0;
    for (int i = 0; i < (friendly ? 200 : 20) && (r = waitpid(pid, &status, WNOHANG)) == 0; i++) usleep(50000);
    if (r == 0) { log.line("the engine did not end by itself and is stopped"); kill(-pid, SIGKILL); kill(pid, SIGKILL); waitpid(pid, &status, 0); }
    else kill(-pid, SIGKILL); // what it may have left behind
    if (WIFSIGNALED(status)) log.line("the engine ended with signal " + std::to_string(WTERMSIG(status))); else log.line("the engine ended with code " + std::to_string(WEXITSTATUS(status)));
    pid = -1;
}

// ---- when an engine stops ----

// The output of a program, at most 1 MB and for at most a few seconds.
static std::string output_of(std::vector<std::string> args, double most) {
    int p[2]; if (pipe2(p, O_CLOEXEC)) return "";
    std::vector<char *> v; for (auto & a : args) v.push_back(&a[0]); v.push_back(nullptr); static char lang[] = "LC_ALL=C.UTF-8"; char * env[] = { lang, nullptr };
    const int none = open("/dev/null", O_RDWR | O_CLOEXEC); const pid_t c = fork(); if (c == 0) { dup2(none, 0); dup2(p[1], 1); dup2(none, 2); sigset_t m; sigemptyset(&m); sigprocmask(SIG_SETMASK, &m, nullptr); execve(v[0], v.data(), env); _exit(127); }
    close(p[1]); if (none >= 0) close(none); std::string s; const auto t = Clock::now(); if (c < 0) { close(p[0]); return ""; }
    while (s.size() < (1u << 20) && seconds(Clock::now() - t) < most) { pollfd q = { p[0], POLLIN, 0 }; if (poll(&q, 1, 100) <= 0) continue; char b[8192]; const ssize_t n = read(p[0], b, sizeof b); if (n <= 0) break; s.append(b, (size_t) n); }
    close(p[0]); kill(c, SIGKILL); waitpid(c, nullptr, 0); return s;
}
void Service::report(uint32_t prompt, uint32_t made) {
    if (reporter.joinable()) reporter.join();
    const time_t from = busy_from ? busy_from : time(nullptr) - 10; const std::string library = opt.library, journal = opt.journal;
    log.line(prompt ? "engine stopped during an answer: position " + std::to_string(prompt + made) + ", prompt " + std::to_string(prompt) + ", written " + std::to_string(made) : "engine stopped while it had nothing to do");
    reporter = std::thread([this, from, library, journal] {
        if (!library.empty()) { const std::string s = output_of({ "/usr/bin/sha256sum", library }, 5); if (s.size() > 64) log.line("engine library " + s.substr(0, 12)); }
        // The DSP's own account stands in the system's journal, a second or so later.
        for (int i = 0; i < 15 && !ending; i++) usleep(100000);
        std::string all = output_of({ journal, "-q", "--no-pager", "-o", "cat", "-n", "5000", "--since", "@" + std::to_string((long long) from) }, 5), l; int n = 0;
        static const std::regex own("crashed in thread|fault pc|bad va|\\bLR\\b.*0x|0x.*\\bLR\\b|fastrpc|cdsprpc", std::regex::icase); std::stringstream lines(all);
        while (std::getline(lines, l) && n < 40) if (l.size() < 2000 && std::regex_search(l, own)) { log.line("dsp: " + printable(l, 300)); n++; }
        if (!n) log.line("dsp: nothing in the system's journal");
    });
}

// ---- conversations ----
std::string Service::aside_note() {
    const std::lock_guard<std::mutex> hold(lock); if (opt.conversations < 2 || info.slots < 2 || !info.aside || info.aside > info.context) return "";
    const uint32_t n = (info.aside - 1) / 100 * 100; // the memory that is free changes all the time
    if (n < 1000) return "note: too little free memory to keep a second conversation; after switching, the other one is read again from its beginning";
    return "note: with the memory that is free now, a conversation of more than about " + std::to_string(n) + " tokens is not kept when you switch to another one; it is then read again from its beginning";
}

static size_t common(const std::vector<uint32_t> & a, const std::vector<uint32_t> & b) {
    return (size_t) (std::mismatch(a.begin(), a.begin() + (std::ptrdiff_t) std::min(a.size(), b.size()), b.begin()).first - a.begin());
}
// The slot whose conversation this request goes on with, or -1. It has to repeat the whole earlier prompt; its last few tokens open
// the answer and may be written differently later.
long Service::held_by(const Job & j) const {
    long best = -1; size_t most = 0;
    for (size_t i = 0; i < slots.size(); i++) {
        const Slot & s = slots[i]; if (!s.full || s.owner != j.owner) continue;
        const size_t c = common(s.tokens, j.prompt);
        if (c + 8 >= s.prompt && c > most) { best = (long) i; most = c; }
    }
    return best;
}

// The next request: the longest waiting one, but a conversation that is held goes first for as long as "turn" allows,
// because every change to one that is not held means reading it again.
std::unique_ptr<Job> Service::choose(size_t & slot) {
    auto pick = waiting.begin(); long at = held_by(**pick);
    if (at < 0 && seconds(Clock::now() - (*pick)->since) < opt.turn)
        for (auto i = waiting.begin(); i != waiting.end(); ++i) { const long h = held_by(**i); if (h >= 0) { pick = i; at = h; break; } }
    if (at < 0) { // a free slot, or the one that is quickest to read again
        at = 0;
        for (size_t i = 0; i < slots.size(); i++) if (slots[i].full ? slots[(size_t) at].full && slots[i].tokens.size() < slots[(size_t) at].tokens.size() : slots[(size_t) at].full) at = (long) i;
    }
    auto j = std::move(*pick); waiting.erase(pick); slot = (size_t) at; return j;
}

bool Service::answer(Job & j, size_t slot) {
    hx_generate g = {}; g.slot = (uint32_t) slot; g.tokens = (uint32_t) j.prompt.size(); g.most = j.most; g.temp = j.sampling.temp; g.top_p = j.sampling.top_p; g.min_p = j.sampling.min_p; g.repeat_penalty = j.sampling.repeat_penalty;
    g.presence_penalty = j.sampling.presence_penalty; g.top_k = j.sampling.top_k; g.repeat_last_n = j.sampling.repeat_last_n; g.seed = j.sampling.seed;
    const uint64_t id = ++number; hx_done d = {}; d.why = HX_ERROR; std::vector<uint32_t> made; bool cancel = false, over = false, whole = false; std::string failure;
    { const std::lock_guard<std::mutex> hold(lock); live.running = true; live.phase = "reading"; live.prompt = g.tokens; live.read = live.reused = live.made = 0; live.most = j.most; live.load = -1; live.pace = 0; live.slot = slot; live.since = Clock::now(); requests++; slots[slot] = Slot(); }
    busy_from = time(nullptr); auto heard = Clock::now(); bool gone = hx_send(fd, HX_GENERATE, id, &g, sizeof g, j.prompt.data(), j.prompt.size() * 4) != 0;
    while (!gone && !over) {
        if (!cancel && (ending || !j.wanted())) { cancel = true; if (hx_send(fd, HX_CANCEL, id, nullptr, 0, nullptr, 0)) { gone = true; break; } }
        if (seconds(Clock::now() - heard) > (cancel ? std::min(30.0, opt.silence) : opt.silence)) { log.line("the engine has said nothing for too long"); gone = true; break; }
        pollfd p = { fd, POLLIN, 0 }; if (poll(&p, 1, 100) <= 0) continue;
        hx_head h; if (hx_read(fd, &h, sizeof h) || h.bytes > HX_MOST_BYTES) { gone = true; break; }
        std::vector<uint32_t> w((h.bytes + 3) / 4); if (h.bytes && hx_read(fd, w.data(), h.bytes)) { gone = true; break; }
        heard = Clock::now(); if (h.request != id) continue; // left over from an earlier request
        if (h.type == HX_READING && h.bytes == sizeof(hx_reading)) { hx_reading r; memcpy(&r, w.data(), sizeof r); const std::lock_guard<std::mutex> hold(lock); const auto t = Clock::now(); const uint32_t before = std::max(live.read, r.reused); if (r.done > before) live.pace = (r.done - before) / std::max(1e-3, seconds(t - (live.read ? live.heard : live.since))); live.read = r.done; live.reused = r.reused; live.heard = t; }
        else if (h.type == HX_BUSY && h.bytes == sizeof(hx_busy)) { hx_busy b; memcpy(&b, w.data(), sizeof b); const std::lock_guard<std::mutex> hold(lock); if (b.span_us) live.load = std::min(1.0, (double) b.busy_us / b.span_us); }
        else if (h.type == HX_TOKENS && h.bytes % 4 == 0 && h.bytes) {
            { const std::lock_guard<std::mutex> hold(lock); if (!live.made) { live.phase = "answering"; live.first = Clock::now(); } live.made += (uint32_t) w.size(); }
            made.insert(made.end(), w.begin(), w.end());
            if (!cancel && !j.tokens(w.data(), w.size())) { cancel = whole = true; if (hx_send(fd, HX_CANCEL, id, nullptr, 0, nullptr, 0)) { gone = true; break; } }
        }
        else if (h.type == HX_DONE && h.bytes >= sizeof d) { memcpy(&d, w.data(), sizeof d); over = true; if (d.why == HX_ERROR) { log.line("engine: " + std::string((const char *) w.data() + sizeof d, h.bytes - sizeof d)); failure = "The engine could not answer this request."; } }
    }
    if (gone && !ending) report(g.tokens, (uint32_t) made.size());
    if (gone) { d.why = HX_ERROR; d.made = (uint32_t) made.size(); d.prompt = g.tokens; failure = "The engine stopped while answering. It is being started again."; }
    {
        const std::lock_guard<std::mutex> hold(lock);
        live.running = false; live.phase = "idle";
        if (d.why == HX_ERROR) failed++; else { if (d.why == HX_CANCELLED && !whole) cancelled++; prompt_tokens += d.prompt; reused_tokens += d.reused; answer_tokens += d.made; read_ms += d.read_ms; answer_ms += d.answer_ms; last = d; }
        // After an error nobody knows what the engine holds, so the slot counts as empty.
        if (d.why != HX_ERROR) { Slot & s = slots[slot]; s.tokens = j.prompt; s.prompt = j.prompt.size(); s.tokens.insert(s.tokens.end(), made.begin(), made.end()); s.owner = j.owner; s.used = Clock::now(); s.full = true; }
    }
    if (gone && !ending) set(LOADING); // before the client hears of it: it may ask /health at once
    j.done(d, failure);
    return !gone;
}

// ---- the thread that owns the engine ----

void Service::work() {
    prctl(PR_SET_NAME, "hexed-engine");
    const auto fail_all = [&](const std::string & text) { std::list<std::unique_ptr<Job>> l; { const std::lock_guard<std::mutex> hold(lock); l.swap(waiting); } for (auto & j : l) { hx_done d = {}; d.why = HX_ERROR; j->done(d, text); } };
    bool again = launch();
    while (again && !ending) {
        bool gone = false;
        if (state() != READY) gone = true;
        while (!gone && !ending) {
            std::unique_ptr<Job> j; size_t slot = 0; std::vector<uint32_t> forget; std::list<std::unique_ptr<Job>> left;
            {
                std::unique_lock<std::mutex> hold(lock);
                changed.wait_for(hold, std::chrono::milliseconds(500), [&] { return ending || !waiting.empty(); });
                if (ending) break;
                for (auto i = waiting.begin(); i != waiting.end();) if (!(*i)->wanted()) { left.push_back(std::move(*i)); i = waiting.erase(i); } else ++i;
                cancelled += left.size();
                // The conversation used last stays however long the pause; the other one is forgotten after a while.
                if (opt.forget_after > 0) { const auto newest = std::max_element(slots.begin(), slots.end(), [](const Slot & a, const Slot & b) { return (a.full ? a.used : Clock::time_point()) < (b.full ? b.used : Clock::time_point()); });
                    for (auto i = slots.begin(); i != slots.end(); ++i) if (i != newest && i->full && seconds(Clock::now() - i->used) > opt.forget_after) { *i = Slot(); forget.push_back((uint32_t) (i - slots.begin())); } }
                if (!waiting.empty()) j = choose(slot);
            }
            for (auto & x : left) { hx_done d = {}; d.why = HX_CANCELLED; x->done(d, ""); }
            for (uint32_t s : forget) { const hx_forget f = { s, 0 }; log.line("conversation " + std::to_string(s + 1) + " is forgotten after the pause"); if (hx_send(fd, HX_FORGET, 0, &f, sizeof f, nullptr, 0)) gone = true; }
            if (j) { if (!answer(*j, slot)) gone = true; continue; }
            // Idle: notice an engine that has ended. Late messages are read and thrown away.
            pollfd p = { fd, POLLIN, 0 }; char b[4096]; ssize_t n;
            if (poll(&p, 1, 0) > 0) { while ((n = recv(fd, b, sizeof b, MSG_DONTWAIT)) > 0) {} if (n == 0) { gone = true; busy_from = time(nullptr) - 5; if (!ending) report(0, 0); } }
        }
        if (ending || !gone) break;
        const auto t = Clock::now(); failures.push_back(t);
        failures.erase(std::remove_if(failures.begin(), failures.end(), [&](auto x) { return seconds(t - x) > 300; }), failures.end());
        const bool enough = failures.size() >= 3;
        log.line("the engine is gone", true); set(enough ? BROKEN : LOADING, enough ? "the engine has failed three times within five minutes. If starting hexed again does not help, restart the computer." : "");
        fail_all("The engine stopped. It is being started again."); end_engine(false);
        if (enough) { again = false; break; }
        { const std::lock_guard<std::mutex> hold(lock); restarts++; }
        log.line("starting the engine again", true); again = launch();
    }
    if (ending) set(STOPPED);
    fail_all("The server is ending."); end_engine(ending);
}

json Service::status() const {
    const std::lock_guard<std::mutex> hold(lock); const auto t = Clock::now(); const auto round1 = [](double x) { return (double) (long long) (x * 10 + 0.5) / 10; };
    json held = json::array();
    for (size_t i = 0; i < slots.size(); i++) if (slots[i].full) held.push_back({ { "tokens", slots[i].tokens.size() }, { "idle_seconds", (long long) seconds(t - slots[i].used) } });
    json l = { { "phase", live.phase } };
    if (live.running) { l["prompt_tokens"] = live.prompt; l["read_tokens"] = live.read; l["reused_tokens"] = live.reused; l["answer_tokens"] = live.made; l["answer_limit"] = live.most;
        // over all that was read so far, up to the last word from the engine: whole batches arrive at once, the last one alone would jump about
        if (live.read > live.reused) l["read_tokens_per_second"] = round1((live.read - live.reused) / std::max(1e-3, seconds(live.heard - live.since)));
        if (live.pace > 0) l["read_tokens_per_second_now"] = round1(live.pace); // the last batch alone
        l["seconds"] = round1(seconds(t - live.since)); if (live.made > 1) l["tokens_per_second"] = round1((live.made - 1) / std::max(1e-3, seconds(t - live.first))); }
    if (live.running && live.load >= 0) l["npu_load"] = (double) (int) (live.load * 1000 + 0.5) / 1000;
    if (now == LOADING && live.load_total) { l["loaded"] = live.loaded; l["load_total"] = live.load_total; }
    const auto speed = [&](double n, double ms) { return ms > 0 ? round1(n * 1000 / ms) : 0.0; };
    return { { "state", now == LOADING ? "loading" : now == READY ? "ready" : now == BROKEN ? "error" : "stopping" }, { "uptime_seconds", (long long) seconds(t - born) }, { "context", info.context }, { "live", l }, { "waiting", waiting.size() }, { "queue", opt.queue }, { "conversations", held },
        { "totals", { { "requests", requests }, { "cancelled", cancelled }, { "failed", failed }, { "restarts", restarts }, { "prompt_tokens", prompt_tokens }, { "reused_tokens", reused_tokens }, { "answer_tokens", answer_tokens }, { "prompt_tokens_per_second", speed((double) (prompt_tokens - reused_tokens), read_ms) }, { "answer_tokens_per_second", speed((double) answer_tokens, answer_ms) } } },
        { "last", { { "prompt_tokens", last.prompt }, { "reused_tokens", last.reused }, { "answer_tokens", last.made }, { "prompt_tokens_per_second", speed(last.prompt - last.reused, last.read_ms) }, { "answer_tokens_per_second", speed(last.made, last.answer_ms) } } } };
}

} // namespace hexed
