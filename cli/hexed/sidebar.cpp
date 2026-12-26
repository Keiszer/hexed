#include "sidebar.h"
#include "server.h"
#include "settings.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <csignal>
#include <cstring>
#include <filesystem>
#include <chrono>
#include <deque>
#include <fcntl.h>
#include <fstream>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <termios.h>
#include <unistd.h>

namespace hexed {

static const char * TMUX = "/usr/bin/tmux";
bool have_tmux() { return access(TMUX, X_OK) == 0; }

static void write_private(const std::string & path, const std::string & text) {
    unlink(path.c_str()); const int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
    const bool ok = fd >= 0 && write(fd, text.data(), text.size()) == (ssize_t) text.size(); if (fd >= 0) close(fd);
    if (!ok) throw Refusal("cannot write " + printable(path) + ": " + strerror(errno));
}
static std::string packed(const std::vector<std::string> & a) { std::string s; for (const auto & x : a) { s += x; s += '\0'; } return s; }
static std::string quoted(const std::string & s) { std::string o = "'"; for (char c : s) { if (c == '\'') o += "'\\''"; else o += c; } return o + "'"; }
static int quiet_run(const std::vector<std::string> & a) {
    std::vector<char *> v; for (const auto & x : a) v.push_back(const_cast<char *>(x.c_str())); v.push_back(nullptr);
    const pid_t p = fork(); if (p == 0) { const int n = open("/dev/null", O_RDWR); dup2(n, 0); dup2(n, 1); dup2(n, 2); sigset_t none; sigemptyset(&none); sigprocmask(SIG_SETMASK, &none, nullptr); execv(v[0], v.data()); _exit(127); }
    int st = 0; if (p > 0) waitpid(p, &st, 0); return st;
}

std::vector<std::string> sidebar_command(const Sidebar & s) {
    char self[PATH_MAX]; const ssize_t n = readlink("/proc/self/exe", self, sizeof self - 1); if (n <= 0) throw Refusal("cannot find my own program"); self[n] = 0;
    if ((mkdir(s.folder.c_str(), 0700) && errno != EEXIST) || access(s.folder.c_str(), W_OK)) throw Refusal("cannot use the folder " + printable(s.folder));
    const std::string f = s.folder, outer = f + "/outer", inner = f + "/inner", me = quoted(self), in = std::string("env -u TMUX ") + TMUX + " -S " + quoted(inner);
    for (const char * x : { "/outer", "/inner", "/code" }) unlink((f + x).c_str());
    write_private(f + "/pi.args", packed(s.pi)); write_private(f + "/terminal.args", packed(s.terminal));
    // Both: the keys of tmux itself are switched off, so they reach Pi and the shell; the mouse works.
    const std::string both = "set -g prefix None\nunbind -a -T prefix\nset -g mouse on\nset -sg escape-time 10\nset -g extended-keys on\nset -g extended-keys-format csi-u\nset -g focus-events on\nset -g default-terminal tmux-256color\nset -ag terminal-features ',*:RGB'\nset -g destroy-unattached on\nset -g history-limit 20000\nset -g allow-passthrough off\nset -g set-titles off\n";
    write_private(f + "/inner.conf", both + "set -g status-position top\nset -g status-style 'bg=default,fg=colour245'\nset -g status-left ''\nset -g status-right '#[fg=colour240]alt+s hides'\nset -g window-status-separator ''\nset -g window-status-format ' #W '\nset -g window-status-current-format '#[fg=colour231,bg=colour24,bold] #W '\nset -g allow-rename off\nset -g automatic-rename off\nset -g base-index 1\n");
    // Alt+M shows the monitor, Alt+T goes to the terminal and back, Alt+S hides and shows the sidebar: Pi's half then fills the window.
    write_private(f + "/outer.conf", both + "set -g status off\nset -g pane-border-style 'fg=colour238'\nset -g pane-active-border-style 'fg=colour24'\n"
        "bind -n M-s if -F '#{window_zoomed_flag}' 'resize-pane -Z' 'select-pane -t :.0 ; resize-pane -Z'\n"
        "bind -n M-m { if -F '#{window_zoomed_flag}' 'resize-pane -Z' ; run-shell -b \"" + in + " select-window -t :1\" }\n"
        // Alt+L: the monitor with its log open; again: the log closes. l toggles it in the monitor, L opens it.
        "bind -n M-l if -F '#{window_zoomed_flag}' { resize-pane -Z ; run-shell -b \"" + in + " select-window -t :1 \\\\; send-keys -t :1 L\" } { run-shell -b \"" + in + " if-shell -F '##{==:##{window_index},1}' 'send-keys -t :1 l' 'select-window -t :1 ; send-keys -t :1 L'\" }\n"
        "bind -n M-t if -F '#{&&:#{==:#{window_zoomed_flag},0},#{==:#{pane_at_left},0}}' 'select-pane -t :.0' { if -F '#{window_zoomed_flag}' 'resize-pane -Z' ; run-shell \"" + in + " select-window -t :2\" ; select-pane -t :.1 }\n");
    const std::string pane = me + " --pane " + quoted(f) + " ";
    return { TMUX, "-S", outer, "-f", f + "/outer.conf", "new-session", "-s", "hexed", pane + "pi", ";", "split-window", "-h", "-l", "34%", pane + "sidebar", ";", "select-pane", "-t", ":.0", ";", "if-shell", "-F", s.wide ? "0" : "1", "resize-pane -Z" };
}

int sidebar_result(const std::string & folder) {
    for (const char * x : { "/outer", "/inner" }) if (access((folder + x).c_str(), F_OK) == 0) { quiet_run({ TMUX, "-S", folder + x, "kill-server" }); unlink((folder + x).c_str()); }
    std::ifstream f(folder + "/code"); int code = -1; f >> code; return code;
}

int run_pane(const std::vector<std::string> & args) {
    if (args.size() != 2 || args[0].empty()) throw Refusal("this option is only for hexed itself");
    const std::string f = args[0], name = args[1]; char self[PATH_MAX]; const ssize_t n = readlink("/proc/self/exe", self, sizeof self - 1); self[n > 0 ? n : 0] = 0;
    if (name == "sidebar") {
        unsetenv("TMUX"); unsetenv("TMUX_PANE"); const std::string p = quoted(self) + " --pane " + quoted(f) + " ", me = quoted(self);
        execl(TMUX, TMUX, "-S", (f + "/inner").c_str(), "-f", (f + "/inner.conf").c_str(), "new-session", "-s", "side", "-n", "Monitor", (me + " monitor --in-sidebar " + quoted(f.substr(0, f.rfind('/')))).c_str(), ";", "new-window", "-d", "-n", "Terminal", (p + "terminal").c_str(), (char *) nullptr);
        return 127;
    }
    std::ifstream in(f + "/" + (name == "pi" ? "pi" : "terminal") + ".args", std::ios::binary); std::string all((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    std::vector<char *> argv; for (size_t i = 0; i < all.size(); i += strlen(&all[i]) + 1) argv.push_back(&all[i]); argv.push_back(nullptr); if (argv.size() < 2) return 126;
    for (;;) {
        const pid_t p = fork(); if (p == 0) { if (name != "pi") { unsetenv("TMUX"); unsetenv("TMUX_PANE"); } execv(argv[0], argv.data()); _exit(127); }
        signal(SIGINT, SIG_IGN); signal(SIGQUIT, SIG_IGN); int st = 0; while (waitpid(p, &st, 0) < 0 && errno == EINTR) {}
        if (name != "pi") { printf("\r\nThe shell has ended; here is a new one.\r\n"); fflush(stdout); usleep(700000); signal(SIGINT, SIG_DFL); signal(SIGQUIT, SIG_DFL); continue; }
        write_private(f + "/code", std::to_string(WIFSIGNALED(st) ? 128 + WTERMSIG(st) : WEXITSTATUS(st)) + "\n");
        execl(TMUX, TMUX, "-S", (f + "/outer").c_str(), "kill-server", (char *) nullptr); return 127;
    }
}

// ---- the monitor ----

static std::string grouped(double x) { char b[40]; snprintf(b, sizeof b, "%.0f", x); std::string s = b; for (int i = (int) s.size() - 3; i > 0; i -= 3) s.insert((size_t) i, ","); return s; }
static std::string speed(double x) { if (!(x > 0)) return "--"; char b[40]; snprintf(b, sizeof b, x < 100 ? "%.1f tok/s" : "%.0f tok/s", x); return x < 100 ? b : grouped(x) + " tok/s"; }
static std::string bar(double part, int width) { std::string s; const int k = (int) std::lround(std::clamp(part, 0.0, 1.0) * width); for (int i = 0; i < width; i++) s += i < k ? "█" : "░"; return s; }
static const char * const GREEN = "\x1b[38;5;78m", * const FRAME = "\x1b[38;5;242m", * const PLAIN = "\x1b[0m";
static std::string fitted(const std::string & s, size_t width) { std::string o; size_t n = 0; for (size_t i = 0; i < s.size(); i++) { if (((unsigned char) s[i] & 0xC0) != 0x80 && n++ == width) break; o += s[i]; } return o; }

// Watts of the battery and the NPU, from the kernel. What cannot be read is left out: other laptops lack these files, and the NPU's counter needs a right of its own.
struct Power {
    std::string root = getenv("HEXED_SYS") ? getenv("HEXED_SYS") : "/sys", battery, npu; // HEXED_SYS: for tests
    double watts = 0, joules = -1, range = 0, npu_watts = -1; int percent = -1; bool discharging = false, charging = false, locked = false; // locked: there is a counter, but no right to read it
    std::chrono::steady_clock::time_point when;
    static std::string text(const std::string & f) { std::ifstream i(f); std::string s; std::getline(i, s); return s; }
    static double number(const std::string & f) { const std::string s = text(f); char * e; const double v = strtod(s.c_str(), &e); return e == s.c_str() ? NAN : v; }
    Power() {
        std::error_code none;
        for (const auto & x : std::filesystem::directory_iterator(root + "/class/power_supply", none)) { const std::string p = x.path().string(); if (text(p + "/type") == "Battery" && text(p + "/scope") != "Device") battery = p; } // Device: that of a mouse
        for (const auto & x : std::filesystem::directory_iterator(root + "/class/powercap", none)) { const std::string p = x.path().string(); if (text(p + "/name") == "nsp") npu = p; }
        look();
    }
    void look() {
        const auto t = std::chrono::steady_clock::now(); percent = -1; discharging = charging = false;
        if (!battery.empty()) {
            const std::string s = text(battery + "/status"); const double c = number(battery + "/capacity"); discharging = s == "Discharging"; charging = s == "Charging"; if (c >= 0 && c <= 100) percent = (int) c;
            double w = number(battery + "/power_now") / 1e6; if (std::isnan(w)) w = number(battery + "/current_now") / 1e6 * number(battery + "/voltage_now") / 1e6; watts = std::isnan(w) ? 0 : std::fabs(w);
        }
        if (npu.empty()) return;
        const double e = number(npu + "/energy_uj") / 1e6; locked = access((npu + "/energy_uj").c_str(), F_OK) == 0 && access((npu + "/energy_uj").c_str(), R_OK) != 0; if (std::isnan(e)) { npu_watts = joules = -1; return; }
        if (joules < 0) { joules = e; when = t; range = number(npu + "/max_energy_range_uj") / 1e6; return; }
        const double past = std::chrono::duration<double>(t - when).count(); if (past < 0.2) return;
        double d = e - joules; if (d < 0) d += std::isnan(range) ? 0 : range; const double w = d / past; joules = e; when = t;
        if (w < 0 || w > 200) return; // no NPU of a laptop: the counter was set back
        npu_watts = w; // standing still is right: 0 W while the NPU is switched off (measured 2026-12-26: 5 W while writing)
    }
};

// Name, value, and on the right a bar: a part of a whole (0 to 1), or how a value went on over time.
struct Row { std::string name, value; double part = -1; const std::deque<double> * over = nullptr; bool hint = false; };
// The hint about the NPU's watts, until somebody hides it: then for good.
static std::string hint_file() { const char * x = getenv("XDG_STATE_HOME"); return (x && *x == '/' ? std::string(x) : expand_home("~/.local/state")) + "/hexed/no-npu-hint"; }
static void hide_hint() { const std::string f = hint_file(); std::error_code none; std::filesystem::create_directories(f.substr(0, f.rfind('/')), none); const int fd = open(f.c_str(), O_WRONLY | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600); if (fd >= 0) close(fd); }
struct Figures {
    bool hidden = access(hint_file().c_str(), F_OK) == 0;
    Power power; std::deque<double> writing, reading, npu, load, battery; std::chrono::steady_clock::time_point last;
    std::vector<Row> rows(const json & r);
};
static std::string history(const std::deque<double> & h, int w) {
    static const char * steps[] = { " ", "▁", "▂", "▃", "▄", "▅", "▆", "▇", "█" }; std::string o; const size_t n = std::min(h.size(), (size_t) w); double top = 1e-9; for (size_t i = h.size() - n; i < h.size(); i++) top = std::max(top, h[i]);
    for (size_t i = n; i < (size_t) w; i++) o += " ";
    for (size_t i = h.size() - n; i < h.size(); i++) o += h[i] > 0 ? steps[std::max(1, (int) std::lround(h[i] / top * 8))] : " ";
    return o;
}
static size_t letters(const std::string & s) { size_t n = 0; for (unsigned char c : s) n += (c & 0xC0) != 0x80; return n; }
// One line, exactly w wide: the value whole if it fits at all, the bar at the right edge. All bars are equally wide; where a long value leaves less, its bar gets
// shorter, then goes.
static std::string drawn(const Row & r, size_t w) {
    if (r.hint || r.name.empty()) { const std::string v = fitted(printable(r.value, 400), w); return "\x1b[2m" + v + PLAIN + std::string(w - letters(v), ' '); }
    std::string name = r.name; name.resize(10, ' '); if (w < 12) return std::string(w, ' ');
    const size_t room = w - 10; const std::string v = fitted(printable(r.value, 400), room), left = "\x1b[2m" + name + PLAIN + "\x1b[1m" + v + PLAIN; const size_t used = letters(v);
    const int usual = std::clamp((int) room - 19, 0, 40), b = std::min(usual, (int) room - (int) used - 1); if ((r.part < 0 && !r.over) || b < 4) return left + std::string(room - used, ' ');
    return left + std::string(room - used - (size_t) b, ' ') + GREEN + (r.over ? history(*r.over, b) : bar(r.part, b)) + PLAIN;
}

// ---- boxes ----

struct Box2 { const char * title; std::vector<Row> rows; };
// The figures by what they belong to. The later a box, the sooner it goes when there is no room.
static std::vector<Box2> boxed(const std::vector<Row> & rows) {
    static const std::vector<std::pair<const char *, std::vector<std::string>>> plan = { { "Model", { "model", "state", "failed" } }, { "Speed", { "writing", "reading" } }, { "Context", { "context", "reused" } }, { "System", { "NPU", "NPU load", "battery", "memory" } }, { "Server", { "waiting", "running", "requests", "written" } } };
    std::vector<Box2> o; for (const auto & x : plan) o.push_back({ x.first, {} });
    for (const Row & r : rows) { if (r.hint) { o[3].rows.push_back(r); continue; } if (r.name.empty()) { if (!r.value.empty()) o[0].rows.push_back(r); continue; } for (size_t i = 0; i < plan.size(); i++) if (std::count(plan[i].second.begin(), plan[i].second.end(), r.name)) o[i].rows.push_back(r); }
    o.erase(std::remove_if(o.begin(), o.end(), [](const Box2 & b) { return b.rows.empty(); }), o.end()); return o;
}
// The upper edge with the title on the left and, if it fits, a remark on the right.
static std::string edge(const std::string & title, const std::string & remark, size_t width) {
    std::string o = std::string(FRAME) + "╭─ " + PLAIN + "\x1b[1m" + title + PLAIN + FRAME + " "; size_t used = 4 + letters(title); const bool both = !remark.empty() && used + letters(remark) + 6 <= width;
    const size_t line = width - used - 1 - (both ? letters(remark) + 3 : 0); for (size_t i = 0; i < line; i++) o += "─";
    return o + (both ? " " + remark + " ─" : "") + "╮" + PLAIN;
}
static std::string floor_of(size_t width) { std::string o = std::string(FRAME) + "╰"; for (size_t i = 0; i + 2 < width; i++) o += "─"; return o + "╯" + PLAIN; }
static std::string side_by(const std::string & inside) { return std::string(FRAME) + "│ " + PLAIN + inside + FRAME + " │" + PLAIN; }

std::vector<Row> Figures::rows(const json & r) {
    const auto t0 = std::chrono::steady_clock::now(); const bool tick = std::chrono::duration<double>(t0 - last).count() > 0.9; if (tick) { last = t0; power.look(); } // a redraw in between is no new point in time
    const auto add = [&](std::deque<double> & h, double v) { if (!tick) return; h.push_back(v); while (h.size() > 60) h.pop_front(); };
    if (!r.value("running", false)) return { { "", "no server is running" } };
    const json s = r["status"]; if (!s.is_object()) return { { "", "the server does not answer" } };
    const json & l = s["live"], & a = s["last"], & t = s["totals"]; const std::string state = s.value("state", "?"), phase = l.value("phase", "?"); const bool reads = phase == "reading", writes = phase == "answering", busy = phase != "idle" && state == "ready";
    const double prompt = l.value("prompt_tokens", 0.0), read = l.value("read_tokens", 0.0), made = l.value("answer_tokens", 0.0), most = l.value("answer_limit", 0.0), now = l.value("tokens_per_second", 0.0), pace = l.value("read_tokens_per_second", 0.0), context = s.value("context", 0.0);
    double held = 0, idle = 1e18; for (const auto & c : s["conversations"]) if (c.value("idle_seconds", 0.0) < idle) { idle = c.value("idle_seconds", 0.0); held = c.value("tokens", 0.0); }
    const double used = busy ? prompt + made : held; add(writing, writes ? now : 0); add(reading, reads ? pace : 0); const double share = l.value("npu_load", busy ? -1.0 : 0.0); add(npu, std::max(0.0, power.npu_watts)); add(load, std::max(0.0, share)); add(battery, power.discharging ? power.watts : 0);
    char b[80]; std::vector<Row> o = { { "model", s.value("model", "?") } };
    if (state == "loading" && l.value("load_total", 0.0) > 0) o.push_back({ "state", state, l.value("loaded", 0.0) / l.value("load_total", 1.0) });
    else if (state != "ready") o.push_back({ "state", state });
    else if (reads && prompt > 0) o.push_back({ "state", "reading " + grouped(read) + " of " + grouped(prompt), read / prompt });
    else if (writes && most > 0) o.push_back({ "state", "answering " + grouped(made) + " of " + grouped(most), made / most });
    else o.push_back({ "state", phase });
    o.push_back({ "", "" }); o.push_back({ "writing", speed(writes ? now : a.value("answer_tokens_per_second", 0.0)), -1, &writing }); o.push_back({ "reading", speed(busy ? pace : a.value("prompt_tokens_per_second", 0.0)), -1, &reading });
    o.push_back({ "context", grouped(used) + " of " + grouped(context), context > 0 ? used / context : 0 }); o.push_back({ "reused", grouped(busy ? l.value("reused_tokens", 0.0) : a.value("reused_tokens", 0.0)) + " tokens" });
    o.push_back({ "", "" }); const std::string mode = s.value("power_mode", "?");
    if (power.npu_watts >= 0) { snprintf(b, sizeof b, ", %.1f W", power.npu_watts); o.push_back({ "NPU", mode + b, -1, &npu }); } else o.push_back({ "NPU", mode });
    if (share < 0) o.push_back({ "NPU load", "--", -1, &load }); else { snprintf(b, sizeof b, "%.0f%%", share * 100); o.push_back({ "NPU load", b, -1, &load }); } // the time it works for hexed; the system has no counter for all programs
    if (power.locked && !hidden) { o.push_back({ "", "NPU watts: docs/setup.md (click or h hides)" }); o.back().hint = true; }
    if (power.percent >= 0) { if (power.discharging) snprintf(b, sizeof b, "%.1f W, %d%%", power.watts, power.percent); else if (power.charging) snprintf(b, sizeof b, "charging %.1f W, %d%%", power.watts, power.percent); else snprintf(b, sizeof b, "plugged in, %d%%", power.percent); o.push_back({ "battery", b, -1, power.discharging ? &battery : nullptr }); }
    double all = 0, free = 0; std::ifstream m("/proc/meminfo"); std::string k; double v; std::string rest; while (m >> k >> v) { std::getline(m, rest); if (k == "MemTotal:") all = v / 1048576; if (k == "MemAvailable:") free = v / 1048576; }
    snprintf(b, sizeof b, "%.1f of %.1f GiB", all - free, all); o.push_back({ "memory", b, all > 0 ? (all - free) / all : 0 });
    o.push_back({ "", "" }); o.push_back({ "waiting", grouped(s.value("waiting", 0.0)) + " of " + grouped(s.value("queue", 0.0)) });
    const long long up = s.value("uptime_seconds", 0LL); snprintf(b, sizeof b, "%lld:%02lld:%02lld", up / 3600, up / 60 % 60, up % 60); o.push_back({ "running", b });
    o.push_back({ "requests", grouped(t.value("requests", 0.0)) }); o.push_back({ "written", grouped(t.value("answer_tokens", 0.0)) + " tokens" }); if (t.value("failed", 0.0) + t.value("restarts", 0.0) > 0) o.push_back({ "failed", grouped(t.value("failed", 0.0)) + ", restarts " + grouped(t.value("restarts", 0.0)) });
    return o;
}

// ---- the log: always visible at the bottom, a few lines or as much as fits; it gets large by itself when an engine has stopped ----

struct LogView {
    std::string path; std::vector<std::string> lines; off_t size = -1; bool open = false; size_t back = 0; int row = 0, hint = 0; bool hide = false; double trouble = -1; // row: where the line to click is
    void look(const json & r) {
        if (r.contains("log") && r["log"].is_string()) path = r["log"].get<std::string>();
        if (r.contains("status") && r["status"].is_object()) { const json & t = r["status"]["totals"]; const double n = t.value("failed", 0.0) + t.value("restarts", 0.0); if (trouble >= 0 && n > trouble) { open = true; back = 0; } trouble = n; }
        if (path.empty()) return;
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK); struct stat st; if (fd < 0) return;
        if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size != size) {
            const off_t most = 128 * 1024, from = st.st_size > most ? st.st_size - most : 0; std::string s((size_t) (st.st_size - from), 0); const ssize_t n = pread(fd, &s[0], s.size(), from); s.resize(n > 0 ? (size_t) n : 0); if (from) s.erase(0, s.find('\n') + 1);
            size = st.st_size; lines.clear(); for (size_t a = 0, e; a < s.size(); a = e + 1) { e = std::min(s.find('\n', a), s.size()); lines.push_back(printable(s.substr(a, e - a), 2000)); }
        }
        close(fd);
    }
    // The last lines that fit, broken to the width, the date left out.
    std::vector<std::string> shown(size_t w, size_t height) {
        std::vector<std::string> all;
        for (std::string l : lines) {
            if (l.size() > 20 && l[4] == '-' && l[7] == '-' && l[10] == ' ') l.erase(0, 11);
            static const char * bad[] = { "engine is gone", "engine stopped", "signal", "dsp: ", "engine: ", "failed", "too long" }; bool red = false; for (const char * b : bad) red |= l.find(b) != std::string::npos;
            for (bool first = true; !l.empty() || first; first = false) { std::string cutout = fitted(l, first ? w : w - 2); const size_t at = cutout.rfind(' '); if (cutout.size() < l.size() && l[cutout.size()] != ' ' && at != std::string::npos && at > cutout.size() / 2) cutout.resize(at + 1); // between words
                if (!first) while (!l.empty() && l[0] == ' ') { l.erase(0, 1); cutout = fitted(l, w - 2); }
                const std::string part = (first ? "" : "  ") + cutout; l.erase(0, part.size() - (first ? 0 : 2)); all.push_back(std::string(red ? "\x1b[31m" : "\x1b[2m") + part + PLAIN + std::string(w - letters(part), ' ')); if (part.empty()) break; }
        }
        if (all.empty()) all.push_back("\x1b[2m" + fitted("nothing yet", w) + PLAIN + std::string(w - letters(fitted("nothing yet", w)), ' '));
        back = std::min(back, all.size() > height ? all.size() - height : 0); const size_t end = all.size() - back;
        std::vector<std::string> o(all.begin() + (std::ptrdiff_t) (end > height ? end - height : 0), all.begin() + (std::ptrdiff_t) end); while (o.size() < height) o.push_back(std::string(w, ' ')); return o;
    }
    // Keys and the mouse. true: the picture changes.
    bool take(const std::string & s) {
        bool did = false;
        for (size_t i = 0; i < s.size(); i++) {
            int b, x, y, n = 0; char end;
            if (s[i] == '\x1b' && sscanf(s.c_str() + i, "\x1b[<%d;%d;%d%c%n", &b, &x, &y, &end, &n) == 4 && n) { if (end == 'M' && b == 0 && y == row) { open = !open; back = 0; did = true; } else if (end == 'M' && b == 0 && hint && y == hint) hide = did = true; else if (end == 'M' && (b == 64 || b == 65)) { back = b == 64 ? back + 3 : back > 3 ? back - 3 : 0; did = true; } i += (size_t) n - 1; }
            else if (s[i] == 'l') { open = !open; back = 0; did = true; } else if (s[i] == 'L') { open = did = true; back = 0; } else if (s[i] == 'h' && hint) hide = did = true;
        }
        return did;
    }
};

// The whole picture, line by line. The log sits at the bottom, the keys below it. If there is not room for everything, first the large log takes the boxes that
// matter least, then the space between the boxes goes, then the log gets smaller; what is left out last are the boxes themselves.
static std::vector<std::string> picture(const std::vector<Row> & rows, LogView & log, size_t width, size_t height, bool side) {
    std::vector<std::string> o; log.row = log.hint = 0; width = std::min<size_t>(width, 120); if (width < 20 || height < 4) return o;
    std::vector<Box2> boxes = boxed(rows); const size_t w = width - 4, top = side ? 0 : 1; size_t gap = 1, least = log.open ? 14 : 5;
    const auto need = [&] { size_t n = top + 1 + least + 2; for (const auto & b : boxes) n += b.rows.size() + 2 + gap; return n; };
    if (log.open) while (need() > height && boxes.size() > 3) boxes.pop_back();
    if (need() > height) gap = 0;
    while (need() > height && least > 3) least--;
    while (need() > height && boxes.size() > 1) boxes.pop_back();
    if (!side) o.push_back(" \x1b[1mhexed" + std::string(PLAIN));
    for (const auto & b : boxes) {
        o.push_back(edge(b.title, "", width)); for (const Row & r : b.rows) { if (r.hint) log.hint = (int) o.size() + 1; o.push_back(side_by(drawn(r, w))); }
        o.push_back(floor_of(width)); if (gap) o.push_back("");
    }
    if (o.size() + 4 > height) { while (o.size() > height) o.pop_back(); return o; }
    const size_t room = height - o.size() - 3, lines = log.open ? room : std::min<size_t>(room, 8); while (o.size() + lines + 3 < height) o.push_back("");
    log.row = (int) o.size() + 1; o.push_back(edge(log.open ? "▾ Log" : "▸ Log", log.open ? "click: smaller" : "click: larger", width)); for (const auto & l : log.shown(w, lines)) o.push_back(side_by(l)); o.push_back(floor_of(width));
    o.push_back("\x1b[2m " + fitted(side ? "alt+s hide   alt+l log   alt+t terminal" : "q quit   l log   the server goes on", width - 1) + PLAIN); return o;
}

static volatile sig_atomic_t monitor_over = 0, monitor_resized = 0;
int run_monitor(const std::vector<std::string> & args) {
    const bool side = args.size() == 2 && args[0] == "--in-sidebar", once = args.size() == 1 && args[0] == "--once"; if (!args.empty() && !side && !once) throw Refusal("monitor takes only --once");
    Figures figures; const std::string folder = side ? args[1] : "";
    if (once || !isatty(1)) { if (!figures.power.npu.empty()) usleep(300000); for (const auto & r : figures.rows(running_status(folder))) if (!r.value.empty() || !r.name.empty()) printf("%-9s %s\n", r.name.c_str(), printable(r.value, 400).c_str()); return OK; }
    termios before; const bool keys = !side && isatty(0) && tcgetattr(0, &before) == 0; if (keys) { termios t = before; t.c_iflag &= ~(tcflag_t) (IXON | IXOFF); t.c_lflag &= ~(tcflag_t) (ICANON | ECHO); tcsetattr(0, TCSANOW, &t); } else if (side) { termios t; if (tcgetattr(0, &t) == 0) { t.c_iflag &= ~(tcflag_t) (IXON | IXOFF); /* or Ctrl-S would stop the output, and with it the monitor, until Ctrl-Q */ t.c_lflag &= ~(tcflag_t) (ICANON | ECHO | ISIG); tcsetattr(0, TCSANOW, &t); } }
    for (int s : { SIGINT, SIGTERM, SIGHUP }) signal(s, [](int) { monitor_over = 1; });
    signal(SIGWINCH, [](int) { monitor_resized = 1; });
    fputs(side ? "\x1b[?25l" : "\x1b[?1049h\x1b[?25l", stdout); fputs("\x1b[?1000h\x1b[?1006h", stdout); LogView log; // clicks and the wheel
    while (!monitor_over) {
        winsize z = {}; ioctl(1, TIOCGWINSZ, &z); const size_t width = z.ws_col ? z.ws_col : 80, height = z.ws_row ? z.ws_row : 24; const json now = running_status(folder); const auto rows = figures.rows(now); log.look(now);
        std::string out = "\x1b[H"; bool first = true; for (const auto & l : picture(rows, log, width, height, side)) { out += (first ? "" : "\r\n") + l + "\x1b[K"; first = false; }
        out += "\x1b[J"; fputs(out.c_str(), stdout); fflush(stdout); monitor_resized = 0;
        for (int i = 0; i < 10 && !monitor_over && !monitor_resized; i++) { pollfd p = { side || keys ? 0 : -1, POLLIN, 0 }; if (poll(&p, 1, 100) > 0) { char b[64]; const ssize_t k = read(0, b, sizeof b); if (k <= 0) { usleep(100000); if (side) monitor_over = 1; } else if (keys && b[0] != '\x1b' && (memchr(b, 'q', (size_t) k) || memchr(b, 3, (size_t) k))) monitor_over = 1; else if (log.take(std::string(b, (size_t) k))) { if (log.hide) { hide_hint(); figures.hidden = true; log.hide = false; } break; } } }
    }
    fputs("\x1b[?1006l\x1b[?1000l", stdout); fputs(side ? "\x1b[?25h" : "\x1b[?25h\x1b[?1049l", stdout); fflush(stdout); if (keys) tcsetattr(0, TCSANOW, &before);
    return OK;
}

} // namespace hexed
