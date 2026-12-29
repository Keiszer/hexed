#include "sidebar.h"
#include "keys.h"
#include "own_pi.h"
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
#include <sys/file.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <termios.h>
#include <unistd.h>

namespace hexed {

static const std::string & tmux();
bool have_tmux() { return access(tmux().c_str(), X_OK) == 0; }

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
// A copy in hexed's own folder comes first, for systems whose /usr cannot be added to; if it does not run here (a library is missing), the installed one.
static const std::string & tmux() {
    static const std::string file = [] { const std::string own = deployed_folder() + "/lib/tmux"; return !deployed_folder().empty() && access(own.c_str(), X_OK) == 0 && quiet_run({ own, "-V" }) == 0 ? own : std::string("/usr/bin/tmux"); }();
    return file;
}

// Tells the panel inside Pi whether the sidebar has room. The folder of doors is what the sandbox sees.
static void tell_side(const std::string & f, bool room) { for (const std::string & d : { f, f.substr(0, f.rfind('/')) + "/doors" }) if (access(d.c_str(), W_OK) == 0) write_private(d + "/side", room ? "1" : "0"); }
// What a key or a new size of the window does to the two halves. size: the window has another size; toggle: Alt+S; shown: another key has opened the sidebar
static int fit_halves(const std::string & f, const std::string & what) {
    const int fd = open((f + "/fit.lock").c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600); if (fd < 0 || flock(fd, LOCK_EX)) return 1;
    const std::string outer = f + "/outer", hidden = f + "/hidden"; const auto tell = [&](std::vector<std::string> a) { a.insert(a.begin(), { tmux(), "-S", outer }); quiet_run(a); };
    int width = 0, side = 0, zoomed = 0; if (FILE * p = popen((quoted(tmux()) + " -S " + quoted(outer) + " display-message -p -t hexed:.1 '#{window_width} #{pane_width} #{window_zoomed_flag}' 2>/dev/null").c_str(), "re")) { const int n = fscanf(p, "%d %d %d", &width, &side, &zoomed); if (pclose(p) || n != 3) return 1; } else return 1;
    const bool narrow = width < 2 * SIDE_LEAST; tell_side(f, !narrow);
    if (what == "shown") unlink(hidden.c_str());
    if (narrow) { if (!zoomed) { tell({ "select-pane", "-t", "hexed:.0", ";", "resize-pane", "-Z", "-t", "hexed:.0" }); } if (what == "toggle") tell({ "send-keys", "-t", "hexed:.0", "M-s" }); return 0; }
    if (what == "toggle" && !zoomed) { write_private(hidden, ""); tell({ "select-pane", "-t", "hexed:.0", ";", "resize-pane", "-Z", "-t", "hexed:.0" }); return 0; }
    if (what == "toggle") unlink(hidden.c_str());
    if (zoomed && access(hidden.c_str(), F_OK) == 0) return 0;
    if (zoomed) { tell({ "resize-pane", "-Z", "-t", "hexed:.0" }); if (FILE * p = popen((quoted(tmux()) + " -S " + quoted(outer) + " display-message -p -t hexed:.1 '#{pane_width}' 2>/dev/null").c_str(), "re")) { if (fscanf(p, "%d", &side) != 1) side = 0; pclose(p); } }
    if (side < SIDE_LEAST) tell({ "resize-pane", "-t", "hexed:.1", "-x", std::to_string(SIDE_LEAST) });
    return 0;
}

After after_pi(int code, const std::function<bool()> & over, const std::string & place) {
    struct Line { char key; const char * text; }; std::vector<Line> lines = { { 'n', "New session" }, { 's', "Open a session ..." } }; if (!place.empty()) lines.push_back({ 'e', "Extensions ..." }); lines.push_back({ 'q', "Close the server" });
    const int n = (int) lines.size(); int at = 0; std::string note = "The model stays loaded."; char answer = 0;
    while (!answer) {
        Keys keys; if (!keys.ok()) return CLOSE;
        Keys::say("\x1b[0m\r\n\x1b[1mPi has ended" + (code ? " with code " + std::to_string(code) : std::string()) + ".\x1b[0m " + note + "\r\n\r\n\x1b[?25l"); bool drawn = false;
        while (!answer) {
            std::string o = drawn ? "\x1b[" + std::to_string(n + 1) + "A" : ""; for (int i = 0; i < n; i++) o += std::string("\r\x1b[K") + (i == at ? "\x1b[1;38;5;78m > " : "   ") + lines[(size_t) i].text + "\x1b[0m\x1b[38;5;242m  " + lines[(size_t) i].key + "\x1b[0m\r\n";
            Keys::say(o + "\r\x1b[K\x1b[38;5;242m up, down and Enter, or the letter\x1b[0m\r\n"); drawn = true;
            std::vector<std::string> pressed; while (pressed.empty()) pressed = keys.next(over);
            for (const std::string & k : pressed) {
                if (k == "up" || k == "k") at = (at + n - 1) % n; else if (k == "down" || k == "j") at = (at + 1) % n; else if (k == "enter") answer = lines[(size_t) at].key; else if (k == "end" || k == "\x03") answer = 'q';
                else if (k.size() == 1) for (const Line & l : lines) if (l.key == tolower((unsigned char) k[0])) answer = l.key; // Ctrl+D is no answer: it is what led here
                if (answer) break;
            }
        }
        // The menu goes when something else comes.
        Keys::say("\x1b[?25h"); if (answer != 'q') Keys::say("\x1b[" + std::to_string(n + 4) + "A\r\x1b[J");
        if (answer == 'e') { note = choose_at(place, over); answer = 0; at = 0; }
    }
    return answer == 'n' ? AGAIN : answer == 's' ? PICK : CLOSE;
}

std::vector<std::string> sidebar_command(const Sidebar & s) {
    char self[PATH_MAX]; const ssize_t n = readlink("/proc/self/exe", self, sizeof self - 1); if (n <= 0) throw Refusal("cannot find my own program"); self[n] = 0;
    if ((mkdir(s.folder.c_str(), 0700) && errno != EEXIST) || access(s.folder.c_str(), W_OK)) throw Refusal("cannot use the folder " + printable(s.folder));
    const std::string f = s.folder, outer = f + "/outer", inner = f + "/inner", me = quoted(self), in = "env -u TMUX " + quoted(tmux()) + " -S " + quoted(inner);
    for (const char * x : { "/outer", "/inner", "/code", "/over", "/hidden", "/again.args", "/pick.args", "/extensions" }) unlink((f + x).c_str());
    const bool narrow = s.columns < 2 * SIDE_LEAST; tell_side(f, !narrow); if (!s.again.empty()) { write_private(f + "/again.args", packed(s.again)); write_private(f + "/pick.args", packed(s.pick)); if (!s.place.empty()) write_private(f + "/extensions", s.place); }
    write_private(f + "/pi.args", packed(s.pi)); write_private(f + "/terminal.args", packed(s.terminal));
    // Both: the keys of tmux itself are switched off, so they reach Pi and the shell; the mouse works.
    const std::string both = "set -g prefix None\nunbind -a -T prefix\nset -g mouse on\nset -sg escape-time 10\nset -g extended-keys on\nset -g extended-keys-format csi-u\nset -g focus-events on\nset -g default-terminal tmux-256color\nset -ag terminal-features ',*:RGB'\nset -g destroy-unattached on\nset -g history-limit 20000\nset -g allow-passthrough off\nset -g set-titles off\n";
    write_private(f + "/inner.conf", both + "set -g status-position top\nset -g status-style 'bg=default,fg=colour245'\nset -g status-left ''\nset -g status-right '#[fg=colour240]alt+s hides'\nset -g window-status-separator ''\nset -g window-status-format ' #W '\nset -g window-status-current-format '#[fg=colour231,bg=colour24,bold] #W '\nset -g allow-rename off\nset -g automatic-rename off\nset -g base-index 1\n");
    // Alt+M shows the monitor, Alt+T goes to the terminal and back, Alt+S hides and shows the sidebar: Pi's half then fills the window. Too narrow a window has only Pi's.
    const std::string fit = "run-shell -b \"" + me + " --pane " + quoted(f) + " fit-", slim = "if -F '#{e|<:#{window_width}," + std::to_string(2 * SIDE_LEAST) + "}' ", open = "{ resize-pane -Z ; " + fit + "shown\" }";
    write_private(f + "/outer.conf", both + "set -g status off\nset -g pane-border-style 'fg=colour238'\nset -g pane-active-border-style 'fg=colour24'\n"
        "set-hook -g client-resized { " + fit + "size\" }\nbind -n M-s { " + fit + "toggle\" }\n"
        "bind -n M-m " + slim + "{ " + fit + "toggle\" } { if -F '#{window_zoomed_flag}' " + open + " ; run-shell -b \"" + in + " select-window -t :1\" }\n"
        // Alt+L: the monitor with its log open; again: the log closes. l toggles it in the monitor, L opens it.
        "bind -n M-l " + slim + "{ " + fit + "toggle\" } { if -F '#{window_zoomed_flag}' { resize-pane -Z ; " + fit + "shown\" ; run-shell -b \"" + in + " select-window -t :1 \\\\; send-keys -t :1 L\" } { run-shell -b \"" + in + " if-shell -F '##{==:##{window_index},1}' 'send-keys -t :1 l' 'select-window -t :1 ; send-keys -t :1 L'\" } }\n"
        "bind -n M-t " + slim + "{ display-message 'The terminal needs a window of " + std::to_string(2 * SIDE_LEAST) + " columns' } { if -F '#{&&:#{==:#{window_zoomed_flag},0},#{==:#{pane_at_left},0}}' 'select-pane -t :.0' { if -F '#{window_zoomed_flag}' " + open + " ; run-shell \"" + in + " select-window -t :2\" ; select-pane -t :.1 } }\n");
    const std::string pane = me + " --pane " + quoted(f) + " ";
    return { tmux(), "-S", outer, "-f", f + "/outer.conf", "new-session", "-s", "hexed", pane + "pi", ";", "split-window", "-h", "-l", std::to_string(std::max(SIDE_LEAST, s.columns * 34 / 100)), pane + "sidebar", ";", "select-pane", "-t", ":.0", ";", "if-shell", "-F", narrow ? "1" : "0", "resize-pane -Z" };
}

int sidebar_result(const std::string & folder) {
    for (const char * x : { "/outer", "/inner" }) if (access((folder + x).c_str(), F_OK) == 0) { quiet_run({ tmux(), "-S", folder + x, "kill-server" }); unlink((folder + x).c_str()); }
    std::ifstream f(folder + "/code"); int code = -1; f >> code; return code;
}

int run_pane(const std::vector<std::string> & args) {
    if (args.size() != 2 || args[0].empty()) throw Refusal("this option is only for hexed itself");
    const std::string f = args[0], name = args[1]; char self[PATH_MAX]; const ssize_t n = readlink("/proc/self/exe", self, sizeof self - 1); self[n > 0 ? n : 0] = 0;
    if (name.compare(0, 4, "fit-") == 0) return fit_halves(f, name.substr(4));
    if (name == "sidebar") {
        unsetenv("TMUX"); unsetenv("TMUX_PANE"); const std::string p = quoted(self) + " --pane " + quoted(f) + " ", me = quoted(self);
        execl(tmux().c_str(), "tmux", "-S", (f + "/inner").c_str(), "-f", (f + "/inner.conf").c_str(), "new-session", "-s", "side", "-n", "Monitor", (me + " monitor --in-sidebar " + quoted(f.substr(0, f.rfind('/')))).c_str(), ";", "new-window", "-d", "-n", "Terminal", (p + "terminal").c_str(), (char *) nullptr);
        return 127;
    }
    std::string all; std::vector<char *> argv; const auto load = [&](const std::string & what) {
        std::ifstream in(f + "/" + what + ".args", std::ios::binary); all.assign((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        argv.clear(); for (size_t i = 0; i < all.size(); i += strlen(&all[i]) + 1) argv.push_back(&all[i]); argv.push_back(nullptr); return argv.size() > 1; };
    if (!load(name == "pi" ? "pi" : "terminal")) return 126;
    for (;;) {
        const pid_t p = fork(); if (p == 0) { signal(SIGINT, SIG_DFL); signal(SIGQUIT, SIG_DFL); if (name != "pi") { unsetenv("TMUX"); unsetenv("TMUX_PANE"); } execv(argv[0], argv.data()); _exit(127); }
        signal(SIGINT, SIG_IGN); signal(SIGQUIT, SIG_IGN); int st = 0; while (waitpid(p, &st, 0) < 0 && errno == EINTR) {}
        if (name != "pi") { printf("\r\nThe shell has ended; here is a new one.\r\n"); fflush(stdout); usleep(700000); signal(SIGINT, SIG_DFL); signal(SIGQUIT, SIG_DFL); continue; }
        const int code = WIFSIGNALED(st) ? 128 + WTERMSIG(st) : WEXITSTATUS(st); if (WIFSIGNALED(st)) { const ssize_t k = write(1, TIDY, strlen(TIDY)); (void) k; }
        std::string place; { std::ifstream e(f + "/extensions", std::ios::binary); place.assign((std::istreambuf_iterator<char>(e)), std::istreambuf_iterator<char>()); }
        const After next = access((f + "/again.args").c_str(), F_OK) ? CLOSE : after_pi(code, [&] { return access((f + "/over").c_str(), F_OK) == 0; }, place);
        if (next != CLOSE && load(next == AGAIN ? "again" : "pick")) continue;
        write_private(f + "/code", std::to_string(code) + "\n");
        execl(tmux().c_str(), "tmux", "-S", (f + "/outer").c_str(), "kill-server", (char *) nullptr); return 127;
    }
}

// ---- the monitor ----

static std::string grouped(double x) { char b[40]; snprintf(b, sizeof b, "%.0f", x); std::string s = b; for (int i = (int) s.size() - 3; i > 0; i -= 3) s.insert((size_t) i, ","); return s; }
static std::string speed(double x) { if (!(x > 0)) return "--"; char b[40]; snprintf(b, sizeof b, x < 100 ? "%.1f tok/s" : "%.0f tok/s", x); return x < 100 ? b : grouped(x) + " tok/s"; }
static std::string bar(double part, int width) { std::string s; const int k = (int) std::lround(std::clamp(part, 0.0, 1.0) * width); for (int i = 0; i < width; i++) s += i < k ? "█" : "░"; return s; }
static const char * const GREEN = "\x1b[38;5;78m", * const AMBER = "\x1b[38;5;221m", * const FRAME = "\x1b[38;5;242m", * const PLAIN = "\x1b[0m";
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

// One value in a box of its own: large, with a remark below it and a graph of how it went, or with some lines of text instead.
// A value, one point a second. mean: its average over the past five seconds, whatever the size of the window: the large number of its box. past: the single seconds, for
// the graph. low, high: the least and largest of them during the current request, or the last one; sum, count: every second since the monitor began.
struct Series {
    std::deque<std::pair<std::chrono::steady_clock::time_point, double>> recent; std::deque<double> past; double low = -1, high = -1, sum = 0, count = 0;
    void add(std::chrono::steady_clock::time_point t, double v, bool on, bool busy) { // on: there is a value now. Without one the next begins anew
        if (on) { sum += v; count++; }
        if (on) recent.emplace_back(t, v); else recent.clear();
        while (!recent.empty() && std::chrono::duration<double>(t - recent.front().first).count() > 4.95) recent.pop_front(); // each stands for the second before it
        if (on && busy) { low = low < 0 ? v : std::min(low, v); high = std::max(high, v); }
        past.push_back(on ? v : 0); while (past.size() > 200) past.pop_front();
    }
    double mean() const { double s = 0; for (const auto & x : recent) s += x.second; return recent.empty() ? 0 : s / (double) recent.size(); }
    void request() { low = high = -1; } // a new one begins
};
struct Tile {
    std::string title, value, detail; const Series * over = nullptr; int digits = 0; const char * unit = ""; double times = 1, session = -1, top = 0; // session: the average the server itself knows // top: what fills the graph; 0: the largest value to be seen
    bool warn = false, hint = false; std::vector<std::string> text;
};
struct Sheet { std::string model, state; double progress = -1; std::vector<Tile> tiles; };
// The hint about the NPU's watts, until somebody hides it: then for good.
static std::string hint_file() { const char * x = getenv("XDG_STATE_HOME"); return (x && *x == '/' ? std::string(x) : expand_home("~/.local/state")) + "/hexed/no-npu-hint"; }
static void hide_hint() { const std::string f = hint_file(); std::error_code none; std::filesystem::create_directories(f.substr(0, f.rfind('/')), none); const int fd = open(f.c_str(), O_WRONLY | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600); if (fd >= 0) close(fd); }
struct Figures {
    bool hidden = access(hint_file().c_str(), F_OK) == 0;
    Power power; Series writing, reading, npu, load, battery, context, memory; std::chrono::steady_clock::time_point last, counted; double had = -1, rate = 0, asked = -1; // had: tokens of the answer at the last tick
    Sheet sheet(const json & r);
};
// A graph h lines high with eight steps in each line, one column for each second, the newest on the right: a wider window shows more of the past. Seconds in which nothing went on leave a thin line.
static std::vector<std::string> graph(const std::deque<double> & v, size_t w, size_t h, double top, const char * color) {
    static const char * steps[] = { " ", "▁", "▂", "▃", "▄", "▅", "▆", "▇", "█" }; const size_t n = std::min(v.size(), w), from = v.size() - n;
    if (top <= 0) for (size_t i = from; i < v.size(); i++) top = std::max(top, v[i]);
    std::vector<std::string> o; const int most = (int) h * 8;
    for (size_t line = 0; line < h; line++) {
        std::string l(w - n, ' '); const char * now = nullptr; const int below = (int) (h - 1 - line) * 8;
        for (size_t i = from; i < v.size(); i++) {
            const int full = v[i] > 0 && top > 0 ? std::clamp((int) std::lround(v[i] / top * most), 1, most) : 0, here = std::clamp(full - below, 0, 8); const bool idle = !full && line + 1 == h;
            const char * c = idle ? FRAME : color; if (c != now) { l += c; now = c; } l += idle ? steps[1] : steps[here];
        }
        o.push_back(l + PLAIN);
    }
    return o;
}
static size_t letters(const std::string & s) { size_t n = 0; for (unsigned char c : s) n += (c & 0xC0) != 0x80; return n; }
static std::string padded(const std::string & text, size_t w, const char * style = "") { const std::string v = fitted(printable(text, 400), w); return style + v + PLAIN + std::string(w - letters(v), ' '); }

// ---- boxes ----

// The upper edge with the title on the left and, if it fits, a remark on the right.
static std::string edge(const std::string & title, const std::string & remark, size_t width) {
    std::string o = std::string(FRAME) + "╭─ " + PLAIN + "\x1b[1m" + title + PLAIN + FRAME + " "; size_t used = 4 + letters(title); const bool both = !remark.empty() && used + letters(remark) + 6 <= width;
    const size_t line = width - used - 1 - (both ? letters(remark) + 3 : 0); for (size_t i = 0; i < line; i++) o += "─";
    return o + (both ? " " + remark + " ─" : "") + "╮" + PLAIN;
}
static std::string floor_of(size_t width) { std::string o = std::string(FRAME) + "╰"; for (size_t i = 0; i + 2 < width; i++) o += "─"; return o + "╯" + PLAIN; }
static std::string side_by(const std::string & inside) { return std::string(FRAME) + "│ " + PLAIN + inside + FRAME + " │" + PLAIN; }

// "min 38.1 max 51.0 avg 44.2": least and largest of the request, average of the session. If that is too long, without the decimals
static std::string span(const Tile & t, size_t w) {
    if (!t.over) return "";
    const Series & s = *t.over; const double all = t.session > 0 ? t.session : s.count > 0 ? s.sum / s.count * t.times : -1; std::string o;
    for (int digits = t.digits; digits >= 0; digits--) {
        char b[160]; o.clear(); if (s.low >= 0) { snprintf(b, sizeof b, "min %.*f%s max %.*f%s", digits, s.low * t.times, t.unit, digits, s.high * t.times, t.unit); o = b; }
        if (all >= 0) { snprintf(b, sizeof b, "%savg %.*f%s", o.empty() ? "" : " ", digits, all, t.unit); o += b; } if (letters(o) <= w) return o;
    }
    if (s.low >= 0 && all >= 0) { char b[160]; snprintf(b, sizeof b, "%.0f-%.0f avg %.0f", s.low * t.times, s.high * t.times, all); o = b; }
    return o;
}
// h: lines of the graph. The box is h + 5 lines high.
static std::vector<std::string> tile(const Tile & t, size_t width, size_t h) {
    const size_t w = width - 4; std::vector<std::string> in;
    if (!t.text.empty()) for (const auto & x : t.text) in.push_back(padded(x, w)); else { in.push_back(padded(t.value, w, "\x1b[1m")); in.push_back(padded(t.detail, w, "\x1b[2m")); if (t.over) in.push_back(padded(span(t, w), w, "\x1b[2m")); if (t.over) for (const auto & l : graph(t.over->past, w, h, t.top, t.warn ? AMBER : GREEN)) in.push_back(l); }
    in.resize(h + 3, std::string(w, ' ')); std::vector<std::string> o = { edge(t.title, "", width) }; for (const auto & l : in) o.push_back(side_by(l)); o.push_back(floor_of(width)); return o;
}

Sheet Figures::sheet(const json & r) {
    const auto t0 = std::chrono::steady_clock::now(); const bool tick = std::chrono::duration<double>(t0 - last).count() > 0.9; if (tick) { last = t0; power.look(); } // a redraw in between is no new point in time
    bool work = false; const auto add = [&](Series & h, double v, bool on = true) { if (tick) h.add(t0, v, on, work); };
    const auto text = [](const char * f, auto... x) { char b[120]; snprintf(b, sizeof b, f, x...); return std::string(b); };
    Sheet o; if (!r.value("running", false)) { o.state = "no server is running"; return o; }
    const json s = r["status"]; if (!s.is_object()) { o.state = "the server does not answer"; return o; }
    const json & l = s["live"], & a = s["last"], & t = s["totals"]; const std::string state = s.value("state", "?"), phase = l.value("phase", "?"); const bool reads = phase == "reading", writes = phase == "answering", busy = phase != "idle" && state == "ready";
    const double prompt = l.value("prompt_tokens", 0.0), read = l.value("read_tokens", 0.0), made = l.value("answer_tokens", 0.0), most = l.value("answer_limit", 0.0), now = l.value("tokens_per_second", 0.0), pace = l.value("read_tokens_per_second", 0.0), room = s.value("context", 0.0);
    double held = 0, idle = 1e18; for (const auto & c : s["conversations"]) if (c.value("idle_seconds", 0.0) < idle) { idle = c.value("idle_seconds", 0.0); held = c.value("tokens", 0.0); }
    double all = 0, free = 0; std::ifstream m("/proc/meminfo"); std::string k; double v; std::string rest; while (m >> k >> v) { std::getline(m, rest); if (k == "MemTotal:") all = v / 1048576; if (k == "MemAvailable:") free = v / 1048576; }
    const double used = busy ? prompt + made : held, share = l.value("npu_load", busy ? -1.0 : 0.0), full = all > 0 ? (all - free) / all : 0;
    work = busy; if (const double n = t.value("requests", 0.0); n != asked) { for (Series * h : { &writing, &reading, &npu, &load, &battery, &context, &memory }) h->request(); asked = n; }
    // writing: the tokens since the last tick. reading: the last batch, as the server timed it; the progress comes only once a batch
    if (tick) { const double past = std::chrono::duration<double>(t0 - counted).count(); rate = writes && had >= 0 && made >= had && past > 0 ? (made - had) / past : 0; const bool on = writes && had >= 0 && made >= had; had = writes ? made : -1; counted = t0; writing.add(t0, rate, on, true); }
    const double batch = l.value("read_tokens_per_second_now", 0.0); add(reading, batch, reads && batch > 0); add(npu, std::max(0.0, power.npu_watts)); add(load, share, share >= 0); add(battery, power.discharging ? power.watts : 0, power.discharging); add(context, room > 0 ? used / room : 0); add(memory, full);

    o.model = s.value("model", "?"); o.state = state == "ready" ? phase : state;
    if (state == "loading" && l.value("load_total", 0.0) > 0) { o.progress = l.value("loaded", 0.0) / l.value("load_total", 1.0); o.state += text(" %.0f %%", o.progress * 100); }
    else if (reads && prompt > 0) { o.progress = read / prompt; o.state = "reading " + grouped(read) + " of " + grouped(prompt); }
    else if (writes && most > 0) { o.progress = made / most; o.state = "answering " + grouped(made) + " of " + grouped(most); }

    const auto tile = [&](const char * title, const std::string & value, const std::string & detail, const Series * h, int digits = 0, const char * unit = "", double times = 1, double top = 0, bool warn = false) { Tile x; x.digits = digits; x.unit = unit; x.times = times; x.title = title; x.value = value; x.detail = detail; x.over = h; x.top = top; x.warn = warn; o.tiles.push_back(x); };
    tile("Writing", speed(writes ? (writing.recent.empty() ? now : writing.mean()) : a.value("answer_tokens_per_second", 0.0)), writes ? "now" : "last answer", &writing, 1); o.tiles.back().session = t.value("answer_tokens_per_second", 0.0);
    tile("Reading", speed(reads && batch > 0 && !reading.recent.empty() ? reading.mean() : busy ? pace : a.value("prompt_tokens_per_second", 0.0)), grouped(busy ? l.value("reused_tokens", 0.0) : a.value("reused_tokens", 0.0)) + " tokens reused", &reading); o.tiles.back().session = t.value("prompt_tokens_per_second", 0.0);
    tile("Context", grouped(used), "of " + grouped(room) + text(", %.0f %%", room > 0 ? used / room * 100 : 0.0), &context, 1, "%", 100, 1, room > 0 && used / room > 0.9);
    tile("NPU load", share < 0 ? "--" : text("%.0f %%", (load.recent.empty() ? share : load.mean()) * 100), "mode " + s.value("power_mode", std::string("?")), &load, 0, "%", 100, 1); // the time it works for hexed; the system has no counter for all programs
    if (power.npu_watts >= 0) tile("NPU power", text("%.1f W", npu.recent.empty() ? power.npu_watts : npu.mean()), "now", &npu, 1);
    else if (power.locked && !hidden) { Tile x; x.title = "NPU power"; x.hint = true; x.text = { "not allowed yet", "see docs/setup.md", "click or h hides" }; o.tiles.push_back(x); }
    tile("Memory", text("%.1f GiB", memory.recent.empty() ? all - free : memory.mean() * all), text("of %.1f, %.1f free", all, free), &memory, 1, "", all, 1, full > 0.93);
    if (power.percent >= 0) { const std::string part = text("%d %%", power.percent); if (power.discharging) tile("Battery", text("%.1f W", battery.recent.empty() ? power.watts : battery.mean()), part + " left", &battery, 1, "", 1, 0, power.percent <= 20); else tile("Battery", part, power.charging ? "charging " + text("%.1f W", power.watts) : "plugged in", nullptr); }
    const long long up = s.value("uptime_seconds", 0LL); Tile x; x.title = "Server"; x.text = { "running  " + text("%lld:%02lld:%02lld", up / 3600, up / 60 % 60, up % 60), "requests " + grouped(t.value("requests", 0.0)), "written  " + grouped(t.value("answer_tokens", 0.0)), "waiting  " + grouped(s.value("waiting", 0.0)) + " of " + grouped(s.value("queue", 0.0)) };
    if (t.value("failed", 0.0) + t.value("restarts", 0.0) > 0) x.text.insert(x.text.begin() + 1, "failed   " + grouped(t.value("failed", 0.0)) + ", restarts " + grouped(t.value("restarts", 0.0)));
    o.tiles.push_back(x); return o;
}

// ---- the log: always visible at the bottom, a few lines or as much as fits; it gets large by itself when an engine has stopped ----

struct LogView {
    std::string path; std::vector<std::string> lines; off_t size = -1; bool open = false; size_t back = 0; int row = 0, hint = 0, hint_end = 0, hint_left = 0, hint_right = 0; bool hide = false; double trouble = -1; // row: where the line to click is
    std::string live; double made = -1, pace = 0; std::chrono::steady_clock::time_point then; // the last line while hexed reads or writes: only on the screen, never in the file
    void follow(const json & r) {
        live.clear(); if (!r.contains("status") || !r["status"].is_object() || !r["status"].contains("live")) { made = -1; return; }
        const json & l = r["status"]["live"]; const std::string phase = l.value("phase", "?"); const auto now = std::chrono::steady_clock::now(); char b[80];
        if (phase == "reading") {
            made = -1; live = "reading: " + grouped(l.value("read_tokens", 0.0)) + " of " + grouped(l.value("prompt_tokens", 0.0)) + " tokens"; const double v = l.value("read_tokens_per_second", 0.0);
            if (v > 0) { snprintf(b, sizeof b, ", %.0f tokens/s", v); live += b; }
        } else if (phase == "answering") {
            const double n = l.value("answer_tokens", 0.0), past = std::chrono::duration<double>(now - then).count(), mean = l.value("tokens_per_second", 0.0);
            if (made < 0 || n < made) { made = n; then = now; pace = 0; } else if (past >= 0.9) { pace = (n - made) / past; made = n; then = now; } // a key or a click redraws in between: the speed stays that of a whole second
            live = "writing: " + grouped(n) + " tokens"; if (pace > 0) { snprintf(b, sizeof b, ", %.1f tokens/s", pace); live += b; } if (mean > 0) { snprintf(b, sizeof b, ", %.1f on average", mean); live += b; }
        } else made = -1;
    }
    void look(const json & r) {
        if (r.contains("log") && r["log"].is_string()) path = r["log"].get<std::string>();
        follow(r);
        if (r.contains("status") && r["status"].is_object()) { const json & t = r["status"]["totals"]; const double n = t.value("failed", 0.0) + t.value("restarts", 0.0); if (trouble >= 0 && n > trouble) { open = true; back = 0; } trouble = n; }
        if (path.empty()) return;
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK); struct stat st; if (fd < 0) return;
        if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size != size) {
            const off_t most = 128 * 1024, from = st.st_size > most ? st.st_size - most : 0; std::string s((size_t) (st.st_size - from), 0); const ssize_t n = pread(fd, &s[0], s.size(), from); s.resize(n > 0 ? (size_t) n : 0); if (from) s.erase(0, s.find('\n') + 1);
            size = st.st_size; lines.clear(); for (size_t a = 0, e; a < s.size(); a = e + 1) { e = std::min(s.find('\n', a), s.size()); lines.push_back(printable(s.substr(a, e - a), 2000)); }
        }
        close(fd);
    }
    // The last lines that fit, broken to the width, the date and the own address left out.
    std::vector<std::string> shown(size_t w, size_t height) {
        std::vector<std::string> all;
        for (std::string l : lines) {
            if (l.size() > 20 && l[4] == '-' && l[7] == '-' && l[10] == ' ') l.erase(0, 11);
            if (l.size() > 19 && l.compare(8, 11, " 127.0.0.1 ") == 0) l.erase(8, 10); // this computer itself needs no address
            static const char * bad[] = { "engine is gone", "engine stopped", "signal", "dsp: ", "engine: ", "failed", "too long" }; bool red = false; for (const char * b : bad) red |= l.find(b) != std::string::npos;
            for (bool first = true; !l.empty() || first; first = false) { std::string cutout = fitted(l, first ? w : w - 2); const size_t at = cutout.rfind(' '); if (cutout.size() < l.size() && l[cutout.size()] != ' ' && at != std::string::npos && at > cutout.size() / 2) cutout.resize(at + 1); // between words
                if (!first) while (!l.empty() && l[0] == ' ') { l.erase(0, 1); cutout = fitted(l, w - 2); }
                const std::string part = (first ? "" : "  ") + cutout; l.erase(0, part.size() - (first ? 0 : 2)); all.push_back(std::string(red ? "\x1b[31m" : "\x1b[2m") + part + PLAIN + std::string(w - letters(part), ' ')); if (part.empty()) break; }
        }
        if (!live.empty()) { const std::string part = fitted(live, w); all.push_back(part + std::string(w - letters(part), ' ')); }
        if (all.empty()) all.push_back("\x1b[2m" + fitted("nothing yet", w) + PLAIN + std::string(w - letters(fitted("nothing yet", w)), ' '));
        back = std::min(back, all.size() > height ? all.size() - height : 0); const size_t end = all.size() - back;
        std::vector<std::string> o(all.begin() + (std::ptrdiff_t) (end > height ? end - height : 0), all.begin() + (std::ptrdiff_t) end); while (o.size() < height) o.push_back(std::string(w, ' ')); return o;
    }
    // Keys and the mouse. true: the picture changes.
    bool take(const std::string & s) {
        bool did = false;
        for (size_t i = 0; i < s.size(); i++) {
            int b, x, y, n = 0; char end;
            if (s[i] == '\x1b' && sscanf(s.c_str() + i, "\x1b[<%d;%d;%d%c%n", &b, &x, &y, &end, &n) == 4 && n) { if (end == 'M' && b == 0 && y == row) { open = !open; back = 0; did = true; } else if (end == 'M' && b == 0 && hint && y >= hint && y <= hint_end && x >= hint_left && x <= hint_right) hide = did = true; else if (end == 'M' && (b == 64 || b == 65)) { back = b == 64 ? back + 3 : back > 3 ? back - 3 : 0; did = true; } i += (size_t) n - 1; }
            else if (s[i] == 'l') { open = !open; back = 0; did = true; } else if (s[i] == 'L') { open = did = true; back = 0; } else if (s[i] == 'h' && hint) hide = did = true;
        }
        return did;
    }
};

// The whole picture, line by line: the model and what it does, the tiles in as many columns as fit, the log at the bottom, the keys below it. The graphs take
// the height there is. If it is little, they get low first, then the log, then the last tiles go; a log made large takes the room of the last tiles.
static std::vector<std::string> picture(const Sheet & sheet, LogView & log, size_t width, size_t height, bool side) {
    std::vector<std::string> o; log.row = log.hint = 0; width = std::min<size_t>(width, 180); if (width < 20 || height < 4) return o;
    const size_t count = sheet.tiles.size(), columns = std::clamp<size_t>((width + 1) / 27, 1, std::max<size_t>(1, std::min<size_t>(4, count))), all = (count + columns - 1) / columns, top = side ? 0 : 1;
    size_t rows = 0, tall = 0, least = 0; bool track = true, found = false;
    const auto fits = [&](size_t r, size_t h, size_t lines, bool bar) { if (top + (bar ? 5 : 4) + r * (h + 5) + (lines ? lines + 2 : 0) + 1 > height) return false; rows = r; tall = h; least = lines; track = bar; return found = true; };
    if (log.open) for (size_t r = all; r >= 1 && !found; r--) for (size_t h = 8; h >= 2 && !found; h--) fits(r, h, 14, true);
    for (size_t lines : { 5, 3 }) for (size_t h = 8; h >= 2 && !found; h--) if (!log.open || lines == 3) fits(all, h, lines, true);
    for (size_t r = all; r >= 1 && !found; r--) for (size_t h : { 2, 1 }) if (!found) fits(r, h, 3, false);
    if (!found && !fits(0, 0, 3, false)) fits(0, 0, 0, false);

    if (!side) o.push_back(" \x1b[1mhexed" + std::string(PLAIN));
    const size_t w = width - 4; o.push_back(edge("Model", "", width));
    o.push_back(side_by("\x1b[2mmodel     " + std::string(PLAIN) + padded(sheet.model.empty() ? "--" : sheet.model, w - 10, "\x1b[1m"))); o.push_back(side_by("\x1b[2mstate     " + std::string(PLAIN) + padded(sheet.state, w - 10, "\x1b[1m")));
    if (track)
        o.push_back(side_by((sheet.progress >= 0 ? GREEN + bar(sheet.progress, (int) w) : FRAME + bar(0, (int) w)) + PLAIN));
    o.push_back(floor_of(width));
    for (size_t r = 0; r < rows; r++) {
        const size_t first = r * columns, n = std::min(columns, count - first), each = (width - (n - 1)) / n; std::vector<std::string> lines(tall + 5); size_t left = 1;
        for (size_t i = 0; i < n; i++) {
            const size_t wide = i + 1 == n ? width - left + 1 : each; const Tile & t = sheet.tiles[first + i]; const auto b = tile(t, wide, tall); for (size_t j = 0; j < lines.size(); j++) lines[j] += (i ? " " : "") + b[j];
            if (t.hint) { log.hint = (int) o.size() + 1; log.hint_end = log.hint + (int) tall + 4; log.hint_left = (int) left; log.hint_right = (int) (left + wide - 1); } left += wide + 1;
        }
        o.insert(o.end(), lines.begin(), lines.end());
    }
    if (least) {
        const size_t room = height - o.size() - 3, lines = log.open ? room : std::min<size_t>(room, 8); while (o.size() + lines + 3 < height) o.push_back("");
        log.row = (int) o.size() + 1; o.push_back(edge(log.open ? "▾ Log" : "▸ Log", log.open ? "click: smaller" : "click: larger", width)); for (const auto & l : log.shown(w, lines)) o.push_back(side_by(l)); o.push_back(floor_of(width));
    }
    if (o.size() < height) o.push_back("\x1b[2m " + fitted(side ? "alt+s hide   alt+l log   alt+t terminal" : "q quit   l log   the server goes on", width - 1) + PLAIN);
    if (o.size() > height) o.resize(height);
    return o;
}

static volatile sig_atomic_t monitor_over = 0, monitor_resized = 0;
int run_monitor(const std::vector<std::string> & args) {
    const bool side = args.size() == 2 && args[0] == "--in-sidebar", once = args.size() == 1 && args[0] == "--once"; if (!args.empty() && !side && !once) throw Refusal("monitor takes only --once");
    Figures figures; const std::string folder = side ? args[1] : "";
    if (once || !isatty(1)) { if (!figures.power.npu.empty()) usleep(300000); const Sheet x = figures.sheet(running_status(folder)); if (!x.model.empty()) printf("model     %s\n", printable(x.model, 400).c_str()); printf("state     %s\n", printable(x.state, 400).c_str()); for (const auto & t : x.tiles) { std::string n = t.title; for (char & c : n) c = (char) tolower(c); std::string v = t.value + (t.detail.empty() ? "" : " (" + t.detail + ")"); if (!t.text.empty()) { v.clear(); for (const auto & y : t.text) v += (v.empty() ? "" : ", ") + y; } printf("%-9s %s\n", n.c_str(), printable(v, 400).c_str()); } return OK; }
    termios before; const bool keys = !side && isatty(0) && tcgetattr(0, &before) == 0; if (keys) { termios t = before; t.c_iflag &= ~(tcflag_t) (IXON | IXOFF); t.c_lflag &= ~(tcflag_t) (ICANON | ECHO); tcsetattr(0, TCSANOW, &t); } else if (side) { termios t; if (tcgetattr(0, &t) == 0) { t.c_iflag &= ~(tcflag_t) (IXON | IXOFF); /* or Ctrl-S would stop the output, and with it the monitor, until Ctrl-Q */ t.c_lflag &= ~(tcflag_t) (ICANON | ECHO | ISIG); tcsetattr(0, TCSANOW, &t); } }
    for (int s : { SIGINT, SIGTERM, SIGHUP }) signal(s, [](int) { monitor_over = 1; });
    signal(SIGWINCH, [](int) { monitor_resized = 1; });
    fputs(side ? "\x1b[?25l" : "\x1b[?1049h\x1b[?25l", stdout); fputs("\x1b[?1000h\x1b[?1006h", stdout); LogView log; // clicks and the wheel
    while (!monitor_over) {
        winsize z = {}; ioctl(1, TIOCGWINSZ, &z); const size_t width = z.ws_col ? z.ws_col : 80, height = z.ws_row ? z.ws_row : 24; const json now = running_status(folder); const Sheet sheet = figures.sheet(now); log.look(now);
        std::string out = "\x1b[H"; bool first = true; for (const auto & l : picture(sheet, log, width, height, side)) { out += (first ? "" : "\r\n") + l + "\x1b[K"; first = false; }
        out += "\x1b[J"; fputs(out.c_str(), stdout); fflush(stdout); monitor_resized = 0;
        for (int i = 0; i < 10 && !monitor_over && !monitor_resized; i++) { pollfd p = { side || keys ? 0 : -1, POLLIN, 0 }; if (poll(&p, 1, 100) > 0) { char b[64]; const ssize_t k = read(0, b, sizeof b); if (k <= 0) { usleep(100000); if (side) monitor_over = 1; } else if (keys && b[0] != '\x1b' && (memchr(b, 'q', (size_t) k) || memchr(b, 3, (size_t) k))) monitor_over = 1; else if (log.take(std::string(b, (size_t) k))) { if (log.hide) { hide_hint(); figures.hidden = true; log.hide = false; } break; } } }
    }
    fputs("\x1b[?1006l\x1b[?1000l", stdout); fputs(side ? "\x1b[?25h" : "\x1b[?25h\x1b[?1049l", stdout); fflush(stdout); if (keys) tcsetattr(0, TCSANOW, &before);
    return OK;
}

} // namespace hexed
