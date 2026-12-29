#include "own_pi.h"
#include "keys.h"
#include <algorithm>
#include <climits>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fnmatch.h>
#include <fstream>
#include <set>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace hexed {

void replace_file(const std::string & path, const std::string & text) {
    const std::string t = path + ".new"; unlink(t.c_str());
    const int fd = open(t.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
    bool ok = fd >= 0;
    for (size_t at = 0; ok && at < text.size();) { const ssize_t n = write(fd, text.data() + at, text.size() - at); if (n < 0) ok = false; else at += (size_t) n; }
    const int e = errno; if (fd >= 0) close(fd);
    if (!ok || rename(t.c_str(), path.c_str())) { const int why = ok ? errno : e; unlink(t.c_str()); throw Refusal("cannot write " + printable(path) + ": " + strerror(why)); }
}

std::string real(const std::string & p) { char b[PATH_MAX]; const std::string x = expand_home(p); if (!realpath(x.c_str(), b)) throw Refusal("the sandbox cannot use " + printable(x) + ": " + strerror(errno)); return b; }
bool inside(const std::string & p, const std::string & folder) { return p == folder || folder == "/" || p.compare(0, folder.size() + 1, folder + "/") == 0; }

static bool there(const std::string & p) { return access(p.c_str(), R_OK) == 0; }
static bool loads(const std::string & folder) { // as Pi: a folder with an index file, or with a package.json that names extensions
    if (there(folder + "/index.ts") || there(folder + "/index.js")) return true;
    std::ifstream i(folder + "/package.json"); const json j = json::parse(i, nullptr, false); return j.is_object() && j.contains("pi") && j["pi"].is_object() && j["pi"].contains("extensions");
}
static std::string skip_path() { return state_file("extensions.json"); }
static std::set<std::string> skipped(const std::string & path) {
    std::set<std::string> o; std::ifstream i(path); const json j = i ? json::parse(i, nullptr, false, true) : json::object();
    if (j.is_object() && j.contains("skip") && j["skip"].is_array()) for (const json & e : j["skip"]) if (e.is_string()) o.insert(e.get<std::string>());
    return o;
}
size_t OwnExtensions::count() const { return (size_t) std::count_if(items.begin(), items.end(), [](const Item & i) { return i.on; }); }

OwnExtensions own_extensions() {
    OwnExtensions o; const char * x = getenv("PI_CODING_AGENT_DIR"); const std::string wish = x && *x == '/' ? std::string(x) : expand_home("~/.pi/agent"); if (!there(wish)) return o;
    const std::string agent = real(wish), home = real("~"); std::error_code none;
    std::ifstream i(agent + "/settings.json"); json s = i ? json::parse(i, nullptr, false, true) : json::object(); if (!s.is_object()) { o.left_out.push_back("all: " + printable(agent) + "/settings.json cannot be read"); return o; }
    const auto show = [&](const std::string & p) { // to the sandbox; never a folder with everything in it. What a link leads to belongs to it
        const std::string to = real(p); for (const std::string & f : { p, to }) if (inside(home, f) || inside(agent, f)) return false;
        for (const std::string & f : { p, to }) if (std::none_of(o.read.begin(), o.read.end(), [&](const std::string & r) { return inside(f, r); })) o.read.push_back(f);
        return true; };
    const auto full = [&](std::string p) { if (p.compare(0, 2, "~/") == 0) p = home + p.substr(1); else if (p.empty() || p[0] != '/') p = agent + "/" + p; p = std::filesystem::path(p).lexically_normal().string(); while (p.size() > 1 && p.back() == '/') p.pop_back(); return p; };
    const auto usable = [](const std::string & n) { return !n.empty() && ("/" + n + "/").find("/../") == std::string::npos; };

    if (s.contains("packages") && s["packages"].is_array()) for (const json & e : s["packages"]) {
        std::string from = e.is_string() ? e.get<std::string>() : e.is_object() && e.contains("source") && e["source"].is_string() ? e["source"].get<std::string>() : ""; if (from.empty()) continue;
        std::string at, seen, id = from, name;
        if (from.compare(0, 4, "npm:") == 0) { std::string n = from.substr(4); n = n.substr(0, n.find('@', 1)); if (usable(n)) { seen = agent + "/npm/node_modules"; at = seen + "/" + n; id = "npm:" + n; name = n; } } // all of them: packages find their libraries beside them
        else if (const size_t p = from.find("://"); p != std::string::npos || from.compare(0, 4, "git:") == 0) {
            std::string n = p != std::string::npos ? from.substr(p + 3) : from.substr(4); if (const size_t a = n.find('@'); a != std::string::npos && a < n.find('/')) n.erase(0, a + 1); // git@host:user/repo
            if (const size_t c = n.find(':'); c != std::string::npos && c < n.find('/')) n[c] = '/';
            n = n.substr(0, n.find_first_of("@#")); if (n.size() > 4 && n.compare(n.size() - 4, 4, ".git") == 0) n.resize(n.size() - 4); if (usable(n)) { at = seen = agent + "/git/" + n; id = "git:" + n; name = n; }
        } else { at = seen = id = full(from); name = at.substr(at.rfind('/') + 1); }
        if (at.empty() || !there(at) || !show(seen) || (!inside(at, seen) && !show(at)) || (std::filesystem::is_symlink(at, none) && !show(at))) { o.left_out.push_back(printable(from, 80)); continue; }
        json c = e; if (e.is_object()) c["source"] = at; else c = at;
        if (std::none_of(o.items.begin(), o.items.end(), [&](const OwnExtensions::Item & y) { return y.id == id; })) o.items.push_back({ id, name, true, true, c });
    }
    // Single files: those in the folder "extensions", unless switched off with "-path" or "!pattern", and those named in the settings.
    std::vector<std::string> off, on, never; const json l = s.contains("extensions") && s["extensions"].is_array() ? s["extensions"] : json::array();
    const auto add = [&](const std::string & p, const std::string & seen) { if (std::any_of(o.items.begin(), o.items.end(), [&](const OwnExtensions::Item & y) { return y.id == p; })) return; if (show(seen) && (!std::filesystem::is_symlink(p, none) || show(p))) o.items.push_back({ p, p.substr(p.rfind('/') + 1), false, true, p }); else o.left_out.push_back(printable(p, 80)); };
    for (const json & e : l) if (e.is_string()) { const std::string t = e; if (t[0] == '!') off.push_back(t.substr(1)); else if (t[0] == '+') on.push_back(full(t.substr(1))); else if (t[0] == '-') { if (t.compare(1, 8, "builtin:") == 0) o.always.push_back(t); else never.push_back(full(t.substr(1))); } }
    const auto wanted = [&](const std::string & p) { // p: the file, or the folder of one
        const auto named = [&](const std::vector<std::string> & v) { return std::any_of(v.begin(), v.end(), [&](const std::string & y) { return y == p || (inside(y, p) && y.substr(0, y.rfind('/')) == p); }); };
        bool yes = std::none_of(off.begin(), off.end(), [&](const std::string & y) { for (const std::string & t : { p, p.substr(agent.size() + 1), p.substr(p.rfind('/') + 1) }) if (fnmatch(y.c_str(), t.c_str(), FNM_PATHNAME) == 0) return true; return false; });
        if (named(on)) yes = true;
        return yes && !named(never); };
    std::vector<std::string> found; const std::string folder = agent + "/extensions"; for (const auto & y : std::filesystem::directory_iterator(folder, none)) found.push_back(y.path().string());
    std::sort(found.begin(), found.end());
    for (const std::string & p : found) { const std::string n = p.substr(p.rfind('/') + 1); struct stat st; if (n[0] == '.' || n == "node_modules" || stat(p.c_str(), &st)) continue; const bool script = n.size() > 3 && (n.compare(n.size() - 3, 3, ".ts") == 0 || n.compare(n.size() - 3, 3, ".js") == 0);
        if ((S_ISREG(st.st_mode) ? script : S_ISDIR(st.st_mode) && loads(p)) && wanted(p)) add(p, folder); }
    for (const json & e : l) if (e.is_string()) { const std::string t = e; if (t.empty() || strchr("!+-", t[0])) continue; if (t.compare(0, 8, "builtin:") == 0) { o.always.push_back(t); continue; } const std::string p = full(t); if (there(p) && t.find_first_of("*?") == std::string::npos) add(p, inside(p, folder) ? folder : p); else o.left_out.push_back(printable(t, 80)); }
    const auto off_here = skipped(skip_path()); for (auto & y : o.items) y.on = !off_here.count(y.id);
    return o;
}

void save_skipped(const OwnExtensions & own, const std::string & path) {
    std::set<std::string> off = skipped(path); // with those that are not installed at the moment
    for (const auto & y : own.items) if (y.on) off.erase(y.id); else off.insert(y.id);
    for (size_t i = 1; (i = path.find('/', i)) != std::string::npos; i++) mkdir(path.substr(0, i).c_str(), 0700);
    replace_file(path, json({ { "skip", off } }).dump(2, ' ', false, json::error_handler_t::replace) + "\n");
}

json read_pi_settings(const std::string & path) {
    json j = json::object(); struct stat st; // a link in this place would carry a file of the user's into the sandbox
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK); if (fd < 0 && errno != ENOENT) throw Refusal("cannot read Pi's settings in " + printable(path) + "; delete that file");
    if (fd >= 0) { std::string t; char b[4096]; ssize_t n; const bool file = fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_nlink == 1 && st.st_size < 1 << 20; while (file && (n = read(fd, b, sizeof b)) > 0) t.append(b, (size_t) n); close(fd); if (!file) throw Refusal("Pi's settings in " + printable(path) + " are not a regular file; delete it"); j = t.empty() ? json::object() : json::parse(t, nullptr, false, true); if (!j.is_object()) throw Refusal("cannot read Pi's settings in " + printable(path) + "; repair or delete that file"); }
    return j;
}
void merge_extensions(json & j, const OwnExtensions & own) {
    json packages = json::array(), files = own.always; for (const auto & y : own.items) if (y.on) (y.package ? packages : files).push_back(y.entry);
    // What hexed added is listed, so that it goes when it is gone from the user's own Pi.
    const json last = j.contains("hexedAdded") && j["hexedAdded"].is_array() ? j["hexedAdded"] : json::array(); json added = json::array(); const auto name = [](const json & e) { return e.is_object() && e.contains("source") ? e["source"] : e; };
    for (const auto & [k, v] : { std::pair<const char *, const json &>("packages", packages), std::pair<const char *, const json &>("extensions", files) }) {
        json l = json::array(); if (j.contains(k) && j[k].is_array()) for (const json & e : j[k]) if (std::find(last.begin(), last.end(), name(e)) == last.end()) l.push_back(e);
        for (const json & e : v) if (std::none_of(l.begin(), l.end(), [&](const json & y) { return name(y) == name(e); })) { l.push_back(e); added.push_back(name(e)); }
        if (l.empty()) j.erase(k); else j[k] = l;
    }
    if (added.empty()) j.erase("hexedAdded"); else j["hexedAdded"] = added;
}

bool choose_extensions(OwnExtensions & own, const std::function<bool()> & over) {
    Keys keys; if (!keys.ok() || own.items.empty()) return false;
    std::vector<OwnExtensions::Item> l = own.items; int at = 0, top = 0, answer = -1; std::string last; Keys::say("\x1b[?1049h\x1b[?25l");
    while (answer < 0) {
        winsize z = {}; ioctl(1, TIOCGWINSZ, &z); const int rows = z.ws_row ? z.ws_row : 24, columns = z.ws_col ? z.ws_col : 80, n = (int) l.size(), room = std::max(1, std::min(n, rows - 6));
        top = std::clamp(top, std::max(0, at - room + 1), at); top = std::min(top, n - room);
        const auto line = [&](const std::string & style, std::string t) { if ((int) t.size() > columns - 1) t.resize((size_t) std::max(1, columns - 1)); return style + t + "\x1b[0m\x1b[K\r\n"; };
        std::string o = "\x1b[H" + line("\x1b[1m", "Which extensions of your own Pi should hexed load?") + line("", "");
        for (int i = top; i < top + room; i++) o += line(i == at ? "\x1b[1;38;5;78m" : l[(size_t) i].on ? "" : "\x1b[38;5;242m", std::string(i == at ? " > " : "   ") + (l[(size_t) i].on ? "[x] " : "[ ] ") + printable(l[(size_t) i].name, 60) + (l[(size_t) i].package ? "" : "  (file)"));
        const long on = std::count_if(l.begin(), l.end(), [](const auto & y) { return y.on; });
        o += line("", "") + line("", " " + std::to_string(on) + " of " + std::to_string(n) + " are loaded" + (room < n ? "; the list goes on, up or down" : "")) + line("\x1b[38;5;242m", " space on or off   a all or none   Enter save   Esc back") + "\x1b[J";
        if (o != last) Keys::say(last = o);
        for (const std::string & k : keys.next(over)) {
            if (k == "up" || k == "k") at = (at + n - 1) % n; else if (k == "down" || k == "j") at = (at + 1) % n;
            else if (k == "space" || k == "x") l[(size_t) at].on = !l[(size_t) at].on;
            else if (k == "a") { const bool all = std::all_of(l.begin(), l.end(), [](const auto & y) { return y.on; }); for (auto & y : l) y.on = !all; }
            else if (k == "enter") answer = 1; else if (k == "esc" || k == "q" || k == "\x03" || k == "end") answer = 0;
            if (answer >= 0) break;
        }
    }
    Keys::say("\x1b[?25h\x1b[?1049l"); if (answer == 1) own.items = l;
    return answer == 1;
}

std::string extension_place(const OwnExtensions & own, const std::string & settings) {
    if (own.items.empty()) return "";
    json l = json::array(); for (const auto & y : own.items) l.push_back({ { "id", y.id }, { "name", y.name }, { "package", y.package }, { "entry", y.entry } });
    return json({ { "items", l }, { "always", own.always }, { "settings", settings }, { "skip", skip_path() } }).dump(-1, ' ', false, json::error_handler_t::replace);
}
std::string choose_at(const std::string & place, const std::function<bool()> & over) {
    try {
        const json p = json::parse(place); OwnExtensions own; own.always = p["always"]; const std::string list = p["skip"], settings = p["settings"]; const auto off = skipped(list);
        for (const json & y : p["items"]) { const std::string id = y["id"]; own.items.push_back({ id, y["name"].get<std::string>(), y["package"].get<bool>(), !off.count(id), y["entry"] }); }
        const std::string many = " of " + std::to_string(own.items.size()) + " extensions"; if (!choose_extensions(own, over)) return "Extensions: nothing changed.";
        save_skipped(own, list); json j = read_pi_settings(settings); merge_extensions(j, own); replace_file(settings, j.dump(2, ' ', false, json::error_handler_t::replace) + "\n");
        return "Saved: " + std::to_string(own.count()) + many + ", from the session you open next.";
    } catch (const std::exception & e) { return "The extensions could not be changed: " + printable(e.what(), 200); }
}

int run_extensions(const std::vector<std::string> & args) {
    if (!args.empty()) throw Refusal("extensions takes no options");
    const Config c = read_config(HERE, {}); if (!c.harness.value("extensions", true)) throw Refusal("\"extensions\": false in " + printable(c.file) + " switches off all of them; remove it to choose");
    OwnExtensions own = own_extensions(); for (const auto & x : own.left_out) fprintf(stderr, "cannot be loaded: %s\n", x.c_str());
    if (own.items.empty()) { puts("your own Pi has no extensions that hexed could load"); return OK; }
    if (!isatty(0) || !isatty(1)) { for (const auto & y : own.items) printf("%s %s\n", y.on ? "on  " : "off ", printable(y.id).c_str()); return OK; }
    if (!choose_extensions(own, nullptr)) { puts("nothing changed"); return OK; }
    save_skipped(own, skip_path()); printf("saved: hexed here loads %zu of %zu, from its next start on\n", own.count(), own.items.size()); return OK;
}

} // namespace hexed
