#include "hub.h"
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstring>
#include <curl/curl.h>
#include <fcntl.h>
#include <fstream>
#include <linux/fs.h>
#include <map>
#include "sha.h"
#include <regex>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <termios.h>
#include <unistd.h>

namespace hexed {

std::atomic<bool> interrupted{ false };

// ---- names ----

static bool plain(const std::string & s, const char * extra) {
    for (unsigned char c : s) if (!isalnum(c) && !strchr(extra, c)) return false;
    return !s.empty();
}
static bool repo_name(const std::string & id) {
    const size_t k = id.find('/'); const std::string a = id.substr(0, k), b = k == std::string::npos ? "" : id.substr(k + 1);
    return k != std::string::npos && plain(a, "._-") && plain(b, "._-") && a[0] != '.' && b[0] != '.' && a[0] != '-' && b[0] != '-' && id.find("..") == std::string::npos && id.size() <= 200;
}
void check_repo_name(const std::string & id) {
    if (!repo_name(id)) throw Refusal("--hf takes UPLOADER/MODEL, not " + printable(id));
}
// A name from the repository becomes a path here: it may not lead anywhere else, nor hide.
static bool safe_name(const std::string & n) {
    if (n.empty() || n.size() > 400 || n.back() == '/') return false;
    size_t at = 0; int depth = 0;
    while (at <= n.size()) { const size_t e = std::min(n.find('/', at), n.size()); const std::string p = n.substr(at, e - at); if (p.empty() || p[0] == '.' || p.size() > 200 || ++depth > 8) return false; at = e + 1; }
    for (unsigned char c : n) if (c < 32 || c == 127 || c == '\\') return false;
    return true;
}
static std::string lower(std::string s) { for (char & c : s) c = (char) tolower((unsigned char) c); return s; }
static std::string upper(std::string s) { for (char & c : s) c = (char) toupper((unsigned char) c); return s; }
static bool ends(const std::string & s, const char * e) { const size_t n = strlen(e); return s.size() >= n && s.compare(s.size() - n, n, e) == 0; }

std::string type_in_name(const std::string & file) {
    static const std::regex r("(?:^|[-_.])((?:IQ|TQ|Q)[0-9]+(?:_[A-Z0-9]+)*|BF16|FP16|F16|F32|MXFP4(?:_MOE)?|NVFP4)(?=[-.]|$)", std::regex::icase);
    std::string stem = file.substr(file.rfind('/') + 1), last; if (ends(lower(stem), ".gguf")) stem.resize(stem.size() - 5);
    static const std::regex part("-[0-9]{5}-of-[0-9]{5}$"); stem = std::regex_replace(stem, part, "");
    for (std::sregex_iterator i(stem.begin(), stem.end(), r), e; i != e; ++i) last = upper((*i)[1].str());
    return last == "FP16" ? "F16" : last;
}

std::vector<Group> groups_of(const Repo & r) {
    static const std::regex part("^(.*)-([0-9]{5})-of-([0-9]{5})(\\.gguf|\\.safetensors)$", std::regex::icase), side("mmproj|imatrix|engram|draft|dflash|(^|[-_./])mtp[-_.]", std::regex::icase);
    std::map<std::string, Group> all; std::map<std::string, std::pair<int, int>> parts; // of, seen
    for (const auto & f : r.files) {
        const std::string l = lower(f.name); const bool g = ends(l, ".gguf"), s = ends(l, ".safetensors"); if (!g && !s) continue;
        std::smatch m; std::string key = f.name; if (std::regex_match(f.name, m, part)) { key = m[1].str() + m[4].str(); auto & p = parts[key + "/" + m[3].str()]; p.first = std::stoi(m[3]); p.second++; key += "/" + m[3].str(); }
        Group & x = all[key]; if (x.files.empty()) { x.name = key.substr(0, key.find(g ? ".gguf/" : ".safetensors/") == std::string::npos ? key.size() : key.rfind('/')); if (g) x.type = type_in_name(x.name); x.beside = std::regex_search(f.name, side); }
        x.files.push_back(f); x.bytes += f.size;
    }
    std::vector<Group> out;
    for (auto & [k, g] : all) { const auto p = parts.find(k); g.whole = p == parts.end() || p->second.first == p->second.second; std::sort(g.files.begin(), g.files.end(), [](const RepoFile & a, const RepoFile & b) { return a.name < b.name; }); out.push_back(g); }
    return out;
}
static bool is_safetensors(const Group & g) { return ends(lower(g.name), ".safetensors"); }

std::string listing(const Repo & r) {
    std::string a, b; uint64_t st = 0; size_t nst = 0;
    for (const auto & g : groups_of(r)) {
        if (is_safetensors(g)) { st += g.bytes; nst += g.files.size(); continue; }
        char l[700]; snprintf(l, sizeof l, "  %-12s %10s  %s%s%s\n", g.beside ? "" : g.type.empty() ? "?" : g.type.c_str(), gigabytes(g.bytes).c_str(), printable(g.name).c_str(), g.files.size() > 1 ? (" (" + std::to_string(g.files.size()) + " parts)").c_str() : "", g.whole ? "" : " INCOMPLETE");
        (g.beside ? b : a) += l;
    }
    if (nst) { char l[200]; snprintf(l, sizeof l, "  %-12s %10s  the original weights (%zu files)\n", "safetensors", gigabytes(st).c_str(), nst); a += l; }
    if (a.empty()) a = "  no GGUF and no safetensors files\n";
    return "for --target:\n" + a + (b.empty() ? "" : "beside the models, only by full name:\n" + b);
}

std::vector<RepoFile> choose(const Repo & r, const std::string & target) {
    const auto all = groups_of(r); const std::string where = printable(r.id) + " at " + r.commit.substr(0, 12);
    const auto need_whole = [&](const Group & g) { if (!g.whole) throw Refusal(printable(g.name) + " is incomplete in the repository: parts are missing"); return g.files; };
    // original weights are of no use without the small files that describe them (config.json, tokenizer): those of the same folder come along
    const auto described = [&](const Group & g) { std::vector<RepoFile> out = need_whole(g); const size_t k = out[0].name.rfind('/'); const std::string dir = k == std::string::npos ? "" : out[0].name.substr(0, k + 1);
        for (const auto & f : r.files) { if (f.name.compare(0, dir.size(), dir)) continue; const std::string n = lower(f.name.substr(dir.size())); if (n.find('/') != std::string::npos) continue; if (ends(n, ".json") || ends(n, ".jinja") || ends(n, "merges.txt") || ends(n, "vocab.txt") || ends(n, "tokenizer.model") || n.compare(0, 7, "license") == 0) out.push_back(f); }
        return out; };
    // 1. a full file name; for one part of several, all of them
    for (const auto & g : all) { bool it = g.name == target; for (const auto & f : g.files) it |= f.name == target; if (it) return is_safetensors(g) ? described(g) : need_whole(g); }
    for (const auto & f : r.files) if (f.name == target) return { f };
    // 2. the original weights
    if (lower(target) == "safetensors") {
        std::vector<Group> w; for (const auto & g : all) if (is_safetensors(g) && !g.beside && g.name.find('/') == std::string::npos) w.push_back(g);
        if (w.empty()) for (const auto & g : all) if (is_safetensors(g) && g.name.find('/') == std::string::npos) w.push_back(g); // a repository of a drafter: its name says so, and it is what is wanted
        if (w.empty()) throw Refusal(where + " has no safetensors files.\n" + listing(r));
        if (w.size() > 1) { std::string l; for (const auto & g : w) l += "  " + gigabytes(g.bytes) + "  " + printable(g.name) + "\n"; throw Refusal("more than one set of weights fits; name one of its files:\n" + l); }
        return described(w[0]);
    }
    // 3. a type
    std::vector<Group> fit; for (const auto & g : all) if (!g.beside && !is_safetensors(g) && !g.type.empty() && g.type == upper(target)) fit.push_back(g);
    if (fit.empty()) throw Refusal("nothing in " + where + " fits --target " + printable(target) + ".\n" + listing(r));
    if (fit.size() > 1) { std::string l; for (const auto & g : fit) l += "  " + gigabytes(g.bytes) + "  " + printable(g.name) + "\n"; throw Refusal("more than one file fits --target " + printable(target) + "; give the full name of one:\n" + l); }
    return need_whole(fit[0]);
}

// ---- the token ----

std::string find_token(const std::string & option) {
    std::string t = option; std::string from = "--hf-token";
    if (t == "-") { // from the keyboard, unseen
        const int fd = open("/dev/tty", O_RDWR | O_CLOEXEC); termios a; if (fd < 0 || tcgetattr(fd, &a)) { if (fd >= 0) close(fd); throw Refusal("--hf-token - asks for the token, and there is no terminal"); }
        termios b = a; b.c_lflag &= ~(tcflag_t) ECHO; const char ask[] = "Hugging Face token (not shown): "; (void) !write(fd, ask, sizeof ask - 1); tcsetattr(fd, TCSAFLUSH, &b);
        char s[1024]; const ssize_t n = read(fd, s, sizeof s); tcsetattr(fd, TCSAFLUSH, &a); (void) !write(fd, "\n", 1); close(fd); t.assign(s, n > 0 ? (size_t) n : 0); memset(s, 0, sizeof s);
    } else if (t.empty()) {
        if (const char * e = getenv("HF_TOKEN")) { t = e; from = "HF_TOKEN"; }
        if (t.empty()) { const char * h = getenv("HF_HOME"); const std::string p = h && *h ? std::string(h) + "/token" : getenv("HOME") ? std::string(getenv("HOME")) + "/.cache/huggingface/token" : ""; std::ifstream f(p); std::getline(f, t); from = p; }
    }
    while (!t.empty() && isspace((unsigned char) t.back())) t.pop_back();
    if (!t.empty() && (!plain(t, "_-.") || t.size() > 500)) throw Refusal("the token from " + printable(from) + " holds characters that no token has"); // and could not slip anything into the request
    if (option == "-" && t.empty()) throw Refusal("no token was entered");
    return t;
}

// ---- requests ----

Hub::Hub(const std::string & t) : token(t), base("https://huggingface.co") {
    // Tests only: a stand-in on this machine, never anywhere else.
    if (const char * e = getenv("HEXED_TEST_HUB")) { if (std::regex_match(e, std::regex("http://127\\.0\\.0\\.1:[0-9]{2,5}"))) base = e; else throw Refusal("HEXED_TEST_HUB is only for tests on 127.0.0.1"); }
    curl_global_init(CURL_GLOBAL_DEFAULT); curl = curl_easy_init(); if (!curl) throw Refusal("cannot start curl", ENGINE_FAILED);
}
Hub::~Hub() { curl_easy_cleanup((CURL *) curl); curl_global_cleanup(); }

static std::string origin_of_url(const std::string & u) { const size_t a = u.find("://"), b = a == std::string::npos ? a : u.find('/', a + 3); return u.substr(0, b); }
static std::string escaped(const std::string & s) { std::string o; char b[4]; for (unsigned char c : s) if (isalnum(c) || strchr("-_.~/", c)) o += (char) c; else { snprintf(b, sizeof b, "%%%02X", c); o += b; } return o; }

struct Transfer { CURL * c; const std::function<bool(const char *, size_t)> * sink; std::map<std::string, std::string> heads; std::string early; uint64_t from = 0; bool stopped = false, looked = false, wrong = false; };
static size_t on_body(char * p, size_t s, size_t n, void * u) {
    auto & t = *(Transfer *) u; long st = 0; curl_easy_getinfo(t.c, CURLINFO_RESPONSE_CODE, &st);
    if (st != 200 && st != 206) { if (t.early.size() < 4096) t.early.append(p, std::min(s * n, (size_t) 4096)); return s * n; } // the text of an error or of a redirect is not the file
    if (!t.looked) { t.looked = true; const std::string & r = t.heads["content-range"]; if (st == 206 && (r.compare(0, 6, "bytes ") || strtoull(r.c_str() + 6, nullptr, 10) != t.from)) t.wrong = true; } // not the place that was asked for
    if (t.wrong) return 0;
    if (!(*t.sink)(p, s * n)) { t.stopped = true; return 0; }
    return s * n;
}
static size_t on_head(char * p, size_t s, size_t n, void * u) {
    std::string l(p, s * n); auto & h = ((Transfer *) u)->heads; if (l.compare(0, 5, "HTTP/") == 0) { h.clear(); return s * n; }
    const size_t k = l.find(':'); if (k == std::string::npos) return s * n;
    size_t a = l.find_first_not_of(" \t", k + 1), b = l.find_last_not_of(" \t\r\n"); if (a != std::string::npos && b != std::string::npos && b >= a) h[lower(l.substr(0, k))] = l.substr(a, b - a + 1);
    return s * n;
}
static int on_wait(void *, curl_off_t, curl_off_t, curl_off_t, curl_off_t) { return interrupted ? 1 : 0; }

Hub::Answer Hub::get(const std::string & first, uint64_t from, const std::function<bool(const char *, size_t)> & sink) {
    CURL * c = (CURL *) curl; std::string url = first; Answer a; const bool test = base.compare(0, 5, "http:") == 0;
    for (int hop = 0; hop < 6; hop++) {
        // Redirects are followed here and not by curl: the token goes to Hugging Face itself and to nobody else.
        Transfer t; t.c = c; t.sink = &sink; t.from = from; char err[CURL_ERROR_SIZE] = ""; curl_easy_reset(c);
        curl_easy_setopt(c, CURLOPT_URL, url.c_str()); curl_easy_setopt(c, CURLOPT_PROTOCOLS_STR, test ? "http" : "https"); curl_easy_setopt(c, CURLOPT_FOLLOWLOCATION, 0L); curl_easy_setopt(c, CURLOPT_NETRC, 0L);
        curl_easy_setopt(c, CURLOPT_USERAGENT, "hexed"); curl_easy_setopt(c, CURLOPT_NOSIGNAL, 1L); curl_easy_setopt(c, CURLOPT_ERRORBUFFER, err); curl_easy_setopt(c, CURLOPT_CONNECTTIMEOUT, 30L);
        curl_easy_setopt(c, CURLOPT_LOW_SPEED_LIMIT, 1L); curl_easy_setopt(c, CURLOPT_LOW_SPEED_TIME, test ? 3L : 60L); curl_easy_setopt(c, CURLOPT_BUFFERSIZE, 512L * 1024L);
        curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, on_body); curl_easy_setopt(c, CURLOPT_WRITEDATA, &t); curl_easy_setopt(c, CURLOPT_HEADERFUNCTION, on_head); curl_easy_setopt(c, CURLOPT_HEADERDATA, &t);
        curl_easy_setopt(c, CURLOPT_NOPROGRESS, 0L); curl_easy_setopt(c, CURLOPT_XFERINFOFUNCTION, on_wait);
        if (from) curl_easy_setopt(c, CURLOPT_RANGE, (std::to_string(from) + "-").c_str());
        curl_slist * h = nullptr; if (!token.empty() && origin_of_url(url) == base) h = curl_slist_append(h, ("Authorization: Bearer " + token).c_str());
        curl_easy_setopt(c, CURLOPT_HTTPHEADER, h); const CURLcode rc = curl_easy_perform(c); curl_slist_free_all(h); if (interrupted) throw Interrupted{};
        a = Answer(); curl_easy_getinfo(c, CURLINFO_RESPONSE_CODE, &a.status); a.code = t.heads["x-error-code"]; a.message = t.heads["x-error-message"]; a.text = t.early;
        if (rc != CURLE_OK) { a.error = t.wrong ? "wrong place" : t.stopped ? "stopped" : *err ? err : curl_easy_strerror(rc); return a; }
        if (a.status < 300 || a.status > 399 || a.status == 304) return a;
        CURLU * u = curl_url(); char * next = nullptr; const std::string to = t.heads["location"];
        const bool ok = !to.empty() && !curl_url_set(u, CURLUPART_URL, url.c_str(), 0) && !curl_url_set(u, CURLUPART_URL, to.c_str(), 0) && !curl_url_get(u, CURLUPART_URL, &next, 0); url = ok ? next : ""; curl_free(next); curl_url_cleanup(u);
        if (!ok || url.compare(0, test ? 17 : 8, test ? "http://127.0.0.1:" : "https://")) { a.error = "a redirect that leads nowhere safe"; return a; }
    }
    a.error = "too many redirects"; return a;
}

void Hub::explain(const Answer & a, const std::string & id, const std::string & what) const {
    const std::string page = "https://huggingface.co/" + id;
    if (a.code == "GatedRepo") throw Refusal("access to " + id + " has to be asked for: accept its terms on " + page + " with your account" + (token.empty() ? ", then give your token with --hf-token - or HF_TOKEN" : "; the token given has no access yet") + ".\n  hexed never accepts terms for you");
    if (a.status == 401) throw Refusal(token.empty() ? "there is no " + id + ", or it is private: then a token is needed (--hf-token - or HF_TOKEN)" : "Hugging Face does not accept the token, or it does not know " + id);
    if (a.status == 403) throw Refusal("the token given may not read " + id);
    if (a.code == "RevisionNotFound") throw Refusal("there is no such --revision in " + id);
    if (a.status == 404) throw Refusal("there is no " + what + " in " + id);
    if (a.status == 429) throw Refusal("Hugging Face asks to wait: too many requests. Try again later", ENGINE_FAILED);
    throw Refusal("cannot get " + what + " of " + id + ": " + (a.error.empty() ? "answer " + std::to_string(a.status) : printable(a.error)), ENGINE_FAILED);
}

static void pause_for(int tries) { const int ms = getenv("HEXED_TEST_HUB") ? 50 : 1000 << std::min(tries, 5); for (int i = 0; i < ms / 50; i++) { if (interrupted) throw Interrupted{}; usleep(50000); } }
// worth another try: the line or the server, not the request
static bool passing(long status, const std::string & error) { return status >= 500 || status == 429 || status == 408 || (!error.empty() && error != "stopped"); }

// What the repository says it was made from. These names become folders, so they are checked like one that was typed.
static void read_relations(const json & j, Repo & r) {
    static const std::regex name("dflash|draft|eagle|medusa|dspark|dspine|(^|[-_./])mtp([-_.]|$)", std::regex::icase), kind("draft|eagle|medusa|dflash|dspark", std::regex::icase);
    const auto text = [](const json & o, const char * k) { return o.is_object() && o.contains(k) && o[k].is_string() ? o[k].get<std::string>() : std::string(); };
    r.own = text(j, "id"); if (!repo_name(r.own)) r.own = r.id;
    bool speculative = false; if (j.contains("tags") && j["tags"].is_array()) for (const auto & t : j["tags"]) {
        if (!t.is_string()) continue;
        std::string s = t; if (s == "draft-model" || s == "drafter") r.drafter = true; if (s == "speculative-decoding") speculative = true;
        if (s.compare(0, 11, "base_model:")) continue;
        s.erase(0, 11); const size_t k = s.find(':'); const std::string id = k == std::string::npos ? s : s.substr(k + 1);
        if (!repo_name(id) || (!r.base.empty() && (id != r.base || !r.relation.empty()))) continue; // of several the first counts
        r.base = id; if (k != std::string::npos) r.relation = s.substr(0, k);
    }
    if (r.relation == "drafter" || (speculative && std::regex_search(r.own, name))) r.drafter = true;
    if (j.contains("config") && j["config"].is_object() && j["config"].contains("architectures") && j["config"]["architectures"].is_array()) for (const auto & a : j["config"]["architectures"]) if (a.is_string() && std::regex_search(a.get<std::string>(), kind)) r.drafter = true;
    if (j.contains("gguf") && std::regex_search(text(j["gguf"], "architecture"), kind)) r.drafter = true;
}
bool Hub::about(const std::string & id, Repo & r) {
    if (!repo_name(id)) return false;
    std::string t; Answer a; for (int n = 0; n < 2; n++) { t.clear(); a = get(base + "/api/models/" + id, 0, [&](const char * p, size_t k) { t.append(p, k); return t.size() < (16u << 20); }); if (a.status == 200 && a.error.empty()) break; if (n || !passing(a.status, a.error)) return false; pause_for(0); }
    const json j = json::parse(t, nullptr, false); if (!j.is_object()) return false;
    r = Repo(); r.id = id; read_relations(j, r); return true;
}

Repo Hub::look(const std::string & id, const std::string & revision) {
    check_repo_name(id); if (!plain(revision, "._-/") || revision.find("..") != std::string::npos || revision[0] == '/') throw Refusal("--revision takes a branch, a tag or a commit");
    Repo r; r.id = id; r.revision = revision; std::string text; Answer a; std::string rev = escaped(revision); for (size_t i; (i = rev.find('/')) != std::string::npos;) rev.replace(i, 1, "%2F");
    for (int t = 0;; t++) { text.clear(); a = get(base + "/api/models/" + id + "/revision/" + rev + "?blobs=true", 0, [&](const char * p, size_t n) { text.append(p, n); return text.size() < (64u << 20); }); if (a.status == 200 && a.error.empty()) break; if (t >= 4 || !passing(a.status, a.error)) explain(a, id, "list of files"); pause_for(t); }
    const json j = json::parse(text, nullptr, false); const auto bad = [&] { throw Refusal("Hugging Face answered with something that is not a list of files", ENGINE_FAILED); };
    if (!j.is_object() || !j.contains("sha") || !j["sha"].is_string() || !j.contains("siblings") || !j["siblings"].is_array()) bad();
    r.commit = j["sha"]; if (r.commit.size() != 40 || r.commit.find_first_not_of("0123456789abcdef") != std::string::npos) bad();
    read_relations(j, r);
    r.gated = j.contains("gated") && !(j["gated"].is_boolean() && !j["gated"].get<bool>());
    for (const auto & s : j["siblings"]) {
        if (!s.is_object() || !s.contains("rfilename") || !s["rfilename"].is_string()) continue;
        RepoFile f; f.name = s["rfilename"]; if (!safe_name(f.name)) continue; // also .gitattributes and its like
        if (s.contains("size") && s["size"].is_number_unsigned()) f.size = s["size"]; else continue;
        const auto hex = [](const json & o, const char * k, size_t n) { const std::string v = o.is_object() && o.contains(k) && o[k].is_string() ? o[k].get<std::string>() : ""; return v.size() == n && v.find_first_not_of("0123456789abcdef") == std::string::npos ? v : std::string(); };
        if (s.contains("lfs")) f.sha256 = hex(s["lfs"], "sha256", 64);
        f.git = hex(s, "blobId", 40); if (s.contains("lfs") && s["lfs"].is_object()) f.git.clear();
        if (f.sha256.empty() && f.git.empty()) continue; // nothing to check it against
        r.files.push_back(f);
    }
    return r;
}

// ---- files ----

namespace {
struct Digest { // Hugging Face gives SHA-256 for large files, git's SHA-1 for small ones
    const RepoFile & f; Sha c;
    explicit Digest(const RepoFile & x) : f(x), c(kind()) { start(); }
    Sha::Kind kind() const { return f.sha256.empty() ? Sha::SHA1 : Sha::SHA256; }
    void start() { c = Sha(kind()); if (f.sha256.empty()) { const std::string h = "blob " + std::to_string(f.size); c.add(h.c_str(), h.size() + 1); } }
    void add(const void * p, size_t n) { c.add(p, n); }
    bool right() { return c.hex() == (f.sha256.empty() ? f.git : f.sha256); }
};
struct Fd { int fd = -1; ~Fd() { if (fd >= 0) close(fd); } };
struct Bar { // one line that is written over on a terminal, else a line now and then
    std::string name; uint64_t size, first; std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now(), last = t0; bool tty = isatty(2);
    void show(uint64_t have, const char * doing, bool end = false) {
        const auto now = std::chrono::steady_clock::now(); if (!end && std::chrono::duration<double>(now - last).count() < (tty ? 0.5 : 15.0)) return;
        last = now; const double s = std::chrono::duration<double>(now - t0).count(), v = s > 0 ? (double) (have - first) / s : 0; char l[600], left[60] = "";
        if (v > 0 && have < size) { const double r = (double) (size - have) / v; if (r > 90) snprintf(left, sizeof left, ", about %.0f minutes left", r / 60); else snprintf(left, sizeof left, ", about %.0f seconds left", r); }
        snprintf(l, sizeof l, "%s %s: %3.0f%% of %s, %.1f MB/s%s", doing, printable(name).c_str(), size ? 100.0 * (double) have / (double) size : 100.0, gigabytes(size).c_str(), v / 1e6, left);
        fprintf(stderr, tty ? (end ? "\r%s\x1b[K\n" : "\r%s\x1b[K") : "%s\n", l);
    }
};
}
static std::string part_name(const RepoFile & f) { return f.place() + "." + (f.sha256.empty() ? f.git : f.sha256).substr(0, 12) + ".part"; } // files of two versions never meet
static bool read_into(int fd, uint64_t n, Digest & d, Bar * bar) {
    std::vector<char> b(4u << 20); uint64_t at = 0;
    while (at < n) { if (interrupted) throw Interrupted{}; const ssize_t k = pread(fd, b.data(), (size_t) std::min<uint64_t>(b.size(), n - at), (off_t) at); if (k < 0 && errno == EINTR) continue; if (k <= 0) return false; d.add(b.data(), (size_t) k); at += (uint64_t) k; if (bar) bar->show(at, "checking"); }
    return true;
}
uint64_t Hub::missing(const RepoFile & f, const std::string & folder) {
    struct stat s; if (stat((folder + "/" + f.place()).c_str(), &s) == 0) return 0;
    if (lstat((folder + "/" + part_name(f)).c_str(), &s) == 0 && S_ISREG(s.st_mode) && (uint64_t) s.st_size <= f.size) return f.size - (uint64_t) s.st_size;
    return f.size;
}

Hub::Result Hub::fetch(const Repo & r, const RepoFile & f, const std::string & folder) {
    // folder by folder and never through a link, so that nothing outside can be written to
    Fd dir; dir.fd = open(folder.c_str(), O_PATH | O_DIRECTORY | O_CLOEXEC); if (dir.fd < 0) throw Refusal("cannot open the folder " + printable(folder) + ": " + strerror(errno));
    std::string rest = f.place(); for (size_t k; (k = rest.find('/')) != std::string::npos; rest = rest.substr(k + 1)) {
        const std::string d = rest.substr(0, k); if (mkdirat(dir.fd, d.c_str(), 0755) && errno != EEXIST) throw Refusal("cannot make the folder " + printable(d) + ": " + strerror(errno));
        const int n = openat(dir.fd, d.c_str(), O_PATH | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC); if (n < 0) throw Refusal(printable(d) + " is a link or no folder; nothing is written there"); close(dir.fd); dir.fd = n; }
    const std::string part = part_name(f).substr(f.place().size() - rest.size()), shown = printable(folder + "/" + f.place());
    Digest d(f); struct stat st;
    if (fstatat(dir.fd, rest.c_str(), &st, 0) == 0) {
        Fd have; have.fd = openat(dir.fd, rest.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK); Bar bar{ f.name, f.size, 0 };
        if (have.fd >= 0 && S_ISREG(st.st_mode) && (uint64_t) st.st_size == f.size && read_into(have.fd, f.size, d, &bar) && d.right()) return THERE;
        throw Refusal(shown + " is there already and is not the file of this version. It was not changed; move it away or use another --out");
    }
    Fd o; o.fd = openat(dir.fd, part.c_str(), O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0600); if (o.fd < 0 || fstat(o.fd, &st) || !S_ISREG(st.st_mode)) throw Refusal("cannot write " + shown + ".part: " + strerror(errno));
    if (flock(o.fd, LOCK_EX | LOCK_NB)) throw Refusal("another hexed is fetching " + shown);
    uint64_t have = (uint64_t) st.st_size; if (have > f.size) have = 0;
    const auto again = [&] { have = 0; if (ftruncate(o.fd, 0)) throw Refusal("cannot write " + shown + ": " + strerror(errno)); d.start(); };
    if (!have) again(); else { Bar bar{ f.name, have, 0 }; if (!read_into(o.fd, have, d, &bar)) again(); else fprintf(stderr, "%sgoing on with %s at %s\n", isatty(2) ? "\r\x1b[K" : "", printable(f.name).c_str(), gigabytes(have).c_str()); }
    Bar bar{ f.name, f.size, have }; std::string trouble; const std::string url = base + "/" + r.id + "/resolve/" + r.commit + "/" + escaped(f.name);
    for (int tries = 0; have < f.size;) {
        const uint64_t start = have; bool checked = false; int err = 0;
        const Answer a = get(url, have, [&](const char * p, size_t n) {
            if (!checked) { checked = true; long s = 0; curl_easy_getinfo((CURL *) curl, CURLINFO_RESPONSE_CODE, &s); if (s == 200 && have) { again(); bar.first = 0; } } // the server sends everything from the start
            if (n > f.size - have) { trouble = "more bytes came than the repository states"; return false; }
            for (size_t at = 0; at < n;) { const ssize_t k = pwrite(o.fd, p + at, n - at, (off_t) (have + at)); if (k < 0 && errno == EINTR) continue; if (k <= 0) { err = errno; return false; } at += (size_t) k; }
            d.add(p, n); have += n; bar.show(have, "fetching"); return true; });
        if (err) throw Refusal("cannot write " + shown + ": " + strerror(err), ENGINE_FAILED);
        if (!trouble.empty()) { again(); throw Refusal(printable(f.name) + ": " + trouble, ENGINE_FAILED); }
        if (a.error == "wrong place") { again(); bar.first = 0; }
        if (have == f.size) break;
        if (a.status == 416) { again(); bar.first = 0; } else if (a.status != 200 && a.status != 206 && !passing(a.status, a.error)) explain(a, r.id, printable(f.name));
        if (have > start + (16u << 20)) tries = 0;
        if (++tries > 5) throw Refusal("the connection failed again and again (" + (a.error.empty() ? "answer " + std::to_string(a.status) : printable(a.error)) + ") while fetching " + printable(f.name) + ".\n  What is there is kept; the same command goes on from it", ENGINE_FAILED);
        pause_for(tries - 1);
    }
    bar.show(have, "fetched", true);
    if (!d.right()) { unlinkat(dir.fd, part.c_str(), 0); throw Refusal(printable(f.name) + " is not what the repository states (checksum); it was deleted", ENGINE_FAILED); }
    if (fchmod(o.fd, 0644) || fsync(o.fd) || syscall(SYS_renameat2, dir.fd, part.c_str(), dir.fd, rest.c_str(), RENAME_NOREPLACE)) throw Refusal("cannot finish " + shown + ": " + strerror(errno), ENGINE_FAILED);
    return FETCHED;
}

} // namespace hexed
