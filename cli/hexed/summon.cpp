// hexed-summon: "hexed summon", fetches a model from Hugging Face. A program of its own, so that the server holds no code that goes to the internet.
#include "engine_ask.h"
#include "hub.h"
#include "origin.h"
extern "C" {
#include "../model_info.h"
}
#include <algorithm>
#include <csignal>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <regex>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
using namespace hexed;

static void make_folders(const std::string & p) { for (size_t k = 1; k <= p.size(); k++) if (k == p.size() || p[k] == '/') if (mkdir(p.substr(0, k).c_str(), 0755) && errno != EEXIST) throw Refusal("cannot make the folder " + printable(p) + ": " + strerror(errno)); }
static uint64_t free_bytes(std::string p) { struct statvfs v; while (statvfs(p.c_str(), &v)) { const size_t k = p.rfind('/'); if (k == std::string::npos || !k) return statvfs("/", &v) ? 0 : (uint64_t) v.f_bavail * v.f_frsize; p.resize(k); } return (uint64_t) v.f_bavail * v.f_frsize; }

// ---- the folder ----

// Which model a repository belongs to, by what the repositories say themselves: smaller versions and drafters go back to the model they were made for,
// over several steps if need be. A finetune is a model of its own; what it was made from is only noted, so that a drafter for that finds it.
struct Family { std::string model; std::vector<std::string> from; bool drafter = false, known = true; };
static Family family_of(Hub & hub, const Repo & r) {
    Family f; f.model = r.own; Repo x = r; std::vector<std::string> seen{ r.own }; int asked = 0;
    const auto next = [&](std::string & id) { id = x.base; if (id.empty() || std::find(seen.begin(), seen.end(), id) != seen.end()) return false; seen.push_back(id); Repo y; if (asked++ < 8 && hub.about(id, y)) { id = y.own; seen.push_back(id); x = y; } else x = Repo(); return true; };
    std::string id; while (x.drafter || x.relation == "quantized") { f.drafter |= x.drafter; const bool d = x.drafter; if (!next(id)) { f.known = !d; break; } f.model = id; }
    if (f.known) while (next(id)) f.from.push_back(id);
    return f;
}

static std::string folder_for(const std::string & root, const Repo & r, const Family & f, std::string & why) {
    const auto all = kept_in(root); const std::string usual = root + "/" + f.model;
    for (const auto & k : all) if (among(k.repos, r.id) || among(k.repos, r.own)) return k.path; // more from a repository goes where the first came
    for (const auto & k : all) if (k.model == f.model && (k.weights || !f.drafter)) return k.path;
    if (f.drafter) { // for a model that is not here, but perhaps one made from it is
        std::vector<const Kept *> fit; for (const auto & k : all) if (k.weights && among(k.from, f.model)) fit.push_back(&k);
        if (fit.size() == 1) { why = "it drafts for " + f.model + "; what you have was made from that"; return fit[0]->path; }
        if (fit.size() > 1) { why = "it drafts for " + f.model + ", and several of your models were made from that; --out FOLDER puts it beside one of them:"; for (const auto * k : fit) why += "\n    " + printable(k->path); }
    }
    return usual;
}
// Names within the folder. A smaller version lies right there, also if the repository has folders for them: hexed looks for drafters and the like beside the
// model file. What would meet a file of another repository, and original weights with their config.json, get a folder of their own in it.
static void name_within(const std::string & folder, const Repo & r, const Family & f, std::vector<RepoFile> & files) {
    const json j = read_origin(folder), have = j.contains("files") && j["files"].is_object() ? j["files"] : json::object(); std::string sub = r.own; sub.replace(sub.find('/'), 1, "--");
    const auto ends = [](const std::string & s, const char * e) { const size_t n = strlen(e); return s.size() > n && !strcasecmp(s.c_str() + s.size() - n, e); };
    bool apart = false; std::vector<std::string> to; size_t known = 0;
    for (const auto & x : files) { // as it was named the last time
        std::string at; for (const auto & [name, o] : have.items()) if (const std::string from = text_of(o, "repository"), was = text_of(o, "name"); (from == r.id || from == r.own) && (was.empty() ? name : was) == x.name) at = name;
        known += !at.empty(); to.push_back(at); }
    if (known == files.size()) { for (size_t i = 0; i < files.size(); i++) if (to[i] != files[i].name) files[i].to = to[i]; return; }
    for (size_t i = 0; i < files.size(); i++) {
        const std::string & n = files[i].name, last = n.substr(n.rfind('/') + 1); const bool twice = std::any_of(r.files.begin(), r.files.end(), [&](const RepoFile & x) { return x.name != n && x.name.substr(x.name.rfind('/') + 1) == last; });
        to[i] = ends(n, ".gguf") && !type_in_name(last).empty() && !twice ? last : n; if (std::count(to.begin(), to.begin() + (long) i, to[i])) apart = true;
        if (!ends(n, ".gguf") && r.own != f.model) apart = true;
        if (have.contains(to[i])) { const std::string from = text_of(have[to[i]], "repository"); if (from != r.id && from != r.own && text_of(have[to[i]], "sha256") != files[i].sha256) apart = true; }
    }
    for (size_t i = 0; i < files.size(); i++) if (const std::string p = apart ? sub + "/" + files[i].name : to[i]; p != files[i].name) files[i].to = p;
}
// The model file in a folder, if there is just one.
static std::string only_model_in(const std::string & folder) {
    static const std::regex side("mmproj|imatrix|engram|draft|dflash|(^|[-_./])mtp[-_.]", std::regex::icase), later("-(?!00001)[0-9]{5}-of-[0-9]{5}\\.gguf$", std::regex::icase); std::string one; int n = 0;
    for (const auto & p : folders_in(folder)) { const std::string b = p.substr(p.rfind('/') + 1); if (b.size() > 5 && !strcasecmp(b.c_str() + b.size() - 5, ".gguf") && !std::regex_search(b, side) && !std::regex_search(b, later)) { one = p; n++; } }
    return n == 1 ? one : "";
}

// Where the files came from, beside them.
static void note_origin(const std::string & folder, const Repo & r, const std::vector<RepoFile> & files, const Family * fam) {
    const std::string p = folder + "/hexed-origin.json"; json j = read_origin(folder);
    if (!j.contains("files") || !j["files"].is_object()) j["files"] = json::object();
    if (fam && (!fam->drafter || (!j.contains("model") && fam->known))) { j["model"] = fam->model; j["from"] = fam->from; }
    for (const auto & f : files) {
        json & x = j["files"][f.place()] = { { "repository", r.id }, { "commit", r.commit }, { "size", f.size }, { f.sha256.empty() ? "git" : "sha256", f.sha256.empty() ? f.git : f.sha256 } };
        if (!f.to.empty()) x["name"] = f.name;
        if (fam ? fam->drafter : r.drafter) { x["drafter"] = true; if (fam && fam->known) { x["for"] = fam->model; x["from"] = fam->from; } }
    }
    const std::string t = p + ".new"; unlink(t.c_str()); const int fd = open(t.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0644); const std::string s = j.dump(2) + "\n";
    if (fd < 0 || write(fd, s.data(), s.size()) != (ssize_t) s.size() || close(fd) || rename(t.c_str(), p.c_str())) fprintf(stderr, "hexed: note: cannot write %s\n", printable(p).c_str());
}
static std::string quoted(const std::string & s) { if (!s.empty() && s.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-/=+:,@%") == std::string::npos) return s; std::string o = "'"; for (char c : s) o += c == '\'' ? std::string("'\\''") : std::string(1, c); return o + "'"; }

static int run(int argc, char ** argv) {
    std::string id, target, tok, revision = "main", out; bool dry = false;
    if (const char * t = getenv("HEXED_HF_TOKEN")) { tok = t; unsetenv("HEXED_HF_TOKEN"); } // hexed takes it off the command line, where others could read it
    const auto words = read_options(argc, argv, { { "--hf", &id, nullptr }, { "--target", &target, nullptr }, { "--hf-token", &tok, nullptr }, { "--revision", &revision, nullptr }, { "--out", &out, nullptr }, { "--dry-run", nullptr, &dry } });
    if (!words.empty()) throw Refusal("unexpected: " + printable(words[0]) + ". The model is named with --hf UPLOADER/MODEL");
    if (id.empty()) throw Refusal("which model? hexed summon --hf UPLOADER/MODEL lists what there is");
    check_repo_name(id); signal(SIGPIPE, SIG_IGN); struct sigaction sa = {}; sa.sa_handler = [](int) { if (interrupted) _exit(INTERRUPTED); interrupted = true; }; sigaction(SIGINT, &sa, nullptr); sigaction(SIGTERM, &sa, nullptr);
    Hub hub(find_token(tok)); const Repo r = hub.look(id, revision);
    if (target.empty()) { printf("%s at %s%s\n%s\nFetch one with --target, for example: hexed summon --hf %s --target Q4_K_M\n", id.c_str(), r.commit.substr(0, 12).c_str(), r.gated ? ", access has to be asked for on its page" : "", listing(r).c_str(), id.c_str()); return OK; }
    auto files = choose(r, target); Family fam; const bool usual = out.empty(); std::string why;
    if (out.empty()) { const char * h = getenv("HOME"), * x = getenv("XDG_DATA_HOME"); if ((!x || *x != '/') && (!h || *h != '/')) throw Refusal("HOME is not set; name a folder with --out"); out = (x && *x == '/' ? std::string(x) : std::string(h) + "/.local/share") + "/hexed/models";
        fam = family_of(hub, r); out = folder_for(out, r, fam, why); name_within(out, r, fam, files); } else out = expand_home(out);
    while (out.size() > 1 && out.back() == '/') out.pop_back();
    if (out[0] != '/') { char w[4096]; if (!getcwd(w, sizeof w)) throw Refusal("the current folder is gone"); out = std::string(w) + "/" + out; }
    uint64_t all = 0, need = 0; for (const auto & f : files) { all += f.size; need += Hub::missing(f, out); }
    printf("%s at %s, into %s\n", id.c_str(), r.commit.substr(0, 12).c_str(), printable(out).c_str());
    if (usual && !why.empty()) printf("  %s\n", why.c_str()); else if (usual && !fam.known) puts("  It is a drafter, and its repository does not say for which model; --out FOLDER puts it beside one"); else if (usual && fam.model != r.own) printf("  It belongs to %s\n", fam.model.c_str());
    for (const auto & f : files) printf("  %10s  %s\n", gigabytes(f.size).c_str(), printable(f.place()).c_str());
    const uint64_t room = free_bytes(out), spare = 5000000000ull; printf("  %10s  in all, %s still to fetch, %s free on the disk\n", gigabytes(all).c_str(), gigabytes(need).c_str(), gigabytes(room).c_str()); fflush(stdout);
    if (need && room < need + spare) throw Refusal("not enough room: " + gigabytes(need + spare) + " needed, 5 GB of it to stay free");
    if (dry) return OK;
    make_folders(out); size_t there = 0; for (const auto & f : files) there += hub.fetch(r, f, out) == Hub::THERE;
    note_origin(out, r, files, usual ? &fam : nullptr); printf(there == files.size() ? "everything was there already and is right\n" : "all files are complete and match the repository's checksums\n");
    // what hexed can do with it
    const std::string first = out + "/" + files[0].place(); if (first.size() < 5 || strcasecmp(first.c_str() + first.size() - 5, ".gguf")) {
        size_t weights = 0; for (const auto & f : files) weights += f.name.size() > 12 && !strcasecmp(f.name.c_str() + f.name.size() - 12, ".safetensors");
        std::string s; if (FILE * f = fopen((first.substr(0, first.rfind('/')) + "/config.json").c_str(), "rb")) { char b[8192]; size_t n; while ((n = fread(b, 1, sizeof b, f)) > 0 && s.size() < (4u << 20)) s.append(b, n); fclose(f); } const json c = json::parse(s, nullptr, false);
        if (c.is_object() && c.contains("dflash_config")) {
            const std::string main = only_model_in(out);
            printf("This is a drafter. Make hexed's files from it, with the main model it belongs to:\n  hexed brew %s --for %s\n", quoted(weights == 1 ? first : first.substr(0, first.rfind('/'))).c_str(), main.empty() ? "MODEL.gguf" : quoted(main).c_str()); return OK; }
        puts("These are the original weights. hexed runs GGUF files; of safetensors, hexed brew reads only drafters so far."); return OK; }
    if (fam.drafter || r.drafter) { puts("This is a drafter as a GGUF file, which hexed cannot use. It makes its own from the original weights, a repository with safetensors files."); return OK; }
    static model_info m; char err[4400]; if (mi_read(first.c_str(), &m, err, sizeof err)) { printf("hexed cannot read it: %s\n", printable(err).c_str()); return OK; }
    bool engram = false; for (uint32_t i = 0; i < m.layers && i < 256; i++) engram |= (m.part[i] & MI_ENGRAM) != 0;
    ask_engine(m, first); if (!m.run) { printf("hexed cannot run this model yet: %s\n", printable(m.why, 390).c_str()); return OK; }
    printf("\nLook into it:  hexed describe %s\nStart it:      hexed here -m %s\n", quoted(first).c_str(), quoted(first).c_str());
    if (engram) { puts("\nThis model also needs an engram table: in the model file, in its folder, or named with --table."); for (const auto & g : groups_of(r)) if (std::regex_search(g.name, std::regex("engram", std::regex::icase))) printf("  %s: hexed summon --hf %s --target %s\n", gigabytes(g.bytes).c_str(), id.c_str(), quoted(g.files[0].name).c_str()); }
    return OK;
}
int main(int argc, char ** argv) {
    try { return run(argc, argv); }
    catch (const Interrupted &) { fprintf(stderr, "\nhexed: stopped. What is there is kept; the same command goes on from it\n"); return INTERRUPTED; }
    catch (const Refusal & e) { fflush(stdout); fprintf(stderr, "hexed: %s\n", e.what()); return e.code; }
    catch (const std::exception & e) { fflush(stdout); fprintf(stderr, "hexed: internal error: %s\n", e.what()); return ENGINE_FAILED; }
}
