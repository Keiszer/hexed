// hexed-summon: "hexed summon", fetches a model from Hugging Face. A program of its own, so that the server holds no code that goes to the internet.
#include "engine_ask.h"
#include "hub.h"
extern "C" {
#include "../model_info.h"
}
#include <csignal>
#include <cstring>
#include <fcntl.h>
#include <regex>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
using namespace hexed;

static void make_folders(const std::string & p) { for (size_t k = 1; k <= p.size(); k++) if (k == p.size() || p[k] == '/') if (mkdir(p.substr(0, k).c_str(), 0755) && errno != EEXIST) throw Refusal("cannot make the folder " + printable(p) + ": " + strerror(errno)); }
static uint64_t free_bytes(std::string p) { struct statvfs v; while (statvfs(p.c_str(), &v)) { const size_t k = p.rfind('/'); if (k == std::string::npos || !k) return statvfs("/", &v) ? 0 : (uint64_t) v.f_bavail * v.f_frsize; p.resize(k); } return (uint64_t) v.f_bavail * v.f_frsize; }

// Where the files came from, beside them.
static void note_origin(const std::string & folder, const Repo & r, const std::vector<RepoFile> & files) {
    const std::string p = folder + "/hexed-origin.json"; json j = json::object();
    if (FILE * f = fopen(p.c_str(), "rb")) { std::string s; char b[8192]; size_t n; while ((n = fread(b, 1, sizeof b, f)) > 0) s.append(b, n); fclose(f); j = json::parse(s, nullptr, false); if (!j.is_object()) j = json::object(); }
    if (!j.contains("files") || !j["files"].is_object()) j["files"] = json::object();
    for (const auto & f : files) j["files"][f.name] = { { "repository", r.id }, { "commit", r.commit }, { "size", f.size }, { f.sha256.empty() ? "git" : "sha256", f.sha256.empty() ? f.git : f.sha256 } };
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
    const auto files = choose(r, target);
    if (out.empty()) { const char * h = getenv("HOME"), * x = getenv("XDG_DATA_HOME"); if ((!x || *x != '/') && (!h || *h != '/')) throw Refusal("HOME is not set; name a folder with --out"); out = (x && *x == '/' ? std::string(x) : std::string(h) + "/.local/share") + "/hexed/models/" + id; } else out = expand_home(out);
    while (out.size() > 1 && out.back() == '/') out.pop_back();
    if (out[0] != '/') { char w[4096]; if (!getcwd(w, sizeof w)) throw Refusal("the current folder is gone"); out = std::string(w) + "/" + out; }
    uint64_t all = 0, need = 0; for (const auto & f : files) { all += f.size; need += Hub::missing(f, out); }
    printf("%s at %s, into %s\n", id.c_str(), r.commit.substr(0, 12).c_str(), printable(out).c_str()); for (const auto & f : files) printf("  %10s  %s\n", gigabytes(f.size).c_str(), printable(f.name).c_str());
    const uint64_t room = free_bytes(out), spare = 5000000000ull; printf("  %10s  in all, %s still to fetch, %s free on the disk\n", gigabytes(all).c_str(), gigabytes(need).c_str(), gigabytes(room).c_str()); fflush(stdout);
    if (need && room < need + spare) throw Refusal("not enough room: " + gigabytes(need + spare) + " needed, 5 GB of it to stay free");
    if (dry) return OK;
    make_folders(out); size_t there = 0; for (const auto & f : files) there += hub.fetch(r, f, out) == Hub::THERE;
    note_origin(out, r, files); printf(there == files.size() ? "everything was there already and is right\n" : "all files are complete and match the repository's checksums\n");
    // what hexed can do with it
    const std::string first = out + "/" + files[0].name; if (first.size() < 5 || strcasecmp(first.c_str() + first.size() - 5, ".gguf")) {
        size_t weights = 0; for (const auto & f : files) weights += f.name.size() > 12 && !strcasecmp(f.name.c_str() + f.name.size() - 12, ".safetensors");
        std::string s; if (FILE * f = fopen((first.substr(0, first.rfind('/')) + "/config.json").c_str(), "rb")) { char b[8192]; size_t n; while ((n = fread(b, 1, sizeof b, f)) > 0 && s.size() < (4u << 20)) s.append(b, n); fclose(f); } const json c = json::parse(s, nullptr, false);
        if (c.is_object() && c.contains("dflash_config")) { printf("This is a drafter. Make hexed's files from it, with the main model it belongs to:\n  hexed brew %s --for MODEL.gguf\n", quoted(weights == 1 ? first : first.substr(0, first.rfind('/'))).c_str()); return OK; }
        puts("These are the original weights. hexed runs GGUF files; of safetensors, hexed brew reads only drafters so far."); return OK; }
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
