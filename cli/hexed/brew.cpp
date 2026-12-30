// hexed-brew: "hexed brew", makes a smaller GGUF from a GGUF. llama.cpp does the quantizing, tensor by tensor, so the model never has to fit in
// memory, and the result equals that of its own llama-quantize byte for byte. A program of its own; the server holds nothing of it.
#include "engine_ask.h"
#include "origin.h"
#include "brew_drafter.h"
#include "brew_head.h"
#include "imatrix-loader.h"
#include "gguf.h"
#include "llama.h"
extern "C" {
#include "../model_info.h"
}
#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <csignal>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <linux/fs.h>
#include <regex>
#include <sched.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>
using namespace hexed;

// The names of llama.cpp's llama-quantize. matrix: always needs one.
struct Kind { const char * name; llama_ftype type; bool matrix; };
static const std::vector<Kind> KINDS = {
    { "Q4_0", LLAMA_FTYPE_MOSTLY_Q4_0, false }, { "Q4_1", LLAMA_FTYPE_MOSTLY_Q4_1, false }, { "Q5_0", LLAMA_FTYPE_MOSTLY_Q5_0, false }, { "Q5_1", LLAMA_FTYPE_MOSTLY_Q5_1, false }, { "Q8_0", LLAMA_FTYPE_MOSTLY_Q8_0, false },
    { "Q2_K", LLAMA_FTYPE_MOSTLY_Q2_K, false }, { "Q2_K_S", LLAMA_FTYPE_MOSTLY_Q2_K_S, true }, { "Q3_K_S", LLAMA_FTYPE_MOSTLY_Q3_K_S, false }, { "Q3_K_M", LLAMA_FTYPE_MOSTLY_Q3_K_M, false }, { "Q3_K_L", LLAMA_FTYPE_MOSTLY_Q3_K_L, false },
    { "Q4_K_S", LLAMA_FTYPE_MOSTLY_Q4_K_S, false }, { "Q4_K_M", LLAMA_FTYPE_MOSTLY_Q4_K_M, false }, { "Q5_K_S", LLAMA_FTYPE_MOSTLY_Q5_K_S, false }, { "Q5_K_M", LLAMA_FTYPE_MOSTLY_Q5_K_M, false }, { "Q6_K", LLAMA_FTYPE_MOSTLY_Q6_K, false },
    { "IQ1_S", LLAMA_FTYPE_MOSTLY_IQ1_S, true }, { "IQ1_M", LLAMA_FTYPE_MOSTLY_IQ1_M, true }, { "IQ2_XXS", LLAMA_FTYPE_MOSTLY_IQ2_XXS, true }, { "IQ2_XS", LLAMA_FTYPE_MOSTLY_IQ2_XS, true }, { "IQ2_S", LLAMA_FTYPE_MOSTLY_IQ2_S, true }, { "IQ2_M", LLAMA_FTYPE_MOSTLY_IQ2_M, true },
    { "IQ3_XXS", LLAMA_FTYPE_MOSTLY_IQ3_XXS, true }, { "IQ3_XS", LLAMA_FTYPE_MOSTLY_IQ3_XS, true }, { "IQ3_S", LLAMA_FTYPE_MOSTLY_IQ3_S, false }, { "IQ3_M", LLAMA_FTYPE_MOSTLY_IQ3_M, false }, { "IQ4_XS", LLAMA_FTYPE_MOSTLY_IQ4_XS, false }, { "IQ4_NL", LLAMA_FTYPE_MOSTLY_IQ4_NL, false },
    { "TQ1_0", LLAMA_FTYPE_MOSTLY_TQ1_0, false }, { "TQ2_0", LLAMA_FTYPE_MOSTLY_TQ2_0, false }, { "F16", LLAMA_FTYPE_MOSTLY_F16, false }, { "BF16", LLAMA_FTYPE_MOSTLY_BF16, false },
};
static std::string upper(std::string s) { for (char & c : s) c = (char) toupper((unsigned char) c); return s; }

static volatile sig_atomic_t stop = 0; static std::string part_path; // to be removed when somebody insists on stopping
static void on_stop(int) { if (stop++ && !part_path.empty()) unlink(part_path.c_str()); if (stop > 1) _exit(INTERRUPTED); }

// What llama.cpp says while it works: a line per tensor, warnings, and the size at the end.
static struct Watch { bool plan = false, tty = isatty(2); double mib = 0; int at = 0, of = 0; bool matrix_missing = false; std::string line, error; std::map<std::string, int> types; std::chrono::steady_clock::time_point t0, last; } watch;
static void take_line(const std::string & l, ggml_log_level level) {
    static const std::regex tensor("^\\[ *([0-9]+)/ *([0-9]+)\\] ([^ ]+)"), size("quant size *= *([0-9.]+) MiB"), to("\\(([a-zA-Z0-9_]+)\\)$"); std::smatch m;
    if (std::regex_search(l, m, size)) watch.mib = atof(m[1].str().c_str());
    if (l.find("will require an imatrix") != std::string::npos) { watch.matrix_missing = true; return; }
    if (std::regex_search(l, m, tensor)) {
        watch.at = std::stoi(m[1]); watch.of = std::stoi(m[2]); const std::string name = m[3]; if (watch.plan) { if (std::regex_search(l, m, to)) watch.types[upper(m[1])]++; return; }
        const auto now = std::chrono::steady_clock::now(); if (std::chrono::duration<double>(now - watch.last).count() < (watch.tty ? 0.2 : 20.0)) return;
        watch.last = now; fprintf(stderr, watch.tty ? "\r%d of %d tensors, %.0f s: %s\x1b[K" : "%d of %d tensors, %.0f s: %s\n", watch.at, watch.of, std::chrono::duration<double>(now - watch.t0).count(), printable(name, 80).c_str()); return;
    }
    if (level == GGML_LOG_LEVEL_ERROR) { if (l.find_first_not_of(" =") != std::string::npos) watch.error = l; }
    else if (level == GGML_LOG_LEVEL_WARN && !watch.plan) fprintf(stderr, "%shexed: note: %s\n", watch.tty ? "\r\x1b[K" : "", printable(l).c_str());
}
static void on_log(ggml_log_level level, const char * text, void *) {
    static ggml_log_level now = GGML_LOG_LEVEL_INFO; if (level != GGML_LOG_LEVEL_CONT) now = level;
    for (const char * p = text; *p; p++) { if (*p == '\n') { if (!watch.line.empty()) take_line(watch.line, now); watch.line.clear(); } else if (watch.line.size() < 2000) watch.line += *p; }
}

static uint64_t parse_size(const std::string & s) { // 15G, 700M; powers of ten, as files are shown
    char * e = nullptr; const double x = strtod(s.c_str(), &e); const std::string u = upper(e); const double k = u == "G" || u == "GB" ? 1e9 : u == "M" || u == "MB" ? 1e6 : 0;
    if (!(x > 0) || !k || x * k > 1e13) throw Refusal("--size takes a size such as 15G or 700M, not " + printable(s)); return (uint64_t) (x * k);
}
static std::vector<std::string> parts_of(const std::string & path) { // all files of a split model
    std::smatch m; static const std::regex r("^(.*)-([0-9]{5})-of-([0-9]{5})\\.gguf$", std::regex::icase); if (!std::regex_match(path, m, r)) return { path };
    std::vector<std::string> v; const int n = std::stoi(m[3]); if (std::stoi(m[2]) != 1) throw Refusal("name the first part of the model, " + printable(m[1].str() + "-00001-of-" + m[3].str() + ".gguf"));
    for (int i = 1; i <= n; i++) { char b[40]; snprintf(b, sizeof b, "-%05d-of-%05d.gguf", i, n); v.push_back(m[1].str() + b); if (access(v.back().c_str(), R_OK)) throw Refusal("a part of the model is missing: " + printable(v.back())); }
    return v;
}
static std::string stem_of(std::string s) { // without folder, ending, part and type
    s = s.substr(s.rfind('/') + 1); s = std::regex_replace(s, std::regex("(-00001-of-[0-9]{5})?\\.gguf$", std::regex::icase), ""); return std::regex_replace(s, std::regex("[-_.](BF16|FP16|F16|F32|FP32|(IQ|TQ|Q)[0-9]+(_[A-Z0-9]+)*)$", std::regex::icase), "");
}

// the parts of a split model that are there: an engram table in a part of its own may be missing
static std::vector<std::string> there_of(const std::string & m) {
    std::smatch s; std::vector<std::string> v; if (!std::regex_match(m, s, std::regex("^(.*)-00001-of-([0-9]{5})\\.gguf$", std::regex::icase))) return { m };
    for (int i = 1; i <= std::stoi(s[2]); i++) { char b[40]; snprintf(b, sizeof b, "-%05d-of-%s.gguf", i, s[2].str().c_str()); if (access((s[1].str() + b).c_str(), R_OK) == 0) v.push_back(s[1].str() + b); } return v;
}

// A drafter: another program altogether, only the options are read here.
static std::string file_text(const std::string & path) { FILE * f = fopen(path.c_str(), "rb"); if (!f) throw Refusal("cannot open --samples " + printable(path) + ": " + strerror(errno)); std::string s; char b[65536]; size_t n; while ((n = fread(b, 1, sizeof b, f)) > 0 && s.size() < (16u << 20)) s.append(b, n); fclose(f); return s; }
static int run_drafter(const std::string & in, const std::string & model, std::string table, const std::string & config, const std::vector<std::string> & samples, std::string out, int threads, const std::string & rank, const std::string & quant, bool dry) {
    DrafterJob j; if (!quant.empty()) { const std::string q = upper(quant); if (q != "Q4" && q != "Q8") throw Refusal("a drafter takes --quant Q8, which is the default, or Q4, about half as large; not " + printable(quant)); j.four = q == "Q4"; }
    if (in.size() > 4 && upper(in.substr(in.size() - 4)) == ".DF2" && !(model.empty() && table.empty() && config.empty() && samples.empty() && rank.empty())) throw Refusal("a .df2 file holds all that is needed; --for, --table, --config, --rank and --samples are for making one from the original weights");
    j.drafter = in; while (j.drafter.size() > 1 && j.drafter.back() == '/') j.drafter.pop_back(); j.config = config.empty() ? "" : expand_home(config); j.threads = threads; j.dry = dry; for (const auto & s : samples) j.samples.push_back(file_text(expand_home(s)));
    if (!rank.empty()) { if (rank != "512" && rank != "1024") throw Refusal("--rank takes 512 or 1024"); j.rank = atoi(rank.c_str()); } if (const char * d = getenv("HEXED_BREW_DUMP")) j.dump = d;
    if (!model.empty()) {
        const std::string m = expand_home(model); static model_info mi; char err[4400]; if (mi_read(m.c_str(), &mi, err, sizeof err)) throw Refusal("--for: " + printable(err)); if (!table.empty()) table = expand_home(table);
        bool engram = false; for (uint32_t i = 0; i < mi.layers && i < 256; i++) engram |= (mi.part[i] & MI_ENGRAM) != 0;
        if (engram && !mi.table && table.empty()) { // as hexed does: the one in the model's folder
            const std::string dir = m.find('/') == std::string::npos ? "." : m.substr(0, m.rfind('/')); std::vector<std::string> found; if (DIR * d = opendir(dir.c_str())) { while (const dirent * e = readdir(d)) { const std::string n = upper(e->d_name); if (n.find("ENGRAM") != std::string::npos && n.size() > 5 && n.substr(n.size() - 5) == ".GGUF") found.push_back(dir + "/" + e->d_name); } closedir(d); }
            if (found.size() != 1) throw Refusal("this main model needs its engram table: --table FILE.gguf"); table = found[0]; }
        if (table.empty()) j.main_model = parts_of(m); else { // the parts that are there; the table may stand for one that is not
            std::smatch s; if (std::regex_match(m, s, std::regex("^(.*)-00001-of-([0-9]{5})\\.gguf$", std::regex::icase))) for (int i = 1; i <= std::stoi(s[2]); i++) { char b[40]; snprintf(b, sizeof b, "-%05d-of-%s.gguf", i, s[2].str().c_str()); if (access((s[1].str() + b).c_str(), R_OK) == 0) j.main_model.push_back(s[1].str() + b); } else j.main_model.push_back(m);
            struct stat a, b; bool there = false; if (stat(table.c_str(), &b)) throw Refusal("cannot open --table " + printable(table) + ": " + strerror(errno)); for (const auto & p : j.main_model) there |= stat(p.c_str(), &a) == 0 && a.st_ino == b.st_ino && a.st_dev == b.st_dev; if (!there) j.main_model.push_back(table); }
    }
    if (out.empty()) { // summon keeps a drafter's original weights in a folder within that of the model; what hexed drafts with belongs beside the model, where it is found
        char real[PATH_MAX]; std::string s = realpath(j.drafter.c_str(), real) ? real : ""; struct stat st; if (!s.empty() && !stat(s.c_str(), &st) && !S_ISDIR(st.st_mode)) s.resize(s.rfind('/'));
        const size_t k = s.rfind('/'); if (k != std::string::npos && k) { const std::string dir = s.substr(0, k), name = s.substr(k + 1); for (const auto & x : kept_at(dir).drafters) if (x.file.compare(0, name.size() + 1, name + "/") == 0) { const size_t d = name.find("--"); out = dir + "/" + (d == std::string::npos ? name : name.substr(d + 2)) + (j.four ? "-Q4" : ""); break; } }
    }
    if (out.empty()) { std::string s = j.drafter; if (s == ".") { char w[4096]; if (getcwd(w, sizeof w)) s = std::string(w) + "/" + std::string(w).substr(std::string(w).rfind('/') + 1); } j.out = std::regex_replace(s, std::regex("\\.(safetensors|df2)$", std::regex::icase), "") + (j.four ? "-Q4" : ""); } else j.out = std::regex_replace(expand_home(out), std::regex("\\.(df2|books)$", std::regex::icase), "");
    return brew_drafter(j);
}

// one brew at a time; the lock goes with the process
static void only_one() {
    const char * run_dir = getenv("XDG_RUNTIME_DIR"); const std::string lock = (run_dir && *run_dir == '/' ? std::string(run_dir) : "/run/user/" + std::to_string(getuid())) + "/hexed-brew.lock"; const int lf = open(lock.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600); if (lf >= 0 && flock(lf, LOCK_EX | LOCK_NB)) throw Refusal("another hexed brew is running", ALREADY_RUNNING);
}

// The experts as the NPU reads them (cli/gguf_repacked.h). The engine program writes the file: only it knows kernels and padding.
static int run_repack(const std::string & in, std::string out) {
    static model_info mi; char err[4400]; if (mi_read(in.c_str(), &mi, err, sizeof err)) throw Refusal(printable(err)); if (mi.run == MI_QWEN4) throw Refusal("models with Qwen4 layers cannot be repacked yet", UNSUPPORTED);
    if (out.empty()) out = std::regex_replace(in, std::regex("(-00001-of-[0-9]{5})?\\.gguf$", std::regex::icase), "") + "-repacked.gguf"; else out = expand_home(out);
    const std::string program = engine_program(); if (access(program.c_str(), X_OK)) throw Refusal("this build has no engine program (hexed-engine is missing)", UNSUPPORTED); only_one();
    std::string a[] = { program, "--model", in, "--repack", out }; char * argv[6] = {}; for (int i = 0; i < 5; i++) argv[i] = &a[i][0]; fflush(stdout);
    signal(SIGINT, SIG_IGN); struct sigaction sa = {}; sa.sa_handler = on_stop; sigaction(SIGTERM, &sa, nullptr); /* not signal(): waitpid would go on, and the engine never hear of it */ const pid_t pid = fork(); if (pid < 0) throw Refusal(std::string("cannot start the engine program: ") + strerror(errno), ENGINE_FAILED);
    if (!pid) { signal(SIGINT, SIG_DFL); signal(SIGTERM, SIG_DFL); execv(argv[0], argv); _exit(127); } // Ctrl+C reaches it, too; it removes what it began
    int st = 0; for (bool told = false; waitpid(pid, &st, 0) < 0 && errno == EINTR;) if (stop && !told) { told = true; kill(pid, SIGTERM); }
    if (!WIFEXITED(st) || WEXITSTATUS(st) == 127) throw Refusal("the engine program broke off", ENGINE_FAILED); if (WEXITSTATUS(st)) return WEXITSTATUS(st); // it has said why
    printf("Start it: hexed here -m %s\n", printable(out).c_str()); return OK;
}

static int run(int argc, char ** argv) {
    std::string main_model, engram, config, rank; std::vector<std::string> samples; std::string quant, size, matrix, out, threads, buffer = "8192", devices = "cpu", hub, target, token; std::vector<std::string> single; bool requant = false, dry = false, resume = false, repack = false, two_stage = false; if (const char * t = getenv("HEXED_HF_TOKEN")) { token = t; unsetenv("HEXED_HF_TOKEN"); }
    const auto words = read_options(argc, argv, { { "--quant", &quant, nullptr }, { "--size", &size, nullptr }, { "--imatrix", &matrix, nullptr }, { "--out", &out, nullptr }, { "--tensor-type", nullptr, nullptr, &single }, { "--threads", &threads, nullptr }, { "--max-buffer-size", &buffer, nullptr }, { "--allow-requantize", nullptr, &requant },
        { "--convert-devices", &devices, nullptr }, { "--resume", nullptr, &resume }, { "--dry-run", nullptr, &dry }, { "--repack", nullptr, &repack }, { "--two-stage", nullptr, &two_stage }, { "--hf", &hub, nullptr }, { "--target", &target, nullptr }, { "--hf-token", &token, nullptr },
        { "--for", &main_model, nullptr }, { "--table", &engram, nullptr }, { "--config", &config, nullptr }, { "--rank", &rank, nullptr }, { "--samples", nullptr, nullptr, &samples } });
    if (!hub.empty() && !words.empty()) throw Refusal("a file and --hf are two different sources; give one of them");
    if (hub.empty() && (!target.empty() || !token.empty())) throw Refusal("--target and --hf-token need --hf");
    if (!hub.empty()) throw Refusal("brew cannot read from Hugging Face yet. Fetch the model first: hexed summon --hf " + printable(hub) + ", then brew the file", UNSUPPORTED);
    if (resume) throw Refusal("--resume is not part of this build yet", UNSUPPORTED);
    if (devices != "cpu") throw Refusal("--convert-devices takes only cpu so far", UNSUPPORTED);
    if (words.size() != 1) throw Refusal(words.empty() ? "which model? hexed brew MODEL.gguf --quant TYPE" : "one model at a time");
    const auto whole = [](const std::string & s, const char * name, long low, long high) { char * e; const long v = strtol(s.c_str(), &e, 10); if (*e || v < low || v > high) throw Refusal(std::string(name) + " takes a whole number from " + std::to_string(low) + " to " + std::to_string(high)); return v; };
    cpu_set_t set; const int all = sched_getaffinity(0, sizeof set, &set) ? 4 : CPU_COUNT(&set), nthread = threads.empty() ? all : (int) whole(threads, "--threads", 1, 512);
    if (two_stage) {
        if (repack || !quant.empty() || !size.empty() || !matrix.empty() || !single.empty() || requant || !main_model.empty() || !engram.empty() || !config.empty() || !rank.empty() || !samples.empty()) throw Refusal("--two-stage makes a file beside the model; only --out, --threads and --dry-run go with it");
        HeadJob j; j.model = expand_home(words[0]); struct stat s; if (stat(j.model.c_str(), &s)) throw Refusal("cannot open " + printable(j.model) + ": " + strerror(errno)); static model_info mi; char err[4400]; if (mi_read(j.model.c_str(), &mi, err, sizeof err)) throw Refusal(printable(err));
        for (const auto & p : there_of(j.model)) j.parts.push_back(p);
        j.out = out.empty() ? std::regex_replace(j.model, std::regex("(-00001-of-[0-9]{5})?\\.gguf$", std::regex::icase), "") + ".ts" : expand_home(out); j.threads = nthread; j.dry = dry; if (!dry) only_one(); return brew_head(j);
    }
    if (repack) {
        if (!quant.empty() || !size.empty() || !matrix.empty() || !single.empty() || requant || dry || !main_model.empty() || !engram.empty() || !config.empty() || !rank.empty() || !samples.empty() || !threads.empty()) throw Refusal("--repack keeps the model as it is; only --out goes with it");
        return run_repack(expand_home(words[0]), out);
    }
    if (looks_like_drafter(expand_home(words[0]))) {
        if (!size.empty() || !matrix.empty() || !single.empty() || requant) throw Refusal("--size, --imatrix, --tensor-type and --allow-requantize are for GGUF models. brew makes a drafter's files from safetensors: hexed brew DRAFTER.safetensors --for MODEL.gguf; whole models it cannot read as safetensors yet", UNSUPPORTED);
        return run_drafter(expand_home(words[0]), main_model, engram, config, samples, out, nthread, rank, quant, dry);
    }
    if (!main_model.empty() || !engram.empty() || !config.empty() || !rank.empty() || !samples.empty()) throw Refusal("--for, --table, --config, --rank and --samples belong to a drafter (a folder or a .safetensors file)");
    if (quant.empty() == size.empty()) throw Refusal("give either --quant TYPE or --size SIZE. To keep a model as it is, no brewing is needed");
    const std::string in = expand_home(words[0]); struct stat st; if (stat(in.c_str(), &st)) throw Refusal("cannot open " + printable(in) + ": " + strerror(errno));
    const std::vector<std::string> parts = parts_of(in);

    llama_model_quantize_params q = llama_model_quantize_default_params(); std::string label; const Kind * kind = nullptr;
    if (!quant.empty()) {
        std::string t = upper(quant); if (t == "Q3_K" || t == "Q4_K" || t == "Q5_K") t += "_M"; std::vector<std::string> names; for (const auto & k : KINDS) { names.push_back(k.name); if (t == k.name) kind = &k; }
        if (!kind) { const std::string n = nearest(t, names); std::string l; for (const auto & x : names) l += (l.empty() ? "" : " ") + x; throw Refusal("--quant does not know " + printable(quant) + (n.empty() ? "" : " (did you mean " + n + "?)") + ".\n  " + l); }
        q.ftype = kind->type; label = kind->name;
    } else { q.target_size = (int64_t) parse_size(size); q.ftype = LLAMA_FTYPE_MOSTLY_F16; label = upper(size); }
    q.nthread = nthread; q.max_buf_size = (size_t) whole(buffer, "--max-buffer-size", 16, 1 << 20) << 20; q.allow_requantize = requant;

    // the source: readable, whole, not quantized
    static model_info mi; char err[4400]; if (mi_read(in.c_str(), &mi, err, sizeof err)) throw Refusal(printable(err)); bool table = false; std::string small; std::map<std::string, uint64_t> width; uint64_t source = 0;
    for (const auto & p : parts) {
        if (stat(p.c_str(), &st) == 0) source += (uint64_t) st.st_size;
        gguf_init_params gp = { true, nullptr }; ggml_context * meta = nullptr; gp.ctx = &meta; gguf_context * g = gguf_init_from_file(p.c_str(), gp); if (!g) throw Refusal("cannot read " + printable(p));
        for (int64_t i = 0; i < gguf_get_n_tensors(g); i++) { const char * n = gguf_get_tensor_name(g, i); const ggml_type t = gguf_get_tensor_type(g, i); if (ggml_is_quantized(t) && small.empty()) small = ggml_type_name(t); table |= !strcmp(n, "per_layer_token_embd.weight"); if (const ggml_tensor * x = ggml_get_tensor(meta, n)) width[n] = (uint64_t) (x->ne[0] * x->ne[2] * x->ne[3]); }
        gguf_free(g); ggml_free(meta);
    }
    if (!small.empty() && !requant) throw Refusal("this model is quantized already (" + upper(small) + "). Quantizing it again loses more quality; use an F16 or BF16 file, or --allow-requantize");

    // single tensors
    std::vector<llama_model_tensor_override> over; std::vector<std::string> names; names.reserve(single.size() + 1);
    for (const auto & s : single) { const size_t k = s.rfind('='); ggml_type t = GGML_TYPE_COUNT; if (k != std::string::npos && k) for (int i = 0; i < GGML_TYPE_COUNT; i++) if (ggml_type_name((ggml_type) i) && upper(ggml_type_name((ggml_type) i)) == upper(s.substr(k + 1))) t = (ggml_type) i; if (t == GGML_TYPE_COUNT) throw Refusal("--tensor-type takes NAME=TYPE, for example token_embd=q8_0, not " + printable(s)); names.push_back(s.substr(0, k)); over.push_back({ names.back().c_str(), t }); }
    if (table && std::none_of(names.begin(), names.end(), [](const std::string & n) { return n.find("per_layer_token_embd") != std::string::npos; })) { names.push_back("per_layer_token_embd"); over.push_back({ names.back().c_str(), GGML_TYPE_BF16 }); fprintf(stderr, "hexed: note: the engram table stays in BF16, the only format proven in this engine. It is large\n"); }
    if (!over.empty()) { over.push_back({ nullptr, GGML_TYPE_COUNT }); q.tt_overrides = over.data(); }

    // the importance matrix: the one named, or one beside the model
    if (matrix.empty()) {
        const std::string dir = in.find('/') == std::string::npos ? "." : in.substr(0, in.rfind('/')); std::vector<std::string> found; for (const char * n : { "imatrix.gguf", "imatrix.dat" }) for (const std::string & s : { dir + "/" + n, dir + "/" + stem_of(in) + "." + n, dir + "/" + stem_of(in) + "-" + n }) if (access(s.c_str(), R_OK) == 0) found.push_back(s);
        if (found.size() > 1) throw Refusal("more than one importance matrix lies beside the model; name one with --imatrix"); if (!found.empty()) { matrix = found[0]; fprintf(stderr, "hexed: using the importance matrix beside the model: %s\n", printable(matrix).c_str()); }
    } else matrix = expand_home(matrix);
    common_imatrix im; std::map<std::string, std::vector<float>> values, acts, stats; std::vector<llama_model_imatrix_data> vd, ad, sd; std::vector<const char *> schema; std::vector<llama_model_kv_override> kv;
    if (!matrix.empty()) {
        if (access(matrix.c_str(), R_OK)) throw Refusal("cannot open --imatrix " + printable(matrix) + ": " + strerror(errno));
        if (!common_imatrix_load(matrix, im) || (!im.is_legacy && !im.has_metadata)) throw Refusal(printable(matrix) + " is not a readable importance matrix");
        size_t fit = 0; std::string wrong;
        for (const auto & [name, e] : im.entries) { // the same sums as in llama-quantize
            const size_t nc = e.counts.size(), ns = e.sums.size(); if (!nc || !ns) continue; const size_t w = ns / nc; auto & v = values[name]; v.resize(ns);
            const auto divide = [&](const std::vector<float> & from, std::vector<float> & to, float none) { for (size_t j = 0; j < nc; j++) { const float c = (float) e.counts[j]; for (size_t i = 0; i < w; i++) to[j * w + i] = c > 0 ? from[j * w + i] / c : none; } };
            if (!im.is_legacy) divide(e.sums, v, 1); else for (size_t i = 0; i < ns; i++) v[i] = e.counts[0] > 0 ? e.sums[i] / (float) e.counts[0] : e.sums[i];
            if (!e.activations.empty()) { auto & a = acts[name]; a.resize(e.activations.size()); if (!im.is_legacy) divide(e.activations, a, 0); else for (size_t i = 0; i < a.size(); i++) a[i] = e.counts[0] > 0 ? e.activations[i] / (float) e.counts[0] : e.activations[i]; }
            if (!e.stats.empty()) stats[name] = e.stats;
            const auto t = width.find(name); if (t != width.end()) { if (t->second == ns) fit++; else if (name.find("token_embd") == std::string::npos) wrong = name; }
        }
        if (!wrong.empty() || !fit) throw Refusal(printable(matrix) + " belongs to another model" + (wrong.empty() ? ": it names none of its tensors" : ": " + printable(wrong) + " has another size"));
        fprintf(stderr, "hexed: importance matrix: %zu of its %zu entries fit tensors of the model\n", fit, values.size());
        for (const auto & [n, v] : values) vd.push_back({ n.c_str(), v.data(), v.size() });
        vd.push_back({ nullptr, nullptr, 0 }); q.imatrix = vd.data();
        if (!acts.empty()) { for (const auto & [n, v] : acts) ad.push_back({ n.c_str(), v.data(), v.size() }); ad.push_back({ nullptr, nullptr, 0 }); q.activations = ad.data(); }
        if (!stats.empty()) { for (const auto & [n, v] : stats) sd.push_back({ n.c_str(), v.data(), v.size() }); sd.push_back({ nullptr, nullptr, 0 }); q.statistics = sd.data(); for (const auto & s : im.stats_schema) schema.push_back(s.c_str()); schema.push_back(nullptr); q.stats_schema = schema.data(); }
        // the notes llama-quantize leaves in the file; names only, no folders
        const auto text = [&](const char * k, const std::string & v) { llama_model_kv_override o = {}; snprintf(o.key, sizeof o.key, "%s", k); o.tag = LLAMA_KV_OVERRIDE_TYPE_STR; snprintf(o.val_str, sizeof o.val_str, "%s", v.substr(v.rfind('/') + 1).c_str()); kv.push_back(o); }; const auto number = [&](const char * k, int64_t v) { llama_model_kv_override o = {}; snprintf(o.key, sizeof o.key, "%s", k); o.tag = LLAMA_KV_OVERRIDE_TYPE_INT; o.val_i64 = v; kv.push_back(o); };
        text("quantize.imatrix.file", matrix); if (!im.datasets.empty()) text("quantize.imatrix.dataset", im.datasets[0]); number("quantize.imatrix.entries_count", (int64_t) values.size()); if (im.chunk_count > 0) number("quantize.imatrix.chunks_count", im.chunk_count);
        kv.push_back({}); q.kv_overrides = kv.data();
    }

    // where to
    if (out.empty()) out = (in.find('/') == std::string::npos ? "" : in.substr(0, in.rfind('/') + 1)) + stem_of(in) + "-" + label + ".gguf"; else out = expand_home(out);
    if (out.size() < 6 || upper(out.substr(out.size() - 5)) != ".GGUF") throw Refusal("--out has to end with .gguf"); if (lstat(out.c_str(), &st) == 0) throw Refusal(printable(out) + " is there already; it was not changed. Name another file with --out");

    llama_log_set(on_log, nullptr); llama_backend_init(); struct sigaction sa = {}; sa.sa_handler = on_stop; sigaction(SIGINT, &sa, nullptr); sigaction(SIGTERM, &sa, nullptr); q.abort_callback = [](void *) { return stop != 0; };
    const auto failed = [&](const char * doing) { if (stop) throw Refusal("stopped; nothing was kept", INTERRUPTED); throw Refusal(std::string(doing) + ": " + (watch.error.empty() ? "llama.cpp gives no reason" : printable(std::regex_replace(watch.error, std::regex("^.*failed to quantize: "), ""))), ENGINE_FAILED); };
    uint64_t planned = (uint64_t) std::max<int64_t>(0, q.target_size);
    if (size.empty() || dry) { // the plan; with --size it costs as much time as the work, so only when asked for
        watch.plan = true; llama_model_quantize_params p = q; p.dry_run = true; if (llama_model_quantize(in.c_str(), out.c_str(), &p)) failed("cannot plan"); watch.plan = false; planned = (uint64_t) (watch.mib * 1048576);
        std::string l; for (const auto & [t, n] : watch.types) l += (l.empty() ? "" : ", ") + std::to_string(n) + " " + t; printf("%s, %s, %s -> %s\n%d tensors: %s; the rest stays as it is\n", printable(mi.name).c_str(), printable(mi.arch).c_str(), gigabytes(source).c_str(), gigabytes(planned).c_str(), watch.of, l.empty() ? "none quantized" : l.c_str()); fflush(stdout);
    }
    if (matrix.empty() && (watch.matrix_missing || (kind && kind->matrix))) throw Refusal(label + " needs an importance matrix: --imatrix FILE");
    if (matrix.empty() && label.compare(0, 2, "IQ") == 0) fprintf(stderr, "hexed: note: without an importance matrix %s is clearly worse; --imatrix FILE names one\n", label.c_str());
    if (label.compare(0, 2, "TQ") == 0) fprintf(stderr, "hexed: note: hexed's engine cannot run %s; the file is only for other programs\n", label.c_str());
    if (dry) return OK;

    // one at a time, and enough room
    only_one();
    const std::string dir = out.find('/') == std::string::npos ? "." : out.substr(0, out.rfind('/') + 1); struct statvfs v; if (statvfs(dir.c_str(), &v)) throw Refusal("cannot use the folder " + printable(dir) + ": " + strerror(errno)); const uint64_t room = (uint64_t) v.f_bavail * v.f_frsize;
    if (room < planned + 5000000000ull) throw Refusal("not enough room: " + gigabytes(planned + 5000000000ull) + " needed, 5 GB of it to stay free; " + gigabytes(room) + " are free");
    part_path = out + ".part"; if (lstat(part_path.c_str(), &st) == 0) { if (!S_ISREG(st.st_mode)) throw Refusal(printable(part_path) + " is in the way"); unlink(part_path.c_str()); } // left by an earlier run; it cannot be gone on with
    watch.t0 = watch.last = std::chrono::steady_clock::now();
    if (llama_model_quantize(in.c_str(), part_path.c_str(), &q)) { if (watch.tty) fputs("\r\x1b[K", stderr); unlink(part_path.c_str()); failed("brewing failed"); }
    if (watch.tty) fputs("\r\x1b[K", stderr); const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - watch.t0).count();
    // whole and readable, then it gets its name
    static model_info mo; if (mi_read(part_path.c_str(), &mo, err, sizeof err)) { unlink(part_path.c_str()); throw Refusal("the result cannot be read: " + printable(err), ENGINE_FAILED); }
    const int f = open(part_path.c_str(), O_RDONLY | O_CLOEXEC); if (f < 0 || fsync(f) || syscall(SYS_renameat2, AT_FDCWD, part_path.c_str(), AT_FDCWD, out.c_str(), RENAME_NOREPLACE)) throw Refusal("cannot finish " + printable(out) + ": " + strerror(errno) + "; the result is in " + printable(part_path), ENGINE_FAILED);
    part_path.clear(); fstat(f, &st); close(f); printf("wrote %s: %s in %.0f s\n", printable(out).c_str(), gigabytes((uint64_t) st.st_size).c_str(), took);
    ask_engine(mo, out); if (mo.run) printf("Start it: hexed here -m %s\n", printable(out).c_str()); else printf("hexed itself cannot run it: %s\n", printable(mo.why, 390).c_str()); return OK;
}
int main(int argc, char ** argv) {
    try { return run(argc, argv); }
    catch (const Refusal & e) { drop_unfinished_drafter(); fflush(stdout); fprintf(stderr, "hexed: %s\n", e.what()); return e.code; }
    catch (const std::exception & e) { fflush(stdout); if (!part_path.empty()) unlink(part_path.c_str()); drop_unfinished_drafter(); fprintf(stderr, "hexed: internal error: %s\n", e.what()); return ENGINE_FAILED; }
}
