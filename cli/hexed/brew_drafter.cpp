// "hexed brew DRAFTER.safetensors --for MODEL.gguf": the files hexed drafts with, NAME.df2 and NAME.books, from a DFlash2 drafter as it was published (config.json and safetensors).
// Every size comes from the drafter's own files; nothing here knows a particular model. The main model gives three things: its embedding, its output layer, and,
// run by llama.cpp over a few sample texts, the inner values the drafter reads. With those the drafter itself is run here, and what comes out at its end
// decides how the output layer (all tokens x width) is best squeezed through 512 numbers. That only finds candidates: the engine scores them exactly.
#include "brew_drafter.h"
#include "brew_samples.h"
#include "df2_file.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <csignal>
#include <fcntl.h>
#include <functional>
#include <linux/fs.h>
#include <memory>
#include <map>
#include <numeric>
#include <omp.h>
#include <set>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace hexed {
namespace {

typedef std::vector<float> Floats;
[[noreturn]] void refuse(const std::string & s, int code = REFUSED) { throw Refusal(s, code); }
std::string num(uint64_t n) { return std::to_string(n); }
struct Clock { std::chrono::steady_clock::time_point t = std::chrono::steady_clock::now(); double s() const { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); } };
void say(const std::string & s) { fprintf(stderr, "hexed: %s\n", s.c_str()); }

// ---- files ----
struct Mapped {
    const uint8_t * p = nullptr; size_t n = 0;
    explicit Mapped(const std::string & path) {
        const int f = open(path.c_str(), O_RDONLY | O_CLOEXEC); struct stat s; if (f < 0 || fstat(f, &s)) { const int e = errno; if (f >= 0) close(f); refuse("cannot open " + printable(path) + ": " + strerror(e)); }
        if (!S_ISREG(s.st_mode) || s.st_size < 1) { close(f); refuse(printable(path) + " is not a file with contents"); }
        void * m = mmap(nullptr, (size_t) s.st_size, PROT_READ, MAP_PRIVATE, f, 0); close(f); if (m == MAP_FAILED) refuse("cannot map " + printable(path)); p = (const uint8_t *) m; n = (size_t) s.st_size;
    }
    ~Mapped() { if (p) munmap((void *) p, n); }
    Mapped(const Mapped &) = delete; Mapped & operator=(const Mapped &) = delete;
};
enum class Kind { BF16, F16, F32 };
struct Tensor {
    Kind kind = Kind::BF16; std::vector<uint64_t> shape; const uint8_t * p = nullptr;
    size_t width() const { return kind == Kind::F32 ? 4 : 2; }
    void read(uint64_t at, uint64_t n, float * to) const { // numbers at ... at + n - 1
        const uint8_t * q = p + at * width();
        if (kind == Kind::BF16) for (uint64_t i = 0; i < n; i++) { uint16_t v; memcpy(&v, q + 2 * i, 2); const uint32_t u = (uint32_t) v << 16; memcpy(to + i, &u, 4); }
        else if (kind == Kind::F16) for (uint64_t i = 0; i < n; i++) { uint16_t v; memcpy(&v, q + 2 * i, 2); to[i] = ggml_fp16_to_fp32(v); }
        else memcpy(to, q, 4 * n);
    }
};
std::string shape_text(const std::vector<uint64_t> & s) { std::string t; for (uint64_t v : s) t += (t.empty() ? "" : " x ") + num(v); return t.empty() ? "a single number" : t; }

struct Source { // the drafter as published
    std::vector<std::unique_ptr<Mapped>> files; std::map<std::string, Tensor> tensors; std::set<std::string> used; json config; std::string where;
    void add_file(const std::string & path) {
        files.push_back(std::make_unique<Mapped>(path)); const Mapped & f = *files.back(); uint64_t n; if (f.n < 8) refuse(printable(path) + " is not a safetensors file"); memcpy(&n, f.p, 8);
        if (n > (100u << 20) || n > f.n - 8) refuse(printable(path) + " is not a safetensors file"); const json h = json::parse(f.p + 8, f.p + 8 + n, nullptr, false); if (!h.is_object()) refuse(printable(path) + " is not a safetensors file");
        const uint64_t room = f.n - 8 - n;
        for (const auto & [name, t] : h.items()) {
            if (name == "__metadata__") continue; Tensor x; uint64_t a = 0, b = 0, count = 1; const std::string bad = printable(path) + ": the entry of " + printable(name) + " is damaged";
            try { const std::string k = t.at("dtype"); if (k == "BF16") x.kind = Kind::BF16; else if (k == "F16") x.kind = Kind::F16; else if (k == "F32") x.kind = Kind::F32; else refuse("the drafter's " + printable(name) + " is stored as " + printable(k) + "; brew needs the original weights (BF16, F16 or F32)", UNSUPPORTED);
                x.shape = t.at("shape").get<std::vector<uint64_t>>(); a = t.at("data_offsets").at(0); b = t.at("data_offsets").at(1); } catch (const json::exception &) { refuse(bad); }
            for (uint64_t v : x.shape) { if (v > (1ull << 32) || (v && count > (1ull << 40) / v)) refuse(bad); count *= v; } if (a > b || b > room || b - a != count * x.width()) refuse(bad);
            x.p = f.p + 8 + n + a; if (!tensors.emplace(name, x).second) refuse(printable(name) + " is in the drafter twice");
        }
    }
    const Tensor & need(const std::string & name, const std::vector<uint64_t> & shape) { // once each, so that what is left over shows
        const auto t = tensors.find(name); if (t == tensors.end()) refuse("the drafter has no " + printable(name) + "; that part of a DFlash2 drafter is missing", UNSUPPORTED);
        if (t->second.shape != shape) refuse("the drafter's " + printable(name) + " is " + shape_text(t->second.shape) + ", its other parts and config.json ask for " + shape_text(shape)); used.insert(name); return t->second;
    }
    const Tensor * find(const std::string & name) const { const auto t = tensors.find(name); return t == tensors.end() ? nullptr : &t->second; }
};
json read_json(const std::string & path) { const Mapped f(path); if (f.n > (64u << 20)) refuse(printable(path) + " is too large"); json j = json::parse(f.p, f.p + f.n, nullptr, false); if (!j.is_object()) refuse(printable(path) + " cannot be read as JSON"); return j; }
void open_weights(Source & s, const std::string & path, bool folder, const std::string & dir);
void open_source(Source & s, const std::string & path, std::string config) {
    struct stat st; if (stat(path.c_str(), &st)) refuse("cannot open " + printable(path) + ": " + strerror(errno)); const bool folder = S_ISDIR(st.st_mode);
    const std::string dir = folder ? path : path.find('/') == std::string::npos ? "." : path.substr(0, path.rfind('/')); s.where = path;
    if (config.empty()) config = dir + "/config.json"; if (access(config.c_str(), R_OK) == 0) s.config = read_json(config);
    if (!s.config.is_object()) refuse("the drafter's config.json is missing. It defines the drafter: which layers of the main model it reads, its mask token and more, and the weights do not tell. Fetch it from where the drafter was published and put it beside the file, or name it with --config FILE");
    open_weights(s, path, folder, dir);
}
void open_weights(Source & s, const std::string & path, bool folder, const std::string & dir) {
    if (!folder) { s.add_file(path); return; }
    const std::string index = dir + "/model.safetensors.index.json"; if (access(index.c_str(), R_OK)) { s.add_file(dir + "/model.safetensors"); return; }
    std::set<std::string> names; const json j = read_json(index); if (!j.contains("weight_map") || !j["weight_map"].is_object()) refuse(printable(index) + " names no files");
    for (const auto & [t, f] : j["weight_map"].items()) { if (!f.is_string() || f.get<std::string>().find('/') != std::string::npos || f.get<std::string>().empty()) refuse(printable(index) + " names a file outside its folder"); names.insert(f.get<std::string>()); }
    for (const auto & n : names) s.add_file(dir + "/" + n);
}

// ---- what kind of drafter, and its size ----
df2::Shape shape_of(const Source & s) {
    const json & c = s.config, d = c.contains("dflash_config") && c["dflash_config"].is_object() ? c["dflash_config"] : json::object();
    std::string arch = "an unknown kind of model"; if (c.contains("architectures") && c["architectures"].is_array() && !c["architectures"].empty() && c["architectures"][0].is_string()) arch = c["architectures"][0];
    const bool sel = s.find("candidate_selector.hidden_projection.weight"), conv = s.find("layers.0.attention_conv.kernel_projection.weight");
    if (!sel || !conv) refuse("this is " + (sel || conv || d.empty() ? "" : std::string("a DFlash drafter of the first generation, ")) + printable(arch) + ". brew converts DFlash2 drafters, the kind hexed's engine drafts with; "
        "drafters of other kinds (DFlash 1, DSpark, EAGLE, MTP heads, small complete models) work differently and cannot be made into one", UNSUPPORTED);
    if (d.empty()) refuse("the config.json beside the weights does not define this drafter: it has no dflash_config. Name the right one with --config FILE");
    const auto dim = [&](const char * name, size_t k) { const Tensor * t = s.find(name); if (!t || t->shape.size() <= k) refuse(std::string("the drafter has no usable ") + name); if (!t->shape[k] || t->shape[k] > (1u << 24)) refuse(std::string("the drafter's ") + name + " has an impossible size"); return (uint32_t) t->shape[k]; };
    const auto at = [&](const char * key) -> json { if (d.contains(key) && !d[key].is_null()) return d[key]; if (c.contains(key) && !c[key].is_null()) return c[key]; return nullptr; };
    const auto whole = [&](const char * key, long long none) { const json v = at(key); if (v.is_null()) { if (none < 0) refuse(std::string("the drafter's config.json does not give ") + key); return (uint32_t) none; } if (!v.is_number_integer() || v.get<long long>() < 0 || v.get<long long>() > (1 << 30)) refuse(std::string("config.json: ") + key + " is not a usable number"); return (uint32_t) v.get<long long>(); };
    const auto real = [&](const char * key, double none) { const json v = at(key); if (v.is_null()) return none; if (!v.is_number() || !std::isfinite(v.get<double>()) || v.get<double>() <= 0) refuse(std::string("config.json: ") + key + " is not a usable number"); return v.get<double>(); };
    df2::Shape h; h.width = dim("norm.weight", 0); while (s.find("layers." + num(h.layers) + ".input_layernorm.weight")) if (++h.layers > 256) refuse("the drafter has too many layers");
    h.head = dim("layers.0.self_attn.q_norm.weight", 0); const uint32_t q = dim("layers.0.self_attn.q_proj.weight", 0), kv = dim("layers.0.self_attn.k_proj.weight", 0); h.heads = q / h.head; h.kv_heads = kv / h.head; h.ff = dim("layers.0.mlp.up_proj.weight", 0);
    h.sel_rank = dim("candidate_selector.hidden_projection.weight", 0); h.vocab = dim("candidate_selector.predecessor_codebook", 0); const uint32_t cr = dim("layers.0.attention_conv.kernel_projection.weight", 0);
    if (!h.kv_heads || h.heads * h.head != q || h.kv_heads * h.head != kv || h.heads % h.kv_heads || h.head % 2) refuse("the drafter's attention heads do not add up: " + num(q) + " and " + num(kv) + " outputs in heads of " + num(h.head));
    h.conv_group = whole("conv_group_size", -1); if (!h.conv_group || h.width % h.conv_group || h.width / h.conv_group * 4 != cr) refuse("the drafter's convolutions do not fit conv_group_size " + num(h.conv_group) + " of config.json");
    const json t = at("target_layer_ids"); if (!t.is_array() || t.empty() || t.size() > df2::MAX_TAPS) refuse("the drafter's config.json does not say which layers of the main model it reads (target_layer_ids)");
    for (const auto & v : t) { if (!v.is_number_integer() || v.get<long long>() < 0 || v.get<long long>() > 4096) refuse("config.json: target_layer_ids holds something that is no layer"); h.taps.push_back(v.get<uint32_t>()); }
    h.block = whole("block_size", -1); h.top_k = whole("selector_top_k", -1); h.mask = whole("mask_token_id", -1); if (h.block < 2 || h.block > 64 || h.top_k < 1 || h.top_k > 1024 || h.mask >= h.vocab) refuse("config.json: block_size, selector_top_k or mask_token_id is out of range");
    // the two numbers config.json has to agree with, and what changes the calculation
    for (const auto & [key, is] : std::map<const char *, uint32_t>{ { "hidden_size", h.width }, { "num_hidden_layers", h.layers }, { "num_attention_heads", h.heads }, { "num_key_value_heads", h.kv_heads }, { "head_dim", h.head }, { "intermediate_size", h.ff }, { "vocab_size", h.vocab }, { "draft_vocab_size", h.vocab }, { "selector_rank", h.sel_rank } })
        if (whole(key, is) != is) refuse(std::string("config.json says ") + key + " " + num(whole(key, is)) + ", the weights say " + num(is) + "; they do not belong together");
    const auto unusual = [&](const std::string & what) { refuse("the drafter uses " + what + ", which this converter does not know yet", UNSUPPORTED); };
    if (whole("conv_kernel_size", 2) != 2) unusual("convolutions over " + num(whole("conv_kernel_size", 2)) + " tokens"); if (!at("hidden_act").is_null() && at("hidden_act") != "silu") unusual("the activation " + printable(at("hidden_act").dump()));
    for (const char * k : { "final_logit_softcapping", "attention_value_scale", "projector_type", "attention_sink_bias", "use_gemma_norm", "has_embed_tokens", "attention_bias", "tie_word_embeddings" }) { const json v = at(k); if (!v.is_null() && v != false && v != 0) unusual(std::string(k) + " = " + printable(v.dump())); }
    if (const json v = at("aux_hidden_state"); !v.is_null() && v != "hc_mean" && v != "hc_mix") unusual("the inner values " + printable(v.dump()));
    if (const json v = at("attention_mode"); !v.is_null() && v != "gqa") unusual("the attention " + printable(v.dump()));
    static const std::set<std::string> known = { "block_size", "target_layer_ids", "num_target_layers", "mask_token_id", "mask_token", "attention_mode", "aux_hidden_state", "conv_kernel_size", "conv_group_size", "selector_rank", "selector_top_k", "selector_softcap_mode", "output_multiplier", "final_logit_softcapping", "projector_type", "attention_sink_bias", "attention_value_scale", "input_embedding_scale", "causal", "use_swa", "swa_window_size" };
    for (const auto & [k, v] : d.items()) if (!known.count(k) && !v.is_null() && v != false) unusual("a setting named " + printable(k));
    json r = json::object(); for (const char * k : { "rope_parameters", "rope_scaling" }) if (r.empty() && c.contains(k) && c[k].is_object()) r = c[k];
    if (const std::string kind = r.value("rope_type", std::string("default")); kind != "default") unusual("rotary positions of the kind " + printable(kind)); if (r.value("partial_rotary_factor", 1.0) != 1.0 || real("partial_rotary_factor", 1) != 1) unusual("rotary positions over a part of a head");
    h.theta = (float) (r.contains("rope_theta") && r["rope_theta"].is_number() ? r["rope_theta"].get<double>() : real("rope_theta", 10000)); h.eps = (float) real("rms_norm_eps", 1e-6); h.logit_scale = (float) real("output_multiplier", 1); h.embd_scale = (float) real("input_embedding_scale", 1);
    // the window: all layers alike, or none
    std::set<std::string> kinds; if (c.contains("layer_types") && c["layer_types"].is_array()) for (const auto & v : c["layer_types"]) if (v.is_string()) kinds.insert(v.get<std::string>()); if (kinds.size() > 1) unusual("a sliding window in some of its layers only");
    const bool swa = at("use_swa") == true || (at("use_sliding_window") == true && (kinds.empty() || kinds.count("sliding_attention"))); h.window = swa ? whole("swa_window_size", whole("sliding_window", 0)) : 0;
    const json cz = c.contains("is_causal") && !c["is_causal"].is_null() ? c["is_causal"] : at("causal"); h.causal = cz == true; return h;
}

struct Layer { const Tensor *in, *post, *ab, *mb, *qn, *kn, *m[df2::PER]; };
struct Drafter {
    df2::Shape s; std::vector<Layer> layers; const Tensor *fc, *hidden_norm, *norm, *select, *before, *after;
    explicit Drafter(Source & f) : s(shape_of(f)) {
        const uint64_t d = s.width, q = s.heads * s.head, kv = s.kv_heads * s.head, c = d / s.conv_group * 4; fc = &f.need("fc.weight", { d, d * s.taps.size() }); hidden_norm = &f.need("hidden_norm.weight", { d }); norm = &f.need("norm.weight", { d });
        select = &f.need("candidate_selector.hidden_projection.weight", { s.sel_rank, d }); before = &f.need("candidate_selector.predecessor_codebook", { s.vocab, s.sel_rank }); after = &f.need("candidate_selector.successor_codebook", { s.vocab, s.sel_rank });
        for (uint32_t l = 0; l < s.layers; l++) { const std::string p = "layers." + num(l) + "."; Layer y; y.in = &f.need(p + "input_layernorm.weight", { d }); y.post = &f.need(p + "post_attention_layernorm.weight", { d }); y.ab = &f.need(p + "attention_conv.base_kernel", { 2, 2, d }); y.mb = &f.need(p + "mlp_conv.base_kernel", { 2, 2, d });
            y.qn = &f.need(p + "self_attn.q_norm.weight", { s.head }); y.kn = &f.need(p + "self_attn.k_norm.weight", { s.head }); y.m[SC3_DF2_AP] = &f.need(p + "attention_conv.kernel_projection.weight", { c, d }); y.m[SC3_DF2_MP] = &f.need(p + "mlp_conv.kernel_projection.weight", { c, d });
            y.m[SC3_DF2_Q] = &f.need(p + "self_attn.q_proj.weight", { q, d }); y.m[SC3_DF2_K] = &f.need(p + "self_attn.k_proj.weight", { kv, d }); y.m[SC3_DF2_V] = &f.need(p + "self_attn.v_proj.weight", { kv, d }); y.m[SC3_DF2_O] = &f.need(p + "self_attn.o_proj.weight", { d, q });
            y.m[SC3_DF2_UP] = &f.need(p + "mlp.up_proj.weight", { s.ff, d }); y.m[SC3_DF2_GATE] = &f.need(p + "mlp.gate_proj.weight", { s.ff, d }); y.m[SC3_DF2_DOWN] = &f.need(p + "mlp.down_proj.weight", { d, s.ff }); layers.push_back(y); }
        for (const auto & [name, t] : f.tensors) if (!f.used.count(name)) refuse("the drafter has a part this converter does not know: " + printable(name) + " (" + shape_text(t.shape) + ")", UNSUPPORTED);
    }
};

// ---- the main model's file: embedding and output layer, row by row ----
struct Rows { ggml_type type = GGML_TYPE_F32; const uint8_t * p = nullptr; size_t step = 0; int64_t width = 0, rows = 0;
    void read(int64_t r, float * to) const { const uint8_t * q = p + (size_t) r * step; if (type == GGML_TYPE_F32) memcpy(to, q, (size_t) width * 4); else ggml_get_type_traits(type)->to_float(q, to, width); } };
struct Target {
    std::vector<std::unique_ptr<Mapped>> files; Rows embd, out; std::string arch, name;
    explicit Target(const std::vector<std::string> & parts) {
        for (size_t i = 0; i < parts.size(); i++) {
            files.push_back(std::make_unique<Mapped>(parts[i])); ggml_context * c = nullptr; gguf_init_params gp = { true, &c }; gguf_context * g = gguf_init_from_file(parts[i].c_str(), gp); if (!g) refuse(printable(parts[i]) + " is not a readable GGUF file");
            const auto text = [&](const char * k) { const int64_t n = gguf_find_key(g, k); return n >= 0 && gguf_get_kv_type(g, n) == GGUF_TYPE_STRING ? std::string(gguf_get_val_str(g, n)) : std::string(); }; if (!i) { arch = text("general.architecture"); name = text("general.name"); }
            const auto take = [&](const char * n, Rows & r) { const int64_t id = gguf_find_tensor(g, n); const ggml_tensor * t = ggml_get_tensor(c, n); if (id < 0 || !t) return; r = { t->type, files.back()->p + gguf_get_data_offset(g) + gguf_get_tensor_offset(g, id), ggml_row_size(t->type, t->ne[0]), t->ne[0], t->ne[1] };
                if (r.p + (size_t) r.rows * r.step > files.back()->p + files.back()->n) refuse(printable(parts[i]) + " ends too early"); if (r.type != GGML_TYPE_F32 && !ggml_get_type_traits(r.type)->to_float) refuse(std::string("cannot read ") + n + " as " + ggml_type_name(r.type), UNSUPPORTED); };
            take("token_embd.weight", embd); take("output.weight", out); gguf_free(g); ggml_free(c); }
        if (!embd.p) refuse("the main model has no token_embd.weight"); if (!out.p) out = embd; // one matrix for both
    }
};

// ---- products ----
typedef float v4 __attribute__((vector_size(16)));
inline v4 load(const float * p) { v4 v; memcpy(&v, p, 16); return v; }
inline float sum(v4 v) { return v[0] + v[1] + v[2] + v[3]; }
// up to 4 rows of weights with up to 4 inputs: out[input][row]
void dots(const float * w, int64_t cols, int rows, const float * x, int inputs, float * out, int64_t step) {
    const int64_t c4 = cols & ~3ll;
    if (rows == 4 && inputs == 4) { v4 a[4][4] = {}; for (int64_t k = 0; k < c4; k += 4) { const v4 w0 = load(w + k), w1 = load(w + cols + k), w2 = load(w + 2 * cols + k), w3 = load(w + 3 * cols + k); for (int i = 0; i < 4; i++) { const v4 v = load(x + i * cols + k); a[i][0] += w0 * v; a[i][1] += w1 * v; a[i][2] += w2 * v; a[i][3] += w3 * v; } }
        for (int i = 0; i < 4; i++) for (int r = 0; r < 4; r++) { float s = sum(a[i][r]); for (int64_t k = c4; k < cols; k++) s += w[r * cols + k] * x[i * cols + k]; out[i * step + r] = s; } return; }
    for (int i = 0; i < inputs; i++) for (int r = 0; r < rows; r++) { v4 a = {}; for (int64_t k = 0; k < c4; k += 4) a += load(w + r * cols + k) * load(x + i * cols + k); float s = sum(a); for (int64_t k = c4; k < cols; k++) s += w[r * cols + k] * x[i * cols + k]; out[i * step + r] = s; }
}
// y[inputs][rows] = x[inputs][cols] times each row, which get(r, to) brings as floats
template <class Get> void product(int64_t rows, int64_t cols, const Get & get, const float * x, int64_t inputs, float * y) {
    #pragma omp parallel
    { Floats w((size_t) (4 * cols));
      #pragma omp for schedule(dynamic, 8)
      for (int64_t b = 0; b < (rows + 3) / 4; b++) { const int64_t r = b * 4; const int n = (int) std::min<int64_t>(4, rows - r); for (int k = 0; k < n; k++) get(r + k, &w[(size_t) (k * cols)]); for (int64_t i = 0; i < inputs; i += 4) dots(w.data(), cols, n, x + i * cols, (int) std::min<int64_t>(4, inputs - i), y + i * rows + r, rows); } }
}
Floats mul(const Tensor & t, const Floats & x) { const int64_t rows = (int64_t) t.shape[0], cols = (int64_t) t.shape[1], n = (int64_t) x.size() / cols; Floats y((size_t) (n * rows)); product(rows, cols, [&](int64_t r, float * to) { t.read((uint64_t) (r * cols), (uint64_t) cols, to); }, x.data(), n, y.data()); return y; }

// ---- the drafter ----
struct Context { int n = 0; std::vector<Floats> k, v; }; // of a text: each layer's keys and values of all its tokens
struct Runner {
    const Drafter & f; const df2::Shape & s; std::vector<double> turn;
    explicit Runner(const Drafter & d) : f(d), s(d.s) { for (uint32_t i = 0; i < s.head / 2; i++) turn.push_back(std::pow((double) s.theta, -2.0 * i / s.head)); }
    void rms(Floats & x, uint32_t n, const Tensor & g) const { Floats b(n); g.read(0, n, b.data());
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < x.size() / n; i++) { float * p = &x[i * n]; double q = 0; for (uint32_t k = 0; k < n; k++) q += (double) p[k] * p[k]; const float m = (float) (1 / std::sqrt(q / n + s.eps)); for (uint32_t k = 0; k < n; k++) p[k] *= m * b[k]; } }
    template <class At> void rope(Floats & x, uint32_t heads, const At & at) const { const uint32_t h = s.head / 2, row = heads * s.head;
        #pragma omp parallel for schedule(static)
        for (size_t t = 0; t < x.size() / row; t++) for (uint32_t i = 0; i < h; i++) { const double a = (double) at(t) * turn[i]; const float c = (float) std::cos(a), n = (float) std::sin(a); for (uint32_t k = 0; k < heads; k++) { float * v = &x[t * row + k * s.head]; const float p = v[i], q = v[i + h]; v[i] = p * c - q * n; v[i + h] = p * n + q * c; } } }
    Floats conv(const Floats & x, const Floats & dyn, const Tensor & base, int side) const { // each token and the one before it in its block
        const uint32_t d = s.width, g = d / s.conv_group; Floats b(2 * d), y(x.size()); base.read((uint64_t) side * 2 * d, 2 * d, b.data());
        #pragma omp parallel for schedule(static)
        for (size_t t = 0; t < x.size() / d; t++) { const float * c = &dyn[t * 4 * g + (size_t) side * 2 * g], * now = &x[t * d], * old = t % s.block ? now - d : nullptr; float * to = &y[t * d]; for (uint32_t k = 0; k < d; k++) { float v = (c[k / s.conv_group] + b[k]) * now[k]; if (old) v += (c[g + k / s.conv_group] + b[d + k]) * old[k]; to[k] = v; } }
        return y; }
    Context read(const Floats & taps) const { Floats x = mul(*f.fc, taps); rms(x, s.width, *f.hidden_norm); Context c; c.n = (int) (x.size() / s.width);
        for (const Layer & y : f.layers) { Floats k = mul(*y.m[SC3_DF2_K], x), v = mul(*y.m[SC3_DF2_V], x); rms(k, s.head, *y.kn); rope(k, s.kv_heads, [](size_t t) { return t; }); c.k.push_back(std::move(k)); c.v.push_back(std::move(v)); } return c; }
    // the last values of blocks that begin at these places; x: the blocks' embeddings
    void draft(const Context & c, const std::vector<int> & at, Floats & x) const {
        const uint32_t B = s.block, H = s.head; const float scale = 1 / std::sqrt((float) H); const auto pos = [&](size_t t) { return at[t / B] + (int) (t % B); };
        for (size_t l = 0; l < f.layers.size(); l++) { const Layer & y = f.layers[l]; Floats z = x; rms(z, s.width, *y.in); Floats dyn = mul(*y.m[SC3_DF2_AP], z); z = conv(z, dyn, *y.ab, 0);
            Floats q = mul(*y.m[SC3_DF2_Q], z), k = mul(*y.m[SC3_DF2_K], z), v = mul(*y.m[SC3_DF2_V], z); rms(q, H, *y.qn); rms(k, H, *y.kn); rope(q, s.heads, pos); rope(k, s.kv_heads, pos); Floats o(q.size());
            #pragma omp parallel
            { Floats w;
              #pragma omp for schedule(dynamic, 4)
              for (size_t t = 0; t < at.size() * B; t++) { const size_t first = t / B * B; const int p = at[t / B], own = s.causal ? (int) (t % B) + 1 : (int) B, low = s.window ? std::max(0, p + (int) (t % B) - (int) s.window + 1) : 0, old = p - low, m = old + own; w.resize((size_t) m);
                for (uint32_t h = 0; h < s.heads; h++) { const uint32_t kh = h / (s.heads / s.kv_heads); const float * a = &q[(t * s.heads + h) * H]; float top = -1e30f; float * to = &o[(t * s.heads + h) * H];
                    const auto of = [&](const Floats & past, const Floats & block, int i) { return i < old ? &past[((size_t) (low + i) * s.kv_heads + kh) * H] : &block[((first + (size_t) (i - old)) * s.kv_heads + kh) * H]; };
                    for (int i = 0; i < m; i++) { const float * b = of(c.k[l], k, i); float u = 0; for (uint32_t e = 0; e < H; e++) u += a[e] * b[e]; w[(size_t) i] = u * scale; top = std::max(top, w[(size_t) i]); }
                    float all = 0; for (float & u : w) all += u = std::exp(u - top); for (uint32_t e = 0; e < H; e++) to[e] = 0;
                    for (int i = 0; i < m; i++) { const float * b = of(c.v[l], v, i), u = w[(size_t) i] / all; for (uint32_t e = 0; e < H; e++) to[e] += u * b[e]; } } } }
            z = conv(mul(*y.m[SC3_DF2_O], o), dyn, *y.ab, 1); for (size_t i = 0; i < x.size(); i++) x[i] += z[i];
            z = x; rms(z, s.width, *y.post); dyn = mul(*y.m[SC3_DF2_MP], z); z = conv(z, dyn, *y.mb, 0); Floats u = mul(*y.m[SC3_DF2_UP], z); const Floats g = mul(*y.m[SC3_DF2_GATE], z);
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < u.size(); i++) u[i] *= g[i] / (1 + std::exp(-g[i]));
            z = conv(mul(*y.m[SC3_DF2_DOWN], u), dyn, *y.mb, 1); for (size_t i = 0; i < x.size(); i++) x[i] += z[i]; }
        rms(x, s.width, *f.norm); }
};

// ---- the main model, run by llama.cpp ----
struct Text { std::vector<int32_t> ids; Floats taps, start, mixed; std::vector<int> ask; std::vector<int32_t> next; }; // start: what goes into the main model's first layer, for the first tokens; ask, next: some places, and the token the main model itself finds likeliest behind them
std::string llama_error;
void on_abort(const char *) { static const char m[] = "hexed: llama.cpp cannot give the inner values the drafter reads for this kind of main model, or not for all of these layers, so the drafter cannot be converted here\n"; if (write(2, m, sizeof m - 1) < 0) {} _exit(UNSUPPORTED); } // its only way to say so is to give up
// Main models with several residual streams (hyper-connections): llama.cpp hands out the streams' mean in front of a layer. A drafter may have been trained on what the layer's own first
// mix makes of them instead. llama.cpp calls that hc_mixed; both are taken, and the drafter's guesses tell which is meant (choose_taps).
struct Mixes { std::map<std::string, size_t> at; std::vector<Floats> v; size_t want = 0; };
bool on_node(ggml_tensor * t, bool ask, void * user) { Mixes & m = *(Mixes *) user; const auto it = m.at.find(t->name); if (ask) return it != m.at.end();
    if (it != m.at.end() && m.v[it->second].empty() && t->type == GGML_TYPE_F32 && (size_t) ggml_nelements(t) == m.want && ggml_is_contiguous(t)) { m.v[it->second].resize(m.want); ggml_backend_tensor_get(t, m.v[it->second].data(), 0, m.want * 4); } return true; } // the first of a layer: the one in front of its attention
std::vector<Text> run_main(const std::vector<std::string> & files, const df2::Shape & s, const std::vector<std::string> & samples, size_t want, int threads) {
    llama_log_set([](ggml_log_level l, const char * t, void *) { if (l == GGML_LOG_LEVEL_ERROR && llama_error.size() < 400) llama_error += t; }, nullptr); llama_backend_init();
    ggml_backend_dev_t none[1] = { nullptr }; llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = 0; mp.devices = none; mp.use_extra_bufts = false; std::vector<const char *> names; for (const auto & f : files) names.push_back(f.c_str());
    const auto why = [] { return llama_error.empty() ? std::string("llama.cpp gives no reason") : printable(llama_error); };
    std::unique_ptr<llama_model, decltype(&llama_model_free)> m(names.size() == 1 ? llama_model_load_from_file(names[0], mp) : llama_model_load_from_splits(names.data(), names.size(), mp), llama_model_free); if (!m) refuse("llama.cpp cannot load the main model: " + why(), ENGINE_FAILED);
    const llama_vocab * v = llama_model_get_vocab(m.get()); const int most = 1024, layers = llama_model_n_layer(m.get()); if (llama_model_n_embd(m.get()) != (int) s.width) refuse("the main model's inner values have a width of " + num((uint64_t) llama_model_n_embd(m.get())) + ", the drafter reads " + num(s.width));
    for (uint32_t t : s.taps) if ((int) t >= layers) refuse("the drafter reads layer " + num(t) + ", the main model has only " + num((uint64_t) layers) + " (0 to " + num((uint64_t) layers - 1) + ")");
    std::vector<Text> texts; size_t total = 0;
    for (const auto & t : samples) { std::vector<llama_token> id(t.size() + 16); const int n = llama_tokenize(v, t.data(), (int32_t) t.size(), id.data(), (int32_t) id.size(), true, false); if (n < 0) refuse("the sample text cannot be split into tokens"); id.resize((size_t) n);
        for (size_t a = 0; a < id.size() && total < want; a += (size_t) most) { const size_t b = std::min({ id.size(), a + (size_t) most, a + (want - total) }); if (b - a < 3 * s.block) break; Text x; x.ids.assign(id.begin() + (long) a, id.begin() + (long) b); total += b - a; texts.push_back(std::move(x)); } }
    if (texts.empty()) refuse("the sample texts are too short");
    llama_context_params cp = llama_context_default_params(); cp.n_ctx = cp.n_batch = cp.n_ubatch = (uint32_t) most; cp.n_seq_max = 1; cp.n_threads = cp.n_threads_batch = threads; cp.offload_kqv = false; cp.op_offload = false; Mixes mix; mix.v.resize(s.taps.size()); for (size_t i = 0; i < s.taps.size(); i++) mix.at["hc_mixed-" + num(s.taps[i] + 1)] = i; cp.cb_eval = on_node; cp.cb_eval_user_data = &mix;
    std::unique_ptr<llama_context, decltype(&llama_free)> x(llama_init_from_model(m.get(), cp), llama_free); if (!x) refuse("llama.cpp cannot run the main model: " + why(), ENGINE_FAILED); llama_set_embeddings_layer_inp(x.get(), 0, true); for (uint32_t t : s.taps) llama_set_embeddings_layer_inp(x.get(), t + 1, true);
    ggml_set_abort_callback(on_abort); size_t done = 0; const Clock c;
    for (auto & t : texts) { mix.want = t.ids.size() * s.width; for (auto & q : mix.v) q.clear(); llama_memory_clear(llama_get_memory(x.get()), true); const int len = (int) t.ids.size(), step = std::max(1, (len - 17) / 96); for (int i = 16; i + 1 < len && t.ask.size() < 96; i += step) t.ask.push_back(i);
        llama_batch b = llama_batch_init(len, 0, 1); b.n_tokens = len; for (int i = 0; i < len; i++) { b.token[i] = t.ids[(size_t) i]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 0; } for (int i : t.ask) b.logits[i] = 1; b.logits[len - 1] = 1;
        const int bad = llama_decode(x.get(), b); llama_batch_free(b); if (!bad) for (int i : t.ask) { const float * l = llama_get_logits_ith(x.get(), i); if (!l) refuse("the main model gave no result: " + why(), ENGINE_FAILED); t.next.push_back((int32_t) (std::max_element(l, l + llama_vocab_n_tokens(v)) - l)); }
        if (bad) refuse("the main model stopped with an error: " + why(), ENGINE_FAILED);
        const size_t n = t.ids.size(), d = s.width, k = s.taps.size(); { const float * p = llama_get_embeddings_layer_inp(x.get(), 0); t.start.assign(p, p + std::min<size_t>(n, 64) * d); } t.taps.resize(n * d * k); for (size_t i = 0; i < k; i++) { const float * p = llama_get_embeddings_layer_inp(x.get(), s.taps[i] + 1); for (size_t j = 0; j < n; j++) memcpy(&t.taps[(j * k + i) * d], p + j * d, d * 4); }
        if (std::none_of(mix.v.begin(), mix.v.end(), [](const Floats & q) { return q.empty(); })) { t.mixed.resize(n * d * k); for (size_t i = 0; i < k; i++) for (size_t j = 0; j < n; j++) memcpy(&t.mixed[(j * k + i) * d], &mix.v[i][j * d], d * 4); }
        for (float q : t.mixed) if (!std::isfinite(q)) refuse("the main model gave a value that is not a number", ENGINE_FAILED);
        for (float q : t.taps) if (!std::isfinite(q)) refuse("the main model gave a value that is not a number", ENGINE_FAILED); done += n; say("main model: " + num(done) + " of " + num(total) + " sample tokens, " + num((uint64_t) c.s()) + " s"); }
    ggml_set_abort_callback(nullptr); return texts;
}

// ---- the short output matrix ----
// Symmetric, n x n: rows of a become eigenvectors, d their values (Householder and QL).
void eigen(std::vector<double> & a, std::vector<double> & d, int n) {
    std::vector<double> e((size_t) n); d.assign((size_t) n, 0); const auto A = [&](int i, int j) -> double & { return a[(size_t) i * n + j]; };
    for (int i = n - 1; i > 0; i--) { const int l = i - 1; double h = 0, sc = 0; if (l > 0) { for (int k = 0; k <= l; k++) sc += std::fabs(A(i, k));
            if (sc == 0) e[i] = A(i, l); else { for (int k = 0; k <= l; k++) { A(i, k) /= sc; h += A(i, k) * A(i, k); } double f = A(i, l), g = f >= 0 ? -std::sqrt(h) : std::sqrt(h); e[i] = sc * g; h -= f * g; A(i, l) = f - g; f = 0;
                for (int j = 0; j <= l; j++) { A(j, i) = A(i, j) / h; g = 0; for (int k = 0; k <= j; k++) g += A(j, k) * A(i, k); for (int k = j + 1; k <= l; k++) g += A(k, j) * A(i, k); e[j] = g / h; f += e[j] * A(i, j); }
                const double hh = f / (h + h); for (int j = 0; j <= l; j++) { f = A(i, j); e[j] = g = e[j] - hh * f; for (int k = 0; k <= j; k++) A(j, k) -= f * e[k] + g * A(i, k); } } } else e[i] = A(i, l); d[i] = h; }
    d[0] = 0; e[0] = 0;
    for (int i = 0; i < n; i++) { const int l = i - 1; if (d[i] != 0) { std::vector<double> g((size_t) l + 1, 0.0); for (int k = 0; k <= l; k++) { const double v = A(i, k); for (int j = 0; j <= l; j++) g[j] += v * A(k, j); } for (int k = 0; k <= l; k++) { const double v = A(k, i); for (int j = 0; j <= l; j++) A(k, j) -= g[j] * v; } }
        d[i] = A(i, i); A(i, i) = 1; for (int j = 0; j <= l; j++) A(j, i) = A(i, j) = 0; }
    std::vector<double> z(a.size()); for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) z[(size_t) j * n + i] = A(i, j); for (int i = 1; i < n; i++) e[i - 1] = e[i]; e[n - 1] = 0; double size = 0; for (int i = 0; i < n; i++) size = std::max(size, std::fabs(d[i]) + std::fabs(e[i])); // many values may be zero: fewer tokens than rows
    for (int l = 0; l < n; l++) { int m, it = 0; do { for (m = l; m < n - 1; m++) { const double dd = std::fabs(d[m]) + std::fabs(d[m + 1]); if (std::fabs(e[m]) <= 1e-15 * dd + 1e-17 * size) break; }
            if (m != l) { if (it++ > 60) refuse("the calculation of the output matrix did not converge", ENGINE_FAILED); double g = (d[l + 1] - d[l]) / (2 * e[l]), r = std::hypot(g, 1.0); g = d[m] - d[l] + e[l] / (g + (g >= 0 ? std::fabs(r) : -std::fabs(r))); double sn = 1, c = 1, p = 0; int i;
                for (i = m - 1; i >= l; i--) { const double f = sn * e[i], b = c * e[i]; e[i + 1] = r = std::hypot(f, g); if (r == 0) { d[i + 1] -= p; e[m] = 0; break; } sn = f / r; c = g / r; g = d[i + 1] - p; r = (d[i] - g) * sn + 2 * c * b; d[i + 1] = g + (p = sn * r); g = c * r - b;
                    double * z1 = &z[(size_t) (i + 1) * n], * z0 = &z[(size_t) i * n]; for (int k = 0; k < n; k++) { const double u = z1[k]; z1[k] = sn * z0[k] + c * u; z0[k] = c * z0[k] - sn * u; } }
                if (r == 0 && i >= l) continue; d[l] -= p; e[l] = g; e[m] = 0; } } while (m != l); }
    a.swap(z);
}
typedef std::vector<double> Square; // N x N
double dot(const double * a, const double * b, int64_t n) { double q = 0;
    #pragma omp simd reduction(+ : q)
    for (int64_t k = 0; k < n; k++) q += a[k] * b[k];
    return q; }
void add(double * to, double f, const double * a, int64_t n) {
    #pragma omp simd
    for (int64_t k = 0; k < n; k++) to[k] += f * a[k]; }
// rows' * rows, over all rows that get(first, count, to) brings
template <class Get> Square gram(int64_t rows, int64_t N, const Get & get) {
    Square C((size_t) (N * N), 0.0); const int64_t chunk = 256, tile = 64; // each thread a set of rows of C, so that no thread needs a copy of it
    Floats x((size_t) (chunk * N)), t((size_t) (chunk * N)); const int64_t round = chunk;
    for (int64_t at = 0; at < rows; at += round) { const int64_t n = std::min(round, rows - at);
        #pragma omp parallel for schedule(static)
        for (int64_t r = 0; r < n; r++) get(at + r, &x[(size_t) (r * N)]);
        const int64_t n4 = (n + 3) & ~3ll; // column by column, filled up with zeros
        #pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < N; i++) { for (int64_t r = 0; r < n; r++) t[(size_t) (i * n4 + r)] = x[(size_t) (r * N + i)]; for (int64_t r = n; r < n4; r++) t[(size_t) (i * n4 + r)] = 0; }
        #pragma omp parallel for schedule(dynamic, 1)
        for (int64_t a = 0; a < (N + tile - 1) / tile; a++) { const int64_t i1 = std::min(N, (a + 1) * tile); float o[16]; for (int64_t i = a * tile; i < i1; i += 4) { const int ni = (int) std::min<int64_t>(4, i1 - i); for (int64_t j = 0; j < i + ni; j += 4) { const int nj = (int) std::min<int64_t>(4, N - j); dots(&t[(size_t) (j * n4)], n4, nj, &t[(size_t) (i * n4)], ni, o, 4); for (int p = 0; p < ni; p++) for (int q = 0; q < nj; q++) if (j + q <= i + p) C[(size_t) ((i + p) * N + j + q)] += o[p * 4 + q]; } } } }
    for (int64_t i = 0; i < N; i++) for (int64_t j = i + 1; j < N; j++) C[(size_t) (i * N + j)] = C[(size_t) (j * N + i)]; return C;
}
struct Short { uint32_t rank = 0; Floats P, B, A; double kept = 0; }; // P: width x rank; B: width x rank; A = W B: tokens x rank. Rough scores: A (P' x)
// K = W' W; X: inputs. The rank directions that lose least of W x for inputs like these.
Short squeeze(const Square & K, int64_t vocab, const Floats & X, const std::vector<char> & use, int64_t N, uint32_t rank, double even, std::vector<double> & V) { // V: directions to begin with, and those found
    std::vector<int64_t> ix; for (size_t i = 0; i < use.size(); i++) if (use[i]) ix.push_back((int64_t) i); Square L = gram((int64_t) ix.size(), N, [&](int64_t r, float * to) { memcpy(to, &X[(size_t) (ix[(size_t) r] * N)], (size_t) N * 4); });
    double tr = 0; for (int64_t i = 0; i < N; i++) tr += L[(size_t) (i * N + i)]; if (!(tr > 0)) refuse("the drafter's values are all zero", ENGINE_FAILED); for (auto & q : L) q *= (1 - even) / tr * (double) N; for (int64_t i = 0; i < N; i++) L[(size_t) (i * N + i)] += even; double all = 0; for (size_t i = 0; i < L.size(); i++) all += L[i] * K[i];
    for (int64_t j = 0; j < N; j++) { double * lj = &L[(size_t) (j * N)]; const double q = lj[j] - dot(lj, lj, j); if (!(q > 0)) refuse("the samples do not give a usable output matrix", ENGINE_FAILED); lj[j] = std::sqrt(q); // L L' = their spread
        #pragma omp parallel for schedule(static)
        for (int64_t i = j + 1; i < N; i++) { double * li = &L[(size_t) (i * N)]; li[j] = (li[j] - dot(li, lj, j)) / lj[j]; } for (int64_t k = j + 1; k < N; k++) lj[k] = 0; }
    // the largest eigenvectors of L' K L, by repeated multiplication of a block of vectors; the matrix itself is never formed
    const int64_t m = std::min<int64_t>({ N, vocab, (int64_t) rank + 64 }); // no more than there are; the numbers behind them stay zero
    std::vector<double> Y((size_t) (m * N)); uint64_t seed = 88172645463325252ull; if (V.size() != Y.size()) { V.resize(Y.size()); for (auto & q : V) { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; q = (double) (seed >> 11) * 0x1p-53 - 0.5; } }
    const auto apply = [&](const std::vector<double> & from, std::vector<double> & to) {
        #pragma omp parallel
        { std::vector<double> a((size_t) N), b((size_t) N);
          #pragma omp for schedule(dynamic, 1)
          for (int64_t r = 0; r < m; r++) { const double * v = &from[(size_t) (r * N)]; std::fill(a.begin(), a.end(), 0.0); std::fill(b.begin(), b.end(), 0.0); double * y = &to[(size_t) (r * N)];
            for (int64_t i = 0; i < N; i++) { a[(size_t) i] = dot(&L[(size_t) (i * N)], v, i + 1); }
            for (int64_t i = 0; i < N; i++) { add(b.data(), a[(size_t) i], &K[(size_t) (i * N)], N); }
            std::fill(y, y + N, 0.0); for (int64_t i = 0; i < N; i++) { add(y, b[(size_t) i], &L[(size_t) (i * N)], i + 1); } } } };
    const auto upright = [&](std::vector<double> & v) { for (int twice = 0; twice < 2; twice++) { // Cholesky of the block's own products
            Square G((size_t) (m * m));
            #pragma omp parallel for schedule(dynamic, 4)
            for (int64_t i = 0; i < m; i++) for (int64_t j = 0; j <= i; j++) G[(size_t) (i * m + j)] = dot(&v[(size_t) (i * N)], &v[(size_t) (j * N)], N);
            for (int64_t j = 0; j < m; j++) { const double * gj = &G[(size_t) (j * m)]; double q = gj[j] - dot(gj, gj, j); const double top = std::max(1e-300, G[(size_t) (j * m + j)]); q = std::sqrt(std::max(q, 1e-14 * top)); G[(size_t) (j * m + j)] = q; for (int64_t i = j + 1; i < m; i++) G[(size_t) (i * m + j)] = (G[(size_t) (i * m + j)] - dot(&G[(size_t) (i * m)], gj, j)) / q; }
            #pragma omp parallel for schedule(static)
            for (int64_t part = 0; part < (N + 255) / 256; part++) { const int64_t k0 = part * 256, k1 = std::min(N, k0 + 256); for (int64_t i = 0; i < m; i++) { double * a = &v[(size_t) (i * N)]; for (int64_t j = 0; j < i; j++) add(a + k0, -G[(size_t) (i * m + j)], &v[(size_t) (j * N + k0)], k1 - k0); const double g = 1 / G[(size_t) (i * m + i)]; for (int64_t k = k0; k < k1; k++) a[k] *= g; } } } };
    upright(V); std::vector<double> d; Square R; double was = 0; for (int it = 0; it < 60; it++) { apply(V, Y); const double now = dot(V.data(), Y.data(), m * N);
        if (it > 1 && std::fabs(now - was) < 2e-6 * now) break; was = now; V.swap(Y); upright(V); }
    R.assign((size_t) (m * m), 0.0); // the best mix of them
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < m; i++) for (int64_t j = 0; j < m; j++) R[(size_t) (i * m + j)] = dot(&V[(size_t) (i * N)], &Y[(size_t) (j * N)], N);
    for (int64_t i = 0; i < m; i++) for (int64_t j = 0; j < i; j++) R[(size_t) (i * m + j)] = R[(size_t) (j * m + i)] = .5 * (R[(size_t) (i * m + j)] + R[(size_t) (j * m + i)]);
    eigen(R, d, (int) m); std::vector<int> o((size_t) m); std::iota(o.begin(), o.end(), 0); std::sort(o.begin(), o.end(), [&](int a, int b) { return d[(size_t) a] > d[(size_t) b]; });
    Short s; s.rank = rank; s.P.resize((size_t) (N * rank)); s.B.resize(s.P.size());
    #pragma omp parallel for schedule(dynamic, 1)
    for (int64_t r = 0; r < (int64_t) std::min<int64_t>(rank, m); r++) { std::vector<double> v((size_t) N, 0.0); const double * mix = &R[(size_t) (o[(size_t) r] * m)]; for (int64_t i = 0; i < m; i++) add(v.data(), mix[i], &V[(size_t) (i * N)], N);
        const double sg = std::sqrt(std::max(d[(size_t) o[(size_t) r]], 1e-30) / (double) vocab); std::vector<double> y(v); for (int64_t i = N - 1; i >= 0; i--) { double q = y[(size_t) i]; for (int64_t k = i + 1; k < N; k++) q -= L[(size_t) (k * N + i)] * y[(size_t) k]; y[(size_t) i] = q / L[(size_t) (i * N + i)]; }
        for (int64_t i = 0; i < N; i++) { s.P[(size_t) (i * rank + r)] = (float) (y[(size_t) i] * sg); double q = 0; for (int64_t k = 0; k <= i; k++) q += L[(size_t) (i * N + k)] * v[(size_t) k]; s.B[(size_t) (i * rank + r)] = (float) (q / sg); } }
    double kept = 0; for (uint32_t r = 0; r < rank && r < (uint32_t) m; r++) kept += d[(size_t) o[r]]; s.kept = kept / all; return s;
}
void finish(Short & s, const Rows & W) { // A = W B, B turned so that rows are the columns wanted
    const int64_t N = W.width, R = s.rank; Floats T((size_t) (N * R)); for (int64_t i = 0; i < N; i++) for (int64_t r = 0; r < R; r++) T[(size_t) (r * N + i)] = s.B[(size_t) (i * R + r)]; s.A.resize((size_t) (W.rows * R));
    #pragma omp parallel
    { Floats w((size_t) (4 * N));
      #pragma omp for schedule(static)
      for (int64_t b = 0; b < (W.rows + 3) / 4; b++) { const int n = (int) std::min<int64_t>(4, W.rows - b * 4); for (int k = 0; k < n; k++) W.read(b * 4 + k, &w[(size_t) (k * N)]); for (int64_t r = 0; r < R; r += 4) dots(&T[(size_t) (r * N)], N, (int) std::min<int64_t>(4, R - r), w.data(), n, &s.A[(size_t) (b * 4 * R + r)], R); } }
}
struct Missed { double best = 0, sixteen = 0; long n = 0; }; // share of inputs whose best token, and share of their 16 best, that are not among the 64 best rough scores
Missed judge(const Short & s, const Rows & W, const Floats & X, const std::vector<int64_t> & rows) {
    const int64_t N = W.width, V = W.rows, n = (int64_t) rows.size(), R = s.rank; Missed m; if (!n) return m; Floats x((size_t) (n * N)), y((size_t) (n * R)), T((size_t) (N * R)); for (int64_t i = 0; i < n; i++) memcpy(&x[(size_t) (i * N)], &X[(size_t) (rows[(size_t) i] * N)], (size_t) N * 4); for (int64_t i = 0; i < N; i++) for (int64_t r = 0; r < R; r++) T[(size_t) (r * N + i)] = s.P[(size_t) (i * R + r)];
    product(R, N, [&](int64_t r, float * to) { memcpy(to, &T[(size_t) (r * N)], (size_t) N * 4); }, x.data(), n, y.data()); long best = 0, all = 0; const int64_t step = 32;
    for (int64_t a = 0; a < n; a += step) { const int64_t c = std::min(step, n - a); Floats f((size_t) (c * V)), q((size_t) (c * V)); product(V, N, [&](int64_t r, float * to) { W.read(r, to); }, &x[(size_t) (a * N)], c, f.data()); product(V, R, [&](int64_t r, float * to) { memcpy(to, &s.A[(size_t) (r * R)], (size_t) R * 4); }, &y[(size_t) (a * R)], c, q.data());
        #pragma omp parallel for schedule(static) reduction(+ : best, all)
        for (int64_t i = 0; i < c; i++) { const float * e = &f[(size_t) (i * V)], * g = &q[(size_t) (i * V)]; std::vector<int> o((size_t) V); std::iota(o.begin(), o.end(), 0); const size_t top = (size_t) std::min<int64_t>(16, V), few = (size_t) std::min<int64_t>(64, V); std::partial_sort(o.begin(), o.begin() + (long) top, o.end(), [&](int p, int r) { return e[p] > e[r]; }); const std::vector<int> want(o.begin(), o.begin() + (long) top);
            std::nth_element(o.begin(), o.begin() + (long) few - 1, o.end(), [&](int p, int r) { return g[p] > g[r]; }); const float low = g[o[few - 1]]; for (size_t k = 0; k < top; k++) { const bool gone = g[want[k]] < low; all += gone; if (!k) best += gone; } } }
    m.n = n; m.best = (double) best / (double) n; m.sixteen = (double) all / (double) (n * std::min<int64_t>(16, V)); return m;
}

// The first guess behind each of some places, x: the drafter's results for its blocks. Which of them are what the main model would write
std::vector<char> fitting(const Rows & W, const int32_t * next, size_t count, const Floats & x, uint32_t block) {
    const int64_t N = W.width, V = W.rows, n = (int64_t) count; Floats one((size_t) (n * N)), f((size_t) (n * V)); for (int64_t i = 0; i < n; i++) memcpy(&one[(size_t) (i * N)], &x[(size_t) ((i * block + 1) * N)], (size_t) N * 4);
    product(V, N, [&](int64_t r, float * to) { W.read(r, to); }, one.data(), n, f.data()); std::vector<char> hit; for (int64_t i = 0; i < n; i++) { const float * e = &f[(size_t) (i * V)]; hit.push_back(std::max_element(e, e + V) - e == next[i]); } return hit; }

// ---- writing ----
uint16_t half(float f) { return ggml_fp32_to_fp16(f); }
typedef std::function<bool(uint32_t, uint32_t, float *)> RowOf; // output r of matrix i as numbers, with zeros up to K; false: nothing but filling
// The smallest exponent for which no sum of inputs (at most 2^17.5 as a vector) leaves 16 bits; above 16: the row has to be made smaller
int exponent(int64_t sq) { const float v = (float) sq * (32.0f * 1.01f); uint32_t u; memcpy(&u, &v, 4); const int e = ((int) (u >> 23) - 125) >> 1; return e < 10 ? 10 : e; }
struct Numbers { std::vector<int8_t> v; std::vector<float> d; double off = 0, all = 0; }; // a matrix as whole numbers, d: each output's step; off, all: squared error, and of the weights
// 4 bits: for every output the step with the least squared error. It may be far below the largest weight: single large weights must not make all others coarse. With few inputs it may also be above a seventh of the largest
Numbers plain_four(const df2::Mat2 & m, uint32_t i, const RowOf & row) {
    Numbers n; n.v.resize((size_t) m.R * m.K); n.d.assign(m.R, 1.f); double off = 0, all = 0; std::string error;
    #pragma omp parallel for schedule(dynamic, 16) reduction(+ : off, all)
    for (uint32_t r = 0; r < m.R; r++) { Floats x(m.K); float top = 0, bs = 1, be = INFINITY;
        try { row(i, r, x.data()); for (float q : x) { if (!std::isfinite(q)) refuse("a weight of the drafter is not a number"); top = std::max(top, std::fabs(q)); } } catch (const std::exception & e) { // none may leave a parallel part
            #pragma omp critical
            error = e.what();
            continue; }
        if (top == 0) continue; const auto whole = [](float q) { return std::max(-7.f, std::min(7.f, std::nearbyint(q))); };
        float d = top / 4.3f; for (int c = 0; c < 126; c++, d *= .97f) { float e = 0; for (float q : x) { const float u = q - whole(q / d) * d; e += u * u; } if (e < be) { be = e; bs = d; } }
        n.d[r] = bs; off += be; for (uint32_t k = 0; k < m.K; k++) { n.v[(size_t) r * m.K + k] = (int8_t) whole(x[k] / bs); all += (double) x[k] * x[k]; } }
    if (!error.empty()) refuse(error); n.off = off; n.all = all; return n; }
struct Writer {
    const df2::Shape & s; const df2::Plan & p; uint8_t * o; const RowOf & row;
    void strip(uint32_t i, uint32_t t0, const Numbers * four) const {
        const df2::Mat2 & m = p.m[i]; const bool a = i == s.a(); const uint32_t tile = four ? 1024 : 2048, gr = s.group(); const uint64_t pair = (uint64_t) m.K / 32 * tile, in = t0 / 2 * pair; uint64_t blk = in / SC3_DF2_BLK; uint8_t * bank, * scale;
        if (a) { const uint32_t g = (uint32_t) (blk / (gr - 1)), n = t0 - g * (gr - 1) * (uint32_t) (SC3_DF2_BLK / pair) * 2; uint8_t * b = o + p.stream + (uint64_t) (m.blk + g * gr) * SC3_DF2_BLK; bank = b + n * 256; scale = b + SC3_DF2_BLK / 2 + n * 128; blk += g + 1; }
        else { uint8_t * b = o + p.sec[s.section_of(i)].at; bank = b + m.bank + t0 * 256; scale = b + m.scale + t0 * 128; }
        uint8_t * t = o + p.stream + (m.blk + blk) * SC3_DF2_BLK + in % SC3_DF2_BLK + t0 % 2 * (tile / 2); Floats x(m.K); std::vector<int> v(m.K);
        for (uint32_t j = 0; j < 32; j++) {
            int64_t sum = 0, sq = 0; float d = 1; int e = 10; const uint32_t r = t0 * 32 + j;
            if (four) { d = four->d[r]; for (uint32_t k = 0; k < m.K; k++) { v[k] = four->v[(size_t) r * m.K + k]; sum += v[k]; sq += v[k] * v[k]; } e = exponent(sq);
                for (uint32_t k = 0; k < m.K; k++) t[(size_t) (k / 32) * 1024 + k % 32 / 8 * 128 + 4 * j + k % 4] |= (uint8_t) ((v[k] & 15) << (k & 4)); }
            else { row(i, r, x.data()); float top = 0; for (float q : x) { if (!std::isfinite(q)) refuse("a weight of the drafter is not a number"); top = std::max(top, std::fabs(q)); }
                if (top > 0) for (float most = 127;; most *= 0.9f) { d = std::max(top, 1e-30f) / most; sum = sq = 0; for (uint32_t k = 0; k < m.K; k++) { v[k] = (int) std::lrintf(x[k] / d); sum += v[k]; sq += v[k] * v[k]; } if ((e = exponent(sq)) <= 16) break; } else std::fill(v.begin(), v.end(), 0);
                for (uint32_t k = 0; k < m.K; k++) ((int8_t *) t)[(size_t) (k / 32) * 2048 + k % 32 / 4 * 128 + 4 * j + k % 4] = (int8_t) v[k]; }
            const int32_t b0 = (24 - e) << 10, b1 = (int32_t) ((1ll << (e + 7)) + (1ll << (e - 9)) - sum * 128); const float g = d * std::ldexp(1.0f, e - 6); if (e > 16 || g > 60000.0f || g < 1e-4f) refuse("the scale of a drafter's weight does not fit the format", UNSUPPORTED);
            memcpy(bank + 4 * j, &b0, 4); memcpy(bank + 128 + 4 * j, &b1, 4); const uint16_t h[2] = { half(g), half(g) }; memcpy(scale + 4 * j, h, 4); }
    }
    // The way back, from the description in the header and not with strip()'s places: how far a weight is off, in steps of its output's scale; a large number if something is wrong.
    // With 4 bits the numbers have to be exactly those chosen, and the step the one chosen, as well as half precision can say it
    double check(uint32_t i, uint32_t r, const Numbers * four) const {
        const df2::Mat2 & m = p.m[i]; const bool a = i == s.a(); const uint32_t kt = m.K / 32, st = r / 32, j = r % 32, tile = four ? 1024 : 2048, blocks = four ? 16 : 32, per = a ? (blocks - 1) * SC3_DF2_BLK / (kt * tile) * 2 : 1; const uint8_t * w0 = o + p.stream + (uint64_t) SC3_DF2_BLK * m.blk, * sec = o + p.sec[s.section_of(i)].at, * gr = w0 + (uint64_t) blocks * SC3_DF2_BLK * (a ? st / per : 0);
        const uint8_t * bk = a ? gr + st % per * 256 : sec + m.bank + st * 256, * sl = a ? gr + 32768 + st % per * 128 : sec + m.scale + st * 128, * w = (a ? gr + SC3_DF2_BLK + (uint64_t) (st % per / 2) * kt * tile : w0 + (uint64_t) (st / 2) * kt * tile) + st % 2 * (tile / 2);
        uint32_t e, zp; memcpy(&e, bk + 4 * j, 4); memcpy(&zp, bk + 128 + 4 * j, 4); uint16_t g[2]; memcpy(g, sl + 4 * j, 4); const int sh = 24 - (int) (e >> 10); if (g[0] != g[1] || (e & 1023) || sh < 10 || sh > 16) return 1e9;
        const double d = (double) ggml_fp16_to_fp32(g[0]) / std::ldexp(1.0, sh - 6); int64_t sum = 0, sq = 0; double worst = 0; Floats x; if (!four) { x.resize(m.K); row(i, r, x.data()); } else if (std::fabs(d / four->d[r] - 1) > 1e-3) return 1e9;
        for (uint32_t k = 0; k < m.K; k++) { int v; if (four) { const int b = w[(uint64_t) (k >> 5) * 1024 + (k >> 3 & 3) * 128 + j * 4 + (k & 3)] >> (k & 4) & 15; v = b > 7 ? b - 16 : b; if (v != four->v[(size_t) r * m.K + k]) return 1e9; }
            else { v = (int8_t) w[(uint64_t) (k >> 5) * 2048 + (k >> 2 & 7) * 128 + j * 4 + (k & 3)]; worst = std::max(worst, std::fabs(v * d - x[k]) / d); } sum += v; sq += v * v; }
        if ((int64_t) (int32_t) zp + 128 * sum != (1ll << (sh + 7)) + (1ll << (sh - 9)) || std::sqrt(32.0 * (double) sq) > std::ldexp(1.0, sh)) return 1e9; return worst; }
    void all() const { // every matrix, written and read back
        double worst = 0, off = 0, sum = 0; std::string error; int code = UNSUPPORTED; const Clock c;
        for (uint32_t i = 0; i < s.matrices(); i++) { Numbers n; const Numbers * four = nullptr; if (s.four_of(i)) { n = plain_four(p.m[i], i, row); four = &n; off += n.off; sum += n.all; }
            #pragma omp parallel for schedule(dynamic, 8) reduction(max : worst)
            for (uint32_t t = 0; t < p.m[i].R / 32; t++) try { strip(i, t, four); for (uint32_t j = 0; j < 32; j++) worst = std::max(worst, check(i, t * 32 + j, four)); } catch (const std::exception & e) {
                const auto * why = dynamic_cast<const Refusal *>(&e);
                #pragma omp critical
                { error = e.what(); code = why ? why->code : ENGINE_FAILED; } }
            if (!error.empty()) refuse(error, code); if (worst > 0.57) refuse("matrix " + num(i) + " does not read back as it was written", ENGINE_FAILED); }
        printf("every weight read back"); if (worst > 0) printf(": at most %.2f steps off (0.5 is rounding)", worst); if (sum > 0) printf("%s with 4 bits the weights are off by %.1f %% of their size", worst > 0 ? ";" : ":", 100 * std::sqrt(off / sum)); puts(""); }
};
void floats(const Tensor & t, std::vector<float> & to) { uint64_t n = 1; for (uint64_t v : t.shape) n *= v; const size_t at = to.size(); to.resize(at + n); t.read(0, n, &to[at]); for (size_t i = at; i < to.size(); i++) if (!std::isfinite(to[i])) refuse("a weight of the drafter is not a number"); }

std::string part; void drop_part() { if (!part.empty()) unlink(part.c_str()); part.clear(); }
struct Output { // written under another name; gets its own when it is whole
    std::string path; int fd = -1; uint8_t * p = nullptr; uint64_t n = 0;
    void open_new(const std::string & to, uint64_t bytes) { path = to; n = bytes; part = to + ".part"; struct stat st; if (lstat(part.c_str(), &st) == 0) { if (!S_ISREG(st.st_mode)) { const std::string x = part; part.clear(); refuse(printable(x) + " is in the way"); } unlink(part.c_str()); }
        fd = open(part.c_str(), O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0644); if (fd < 0 || posix_fallocate(fd, 0, (off_t) bytes)) refuse("cannot write " + printable(part) + ": " + strerror(errno), ENGINE_FAILED); void * m = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0); if (m == MAP_FAILED) refuse("cannot map " + printable(part), ENGINE_FAILED); p = (uint8_t *) m; }
    void keep() { if (msync(p, n, MS_SYNC) || fsync(fd) || syscall(SYS_renameat2, AT_FDCWD, part.c_str(), AT_FDCWD, path.c_str(), RENAME_NOREPLACE)) refuse("cannot finish " + printable(path) + ": " + strerror(errno), ENGINE_FAILED); part.clear(); }
    ~Output() { if (p) munmap(p, n); if (fd >= 0) close(fd); }
};
void on_stop(int) { drop_part(); _exit(INTERRUPTED); }

void write_books(const Drafter & f, const std::string & to) { // the selector's two tables, as a safetensors file of their own
    const uint64_t v = f.s.vocab, r = f.s.sel_rank, one = v * r * 2; const std::string shape = "[" + num(v) + "," + num(r) + "]"; std::string h = "{\"candidate_selector.predecessor_codebook\":{\"dtype\":\"BF16\",\"shape\":" + shape + ",\"data_offsets\":[0," + num(one) + "]},\"candidate_selector.successor_codebook\":{\"dtype\":\"BF16\",\"shape\":" + shape + ",\"data_offsets\":[" + num(one) + "," + num(2 * one) + "]}}"; while (h.size() % 8) h += ' ';
    Output o; o.open_new(to, 8 + h.size() + 2 * one); const uint64_t n = h.size(); memcpy(o.p, &n, 8); memcpy(o.p + 8, h.data(), n); const Tensor * t[2] = { f.before, f.after };
    for (int k = 0; k < 2; k++) { uint8_t * q = o.p + 8 + n + (uint64_t) k * one; if (t[k]->kind == Kind::BF16) memcpy(q, t[k]->p, one); else for (uint64_t a = 0; a < v; a++) { Floats x(r); t[k]->read(a * r, r, x.data()); for (uint64_t i = 0; i < r; i++) { const ggml_bf16_t b = ggml_fp32_to_bf16(x[i]); memcpy(q + (a * r + i) * 2, &b, 2); } } }
    o.keep();
}

void how_to_use(const std::string & df, const std::string & model) {
    char full[PATH_MAX]; const std::string at = realpath(df.c_str(), full) ? full : df;
    printf("Beside the model, hexed finds it by itself. Anywhere else it is named once and saved in the settings of the model:\n  hexed here -m %s --model-draft %s\n", printable(json(model).dump()).c_str(), printable(json(at).dump()).c_str()); puts("Whether its engine can draft with a drafter of this size, hexed says when it starts."); }
bool ends(const std::string & s, const char * e) { const size_t n = strlen(e); return s.size() > n && !strcasecmp(s.c_str() + s.size() - n, e); }

// NAME.df2 with 8 bits a weight as one with 4. Nothing else is needed: all that a drafter is stands in its file. Rounding a second time adds little: a step of 8 bits is an eighteenth of one of 4.
struct Eight { // a file with 8 bits, by the description in df2_file.h
    Mapped file; df2::Shape s; df2::Plan p;
    explicit Eight(const std::string & path) : file(path) {
        df2::Head2 h; const std::string who = printable(path); if (file.n < 4096) refuse(who + " is no drafter's file"); memcpy(&h, file.p, sizeof h); if (h.magic != SC3_DF2_MAGIC) refuse(who + " is no drafter's file");
        if (h.version == SC3_DF2_VERSION) { sc3_df2_file g; memcpy(&g, file.p, sizeof g); if (g.four[0] | g.four[1]) refuse(who + " has no valid header"); // the first files, made for one drafter only: df2_head.h
            s.layers = SC3_DF2_NL; s.width = SC3_DF2_D; s.heads = SC3_DF2_QH; s.kv_heads = SC3_DF2_KH; s.head = SC3_DF2_H; s.ff = SC3_DF2_FF; s.window = SC3_DF2_WIN; s.block = 8; s.conv_group = 16; s.sel_rank = SC3_DF2_RANK; s.top_k = SC3_DF2_TOPK; s.causal = 1; s.mask = 248077; s.vocab = g.vocab; s.rank = g.rank; s.theta = 1e7f; s.eps = 1e-6f; s.mixed = true; s.taps = { 19, 23, 27, 31, 35 }; }
        else if (h.version == DF2_VERSION_FOUR) refuse(who + " has 4 bits a weight already"); else if (h.version != DF2_VERSION) refuse(who + " has version " + num(h.version) + " of the format, which this hexed does not know", UNSUPPORTED);
        else { if (!h.n_taps || h.n_taps > DF2_MAX_TAPS || !h.layers || h.layers > 1000 || !h.width || h.width > (1u << 20) || !h.conv_group || h.width % h.conv_group || (uint64_t) h.heads * h.head > (1u << 20) || (uint64_t) h.kv_heads * h.head > (1u << 20) || h.ff > (1u << 22) || h.vocab > (1u << 24) || h.sel_rank > (1u << 16)) refuse(who + " has no valid header");
            s.layers = h.layers; s.width = h.width; s.heads = h.heads; s.kv_heads = h.kv_heads; s.head = h.head; s.ff = h.ff; s.window = h.window; s.block = h.block; s.conv_group = h.conv_group; s.sel_rank = h.sel_rank; s.top_k = h.top_k; s.causal = h.causal; s.mask = h.mask; s.vocab = h.vocab; s.rank = h.rank; s.theta = h.theta; s.eps = h.eps; s.embd_scale = h.embd_scale; s.logit_scale = h.logit_scale; s.mixed = h.mixed != 0; s.taps.assign(h.taps, h.taps + h.n_taps); }
        std::string why; p = df2::plan(s, why); if (!why.empty()) refuse(who + ": " + why); if (p.bytes != file.n) refuse(who + " is not complete, or something else than its header says"); if (h.version == DF2_VERSION && memcmp(p.header.data(), file.p, p.header.size())) refuse(who + " has its parts elsewhere than this hexed looks for them", UNSUPPORTED); }
    bool row(uint32_t i, uint32_t r, float * x) const {
        const df2::Mat2 & m = p.m[i]; const bool a = i == s.a(); const uint32_t kt = m.K / 32, st = r / 32, j = r % 32, per = a ? 31u * SC3_DF2_BLK / (kt * 2048) * 2 : 1; const uint8_t * w0 = file.p + p.stream + (uint64_t) SC3_DF2_BLK * m.blk, * sec = file.p + p.sec[s.section_of(i)].at, * gr = w0 + 32ull * SC3_DF2_BLK * (a ? st / per : 0);
        const uint8_t * bk = a ? gr + st % per * 256 : sec + m.bank + st * 256, * sl = a ? gr + 32768 + st % per * 128 : sec + m.scale + st * 128, * w = (a ? gr + SC3_DF2_BLK + (uint64_t) (st % per / 2) * kt * 2048 : w0 + (uint64_t) (st / 2) * kt * 2048) + st % 2 * 1024;
        uint32_t e; int32_t zp; uint16_t g; memcpy(&e, bk + 4 * j, 4); memcpy(&zp, bk + 128 + 4 * j, 4); memcpy(&g, sl + 4 * j, 2); const int sh = 24 - (int) (e >> 10); if (sh < 10 || sh > 16) refuse("the drafter's file is damaged"); const float d = std::ldexp(ggml_fp16_to_fp32(g), 6 - sh); int64_t sum = 0;
        for (uint32_t k = 0; k < m.K; k++) { const int v = (int8_t) w[(uint64_t) (k >> 5) * 2048 + (k >> 2 & 7) * 128 + j * 4 + (k & 3)]; sum += v; x[k] = (float) v * d; } if (zp + 128 * sum != (1ll << (sh + 7)) + (1ll << (sh - 9))) refuse("the drafter's file is damaged"); return r < m.rows; }
};
int from_eight(const DrafterJob & job) {
    const std::string in = job.drafter, books = in.substr(0, in.size() - 4) + ".books", df = job.out + ".df2", bo = job.out + ".books"; if (!job.four) refuse("a .df2 file has 8 bits a weight already; --quant Q4 makes one with 4 of it");
    const Eight e(in); struct stat sb; if (stat(books.c_str(), &sb) || !S_ISREG(sb.st_mode)) refuse("the drafter's second file is missing: " + printable(books)); df2::Shape s = e.s; s.four = true; std::string why; const df2::Plan p = df2::plan(s, why); if (!why.empty()) refuse(why, UNSUPPORTED);
    printf("DFlash2 drafter: %u layers, width %u, from 8 to 4 bits a weight\n  %s: %s instead of %s\n  %s: %s, as before\n", s.layers, s.width, printable(df).c_str(), gigabytes(p.bytes).c_str(), gigabytes(e.p.bytes).c_str(), printable(bo).c_str(), gigabytes((uint64_t) sb.st_size).c_str()); fflush(stdout); if (job.dry) return OK;
    struct stat st; for (const auto & x : { df, bo }) if (lstat(x.c_str(), &st) == 0) refuse(printable(x) + " is there already; it was not changed. Name another with --out");
    const std::string dir = df.find('/') == std::string::npos ? "." : df.substr(0, df.rfind('/') + 1); struct statvfs vf; if (statvfs(dir.c_str(), &vf)) refuse("cannot use the folder " + printable(dir) + ": " + strerror(errno)); const uint64_t room = (uint64_t) vf.f_bavail * vf.f_frsize, need = p.bytes + (uint64_t) sb.st_size + 5000000000ull; if (room < need) refuse("not enough room: " + gigabytes(need) + " needed, 5 GB of it to stay free; " + gigabytes(room) + " are free");
    struct sigaction sa = {}; sa.sa_handler = on_stop; sigaction(SIGINT, &sa, nullptr); sigaction(SIGTERM, &sa, nullptr); omp_set_num_threads(job.threads); const Clock all;
    { Output o; o.open_new(df, p.bytes); memcpy(o.p, p.header.data(), p.header.size()); for (uint32_t i = 0; i < s.sections(); i++) memcpy(o.p + p.sec[i].at, e.file.p + e.p.sec[i].at, 4ull * (i && i <= s.layers ? s.floats_of_layer() : s.width));
      const RowOf row = [&](uint32_t i, uint32_t r, float * x) { return e.row(i, r, x); }; const Writer w = { s, p, o.p, row }; w.all(); o.keep(); }
    try { const Mapped from(books); Output o; o.open_new(bo, from.n); memcpy(o.p, from.p, from.n); o.keep(); } catch (...) { unlink(df.c_str()); throw; }
    printf("wrote %s and %s in %.0f s\n", printable(df).c_str(), printable(bo).c_str(), all.s()); how_to_use(df, "MODEL.gguf"); return OK;
}

} // namespace

bool looks_like_drafter(const std::string & path) { struct stat st; if (stat(path.c_str(), &st)) return false; if (S_ISDIR(st.st_mode)) return true; return ends(path, ".safetensors") || ends(path, ".df2"); }

int brew_drafter(const DrafterJob & job) {
    if (ends(job.drafter, ".df2")) return from_eight(job);
    Source src; open_source(src, job.drafter, job.config); if (job.main_model.empty()) { (void) shape_of(src); refuse("which main model does the drafter work for? hexed brew DRAFTER.safetensors --for MODEL.gguf"); }
    const Drafter f(src); df2::Shape s = f.s; Target target(job.main_model); const int64_t N = s.width;
    if (target.out.width != N || target.embd.width != N) refuse("this drafter belongs to another main model: it works with a width of " + num(s.width) + ", " + printable(target.name.empty() ? job.main_model[0] : target.name) + " has " + num((uint64_t) target.out.width));
    if (target.out.rows != s.vocab || target.embd.rows != s.vocab) refuse("this drafter belongs to another main model: it knows " + num(s.vocab) + " tokens, " + printable(target.name.empty() ? job.main_model[0] : target.name) + " has " + num((uint64_t) target.out.rows));
    s.rank = job.rank ? (uint32_t) job.rank : 512; s.four = job.four; if (s.rank >= s.width) refuse("the drafter's width of " + num(s.width) + " is too small for a short output matrix of " + num(s.rank)); std::string why; df2::Plan p = df2::plan(s, why); if (!why.empty()) refuse(why, UNSUPPORTED);
    uint64_t weights = 0; for (uint32_t i = 0; i < s.sel(); i++) weights += (uint64_t) p.m[i].rows * p.m[i].cols; std::string taps; for (uint32_t t : s.taps) taps += (taps.empty() ? "" : ", ") + num(t);
    printf("DFlash2 drafter: %u layers, width %u, %u and %u heads of %u, %u inner values, %.2f billion weights\n  reads layers %s of the main model, drafts %u tokens at a time, window %s, block %s\n  for %s: %s, %u tokens\n", s.layers, s.width, s.heads, s.kv_heads, s.head, s.ff, (double) weights / 1e9, taps.c_str(), s.block - 1, s.window ? num(s.window).c_str() : "open", s.causal ? "looks back only" : "sees all of itself", printable(target.arch).c_str(), printable(target.name.empty() ? job.main_model[0] : target.name).c_str(), s.vocab);
    const std::string df = job.out + ".df2", bo = job.out + ".books"; printf("  %s: %s\n  %s: %s\n", printable(df).c_str(), gigabytes(p.bytes).c_str(), printable(bo).c_str(), gigabytes((uint64_t) s.vocab * s.sel_rank * 4).c_str());
    fflush(stdout); if (job.dry) return OK;
    struct stat st; for (const auto & x : { df, bo }) if (lstat(x.c_str(), &st) == 0) refuse(printable(x) + " is there already; it was not changed. Name another with --out");
    const std::string dir = df.find('/') == std::string::npos ? "." : df.substr(0, df.rfind('/') + 1); struct statvfs vf; if (statvfs(dir.c_str(), &vf)) refuse("cannot use the folder " + printable(dir) + ": " + strerror(errno)); const uint64_t room = (uint64_t) vf.f_bavail * vf.f_frsize, need = p.bytes * 5 / 4 + (uint64_t) s.vocab * s.sel_rank * 4 + 5000000000ull; if (room < need) refuse("not enough room: " + gigabytes(need) + " needed, 5 GB of it to stay free; " + gigabytes(room) + " are free");
    struct sigaction sa = {}; sa.sa_handler = on_stop; sigaction(SIGINT, &sa, nullptr); sigaction(SIGTERM, &sa, nullptr); omp_set_num_threads(job.threads); const Clock all;

    // what comes out at the drafter's end, for every place of the sample texts
    std::vector<std::string> samples = job.samples; if (samples.empty()) samples = built_in_samples(); const size_t want = std::max<size_t>(1500, (size_t) (3 * N / (s.block - 1) + 200)); std::vector<Text> texts = run_main(job.main_model, s, samples, want, job.threads); const Runner run(f); Floats X;
    if (!src.config.contains("input_embedding_scale") && !(src.config.contains("dflash_config") && src.config["dflash_config"].contains("input_embedding_scale"))) { // some main models scale their embedding, and the drafter was trained on what they make of it
        Floats e((size_t) N); double ab = 0, aa = 0, bb = 0; for (const auto & t : texts) for (size_t i = 0; i < t.start.size() / (size_t) N; i++) { target.embd.read(t.ids[i], e.data()); for (int64_t q = 0; q < N; q++) { const double a = e[(size_t) q], b = t.start[i * (size_t) N + (size_t) q]; ab += a * b; aa += a * a; bb += b * b; } }
        const double k = aa > 0 ? ab / aa : 1, off = bb > 0 ? 1 - ab * ab / (aa * bb) : 1; if (off < 1e-4 && k > 0 && std::fabs(k - 1) > 1e-3) { s.embd_scale = (float) k; p = df2::plan(s, why); printf("the main model scales its embedding by %.4f; so does the drafter's input\n", k); } } std::vector<char> second; // of every other stretch: kept apart for the judgement
    Floats mask((size_t) N); target.embd.read(s.mask, mask.data());
    const auto blocks = [&](const Text & t, const std::vector<int> & at) { Floats e((size_t) N), x(at.size() * s.block * (size_t) N); for (size_t b = 0; b < at.size(); b++) { target.embd.read(t.ids[(size_t) at[b]], e.data()); for (uint32_t j = 0; j < s.block; j++) { float * to = &x[(b * s.block + j) * (size_t) N]; const float * from = j ? mask.data() : e.data(); for (int64_t q = 0; q < N; q++) to[q] = from[q] * s.embd_scale; } } return x; };
    { // Does the drafter guess what the main model would write, and with which values? With one kind, two texts are enough; with two, as many as it takes for a clear difference
      const bool two = std::none_of(texts.begin(), texts.end(), [](const Text & t) { return t.mixed.empty(); }); long hit[2] = { 0, 0 }, only[2] = { 0, 0 }, n = 0; const auto clear = [&] { const double d = (double) (only[1] - only[0]); return d * d >= 9. * (double) (only[0] + only[1]) && only[0] + only[1] >= 10; }; // three standard deviations of a coin
      std::vector<size_t> order(texts.size()); std::iota(order.begin(), order.end(), 0); std::stable_sort(order.begin(), order.end(), [](size_t a, size_t b) { return a % 3 < b % 3; }); // different kinds of text first
      for (size_t k = 0; k < order.size() && !(two ? clear() : k >= 2); k++) { const Text & t = texts[order[k]]; if (t.ask.empty()) continue; std::vector<Context> ctx; ctx.push_back(run.read(t.taps)); if (two) ctx.push_back(run.read(t.mixed));
          for (size_t a = 0; a < t.ask.size(); a += 16) { const std::vector<int> few(t.ask.begin() + (long) a, t.ask.begin() + (long) std::min(t.ask.size(), a + 16)); std::vector<char> h[2]; for (int w = 0; w <= two; w++) { Floats x = blocks(t, few); run.draft(ctx[(size_t) w], few, x); h[w] = fitting(target.out, &t.next[a], few.size(), x, s.block); }
              for (size_t i = 0; i < few.size(); i++) { n++; hit[0] += h[0][i]; if (two) { hit[1] += h[1][i]; only[0] += h[0][i] && !h[1][i]; only[1] += h[1][i] && !h[0][i]; } } } say("first guesses: " + num((uint64_t) n) + " places"); }
      // a drafter's configuration may name them, as vLLM reads it; then that counts, and the measurement only warns
      std::string named; { const json d = src.config.contains("dflash_config") ? src.config["dflash_config"] : json::object(); for (const json * j : { (const json *) &src.config, &d }) if (j->contains("aux_hidden_state") && (*j)["aux_hidden_state"].is_string()) named = (*j)["aux_hidden_state"].get<std::string>(); }
      s.mixed = two && (named.empty() ? hit[1] > hit[0] : named == "hc_mix"); p = df2::plan(s, why); const double all_ = (double) std::max(1l, n), share = 100. * (double) hit[s.mixed] / all_;
      if (two) { printf("the main model has several streams; the drafter's first guess is what the main model would write in %.1f %% with their mean, in %.1f %% with the layer's own mix of them (%ld places): the %s is taken\n", 100. * (double) hit[0] / all_, 100. * (double) hit[1] / all_, n, s.mixed ? "mix" : "mean"); if (!named.empty()) { printf("its config.json names them: %s\n", named.c_str()); if (clear() && s.mixed != (hit[1] > hit[0])) fprintf(stderr, "hexed: warning: the drafter guesses clearly better with the other kind; its config.json may be wrong\n"); } else if (!clear()) fprintf(stderr, "hexed: warning: that is no clear difference; --samples with more and longer texts may make one\n"); }
      else printf("the drafter's first guess is what the main model would write in %.1f %% of %ld places\n", share, n);
      if (share < 20) fprintf(stderr, "hexed: warning: the drafter hardly ever guesses right on the sample texts. Does it belong to this main model, and to this version of it?\n"); fflush(stdout); for (auto & t : texts) { if (s.mixed) t.taps.swap(t.mixed); Floats().swap(t.mixed); } }
    { Clock c; size_t total = 0, done = 0; for (const auto & t : texts) total += t.ids.size(); FILE * dump = job.dump.empty() ? nullptr : fopen(job.dump.c_str(), "wb");
      for (size_t k = 0; k < texts.size(); k++) { Text & t = texts[k]; const Context ctx = run.read(t.taps); const int n = (int) t.ids.size(), first = 8, group = 16; if (dump) { const uint32_t h[2] = { (uint32_t) n, (uint32_t) first }; fwrite(h, 4, 2, dump); fwrite(t.ids.data(), 4, (size_t) n, dump); fwrite(t.taps.data(), 4, t.taps.size(), dump); } Floats().swap(t.taps);
        for (int a = first; a + 1 < n; a += group) { std::vector<int> at; for (int i = a; i < std::min(n - 1, a + group); i++) at.push_back(i); Floats x = blocks(t, at);
            run.draft(ctx, at, x); for (size_t b = 0; b < at.size(); b++) { const float * from = &x[(b * s.block + 1) * (size_t) N]; X.insert(X.end(), from, from + (size_t) (s.block - 1) * (size_t) N); second.insert(second.end(), s.block - 1, (char) (at[b] / 128 % 4 == 3)); } }
        done += (size_t) n; say("drafter: " + num(done) + " of " + num(total) + " places, " + num((uint64_t) c.s()) + " s"); }
      if (dump) { fclose(dump); if ((dump = fopen((job.dump + ".x").c_str(), "wb"))) { fwrite(X.data(), 4, X.size(), dump); fclose(dump); } } }
    for (float q : X) if (!std::isfinite(q)) refuse("the drafter gave a value that is not a number; its weights or config.json may not be right", ENGINE_FAILED);

    // the short output matrix, judged on places it was not made from; then made from all
    Clock c; const Square K = gram(target.out.rows, N, [&](int64_t r, float * to) { target.out.read(r, to); }); std::vector<char> fit(second.size()), every(second.size(), 1); std::vector<int64_t> test; for (size_t i = 0; i < second.size(); i++) { fit[i] = !second[i]; if (second[i]) test.push_back((int64_t) i); }
    if (test.size() > 512) { std::vector<int64_t> few; for (size_t i = 0; i < 512; i++) few.push_back(test[i * test.size() / 512]); test.swap(few); } if (test.empty()) { fit = every; } say("output layer read, " + num((uint64_t) c.s()) + " s");
    std::vector<double> begin; for (;;) { Short sh = squeeze(K, target.out.rows, X, fit, N, s.rank, 0.02, begin); finish(sh, target.out); const Missed m = judge(sh, target.out, X, test); printf("short output matrix of %u: %.2f %% of the variance; on %ld places not used for it, the best token is missed in %.2f %%, one of the 16 best in %.2f %%\n", s.rank, 100 * sh.kept, m.n, 100 * m.best, 100 * m.sixteen); fflush(stdout);
        if (job.rank || s.rank == 1024 || m.best <= 0.01 || s.width <= 1024) break; say("that misses too many; trying 1,024 numbers"); s.rank = 1024; p = df2::plan(s, why); if (!why.empty()) refuse(why, UNSUPPORTED); }
    Short sh = squeeze(K, target.out.rows, X, every, N, s.rank, 0.02, begin); finish(sh, target.out); say("output matrix done, " + num((uint64_t) c.s()) + " s");

    // the files
    std::vector<Floats> sec(s.sections()); floats(*f.hidden_norm, sec[0]); for (uint32_t l = 0; l < s.layers; l++) { const Layer & y = f.layers[l]; for (const Tensor * t : { y.in, y.post, y.ab, y.mb, y.qn, y.kn }) floats(*t, sec[1 + l]); } floats(*f.norm, sec[s.layers + 1]);
    { Output o; o.open_new(df, p.bytes); memcpy(o.p, p.header.data(), p.header.size()); for (uint32_t i = 0; i < s.sections(); i++) memcpy(o.p + p.sec[i].at, sec[i].data(), sec[i].size() * 4); const RowOf row = [&](uint32_t i, uint32_t r, float * x) { const df2::Mat2 & m = p.m[i]; std::fill(x, x + m.K, 0.f); if (r >= m.rows) return false;
          if (i == s.p()) { for (uint32_t k = 0; k < m.cols; k++) x[k] = sh.P[(size_t) k * sh.rank + r]; return true; } if (i == s.a()) { memcpy(x, &sh.A[(size_t) r * sh.rank], 4u * m.cols); return true; }
          const Tensor * t = i == df2::FC ? f.fc : i == s.sel() ? f.select : f.layers[(i - 1) / df2::PER].m[(i - 1) % df2::PER]; t->read((uint64_t) r * m.cols, m.cols, x); return true; };
      const Writer w = { s, p, o.p, row }; w.all();
      for (uint32_t i = 0; i < s.sections(); i++) if (memcmp(o.p + p.sec[i].at, sec[i].data(), sec[i].size() * 4)) refuse("a section does not read back as it was written", ENGINE_FAILED);
      o.keep(); }
    try { write_books(f, bo); } catch (...) { unlink(df.c_str()); throw; } // one is no use without the other
    printf("wrote %s and %s in %.0f s\n", printable(df).c_str(), printable(bo).c_str(), all.s()); how_to_use(df, job.main_model[0].substr(job.main_model[0].rfind('/') + 1)); return OK;
}
void drop_unfinished_drafter() { drop_part(); }

} // namespace hexed
