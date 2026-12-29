/* Reference of the drafter: sim-test/dflash2/draft.cpp with the variants that the NPU code needs. acc.sh runs it over six texts.
 * ref DRAFTER.safetensors MODEL.gguf FEATURES THREADS [STEP]: DFlash2 in plain C++, a reference: at every STEP-th token of the answers it drafts 7 tokens and compares them with the text.
 * PLACES=FILE: a line for every place: position, tokens that fitted, and for each of the 7 its probability among the 16 candidates.
 * R8=127: every weight matrix rounded to one signed byte with a scale an output, as cli/quasar/df2_pack.c stores it (7: to 4 bits). SHORT=FILE SR=512 SC=64: scores only for the SC best of the
 * short output matrix (cli/quasar/df2_short.cpp), its first SR numbers in between. XD=FILE: writes the inputs of the output layer.
 * DUMP=FILE AT=PLACE NEW=n BLOCK=M (with TEXT, R8=127, LAYERS=k: only the first k layers): one drafting step for the simulator, sim-test/df2/main.c: M positions from PLACE on, the n tokens before it new; then ends.
 * NOISE=0.01: the last values off by so much of their size, at random, as rounding on the NPU leaves them.
 * QS=FILE: for every place and each of the 7, given that all tokens before it are those of the text: the rank of the text's token among the 16 candidates (-1: not there) and the 16 scores.
 * HESS=FOLDER: for every matrix the mean of x x' over all inputs x that it saw (floats, FOLDER/NAME, first u32 columns, u32 inputs), for quant4.py.
 * Weights stay in the file (BF16, mapped). The target gives embedding and output layer. FEATURES from feat. */
#include "ggml.h"
#include "gguf.h"
#include <arm_neon.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <numeric>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
typedef std::vector<float> V; enum { D = 2048, H = 128, QH = 16, KH = 2, B = 8, TOPK = 16, RANK = 256, NL = 5, MASK = 248077, WIN = 2048 };
static const uint8_t * map(const char * p) { const int f = open(p, O_RDONLY); struct stat s; if (f < 0 || fstat(f, &s)) { perror(p); exit(2); } void * m = mmap(nullptr, (size_t) s.st_size, PROT_READ, MAP_PRIVATE, f, 0); close(f); if (m == MAP_FAILED) exit(2); return (const uint8_t *) m; }
static const uint8_t * W; static std::string J; static size_t base;
static std::map<const uint16_t *, std::string> name_of;
static const uint16_t * w(const std::string & n, size_t want) { /* a tensor of so many numbers */
    const size_t i = J.find("\"" + n + "\""); if (i == std::string::npos) { fprintf(stderr, "no %s\n", n.c_str()); exit(2); }
    const size_t o = J.find("\"data_offsets\"", i); unsigned long long a, b; if (sscanf(J.c_str() + J.find('[', o), "[%llu,%llu]", &a, &b) != 2 && sscanf(J.c_str() + J.find('[', o), "[%llu, %llu]", &a, &b) != 2) exit(2);
    name_of[(const uint16_t *) (W + base + a)] = n; if (b - a != want * 2) { fprintf(stderr, "%s has %llu bytes\n", n.c_str(), b - a); exit(2); } return (const uint16_t *) (W + base + a); }
static inline void wide(const uint16_t * s, float * d, int n) { for (int i = 0; i < n; i++) { const uint32_t u = (uint32_t) s[i] << 16; memcpy(&d[i], &u, 4); } } // not through a uint32_t pointer: with other options than -march=native GCC then reads old values
/* by hand: with -ftrapping-math GCC adds one after the other */
static inline float dot(const float * a, const float * b, int n) { float32x4_t s[4] = { vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0) }; for (int k = 0; k < n; k += 16) for (int j = 0; j < 4; j++) s[j] = vfmaq_f32(s[j], vld1q_f32(a + k + 4 * j), vld1q_f32(b + k + 4 * j)); return vaddvq_f32(vaddq_f32(vaddq_f32(s[0], s[1]), vaddq_f32(s[2], s[3]))); }
static long miss, miss_n, m1, m1n; static float R8 = 0; static int SR = 0, SC = 0; static std::vector<float> SU; static std::vector<int8_t> SA; static std::vector<float> SS;
static std::map<const uint16_t *, std::pair<std::vector<float>, long>> hess; static bool want_h = false;
static void gather(const uint16_t * m, int cols, const V & x) { auto & h = hess[m]; if (h.first.empty()) h.first.assign((size_t) cols * cols, 0.f); const int n = (int) (x.size() / (size_t) cols); h.second += n; float * a = h.first.data();
    #pragma omp parallel for schedule(dynamic, 16)
    for (int i = 0; i < cols; i++) for (int t = 0; t < n; t++) { const float * v = x.data() + (size_t) t * cols; const float f = v[i]; float * o = a + (size_t) i * cols; for (int k = 0; k <= i; k++) o[k] += f * v[k]; } }
static V mul(const uint16_t * m, int rows, int cols, const V & x) { /* x: n x cols -> n x rows */
    const int n = (int) (x.size() / (size_t) cols); V y((size_t) n * rows); if (want_h) gather(m, cols, x);
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; r++) { alignas(64) float b[10240]; wide(m + (size_t) r * cols, b, cols); if (R8) { const int seg = cols; for (int g = 0; g < cols; g += seg) { float mx = 1e-30f; for (int k = g; k < g + seg; k++) mx = std::max(mx, std::fabs(b[k])); const float sc = mx / R8; for (int k = g; k < g + seg; k++) b[k] = std::nearbyint(b[k] / sc) * sc; } } for (int i = 0; i < n; i++) { const float * v = x.data() + (size_t) i * cols; y[(size_t) i * rows + r] = dot(b, v, cols); } }
    return y; }
static void rms(V & x, int n, const uint16_t * g) { alignas(64) float b[D]; wide(g, b, n); for (size_t i = 0; i < x.size(); i += (size_t) n) { double s = 0; for (int k = 0; k < n; k++) s += (double) x[i + k] * x[i + k]; const float f = (float) (1 / std::sqrt(s / n + 1e-6)); for (int k = 0; k < n; k++) x[i + k] *= f * b[k]; } }
static void rope(V & x, int heads, int pos0) { static float f[H / 2]; if (!f[0]) for (int i = 0; i < H / 2; i++) f[i] = (float) std::pow(1e7, -2.0 * i / H);
    for (size_t t = 0; t < x.size() / (size_t) (heads * H); t++) for (int h = 0; h < heads; h++) { float * v = &x[(t * heads + h) * H]; for (int i = 0; i < H / 2; i++) { const double a = (double) (pos0 + (int) t) * f[i]; const float c = (float) std::cos(a), s = (float) std::sin(a), p = v[i], q = v[i + H / 2]; v[i] = p * c - q * s; v[i + H / 2] = p * s + q * c; } } }
struct Layer { const uint16_t *in, *post, *q, *k, *v, *o, *qn, *kn, *up, *gate, *down, *ap, *ab, *mp, *mb; } LY[NL];
static V conv(const V & x, const V & dyn, const uint16_t * basek, int side) { /* two taps: the token and the one before it in the block */
    const int n = (int) (x.size() / D); V y(x.size()); alignas(64) float b[2 * D]; wide(basek + side * 2 * D, b, 2 * D);
    for (int t = 0; t < n; t++) for (int k = 0; k < D; k++) { const float * c = &dyn[(size_t) t * 512 + side * 256]; float s = (c[k / 16] + b[k]) * x[(size_t) t * D + k]; if (t) s += (c[128 + k / 16] + b[D + k]) * x[(size_t) (t - 1) * D + k]; y[(size_t) t * D + k] = s; }
    return y; }
static std::vector<int> best16(const float * l, int n) { /* falling */
    std::vector<int> x((size_t) TOPK); std::iota(x.begin(), x.end(), 0); const auto up = [l](int p, int q) { return l[p] > l[q]; }; std::make_heap(x.begin(), x.end(), up); float low = l[x[0]];
    for (int i = TOPK; i < n; i++) if (l[i] > low) { std::pop_heap(x.begin(), x.end(), up); x.back() = i; std::push_heap(x.begin(), x.end(), up); low = l[x[0]]; }
    std::sort(x.begin(), x.end(), up); return x; }
/* scores outside the SC best of the short output matrix to minus infinity */
static void shorten(const float * xx, float * lg, size_t nv) {
    std::vector<float> y((size_t) SR, 0.f); for (int k = 0; k < D; k++) for (int r = 0; r < SR; r++) y[r] += xx[k] * SU[(size_t) k * SR + r]; std::vector<float> ap(nv);
    for (size_t i = 0; i < nv; i++) { const int8_t * s8 = &SA[i * SR]; float s = 0; for (int r = 0; r < SR; r++) s += y[r] * s8[r]; ap[i] = s * SS[i]; }
    std::vector<float> top(ap); std::nth_element(top.begin(), top.begin() + SC - 1, top.end(), std::greater<float>()); const float lim = top[SC - 1]; const std::vector<int> t16 = best16(lg, (int) nv);
    for (int k = 0; k < 16; k++) { miss_n++; miss += ap[t16[k]] < lim; if (!k) { m1n++; m1 += ap[t16[0]] < lim; } } for (size_t i = 0; i < nv; i++) if (ap[i] < lim) lg[i] = -1e30f; }
int main(int c, char ** a) {
    if (c < 5) return 2; FILE * qs = getenv("QS") ? fopen(getenv("QS"), "w") : nullptr; FILE * pl = getenv("PLACES") ? fopen(getenv("PLACES"), "w") : nullptr;
    want_h = getenv("HESS") != nullptr; if (getenv("R8")) R8 = atof(getenv("R8")); FILE * xd = getenv("XD") ? fopen(getenv("XD"), "wb") : nullptr;
    if (getenv("SHORT")) { FILE * q = fopen(getenv("SHORT"), "rb"); int r[2]; if (!q || fread(r, 4, 2, q) != 2) return 2; const int full = r[0]; SR = getenv("SR") ? atoi(getenv("SR")) : full; SC = atoi(getenv("SC")); std::vector<float> u((size_t) D * full); if (fread(u.data(), 4, u.size(), q) != u.size()) return 2; SU.resize((size_t) D * SR); for (int k = 0; k < D; k++) memcpy(&SU[(size_t) k * SR], &u[(size_t) k * full], SR * 4); SA.resize((size_t) 248320 * SR); SS.resize(248320); std::vector<float> w((size_t) full); const float lv = getenv("SB") && atoi(getenv("SB")) == 4 ? 7.f : 127.f; for (int i = 0; i < 248320; i++) { if (fread(w.data(), 4, full, q) != (size_t) full) return 2; float m = 1e-30f; for (int k = 0; k < SR; k++) m = std::max(m, std::fabs(w[k])); SS[i] = m / lv; for (int k = 0; k < SR; k++) SA[(size_t) i * SR + k] = (int8_t) std::nearbyint(w[k] / SS[i]); } fclose(q); }
    const int th = atoi(a[4]), step = c > 5 ? atoi(a[5]) : 1; W = map(a[1]); uint64_t hn; memcpy(&hn, W, 8); J.assign((const char *) W + 8, hn); base = 8 + hn;
    for (int l = 0; l < NL; l++) { const std::string p = "layers." + std::to_string(l) + "."; LY[l] = { w(p + "input_layernorm.weight", D), w(p + "post_attention_layernorm.weight", D), w(p + "self_attn.q_proj.weight", D * D), w(p + "self_attn.k_proj.weight", 256 * D), w(p + "self_attn.v_proj.weight", 256 * D), w(p + "self_attn.o_proj.weight", D * D), w(p + "self_attn.q_norm.weight", H), w(p + "self_attn.k_norm.weight", H),
        w(p + "mlp.up_proj.weight", 6144 * D), w(p + "mlp.gate_proj.weight", 6144 * D), w(p + "mlp.down_proj.weight", 6144 * D), w(p + "attention_conv.kernel_projection.weight", 512 * D), w(p + "attention_conv.base_kernel", 4 * D), w(p + "mlp_conv.kernel_projection.weight", 512 * D), w(p + "mlp_conv.base_kernel", 4 * D) }; }
    const uint16_t *fc = w("fc.weight", (size_t) D * 10240), *hnorm = w("hidden_norm.weight", D), *norm = w("norm.weight", D), *sel = w("candidate_selector.hidden_projection.weight", RANK * D); const size_t nv = 248320; const uint16_t *pre = w("candidate_selector.predecessor_codebook", nv * RANK), *suc = w("candidate_selector.successor_codebook", nv * RANK);
    gguf_init_params gp = { true, nullptr }; ggml_context * gc = nullptr; gp.ctx = &gc; gguf_context * g = gguf_init_from_file(a[2], gp); if (!g) return 1; const uint8_t * M = map(a[2]);
    const auto tens = [&](const char * n) { ggml_tensor * t = ggml_get_tensor(gc, n); if (!t) { fprintf(stderr, "no %s\n", n); exit(1); } t->data = (void *) (M + gguf_get_data_offset(g) + gguf_get_tensor_offset(g, gguf_find_tensor(g, n))); return t; };
    ggml_tensor *emb = tens("token_embd.weight"), *out = tens("output.weight"); const auto conv_f = ggml_get_type_traits(emb->type)->to_float; fprintf(stderr, "embedding %s, output layer %s\n", ggml_type_name(emb->type), ggml_type_name(out->type));
    std::vector<uint16_t> ow(nv * D); { const auto of = ggml_get_type_traits(out->type)->to_float;
        #pragma omp parallel for schedule(static)
        for (size_t o = 0; o < nv; o++) { alignas(64) float b[D]; of((const char *) out->data + o * out->nb[1], b, D); for (int k = 0; k < D; k++) { uint32_t u; memcpy(&u, &b[k], 4); ow[o * D + k] = (uint16_t) ((u + 0x8000u) >> 16); } } }
    FILE * f = fopen(a[3], "rb"); if (!f) return 2; unsigned h[2]; double sumlen7 = 0, sumlen4 = 0; long steps7 = 0, steps4 = 0; std::vector<long> hit(B, 0); long tries = 0;
    for (int text = 0; fread(h, 4, 2, f) == 2; text++) {
        const int n = (int) h[0]; std::vector<int32_t> id((size_t) n); V ft((size_t) n * 10240); if (fread(id.data(), 4, (size_t) n, f) != (size_t) n || fread(ft.data(), 4, ft.size(), f) != ft.size()) return 2;
        if (getenv("TEXT") && atoi(getenv("TEXT")) != text) continue;
        V ctx = mul(fc, D, 10240, ft); V taps; if (getenv("DUMP")) taps = ft; V().swap(ft); rms(ctx, D, hnorm); V K[NL], X[NL];
        for (int l = 0; l < NL; l++) { K[l] = mul(LY[l].k, 256, D, ctx); rms(K[l], H, LY[l].kn); rope(K[l], KH, 0); X[l] = mul(LY[l].v, 256, D, ctx); }
        std::vector<int> len((size_t) n, -1); std::vector<long> th_(B, 0); long tr = 0;
        std::vector<V> snap; const char * dump = getenv("DUMP"); const float noise = getenv("NOISE") ? (float) atof(getenv("NOISE")) : 0.f; uint32_t rs = 2463534242u; const int run = getenv("LAYERS") ? atoi(getenv("LAYERS")) : NL; for (int at = dump ? atoi(getenv("AT")) : (int) h[1]; at + 1 < n; at += step) { /* the token at `at` is known but not read yet */
            V x((size_t) B * D); for (int t = 0; t < B; t++) conv_f((const char *) emb->data + (size_t) (t ? (int) MASK : id[(size_t) at]) * emb->nb[1], &x[(size_t) t * D], D);
            for (int l = 0; l < NL; l++) { const Layer & y = LY[l]; if (l == run) break; if (dump && l) snap.push_back(x);
                V z = x; rms(z, D, y.in); V dyn = mul(y.ap, 512, D, z); z = conv(z, dyn, y.ab, 0); V q = mul(y.q, D, D, z), k = mul(y.k, 256, D, z), v = mul(y.v, 256, D, z); rms(q, H, y.qn); rms(k, H, y.kn); rope(q, QH, at); rope(k, KH, at);
                V o((size_t) B * D, 0.f); const int lo = std::max(0, at - WIN + 1);
                #pragma omp parallel for collapse(2) schedule(static)
                for (int t = 0; t < B; t++) for (int hd = 0; hd < QH; hd++) { const int kh = hd / (QH / KH), m = at - lo + t + 1; std::vector<float> s((size_t) m); const float * qq = &q[((size_t) t * QH + hd) * H]; float top = -1e30f;
                    for (int i = 0; i < m; i++) { const float * kk = i < at - lo ? &K[l][((size_t) (lo + i) * KH + kh) * H] : &k[((size_t) (i - (at - lo)) * KH + kh) * H]; const float u = dot(qq, kk, H); s[(size_t) i] = u / std::sqrt((float) H); top = std::max(top, s[(size_t) i]); }
                    float sum = 0; for (float & u : s) sum += u = std::exp(u - top); float * r = &o[((size_t) t * QH + hd) * H];
                    for (int i = 0; i < m; i++) { const float * vv = i < at - lo ? &X[l][((size_t) (lo + i) * KH + kh) * H] : &v[((size_t) (i - (at - lo)) * KH + kh) * H]; const float u = s[(size_t) i] / sum; for (int e = 0; e < H; e++) r[e] += u * vv[e]; } }
                o = mul(y.o, D, D, o); o = conv(o, dyn, y.ab, 1); for (size_t i = 0; i < x.size(); i++) x[i] += o[i]; if (dump) snap.push_back(x);
                z = x; rms(z, D, y.post); dyn = mul(y.mp, 512, D, z); z = conv(z, dyn, y.mb, 0); V u = mul(y.up, 6144, D, z), ga = mul(y.gate, 6144, D, z); for (size_t i = 0; i < u.size(); i++) u[i] *= ga[i] / (1 + std::exp(-ga[i])); z = conv(mul(y.down, D, 6144, u), dyn, y.mb, 1); for (size_t i = 0; i < x.size(); i++) x[i] += z[i]; }
            if (dump) snap.push_back(x);
            rms(x, D, norm); if (noise > 0) for (int t = 0; t < B; t++) { double e = 0; for (int k = 0; k < D; k++) e += (double) x[(size_t) t * D + k] * x[(size_t) t * D + k]; const float s = noise * (float) std::sqrt(e / D); for (int k = 0; k < D; k++) { float g = -6; for (int i = 0; i < 12; i++) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; g += (float) rs * 0x1p-32f; } x[(size_t) t * D + k] += s * g; } } if (xd) fwrite(&x[D], 4, 7 * D, xd); const V gate = mul(sel, RANK, D, x);
            V lgs((size_t) nv * (B - 1)); /* the output layer, unpacked once: ggml's own code runs only on the kind of processor it was built for */
            #pragma omp parallel for schedule(static)
            for (size_t o = 0; o < nv; o++) { alignas(64) float b[D]; wide(&ow[o * D], b, D); for (int t = 0; t < B - 1; t++) { const float * u = &x[(size_t) (t + 1) * D]; lgs[(size_t) t * nv + o] = dot(b, u, D); } }
            if (dump) { FILE * q = fopen(dump, "wb"); const int nw = atoi(getenv("NEW")), M = atoi(getenv("BLOCK")); const uint32_t hd[32] = { (uint32_t) nw, (uint32_t) M, (uint32_t) at }; fwrite(hd, 4, 32, q); const auto pad = [q]() { while (ftell(q) % 128) fputc(0, q); };
                V e((size_t) 2 * D); for (int t = 0; t < 2; t++) conv_f((const char *) emb->data + (size_t) (t ? (int) MASK : id[(size_t) at]) * emb->nb[1], &e[(size_t) t * D], D); fwrite(e.data(), 4, e.size(), q);
                float fr[H / 2]; for (int i = 0; i < H / 2; i++) fr[i] = (float) std::pow(1e7, -2.0 * i / H); for (int p = at - nw; p < at + M; p++) for (int w = 0; w < 2; w++) for (int i = 0; i < H / 2; i++) { const double a = (double) p * fr[i]; const float v = (float) (w ? std::sin(a) : std::cos(a)); fwrite(&v, 4, 1, q); }
                const auto half = [q](const float * v, size_t k) { std::vector<__fp16> u(k); for (size_t i = 0; i < k; i++) u[i] = (__fp16) v[i]; fwrite(u.data(), 2, k, q); };
                half(taps.data() + (size_t) (at - nw) * 10240, (size_t) nw * 10240);
                for (int w = 0; w < 2; w++) { std::vector<__fp16> u((size_t) NL << 20); /* the ring without the new tokens, and with them */
                    for (int l = 0; l < NL; l++) for (int p = std::max(0, at - WIN); p < at - (w ? 0 : nw); p++) for (int kh = 0; kh < KH; kh++) for (int i = 0; i < H; i++) { const int s = p % WIN, g = s / 32, c = s % 32; __fp16 * b = u.data() + ((size_t) l << 20) + ((size_t) kh << 18);
                        b[(g * 4 + i / 32) * 1024 + i % 32 / 2 * 64 + 2 * c + i % 2] = (__fp16) K[l][((size_t) p * KH + kh) * H + i]; b[(1 << 19) + (i / 32 * 64 + g) * 1024 + c / 2 * 64 + 2 * (i % 32) + c % 2] = (__fp16) X[l][((size_t) p * KH + kh) * H + i]; }
                    fwrite(u.data(), 2, u.size(), q); }
                if (snap.size() != 2 * (size_t) run) return 4; for (const V & v : snap) fwrite(v.data(), 4, (size_t) M * D, q); fwrite(x.data(), 4, (size_t) M * D, q); fwrite(gate.data(), 4, (size_t) M * RANK, q);
                for (int t = 1; t < M; t++) { const float * lg = lgs.data() + (size_t) (t - 1) * nv; const std::vector<int> ix = best16(lg, (int) nv); fwrite(ix.data(), 4, TOPK, q); for (int k : ix) fwrite(&lg[k], 4, 1, q); }
                for (int t = 1; t < M; t++) { float * lg = lgs.data() + (size_t) (t - 1) * nv; if (SC) shorten(&x[(size_t) t * D], lg, nv); const std::vector<int> ix = best16(lg, (int) nv); fwrite(ix.data(), 4, TOPK, q); for (int k : ix) fwrite(&lg[k], 4, 1, q); }
                printf("dumped: %d new, %d positions from %d\n", nw, M, at); return fclose(q); }
            std::vector<int> before(1, id[(size_t) at]); int pb = 0, ok = 0; bool on = true; float pro[B] = { 0 };
            for (int t = 1; t < B; t++) { const float * lg = lgs.data() + (size_t) (t - 1) * nv; if (SC) shorten(&x[(size_t) t * D], (float *) lg, nv);
                std::vector<int> ix = best16(lg, (int) nv);
                alignas(64) float pr[RANK], sr[RANK]; wide(pre + (size_t) before[(size_t) pb] * RANK, pr, RANK); int best = 0; float bs = -1e30f, all[TOPK]; for (int k = 0; k < TOPK; k++) { wide(suc + (size_t) ix[(size_t) k] * RANK, sr, RANK); float s = lg[ix[(size_t) k]]; for (int r = 0; r < RANK; r++) s += pr[r] * gate[(size_t) t * RANK + r] * sr[r]; all[k] = s; if (s > bs) { bs = s; best = k; } }
                float sum = 0; for (float u : all) sum += std::exp(u - bs); pro[t] = 1 / sum;
                if (at + t >= n) break;
                if (qs) { wide(pre + (size_t) id[(size_t) (at + t - 1)] * RANK, pr, RANK); float v[TOPK]; int me = -1; for (int k = 0; k < TOPK; k++) { wide(suc + (size_t) ix[(size_t) k] * RANK, sr, RANK); v[k] = lg[ix[(size_t) k]]; for (int r = 0; r < RANK; r++) v[k] += pr[r] * gate[(size_t) t * RANK + r] * sr[r]; if (ix[(size_t) k] == id[(size_t) (at + t)]) me = k; }
                    fprintf(qs, "%d %d %d %d", text, at, t, me); for (float u : v) fprintf(qs, " %.3f", u); fputs("\n", qs); }
                on = on && ix[(size_t) best] == id[(size_t) (at + t)]; ok += on; if (on && at + B - 1 < n) th_[(size_t) t]++; before = ix; pb = best; }
            len[(size_t) at] = ok; if (pl) { fprintf(pl, "%d %d %d", text, at, ok); for (int t = 1; t < B; t++) fprintf(pl, " %.4f", pro[t]); fputs("\n", pl); } if (at + B - 1 < n) tr++; }
        double l7 = 0, l4 = 0; long s7 = 0, s4 = 0; if (step == 1) { for (int i = (int) h[1]; i + B - 1 < n; s7++) { const int k = 1 + len[(size_t) i]; l7 += k; i += k; } for (int i = (int) h[1]; i + B - 1 < n; s4++) { const int k = 1 + std::min(4, len[(size_t) i]); l4 += k; i += k; } }
        printf("text %d: %d tokens, %ld places; accepted at least 1..7:", text, n - (int) h[1], tr); for (int t = 1; t < B; t++) { printf(" %.0f%%", 100.0 * (double) th_[(size_t) t] / (double) tr); hit[(size_t) t] += th_[(size_t) t]; } tries += tr; printf(" | counts %ld", tr); for (int t = 1; t < B; t++) printf(" %ld", th_[(size_t) t]); printf(" steps %ld %.0f %ld %.0f", s7, l7, s4, l4);
        if (s7) printf("; tokens a step with 7 drafted %.2f, with 4 %.2f", l7 / (double) s7, l4 / (double) s4);
        if (miss_n) printf(" | 16 best missed %.3f%%, best missed %.3f%%", 100.0 * miss / miss_n, 100.0 * m1 / m1n); puts(""); fflush(stdout); sumlen7 += l7; steps7 += s7; sumlen4 += l4; steps4 += s4; }
    printf("ALL: %ld places; accepted at least 1..7:", tries); for (int t = 1; t < B; t++) printf(" %.1f%%", 100.0 * (double) hit[(size_t) t] / (double) tries); if (steps7) printf("; tokens a step with 7 drafted %.2f, with 4 %.2f", sumlen7 / (double) steps7, sumlen4 / (double) steps4); puts("");
    for (auto & h : hess) { FILE * q = fopen((std::string(getenv("HESS")) + "/" + name_of[h.first]).c_str(), "wb"); const uint32_t k = (uint32_t) std::lround(std::sqrt((double) h.second.first.size())), z[2] = { k, (uint32_t) h.second.second }; if (!q) return 1; fwrite(z, 4, 2, q); for (float & u : h.second.first) u /= (float) h.second.second; fwrite(h.second.first.data(), 4, h.second.first.size(), q); fclose(q); } /* the lower half */
    if (xd) fclose(xd); if (pl) fclose(pl); if (qs) fclose(qs); return 0;
}
