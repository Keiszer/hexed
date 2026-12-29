/* quant4 IN.safetensors HESS OUT.safetensors OUT.q4: the drafter's matrices as whole numbers of 4 bits with a scale an output, chosen for small errors in the OUTPUTS (GPTQ; Frantar et al. 2022).
 * HESS: a folder from ref.cpp (HESS=), for every matrix H = the mean of x x' over real inputs x. The error of an output is d' H d = |L' d|^2 with H = L L' and d = weights - rounded ones. L' is
 * upper triangular: from the last input to the first every number is rounded so that it also makes up for the errors of those after it. Of several scales an output takes the best.
 * MODE=rtn: plain rounding, the scale with the least squared error of the weights; diag: the inputs' sizes weigh in, no making up; gptq (default). KEEP=a,b: matrices that stay as they are (parts of names).
 * DAMP: added to H's diagonal, as a part of its mean (.01). LOW: the lowest number (-8). OUT.safetensors: IN with the rounded weights, for ref.cpp. OUT.q4, for df2_four: for every matrix u32 length of
 * the name, the name, u32 rows, u32 columns, float scale[rows], int8 [rows][columns].
 * g++ -O3 -march=native -ffast-math -fopenmp */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
typedef std::vector<float> V;
static std::vector<uint8_t> all_of(const std::string & p) { FILE * f = fopen(p.c_str(), "rb"); if (!f) return {}; fseeko(f, 0, SEEK_END); std::vector<uint8_t> b((size_t) ftello(f)); rewind(f); if (fread(b.data(), 1, b.size(), f) != b.size()) b.clear(); fclose(f); return b; }
static int LOW = -8; static float DAMP = .01f;
static bool chol(V & a, int n) { /* lower half, in place, blocks of 64 */
    const int B = 64; for (int k = 0; k < n; k += B) { const int e = std::min(n, k + B);
        for (int i = k; i < e; i++) for (int j = k; j <= i; j++) { double s = a[(size_t) i * n + j]; for (int t = k; t < j; t++) s -= (double) a[(size_t) i * n + t] * a[(size_t) j * n + t]; if (i == j) { if (s <= 0) return false; a[(size_t) i * n + i] = (float) std::sqrt(s); } else a[(size_t) i * n + j] = (float) (s / a[(size_t) j * n + j]); }
        #pragma omp parallel for schedule(static)
        for (int i = e; i < n; i++) for (int j = k; j < e; j++) { float s = a[(size_t) i * n + j]; for (int t = k; t < j; t++) s -= a[(size_t) i * n + t] * a[(size_t) j * n + t]; a[(size_t) i * n + j] = s / a[(size_t) j * n + j]; }
        #pragma omp parallel for schedule(dynamic, 16)
        for (int i = e; i < n; i++) { float * r = &a[(size_t) i * n]; for (int j = e; j <= i; j++) { const float * q = &a[(size_t) j * n]; float s = 0; for (int t = k; t < e; t++) s += r[t] * q[t]; r[j] -= s; } } }
    return true; }
static inline float to(float x) { return std::fmax((float) LOW, std::fmin(7.f, std::nearbyint(x))); }
static float plain(const float * w, const float * h, int n) { /* the best scale by itself; h: weights of the squared errors, or none */
    float top = 0; for (int k = 0; k < n; k++) top = std::max(top, std::fabs(w[k])); if (top == 0) return 1; float bs = 1, be = INFINITY, s = top / 7;
    for (int c = 0; c < 80; c++, s *= .97f) { float e = 0; if (h) for (int k = 0; k < n; k++) { const float d = w[k] - to(w[k] / s) * s; e += d * d * h[k]; } else for (int k = 0; k < n; k++) { const float d = w[k] - to(w[k] / s) * s; e += d * d; } if (e < be) { be = e; bs = s; } } return bs; }
enum { NB = 16 }; /* so many outputs in one pass over L, which does not fit the caches */
static void feed(const float * w, const V & L, int n, int nb, const float * s, float * q, float * acc, float * err) { /* |L' d|^2 of every output */
    memset(acc, 0, (size_t) n * 4 * nb); for (int b = 0; b < nb; b++) err[b] = 0;
    for (int i = n - 1; i >= 0; i--) { const float * r = &L[(size_t) i * n]; const float l = r[i];
        for (int b = 0; b < nb; b++) { float * a = acc + (size_t) b * n; const float x = to((w[(size_t) b * n + i] + a[i] / l) / s[b]), d = w[(size_t) b * n + i] - x * s[b], u = l * d + a[i]; q[(size_t) b * n + i] = x; err[b] += u * u; for (int k = 0; k < i; k++) a[k] += r[k] * d; } } }
static void size(const float * d, const V & L, int n, int nb, float * acc, float * err) { memset(acc, 0, (size_t) n * 4 * nb);
    for (int i = n - 1; i >= 0; i--) { const float * r = &L[(size_t) i * n]; for (int b = 0; b < nb; b++) { float * a = acc + (size_t) b * n; const float y = d[(size_t) b * n + i]; for (int k = 0; k <= i; k++) a[k] += r[k] * y; } }
    for (int b = 0; b < nb; b++) { float x = 0; for (int k = 0; k < n; k++) x += acc[(size_t) b * n + k] * acc[(size_t) b * n + k]; err[b] = x; } }
int main(int c, char ** v) {
    if (c != 5) return 2; const std::string mode = getenv("MODE") ? getenv("MODE") : "gptq", keep = getenv("KEEP") ? getenv("KEEP") : ""; if (getenv("LOW")) LOW = atoi(getenv("LOW")); if (getenv("DAMP")) DAMP = (float) atof(getenv("DAMP"));
    std::vector<uint8_t> f = all_of(v[1]); if (f.size() < 8) return 3; uint64_t hl; memcpy(&hl, f.data(), 8); const std::string J((const char *) f.data() + 8, hl); uint8_t * base = f.data() + 8 + hl; FILE * out = fopen(v[4], "wb"); if (!out) return 3;
    std::vector<std::string> names = { "fc.weight" }; for (int l = 0; l < 5; l++) for (const char * n : { "attention_conv.kernel_projection", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp_conv.kernel_projection", "mlp.up_proj", "mlp.gate_proj", "mlp.down_proj" }) names.push_back("layers." + std::to_string(l) + "." + n + ".weight");
    double te = 0, to_ = 0; for (const std::string & nm : names) {
        bool stay = false; for (size_t a = 0; a < keep.size();) { const size_t b = std::min(keep.find(',', a), keep.size()); if (b > a && nm.find(keep.substr(a, b - a)) != std::string::npos) stay = true; a = b + 1; } if (stay) { printf("%-46s stays\n", nm.c_str()); continue; }
        const size_t i = J.find("\"" + nm + "\""), o = J.find("\"data_offsets\"", i); unsigned long long a, b; if (i == std::string::npos || sscanf(J.c_str() + J.find('[', o), "[%llu,%llu]", &a, &b) != 2) { fprintf(stderr, "no %s\n", nm.c_str()); return 4; }
        std::vector<uint8_t> hb = all_of(std::string(v[2]) + "/" + nm); if (hb.size() < 8) { fprintf(stderr, "no inputs for %s\n", nm.c_str()); return 4; } uint32_t z[2]; memcpy(z, hb.data(), 8); const int K = (int) z[0], R = (int) ((b - a) / 2 / K); uint16_t * w16 = (uint16_t *) (base + a);
        V H((size_t) K * K); memcpy(H.data(), hb.data() + 8, H.size() * 4); hb = {}; double m = 0; V dg((size_t) K); for (int k = 0; k < K; k++) m += H[(size_t) k * K + k]; m /= K; for (int k = 0; k < K; k++) { H[(size_t) k * K + k] += DAMP * (float) m; dg[k] = H[(size_t) k * K + k]; }
        if (!chol(H, K)) { fprintf(stderr, "%s: H is not positive\n", nm.c_str()); return 5; }
        V sc((size_t) R); std::vector<int8_t> q8((size_t) R * K); double e = 0, all = 0;
        #pragma omp parallel for schedule(dynamic, 1) reduction(+ : e, all)
        for (int r0 = 0; r0 < R; r0 += NB) { const int nb = std::min((int) NB, R - r0); const size_t N = (size_t) nb * K; V w(N), q(N), t(N), acc(N); float s[NB], g[NB], bs[NB], be[NB], x[NB];
            for (int b = 0; b < nb; b++) { for (int k = 0; k < K; k++) { const uint32_t u = (uint32_t) w16[(size_t) (r0 + b) * K + k] << 16; memcpy(&w[(size_t) b * K + k], &u, 4); } s[b] = plain(&w[(size_t) b * K], mode == "rtn" ? nullptr : dg.data(), K); be[b] = INFINITY; }
            if (mode == "gptq") for (float f : { 1.f, .92f, .85f, .78f, 1.08f, 1.17f }) { for (int b = 0; b < nb; b++) g[b] = s[b] * f; feed(w.data(), H, K, nb, g, t.data(), acc.data(), x); for (int b = 0; b < nb; b++) if (x[b] < be[b]) { be[b] = x[b]; bs[b] = g[b]; memcpy(&q[(size_t) b * K], &t[(size_t) b * K], (size_t) K * 4); } }
            else { for (int b = 0; b < nb; b++) { bs[b] = s[b]; for (size_t k = (size_t) b * K; k < (size_t) (b + 1) * K; k++) { q[k] = to(w[k] / s[b]); t[k] = w[k] - q[k] * s[b]; } } size(t.data(), H, K, nb, acc.data(), be); }
            size(w.data(), H, K, nb, acc.data(), x);
            for (int b = 0; b < nb; b++) { e += be[b]; all += x[b]; sc[r0 + b] = bs[b]; for (int k = 0; k < K; k++) { const size_t at = (size_t) (r0 + b) * K + k; q8[at] = (int8_t) q[(size_t) b * K + k]; const float y = q[(size_t) b * K + k] * bs[b]; uint32_t u; memcpy(&u, &y, 4); u += 0x8000u; w16[at] = (uint16_t) (u >> 16); } } }
        printf("%-46s %5d x %5d, %u inputs: error of an output %.4f\n", nm.c_str(), R, K, z[1], std::sqrt(e / all)); fflush(stdout); te += e / all; to_++;
        const uint32_t hd[1] = { (uint32_t) nm.size() }, rc[2] = { (uint32_t) R, (uint32_t) K }; fwrite(hd, 4, 1, out); fwrite(nm.data(), 1, nm.size(), out); fwrite(rc, 4, 2, out); fwrite(sc.data(), 4, sc.size(), out); fwrite(q8.data(), 1, q8.size(), out); }
    printf("%s: mean error %.4f\n", mode.c_str(), std::sqrt(te / to_)); if (fclose(out)) return 6; FILE * g = fopen(v[3], "wb"); if (!g || fwrite(f.data(), 1, f.size(), g) != f.size() || fclose(g)) return 6; return 0;
}
