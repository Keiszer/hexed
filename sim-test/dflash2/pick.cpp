/* pick OUT.G. READING FEATURES: the drafter's input (feat's format) from what taps kept. READING: mixA+1 (today), mixA+0, mixA+2, mixB+0, mixB+1, mixB+2, mean+0 (llama.cpp b12977: in front of layer id+1), mean-1, mean+1, s0..s3 (one stream after layer id).
 * Then the difference to today's reading: cosine and size, a value a tap. */
#include "ggml.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
typedef std::vector<float> V; static const int ID[5] = { 19, 23, 27, 31, 35 };
static V rd(const std::string & p, size_t n, int w, int s) { FILE * f = fopen(p.c_str(), "rb"); if (!f) { perror(p.c_str()); exit(2); } V o(n * 2048); std::vector<ggml_fp16_t> h((size_t) w); V t((size_t) w); for (size_t i = 0; i < n; i++) { float sc; if (fread(&sc, 4, 1, f) != 1 || fread(h.data(), 2, (size_t) w, f) != (size_t) w) exit(2); ggml_fp16_to_fp32_row(h.data(), t.data(), w); for (int k = 0; k < 2048; k++) o[i * 2048 + k] = t[(size_t) (s * 2048 + k)] * sc; } if (fgetc(f) != EOF) { fprintf(stderr, "%s is longer\n", p.c_str()); exit(2); } fclose(f); return o; }
int main(int c, char ** a) {
    if (c < 4) return 2; const std::string P = a[1], R = a[2]; std::vector<std::vector<int>> T; std::vector<unsigned> F; size_t n = 0; FILE * f = fopen((P + "head").c_str(), "rb"); if (!f) return 2; unsigned h[2]; while (fread(h, 4, 2, f) == 2) { std::vector<int> t(h[0]); if (fread(t.data(), 4, h[0], f) != h[0]) return 2; n += h[0]; T.push_back(t); F.push_back(h[1]); } fclose(f);
    V x[5]; for (int k = 0; k < 5; k++) { if (R[0] == 's') x[k] = rd(P + "res-" + std::to_string(ID[k]), n, 8192, atoi(R.c_str() + 1)); else x[k] = rd(P + R.substr(0, 4) + "-" + std::to_string(ID[k] + atoi(R.c_str() + 4)), n, 2048, 0);
        const V y = rd(P + "mixA-" + std::to_string(ID[k] + 1), n, 2048, 0); double cs = 0, r = 0, sx = 0, sy = 0; for (size_t i = 0; i < n; i++) { double xy = 0, xx = 0, yy = 0; for (size_t e = i * 2048; e < i * 2048 + 2048; e++) { xy += (double) x[k][e] * y[e]; xx += (double) x[k][e] * x[k][e]; yy += (double) y[e] * y[e]; } cs += xy / std::sqrt(xx * yy); r += std::sqrt(xx / yy); sx += std::sqrt(xx / 2048); sy += std::sqrt(yy / 2048); }
        printf("%s id %d: cosine to today's %.3f, size %.3f (today's %.3f), ratio %.2f\n", R.c_str(), ID[k], cs / n, sx / n, sy / n, r / n); }
    f = fopen(a[3], "wb"); if (!f) return 1; size_t at = 0; for (size_t s = 0; s < T.size(); s++) { const unsigned q[2] = { (unsigned) T[s].size(), F[s] }; fwrite(q, 4, 2, f); fwrite(T[s].data(), 4, q[0], f); for (unsigned j = 0; j < q[0]; j++, at++) for (int k = 0; k < 5; k++) fwrite(x[k].data() + at * 2048, 4, 2048, f); } return fclose(f);
}
