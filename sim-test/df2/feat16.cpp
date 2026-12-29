/* feat16 OUT PROMPT_TOKENS:TAPS ...: files of QUASAR_DFLASH_TAPS (he_draft.h) as one file of features for ref.cpp: per text u32 tokens, u32 first token of the answer, the tokens, tokens x 5 x 2,048 floats */
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <algorithm>
int main(int c, char ** v) {
    FILE * o = fopen(v[1], "wb"); if (c < 3 || !o) return 2;
    for (int i = 2; i < c; i++) { const std::string a = v[i], p = a.substr(a.find(':') + 1); FILE * f = fopen(p.c_str(), "rb"), * g = fopen((p + ".ids").c_str(), "rb"); if (!f || !g) { fprintf(stderr, "no %s\n", p.c_str()); return 3; }
        fseek(f, 0, SEEK_END); fseek(g, 0, SEEK_END); const uint32_t n = (uint32_t) std::min(ftell(f) / 20480, ftell(g) / 4), h[2] = { n, (uint32_t) atoi(a.c_str()) }; rewind(f); rewind(g); std::vector<int32_t> id(n); if (fread(id.data(), 4, n, g) != n) return 3;
        fwrite(h, 4, 2, o); fwrite(id.data(), 4, n, o); std::vector<__fp16> x(10240); std::vector<float> y(10240); double s = 0; for (uint32_t t = 0; t < n; t++) { if (fread(x.data(), 2, x.size(), f) != x.size()) return 3; for (size_t k = 0; k < x.size(); k++) { y[k] = (float) x[k]; s += (double) y[k] * y[k]; } fwrite(y.data(), 4, y.size(), o); }
        fprintf(stderr, "%s: %u tokens, answer from %u, mean square %.4f\n", p.c_str(), n, h[1], s / n / 10240); fclose(f); fclose(g); }
    return fclose(o) != 0;
}
