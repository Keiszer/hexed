/* The loader's packer and its read-back (sc3_fmt_pack.h) of kernels 745 and 765 to 768 on random blocks against ggml's own decoding. No DSP, no model.
 * gcc as in run.sh (ref), with this file instead of qk_ref.c; every weight must be equal, and one changed byte must show. */
#define main loader_main
#include "sc3_quasar_main.c"
#undef main
int main(void) {
    static const struct { int m; uint32_t type, bb; } T[] = { {765, 16, 66}, {768, 16, 66}, {766, 17, 74}, {767, 22, 82}, {769, 22, 82}, {747, 16, 66}, {763, 17, 74}, {764, 22, 82}, {745, 22, 82} }; int bad = 0; uint32_t s = 77;
    for (unsigned i = 0; i < sizeof T / sizeof *T; i++) for (int bug = 0; bug < 2; bug++) { const uint64_t R = 96, K = 512, nq = R * K / 256; uint8_t *q = malloc(nq * T[i].bb), *b; float *y = malloc(K * 4); uint64_t wrong = 0;
        for (uint64_t k = 0; k < nq * T[i].bb; k++) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; q[k] = (uint8_t)(s >> 11); } for (uint64_t k = 0; k < nq; k++) { const uint16_t h = (uint16_t)(0x1400 + k % 900); memcpy(q + k * T[i].bb, &h, 2); }
        place p = { T[i].m, K, R, 1, nq * T[i].bb, R / 32 * (K / 32) * strip_tile(T[i].m) }; b = malloc(p.bytes); if (pack_slice(&p, q, b)) return 3; if (bug) b[1000] ^= 4;
        for (uint64_t r = 0; r < R; r++) { ggml_row(T[i].type, q + r * K / 256 * T[i].bb, y, (int64_t)K); for (uint64_t c = 0; c < K; c++) { const float v = read_back(&p, b, r, c); wrong += !(v == y[c]); } }
        printf("%d%s: %llu of %llu weights differ %s\n", T[i].m, bug ? " one bit changed" : "", (unsigned long long)wrong, (unsigned long long)(R * K), !wrong == !bug ? "ok" : "WRONG"); bad += !wrong != !bug; free(q); free(b); free(y); }
    printf("%s\n", bad ? "FAIL" : "PASS"); return bad; }
