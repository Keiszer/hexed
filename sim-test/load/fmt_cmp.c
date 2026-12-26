/* fmt_cmp WHOLE SPLIT: Qwen3's packed weights from one file and from a split set, every byte, and some rows of the embedding table */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int sc3_fmt_open(const char *, int); uint64_t sc3_fmt_w_bytes(void); int sc3_fmt_fill(uint8_t *); int sc3_fmt_row(uint32_t, float *); void sc3_fmt_close(void);
int main(int c, char **v) { uint8_t *b[2]; uint64_t n[2]; static float r[2][64][2048]; if (c != 3) return 2;
    for (int f = 0; f < 2; f++) { if (sc3_fmt_open(v[1 + f], 0)) return 2; n[f] = sc3_fmt_w_bytes(); b[f] = aligned_alloc(4096, (n[f] + 4095) & ~4095ull); memset(b[f], 0, n[f]); if (sc3_fmt_fill(b[f])) return 1; for (uint32_t i = 0; i < 64; i++) if (sc3_fmt_row(i * 2371u, r[f][i])) return 1; sc3_fmt_close(); }
    const int bad = n[0] != n[1] || memcmp(b[0], b[1], n[0]) || memcmp(r[0], r[1], sizeof r[0]); printf("QWEN3 %.2f GB packed, %s\n", (double)n[0] / 1e9, bad ? "DIFFERENT" : "all bytes the same: PASS"); return bad; }
