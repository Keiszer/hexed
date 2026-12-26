/* real.c XDIR WDIR LAYER N: does rounding the queries to 16 bits (sc3_qsab_query) change which rows are picked? The engine's plain C indexer on llama.cpp's
 * own inputs (XDIR/x-L.bin, rope.bin; WDIR/w-L.bin); from 2,051 on the same pools are scored again with rounded queries and the best 512 compared.
 * SHIFT=n: planted fault, the pools of the second scoring are n further on. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "sc3_qwen4_indexer.h"
#define CAP 16384u
static uint16_t wq[512 * 2048], wk[128 * 2048], raw[CAP * 128], pools[CAP / 4 * 128]; static float qn[128], kn[128], rope[CAP * 64], x[2048], q[512], sc[CAP / 4], pf[CAP / 4 * 128], s2[CAP / 4], t[CAP / 4]; static uint32_t meta[CAP * 2], sel[2112]; static struct sc3_qsa_state st;
static int cmp(const void *a, const void *b) { const float p = *(const float *)a, r = *(const float *)b; return (p < r) - (p > r); }
static float rank512(const float *s, uint32_t n) { memcpy(t, s, n * 4); qsort(t, n, 4, cmp); return t[511]; }
int main(int ac, char **av) {
    if (ac != 5) return 2; const int l = atoi(av[3]); const uint32_t N = atoi(av[4]), shift = getenv("SHIFT") ? atoi(getenv("SHIFT")) : 0; char p[512]; if (N > CAP) return 2;
    snprintf(p, sizeof p, "%s/w-%d.bin", av[2], l); FILE *f = fopen(p, "rb"); if (!f || fread(wq, 2, 512 * 2048, f) != 512 * 2048 || fread(wk, 2, 128 * 2048, f) != 128 * 2048 || fread(qn, 4, 128, f) != 128 || fread(kn, 4, 128, f) != 128) return 3; fclose(f);
    snprintf(p, sizeof p, "%s/rope.bin", av[1]); f = fopen(p, "rb"); if (!f || fread(rope, 256, N, f) != N) return 3; fclose(f); snprintf(p, sizeof p, "%s/x-%d.bin", av[1], l); f = fopen(p, "rb"); if (!f) return 3;
    st.magic = SC3_QSA_STATE_MAGIC; st.version = 1; uint32_t np0 = 0, other = 0, at = 0, max = 0, n = 0; double worst = 0, err = 0;
    for (uint32_t pos = 0; pos < N; pos++) {
        if (fread(x, 4, 2048, f) != 2048) return 3; const int rc = sc3_qsa_decode_step(wq, wk, qn, kn, x, rope, pos, 1e-6f, CAP, 0, &st, raw, pools, meta, sc, sel, q); if (rc) { printf("step %d at %u\n", rc, pos); return 4; }
        for (; np0 < st.pools; np0++) for (int i = 0; i < 128; i++) pf[np0 * 128 + i] = (float)((_Float16 *)pools)[np0 * 128 + i];
        if (st.pools <= 512) continue;
        float r[512]; for (int i = 0; i < 512; i++) r[i] = (float)(_Float16)q[i]; const uint32_t np = st.pools; n++;
        for (uint32_t k = 0; k < np; k++) { const float *v = pf + (k + shift) % np * 128; float s = 0; for (int h = 0; h < 4; h++) { float d = 0; for (int i = 0; i < 128; i++) d += r[h * 128 + i] * v[i]; if (d > 0) s += d; } s2[k] = s * 0.088388347648f; const double e = fabs(s2[k] - sc[k]); if (e > err) err = e; }
        const float a = rank512(sc, np), b = rank512(s2, np); uint32_t d = 0; for (uint32_t k = 0; k < np; k++) if ((sc[k] >= a) && !(s2[k] >= b)) { d++; const double g = fabs(sc[k] - a); if (g > worst) worst = g; }
        other += d; at += d != 0; if (d > max) max = d;
    }
    printf("layer %2d: %u positions, %u with another choice, %u pools exchanged of %u, at most %u at once | scores off by at most %.5f, exchanged pools within %.5f of the limit | %s\n", l, n, at, other, n * 512u, max, err, worst, worst <= 2 * err && max <= 8 && err < 0.02 ? "PASS" : "FAIL"); return 0;
}
