/* ts_row (he_twostage.h): a compact row becomes scores of all tokens; the highest of every 64 are what he_row_full makes of them; bad rows are refused. gcc -O2 -I. twostage_test.c -lm */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../he_row.h"
#include "../../../candidate/engine/sc2/sc3_session_dsp/sc3_twostage_file.h"
#define TS_ROW_ONLY
#include "../he_twostage.h"
#define N 248320u
#ifndef FORGET
#define FORGET 0 /* 1: a planted fault, the other writer does not say so */
#endif
static float v[N], w[N], h[HE_BLOCKS(N)], g[HE_BLOCKS(N)]; static struct sc3_ts_out o; static struct ts_was was;
#include <time.h>
static double us(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e6 + t.tv_nsec / 1e3; }
int main(void) { int bad = 0; double took[2] = { 0, 0 }; uint32_t of[2] = { 0, 0 }; srand(3); for (int turn = 0; turn < 40; turn++) { const uint32_t n = turn ? 1u + (uint32_t)rand() % SC3_TS_K : SC3_TS_K; memset(&o, 0, sizeof o); o.n = n; o.certain = 1; for (uint32_t i = 0; i < N; i++) w[i] = TS_NONE;
        for (uint32_t k = 0; k < n; k++) { uint32_t s, j; do { s = k == 0 ? N / 32u - 1u : (uint32_t)rand() % (N / 32u); for (j = 0; j < k && o.strip[j] != s; j++) { } } while (j < k); o.strip[k] = (uint16_t)s; for (j = 0; j < 32; j++) w[s * 32 + j] = o.v[k][j] = (float)rand() / RAND_MAX * 60.f - 40.f; }
        if (turn % 5 == 4) { for (uint32_t i = 0; i < N; i += 7) v[i] = 1.f; if (!FORGET) was.n = 0; } /* another writer */ const int again = was.n != 0; const double t0 = us(); bad += ts_row(v, &o, N, h, &was) != 0; took[again] += us() - t0; of[again]++; bad += memcmp(v, w, sizeof v) != 0; he_row_full(w, w, N, g); bad += memcmp(g, h, sizeof g) != 0; }
    o.strip[0] = N / 32u; if (!ts_row(v, &o, N, h, &was)) bad++; o.strip[0] = 0; o.certain = 0; if (!ts_row(v, &o, N, h, &was)) bad++; o.certain = 1; o.n = 0; if (!ts_row(v, &o, N, h, &was)) bad++; o.n = SC3_TS_K + 1u; if (!ts_row(v, &o, N, h, &was)) bad++;
    if (bad) printf("FAIL %d\n", bad); else printf("PASS two-stage rows; a row %.1f us, behind another one of its kind %.1f\n", took[0] / of[0], took[1] / of[1]); return bad != 0; }
