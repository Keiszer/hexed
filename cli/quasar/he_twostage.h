/* he_twostage.h: the output layer in two stages (sc3_twostage.h), the program's part. Off unless QUASAR_TWO_STAGE names the file. The session with the output layer is told when an answer needs all scores
 * (sh->some) and when not. A token that was not scored gets TS_NONE: finite, for he_row.h's test, and so low that no sampler that asks for the best at the places that are certain can see it. */
#ifndef HE_TWOSTAGE_H
#define HE_TWOSTAGE_H
#define TS_NONE (-1e30f)
#include <math.h>
/* the scores of a row as if all had been made: v[n], high[HE_BLOCKS(n)]. 0, or -1: not such a row */
_Static_assert(SC3_TS_K <= 512u, "struct ts_was");
/* How many of the best scores must be right so that this sampler chooses as from all of them; 0: only with all. Penalties that only lower can take away at most one place for every token they look back at */
static uint32_t ts_place(double temp, int32_t top_k, int32_t back, double repeat, double presence) {
    const int pen = back > 0 && (repeat != 1 || presence != 0); if (pen && (!(repeat >= 1) || !(presence >= 0))) return 0u;
    if (temp > 0 && top_k <= 0) return 0u; const int64_t n = (temp > 0 ? top_k : 1) + (pen ? (int64_t)back : 0); return n <= 20 ? 20u : n <= 128 ? (uint32_t)n : 0u; /* further down a single outlier can slip past the guard (one of 1,100 choices at place 192) */
}
/* What to tell the engine: ts_place, or, when only min-p cuts, TS_SPAN and how far below the best score a token may lie, in 1/1024: everything nearer than that is certain then. scale, cap: what is done with the engine's scores
 * before the sampler sees them (scores x scale; cap: a soft limit, which moves scores together: no) */
#define TS_SPAN 0x8000u
static uint32_t ts_need(double temp, int32_t top_k, double top_p, double min_p, int32_t back, double repeat, double presence, double scale, double cap) {
    const uint32_t place = ts_place(temp, top_k, back, repeat, presence); if (place || !(temp > 0) || (back > 0 && (repeat != 1 || presence != 0))) return place;
    if (!(top_p >= 1) || !(min_p > 0 && min_p <= 1) || !(scale > 0) || cap > 0) return 0u; const double q = ceil(-log(min_p) / scale * 1024.) + 1.; return q < 32768. ? TS_SPAN | (uint32_t)q : 0u;
}
/* was: what the last call left there. Then only that is cleared; filling the whole row, 1 MB, took as long for every token of a check */
static int ts_row(float *v, const struct sc3_ts_out *o, uint32_t n, float *high, struct ts_was *was) {
    if (!o->n || o->n > SC3_TS_K || o->certain != 1u) return -1;
    const float32x4_t none = vdupq_n_f32(TS_NONE); uint32_t i = 0; const uint32_t left = was->n; was->n = 0;
    if (left && left <= SC3_TS_K && was->vocab == n) { for (uint32_t k = 0; k < left; k++) { const uint32_t s = was->strip[k]; for (uint32_t j = 0; j < 32u; j += 4u) vst1q_f32(v + s * 32u + j, none); } i = n; }
    for (; i + 16u <= n; i += 16u) { vst1q_f32(v + i, none); vst1q_f32(v + i + 4u, none); vst1q_f32(v + i + 8u, none); vst1q_f32(v + i + 12u, none); } for (; i < n; i++) v[i] = TS_NONE;
    for (i = 0; i < HE_BLOCKS(n); i++) high[i] = TS_NONE;
    for (uint32_t k = 0; k < o->n; k++) { const uint32_t s = o->strip[k]; if ((s + 1u) * 32u > n) return -1; memcpy(v + s * 32u, o->v[k], 128); float m = v[s * 32u]; for (uint32_t j = 1; j < 32u; j++) m = v[s * 32u + j] > m ? v[s * 32u + j] : m; float *h = high + s / 2u; if (m > *h) *h = m; }
    memcpy(was->strip, o->strip, o->n * sizeof o->strip[0]); was->vocab = n; was->n = o->n; return 0;
}
/* candidates for a place, and how many error sizes above what was left out it has to be: far down the scores lie closer together, so single outliers matter more */
static uint32_t ts_cands(uint32_t place) { return place <= 20u || place & TS_SPAN ? 256u : place <= 64u ? 384u : 512u; }
static float ts_far(uint32_t place) { return place <= 64u || place & TS_SPAN ? 2.f : 3.f; }
#ifndef TS_ROW_ONLY /* the test, test/twostage_test.c, takes only the function above */
#include "ts_tag.h"
static uint32_t ts_on, ts_n, ts_all; static double ts_us[6]; /* what the session does now; rows answered in two stages, and rows that were asked for so but needed the whole matrix; time by phase */
/* before a request that makes scores: 0, or the status of a refusal, after which all goes on with the whole matrix */
static int ts_set(uint32_t place) { /* ts_need */
    if (ts_ar < 0 || place == ts_on) return 0;
    static uint32_t K, keep; static float set_far; if (!K) { keep = getenv("QUASAR_TWO_STAGE_KEEP") ? 0x8000u : 0u; const char *e = getenv("QUASAR_TWO_STAGE_K"); K = e ? (uint32_t)atoi(e) : 1u; /* 1: by the place */ e = getenv("QUASAR_TWO_STAGE_FAR"); set_far = e ? (float)atof(e) : -1.f; }
    const float far = set_far >= 0 ? set_far : ts_far(place); uint32_t bits; memcpy(&bits, &far, 4); struct sc3_rsp r; memcpy(S.b[3] + SC3_HEAD_LOGITS_OFF(H), &ts_head, sizeof ts_head);
    const int st = packet(SC3_OP_QWEN4_TWO_STAGE, place ? (K > (place & TS_SPAN ? 20u : place) ? K : ts_cands(place)) | keep | (place > 20u ? place << 16 : 0u) : 0u, bits, (uint32_t)ts_ar, &r); if (st) { printf("two stages refused: status %d; the whole output matrix is used\n", st); ts_ar = -1; ts_on = 0; return st; }
    ts_on = place; return 0;
}
/* tests, QUASAR_TWO_STAGE_TURNS=N: N answers with the whole output matrix, the first ones, too, then N in two stages, and so on */
static uint32_t ts_turn(uint32_t place) {
    static int turns = -1; static uint32_t turn; if (turns < 0) turns = getenv("QUASAR_TWO_STAGE_TURNS") ? atoi(getenv("QUASAR_TWO_STAGE_TURNS")) : 0; if (turns < 1) return place; if (turn++ / (uint32_t)turns % 2u == 0u) place = 0u;
    const char *f = getenv("QUASAR_TWO_STAGE_LOG"); FILE *o = f ? fopen(f, "a") : NULL; if (o) { fprintf(o, "answer %u: %s\n", turn, place ? "two stages" : "whole matrix"); fclose(o); } return place; }
static void ts_note(const struct sc3_ts_out *o, uint32_t rows) { ts_n += rows; for (int i = 0; i < 6; i++) ts_us[i] += o->us[i] / 19.2; }
static void ts_report(void) { /* QUASAR_TWO_STAGE_LOG=F: into that file as well */
    if (!ts_n && !ts_all) return;
    char t[300]; int k = snprintf(t, sizeof t, "TWO STAGES: %u rows, %u more needed the whole matrix (not certain, or in a rest after too many of those); us a row:", ts_n, ts_all); for (int i = 0; i < 6; i++) k += snprintf(t + k, sizeof t - (size_t)k, " %.0f", ts_n ? ts_us[i] / ts_n : 0.); puts(t);
    const char *f = getenv("QUASAR_TWO_STAGE_LOG"); FILE *o = f ? fopen(f, "a") : NULL; if (o) { fprintf(o, "%s\n", t); fclose(o); } }
#endif
#endif
