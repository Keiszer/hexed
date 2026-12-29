/* he_plan.h: which layers go into which DSP session, and how much memory a model needs, for NPUs whose sessions reach only 4 GB each (before v81).
 * Pure arithmetic: quasar_gen.c uses it, and so does test/split_test.c.
 *
 * What lies in memory there: per session its weights, saved state, tables and the rounding of its areas; one work area with room for a prompt batch, which all
 * sessions share, because they never work at the same time (quasar_gen.c, share_area); and beside the sessions the copies that let a conversation go back and the
 * prompt's rows that are read ahead. QUASAR_PARTS without bit 16: as it was, equal numbers of layers, a work area each, and 1.5 GB for all that is not counted. */
#ifndef HE_PLAN_H
#define HE_PLAN_H
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
enum { HP_LAYERS = 40, HP_SESSIONS = 10 };
#define HP_AREA 536870912ull    /* an area of experts holds at most this (EXT_MAX of sc3_quasar_dev_main.c) */
#define HP_UNIT 2097152ull      /* and is a multiple of this */
#define HP_PROGRAM 56000000ull  /* one more process and its half on the DSP: about 10 MB on the host (measured on the CPU stand-in, 2026-12-26); library, heap and stacks on the DSP: a guess on the safe side */
#define HP_KEPT 6700000ull      /* what the DSP keeps of the attended rows, per attention layer (SC3_FAT_TAB and SC3_FAK_TABLE, four times each) */
#define HP_SPARE 500000000ull   /* page tables (0.4%), file pages of the weights being packed (HP_PACK), and room for the system to breathe */
#define HP_PAGES 200000000ull   /* the part of it that is really used while the model runs: page tables, file pages */
#define HP_PACK 134217728ull    /* file bytes packed at a time */
struct hp_model { uint64_t head, w[HP_LAYERS], s[HP_LAYERS], big; int engram, attention; }; /* packed bytes of the output layer and of each layer, their saved state, the largest tensor of experts; the layer with the engram step or -1; attention layers */
struct hp_need { uint64_t weights, state, work, batch, marks, rows, programs, spare, all; };
static inline int hp_on(unsigned bit) { const char *e = getenv("QUASAR_PARTS"); return !e || (strtoul(e, NULL, 10) & bit); }
static inline uint64_t hp_tables(int layers, uint64_t experts, uint64_t big) { /* at most: header, small tables, convolutions; areas of experts rounded up, the others to a page more */
    return 131072u + (uint64_t)layers * (4096u + 131072u + 8192u) + 131072u + (experts / (HP_AREA - big) + 1u) * HP_UNIT + 8u * 8192u;
}
/* ordinary memory of a session with layers lo to hi, beside its work area without the batch */
static inline uint64_t hp_session(const struct hp_model *m, int lo, int hi, uint64_t rope, uint64_t batch) {
    uint64_t z = hi == HP_LAYERS - 1 ? m->head : 0, w = 0; for (int b = lo; b <= hi; b++) { w += m->w[b]; z += m->w[b] + m->s[b]; }
    return z + rope + batch + hp_tables(hi - lo + 1, w, m->big);
}
/* The fewest sessions (two or more; want: just that many) with at most `limit` bytes and `most` layers each, cut so that the fullest one is as small as it can be. The
 * engram step's layer is never the first of its session: the engine runs the step between two layers. 0: they do not hold the model. fullest: bytes, also then */
static inline int hp_split(const struct hp_model *m, int want, uint64_t rope, uint64_t batch, uint64_t limit, int most, int *lo, int *hi, uint64_t *fullest) {
    static uint64_t best[HP_SESSIONS + 1][HP_LAYERS + 1]; static int from[HP_SESSIONS + 1][HP_LAYERS + 1]; const uint64_t none = ~0ull; memset(best, 0xFF, sizeof best); best[0][0] = 0; *fullest = none;
    for (int n = 1; n <= HP_SESSIONS; n++) {
        for (int e = 1; e <= HP_LAYERS; e++) for (int a = e > most ? e - most : 0; a < e; a++) {
            if (best[n - 1][a] == none || a == m->engram) continue;
            uint64_t z = hp_session(m, a, e - 1, rope, batch); if (z < best[n - 1][a]) z = best[n - 1][a];
            if (z < best[n][e]) { best[n][e] = z; from[n][e] = a; }
        }
        if (n < 2 || (want && n != want)) continue;
        *fullest = best[n][HP_LAYERS];
        if (best[n][HP_LAYERS] <= limit) { for (int k = n, e = HP_LAYERS; k; e = from[k--][e]) { lo[k - 1] = from[k][e]; hi[k - 1] = e - 1; } return n; }
        if (want) return 0;
    }
    return 0;
}
/* work: one work area without the batch; shared: one for all sessions; swap: the residual of a batch between two of them, only where they do not share; marks, rows: see above */
static inline struct hp_need hp_need(const struct hp_model *m, int n, const int *lo, const int *hi, uint64_t rope, uint64_t work, uint64_t batch, int shared, uint64_t swap, uint64_t marks, uint64_t rows) {
    struct hp_need q = { .weights = m->head, .marks = marks, .rows = rows, .programs = (uint64_t)n * HP_PROGRAM + (uint64_t)m->attention * HP_KEPT, .spare = HP_SPARE }; const uint64_t areas = shared ? 1u : (uint64_t)n;
    for (int k = 0; k < n; k++) { uint64_t w = 0; for (int b = lo[k]; b <= hi[k]; b++) { w += m->w[b]; q.state += m->s[b]; } q.weights += w; q.state += rope; q.work += hp_tables(hi[k] - lo[k] + 1, w, m->big); }
    q.work += areas * work; q.batch = areas * batch + (shared ? 0 : swap);
    q.all = q.weights + q.state + q.work + q.batch + q.marks + q.rows + q.programs + q.spare; return q;
}
#endif
