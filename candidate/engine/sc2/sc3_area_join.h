/* sc3_area_join.h: QUASAR's areas of weights in pieces of 2 MB that the kernel has joined (sc3_heap_join.h), for a session that is one of several processes.
 * After hours of use the free memory is scattered: the system heap then hands out 64 KB and 4 KB, and the NPU reads such areas more slowly. Only what the NPU reads and never writes goes this way; states and work area come from the heap.
 * One process at a time (h2_lock() of sc3_heap_2mb.h). First what every token reads, then as much is held back for what the sessions to come read with every token, then the experts. An area for which no pieces are left comes from the heap as before: that costs speed, never a result. */
#ifndef SC3_AREA_JOIN_H
#define SC3_AREA_JOIN_H
#include "sc3_heap_2mb.h"
#include "sc3_heap_join.h"
#define AJ_SPARE (300u << 20) /* the kernel keeps the last 200 MB of large blocks for itself, and small tables take some */
static struct sj_pool aj_pool;
/* bytes that are joined and pinned, but in no area yet */
static uint64_t aj_spare(void) { return aj_pool.n && !aj_pool.hold ? (uint64_t)(aj_pool.got - aj_pool.used) * aj_pool.piece : 0; }
static uint64_t aj_whole(uint64_t n) { const uint64_t p = aj_pool.piece ? aj_pool.piece : 2097152u; return (n + p - 1) / p * p; }
/* areas ord[0..n_mat) are read with every token, ord[n_mat..n_hot) are experts; later: bytes to hold for the sessions to come; rest: bytes that must stay available; ms: how long it may take. Sets ar[i] and jfd[i] (dma-buf + 1) and returns how many areas it made */
static int aj_areas(uint8_t **ar, const uint64_t *asz, int *jfd, const int *ord, int n_mat, int n_hot, uint64_t later, uint64_t rest, double ms) {
    uint64_t all = aj_whole(later); int made = 0; for (int k = 0; k < n_hot; k++) all += aj_whole(asz[ord[k]]);
    if (!sj_open(&aj_pool, all, ms, rest)) return 0;
    if (aj_pool.hold) { sj_done(&aj_pool); return 0; } /* no /dev/udmabuf: the blocks go back, and the heap finds them right away */
    for (int k = 0; k < n_hot; k++) { const int i = ord[k]; int f; if (k >= n_mat && aj_spare() < aj_whole(asz[i]) + aj_whole(later)) continue; /* a smaller one may still fit */
        uint8_t *const p = sj_take(&aj_pool, asz[i], &f); if (p) { ar[i] = p; jfd[i] = f + 1; made++; } }
    return made;
}
static void aj_done(void) { sj_done(&aj_pool); } /* what is in no area goes back */
static void aj_free(uint8_t *p, uint64_t n, int f) { sj_free(&aj_pool, p, n, f - 1); }
/* has the kernel join blocks for an area that then comes from the heap (the work area, which processor and NPU write); returns the bytes in blocks of 2 MB that are free afterwards */
static uint64_t aj_blocks(uint64_t n, double ms) {
    if ((uint64_t)h2_free().large * 2097152u < n + AJ_SPARE) { struct sj_pool p; const int was = sj_no_pin; sj_no_pin = 1; (void)sj_open(&p, n + AJ_SPARE, ms < 1000 ? ms : 1000, H2_KEEP); sj_no_pin = was; sj_done(&p); }
    return (uint64_t)h2_free().large * 2097152u;
}
#endif
