/* On the host: the real sc3_hc_early_share, meeting points included, on eight threads with stand-in kernels; every part must see all of the part before, and any error must reach all threads with their queues empty. */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stdatomic.h>
#include <pthread.h>
#include <time.h>
#define SC3_HC_NT 8u
#define SC3_HC_VTCM_T 0x51000u
#define SC3_HC_EARLY_UP_T 0x45000u
#define SC3_P3_NWORKERS 7u
typedef struct { uint32_t push_idx, pop_idx; } dma_ring;
struct sc3_hc_job { int dummy; };
struct sc3_ctx { struct sc3_hc_job hc_job; uint8_t *vtcm_base; atomic_uint qk_ready; atomic_int qk_err, pool_done, pool_bad, pool_gen; struct { uint32_t job_kind; } p3_job; dma_ring *ring; };
static uint64_t HAP_perf_get_qtimer_count(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (uint64_t)t.tv_sec * 19200000ull + (uint64_t)t.tv_nsec * 192ull / 10000ull; }
static int gg_pop_timeout(dma_ring *r, uint64_t us) { if (r->push_idx == r->pop_idx) return 0; r->pop_idx++; return 1; }
static atomic_int n0, n1, n2; static int bad_part = -1, bad_tid = -1, bad_rc; static atomic_int wrong;
static int sc3_hc_early_down(struct sc3_hc_job *j, dma_ring *r, uint8_t *d, uint8_t *u, uint32_t t) { r->push_idx += 32; for (int i = 0; i < 16; i++) gg_pop_timeout(r, 0); atomic_fetch_add(&n0, 1); return bad_part == 0 && (int)t == bad_tid ? bad_rc : 0; }
static int sc3_hc_early_up(struct sc3_hc_job *j, dma_ring *r, uint8_t *u, uint32_t t) { if (atomic_load(&n0) != 8) wrong++; if (bad_part == 1 && (bad_tid == 8 || (int)t == bad_tid)) return bad_rc; for (int i = 0; i < 16; i++) gg_pop_timeout(r, 0); atomic_fetch_add(&n1, 1); return 0; }
static void sc3_hc_early_sum(const struct sc3_hc_job *j, uint32_t t) { if (atomic_load(&n1) != 8) wrong++; atomic_fetch_add(&n2, 1); }
static int no_hvx; static int sc3_main_hvx_enter(struct sc3_ctx *c) { return no_hvx; } static void sc3_main_hvx_exit(struct sc3_ctx *c) {}
#include "host_early.h"
static struct sc3_ctx c; static dma_ring R[8]; static atomic_int stop;
static void *worker(void *a) { const uint32_t t = (uint32_t)(uintptr_t)a; int seen = 0; for (;;) { while (atomic_load(&c.pool_gen) == seen) if (atomic_load(&stop)) return 0; seen++; int rc = sc3_hc_early_share(&c, &R[t], t); if (rc) atomic_store(&c.pool_bad, rc); atomic_fetch_add(&c.pool_done, 1); } }
static int once(int want) { n0 = n1 = n2 = 0; int rc = sc3_hc_early_run(&c), ok = rc == want && !wrong && (want ? n2 == 0 : n2 == 8); for (int t = 0; t < 8; t++) ok &= R[t].push_idx == R[t].pop_idx; return ok; }
int main(void) { pthread_t p[7]; static uint8_t v; c.vtcm_base = &v; c.ring = &R[7]; int bad = 0, cases = 0; for (long t = 0; t < 7; t++) pthread_create(&p[t], 0, worker, (void *)t);
  for (int r = 0; r < 300; r++) { bad += !once(0); cases++; }
  for (int q = 0; q < 2; q++) for (int t = 0; t < 8; t++) { bad_part = q; bad_tid = t; bad_rc = -41; bad += !once(-41); bad_part = -1; bad += !once(0); cases += 2; }
  bad_part = 1; bad_tid = 8; bad_rc = -55; bad += !once(-55); bad_part = -1; bad += !once(0); cases += 2;
  no_hvx = 1; bad += !once(-38); no_hvx = 0; bad += !once(0); cases += 2;
  stop = 1; for (int t = 0; t < 7; t++) pthread_join(p[t], 0); printf("%s meeting points: %d cases, %d wrong\n", bad ? "FAIL" : "PASS", cases, bad); return bad != 0; }
