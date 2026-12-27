/* The waits of the MoE block for one token (sc3_qwen4_moe_opt.c), two (sc3_moe_two.inc) and a few (sc3_moe_few.inc), from the engine's own source, with eight shares on 8, 6 or 5 threads
 * (twins.h). The steps themselves do nothing but take time. usage: moe_waits SEED ROUNDS; made by run.sh */
#include <stdatomic.h>
#include <sched.h>
#include <stdbool.h>
#include <unistd.h>
#include <time.h>
typedef struct { uint32_t push_idx, pop_idx; } dma_ring;
#define SC3_MOEP_NTH 8u
#define SC3_MOEP_TOPK 8u
#define SC3_MOEP_D 2048u
#define SC3_MOEF_M 8u
#define DMA_US 60000000ull /* longer than run.sh waits: a wait that nobody ends shows as a test that stands still */
#define SC3_QK_ON(part) 1
#define QURT_TIMER_TIMETICK_TO_US(t) (t)
static uint64_t qurt_timer_get_ticks(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1000000ull + t.tv_nsec / 1000; }
struct sc3_moep_job { atomic_uint next; };
#include "moeo_struct.h"
static __thread unsigned seed; static void nap(void) { const int n = rand_r(&seed) % 2000; for (volatile int i = 0; i < n; i++) ; if (rand_r(&seed) % 100 == 0) usleep(200); }
int sc3_moeo_drain(dma_ring *r) { r->pop_idx = r->push_idx; return 0; }
static int sc3_moeo_select(float *p, uint32_t *ids, float *w) { nap(); return 0; } static int sc3_moeo_pick(const float *p, uint32_t *ids, float *w) { nap(); return 0; }
static int gg_pop_timeout(dma_ring *r, uint64_t us) { nap(); if (rand_r(&seed) % 4 == 0) SC3_YIELD(); return 1; } /* the engine's own hands over while a transfer is on its way */
struct sc3_moe2 { struct sc3_moeo sync; atomic_uint next, second; float *probs[2]; uint32_t ids[2][8]; float wgt[2][8]; };
struct sc3_moef { struct sc3_moeo sync; atomic_uint next, chosen, pick; uint32_t M, ids[SC3_MOEF_M][8]; float wgt[SC3_MOEF_M][8]; };
static int sc3_moe2_route(struct sc3_moe2 *o) { nap(); return 0; } static int sc3_moef_route(struct sc3_moef *o) { nap(); return 0; }
#define lgf(o, t) NULL
#include "moeo_run.h"
static int wait2(struct sc3_moe2 *o) { uint32_t f = 0;
#include "wait2.inc"
    return f == 1u ? 0 : -1; }
static int waitf(struct sc3_moef *o) { uint32_t f = 0u;
#include "waitf.inc"
    return f == 1u ? 0 : -1; }
static int wait1(struct sc3_moeo *o) { uint32_t f = 0;
#include "wait1.inc"
    return f == 1u ? 0 : -1; }
int sc3_moeo_step(struct sc3_moeo *o, dma_ring *r, uint32_t tid, uint32_t s) { nap(); if (s == SC3_MOEO_GU) return wait1(o); return gg_pop_timeout(r, 0) <= 0; }
int sc3_moe2_step(struct sc3_moe2 *o, dma_ring *r, uint32_t tid, uint32_t s) { nap(); if (s == SC3_MOEO_GU) return wait2(o); return gg_pop_timeout(r, 0) <= 0; }
int sc3_moef_step(struct sc3_moef *o, dma_ring *r, uint32_t tid, uint32_t s) { nap(); if (s == SC3_MOEO_GU) return waitf(o); return gg_pop_timeout(r, 0) <= 0; }
#include "moe_runs.h"
static struct sc3_moep_job J; static struct sc3_moeo O1 = { .j = &J }; static struct sc3_moe2 O2 = { .sync = { .j = &J } }; static struct sc3_moef OF = { .sync = { .j = &J } }; static dma_ring R[8]; static atomic_uint gen, done; static int ret[8], kind;
static int route(void *c) { nap(); return 0; }
static void *share(void *p) { const uint32_t t = (uint32_t)(uintptr_t)p; seed = (unsigned)rand() + t * 7919u; for (uint32_t my = 0;;) { /* the engine's worker loop in small */
    while (atomic_load(&gen) == my) { SC3_YIELD(); sched_yield(); } my++; if (kind < 0) return NULL;
    ret[t] = kind == 1 ? sc3_moeo_run(&O1, &R[t], t) : kind == 2 ? sc3_moe2_run(&O2, &R[t], t) : sc3_moef_run(&OF, &R[t], t); atomic_fetch_add(&done, 1); } }
int main(int ac, char **av) { const int N = atoi(av[2]); srand((unsigned)atoi(av[1])); O1.route = route; pthread_t h[8]; for (uintptr_t i = 0; i < 8; i++) pthread_create(&h[i], NULL, share, (void *)i);
    int bad = 0; for (int k = 0; k <= N; k++) { kind = k == N ? -1 : k % 3 + 1; sc3_moeo_reset(&O1); sc3_moeo_reset(&O2.sync); sc3_moeo_reset(&OF.sync); atomic_store(&O2.second, 0); atomic_store(&OF.chosen, 0); atomic_store(&OF.pick, 0); OF.M = 1u + (uint32_t)rand() % 8u;
        atomic_store(&done, 0); atomic_fetch_add(&gen, 1); if (kind < 0) break; while (atomic_load(&done) < 8) sched_yield(); for (int i = 0; i < 8; i++) if (ret[i] && !bad++) printf("FAIL %s, round %d: share %d returned %d\n", kind == 1 ? "one token" : kind == 2 ? "two tokens" : "a few tokens", k, i, ret[i]); if (bad) { fflush(stdout); _exit(1); } }
    for (int i = 0; i < 8; i++) pthread_join(h[i], NULL); printf("PASS %d rounds\n", N); return 0; }
