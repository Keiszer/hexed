/* The steps of a batched mix with eight real threads. usage: ctl SEED TOKENS [a | d | f TOKEN]: a = only add; d = the same by DMA; FEW=1 in the environment: with kept factors (sc3_pp_hc_few.inc); f: that token is refused */
#include <pthread.h>
#ifndef SC3_YIELD /* twins/twins.h: two shares on one thread */
#define SC3_YIELD() ((void)0)
#endif
#include <unistd.h>
typedef struct dma_ring dma_ring;
#include SRC
static struct sc3_pph o; static uint32_t seed; static int res[8]; static uint8_t mem[256] __attribute__((aligned(128)));
static void *run(void *a) { const uint32_t t = (uint32_t)(uintptr_t)a; me = t; rs = seed * 7919u + t * 104729u; if (rs >> 7 & 1) usleep(rs >> 8 & 16383); /* some begin late */ uint64_t idle = 0; for (;;) { const int rc = sc3_pph_poll(&o, 0, t); if (rc == 1) { idle = 0; continue; } if (rc) { res[t] = rc; return 0; } SC3_YIELD(); sched_yield(); if (++idle > 3000000) { BAD("thread %u stands still", t); res[t] = -99; sc3_pph_fail(&o, -99); return 0; } } }
int main(int n, char **v) { seed = atoi(v[1]); o.M = atoi(v[2]); o.res = o.inj = (float *)mem; o.gamma = (float *)mem; o.y = (void *)mem; o.x = (void *)mem; o.vtcm = o.down = o.up = mem; o.vtcm_size = SC3_PPH_VTCM; int add = 0; if (getenv("LAG")) LAG = atoi(getenv("LAG")); if (n > 3) { if (*v[3] == 'a' || *v[3] == 'd') { add = 1; o.x = 0; o.far = *v[3] == 'd'; } else FAIL_AT = atoi(v[4]); }
#ifdef SC3_PP_SMALL
    if (getenv("FEW")) o.keep = mem; if (getenv("CARRY")) o.carried = SC3_PPH_CARRY_U - 8u * (seed % 5u); if (getenv("LATE")) { o.late = 1u; o.carried = 48u - seed % 14u; }
#endif
    if (sc3_pph_reset(&o)) return printf("FAIL reset\n"), 1;
#ifdef SC3_PP_SMALL
    if (o.few != (getenv("FEW") && o.x && o.M <= 8)) return printf("FAIL which way\n"), 1;
#endif
#ifdef SC3_PP_SMALL
    if (o.late) for (uint32_t u = 0; u < o.carried; u++) { me = u % 7u; queue_(0, 0, 6, 0, u); } me = 0; /* in the threads' rings already */
#endif
    pthread_t h[8]; for (uintptr_t i = 0; i < 8; i++) pthread_create(h + i, 0, run, (void *)i); for (int i = 0; i < 8; i++) pthread_join(h[i], 0);
    const int want = FAIL_AT >= 0 ? -55 : 2; for (int i = 0; i < 8; i++) if (res[i] != want) return printf("FAIL thread %d ends with %d\n", i, res[i]), 1; if (bad) return 1;
#ifdef SC3_PP_INT
    if (FAIL_AT < 0 && !add) for (uint32_t t = 0; t < o.M; t += 2) if (!stored[t]) return printf("FAIL token %u is not stored at the end\n", t), 1;
#endif
    if (o.far) for (uint32_t t = 0; t < o.M; t += 2) if (!stored[t]) return printf("FAIL sum of token %u is not stored at the end\n", t), 1;
    if (FAIL_AT < 0) for (int i = 0; i < 8; i++) if (put_[i] != got_[i]) return printf("FAIL thread %d leaves transfers\n", i), 1;
    if (FAIL_AT < 0) for (uint32_t t = 0; t < o.M; t++) if (add ? n_add[t] != 1 : n_fill[t] != 1 || n_inj[t] != 1 || n_out[t] != 1) return printf("FAIL token %u: added %d in %d inj %d out %d\n", t, n_add[t], n_fill[t], n_inj[t], n_out[t]), 1; printf("PASS\n"); if (getenv("CT")) fprintf(stderr, "%d %d\n", atomic_load(&n_placed), atomic_load(&n_cached)); return 0; }
