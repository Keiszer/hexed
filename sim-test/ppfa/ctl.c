/* The steps of batched attention with eight real threads. usage: ctl SEED TOKENS POS [f WHERE | r MATRIX] */
#include <pthread.h>
#ifndef SC3_YIELD /* twins/twins.h: two shares on one thread */
#define SC3_YIELD() ((void)0)
#endif
#include SRC
static struct sc3_ppa o; static int biased_(void) {
#ifdef SC3_QWEN4_QSA_BLOCKS
    return biased;
#else
    return 0;
#endif
}
static uint32_t seed; static int res[8]; static uint8_t mem[256] __attribute__((aligned(128)));
static void *run(void *a) { const uint32_t t = (uint32_t)(uintptr_t)a; rs = seed * 7919u + t * 104729u; uint64_t idle = 0; for (;;) { const int rc = sc3_ppa_poll(&o, 0, t); if (rc == 1) { idle = 0; continue; } if (rc) { res[t] = rc; return 0; } SC3_YIELD(); sched_yield(); if (++idle > 3000000) { BAD("thread %u stands still", t); res[t] = -99; sc3_ppa_fail(&o, -99); return 0; } } }
int main(int n, char **v) { seed = atoi(v[1]); o.M = atoi(v[2]); o.pos = atoi(v[3]); o.seq_max = 2048; o.x = o.y = (void *)mem; o.work = o.near = o.vtcm = o.k_cache = o.v_cache = mem; o.vtcm_size = SC3_PPA_VTCM;
#ifdef SC3_QWEN4_QSA_BLOCKS
    o.list = (void *)mem; o.seq_max = 81920; static float w_[256]; o.q_norm = o.k_norm = w_; o.scale = 1.0f;
#endif
    o.help = getenv("HELP") != NULL; o.only_kv = getenv("KV") != NULL; /* the matrix unit's thread helps; only keys and values are wanted */
#ifdef SC3_QWEN4_QSA_BLOCKS
    if (o.only_kv) o.list = NULL;
#endif
    if (n > 4) { if (*v[4] == 'r') REFUSE = atoi(v[5]); else FAIL_AT = atoi(v[5]); }
    const int z = sc3_ppa_reset(&o); if (z || REFUSE >= 0) return printf(z == -77 && REFUSE >= 0 ? "PASS\n" : "FAIL reset\n"), 0; dry = 0; pthread_t h[8]; for (uintptr_t i = 0; i < 8; i++) pthread_create(h + i, 0, run, (void *)i); for (int i = 0; i < 8; i++) pthread_join(h[i], 0);
    const int want = FAIL_AT < 0 ? 2 : FAIL_AT == 5000 ? -41 : FAIL_AT >= 3000 && FAIL_AT < 4000 ? -41 : -55; for (int i = 0; i < 8; i++) if (res[i] != want) return printf("FAIL thread %d ends with %d\n", i, res[i]), 1; if (bad) return 1;
    if (o.only_kv) { for (uint32_t t = 0; FAIL_AT < 0 && t < o.M; t++) if (normed[t] != 1) return printf("FAIL token %u in the cache %d times\n", t, (int)normed[t]), 1; if (n_out[0] || biased_()) return puts("FAIL attention without need"), 1; return puts("PASS"), 0; }
#ifdef SC3_QWEN4_QSA_BLOCKS
    if (FAIL_AT < 0) for (uint32_t t = 0; t < o.M; t += PL[t].n) for (int kv = 0; kv < 2; kv++) if (!gated(&o, t, kv)) return printf("FAIL block %u not finished\n", t), 1; if (1) return puts("PASS"), 0;
#endif
    if (FAIL_AT < 0) for (uint32_t u = 0; u < (o.M + 31) / 32 * 16; u++) if (n_out[u] != 1) return printf("FAIL unit %u done %d times\n", u, (int)n_out[u]), 1; printf("PASS\n"); return 0; }
