/* The phases of a GDN layer with eight real threads. usage: ctl SEED [f PART | r PART]: PART fails on one thread, or refuses its settings */
#include <pthread.h>
#ifndef SC3_YIELD /* twins/twins.h: two shares on one thread */
#define SC3_YIELD() ((void)0)
#endif
#include SRC
#include "ctl_conv.h"
static struct sc3_ppl o; static uint32_t seed; static int res[8]; static uint8_t mem[4096] __attribute__((aligned(4096)));
static void *run(void *a) { const uint32_t t = (uint32_t)(uintptr_t)a; rs = seed * 7919u + t * 104729u; uint64_t idle = 0; for (;;) { const int rc = sc3_ppl_poll(&o, 0, t); if (rc == 1) { idle = 0; continue; } if (rc) { res[t] = rc; return 0; } SC3_YIELD(); sched_yield(); if (++idle > 2000000) sc3_ppl_fail(&o, -38); } }
int main(int n, char **v) { seed = rs = atoi(v[1]); if (n > 3) { if (*v[2] == 'f') FAILS = atoi(v[3]); else REFUSES = atoi(v[3]); } o.M = 7 + seed % 2u; o.vtcm_size = 8u << 20; o.x = o.y = (void *)mem; o.work = mem; o.ring = o.state = (void *)mem; o.conv = o.norm = (void *)mem; o.ba = (void *)mem;
    const int r = sc3_ppl_reset(&o); if (r || REFUSES >= 0) { printf(r == -77 && REFUSES >= 0 ? "PASS refused\n" : "FAIL reset\n"); return 0; } dry = 0; atomic_store(&run_now, 0);
    pthread_t h[8]; for (uintptr_t i = 0; i < 8; i++) pthread_create(h + i, 0, run, (void *)i); for (int i = 0; i < 8; i++) pthread_join(h[i], 0); const int w = FAILS < 0 ? 2 : FAILS == 0 ? -56 : -41;
    for (int i = 0; i < 8; i++) if (res[i] != w) { printf("FAIL thread %d ends with %d\n", i, res[i]); return 1; } if (bad) return 1; if (FAILS < 0) { static const int want[6] = { 7, 8, 0, 7, 8, 8 }; for (int i = 0; i < 6; i++) if (turn[i] != want[i]) { printf("FAIL part %d done by %d threads\n", i, turn[i]); return 1; } } printf("PASS\n"); return 0; }
