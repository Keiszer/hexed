/* The real reset, meet and run of sc3_qwen4_moe_opt.c with 8 threads on the CPU: random delays, random errors in random steps
 * and in the route. All threads must return the same code, run no step after a stop, and leave no transfer behind. */
#define _GNU_SOURCE
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <sched.h>
typedef struct { uint32_t push_idx, pop_idx; } dma_ring;
#define SC3_MOEP_NTH 8u
static uint64_t dma_us = 20000000ull;
#define DMA_US dma_us
static int solo; /* no yielding: it could hand the core to another program */
#define SC3_YIELD() (void)(solo || sched_yield())
#define SC3_QK_ON(part) 1
#define QURT_TIMER_TIMETICK_TO_US(t) (t)
static uint64_t qurt_timer_get_ticks(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1000000ull + t.tv_nsec / 1000; }
struct sc3_moep_job { atomic_uint next; };
#include "moeo_struct.h"
static int bad_step, bad_tid, route_bad; static atomic_int ran[8], steps_done[8], early; static __thread unsigned seed;
static void nap(void) { int n = rand_r(&seed) % 400; for (volatile int i = 0; i < n; i++) ; if (rand_r(&seed) % 64 == 0) sched_yield(); }
int sc3_moeo_drain(dma_ring *r) { r->pop_idx = r->push_idx; return 0; }
int sc3_moeo_step(struct sc3_moeo *o, dma_ring *r, uint32_t tid, uint32_t s) {
    for (int t = 0; t < 8; t++) if (atomic_load(&steps_done[t]) < (int)s) atomic_store(&early, 1);
    atomic_fetch_add(&ran[s], 1); if (s == 0) r->push_idx += 5; nap();
    if (s == SC3_MOEO_GU) { while (atomic_load(&o->routed) == 0) sched_yield(); if (atomic_load(&o->routed) == 2) { atomic_store(&steps_done[tid], s + 1); return 0; } }
    if (s == SC3_MOEO_DOWN) r->pop_idx = r->push_idx;
    int rc = (bad_step == (int)s && (bad_tid == (int)tid || bad_tid == 9)) ? -100 - (int)tid : 0; atomic_store(&steps_done[tid], s + 1); return rc; }
#include "moeo_run.h"
static struct sc3_moep_job J; static struct sc3_moeo O = { .j = &J }; static dma_ring R[8]; static int ret[8]; static pthread_barrier_t a, b; static int quit;
static int route(void *c) { nap(); return route_bad ? -45 : 0; }
static void *th(void *p) { const int t = (int)(intptr_t)p; seed = 77u + t; for (;;) { pthread_barrier_wait(&a); if (quit) return 0; ret[t] = sc3_moeo_run(&O, &R[t], t); pthread_barrier_wait(&b); } }
/* one thread that nobody follows: gives up with -38, not before the time and not long after */
static int alone(void) { static struct sc3_moeo o = { .j = &J }; int bad = 0; dma_us = 1000; solo = 1; for (int i = 0; i < 5; i++) { sc3_moeo_reset(&o); const uint64_t t = qurt_timer_get_ticks(); const int rc = meet(&o, 0, 0); const uint64_t d = qurt_timer_get_ticks() - t; bad += rc != -38 || d < 2000 || d > 200000; }
    dma_us = 20000000ull; solo = 0; printf("%s a wait for nobody\n", bad ? "FAIL" : "PASS"); return bad; }
int main(int ac, char **av) {
    pthread_t h[8]; pthread_barrier_init(&a, 0, 9); pthread_barrier_init(&b, 0, 9); O.route = route; srand(5); for (intptr_t i = 0; i < 8; i++) pthread_create(&h[i], 0, th, (void *)i);
    int fails = 0, stops = 0; const int N = ac > 1 ? atoi(av[1]) : 60000; fails += alone();
    for (int k = 0; k < N; k++) {
        const int kind = rand() % 4; bad_step = kind == 1 || kind == 2 ? rand() % SC3_MOEO_NSTEP : -1; bad_tid = kind == 2 ? 9 : rand() % 8; route_bad = kind == 3; atomic_store(&early, 0);
        for (int i = 0; i < 8; i++) { atomic_store(&ran[i], 0); atomic_store(&steps_done[i], 0); } sc3_moeo_reset(&O);
        pthread_barrier_wait(&a); pthread_barrier_wait(&b);
        const int last = kind == 3 ? SC3_MOEO_GU : bad_step >= 0 ? bad_step : SC3_MOEO_NSTEP - 1; int ok = !atomic_load(&early);
        for (int i = 0; i < 8; i++) ok &= ret[i] == ret[0] && R[i].push_idx == R[i].pop_idx; for (int s = 0; s < SC3_MOEO_NSTEP; s++) ok &= atomic_load(&ran[s]) == (s <= last ? 8 : 0);
        ok &= kind == 3 ? ret[0] == -45 : kind == 1 ? ret[0] == -100 - bad_tid : kind == 2 ? ret[0] <= -100 && ret[0] >= -107 : ret[0] == 0; stops += ret[0] != 0;
        if (!ok && fails++ < 5) printf("FAIL round %d kind %d step %d thread %d: returned %d\n", k, kind, bad_step, bad_tid, ret[0]); }
    quit = 1; pthread_barrier_wait(&a); for (int i = 0; i < 8; i++) pthread_join(h[i], 0);
    printf("%s meeting points: %d rounds, %d with an error\n", fails ? "FAIL" : "PASS", N, stops); return fails != 0; }
