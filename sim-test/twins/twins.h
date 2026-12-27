/* gcc -include twins.h: two of the eight shares live on ONE thread, as on an NPU with six vector units (sc3_twin.inc), for the thread tests (ctl.sh, engine.sh). A test makes its eight
 * threads as always; TWINS_=6 (environment) ties shares 2 and 4, 3 and 5 together, 5 also 1 and 6: of a pair only the one whose turn it is runs, and it hands over ONLY in SC3_YIELD().
 * A wait without it stops both for ever, which the test's time limit shows. sched_yield and usleep hand nothing over. Without TWINS_ nothing changes. */
#ifndef TWINS_H
#define TWINS_H
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define SC3_TWINS_TEST 1
struct sc3_p3_worker;
/* the engine's names, so that sc3_share_sleep and sc3_share_hvx of sc3_twin.inc run as they are */
struct sc3_twin { pthread_mutex_t m; pthread_cond_t c; uint32_t on, second, locks, hvx, turn, left; struct sc3_p3_worker *w[2]; };
static struct sc3_twin tw_pair[3] = { { PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER }, { PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER }, { PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER } };
static const uint8_t tw_with[3][2] = { { 2u, 4u }, { 3u, 5u }, { 1u, 6u } }; /* sc3_p3_pool_init */
static __thread struct sc3_twin *tw_t; static __thread uint32_t tw_half; static unsigned long tw_switches;
static uint32_t tw_threads(void) { const char *e = getenv("TWINS_"); return e && *e ? (uint32_t)atoi(e) : 8u; }
static struct sc3_twin *sc3_twin_here(void) { return tw_t; }
static void sc3_share_yield(void) {
    struct sc3_twin *t = tw_t; if (!t || !t->second) return;
    pthread_mutex_lock(&t->m); tw_switches++; t->on = 1u - tw_half; pthread_cond_broadcast(&t->c); while (t->on != tw_half) pthread_cond_wait(&t->c, &t->m); pthread_mutex_unlock(&t->m);
}
static void sc3_share_yield_(void) { sc3_share_yield(); }
#define SC3_YIELD() sc3_share_yield_()
struct tw_start { void *(*f)(void *); void *a; uint32_t i; };
static void *tw_run(void *v) {
    struct tw_start s = *(struct tw_start *)v; free(v); const uint32_t n = tw_threads();
    for (uint32_t p = 0; p < 8u - n && p < 3u; p++) for (uint32_t h = 0; h < 2u; h++) if (tw_with[p][h] == s.i) { tw_t = tw_pair + p; tw_half = h; }
    if (tw_t) { pthread_mutex_lock(&tw_t->m); if (!tw_t->left) { tw_t->left = 2u; tw_t->second = 1u; tw_t->on = 1u; } while (tw_t->on != tw_half) pthread_cond_wait(&tw_t->c, &tw_t->m); pthread_mutex_unlock(&tw_t->m); }
    void *r = s.f(s.a);
    if (tw_t) { pthread_mutex_lock(&tw_t->m); tw_t->second = 0u; tw_t->left--; tw_t->on = 1u - tw_half; pthread_cond_broadcast(&tw_t->c); pthread_mutex_unlock(&tw_t->m); }
    return r;
}
static int tw_create(pthread_t *h, const pthread_attr_t *a, void *(*f)(void *), void *x) { static uint32_t made; struct tw_start *s = malloc(sizeof *s); *s = (struct tw_start){ f, x, made++ % 8u }; return pthread_create(h, a, tw_run, s); }
#define pthread_create tw_create
#endif
