/* Two threads passing a token, one of them slow at first and with a hiccup: time per token beyond the work, new estimate against the old rule (last wait). */
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <time.h>
#include "he_wait.h"
static double us(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec * 1e6 + (double)t.tv_nsec / 1e3; }
static void nap(double u) { if (u > 0) nanosleep(&(struct timespec){ (time_t)(u / 1e6), (long)(((unsigned long)u % 1000000) * 1000) }, NULL); }
static _Atomic int go, done; enum { N = 200 };
static void *other(void *p) { (void)p; for (int i = 1; i <= N; i++) { while (atomic_load(&go) != i) ; nap(i == 1 ? 1000000 : i == 100 ? 60000 : 4000); atomic_store(&done, i); } return NULL; }
static double run(int old, int *slow) { pthread_t t; atomic_store(&go, 0); atomic_store(&done, 0); pthread_create(&t, NULL, other, NULL); struct he_est e = { 0 }; double last = 0, a = us(); *slow = 0;
    for (int i = 1; i <= N; i++) { const double t0 = us(), m = old ? last : est_get(&e); atomic_store(&go, i); nap(m > 0 ? est_sleep(m) : 0); const int late = m > 0 && est_sleep(m) > 0 && atomic_load(&done) == i; const double lim = m > 0 ? est_watch(m) : 0; while (atomic_load(&done) != i) if (us() - t0 > lim) nap(1); const double d = us() - t0; if (old) last = d; else est_put(&e, d, late); *slow += i != 1 && i != 100 && d > 4600; }
    pthread_join(t, NULL); return (us() - a) / 1e3; }
/* S sessions in a ring, in calculated time: each works 3.5 ms on a token, 40 ms on the first one, then waits for its next turn by he_wait.h's rules. Returns the time of
 * all tokens beyond the work, in ms; *slow: tokens that took more than 1.5 times the work. */
static double ring(int S, int tokens, int *slow) {
    static struct he_est e[16]; double free_at[16], at = 0, waste = 0; *slow = 0; for (int k = 0; k < S; k++) { e[k] = (struct he_est){ 0 }; free_at[k] = -5e6 + 4e5 * k; est_put(&e[k], 3e5 + 1e5 * k, 0); } /* the wait while the others were loading */
    for (int n = 0; n < tokens; n++) { const double t0 = at, w = n ? 3500 : 40000;
        for (int k = 0; k < S; k++) { const double m = est_get(&e[k]), up = free_at[k] + est_sleep(m); const int late = est_sleep(m) > 0 && up > at; const double begin = late ? up : at; if (n) est_put(&e[k], begin - free_at[k], late); at = begin + w; free_at[k] = at; }
        waste += at - t0 - S * w; *slow += at - t0 > 1.5 * S * w; }
    return waste / 1e3;
}
int main(void) { int s1, s0, rbad = 0; for (int S = 2; S <= 10; S += 2) { const double w = ring(S, 60, &s1); printf("%d sessions, 60 tokens: %.1f ms lost, %d slow tokens\n", S, w, s1); rbad |= s1 > 1 || w > 30; } if (rbad) { puts("FAIL: the start with several sessions is slow"); return 1; }
    const double n = run(0, &s1), o = run(1, &s0), ideal = 1000 + 60 + 198 * 4.0; printf("200 tokens, ideal %.0f ms: new %.0f ms with %d late tokens, old rule %.0f ms with %d\n", ideal, n, s1, o, s0); const int bad = n > ideal * 1.05 || s1 > 4 || s0 < 50; puts(bad ? "WAIT FAIL" : "WAIT PASS"); return bad; }
