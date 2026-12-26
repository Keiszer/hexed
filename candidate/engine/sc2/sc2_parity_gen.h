/* S-C2 (writers adapted from S-C1) parity case generator (host-only; shared by sc2_host.c RAW cases
 * and sc2_parity_m2.c so both tools stage byte-identical inputs).
 * Deterministic xorshift64* + Box-Muller (same generator family and seed
 * discipline as tests/synth_model.c, different stream constants here so
 * parity inputs are independent of the synth GGUF weights). */
#ifndef ENGINE_SC2_PARITY_GEN_H
#define ENGINE_SC2_PARITY_GEN_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static uint64_t sc2pg_state;
static int sc2pg_spare_valid;
static float sc2pg_spare;

static inline void sc2pg_seed(uint64_t seed) {
    sc2pg_state = seed ? seed : 0x5EEDB17C0FFEE123ull;
    sc2pg_spare_valid = 0;
}
static inline double sc2pg01(void) {
    uint64_t x = sc2pg_state;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    sc2pg_state = x;
    return (double)((x * 0x2545F4914F6CDD1DULL) >> 11) *
           (1.0 / 9007199254740992.0);
}
static inline float sc2pg_gauss(void) {
    if (sc2pg_spare_valid) { sc2pg_spare_valid = 0; return sc2pg_spare; }
    double u1, u2;
    do { u1 = sc2pg01(); } while (u1 <= 1e-300);
    u2 = sc2pg01();
    double u = sqrt(-2.0 * log(u1)), t = 6.283185307179586 * u2;
    sc2pg_spare = (float)(u * sin(t)); sc2pg_spare_valid = 1;
    return (float)(u * cos(t));
}
/* Wf[R*K] ~ N(0, 1/sqrt(K)); act[K] ~ N(0, 0.7); resid[R] ~ N(0, 0.5).
 * Reseeded per case by the caller so both tools regenerate identically. */
static inline void sc2pg_case(uint64_t seed, int R, int K,
                              float *Wf, float *act, float *resid) {
    sc2pg_seed(seed);
    const float sd = 1.0f / sqrtf((float)K);
    for (int i = 0; i < R * K; i++) Wf[i] = sc2pg_gauss() * sd;
    for (int i = 0; i < K; i++) act[i] = sc2pg_gauss() * 0.7f;
    if (resid) for (int i = 0; i < R; i++) resid[i] = sc2pg_gauss() * 0.5f;
}

#endif /* ENGINE_SC2_PARITY_GEN_H */
