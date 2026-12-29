/* The convolution for a draft's check, 1 to 8 tokens: a checksum of its results and of the history it leaves, on random inputs, to compare with another state of the source (few.sh); then cycles: a thread's 14 chunks of a layer, with the code thrown out of the cache before (as after another step) and once more. For hexagon-sim --timing. */
#include <stdio.h>
#include <string.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sc3_pp_gdn_in.c"
int qurt_mem_cache_clean(qurt_addr_t a, qurt_size_t n, qurt_mem_cache_op_t o, qurt_mem_cache_type_t t) { return 0; }
static uint8_t vt[8u << 20] __attribute__((aligned(4096))); static __fp16 y[16 * 12288] __attribute__((aligned(4096))); static float ring[3 * 8192] __attribute__((aligned(128))), cw[4 * 8192] __attribute__((aligned(128)));
static uint8_t near_[SC3_PPG_NEAR_B] __attribute__((aligned(128))); static struct sc3_ppl o; static __fp16 kept[16 * 8192] __attribute__((aligned(128)));
static __attribute__((noinline)) void layer(uint32_t n) { struct sc3_ppx *m = &o.u.mat; const HVX_Vector *sw = (const HVX_Vector *)(vt + SC3_PPX_SW(0));
    for (uint32_t j = 0; j < 64u; j += 5u) { const uint8_t *src = vt + SC3_PPX_OUT;
#if defined OLD /* before 2026-12-29 */
        conv_run(&o, m, 0u, j, n, 0u, n, src, sw, NULL, (HVX_Vector *)near_);
#elif defined MERGED /* e3fd6f0c */
        if (j < 32u) conv_run(1, &o, m, 0u, j, n, 0u, n, src, sw, NULL, (HVX_Vector *)near_); else conv_run(0, &o, m, 0u, j, n, 0u, n, src, sw, NULL, (HVX_Vector *)near_);
#else
        conv_run(1, j < 32u, &o, m, 0u, j, n, 0u, n, src, sw, NULL, (HVX_Vector *)near_);
#endif
    } }
static uint32_t seed = 1; static uint32_t rnd(void) { return seed = seed * 1664525u + 1013904223u, seed >> 8; }
static float real_(void) { return ((int)(rnd() % 20001u) - 10000) / 5000.0f; }
static void check(uint32_t n) { struct sc3_ppx *m = &o.u.mat; uint32_t bad = 0; uint64_t h = 1469598103934665603ull; o.M = m->M = n;
    for (int i = 0; i < 3 * 8192; i++) ring[i] = real_(); for (int i = 0; i < 4 * 8192; i++) cw[i] = real_(); for (int i = 0; i < 1024; i++) m->kf[0][i] = (uint16_t)((rnd() % 3u - 10u) << 10); /* exponents, -10 to -8 */
    uint16_t *q = (uint16_t *)(vt + SC3_PPX_OUT); for (uint32_t i = 0; i < SC3_PPX_OUT_B / 2u; i++) q[i] = rnd(); q = (uint16_t *)(vt + SC3_PPX_SW(0)); for (int i = 0; i < 256; i++) q[i] = 0x2C00 + rnd() % 0x400; /* results up to about 8 */ memset(y, 0x55, sizeof y); memset(kept, 0, sizeof kept);
    for (int k = 0; k < 2; k++) layer(n); /* the second time from the history that the first one left */
#ifdef FAULT
    ((uint16_t *)y)[(n - 1u) * 12288u + 5u * 128u] ^= 1; /* one last bit of the last token */
#endif
    for (uint32_t i = 0; i < 16u * 12288u; i++) { const uint16_t v = ((uint16_t *)y)[i]; bad += i < n * 12288u && v != 0x5555 && (v & 0x7C00) == 0x7C00; h = (h ^ v) * 1099511628211ull; } for (uint32_t i = 0; i < 3u * 8192u; i++) h = (h ^ ((uint32_t *)ring)[i]) * 1099511628211ull; for (uint32_t i = 0; i < sizeof kept / 4u; i++) h = (h ^ ((uint32_t *)kept)[i]) * 1099511628211ull;
    printf("SUM %u tokens %08x%08x, %u values not finite\n", (unsigned)n, (unsigned)(h >> 32), (unsigned)h, (unsigned)bad); }
int main(void) {
    SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; struct sc3_ppx *m = &o.u.mat; for (int i = 0; i < 4 * 8192; i++) cw[i] = 0.25f;
    o.vtcm = vt; o.vtcm_size = sizeof vt; o.ring = ring; o.conv = cw; o.qkvz = y; o.eps = 1e-6f; gate_table(vt + SC3_PPL_CV_GATE); m->vtcm = vt; m->P = 512; m->R = m->ys = 12288; m->K = 2048; m->nt = 4; m->nc = 96; m->np = 1; m->y = y; m->arg = &o; o.keep = kept;
    m->ints = 1;
#ifdef CHECK
    for (uint32_t n = 1; n <= 8u; n++) check(n);
    printf("DONE\n"); return 0;
#endif
    for (int i = 0; i < 4 * 8192; i++) cw[i] = 0.25f; memset(ring, 0, sizeof ring); memset(vt + SC3_PPX_OUT, 0, SC3_PPX_OUT_B);
    for (int p = 0; p < 4; p++) for (int i = 0; i < 1024; i++) m->kf[p][i] = 0x0400;
    for (uint32_t n = 1; n <= 8u; n++) { unsigned long long t[3]; o.M = m->M = n; layer(n); for (int i = 0; i < 3; i++) { if (i == 1) for (const uint8_t *q = (const uint8_t *)((uintptr_t)layer & ~31ul); q < (const uint8_t *)layer + 8192; q += 32) asm volatile("icinva(%0)" :: "r"(q)); asm volatile("isync"); t[i] = hexagon_sim_read_pcycles(); layer(n); t[i] = hexagon_sim_read_pcycles() - t[i]; }
        printf("PART %u tokens: 13 chunks in the cache %5llu, code cold in L1 %5llu cycles\n", (unsigned)n, t[2], t[1]); }
    printf("DONE\n"); return 0; }
