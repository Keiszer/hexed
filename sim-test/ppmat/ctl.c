/* The order of all steps of sc3_pp_mat.c with eight real threads. usage: ctl M K R TILE_BYTES SEED [BAD_PASS] */
#include <pthread.h>
#ifndef SC3_YIELD /* twins/twins.h: two shares on one thread */
#define SC3_YIELD() ((void)0)
#endif
#include SRC
static struct sc3_ppx o; static dma_ring R[8]; static uint32_t seed; static int res[8];
static void *run(void *a) { const uint32_t t = (uint32_t)(uintptr_t)a; rs = seed * 7919u + t * 104729u; uint64_t idle = 0; for (;;) { const int rc = sc3_ppx_poll(&o, R + t, t); if (rc == 1) { idle = 0; continue; } if (rc) { res[t] = rc; return 0; } SC3_YIELD(); sched_yield(); if (++idle > 3000000) { sc3_ppx_fail(&o, -38); } } }
int main(int n, char **v) { o.M = atoi(v[1]); o.K = o.xs = atoi(v[2]); o.R = atoi(v[3]); o.ys = (o.R + 63u) & ~63u; o.mode = atoi(v[4]); seed = atoi(v[5]); if (n > 6) BAD_P = atoi(v[6]);
    o.out = hook; o.dma = 1u; o.w2 = (void *)&o;
    if (sc3_ppx_reset(&o, 8u << 20)) { printf("FAIL refused\n"); return 1; } uint32_t c = total(&o); if (o.out || o.dma || o.w2 || o.one) { printf("FAIL a hook after reset\n"); return 1; } o.dma = seed & 1u; if (seed & 2u && o.nc >= 3u) o.w2 = (void *)&o; if (seed & 4u) { const uint32_t p0 = o.P; sc3_ppx_long(&o); if (o.one != (o.nc >= 3u && o.P > p0) || o.P > 2u * p0) { printf("FAIL long passes\n"); return 1; } c = total(&o); } got2 = calloc(o.np, 4); memset(t_in, 255, sizeof t_in); if (o.nc >= 6u && o.nc <= 4096u) { o.out = hook; o.nout = o.nc * 2u / 3u; o.arg = &hooked; } got = calloc(c + 1, 4); memset(t_act, 255, sizeof t_act);
    if (o.nt * (o.K / 32) * 2048 > SC3_PPX_F16_B || o.nt * (o.K / 32) * o.tb > SC3_PPX_RAW_B || (o.P + 31) / 32 * o.nt * 2048 > SC3_PPX_OUT_B || o.P * o.K * 2 > (1u + o.one) * SC3_PPX_ACT_B) { printf("FAIL a buffer is too small\n"); return 1; }
    pthread_t h[8]; for (uintptr_t i = 0; i < 8; i++) pthread_create(h + i, 0, run, (void *)i); for (int i = 0; i < 8; i++) pthread_join(h[i], 0);
    const int w = BAD_P < o.np ? -55 : 2; for (int i = 0; i < 8; i++) if (res[i] != w) { printf("FAIL thread %d ends with %d\n", i, res[i]); return 1; }
    if (w == 2) { for (uint32_t i = 0; i < c; i++) if (got[i] != 0x1111111u) { printf("FAIL chunk %u stored %x\n", i, got[i]); return 1; } for (int i = 0; i < 8; i++) if (R[i].in != R[i].out) { printf("FAIL transfers left\n"); return 1; } if (o.w2) for (uint32_t p = 0; p < o.np; p++) if (got2[p] != 0x1111111u) { printf("FAIL pass %u of the second matrix stored %x\n", p, got2[p]); return 1; } }
    if (w == 2 && o.out && hooked != 7u * o.nout * o.np) { printf("FAIL the hook got %u shares\n", hooked); return 1; }
    if (bad) return 1; printf("PASS %u passes of %u tokens, %u chunks of %u strips\n", o.np, o.P, o.nc, o.nt); return 0; }
