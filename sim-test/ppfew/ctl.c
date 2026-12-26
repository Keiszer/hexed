/* The order of all steps of sc3_pp_mat_few.inc with eight real threads. usage: ctl M K R TILE_BYTES ROOM SEED [BAD_THREAD] */
#include <pthread.h>
#include SRC
static struct sc3_ppx m; static struct sc3_pxf o; static dma_ring R[8]; static uint32_t seed; static int res[8]; static _Atomic int err; static _Atomic uint32_t arrived;
static void *run(void *a) { const uint32_t t = (uint32_t)(uintptr_t)a; me = t; rs = seed * 7919u + t * 104729u; uint64_t idle = 0; const uint32_t slow = seed % 11u; atomic_fetch_add(&arrived, 1u); while (atomic_load(&arrived) < 8u) sched_yield();
    for (;;) { int rc = atomic_load(&err); if (!rc) rc = sc3_pxf_poll(&o, R + t, t); if (rc < 0) { int z = 0; atomic_compare_exchange_strong(&err, &z, rc); res[t] = atomic_load(&err); return 0; } if (t == slow) for (int i = 0; i < 20; i++) nap(); if (rc == 1) { idle = 0; continue; } if (rc) { res[t] = rc; return 0; } sched_yield(); if (++idle > 400000) { int z = 0; atomic_compare_exchange_strong(&err, &z, -38); } } }
int main(int n, char **v) { m.M = atoi(v[1]); m.K = m.xs = m.ys = atoi(v[2]); m.R = atoi(v[3]); if (m.ys < m.R) m.ys = m.R; m.mode = atoi(v[4]); const uint32_t room = strtoul(v[5], 0, 0); seed = atoi(v[6]); if (n > 7) BAD_POP = atoi(v[7]);
    if (sc3_ppx_reset(&m, 8u << 20)) { printf("FAIL refused\n"); return 1; } m.dma = 1u; if (sc3_pxf_reset(&o, &m, room)) { printf("REFUSED\n"); return 1; }
    if (o.o_raw + 24u * o.sb > room || o.o_pair % 65536u || o.o_pair + o.ns * o.pb > o.o_raw || o.o_near + 12288u > o.o_pair) { printf("FAIL the map\n"); return 1; }
    const int in = m.R == 12288u; if (in) { o.nu = 96u; o.ps = 2u; o.ntake = 64u; o.take = few_take; o.nahead = 17u; o.ahead = few_ahead; o.nside = 2u * m.M; o.side = few_side; } memset((void *)t_act, 255, sizeof t_act); memset((void *)t_in, 255, sizeof t_in); for (int i = 0; i < 8; i++) clk[i][i] = 1u;
    pthread_t h[8]; for (uintptr_t i = 0; i < 8; i++) pthread_create(h + i, 0, run, (void *)i); for (int i = 0; i < 8; i++) pthread_join(h[i], 0); const int w = BAD_POP >= 0 ? -41 : 2;
    for (int i = 0; i < 8; i++) if (res[i] != w && !(w < 0 && res[i] == 2)) { printf("FAIL thread %d ends with %d\n", i, res[i]); return 1; } if (bad) return 1;
    if (w == 2) { for (int i = 0; i < 8; i++) if (R[i].in != R[i].out) { printf("FAIL transfers left\n"); return 1; } for (uint32_t u = 0; u < o.nu; u++) if (f_unit[u] != 1u) { printf("FAIL unit %u taken %u times\n", u, f_unit[u]); return 1; } for (uint32_t s = 0; s < 2u * o.np; s++) if (f_strip[s] != 1u) { printf("FAIL strip %u loaded %u times\n", s, f_strip[s]); return 1; }
        for (uint32_t k = 0; k < o.nahead; k++) if (f_part[k] != 1u) { printf("FAIL part %u asked for %u times\n", k, f_part[k]); return 1; } for (uint32_t k = 0; k < o.nside; k++) if (f_other[k] != 1u) { printf("FAIL other work %u done %u times\n", k, f_other[k]); return 1; } }
    printf("PASS %u strips, %u places\n", 2u * o.np, o.ns); return 0; }
