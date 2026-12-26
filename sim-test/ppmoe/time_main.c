/* Cycles of the expert step's parts besides unpacking, one thread's share of a pass of 73 tokens (the average of a 1,920-token batch), transfers left out. See time.sh. */
#include <stdio.h>
#include <string.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sc3_pp_moe.h"
static int push_(dma_ring *r) { r->push_idx = (r->push_idx + 1) & r->idx_mask; return 1; } static int pop_done(dma_ring *r) { r->pop_idx = r->push_idx; return 1; }
#define gg_push2d(r, ...) push_(r) /* transfers are left out */
#define gg_pop_timeout(r, t) pop_done(r)
#include "sc3_pp_moe.c"
unsigned long long qurt_timer_timetick_to_us(unsigned long long t) { return 0; } unsigned long long qurt_timer_get_ticks(void) { return 0; }
#define A __attribute__((aligned(4096)))
#define N 73u
static uint8_t vt[SC3_PPM_VTCM] A, ringm[32768] A; static float gv[2048] A; static __fp16 x[256 * 2048] A, y[256 * 2048] A; static uint32_t list[9 * 256] A, where[9 * 256] A, ids[8 * 256] A; static float wgt[8 * 256] A, shw[256] A; static struct sc3_ppm_pass ps[SC3_PPM_MAX_PASS(256)]; static struct sc3_ppm o; static dma_ring *R;
static void drop(uint32_t tid) { R->pop_idx = R->push_idx; o.th[tid].popped = o.th[tid].pushed; } /* the transfers count as done */
#define TIME(name, n, call) do { unsigned long long t[3]; for (int i = 0; i < 3; i++) { t[i] = hexagon_sim_read_pcycles(); call; t[i] = hexagon_sim_read_pcycles() - t[i]; drop(2); } printf("PART %-7s first time %6llu, in the cache %6llu%s\n", name, t[0], t[2], n); fflush(stdout); } while (0)
int main(void) {
    SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; R = gg_ring_init(ringm, 256); uint32_t r = 1;
    static uint16_t pat[4096]; for (int i = 0; i < 4096; i++) { r = r * 1103515245u + 12345u; pat[i] = 0x3000 + (r >> 20 & 0xFFF) + (r >> 16 & 0x8000); } /* halves of 0.125 to 1.99, both signs */ static const uint32_t part[][2] = { { SC3_PPM_ACT, 0x70000 }, { SC3_PPM_G, 0x80000 }, { SC3_PPM_OUT + SC3_PPM_OUT_B, 0x18000 }, { SC3_PPM_LOG, 0x20000 } }; /* only what is read: the simulator is slow */
    for (uint32_t i = 0; i < 40 * 4096; i += sizeof pat) memcpy((uint8_t *)x + i, pat, sizeof pat); for (int k = 0; k < 4; k++) for (uint32_t i = 0; i < part[k][1]; i += sizeof pat) memcpy(vt + part[k][0] + i, pat, sizeof pat); for (int i = 0; i < 2048; i++) gv[i] = 0.001f * (i % 7);
    o.vtcm = vt; o.M = 256; o.n_exp = 256; o.gate_vec = gv; o.x = x; o.y = y; o.rows = (__typeof__(o.rows))x; o.list = list; o.where = where; o.ids = ids; o.wgt = wgt; o.shw = shw; o.pass = ps; o.np = 1; gate_table(vt + SC3_PPM_TAB); ps[0] = (struct sc3_ppm_pass){ 0, 0, N }; for (int i = 0; i < 9 * 256; i++) list[i] = i % 256, where[i] = i % 256; for (int i = 0; i < 2048; i++) wgt[i] = 0.125f; for (int i = 0; i < 256; i++) shw[i] = 0.5f;
    TIME("inputs", ": rows asked for", load_rows(&o, R, 0, 2)); TIME("turn", "", turn_share(&o, 0, 2)); TIME("hidden", "", hidden_share(&o, 0, 2)); TIME("store", ": a quarter", out_share(&o, R, 0, 1, 2));
#ifdef SC3_PP_INT
    static float pr[2048] A; o.probs = pr; for (int q = 0; q < 6; q++) o.mode[q / 3][q % 3] = 740; ints_reset(&o); if (!o.ints) printf("FAIL no integers\n"); for (int i = 0; i < 256; i++) o.xs[i] = o.hs[0][i] = 0; for (uint32_t i = 0; i < SC3_PPM_BK - SC3_PPM_SW; i += 128) *(HVX_Vector *)(vt + SC3_PPM_SW + i) = Q6_Vh_vsplat_R(0x2000);
    TIME("int-turn", "", turn_share(&o, 0, 2)); TIME("int-hid", "", hidden_int(&o, 0, 2)); o.ord[1] = 1; TIME("int-hid1", ": order 1", hidden_int(&o, 0, 2)); TIME("int-out", ": a quarter", out_share(&o, R, 0, 1, 2)); TIME("int-rows", ": 4 tokens", rows_int(&o, R, 0, 4, 2)); o.ints = 0;
#endif
    gate_table(vt + SC3_PPM_TAB); TIME("choice", ": 36 or 37 tokens", if (route_share(&o, R, 0, 2)) printf("refused\n")); o.M = 112; o.n_exp = 64; for (int t = 0; t < 112; t++) for (int k = 0; k < 8; k++) ids[t * 8 + k] = (t * 37 % 11 + k * 7 + t % 5) % 64; if (sort_all(&o)) printf("failed\n"); static uint32_t keep[9 * 112]; memcpy(keep, where, sizeof keep);
    TIME("order", ": of 16 tokens", memcpy(where, keep, sizeof keep); order_rows(&o, 32, 16)); memcpy(where, keep, sizeof keep); o.M = 28; for (int i = 0; i < 9 * 28; i++) where[i] = i; memcpy(keep, where, 4 * 9 * 28); TIME("sum-4", ": 4 tokens", memcpy(where, keep, 4 * 9 * 28); if (sum_share(&o, R, 2)) printf("failed\n")); o.M = 112; if (sort_all(&o)) printf("failed\n"); memcpy(keep, where, sizeof keep);
    TIME("sum", ": 16 tokens", memcpy(where, keep, sizeof keep); if (sum_share(&o, R, 2)) printf("failed\n")); printf("DONE\n"); fflush(stdout); return 0; }
