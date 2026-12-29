/* Cycles of the results part of the input matrix, one thread's share (74 of 512 tokens) of a chunk: a head of q or k, one of v, one of z. For hexagon-sim --timing. */
#include <stdio.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sc3_pp_gdn_in.c"
int qurt_mem_cache_clean(qurt_addr_t a, qurt_size_t n, qurt_mem_cache_op_t o, qurt_mem_cache_type_t t) { return 0; }
void time_store(struct sc3_ppx *o, uint32_t c, uint32_t tid);
static uint8_t vt[8u << 20] __attribute__((aligned(4096))); static __fp16 y[74 * 12288] __attribute__((aligned(4096))); static float ring[3 * 8192] __attribute__((aligned(128))), cw[4 * 8192] __attribute__((aligned(128)));
static struct sc3_ppl o;
#define TIME(name, call) do { unsigned long long t[2]; for (int i = 0; i < 2; i++) { t[i] = hexagon_sim_read_pcycles(); call; t[i] = hexagon_sim_read_pcycles() - t[i]; } printf("PART %-10s a token: first time %5llu, in the cache %5llu\n", name, t[0] / 74, t[1] / 74); } while (0)
int main(void) {
    SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; static uint8_t near_[7 * SC3_PPG_NEAR_B] __attribute__((aligned(128))); o.near = near_; struct sc3_ppx *m = &o.u.mat;
    for (int i = 0; i < 4 * 8192; i++) cw[i] = 0.25f; o.vtcm = vt; o.vtcm_size = sizeof vt; o.M = 512; o.ring = ring; o.conv = cw; o.qkvz = y; o.eps = 1e-6f; gate_table(vt + SC3_PPL_CV_GATE);
    m->vtcm = vt; m->M = m->P = 512; m->R = m->ys = 12288; m->K = 2048; m->nt = 4; m->nc = 96; m->np = 1; m->y = y; m->arg = &o;
#ifdef SC3_PP_INT
    m->ints = 1; for (int p = 0; p < 4; p++) for (int i = 0; i < 1024; i++) m->kf[p][i] = 0x0400; /* results as whole numbers, as in use */
#endif
    TIME("q or k", sc3_ppl_conv_out(m, 3, 0)); TIME("v", sc3_ppl_conv_out(m, 40, 0)); TIME("z", time_store(m, 70, 0)); printf("DONE\n"); return 0;
}
