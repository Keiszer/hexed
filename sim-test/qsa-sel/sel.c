/* sel.c LAYER FIRST_WRITTEN N: the engine's indexer, as a chained layer runs it, on the inputs llama.cpp gave that layer (x-LAYER.bin), one
 * position after another. From FIRST_WRITTEN on, the chosen rows go to eng-LAYER.bin (per position: count, rows). The DMA stand-ins are idx_main.c's. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sc3_qwen4_indexer_hvx.h"
#define A __attribute__((aligned(4096)))
#define CAP 4096u
unsigned long long qurt_timer_timetick_to_us(unsigned long long t) { return 0; } unsigned long long qurt_timer_get_ticks(void) { return 0; }
static uint8_t vt[SC3_QSA_OPT_VTCM + 256] A, rm[8][32768] A; static dma_ring *R[8]; static unsigned long long stub;
static struct { uint8_t *d; const uint8_t *s; uint32_t n; } P[8][64]; static uint32_t cpd[8]; static int lose = -1, npush;
static int rid(dma_ring *r) { for (int i = 0; i < 8; i++) if (R[i] == r) return i; exit(3); }
static void cp(uint8_t *d, const uint8_t *s, uint32_t n) { if (((uintptr_t)d & 127) || d < vt || d + n > vt + SC3_QSA_OPT_VTCM) { printf("FAIL transfer outside the block\n"); exit(4); } if (s) memcpy(d, s, n); else memset(d, 0x6E, n); }
bool sim_push(dma_ring *r, dma_addr_t d, dma_addr_t s, size_t n) { uint64_t t = hexagon_sim_read_pcycles(); if (npush++ == lose || ((r->push_idx + 1) & r->idx_mask) == r->pop_idx) return false; const int i = rid(r), k = (int)r->push_idx;
    P[i][k].d = (uint8_t *)(uintptr_t)d; P[i][k].s = (const uint8_t *)(uintptr_t)s; P[i][k].n = n; r->desc[k].done = 0; cp(P[i][k].d, 0, n); r->push_idx = (r->push_idx + 1) & r->idx_mask; stub += hexagon_sim_read_pcycles() - t; return true; }
static int finish(int i) { const uint32_t k = cpd[i]; if (k == R[i]->push_idx) return 0; cp(P[i][k].d, P[i][k].s, P[i][k].n); R[i]->desc[k].done = 1; cpd[i] = (k + 1) & R[i]->idx_mask; return 1; }
unsigned int sim_dmpoll(void) { for (int i = 0; i < 8; i++) if (finish(i)) return 0; exit(5); }
int sim_pop(dma_ring *r, uint64_t us) { if (r->push_idx == r->pop_idx) return 0; uint64_t t = hexagon_sim_read_pcycles(); const int i = rid(r); while (!((volatile dma_descriptor_2d *)&r->desc[r->pop_idx])->done) if (!finish(i)) exit(6);
    r->pop_idx = (r->pop_idx + 1) & r->idx_mask; stub += hexagon_sim_read_pcycles() - t; return 1; }
static uint16_t wq[512 * 2048] A, wk[128 * 2048] A; static float qn[128] A, kn[128] A, rope[CAP * 64] A, x[2048] A, kp[128] A, qd[512] A;
static struct { struct sc3_qsa_state st; uint16_t raw[CAP * 128], pools[CAP / 4 * 128]; uint32_t meta[CAP * 2], sel[2112]; float sc[CAP / 4] A; float q[512] A; } n A;
int main(int ac, char **av) {
    if (ac != 4) return 2;
    const int l = atoi(av[1]); const uint32_t from = atoi(av[2]), count = atoi(av[3]); char p[64];
    if (count > CAP) return 2;
    SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; for (int i = 0; i < 8; i++) R[i] = gg_ring_init(rm[i], 64);
    snprintf(p, sizeof p, "w-%d.bin", l); FILE *f = fopen(p, "rb"); if (!f || fread(wq, 2, 512 * 2048, f) != 512 * 2048 || fread(wk, 2, 128 * 2048, f) != 128 * 2048 || fread(qn, 4, 128, f) != 128 || fread(kn, 4, 128, f) != 128) return 3; fclose(f);
    f = fopen("rope.bin", "rb"); if (!f || fread(rope, 256, count, f) != count) return 3; fclose(f);
    snprintf(p, sizeof p, "x-%d.bin", l); FILE *fx = fopen(p, "rb"); snprintf(p, sizeof p, "eng-%d.bin", l); FILE *fo = fopen(p, "wb"); if (!fx || !fo) return 3;
    n.st.magic = SC3_QSA_STATE_MAGIC; n.st.version = 1;
    uint32_t at = 0; { char q[64]; snprintf(q, sizeof q, "state-%d.bin", l); FILE *d = fopen(q, "rb"); /* start from native.c's state instead of from nothing */
        if (d) { if (fread(&n.st, sizeof n.st, 1, d) != 1) return 3; at = n.st.valid; if (fread(n.raw, 256, at, d) != at || fread(n.pools, 256, at / 4, d) != at / 4 || fread(n.meta, 8, at, d) != at || fread(n.sel, 4, n.st.sel_count, d) != n.st.sel_count) return 3; fclose(d); } }
    if (fseek(fx, (long)at * 8192, SEEK_SET)) return 3;
    for (uint32_t pos = at; pos < count; pos++) {
        if (fread(x, 4, 2048, fx) != 2048) return 3;
        struct sc3_qsa_job j = { .wq = wq, .wk = wk, .q_norm = qn, .k_norm = kn, .x = x, .rope_tab = rope, .eps = 1e-6f, .pos = pos, .capacity = CAP, .st = &n.st, .raw = n.raw, .pools = n.pools, .meta = n.meta, .sel = n.sel, .scores = n.sc, .q_out = n.q, .kproj = kp, .q_deal = qd, .vtcm = vt };
        int rc = sc3_qsa_opt_start(&j, 0); if (rc) { printf("start %d at %u\n", rc, (unsigned)pos); return 4; }
        for (int t = 0; t < 8; t++) if ((rc = sc3_qsa_opt_proj_worker(&j, R[t], t, 8)) != 0) return 4;
        if ((rc = sc3_qsa_hvx_commit(&j)) != 0) return 4;
        if (!j.keys_only) for (int t = 0; t < 8; t++) if ((rc = sc3_qsa_hvx_score_worker(&j, t, 8)) != 0) return 4;
        if ((rc = sc3_qsa_opt_finish(&j)) != 0) { printf("finish %d at %u\n", rc, (unsigned)pos); return 4; }
        if (pos >= from) { fwrite(&n.st.sel_count, 4, 1, fo); fwrite(n.sel, 4, n.st.sel_count, fo); }
    }
    fclose(fo); printf("layer %d done\nPASS\n", l); return 0;
}
