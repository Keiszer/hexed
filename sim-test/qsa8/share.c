/* The search for the limit shared out among eight threads (sc3_qsa_blk_look, sc3_qsa_blk_list with j->mark) on real queries in a row: the choice has to be the exact one and that of the way without
 * marks, also when the mark is missing, far off, or no number. Threads one after another, the last first. Prints how many steps went the shared way, and cycles of the busiest thread. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include <qurt.h>
#include "sc3_qwen4_indexer_hvx.h"
#include "sc3_qsa_blocks.h"
#include "sc3_qsa_q8.h"
#define A __attribute__((aligned(8192)))
asm(".section .data\n.balign 4096\n.globl kase\nkase:\n.incbin \"" CASE "\"\n.previous\n"); extern uint8_t kase[];
unsigned long long qurt_timer_timetick_to_us(unsigned long long t) { return 0; } unsigned long long qurt_timer_get_ticks(void) { return 0; }
int qurt_mem_cache_clean(qurt_addr_t a, qurt_size_t b, qurt_mem_cache_op_t op, qurt_mem_cache_type_t t) { return 0; }
#define NP 21600u
static uint8_t vt[SC3_QSA_OPT_VTCM + 256] A, rm[8][32768] A; static dma_ring *R[8]; static struct sc3_qsa_state st; static uint32_t meta[NP * 8] A, sel[2][2112] A, mark, plain, room; static float sc[NP + 32] A; static int bad, ways;
/* transfers happen when they are queued: this test is not about them */
bool sim_push(dma_ring *r, dma_addr_t d, dma_addr_t s, size_t b) { HVX_Vector *to = (HVX_Vector *)(uintptr_t)d; const HVX_Vector *from = (const HVX_Vector *)(uintptr_t)s; for (size_t i = 0; i < b / 128u; i++) to[i] = from[i]; r->desc[r->push_idx].done = 1; r->push_idx = (r->push_idx + 1) & r->idx_mask; return true; }
unsigned int sim_dmpoll(void) { return 0; } int sim_pop(dma_ring *r, uint64_t us) { if (r->push_idx == r->pop_idx) return 0; r->pop_idx = (r->pop_idx + 1) & r->idx_mask; return 1; }
static unsigned long long most, sum, part[2][4], npart[2]; static int all(struct sc3_qsa_job *j, uint32_t exact) { int rc = 0; most = 0; j->exact = exact; for (int t = 7; t >= 0; t--) { unsigned long long c = hexagon_sim_read_pcycles(); const int e = sc3_qsa_blk_score_worker(j, R[t], t, 8); c = hexagon_sim_read_pcycles() - c; if (c > most) most = c; if (e) rc = e; } j->exact = 0; sum += most; return rc; }
#define TIMED(x) { unsigned long long c = hexagon_sim_read_pcycles(); x; sum += hexagon_sim_read_pcycles() - c; }
int main(void) { SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; const uint32_t *h = (const uint32_t *)kase, np = h[0], nq = h[1], nb = (np + 31u) / 32u; uint16_t *pools = (uint16_t *)(kase + 128); const float *Q = (const float *)(kase + 128 + (size_t)nb * (8192u + SC3_QSA8_BYTES)); const uint32_t *at = (const uint32_t *)(Q + nq * 512u);
    static float q[512] A; for (int i = 0; i < 8; i++) R[i] = gg_ring_init(rm[i], 64); for (uint32_t i = 0; i < np * 4u; i++) meta[2 * i] = meta[2 * i + 1] = i; st = (struct sc3_qsa_state){ .magic = SC3_QSA_STATE_MAGIC, .version = 1, .valid = np * 4u, .pools = np };
    unsigned long long cy[2] = { 0, 0 }, scy[2] = { 0, 0 };
    for (uint32_t t = 0; t < nq; t++) for (int w = 0; w < 2; w++) { /* 0: without marks, 1: with */
        memcpy(q, Q + t * 512u, 2048); struct sc3_qsa_job j = { .pos = np * 4u - 1u, .capacity = np * 4u, .n_pools = np, .st = &st, .pools = pools, .meta = meta, .sel = sel[w], .scores = sc, .q_out = q, .vtcm = vt, .mark = w ? &mark : NULL };
#ifdef SC3_QWEN4_AHEAD
        j.plain = &plain;
#endif
        if (w && t % 6u == 4u) { static const uint32_t odd[4] = { 0u, 0x3F000000u, 0x7F000000u, 0x00000123u }; mark = odd[t / 6u % 4u]; }
        for (uint32_t i = 0; i < NP + 32u; i++) if (t < 2u) sc[i] = 1e20f; if (sc3_qsa8_query(q, vt + SC3_QSA_BLK_Q)) { printf("FAIL query\n"); return 1; }
        sum = 0; int rc = all(&j, 0); scy[w] += sum; sum = 0; int look; unsigned long long p0 = sum; TIMED(look = sc3_qsa_blk_look(&j)); const int in = !w || look == 2; if (in) npart[w]++; if (w == 0 && look) { printf("FAIL shared without a mark\n"); bad++; } if (look == 2) { ways++; for (; look && !rc; look = sc3_qsa_blk_look(&j)) rc = all(&j, look); } if (in) part[w][0] += sum - p0; p0 = sum;
        if (!rc) TIMED(rc = sc3_qsa_blk_list(&j)); if (in) part[w][1] += sum - p0; p0 = sum; if (rc == 1) rc = all(&j, 1); if (in) part[w][2] += sum - p0; cy[w] += sum; if (!rc) { const unsigned long long s0 = sum; TIMED(rc = sc3_qsa_opt_finish(&j)); if (in) part[w][3] += sum - s0; } if (rc) { printf("FAIL step %u way %d: rc %d\n", (unsigned)t, w, rc); bad++; continue; }
        for (uint32_t i = 0; i < 512u; i++) if (sel[w][4 * i] != at[t * 512u + i] * 4u) { printf("FAIL step %u way %d: choice %u is pool %u, not %u\n", (unsigned)t, w, (unsigned)i, (unsigned)sel[w][4 * i] / 4u, (unsigned)at[t * 512u + i]); bad++; break; }
        if (w && memcmp(sel[0], sel[1], 8192)) { printf("FAIL step %u: the ways differ\n", (unsigned)t); bad++; } }
    printf("%u pools, %u steps, %d the shared way; cycles a step: scores %llu -> %llu, search with exact scores %llu -> %llu\n", (unsigned)np, (unsigned)nq, ways, scy[0] / nq, scy[1] / nq, cy[0] / nq, cy[1] / nq); if (ways < (int)nq / 2) { printf("FAIL shared too seldom\n"); bad++; }
    for (int w = 0; w < 2; w++) printf("way %d: count and list by threads %llu, search or join %llu, exact scores %llu, finish %llu\n", w, part[w][0] / npart[w], part[w][1] / npart[w], part[w][2] / npart[w], part[w][3] / npart[w]);
    printf("%s\n", bad ? "FAIL" : "PASS"); return bad != 0; }
