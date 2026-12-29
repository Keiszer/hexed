/* sc3_pp_gdn against the exact token-by-token results: threads by turns, the matrix unit's multiplication in software. */
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <hexagon_protos.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sim_dma.h"
#ifndef JUNK
#define JUNK 0xA5 /* what the step finds in fast memory */
#endif
#include "sc3_pp_gdn.h"
#include "elem_hvx.h"
unsigned long long qurt_timer_timetick_to_us(unsigned long long t) { return 0; } unsigned long long qurt_timer_get_ticks(void) { return 0; } int qurt_hvx_lock(qurt_hvx_mode_t m) { return 0; } int qurt_hvx_unlock(void) { return 0; }
static struct { uint8_t *d; const uint8_t *s; uint32_t row, ss, ds, n, wait, stuck; } fq[8][256]; static dma_ring rg[8]; static uint32_t moved_, late; static int cur;
/* every third transfer, and those behind it, pauses until its own thread runs dmpoll (a page outside the TLB) */
void sim_dmpoll(void) { for (uint32_t k = rg[cur].pop_idx; k != rg[cur].push_idx; k = (k + 1) & 255) fq[cur][k].stuck = 0; }
bool sim_push2d(dma_ring *r, dma_addr_t d, dma_addr_t s, size_t row, size_t ss, size_t ds, size_t n) { const int i = r - rg, k = r->push_idx; if (((k + 1) & 255) == r->pop_idx) return false; fq[i][k].d = (uint8_t *)(uintptr_t)d; fq[i][k].s = (const uint8_t *)(uintptr_t)s; fq[i][k].row = row; fq[i][k].ss = ss; fq[i][k].ds = ds; fq[i][k].n = n; fq[i][k].stuck = moved_ % 3 == 0 || (k != r->pop_idx && fq[i][(k - 1) & 255].stuck); fq[i][k].wait = 1 + (moved_++ * 7 + ORDER) % 6; for (size_t j = 0; j < n; j++) memset(fq[i][k].d + j * ds, 0x7F, row); r->push_idx = (k + 1) & 255; return true; }
int sim_landed(dma_ring *r, uint32_t k) { const int i = r - rg; if (!fq[i][k].wait) return 1; if (fq[i][k].stuck) return 0; late++; if (--fq[i][k].wait) return 0; for (uint32_t j = 0; j < fq[i][k].n; j++) memcpy(fq[i][k].d + j * fq[i][k].ds, fq[i][k].s + j * fq[i][k].ss, fq[i][k].row); return 1; }
int sim_pop(dma_ring *r, uint64_t us) { if (r->push_idx == r->pop_idx) return 0; while (!sim_landed(r, r->pop_idx)) sim_dmpoll(); r->pop_idx = (r->pop_idx + 1) & 255; return 1; }
#define A __attribute__((aligned(4096)))
asm(".section .rodata\n.p2align 12\n.globl kase\nkase:\n.incbin \"" CASE "\"\n.previous\n"); extern const uint8_t kase[]; static uint8_t vt[SC3_PPG_VTCM + 128] A; static float st[32 * 16384] A; static __fp16 out[(MM + 1) * 4096] A; static struct sc3_ppg o; static unsigned long long soft, busy, part[4];
void hmx_mul(uint8_t *out, const uint8_t *act, const uint8_t *w, const uint8_t *scl, uint32_t mt, uint32_t nt, uint32_t kt) { const unsigned long long t0 = hexagon_sim_read_pcycles(); if (*(const uint32_t *)scl != 0x3C00u) { printf("FAIL scale\n"); }
    for (uint32_t m = 0; m < mt; m++) for (uint32_t r = 0; r < 32; r += 2) for (uint32_t n = 0; n < nt; n++) { HVX_Vector s[2] = { Q6_V_vzero(), Q6_V_vzero() };
        for (int o = 0; o < 2; o++) { const uint16_t *a = (const uint16_t *)(act + m * kt * 2048) + r / 2 * 64 + o; const HVX_Vector *v = (const HVX_Vector *)(w + n * kt * 2048); for (uint32_t k = 0; k < kt; k++) for (int c = 0; c < 16; c++) s[o] = Q6_Vsf_vdmpyacc_VsfVhfVhf(s[o], v[k * 16 + c], Q6_V_vsplat_R(a[k * 1024 + 4 * c] | (uint32_t)a[k * 1024 + 4 * c + 2] << 16)); }
        *(HVX_Vector *)(out + (m * nt + n) * 2048 + r * 64) = Q6_Vhf_vcvt_VsfVsf(s[0], s[1]); }
    soft += hexagon_sim_read_pcycles() - t0; }
#if defined SC3_PP_SMALL && !defined KEEP /* the lists of a checked draft: undo.sh */
#include "sc3_gdn_opt.h"
void sc3_gdn_lazy_fold(HVX_Vector *M, struct sc3_gdn_lazy *z, uint32_t h, uint32_t n, const float *del, const float *k) { printf("FAIL a list where there is none\n"); }
#endif
unsigned long long few_cyc; int main(void) { SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; const uint32_t M = *(const uint32_t *)kase; const float *nm = (const float *)(kase + 128), *S0 = nm + 128, *S1 = S0 + 524288; const __fp16 *qk = (const __fp16 *)(S1 + 524288), *v = qk + M * 4096, *z = v + M * 4096; const float *y = (const float *)(z + M * 4096), *b = y + M * 4096, *g = b + M * 32; int fails = 0;
    memcpy(st, S0, HEADS * 65536); for (int i = 0; i < 8; i++) rg[i].idx_mask = 255; memset(vt, JUNK, sizeof vt); memset(out + M * 4096, 0x7E, 8192); o.vtcm = vt; o.M = M; o.heads = HEADS; o.state = st; o.q = qk; o.k = qk + 2048; o.v = v; o.z = z; o.qs = o.os = 4096; static float bb[(MM + 31) / 32 * 1024] A, dd[(MM + 31) / 32 * 1024] A; memset(bb, 0xFF, sizeof bb); memset(dd, 0xFF, sizeof dd); /* NaN beyond the last token */ for (uint32_t t = 0; t < M; t++) for (int h = 0; h < 32; h++) { const uint32_t i = t / 32 * 1024 + h * 32 + t % 32; bb[i] = b[t * 32 + h]; dd[i] = elem_exp2_f32(g[t * 32 + h] * 1.4426950408889634f); }
    static uint8_t near_[7 * SC3_PPG_NEAR_B] A; o.near = near_; o.beta = bb; o.d = dd; o.norm = nm; o.eps = 1e-6f; o.out = out;
#ifdef LEAN /* the outputs replace the gates (SC3_MA_FLAG_PP_LEAN) */
    memcpy(out, z, (size_t)M * 8192u); o.z = out;
#endif
    if (!sc3_ppg_reset(&o, SC3_PPG_VTCM - 1) || sc3_ppg_reset(&o, 8u << 20)) { printf("FAIL reset\n"); return 1; } uint32_t done = 0, idle = 0, steps = 0, k = ORDER;
    while (done != (2u << SC3_PP_VEC) - 1u) { int moved = 0; for (int i = 0; i <= SC3_PP_VEC; i++) { const int t = (i * (SC3_PP_VEC == 5u && ORDER ? 5 : ORDER | 1) + k) % (SC3_PP_VEC + 1); /* every thread once a round: the step has no divisor in common with their number */ if (done >> t & 1) continue; const unsigned long long a = hexagon_sim_read_pcycles(), s = soft; uint32_t s0[32], c0[32]; for (int h = 0; h < HEADS; h++) { s0[h] = o.h[h].stage; c0[h] = o.h[h].chunk; } const unsigned long long a1 = hexagon_sim_read_pcycles(); cur = t; const int rc = sc3_ppg_poll(&o, rg + t, t); if (rc == 1 && t < SC3_PP_VEC) { const unsigned long long n = hexagon_sim_read_pcycles() - a1; for (int h = 0; h < HEADS; h++) if (o.h[h].stage != s0[h]) part[s0[h] == 0 && c0[h] == 0 ? 3 : s0[h]] += n; } if (rc == 1 && t < SC3_PP_VEC) { busy += hexagon_sim_read_pcycles() - a - (soft - s); steps++; } if (rc < 0) { printf("FAIL rc %d\n", rc); return 1; } if (rc == 2) { done |= 1u << t; } moved |= rc; } k += ORDER; idle = moved ? 0 : idle + 1; if (idle > 40) { printf("FAIL no thread can go on\n"); return 1; } }
    if (few_cyc) printf("few tokens: %llu cycles a head\n", few_cyc / HEADS);
    for (int i = 0; i < 8; i++) if (rg[i].push_idx != rg[i].pop_idx) { printf("FAIL transfers left\n"); fails++; }
#ifdef LEAN /* heads that are not computed must still hold their gates; then zeros, as without LEAN, so that the files can be compared */
    { int w = 0; for (uint32_t t = 0; t < M; t++) { __fp16 *r = out + (size_t)t * 4096u + HEADS * 128u; const size_t n = (4096u - HEADS * 128u) * 2u; w += memcmp(r, z + (size_t)t * 4096u + HEADS * 128u, n) != 0; memset(r, 0, n); } if (w) { printf("FAIL wrote to other heads\n"); fails++; } }
#endif
    { FILE *f = fopen(CASE ".out" NAME, "wb"); fwrite(out, 8192, M, f); fwrite(st, 65536, HEADS, f); fclose(f); }
    for (int i = 0; i < 4096; i += 64) if (((uint16_t *)out)[M * 4096 + i] != 0x7E7E) { printf("FAIL wrote past the result\n"); fails++; break; } for (int i = 0; i < 128; i++) if (vt[SC3_PPG_VTCM + i] != JUNK) { printf("FAIL wrote past the map\n"); fails++; break; }
    printf("HVX cycles per token and head, all threads: %llu; a chunk and head: tiles %llu, solve %llu, finish with last store %llu; first tiles with load %llu\n%s\n", busy / M / HEADS, M > 32 ? part[0] / HEADS / ((M + 31) / 32 - 1) : 0, part[1] / HEADS / ((M + 31) / 32), part[2] / HEADS / ((M + 31) / 32), part[3] / HEADS, fails ? "FAIL" : "DONE"); return fails != 0; }
