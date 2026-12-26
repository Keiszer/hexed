/* sc3_moe_any.c on a layer from any_ref: the threads' shares one after another, against doubles; transfers deliver late. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sc3_moe_any.h"
#include "sc3_moe_route.h"
#include "elem_hvx.h"
#define A __attribute__((aligned(4096)))
#ifndef VTCM
#define VTCM 0x800000u
#endif
asm(".section .rodata\n.p2align 12\n.globl kase\nkase:\n.incbin \"" CASE "\"\n.previous\n"); extern const uint8_t kase[];
unsigned long long qurt_timer_timetick_to_us(unsigned long long t) { return 0; } unsigned long long qurt_timer_get_ticks(void) { return 0; }
int qurt_hvx_lock(qurt_hvx_mode_t m) { return 0; } int qurt_hvx_unlock(void) { return 0; }
static uint8_t vt[VTCM + 256] A, rm[8][32768] A; static float x[4096] A, lg[512 + 32] A, mo[4096 + 32] A, sv[4096] A, gv[4096] A; static dma_ring *R[8]; static struct sc3_moea J; static unsigned long long stub, cyc[32];
static struct { uint8_t *d; const uint8_t *s; uint32_t n; } P[8][256]; static uint32_t cpd[8];
static int rid(dma_ring *r) { for (int i = 0; i < 8; i++) if (R[i] == r) return i; printf("FAIL unknown ring\n"); exit(3); }
static void cp(uint8_t *d, const uint8_t *s, uint32_t n) { if (((uintptr_t)d & 127) || d < vt || d + n > vt + VTCM) { printf("FAIL transfer %p %u\n", d, (unsigned)n); exit(4); } for (uint32_t i = 0; i < n; i += 128) if (n - i >= 128) *(HVX_Vector *)(d + i) = s ? *(const HVX_UVector *)(s + i) : Q6_Vb_vsplat_R(0x6E); else for (uint32_t k = i; k < n; k++) d[k] = s ? s[k] : 0x6E; }
/* a queued transfer fills its target with junk; the data arrives when the code waits for it */
bool sim_push(dma_ring *r, dma_addr_t d, dma_addr_t s, size_t n) { uint64_t t = hexagon_sim_read_pcycles(); if (((r->push_idx + 1) & r->idx_mask) == r->pop_idx) return false; const int i = rid(r), k = (int)r->push_idx;
    P[i][k].d = (uint8_t *)(uintptr_t)d; P[i][k].s = (const uint8_t *)(uintptr_t)s; P[i][k].n = n; r->desc[k].done = 0; cp(P[i][k].d, 0, n); r->push_idx = (r->push_idx + 1) & r->idx_mask; stub += hexagon_sim_read_pcycles() - t; return true; }
static int finish(int i) { const uint32_t k = cpd[i]; if (k == R[i]->push_idx) return 0; cp(P[i][k].d, P[i][k].s, P[i][k].n); R[i]->desc[k].done = 1; cpd[i] = (k + 1) & R[i]->idx_mask; return 1; }
unsigned int sim_dmpoll(void) { uint64_t t = hexagon_sim_read_pcycles(); for (int i = 0; i < 8; i++) if (finish(i)) { stub += hexagon_sim_read_pcycles() - t; return 0; } printf("FAIL waiting with nothing queued\n"); exit(5); }
int sim_pop(dma_ring *r, uint64_t us) { if (r->push_idx == r->pop_idx) return 0; uint64_t t = hexagon_sim_read_pcycles(); const int i = rid(r); while (!((volatile dma_descriptor_2d *)&r->desc[r->pop_idx])->done) if (!finish(i)) { printf("FAIL lost transfer\n"); exit(6); }
    r->pop_idx = (r->pop_idx + 1) & r->idx_mask; stub += hexagon_sim_read_pcycles() - t; return 1; }
static int phase(uint32_t ph, int up) { int rc = 0; J.phase = ph; atomic_store(&J.next, 0); for (int i = 0; i < 8; i++) { const int t = up ? i : 7 - i; const uint64_t s0 = stub, c0 = hexagon_sim_read_pcycles(); const int e = sc3_moea_worker(&J, R[t], t);
    const uint64_t c = hexagon_sim_read_pcycles() - c0 - (stub - s0); if (e && !rc) rc = e; if (c > cyc[ph]) cyc[ph] = c; }
    for (int i = 0; i < 8; i++) if (ph != SC3_MOEA_PH_ROUTER0 && R[i]->push_idx != R[i]->pop_idx) { printf("FAIL phase %u left transfers\n", (unsigned)ph); return -99; } return rc; }
static const uint8_t *one, *ex[33][3];
static int block(const uint32_t *h, int up) { uint32_t id[32]; float w[32], scr[512]; int rc; memset(vt, 0xA5, VTCM); memset(mo, 0xA5, sizeof mo); memset(lg, 0xA5, sizeof lg);
    if ((rc = phase(SC3_MOEA_PH_ROUTER0, up)) != 0) { phase(SC3_MOEA_PH_CANCEL, up); return rc; } if ((rc = phase(SC3_MOEA_PH_ROUTER, up)) != 0 || (rc = phase(SC3_MOEA_PH_STAGE, up)) != 0 || (rc = sc3_moe_route_row(lg, h[0], h[1], id, w, scr)) != 0) return rc;
    for (uint32_t k = 0; k < h[1]; k++) { if (id[k] != h[24 + k]) { printf("FAIL expert %u is %u not %u\n", (unsigned)k, (unsigned)id[k], (unsigned)h[24 + k]); return -98; } J.wgt[k] = w[k]; J.gate[k] = (uintptr_t)ex[k][0]; J.up[k] = (uintptr_t)ex[k][1]; J.down[k] = (uintptr_t)ex[k][2]; }
    if ((rc = phase(SC3_MOEA_PH_GU, up)) != 0 || (rc = phase(SC3_MOEA_PH_SWIGLU, up)) != 0) return rc; J.g = h[5] ? elem_sigmoid_f32(J.dot) : 1.0f; return phase(SC3_MOEA_PH_DOWN, up); }
static double rel(const double *r, uint32_t n) { double a = 0, d = 0; for (uint32_t i = 0; i < n; i++) { a += (mo[i]-r[i])*(mo[i]-r[i]); d += r[i]*r[i]; } return sqrt(a / d); }
int main(void) { const uint32_t *h = (const uint32_t *)kase; const uint32_t D = h[2]; const uint8_t *p = kase + 256; int bad = 0; SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE;
    for (int i = 0; i < 8; i++) R[i] = gg_ring_init(rm[i], 256); memcpy(x, p, D * 4); p += D * 4; memcpy(gv, p, D * 4); p += D * 4; const double *ref = (const double *)p, *exact = ref + D; p += D * 16;
#define NEXT(n) (p = (const uint8_t *)(((uintptr_t)p + 127) & ~127ul), p += (n), p - (n))
    one = NEXT(h[13]); for (uint32_t k = 0; k < h[1] + (h[4] != 0); k++) for (int q = 0; q < 3; q++) ex[k][q] = NEXT(h[(k < h[1] ? 14 : 17) + q]);
    struct sc3_moea_size z = { h[0], h[1], D, h[3], h[4], {0} }; memcpy(z.mode, h + 6, 28); J.z = z; const int why = sc3_moea_plan(&z, VTCM, &J.m); if (why) { printf("refused %d\n%s\n", why, REFUSE == why ? "PASS" : "FAIL"); return 0; } if (REFUSE) { printf("FAIL not refused\n"); return 1; }
    { struct sc3_moea_map m; struct sc3_moea_size b; /* sizes the block must turn down */
#define NO(field, val, code) do { b = z; b.field = (val); if (sc3_moea_plan(&b, VTCM, &m) != (code)) { printf("FAIL plan %s\n", #field); bad++; } } while (0)
      NO(n_experts, 0, 1); NO(n_experts, 513, 1); NO(topk, 0, 2); NO(topk, 33, 2); NO(D, 2000, 3); NO(D, 4352, 3); NO(FF, 384, 4); NO(SH, 100, 5); NO(mode[1], 701, 6); NO(mode[3], 999, 6); NO(mode[0], 999, 7); b = z; b.n_experts = 64; b.topk = 32; b.D = b.FF = 4096; b.SH = 0; b.mode[3] = 700; if (sc3_moea_plan(&b, VTCM, &m) != 8) { printf("FAIL plan too big\n"); bad++; } if (sc3_moea_plan(&z, 0x100000u, &m) == 0) { printf("FAIL plan fits 1 MiB\n"); bad++; } }
    memset(vt + VTCM, 0x5A, 256); J.vtcm = vt; J.x = x; J.logits = lg; J.out = mo; J.gate_vec = h[5] ? gv : NULL; J.router = (uintptr_t)one; J.sh_gate = (uintptr_t)ex[h[1]][0]; J.sh_up = (uintptr_t)ex[h[1]][1]; J.sh_down = (uintptr_t)ex[h[1]][2];
    const int rc = block(h, 0); const double a = rel(ref, D), b = rel(exact, D); memcpy(sv, mo, D * 4); const int rc2 = block(h, 1);
    printf("rc %d/%d error vs reference %.2e, vs exact math %.2e, other thread order %s, slots %u x %u\n", rc, rc2, a, b, memcmp(sv, mo, D * 4) ? "DIFFERS" : "same", (unsigned)J.m.depth, (unsigned)J.m.slot); if (rc || rc2 || !(a < 3e-3) || memcmp(sv, mo, D * 4)) bad++;
    uint32_t junk; memset(&junk, 0xA5, 4); if (memcmp(mo + D, &junk, 4)) { printf("FAIL wrote past the result\n"); bad++; } for (int i = 0; i < 256; i++) if (vt[VTCM + i] != 0x5A) { printf("FAIL wrote past the map\n"); bad++; break; }
    x[D - 1] = NAN; const int n1 = block(h, 0); x[D - 1] = ((const float *)(kase + 256))[D - 1]; const int n2 = block(h, 0); if (n1 != -55 || n2 || memcmp(sv, mo, D * 4)) { printf("FAIL NaN rc %d, then %d\n", n1, n2); bad++; }
    printf("cycles router %llu stage %llu gate+up %llu swiglu %llu down %llu\n", cyc[17], cyc[18], cyc[19], cyc[20], cyc[21]); printf("%s\n", bad ? "FAIL" : "PASS"); return bad != 0; }
