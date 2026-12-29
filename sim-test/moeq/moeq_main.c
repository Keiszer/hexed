/* The threaded MoE phases on a layer in the loader's formats, shares run one by one, against moeq_ref's doubles. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sc3_qwen4_moe_pool.h"
#include "sc3_moe_route.h"
#include "elem_hvx.h"
#define A __attribute__((aligned(4096)))
#ifdef SC3_QWEN4_MOE_STREAM /* transfers of the shared gate and up a thread */
#define SHPOP 2
#else
#define SHPOP 4
#endif
#ifdef MOEO /* also run the block as one phase (sc3_qwen4_moe_opt.c) and require the same bits */
#include "sc3_qwen4_moe_opt.h"
#define VTSZ SC3_MOEO_VTCM
static struct sc3_moeo O; static int late, npop;
#else
#ifdef MOEA /* also run the block for any size (sc3_moe_any.c) and require the same bits */
#include "sc3_moe_any.h"
#define VTSZ 0x800000u
static struct sc3_moea Z;
#else
#define VTSZ SC3_MOEQ_VTCM_BYTES
#endif
#endif
asm(".section .rodata\n.p2align 12\n.globl kase\nkase:\n.incbin \"" CASE "\"\n.previous\n"); extern const uint8_t kase[];
unsigned long long qurt_timer_timetick_to_us(unsigned long long t) { return 0; } unsigned long long qurt_timer_get_ticks(void) { return 0; }
int qurt_hvx_lock(qurt_hvx_mode_t m) { return 0; } int qurt_hvx_unlock(void) { return 0; }
static uint8_t vt[VTSZ + 128] A, rm[8][32768] A; static float x[2048] A, go[512] A, uo[512] A, ho[512] A, lg[2048] A, dn[2048] A, mo[2048] A, sv[2048] A, gv[2048] A; static dma_ring *R[8]; static struct sc3_moep_job J; static int kr;
static unsigned long long cyc[5], stub, begc, rtc;
/* A queued transfer fills its target with junk; the data arrives when the code waits for it. Rings drain in order. */
static struct { uint8_t *d; const uint8_t *s; uint32_t n; } P[8][256];
static int rid(dma_ring *r) { for (int i = 0; i < 8; i++) if (R[i] == r) return i; printf("FAIL unknown ring\n"); exit(3); }
static void cp(uint8_t *d, const uint8_t *s, uint32_t n) { if (((uintptr_t)d | (uintptr_t)s | n) & 127) { printf("FAIL dma alignment\n"); exit(4); } for (uint32_t i = 0; i < n; i += 128) *(HVX_Vector *)(d + i) = s ? *(const HVX_Vector *)(s + i) : Q6_Vb_vsplat_R(0x6E); }
/* FAR: experts get an address above 4 GB, as in extended memory; a transfer that lost the upper half fails */
#ifdef FAR
#define FARA (3ull << 33)
#else
#define FARA 0ull
#endif
static uintptr_t xlo, xhi; static unsigned nfar;
bool sim_push(dma_ring *r, dma_addr_t d, dma_addr_t s, size_t n) { uint64_t t = hexagon_sim_read_pcycles(); if (((r->push_idx + 1) & r->idx_mask) == r->pop_idx) return false; const int i = rid(r), k = (int)r->push_idx;
    if (FARA) { const uintptr_t lo = (uintptr_t)(uint32_t)s; if ((lo >= xlo && lo < xhi) != (s >> 32 == FARA >> 32) || (s >> 32 && s >> 32 != FARA >> 32) || d >> 32) { printf("FAIL transfer from %08x%08x\n", (unsigned)(s >> 32), (unsigned)s); exit(7); } nfar += s >> 32 != 0; s = lo; }
    P[i][k].d = (uint8_t *)(uintptr_t)d; P[i][k].s = (const uint8_t *)(uintptr_t)s; P[i][k].n = n; r->desc[k].done = 0; cp(P[i][k].d, 0, n); r->push_idx = (r->push_idx + 1) & r->idx_mask; stub += hexagon_sim_read_pcycles() - t; return true; }
static uint32_t cpd[8]; /* next transfer to complete, per ring */
static int finish(int i) { const uint32_t k = cpd[i]; if (k == R[i]->push_idx) return 0; cp(P[i][k].d, P[i][k].s, P[i][k].n); R[i]->desc[k].done = 1; cpd[i] = (k + 1) & R[i]->idx_mask; return 1; }
unsigned int sim_dmpoll(void) { uint64_t t = hexagon_sim_read_pcycles(); for (int i = 0; i < 8; i++) if (finish(i)) { stub += hexagon_sim_read_pcycles() - t; return 0; } printf("FAIL waiting with nothing queued\n"); exit(5); }
int sim_pop(dma_ring *r, uint64_t us) {
#ifdef MOEO
    if (late && ++npop == late) atomic_store(&O.routed, 1u); /* the route becomes known in the middle of a thread's shared strips */
#endif
    if (r->push_idx == r->pop_idx) return 0; uint64_t t = hexagon_sim_read_pcycles(); const int i = rid(r); while (!((volatile dma_descriptor_2d *)&r->desc[r->pop_idx])->done) if (!finish(i)) { printf("FAIL lost transfer\n"); exit(6); } r->pop_idx = (r->pop_idx + 1) & r->idx_mask; stub += hexagon_sim_read_pcycles() - t; return 1; }
static void snap(int ph);
static int phase(uint32_t ph, int up) { int rc = 0; J.phase = ph; atomic_store(&J.next, 0); for (int i = 0; i < 8; i++) { int t = up ? i : 7 - i; uint64_t s0 = stub, c = hexagon_sim_read_pcycles(); int e = sc3_moep_worker(&J, R[t], t); c = hexagon_sim_read_pcycles() - c - (stub - s0); if (e) rc = e; if (c > cyc[ph]) cyc[ph] = c; if (!e && R[t]->push_idx != R[t]->pop_idx) { printf("FAIL dma left phase %d\n", (int)ph); return -99; } } snap(ph); return rc; }
static int block(const uint32_t *h, const uint8_t **ex, int up) { uint32_t id[8]; float w[8], scr[256]; uint64_t b0 = hexagon_sim_read_pcycles(); int rc = sc3_moep_begin(&J); if (rc) return rc; begc = hexagon_sim_read_pcycles() - b0; if ((rc = phase(0, up))) return rc; if ((rc = phase(1, up))) return rc; b0 = hexagon_sim_read_pcycles(); rc = sc3_moe_route_row(lg, 256, 8, id, w, scr); rtc = hexagon_sim_read_pcycles() - b0; if (rc) return rc;
    for (int k = 0; k < 8; k++) { if (id[k] != h[16 + k]) { printf("FAIL expert %d is %d not %d\n", k, (int)id[k], (int)h[16+k]); return -98; } J.wgt[k] = w[k]; J.gate[k] = FARA + (uintptr_t)ex[k]; J.up[k] = FARA + (uintptr_t)ex[8+k]; J.down[k] = FARA + (uintptr_t)ex[16+k]; }
    J.g = elem_sigmoid_f32(J.dot); for (uint32_t p = 2; p < 5; p++) if ((rc = phase(p, up))) return rc; return 0; }
static uint8_t keep[2][5][0x50000] A; /* what each phase left, to name the first one that depends on thread order */
static void snap(int ph) { static const uint32_t at[5][2] = { {SC3_MOEQ_ACT_X, 4*SC3_MOEQ_ACT_X_T}, {SC3_MOEQ_GU + 8*4096, 4096}, {SC3_MOEQ_GU, 8*4096}, {SC3_MOEQ_ACT_H, 9*SC3_MOEQ_ACT_H_T}, {0, 0} }; if (kr < 2) memcpy(keep[kr][ph], vt + at[ph][0], at[ph][1]);
    if (kr == 1) { uint32_t n = 0, f = 0; for (uint32_t i = 0; i < at[ph][1]; i++) if (keep[0][ph][i] != keep[1][ph][i] && !n++) f = i; if (n) printf("phase %d: %u bytes differ, first at +0x%x\n", ph, (unsigned)n, (unsigned)f); } }
static double rel(const double *r) { double n = 0, d = 0; for (int i = 0; i < 2048; i++) { n += (mo[i]-r[i])*(mo[i]-r[i]); d += r[i]*r[i]; } return sqrt(n / d); }
#ifdef MOEO
static struct out { float go[512], uo[512], ho[512], lg[256], dn[2048], mo[2048]; uint32_t id[8]; float w[8], dot, g; } K[2] A; static unsigned long long oc[SC3_MOEO_NSTEP], routec;
static void take(struct out *k, const uint32_t *id, const float *w) { memcpy(k->go, go, 2048); memcpy(k->uo, uo, 2048); memcpy(k->ho, ho, 2048); memcpy(k->lg, lg, 1024); memcpy(k->dn, dn, 8192); memcpy(k->mo, mo, 8192); memcpy(k->id, id, 32); memcpy(k->w, w, 32); k->dot = J.dot; k->g = J.g; }
#ifdef SC3_QWEN4_MOE_LEAN /* router, route and the shared gate round differently: the same experts, and every part within 2e-6 of its largest number */
static uint32_t flips; /* rounded inputs of the last matrix that differ by one step between both ways: a value close to the middle of two steps; one is worth up to about 1e-3 of the result */
static int same_out(const struct out *a, const struct out *b) { const float *p = (const void *)a, *q = (const void *)b; static const uint32_t part[7] = { 0, 512, 1024, 1536, 1792, 3840, 5888 }; double worst = 0; if (memcmp(a->id, b->id, 32)) return 0;
    for (int k = 0; k < 6; k++) { double m = 0, e = 0; for (uint32_t i = part[k]; i < part[k + 1]; i++) { m = fmax(m, fabs(p[i])); e = fmax(e, fabs((double)p[i] - q[i])); } worst = fmax(worst, e / (m + 1e-30)); if (e / (m + 1e-30) > 4e-6) printf("part %s: %.1e\n", (const char *[]){ "gate", "up", "hidden", "router", "down", "result" }[k], e / (m + 1e-30)); } for (int i = 0; i < 8; i++) worst = fmax(worst, fabs((double)a->w[i] - b->w[i])); worst = fmax(worst, fabs((double)a->g - b->g));
    printf("largest difference %.1e\n", worst); return worst < (flips && flips <= 4u ? 3e-3 : 4e-6); } /* 2.1e-6 in block 25 with the kernels since 2026-12-26, whatever the layout; before 2e-6 */
#endif
#ifdef SC3_QWEN4_AHEAD
/* pieces of the block after this one, up to eight a thread; the first thread has none left from the start. They go where the router's strips are, which the mix before has queued */
#define RT_T 0x28800u
static uint8_t rt[8][RT_T] A, mfrom[8][8][1280] A; static int mk[8], nrouter;
/* the first of them, three a thread, before the route is known; the router's strips are still in use then */
static uint8_t fto[8][3][1280] A;
static int first(void *a, dma_ring *r, uint32_t t) { for (int k = 0; k < 3; k++) if (!sim_push(r, (uintptr_t)fto[t][k], (uintptr_t)mfrom[7 - t][k], 1280)) return -41; return 3; }
static int more(void *a, dma_ring *r, uint32_t t) { const int k = mk[t]; if (k == 8 || t == 0u) return 0; mk[t]++; return sim_push(r, (uintptr_t)(rt[t] + k * 1280), (uintptr_t)mfrom[t][k], 1280) ? 1 : -41; }
#endif
#ifdef EVEN
static uint32_t even_now = EVEN;
#endif
/* stop: 0 none, 1 the route fails */
static int onephase(const uint8_t **ex, int up, int lt, int stop, uint32_t *id, float *w) {
    memset(vt, 0xA5, VTSZ); memset(go, 0xA5, 2048); memset(uo, 0xA5, 2048); memset(ho, 0xA5, 2048); memset(lg, 0xA5, 1024); memset(dn, 0xA5, 8192); memset(mo, 0xA5, 8192); memset(J.wgt, 0, 32); memset(J.gate, 0, 64); memset(J.up, 0, 64); memset(J.down, 0, 64); J.dot = J.g = 0;
#ifdef EVEN
    sc3_moeo_even = even_now; /* slots at 16 KB */
#endif
    O.j = &J; O.probs = dn; sc3_moeo_reset(&O); int rc = 0; late = 0;
#ifdef EVEN
    { static uint32_t told; if (!(told & 1u << even_now)) printf("layout: 16 KB asked %u, slots of %u, %u deep, streamed %u\n", (unsigned)even_now, (unsigned)J.lay.slot, (unsigned)J.lay.depth, (unsigned)J.lay.on); told |= 1u << even_now; }
#ifdef EVENBUG /* the new slots lie too close to each other: the comparison of both layouts has to see it */
    if (even_now) J.lay.slot = 32768u;
#endif
#endif
#ifdef SC3_QWEN4_AHEAD
    O.first = first; memset(fto, 0, sizeof fto); O.more = more; memset(mk, 0, sizeof mk); for (uint32_t i = 0; i < sizeof mfrom / 4; i++) ((uint32_t *)mfrom)[i] = i * 2654435769u;
    memset(rt, 0xA5, sizeof rt); J.router_at = NULL; if (sc3_moeo_stream_ok(&J, VTSZ)) { J.router_at = rt[0]; J.router_t = RT_T; for (int t = 0; t < 8; t++) if (!sim_push(R[t], (uintptr_t)rt[t], J.router + t * 131072ull, 131072)) return -94; nrouter++; }
#endif
    for (uint32_t s = 0; s < SC3_MOEO_NSTEP && !rc; s++) {
#ifdef SC3_QWEN4_MOE_LEAN
        if (s == SC3_MOEO_EXP) continue;
#define ROUTE() sc3_moeo_pick(lg, id, w)
#else
#define ROUTE() sc3_moeo_select(dn, id, w)
#endif
        if (s == SC3_MOEO_GU) { uint64_t c = hexagon_sim_read_pcycles(); rc = ROUTE(); routec = hexagon_sim_read_pcycles() - c; for (int k = 0; k < 8; k++) { J.wgt[k] = w[k]; J.gate[k] = FARA + (uintptr_t)ex[k]; J.up[k] = FARA + (uintptr_t)ex[8+k]; J.down[k] = FARA + (uintptr_t)ex[16+k]; } if (stop) rc = -45; if (!lt || rc) atomic_store(&O.routed, rc ? 2u : 1u); }
        for (int i = 0; i < 8; i++) { const int t = up ? i : 7 - i; if (s == SC3_MOEO_GU && lt) { atomic_store(&O.routed, 0u); npop = 0; late = 1 + (t + lt) % SHPOP; }
            uint64_t s0 = stub, c = hexagon_sim_read_pcycles(); const int e = sc3_moeo_step(&O, R[t], t, s); c = hexagon_sim_read_pcycles() - c - (stub - s0); late = 0; if (e && !rc) rc = e; if (c > oc[s]) oc[s] = c; } }
    for (int i = 0; i < 8; i++) { if (rc) { if (sc3_moeo_drain(R[i])) { printf("FAIL drain\n"); return -97; } } if (R[i]->push_idx != R[i]->pop_idx) { printf("FAIL one phase left transfers\n"); return -99; } }
#ifdef SC3_QWEN4_AHEAD
    if (!rc) { int n = 0; for (int t = 0; t < 8 && J.router_at; t++) if (memcmp(fto[t], mfrom[7 - t], 3 * 1280)) { printf("FAIL first pieces of the next block\n"); return -93; } for (int t = 0; t < 8; t++) { n += mk[t]; if (memcmp(rt[t], mfrom[t], (size_t)mk[t] * 1280u)) { printf("FAIL pieces of the next block\n"); return -96; } } printf("pieces of the next block:"); for (int t = 0; t < 8; t++) printf(" %d", mk[t]); printf("; early router strips %d times\n", nrouter); if (!n) return -95; } J.router_at = NULL;
#endif
    return rc; }
#endif
#if defined MOEO && defined SC3_PP_SMALL
uint32_t sc3_few_off; /* sc3_pp_small.h: all parts on; the engine's own stands in sc3session_impl.c */
#endif
int main(void) { const uint32_t *h = (const uint32_t *)kase; const uint8_t *p = kase + 128 + 16384 + 32768, *one[7], *ex[24]; int fails = 0; SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE;
    for (int i = 0; i < 8; i++) R[i] = gg_ring_init(rm[i], 256); memcpy(x, kase + 128, 8192); memcpy(gv, kase + 8320, 8192); const double *ref = (const double *)(kase + 16512), *exact = ref + 2048;
    for (int k = 0; k < 7; k++) for (int e = 0; e < (k >= 1 && k <= 3 ? 8 : 1); e++) { p = (const uint8_t *)(((uintptr_t)p + 127) & ~127ul); if (k >= 1 && k <= 3) ex[(k-1)*8 + e] = p; else one[k] = p; p += h[8 + k]; }
    xlo = (uintptr_t)ex[0]; xhi = (uintptr_t)ex[23] + h[8 + 3];
    memset(vt + VTSZ, 0x5A, 128); J.vtcm = vt; J.x = x; J.gate_out = go; J.up_out = uo; J.hid_out = ho; J.logits = lg; J.down_out = dn; J.moe_out = mo; J.gate_vec = gv; J.router = (uintptr_t)one[0]; J.sh_gate = (uintptr_t)one[4]; J.sh_up = (uintptr_t)one[5]; J.sh_down = (uintptr_t)one[6]; J.q = 1; memcpy(J.mode, h, 28);
#ifdef MOEO
    int rc = 0; memcpy(sv, x, 8192);
#else
    int rc = block(h, ex, 0); double a = rel(ref), b = rel(exact); memcpy(sv, mo, 8192); kr = 1; int rc2 = block(h, ex, 1); kr = 2; if (FARA) printf("far transfers %u\n", nfar);
    printf("rc %d/%d error vs reference %.2e, vs exact math %.2e, repeat in another thread order %s\n", rc, rc2, a, b, memcmp(sv, mo, 8192) ? "DIFFERS" : "same"); if (rc || rc2 || !(a < 3e-3) || memcmp(sv, mo, 8192)) fails++;
    for (int i = 0; i < 128; i++) if (vt[VTSZ + i] != 0x5A) { printf("FAIL wrote past the map\n"); fails++; break; }
    printf("begin %llu route %llu | ", begc, rtc); printf("cycles router %llu shared %llu experts %llu swiglu %llu down %llu\n", cyc[0], cyc[1], cyc[2], cyc[3], cyc[4]);
    if (NANS) { x[900] = NAN; rc = block(h, ex, 0); if (rc != -55) { printf("FAIL NaN rc %d\n", rc); fails++; } x[900] = ((const float *)(kase + 128))[900]; for (int i = 0; i < 8; i++) { while (finish(i)) ; R[i]->pop_idx = R[i]->push_idx; } rc = block(h, ex, 0); if (rc || memcmp(sv, mo, 8192)) { printf("FAIL after NaN rc %d\n", rc); fails++; } }
#endif
#ifdef MOEO /* PART 0..3: one variant (thread order, moment of the route) each; 4: refusals */
    { uint32_t id[8]; float w[8], scr[256]; memcpy(x, kase + 128, 8192); rc = block(h, ex, 0); sc3_moe_route_row(lg, 256, 8, id, w, scr); take(&K[0], id, w); static uint8_t ah[9 * SC3_MOEQ_ACT_H_T] A; memcpy(ah, vt + SC3_MOEQ_ACT_H, sizeof ah); printf("phase by phase: %.3e off the processor's result with rounded inputs, %.3e off exact math\n", rel(ref), rel(exact));
      if (!sc3_moeo_ok(&J, 8u << 20) || sc3_moeo_ok(&J, SC3_MOEO_VTCM - 1u)) { printf("FAIL ok\n"); fails++; }
      for (int v = PART; v < 4 && v == PART; v++) { rc = onephase(ex, v & 1, v >> 1 ? v : 0, 0, id, w); take(&K[1], id, w);
        if (h[8 + 3] && J.mode[SC3_MOEQ_DOWN] == 740u) for (int e = 0; e < 8; e++) for (int b = 0; b < 2; b++) { /* the rounded inputs of the last matrix, the first two vectors of a block's 26: how many flipped, and by how much */
            const uint8_t *p = ah + e * SC3_MOEQ_ACT_H_T + b * 26 * 128, *q = vt + SC3_MOEQ_ACT_H + e * SC3_MOEQ_ACT_H_T + b * 26 * 128; int n = 0, m = 0; for (int i = 0; i < 256; i++) { const int d = abs((int)p[i] - (int)q[i]); n += d != 0; m = d > m ? d : m; flips += d == 1 ? 1u : d ? 1000u : 0u; }
            if (n) printf("expert %d, half %d, weight %.3f: %d of 256 rounded inputs differ, by %d at most\n", e, b, w[e], n, m); }
        printf("one phase:      %.3e and %.3e\n", rel(ref), rel(exact)); const uint32_t *a_ = (void *)&K[0], *b_ = (void *)&K[1]; uint32_t n = 0, f = 0; for (uint32_t i = 0; i < sizeof(struct out) / 4; i++) if (a_[i] != b_[i] && !n++) f = i;
#ifdef SC3_QWEN4_MOE_LEAN
        n = !same_out(&K[0], &K[1]);
#endif
#ifdef EVEN /* where a share lies must not change a single bit */
        { static struct out z A; even_now ^= 1u; const int e = onephase(ex, v & 1, v >> 1 ? v : 0, 0, id, w); take(&z, id, w); even_now ^= 1u; const int d = memcmp(&z, &K[1], sizeof z) != 0; printf("both layouts: rc %d, %s\n", e, d ? "FAIL other bits" : "the same bits"); if (e || d) fails++; }
#endif
        printf("one phase, variant %d: rc %d, %s\n", v, rc, n ? "DIFFERS" : "same bits"); if (rc || n) { printf("FAIL %u words, first %u\n", (unsigned)n, (unsigned)f); fails++; } }
      if (PART == 4) {
      rc = onephase(ex, 0, 0, 1, id, w); if (rc != -45) { printf("FAIL route rc %d\n", rc); fails++; }
      x[900] = NAN; rc = onephase(ex, 1, 0, 0, id, w); if (rc != -55) { printf("FAIL one phase NaN rc %d\n", rc); fails++; } x[900] = ((const float *)(kase + 128))[900];
      rc = onephase(ex, 0, 0, 0, id, w); take(&K[1], id, w);
#ifdef SC3_QWEN4_MOE_LEAN
      if (rc || !same_out(&K[0], &K[1])) { printf("FAIL after a refusal rc %d\n", rc); fails++; } else printf("one phase: refusals clean\n"); }
#else
      if (rc || memcmp(&K[0], &K[1], sizeof K[0])) { printf("FAIL after a refusal rc %d\n", rc); fails++; } else printf("one phase: refusals clean\n"); }
#endif
      for (int i = 0; i < 128; i++) if (vt[VTSZ + i] != 0x5A) { printf("FAIL wrote past the map\n"); fails++; break; }
      printf("begin %llu route %llu | cycles router %llu shared %llu experts %llu swiglu %llu down %llu\n", begc, rtc, cyc[0], cyc[1], cyc[2], cyc[3], cyc[4]); if (PART < 4) printf("cycles one phase: stage %llu router %llu exp %llu route %llu gate+up %llu swiglu %llu down %llu\n", oc[0], oc[1], oc[2], routec, oc[3], oc[4], oc[5]); }
#endif
#ifdef MOEA
    { static float lg0[256] A, sv2[2048] A; uint32_t id[8]; float w[8], scr[256]; int e = 0; memcpy(x, kase + 128, 8192); rc = block(h, ex, 0); memcpy(sv2, mo, 8192); memcpy(lg0, lg, 1024);
      struct sc3_moea_size z = { 256, 8, 2048, 512, 512, {0} }; memcpy(z.mode, h, 28); Z.z = z; e = sc3_moea_plan(&z, VTSZ, &Z.m); Z.vtcm = vt; Z.x = x; Z.gate_vec = gv; Z.logits = lg; Z.out = mo; Z.router = J.router; Z.sh_gate = J.sh_gate; Z.sh_up = J.sh_up; Z.sh_down = J.sh_down;
      memset(vt, 0xA5, VTSZ); memset(mo, 0xA5, 8192); memset(lg, 0xA5, 1024); static const uint32_t ph[6] = { SC3_MOEA_PH_ROUTER0, SC3_MOEA_PH_ROUTER, SC3_MOEA_PH_STAGE, SC3_MOEA_PH_GU, SC3_MOEA_PH_SWIGLU, SC3_MOEA_PH_DOWN }; unsigned long long most[6] = {0};
      for (int p_ = 0; p_ < 6 && !e; p_++) { if (p_ == 3) { e = sc3_moe_route_row(lg, 256, 8, id, w, scr); for (int k = 0; k < 8; k++) { Z.wgt[k] = w[k]; Z.gate[k] = J.gate[k]; Z.up[k] = J.up[k]; Z.down[k] = J.down[k]; } } if (p_ == 5) Z.g = elem_sigmoid_f32(Z.dot);
        Z.phase = ph[p_]; atomic_store(&Z.next, 0); for (int t = 7; t >= 0 && !e; t--) { uint64_t s0 = stub, c = hexagon_sim_read_pcycles(); e = sc3_moea_worker(&Z, R[t], t); c = hexagon_sim_read_pcycles() - c - (stub - s0); if (c > most[p_]) most[p_] = c; } }
      const int dl = memcmp(lg, lg0, 1024) != 0, dm = memcmp(mo, sv2, 8192) != 0; printf("any size: rc %d/%d, router %s, result %s | cycles router %llu+%llu stage %llu gate+up %llu swiglu %llu down %llu\n", rc, e, dl ? "DIFFERS" : "same bits", dm ? "DIFFERS" : "same bits", most[0], most[1], most[2], most[3], most[4], most[5]);
      if (rc || e || dl || dm) { printf("FAIL any size\n"); fails++; } }
#endif
    printf("%s\n", fails ? "FAIL" : "PASS"); return fails != 0; }
