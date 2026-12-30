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
static uint8_t vt[VTCM + 256] A, rm[8][32768] A; static float x[8192] A, lg[512 + 32] A, mo[8192 + 32] A, sv[8192] A, gv[8192] A; static dma_ring *R[8]; static struct sc3_moea J; static unsigned long long stub, moved, cyc[32];
static struct { uint8_t *d; const uint8_t *s; uint32_t n, rows, ds; } P[8][256]; /* rows of n bytes, close together where they come from, ds apart where they go */ static uint32_t grouped; static uint32_t cpd[8];
static int finish(int i);
static int rid(dma_ring *r) { for (int i = 0; i < 8; i++) if (R[i] == r) return i; printf("FAIL unknown ring\n"); exit(3); }
static void cp(uint8_t *d, const uint8_t *s, uint32_t n) { if (((uintptr_t)d & 127) || d < vt || d + n > vt + VTCM) { printf("FAIL transfer %p %u\n", d, (unsigned)n); exit(4); } for (uint32_t i = 0; i < n; i += 128) if (n - i >= 128) *(HVX_Vector *)(d + i) = s ? *(const HVX_UVector *)(s + i) : Q6_Vb_vsplat_R(0x6E); else for (uint32_t k = i; k < n; k++) d[k] = s ? s[k] : 0x6E; }
/* a queued transfer fills its target with junk; the data arrives when the code waits for it */
static bool put(dma_ring *r, dma_addr_t d, dma_addr_t s, uint32_t n, uint32_t rows, uint32_t ds) { uint64_t t = hexagon_sim_read_pcycles(); if (((r->push_idx + 1) & r->idx_mask) == r->pop_idx) return false; const int i = rid(r), k = (int)r->push_idx;
    P[i][k].d = (uint8_t *)(uintptr_t)d; P[i][k].s = (const uint8_t *)(uintptr_t)s; P[i][k].n = n; P[i][k].rows = rows; P[i][k].ds = ds; moved += (uint64_t)n * rows; r->desc[k].done = 0; for (uint32_t q = 0; q < rows; q++) cp(P[i][k].d + q * ds, 0, n); r->push_idx = (r->push_idx + 1) & r->idx_mask;
#ifdef EAGER
    finish(i);
#endif
    stub += hexagon_sim_read_pcycles() - t; return true; }
bool sim_push(dma_ring *r, dma_addr_t d, dma_addr_t s, size_t n) { return put(r, d, s, n, 1u, n); }
bool sim_push2d(dma_ring *r, dma_addr_t d, dma_addr_t s, size_t n, size_t ss, size_t ds, size_t rows) { if (ss != n || ds < n || rows < 2u || (n | ss | ds | rows) >> 16) { printf("FAIL transfer of rows\n"); exit(7); } grouped++; return put(r, d, s, n, rows, ds); }
static int finish(int i) { const uint32_t k = cpd[i]; if (k == R[i]->push_idx) return 0; for (uint32_t q = 0; q < P[i][k].rows; q++) cp(P[i][k].d + q * P[i][k].ds, P[i][k].s + q * P[i][k].n, P[i][k].n); R[i]->desc[k].done = 1; cpd[i] = (k + 1) & R[i]->idx_mask; return 1; }
unsigned int sim_dmpoll(void) { uint64_t t = hexagon_sim_read_pcycles(); for (int i = 0; i < 8; i++) if (finish(i)) { stub += hexagon_sim_read_pcycles() - t; return 0; } printf("FAIL waiting with nothing queued\n"); exit(5); }
int sim_pop(dma_ring *r, uint64_t us) { if (r->push_idx == r->pop_idx) return 0; uint64_t t = hexagon_sim_read_pcycles(); const int i = rid(r); while (!((volatile dma_descriptor_2d *)&r->desc[r->pop_idx])->done) if (!finish(i)) { printf("FAIL lost transfer\n"); exit(6); }
    r->pop_idx = (r->pop_idx + 1) & r->idx_mask; stub += hexagon_sim_read_pcycles() - t; return 1; }
static int phase(uint32_t ph, int up) { int rc = 0; J.phase = ph; atomic_store(&J.next, 0); for (int i = 0; i < 8; i++) { const int t = up ? i : 7 - i; const uint64_t s0 = stub, c0 = hexagon_sim_read_pcycles(); const int e = sc3_moea_worker(&J, R[t], t);
    const uint64_t c = hexagon_sim_read_pcycles() - c0 - (stub - s0); if (e && !rc) rc = e; if (c > cyc[ph]) cyc[ph] = c; }
    for (int i = 0; i < 8; i++) if (ph != SC3_MOEA_PH_ROUTER0 && R[i]->push_idx != R[i]->pop_idx) { printf("FAIL phase %u left transfers\n", (unsigned)ph); return -99; } return rc; }
static const uint8_t *one, *ex[33][3];
#ifdef SC3_STEPS /* SC3_MOEA_PH_ALL: eight threads that wait for each other. Eight stacks; whoever waits lets the next one go on (as sim-test/gdn-early) */
#include <setjmp.h>
static uint8_t costk[8][32768] A; static jmp_buf cj[8], mj; static int cur = -1, codone[8], corc[8]; static volatile int left_, t_, begun[8];
__attribute__((noinline)) void co_yield(void) { if (cur >= 0 && !setjmp(cj[cur])) longjmp(mj, 1); }
#ifdef BARE
#define BARE_FROM 1u /* no gates */
#else
#define BARE_FROM 0u
#endif
static struct sc3_mats T; static int mats; /* 1: the threads run sc3_mats_worker */
static __attribute__((noinline)) void co_entry(void) { const int t = cur; corc[t] = mats ? sc3_mats_worker(&T, R[t], t) : sc3_moea_worker(&J, R[t], t); codone[cur] = 1; longjmp(mj, 1); }
static int together(int up) { for (int i = 0; i < 8; i++) codone[i] = begun[i] = 0; static volatile int up_, k_; up_ = up;
    for (left_ = 8; left_;) for (k_ = 0; k_ < 8; k_++) { t_ = up_ ? k_ : 7 - k_; if (codone[t_]) continue; if (!setjmp(mj)) { cur = t_; if (begun[t_]) longjmp(cj[t_], 1); begun[t_] = 1; uint8_t *sp = costk[t_] + sizeof costk[t_] - 256; asm volatile("{ r29 = %0; r30 = #0 }\n jumpr %1\n" :: "r"(sp), "r"(co_entry)); __builtin_unreachable(); } if (codone[t_]) left_--; }
    cur = -1; for (int i = 0; i < 8; i++) if (R[i]->push_idx != R[i]->pop_idx) { printf("FAIL in one go: transfers left\n"); return -99; } for (int i = 0; i < 8; i++) if (corc[i]) return corc[i]; return 0; }
static int fill = 0xA5; static int in_one(int up) { memset(vt, fill, VTCM); memset(mo, 0xA5, sizeof mo); sc3_moea_all(&J); return together(up); } /* after block(): experts and weights are chosen */
#endif
#ifdef SC3_STEPS
/* the choice of experts as the beginning of the same hand-off, inputs in halves which the threads widen, and rows of padding that nobody loads. After block(): J has the experts it must come to */
static float xw[8192] A, xr[8192] A, sc[SC3_MOEA_SCORES(1024u)] A, base[8192] A; static __fp16 xh[8192] A; static int picks, refuse;
static int pick(void *u) { const uint32_t *h = u; static uint32_t id[32]; static float w[32], s[512], scr[512]; picks++; if (refuse) return -97; memcpy(s, sc, h[0] * 4u); const int rc = sc3_moe_route_row(s, h[0], h[1], id, w, scr); if (rc) return rc;
    for (uint32_t k = 0; k < h[1]; k++) { if (id[k] != h[24 + k]) return -98; J.wgt[k] = w[k]; J.gate[k] = (uintptr_t)ex[k][0]; J.up[k] = (uintptr_t)ex[k][1]; J.down[k] = (uintptr_t)ex[k][2]; } return 0; }
static void forget(void) { memset(J.wgt, 0xEE, sizeof J.wgt); memset(J.gate, 0xEE, sizeof J.gate); memset(J.up, 0xEE, sizeof J.up); memset(J.down, 0xEE, sizeof J.down); memset(xw, 0xA5, sizeof xw); memset(xr, 0xA5, sizeof xr); memset(sc, 0xA5, sizeof sc); picks = 0; }
static int choice_test(const uint32_t *h) { static struct sc3_moea keep; static float two[8192] A, lone[512 + 32] A; int bad = 0, rc; const uint32_t D = h[2], n = h[0], mode = J.z.mode[SC3_MOEA_ROUTER]; memcpy(&keep, &J, sizeof J);
    if (h[56]) for (int up = 0; up < 2; up++) { fill = 0xFF; /* what nobody writes is not even a number */ unsigned long long m = moved; if ((rc = in_one(up)) != 0) bad++; const unsigned long long all = moved - m; memcpy(base, mo, D * 4); m = moved; J.own = h[56]; if ((rc = in_one(up)) != 0) bad++; J.own = 0; /* the same bytes, and less to load */
        const unsigned long long less = (unsigned long long)(h[3] - h[56]) / 32u * h[1] * (D / 32u) * (sc3_qk_tile_bytes(J.z.mode[SC3_MOEA_GATE]) + sc3_qk_tile_bytes(J.z.mode[SC3_MOEA_UP])); if (memcmp(base, mo, D * 4) || all - (moved - m) != less) { printf("FAIL padding: %s, %llu bytes less, not %llu\n", memcmp(base, mo, D * 4) ? "other numbers" : "same numbers", all - (moved - m), less); bad++; } fill = 0xA5; }
    for (uint32_t i = 0; i < D; i++) { xh[i] = (__fp16)x[i]; xw[i] = (float)xh[i]; } J.x = xw; if (in_one(0)) bad++; memcpy(base, mo, D * 4); J.xh = xh;
    for (int up = 0; up < 2; up++) { memset(xw, 0xA5, sizeof xw); if ((rc = in_one(up)) != 0 || memcmp(base, mo, D * 4)) { printf("FAIL x in halves: rc %d\n", rc); bad++; } }
    J.ch.w = J.router; J.ch.mode = mode; J.ch.n = n; J.ch.scores = sc; J.ch.u = (void *)(uintptr_t)h; const int p = sc3_moea_choice_plan(&J), may = n % 32u == 0u && mode != 701u && mode != 702u;
    if ((p == 0) != may) { printf("FAIL choice: plan %d for %u scores in mode %u\n", p, (unsigned)n, (unsigned)mode); bad++; }
    if (!p) { const uint32_t cut = J.ch.cut; { struct sc3_moea b;
#define NEVER(what) do { memcpy(&b, &J, sizeof b); what; if (sc3_moea_choice_plan(&b) != -77) { printf("FAIL choice: plan takes %s\n", #what); bad++; } } while (0)
          NEVER(b.ch.n = 0); NEVER(b.ch.n = 48); NEVER(b.ch.n = 2048); NEVER(b.ch.mode = 701); NEVER(b.ch.mode = 999); NEVER(b.m.slot_t = 4096); }
        { struct sc3_qk_job q; memset(&q, 0, sizeof q); q.vtcm = vt; q.w = J.router; q.x = xw; q.out = lone; q.mode = mode; q.R = n; q.K = D; for (int t = 0; t < 8; t++) if (sc3_qk_start(&q, R[t], t)) bad++; for (int t = 0; t < 8; t++) if (sc3_qk_finish(&q, R[t], t)) bad++; } /* its scores on their own */
        memcpy(sc, lone, n * 4u); if (pick((void *)(uintptr_t)h) || in_one(0)) { printf("FAIL choice: the expected result\n"); bad++; } memcpy(base, mo, D * 4); /* what comes of exactly these scores */
        J.ch.pick = pick; for (int own = 0; own < 2; own++) for (int up = 0; up < 2; up++) { forget(); J.ch.xh = own ? xh : NULL; J.ch.x = own ? xr : xw; rc = in_one(up); /* an input of its own, or the one the experts read */
            double a = 0, d = 0, e = 0, top = 0; for (uint32_t i = 0; i < D; i++) { a += (mo[i] - (double)base[i]) * (mo[i] - (double)base[i]); d += (double)base[i] * base[i]; } for (uint32_t i = 0; i < n; i++) { e = fmax(e, fabs(sc[i] - (double)lone[i])); top = fmax(top, fabs(lone[i])); }
            if (own || up) { if (memcmp(two, mo, D * 4)) { printf("FAIL choice: another thread order, other numbers\n"); bad++; } } else memcpy(two, mo, D * 4);
            if (rc || picks != 1 || !(cut > 1u ? sqrt(a / d) < 1e-5 : !a) || !(e <= (cut > 1u ? 2e-6 * top : 0))) { printf("FAIL choice: rc %d, chosen %d times, result off by %.1e, scores by %.1e of %.1e\n", rc, picks, sqrt(a / d), e, top); bad++; }
            if (!own && !up) printf("choice: %u scores, strips in %u pieces, scores off by %.1e, result by %.1e\n", (unsigned)n, (unsigned)cut, e / top, sqrt(a / d)); }
        for (int up = 0; up < 2; up++) { forget(); refuse = 1; rc = in_one(up); refuse = 0; if (rc != -97 || picks != 1) { printf("FAIL choice that fails: rc %d\n", rc); bad++; } forget(); ((uint16_t *)xh)[D - 3] = 0x7E00; rc = in_one(up); xh[D - 3] = (__fp16)x[D - 3]; if (rc != -55 || picks) { printf("FAIL choice, not finite: rc %d\n", rc); bad++; } } }
    memcpy(&J, &keep, sizeof J); return bad; }
#endif
#ifdef SC3_STEPS
/* sc3_mats: gates and ups of the first experts and the router's strips times x, against sc3_qk_start and _finish matrix by matrix: the same bytes */
static float my[SC3_MATS][SC3_MOEA_FFN + 64] A, want[SC3_MOEA_FFN + 64] A;
static int mats_test(const uint32_t *h) { int bad = 0; const uint32_t n = h[1] * 2u < SC3_MATS ? h[1] * 2u : SC3_MATS;
    for (int up = 0; up < 2; up++) { memset(&T, 0, sizeof T); memset(vt, 0xA5, VTCM); memset(my, 0xA5, sizeof my); T.vtcm = vt; T.x = x; T.K = h[2]; T.n = n;
        for (uint32_t i = 0; i < n; i++) { T.m[i].w = (uintptr_t)ex[i / 2u][i % 2u]; T.m[i].out = my[i]; T.m[i].mode = J.z.mode[SC3_MOEA_GATE + i % 2u]; T.m[i].R = i == 1u ? h[3] - 32u * (h[3] > 256u) : i == 2u ? 96u : h[3]; } /* uneven shares, and fewer strips than threads */
        const int p = sc3_mats_plan(&T, VTCM); if (p) { printf("FAIL mats: plan %d\n", p); return 1; } if (T.slot & 0x3FFFu || T.slot_t & 0x3FFFu) { printf("FAIL mats: slots not at 16 KB\n"); bad++; }
        mats = 1; const int rc = together(up); mats = 0; if (rc) { printf("FAIL mats: rc %d, order %d\n", rc, up); return 1; }
        for (uint32_t i = 0; i < n; i++) { struct sc3_qk_job q; memset(&q, 0, sizeof q); memset(want, 0xA5, sizeof want); q.vtcm = vt; q.w = T.m[i].w; q.x = x; q.out = want; q.mode = T.m[i].mode; q.R = T.m[i].R; q.K = T.K; int e = 0;
            for (int t = 0; t < 8; t++) e |= sc3_qk_start(&q, R[t], t); for (int t = 0; t < 8; t++) e |= sc3_qk_finish(&q, R[t], t);
            if (e || memcmp(want, my[i], sizeof want)) { printf("FAIL mats: matrix %u of %u, order %d, rc %d\n", (unsigned)i, (unsigned)n, up, e); bad++; } } }
    { struct sc3_mats b; memcpy(&b, &T, sizeof b);
#define NOT(what) do { memcpy(&b, &T, sizeof b); what; if (sc3_mats_plan(&b, VTCM) != -77) { printf("FAIL mats: plan takes %s\n", #what); bad++; } } while (0)
      NOT(b.n = 0); NOT(b.n = SC3_MATS + 1u); NOT(b.K = 2000); NOT(b.K = 8448); NOT(b.m[0].mode = 701); NOT(b.m[0].mode = 999); NOT(b.m[0].R = 33); if (sc3_mats_plan(&b, 0x40000u) == 0) { printf("FAIL mats: plan fits 256 KiB\n"); bad++; } }
    x[7] = INFINITY; if (sc3_mats_plan(&T, VTCM)) bad++; mats = 1; const int rc = together(0); mats = 0; x[7] = ((const float *)(kase + 256))[7];
    if (rc != -55) { printf("FAIL mats, not finite: rc %d\n", rc); bad++; }
    printf("mats %u: %s\n", (unsigned)n, bad ? "different" : "the same bytes"); return bad; }
#ifdef SC3_STEPS_AHEAD
/* sc3_mats_ahead: the job T in the upper half of the memory, whose first weights are queued before it begins, against the same job without that. What happens in between, by `how`:
 * 0 nothing; 1 a phase that takes out all that is in the queues, its own transfers too; 2 thread t has taken out t % 5; 3 only every second thread was asked, twice; 4 and 5 something else is still in thread 3's queue: -41. Everything is loaded once */
static float plain[SC3_MATS][SC3_MOEA_FFN + 64] A;
static int ahead_put(struct sc3_mats *o, const uint32_t *h, uint32_t n, float (*out)[SC3_MOEA_FFN + 64], uint32_t from, uint32_t to) { memset(o, 0xEE, sizeof *o); o->vtcm = vt + from; o->x = x; o->K = h[2]; o->n = n;
    for (uint32_t k = 0; k < n; k++) { const uint32_t i = k; o->m[k].w = (uintptr_t)ex[i / 2u][i % 2u]; o->m[k].out = out[i]; o->m[k].mode = J.z.mode[SC3_MOEA_GATE + i % 2u]; o->m[k].R = i == 1u ? h[3] - 32u * (h[3] > 256u) : i == 2u ? 96u : h[3]; }
    return sc3_mats_plan(o, to - from); }
static int run_one(int up) { mats = 1; const int rc = together(up); mats = 0; return rc; }
static int ahead_test(const uint32_t *h) { const uint32_t n = h[1] * 2u < SC3_MATS ? h[1] * 2u : SC3_MATS, half = VTCM / 2u; int bad = 0, p, did = 0; static uint8_t other[256] A;
    memset(plain, 0xA5, sizeof plain);
    if ((p = ahead_put(&T, h, n, plain, half, VTCM)) != 0) { printf("ahead: no room in half the memory\n"); return p == -77 ? 0 : 1; }
    unsigned long long m = moved; if (run_one(1)) return 1; const unsigned long long once = moved - m;
    for (int up = 0; up < 2; up++) for (int how = 0; how < 6; how++) { memset(vt, 0xA5, VTCM); memset(my, 0xA5, sizeof my); m = moved; unsigned extra = 0; int rc;
        if (ahead_put(&T, h, n, my, half, VTCM)) { bad++; continue; }
        for (int t = 0; t < 8; t++) if (how != 3 || t % 2) { sc3_mats_ahead(&T, R[t], t); if (how == 3) sc3_mats_ahead(&T, R[t], t); }
        for (int t = 0; t < 8; t++) { if (how == 1) { sim_push(R[t], (uintptr_t)vt + t * 256u, (uintptr_t)other, 256u); extra += 256u; while (sim_pop(R[t], 0) > 0) ; } if (how == 2) for (int k = 0; k < t % 5; k++) sim_pop(R[t], 0); }
        if (how == 5) while (sim_pop(R[3], 0) > 0) ; if (how == 4 || how == 5) sim_push(R[3], (uintptr_t)vt, (uintptr_t)other, 256u);
        rc = run_one(up); did++;
        if (how == 4 || how == 5) { if (rc != -41) { printf("FAIL ahead %d: rc %d, not -41\n", how, rc); bad++; } for (int t = 0; t < 8; t++) if (R[t]->push_idx != R[t]->pop_idx) { printf("FAIL ahead %d: transfers left\n", how); bad++; } continue; }
        if (rc || memcmp(my, plain, sizeof my) || moved - m != once + extra) { printf("FAIL ahead %d, order %d: rc %d, %s, %llu bytes, not %llu\n", how, up, rc, memcmp(my, plain, sizeof my) ? "other numbers" : "same numbers", moved - m, once + extra); bad++; } }
    printf("ahead, %d ways: %s\n", did, bad ? "different" : "the same bytes"); return bad; }
#endif
#endif
static int block(const uint32_t *h, int up) { uint32_t id[32]; float w[32], scr[512]; int rc; memset(vt, 0xA5, VTCM); memset(mo, 0xA5, sizeof mo); memset(lg, 0xA5, sizeof lg);
    if ((rc = phase(SC3_MOEA_PH_ROUTER0, up)) != 0) { phase(SC3_MOEA_PH_CANCEL, up); return rc; } if ((rc = phase(SC3_MOEA_PH_ROUTER, up)) != 0 || (rc = phase(SC3_MOEA_PH_STAGE, up)) != 0 || (rc = sc3_moe_route_row(lg, h[0], h[1], id, w, scr)) != 0) return rc;
    for (uint32_t k = 0; k < h[1]; k++) { if (id[k] != h[24 + k]) { printf("FAIL expert %u is %u not %u\n", (unsigned)k, (unsigned)id[k], (unsigned)h[24 + k]); return -98; } J.wgt[k] = w[k]; J.gate[k] = (uintptr_t)ex[k][0]; J.up[k] = (uintptr_t)ex[k][1]; J.down[k] = (uintptr_t)ex[k][2]; }
    if ((rc = phase(SC3_MOEA_PH_GU, up)) != 0 || (rc = phase(SC3_MOEA_PH_SWIGLU, up)) != 0) return rc; J.g = h[5] ? elem_sigmoid_f32(J.dot) : 1.0f; return phase(SC3_MOEA_PH_DOWN, up); }
static double rel(const double *r, uint32_t n) { double a = 0, d = 0; for (uint32_t i = 0; i < n; i++) { a += (mo[i]-r[i])*(mo[i]-r[i]); d += r[i]*r[i]; } return sqrt(a / d); }
int main(void) { const uint32_t *h = (const uint32_t *)kase; const uint32_t D = h[2]; const uint8_t *p = kase + 256; int bad = 0; SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE;
    for (int i = 0; i < 8; i++) R[i] = gg_ring_init(rm[i], 256); memcpy(x, p, D * 4); p += D * 4; memcpy(gv, p, D * 4); p += D * 4; const double *ref = (const double *)p, *exact = ref + D; p += D * 16;
#define NEXT(n) (p = (const uint8_t *)(((uintptr_t)p + 127) & ~127ul), p += (n), p - (n))
    one = NEXT(h[13]); for (uint32_t k = 0; k < h[1] + (h[4] != 0); k++) for (int q = 0; q < 3; q++) ex[k][q] = NEXT(h[(k < h[1] ? 14 : 17) + q]);
    struct sc3_moea_size z = { h[0], h[1], D, h[3], h[4], {0} }; memcpy(z.mode, h + 6, 28);
#ifdef BARE /* only ups: the gates are loaded nowhere */
    for (uint32_t k = 0; k < h[1]; k++) ex[k][0] = ex[k][1]; z.mode[SC3_MOEA_GATE] = z.mode[SC3_MOEA_UP]; J.bare = 1u; J.act = 3u;
#endif
    J.z = z;
#ifdef GELU
    J.act = 2;
#endif
    const int why = sc3_moea_plan(&z, VTCM, &J.m); if (why) { printf("refused %d\n%s\n", why, REFUSE == why ? "PASS" : "FAIL"); return 0; } if (REFUSE) { printf("FAIL not refused\n"); return 1; }
    { struct sc3_moea_map m; struct sc3_moea_size b; /* sizes the block must turn down */
#define NO(field, val, code) do { b = z; b.field = (val); if (sc3_moea_plan(&b, VTCM, &m) != (code)) { printf("FAIL plan %s\n", #field); bad++; } } while (0)
      NO(n_experts, 0, 1); NO(n_experts, 513, 1); NO(topk, 0, 2); NO(topk, 33, 2); NO(D, 2000, 3); NO(D, SC3_MOEA_STREAM + 256u, 3); NO(FF, 384, 4); NO(SH, 100, 5); NO(mode[1], 701, 6); NO(mode[3], 999, 6); NO(mode[0], 999, 7); b = z; b.n_experts = 64; b.topk = 32; b.D = b.FF = 4096; b.SH = 0; b.mode[3] = 700; if (sc3_moea_plan(&b, VTCM, &m) != 8) { printf("FAIL plan too big\n"); bad++; } if (sc3_moea_plan(&z, 0x100000u, &m) == 0) { printf("FAIL plan fits 1 MiB\n"); bad++; } }
    memset(vt + VTCM, 0x5A, 256); J.vtcm = vt; J.x = x; J.logits = lg; J.out = mo; J.gate_vec = h[5] ? gv : NULL; J.router = (uintptr_t)one; J.sh_gate = (uintptr_t)ex[h[1]][0]; J.sh_up = (uintptr_t)ex[h[1]][1]; J.sh_down = (uintptr_t)ex[h[1]][2];
#if defined SC3_STEPS_AHEAD && defined ONLY_MATS
    bad += mats_test(h) + ahead_test(h); printf("%s\n", bad ? "FAIL" : "PASS"); return bad != 0;
#endif
    const int rc = block(h, 0); const double a = rel(ref, D), b = rel(exact, D); memcpy(sv, mo, D * 4); const int rc2 = block(h, 1);
    printf("rc %d/%d error vs reference %.2e, vs exact math %.2e, other thread order %s, slots %u x %u\n", rc, rc2, a, b, memcmp(sv, mo, D * 4) ? "DIFFERS" : "same", (unsigned)J.m.depth, (unsigned)J.m.slot); if (rc || rc2 || !(a < 3e-3) || memcmp(sv, mo, D * 4)) bad++;
#ifdef SC3_STEPS
    if (!h[4]) for (int up = 0; up < 2; up++) { const int r1 = in_one(up); if (r1 || memcmp(sv, mo, D * 4)) { printf("FAIL in one go: rc %d, order %d\n", r1, up); bad++; } x[7] = INFINITY; const int r2 = in_one(up); x[7] = ((const float *)(kase + 256))[7]; if (r2 != -55) { printf("FAIL in one go, not finite: rc %d\n", r2); bad++; } }
    if (!h[4]) { /* strips that end inside a vector: several a transfer if a thread has two of one matrix, and never with single; the same result */
        const uint32_t K[3] = { D, D, h[3] }, S[3] = { h[3] / 32u, h[3] / 32u, D / 32u }; int may = 0; for (uint32_t i = BARE_FROM; i < 3u; i++) { const uint32_t b = K[i] / 32u * sc3_qk_tile_bytes(z.mode[1u + i]); may |= b % 128u && S[i] >= 16u && 2u * ((b + 127u) & ~127u) <= J.m.slot && b < 65409u; }
        grouped = 0; const int r1 = in_one(0); const int g1 = grouped != 0, d1 = memcmp(sv, mo, D * 4) != 0; J.single = 1u; grouped = 0; const int r2 = in_one(1); if (r1 || r2 || d1 || memcmp(sv, mo, D * 4) || g1 != may || grouped) { printf("FAIL short strips: rc %d %d, several a transfer %d, expected %d, with single %u\n", r1, r2, g1, may, (unsigned)grouped); bad++; } J.single = 0u; printf("short strips %s\n", may ? "together" : "none"); }
    if (!h[4]) bad += choice_test(h);
    if (!h[4]) bad += mats_test(h);
#ifdef SC3_STEPS_AHEAD
    if (!h[4]) bad += ahead_test(h);
#endif
#endif
    uint32_t junk; memset(&junk, 0xA5, 4); if (memcmp(mo + D, &junk, 4)) { printf("FAIL wrote past the result\n"); bad++; } for (int i = 0; i < 256; i++) if (vt[VTCM + i] != 0x5A) { printf("FAIL wrote past the map\n"); bad++; break; }
    x[D - 1] = NAN; const int n1 = block(h, 0); x[D - 1] = ((const float *)(kase + 256))[D - 1]; const int n2 = block(h, 0); if (n1 != -55 || n2 || memcmp(sv, mo, D * 4)) { printf("FAIL NaN rc %d, then %d\n", n1, n2); bad++; }
    printf("cycles router %llu stage %llu gate+up %llu swiglu %llu down %llu\n", cyc[17], cyc[18], cyc[19], cyc[20], cyc[21]); printf("%s\n", bad ? "FAIL" : "PASS"); return bad != 0; }
