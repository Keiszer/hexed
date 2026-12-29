/* The MoE block for a few tokens (sc3_moe_few.h) against the one-token block, threads one after another: the same choices, weights and results, the latter rounded to 16 bits.
 * With the shared expert on the matrix unit (from three tokens on, unless OFF has 128) the results are compared with the exact ones instead. They are further off than the one-token block's (1.8e-2 to 2.9e-2 against 1.1e-2), as those of prompt batches are. ORDER: who has the next step then.
 * PART 0: threads 0..7, 1: threads 7..0, the route known before the shared shares; 2, 3: it becomes known in the middle of a thread's transfers; 4: refusals */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sc3_moe_few.h"
#include "sc3_moe_route.h"
#include "elem_hvx.h"
#define A __attribute__((aligned(4096)))
#define VTSZ (8u << 20)
#define VTBIG (9u << 20) /* only in the simulator: room for a map that is too large for the chip, to compare the closer one with (SC3_FEW_TIGHT) */
asm(".section .rodata\n.p2align 12\n.globl kase\nkase:\n.incbin \"" CASE "\"\n.previous\n"); extern const uint8_t kase[];
unsigned long long qurt_timer_timetick_to_us(unsigned long long t) { return 0; } unsigned long long qurt_timer_get_ticks(void) { return 0; }
int qurt_hvx_lock(qurt_hvx_mode_t m) { return 0; } int qurt_hvx_unlock(void) { return 0; }
static uint8_t vt[VTBIG + 128] A, rm[8][32768] A; static float x[8][2048] A, gv[2048] A, scr[4][2048] A; static __fp16 xh[8][2048] A, yh[8][2048 + 64] A, want[8][2048] A; static dma_ring *R[8]; static uint32_t M;
struct res { float lg[256], mo[2048]; uint32_t id[8]; float w[8]; } __attribute__((aligned(128))); static struct res one[8] A;
static struct sc3_moep_job J; static struct sc3_moeo O; static struct sc3_moef T; static unsigned long long stub, c1[SC3_MOEO_NSTEP], c2[SC3_MOEO_NSTEP]; static int late, npop; static unsigned long long nbytes;
static const uint32_t *h; static const uint8_t *ex[3][64], *sg[7]; static uint64_t room[3];
static struct { uint8_t *d; const uint8_t *s; uint32_t n; } P[8][256]; static uint32_t cpd[8];
static int rid(dma_ring *r) { for (int i = 0; i < 8; i++) if (R[i] == r) return i; printf("FAIL unknown ring\n"); exit(3); }
static void cp(uint8_t *d, const uint8_t *s, uint32_t n) { if (((uintptr_t)d | (uintptr_t)s | n) & 127) { printf("FAIL dma alignment\n"); exit(4); } for (uint32_t i = 0; i < n; i += 128) *(HVX_Vector *)(d + i) = s ? *(const HVX_Vector *)(s + i) : Q6_Vb_vsplat_R(0x5A); }
/* A queued transfer fills its target with junk; the data arrives when the code waits for it. */
bool sim_push(dma_ring *r, dma_addr_t d, dma_addr_t s, size_t n) { const uint64_t t = hexagon_sim_read_pcycles(); if (((r->push_idx + 1) & r->idx_mask) == r->pop_idx) return false; const int i = rid(r), k = (int)r->push_idx;
    if ((uintptr_t)d < (uintptr_t)vt || (uintptr_t)d + n > (uintptr_t)vt + T.vtcm_size) { printf("FAIL transfer outside the map\n"); exit(7); }
    P[i][k].d = (uint8_t *)(uintptr_t)d; P[i][k].s = (const uint8_t *)(uintptr_t)s; P[i][k].n = n; nbytes += n; r->desc[k].done = 0; cp(P[i][k].d, 0, n); r->push_idx = (r->push_idx + 1) & r->idx_mask; stub += hexagon_sim_read_pcycles() - t; return true; }
static int finish(int i) { const uint32_t k = cpd[i]; if (k == R[i]->push_idx) return 0; cp(P[i][k].d, P[i][k].s, P[i][k].n); R[i]->desc[k].done = 1; cpd[i] = (k + 1) & R[i]->idx_mask; return 1; }
unsigned int sim_dmpoll(void) { const uint64_t t = hexagon_sim_read_pcycles(); for (int i = 0; i < 8; i++) if (finish(i)) { stub += hexagon_sim_read_pcycles() - t; return 0; } printf("FAIL waiting with nothing queued\n"); exit(5); }
int sim_pop(dma_ring *r, uint64_t us) { if (late && ++npop == late) atomic_store(&T.sync.routed, 1u); if (r->push_idx == r->pop_idx) return 0; const uint64_t t = hexagon_sim_read_pcycles(); const int i = rid(r); while (!((volatile dma_descriptor_2d *)&r->desc[r->pop_idx])->done) if (!finish(i)) { printf("FAIL lost transfer\n"); exit(6); }
    r->pop_idx = (r->pop_idx + 1) & r->idx_mask; stub += hexagon_sim_read_pcycles() - t; return 1; }
static uint64_t at(int role, uint32_t e) { for (uint32_t i = 0; i < h[7]; i++) if (h[32 + i] == e) return (uintptr_t)ex[role][i]; printf("FAIL expert %u was not chosen by the reference\n", (unsigned)e); exit(8); }
#define TIMED(sum, call) { const uint64_t s0 = stub; uint64_t c = hexagon_sim_read_pcycles(); const int e_ = call; c = hexagon_sim_read_pcycles() - c - (stub - s0); if (e_ && !rc) rc = e_; if (c > most) most = c; } 
#ifdef SC3_PP_SMALL_SWITCH
uint32_t sc3_few_off = OFF;
#endif
/* The products in integers, 32 at a time, exact as long as nothing leaves the 16 bits, which is checked by the largest size. Rows without a token come out as junk */
static int turn = -1; static int32_t peak; static uint32_t products;
void hmx_int(uint8_t *out, const uint8_t *act, const uint8_t *w, const uint8_t *bank, uint32_t mt, uint32_t nt, uint32_t kt) { const unsigned long long t0 = hexagon_sim_read_pcycles(); if (turn != 7 || mt != 1 || (((uintptr_t)act | (uintptr_t)w) & 4095) || ((uintptr_t)out & 2047) || ((uintptr_t)bank & 255)) { printf("FAIL a product by thread %d, or its places\n", turn); exit(13); } products += nt;
    for (uint32_t n = 0; n < nt; n++) { HVX_Vector *d = (HVX_Vector *)(out + n * 2048); for (int i = 0; i < 16; i++) d[i] = Q6_V_vsplat_R(0x7E7E7E7E); const uint8_t *v = w + n / 2 * kt * 2048 + n % 2 * 1024; const HVX_Vector *b = (const HVX_Vector *)(bank + n * 256); const uint32_t e = *(const uint32_t *)b; if (e != (kt == 64 ? 9u : 10u) << 10) { printf("FAIL bank\n"); exit(13); }
        for (uint32_t r = 0; r < M; r++) { const uint32_t *a = (const uint32_t *)(act + r * 64); HVX_Vector lo = Q6_V_vzero(), hi = lo; for (uint32_t k = 0; k < kt; k++) { const HVX_Vector *q = (const HVX_Vector *)(v + k * 2048); const uint32_t *f = a + k * 512; for (int c = 0; c < 8; c++) { lo = Q6_Vw_vrmpyacc_VwVubVb(lo, Q6_V_vsplat_R(f[c]), q[c]); hi = Q6_Vw_vrmpyacc_VwVubVb(hi, Q6_V_vsplat_R(f[c + 8]), q[c]); } }
            const HVX_Vector s = Q6_Vuw_vlsr_VuwR(Q6_Vw_vadd_VwVw(lo, Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(hi, b[1]), 8)), 24 - (e >> 10)), m = Q6_V_vsplat_R(0xFFFF); d[r / 2] = r & 1 ? Q6_V_vor_VV(Q6_V_vand_VV(d[r / 2], m), Q6_Vw_vasl_VwR(s, 16)) : Q6_V_vor_VV(Q6_V_vand_VV(d[r / 2], Q6_V_vnot_V(m)), Q6_V_vand_VV(s, m));
            int32_t q[32] __attribute__((aligned(128))); *(HVX_Vector *)q = s; for (int j = 0; j < 32; j++) { const int32_t z = q[j] > 32768 ? q[j] - 32768 : 32768 - q[j]; if (z > peak) peak = z; } } }
    stub += hexagon_sim_read_pcycles() - t0; }
void hmx_mul(uint8_t *out, const uint8_t *act, const uint8_t *w, const uint8_t *scl, uint32_t mt, uint32_t nt, uint32_t kt) { printf("FAIL not for here\n"); exit(15); }
static uint32_t rs = 1; static uint32_t rnd(void) { rs = rs * 1103515245u + 12345u; return rs >> 16; }
/* 0: in turns, 1: backwards, 2: at random, 3: thread 7 seldom, 4: thread 2 seldom, 5: runs of one thread, 6: thread 7 while it can go on */
static int pick(int q, uint32_t n, int last, int moved) { switch (q) { case 0: return n % 8; case 1: return 7 - n % 8; case 2: return rnd() % 8; case 3: return n % 50 == 49 ? 7 : rnd() % 7; case 4: { const int t = rnd() % 8; return t == 2 && rnd() % 40 ? 3 : t; } case 5: return moved && rnd() % 30 ? last : rnd() % 8; default: return moved && last == 7 ? 7 : last == 7 ? (int)(rnd() % 7) : 7; } }
/* a step piece by piece; when lt, the route is known only after some of them. The cycles of the busiest thread */
static int pieces(uint32_t s, int q, int lt, uint64_t *most) { uint64_t cy[8] = { 0 }; uint32_t done = 0, idle = 0; int last = 0, moved = 0; const uint32_t when = lt ? 5 + lt * 7 : 0; if (when && s == SC3_MOEO_GU) atomic_store(&T.sync.routed, 0u);
    for (uint32_t n = 0; done != 255u; n++) { if (when && n == when && s == SC3_MOEO_GU) atomic_store(&T.sync.routed, 1u); const int t = pick(q, n, last, moved); last = t; moved = 0; if (done >> t & 1) continue; turn = t; const uint64_t s0 = stub, c = hexagon_sim_read_pcycles(); const int rc = sc3_moef_poll(&T, R[t], t, s); cy[t] += hexagon_sim_read_pcycles() - c - (stub - s0); turn = -1; if (rc < 0) return rc; if (rc == 2) done |= 1u << t; moved = rc == 1; idle = rc ? 0 : idle + 1; if (idle > 20000) { printf("FAIL no thread can go on in step %u\n", (unsigned)s); exit(14); } }
    for (int i = 0; i < 8; i++) if (cy[i] > *most) *most = cy[i]; printf("step %u, cycles by thread:", (unsigned)s); for (int i = 0; i < 8; i++) printf(" %llu", cy[i]); printf("\n"); return 0; }
static int rings(int rc) { for (int i = 0; i < 8; i++) { if (rc && sc3_moeo_drain(R[i])) { printf("FAIL drain\n"); exit(9); } if (R[i]->push_idx != R[i]->pop_idx) { printf("FAIL transfers left\n"); exit(10); } } return rc; }
static int run1(int t) { int rc = 0; struct res *r = &one[t]; J.x = x[t]; J.logits = r->lg; J.moe_out = r->mo; O.j = &J; O.probs = J.down_out; sc3_moeo_reset(&O);
    for (uint32_t s = 0; s < SC3_MOEO_NSTEP && !rc; s++) { uint64_t most = 0; if (s == SC3_MOEO_EXP) continue; if (s == SC3_MOEO_GU) { if ((rc = sc3_moeo_pick(r->lg, r->id, r->w))) break; for (int k = 0; k < 8; k++) { J.wgt[k] = r->w[k]; J.gate[k] = at(0, r->id[k]); J.up[k] = at(1, r->id[k]); J.down[k] = at(2, r->id[k]); } atomic_store(&O.routed, 1u); }
        for (int i = 0; i < 8; i++) TIMED(c1, sc3_moeo_step(&O, R[i], i, s)) c1[s] += most; } 
    for (int i = 0; i < 2048; i++) want[t][i] = (__fp16)r->mo[i]; return rings(rc); }
/* what the block loads for the mix behind it (sc3_moef.carry): set in main for a further run, which must give the same bytes and leave these in place */
static uint8_t next_[SC3_MOEF_CARRY_U * SC3_MOEF_UNIT_B] A; static int with; static __fp16 yb[8 * 2048] A;
/* the experts lie one after another in the engine; here only the chosen ones exist, so the case numbers them by place: base + e * stride needs e = place */
static int fewer(int down_order, int lt) { int rc = 0; memset(vt, 0xA5, T.vtcm_size); memset(yh, 0x7E, sizeof yh); T.M = M; T.carry = with ? (uintptr_t)next_ : 0; if (!sc3_moef_ok(&T)) { printf("FAIL ok\n"); exit(11); } sc3_moef_reset(&T);
    for (uint32_t s = 0; s < SC3_MOEO_NSTEP && !rc; s++) { uint64_t most = 0; if (s == SC3_MOEO_GU) { rc = sc3_moef_choose(&T); if (!rc) rc = sc3_moef_route(&T); if (rc) break;
            for (uint32_t i = 0; i < T.ne; i++) { uint32_t p = 0; while (p < h[7] && h[32 + p] != T.expert[i]) p++; if (p == h[7]) { printf("FAIL expert %u is not in the case\n", (unsigned)T.expert[i]); exit(12); } T.expert[i] = p; } atomic_store(&T.sync.routed, 1u); }
        if (T.unit && (s == SC3_MOEO_GU || s == SC3_MOEO_DOWN)) { rc = pieces(s, ORDER, lt, &most); c2[s] = most; continue; }
        for (int i = 0; i < 8; i++) { const int k = down_order ? 7 - i : i; if (s == SC3_MOEO_GU && lt) { atomic_store(&T.sync.routed, 0u); npop = 0; late = 1 + (k + lt) % 2; } TIMED(c2, sc3_moef_step(&T, R[k], k, s)) late = 0; } c2[s] = most; }
    return rings(rc); }
static const float *exact; static double off(const float *e, const __fp16 *y) { double a = 0, n = 0; for (int i = 0; i < 2048; i++) { const double d = y[i] - (double)e[i]; a += d * d; n += (double)e[i] * e[i]; } return __builtin_sqrt(a / n); }
#define LIMIT_ 0.035 /* what these products give in prompt batches (sim-test/ppmoe, INT=1): 2.5e-2 on layer 36, 3.1e-2 on layer 5; that test allows 5e-2. Most of it is the rounding of the weights to 8 bits an output */
static int near_(const char *what) { int bad = 0; double w1 = 0, w2 = 0; for (uint32_t t = 0; t < M; t++) { const double a = off(exact + t * 2048, want[t]), b = off(exact + t * 2048, T.y + t * 2048); if (a > w1) w1 = a; if (b > w2) w2 = b; const int c = memcmp(one[t].id, T.ids[t], 32) || memcmp(one[t].w, T.wgt[t], 32); if (c || !(b < LIMIT_)) { printf("FAIL %s token %u: choice %d, %.2e off, one token %.2e\n", what, (unsigned)t, c, b, a); bad = 1; } }
    printf("%s: off by %.2e at worst, one token at a time %.2e; %u products, largest %d of 32768\n", what, w2, w1, (unsigned)products, (int)peak); if (peak >= 32768 || !products) { printf("FAIL products\n"); bad = 1; } return bad; }
static int same(const char *what) { if (T.unit) return near_(what); int bad = 0; for (uint32_t t = 0; t < M; t++) { const int b = memcmp(one[t].id, T.ids[t], 32) != 0, c = memcmp(one[t].w, T.wgt[t], 32) != 0, d = memcmp(want[t], T.y + t * 2048, 4096) != 0; if (b | c | d) { double e = 0, n = 0; for (int i = 0; i < 2048; i++) { const double p = want[t][i], q = T.y[t * 2048 + i]; e += (p - q) * (p - q); n += p * p; } printf("FAIL %s token %u: choice %d weights %d result %d differ (%.1e)\n", what, (unsigned)t, b, c, d, __builtin_sqrt(e / n)); bad = 1; } } return bad; }
static __fp16 ya[8 * 2048 + 64] A, yc[8 * 2048] A;
static int guard_at(uint32_t at) { for (int i = 0; i < 128; i++) if (vt[at + i] != 0x5A) { printf("FAIL wrote past the map\n"); return 1; } return 0; }
static int guard(void) { return guard_at(VTSZ); }
/* The closer map (SC3_FEW_TIGHT): it runs in exactly the room it asks for; every byte as with today's map, for which there is room here only; and the same bytes for a token whichever others are with it: tokens first to first + n - 1 alone, which have today's map */
static int closer(void) { const uint32_t all = M; int bad = guard(); const uint32_t need = T.need; T.y = yc;
    T.vtcm_size = need; memset(vt + need, 0x5A, 128); int rc = fewer(PART & 1, PART >> 1 ? PART : 0); if (rc || !T.tight || T.need != need || memcmp(yc, ya, all * 4096) || guard_at(need)) { printf("FAIL in exactly its own room: rc %d, closer %u, results %s\n", rc, (unsigned)T.tight, memcmp(yc, ya, all * 4096) ? "differ" : "the same"); bad = 1; }
    T.vtcm_size = VTBIG; rc = fewer(PART & 1, PART >> 1 ? PART : 0); if (rc || T.tight || T.need <= VTSZ || memcmp(yc, ya, all * 4096)) { printf("FAIL today's map in more room: rc %d, closer %u, %u KB, results %s\n", rc, (unsigned)T.tight, (unsigned)(T.need >> 10), memcmp(yc, ya, all * 4096) ? "differ" : "the same"); bad = 1; }
    const uint32_t today = T.need; T.vtcm_size = VTSZ; memset(vt + VTSZ, 0x5A, 128); static const uint8_t part[4][2] = { { 0, 4 }, { 4, 4 }, { 5, 3 }, { 1, 7 } };
    for (int i = 0; i < 4; i++) { const uint32_t f = part[i][0]; M = part[i][1]; T.x = xh[f]; rc = fewer(PART & 1, 0); if (rc || T.tight || memcmp(yc, ya + f * 2048, M * 4096)) { printf("FAIL tokens %u to %u by themselves: rc %d, closer %u, results %s\n", (unsigned)f, (unsigned)(f + M - 1), rc, (unsigned)T.tight, memcmp(yc, ya + f * 2048, M * 4096) ? "differ" : "the same"); bad = 1; } }
    M = T.M = all; T.x = xh[0]; T.y = ya; if (!sc3_moef_ok(&T) || !T.tight) { printf("FAIL the closer map again\n"); bad = 1; } printf("closer map: %u KB, today's %u KB; %s\n", (unsigned)(need >> 10), (unsigned)(today >> 10), bad ? "FAILED" : "borders right; same bytes in exactly its own room, as today's map and as with other tokens beside them"); return bad; }
int main(void) { h = (const uint32_t *)kase; M = h[16]; int fails = 0, rc; SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; for (int i = 0; i < 8; i++) R[i] = gg_ring_init(rm[i], 256); memcpy(x, kase + 512, 65536); memcpy(gv, kase + 66048, 8192); for (int t = 0; t < 8; t++) for (int i = 0; i < 2048; i++) { xh[t][i] = (__fp16)x[t][i]; x[t][i] = xh[t][i]; }
    const uint8_t *p = kase + 74240; for (int k = 0; k < 7; k++) for (uint32_t e = 0; e < (k >= 1 && k <= 3 ? h[7] : 1); e++) { p = (const uint8_t *)(((uintptr_t)p + 127) & ~127ul); if (k >= 1 && k <= 3) ex[k - 1][e] = p; else sg[k] = p; p += h[8 + k]; } exact = (const float *)(((uintptr_t)p + 127) & ~127ul);
    memset(vt + VTSZ, 0x5A, 128); J.vtcm = vt; J.gate_out = scr[0]; J.up_out = scr[0] + 512; J.hid_out = scr[0] + 1024; J.down_out = scr[1]; J.gate_vec = gv; J.q = 1; J.router = (uintptr_t)sg[0]; J.sh_gate = (uintptr_t)sg[4]; J.sh_up = (uintptr_t)sg[5]; J.sh_down = (uintptr_t)sg[6]; memcpy(J.mode, h, 28);
    T.vtcm = vt; T.vtcm_size = VTSZ; T.n_exp = 256; T.gate_vec = gv; T.x = xh[0]; T.y = ya; T.router = J.router; T.sh[0] = J.sh_gate; T.sh[1] = J.sh_up; T.sh[2] = J.sh_down; memcpy(T.mode, h, 28); for (int k = 0; k < 3; k++) { T.base[k] = (uintptr_t)ex[k][0]; T.stride[k] = h[7] > 1 ? (uintptr_t)ex[k][1] - (uintptr_t)ex[k][0] : 0; }
    T.M = M; { struct sc3_moef z = T; const uint32_t was = sc3_few_off; sc3_few_off &= ~SC3_FEW_TIGHT; z.vtcm_size = VTBIG; if (!sc3_moef_ok(&z)) { printf("FAIL today's map with more room\n"); return 1; } const int over = z.need > VTSZ; z = T; if (sc3_moef_ok(&z) == over) { printf("FAIL without the bit\n"); return 1; } sc3_few_off = was;
        if (over && !(was & SC3_FEW_TIGHT)) { printf("closer map: not asked for, refused as today: %u KB\nPASS\n", (unsigned)(z.need >> 10)); return 0; } const uint32_t today = z.need; z = T; const int ok = sc3_moef_ok(&z);
        /* Asked for and today's map too large: the closer one is tried. It saves the room of gate's and up's results (but for the rounding of places to 64 KB) and may be too large, too: without the matrix unit in layers 3, 8, 9, 23, 26 and 33, by 40 KB. Then, and only then, the layer is refused */
        if ((int)z.tight != over || (over && z.need + M * 9u * 4096u > today + 65535u) || ok != (z.need <= VTSZ)) { printf("FAIL closer map: tried %u, taken %d, %u KB; today's %u KB, fits: %d\n", (unsigned)z.tight, ok, (unsigned)(z.need >> 10), (unsigned)(today >> 10), !over); return 1; }
        if (over) { const uint32_t need = z.need, size[4] = { today, today - 1u, need, need - 1u }; int got[4], bad = 0; /* the borders to the byte: today's map, the closer one, the closer one, neither */
            for (int i = 0; i < 4; i++) { z = T; z.vtcm_size = size[i]; const int e = sc3_moef_ok(&z); got[i] = !e ? 0 : z.tight ? 2 : 1; bad |= got[i] != (i == 0 ? 1 : i == 3 ? 0 : 2); }
            if (bad) { printf("FAIL borders: %d %d %d %d, not 1 2 2 0\n", got[0], got[1], got[2], got[3]); return 1; }
            if (!ok) { printf("closer map: borders right; too large as well, refused: %u KB, today's %u KB\nPASS\n", (unsigned)(need >> 10), (unsigned)(today >> 10)); return 0; } } }
    if (!sc3_moeo_ok(&J, VTSZ) || !sc3_moef_ok(&T)) { printf("FAIL ok: %u KB, slot %u shared %u %u x %u x %u h %u\n", (unsigned)(T.need >> 10), (unsigned)T.slot_b, (unsigned)T.sh_b, (unsigned)T.shd_b, (unsigned)T.nx, (unsigned)T.act_x_b, (unsigned)T.act_h_b); return 1; } { struct sc3_moef z = T; z.vtcm_size = T.need - 1u; const uint32_t was = sc3_few_off; if (!T.tight) sc3_few_off &= ~SC3_FEW_TIGHT; const int fits = sc3_moef_ok(&z); sc3_few_off = was; if (fits) { printf("FAIL too small a map accepted\n"); fails++; } z = T; z.M = 9; if (sc3_moef_ok(&z)) { printf("FAIL nine tokens accepted\n"); fails++; } z = T; z.mode[1] = 0; if (sc3_moef_ok(&z)) { printf("FAIL an unknown format was accepted\n"); fails++; } }
    unsigned long long b1, b2; for (uint32_t t = 0; t < M; t++) if ((rc = run1(t))) { printf("FAIL one token rc %d\n", rc); fails++; } b1 = nbytes;
#ifdef SC3_IQ3_SCALAR /* OFF with 33554432: single tokens and small batches again with the IQ3 kernels of sc3_iq3_scalar.inc; every byte as before */
    static __fp16 y0[8 * 2048] A; int iq3 = 0; if (OFF & SC3_FEW_IQ3S) { iq3 = 1; static struct res was[8]; static __fp16 w0[8][2048]; memcpy(was, one, sizeof was); memcpy(w0, want, sizeof w0); unsigned long long o1[2] = { c1[3], c1[5] }, o2[2]; memset(c1, 0, sizeof c1); sc3_qk_iq3s = 1u;
        for (uint32_t t = 0; t < M; t++) if ((rc = run1(t))) { printf("FAIL one token, scalar inputs: rc %d\n", rc); fails++; } if (memcmp(w0, want, M * 4096)) { printf("FAIL one token at a time: other results with scalar inputs\n"); fails++; }
        printf("scalar inputs, one token at a time, busiest thread: gate+up %llu -> %llu down %llu -> %llu\n", o1[0], (unsigned long long)c1[3], o1[1], (unsigned long long)c1[5]);
        sc3_qk_iq3s = 0u; if (!sc3_moef_ok(&T) || T.x3 || T.dn3) { printf("FAIL the map before\n"); fails++; } const uint32_t cu = T.carry_u, ti = T.tight, nd = T.need; if ((rc = fewer(0, 0))) { printf("FAIL few tokens, before: rc %d\n", rc); fails++; } memcpy(y0, ya, M * 4096); o2[0] = c2[3]; o2[1] = c2[5]; const unsigned long long st = c2[0] + c2[2]; sc3_qk_iq3s = 1u; if (!sc3_moef_ok(&T) || T.carry_u != cu || T.tight != ti) { printf("FAIL the map changed its way\n"); fails++; } printf("scalar inputs: second inputs %u, down's %u, map %u -> %u KB\n", (unsigned)T.x3, (unsigned)T.dn3, (unsigned)(nd >> 10), (unsigned)(T.need >> 10)); if ((rc = fewer(0, 0))) { printf("FAIL few tokens, scalar inputs: rc %d\n", rc); fails++; }
        printf("scalar inputs, %u tokens, busiest thread: gate+up %llu -> %llu down %llu -> %llu staging %llu -> %llu\n", (unsigned)M, o2[0], (unsigned long long)c2[3], o2[1], (unsigned long long)c2[5], st, (unsigned long long)(c2[0] + c2[2])); if (memcmp(y0, ya, M * 4096)) { printf("FAIL %u tokens: other results with scalar inputs\n", (unsigned)M); fails++; } }
#endif
    nbytes = 0; for (int i = 0; i < 64; i++) ((uint16_t *)ya)[M * 2048 + i] = 0x7E7E;
    if (PART < 4) { rc = fewer(PART & 1, PART >> 1 ? PART : 0); b2 = nbytes; if (rc) { printf("FAIL few tokens rc %d\n", rc); fails++; } fails += same("pass");
        { const uint32_t need = T.need; memcpy(yb, ya, M * 4096); for (uint32_t i = 0; i < sizeof next_ / 4; i++) ((uint32_t *)next_)[i] = i * 2654435761u; with = 1; rc = fewer(PART & 1, PART >> 1 ? PART : 0); with = 0;
          if (rc) { printf("FAIL with the next mix's weights: rc %d\n", rc); fails++; } if (memcmp(yb, ya, M * 4096)) { printf("FAIL other results with the next mix's weights\n"); fails++; } fails += same("with the next mix's weights");
          if (T.carry && memcmp(next_, vt + SC3_MOEF_CARRY_AT, T.carry_u * SC3_MOEF_UNIT_B)) { printf("FAIL the next mix's weights are not in place\n"); fails++; } printf("the next mix's weights: %s, %u units, map %u KB, without %u KB\n", T.carry ? "loaded" : "NO ROOM", (unsigned)T.carry_u, (unsigned)(T.need >> 10), (unsigned)(need >> 10)); }
        if (T.tight) fails += closer();
        unsigned long long s1 = 0, s2 = 0; for (int s = 0; s < SC3_MOEO_NSTEP; s++) { s1 += c1[s]; s2 += c2[s]; } printf("experts %u for %u, map %u KB | bytes %llu -> %llu | busiest thread, sum of steps %llu -> %llu | gate+up %llu -> %llu down %llu -> %llu stage %llu -> %llu router %llu -> %llu swiglu %llu -> %llu\n", (unsigned)T.ne, (unsigned)(8 * M), (unsigned)(T.need >> 10), b1, b2, s1, s2, c1[3], c2[3], c1[5], c2[5], c1[0], c2[0], c1[1], c2[1], c1[4], c2[4]); }
    else { for (uint32_t t = 0; t < M; t += M > 1 ? M - 1 : 1) { const __fp16 was = xh[t][900]; xh[t][900] = (__fp16)NAN; rc = fewer(t & 1, 0); if (rc != -55) { printf("FAIL NaN in token %u: rc %d\n", (unsigned)t, rc); fails++; } xh[t][900] = was; } rc = fewer(0, 0); if (rc) { printf("FAIL after a refusal rc %d\n", rc); fails++; } fails += same("after a refusal"); if (!fails) printf("refusals clean\n"); }
    for (int i = 0; i < 64; i++) if (((uint16_t *)ya)[M * 2048 + i] != 0x7E7E) { printf("FAIL wrote past the result\n"); fails++; break; }
#ifdef SC3_IQ3_SCALAR
    if (iq3 && PART < 4 && memcmp(y0, ya, M * 4096)) { printf("FAIL the last pass: other results with scalar inputs\n"); fails++; }
#endif
    fails += guard();
    printf("%s\n", fails ? "FAIL" : "PASS"); return fails != 0; }
