/* The two-token MoE block against the one-token one-phase block, threads one after another: same bits for logits, choices, weights and results.
 * PART 0: threads 0..7, 1: threads 7..0, the route known before the shared strips; 2, 3: it becomes known in the middle of a thread's transfers; 4: refusals */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sc3_moe_two.h"
#include "sc3_moe_route.h"
#include "elem_hvx.h"
#define A __attribute__((aligned(4096)))
#define VTSZ (SC3_MOEO_VTCM > SC3_MOE2_VTCM ? SC3_MOEO_VTCM : SC3_MOE2_VTCM)
asm(".section .rodata\n.p2align 12\n.globl kase\nkase:\n.incbin \"" CASE "\"\n.previous\n"); extern const uint8_t kase[];
unsigned long long qurt_timer_timetick_to_us(unsigned long long t) { return 0; } unsigned long long qurt_timer_get_ticks(void) { return 0; }
int qurt_hvx_lock(qurt_hvx_mode_t m) { return 0; } int qurt_hvx_unlock(void) { return 0; }
static uint8_t vt[VTSZ + 128] A, rm[8][32768] A; static float x[2][2048] A, gv[2048] A, scr[4][2048] A; static dma_ring *R[8];
struct res { float lg[256], mo[2048]; uint32_t id[8]; float w[8]; } __attribute__((aligned(128))); static struct res one[2] A, two[2] A; static float pr[2][256] A;
static struct sc3_moep_job J; static struct sc3_moeo O; static struct sc3_moe2 T; static unsigned long long stub, c1[SC3_MOEO_NSTEP], c2[SC3_MOEO_NSTEP]; static int late, npop, nbytes_on; static unsigned long long nbytes;
static const uint32_t *h; static const uint8_t *ex[3][16], *sg[7];
static struct { uint8_t *d; const uint8_t *s; uint32_t n; } P[8][256]; static uint32_t cpd[8];
static int rid(dma_ring *r) { for (int i = 0; i < 8; i++) if (R[i] == r) return i; printf("FAIL unknown ring\n"); exit(3); }
static void cp(uint8_t *d, const uint8_t *s, uint32_t n) { if (((uintptr_t)d | (uintptr_t)s | n) & 127) { printf("FAIL dma alignment\n"); exit(4); } for (uint32_t i = 0; i < n; i += 128) *(HVX_Vector *)(d + i) = s ? *(const HVX_Vector *)(s + i) : Q6_Vb_vsplat_R(0x5A); }
/* A queued transfer fills its target with junk; the data arrives when the code waits for it. */
bool sim_push(dma_ring *r, dma_addr_t d, dma_addr_t s, size_t n) { const uint64_t t = hexagon_sim_read_pcycles(); if (((r->push_idx + 1) & r->idx_mask) == r->pop_idx) return false; const int i = rid(r), k = (int)r->push_idx;
    if ((uintptr_t)d < (uintptr_t)vt || (uintptr_t)d + n > (uintptr_t)vt + VTSZ) { printf("FAIL transfer outside the map\n"); exit(7); }
    P[i][k].d = (uint8_t *)(uintptr_t)d; P[i][k].s = (const uint8_t *)(uintptr_t)s; P[i][k].n = n; nbytes += n; r->desc[k].done = 0; cp(P[i][k].d, 0, n); r->push_idx = (r->push_idx + 1) & r->idx_mask; stub += hexagon_sim_read_pcycles() - t; return true; }
static int finish(int i) { const uint32_t k = cpd[i]; if (k == R[i]->push_idx) return 0; cp(P[i][k].d, P[i][k].s, P[i][k].n); R[i]->desc[k].done = 1; cpd[i] = (k + 1) & R[i]->idx_mask; return 1; }
unsigned int sim_dmpoll(void) { const uint64_t t = hexagon_sim_read_pcycles(); for (int i = 0; i < 8; i++) if (finish(i)) { stub += hexagon_sim_read_pcycles() - t; return 0; } printf("FAIL waiting with nothing queued\n"); exit(5); }
int sim_pop(dma_ring *r, uint64_t us) { if (late && ++npop == late) atomic_store(&T.sync.routed, 1u); if (r->push_idx == r->pop_idx) return 0; const uint64_t t = hexagon_sim_read_pcycles(); const int i = rid(r); while (!((volatile dma_descriptor_2d *)&r->desc[r->pop_idx])->done) if (!finish(i)) { printf("FAIL lost transfer\n"); exit(6); }
    r->pop_idx = (r->pop_idx + 1) & r->idx_mask; stub += hexagon_sim_read_pcycles() - t; return 1; }
static uint64_t at(int role, uint32_t e) { for (uint32_t i = 0; i < h[7]; i++) if (h[16 + i] == e) return (uintptr_t)ex[role][i]; printf("FAIL expert %u was not chosen by the reference\n", (unsigned)e); exit(8); }
static int fill(void *c) { struct sc3_moe2 *o = c; for (uint32_t i = 0; i < o->ne; i++) { o->gate[i] = at(0, o->expert[i]); o->up[i] = at(1, o->expert[i]); o->down[i] = at(2, o->expert[i]); } return 0; }
#define TIMED(sum, call) { const uint64_t s0 = stub; uint64_t c = hexagon_sim_read_pcycles(); const int e_ = call; c = hexagon_sim_read_pcycles() - c - (stub - s0); if (e_ && !rc) rc = e_; if (c > most) most = c; } 
static int rings(int rc) { for (int i = 0; i < 8; i++) { if (rc && sc3_moeo_drain(R[i])) { printf("FAIL drain\n"); exit(9); } if (R[i]->push_idx != R[i]->pop_idx) { printf("FAIL transfers left\n"); exit(10); } } return rc; }
static int run1(int t) { int rc = 0; struct res *r = &one[t]; J.x = x[t]; J.logits = r->lg; J.moe_out = r->mo; O.j = &J; O.probs = J.down_out; sc3_moeo_reset(&O);
    for (uint32_t s = 0; s < SC3_MOEO_NSTEP && !rc; s++) { uint64_t most = 0; if (s == SC3_MOEO_GU) { sc3_moeo_select(O.probs, r->id, r->w); for (int k = 0; k < 8; k++) { J.wgt[k] = r->w[k]; J.gate[k] = at(0, r->id[k]); J.up[k] = at(1, r->id[k]); J.down[k] = at(2, r->id[k]); } atomic_store(&O.routed, 1u); }
        for (int i = 0; i < 8; i++) TIMED(c1, sc3_moeo_step(&O, R[i], i, s)) c1[s] += most; } return rings(rc); }
static int run2(int down_order, int lt) { int rc = 0; memset(vt, 0xA5, VTSZ); memset(two, 0xA5, sizeof two); for (int t = 0; t < 2; t++) { T.x[t] = x[t]; T.logits[t] = two[t].lg; T.probs[t] = pr[t]; T.out[t] = two[t].mo; } sc3_moe2_reset(&T);
    for (uint32_t s = 0; s < SC3_MOEO_NSTEP && !rc; s++) { uint64_t most = 0; if (s == SC3_MOEO_GU) { for (int t = 0; t < 2; t++) sc3_moeo_select(T.probs[t], T.ids[t], T.wgt[t]); rc = sc3_moe2_route(&T); atomic_store(&T.sync.routed, rc ? 2u : 1u); }
        for (int i = 0; i < 8; i++) { const int k = down_order ? 7 - i : i; if (s == SC3_MOEO_GU && lt && !rc) { atomic_store(&T.sync.routed, 0u); npop = 0; late = 1 + (k + lt) % 4; } TIMED(c2, sc3_moe2_step(&T, R[k], k, s)) late = 0; } c2[s] = most; }
    for (int t = 0; t < 2; t++) { memcpy(two[t].id, T.ids[t], 32); memcpy(two[t].w, T.wgt[t], 32); } return rings(rc); }
static int same(const char *what) { int bad = 0; for (int t = 0; t < 2; t++) { const int a = memcmp(one[t].lg, two[t].lg, 1024) != 0, b = memcmp(one[t].id, two[t].id, 32) != 0, c = memcmp(one[t].w, two[t].w, 32) != 0, d = memcmp(one[t].mo, two[t].mo, 8192) != 0; if (a | b | c | d) { printf("FAIL %s token %d: logits %d choice %d weights %d result %d differ\n", what, t, a, b, c, d); bad = 1; } } return bad; }
int main(void) { h = (const uint32_t *)kase; int fails = 0, rc; SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; for (int i = 0; i < 8; i++) R[i] = gg_ring_init(rm[i], 256); memcpy(x, kase + 256, 16384); memcpy(gv, kase + 16640, 8192);
    const uint8_t *p = kase + 24832; for (int k = 0; k < 7; k++) for (uint32_t e = 0; e < (k >= 1 && k <= 3 ? h[7] : 1); e++) { p = (const uint8_t *)(((uintptr_t)p + 127) & ~127ul); if (k >= 1 && k <= 3) ex[k - 1][e] = p; else sg[k] = p; p += h[8 + k]; }
    memset(vt + VTSZ, 0x5A, 128); J.vtcm = vt; J.gate_out = scr[0]; J.up_out = scr[0] + 512; J.hid_out = scr[0] + 1024; J.down_out = scr[1]; J.gate_vec = gv; J.q = 1; J.router = (uintptr_t)sg[0]; J.sh_gate = (uintptr_t)sg[4]; J.sh_up = (uintptr_t)sg[5]; J.sh_down = (uintptr_t)sg[6]; memcpy(J.mode, h, 28);
    T.vtcm = vt; T.gate_vec = gv; T.router = J.router; T.sh_gate = J.sh_gate; T.sh_up = J.sh_up; T.sh_down = J.sh_down; memcpy(T.mode, h, 28); T.sync.route = fill; T.sync.ctx = &T;
    if (!sc3_moeo_ok(&J, 8u << 20) || !sc3_moe2_ok(T.mode, 8u << 20) || sc3_moe2_ok(T.mode, SC3_MOE2_VTCM - 1u)) { printf("FAIL ok\n"); fails++; }
    { uint32_t m[7]; memcpy(m, h, 28); m[1] = 0; if (sc3_moe2_ok(m, 8u << 20)) { printf("FAIL an unknown format was accepted\n"); fails++; } }
    unsigned long long b1, b2; for (int t = 0; t < 2; t++) if ((rc = run1(t))) { printf("FAIL one token rc %d\n", rc); fails++; } b1 = nbytes; nbytes = 0;
    if (PART < 4) { rc = run2(PART & 1, PART >> 1 ? PART : 0); b2 = nbytes; if (rc) { printf("FAIL two tokens rc %d\n", rc); fails++; } fails += same("pass");
        unsigned long long s1 = 0, s2 = 0; for (int s = 0; s < SC3_MOEO_NSTEP; s++) { s1 += c1[s]; s2 += c2[s]; } printf("experts %u for 16 | bytes %llu -> %llu | busiest thread, sum of steps %llu -> %llu | gate+up %llu -> %llu down %llu -> %llu stage %llu -> %llu router %llu -> %llu swiglu %llu -> %llu\n", (unsigned)T.ne, b1, b2, s1, s2, c1[3], c2[3], c1[5], c2[5], c1[0], c2[0], c1[1], c2[1], c1[4], c2[4]); }
    else { for (int t = 0; t < 2; t++) { const float was = x[t][900]; x[t][900] = NAN; rc = run2(t, 0); if (rc != -55) { printf("FAIL NaN in token %d: rc %d\n", t, rc); fails++; } x[t][900] = was; } rc = run2(0, 0); if (rc) { printf("FAIL after a refusal rc %d\n", rc); fails++; } fails += same("after a refusal"); if (!fails) printf("refusals clean\n"); }
    for (int i = 0; i < 128; i++) if (vt[VTSZ + i] != 0x5A) { printf("FAIL wrote past the map\n"); fails++; break; }
    printf("%s\n", fails ? "FAIL" : "PASS"); return fails != 0; }
