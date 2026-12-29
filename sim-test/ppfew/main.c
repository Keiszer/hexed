/* A whole GDN layer for 1 to 8 tokens, eight threads by turns: the two big matrices by sc3_pp_mat_few.h against the way for whole batches. Every byte of all results must be the same. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stddef.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sc3_pp_gdn_layer.h"
#define A __attribute__((aligned(4096)))
asm(".section .rodata\n.p2align 12\n.globl kase\nkase:\n.incbin \"" CASE "\"\n.previous\n"); extern const uint8_t kase[];
unsigned long long qurt_timer_timetick_to_us(unsigned long long t) { return 0; } unsigned long long qurt_timer_get_ticks(void) { return 0; } int qurt_hvx_lock(qurt_hvx_mode_t m) { return 0; } int qurt_hvx_unlock(void) { return 0; }
static int flushes; int qurt_mem_cache_clean(qurt_addr_t a, qurt_size_t n, qurt_mem_cache_op_t o_, qurt_mem_cache_type_t t) { flushes++; return 0; }
uint32_t sc3_few_off;
#ifdef SC3_QWEN4_GDN_LAZY
#include "sc3_gdn_opt.h"
#if DRAFT /* a checked draft: its updates go to a list, those of the batch before (PAST tokens) are folded into the state, here by something cheap. sim-test/ppgdn/undo.sh has the real one */
static struct sc3_gdn_lazy past_, lists[2] __attribute__((aligned(128)));
void sc3_gdn_lazy_fold(HVX_Vector *M, struct sc3_gdn_lazy *z, uint32_t h, uint32_t n, const float *del, const float *k) { if (z != &past_ || n != PAST) { printf("FAIL the list\n"); exit(2); } float f = 1e-3f * (float)(h + 1u); uint32_t u; memcpy(&u, &f, 4); for (int i = 0; i < 512; i++) M[i] = Q6_Vsf_vadd_VsfVsf(M[i], Q6_V_vsplat_R(u)); }
#else
void sc3_gdn_lazy_fold(HVX_Vector *M, struct sc3_gdn_lazy *z, uint32_t h, uint32_t n, const float *del, const float *k) { printf("FAIL no layer here has a list\n"); exit(2); } /* postponed updates of the state: sim-test/ppgdn */
#endif
#endif
#define VT (8u << 20)
#define WORK (SC3_PPL_WORK(8) + 256)
#ifndef AHEAD
#define AHEAD 0
#endif
#define AT SC3_PPL_NEXT_AT
#define NB (SC3_PPL_NEXT_U * SC3_PPL_NEXT_B)
static uint8_t next_[NB] A; /* the first units of the next mix's matrix: every line another number */ static uint32_t ahead_moves;
#ifndef TOPS
#define TOPS 0
#endif
#if TOPS /* the largest weights kept from layer to layer, by the session's own code */
static uint8_t tops_mem[384 * 128] __attribute__((aligned(4096)));
#define memalign(a, n) ((n) == sizeof tops_mem ? tops_mem : NULL)
struct sc3_ctx { struct { uint8_t *at; uint64_t w; uint32_t gen, ok; } tops[2]; uint32_t tops_none, tops_used, arena_gen; }; static struct sc3_ctx ctx;
#include "sc3_pp_tops.inc"
static uint8_t in_[384 * 69632] A; static uint32_t in_n; /* the input matrix, which another model may replace */
#endif
static uint8_t vt[VT + 128] __attribute__((aligned(1 << 20))), rm[8][32768] A, work[2][WORK] A; static float ring[2][3 * 8192] A, state[2][32 * 128 * 128] A; static __fp16 x[8 * 2048] A, y[2][8 * 2048 + 64] A; static dma_ring *R[8]; static struct sc3_ppl o;
static struct { uint8_t *d; uint64_t s; uint32_t n, ss, ds, c, polls; } P[8][256]; static unsigned long long soft, cyc[2][SC3_PPL_N][2]; static uint32_t moves, most;
static int rid(dma_ring *r) { for (int i = 0; i < 8; i++) if (R[i] == r) return i; printf("FAIL unknown ring\n"); exit(3); }
static uint32_t rs = 1; static uint32_t rnd(void) { rs = rs * 1103515245u + 12345u; return rs >> 16; }
static void fill(void *d, int v, size_t n) { HVX_Vector *p = d; const HVX_Vector q = Q6_Vb_vsplat_R(v); for (size_t i = 0; i < n / 128; i++) p[i] = q; } static void copy(void *d, const void *s, size_t n) { HVX_Vector *p = d; const HVX_Vector *q = s; for (size_t i = 0; i < n / 128; i++) p[i] = q[i]; } /* the library's go by single bytes and words, and most of the time went there */
static int turn; /* whose step it is: only the owner of a ring may use it */
bool sim_push2(dma_ring *r, dma_addr_t d, dma_addr_t s, size_t n, size_t ss, size_t ds, size_t c) { const int i = rid(r), k = (int)r->push_idx; if (i != turn) { printf("FAIL thread %d uses ring %d\n", turn, i); exit(4); } if (((k + 1) & r->idx_mask) == r->pop_idx) return false;
    const uintptr_t v = (uintptr_t)vt, e = v + VT; const uintptr_t D = (uintptr_t)d, S = (uintptr_t)s; if (((D | S) & 127) || ((D >= v && D < e) == (S >= v && S < e)) || (D >= v && D < e && D + (c - 1) * ds + n > e)) { printf("FAIL transfer\n"); exit(7); }
    if (ss == n && ds == n) { n *= c; c = 1; } if (n & 127) { printf("FAIL a transfer's size\n"); exit(7); }
    P[i][k].d = (uint8_t *)D; P[i][k].s = s; P[i][k].n = n; P[i][k].ss = ss; P[i][k].ds = ds; P[i][k].c = c; P[i][k].polls = 0; if (S >= (uintptr_t)next_ && S < (uintptr_t)next_ + NB) { ahead_moves++; if (S - (uintptr_t)next_ != D - v - AT || (S - (uintptr_t)next_) / SC3_PPL_NEXT_B % 7u != (uint32_t)i || n * c != SC3_PPL_NEXT_B) { printf("FAIL a unit of the next mix: place or thread\n"); exit(7); } } for (size_t j = 0; j < c; j++) fill(P[i][k].d + j * ds, 0xFF, n); r->desc[k].done = 0; r->push_idx = (r->push_idx + 1) & r->idx_mask; moves++; const uint32_t q = (r->push_idx - r->pop_idx) & r->idx_mask; if (q > most) most = q; return true; }
bool sim_push(dma_ring *r, dma_addr_t d, dma_addr_t s, size_t n) { return sim_push2(r, d, s, n, n, n, 1); }
static void land(int i, int k) { if (P[i][k].c && P[i][k].s >= (uintptr_t)next_ && P[i][k].s < (uintptr_t)next_ + NB) for (uint32_t j = 0; j < P[i][k].n * P[i][k].c; j++) if (P[i][k].d[j] != 0xFF) { printf("FAIL something was written where a unit of the next mix lands\n"); exit(8); }
    ((dma_ring *)R[i])->desc[k].done = 1; for (uint32_t j = 0; j < P[i][k].c; j++) copy(P[i][k].d + j * P[i][k].ds, (const void *)(uintptr_t)(P[i][k].s + j * P[i][k].ss), P[i][k].n); P[i][k].c = 0; }
int sim_pop(dma_ring *r, uint64_t us) { const int i = rid(r), k = (int)r->pop_idx; if (r->push_idx == r->pop_idx) return 0; land(i, k); r->pop_idx = (r->pop_idx + 1) & r->idx_mask; return 1; }
int sim_pop_few(dma_ring *r) { if (r->push_idx == r->pop_idx) { printf("FAIL waiting with nothing queued\n"); exit(5); } if (turn == 7 && P[7][r->pop_idx].c && P[7][r->pop_idx].polls < LATE && o.few.th[7].begun == 2 && o.few.th[7].nload != o.few.th[7].ndec) { printf("FAIL the matrix unit's thread waits\n"); exit(5); } return sim_pop(r, 0) == 1 ? 0 : -41; }
unsigned int sim_dmpoll(void) { dma_ring *r = R[turn]; for (uint32_t k = r->pop_idx; k != r->push_idx; k = (k + 1) & r->idx_mask) if (!r->desc[k].done) { if (++P[turn][k].polls >= LATE) land(turn, k); break; } return 0; } /* the oldest that has not landed comes closer */
int sim_landed(dma_ring *r) { const int k = (int)r->pop_idx; if (r->push_idx == r->pop_idx) { printf("FAIL looks for nothing\n"); exit(5); } return r->desc[k].done; }
static uint32_t MM;
/* The state step is not what is tested here (sim-test/ppgdn/run.sh does that): its products are something cheap that depends on both factors, and stays finite */
void hmx_mul(uint8_t *out, const uint8_t *act, const uint8_t *w, const uint8_t *scl, uint32_t mt, uint32_t nt, uint32_t kt) { if (*(const uint32_t *)scl != 0x3C00u) { printf("FAIL scale\n"); exit(9); }
    for (uint32_t m = 0; m < mt; m++) for (uint32_t n = 0; n < nt; n++) for (uint32_t v = 0; v < 16; v++) { const HVX_Vector a = ((const HVX_Vector *)(act + m * kt * 2048))[v], b = ((const HVX_Vector *)(w + n * kt * 2048))[v], h = Q6_Vh_vsplat_R(0x3400); ((HVX_Vector *)(out + (m * nt + n) * 2048))[v] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(Q6_Vqf16_vmpy_VhfVhf(a, h), Q6_Vqf16_vmpy_VhfVhf(b, h))); } }
/* The products in integers, as ../hmx_int_soft.h but 32 at a time, which is exact as long as nothing leaves the 16 bits (that test counts it). Rows without a token come out as junk */
static uint32_t MM, k_; static uint32_t products; /* k_: the new way, whose places are on 64 KB */
void hmx_int(uint8_t *out, const uint8_t *act, const uint8_t *w, const uint8_t *bank, uint32_t mt, uint32_t nt, uint32_t kt) { const unsigned long long t0 = hexagon_sim_read_pcycles(); if (turn != 7 || mt != 1 || (((uintptr_t)act | (uintptr_t)w) & (k_ ? 65535 : 2047)) || ((uintptr_t)out & 2047) || ((uintptr_t)bank & 255)) { printf("FAIL a product by thread %d, or its places\n", turn); exit(6); } products++;
    for (uint32_t n = 0; n < nt; n++) { HVX_Vector *d = (HVX_Vector *)(out + n * 2048); for (int i = 0; i < 16; i++) d[i] = Q6_V_vsplat_R(0x7E7E7E7E); const uint8_t *v = w + n / 2 * kt * 2048 + n % 2 * 1024; const HVX_Vector *b = (const HVX_Vector *)(bank + n * 256); const uint32_t e = *(const uint32_t *)b; if (e != 9u << 10 && e != 8u << 10) { printf("FAIL bank\n"); exit(6); }
        for (uint32_t r = 0; r < MM; r++) { const uint32_t *a = (const uint32_t *)(act + r * 64); HVX_Vector lo = Q6_V_vzero(), hi = lo; for (uint32_t k = 0; k < kt; k++) { const HVX_Vector *q = (const HVX_Vector *)(v + k * 2048); const uint32_t *f = a + k * 512; for (int c = 0; c < 8; c++) { lo = Q6_Vw_vrmpyacc_VwVubVb(lo, Q6_V_vsplat_R(f[c]), q[c]); hi = Q6_Vw_vrmpyacc_VwVubVb(hi, Q6_V_vsplat_R(f[c + 8]), q[c]); } }
            const HVX_Vector s = Q6_Vuw_vlsr_VuwR(Q6_Vw_vadd_VwVw(lo, Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(hi, b[1]), 8)), 24 - (e >> 10)), m = Q6_V_vsplat_R(0xFFFF); d[r / 2] = r & 1 ? Q6_V_vor_VV(Q6_V_vand_VV(d[r / 2], m), Q6_Vw_vasl_VwR(s, 16)) : Q6_V_vor_VV(Q6_V_vand_VV(d[r / 2], Q6_V_vnot_V(m)), Q6_V_vand_VV(s, m)); } }
    soft += hexagon_sim_read_pcycles() - t0; }
/* who has the next step. 0: in order, 1: backwards, 2: at random, 3: the matrix unit's thread seldom, 4: thread 2 seldom, 5: runs of one thread, 6: only the matrix unit's thread while it can go on */
static int pick(int q, uint32_t n, int last, int moved) { switch (q) { case 0: return n % 8; case 1: return 7 - n % 8; case 2: return rnd() % 8; case 3: return n % 50 == 49 ? 7 : rnd() % 7; case 4: { const int t = rnd() % 8; return t == 2 && rnd() % 40 ? 3 : t; } case 5: return moved && rnd() % 30 ? last : rnd() % 8; default: return moved && last == 7 ? 7 : last == 7 ? (int)(rnd() % 7) : 7; } }
static uint32_t early_n, left_over; static int layer(int k, uint32_t M, int q) { /* k 0: the old way, 1: the new one. Eight threads until all have finished */
    const uint32_t *h = (const uint32_t *)kase; const uint8_t *p = kase + 128; MM = M; k_ = k && !(OFF & SC3_FEW_BA) && !OLD_IN; sc3_few_off = k ? OFF : OFF | SC3_FEW_MATRIX; memset(&o, 0, sizeof o); if (k && ((OFF) & SC3_FEW_QUICK)) memset((uint8_t *)&o + offsetof(struct sc3_ppl, u), 0xA5, sizeof o - offsetof(struct sc3_ppl, u)); /* what the engine does not clear then */ fill(vt, k ? 0xA5 : 0x7E, VT); memset(work[k], 0x7E, WORK); memset(y[k], 0x7E, sizeof y[k]); flushes = 0;
    o.vtcm = vt; o.vtcm_size = VT; o.M = M; o.x = x; o.y = y[k]; o.in_mode = h[0]; o.out_mode = h[1]; o.in_w = (uintptr_t)p;
#if TOPS
    o.in_w = (uintptr_t)in_;
#endif
    p += (384 * h[2] + 127) & ~127u; o.out_w = (uintptr_t)p; p += (64 * h[3] + 127) & ~127u; o.ba = (const uint16_t *)p; p += 262144; o.conv = (const float *)p; p += 131072; o.dt = (const float *)p; o.a = o.dt + 32; p += 256; o.norm = (const float *)p; p += 512;
    memcpy(ring[k], p, sizeof ring[k]); p += sizeof ring[k]; copy(state[k], p, sizeof state[k]); o.ring = ring[k]; o.state = state[k]; o.work = work[k]; o.eps = 1e-6f;
#if DRAFT
    memset(&lists[k], 0x5A, sizeof lists[k]); past_.n = PAST; o.past = &past_; o.next = &lists[k];
#endif
    o.carry = k && AHEAD ? (uintptr_t)next_ : 0u; ahead_moves = 0; const uint32_t want = k && AHEAD && !(OFF & SC3_FEW_MATRIX) && !OLD_OUT;
#if TOPS
    uint32_t tops_have = 0; if (k) { o.in_top = sc3_tops_of(&ctx, 1u, o.in_mode, o.in_w, &o.in_top_have); tops_have = o.in_top_have; if (!!o.in_top != (h[0] == 752u)) { printf("FAIL which formats are kept\n"); exit(1); } }
#endif
    int rc = sc3_ppl_reset(&o); if (rc) { printf("FAIL reset %d\n", rc); exit(1); } if (o.few_in != (k && !(OFF & (SC3_FEW_BA | SC3_FEW_MATRIX)) && !OLD_IN) || o.few_out != (k && !(OFF & SC3_FEW_MATRIX) && !OLD_OUT)) { printf("FAIL the wrong way: %u %u\n", o.few_in, o.few_out); exit(1); }
#if DRAFT
    if (o.early.on != (k && !(OFF & (SC3_FEW_MATRIX | SC3_FEW_OUT_EARLY)) && !OLD_OUT)) { printf("FAIL the early strips: %lu\n", o.early.on); exit(1); }
#else
    if (o.early.on) { printf("FAIL early strips without a draft\n"); exit(1); }
#endif
    if (want && !o.carry_on) { printf("FAIL nothing is loaded for the next mix\n"); exit(1); }
    uint32_t done = 0, idle = 0; int last = 7, moved = 0;
    for (uint32_t n = 0; done != 255u; n++) { const int t = pick(q, n, last, moved); if (done >> t & 1) { moved = 0; last = t; if (++idle > 100000) break; continue; } turn = last = t; const uint32_t ph = atomic_load(&o.phase); const unsigned long long a = hexagon_sim_read_pcycles(), s = soft; rc = sc3_ppl_poll(&o, R[t], t); if (rc == 1) { cyc[k][ph][t == 7] += hexagon_sim_read_pcycles() - a - (soft - s); } if (rc < 0) {
#if TOPS
        if (o.in_top) sc3_tops_done(&ctx, 1u, o.in_w, tops_have, 0u);
#endif
        return rc; } if (rc == 2) done |= 1u << t; moved = rc == 1; idle = rc ? 0 : idle + 1; if (idle > 100000) break; }
    if (done != 255u) { printf("FAIL no thread can go on\n"); exit(1); } if (want) { /* the next mix waits for them; how many are still on their way */
        if (ahead_moves != SC3_PPL_NEXT_U) { printf("FAIL %lu units of the next mix\n", ahead_moves); exit(1); }
        for (int i = 0; i < 8; i++) { uint32_t n = (R[i]->push_idx - R[i]->pop_idx) & R[i]->idx_mask; if (n != (i == 7 ? 0u : SC3_PPL_NEXT_U / 7u)) { printf("FAIL thread %d leaves %lu transfers\n", i, n); exit(1); } while (n--) { left_over += P[i][R[i]->pop_idx].c != 0; sim_pop(R[i], 0); } }
        if (memcmp(vt + AT, next_, NB)) { printf("FAIL the next mix finds something else\n"); exit(1); } }
    for (int i = 0; i < 8; i++) if (R[i]->push_idx != R[i]->pop_idx) { printf("FAIL transfers left\n"); exit(1); }
#if TOPS
    if (k && o.in_top) sc3_tops_done(&ctx, 1u, o.in_w, tops_have, o.few_in);
#endif
    if (k) early_n = atomic_load(&o.early.strip);
    return 0; }
static int fails; static void same(const char *n, const void *a, const void *b, size_t bytes, uint32_t M, int q) { const uint8_t *p = a, *r = b; if (!memcmp(a, b, bytes)) return; for (size_t i = 0; i < bytes; i++) if (p[i] != r[i]) { printf("FAIL %s, %u tokens, order %d: byte %lu is %02x, not %02x\n", n, M, q, (unsigned long)i, r[i], p[i]); fails++; return; } }
int main(void) { SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; for (int i = 0; i < 8; i++) R[i] = gg_ring_init(rm[i], 256); const uint32_t *h = (const uint32_t *)kase; const uint8_t *in = kase + 128 + ((384 * h[2] + 127) & ~127u) + ((64 * h[3] + 127) & ~127u) + 262144 + 131072 + 256 + 512 + sizeof ring[0] + sizeof state[0]; memcpy(x, in, sizeof x);
    static const int todo[][2] = { TODO }; for (uint32_t i = 0; i < NB / 4; i++) ((uint32_t *)next_)[i] = i * 2654435761u >> 1; 
#if TOPS
    /* first a check that is refused in the middle: its numbers must not count. Then all, once more after another model has come to the same place */
    in_n = h[2]; if (h[2] * 384u > sizeof in_) { printf("FAIL the matrix does not fit\n"); return 1; } copy(in_, kase + 128, 384u * in_n);
    { uint16_t *u = (uint16_t *)x; const uint16_t v = u[2048 + 77]; u[2048 + 77] = 0x7E00; const int rc = layer(1, 2, 2); u[2048 + 77] = v; if (rc != -55 || ctx.tops_used || ctx.tops[1].ok) { printf("FAIL a refused check: %d, %lu\n", rc, ctx.tops[1].ok); return 1; } for (int i = 0; i < 8; i++) { R[i]->pop_idx = R[i]->push_idx; } }
    for (int model = 0; model < 2; model++) { const uint32_t used0 = ctx.tops_used; if (model) { for (uint32_t s = 0; s < 384u; s++) copy(in_ + s * in_n, kase + 128 + (383u - s) * in_n, in_n); ctx.arena_gen++; }
#endif
    for (unsigned i = 0; i < sizeof todo / sizeof todo[0]; i++) { const uint32_t M = todo[i][0]; const int q = todo[i][1]; if (i == 0 || M != (uint32_t)todo[i - 1][0]) { rs = 1; const int rc = layer(0, M, 0); if (rc) { printf("FAIL the old way: %d\n", rc); return 1; } }
        rs = 77 + i; const int rc = layer(1, M, q), f0 = fails; if (rc) { printf("FAIL %u tokens, order %d: %d\n", M, q, rc); return 1; }
        { const size_t n = M, at = (size_t)((uint8_t *)o.bav - work[1]); same("q, k, v, z", work[0], work[1], n * 24576, M, q); same("beta and alpha", work[0] + at, work[1] + at, n * 128, M, q); const size_t b = (uint8_t *)o.beta - work[1], g = (uint8_t *)o.gated - work[1]; same("beta and decay", work[0] + b, work[1] + b, 8192, M, q); same("outputs of the state step", work[0] + g, work[1] + g, n * 8192, M, q); }
        same("history", ring[0], ring[1], sizeof ring[0], M, q); same("state", state[0], state[1], sizeof state[0], M, q);  same("results", y[0], y[1], sizeof y[0], M, q);
#if DRAFT
        same("the list", &lists[0], &lists[1], sizeof lists[0], M, q); if (o.early.on && early_n != 24u) { printf("FAIL %lu strips came early\n", early_n); fails++; }
#endif
        for (int j = 0; j < 128; j++) if (vt[VT + j]) { printf("FAIL wrote past VTCM\n"); fails++; break; }
        double sum = 0; for (uint32_t j = 0; j < M * 2048; j++) sum += (double)y[1][j] * y[1][j]; if (!(sum > 0 && sum < 1e12)) { printf("FAIL the results mean nothing\n"); fails++; } printf("%u tokens, order %d: %s\n", M, q, fails == f0 ? "same" : "DIFFERENT"); }
#if TOPS
        if (ctx.tops_used - used0 != (h[0] == 752u ? sizeof todo / sizeof todo[0] - 1u : 0u)) { printf("FAIL kept weights used %lu times\n", ctx.tops_used - used0); fails++; } }
#endif
    { uint16_t *u = (uint16_t *)x; const uint32_t M = 5; const uint16_t v = u[4 * 2048 + 77]; u[4 * 2048 + 77] = 0x7E00; const int rc = layer(1, M, 2); if (rc != -55 && !(OLD_IN)) { printf("FAIL a value that is no number: %d\n", rc); fails++; } const float *r0 = (const float *)(in - sizeof state[0] - sizeof ring[0]); if (memcmp(ring[1], r0, sizeof ring[1])) { printf("FAIL history changed by a refused batch\n"); fails++; } u[4 * 2048 + 77] = v; }
    if (AHEAD) printf("units still on their way at the end, all runs: %lu\n", left_over);
    printf("transfers at most %lu a ring; cycles of all threads, old and new: opening %llu %llu, input matrix %llu %llu, convolution phase %llu %llu, output matrix %llu %llu\n%s\n", most, cyc[0][0][0], cyc[1][0][0] + cyc[1][0][1], cyc[0][1][0], cyc[1][1][0] + cyc[1][1][1], cyc[0][2][0], cyc[1][2][0], cyc[0][4][0], cyc[1][4][0] + cyc[1][4][1], fails ? "FAIL" : "PASS"); return fails != 0; }
