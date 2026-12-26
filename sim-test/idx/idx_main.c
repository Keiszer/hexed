/* The indexer with direct transfers (sc3_qsa_opt_*) against the earlier one, step by step on made-up weights: stored keys,
 * pools and selection must have the same bits, and past 512 pools (or when asked for) the queries and scores too.
 * Threads run one after another; a transfer delivers junk first and the data only when waited for. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sc3_qwen4_indexer_hvx.h"
#define A __attribute__((aligned(4096)))
#define CAP 2064u
/* the earlier code, compiled without the switch */
int old_begin(const void *j); void old_proj(const void *j, uint32_t t, uint32_t n); int old_commit(void *j); int old_score(const void *j, uint32_t t, uint32_t n); int old_finish(const void *j);
uint16_t old_f16(float x); float old_f32(uint16_t h);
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
struct side { struct sc3_qsa_state st; uint16_t raw[CAP * 128], pools[CAP / 4 * 128]; uint32_t meta[CAP * 2], sel[2112]; float sc[CAP / 4], q[512]; }; static struct side o A, n A;
static uint32_t S = 12345; static uint32_t rnd(void) { S ^= S << 13; S ^= S >> 17; S ^= S << 5; return S; } static float u(float a) { return ((int32_t)rnd() / 2147483648.0f) * a; }
static struct sc3_qsa_job job(struct side *s, uint32_t pos, uint32_t rep) { return (struct sc3_qsa_job){ .wq = wq, .wk = wk, .q_norm = qn, .k_norm = kn, .x = x, .rope_tab = rope, .eps = 1e-6f, .pos = pos, .capacity = CAP, .replace = rep, .st = &s->st, .raw = s->raw, .pools = s->pools, .meta = s->meta, .sel = s->sel, .scores = s->sc, .q_out = s->q, .kproj = kp, .q_deal = qd, .vtcm = vt }; }
static unsigned long long c0, serial, wide; static void lap(unsigned long long *to) { const unsigned long long c = hexagon_sim_read_pcycles(); *to += c - c0; c0 = c; }
static int old_step(uint32_t pos, uint32_t rep) { struct sc3_qsa_job j = job(&o, pos, rep); serial = wide = 0; c0 = hexagon_sim_read_pcycles(); int rc = old_begin(&j); if (rc) return rc; lap(&serial);
    for (int t = 0; t < 8; t++) { c0 = hexagon_sim_read_pcycles(); unsigned long long d = 0; old_proj(&j, t, 8); lap(&d); if (d > wide) wide = d; } c0 = hexagon_sim_read_pcycles(); if ((rc = old_commit(&j)) != 0) return rc; lap(&serial);
    if (j.n_pools < 32) rc = old_score(&j, 0, 1); else { unsigned long long m = 0; for (int t = 0; t < 8; t++) { unsigned long long d = 0; c0 = hexagon_sim_read_pcycles(); rc |= old_score(&j, t, 8); lap(&d); if (d > m) m = d; } wide += m; } if (rc) return rc; c0 = hexagon_sim_read_pcycles(); rc = old_finish(&j); lap(&serial); return rc; }
static uint32_t keys_only;
static int new_step(uint32_t pos, uint32_t rep, uint32_t want) { struct sc3_qsa_job j = job(&n, pos, rep); serial = wide = 0; c0 = hexagon_sim_read_pcycles(); int rc = sc3_qsa_opt_start(&j, want); if (rc) return rc; keys_only = j.keys_only; lap(&serial);
    for (int t = 7; t >= 0; t--) { stub = 0; unsigned long long d = 0; c0 = hexagon_sim_read_pcycles(); const int e = sc3_qsa_opt_proj_worker(&j, R[t], t, 8); lap(&d); d -= stub; if (e) rc = e; if (d > wide) wide = d; if (R[t]->push_idx != R[t]->pop_idx) { printf("FAIL transfers left\n"); return -99; } } if (rc) return rc; c0 = hexagon_sim_read_pcycles();
    if ((rc = sc3_qsa_hvx_commit(&j)) != 0) return rc; lap(&serial); if (!j.keys_only) { for (int t = 0; t < 8; t++) rc |= sc3_qsa_hvx_score_worker(&j, t, 8); if (rc) return rc; } c0 = hexagon_sim_read_pcycles(); rc = sc3_qsa_opt_finish(&j); lap(&serial); return rc; }
static int bad; static void same(const char *what, uint32_t pos) { const uint32_t v = o.st.valid, f = v > 8 ? v - 8 : 0; const int full = !keys_only;
    if (memcmp(&o.st, &n.st, sizeof o.st) || memcmp(o.raw + f * 128u, n.raw + f * 128u, (v - f) * 256u) || memcmp(o.pools + f / 4 * 128u, n.pools + f / 4 * 128u, (v / 4 - f / 4) * 256u) || memcmp(o.meta + 2 * f, n.meta + 2 * f, (v - f) * 8u) || memcmp(o.sel, n.sel, o.st.sel_count * 4u) || (full && (memcmp(o.sc, n.sc, v / 4 * 4u) || memcmp(o.q, n.q, sizeof o.q)))) { printf("FAIL %s at %u: %u/%u selected\n", what, (unsigned)pos, (unsigned)o.st.sel_count, (unsigned)n.st.sel_count); bad++; } }
static void both(const char *what, uint32_t pos, uint32_t rep, uint32_t want, int only) { for (int i = 0; i < 2048; i++) x[i] = u(1.5f); const int a = old_step(pos, rep); const unsigned long long os = serial, ow = wide; const int b = new_step(pos, rep, want); if (a || b) { printf("FAIL %s at %u rc %d %d\n", what, (unsigned)pos, a, b); bad++; return; }
    if (only >= 0 && (int)keys_only != only) { printf("FAIL %s at %u: keys only %u\n", what, (unsigned)pos, (unsigned)keys_only); bad++; } same(what, pos); if (pos == 7 || pos == 1003 || pos == 2055) printf("cycles at %u: old %llu threads + %llu serial, new %llu + %llu\n", (unsigned)pos, ow, os, wide, serial); }
static void fill(uint32_t v) { memset(&o, 0, sizeof o); o.st.magic = SC3_QSA_STATE_MAGIC; o.st.version = 1; o.st.valid = v; o.st.pools = v / 4; o.st.sel_count = v; static uint16_t k[1024]; for (int i = 0; i < 1024; i++) k[i] = (uint16_t)(0x3000u + (rnd() & 0x8BFFu)); for (uint32_t i = 0; i < v; i++) memcpy(o.raw + i * 128, k + (rnd() % 896), 256); for (uint32_t i = 0; i < v / 4; i++) memcpy(o.pools + i * 128, k + (rnd() % 896), 256); for (uint32_t i = 0; i < v; i++) { o.meta[2*i] = o.meta[2*i+1] = i; o.sel[i] = i; } memcpy(&n, &o, sizeof n); }
int main(int ac, char **av) { const int part = ac > 1 ? atoi(av[1]) : 255; SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; for (int i = 0; i < 8; i++) R[i] = gg_ring_init(rm[i], 64);
    static uint16_t tb[8192]; for (int i = 0; i < 8192; i++) tb[i] = (uint16_t)(0x3C00u + (rnd() & 0x80FFu)); /* BF16, 0.008 to 0.03; every row starts elsewhere in the table */
    for (uint32_t i = 0; i < 640; i++) memcpy(i < 512 ? wq + i * 2048 : wk + (i - 512) * 2048, tb + i * 9 + (rnd() & 255), 4096); for (int i = 0; i < 128; i++) { qn[i] = 1 + u(.3f); kn[i] = 1 + u(.3f); }
    static float fr[32]; for (int i = 0; i < 32; i++) fr[i] = 1 / powf(10000.f, i / 32.f); for (uint32_t p = 0; p < 2060; p++) if (p < 12 || (p > 95 && p < 108) || (p > 999 && p < 1008) || p > 2039) for (int i = 0; i < 32; i++) { const float a = p * fr[i]; rope[p*64 + i] = cosf(a); rope[p*64 + 32 + i] = sinf(a); } memset(vt + SC3_QSA_OPT_VTCM, 0x5A, 256);
    if (part & 128) S = 987654321;
    if (part & 136) { static float in[128] A, m1[128] A; static uint16_t h1[128] A, r4[512] A; for (uint32_t k = 0; k < 512 && !bad; k++) { /* conversions: all exponents, ties, limits */
        for (int i = 0; i < 128; i++) { uint32_t b = rnd(); if (k & 1) b = (b & 0x807FFFFFu) | (uint32_t)(110 + b % 36) << 23; if (k & 2) b = (b & ~0x1FFFu) | (uint32_t)(i % 3 == 0 ? 0x1000 : i % 3 == 1 ? 0x0FFF : 0x1001); memcpy(&in[i], &b, 4); } if (!k) { static const uint32_t e[8] = { 0x477FEFFF, 0x477FF000, 0x47800000, 0x7F800000, 0x38800000, 0x387FFFFF, 0, 0x7F7FFFFF }; for (int i = 0; i < 16; i++) { uint32_t b = e[i & 7] | (i > 7 ? 0x80000000u : 0); memcpy(&in[i], &b, 4); } }
        sc3_qsa_opt_f32_to_f16(in, h1); for (int i = 0; i < 128; i++) if (h1[i] != old_f16(in[i])) { uint32_t b; memcpy(&b, &in[i], 4); if ((b & 0x7FFFFFFF) > 0x7F800000) continue; printf("FAIL to 16 bit: %08x gives %04x not %04x\n", (unsigned)b, h1[i], old_f16(in[i])); bad++; break; }
        if (k < 48) { for (int i = 0; i < 512; i++) { r4[i] = rnd(); if ((r4[i] & 0x7C00) == 0x7C00) r4[i] ^= 0x4000; } sc3_qsa_opt_mean4(r4, m1); for (int i = 0; i < 128; i++) { float t = 0; for (int m = 0; m < 4; m++) t += old_f32(r4[m*128 + i]); t *= 0.25f; if (memcmp(&t, &m1[i], 4)) { printf("FAIL mean %g not %g\n", m1[i], t); bad++; break; } } } } }
    if (part & 1) { fill(0); for (uint32_t p = 0; p < 5; p++) both("start", p, 0, 0, 1); }
    if (part & 16) { fill(5); for (uint32_t p = 5; p < 10; p++) both("start", p, 0, 0, 1); both("replace", 6, 1, 0, 1); both("after replace", 7, 0, 0, 1); both("asked for scores", 8, 0, 1, 0); both("after them", 9, 0, 0, 1); }
    if (part & 2) { fill(1003); both("middle", 1003, 0, 0, 1); both("middle", 1004, 0, 0, 1); }
    if (part & 4) { fill(2049); for (uint32_t p = 2049; p < 2053; p++) both("boundary", p, 0, 0, p < 2051); }
    if (part & 32) { fill(2053); for (uint32_t p = 2053; p < 2057; p++) both("past it", p, 0, 0, 0); }
    if (part & 64) { fill(2057); both("back below it", 100, 1, 0, 1); both("then on", 101, 0, 0, 1); o.st.sel_count = n.st.sel_count = 0; memset(o.sel, 0, sizeof o.sel); memset(n.sel, 0, sizeof n.sel); both("list lost", 102, 0, 0, 1); both("shorten", 101, 1, 0, 1); if (n.st.sel_count != 102) { printf("FAIL %u selected\n", (unsigned)n.st.sel_count); bad++; }
    memcpy(&o, &n, sizeof o); x[2047] = NAN; if (new_step(102, 0, 0) != -55 || memcmp(&o, &n, sizeof o)) { printf("FAIL bad input\n"); bad++; } x[2047] = 0; if (new_step(105, 0, 0) != -62) { printf("FAIL gap accepted\n"); bad++; }
    lose = npush + 5; if (new_step(102, 0, 0) != -41 || memcmp(&o, &n, sizeof o)) { printf("FAIL lost transfer\n"); bad++; } lose = -1; memcpy(&o, &n, sizeof o); both("after a lost transfer", 102, 0, 0, 1); }
    for (int i = 0; i < 256; i++) if (vt[SC3_QSA_OPT_VTCM + i] != 0x5A) { printf("FAIL wrote past the block\n"); bad++; break; } printf("%s\n", bad ? "FAIL" : "PASS"); return bad != 0; }
