/* DeltaProduct between its matrices as the engine runs it, in the simulator: sc3_pp_gdp.h and the state step, threads by turns, transfers that land late, the matrix unit's multiplication in software.
 * MM tokens, HH heads, CASE: the inputs of gdp_case.c; writes CASE.out */
#include <hexagon_protos.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include <stdio.h>
#include <string.h>
#include "sim_dma.h"
#include "sc3_pp_gdn_layer.h"
#include "sc3_pp_gdp.h"
#ifdef KEEP
#include "sc3_gdn_opt.h"
#endif
#define ORDER 3
unsigned long long qurt_timer_timetick_to_us(unsigned long long t) { return 0; } unsigned long long qurt_timer_get_ticks(void) { return 0; } int qurt_hvx_lock(qurt_hvx_mode_t m) { return 0; } int qurt_hvx_unlock(void) { return 0; } int qurt_mem_cache_clean(qurt_addr_t a, qurt_size_t n, qurt_mem_cache_op_t o_, qurt_mem_cache_type_t t) { return 0; }
static struct { uint8_t *d; const uint8_t *s; uint32_t row, ss, ds, n, wait, stuck; } fq[8][256]; static dma_ring rg[8]; static uint32_t moved_; static int cur; static unsigned long long moving; unsigned long long few_cyc;
void sim_dmpoll(void) { for (uint32_t k = rg[cur].pop_idx; k != rg[cur].push_idx; k = (k + 1) & 255) fq[cur][k].stuck = 0; }
bool sim_push2d_(dma_ring *r, dma_addr_t d, dma_addr_t s, size_t row, size_t ss, size_t ds, size_t n) { const int i = r - rg, k = r->push_idx; if (((k + 1) & 255) == r->pop_idx) return false; fq[i][k].d = (uint8_t *)(uintptr_t)d; fq[i][k].s = (const uint8_t *)(uintptr_t)s; fq[i][k].row = row; fq[i][k].ss = ss; fq[i][k].ds = ds; fq[i][k].n = n; fq[i][k].stuck = moved_ % 3 == 0 || (k != r->pop_idx && fq[i][(k - 1) & 255].stuck); fq[i][k].wait = 1 + (moved_++ * 7 + ORDER) % 6; for (size_t j = 0; j < n; j++) memset(fq[i][k].d + j * ds, 0x7F, row); r->push_idx = (k + 1) & 255; return true; }
bool sim_push2d(dma_ring *r, dma_addr_t d, dma_addr_t s, size_t row, size_t ss, size_t ds, size_t n) { const unsigned long long c = hexagon_sim_read_pcycles(); const bool k = sim_push2d_(r, d, s, row, ss, ds, n); moving += hexagon_sim_read_pcycles() - c; return k; }
int sim_landed(dma_ring *r, uint32_t k) { const int i = r - rg; if (!fq[i][k].wait) return 1; if (fq[i][k].stuck) return 0; if (--fq[i][k].wait) return 0; for (uint32_t j = 0; j < fq[i][k].n; j++) memcpy(fq[i][k].d + j * fq[i][k].ds, fq[i][k].s + j * fq[i][k].ss, fq[i][k].row); return 1; }
int sim_pop_(dma_ring *r, uint64_t us) { if (r->push_idx == r->pop_idx) return 0; while (!sim_landed(r, r->pop_idx)) sim_dmpoll(); r->pop_idx = (r->pop_idx + 1) & 255; return 1; }
int sim_pop(dma_ring *r, uint64_t us) { const unsigned long long c = hexagon_sim_read_pcycles(); const int k = sim_pop_(r, us); moving += hexagon_sim_read_pcycles() - c; return k; }
void hmx_mul(uint8_t *out, const uint8_t *act, const uint8_t *w, const uint8_t *scl, uint32_t mt, uint32_t nt, uint32_t kt) { if (*(const uint32_t *)scl != 0x3C00u) printf("FAIL scale\n");
    for (uint32_t m = 0; m < mt; m++) for (uint32_t r = 0; r < 32; r += 2) for (uint32_t n = 0; n < nt; n++) { HVX_Vector s[2] = { Q6_V_vzero(), Q6_V_vzero() };
        for (int o = 0; o < 2; o++) { const uint16_t *a = (const uint16_t *)(act + m * kt * 2048) + r / 2 * 64 + o; const HVX_Vector *v = (const HVX_Vector *)(w + n * kt * 2048); for (uint32_t k = 0; k < kt; k++) for (int c = 0; c < 16; c++) s[o] = Q6_Vsf_vdmpyacc_VsfVhfVhf(s[o], v[k * 16 + c], Q6_V_vsplat_R(a[k * 1024 + 4 * c] | (uint32_t)a[k * 1024 + 4 * c + 2] << 16)); }
        *(HVX_Vector *)(out + (m * nt + n) * 2048 + r * 64) = Q6_Vhf_vcvt_VsfVsf(s[0], s[1]); } }
#define A __attribute__((aligned(4096)))
#ifdef UPDATES /* a token */
#define R UPDATES
#else
#define R 3u
#endif
#if defined(SC3_PP_SMALL) && MM == 1 && !defined(KEEP) /* one token: its state step by blocks of rows */
#define ROWS 1
#include "sc3_pp_gdn_rows.h"
#endif
#define C SC3_PPDP_C(HH, R)
#define Y SC3_PPDP_ROW(HH)
#define NC ((MM * R + 31u) / 32u)
#define G (HH * 128u)
#define JUNK 0xA5
asm(".section .data\n.p2align 12\n.globl kase\nkase:\n.incbin \"" CASE "\"\n.previous\n"); extern uint8_t kase[];
static uint8_t vt[SC3_PPG_VTCM + 128] A; static __fp16 y[MM * R + 1][Y] A, s[MM + 1][HH * 64u] A, out[MM + 1][HH * 64u] A; static float bb[NC * 1024u] A, dd[NC * 1024u] A; static uint8_t near_[7 * SC3_PPG_NEAR_B] A; static struct sc3_ppdp o; static struct sc3_ppg g; static float dt[32] A, sa[32] A, *st_now;
static int phase(uint32_t what) { o.what = what; int rc = sc3_ppdp_reset(&o); if (rc) { printf("FAIL reset %d of %u\n", rc, (unsigned)what); return 1; } uint32_t done = 0; for (uint32_t t = 0; done != 127u; t = (t + 5u) % 7u) if (!(done >> t & 1u) && (rc = sc3_ppdp_poll(&o, t)) == 2) done |= 1u << t; return 0; }
static int state_step(void) { if (sc3_ppg_reset(&g, 8u << 20)) { printf("FAIL reset of the state step\n"); return 1; }
    uint32_t done = 0, idle = 0, k = ORDER; while (done != 255u) { int moved = 0; for (int i = 0; i < 8; i++) { const int t = (i * (ORDER | 1) + k) % 8; if (done >> t & 1) continue; cur = t; const int rc = sc3_ppg_poll(&g, rg + t, t); if (rc < 0) { printf("FAIL rc %d\n", rc); return 1; } if (rc == 2) done |= 1u << t; moved |= rc; } k += ORDER; idle = moved ? 0 : idle + 1; if (idle > 60) { printf("FAIL no thread can go on\n"); return 1; } }
    for (int i = 0; i < 8; i++) if (rg[i].push_idx != rg[i].pop_idx) { printf("FAIL transfers left\n"); return 1; } return 0; }
#ifdef ROWS
static struct sc3_dpb b_; static float st2[HH * 8192u] A, ds[1024] A; static __fp16 s2[HH * 64u] A;
static unsigned long long rows_c; /* without what stands for the transfers */
static int rows_step(float *state, const float *d, __fp16 *to) { b_ = (struct sc3_dpb){ .vtcm = vt, .n = R, .heads = HH, .vt = 2u, .state = state, .q = y[R - 1u], .k = y[0] + G, .v = y[0] + 2u * G, .qs = Y, .beta = bb, .d = d, .out = to };
    b_.n = 5u; int bad = sc3_dpb_reset(&b_, 8u << 20) != -77; b_.n = R; bad += sc3_dpb_reset(&b_, SC3_DPB_VTCM(HH, 2u) - 1u) != -77; b_.out++; bad += sc3_dpb_reset(&b_, 8u << 20) != -77; b_.out--; if (bad || sc3_dpb_reset(&b_, 8u << 20)) { printf("FAIL reset of the step by rows\n"); return 1; }
    uint32_t done = 0; for (uint32_t i = 0; done != 255u; i++) { const int t = (i * 5u + i / 8u) % 8u; if (done >> t & 1u) continue; cur = t; const unsigned long long c0 = hexagon_sim_read_pcycles(), m0 = moving; const int rc = sc3_dpb_poll(&b_, rg + t, t); rows_c += hexagon_sim_read_pcycles() - c0 - (moving - m0); if (rc < 0) { printf("FAIL rc %d\n", rc); return 1; } if (rc == 2) done |= 1u << t; }
    for (int i = 0; i < 8; i++) if (rg[i].push_idx != rg[i].pop_idx) { printf("FAIL transfers left\n"); return 1; } for (uint32_t i = SC3_DPB_VTCM(HH, 2u); i < sizeof vt; i++) if (vt[i] != JUNK) { printf("FAIL the step by rows wrote past its fast memory\n"); return 1; } return 0; }
static double apart(const float *a, const float *b, uint32_t n) { double e = 0, t = 0; for (uint32_t i = 0; i < n; i++) { e += ((double)a[i] - b[i]) * ((double)a[i] - b[i]); t += (double)b[i] * b[i]; } return e / (t + 1e-30); }
#endif
#ifdef KEEP /* checks of guesses, in the parts that sc3_steps_gdp makes of them: 5 tokens of which KEEP are the text's, 4 behind them of which K2 are, then the rest of 8 */
#define K2 (KEEP == 5 ? 2 : KEEP == 2 ? 4 : KEEP == 0 ? 3 : 0)
#define PER (8u / R)
static struct sc3_gdn_lazy L[2][4] A; static __fp16 kept[11 * C] A, xi[8 * C] A, zi[8 * HH * 64u] A, bi[8 * 128] A; static float be[1024] A, de[1024] A; static uint32_t waits, side;
static int layer(const __fp16 *x, const __fp16 *ba, const __fp16 *z, uint32_t from, uint32_t n, uint32_t stay, int check, uint32_t keep) {
    for (uint32_t t = 0; t < n; t++) { const uint32_t f = t < stay ? from + t : (from + 3u * t + 1u) % 8u; for (uint32_t i = 0; i < C; i++) xi[t * C + i] = t < stay ? x[f * C + i] : (__fp16)-x[f * C + i]; memcpy(bi + t * 128, ba + f * 128, 256); memcpy(zi + t * HH * 64u, z + f * HH * 64u, HH * 128u); }
    const uint32_t sd = waits ? side ^ 1u : 0u; struct sc3_gdn_lazy *next = L[sd], *past = L[sd ^ 1u]; memset(vt, JUNK, sizeof vt); o.M = n; o.x = xi; o.b = bi; o.al = bi + 96; o.z = zi; o.out = out[from]; o.hist = waits ? kept + keep * C : NULL; o.keep = check ? kept : NULL; if (phase(SC3_PPDP_ALONG)) return 1; memset(vt, JUNK, sizeof vt);
    for (uint32_t i = 0, at = 0; at < n; i++, at += PER) { const uint32_t m = (n - at < PER ? n - at : PER) * R; memset(&g, 0, sizeof g); memset(be, 0xFF, sizeof be); memset(de, 0xFF, sizeof de); for (uint32_t h = 0; h < HH; h++) for (uint32_t k = 0; k < m; k++) { be[h * 32u + k] = bb[h * 32u + at * R + k]; de[h * 32u + k] = dd[h * 32u + at * R + k]; }
        if (!i && keep) { g.past = past; for (uint32_t j = 0; j * PER < keep; j++, g.n_past++) sc3_gdn_lazy_take(past + j, (keep - j * PER < PER ? keep - j * PER : PER) * R); } else if (i && check) { g.past = next; g.n_past = i; g.hold = 1u; for (uint32_t j = 0; j < i; j++) sc3_gdn_lazy_take(next + j, PER * R); }
        g.next = check ? next + i : NULL; g.vtcm = vt; g.M = m; g.heads = HH; g.own = 1u; g.every = R; g.state = st_now; g.q = y[at * R]; g.k = g.q + G; g.v = g.q + 2u * G; g.qs = Y; g.near = near_; g.beta = be; g.d = de; g.eps = 1e-6f; g.out = s[at]; g.os = HH * 64u; if (state_step()) return 1; }
    memset(vt, JUNK, sizeof vt); side = sd; waits = check ? n : 0u; return phase(SC3_PPDP_FINISH); }
#endif
int main(void) { SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; uint8_t *p = kase; int bad = 0;
#define TAKE(type, name, bytes) type *name = (type *)p; p += ((bytes) + 127u) & ~127u;
    TAKE(__fp16, x, MM * C * 2u) TAKE(__fp16, ba, MM * 256u) TAKE(__fp16, z, MM * HH * 128u) TAKE(float, taps, C * 16u) TAKE(float, ring_, C * 12u) TAKE(float, a_, 128u) TAKE(float, d_, 128u) TAKE(float, nm, HH * 256u) TAKE(float, st_, HH * 32768u + 128u) static float st[HH * 8192u + 32u] A; memcpy(st, st_, sizeof st); /* what lies behind it must stay */ memcpy(sa, a_, 128); memcpy(dt, d_, 128);
    static __fp16 ring[3u * C + 64u] A; for (uint32_t i = 0; i < 3u * C; i++) ring[i] = (__fp16)ring_[i]; for (uint32_t i = 0; i < 64u; i++) ring[3u * C + i] = 7;
    for (int i = 0; i < 8; i++) rg[i].idx_mask = 255; memset(vt, JUNK, sizeof vt); memset(y, 0x7E, sizeof y); memset(s, 0x7E, sizeof s); memset(out, 0x7E, sizeof out); memset(bb, 0xFF, sizeof bb); memset(dd, 0xFF, sizeof dd);
    o = (struct sc3_ppdp){ .vtcm = vt, .M = MM, .H = HH, .r = R, .x = x, .xs = C, .y = y[0], .ys = Y, .taps = taps, .ring = ring, .eps = 1e-6f, .b = ba, .al = ba + 96, .bs = 128u, .dt = dt, .a = sa, .decay_min = HH == 24 ? -1.2f : 0.f, .beta = bb, .d = dd, .s = s[0], .ss = HH * 64u, .z = z, .zs = HH * 64u, .norm = nm, .eps_out = 1e-5f, .out = out[0], .os = HH * 64u };
    { const struct sc3_ppdp k = o; o.what = 0; bad += sc3_ppdp_reset(&o) != -77; o.what = SC3_PPDP_COEF; o.a = dt; dt[1] = 1.0f; bad += sc3_ppdp_reset(&o) != -56; memcpy(dt, d_, 128); o = k; o.what = SC3_PPDP_COEF; o.decay_min = .5f; bad += sc3_ppdp_reset(&o) != -77; o = k; o.what = SC3_PPDP_CONV; o.xs = C - 64u; bad += sc3_ppdp_reset(&o) != -77; o = k; o.what = SC3_PPDP_ALONG; o.M = 32u / R + 1u; bad += sc3_ppdp_reset(&o) != -77; o = k; o.H = 23; o.what = SC3_PPDP_FINISH; bad += sc3_ppdp_reset(&o) != -77; o = k; }
    st_now = st;
#ifdef KEEP
    if (layer(x, ba, z, 0, 5, KEEP, 1, 0)) return 1; if (memcmp(st, st_, sizeof st)) { printf("FAIL the state changed before anything stayed\n"); bad++; } { static __fp16 r0[3 * C]; memcpy(r0, ring, sizeof r0); if (layer(x, ba, z, KEEP, 4, K2, 1, KEEP)) return 1; if (memcmp(ring, r0, sizeof r0)) { printf("FAIL a check changed the history\n"); bad++; } } if (layer(x, ba, z, KEEP + K2, 8 - KEEP - K2, 8, 0, K2)) return 1;
    { FILE *f = fopen(CASE ".out", "wb"); if (!f) { printf("FAIL no file\n"); return 1; } fwrite(out, HH * 128u, MM, f); for (uint32_t i = 0; i < 64u; i++) if (ring[3u * C + i] != 7) bad++, printf("FAIL wrote past the history\n"); for (uint32_t i = 0; i < 3u * C; i++) ring_[i] = ring[i]; fwrite(ring_, 4, C * 3u, f); fwrite(st, 1, sizeof st, f); fclose(f); printf("%s checks of guesses\n", bad ? "FAIL" : "DONE"); return bad != 0; }
#endif
    const unsigned long long t0 = hexagon_sim_read_pcycles(); if (MM * R <= 32u ? phase(SC3_PPDP_ALONG) : phase(SC3_PPDP_COEF) || phase(SC3_PPDP_CONV)) return 1; if (atomic_load(&o.near) != 127u) { printf("FAIL a row of taps or history was not asked for\n"); bad++; } const unsigned long long t1 = hexagon_sim_read_pcycles(); memset(vt, JUNK, sizeof vt);
    g.vtcm = vt; g.M = MM * R; g.heads = HH; g.own = 1u; g.every = R; g.state = st; g.q = y[0]; g.k = y[0] + G; g.v = y[0] + 2u * G; g.qs = Y; g.near = near_; g.beta = bb; g.d = dd; g.eps = 1e-6f; g.out = s[0]; g.os = HH * 64u;
    g.M++; bad += sc3_ppg_reset(&g, 8u << 20) != -77; g.M--;
#ifdef ROWS
    /* every update with a decay of its own, which DeltaProduct never has: against the way with the matrix unit, on copies */
    { static float was[HH * 8192u] A, o1[HH * 64u], o2[HH * 64u]; memcpy(was, st, sizeof was); memcpy(st2, st, sizeof st2); for (uint32_t i = 0; i < 1024u; i++) ds[i] = .55f + .4f * (float)((i * 37u + i / 32u * 11u) % 64u) / 64.0f; g.d = ds; g.state = was; g.out = s2; if (state_step()) return 1; for (uint32_t i = 0; i < HH * 64u; i++) o1[i] = s2[i];
      memset(vt, JUNK, sizeof vt); if (rows_step(st2, ds, s2)) return 1; for (uint32_t i = 0; i < HH * 64u; i++) o2[i] = s2[i]; const double es = apart(st2, was, HH * 8192u), eo = apart(o2, o1, HH * 64u); if (!(es < 4e-6) || !(eo < 4e-6)) { printf("FAIL with decays for every update: state^2 %d, result^2 %d of 10^-9\n", (int)(es * 1e9), (int)(eo * 1e9)); bad++; } memset(vt, JUNK, sizeof vt); }
    rows_c = 0; if (rows_step(st, dd, s[0])) return 1;
#else
    if (state_step()) return 1;
#endif
    for (uint32_t i = 0; i < HH * 64u; i++) if (((uint16_t *)s[MM])[i] != 0x7E7E) { printf("FAIL wrote past the state step's result\n"); bad++; break; } for (int i = 0; i < 128; i++) if (vt[SC3_PPG_VTCM + i] != JUNK) { printf("FAIL wrote past the map\n"); bad++; break; }
    memset(vt, JUNK, sizeof vt); const unsigned long long t2 = hexagon_sim_read_pcycles(); if (phase(SC3_PPDP_FINISH)) return 1; const unsigned long long t3 = hexagon_sim_read_pcycles();
    for (uint32_t i = 0; i < Y; i++) if (((uint16_t *)y[MM * R])[i] != 0x7E7E) { printf("FAIL wrote past the rows\n"); bad++; break; } for (uint32_t i = 0; i < HH * 64u; i++) if (((uint16_t *)out[MM])[i] != 0x7E7E) { printf("FAIL wrote past the result\n"); bad++; break; } for (uint32_t i = SC3_PPDP_VTCM; i < sizeof vt; i++) if (vt[i] != JUNK) { printf("FAIL beyond its fast memory\n"); bad++; break; }
    FILE *f = fopen(CASE ".out", "wb"); if (!f) { printf("FAIL no file\n"); return 1; } fwrite(out, HH * 128u, MM, f); for (uint32_t i = 0; i < 64u; i++) if (ring[3u * C + i] != 7) bad++, printf("FAIL wrote past the history\n"); for (uint32_t i = 0; i < 3u * C; i++) ring_[i] = ring[i]; fwrite(ring_, 4, C * 3u, f); fwrite(st, 1, sizeof st, f); fclose(f);
#ifdef ROWS
    printf("%s cycles a token: before %llu, state %llu a block, after %llu\n", bad ? "FAIL" : "DONE", t1 - t0, rows_c / (HH * 2u), t3 - t2); return bad != 0; }
#else
    printf("%s cycles a token: before %llu, after %llu\n", bad ? "FAIL" : "DONE", (t1 - t0) / MM, (t3 - t2) / MM); return bad != 0; }
#endif
