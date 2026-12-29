/* sc3_dflash2 against the reference (ref.cpp, DUMP): one drafting step on the real weights, eight threads by turns, the matrix unit in software, transfers that arrive late. Weights and the
 * target's output matrix are read from their files by the transfers themselves, from addresses above 4 GB. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sc3_dflash2.h"
#include "sc3_pp_hvx.h"
#ifdef FAST
#define FASTER 1
#else
#define FASTER 0
#endif
#ifndef ORDER
#define ORDER 0
#endif
#ifndef SLOW /* a thread that gets on only now and then */
#define SLOW 9
#endif
#ifndef JUNK
#define JUNK 0x7E /* half precision's NaN: whoever reads what nobody wrote is seen */
#endif
#define A __attribute__((aligned(65536)))
#define AT_W (1ull << 32)
#define AT_H (2ull << 32)
unsigned long long qurt_timer_timetick_to_us(unsigned long long t) { return 0; } unsigned long long qurt_timer_get_ticks(void) { return 0; } int qurt_hvx_lock(qurt_hvx_mode_t m) { return 0; } int qurt_hvx_unlock(void) { return 0; }
static uint8_t vt[SC3_DF2_VTCM + 128] A; static uint8_t kv[10485760 + 128] A, want_kv[10485760] A; static struct sc3_df2 o; static struct sc3_df2_file head_page; static int fw, fh; static int fails, cur;
static struct { uint8_t *d; uint64_t s; uint32_t row, ss, ds, n, wait, here; } q[8][256]; static dma_ring rg[8]; static uint64_t moved_w, moved_h, moved_kv; static uint32_t pushes; static unsigned long long soft; /* cycles of what the hardware does beside the threads */
#define BAD(...) do { if (fails++ < 12) { printf("FAIL " __VA_ARGS__); printf("\n"); } } while (0)
static void junk(void *p, size_t n) { if (((uintptr_t)p | n) & 127) memset(p, JUNK, n); else for (HVX_Vector *v = (HVX_Vector *)p, *e = v + n / 128; v < e; v++) *v = Q6_V_vsplat_R(JUNK * 0x01010101u); }
static void land_(int i, uint32_t k); static void land(int i, uint32_t k) { const unsigned long long t0 = hexagon_sim_read_pcycles(); land_(i, k); soft += hexagon_sim_read_pcycles() - t0; }
static void land_(int i, uint32_t k) { if (q[i][k].here) return; q[i][k].here = 1; const uint64_t s = q[i][k].s;
#ifdef FAST /* only cycles are asked for: parameters and the output matrix come, the stream does not */
    if (s >= AT_W + head_page.stream && s < AT_H) return;
#endif
 const uint32_t r = q[i][k].row, n = q[i][k].n;
    if (s >= AT_W) { const int f = s >= AT_H ? fh : fw; const uint64_t at = s - (s >= AT_H ? AT_H : AT_W); if (q[i][k].ss != r || q[i][k].ds != r || lseek(f, (long)at, SEEK_SET) != (long)at || read(f, q[i][k].d, (size_t)r * n) != (int)(r * n)) { printf("FAIL reading %u x %u at %llu\n", r, n, at); exit(3); } if (s >= AT_H) moved_h += (uint64_t)r * n; else moved_w += (uint64_t)r * n; }
    else { for (uint32_t j = 0; j < n; j++) memcpy(q[i][k].d + j * q[i][k].ds, (const void *)(uintptr_t)(s + j * q[i][k].ss), r); moved_kv += (uint64_t)r * n; } }
bool sim_push2(dma_ring *r, dma_addr_t d, dma_addr_t s, size_t row, size_t ss, size_t ds, size_t n) { const int i = r - rg; const uint32_t k = r->push_idx; if (((k + 1) & 255) == r->pop_idx) return false; const uintptr_t a = (uintptr_t)d, e = a + (n - 1) * ds + row; const unsigned long long t0 = hexagon_sim_read_pcycles(); pushes++;
    if (i != cur) { printf("FAIL another thread's queue\n"); exit(4); } if (((a | (uint32_t)s | row * n) & 127) || (((row | ss | ds) & 127) && (row != ss || row != ds)) || !n || !row || row > 65535 || n > 65535 || !((a >= (uintptr_t)vt && e <= (uintptr_t)vt + SC3_DF2_VTCM) || (a >= (uintptr_t)kv && e <= (uintptr_t)kv + 10485760))) { printf("FAIL transfer to %lx: %u x %u\n", (long)a, (unsigned)row, (unsigned)n); exit(4); }
    q[i][k].d = (uint8_t *)a; q[i][k].s = s; q[i][k].row = row; q[i][k].ss = ss; q[i][k].ds = ds; q[i][k].n = n; q[i][k].wait = a >= (uintptr_t)kv && a < (uintptr_t)kv + 10485760 ? 400 : s >= (uintptr_t)kv && s < (uintptr_t)kv + 10485760 ? 150 : 1 + (pushes * 7 + ORDER) % 5; /* what is stored reads its source late; keys and values come late */ q[i][k].here = 0; if (a < (uintptr_t)kv || a >= (uintptr_t)kv + 10485760) { if (row == ds) junk((void *)a, n * row); else for (size_t j = 0; j < n; j++) junk((void *)(a + j * ds), row); } r->push_idx = (k + 1) & 255; soft += hexagon_sim_read_pcycles() - t0; return true; }
bool sim_push(dma_ring *r, dma_addr_t d, dma_addr_t s, size_t n) { return sim_push2(r, d, s, n, n, n, 1); }
int sim_landed(dma_ring *r) { const int i = r - rg; const uint32_t k = r->pop_idx; if (q[i][k].wait && --q[i][k].wait) return 0; land(i, k); return 1; }
int sim_pop(dma_ring *r, uint64_t us) { const int i = r - rg; if (r->push_idx == r->pop_idx) { printf("FAIL waiting with nothing queued\n"); exit(5); } land(i, r->pop_idx); r->pop_idx = (r->pop_idx + 1) & 255; return 1; }
unsigned int sim_dmpoll(void) { return 0; }
static uint32_t clipped, used; static int32_t peak;
static inline int64_t int_out(int64_t acc, int32_t word) { return acc >> (24 - (word >> 10 & 31)); } /* df2_pack writes no mantissa */
static int16_t ramp[64] __attribute__((aligned(128)));
/* sim-test/hmx_int_soft.h for one row of input tiles whose weights lie in pieces; only rows 2 t of tokens are computed, the others come out as junk */
void df2_pair(uint8_t *out, const uint8_t *act, uint8_t *const *w, uint32_t loops, uint32_t range, const uint8_t *bank, uint32_t four) { const unsigned long long t0 = hexagon_sim_read_pcycles(); const uint32_t kt = range / 2048; if (range % 2048 || range > 65536 || ((uintptr_t)w[0] & (range - 1)) || ((uintptr_t)act & 2047)) BAD("matrix unit: range %u", range);
#ifdef FAST /* results of some size instead of products */
    static uint32_t z = 1; for (int j = 0; j < 32; j++) { z = z * 1664525u + 1013904223u; ((HVX_Vector *)out)[j] = Q6_Vh_vadd_VhVh(Q6_Vh_vsplat_R(0x8000), Q6_Vh_vasr_VhR(Q6_Vh_vmpyi_VhRb(Q6_Vh_vadd_VhVh(*(const HVX_Vector *)ramp, Q6_Vh_vsplat_R(z >> 16)), 0x35353535), 7)); } soft += hexagon_sim_read_pcycles() - t0; return;
#endif
    for (int j = 0; j < 32; j++) ((HVX_Vector *)out)[j] = Q6_V_vsplat_R(0x7E7E7E7E);
    for (uint32_t r = 0; r < 32; r += 2) for (int n = 0; n < 2; n++) { uint16_t *y = (uint16_t *)(out + n * 2048) + r / 2 * 64; if (!(used >> r / 2 & 1)) continue;
        HVX_Vector lo = Q6_V_vzero(), hi = lo; const int32_t *b = (const int32_t *)(bank + n * 256);
        for (uint32_t l = 0; l < loops; l++) for (uint32_t k = 0; k < kt; k++) { const uint32_t *a = (const uint32_t *)(act + (l * 32 + k) * 2048 + r * 64); const HVX_Vector *v = (const HVX_Vector *)(w[l] + k * 2048 + n * 1024); for (int c = 0; c < 8; c++) { lo = Q6_Vw_vrmpyacc_VwVubVb(lo, Q6_V_vsplat_R(a[c]), v[c]); hi = Q6_Vw_vrmpyacc_VwVubVb(hi, Q6_V_vsplat_R(a[c + 8]), v[c]); } }
        int32_t L[32] __attribute__((aligned(128))), U[32] __attribute__((aligned(128))); *(HVX_Vector *)L = lo; *(HVX_Vector *)U = hi;
        for (int j = 0; j < 32; j++) { int64_t s = int_out((int64_t)L[j] + 256 * ((int64_t)U[j] + b[32 + j]), b[j]); if (s < 0 || s > 65535) { clipped++; s = s < 0 ? 0 : 65535; } const int32_t d = s > 32768 ? s - 32768 : 32768 - s; if (d > peak) peak = d; y[2 * j] = (uint16_t)s; } }
    soft += hexagon_sim_read_pcycles() - t0; }
void hmx_int(uint8_t *out, const uint8_t *act, const uint8_t *wgt, const uint8_t *bank, uint32_t mt, uint32_t nt, uint32_t kt) { exit(8); }
void hmx_mul(uint8_t *out, const uint8_t *act, const uint8_t *w, const uint8_t *scl, uint32_t mt, uint32_t nt, uint32_t kt) { const unsigned long long t0 = hexagon_sim_read_pcycles(); if (*(const uint32_t *)scl != 0x3C00u || ((const uint32_t *)scl)[32]) { printf("FAIL scale\n"); exit(9); }
    for (uint32_t m = 0; m < mt; m++) for (uint32_t r = 0; r < 32; r += 2) for (uint32_t n = 0; n < nt; n++) { HVX_Vector s[2] = { Q6_V_vzero(), Q6_V_vzero() }; if (m * 32 + r < o.M * 8)
        for (int e = 0; e < 2; e++) { const uint16_t *a = (const uint16_t *)(act + m * kt * 2048) + r / 2 * 64 + e; const HVX_Vector *v = (const HVX_Vector *)(w + n * kt * 2048); for (uint32_t k = 0; k < kt; k++) for (int c = 0; c < 16; c++) s[e] = Q6_Vsf_vdmpyacc_VsfVhfVhf(s[e], v[k * 16 + c], Q6_V_vsplat_R(a[k * 1024 + 4 * c] | (uint32_t)a[k * 1024 + 4 * c + 2] << 16)); }
        *(HVX_Vector *)(out + (m * nt + n) * 2048 + r * 64) = Q6_Vhf_vcvt_VsfVsf(s[0], s[1]); }
    soft += hexagon_sim_read_pcycles() - t0; }
static float want_x[2 * SC3_DF2_NL][8 * 2048], want_end[8 * 2048], want_gate[8 * 256]; static struct { uint32_t id[16]; float v[16]; } want_top[8], want_short[8]; /* the 16 best of all tokens; of the reference's own 64 candidates */ static double worst[2 * SC3_DF2_NL + 3];
static double off(const float *a, const float *b, int n) { double e = 0, d = 0; for (int i = 0; i < n; i++) { e += ((double)a[i] - b[i]) * ((double)a[i] - b[i]); d += (double)b[i] * b[i]; } const double r = sqrt(e / d); return r < 1e9 ? r : 1e9; }
#ifndef LIMIT_X
#define LIMIT_X 0.02
#endif
static float emb[4096] A, cs[16 * 128] A, gate[8 * 256 + 32] A, score[8 * 16 + 32] A; static uint32_t ids[8 * 16 + 32] A; static __fp16 taps[2048 * 10240] A; static uint16_t at_[8192];
static unsigned long long work[8][SC3_DF2P_N + 1], t_in, s_in;
void vec_in(void) { s_in = soft; t_in = hexagon_sim_read_pcycles(); } void vec_out(uint32_t t, uint32_t k) { work[t][k] += hexagon_sim_read_pcycles() - t_in - (soft - s_in); } /* around a thread's share of a phase, and around its transfers */
int main(void) {
    SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; setvbuf(stdout, NULL, _IONBF, 0); uint32_t h[32]; FILE *f = fopen(CASE, "rb"); fw = open(WEIGHTS, O_RDONLY); fh = open(HEAD, O_RDONLY); if (!f || fw < 0 || fh < 0) { printf("FAIL files\n"); return 1; }
#define RD(p, n) do { if (fread(p, 1, n, f) != (size_t)(n)) { printf("FAIL case file\n"); return 1; } } while (0)
    RD(h, 128); const uint32_t n = h[0], M = h[1], pos = h[2]; RD(emb, 16384); RD(cs, (n + M) * 512); for (int i = 0; i < 64; i++) ramp[i] = i * 977; if (!FASTER) junk(taps, sizeof taps); for (uint32_t i = 0; i < n; i++) RD(taps + (size_t)((pos - n + i) % 2048) * 10240, 20480); if (!FASTER) { RD(kv, 10485760); RD(want_kv, 10485760); }
    if (pos >= 2048) for (int l = 0; l < SC3_DF2_RUN; l++) for (int t = 0; t < 8; t++) for (int j = 0; j < 32; j++) { const uint32_t at = pos % 2048, i = ((uint32_t)l << 20) + 524288 + (t * 64 + at / 32) * 1024 + at % 32 / 2 * 64 + 2 * j + (at & 1); ((__fp16 *)kv)[i] = ((__fp16 *)want_kv)[i] = 3000; } /* the value that has just left the window must not count */ memset(kv + 10485760, 0x55, 128);
    for (int i = 0; i < 2 * SC3_DF2_RUN; i++) RD(want_x[i], M * 8192); RD(want_end, M * 8192); RD(want_gate, M * 1024); for (uint32_t t = 1; t < M; t++) RD(&want_top[t], 128); for (uint32_t t = 1; t < M; t++) RD(&want_short[t], 128); fclose(f);
    if (read(fw, &head_page, sizeof head_page) != (int)sizeof head_page || !sc3_df2_file_ok(&head_page, (uint64_t)lseek(fw, 0, SEEK_END)) || sc3_df2_file_ok(&head_page, 4096)) { printf("FAIL weight file\n"); return 1; }
    if (!FASTER) memset(vt, JUNK, sizeof vt); memset(gate, 0x7E, sizeof gate); memset(score, 0x7E, sizeof score); memset(ids, 0x7E, sizeof ids); for (int i = 0; i < 8; i++) rg[i].idx_mask = 255;
#ifdef FEED /* context only */
    o.M = 0;
#else
    o.M = M;
#endif
    o.vtcm = vt; o.vtcm_size = sizeof vt; o.f = &head_page; o.w = AT_W; o.n = n; o.pos = pos; o.taps = taps; o.cs = cs; o.emb = emb; o.kv = (uintptr_t)kv; o.head = AT_H; o.head_mode = MODE; o.ids = ids; o.score = score; o.gate = gate; o.at = at_;
    { const uint32_t p = o.pos, m = o.n; o.vtcm_size = SC3_DF2_VTCM - 1; int bad = !sc3_df2_reset(&o); o.vtcm_size = sizeof vt; o.n = 17; bad |= !sc3_df2_reset(&o); o.n = 2; o.pos = 1; bad |= !sc3_df2_reset(&o); o.n = m; o.pos = p; if (bad || sc3_df2_reset(&o)) { printf("FAIL reset\n"); return 1; } }
    used = (1u << (o.M + n)) - 1u;
#ifdef BADX
    if (o.n) taps[(size_t)((pos - 1) % 2048) * 10240 + 9999] = (__fp16)BADX; else emb[2048 + 77] = BADX;
#endif
    printf("start: %llu cycles\n", hexagon_sim_read_pcycles());
    uint32_t done = 0, idle = 0, rounds = 0; int rc = 0;
    while (done != 255 && rc >= 0) { int moved = 0; rounds++;
#ifdef TRACE
        if (rounds % TRACE == 0) { printf("%llu:", hexagon_sim_read_pcycles()); for (int t = 0; t < 8; t++) printf(" %u", o.th[t].s); printf(" landed %u freed %u\n", (unsigned)(moved_w >> 16), atomic_load(&o.freed.v)); }
#endif
        for (int i = 0; i < 8 && rc >= 0; i++) { const int t = (i * (ORDER | 1) + rounds * ORDER) % 8; if (done >> t & 1 || (t == SLOW && rounds % 24)) continue; cur = t; const uint32_t s = o.th[t].s, k = s < o.nph ? o.ph[s][0] : SC3_DF2P_N, l = o.ph[s][1]; rc = sc3_df2_poll(&o, &rg[t], t); if (rc == 2) done |= 1u << t; moved |= rc;
            if (t < 7 && rc == 1 && o.th[t].s != s && o.M) { const int at = k == SC3_DF2P_NORM2 ? 2 * (int)l : k == SC3_DF2P_NORM && l ? 2 * (int)l - 1 : -1; if (at >= 0) for (uint32_t r = t; r < o.M; r += 7) { const double e = off((const float *)(vt + 0x7E1000) + r * 2048, want_x[at] + r * 2048, 2048); if (e > worst[at]) worst[at] = e; } } }
        idle = moved ? 0 : idle + 1; if (idle > 20000) { printf("FAIL no thread can go on: phases"); for (int t = 0; t < 8; t++) printf(" %u", o.th[t].s); printf("\n"); return 1; } }
#ifdef BADX
    printf("rc %d\n%s\n", rc, rc == -55 ? "PASS" : "FAIL"); return rc != -55;
#endif
    if (rc < 0) { printf("FAIL rc %d in thread %d, phases", rc, cur); for (int t = 0; t < 8; t++) printf(" %u", o.th[t].s); printf("\n"); return 1; }
    if (FASTER) goto cycles;
    for (int i = 0; i < 7; i++) if (rg[i].push_idx != rg[i].pop_idx) BAD("transfers left");
    /* keys and values: new ones close to the reference, all others untouched */
    { double e = 0, d = 0; uint32_t other = 0; for (uint32_t i = 0; i < SC3_DF2_RUN * 1048576u; i++) { const uint32_t l = i >> 20, v = i >> 19 & 1, j = i & 524287, tile = j % 262144 / 1024, in = j % 1024, slot = v ? tile % 64 * 32 + in / 64 * 2 + (in & 1) : tile / 4 * 32 + in % 64 / 2; const int fresh = (slot + 2048 - (pos - n) % 2048) % 2048 < n; const double g = ((__fp16 *)kv)[i], w = ((__fp16 *)want_kv)[i]; (void)l;
          if (fresh) { e += (g - w) * (g - w); d += w * w; } else other += ((uint16_t *)kv)[i] != ((uint16_t *)want_kv)[i]; } const double r = n ? sqrt(e / d) : 0; printf("ring: new keys and values off by %.4f, others changed %u\n", r, other); if (!(r < 0.02) || other) BAD("ring"); }
    if (o.M) {
        for (uint32_t t = 1; t < M; t++) { const double a = off((const float *)(vt + 0x7E1000) + t * 2048, want_end + t * 2048, 2048), b = off(gate + t * 256, want_gate + t * 256, 256); if (a > worst[9]) worst[9] = a; if (b > worst[10]) worst[10] = b; }
        printf("residual off by (after attention, after the feed-forward part)"); for (int i = 0; i < 2 * SC3_DF2_RUN - 1; i++) printf(" %.4f", worst[i]); printf("; last values %.4f, selector %.4f\n", worst[9], worst[10]); for (int i = 0; i < 11; i++) if (!(worst[i] < LIMIT_X)) BAD("value %d off by %.4f", i, worst[i]);
        uint32_t same = 0, first = 0, all = 0, sure = 0; double dv = 0, less = 0, gone = 0; /* gone: the most by which a token of the reference that is missing here lies above the reference's 16th */ for (uint32_t t = 1; t < M; t++) { first += ids[t * 16] == want_top[t].id[0]; for (int i = 0; i < 16; i++) { all++; const double w = want_short[t].v[i] - score[t * 16 + i]; if (w > less) less = w; if (i && score[t * 16 + i] > score[t * 16 + i - 1]) BAD("scores not falling"); { int found = 0; for (int j = 0; j < 16; j++) found |= ids[t * 16 + j] == want_short[t].id[i]; if (!found && want_short[t].v[i] - want_short[t].v[15] > gone) gone = want_short[t].v[i] - want_short[t].v[15]; } for (int j = 0; j < 16; j++) sure += want_short[t].id[i] == want_top[t].id[j]; for (int j = 0; j < 16; j++) if (ids[t * 16 + i] == want_top[t].id[j]) { same++; const double e = fabs(score[t * 16 + i] - want_top[t].v[j]); if (e > dv) dv = e; } } }
        printf("tokens: best alike %u of %u, 16 best alike %u of %u (the reference with a short matrix: %u), their scores off by at most %.3f; no place worse than there by more than %.3f; missing ones at most %.3f above the 16th\n", first, M - 1, same, all, sure, dv, less, gone); if ((SC3_DF2_RUN == SC3_DF2_NL && (first + 1 < M - 1 || gone > 0.35)) || same + M < sure || dv > 0.35 || less > 0.5) BAD("tokens"); /* fewer layers give inputs that the short matrix was not made for: its choice then hangs on rounding */
        printf("candidates: strips %u, thresholds", o.nitem); for (uint32_t t = 1; t < M; t++) printf(" %u", o.thr[t]); printf("\n");
        for (int i = 0; i < 256; i++) if (((uint32_t *)gate)[i] != 0x7E7E7E7E) { BAD("row 0 written"); break; } }
    for (int i = 0; i < 128; i++) if (vt[SC3_DF2_VTCM + i] != JUNK || kv[10485760 + i] != 0x55) { BAD("wrote past the map"); break; } if (((uint32_t *)gate)[M * 256] != 0x7E7E7E7E || ids[M * 16] != 0x7E7E7E7E) BAD("wrote past the results");
    if (clipped) BAD("%u results left 16 bits", clipped);
    printf("largest result %d of 32768; MB moved: weights %.1f, output matrix %.1f, keys and values %.1f, in %u transfers\n", (int)peak, moved_w / 1e6, moved_h / 1e6, moved_kv / 1e6, pushes);
cycles:;
    { static const char *nm[] = { "init", "norm", "conv", "heads", "soft", "sums", "norm2", "conv2", "glu", "last", "short", "select", "merge", "strips", "exact", "out", "transfers" }; unsigned long long all = 0, top = 0; printf("cycles, all seven vector threads (the longest share):"); for (int k = 0; k <= SC3_DF2P_N; k++) { unsigned long long s = 0, m = 0; for (int t = 0; t < 7; t++) { s += work[t][k]; if (work[t][k] > m) m = work[t][k]; } printf(" %s %llu (%llu)", nm[k], s, m); all += s; top += m; } printf(" | all %llu (%llu)\n", all, top); }
    printf("%s\n", fails ? "FAIL" : "PASS"); return fails != 0; }
