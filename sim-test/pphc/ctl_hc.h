/* stands in for the data steps of sc3_pp_hc.c: who touches which buffer when */
#include <stdio.h>
#include <stdlib.h>
#include <sched.h>
#include <unistd.h>
#define SYNC() ((void)0)
#define STEP_PAD() ((void)0)
#define RELEASE(p) ((void)0)
#define INT_ON(part) 1 /* sc3_pp_int.h, which this test leaves out */
static atomic_int bad, wk[7], act[2][16], lo[64], gate[SC3_PPH_NG][16], n_add[8192], n_fill[8192], n_inj[8192], n_out[8192], stored[8192]; static int FAIL_AT = -1; static _Thread_local unsigned rs, me; /* me: the thread, whose transfers they are; t below: whose buffers */
static void nap(void) { rs = rs * 1103515245u + 12345u; const unsigned r = rs >> 16 & 63; if (r < 6) sched_yield(); else for (volatile unsigned i = 0; i < r * 20; i++); }
/* LAG: one step is late in this run, so that whoever does not wait for it goes wrong for sure: 1 to 3 a part of the kept factors, 4 the last units of the first matrix, 5 the last of every four of the second, 6 the last unit that was there already, 7 thread 4's units that the step before asked for */
static int LAG; static void late(int k, int hit) { if (LAG == k && hit) usleep(3000); }
#define BAD(...) do { if (!atomic_exchange(&bad, 1)) { printf("FAIL " __VA_ARGS__); printf("\n"); } } while (0)
static void down_tiles(const struct sc3_pph *o, uint32_t t) { nap(); atomic_store(&wk[t], 1); }
static void up_tiles(const struct sc3_pph *o, uint32_t t) { nap(); atomic_store(&wk[t], 2); }
static int weights(int k) { for (int i = 0; i < 7; i++) if (atomic_load(&wk[i]) != k) return 0; return 1; }
static int add_pair(const struct sc3_pph *o, uint32_t t, uint32_t n) { nap(); for (uint32_t k = t; k < t + 2 && k < n; k++) atomic_fetch_add(&n_add[k], 1); return 1; }
/* transfers finish only when waited for */
static struct { int s; int store; uint32_t a, q, t; } fifo[8][16]; /* store: 0 a load, 1 a store, 2 y on its way into the pair's activations, 3 into the buffer's gaps, 4 a unit of weights into buffer s, 5 part s of the kept factors, 6 a unit that the step before asked for */ static int ysl[8][SC3_PPH_SLOTS]; static atomic_int n_placed, n_cached; static atomic_int ubuf[8][2], part[3], lying[64]; static uint32_t put_[8], got_[8]; static int sl[8][SC3_PPH_SLOTS], leaving[8][SC3_PPH_SLOTS];
static float *slot(const struct sc3_pph *o, uint32_t t, uint32_t s) { return (float *)&sl[t][s]; }
static int queue_(uint32_t t, uint32_t s, int store, uint32_t a, uint32_t q) { if (put_[me] - got_[me] >= 16) BAD("too many transfers"); __typeof__(&fifo[0][0]) f = &fifo[me][put_[me]++ % 16]; f->s = s; f->store = store; f->a = a; f->q = q; f->t = t; return 1; }
static int load_pair(const struct sc3_pph *o, dma_ring *r, uint32_t base, uint32_t n, uint32_t q, uint32_t t, uint32_t s, int down, uint32_t placed) { if (leaving[t][s]) BAD("buffer loaded while it is stored"); if (2 * q >= n) { sl[t][s] = q + 1; return 0; }
    if (atomic_load(&stored[base + 2 * q]) != !down) BAD("pair %u read before it is stored", q); sl[t][s] = -1; if (down) atomic_fetch_add(placed ? &n_placed : &n_cached, 1);
    if (placed) { if (!down) BAD("y while the gates are used"); if (atomic_load(&act[q / 16 & 1][q % 16])) BAD("y of pair %u overwrites inputs", q); ysl[t][s] = -1; queue_(t, s, 2, base + 2 * q, q); } return queue_(t, s, 0, base + 2 * q, q) + (int)placed; }
static int store_pair(const struct sc3_pph *o, dma_ring *r, uint32_t base, uint32_t n, uint32_t q, uint32_t t, uint32_t s) { if (2 * q >= n) return 0; leaving[t][s] = 1; return queue_(t, s, 1, base + 2 * q, q); }
static int pop_one(dma_ring *r, uint32_t me_) { if (put_[me] == got_[me]) return -41; nap(); const uint32_t i = got_[me]++ % 16, s = fifo[me][i].s, t = fifo[me][i].t; if (fifo[me][i].store == 2) { if (atomic_load(&act[fifo[me][i].q / 16 & 1][fifo[me][i].q % 16])) BAD("y arrives in used inputs"); ysl[t][s] = fifo[me][i].q + 1; } else if (fifo[me][i].store == 3) ysl[t][s] = fifo[me][i].q + 1; else if (fifo[me][i].store == 4) atomic_store(&ubuf[t][s], fifo[me][i].q + 1); else if (fifo[me][i].store == 6) { late(7, me == 4); atomic_store(&lying[fifo[me][i].q], 1); } else if (fifo[me][i].store == 5) { late(1 + s, 1); atomic_store(&part[s], 1); } else if (fifo[me][i].store) { leaving[t][s] = 0; atomic_store(&stored[fifo[me][i].a], 1); } else sl[t][s] = fifo[me][i].q + 1; return 0; }
static int load_add(const struct sc3_pph *o, dma_ring *r, uint32_t q, uint32_t t, uint32_t s) { if (leaving[t][s]) BAD("buffer loaded while it is stored"); if (atomic_load(&stored[2 * q])) BAD("pair %u added twice", q); sl[t][s] = ysl[t][s] = -1; queue_(t, s, 3, 2 * q, q); return queue_(t, s, 0, 2 * q, q) + 1; }
static void add_slot(const struct sc3_pph *o, uint32_t q, uint32_t t, uint32_t s) { if (sl[t][s] != q + 1) BAD("pair %u not loaded", q); if (ysl[t][s] != q + 1) BAD("y of pair %u not loaded", q); nap(); for (uint32_t k = 2 * q; k < 2 * q + 2 && k < o->M; k++) atomic_fetch_add(&n_add[k], 1); }
static int fill_pair(const struct sc3_pph *o, uint32_t base, uint32_t n, uint32_t q, const float *p, uint32_t placed) { if (FAIL_AT == (int)(base + 2 * q)) return -55; if (*(const int *)p != q + 1) BAD("pair %u not loaded", q); if (placed && 2 * q < n && ((const int *)ysl)[(const int *)p - (const int *)sl] != q + 1) BAD("y of pair %u not loaded", q); if (atomic_load(&act[q / 16 & 1][q % 16])) BAD("pair %u overwrites inputs", q); if (!weights(1)) BAD("weights not unpacked"); nap(); atomic_store(&act[q / 16 & 1][q % 16], q + 1);
    for (uint32_t k = 2 * q; k < 2 * q + 2 && k < n; k++) atomic_fetch_add(&n_fill[base + k], 1); return 1; }
static void down_mul(const struct sc3_pph *o, uint32_t p) { if (!weights(1)) BAD("first product without its weights"); for (uint32_t i = 0; i < 16; i++) if (atomic_load(&act[p & 1][i]) != p * 16 + i + 1) BAD("pass %u without pair %u", p, i); nap(); for (uint32_t i = 0; i < 16; i++) atomic_store(&act[p & 1][i], 0); atomic_store(&lo[p], 1); }
static void mid_rows(const struct sc3_pph *o, uint32_t base, uint32_t n, uint32_t m) { if (atomic_load(&lo[m]) != 1) BAD("row %u not ready", m); for (int i = 0; i < 32; i++) if (atomic_load(&act[i / 16 & 1][i % 16])) BAD("inputs left"); nap(); atomic_store(&lo[m], 2); for (uint32_t r = 32 * m; r < 32 * m + 32 && r < n; r++) atomic_fetch_add(&n_inj[base + r], 1); }
static void up_mul(const struct sc3_pph *o, uint32_t m) { if (!weights(2) || atomic_load(&lo[m]) != 2) BAD("second product of %u too early", m); nap(); for (int i = 0; i < 16; i++) if (atomic_exchange(&gate[m % SC3_PPH_NG][i], m + 1)) BAD("gates of %u overwritten", m); atomic_store(&lo[m], 0); }
static void emit_pair(const struct sc3_pph *o, uint32_t base, uint32_t n, uint32_t q, const float *p) { if (*(const int *)p != q + 1) BAD("pair %u not loaded for the sum", q); if (atomic_load(&gate[q / 16 % SC3_PPH_NG][q % 16]) != q / 16 + 1) BAD("gates of pair %u not there", q); nap(); atomic_store(&gate[q / 16 % SC3_PPH_NG][q % 16], 0); for (uint32_t k = 2 * q; k < 2 * q + 2 && k < n; k++) atomic_fetch_add(&n_out[base + k], 1); }
static int layout_ok(const struct sc3_pph *o) { return 1; }
#ifdef SC3_PP_INT /* the one-phase mix: lines of 32 pairs, three small buffers (4 p + 1: values of pass p, + 2: inputs of the second product) */
static atomic_int left_ = 74, a1[32], g1[32], l1[3];
static int ints_ok(struct sc3_pph *o) { return 1; }
#ifdef SC3_PP_SMALL /* the mix for up to 8 tokens: units of weights turned one by one; its other steps are those below */
#define FEW_ON(part) 1
static atomic_int turned[128], times_[64], sums_[16], n_sums;
static int units(int second) { for (int i = 0; i < 64; i++) if (atomic_load(&turned[64 * second + i]) != 1) return 0; return 1; }
#define NOT_YET(few_) (o->few ? !(few_) : atomic_load(&left_) != 0)
static int small_ok(const struct sc3_pph *o) { return 0; }
static int w_small(struct sc3_pph *o, dma_ring *r, uint32_t t) { return -40; }
static int few_ok(const struct sc3_pph *o) { return 1; }
static int few_k0(const struct sc3_pph *o) { return 0; }
static int few_kept(const struct sc3_pph *o, dma_ring *r, uint32_t p) { for (uint32_t i = 0; i < 1 + (p == 1); i++) queue_(0, p, 5, 0, 0); return 1 + (p == 1); }
static int few_queue(const struct sc3_pph *o, dma_ring *r, uint32_t u, uint32_t t, uint32_t b) { if (t > 6 || b > 1) BAD("buffer beyond the last"); if (atomic_exchange(&ubuf[t][b], -1)) BAD("unit %u loaded into a buffer in use", u); return queue_(t, b, 4, 0, u); }
static void few_turn(const struct sc3_pph *o, uint32_t u, uint32_t t, uint32_t b) { if (!atomic_load(&part[0])) BAD("unit %u without its factors", u); if (atomic_load(&ubuf[t][b]) != u + 1) BAD("unit %u not loaded", u); if (u >= 64) for (uint32_t i = 0; i < o->carried; i++) if (atomic_load(&turned[i]) != 1) BAD("unit %u goes where %u still lies", u, i); nap(); late(4, u >= 60 && u < 64); late(5, u >= 64 && u % 4 == 3); if (atomic_load(&ubuf[t][b]) != u + 1) BAD("unit %u overwritten", u); atomic_store(&ubuf[t][b], 0); atomic_fetch_add(&turned[u], 1); }
static int few_there(dma_ring *r) { if (put_[me] == got_[me]) BAD("a look at an empty ring"); rs = rs * 1103515245u + 12345u; return (rs >> 16 & 3) == 0; }
static void few_carried(const struct sc3_pph *o, uint32_t u) { if (o->late && !atomic_load(&lying[u])) BAD("unit %u has not landed", u); if (u >= o->carried) BAD("unit %u is not there", u); if (!atomic_load(&part[0])) BAD("unit %u without its factors", u); nap(); late(6, u + 1 == o->carried); for (uint32_t i = 64; i < 128; i++) if (atomic_load(&turned[i])) BAD("unit %u is overwritten", u); atomic_fetch_add(&turned[u], 1); }
static void few_up(const struct sc3_pph *o, uint32_t u);
static void few_emit(const struct sc3_pph *o, uint32_t e);
#else
#define NOT_YET(few_) (atomic_load(&left_) != 0)
#endif
static int w_step(struct sc3_pph *o, uint32_t u) { if (u >= 74) return 2; nap(); atomic_fetch_sub(&left_, 1); return 1; }
static int load1(const struct sc3_pph *o, dma_ring *r, uint32_t q, uint32_t t, uint32_t s) { if (t * 3 + s >= 20) BAD("buffer beyond the last"); if (leaving[t][s]) BAD("buffer loaded while it is stored"); if (2 * q >= o->M) { sl[t][s] = ysl[t][s] = q + 1; return 0; }
    if (atomic_load(&stored[2 * q])) BAD("pair %u loaded twice", q); sl[t][s] = ysl[t][s] = -1; queue_(t, s, 3, 2 * q, q); return queue_(t, s, 0, 2 * q, q) + 1; }
static int store1(const struct sc3_pph *o, dma_ring *r, uint32_t q, uint32_t t, uint32_t s) { return store_pair(o, r, 0, o->M, q, t, s); }
static int fill_int(struct sc3_pph *o, uint32_t q, uint32_t t, uint32_t s) { if (FAIL_AT == (int)(2 * q)) return -55; if (NOT_YET(atomic_load(&part[1]))) BAD("weights not unpacked"); if (sl[t][s] != q + 1 || ysl[t][s] != q + 1) BAD("pair %u not loaded", q); if (2 * q >= o->M) return 1;
    if (atomic_load(&a1[q % 32])) BAD("pair %u overwrites inputs", q); nap(); atomic_store(&a1[q % 32], q + 1); for (uint32_t k = 2 * q; k < 2 * q + 2 && k < o->M; k++) atomic_fetch_add(&n_fill[k], 1); return 1; }
static void down1(const struct sc3_pph *o, uint32_t p) { if (NOT_YET(atomic_load(&part[1]) && units(0))) BAD("first product without its weights"); for (uint32_t q = 16 * p; q < 16 * p + 16 && 2 * q < o->M; q++) if (atomic_load(&a1[q % 32]) != q + 1) BAD("pass %u without pair %u", p, q); nap(); if (atomic_exchange(&l1[p % 3], 4 * p + 1)) BAD("values of pass %u overwrite others", p); }
static void mid_int(struct sc3_pph *o, uint32_t p) { if (atomic_load(&l1[p % 3]) != 4 * p + 1) BAD("values of pass %u not ready", p); for (uint32_t q = 16 * p; q < 16 * p + 16 && 2 * q < o->M; q++) if (atomic_load(&a1[q % 32]) != q + 1) BAD("factor of pair %u is gone", q); nap(); atomic_store(&l1[p % 3], 4 * p + 2); for (uint32_t k = 32 * p; k < 32 * p + 32 && k < o->M; k++) atomic_fetch_add(&n_inj[k], 1); }
static void up1(const struct sc3_pph *o, uint32_t p) { if (atomic_load(&l1[p % 3]) != 4 * p + 2) BAD("second product of %u too early", p); nap(); for (uint32_t q = 16 * p; q < 16 * p + 16; q++) if (atomic_exchange(&g1[q % 32], 2 * q < o->M ? q + 1 : 0)) BAD("gates of pass %u overwrite others", p); atomic_store(&l1[p % 3], 0); }
static void emit_int(const struct sc3_pph *o, uint32_t q) { if (2 * q >= o->M) return; if (atomic_load(&g1[q % 32]) != q + 1) BAD("gates of pair %u not there", q); if (atomic_load(&a1[q % 32]) != q + 1) BAD("inputs of pair %u are gone", q); nap(); atomic_store(&g1[q % 32], 0); atomic_store(&a1[q % 32], 0); for (uint32_t k = 2 * q; k < 2 * q + 2 && k < o->M; k++) atomic_fetch_add(&n_out[k], 1); }
#ifdef SC3_PP_SMALL
static void few_up(const struct sc3_pph *o, uint32_t u) { if (atomic_load(&l1[0]) != 2) BAD("second product before SiLU"); if (atomic_load(&turned[64 + u]) != 1 || !atomic_load(&part[2])) BAD("second product without unit %u", u); nap(); atomic_fetch_add(&times_[u], 1); }
static void few_emit(const struct sc3_pph *o, uint32_t e) { for (uint32_t u = 4 * e; u < 4 * e + 4; u++) if (atomic_load(&times_[u]) != 1) BAD("sums %u without gates %u", e, u); for (uint32_t q = 0; 2 * q < o->M; q++) if (atomic_load(&a1[q]) != (int)q + 1) BAD("inputs of pair %u are gone", q);
    if (atomic_fetch_add(&sums_[e], 1)) BAD("sums %u twice", e); nap(); if (atomic_fetch_add(&n_sums, 1) == 15) for (uint32_t k = 0; k < o->M; k++) atomic_fetch_add(&n_out[k], 1); }
#endif
#endif
