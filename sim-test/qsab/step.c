/* Whole indexer steps with pooled keys in blocks (sc3_qsa_blk_*) against the earlier indexer, on made-up weights and keys. State, keys and pools must have
 * the same bits; the lists too, or differ only by pools within 0.004 of the score at rank 512. A direct transfer delivers junk until waited for, and for pooled
 * keys only what was cleaned from the cache before. argument: part 0 to 4, see main.
 * With SC3_QWEN4_AHEAD (step.sh THEN=1) every thread queues three transfers of the next step behind its own: they must stay queued, and nothing may be queued behind them.
 * Every other step has room for the blocks of keys ahead, two of three may use what is known about the rows' cells; part 5: a row whose cell is another one. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include <qurt.h>
#include "sc3_qwen4_indexer_hvx.h"
#include "sc3_qsa_blocks.h"
#ifdef SC3_QWEN4_QSA_Q8 /* rows, then the 8-bit blocks, which are what is transferred */
#include "sc3_qsa_q8.h"
#define AREA n.k8
#define BB SC3_QSA8_BYTES
#define OFF .2f
#else
#define AREA n.pools
#define BB SC3_QSAB_BYTES
#define OFF 2e-3f
#endif
#define A __attribute__((aligned(8192)))
#define CAP 2432u
#define NP (CAP / 4u)
int old_begin(const void *j); void old_proj(const void *j, uint32_t t, uint32_t n); int old_commit(void *j); int old_score(const void *j, uint32_t t, uint32_t n); int old_finish(const void *j);
unsigned long long qurt_timer_timetick_to_us(unsigned long long t) { return 0; } unsigned long long qurt_timer_get_ticks(void) { return 0; }
struct side { struct sc3_qsa_state st; uint16_t raw[CAP * 128] A; uint16_t pools[(NP + 31) / 32 * 4096] A; uint8_t k8[(NP + 31) / 32 * 4224] __attribute__((aligned(128))); uint32_t meta[CAP * 2] A; uint32_t sel[2112] A; float sc[NP + 32] A; float q[512] A; }; static struct side o A, n A;
static uint8_t shadow[sizeof n.pools + 8192] A, vt[SC3_QSA_OPT_VTCM + 256] A, rm[8][32768] A; static dma_ring *R[8]; static int lose = -1, npush, bad;

 static int shared, badshare;
#ifndef LEAVE_OUT
#define LEAVE_OUT 99 /* planted fault: a thread that does nothing */
#endif

int qurt_mem_cache_clean(qurt_addr_t a, qurt_size_t b, qurt_mem_cache_op_t op, qurt_mem_cache_type_t t) { const uintptr_t p = (uintptr_t)AREA; if (a < p || a + b > p + sizeof AREA || (a | b) & 127) { printf("FAIL cleaned outside the pools\n"); exit(4); }
#ifndef NO_CLEAN
    memcpy(shadow + (a - p), (void *)(uintptr_t)a, b);
#endif
    return 0; }
static uint8_t dum[8][3][128] A, wide[8 * 65536] A, got[8]; static int held(int i) { return (int)((R[i]->push_idx - R[i]->pop_idx) & R[i]->idx_mask); }
#ifdef SC3_QWEN4_AHEAD
#define HELD 3
#else
#define HELD 0
static const int fast = 0;
#endif
static struct { uint8_t *d; const uint8_t *s; uint32_t n; } P[8][64]; static uint32_t cpd[8];
static int rid(dma_ring *r) { for (int i = 0; i < 8; i++) if (R[i] == r) return i; exit(3); }
bool sim_push(dma_ring *r, dma_addr_t d, dma_addr_t s, size_t b) { if (npush++ == lose || ((r->push_idx + 1) & r->idx_mask) == r->pop_idx) return false; const int i = rid(r), k = (int)r->push_idx; uint8_t *to = (uint8_t *)(uintptr_t)d; const uint8_t *from = (const uint8_t *)(uintptr_t)s, *p = (const uint8_t *)AREA;
    if (to >= dum[0][0] && to < dum[0][0] + sizeof dum) ; else if (got[rid(r)]) { printf("FAIL queued behind the next step\n"); exit(4); } else if (to >= wide && to + b <= wide + sizeof wide && from >= p && from < p + sizeof AREA) ; else if (to < vt || to + b > vt + SC3_QSA_BLK_Q) { printf("FAIL transfer outside the slots\n"); exit(4); } if (from >= p && from < p + sizeof AREA) { if (from + b > p + n.st.pools / 32u * BB) { printf("FAIL block not full\n"); exit(4); } from = shadow + (from - p); }
    P[i][k].d = to; P[i][k].s = from; P[i][k].n = b; r->desc[k].done = 0; memset(to, 0x6E, b); r->push_idx = (r->push_idx + 1) & r->idx_mask; return true; }
static int fin(int i) { const uint32_t k = cpd[i]; if (k == R[i]->push_idx) return 0; memcpy(P[i][k].d, P[i][k].s, P[i][k].n); R[i]->desc[k].done = 1; cpd[i] = (k + 1) & R[i]->idx_mask; return 1; }
unsigned int sim_dmpoll(void) { for (int i = 0; i < 8; i++) if (fin(i)) return 0; exit(5); }
int sim_pop(dma_ring *r, uint64_t us) { if (r->push_idx == r->pop_idx) return 0; const int i = rid(r); while (!((volatile dma_descriptor_2d *)&r->desc[r->pop_idx])->done) if (!fin(i)) exit(6); r->pop_idx = (r->pop_idx + 1) & r->idx_mask; return 1; }
static uint16_t wq[512 * 2048] A, wk[128 * 2048] A; static float qn[128] A, kn[128] A, rope[CAP * 64] A, x[2048] A, kp[128] A, qd[512] A;
static uint32_t S = 12345; static uint32_t rnd(void) { S ^= S << 13; S ^= S >> 17; S ^= S << 5; return S; } static float u(float a) { return ((int32_t)rnd() / 2147483648.0f) * a; }
static struct sc3_qsa_job job(struct side *s, uint32_t pos, uint32_t rep) { return (struct sc3_qsa_job){ .wq = wq, .wk = wk, .q_norm = qn, .k_norm = kn, .x = x, .rope_tab = rope, .eps = 1e-6f, .pos = pos, .capacity = CAP, .replace = rep, .st = &s->st, .raw = s->raw, .pools = s->pools, .meta = s->meta, .sel = s->sel, .scores = s->sc, .q_out = s->q, .kproj = kp, .q_deal = qd, .vtcm = vt }; }
static int old_step(uint32_t pos, uint32_t rep) { struct sc3_qsa_job j = job(&o, pos, rep); int rc = old_begin(&j); if (rc) return rc; for (int t = 0; t < 8; t++) old_proj(&j, t, 8); if ((rc = old_commit(&j)) != 0) return rc; for (int t = 0; t < 8; t++) rc |= old_score(&j, t, 8); return rc ? rc : old_finish(&j); }
#ifdef SC3_QWEN4_AHEAD
static uint32_t plain; static int turns, fast; static int then(void *a, dma_ring *r, uint32_t t) { if (a != &got || R[t] != r) { printf("FAIL call\n"); exit(4); } if (got[t]) return 0; for (int i = 0; i < 3; i++) if (!gg_push(r, (dma_addr_t)(uintptr_t)dum[t][i], (dma_addr_t)(uintptr_t)(wk + t * 192 + i * 64), 128)) return -41; got[t] = 1; return 0; }
static void after(int rc) { for (int t = 0; t < 8; t++) { if (rc == 0 && (held(t) != 3 || !got[t])) { printf("FAIL thread %d holds %d\n", t, held(t)); bad++; } int k = 0; while (R[t]->push_idx != R[t]->pop_idx) { gg_pop_timeout(R[t], 1); if (rc == 0 && memcmp(dum[t][k], wk + t * 192 + k * 64, 128)) { printf("FAIL order of transfers\n"); bad++; } k++; } got[t] = 0; } }
static int new_step_(uint32_t pos, uint32_t rep); static int new_step(uint32_t pos, uint32_t rep) { const int rc = new_step_(pos, rep); after(rc); if (rc) plain = 0; fast += plain == n.st.valid && turns % 3 != 1; return rc; }
#define new_step new_step_
#endif
static int new_step(uint32_t pos, uint32_t rep) { struct sc3_qsa_job j = job(&n, pos, rep);
#ifdef SC3_QWEN4_AHEAD
    j.then = then; j.then_arg = &got; if (turns % 2 == 0) j.ahead = wide; if (turns % 3) j.plain = &plain; turns++; memset(wide, 0x6E, sizeof wide);
#endif
    int rc = sc3_qsa_opt_start(&j, 0); if (rc) return rc; for (int t = 7; t >= 0; t--) { const int e = sc3_qsa_opt_proj_worker(&j, R[t], t, 8); if (e) rc = e; } if (rc) return rc;
    if ((rc = sc3_qsa_hvx_commit(&j)) != 0) return rc; if (!j.keys_only) for (int t = 7; t >= 0; t--) { const int e = sc3_qsa_blk_score_worker(&j, R[t], t, 8); if (e) rc = e; if (held(t) != HELD) { printf("FAIL %d transfers left behind\n", held(t)); exit(4); } } if (rc) return rc;
#ifdef SC3_QWEN4_QSA_Q8 /* two tokens of three: exact scores in eight parts, last thread first */
    { static int turn; if (turn++ % 3 && j.n_pools > 512u) { static uint32_t alone[SC3_QSA_MAX_SEL]; if ((rc = sc3_qsa_opt_finish(&j))) return rc; const uint32_t na = j.st->sel_count; memcpy(alone, j.sel, na * 4u); memset(sc3_qsa8_room[0], 0, sizeof sc3_qsa8_room[0]); memset(j.sel, 0xFF, na * 4u); if ((rc = sc3_qsa_blk_list(&j)) < 0) return rc; if (rc) { shared++; j.exact = 1; for (int t = 7; t >= 0; t--) if (t != LEAVE_OUT && (rc = sc3_qsa_blk_score_worker(&j, R[t], t, 8))) return rc; j.exact = 0; } if ((rc = sc3_qsa_opt_finish(&j))) return rc; if (na != j.st->sel_count || memcmp(alone, j.sel, na * 4u)) { printf("FAIL shared choice differs from one thread's\n"); badshare++; } return 0; } }
#endif
    return sc3_qsa_opt_finish(&j); }
#undef new_step
static int moved, steps; static int cmp(const void *a, const void *b) { const float p = *(const float *)a, q = *(const float *)b; return (p < q) - (p > q); }
static void same(uint32_t pos) { uint16_t r[128]; const uint32_t v = o.st.valid, np = v / 4;
    if (memcmp(&o.st, &n.st, sizeof o.st) || memcmp(o.raw + (v - 1) * 128, n.raw + (v - 1) * 128, 256) || memcmp(o.meta, n.meta, v * 8)) { printf("FAIL state at %u\n", (unsigned)pos); bad++; }
    for (uint32_t p = np > 3 ? np - 3 : 0; p < np; p++) {
#ifdef SC3_QWEN4_QSA_Q8
        static uint8_t w[4224] A; memcpy(r, n.pools + p * 128, 256); static uint16_t row[128] A; memcpy(row, r, 256); sc3_qsa8_put(w, p % 32, row); for (int k = 0; k < 33; k++) if (memcmp(w + 128 * k + p % 32 * 4, n.k8 + p / 32 * 4224 + 128 * k + p % 32 * 4, 4)) { printf("FAIL 8-bit pool %u\n", (unsigned)p); bad++; break; }
#else
        sc3_qsab_get(n.pools, p, r);
#endif
        if (memcmp(r, o.pools + p * 128, 256)) { printf("FAIL pool %u at %u\n", (unsigned)p, (unsigned)pos); bad++; } }
    if (np <= 512) { if (memcmp(o.sel, n.sel, v * 4)) { printf("FAIL list at %u\n", (unsigned)pos); bad++; } return; }
    static float s[NP]; float e = 0; for (uint32_t p = 0; p < np; p++) e = fmaxf(e, fabsf(o.sc[p] - n.sc[p])); if (!(e < OFF)) { printf("FAIL scores at %u: off by %f\n", (unsigned)pos, e); bad++; }
    memcpy(s, o.sc, np * 4); qsort(s, np, 4, cmp); static uint8_t in[2][CAP]; memset(in, 0, sizeof in); for (uint32_t i = 0; i < o.st.sel_count; i++) { in[0][o.sel[i]] = 1; in[1][n.sel[i]] = 1; if (i && n.sel[i] <= n.sel[i - 1]) { printf("FAIL order\n"); bad++; break; } }
    for (uint32_t i = 0; i < v; i++) if (in[0][i] != in[1][i]) { if (i >= np * 4 || fabsf(o.sc[i / 4] - s[511]) > 4e-3f) { printf("FAIL row %u at %u is no near tie\n", (unsigned)i, (unsigned)pos); bad++; break; } moved++; } }
static void both(uint32_t pos, uint32_t rep) { for (int i = 0; i < 2048; i++) x[i] = u(1.5f); const int a = old_step(pos, rep), b = new_step(pos, rep); steps++; if (a || b) { printf("FAIL at %u: %d and %d\n", (unsigned)pos, a, b); bad++; return; } same(pos); }
static void fill(uint32_t v) { o.st.magic = SC3_QSA_STATE_MAGIC; o.st.version = 1; o.st.valid = v; o.st.pools = v / 4; o.st.sel_count = v <= 2051 ? v : 0; for (uint32_t i = 0; i < v; i++) { o.meta[2 * i] = o.meta[2 * i + 1] = i; if (i < 2051) o.sel[i] = i; }
    static float f[128] A; for (uint32_t p = 0; p < v / 4 * 4; p++) { if (p % 4 == 0) for (int i = 0; i < 128; i++) f[i] = u(1.7f); sc3_qsa_opt_f32_to_f16(f, o.raw + p * 128); if (p % 4 == 0) sc3_qsa_opt_f32_to_f16(f, o.pools + p / 4 * 128); }
    memcpy(&n, &o, sizeof o); memset(n.pools, 0, sizeof n.pools); for (uint32_t p = 0; p < v / 4; p++)
#ifdef SC3_QWEN4_QSA_Q8
        { memcpy(n.pools + p * 128, o.pools + p * 128, 256); sc3_qsa8_put(n.k8, p, o.pools + p * 128); }
    if (SC3_QSA8_OF(n.pools, CAP) != n.k8) { printf("FAIL layout\n"); exit(4); }
#else
        sc3_qsab_put(n.pools, p, o.pools + p * 128);
#endif
    memset(shadow, 0x33, sizeof shadow); memcpy(shadow, AREA, v / 4 / 32 * BB); }
int main(int ac, char **av) { const int part = ac > 1 ? atoi(av[1]) : 0; SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; for (int i = 0; i < 8; i++) R[i] = gg_ring_init(rm[i], 64); memset(vt + SC3_QSA_OPT_VTCM, 0x5A, 256); S += 7919u * part;
    static uint16_t tb[8192]; for (int i = 0; i < 8192; i++) tb[i] = (uint16_t)(0x3C00u + (rnd() & 0x80FFu)); for (uint32_t i = 0; i < 640; i++) memcpy(i < 512 ? wq + i * 2048 : wk + (i - 512) * 2048, tb + i * 9 + (rnd() & 255), 4096); for (int i = 0; i < 128; i++) { qn[i] = 1 + u(.3f); kn[i] = 1 + u(.3f); }
    for (uint32_t p = 0; p < CAP; p++) if (p < 110 || p > 2040) for (int i = 0; i < 32; i++) { const float a = (float)((p * (i + 1) * 37u) % 6283u) * 1e-3f; rope[p * 64 + i] = cosf(a); rope[p * 64 + 32 + i] = sinf(a); }
    if (part == 0) { fill(2174); for (uint32_t p = 2174; p < 2177; p++) both(p, 0); } /* pool 543 fills block 16 */
    if (part == 1) { fill(2050); for (uint32_t p = 2050; p < 2053; p++) both(p, 0); } /* the first choice */
    if (part == 3) { fill(2303); both(2303, 0); both(2175, 1); both(2176, 0); } /* block 17 filled, then back to where 16 is full again */
    if (part == 5) { fill(2174); o.meta[2 * 5 + 1] = n.meta[2 * 5 + 1] = 9; o.meta[2 * 9 + 1] = n.meta[2 * 9 + 1] = 5; for (uint32_t p = 2174; p < 2177; p++) both(p, 0); } /* two rows have changed places */
    if (part == 4) { fill(2181); both(2177, 1); both(2178, 0); both(2179, 0); } /* back into an open block */
    if (part == 2) { fill(2303); lose = HELD ? 100 : 160 + 3; /* in the scores, or with HELD in the products before them */ for (int i = 0; i < 2048; i++) x[i] = u(1.5f); if (new_step(2303, 0) != -41) { printf("FAIL lost transfer not reported\n"); bad++; } lose = -1; for (int i = 0; i < 8; i++) if (R[i]->push_idx != R[i]->pop_idx) { printf("FAIL transfers left\n"); bad++; }
        n.st = o.st; both(2303, 0); both(2304, 0); }
    for (int i = 0; i < 256; i++) if (vt[SC3_QSA_OPT_VTCM + i] != 0x5A) { printf("FAIL wrote past the block\n"); bad++; break; }
    bad += badshare; printf("%d steps, %d with shared exact scores, %d rows of near ties differ, %d lists the short way\n%s\n", steps, shared, moved, fast, bad || !steps ? "FAIL" : "PASS"); return bad != 0; }
