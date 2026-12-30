/* CPU stand-in for the DSP side of sc3_q4mix_main: repeats the session table
 * checks and answers packets with values derived from input + call state.
 * MOCK_BUG=5 GDN output depends on the session holding FA (the scaling mix-up),
 * 7 chain skips the indexer, 8 chain output off after more than one layer,
 * 17 second session wrong after the other one ran (lost on-chip memory), 18 the rope table, 19 a GDN matrix in extended memory,
 * 6 hyper-connection scatter weights off, 43 to 45 faults of the two-token output layer (a score, the second top, a refusal not made), 46 to 48 of two-token attention (an output, the saved state, a refusal not made), 40 to 42 faults of the two-token mix (second token's block input, its scatter weights, a refusal not made), 1 stale input, 2 lost output, 3 state not restored, 4 input overwritten. */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE 1 /* memfd_create */
#endif
#include <sys/mman.h>
#include <unistd.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdatomic.h>
#include <fcntl.h>
#include "remote.h"
#include "AEEStdErr.h"
#include "rpcmem.h"
#include "dspqueue.h"
#include "sc3session_iface.h"
#include "sc3_session_layout.h"
#include "sc3_kv_rows.h"
static int early_mode(void);
static uint8_t *B[64]; static size_t Z[64]; static int mext[64], mdom[64], fdn[64]; static int nb; /* fdn: the file number of each buffer; the caller's own by remote_register_buf */ static struct sc3_rsp R; static struct sc3_header *H; static int bug; static uint32_t npk;
void rpcmem_init(void) { bug = getenv("MOCK_BUG") ? atoi(getenv("MOCK_BUG")) : 0; }
/* a freed buffer leaves its slot to a later one: the loader takes many small ones and gives them back until its areas begin on 2 MB */
static int slot(void) { for (int i = 0; i < nb; i++) if (!B[i]) return i; if (nb == 64) { fprintf(stderr, "mock: more than 64 buffers\n"); exit(9); } return nb++; }
void *rpcmem_alloc2(int h, uint32_t f, size_t n) { const int i = slot(), fd = memfd_create("area", MFD_CLOEXEC); const size_t len = (n + 4095) & ~4095ul; void *p; if (fd < 0 || ftruncate(fd, (off_t)len) || (p = mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0)) == MAP_FAILED) return NULL; fdn[i] = fd; Z[i] = n; mext[i] = mdom[i] = 0; return B[i] = p; } /* a real file number: the loader's other processes map the work area by it */
static int live(void) { int n = 0; for (int i = 0; i < nb; i++) n += B[i] != NULL; return n; }
void *rpcmem_alloc(int h, uint32_t f, int n) { return rpcmem_alloc2(h, f, (size_t)n); }
void rpcmem_free(void *p) { for (int i = 0; i < nb; i++) if (p && B[i] == p) { munmap(p, (Z[i] + 4095) & ~4095ul); close(fdn[i]); B[i] = NULL; fdn[i] = -1; } }
int rpcmem_to_fd(void *p) { for (int i = 0; i < nb; i++) if (B[i] == p) return fdn[i]; return -1; }
int remote_session_control(uint32_t r, void *d, uint32_t n) { if (r == FASTRPC_GET_EFFECTIVE_DOMAIN_ID) { struct remote_rpc_effective_domain_id *q = d; q->effective_domain_id = q->domain_name_len == 7 && !memcmp(q->domain_name, "nsp1000", 7) ? 100000 : 3; } return 0; }
int remote_handle64_control(remote_handle64 h, uint32_t r, void *d, uint32_t n) { return 0; }
void remote_register_buf(void *p, int n, int fd) { if (fd < 0) return; const int i = slot(); fdn[i] = fd; Z[i] = (size_t)n; B[i] = p; }
static int fd_at(uint32_t i) { return fdn[i]; }
/* the host may ask for its areas in any order: what the session table calls area i is the buffer with the file number given for i, as on the DSP. 0: no such buffer, or it is another area already */
static int place(uint32_t i, int fd) { uint32_t j = i; while (j < (uint32_t)nb && fdn[j] != fd) j++; if (j >= (uint32_t)nb) return 0; if (j == i) return 1;
#define SWAP(T, a) { T x = a[i]; a[i] = a[j]; a[j] = x; }
    SWAP(uint8_t *, B) SWAP(size_t, Z) SWAP(int, mext) SWAP(int, mdom) SWAP(int, fdn) return 1;
#undef SWAP
}
int fastrpc_mmap(int d, int fd, void *a, int o, size_t n, enum fastrpc_map_flags f) { int i = 0; while (i < nb && fd_at((uint32_t)i) != fd) i++; if (i == nb) { if (!a || fd < 0) return 1; i = slot(); fdn[i] = fd; Z[i] = n; B[i] = a; } /* joined memory (sc3_heap_join.h) is not announced before: file number and address come with this call, as for the real driver */ mdom[i] = d; mext[i] = f == FASTRPC_MAP_FD_DELAYED_EXTENDED; return 0; }
int fastrpc_munmap(int d, int fd, void *a, size_t n) { return 0; }
typedef unsigned long qurt_addr_t; typedef size_t qurt_size_t;
#define QURT_MEM_CACHE_FLUSH_INVALIDATE 0
#define QURT_MEM_DCACHE 0
static void qurt_mem_cache_clean(qurt_addr_t a, qurt_size_t n, int o, int t) {}
static uint64_t sc3_align128(uint64_t x) { return (x + 127) & ~127ull; }
static uint64_t gemv_kernels_tiled_tile_bytes(uint32_t m) { return m == 647 ? 576 : m == 650 ? 704 : (m == 670 || m == 736) ? 896 : m == 702 ? 4096 : 0; }
#ifdef MOCK_QUASAR
#define gemv_kernels_tiled_act_bytes tiled_act_bytes /* the engine's own, copied by extract.py */
#else
static uint64_t gemv_kernels_tiled_act_bytes(uint32_t m, uint64_t K) { return K / 32 * (m == 702 ? 4096 : m == 736 ? 1280 : 1024); }
#endif
struct sc3_ctx { const struct sc3_header *hdr; uint8_t *w_base, *s_base, *arena_base[36], *s_bases[4]; uint64_t arena_size[36], arena_va64[36], s_sizes[4], s_size; uint32_t arena_kind[36], n_w_arenas, n_s_arenas, n_mapped; }; /* no vtcm_size: the engine does not know it yet when these checks run */
#undef SC3_S_PTR
#define SC3_S_PTR(c, off) ((c)->s_base + (off))
#define SC3_INIT_FAIL(s) do { *stage = (s); return 1; } while (0)
static void sc3_expect_shape(uint32_t i, uint32_t *R, uint32_t *K) { abort(); } /* Qwen3 sessions only */
#ifndef MOCK_QUASAR
#define sc3_tile_bytes gemv_kernels_tiled_tile_bytes
#define SC3_QK_MODE(m) 0
#endif
#ifdef SC3_STEPS
static uint32_t sc3_qk_more; /* sc3_quasar_kern.h: the opening checks set it */
#endif
#include "real_checks.h"
#define C(x) do { if (!(x)) { printf("MOCK_CHECK_FAIL %s\n", #x); bad++; } } while (0)
static uint64_t al(uint64_t x) { return (x + 127) & ~127ull; }
int engine_iface_open(const char *u, remote_handle64 *h) { *h = 1; return 0; }
int engine_iface_close(remote_handle64 h) { return 0; }
int engine_iface_session_stop(remote_handle64 h, int32_t *a, uint32_t *b, uint32_t *c, uint64 *d) { return 0; }
static uint32_t SARENA = 3; /* the S arena comes last */
#ifdef MOCK_QUASAR
#include "mock_quasar.h"
#else
int engine_iface_session_init_ma(remote_handle64 h, uint64 qid, uint32_t nth, uint32_t f0, uint64 z0, uint32_t f1, uint64 z1, uint32_t f2, uint64 z2,
    uint32_t f3, uint64 z3, uint32_t f4, uint64 z4, uint32_t f5, uint64 z5, uint32_t f6, uint64 z6, uint32_t f7, uint64 z7, uint32_t sf, uint64 sz,
    int32_t *stage, uint32_t *i1, uint32_t *i2, uint32_t *i3, uint32_t *arc, uint32_t *wt, uint64 *vb, uint32_t *vs, uint64 *wv, uint64 *sv) {
    int bad = 0; H = (struct sc3_header *)B[0]; const uint64_t az[4] = { z0, z1, z2, sz };
    const struct sc3_arena *t = (void *)(B[0] + H->ma_arena_table_off); uint64_t ext[64];
    C(H->magic == SC3_MAGIC_ARENA && H->version == SC3_VERSION_MA && H->nth == nth && H->w_size == z0 && H->s_size == sz && H->header_bytes == sizeof *H);
    C(H->vocab == 151936u || H->vocab == 248320u); C(H->cache_mode == 0 && H->out_norm_off == 0);
    for (int i = 0; i < 4; i++) { C(t[i].id == (uint32_t)i && t[i].size == az[i] && t[i].va == 0 && (size_t)az[i] == Z[i]); }
    C((((uint64_t)H->ma_total_hi << 32) | H->ma_total_lo) == z0 + z1 + z2); C(H->n_desc >= 7 * H->moe_n_layers && H->n_desc <= 196);
    for (uint32_t i = 0; i < H->n_desc; i++) {
        const struct sc3_desc *d = &H->desc[i]; const uint32_t m = d->mode;
        const uint64_t tb = m == 647 ? 576 : m == 650 ? 704 : (m == 670 || m == 736) ? 896 : m == 702 ? 4096 : 0;
        ext[i] = m == 510 ? (uint64_t)d->R * (d->K / 32) * 34 : m == 703 ? (uint64_t)d->R * d->K * 2 : 8ull * ((d->R / 8 + 31) / 32) * (d->K / 32) * tb;
        const uint64_t whole = i >= 1 && i <= 3 ? ext[i] * 256 : ext[i];
        C(ext[i] && !(d->blob_off & 127) && (d->arena_id != 0 || d->blob_off >= 131072u) && d->blob_off + whole <= az[d->arena_id]);
        C((uint64_t)d->R * 4 + 4096 <= H->raw_resid_off - H->raw_out_off);
        for (uint32_t j = 0; j < i; j++) C(H->desc[j].arena_id != d->arena_id || H->desc[j].blob_off + ext[j] <= d->blob_off || d->blob_off + ext[i] <= H->desc[j].blob_off);
    }
    if ((H->ma_flags & 0xF0u) == 0xF0u) { /* hand-written extras, all blocks present */
    const struct sc3_moe_layer *ml = (void *)(B[0] + H->moe_tab_off); const uint64_t vec = al(H->moe_tab_off + 64u);
    C(H->moe_tab_off == al(H->ma_arena_table_off + 4 * sizeof *t)); C(vec + 8192 <= 131072); C(ml->layout_tag == 1 && ml->n_experts == 256 && ml->topk == 8 && ml->shexp_gate_arena == 0);
    C(ml->w_scale_bits == 0 || ml->w_scale_bits == 0x3F800000u); C(ml->shexp_gate_vec_off == vec); C(ml->router_desc == 0 && ml->gate_desc == 1 && ml->up_desc == 2 && ml->down_desc == 3);
    C(ml->shexp_gate_desc == 4 && ml->shexp_up_desc == 5 && ml->shexp_down_desc == 6); C(ml->stride_gate == ext[1] && ml->stride_up == ext[2] && ml->stride_down == ext[3]);
    const float *gv = (void *)(B[0] + vec); int nz = 0; for (int i = 0; i < 2048; i++) { nz += gv[i] != 0; if (!isfinite(gv[i])) bad++; } C(nz > 1000);
    const struct sc3_gdn_layer *gl = (void *)(B[0] + H->gdn_tab_off); const struct sc3_fa_layer *fl = (void *)(B[0] + H->fa_tab_off); const struct sc3_qsa_layer *ql = (void *)(B[0] + H->qsa_tab_off);
    C(H->gdn_tab_off >= vec + 8192 && H->fa_tab_off >= H->gdn_tab_off + 64 && H->qsa_tab_off >= H->fa_tab_off + 80 && H->qsa_tab_off + 64 <= 131072u); C(!((H->gdn_tab_off | H->fa_tab_off | H->qsa_tab_off) & 127));
    C(gl->flags == 0 && gl->reserved == 0 && gl->ssm_a_off >= 131072 && gl->ssm_norm_off + 512u <= z0 && gl->conv1d_off + 131072ull <= z1 && gl->state_off + 2097152ull <= z2 && !((gl->conv1d_off | gl->ring_off | gl->state_off) & 127));
    const float *sa = (void *)(B[0] + gl->ssm_a_off); for (int i = 0; i < 32; i++) C(sa[i] < 0);
    const uint64_t pk = 2u * sc3_kv_plane(SC3_KV_K(fl->kv_type), fl->kv_seq_max), pl = 2u * sc3_kv_plane(SC3_KV_V(fl->kv_type), fl->kv_seq_max); C(!((fl->k_cache_off | fl->v_cache_off | fl->rope_tab_off) & 127) && fl->k_cache_off >= gl->state_off + 2097152u && fl->v_cache_off >= fl->k_cache_off + pk);
    C(ql->state_off >= fl->v_cache_off + pl && ql->sel_off + SC3_QSA_MAX_SEL * 4ull <= z2 && !((ql->state_off | ql->raw_off | ql->pool_off | ql->meta_off | ql->score_off | ql->sel_off) & 127));
    C(ql->raw_off + ql->capacity * 256ull <= ql->pool_off && ql->pool_off + ql->capacity * 64ull <= ql->meta_off && ql->meta_off + ql->capacity * 8ull <= ql->score_off && ql->score_off + ql->capacity <= ql->sel_off);
    C(H->desc[ql->iq_desc].R == 512 && H->desc[ql->ik_desc].R == 128 && H->desc[fl->wo_desc].mode == 736 && H->desc[fl->wo_desc].K == 4096);
    C((uint64_t)H->stage_off - H->kv_k_off >= SC3_MOE_TL_BYTES && SC3_GDN_TL_OUT_OFF(H) + 256 * 8192ull <= H->stage_off && H->logits_off + 8200 <= H->zero_off);
    C(H->raw_act_f32_off + 14336 <= H->raw_act_off && H->raw_resid_off + 8192 <= sz);
    }
    static struct sc3_ctx c; const uint64_t slots[8] = { z0, z1, z2 }; int32_t st = SC3_STAGE_OK; uint32_t ar = 0;
    c.w_base = B[0]; c.s_base = c.s_bases[0] = B[3]; c.n_w_arenas = 3; c.n_s_arenas = 1; c.n_mapped = 4; c.s_sizes[0] = sz; for (int i = 0; i < 4; i++) c.arena_base[i] = B[i];
    if (real_checks(&c, nth, 3, 1, z0, sz, slots, 1, &st, &ar)) { printf("ENGINE_CHECK_REFUSED stage=%d arena_rc=%u\n", st, ar); *stage = st; *arc = ar; return 0; }
    printf("ENGINE_CHECKS_OK\n");
    *stage = bad ? 46 : SC3_STAGE_OK; *arc = 0; *vs = 8388608; memset(B[2], 0, Z[2]); return 0;
}
#endif
#ifdef SC3_QWEN4_HC
/* fp64 hyper-connections straight from the packed blobs in the arena */
static float hf(uint16_t h) { int e = h >> 10 & 31, m = h & 1023; double v = e ? ldexp(1024 + m, e - 25) : ldexp(m, -24); return (float)(h >> 15 ? -v : v); }
static double sg(double x) { return 1 / (1 + exp(-x)); }
static void hc_at(const struct sc3_req *r, float *res, float *x, float *inj);
static void hc(const struct sc3_req *r) {
    uint8_t *s = B[SARENA];
#ifdef SC3_TWO_TOK
    if (r->mode > 2u || (r->mode == 2u && r->flags)) { R.status = bug == 42 ? SC3_ST_OK : SC3_ST_BAD_ARG; return; }
    if (r->mode == 2u) { uint8_t *t = s + SC3_HC_TOK_OFF(H); float *x1 = (float *)(t + SC3_HC_TOK_X), *i1 = (float *)(t + SC3_HC_TOK_INJ);
        hc_at(r, (float *)(s + SC3_HC_RES_OFF(H)), (float *)(s + H->raw_act_f32_off), (float *)(s + SC3_HC_INJ_OFF(H))); if (R.status) return;
        hc_at(r, (float *)t, x1, i1); if (bug == 40) x1[9] *= 1.001f; if (bug == 41) i1[2] *= 1.001f; return; }
#endif
    hc_at(r, (float *)(s + SC3_HC_RES_OFF(H)), (float *)(s + H->raw_act_f32_off), (float *)(s + SC3_HC_INJ_OFF(H)));
}
static void hc_at(const struct sc3_req *r, float *res, float *x, float *inj) {
    const struct sc3_hc_site *t = (const struct sc3_hc_site *)(B[0] + H->hc_tab_off) + r->token; uint8_t *s = B[SARENA];
    float *y = (float *)(s + H->raw_out_off);
    if (!(H->ma_flags & SC3_MA_FLAG_HC)) { R.status = SC3_ST_BAD_OP; return; }
    if (r->token >= H->hc_n_sites || r->flags > 1 || (r->flags && t->groups != 9)) { R.status = SC3_ST_BAD_ARG; return; }
    if (r->flags) { for (int i = 0; i < 8192; i++) res[i] += inj[i / 2048] * y[i % 2048]; return; }
    const uint8_t *w = B[t->arena]; const float *g = (const float *)(w + t->gamma_off); static double u[8192]; double a[288] = {0}, lo[256];
    for (int k = 0; k < 4; k++) { double q = 0; for (int i = 0; i < 2048; i++) q += (double)res[k * 2048 + i] * res[k * 2048 + i]; if (!isfinite(q)) { R.status = SC3_ST_GEMV_BAD; R.aux = 55; return; } q = 1 / sqrt(q / 2048 + 1e-6); for (int i = 0; i < 2048; i++) u[k * 2048 + i] = q * res[k * 2048 + i] * g[k * 2048 + i]; }
    for (uint32_t k = 0; k < 256; k++) for (uint32_t gr = 0; gr < t->groups; gr++) { const uint8_t *q = w + t->down_off + (k * t->groups + gr) * 1152u; const float *d = (const float *)(q + 1024); for (int j = 0; j < 32; j++) { double v = 0; for (int c = 0; c < 32; c++) v += (int8_t)q[c * 32 + j] * u[k * 32 + c]; a[gr * 32 + j] += v * d[j]; } }
    for (int i = 0; i < 256; i++) lo[i] = a[i] / 4 * sg(a[i] / 4);
    for (int k = 0; k < 4; k++) inj[k] = t->groups == 9 ? (float)(2 * sg(a[256 + k] / 4)) * (bug == 6 ? 1.001f : 1.f) : 0;
    static double z[2048]; memset(z, 0, sizeof z);
    for (int st = 0; st < 256; st++) for (int j = 0; j < 32; j++) { double v = 0; for (int k = 0; k < 8; k++) { 
#ifdef MOCK_QUASAR
        if (t->reserved[0] == 753u) { const uint8_t *q = w + t->up_off + st * 8704u; uint16_t d; memcpy(&d, q + 8192 + k * 64 + (j < 16 ? 4 * j : 4 * (j - 16) + 2), 2); for (int c = 0; c < 32; c++) v += (double)hf(d) * (int8_t)q[k * 1024 + (c / 16 + c % 16 / 4 * 2) * 128 + 4 * j + c % 4] * lo[k * 32 + c]; continue; }
#endif
        const uint8_t *q = w + t->up_off + (st * 8 + k) * 896u; for (int c = 0; c < 32; c++) { int gg = c >> 2, ps = j * 4 + (c & 3); int n = q[(gg >> 1) * 128 + ps] >> (gg & 1) * 4 & 15, h2 = q[512 + (gg >> 2) * 128 + ps] >> (gg & 3) * 2 & 3; uint16_t d; memcpy(&d, q + 768 + (c >> 4) * 64 + j * 2, 2); v += ((n | h2 << 4) - 32) * (double)hf(d) * lo[k * 32 + c]; } }
        z[(st * 32 + j) % 2048] += u[st * 32 + j] * sg(v) / 4; }
    for (int i = 0; i < 2048; i++) x[i] = (float)z[i];
}
#endif
#ifdef MOCK_QUASAR
/* MOCK_BUG 10: one row of the output matrix wrong; 11: the top token of the last share is missed; 12: scores of a chained call shifted */
static void qhead(const struct sc3_req *r, int shift) {
    struct sc3_req z = *r; z.token = H->head_site; z.flags = 0; z.mode = 0; hc(&z); if (R.status) return;
    const float *xf = (const float *)(B[SARENA] + H->raw_act_f32_off); float *o = (float *)(B[SARENA] + SC3_HEAD_LOGITS_OFF(H)); double x[2048], *y = malloc((size_t)H->vocab * 8); for (int i = 0; i < 2048; i++) x[i] = xf[i];
    qmul(H->head_desc, 0, x, y); if (bug == 10) y[123456] += 40; const uint32_t n = bug == 11 ? H->vocab / 8 : H->vocab; uint32_t t = 0;
    for (uint32_t i = 0; i < H->vocab; i++) o[i] = (float)y[(i + (uint32_t)shift) % H->vocab]; for (uint32_t i = 1; i < n; i++) if (o[i] > o[t]) t = i;
    free(y); R.argmax = t; R.logits_off = (uint32_t)SC3_HEAD_LOGITS_OFF(H); }
#endif
#if defined(MOCK_QUASAR) && defined(SC3_TWO_TOK)
/* two output layers: the second token's buffers are swapped into the usual places for its turn */
static void qhead2(const struct sc3_req *r) {
    uint8_t *s = B[SARENA], *t = s + SC3_HC_TOK_OFF(H); float *lg = (float *)(s + SC3_HEAD_LOGITS_OFF(H)); const size_t lb = (size_t)H->vocab * 4u;
    float *res = (float *)(s + SC3_HC_RES_OFF(H)), *x = (float *)(s + H->raw_act_f32_off); static float keep_res[8192], x0[2048]; float *l0 = malloc(lb);
    qhead(r, 0); if (R.status) { free(l0); return; } const uint32_t first = R.argmax; memcpy(l0, lg, lb); memcpy(x0, x, 8192); memcpy(keep_res, res, 32768); memcpy(res, t, 32768);
    qhead(r, 0); memcpy(res, keep_res, 32768);
    if (!R.status) { memcpy(t + SC3_HC_TOK_X, x, 8192); memcpy(s + SC3_HEAD_TOK_OFF(H), lg, lb); if (bug == 43) ((float *)(s + SC3_HEAD_TOK_OFF(H)))[5] *= 1.001f; R.aux = R.argmax + (bug == 44 ? 1u : 0u); R.argmax = first; }
    memcpy(lg, l0, lb); memcpy(x, x0, 8192); free(l0); }
#endif
int dspqueue_create(int d, uint32_t f, uint32_t a, uint32_t b, dspqueue_callback_t c, dspqueue_callback_t e, void *x, dspqueue_t *q) { return 0; }
int dspqueue_export(dspqueue_t q, uint64_t *i) { return 0; }
int dspqueue_close(dspqueue_t q) { return 0; }
int mock_req(dspqueue_t q, uint32_t f, uint32_t n, struct dspqueue_buffer *b, uint32_t l, const uint8_t *m, uint32_t us) {
    const struct sc3_req *r = (const void *)m; uint8_t *s = B[SARENA]; float *st = (float *)(B[2] + (r->op == SC3_OP_QWEN4_FA_DECODE ? 3000000 : r->op == SC3_OP_QWEN4_QSA_DECODE ? ((const struct sc3_qsa_layer *)(B[0] + H->qsa_tab_off))->state_off : 0)); uint32_t M = 1; float *y = (float *)(s + H->raw_out_off); const float *x = (float *)(s + H->raw_act_f32_off);
    memset(&R, 0, sizeof R); R.dsp_ticks = 1920; R.reserved[0] = 100 * (npk > 400 && bug == 13 ? 900 : 1800); npk++;
#ifdef SC3_QWEN4_HC
    if (r->op == SC3_OP_QWEN4_HC) { hc(r); return 0; }
#endif
#ifdef MOCK_QUASAR
    if (r->op == SC3_OP_QWEN4_HEAD) { if (!(H->ma_flags & SC3_MA_FLAG_HEAD)) R.status = SC3_ST_BAD_OP; else if (r->token || r->flags || r->pos) R.status = SC3_ST_BAD_ARG;
#ifdef SC3_TWO_TOK
        else if (r->mode > 2u) R.status = bug == 45 ? SC3_ST_OK : SC3_ST_BAD_ARG; else if (r->mode == 2u) qhead2(r);
#endif
        else qhead(r, 0); return 0; }
#endif
#if defined(MOCK_QUASAR) && defined(SC3_QWEN4_PLE)
    if (r->op == SC3_OP_QWEN4_PLE) { qple(r); return 0; }
#endif
#if defined(SC3_PP_BATCH) && defined(SC3_QWEN4_PLE)
    if (r->op == SC3_OP_QWEN4_CHAIN_BATCH) { /* one token after the other. MOCK_BUG 65: one residual is off; 66: odd batches refused, as by engines before QUASAR_PREFILL. With MOCK_EARLY a draft is taken as a batch of right tokens (QUASAR_DRAFT_ALL=1), without scores; else refused, as by an engine that knows none */
        const uint32_t only = early_mode() ? 0xFFFFu : ~0u, m = r->mode & only, cap = r->R & only; if (cap > SC3_PP_MAX_M || m < 2u || m > cap || (m & 1u && bug == 66) || SC3_PP_RES_OFF(H, cap) + SC3_PP_CHAIN_BYTES(cap, H->ma_flags) > Z[SARENA]) { R.status = SC3_ST_BAD_ARG; return 0; }
        float *b_ = (float *)(s + SC3_PP_RES_OFF(H, cap)), *e_ = (float *)(s + SC3_PP_ENG_OFF(H, cap)), *r0 = (float *)(s + SC3_HC_RES_OFF(H)); struct sc3_req z = *r; z.op = SC3_OP_QWEN4_CHAIN; z.mode = z.R = z.K = z.resid_scale_bits = 0;
        for (uint32_t t = 0; t < m; t++, z.pos++) { memcpy(r0, b_ + t * 8192u, 32768); if (H->ma_flags & SC3_MA_FLAG_PP_BF16) for (uint32_t i = 0; i < 2048u; i++) { const uint32_t v = (uint32_t)((const uint16_t *)(const void *)e_)[t * 2048u + i] << 16; memcpy(s + SC3_PLE_IN_OFF(H) + i * 4u, &v, 4); } else memcpy(s + SC3_PLE_IN_OFF(H), e_ + t * 2048u, 8192); mock_req(q, 0, 0, NULL, sizeof z, (const uint8_t *)&z, 0); if (R.status) return 0; if (bug == 65 && t == m - 1u) for (int i = 0; i < 2048; i++) r0[i] *= 1.3f; memcpy(b_ + t * 8192u, r0, 32768); }
        return 0; }
#endif
#ifdef SC3_QWEN4_CHAIN
    if (r->op == SC3_OP_QWEN4_CHAIN) {
        const struct sc3_chain_layer *cl = (const struct sc3_chain_layer *)(B[0] + H->chain_tab_off) + r->token; struct sc3_req q0 = *r;
#ifdef MOCK_QUASAR
        const uint32_t with_head = q0.flags & SC3_CHAIN_HEAD; q0.flags &= ~SC3_CHAIN_HEAD;
#endif
        if (!(H->ma_flags & SC3_MA_FLAG_CHAIN)) { R.status = SC3_ST_BAD_OP; return 0; }
        if (!q0.flags || q0.token >= H->chain_n || q0.flags > H->chain_n - q0.token) { R.status = SC3_ST_BAD_ARG; return 0; }
        for (uint32_t i = 0; i < q0.flags; i++) if (cl[i].kind == SC3_CHAIN_FA && q0.pos >= 1024u) { R.status = SC3_ST_POS_RANGE; return 0; }
#ifdef MOCK_QUASAR
        if (with_head && !(H->ma_flags & SC3_MA_FLAG_HEAD)) { R.status = SC3_ST_BAD_ARG; return 0; }
#endif
#if defined(MOCK_QUASAR) && defined(SC3_TWO_TOK)
        /* two tokens: one after the other through the one-token buffers. MOCK_BUG 52: the second residual is off; 53: the second token runs at the first one's position; 54: three tokens are accepted */
        if (q0.mode > 2u || (q0.mode == 2u && q0.R)) { R.status = bug == 54 ? SC3_ST_OK : SC3_ST_BAD_ARG; return 0; }
        if (q0.mode == 2u) { float *r0 = (float *)(s + SC3_HC_RES_OFF(H)), *r1 = (float *)(s + SC3_HC_TOK_OFF(H)), *l0 = (float *)(s + SC3_HEAD_LOGITS_OFF(H)); const size_t lb = (size_t)H->vocab * 4u; static float t0[8192]; static uint8_t e0[8192]; float *keep = with_head ? malloc(lb) : NULL;
            for (uint32_t i = 0; i < q0.flags; i++) if (cl[i].kind == SC3_CHAIN_FA && q0.pos >= 1023u) { R.status = SC3_ST_POS_RANGE; return 0; }
            for (int i = 0; i < 8192; i++) if (!isfinite(r0[i]) || !isfinite(r1[i])) { R.status = SC3_ST_GEMV_BAD; R.aux = 55; R.argmax = q0.token; return 0; }
            struct sc3_req z = *r; z.mode = 0; uint32_t best = 0; memcpy(e0, s + SC3_PLE_IN_OFF(H), 8192);
            for (int n = 0; n < 2; n++) { if (n) { memcpy(t0, r0, 32768); memcpy(r0, r1, 32768); memcpy(s + SC3_PLE_IN_OFF(H), s + SC3_PLE_IN2_OFF(H), 8192); if (keep) memcpy(keep, l0, lb); best = R.argmax; if (bug != 53) z.pos++; }
                mock_req(q, 0, 0, NULL, sizeof z, (const uint8_t *)&z, 0); if (R.status) return 0; }
            memcpy(r1, r0, 32768); memcpy(r0, t0, 32768); memcpy(s + SC3_PLE_IN_OFF(H), e0, 8192); if (bug == 52) r1[9] *= 1.001f;
            if (keep) { memcpy(s + SC3_HEAD_TOK_OFF(H), l0, lb); memcpy(l0, keep, lb); free(keep); R.aux = R.argmax; R.argmax = best; } return 0; }
#endif
        for (uint32_t i = 0; i < q0.flags; i++, cl++) {
#define Q(o, t, p, fl) do { struct sc3_req z = q0; z.op = o; z.token = t; z.pos = p; z.flags = fl; mock_req(q, 0, 0, NULL, sizeof z, (const uint8_t *)&z, 0); \
            if (R.status) { if (R.status == SC3_ST_POS_RANGE) R.status = SC3_ST_GEMV_BAD; R.argmax = q0.token + i; return 0; } } while (0)
#ifdef SC3_QWEN4_PLE
            if (cl->kind == SC3_CHAIN_GDN && cl->flags & SC3_CHAIN_F_PLE && bug != 16) Q(SC3_OP_QWEN4_PLE, 0, 0, 0);
#endif
            Q(SC3_OP_QWEN4_HC, cl->hc_attn, 0, 0);
            if (cl->kind == SC3_CHAIN_GDN) Q(SC3_OP_QWEN4_GDN_DECODE, cl->attn, 0, 0);
            else { if (cl->flags && bug != 7) Q(SC3_OP_QWEN4_QSA_DECODE, cl->attn, q0.pos, 0); Q(SC3_OP_QWEN4_FA_DECODE, cl->attn, q0.pos, 0); }
            Q(SC3_OP_QWEN4_HC, cl->hc_attn, 0, 1); Q(SC3_OP_QWEN4_HC, cl->hc_ffn, 0, 0); Q(SC3_OP_QWEN4_MOE, cl->moe, 0, 0); Q(SC3_OP_QWEN4_HC, cl->hc_ffn, 0, 1);
#undef Q
            if (bug == 8 && i) ((float *)(s + SC3_HC_RES_OFF(H)))[9] *= 1.001f;
        }
#ifdef MOCK_QUASAR
        if (with_head) { qhead(r, bug == 12); if (R.status) R.argmax = q0.token + q0.flags; }
#endif
        return 0;
    }
#endif
#if defined(MOCK_QUASAR) && defined(SC3_TWO_TOK)
    if ((r->op == SC3_OP_QWEN4_QSA_DECODE || r->op == SC3_OP_QWEN4_FA_DECODE) && r->mode) { /* two tokens: one after the other, the second one's buffers swapped in */
        const int ix = r->op == SC3_OP_QWEN4_QSA_DECODE; float *x0 = (float *)(s + H->raw_act_f32_off), *x1 = (float *)(s + SC3_HC_TOK_OFF(H) + SC3_HC_TOK_X), *o1 = (float *)(s + (ix ? SC3_FA_TOK_QN_OFF(H) : SC3_FA_TOK_Y_OFF(H))), *q0 = (float *)(s + H->raw_act_off);
        static float kx[2048], ky[2048], y0[2048]; struct sc3_req z = *r; z.mode = 0; const uint32_t cap = ((const struct sc3_qsa_layer *)(B[0] + H->qsa_tab_off))[r->token].capacity;
        if (r->mode > 2u || r->flags) { R.status = bug == 48 ? SC3_ST_OK : SC3_ST_BAD_ARG; return 0; } if (r->pos + 1u >= cap) { R.status = SC3_ST_POS_RANGE; return 0; }
        const struct sc3_qsa_layer *zl = (const struct sc3_qsa_layer *)(B[0] + H->qsa_tab_off) + r->token; struct sc3_qsa_state *zs = (struct sc3_qsa_state *)(B[zl->cache_arena] + zl->state_off);
        for (int i = 0; i < 2048; i++) if (!isfinite(x0[i]) || !isfinite(x1[i])) { R.status = SC3_ST_GEMV_BAD; R.aux = 55; return 0; }
        if (ix && zs->valid != r->pos) { R.status = SC3_ST_POS_RANGE; R.aux = 62; return 0; }
        memcpy(ky, y, 8192); mock_req(q, f, n, b, l, (const uint8_t *)&z, us); if (R.status) return 0; memcpy(y0, y, 8192); memcpy(kx, x0, 8192); memcpy(x0, x1, 8192); z.pos++; mock_req(q, f, n, b, l, (const uint8_t *)&z, us); memcpy(x0, kx, 8192);
        if (bug == 46 && !ix) y[3] *= 1.001f; if (bug == 47) zs->reserved[0]++; memcpy(o1, y, ix ? 2048 : 8192); if (ix) { memcpy(q0, y0, 2048); memcpy(y, ky, 8192); } else memcpy(y, y0, 8192); return 0; }
#endif
#ifdef MOCK_QUASAR
    if (quasar_op(r)) return 0;
#endif
    if (r->op == SC3_OP_QWEN4_STATE_SYNC && bug != 70) R.aux = SC3_SYNC_SETTLED; /* MOCK_BUG 70: an engine that does not write out postponed updates */
    if (r->op == SC3_OP_QUIT || r->op == SC3_OP_QWEN4_STATE_SYNC) return 0;
    if (r->op == SC3_OP_QWEN4_QSA_DECODE) { if ((float)r->pos != st[1]) { R.status = SC3_ST_POS_RANGE; R.aux = 62; return 0; } }
    if (r->op == SC3_OP_QWEN4_MOE_TOKENLOOP) { M = r->pos; x = (float *)(s + SC3_MOE_TL_ACT_OFF(H)) + r->flags * 2048; y = (float *)(s + SC3_MOE_TL_OUT_OFF(H)) + r->flags * 2048; }
    if (r->op == SC3_OP_QWEN4_GDN_TOKENLOOP) { M = r->pos; x = (float *)(s + SC3_GDN_TL_ACT_OFF(H)) + r->flags * 2048; y = (float *)(s + SC3_GDN_TL_OUT_OFF(H)) + r->flags * 2048; }
    for (uint32_t i = 0; i < M * 2048; i++) if (!isfinite(x[i])) { R.status = SC3_ST_GEMV_BAD; R.aux = 55; return 0; }
    const int state = r->op >= SC3_OP_QWEN4_GDN_DECODE; const int stale = bug == 1 && npk == 90;
    if (state && !(bug == 3 && npk > 175 && npk < 190)) { st[0] += 1 + x[0]; if (r->op == SC3_OP_QWEN4_QSA_DECODE) st[1] = (float)(r->pos + 1); }
    if (!(bug == 2 && npk == 90)) for (uint32_t i = 0; i < M * 2048; i++) y[i] = (stale ? 0.f : x[i]) * 2 + (state ? st[0] : 0);
    if (bug == 5 && (r->op == SC3_OP_QWEN4_GDN_DECODE || r->op == SC3_OP_QWEN4_GDN_TOKENLOOP) && (H->ma_flags & SC3_MA_FLAG_FA)) y[7] += 1e-3f;
    if (bug == 4 && npk == 90) ((float *)x)[5] = 9; return 0;
}
/* a reply that is not there yet: the first two polls after every request find nothing */
static int early_poll(void), early_mode(void); static void early_join(void), late_now(void);
static int mock_polls; int dspqueue_write_early_wakeup_noblock(dspqueue_t q, uint32_t d, uint32_t f) { return 0; }
int dspqueue_read_noblock(dspqueue_t q, uint32_t *f, uint32_t mb, uint32_t *n, struct dspqueue_buffer *b, uint32_t ml, uint32_t *l, uint8_t *m) { if (early_poll() || (!early_mode() && mock_polls++ % 3 < 2)) return AEE_EWOULDBLOCK; early_join(); late_now(); memcpy(m, &R, sizeof R); *l = sizeof R; return 0; }
int dspqueue_read(dspqueue_t q, uint32_t *f, uint32_t mb, uint32_t *n, struct dspqueue_buffer *b, uint32_t ml, uint32_t *l, uint8_t *m, uint32_t us) { early_join(); late_now(); memcpy(m, &R, sizeof R); *l = sizeof R; return 0; }

#if defined(MOCK_QUASAR) && defined(SC3_OP_QWEN4_TWO_STAGE)
/* The output layer in two stages: as the engine answers, with the K truly best tokens as finalists. MOCK_TWO=1: the engine knows the request. MOCK_BUG 80: every third row is not certain; 81: a score is off; 82: the best strip is missing */
#include "../../candidate/engine/sc2/sc3_session_dsp/sc3_twostage_file.h"
static uint32_t ts_k; static int ts_seen; static float ts_span;
static int two_stage_req(const struct sc3_req *r) { const struct sc3_ts_file *f = (const void *)(B[SARENA] + SC3_HEAD_LOGITS_OFF(H)); memset(&R, 0, sizeof R); ts_k = 0;
    if (!getenv("MOCK_TWO") || !*getenv("MOCK_TWO") || !(H->ma_flags & SC3_MA_FLAG_HEAD)) R.status = SC3_ST_BAD_OP;
    else if (r->token && ((r->token & 0x7fffu) > SC3_TS_K || (r->token & 0x7fffu) % 32u || (!(r->token >> 31) && (r->token >> 16 > SC3_TS_TOP || r->token >> 16 >= (r->token & 0x7fffu))) || f->magic != SC3_TS_MAGIC || f->vocab != H->vocab || memcmp(B[r->flags], f, sizeof *f))) R.status = SC3_ST_BAD_ARG; else { ts_k = r->token & 0x7fffu; ts_span = r->token >> 31 ? (float)(r->token >> 16 & 0x7fffu) / 1024.f : 0.f; } return 0; }
static void two_stage_out(void) { float *l = (float *)(B[SARENA] + SC3_HEAD_LOGITS_OFF(H)); const uint32_t n = H->vocab; if (bug == 80 && ++ts_seen % 3 == 0) return;
    static struct sc3_ts_out o; memset(&o, 0, sizeof o); static uint8_t in[65536]; memset(in, 0, sizeof in); static float best[SC3_TS_K]; static uint32_t id[SC3_TS_K]; uint32_t k = 0;
    for (uint32_t i = 0; i < n; i++) { if (k == ts_k && l[i] <= best[k - 1]) continue; uint32_t j = k < ts_k ? k++ : k - 1; for (; j && best[j - 1] < l[i]; j--) { best[j] = best[j - 1]; id[j] = id[j - 1]; } best[j] = l[i]; id[j] = i; }
    if (ts_span > 0.f && k && !(best[0] - ts_span > best[k - 1])) return; /* min-p might keep a token that was left out */
    for (uint32_t i = bug == 82; i < k; i++) { const uint32_t s = id[i] / 32u; if (in[s] || (bug == 82 && s == id[0] / 32u)) continue; in[s] = 1; memcpy(o.v[o.n], l + s * 32u, 128); o.strip[o.n++] = (uint16_t)s; }
    if (bug == 81) o.v[0][3] = best[0] + 1.f + fabsf(best[0]) * .1f; /* also when the scores are large */ o.certain = 1; o.top = o.strip[0] * 32u; float m = o.v[0][0]; for (uint32_t i = 0; i < o.n * 32u; i++) if (o.v[i / 32u][i % 32u] > m) { m = o.v[i / 32u][i % 32u]; o.top = o.strip[i / 32u] * 32u + i % 32u; } const uint32_t was = R.argmax; if (bug != 81 && bug != 82 && (o.top != R.argmax || id[0] != R.argmax)) { printf("MOCK_CHECK_FAIL the best token is %u, the whole matrix says %u\n", o.top, R.argmax); fflush(stdout); R.status = SC3_ST_GEMV_BAD; } /* gcc 16.2.1 made nonsense of the choice above with -ffast-math -fno-finite-math-only; hence -ftrapping-math in mock-build.sh */ R.argmax = o.top; /* as the engine: the best of what it has scored */ if (bug == 81 || bug == 82) fprintf(stderr, "stand-in, fault %d: best %u with %g, reported %u with %g, before %u\n", bug, id[0], best[0], o.top, m, was); memset(l, 0x7E, (size_t)n * 4u); memcpy(l, &o, sizeof o); R.reserved0 = 1; }
#endif
/* MOCK_STATE_CACHE=1: the DSP keeps its own copy of the state arena until a state sync, so what the host writes there before one is lost */
static int cached_req(dspqueue_t q, uint32_t f, uint32_t n, struct dspqueue_buffer *b, uint32_t l, const uint8_t *m, uint32_t us) {
    static int on = -1, dirty; static uint8_t *own; if (on < 0) on = getenv("MOCK_STATE_CACHE") != NULL; if (!on || !(H->ma_flags & SC3_MA_FLAG_QSA)) return mock_req(q, f, n, b, l, m, us);
    const uint32_t a = ((const struct sc3_qsa_layer *)(B[0] + H->qsa_tab_off))->cache_arena; if (!own) own = malloc(Z[a]); if (dirty) memcpy(B[a], own, Z[a]);
    const int rc = mock_req(q, f, n, b, l, m, us); dirty = ((const struct sc3_req *)m)->op != SC3_OP_QWEN4_STATE_SYNC; if (dirty) memcpy(own, B[a], Z[a]); return rc; }
/* MOCK_LOCK=file: two sessions may never have a request open at the same time. With MOCK_EARLY=1 they may: requests run beside the program and wait for each other, as for the fast memory, and the engine knows early
 * requests (SC3_EARLY_*). MOCK_EMPTY=percent (with MOCK_EARLY): layers are not calculated, a request only lasts as long as on the NPU for its size (medians of 2026-12-27, half a session), plus or minus up to so many percent: for the program's waiting, thousands of steps a minute. MOCK_LATE=ms: the first session is so late with every fourth step that the other one's early request comes first. MOCK_STEP=ms: a request lasts at least so long a token, evenly as on the DSP; without it the program, which learns how long to sleep, sends hardly any early. MOCK_BUG 90: such a request is taken all the same; 91: the tag never fits */
static uint32_t early_seen[2]; /* early requests that came in time, and too early */
#include <sys/file.h>
#include <time.h>
#include <unistd.h>
/* Late rows (SC3_ROWS_OFF): rows that are there with the request are spoilt, and the request waits for the number as the engine does; without MOCK_EARLY it is run when somebody asks for the answer. MOCK_LATE_ROWS=0: an engine that does not know them; 1: only for single tokens, as before 2026-12-28. MOCK_BUG 92: does not wait */
static uint32_t rows_seen, rows_seen_b; static int rows_known(uint32_t op) { static int on = -1; if (on < 0) on = getenv("MOCK_LATE_ROWS") ? atoi(getenv("MOCK_LATE_ROWS")) : 2; return op == SC3_OP_QWEN4_CHAIN ? on > 0 : op == SC3_OP_QWEN4_CHAIN_BATCH && on > 1; }
static int rows_late(const uint8_t *m) { const struct sc3_req *r = (const struct sc3_req *)m; return (r->op == SC3_OP_QWEN4_CHAIN || r->op == SC3_OP_QWEN4_CHAIN_BATCH) && r->resid_scale_bits; }
static void rows_spoil(const uint8_t *m) { if (!rows_late(m)) return; const struct sc3_req *const r = (const struct sc3_req *)m; const int batch = r->op == SC3_OP_QWEN4_CHAIN_BATCH; const uint32_t n = r->mode & 0xFFFFu;
    if ((batch ? n > 8u || !(r->mode & SC3_PP_DRAFT) : r->mode == 2u) || !(H->ma_flags & SC3_MA_FLAG_PLE) || !rows_known(r->op)) { printf("MOCK_CHECK_FAIL late rows are not allowed here\n"); fflush(stdout); }
    if (batch) memset(B[SARENA] + SC3_PP_ENG_OFF(H, r->R & 0xFFFFu), 0x5A, (size_t)n * SC3_PP_ENG_B(H->ma_flags)); else memset(B[SARENA] + SC3_PLE_IN_OFF(H), 0x5A, 8192); }
static int rows_wait(const uint8_t *m) { if (!rows_late(m) || bug == 92) return 0; const uint32_t t = ((const struct sc3_req *)m)->resid_scale_bits; volatile uint32_t *const at = (volatile uint32_t *)(B[SARENA] + SC3_ROWS_OFF(H)); rows_seen++; rows_seen_b += ((const struct sc3_req *)m)->op == SC3_OP_QWEN4_CHAIN_BATCH;
    for (int i = 0; i < 50000; i++) { const uint32_t v = *at; if (v == t) { __sync_synchronize(); return 0; } if (v == (t | SC3_ROWS_BAD)) break; usleep(100); } memset(&R, 0, sizeof R); R.status = SC3_ST_GEMV_BAD; R.aux = 47; return 1; }
static int run_req(dspqueue_t q, uint32_t f, uint32_t n, struct dspqueue_buffer *b, uint32_t l, const uint8_t *m, uint32_t us, int early) {
    static uint32_t want; if (((const struct sc3_req *)m)->seq != want++) { memset(&R, 0, sizeof R); R.status = SC3_ST_SEQ; return 0; } /* as the engine: numbers start at 0 */
#if defined(MOCK_QUASAR) && defined(SC3_OP_QWEN4_TWO_STAGE)
    if (((const struct sc3_req *)m)->op == SC3_OP_QWEN4_TWO_STAGE) return two_stage_req((const struct sc3_req *)m);
#endif
    static int fd = -2; if (fd == -2) fd = getenv("MOCK_LOCK") ? open(getenv("MOCK_LOCK"), O_RDWR | O_CREAT, 0644) : -1;
    if (fd < 0) { if (rows_wait(m)) return 0; const int rc = cached_req(q, f, n, b, l, m, us); if (rows_known(((const struct sc3_req *)m)->op)) R.reserved[5] = SC3_ROWS_DID; return rc; }
    if (flock(fd, early ? LOCK_EX : LOCK_EX | LOCK_NB)) { printf("MOCK_CHECK_FAIL two sessions at once\n"); fflush(stdout); return 1; }
    const pid_t me = getpid(); pid_t was = 0; if (pread(fd, &was, sizeof was, 0) != sizeof was) was = me; pwrite(fd, &me, sizeof me, 0);
    const struct sc3_req *const e = (const struct sc3_req *)m; const int may = early && (e->op == SC3_OP_QWEN4_CHAIN || e->op == SC3_OP_QWEN4_CHAIN_BATCH), batch = e->op == SC3_OP_QWEN4_CHAIN_BATCH; volatile uint32_t *const tag = early ? (volatile uint32_t *)(B[SARENA] + SC3_EARLY_OFF(H)) : NULL;
    if (may && e->K & SC3_EARLY_WAITS && *tag != SC3_EARLY_OF(batch, e->K, e->pos)) { early_seen[1]++; if (bug != 90) { memset(&R, 0, sizeof R); R.status = SC3_ST_NOT_READY; R.reserved[4] = SC3_EARLY_DID; flock(fd, LOCK_UN); return 0; } }
    struct timespec e0; clock_gettime(CLOCK_MONOTONIC, &e0);
    int rc = 0; static int empty = -1; if (empty < 0) empty = getenv("MOCK_EMPTY") ? atoi(getenv("MOCK_EMPTY")) : -2;
    if (may && empty >= 0) { static const double T[9] = { 0, 12100, 16700, 18400, 19900, 22200, 23200, 26400, 30300 }; static uint32_t r = 7; r = r * 1103515245u + 12345u; const uint32_t z = batch ? e->mode & 0xFFFFu : 1u; const double t = (z > 8u ? 30300. * z / 8 : T[z]) * (1 + empty * .01 * ((double)(r >> 16 & 1023u) / 511.5 - 1));
        const long at = e0.tv_nsec + (long)(t * 1e3); const struct timespec to = { e0.tv_sec + at / 1000000000L, at % 1000000000L }; memset(&R, 0, sizeof R); clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &to, NULL); R.dsp_ticks = (uint64_t)(t * 19.2); }
    else if (!rows_wait(m)) rc = cached_req(q, f, n, b, l, m, us);
    if (rows_known(e->op)) R.reserved[5] = SC3_ROWS_DID;
    if (may && getenv("MOCK_STEP")) { const long ms = atol(getenv("MOCK_STEP")) * (batch ? (long)(e->mode & 0xFFFFu) : 1L); e0.tv_sec += ms / 1000; e0.tv_nsec += ms % 1000 * 1000000L; if (e0.tv_nsec >= 1000000000L) { e0.tv_nsec -= 1000000000L; e0.tv_sec++; } clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &e0, NULL); }
    if (may && !rc) { early_seen[0] += (e->K & SC3_EARLY_WAITS) != 0u; if (e->K & SC3_EARLY_PASS && !R.status) *tag = SC3_EARLY_OF(batch, e->K, e->pos) + (bug != 91); R.reserved[4] = SC3_EARLY_DID; }
    if (bug == 17 && was != me && ((const struct sc3_req *)m)->op == SC3_OP_QWEN4_CHAIN && (H->ma_flags & SC3_MA_FLAG_HEAD)) ((float *)(B[SARENA] + SC3_HEAD_LOGITS_OFF(H)))[77] *= 1.0001f;
#if defined(MOCK_QUASAR) && defined(SC3_OP_QWEN4_TWO_STAGE)
    { const struct sc3_req *z = (const struct sc3_req *)m; if (!rc && ts_k && !R.status && z->op == SC3_OP_QWEN4_CHAIN && z->flags & SC3_CHAIN_HEAD && z->mode != 2u) two_stage_out(); }
#endif
    flock(fd, LOCK_UN); return rc; }
#include <pthread.h>
#include <time.h>
static struct { pthread_t t; int open, rc; _Atomic int done; dspqueue_t q; struct sc3_req r; } ev;
static int early_mode(void) { static int on = -1; if (on < 0) on = getenv("MOCK_EARLY") != NULL; return on; }
static void *early_thread(void *a) { (void)a; static uint32_t turn; const char *late = getenv("MOCK_LATE");
    if (late && !(H->ma_flags & SC3_MA_FLAG_HEAD) && ev.r.K & SC3_EARLY_PASS && ++turn % 4u == 0u) { const long ms = atol(late); const struct timespec t = { ms / 1000, ms % 1000 * 1000000L }; nanosleep(&t, NULL); }
    ev.rc = run_req(ev.q, 0, 0, NULL, sizeof ev.r, (const uint8_t *)&ev.r, 0, 1); atomic_store(&ev.done, 1); return NULL; }
static int early_poll(void) { return early_mode() && ev.open && !atomic_load(&ev.done); }
static void early_join(void) { if (ev.open) { pthread_join(ev.t, NULL); ev.open = 0; if (ev.rc) { printf("MOCK_CHECK_FAIL request rc %d\n", ev.rc); fflush(stdout); } } }
static void early_told(void) { if (rows_seen) { printf("STAND-IN late rows: %u, %u of them for drafts\n", rows_seen, rows_seen_b); fflush(stdout); } if (early_seen[0] || early_seen[1]) { printf("STAND-IN early requests: %u done, %u came too early\n", early_seen[0], early_seen[1]); fflush(stdout); } }
static struct sc3_req late_q; static int late_on; static void late_now(void) { if (!late_on) return; late_on = 0; if (run_req(NULL, 0, 0, NULL, sizeof late_q, (const uint8_t *)&late_q, 0, 0)) { printf("MOCK_CHECK_FAIL late request\n"); fflush(stdout); } }
int dspqueue_write(dspqueue_t q, uint32_t f, uint32_t n, struct dspqueue_buffer *b, uint32_t l, const uint8_t *m, uint32_t us) {
    if (((const struct sc3_req *)m)->op == SC3_OP_QUIT) early_told();
    rows_spoil(m); if (!early_mode()) { if (!rows_late(m) || bug == 92) return run_req(q, f, n, b, l, m, us, 0); memcpy(&late_q, m, sizeof late_q); late_on = 1; return 0; }
    early_join(); ev.q = q; memcpy(&ev.r, m, sizeof ev.r); atomic_store(&ev.done, 0); ev.open = 1;
    if (pthread_create(&ev.t, NULL, early_thread, NULL)) { ev.open = 0; return 1; } return 0; }
