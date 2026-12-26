/* Stand-in for the DSP: answers session packets. MOCK_IDS = file with the token sequence it "knows": at position p it favours ids[p+1].
 * It checks every packet: positions in order, embedding present, sequence as expected (MOCK_FREE=1 lifts that last check, for sampling).
 * MOCK_BUG: badstatus | wrongargmax | nan | stoprc | slow | noopen */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdarg.h>
#include <unistd.h>
#include "remote.h"
#include "rpcmem.h"
#include "AEEStdErr.h"
#include "dspqueue.h"
#ifdef SC3_UNIVERSAL
#define engine_iface_session_init_ma hide_ma
#define engine_iface_session_add_arenas hide_add
#include "sc3session_iface.h"
#undef engine_iface_session_init_ma
#undef engine_iface_session_add_arenas
#else
#include "sc3session_iface.h"
#endif
#include "sc3_session_layout.h"
static uint8_t *B[4]; static size_t Z[4]; static int nb; static struct sc3_rsp R; static uint32_t have, ids[4096], n_ids, next_pos, pk; static uint64_t seen;
static int bug(const char *s) { const char *b = getenv("MOCK_BUG"); return b && !strcmp(b, s); }
void rpcmem_init(void) {} void rpcmem_deinit(void) {}
void *rpcmem_alloc2(int h, uint32_t f, size_t n) { (void)h; (void)f; Z[nb] = n; return B[nb++] = aligned_alloc(4096, (n + 4095) & ~4095ul); }
void *rpcmem_alloc(int h, uint32_t f, int n) { return rpcmem_alloc2(h, f, (size_t)n); }
void rpcmem_free(void *p) { free(p); } int rpcmem_to_fd(void *p) { for (int i = 0; i < nb; i++) if (B[i] == p) return 100 + i; return -1; }
int remote_session_control(uint32_t r, void *d, uint32_t n) { (void)r; (void)d; (void)n; return 0; }
int remote_system_request(system_req_payload *q) { (void)q; return -1; }
int remote_handle64_control(remote_handle64 h, uint32_t r, void *d, uint32_t n) { (void)h; (void)r; (void)d; (void)n; return 0; }
int fastrpc_mmap(int d, int fd, void *a, int o, size_t n, enum fastrpc_map_flags f) { (void)d; (void)fd; (void)a; (void)o; (void)n; (void)f; return 0; }
int fastrpc_munmap(int d, int fd, void *a, size_t n) { (void)d; (void)fd; (void)a; (void)n; return 0; }
int ioctl(int fd, unsigned long r, ...) { (void)fd; (void)r; return 0; } /* dma-buf cache sync */
int engine_iface_open(const char *u, remote_handle64 *h) { (void)u; *h = 1; return bug("noopen") ? 0x8000040d : 0; } int engine_iface_close(remote_handle64 h) { (void)h; return 0; }
AEEResult engine_iface_ping(remote_handle64 h, uint32 x, uint32 *y) { (void)h; *y = x * 2654435761u + 1u; return 0; }
/* MOCK_DUMP: what the engine would receive, the same text for every build: header fields by name, hashes of the weights and the state area */
static uint64_t fnv(const uint8_t *p, size_t n) { uint64_t h = 1469598103934665603ull, w; for (; n >= 8; p += 8, n -= 8) { memcpy(&w, p, 8); h = (h ^ w) * 1099511628211ull; h ^= h >> 29; } while (n--) h = (h ^ *p++) * 1099511628211ull; return h; }
static void dump(const char *path) {
    FILE *f = fopen(path, "w"); const struct sc3_header *h = (const struct sc3_header *)B[0]; if (!f) return;
#define F(x) fprintf(f, #x " %u\n", h->x);
    F(magic) F(version) F(nth) F(w_size) F(s_size) F(n_layer) F(n_desc) F(d_model) F(n_head) F(n_kv_head) F(head_dim) F(ffn_dim) F(vocab) F(seq_max) F(eps_bits) F(theta_bits) F(kv_blocks) F(kv_layout) F(kv_type) F(cache_mode) F(vtcm_need_force) F(vtcm_need_host) F(kv_table_off) F(trig_off) F(zero_off) F(raw_act_f32_off) F(out_norm_off)
    for (uint32_t i = 0; i < SC3_N_DESC; i++) fprintf(f, "desc %u: %u %u %u %u %u\n", i, h->desc[i].mode, h->desc[i].R, h->desc[i].K, h->desc[i].blob_off, h->desc[i].arena_id);
    for (uint32_t i = 0; i < SC3_N_LAYER; i++) fprintf(f, "norm %u: %u %u %u %u\n", i, h->attn_norm_off[i], h->ffn_norm_off[i], h->q_norm_off[i], h->k_norm_off[i]);
    for (uint32_t i = 0; i < SC3_ROWCACHE_SLOTS; i++) fprintf(f, "row %u: %u\n", i, h->rowcache_ids_hdr[i]);
    const uint8_t *e = (const uint8_t *)(h + 1); uint32_t dirty = 0; while (e < B[0] + 131072) dirty += *e++ != 0;
    fprintf(f, "header_size_ok %d\nreserve_dirty %u\nweights %016llx %zu\nstate %016llx %zu\n", h->header_bytes == sizeof *h && sizeof *h <= 131072, dirty, (unsigned long long)fnv(B[0] + 131072, Z[0] - 131072), Z[0], (unsigned long long)fnv(B[1], Z[1]), Z[1]); fclose(f); }
#ifdef SC3_UNIVERSAL /* a Qwen3 session never uses these */
AEEResult engine_iface_session_init_ma(remote_handle64 h, ...) { (void)h; abort(); } AEEResult engine_iface_session_add_arenas(remote_handle64 h, ...) { (void)h; abort(); }
#endif
AEEResult engine_iface_session_init(remote_handle64 h, uint64 q, uint32 nth, uint32 wf, uint64 wz, uint32 sf, uint64 sz, int32 *st, uint32 *a, uint32 *b, uint32 *c, uint32 *d, uint32 *t, uint64 *vb, uint32 *vs, uint64 *wv, uint64 *sv) {
    (void)h; (void)q; (void)nth; (void)wf; (void)sf; FILE *f = fopen(getenv("MOCK_IDS"), "r"); while (f && n_ids < 4096 && fscanf(f, "%u,", &ids[n_ids]) == 1) n_ids++; if (f) fclose(f); if (getenv("MOCK_DUMP")) dump(getenv("MOCK_DUMP"));
    *a = *b = *c = *d = 0; *t = 7; *vb = 1; *vs = 8388608; *wv = 0x10000000; *sv = 0x10000000 + wz; *st = wz == Z[0] && sz == Z[1] && n_ids ? 8 : 43; return 0; }
AEEResult engine_iface_session_stop(remote_handle64 h, int32 *a, uint32 *b, uint32 *c, uint64 *p) { (void)h; *a = bug("stoprc") ? 5 : 0; *b = *c = 0; *p = seen; return 0; }
AEEResult engine_iface_session_stats(remote_handle64 h, uint64 *ps, uint64 *ls, uint32 *t, uint32 *al, uint32 *le, uint64 *bp, uint64 *gr, uint64 *fp, uint64 *tc, uint64 *tt, uint64 *gc, uint64 *gb, uint32 *cb, uint32 *ft) {
    (void)h; *ps = seen; *ls = seen; *t = 7; *al = 1; *le = 0; *bp = *gr = *fp = *tt = *gb = 0; *cb = *ft = 0; *tc = next_pos; *gc = 197ull * next_pos; return 0; }
int dspqueue_create(int d, uint32_t f, uint32_t a, uint32_t b, dspqueue_callback_t c, dspqueue_callback_t e, void *x, dspqueue_t *q) { (void)d; (void)f; (void)a; (void)b; (void)c; (void)e; (void)x; *q = (dspqueue_t)&R; return 0; }
int dspqueue_export(dspqueue_t q, uint64_t *i) { (void)q; *i = 1; return 0; } int dspqueue_close(dspqueue_t q) { (void)q; return 0; }
static uint32_t mix(uint32_t x) { x ^= x >> 16; x *= 0x45d9f3bu; x ^= x >> 16; x *= 0x45d9f3bu; return x ^ x >> 16; }
int dspqueue_write(dspqueue_t q, uint32_t f, uint32_t n, struct dspqueue_buffer *b, uint32_t l, const uint8_t *m, uint32_t us) {
    (void)q; (void)f; (void)n; (void)b; (void)l; (void)us; struct sc3_req r; memcpy(&r, m, sizeof r); const struct sc3_header *H = (const void *)B[0]; memset(&R, 0, sizeof R); R.seq = r.seq; R.op = r.op; seen++; have = 1; pk++;
    if (r.op == SC3_OP_QUIT) return 0;
    if (bug("slow")) usleep(20000);
    const int pf = r.op == SC3_OP_PREFILL_BATCH; const uint32_t M = pf ? r.token : 1; int bad = r.pos != next_pos || M < 1 || M > 64 || !(r.flags & SC3_FLAG_LIVE_EMB) || r.pos + M > SC3_SEQ_MAX;
    for (uint32_t i = 0; i < M && !bad; i++) { float *e = (float *)(B[1] + (pf ? H->raw_out_off + i * 8192u : H->stage_emb_off)); double s = 0; for (int k = 0; k < 2048; k++) s += (double)e[k] * e[k]; bad |= !(s > 0) || !isfinite(s); memset(e, 0, 8192); }
    if (!pf && !getenv("MOCK_FREE") && r.token != ids[r.pos]) { bad = 1; fprintf(stderr, "mock: position %u got token %u, expected %u\n", r.pos, r.token, ids[r.pos]); }
    if (bad || (bug("badstatus") && pk == 6)) { R.status = 9; return 0; }
    next_pos += M; const uint32_t last = next_pos - 1, off = H->logits_off + (last & 1) * SC3_VOCAB * 4, want = last + 1 < n_ids ? ids[last + 1] : 0; float *y = (float *)(B[1] + off);
    const uint32_t key = pf ? last : r.token * 31u + last; for (uint32_t i = 0; i < SC3_VOCAB; i++) y[i] = (float)(mix(i ^ mix(key)) % 1000u) * 0.01f; y[want] = 14.f;
    R.argmax = want; for (uint32_t i = 0; i < SC3_VOCAB; i++) if (y[i] > y[R.argmax]) R.argmax = i;
    if (bug("nan") && pk == 6) y[77] = NAN;
    if (bug("wrongargmax") && pk == 6) R.argmax ^= 1;
    R.logits_off = off; R.dsp_ticks = 192000; R.tokens_done = next_pos; R.gemv_calls = 197ull * next_pos; return 0;
}
int dspqueue_read(dspqueue_t q, uint32_t *f, uint32_t mb, uint32_t *n, struct dspqueue_buffer *b, uint32_t ml, uint32_t *l, uint8_t *m, uint32_t us) { (void)q; (void)f; (void)mb; (void)n; (void)b; (void)ml; (void)us; if (!have) return AEE_EEXPIRED; have = 0; memcpy(m, &R, sizeof R); *l = sizeof R; return 0; }
int dspqueue_read_noblock(dspqueue_t q, uint32_t *f, uint32_t mb, uint32_t *n, struct dspqueue_buffer *b, uint32_t ml, uint32_t *l, uint8_t *m) { return dspqueue_read(q, f, mb, n, b, ml, l, m, 0); }
