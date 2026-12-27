/* own.sh: the engine's own drafting request (sc3_dflash2_req.inc) with the drafter's memory at the end of the work area and in an area of its own (SC3_DF2_OWN). Every place it takes must lie in the right
 * one, the host must find the answer where he_draft.h looks, and with an area of its own the shared work area must stay as it is, to the byte. Then which headers are refused. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <malloc.h>
#include <stdatomic.h>
#include "sc3_session_layout.h"
#include "sc3_dflash2.h"
#define SC3_P3_NWORKERS 7u
#define SC3_PP_STALL 1000000ull
#ifndef SC3_QWEN4_LEAN_CACHE
#define SC3_QWEN4_LEAN_CACHE 1
#endif
struct sc3_ctx { const struct sc3_header *hdr; uint8_t *s_base, *arena_base[8], *vtcm_base; uint64_t s_size, arena_size[8]; uint32_t arena_kind[8], n_w_arenas, pool_created, nth, vtcm_size, vtcm_rctx, last_act_mode; struct sc3_df2 *df2; atomic_ullong guard_refusals; atomic_uint bad_packets, gemv_bad, pool_active; };
static int bad; static const uint8_t *lo, *hi; static uint64_t out_n;
#define CK(x, ...) do { if (!(x)) { if (bad++ < 12) { printf("FAIL " __VA_ARGS__); printf("\n"); } } } while (0)
uint8_t *sc3_s_ptr(const struct sc3_ctx *c, uint64_t off) { CK(off < c->s_size, "behind the work area"); return c->s_base + off; }
static int in(const void *p, uint64_t n) { return (const uint8_t *)p >= lo && (const uint8_t *)p + n <= hi; }
static uint64_t HAP_perf_get_qtimer_count(void) { return 0; } static int HAP_compute_res_hmx_lock(uint32_t c) { (void)c; return 0; } static int HAP_compute_res_hmx_unlock(uint32_t c) { (void)c; return 0; } static int sc3_moeo_drain(dma_ring *r) { (void)r; return 0; }
static void sc3_lean_in(const void *p, size_t n) { CK(in(p, n), "input of %zu bytes outside", n); } static void sc3_lean_out(const void *p, size_t n) { CK(in(p, n), "results of %zu bytes outside", n); out_n += n; }
static int sc3_moe_slice_va(struct sc3_ctx *c, const struct sc3_desc *d, uint64_t o, uint64_t *va) { *va = (uint64_t)(uintptr_t)c->arena_base[d->arena_id] + d->blob_off + o; return 0; } static void sc3_moe_pool_wake(struct sc3_ctx *c) { (void)c; }
int sc3_df2_file_ok(const struct sc3_df2_file *f, uint64_t b) { return f->bytes == b && f->vocab == 1024u; } int sc3_df2_reset(struct sc3_df2 *o) { (void)o; return 0; } int sc3_df2_poll(struct sc3_df2 *o, dma_ring *r, uint32_t t) { (void)o; (void)r; (void)t; return 2; } void sc3_df2_fail(struct sc3_df2 *o, int rc) { (void)o; (void)rc; }
static int sc3_tok_phase(struct sc3_ctx *c, uint32_t kind) { struct sc3_df2 *o = c->df2; CK(kind == 55u, "kind"); /* the threads' work: touches everything it was given */
    CK(in(o->taps, SC3_DF2_TAP_BYTES) && in((void *)(uintptr_t)o->kv, SC3_DF2_KV_BYTES) && in(o->emb, 16384) && in(o->cs, 8192) && in(o->ids, 512) && in(o->score, 512) && in(o->gate, 8192), "a place outside"); CK((const uint8_t *)o->taps == lo && o->kv == (uint64_t)(uintptr_t)lo + SC3_DF2_TAP_BYTES, "order of the places"); CK(!((uintptr_t)o->taps & 4095u) && !(o->kv & 127u), "alignment");
    CK(o->emb[0] == 3.f && o->cs[1] == 5.f && ((const float *)lo)[7] == 9.f, "inputs"); memset((void *)(uintptr_t)o->kv, 0x5A, SC3_DF2_KV_BYTES); for (int i = 0; i < 128; i++) { o->ids[i] = 7u + i; o->score[i] = i; } for (int i = 0; i < 2048; i++) o->gate[i] = 1.f + i; return 0; }
#include "sc3_dflash2_req.inc"
int main(void) {
    static struct sc3_header h; static struct sc3_ctx C, *c = &C; const uint64_t main_n = 1u << 20; h.vocab = 1024u; h.head_desc = 0; h.desc[0] = (struct sc3_desc){ .R = 1024u, .K = 2048u, .mode = 753u, .arena_id = 1u };
    for (int own = 0; own < 2; own++) {
        const uint64_t sn = main_n + (own ? SC3_DF2_AREA : SC3_DF2_AREA); uint8_t *s = aligned_alloc(4096, sn), *a = aligned_alloc(4096, SC3_DF2_AREA), *w = aligned_alloc(4096, 65536), *file = aligned_alloc(4096, 65536); memset(s, 0xC3, sn); memset(a, 0, SC3_DF2_AREA); memset(file, 0, 65536);
        memset(c, 0, sizeof *c); h.s_size = (uint32_t)sn; h.ma_flags = SC3_MA_FLAG_DF2 | SC3_MA_FLAG_HEAD | (own ? SC3_MA_FLAG_DF2_OWN : 0u); c->hdr = &h; c->s_base = s; c->s_size = sn; c->pool_created = 7; c->nth = 8;
        c->arena_base[0] = c->arena_base[1] = w; c->arena_base[2] = file; c->arena_size[2] = 65536; c->arena_base[3] = a; c->arena_size[3] = SC3_DF2_AREA; c->arena_kind[3] = SC3_ARENA_KIND_W_NORMAL; c->n_w_arenas = own ? 4 : 3;
        CK(!SC3_DF2_OWN_BAD(c) && SC3_S_END(c) == (own ? sn : main_n), "own %d: where the rest ends", own);
        lo = own ? a : s + main_n; hi = lo + SC3_DF2_AREA; uint8_t *io = own ? a + (SC3_DF2_IO_OFF(&h) - SC3_DF2_TAP_OFF(&h)) : s + SC3_DF2_IO_OFF(&h); /* as he_draft.h */
        struct sc3_df2_file *f = (void *)file; f->bytes = 65536; f->vocab = 1024u; memcpy(io, file, 4096); ((float *)(io + SC3_DF2_IO_EMB))[0] = 3.f; ((float *)(io + SC3_DF2_IO_CS))[1] = 5.f; ((float *)lo)[7] = 9.f;
        struct sc3_req q = { .token = 5u + 256u * 3u, .pos = 40u, .flags = 2u, .R = 8u }; struct sc3_rsp r; memset(&r, 0, sizeof r); r.status = SC3_ST_OK; out_n = 0; sc3_df2_request(c, &q, &r);
        CK(r.status == SC3_ST_OK && out_n, "own %d: status %d aux %u", own, r.status, r.aux); CK(((uint32_t *)(io + SC3_DF2_IO_IDS))[5] == 12u && ((float *)(io + SC3_DF2_IO_SCORE))[9] == 9.f && ((float *)(io + SC3_DF2_IO_GATE))[100] == 101.f, "own %d: the host does not find the answer", own);
        uint64_t n = 0; for (uint64_t i = 0; i < (own ? sn : main_n); i++) n += s[i] != 0xC3; CK(!n, "own %d: %llu bytes of the rest changed", own, (unsigned long long)n);
        q.flags = c->n_w_arenas; r.status = SC3_ST_OK; sc3_df2_request(c, &q, &r); CK(r.status == SC3_ST_BAD_ARG, "an area that is not there accepted");
        if (own) { const uint32_t k = h.ma_flags; h.ma_flags = k & ~SC3_MA_FLAG_DF2; CK(SC3_DF2_OWN_BAD(c), "own area without a drafter accepted"); h.ma_flags = k; c->arena_size[3]--; CK(SC3_DF2_OWN_BAD(c), "too small an area accepted"); c->arena_size[3]++; c->arena_kind[3] = SC3_ARENA_KIND_W_EXT; CK(SC3_DF2_OWN_BAD(c), "extended memory accepted"); c->arena_kind[3] = SC3_ARENA_KIND_W_NORMAL; CK(!SC3_DF2_OWN_BAD(c), "a good one refused"); }
        free(c->df2); free(s); free(a); free(w); free(file); }
    printf("%s\n", bad ? "FAIL" : "PASS"); return bad != 0; }
