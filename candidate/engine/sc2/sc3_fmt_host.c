/* See sc3_fmt_host.h. */
#define _GNU_SOURCE 1
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <pthread.h>
#include <stdatomic.h>
#include <sys/mman.h>
#define GGML_COMMON_IMPL_C 1
#include "ggml-quants.h"
#include "ggml-impl.h"
#include "sc3_fmt_pack.h"
#include "sc3_fmt_host.h"
#define HDR_BYTES 131072u
#define SCALED(m) ((m) == 685 || (m) == 719) /* SC3_QK_ROW_SCALED */
#define CHUNK 1024u /* rows per packing step, a multiple of 32 */
static struct { sc3_gguf_t g; const uint8_t *map; const sc3_tensor_t *t[SC3_N_DESC], *nt[SC3_N_LAYER][4], *outn, *emb, *sc[SC3_N_DESC]; place p[SC3_N_DESC]; struct sc3_desc d[SC3_N_DESC]; uint32_t noff[SC3_N_LAYER][4], outoff; uint64_t bytes; } F;
static const char *const kind[SC3_DK_NKIND] = { "attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down" }, *const norm[4] = { "attn_norm", "ffn_norm", "attn_q_norm", "attn_k_norm" };
static const uint32_t want_r[SC3_DK_NKIND] = { SC3_N_HEAD * SC3_HEAD_DIM, SC3_N_KV_HEAD * SC3_HEAD_DIM, SC3_N_KV_HEAD * SC3_HEAD_DIM, SC3_D_MODEL, SC3_FFN_DIM, SC3_FFN_DIM, SC3_D_MODEL };
static const sc3_tensor_t *find(const char *n) { for (uint64_t i = 0; i < F.g.n_tensors; i++) if (!strcmp(F.g.tensors[i].name, n)) return F.g.tensors + i; return NULL; }
static int no(const char *n, const char *why) { printf("SC3FMT_REFUSE %s: %s\n", n, why); fflush(stdout); return -1; }
static uint32_t take(uint64_t n) { const uint64_t o = F.bytes; F.bytes = (F.bytes + n + 127u) & ~127ull; return (uint32_t)o; }
int sc3_fmt_open(const char *gguf, int compact) {
    char e[400], n[96]; int nsc = 0; memset(&F, 0, sizeof F); g_compact = compact; F.bytes = HDR_BYTES;
    if (sc3_parse_gguf_q1b(gguf, &F.g, e, sizeof e)) return no(gguf, e);
    if (F.g.has_split && F.g.split_count > 1) return no(gguf, "split into several files");
    const int fd = open(gguf, O_RDONLY); if (fd < 0) return no(gguf, "cannot open");
    F.map = mmap(NULL, F.g.file_size, PROT_READ, MAP_PRIVATE, fd, 0); close(fd); if (F.map == MAP_FAILED) { F.map = NULL; return no(gguf, "cannot map"); }
    for (uint64_t i = 0; i < F.g.n_tensors; i++) { const sc3_tensor_t *t = F.g.tensors + i; const size_t l = strlen(t->name); if (l > 6 && !strcmp(t->name + l - 6, ".scale")) nsc++; }
    F.emb = find("token_embd.weight"); F.outn = find("output_norm.weight");
    if (!F.emb || F.emb->ndims != 2 || F.emb->dims[0] != SC3_D_MODEL || F.emb->dims[1] != SC3_VOCAB || kp(F.emb->type_id) < 0 || F.emb->type_id == 40 || F.emb->type_id == 43) return no("token_embd.weight", "missing, not Qwen3-1.7B's shape, or in a format without row lookup");
    if (find("blk.28.attn_norm.weight")) return no("blk.28", "more layers than Qwen3-1.7B");
    for (uint32_t L = 0; L < SC3_N_LAYER; L++) for (int k = 0; k < 4; k++) { snprintf(n, sizeof n, "blk.%u.%s.weight", L, norm[k]); const sc3_tensor_t *t = F.nt[L][k] = find(n); const uint32_t w = k < 2 ? SC3_D_MODEL : SC3_HEAD_DIM;
        if (!t || t->type_id != 0 || t->ndims != 1 || t->dims[0] != w) return no(n, "missing, or not F32 of Qwen3-1.7B's length"); F.noff[L][k] = take(w * 4ull); }
    if (!F.outn || F.outn->type_id != 0 || F.outn->ndims != 1 || F.outn->dims[0] != SC3_D_MODEL) return no("output_norm.weight", "missing, or not F32 of Qwen3-1.7B's length");
    F.outoff = take(SC3_D_MODEL * 4ull);
    for (uint32_t i = 0; i < SC3_N_DESC; i++) { const int head = i == SC3_DESC_HEAD_IDX; const uint32_t k = i % SC3_DK_NKIND, K = !head && k == SC3_DK_DOWN ? SC3_FFN_DIM : SC3_D_MODEL, R = head ? SC3_VOCAB : want_r[k];
        if (head) snprintf(n, sizeof n, "output.weight"); else snprintf(n, sizeof n, "blk.%u.%s.weight", i / SC3_DK_NKIND, kind[k]);
        const sc3_tensor_t *t = find(n); if (head && !t) t = F.emb; /* tied */
        if (!t || t->ndims != 2 || t->dims[0] != K || t->dims[1] != R) return no(n, "missing, or not Qwen3-1.7B's shape");
        const int q = kp(t->type_id); if (q < 0) return no(n, "no kernel for its format");
        const int m = pick(q, compact); if (!engine_has(m)) return no(n, "the engine lacks the kernel for its format");
        F.t[i] = t; F.p[i] = (place){ m, K, R, 1, t->nbytes, (uint64_t)((R + 31u) / 32u) * (K / 32u) * strip_tile(m) };
        const uint64_t room = F.p[i].bytes + (SCALED(m) ? (R + 31u) / 32u * 128u : 0u);
        /* a separate factor for the whole matrix or per row: NVFP4 and F8_E4M3 always have one; it goes after the strips, one per row */
        { char q2[96]; snprintf(q2, sizeof q2, "%.*s.scale", (int)(strlen(t->name) - 7), t->name); const sc3_tensor_t *z = find(q2); nsc -= z != NULL;
          if (!z != !SCALED(m)) return no(n, z ? "has a weight scale, which only NVFP4 and F8_E4M3 may have" : "NVFP4 or F8_E4M3 without its weight scale");
          if (z) { const float *v = (const float *)(F.map + z->file_offset); if (z->type_id != 0 || (z->nbytes != 4 && z->nbytes != R * 4ull)) return no(q2, "not one F32 value, or one per row"); for (uint64_t r = 0; r < z->nbytes / 4; r++) if (!isfinite(v[r])) return no(q2, "Inf or NaN"); F.sc[i] = z; } }
        if (F.bytes + room >= 1ull << 31) return no(gguf, "too large: this engine holds 2 GiB of weights");
        F.d[i] = (struct sc3_desc){ .mode = m == 628 && !head ? 734u : (uint32_t)m, .R = R, .K = K, .blob_off = take(room) }; }
    if (nsc) return no(gguf, "has weight scales this loader cannot place");
    F.bytes = (F.bytes + 4095u) & ~4095ull;
    if (F.bytes >= 1ull << 31) return no(gguf, "too large: this engine holds 2 GiB of weights");
    uint32_t c[64] = { 0 }; for (uint32_t i = 0; i < SC3_N_DESC; i++) c[kp(F.t[i]->type_id)]++;
    printf("SC3FMT kernels=%s arena_bytes=%llu", compact ? "compact" : "fast", (unsigned long long)F.bytes); for (int i = 0; i < 64; i++) if (c[i]) printf(" %s:%d x%u", kern_pairs[i].name, pick(i, compact), c[i]); printf("\n"); fflush(stdout); return 0;
}
uint64_t sc3_fmt_w_bytes(void) { return F.bytes; }
void sc3_fmt_header(struct sc3_header *h) {
    h->w_size = (uint32_t)F.bytes; memcpy(h->desc, F.d, sizeof F.d); h->out_norm_off = F.outoff;
    for (uint32_t L = 0; L < SC3_N_LAYER; L++) { h->attn_norm_off[L] = F.noff[L][0]; h->ffn_norm_off[L] = F.noff[L][1]; h->q_norm_off[L] = F.noff[L][2]; h->k_norm_off[L] = F.noff[L][3]; }
}
/* sc3_qk_tiles_ok on the DSP: whole 256-column blocks and strips of whole vectors */
static int tiles_ok(uint32_t m, uint32_t K) { const uint32_t tb = m == 701u ? 2048u : m == 702u ? 4096u : (uint32_t)strip_tile((int)m); return tb && K % 256u == 0u && K / 32u * tb % 128u == 0u; }
int sc3_fmt_batch_ok(void) { for (uint32_t i = 0; i < SC3_DESC_HEAD_IDX; i++) if (F.d[i].mode != 734u && F.d[i].mode != 754u && !tiles_ok(F.d[i].mode, F.d[i].K)) return 0; return 1; }
int sc3_fmt_row(uint32_t tok, float *out) { if (!F.map || tok >= SC3_VOCAB) return -1; ggml_row(F.emb->type_id, F.map + F.emb->file_offset + (uint64_t)tok * (F.emb->nbytes / SC3_VOCAB), out, SC3_D_MODEL); return 0; }
static struct { uint8_t *arena; atomic_uint next; atomic_int bad; uint32_t n; struct { uint16_t i; uint32_t r; } job[2048]; } P;
static void *worker(void *u) {
    (void)u;
    for (uint32_t q; (q = atomic_fetch_add(&P.next, 1)) < P.n && !atomic_load(&P.bad);) { const uint32_t i = P.job[q].i, r = P.job[q].r; place p = F.p[i]; const uint64_t row = p.native / p.R, strip = p.bytes / ((p.R + 31u) / 32u);
        const uint8_t *src = F.map + F.t[i]->file_offset + r * row; p.R = p.R - r < CHUNK ? p.R - r : CHUNK; p.native = p.R * row; p.bytes = (p.R + 31u) / 32u * strip;
        if (bad_scale(F.t[i]->type_id, src, p.native) || pack_slice(&p, src, P.arena + F.d[i].blob_off + r / 32u * strip)) { no(F.t[i]->name, "a scale the kernel cannot hold (Inf, NaN or out of range)"); atomic_store(&P.bad, 1); } }
    return NULL;
}
int sc3_fmt_fill(uint8_t *a) {
    for (uint32_t L = 0; L < SC3_N_LAYER; L++) for (int k = 0; k < 4; k++) memcpy(a + F.noff[L][k], F.map + F.nt[L][k]->file_offset, F.nt[L][k]->nbytes);
    memcpy(a + F.outoff, F.map + F.outn->file_offset, F.outn->nbytes);
    for (uint32_t i = 0; i < SC3_N_DESC; i++) if (F.sc[i]) { const float *v = (const float *)(F.map + F.sc[i]->file_offset); float *o = (float *)(a + F.d[i].blob_off + F.p[i].bytes); for (uint32_t r = 0; r < ((F.d[i].R + 31u) & ~31u); r++) o[r] = r < F.d[i].R ? v[F.sc[i]->nbytes == 4 ? 0 : r] : 0; }
    P.arena = a; P.n = 0; atomic_store(&P.next, 0); atomic_store(&P.bad, 0);
    for (int i = SC3_N_DESC - 1; i >= 0; i--) for (uint32_t r = 0; r < F.p[i].R; r += CHUNK) { if (P.n == 2048) return -1; P.job[P.n].i = (uint16_t)i; P.job[P.n++].r = r; }
    pthread_t t[8]; int n = 0; while (n < 7 && !pthread_create(t + n, NULL, worker, NULL)) n++; worker(NULL); for (int i = 0; i < n; i++) pthread_join(t[i], NULL);
    return atomic_load(&P.bad) ? -1 : 0;
}
void sc3_fmt_close(void) { if (F.map) munmap((void *)(uintptr_t)F.map, F.g.file_size); sc3_free_gguf(&F.g); memset(&F, 0, sizeof F); }
