/* See sc3_quasar_load.h. Built by build_fmt_host.sh as one object that exports only sc3_ql_*. */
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
#include <time.h>
#include <sys/mman.h>
#define GGML_COMMON_IMPL_C 1
#include "ggml-quants.h"
#include "ggml-impl.h"
#include "sc3_fmt_pack.h"
#include "sc3_quasar_load.h"
#include "sc3_gguf_set.h"
#include "../../../cli/gguf_repacked.h"
#define CHUNK 1024u /* rows per job of a large matrix, a multiple of 32 */
#define MAX_T 64
static struct { struct sc3_gset set; sc3_gguf_t g; uint8_t *map; double s, in; uint8_t *half; /* a flag a tensor, or NULL */ } Q; /* g and map: those of set */
struct job { const sc3_tensor_t *t; place p; const uint8_t *src; uint8_t *dst; };
static struct { struct job *j; uint32_t n; atomic_uint next; _Atomic(const sc3_tensor_t *) bad; } W;
static int no(char *err, size_t cap, const char *n, const char *why) { snprintf(err, cap, "%s: %s", n, why); return -1; }
void sc3_ql_dsp(int version) { g_dsp = version; }
void sc3_ql_tied(int on) { g_tied = on; }
static int (*g_pairs)(const char *, uint32_t *, uint32_t *);
void sc3_ql_pairs(int (*of)(const char *, uint32_t *, uint32_t *)) { g_pairs = of; }
static uint32_t (*g_parts)(const char *);
void sc3_ql_parts(uint32_t (*of)(const char *)) { g_parts = of; }
static int (*g_pad)(const char *, uint32_t *, uint32_t *);
void sc3_ql_pad(int (*of)(const char *, uint32_t *, uint32_t *)) { g_pad = of; }
static int (*g_halves)(const char *), g_scales;
void sc3_ql_halves(int (*of)(const char *)) { g_halves = of; }
void sc3_ql_scales(int on) { g_scales = on; }
static int (*g_as_half)(const char *);
void sc3_ql_as_half(int (*of)(const char *)) { g_as_half = of; g_steps = of != NULL; }
void sc3_ql_small(int (*of)(const char *)) { g_small = of; }
#define PADDED 0xFFFFFFFFu /* instead of a number of parts */
#define HALVED 0xFFFFFFFEu
static float number(const sc3_tensor_t *t, const uint8_t *src, uint64_t i) { uint32_t u; float f; if (t->type_id == 30) { uint16_t h; memcpy(&h, src + i * 2u, 2); u = (uint32_t)h << 16; } else memcpy(&u, src + i * 4u, 4); memcpy(&f, &u, 4); return f; }
/* F32 or BF16, and nothing of it becomes infinite as a half */
static int fits_half(const sc3_tensor_t *t, const uint8_t *src) {
    if ((t->type_id != 0 && t->type_id != 30) || t->ndims != 2 || t->dims[0] % 256u || !engine_has(700)) return 0;
    for (uint64_t i = 0; i < t->elems; i++) if (!(fabsf(number(t, src, i)) < 65520.0f)) return 0;
    return 1;
}
static uint8_t *halved(const uint8_t *src, const sc3_tensor_t *t) { ggml_fp16_t *d = malloc(t->elems * 2u); if (d) for (uint64_t i = 0; i < t->elems; i++) d[i] = GGML_COMPUTE_FP32_TO_FP16(number(t, src, i)); return (uint8_t *)d; }
static place padded_place(const sc3_tensor_t *t, uint32_t R, uint32_t K) {
    if (t->repacked) { sc3_tensor_t c = *t; place p = place_of(t); if (t->ndims != 3 || R < t->dims[1] || K < t->dims[0]) { p.layout = L_BAD; return p; } c.dims[0] = K; c.dims[1] = R; return place_of(&c); } /* the zeros are in the file already */
    place p = place_of(t), bad = p; bad.layout = L_BAD; const uint64_t r0 = t->ndims > 1 ? t->dims[1] : 1u, k0 = t->dims[0], n = t->ndims > 2 ? t->dims[2] : 1u, row = t->nbytes / (r0 * n);
    if (t->ndims < 2 || t->ndims > 3 || R < r0 || K < k0 || (K - k0) % 32u || row * (K - k0) % k0 || !(t->type_id <= 3u || (t->type_id >= 6u && t->type_id <= 8u) || (t->type_id >= 10u && t->type_id <= 14u) || t->type_id == 30u)) return bad;
    sc3_tensor_t c = *t; c.dims[0] = K; c.dims[1] = R; c.nbytes = row * K / k0 * R * n; c.elems = (uint64_t)K * R * n; p = place_of(&c); return p.layout < 500 || p.layout == L_HC || p.layout == 510 ? bad : p;
}
/* a copy of t with zeros behind every row, and rows of zeros behind every slice */
static uint8_t *padded(const uint8_t *src, const sc3_tensor_t *t, const place *p) {
    const uint64_t r0 = t->dims[1], row = t->nbytes / (r0 * p->n), to = p->native / p->R; uint8_t *d = calloc(p->n, p->native); if (!d) return NULL;
    for (uint64_t e = 0; e < p->n; e++) for (uint64_t r = 0; r < r0; r++) memcpy(d + e * p->native + r * to, src + (e * r0 + r) * row, row);
    return d;
}
/* the place of a tensor, cut into parts by its inputs where the caller asks for it; every part must begin on a block of the format */
static place place_cut(const sc3_tensor_t *t, uint32_t *parts) {
    uint32_t R, K; if (g_pad && g_pad(t->name, &R, &K)) { *parts = PADDED; return padded_place(t, R, K); }
    if (Q.half && Q.half[t - Q.g.tensors]) { sc3_tensor_t c = *t; c.type_id = 1; c.nbytes = c.elems * 2u; *parts = HALVED; return place_of(&c); }
    const place whole = place_of(t); const uint32_t n = g_parts ? g_parts(t->name) : 0u; *parts = 1; if (n < 2u || whole.layout == L_HOST || whole.layout == L_BAD) return whole;
    sc3_tensor_t c = *t; place bad = whole; bad.layout = L_BAD; if (whole.n != 1u || whole.K % (256u * n) || whole.native % (whole.R * n)) return bad;
    c.dims[0] = whole.K / n; c.dims[2] = n; c.ndims = 3; const place p = place_of(&c); if (p.layout != whole.layout) return bad;
    *parts = n; return p;
}
/* a copy with the parts one after another */
static uint8_t *cut(const uint8_t *src, const place *p) {
    const uint64_t row = p->native / p->R; uint8_t *d = malloc(p->native * p->n); if (!d) return NULL;
    for (uint64_t k = 0; k < p->n; k++) for (uint64_t r = 0; r < p->R; r++) memcpy(d + (k * p->R + r) * row, src + (r * p->n + k) * row, row);
    return d;
}
/* a copy with the rows in the engine's order; every GGUF format rounds a row by itself, so nothing changes but the order. NULL: not possible */
static uint8_t *unpaired(const uint8_t *src, const place *p, uint32_t head, uint32_t rot) {
    if (p->n != 1 || !head || p->R % head || rot % 2u || rot > head || (!rot && head % 2u) || p->native % p->R) return NULL;
    const uint64_t row = p->native / p->R; uint8_t *d = malloc(p->native); if (!d) return NULL;
    for (uint64_t r = 0; r < p->R; r++) { const uint64_t i = r % head, f = head / 2u; if (!rot) { memcpy(d + (r / head * f + i % f + (i < f ? 0u : p->R / 2u)) * row, src + r * row, row); continue; } memcpy(d + (r - i + (i < rot ? i / 2u + (i & 1u) * (rot / 2u) : i)) * row, src + r * row, row); }
    return d;
}
int sc3_ql_open(const char *gguf, int compact, char *err, size_t cap) {
    char e[400]; sc3_ql_close(); g_compact = compact; g_nf16b = g_nf32 = 0;
    if (sc3_gset_open(&Q.set, gguf, 1, e, sizeof e)) { snprintf(err, cap, "%s", e); return -1; }
    Q.g = Q.set.g; Q.map = Q.set.map;
    if (Q.g.repacked_version && (Q.g.repacked_version != GGUF_REPACKED_VERSION || Q.g.repacked_chip != (uint32_t)g_dsp)) { const uint32_t v = Q.g.repacked_version, c = Q.g.repacked_chip; sc3_ql_close();
        if (v != GGUF_REPACKED_VERSION) return no(err, cap, "this file", "it was repacked for another version of hexed. Repack the original model again: hexed brew MODEL.gguf --repack"); snprintf(err, cap, "this file was repacked for NPU v%u, and this one is v%d. Repack the original model on this device: hexed brew MODEL.gguf --repack", c, g_dsp); return -1; }
    for (uint64_t i = 0; i < Q.g.n_tensors; i++) { sc3_tensor_t *t = Q.g.tensors + i; const size_t l = strlen(t->name);
        if (g_halves && g_halves(t->name)) { if (t->ndims != 3 || t->dims[1] % 2u) return no(err, cap, t->name, "not two matrices a slice"); t->dims[1] /= 2u; t->dims[2] *= 2u; }
        if (l >= sizeof ((struct sc3_ql_ent *)0)->name) return no(err, cap, t->name, "name too long");
        if (t->file_offset > Q.g.file_size || t->nbytes > Q.g.file_size - t->file_offset) return no(err, cap, t->name, "the file is cut short");
        if ((!g_scales && l > 6 && !strcmp(t->name + l - 6, ".scale")) || ((t->type_id == 40 || t->type_id == 43) && t->ndims > 1)) return no(err, cap, t->name, "NVFP4 and F8_E4M3 weight scales are not supported for Qwen4 yet"); }
    if (g_as_half) { if (!(Q.half = calloc(Q.g.n_tensors, 1u))) return no(err, cap, "loader", "out of memory"); for (uint64_t i = 0; i < Q.g.n_tensors; i++) { const sc3_tensor_t *t = Q.g.tensors + i; Q.half[i] = (uint8_t)(g_as_half(t->name) && fits_half(t, Q.map + t->file_offset)); } }
    find_f16b(&Q.g, Q.map); return 0;
}
int sc3_ql_list(int lo, int hi, struct sc3_ql_ent *o, int max, char *err, size_t cap) {
    int n = 0; uint64_t off = 0; if (!Q.map) return no(err, cap, "loader", "no model is open");
    for (uint64_t i = 0; i < Q.g.n_tensors; i++) { const sc3_tensor_t *t = Q.g.tensors + i; const int b = block_no(t->name); if (b < lo || b > hi) continue;
        uint32_t cuts; const place p = place_cut(t, &cuts); if (p.layout == L_HOST) continue;
        if (p.layout == L_BAD && t->repacked) return no(err, cap, t->name, "it was repacked for another version of hexed. Repack the original model again: hexed brew MODEL.gguf --repack");
        if (p.layout == L_BAD || !engine_has(p.layout)) return no(err, cap, t->name, "the engine has no kernel for its format or shape");
        if (n == max) return no(err, cap, t->name, "too many tensors");
        struct sc3_ql_ent *e = o + n++; memset(e, 0, sizeof *e); strcpy(e->name, t->name); e->mode = p.layout; e->K = p.K; e->R = p.R; e->n = p.n; e->off = off; e->bytes = p.bytes; off = (off + p.n * p.bytes + 127u) & ~127ull; }
    return n;
}
uint32_t sc3_ql_small_s(int layer, uint64_t *more) {
    uint32_t bits = 0; *more = 0; if (!Q.map || !g_compact || g_dsp != 79) return 0;
    for (uint64_t i = 0; i < Q.g.n_tensors; i++) { const sc3_tensor_t *t = Q.g.tensors + i; int b; const uint32_t bit = s_expert(t, &b); if (!bit || b != layer) continue;
        const place p = place_of(t); if (p.layout != 767) continue; /* the fast kernel already, or QUASAR_IQ2_OLD */
        const uint64_t z = p.n * p.bytes, d = z / (uint64_t)strip_tile(767) * (uint64_t)(strip_tile(fast_s_kernel()) - strip_tile(767)); if (d > *more) *more = d; bits |= bit; }
    return bits;
}
void sc3_ql_fast_s(int layer, uint32_t bits) { if (layer < 0) memset(g_fast_s, 0, sizeof g_fast_s); else if (layer < 64) g_fast_s[layer] = (uint8_t)bits; }
static double g_rate; static _Atomic uint64_t g_due; /* bytes a second, 0: as fast as it goes; when the next job may start, ns */
void sc3_ql_rate(double bytes) { g_rate = bytes; }
static uint64_t now_ns(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (uint64_t)t.tv_sec * 1000000000u + (uint64_t)t.tv_nsec; }
/* With a rate: a job, 1.5 MB of the file at most for a large matrix, starts when those before it are paid for, and only then are its pages asked for */
static void pace(const struct job *j) {
    const uint64_t n = j->p.native, d = (uint64_t)((double)n / g_rate * 1e9), now = now_ns(); uint64_t t = atomic_load(&g_due), at; do at = t < now ? now : t; while (!atomic_compare_exchange_weak(&g_due, &t, at + d));
    for (uint64_t x; (x = now_ns()) < at;) { const uint64_t w = at - x < 50000000u ? at - x : 50000000u; const struct timespec s = { 0, (long)w }; nanosleep(&s, NULL); }
    const uintptr_t lo = (uintptr_t)j->src & ~4095ull; madvise((void *)lo, (uintptr_t)j->src + n - lo, MADV_WILLNEED);
}
static void *worker(void *u) {
    (void)u; for (uint32_t i; (i = atomic_fetch_add(&W.next, 1)) < W.n && !atomic_load(&W.bad);) { struct job *j = W.j + i; if (g_rate > 0) pace(j); if (j->t->repacked) memcpy(j->dst, j->src, j->p.bytes); else if (bad_scale(j->t->type_id, j->src, j->p.native) || pack_slice(&j->p, j->src, j->dst)) atomic_store(&W.bad, j->t); }
    return NULL;
}
static void drop(uint64_t lo, uint64_t hi) { lo = (lo + 4095u) & ~4095ull; hi &= ~4095ull; if (hi > lo) { uint64_t at; const int fd = sc3_gset_where(&Q.set, lo, &at); madvise(Q.map + lo, hi - lo, MADV_DONTNEED); posix_fadvise(fd, (off_t)at, (off_t)(hi - lo), POSIX_FADV_DONTNEED); } }
int sc3_ql_fill(int n, const char *const *name, uint8_t *const *dst, int nt, char *err, size_t cap) {
    struct timespec a, b; clock_gettime(CLOCK_MONOTONIC, &a); uint32_t room = 0; if (!Q.map) return no(err, cap, "loader", "no model is open");
    const sc3_tensor_t **t = calloc((size_t)n + 1u, sizeof *t); if (!t) return no(err, cap, "loader", "out of memory");
    for (int i = 0; i < n; i++) { for (uint64_t k = 0; k < Q.g.n_tensors && !t[i]; k++) if (!strcmp(Q.g.tensors[k].name, name[i])) t[i] = Q.g.tensors + k; if (!t[i]) { free(t); return no(err, cap, name[i], "not in the model"); } uint32_t cuts; const place p = place_cut(t[i], &cuts); room += (uint32_t)(p.n > 1 ? p.n : p.R / CHUNK + 1u);
        const uint64_t lo = t[i]->file_offset & ~4095ull; madvise(Q.map + lo, t[i]->file_offset + t[i]->nbytes - lo, g_rate > 0 ? MADV_RANDOM : MADV_WILLNEED); /* with a rate the jobs ask for their own pages, and nothing is read ahead beside that */ }
    W.j = malloc(room * sizeof *W.j); W.n = 0; uint8_t **own = calloc((size_t)n + 1u, sizeof *own); if (!W.j || !own) { free(W.j); free(own); free(t); return no(err, cap, "loader", "out of memory"); }
    for (int i = 0; i < n; i++) { uint32_t cuts; const place p = place_cut(t[i], &cuts); const uint8_t *src = Q.map + t[i]->file_offset; Q.in += (double)t[i]->nbytes; uint32_t hd, rot;
        if (g_pairs && g_pairs(name[i], &hd, &rot)) { if (!(own[i] = unpaired(src, &p, hd, rot))) { const char *z = t[i]->name; for (int k = 0; k < i; k++) free(own[k]); free(own); free(W.j); free(t); return no(err, cap, z, "its rows cannot be put in the order of the positions"); } src = own[i]; }
        else if (cuts > 1u && !t[i]->repacked) { if (!(own[i] = cuts == PADDED ? padded(src, t[i], &p) : cuts == HALVED ? halved(src, t[i]) : cut(src, &p))) { const char *z = t[i]->name; for (int k = 0; k < i; k++) free(own[k]); free(own); free(W.j); free(t); return no(err, cap, z, "out of memory"); } src = own[i]; }
        if (p.n > 1 || t[i]->repacked || p.R <= CHUNK || p.layout == L_RAW || p.layout == L_HC || p.layout == 510) for (uint64_t e = 0; e < p.n; e++) W.j[W.n++] = (struct job){ t[i], p, src + e * p.native, dst[i] + e * p.bytes };
        else { const uint64_t row = p.native / p.R, strip = p.bytes / ((p.R + 31u) / 32u); for (uint64_t r = 0; r < p.R; r += CHUNK) { place q = p; q.R = p.R - r < CHUNK ? p.R - r : CHUNK; q.native = q.R * row; q.bytes = (q.R + 31u) / 32u * strip; W.j[W.n++] = (struct job){ t[i], q, src + r * row, dst[i] + r / 32u * strip }; } } }
    atomic_store(&W.next, 0); atomic_store(&W.bad, NULL); pthread_t th[MAX_T]; int k = 0; if (nt > MAX_T) nt = MAX_T; while (k < nt - 1 && !pthread_create(th + k, NULL, worker, NULL)) k++; worker(NULL); while (k) pthread_join(th[--k], NULL);
    for (int i = 0; i < n; i++) drop(t[i]->file_offset, t[i]->file_offset + t[i]->nbytes);
    for (int i = 0; i < n; i++) free(own[i]);
    free(own); free(W.j); free(t); clock_gettime(CLOCK_MONOTONIC, &b); Q.s += (double)(b.tv_sec - a.tv_sec) + (double)(b.tv_nsec - a.tv_nsec) * 1e-9;
    const sc3_tensor_t *x = atomic_load(&W.bad); return x ? no(err, cap, x->name, "a weight scale the kernel cannot hold (Inf, NaN or out of range)") : 0;
}
int sc3_ql_half(uint8_t *dst, const uint16_t *h, uint32_t R, uint32_t K) {
    place p = { .layout = 700, .K = K, .R = R, .n = 1, .native = (uint64_t)R * K * 2u }; if (!R || !K || K % 256u || !engine_has(700)) return -1;
    p.bytes = (uint64_t)((R + 31u) / 32u) * (K / 32u) * strip_tile(700); if (p.bytes > 0x7FFFFFFFu) return -1;
    return dst && pack_slice(&p, (const uint8_t *)h, dst) ? -1 : (int)p.bytes;
}
int sc3_ql_two(uint8_t *dst, const char *a, const char *b, uint32_t *mode) {
    const sc3_tensor_t *t[2] = { NULL, NULL }; if (!Q.map) return -1; for (uint64_t i = 0; i < Q.g.n_tensors; i++) for (int k = 0; k < 2; k++) if (!strcmp(Q.g.tensors[i].name, k ? b : a)) t[k] = Q.g.tensors + i;
    if (!t[0] || !t[1] || t[0]->type_id != t[1]->type_id || t[0]->type_id == 0 || t[0]->ndims != 2 || t[1]->ndims != 2 || t[0]->dims[0] != t[1]->dims[0]) return -1;
    sc3_tensor_t c = *t[0]; c.dims[1] += t[1]->dims[1]; c.nbytes += t[1]->nbytes; c.elems += t[1]->elems; const place p = place_of(&c); if (p.layout < 500 || p.layout == L_HC || p.layout == 510 || !engine_has(p.layout) || p.bytes > 0x7FFFFFFFu) return -1;
    *mode = (uint32_t)p.layout; if (!dst) return (int)p.bytes; uint8_t *q = malloc(c.nbytes); if (!q) return -1;
    memcpy(q, Q.map + t[0]->file_offset, t[0]->nbytes); memcpy(q + t[0]->nbytes, Q.map + t[1]->file_offset, t[1]->nbytes); const int bad = bad_scale(c.type_id, q, c.nbytes) || pack_slice(&p, q, dst); free(q); return bad ? -1 : (int)p.bytes;
}
int sc3_ql_src(const char *name, struct sc3_ql_src *o, char *err, size_t cap) {
    const sc3_tensor_t *t = NULL; if (!Q.map) return no(err, cap, "loader", "no model is open"); for (uint64_t k = 0; k < Q.g.n_tensors && !t; k++) if (!strcmp(Q.g.tensors[k].name, name)) t = Q.g.tensors + k; if (!t) return no(err, cap, name, "not in the model");
    uint32_t cuts, hd, rot; const place p = place_cut(t, &cuts); const uint64_t n = t->ndims > 2 ? t->dims[2] : 1u; if (p.layout < 500 || !engine_has(p.layout) || p.n != n || (cuts > 1u && cuts != PADDED && cuts != HALVED) || (g_pairs && g_pairs(name, &hd, &rot)) || t->nbytes % n || t->dims[0] > 0xFFFFFFFFu) return no(err, cap, name, "its slices cannot be read one by one");
    *o = (struct sc3_ql_src){ .n = (uint32_t)n, .type = t->type_id, .mode = p.layout, .in = { (uint32_t)t->dims[0], (uint32_t)t->dims[1], (uint32_t)p.K, (uint32_t)p.R }, .raw = t->nbytes / n, .bytes = p.bytes }; o->fd = sc3_gset_where(&Q.set, t->file_offset, &o->at); if (cuts == HALVED) o->type |= 0x10000u; if (t->repacked) o->type |= SC3_QL_PACKED; return 0;
}
int sc3_ql_rows(const struct sc3_ql_src *s, uint32_t k, uint32_t parts, struct sc3_ql_src *part, uint64_t *out) { /* strips of 32 rows lie one behind the other (NTH), each with its own scales */
    const int there = (s->type & SC3_QL_PACKED) != 0u; const uint32_t R0 = there ? s->in[3] : s->in[1], R = s->in[3], strips = (R + 31u) / 32u; if (s->mode < 500 || s->mode == 510 || s->mode == L_HC || !parts || k >= parts || parts > strips || (!there && s->raw % R0) || s->bytes % strips) return -1;
    const uint32_t a = (uint32_t)((uint64_t)strips * k / parts), b = (uint32_t)((uint64_t)strips * (k + 1u) / parts), r0 = a * 32u, r1 = b * 32u < R ? b * 32u : R, end = r1 < R0 ? r1 : R0; if (r0 >= end) return -1; /* nothing but padding */
    *part = *s; part->in[1] = end - r0; part->in[3] = r1 - r0; part->raw = s->raw / R0 * part->in[1]; part->at = s->at + s->raw / R0 * r0; part->bytes = s->bytes / strips * (b - a); *out = s->bytes / strips * a; if (there) { part->raw = part->bytes; part->at = s->at + *out; } return 0;
}
int sc3_ql_slice(const struct sc3_ql_src *s, const uint8_t *raw, uint8_t *dst) {
    if (s->type & SC3_QL_PACKED) { memcpy(dst, raw, s->bytes); return 0; }
    const uint32_t half = s->type >> 16; sc3_tensor_t t; memset(&t, 0, sizeof t); t.type_id = s->type & 0xFFFFu; t.ndims = 2; t.dims[0] = s->in[0]; t.dims[1] = s->in[1]; t.elems = (uint64_t)s->in[0] * s->in[1]; t.nbytes = s->raw;
    place p = { .layout = s->mode, .K = s->in[2], .R = s->in[3], .n = 1, .native = s->raw, .bytes = s->bytes }; const int wide = p.K != t.dims[0] || p.R != t.dims[1]; uint8_t *own = NULL;
    if (half) { p.native = t.elems * 2u; own = halved(raw, &t); t.type_id = 1; } else if (wide) { p.native = s->raw / t.dims[1] * p.K / t.dims[0] * p.R; own = padded(raw, &t, &p); }
    if ((half || wide) && !own) return -1;
    const uint8_t *q = own ? own : raw; const int bad = bad_scale(t.type_id, q, p.native) || pack_slice(&p, q, dst); free(own); return bad ? -1 : 0;
}
void sc3_ql_times(double *s, double *in) { *s = Q.s; *in = Q.in; }
void sc3_ql_close(void) { free(Q.half); sc3_gset_close(&Q.set); memset(&Q, 0, sizeof Q); }
