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
#define CHUNK 1024u /* rows per job of a large matrix, a multiple of 32 */
#define MAX_T 64
static struct { struct sc3_gset set; sc3_gguf_t g; uint8_t *map; double s, in; } Q; /* g and map: those of set */
struct job { const sc3_tensor_t *t; place p; const uint8_t *src; uint8_t *dst; };
static struct { struct job *j; uint32_t n; atomic_uint next; _Atomic(const sc3_tensor_t *) bad; } W;
static int no(char *err, size_t cap, const char *n, const char *why) { snprintf(err, cap, "%s: %s", n, why); return -1; }
void sc3_ql_dsp(int version) { g_dsp = version; }
int sc3_ql_open(const char *gguf, int compact, char *err, size_t cap) {
    char e[400]; sc3_ql_close(); g_compact = compact; g_nf16b = g_nf32 = 0;
    if (sc3_gset_open(&Q.set, gguf, 1, e, sizeof e)) { snprintf(err, cap, "%s", e); return -1; }
    Q.g = Q.set.g; Q.map = Q.set.map;
    for (uint64_t i = 0; i < Q.g.n_tensors; i++) { const sc3_tensor_t *t = Q.g.tensors + i; const size_t l = strlen(t->name);
        if (l >= sizeof ((struct sc3_ql_ent *)0)->name) return no(err, cap, t->name, "name too long");
        if (t->file_offset > Q.g.file_size || t->nbytes > Q.g.file_size - t->file_offset) return no(err, cap, t->name, "the file is cut short");
        if ((l > 6 && !strcmp(t->name + l - 6, ".scale")) || ((t->type_id == 40 || t->type_id == 43) && t->ndims > 1)) return no(err, cap, t->name, "NVFP4 and F8_E4M3 weight scales are not supported for Qwen4 yet"); }
    find_f16b(&Q.g, Q.map); return 0;
}
int sc3_ql_list(int lo, int hi, struct sc3_ql_ent *o, int max, char *err, size_t cap) {
    int n = 0; uint64_t off = 0; if (!Q.map) return no(err, cap, "loader", "no model is open");
    for (uint64_t i = 0; i < Q.g.n_tensors; i++) { const sc3_tensor_t *t = Q.g.tensors + i; const int b = block_no(t->name); if (b < lo || b > hi) continue;
        const place p = place_of(t); if (p.layout == L_HOST) continue;
        if (p.layout == L_BAD || !engine_has(p.layout)) return no(err, cap, t->name, "the engine has no kernel for its format or shape");
        if (n == max) return no(err, cap, t->name, "too many tensors");
        struct sc3_ql_ent *e = o + n++; memset(e, 0, sizeof *e); strcpy(e->name, t->name); e->mode = p.layout; e->K = p.K; e->R = p.R; e->n = p.n; e->off = off; e->bytes = p.bytes; off = (off + p.n * p.bytes + 127u) & ~127ull; }
    return n;
}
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
    (void)u; for (uint32_t i; (i = atomic_fetch_add(&W.next, 1)) < W.n && !atomic_load(&W.bad);) { struct job *j = W.j + i; if (g_rate > 0) pace(j); if (bad_scale(j->t->type_id, j->src, j->p.native) || pack_slice(&j->p, j->src, j->dst)) atomic_store(&W.bad, j->t); }
    return NULL;
}
static void drop(uint64_t lo, uint64_t hi) { lo = (lo + 4095u) & ~4095ull; hi &= ~4095ull; if (hi > lo) { uint64_t at; const int fd = sc3_gset_where(&Q.set, lo, &at); madvise(Q.map + lo, hi - lo, MADV_DONTNEED); posix_fadvise(fd, (off_t)at, (off_t)(hi - lo), POSIX_FADV_DONTNEED); } }
int sc3_ql_fill(int n, const char *const *name, uint8_t *const *dst, int nt, char *err, size_t cap) {
    struct timespec a, b; clock_gettime(CLOCK_MONOTONIC, &a); uint32_t room = 0; if (!Q.map) return no(err, cap, "loader", "no model is open");
    const sc3_tensor_t **t = calloc((size_t)n + 1u, sizeof *t); if (!t) return no(err, cap, "loader", "out of memory");
    for (int i = 0; i < n; i++) { for (uint64_t k = 0; k < Q.g.n_tensors && !t[i]; k++) if (!strcmp(Q.g.tensors[k].name, name[i])) t[i] = Q.g.tensors + k; if (!t[i]) { free(t); return no(err, cap, name[i], "not in the model"); } const place p = place_of(t[i]); room += (uint32_t)(p.n > 1 ? p.n : p.R / CHUNK + 1u);
        const uint64_t lo = t[i]->file_offset & ~4095ull; madvise(Q.map + lo, t[i]->file_offset + t[i]->nbytes - lo, g_rate > 0 ? MADV_RANDOM : MADV_WILLNEED); /* with a rate the jobs ask for their own pages, and nothing is read ahead beside that */ }
    W.j = malloc(room * sizeof *W.j); W.n = 0; if (!W.j) { free(t); return no(err, cap, "loader", "out of memory"); }
    for (int i = 0; i < n; i++) { const place p = place_of(t[i]); const uint8_t *src = Q.map + t[i]->file_offset; Q.in += (double)t[i]->nbytes;
        if (p.n > 1 || p.R <= CHUNK || p.layout == L_RAW || p.layout == L_HC || p.layout == 510) for (uint64_t e = 0; e < p.n; e++) W.j[W.n++] = (struct job){ t[i], p, src + e * p.native, dst[i] + e * p.bytes };
        else { const uint64_t row = p.native / p.R, strip = p.bytes / ((p.R + 31u) / 32u); for (uint64_t r = 0; r < p.R; r += CHUNK) { place q = p; q.R = p.R - r < CHUNK ? p.R - r : CHUNK; q.native = q.R * row; q.bytes = (q.R + 31u) / 32u * strip; W.j[W.n++] = (struct job){ t[i], q, src + r * row, dst[i] + r / 32u * strip }; } } }
    atomic_store(&W.next, 0); atomic_store(&W.bad, NULL); pthread_t th[MAX_T]; int k = 0; if (nt > MAX_T) nt = MAX_T; while (k < nt - 1 && !pthread_create(th + k, NULL, worker, NULL)) k++; worker(NULL); while (k) pthread_join(th[--k], NULL);
    for (int i = 0; i < n; i++) drop(t[i]->file_offset, t[i]->file_offset + t[i]->nbytes);
    free(W.j); free(t); clock_gettime(CLOCK_MONOTONIC, &b); Q.s += (double)(b.tv_sec - a.tv_sec) + (double)(b.tv_nsec - a.tv_nsec) * 1e-9;
    const sc3_tensor_t *x = atomic_load(&W.bad); return x ? no(err, cap, x->name, "a weight scale the kernel cannot hold (Inf, NaN or out of range)") : 0;
}
void sc3_ql_times(double *s, double *in) { *s = Q.s; *in = Q.in; }
void sc3_ql_close(void) { sc3_gset_close(&Q.set); memset(&Q, 0, sizeof Q); }
