#ifndef SWAP_READER_H
#define SWAP_READER_H
/* swap_reader.h: the host's part of candidate/engine/sc2/sc3_swap.h: reads the experts the NPU orders from the model file into their slots. For quasar_gen and steps_gen alike.
 * One thread watches for orders, but only while a request runs (sr_run); the others read and pack, some rows of a matrix each, so that even a single expert keeps all of them busy.
 * The file is read past the system's cache: what is needed again lies in a slot, and the cache would take the memory this is meant to save. Where a file system cannot do that, the pages are dropped after reading.
 * Every order is answered exactly once, after its last piece: with its number, or its number and SC3_SW_FAILED. */
#ifndef _GNU_SOURCE
#error "_GNU_SOURCE has to be defined before the first header"
#endif
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <semaphore.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <time.h>
#include <unistd.h>
#include "sc3_quasar_load.h"
#include "sc3_swap.h"
#define SR_THREADS 8
#define SR_PIECES  64         /* pieces of an expert at most: rows of its gate, up and down; joined ones are two slices each */
#ifndef SR_PART
#define SR_PART    262144u    /* bytes of the file a piece has, about */
#endif
#define SR_FILES   32
#define SR_PAGE    4096ull
#define SR_LOOK_NS 20000      /* between two looks for orders */
#ifndef HC_APART
#define HC_APART   "hexed-ssd" /* name of the threads: he_cores.h keeps them off the cores that watch the NPU */
#endif
struct sr_piece { struct sc3_ql_src src; int fd, cached; uint32_t per, which; uint8_t *to, *spare; uint64_t stride, whole; }; /* these rows of slice e * per + which belong to expert e, and go to `to` + slot * stride, in the reserve to `spare` + place * its size. whole: bytes of a slice in the file. cached: the file cannot be read past the cache */
struct sr_layer { uint32_t n; struct sr_piece p[SR_PIECES]; };
struct sr {
    struct sc3_sw_head *h; struct sr_layer *layer; uint32_t layers; uint64_t spare_size; int threads, up; uint32_t part; int from[SR_FILES], fd[SR_FILES], cached[SR_FILES], files; pthread_t watch, th[SR_THREADS]; sem_t jobs; _Atomic uint32_t running, stop; pthread_mutex_t m; pthread_cond_t c;
    struct { uint32_t order, piece; } job[SC3_SW_RING * SR_PIECES]; _Atomic uint32_t put, got; struct { struct sc3_sw_order o; _Atomic uint32_t left, bad; } o[SC3_SW_RING]; uint32_t seen;
    _Atomic uint64_t bytes, read_ns, pack_ns, failed; /* for the display */
    int (*one)(struct sr *, const struct sc3_sw_order *, uint32_t piece, uint8_t **buf, size_t *room); void *user; /* a test puts its own here */
};
static uint64_t sr_ns(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (uint64_t)t.tv_sec * 1000000000u + (uint64_t)t.tv_nsec; }
/* n bytes at `at` of the file; *p: where they are, in *buf, which grows as needed */
static int sr_read(int fd, int cached, uint64_t at, uint64_t n, uint8_t **buf, size_t *room, const uint8_t **p) {
    const uint64_t lo = at & ~(SR_PAGE - 1u), hi = (at + n + SR_PAGE - 1u) & ~(SR_PAGE - 1u); if (hi - lo > *room) { free(*buf); *room = 0; if (posix_memalign((void **)buf, SR_PAGE, hi - lo)) { *buf = NULL; return -1; } *room = hi - lo; }
    uint64_t d = 0; while (lo + d < at + n) { const ssize_t r = pread(fd, *buf + d, hi - lo - d, (off_t)(lo + d)); if (r < 0 && errno == EINTR) continue; if (r <= 0) return -1; d += (uint64_t)r; if (lo + d < at + n && (d & (SR_PAGE - 1u))) return -1; } /* the last page of a file may be short, no other */
    if (cached) posix_fadvise(fd, (off_t)lo, (off_t)(hi - lo), POSIX_FADV_DONTNEED);
    *p = *buf + (at - lo); return 0;
}
/* where these rows of an order go */
static uint8_t *sr_to(const struct sr *r, const struct sc3_sw_order *o, const struct sr_piece *p) { const uint32_t own = r->h->layer[o->layer].slots; return o->slot < own ? p->to + (uint64_t)o->slot * p->stride : p->spare + (uint64_t)(o->slot - own) * r->spare_size; }
static int sr_one(struct sr *r, const struct sc3_sw_order *o, uint32_t k, uint8_t **buf, size_t *room) {
    const struct sr_piece *p = r->layer[o->layer].p + k; const uint8_t *raw; const uint64_t t0 = sr_ns();
    if (sr_read(p->fd, p->cached, p->src.at + ((uint64_t)o->expert * p->per + p->which) * p->whole, p->src.raw, buf, room, &raw)) return -1;
    const uint64_t t1 = sr_ns(); const int bad = sc3_ql_slice(&p->src, raw, sr_to(r, o, p)); atomic_fetch_add(&r->bytes, p->src.raw); atomic_fetch_add(&r->read_ns, t1 - t0); atomic_fetch_add(&r->pack_ns, sr_ns() - t1); return bad;
}
static void sr_answer(struct sr *r, uint32_t i, int bad) { const uint32_t no = r->o[i].o.no; if (bad) atomic_fetch_add(&r->failed, 1); __atomic_store_n(r->h->done + i, no | (bad ? SC3_SW_FAILED : 0u), __ATOMIC_RELEASE); }
static void *sr_worker(void *u) {
    struct sr *r = (struct sr *)u; uint8_t *buf = NULL; size_t room = 0; prctl(PR_SET_NAME, HC_APART, 0ul, 0ul, 0ul);
    for (;;) { while (sem_wait(&r->jobs)) ; if (atomic_load(&r->stop)) break;
        const uint32_t j = atomic_fetch_add(&r->got, 1) % (SC3_SW_RING * SR_PIECES), i = r->job[j].order; if (r->one(r, &r->o[i].o, r->job[j].piece, &buf, &room)) atomic_store(&r->o[i].bad, 1);
        if (atomic_fetch_sub(&r->o[i].left, 1) == 1u) sr_answer(r, i, atomic_load(&r->o[i].bad) != 0); }
    free(buf); return NULL;
}
/* takes what the NPU has ordered since the last look */
static void sr_look(struct sr *r) {
    const uint32_t sent = __atomic_load_n(&r->h->sent, __ATOMIC_ACQUIRE);
    while (r->seen != sent) { const uint32_t no = r->seen + 1u, i = no % SC3_SW_RING; const struct sc3_sw_order o = r->h->order[i]; if (o.no != no) return; /* not to be seen yet: look again */
        r->seen = no; r->o[i].o = o; atomic_store(&r->o[i].bad, 0);
        if (o.layer >= r->layers || o.expert >= r->h->layer[o.layer].n || o.slot >= sc3_sw_all(r->h, r->h->layer + o.layer) || !r->layer[o.layer].n || (o.slot >= r->h->layer[o.layer].slots && !r->spare_size)) { sr_answer(r, i, 1); continue; }
        const uint32_t k = r->layer[o.layer].n; atomic_store(&r->o[i].left, k); for (uint32_t p = 0; p < k; p++) { const uint32_t j = atomic_fetch_add(&r->put, 1) % (SC3_SW_RING * SR_PIECES); r->job[j].order = i; r->job[j].piece = p; sem_post(&r->jobs); } }
}
static void *sr_watch(void *u) {
    struct sr *r = (struct sr *)u; prctl(PR_SET_TIMERSLACK, 1000ul, 0ul, 0ul, 0ul); prctl(PR_SET_NAME, HC_APART, 0ul, 0ul, 0ul);
    for (;;) { pthread_mutex_lock(&r->m); while (!atomic_load(&r->running) && !atomic_load(&r->stop)) pthread_cond_wait(&r->c, &r->m); pthread_mutex_unlock(&r->m); if (atomic_load(&r->stop)) return NULL;
        while (atomic_load(&r->running)) { sr_look(r); const struct timespec t = { 0, SR_LOOK_NS }; nanosleep(&t, NULL); }
        sr_look(r); }
}
/* on: before a request goes to the NPU; off: when its answer is there */
static inline void sr_run(struct sr *r, int on) { if (!r->up) return; pthread_mutex_lock(&r->m); atomic_store(&r->running, on != 0); pthread_cond_signal(&r->c); pthread_mutex_unlock(&r->m); }
static void sr_close(struct sr *r) {
    if (r->up) { pthread_mutex_lock(&r->m); atomic_store(&r->running, 0); atomic_store(&r->stop, 1); pthread_cond_signal(&r->c); pthread_mutex_unlock(&r->m); pthread_join(r->watch, NULL); for (int i = 0; i < r->threads; i++) sem_post(&r->jobs); for (int i = 0; i < r->threads; i++) pthread_join(r->th[i], NULL); sem_destroy(&r->jobs); }
    for (int i = 0; i < r->files; i++) close(r->fd[i]); free(r->layer); memset(r, 0, sizeof *r);
}
/* h: the tables, filled by sc3_sw_init. Then sr_add() for every matrix, then sr_start() */
static int sr_open(struct sr *r, struct sc3_sw_head *h) { memset(r, 0, sizeof *r); r->h = h; r->layers = h->layers; r->one = sr_one; r->part = SR_PART; r->layer = (struct sr_layer *)calloc(r->layers + 1u, sizeof *r->layer); return r->layer ? 0 : -1; }
static int sr_add(struct sr *r, uint32_t layer, const char *name, uint32_t per, uint32_t which, uint8_t *to, uint64_t stride, char *err, size_t cap) {
    struct sc3_ql_src src; if (layer >= r->layers || r->layer[layer].n == SR_PIECES || !per || which >= per) { snprintf(err, cap, "%s: no place in the reader", name); return -1; }
    struct sr_layer *y = r->layer + layer; if (sc3_ql_src(name, &src, err, cap)) return -1;
    if (src.n != r->h->layer[layer].n * per || src.bytes > stride) { snprintf(err, cap, "%s: not as many slices as the layer has experts", name); return -1; }
    int f = 0; while (f < r->files && r->from[f] != src.fd) f++;
    if (f == r->files) { char q[64]; snprintf(q, sizeof q, "/proc/self/fd/%d", src.fd); int fd = f < SR_FILES ? open(q, O_RDONLY | O_CLOEXEC | O_DIRECT) : -1; const int cached = fd < 0; if (cached && f < SR_FILES) fd = open(q, O_RDONLY | O_CLOEXEC); if (fd < 0) { snprintf(err, cap, "%s: the file cannot be opened again", name); return -1; } /* sc3_ql_close closes the other one */
        r->from[f] = src.fd; r->fd[f] = fd; r->cached[f] = cached; r->files++; }
    const struct sr_piece p = { .src = src, .fd = r->fd[f], .cached = r->cached[f], .per = per, .which = which, .to = to, .stride = stride, .whole = src.raw };
    uint32_t parts = (uint32_t)((src.raw + r->part - 1u) / r->part); const uint32_t room = SR_PIECES - y->n > SR_PIECES / 4u ? SR_PIECES / 4u : SR_PIECES - y->n; if (parts > room) parts = room; /* four slices at most, so there is a place for each */
    for (; parts > 1u; parts--) { uint32_t k = 0; for (; k < parts; k++) { struct sr_piece *q = y->p + y->n + k; uint64_t out; *q = p; if (sc3_ql_rows(&src, k, parts, &q->src, &out)) break; q->to = to + out; } if (k == parts) { y->n += parts; return 0; } }
    y->p[y->n++] = p; return 0;
}
/* the same rows in the reserve, whose places have `size` bytes each: the pieces a layer has got since it had `from` go to `spare` as they go to `to`. For every matrix after its sr_add() */
static void sr_reserve(struct sr *r, uint32_t layer, uint32_t from, const uint8_t *to, uint8_t *spare, uint64_t size) { r->spare_size = size; for (uint32_t k = from; k < r->layer[layer].n; k++) { struct sr_piece *p = r->layer[layer].p + k; p->spare = spare + (p->to - to); } }
static int sr_start(struct sr *r, int threads) {
    if (threads < 1) threads = 1; if (threads > SR_THREADS) threads = SR_THREADS; if (sem_init(&r->jobs, 0, 0)) return -1; pthread_mutex_init(&r->m, NULL); pthread_cond_init(&r->c, NULL); r->seen = r->h->sent;
    while (r->threads < threads && !pthread_create(r->th + r->threads, NULL, sr_worker, r)) r->threads++;
    if (r->threads && !pthread_create(&r->watch, NULL, sr_watch, r)) { r->up = 1; return 0; }
    atomic_store(&r->stop, 1); for (int i = 0; i < r->threads; i++) sem_post(&r->jobs); for (int i = 0; i < r->threads; i++) pthread_join(r->th[i], NULL); r->threads = 0; return -1;
}
/* fills the slots with the experts the tables name, while loading: 0, or -1 and *layer, *expert: which one could not be read */
struct sr_fill { struct sr *r; _Atomic uint32_t next, bad; uint32_t total; const uint32_t *first; };
static void *sr_filler(void *u) {
    struct sr_fill *f = (struct sr_fill *)u; struct sr *r = f->r; uint8_t *buf = NULL; size_t room = 0;
    for (uint32_t i; (i = atomic_fetch_add(&f->next, 1)) < f->total && !atomic_load(&f->bad);) { uint32_t l = 0; while (i >= f->first[l + 1u]) l++; const struct sc3_sw_layer *y = r->h->layer + l; const uint32_t s = i - f->first[l], e = ((const uint16_t *)((const uint8_t *)r->h + y->owner_at))[s]; const struct sc3_sw_order o = { 0, l, e, s };
        for (uint32_t k = 0; k < r->layer[l].n; k++) if (r->one(r, &o, k, &buf, &room)) atomic_store(&f->bad, 1u + (l << 16 | e)); }
    free(buf); return NULL;
}
static int sr_fill(struct sr *r, int threads, uint32_t *layer, uint32_t *expert) {
    uint32_t first[SC3_SW_LAYERS + 1u] = { 0 }; for (uint32_t l = 0; l < r->layers; l++) first[l + 1u] = first[l] + (r->layer[l].n ? r->h->layer[l].slots : 0u);
    struct sr_fill f = { .r = r, .total = first[r->layers], .first = first }; pthread_t th[SR_THREADS]; int n = 0; if (threads > SR_THREADS) threads = SR_THREADS; while (n < threads - 1 && !pthread_create(th + n, NULL, sr_filler, &f)) n++; sr_filler(&f); while (n) pthread_join(th[--n], NULL);
    const uint32_t b = atomic_load(&f.bad); if (!b) return 0; *layer = (b - 1u) >> 16; *expert = (b - 1u) & 0xFFFFu; return -1;
}
#endif
