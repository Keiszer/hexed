#ifndef SC3_SWAP_H
#define SC3_SWAP_H
/* sc3_swap.h: experts of which only some lie in memory, the others are read from the model file when a token chooses them. For every kind of experts step, QUASAR's and the general one.
 * A layer has a fixed number of slots, each as large as one of its experts; expert e lies at matrix + sc3_sw slot x stride instead of matrix + e x stride. A layer with a slot for every expert is not looked at here at all.
 * The NPU alone decides: it counts the picks, chooses who leaves, writes the tables, and orders "read expert e of layer l into slot s". The host (cli/swap_reader.h) reads, then writes that order's number into done[].
 * So nobody can overwrite an expert that is being read: a slot is only given away between two uses of its layer, by the one who uses it.
 * What a step computes does not depend on where an expert lies, so results are the same bytes with any number of slots.
 * One thread at a time may call this. Plain C for both sides; the memory is shared, and every line of 128 bytes is written by one side only once the session runs. */
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#ifdef __hexagon__
#include <qurt.h>
#include <HAP_perf.h>
#define SC3_SW_INV(p, n)   qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)(p), (qurt_size_t)(n), QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE)
#define SC3_SW_CLEAN(p, n) qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)(p), (qurt_size_t)(n), QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE)
#define SC3_SW_NOW()       HAP_perf_get_qtimer_count() /* 19.2 MHz */
#define SC3_SW_PAUSE()     asm volatile("pause(#255)")
#elif !defined(SC3_SW_NOW)  /* a test brings its own clock and what happens while waiting */
#define SC3_SW_INV(p, n)   ((void)0)
#define SC3_SW_CLEAN(p, n) ((void)0)
#define SC3_SW_NOW()       0ull
#define SC3_SW_PAUSE()     ((void)0)
#endif
#define SC3_SW_MAGIC   0x50415753u
#define SC3_SW_RING    64u          /* orders under way at most */
#define SC3_SW_AHEAD   8u           /* a batch orders so many experts before it needs them */
#define SC3_SW_NONE    0xFFFFu
#define SC3_SW_FAILED  0x80000000u  /* in done[], beside the order's number: it could not be read */
#ifndef SC3_SW_WAIT
#define SC3_SW_WAIT    38400000ull  /* 2 s */
#endif
#define SC3_SW_CAP     512.0f       /* a batch counts at most like so many picks, or a long prompt would push out what the answer needs */
#define SC3_SW_LAYERS  128u
/* errors: the file could not be read, the host does not answer, no slot can be given away, the tables make no sense */
#define SC3_SW_E_READ  (-120)
#define SC3_SW_E_LATE  (-121)
#define SC3_SW_E_FULL  (-122)
#define SC3_SW_E_TABLE (-123)
struct sc3_sw_layer { uint32_t n, slots, map_at, owner_at, fill_at, heat_at, use_at, reserved; }; /* from the head: u16 map[n], the slot of an expert; u16 owner[slots]; u32 fill[slots], the order that fills it, 0: none; f32 heat[n]; u8 use[n] */
struct sc3_sw_order { uint32_t no, layer, expert, slot; };
struct sc3_sw_head {
    uint32_t magic, layers, bytes; float decay;  /* the host, before the session starts */
    uint32_t pad0[28];
    uint32_t done[SC3_SW_RING];                  /* the host: the number of the last order that ended here, with SC3_SW_FAILED */
    struct sc3_sw_order order[SC3_SW_RING];      /* the NPU: order number k lies at k % SC3_SW_RING */
    uint32_t sent; float gain; uint32_t pad1[30]; /* the NPU: the number of the last order, the first is 1; what a pick counts now. A new connection to the same memory goes on with them */
    uint32_t picks, misses, waits, pad2[29];     /* the NPU: for the display */
    uint64_t waited, pad3[15];                   /* ticks */
    struct sc3_sw_layer layer[SC3_SW_LAYERS];    /* the host, before */
};
_Static_assert(sizeof(struct sc3_sw_head) % 128u == 0u && offsetof(struct sc3_sw_head, done) == 128u && offsetof(struct sc3_sw_head, order) % 128u == 0u && offsetof(struct sc3_sw_head, sent) % 128u == 0u && offsetof(struct sc3_sw_head, layer) % 128u == 0u, "lines of one writer");
#define SC3_SW_UP(v) (((v) + 127u) & ~127u)
/* the bytes of the tables; h NULL: only counts. n, slots: of every layer. A layer needs as many slots as a token uses experts, and 2 */
static inline uint32_t sc3_sw_layout(struct sc3_sw_head *h, const uint32_t *n, const uint32_t *slots, uint32_t layers) {
    uint32_t at = sizeof(struct sc3_sw_head); if (layers > SC3_SW_LAYERS) return 0;
    for (uint32_t l = 0; l < layers; l++) {
        if (n[l] >= SC3_SW_NONE || slots[l] < 2u || slots[l] > n[l]) return 0;
        struct sc3_sw_layer y = { .n = n[l], .slots = slots[l] };
        y.map_at = at; at += SC3_SW_UP(2u * n[l]); y.owner_at = at; at += SC3_SW_UP(2u * slots[l]); y.fill_at = at; at += SC3_SW_UP(4u * slots[l]); y.heat_at = at; at += SC3_SW_UP(4u * n[l]); y.use_at = at; at += SC3_SW_UP(n[l]);
        if (h) h->layer[l] = y;
    }
    return at;
}
/* the host, before the session starts: experts 0 to slots - 1 lie in the slots of the same number. first, or NULL: for every layer the experts that lie there instead, slots[l] of them, layer after layer */
static inline int sc3_sw_init(void *base, uint64_t room, const uint32_t *n, const uint32_t *slots, uint32_t layers, float decay, const uint16_t *first) {
    struct sc3_sw_head *h = (struct sc3_sw_head *)base; const uint32_t need = sc3_sw_layout(NULL, n, slots, layers); if (!need || need > room || !(decay > 0.5f && decay <= 1.0f)) return SC3_SW_E_TABLE;
    memset(base, 0, need); h->layers = layers; h->bytes = need; h->decay = decay; sc3_sw_layout(h, n, slots, layers);
    for (uint32_t l = 0; l < layers; l++) { uint16_t *map = (uint16_t *)((uint8_t *)base + h->layer[l].map_at), *own = (uint16_t *)((uint8_t *)base + h->layer[l].owner_at); for (uint32_t e = 0; e < n[l]; e++) map[e] = SC3_SW_NONE;
        for (uint32_t s = 0; s < slots[l]; s++) { const uint32_t e = first ? first[s] : s; if (e >= n[l] || map[e] != SC3_SW_NONE) return SC3_SW_E_TABLE; own[s] = (uint16_t)e; map[e] = (uint16_t)s; }
        if (first) first += slots[l]; }
    h->gain = 1.0f; h->magic = SC3_SW_MAGIC; return 0;
}
/* Where the tables lie, for the session: with SC3_MA_FLAG_SWAP at SC3_SW_WHERE_AT in area 0, which ends the room for the header and its tables. slots: of every layer of experts, for the check of the header; 0: that layer has all */
#define SC3_MA_FLAG_SWAP 2097152u /* bit21 */
#define SC3_SW_WHERE_AT  (131072u - 384u)
struct sc3_sw_where { uint32_t magic, bytes; uint64_t off; uint32_t layers, pad[3]; uint16_t slots[SC3_SW_LAYERS]; }; /* off: in area 0 */
_Static_assert(sizeof(struct sc3_sw_where) <= 384u, "fits behind the tables");
static inline const struct sc3_sw_where *sc3_sw_where_of(const void *w0) { return (const struct sc3_sw_where *)((const uint8_t *)w0 + SC3_SW_WHERE_AT); }
/* how many experts of layer l lie in memory, of n; 0: the header makes no sense */
static inline uint32_t sc3_sw_slots(const void *w0, uint32_t flags, uint32_t l, uint32_t n) {
    if (!(flags & SC3_MA_FLAG_SWAP)) return n;
    const struct sc3_sw_where *q = sc3_sw_where_of(w0); if (q->magic != SC3_SW_MAGIC || q->layers > SC3_SW_LAYERS) return 0; return l >= q->layers || !q->slots[l] ? n : q->slots[l] <= n ? q->slots[l] : 0;
}

#define SC3_SW_MARK "SC3-SWAP-1: experts from the model file" /* the loader looks for it in the library's file */

/* ---- from here on: the NPU ---- */
#if SC3_SWAP && defined(__hexagon__)
__attribute__((used)) static const char sc3_sw_mark[] = SC3_SW_MARK;
#endif
struct sc3_sw { struct sc3_sw_head *h; uint32_t sent; float gain; uint32_t asked, begun; uint16_t at_layer[SC3_SW_RING], at_slot[SC3_SW_RING]; }; /* asked: 1 + the layer of the last sc3_sw_early(), 0: none; begun: the same of sc3_sw_begin_early(), until its sc3_sw_end(); at_*: whom an order that has not been settled yet belongs to; at_slot SC3_SW_NONE: nobody */
#define SC3_SW_AT(w, y, what, type) ((type *)((uint8_t *)(w)->h + (y)->what))
/* base NULL: all experts are in memory, nothing here is ever used */
static inline int sc3_sw_open(struct sc3_sw *w, void *base, uint64_t room) {
    memset(w, 0, sizeof *w); w->gain = 1.0f; memset(w->at_slot, 0xFF, sizeof w->at_slot); if (!base) return 0;
    struct sc3_sw_head *h = (struct sc3_sw_head *)base; if (((uintptr_t)base & 127u) || room < sizeof *h) return SC3_SW_E_TABLE;
    SC3_SW_INV(h, sizeof *h); if (h->magic != SC3_SW_MAGIC || h->layers > SC3_SW_LAYERS || h->bytes > room || h->bytes < sizeof *h || !(h->decay > 0.5f && h->decay <= 1.0f)) return SC3_SW_E_TABLE;
    SC3_SW_INV(base, h->bytes); uint32_t at = sizeof *h;
    for (uint32_t l = 0; l < h->layers; l++) { const struct sc3_sw_layer *y = h->layer + l; const uint32_t part[5] = { 2u * y->n, 2u * y->slots, 4u * y->slots, 4u * y->n, y->n }, place[5] = { y->map_at, y->owner_at, y->fill_at, y->heat_at, y->use_at };
        if (y->n >= SC3_SW_NONE || y->slots < 2u || y->slots > y->n) return SC3_SW_E_TABLE;
        for (uint32_t i = 0; i < 5u; i++) { if (place[i] != at) return SC3_SW_E_TABLE; at += SC3_SW_UP(part[i]); if (at > h->bytes) return SC3_SW_E_TABLE; }
        const uint16_t *map = (const uint16_t *)((uint8_t *)base + y->map_at), *own = (const uint16_t *)((uint8_t *)base + y->owner_at); uint32_t in = 0;
        for (uint32_t e = 0; e < y->n; e++) if (map[e] != SC3_SW_NONE) { if (map[e] >= y->slots || own[map[e]] != e) return SC3_SW_E_TABLE; in++; }
        for (uint32_t s = 0; s < y->slots; s++) if (own[s] == SC3_SW_NONE) in++; /* empty after an error */
        if (in != y->slots) return SC3_SW_E_TABLE; }
    if (!(h->gain > 0.0f && h->gain < 1e21f)) return SC3_SW_E_TABLE;
    for (uint32_t l = 0; l < h->layers; l++) { const struct sc3_sw_layer *y = h->layer + l; const uint32_t *fill = (const uint32_t *)((uint8_t *)base + y->fill_at); for (uint32_t s = 0; s < y->slots; s++) if (fill[s]) { w->at_layer[fill[s] % SC3_SW_RING] = (uint16_t)l; w->at_slot[fill[s] % SC3_SW_RING] = (uint16_t)s; } } /* orders of the connection before */
    w->h = h; w->sent = h->sent; w->gain = h->gain; return 0;
}
/* for a session: opens what the header names, once; w0, size: area 0 */
static inline int sc3_sw_find(struct sc3_sw *w, void *w0, uint64_t size, uint32_t flags) {
    if (w->h || !(flags & SC3_MA_FLAG_SWAP)) return 0;
    const struct sc3_sw_where *q = sc3_sw_where_of(w0); if (q->magic != SC3_SW_MAGIC || q->off < 131072u || q->off > size || q->bytes > size - q->off) return SC3_SW_E_TABLE;
    const int rc = sc3_sw_open(w, (uint8_t *)w0 + q->off, q->bytes); if (rc) return rc;
    for (uint32_t l = 0; l < q->layers; l++) if (l >= w->h->layers || (q->slots[l] ? q->slots[l] : w->h->layer[l].n) != w->h->layer[l].slots) { w->h = NULL; return SC3_SW_E_TABLE; }
    if (q->layers != w->h->layers) { w->h = NULL; return SC3_SW_E_TABLE; }
    return 0;
}
/* does layer l have fewer slots than experts? If not, an expert's slot is its number */
static inline int sc3_sw_on(const struct sc3_sw *w, uint32_t l) { return w->h && l < w->h->layers && w->h->layer[l].slots < w->h->layer[l].n; }
static inline void sc3_sw_end(struct sc3_sw *w, uint32_t l) { const struct sc3_sw_layer *y = w->h->layer + l; memset(SC3_SW_AT(w, y, use_at, uint8_t), 0, y->n); if (w->begun == l + 1u) w->begun = 0u; }
/* a batch that was begun early and broke off before its experts: they are not needed any more */
static inline void sc3_sw_drop(struct sc3_sw *w) { if (w->begun) sc3_sw_end(w, w->begun - 1u); }
/* before every request: later picks count more, which is the same as letting the earlier ones fade */
static inline void sc3_sw_tick(struct sc3_sw *w) {
    if (!w->h) return;
    sc3_sw_drop(w);
    w->gain /= w->h->decay; w->h->gain = w->gain; if (w->gain < 1e20f) return;
    for (uint32_t l = 0; l < w->h->layers; l++) { const struct sc3_sw_layer *y = w->h->layer + l; float *heat = SC3_SW_AT(w, y, heat_at, float); for (uint32_t e = 0; e < y->n; e++) heat[e] /= w->gain; }
    w->h->gain = w->gain = 1.0f;
}
/* has order i of the ring ended? 1: not yet; 0: yes, and it is settled; below 0: it failed, its slot is empty again */
static inline int sc3_sw_settle(struct sc3_sw *w, uint32_t i) {
    if (w->at_slot[i] == SC3_SW_NONE) return 0;
    const struct sc3_sw_layer *y = w->h->layer + w->at_layer[i]; const uint32_t s = w->at_slot[i]; uint32_t *fill = SC3_SW_AT(w, y, fill_at, uint32_t);
    SC3_SW_INV(w->h->done + (i & ~31u), 128u); const uint32_t d = __atomic_load_n(w->h->done + i, __ATOMIC_ACQUIRE); if ((d & ~SC3_SW_FAILED) != fill[s]) return 1;
    fill[s] = 0; w->at_slot[i] = SC3_SW_NONE; if (!(d & SC3_SW_FAILED)) return 0;
    uint16_t *own = SC3_SW_AT(w, y, owner_at, uint16_t); SC3_SW_AT(w, y, map_at, uint16_t)[own[s]] = SC3_SW_NONE; own[s] = SC3_SW_NONE; return SC3_SW_E_READ;
}
static inline int sc3_sw_wait(struct sc3_sw *w, uint32_t i) {
    int rc = sc3_sw_settle(w, i); if (rc <= 0) return rc;
    const uint64_t t0 = SC3_SW_NOW(); uint64_t t = t0; while ((rc = sc3_sw_settle(w, i)) > 0) { SC3_SW_PAUSE(); if ((t = SC3_SW_NOW()) - t0 > SC3_SW_WAIT) return SC3_SW_E_LATE; } /* the slot stays taken: the host may still write into it */
    w->h->waits++; w->h->waited += SC3_SW_NOW() - t0; return rc;
}
/* who gives its slot to expert f of layer y: an empty slot, then the coldest that is not needed (use 0) or not any more (2), then, if later != 0, the one needed last, if that is after f. Never one that is just being filled */
static inline uint32_t sc3_sw_victim(const struct sc3_sw *w, const struct sc3_sw_layer *y, uint32_t f, int later) {
    const uint16_t *own = SC3_SW_AT(w, y, owner_at, uint16_t); const uint32_t *fill = SC3_SW_AT(w, y, fill_at, uint32_t); const float *heat = SC3_SW_AT(w, y, heat_at, float); const uint8_t *use = SC3_SW_AT(w, y, use_at, uint8_t);
    uint32_t cold = SC3_SW_NONE, last = SC3_SW_NONE; float c = 0.0f;
    for (uint32_t s = 0; s < y->slots; s++) { const uint32_t e = own[s]; if (fill[s]) continue; if (e == SC3_SW_NONE) return s;
        if (use[e] != 1u) { if (cold == SC3_SW_NONE || heat[e] < c) { cold = s; c = heat[e]; } } else if (e > f && (last == SC3_SW_NONE || e > own[last])) last = s; }
    return cold != SC3_SW_NONE ? cold : later ? last : SC3_SW_NONE;
}
/* orders expert e of layer l; 1: there is no slot for it now */
static inline int sc3_sw_send(struct sc3_sw *w, uint32_t l, uint32_t e, int later) {
    const struct sc3_sw_layer *y = w->h->layer + l; const uint32_t no = w->sent + 1u, i = no % SC3_SW_RING; if (no & SC3_SW_FAILED) return SC3_SW_E_TABLE;
    uint32_t s = sc3_sw_victim(w, y, e, later);
    if (s == SC3_SW_NONE) { /* read long ago, but nobody has looked: experts of a token that broke off. One that is needed now (use 1) is left alone: whoever needs it has to hear if it failed */
        const uint8_t *use = SC3_SW_AT(w, y, use_at, uint8_t); const uint16_t *own = SC3_SW_AT(w, y, owner_at, uint16_t);
        for (uint32_t j = 0; j < SC3_SW_RING; j++) if (w->at_slot[j] != SC3_SW_NONE && w->at_layer[j] == l && use[own[w->at_slot[j]]] != 1u) (void)sc3_sw_settle(w, j);
        s = sc3_sw_victim(w, y, e, later); }
    if (s == SC3_SW_NONE) return 1;
    if (w->at_slot[i] != SC3_SW_NONE) { const int rc = sc3_sw_wait(w, i); if (rc == SC3_SW_E_LATE) return rc; } /* its place in the ring; whoever needs that expert finds out that it failed */
    uint16_t *map = SC3_SW_AT(w, y, map_at, uint16_t), *own = SC3_SW_AT(w, y, owner_at, uint16_t); if (own[s] != SC3_SW_NONE) map[own[s]] = SC3_SW_NONE;
    own[s] = (uint16_t)e; map[e] = (uint16_t)s; SC3_SW_AT(w, y, fill_at, uint32_t)[s] = no; w->at_layer[i] = (uint16_t)l; w->at_slot[i] = (uint16_t)s;
    w->h->order[i] = (struct sc3_sw_order){ no, l, e, s }; SC3_SW_CLEAN(w->h->order + (i & ~7u), 128u); w->sent = no; __atomic_store_n(&w->h->sent, no, __ATOMIC_RELEASE); SC3_SW_CLEAN(&w->h->sent, 128u); w->h->misses++; return 0;
}
/* waits until expert e, which lies in a slot or is on its way there, can be read; *slot: where */
static inline int sc3_sw_there(struct sc3_sw *w, uint32_t l, uint32_t e, uint32_t *slot) {
    const struct sc3_sw_layer *y = w->h->layer + l; const uint32_t s = SC3_SW_AT(w, y, map_at, uint16_t)[e]; if (s == SC3_SW_NONE) return SC3_SW_E_READ;
    const uint32_t no = SC3_SW_AT(w, y, fill_at, uint32_t)[s]; if (no) { const int rc = sc3_sw_wait(w, no % SC3_SW_RING); if (rc) return rc; }
    *slot = s; return 0;
}
/* all places of layer l are needed or being filled: waits for one that is filled for nobody any more, which a request that broke off had ordered. 1: there is none */
static inline int sc3_sw_room(struct sc3_sw *w, uint32_t l) {
    const struct sc3_sw_layer *y = w->h->layer + l; const uint8_t *use = SC3_SW_AT(w, y, use_at, uint8_t); const uint16_t *own = SC3_SW_AT(w, y, owner_at, uint16_t);
    for (uint32_t j = 1; j <= SC3_SW_RING; j++) { const uint32_t i = (w->sent + j) % SC3_SW_RING; if (w->at_slot[i] != SC3_SW_NONE && w->at_layer[i] == l && use[own[w->at_slot[i]]] != 1u) return sc3_sw_wait(w, i) == SC3_SW_E_LATE ? SC3_SW_E_LATE : 0; } /* the oldest first; one that failed leaves an empty place */
    return 1;
}
/* One token: its k experts, all different, are counted and what is missing is ordered. Can be called long before sc3_sw_have(), so that something else runs while the file is read */
static inline int sc3_sw_want(struct sc3_sw *w, uint32_t l, const uint32_t *ids, uint32_t k) {
    const struct sc3_sw_layer *y = w->h->layer + l; float *heat = SC3_SW_AT(w, y, heat_at, float); uint8_t *use = SC3_SW_AT(w, y, use_at, uint8_t); const uint16_t *map = SC3_SW_AT(w, y, map_at, uint16_t); int rc = 0; if (k > y->slots) return SC3_SW_E_FULL;
    for (uint32_t j = 0; j < k; j++) if (ids[j] >= y->n) return SC3_SW_E_TABLE;
    for (uint32_t j = 0; j < k; j++) { heat[ids[j]] += w->gain; use[ids[j]] = 1u; }
    for (uint32_t j = 0; j < k && !rc; j++) if (map[ids[j]] == SC3_SW_NONE) { while ((rc = sc3_sw_send(w, l, ids[j], 0)) == 1 && (rc = sc3_sw_room(w, l)) == 0) ; if (rc == 1) rc = SC3_SW_E_FULL; }
    w->h->picks += k; for (uint32_t j = 0; j < k; j++) use[ids[j]] = 0u;
    return rc;
}
/* the same token, right before its experts are read; slots: k numbers. Until the layer's next call nobody takes them away */
static inline int sc3_sw_have(struct sc3_sw *w, uint32_t l, const uint32_t *ids, uint32_t k, uint32_t *slots) { for (uint32_t j = 0; j < k; j++) { const int rc = sc3_sw_there(w, l, ids[j], slots + j); if (rc) return rc; } return 0; }
/* one token whose experts are known before other steps run: what is missing is read meanwhile, and sc3_sw_places() of this layer, with the same ids, only waits. No step in between may use this layer */
static inline int sc3_sw_early(struct sc3_sw *w, uint32_t l, const uint32_t *ids, uint32_t k) { if (!sc3_sw_on(w, l)) return 0; const int rc = sc3_sw_want(w, l, ids, k); w->asked = rc ? 0u : l + 1u; return rc; }
/* one token, both at once: at[j] is where expert ids[j] lies, its number if the layer has all */
static inline int sc3_sw_places(struct sc3_sw *w, uint32_t l, const uint32_t *ids, uint32_t k, uint32_t *at) {
    if (!sc3_sw_on(w, l)) { for (uint32_t j = 0; j < k; j++) at[j] = ids[j]; return 0; }
    int rc = 0; if (w->asked == l + 1u) w->asked = 0u; else rc = sc3_sw_want(w, l, ids, k);
    return rc ? rc : sc3_sw_have(w, l, ids, k, at);
}
/* A batch: at[e] to at[e + 1] are the tokens that chose expert e. Then for every expert with tokens, in ascending order, sc3_sw_next() before its weights are read and sc3_sw_past() when they have been, and sc3_sw_end(), after an error, too */
static inline int sc3_sw_begin(struct sc3_sw *w, uint32_t l, const uint32_t *at) {
    const struct sc3_sw_layer *y = w->h->layer + l; float *heat = SC3_SW_AT(w, y, heat_at, float); uint8_t *use = SC3_SW_AT(w, y, use_at, uint8_t); const float all = (float)(at[y->n] - at[0]), g = all > SC3_SW_CAP ? w->gain * SC3_SW_CAP / all : w->gain; uint32_t p = 0;
    if (w->asked == l + 1u) w->asked = 0u; /* that token never got to its experts */
    for (uint32_t e = 0; e < y->n; e++) { const uint32_t c = at[e + 1u] - at[e]; heat[e] += (float)c * g; use[e] = c != 0u; p += c != 0u; }
    w->h->picks += p; return 0;
}
static inline int sc3_sw_ask(struct sc3_sw *w, uint32_t l, uint32_t e) { /* orders e and those behind it */
    const struct sc3_sw_layer *y = w->h->layer + l; const uint8_t *use = SC3_SW_AT(w, y, use_at, uint8_t); const uint16_t *map = SC3_SW_AT(w, y, map_at, uint16_t); const uint32_t *fill = SC3_SW_AT(w, y, fill_at, uint32_t); int rc;
    if (e >= y->n || use[e] != 1u) return SC3_SW_E_TABLE;
    if (map[e] == SC3_SW_NONE && (rc = sc3_sw_send(w, l, e, 1)) != 0) return rc == 1 ? SC3_SW_E_FULL : rc;
    uint32_t most = y->slots / 2u < SC3_SW_AHEAD ? y->slots / 2u : SC3_SW_AHEAD; /* those that come are never given away: the rest has to leave a choice */
    for (uint32_t f = e + 1u; f < y->n && most; f++) if (use[f] == 1u) { if (map[f] == SC3_SW_NONE) { if ((rc = sc3_sw_send(w, l, f, 1)) == 1) break; if (rc) return rc; most--; } else if (fill[map[f]] && sc3_sw_settle(w, fill[map[f]] % SC3_SW_RING) == 1) most--; }
    return 0;
}
static inline int sc3_sw_next(struct sc3_sw *w, uint32_t l, uint32_t e, uint32_t *slot) { const int rc = sc3_sw_ask(w, l, e); return rc ? rc : sc3_sw_there(w, l, e, slot); }
/* the same without waiting; 1: it is on its way. SC3_SW_E_FULL: no slot before sc3_sw_past() of an earlier one. For threads that take turns, one at a time */
static inline int sc3_sw_try(struct sc3_sw *w, uint32_t l, uint32_t e, uint32_t *slot) {
    int rc = sc3_sw_ask(w, l, e); if (rc) return rc; const struct sc3_sw_layer *y = w->h->layer + l; const uint32_t s = SC3_SW_AT(w, y, map_at, uint16_t)[e]; if (s == SC3_SW_NONE) return SC3_SW_E_READ;
    const uint32_t no = SC3_SW_AT(w, y, fill_at, uint32_t)[s]; if (no && (rc = sc3_sw_settle(w, no % SC3_SW_RING)) != 0) return rc; *slot = s; return 0;
}
static inline void sc3_sw_past(struct sc3_sw *w, uint32_t l, uint32_t e) { SC3_SW_AT(w, w->h->layer + l, use_at, uint8_t)[e] = 2u; }
/* A batch whose experts are known before other steps run: begins it and orders what is missing, in the order of need, as far as places are free that this batch does not need. Never waits.
 * The layer's step then asks sc3_sw_begun() and leaves out sc3_sw_begin(). No step in between may use this layer */
static inline int sc3_sw_begin_early(struct sc3_sw *w, uint32_t l, const uint32_t *at) {
    sc3_sw_drop(w); if (!sc3_sw_on(w, l)) return 0;
    sc3_sw_begin(w, l, at); w->begun = l + 1u;
    const struct sc3_sw_layer *y = w->h->layer + l; const uint8_t *use = SC3_SW_AT(w, y, use_at, uint8_t); const uint16_t *map = SC3_SW_AT(w, y, map_at, uint16_t); int rc;
    uint32_t most = SC3_SW_RING - 1u - SC3_SW_AHEAD; if (most > y->slots / 2u) most = y->slots / 2u; /* the step itself orders more, and finds room in the ring */
    for (uint32_t e = 0; e < y->n && most; e++) if (use[e] && map[e] == SC3_SW_NONE) {
        if (sc3_sw_settle(w, (w->sent + 1u) % SC3_SW_RING) == 1) break;
        if ((rc = sc3_sw_send(w, l, e, 0)) == 1) break;
        if (rc) { sc3_sw_drop(w); return rc; } most--; }
    return 0;
}
static inline int sc3_sw_begun(const struct sc3_sw *w, uint32_t l) { return w->begun == l + 1u; }
#endif
