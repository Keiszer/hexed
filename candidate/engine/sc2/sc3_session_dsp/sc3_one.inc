/* SC3_ONE_CODE (bit 32768 of R of SC3_OP_QWEN4_CHAIN, asked for = on; single tokens only, pairs refuse it): code asked for ahead when tokens are written one at a time. Included by sc3session_impl.c.
 * No step of a single token empties the whole cache, but between two turns of a session the other one runs, and a kernel whose format has not come for three layers has left the cache, too: first layers of a
 * session took 180 to 210 us a token more than later ones, experts 7 us more for each such kernel (logs of 2026-12-25). That missing code is the reason is not shown.
 *   the main thread, when a request comes: the mix; when it has the fast memory: sc3_chain_run; before it wakes the others: the plan of a GDN layer
 *   the threads, in the first mix before GDN, before the experts and before attention: the code of that step, a piece a thread
 *   the threads, in every mix before experts: kernels and preparation of inputs that have not run for SC3_ONE_AGE layers of this request
 * They ask when their part of the mix's first matrix is multiplied: before that they fetch the residual, and a second request of a thread may replace the first. Only hints: results cannot change.
 * The pieces are in sc3_pp_code.inc, for sim-test/checkgap/code_spans.py. */
#define SC3_ONE 1
#define SC3_ONE_AGE 3u
#define SC3_ONE_KERN 5u /* the most a layer can need: two ways to prepare inputs, three kernels */
#define SC3_ONE_SEEN 8u
enum { SC3_ONE_NONE, SC3_ONE_START, SC3_ONE_GDN, SC3_ONE_EXP, SC3_ONE_ATT, SC3_ONE_STEPS };
struct sc3_one {
    uint32_t on, busy;                                      /* asked for; the threads of this mix have something to ask for */
    uint32_t step, n_step, n_kern, first;                   /* this mix: whose code, its pieces, kernels; bits of the steps that have had theirs */
    struct { const void *at; uint32_t lines; } kern[SC3_ONE_KERN];
    struct { const void *at; uint32_t layer; } seen[SC3_ONE_SEEN]; uint32_t n_seen;
    uint32_t start, steps, kerns;                           /* asked for in this request: pieces by the main thread, by the threads, kernels */
    uint8_t did[8];                                         /* by thread, this mix: 1 a piece, 2 a kernel */
};
static struct sc3_one sc3_one __attribute__((aligned(128))); /* not in sc3_ctx, whose fields stay where they are */
static uint32_t sc3_one_piece(uint32_t step, uint32_t k, const void **at); /* sc3_pp_code.inc: lines of piece k, 0 behind the last */
static void sc3_one_fetch(const void *at, uint32_t lines) { Q6_l2fetch_AP((void *)((uintptr_t)at & ~(uintptr_t)127), 128ull << 32 | 128u << 16 | lines); }
/* every request, before anything of it runs */
static void sc3_one_begin(uint32_t on) { sc3_one.on = on; sc3_one.busy = 0u; if (on) { sc3_one.first = sc3_one.n_seen = 0u; sc3_one.start = sc3_one.steps = sc3_one.kerns = 0u; memset(sc3_one.did, 0, sizeof sc3_one.did); } }
static void sc3_one_start(uint32_t k) { const void *at; uint32_t n; if (sc3_one.on && (n = sc3_one_piece(SC3_ONE_START, k, &at)) != 0u) { sc3_one_fetch(at, n); sc3_one.start++; } }
/* before a mix, the threads are idle: mode is that of gate, up and down when experts follow, else NULL. layer counts from the request's first */
static void sc3_one_next(uint32_t step, uint32_t layer, const uint32_t *mode) {
    struct sc3_one *o = &sc3_one; const void *at; if (!o->on) return;
    o->step = SC3_ONE_NONE; o->n_step = o->n_kern = 0u;
    if (!(o->first >> step & 1u)) { o->first |= 1u << step; o->step = step; while (o->n_step < 8u && sc3_one_piece(step, o->n_step, &at)) o->n_step++; }
    for (uint32_t i = 0; mode && i < 6u; i++) { /* preparation of the inputs, then the kernel for one token */
        at = NULL; const uint32_t n = sc3_qk_code(mode[i % 3u], i / 3u, &at); if (!n) continue;
        uint32_t k = 0; while (k < o->n_seen && o->seen[k].at != at) k++;
        const int cold = k == o->n_seen || layer - o->seen[k].layer >= SC3_ONE_AGE; /* one that this layer has already asked for is 0 layers old */
        if (k == o->n_seen) { if (k == SC3_ONE_SEEN) continue; o->seen[k].at = at; o->n_seen++; }
        o->seen[k].layer = layer; if (cold && o->n_kern < SC3_ONE_KERN && o->n_step + o->n_kern < 8u) { o->kern[o->n_kern].at = at; o->kern[o->n_kern++].lines = n; }
    }
    o->busy = o->n_step + o->n_kern != 0u;
}
static void sc3_one_ask(uint32_t tid) { /* in a mix, every thread */
    struct sc3_one *o = &sc3_one; const void *at; if (!o->busy) return;
    if (tid < o->n_step) { const uint32_t n = sc3_one_piece(o->step, tid, &at); sc3_one_fetch(at, n); o->did[tid] = 1u; }
    else if (tid - o->n_step < o->n_kern) { const uint32_t k = tid - o->n_step; sc3_one_fetch(o->kern[k].at, o->kern[k].lines); o->did[tid] = 2u; }
}
static void sc3_one_done(void) { /* after a mix, all threads have left it */
    struct sc3_one *o = &sc3_one; if (!o->busy) return;
    for (uint32_t t = 0; t < 8u; t++) { o->steps += o->did[t] == 1u; o->kerns += o->did[t] == 2u; o->did[t] = 0u; } o->busy = 0u;
}
/* for the reply: SC3_ONE_DID, 8 bits each of start, steps, kernels; 0 when not asked for */
static uint64_t sc3_one_report(void) { const struct sc3_one *o = &sc3_one; return o->on ? (uint64_t)SC3_ONE_DID | (o->start & 255u) | (o->steps & 255u) << 8 | (o->kerns & 255u) << 16 : 0u; }
