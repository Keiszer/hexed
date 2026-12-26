/* Part of sc3session_impl.c (SC3_QWEN4_AHEAD, default OFF): inside sc3_chain_run a block's threads queue the first weights of the block after it behind their own last
 * transfers. Between two blocks the memory used to stand still for 5 to 7 us, about 150 times a token: the last strips are multiplied, the threads meet, the next block
 * starts. Same numbers as without, bit for bit; only the time of the transfers changes.
 *   after GDN, attention, experts:  gamma and the first chunks of the next mix's down matrix, after GDN eight more. The experts queue gamma and these first of all, for the
 *                                   time until the route is known, and all the other chunks whenever the calculation leaves gaps between their own transfers
 *   during the mix before experts:  the router's strips
 *   during the mix before GDN:      the first strips of GDN's input matrix
 *   during the indexer:             the first strips of the attention's query matrix, behind the indexer's own weights and, up to 15,360 tokens, its blocks of keys
 * Memory: every target lies where neither the running block (from the moment its last own transfer is queued) nor the next one (until it has read it) keeps anything.
 *   GDN's strips 0x4C4000 to 0x600000: behind the mix. GDN puts the last third of its input matrix there; that waits until all threads have used the early strips.
 *   router       0x600000 to 0x744000, where the mix's more chunks are: queued when all threads have read those (over). The experts keep nothing there when they load
 *                whole shares.
 *   mix          0x754000 to 0x800000: in GDN the states of the last heads, so not on tokens that store the states (every eighth of a layer); in the attention behind
 *                the output matrix (SC3_FAE_OUT_B), where the rows' sums were.
 *                More of it at 0x600000 to 0x744000: after GDN on the same tokens, during the experts once all threads have read the router. During the experts four chunks
 *                also at 0x513000 to 0x5B5000 (rest); GDN's strips come there when all threads have read them (over).
 *   query strips 0 to 0x300000 and, thread after thread, 0x76000 up to every 0x400000 + 0x80000 t: the attention's own slots, and those of its key and value strips, which
 *                are queued after these are used up. The indexer works at 0x300000 to 0x38A000 then, where the attention puts its input afterwards, and
 *                has its blocks of keys at 0x780000 to 0x800000.
 * sc3_chain_run says what is next (want), the threads queue it (got), and sc3_ahead_next hands it over (have). After an error every queue is emptied (kind 43). */
#define SC3_AHEAD_GDN_AT 0x4C4000u
#define SC3_AHEAD_GDN_T  0x27800u
#define SC3_AHEAD_MIX_AT 0x754000u
#define SC3_AHEAD_MORE_AT 0x600000u
#define SC3_AHEAD_REST_AT 0x513000u
_Static_assert(SC3_MOEO_SH <= SC3_AHEAD_REST_AT && SC3_AHEAD_REST_AT + 8u * SC3_HC_REST_T <= SC3_AHEAD_MORE_AT, "rest of the next mix");
#define SC3_AHEAD_RT_AT  SC3_AHEAD_MORE_AT
#define SC3_AHEAD_RT_T   SC3_HC_MORE_T
_Static_assert(SC3_AHEAD_RT_T >= 131072u, "a router strip in a thread's part");
_Static_assert(SC3_AHEAD_GDN_AT + 8u * SC3_AHEAD_GDN_T <= SC3_AHEAD_MORE_AT && SC3_MOEO_SH <= SC3_AHEAD_MORE_AT && SC3_AHEAD_MORE_AT + 8u * SC3_HC_MORE_T <= SC3_AHEAD_MIX_AT, "more of the next mix");
_Static_assert(SC3_AHEAD_MIX_AT + 8u * SC3_HC_PRE_T <= SC3_GDN_EARLY_VTCM && SC3_AHEAD_RT_AT + 8u * SC3_AHEAD_RT_T <= SC3_AHEAD_MIX_AT && SC3_AHEAD_GDN_AT + 8u * SC3_AHEAD_GDN_T <= SC3_GDN_EARLY_STATE
               && SC3_MOEO_SH <= SC3_AHEAD_RT_AT && SC3_HC_NT * (SC3_HC_VTCM_T + SC3_HC_EARLY_UP_T) + SC3_HC_EARLY_WS <= SC3_AHEAD_GDN_AT, "early weights memory map");
#ifdef SC3_QWEN4_FA_EARLY
#define SC3_AHEAD_FA_T   0x60000u
#define SC3_AHEAD_QSA_AT 0x300000u
#define SC3_AHEAD_FA_B   0x38A000u
#define SC3_AHEAD_FA_BT  0x76000u
#define SC3_AHEAD_FA_B_STEP 0x80000u
#define SC3_AHEAD_KEYS_AT 0x780000u
_Static_assert(SC3_AHEAD_FA_B + 7u * SC3_AHEAD_FA_B_STEP + SC3_AHEAD_FA_BT <= SC3_AHEAD_KEYS_AT && SC3_AHEAD_KEYS_AT + 8u * SC3_QSA_AHEAD_T <= SC3_GDN_EARLY_VTCM, "blocks of keys beside the query strips");
_Static_assert(SC3_AHEAD_QSA_AT >= 8u * SC3_AHEAD_FA_T && SC3_AHEAD_QSA_AT + SC3_QSA_OPT_VTCM <= SC3_AHEAD_FA_B && SC3_AHEAD_FA_BT <= SC3_AHEAD_FA_B_STEP, "query strips beside the indexer");
/* leaves out the first k strips */
static void sc3_ahead_from(struct sc3_qk_run *q, uint32_t k) { k = k < q->n ? k : q->n; q->src += (uint64_t)k * q->bytes; q->out += k * 32u; q->n -= k; q->cap = q->n; }
static int sc3_ahead_query(struct sc3_ctx *c, dma_ring *r, uint32_t tid) {
    struct sc3_fa_early *L = &c->fa_early[tid]; uint8_t *vt = c->vtcm_base; uint32_t k = 0;
    L->f = (struct sc3_qk_fifo){ .r = r };
    for (uint32_t i = 0; i < 2u; i++) {
        struct sc3_qk_run *p = &L->p[i];
        sc3_qk_run_init(p, &c->fa_job[0], tid, i ? vt + SC3_AHEAD_FA_B + tid * SC3_AHEAD_FA_B_STEP : vt + tid * SC3_AHEAD_FA_T, i ? SC3_AHEAD_FA_BT : SC3_AHEAD_FA_T, NULL, 0u, vt + SC3_AHEAD_QSA_AT);
        sc3_ahead_from(p, k); if (p->n > p->na) p->n = p->cap = p->na;
        k += p->n; const int rc = sc3_qk_run_push(p, &L->f); if (rc) return rc;
    }
    return 0;
}
#endif
/* The next mix's chunk k, or gamma for -1: to its place */
static int sc3_ahead_chunk(struct sc3_ctx *c, dma_ring *r, uint32_t tid, int32_t k) {
    const struct sc3_ahead *a = &c->ahead; uint8_t *v = c->vtcm_base; const uint32_t n = SC3_HC_CHUNK * a->groups * SC3_HC_TILE, nr = SC3_HC_PRE + (a->first ? SC3_HC_REST : 0u);
    if (k < 0) return gg_push(r, (dma_addr_t)(uintptr_t)(v + SC3_AHEAD_MIX_AT + tid * SC3_HC_PRE_T), (dma_addr_t)(uintptr_t)(a->gamma + tid * 1024u), 4096u) ? 0 : -41;
    v += (uint32_t)k < SC3_HC_PRE ? SC3_AHEAD_MIX_AT + tid * SC3_HC_PRE_T + 4096u + k * n : (uint32_t)k < nr ? SC3_AHEAD_REST_AT + tid * SC3_HC_REST_T + (k - SC3_HC_PRE) * n : SC3_AHEAD_MORE_AT + tid * SC3_HC_MORE_T + (k - nr) * n;
    return gg_push(r, (dma_addr_t)(uintptr_t)v, (dma_addr_t)(uintptr_t)(a->down + ((uint64_t)tid * (32u / SC3_HC_CHUNK) + k) * n), n) ? 0 : -41;
}
/* At the start of the experts: gamma and the first chunks. How many transfers, or -41 */
static int sc3_ahead_first(void *ctx, dma_ring *r, uint32_t tid) {
    for (int32_t k = -1; k < (int32_t)SC3_HC_PRE; k++) if (sc3_ahead_chunk(ctx, r, tid, k)) return -41;
    return 1 + (int)SC3_HC_PRE;
}
/* While the experts run: the next chunk after those, a->in[tid] + SC3_HC_PRE. 1 queued, 0 nothing left, -41 */
static int sc3_ahead_more(void *ctx, dma_ring *r, uint32_t tid) {
    struct sc3_ctx *c = ctx; struct sc3_ahead *a = &c->ahead; const uint32_t i = a->in[tid]; if (i >= SC3_HC_MORE + (a->first ? SC3_HC_REST : 0u)) return 0;
    if (sc3_ahead_chunk(c, r, tid, (int32_t)(SC3_HC_PRE + i))) return -41;
    a->in[tid] = (uint8_t)(i + 1u); return 1;
}
/* One thread's part of what comes next, once: called when its own last transfer is queued. 0 or -41 */
static int sc3_ahead_queue(void *ctx, dma_ring *r, uint32_t tid) {
    struct sc3_ctx *c = ctx; struct sc3_ahead *a = &c->ahead; const uint32_t w = a->want;
    if (w == SC3_AHEAD_NONE || a->got[tid]) return 0;
    a->got[tid] = 1u; /* first, so that a part of it is thrown away too */
    if (w == SC3_AHEAD_MIX) {
        int rc = a->first ? 0 : sc3_ahead_first(ctx, r, tid); if (rc < 0) return rc;
        if (a->more) { const uint8_t k = a->in[tid]; while ((rc = sc3_ahead_more(ctx, r, tid)) == 1) { } if (rc) return rc; a->in[tid] = k; } /* what is left of them; in: those that have arrived */
        return 0;
    }
#ifdef SC3_QWEN4_FA_EARLY
    if (w == SC3_AHEAD_QUERY) return sc3_ahead_query(c, r, tid);
#endif
    if (w == SC3_AHEAD_EXPERTS) return gg_push(r, (dma_addr_t)(uintptr_t)(c->vtcm_base + SC3_AHEAD_RT_AT + tid * SC3_AHEAD_RT_T), (dma_addr_t)(a->router + tid * 131072ull), 131072u) ? 0 : -41;
    struct sc3_gdn_late *L = &c->gdn_late[tid];
    L->f = (struct sc3_qk_fifo){ .r = r };
    sc3_qk_run_init(&L->p, &c->qk_job, tid, c->vtcm_base + SC3_AHEAD_GDN_AT + tid * SC3_AHEAD_GDN_T, SC3_AHEAD_GDN_T, NULL, 0u, c->vtcm_base + SC3_GDN_LATE_IN);
    if (L->p.n > L->p.na) L->p.n = L->p.cap = L->p.na;
    return sc3_qk_run_push(&L->p, &L->f);
}
