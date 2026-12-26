/* Part of sc3session_impl.c (SC3_QWEN4_FA_EARLY, default off): one attention block, one token, in a single hand-off.
 * The parts, with a meeting point after each but the last:
 *   0  first strips of the query matrix queued, inputs staged
 *   1  query matrix; key and value matrix queued behind its last strips
 *   2  first strips of the output matrix queued; norms and rotation, this token's cache rows
 *   3  decode over the cache with the output gate, the output matrix's input staged
 *   4  output matrix
 * Kind 45 empties the queue after an error. Memory: 8 x 384 KiB slots, the staged inputs, 8 x 512 KiB for key and value
 * strips; the output matrix takes all of it over in part 2. */
#define SC3_FAE_T      0x60000u
#define SC3_FAE_ACT    0x300000u
#define SC3_FAE_ACT_KV 0x340000u
#define SC3_FAE_KV     0x380000u
#define SC3_FAE_KV_T   0x80000u
#ifdef SC3_QWEN4_AHEAD
#define SC3_FAE_OUT_B  0x54000u /* of it, what the output matrix may use: thread 7's ends where the next mix's early chunks begin */
_Static_assert(SC3_FAE_KV + 7u * SC3_FAE_KV_T + SC3_FAE_OUT_B <= SC3_AHEAD_MIX_AT, "output matrix beside the next mix");
#else
#define SC3_FAE_OUT_B  SC3_FAE_KV_T
#endif
#ifdef SC3_QWEN4_AHEAD
_Static_assert(SC3_AHEAD_FA_T == SC3_FAE_T && SC3_AHEAD_QSA_AT == SC3_FAE_ACT && SC3_AHEAD_FA_B >= SC3_FAE_KV && SC3_AHEAD_FA_B + SC3_AHEAD_FA_BT <= SC3_FAE_KV + SC3_FAE_KV_T && SC3_AHEAD_FA_B_STEP == SC3_FAE_KV_T, "early query strips");
#endif
_Static_assert(8u * SC3_FAE_T <= SC3_FAE_ACT && SC3_FAE_KV + 8u * SC3_FAE_KV_T <= SC3_GDN_EARLY_VTCM, "early attention memory map");
#ifdef SC3_QWEN4_FA_ROWS
/* With the rows shared out among the threads (sc3_qwen4_fa_rows.c) part 3 is two: every thread sums its rows for all queries, and after a meeting point the
 * sums are put together. A thread's part lies behind the output matrix's memory. */
#define SC3_FAE_PARTS 6u
#define SC3_FAE_ROWS   0x780000u
#define SC3_FAE_ROWS_T 0x10000u
_Static_assert(SC3_FAE_KV + 8u * SC3_FAE_KV_T <= SC3_FAE_ROWS && SC3_FAE_ROWS + 8u * SC3_FAE_ROWS_T <= SC3_GDN_EARLY_VTCM && sizeof(struct sc3_fa_part) <= SC3_FAE_ROWS_T, "memory of the attention's rows");
#ifdef SC3_QWEN4_AHEAD
/* The cached rows come by transfer, too: through the cache eight threads together get about 14 GB/s, by transfer more than 100. A thread's blocks of 32 rows (keys, then values) go through
 * SC3_FAE_LOADS slots behind what the output matrix uses; the first are queued in part 2, before the output matrix's strips, the others as slots get free. By transfer come rows below
 * c->fa_mem, which are in memory and not only in the cache; the newest, and rows of a list that are not four neighbours, come through the cache as before.
 * SC3_FAE_RUN: a list's rows are transferred only in runs of at least so many groups of four: short transfers cost as much time as long ones. */
#define SC3_FAE_LOAD   (SC3_FAE_KV + SC3_FAE_OUT_B)
#define SC3_FAE_LOAD_B 0x4800u
_Static_assert(SC3_FAE_OUT_B + SC3_FAE_LOADS * SC3_FAE_LOAD_B <= SC3_FAE_KV_T && SC3_FAE_LOAD_B == 2u * 32u * 288u, "slots of the attention's rows");
#ifndef SC3_FAE_RUN
#define SC3_FAE_RUN 1u
#endif
/* A layer's selected rows side by side (ordinary memory, SC3_FAK_BYTES): a list's groups of four rows lie scattered in the cache, and fetching 512 of them one by one takes longer than
 * summing them up. From one token to the next most of them stay selected (at 7,000 tokens about 400 of 512, at 75,000 about 300), so each keeps its place here as long as it does, and
 * whole blocks come by transfer. New groups come by transfer from the cache's memory into a part of the slot of their own (transfers have no order, and the block brings the old rows
 * of their places), and behind the output matrix's strips other transfers copy them here for the next token. Only the newest rows, which are not in memory yet, go through the cache.
 * The sums do not depend on the order of the rows; their last bits do. */
#define SC3_FAK_GROUPS 512u
#define SC3_FAK_TABLE  (SC3_FAK_GROUPS * 1152u) /* keys or values of one head */
#define SC3_FAK_BYTES  (4u * SC3_FAK_TABLE)
#ifndef SC3_FAK_DMA
#define SC3_FAK_DMA 3u /* new groups by transfer: 1 read for the sums, 2 copied to their places; without a bit the vector threads do it through the cache */
#endif
#define SC3_FAK_LOADS  4u /* slots of a list kept this way: a block, then its new groups */
_Static_assert(SC3_FAE_OUT_B + SC3_FAK_LOADS * 2u * SC3_FAE_LOAD_B <= SC3_FAE_KV_T && SC3_FAK_LOADS <= SC3_FAE_LOADS && SC3_FAE_LOAD_B == 2u * 8u * 1152u, "slots with new groups");
static inline int sc3_fak_there(const struct sc3_ctx *c, uint32_t group) { return group * 4u + 4u <= c->fa_mem; } /* in memory, not only in the cache */
/* n groups from src + 1,152 from[i] to dst + 1,152 to[i], both rising: two in a transfer, which takes as long as one */
static int sc3_fak_move(struct sc3_fa_early *L, uint8_t *dst, const uint8_t *src, const uint32_t *to, const uint32_t *from, uint32_t n) {
    for (uint32_t i = 0; i < n;) {
        const uint32_t two = i + 1u < n && from[i + 1u] - from[i] <= 0xFFFFFFu / 1152u; /* a transfer's rows lie less than 16 MiB apart */
        if (!gg_push2d(L->f.r, (dma_addr_t)(uintptr_t)(dst + (size_t)to[i] * 1152u), (dma_addr_t)(uintptr_t)(src + (size_t)from[i] * 1152u), 1152u, two ? (from[i + 1u] - from[i]) * 1152u : 1152u,
                       two ? (to[i + 1u] - to[i]) * 1152u : 1152u, 1u + two)) return -41;
        L->f.in++; i += 1u + two;
    }
    return 0;
}
static inline void sc3_fak_clean(const uint8_t *p, uint32_t n) { for (uint32_t i = 0; i < n; i += 64u) SC3_FAK_CLEAN(p + i); }
/* Places for the groups sel[0 .. 2047] (from the indexer: rising, four neighbours each), then n - 2048 single rows. NULL: not for this list, use it as it is. For the main thread. */
static struct sc3_fa_keep *sc3_fak_plan(struct sc3_ctx *c, uint32_t li, uint32_t pos, const uint32_t *sel, uint32_t n, uint32_t seq_max) {
    if (!sel || li >= SC3_QSA_ATTN_LAYERS || c->qsa_plain[li] != pos + 1u || n < 4u * SC3_FAK_GROUPS || n > 4u * SC3_FAK_GROUPS + 3u || seq_max / 4u > 0xFFFFu * 4u || c->fak_none) return NULL;
    struct sc3_fa_keep *K = c->fa_keep[li]; const uint32_t pools = seq_max / 4u;
    if (!K || K->pools != pools) {
        if (K) { free(K->rows); free(K->place); free(K); c->fa_keep[li] = NULL; }
        K = memalign(128, sizeof *K); uint8_t *rows = memalign(4096, SC3_FAK_BYTES); uint32_t *place = memalign(128, (size_t)pools * 4u + 128u);
        if (!K || !rows || !place) { free(K); free(rows); free(place); c->fak_none = 1u; return NULL; } /* no memory: the ordinary way from now on */
        qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)rows, SC3_FAK_BYTES, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE); /* no old line may be written back over what transfers bring */
        memset(K, 0, sizeof *K); memset(place, 0, (size_t)pools * 4u); K->rows = rows; K->place = place; K->pools = pools; c->fa_keep[li] = K;
    }
    if (K->next != pos || pos == 0u) memset(K->group, 0xFF, sizeof K->group); /* rows may have changed since: all are new */
    K->next = 0u; memset(K->fresh, 1, sizeof K->fresh);
    static uint32_t news[SC3_FAK_GROUPS]; uint32_t m = 0;
    for (uint32_t i = 0; i < SC3_FAK_GROUPS; i++) { const uint32_t g = sel[4u * i] >> 2, s = K->place[g]; if (s < SC3_FAK_GROUPS && K->group[s] == g) K->fresh[s] = 0u; else news[m++] = g; }
    for (uint32_t s = 0, i = 0; i < m; s++) if (K->fresh[s]) { K->group[s] = news[i]; K->place[news[i++]] = s; }
    for (uint32_t s = 0; s < SC3_FAK_GROUPS; s++) { const uint32_t r = K->group[s] * 4u; uint32_t *o = K->sel + 4u * s; o[0] = r; o[1] = r + 1u; o[2] = r + 2u; o[3] = r + 3u; }
    for (uint32_t i = 4u * SC3_FAK_GROUPS; i < n; i++) K->sel[i] = sel[i];
    K->news = m; return K;
}
static void sc3_fak_free(struct sc3_ctx *c) { for (uint32_t i = 0; i < SC3_QSA_ATTN_LAYERS; i++) { struct sc3_fa_keep *K = c->fa_keep[i]; if (K) { free(K->rows); free(K->place); free(K); c->fa_keep[i] = NULL; } } }
/* the new groups of this thread's blocks go to their places, once, by transfer from memory to memory */
static int sc3_fak_copy(const struct sc3_ctx *c, struct sc3_fa_early *L) {
    struct sc3_fa_loads *R = &L->rows; const struct sc3_fa_keep *K = c->fa_kept; uint32_t to[SC3_FAK_GROUPS / 4u], from[SC3_FAK_GROUPS / 4u], n = 0; int rc = 0;
    if (!(SC3_FAK_DMA & 2u) || !K || R->copied) return 0;
    R->copied = 1u;
    for (uint32_t s = 8u * R->b0; s < 8u * (R->b0 + R->n) && s < SC3_FAK_GROUPS; s++) if (K->fresh[s] && sc3_fak_there(c, K->group[s])) {
        if (n == SC3_FAK_GROUPS / 4u) return -41;
        to[n] = s; from[n++] = K->group[s]; }
    for (uint32_t m = 0; m < 2u && rc == 0; m++) rc = sc3_fak_move(L, K->rows + (2u * m + R->kv) * (size_t)SC3_FAK_TABLE, (m ? c->fa_v_cache : c->fa_k_cache) + R->head, to, from, n);
    return rc;
}
/* after block b of head kv has been summed up: the new groups that are not in memory yet go to their places */
static void sc3_fak_store(const struct sc3_ctx *c, const struct sc3_fa_keep *K, uint32_t kv, size_t head, uint32_t b) {
    for (uint32_t s = 8u * b; s < 8u * b + 8u; s++) if (K->fresh[s] && !((SC3_FAK_DMA & 2u) && sc3_fak_there(c, K->group[s]))) for (uint32_t m = 0; m < 2u; m++) {
        const HVX_Vector *from = (const HVX_Vector *)((m ? c->fa_v_cache : c->fa_k_cache) + head + (size_t)K->group[s] * 1152u); uint8_t *to = K->rows + (2u * m + kv) * (size_t)SC3_FAK_TABLE + (size_t)s * 1152u;
        #pragma unroll
        for (uint32_t i = 0; i < 9u; i++) ((HVX_Vector *)to)[i] = from[i];
        sc3_fak_clean(to, 1152u); }
}
/* queues block R->b0 + R->pushed of this thread's rows */
static int sc3_fae_load(struct sc3_ctx *c, struct sc3_fa_early *L, uint32_t tid) {
    struct sc3_fa_loads *R = &L->rows; const struct sc3_fa_keep *K = c->fa_kept;
    const uint32_t b = R->b0 + R->pushed, s = R->pushed % R->slots, n = c->fa_n_vis - b * 32u < 32u ? c->fa_n_vis - b * 32u : 32u, *r = R->sel ? R->sel + b * 32u : NULL;
    uint8_t *slot = c->vtcm_base + SC3_FAE_LOAD + tid * SC3_FAE_KV_T + s * (K ? 2u : 1u) * SC3_FAE_LOAD_B; uint32_t from[8], runs = 0, len[8], first[8];
    if (K && b < SC3_FAK_GROUPS / 8u) { /* the whole block from where its rows lie side by side, keys and values in one transfer; new groups from the cache */
        static const uint32_t to[8] = { 0, 1, 2, 3, 4, 5, 6, 7 }; const uint32_t *G = K->group + 8u * b; const uint8_t *F = K->fresh + 8u * b; uint32_t old = 0, k = 0; int rc = 0;
        for (uint32_t g = 0; g < 8u; g++) { const int in = (SC3_FAK_DMA & 1u) && F[g] && sc3_fak_there(c, G[g]); old += !F[g];
            for (uint32_t m = 0; m < 2u; m++) {
                R->at[s][m][g] = !F[g] ? slot + m * (SC3_FAE_LOAD_B / 2u) + g * 1152u : in ? slot + SC3_FAE_LOAD_B + m * (SC3_FAE_LOAD_B / 2u) + k * 1152u : NULL;
                if (F[g] && !in) Q6_l2fetch_AP((void *)(uintptr_t)((m ? c->fa_v_cache : c->fa_k_cache) + R->head + (size_t)G[g] * 1152u), (1152ull << 32) | (1152u << 16) | 1u); }
            if (in) from[k++] = G[g]; }
        if (old) { if (!gg_push2d(L->f.r, (dma_addr_t)(uintptr_t)slot, (dma_addr_t)(uintptr_t)(K->rows + R->kv * (size_t)SC3_FAK_TABLE + (size_t)b * 9216u), 9216u, 2u * SC3_FAK_TABLE, SC3_FAE_LOAD_B / 2u, 2u)) return -41; L->f.in++; }
        for (uint32_t m = 0; m < 2u && rc == 0; m++) rc = sc3_fak_move(L, slot + SC3_FAE_LOAD_B + m * (SC3_FAE_LOAD_B / 2u), (m ? c->fa_v_cache : c->fa_k_cache) + R->head, to, from, k);
        R->seq[s] = L->f.in; R->pushed++; return rc;
    }
    for (uint32_t g = 0; g < 8u; g++) { /* groups of four neighbours that are in memory, joined to runs */
        const uint32_t p = r ? r[4u * g < n ? 4u * g : n - 1u] : b * 32u + 4u * g; const int ok = 4u * g + 3u < n && p % 4u == 0u && (!r || r[4u * g + 3u] - p == 3u) && p + 4u <= c->fa_mem;
        from[g] = ok ? p : 0xFFFFFFFFu;
        if (ok && runs && first[runs - 1u] + len[runs - 1u] == g && from[g - 1u] + 4u == p) len[runs - 1u]++; else if (ok) { first[runs] = g; len[runs++] = 1u; }
    }
    for (uint32_t m = 0; m < 2u; m++) { const uint8_t *src = (m ? c->fa_v_cache : c->fa_k_cache) + R->head; uint8_t *d = slot + m * (SC3_FAE_LOAD_B / 2u);
        for (uint32_t g = 0; g < 8u; g++) R->at[s][m][g] = NULL;
        for (uint32_t i = 0; i < runs; i++) { const uint32_t g = first[i]; if (r && len[i] < SC3_FAE_RUN) continue;
            if (!gg_push(L->f.r, (dma_addr_t)(uintptr_t)(d + g * 1152u), (dma_addr_t)(uintptr_t)(src + (size_t)from[g] * 288u), len[i] * 1152u)) return -41;
            L->f.in++; for (uint32_t k = g; k < g + len[i]; k++) R->at[s][m][k] = d + k * 1152u; }
        for (uint32_t g = 0; 4u * g < n; g++) if (!R->at[s][m][g]) { const uint32_t p = r ? r[4u * g] : b * 32u + 4u * g; Q6_l2fetch_AP((void *)(uintptr_t)(src + (size_t)p * 288u), (1152ull << 32) | (1152u << 16) | 1u); }
    }
    R->seq[s] = L->f.in; R->pushed++; return 0;
}
#endif
#ifdef SC3_QWEN4_QSA_ATTN
#define SC3_FAE_SEL c->fa_sel
#else
#define SC3_FAE_SEL NULL
#endif
#else
#define SC3_FAE_PARTS 5u
#endif
static int sc3_fa_early_part(struct sc3_ctx *c, uint32_t part, dma_ring *r, uint32_t tid) {
    struct sc3_fa_early *L = &c->fa_early[tid]; struct sc3_qk_run *q = L->m; uint8_t *vt = c->vtcm_base, *kv = vt + SC3_FAE_KV + tid * SC3_FAE_KV_T; int rc;
    if (part == 0u) {
#ifdef SC3_QWEN4_AHEAD
        const int had = c->ahead.have == SC3_AHEAD_QUERY; /* the indexer's threads have queued p[0] and p[1] */
        if (!had) { L->f = (struct sc3_qk_fifo){ .r = r }; L->p[0].n = L->p[0].done = L->p[1].n = L->p[1].done = 0u; }
#else
        L->f = (struct sc3_qk_fifo){ .r = r };
#endif
        sc3_qk_run_init(&q[0], &c->fa_job[0], tid, vt + tid * SC3_FAE_T, SC3_FAE_T, NULL, 0u, vt + SC3_FAE_ACT);
        for (uint32_t i = 0; i < 2u; i++) sc3_qk_run_init(&q[1u + i], &c->fa_job[1u + i], tid, kv + i * (SC3_FAE_KV_T / 2u), SC3_FAE_KV_T / 2u, NULL, 0u, vt + SC3_FAE_ACT_KV);
#ifdef SC3_QWEN4_AHEAD
        if (had) { sc3_ahead_from(&q[0], L->p[0].n + L->p[1].n); q[0].cap = 0u; }
#endif
        if ((rc = sc3_qk_run_push(&q[0], &L->f)) != 0) return rc;
        rc = sc3_qk_act(q[0].mode, c->fa_job[0].x, vt + SC3_FAE_ACT, tid, tid + 1u); /* 2,048 inputs: one block each */
        return rc ? rc : sc3_qk_act(701u, c->fa_job[1].x, vt + SC3_FAE_ACT_KV, tid, tid + 1u);
    }
    if (part == 1u) {
#ifdef SC3_QWEN4_AHEAD
        for (uint32_t i = 0; i < 2u; i++) for (struct sc3_qk_run *p = &L->p[i]; p->done < p->n;) {
            if ((rc = sc3_qk_run_take(p, &L->f)) != 0) return rc;
            if (i == 0u) { q[0].cap = p->done < q[0].n ? p->done : q[0].n; if ((rc = sc3_qk_run_push(&q[0], &L->f)) != 0) return rc; } /* into the slot just read */
        }
        q[0].cap = q[0].n;
#endif
        for (uint32_t m = 0; m < 3u; m++)
            while (q[m].done < q[m].n) {
                for (uint32_t i = m; i < 3u && (i == m || q[i - 1u].pushed == q[i - 1u].n); i++) if ((rc = sc3_qk_run_push(&q[i], &L->f)) != 0) return rc;
                if ((rc = sc3_qk_run_take(&q[m], &L->f)) != 0) return rc;
            }
        return 0;
    }
    if (part == 2u) {
        sc3_qk_run_init(&q[3], &c->fa_job[3], tid, vt + tid * SC3_FAE_T, SC3_FAE_T, kv, SC3_FAE_OUT_B, vt + SC3_FAE_ACT);
#if defined(SC3_QWEN4_FA_ROWS) && defined(SC3_QWEN4_AHEAD)
        struct sc3_fa_loads *R = &L->rows; uint32_t to; *R = (struct sc3_fa_loads){ .sel = SC3_FAE_SEL }; sc3_fa_rows_share((c->fa_n_vis + 31u) / 32u, tid, c->nth, &R->kv, &R->b0, &to);
        R->slots = c->fa_kept ? SC3_FAK_LOADS : SC3_FAE_LOADS; R->n = to - R->b0; R->head = (size_t)R->kv * (c->fa_seq_max / 16u) * 4608u;
        while (R->pushed < R->n && R->pushed < R->slots) if ((rc = sc3_fae_load(c, L, tid)) != 0) return rc;
        q[3].cap = R->pushed == R->n ? q[3].n : 2u; /* two strips fill the time until the first slots are free again */
#endif
        if ((rc = sc3_qk_run_push(&q[3], &L->f)) != 0) return rc;
        sc3_fa_qk_norm_rope_worker(c->fa_qgate, c->fa_k_in, c->fa_q_norm, c->fa_k_norm, c->fa_cos, c->fa_sin, c->fa_eps, c->fa_q_out, c->fa_k_out, tid, c->nth);
        if (tid < 2u) sc3_fa_opt_append(c->fa_k_out, c->fa_v_in, c->fa_k_dst, c->fa_v_dst, c->fa_pos, c->fa_seq_max, tid);
#if defined(SC3_QWEN4_FA_ROWS) && defined(SC3_QWEN4_AHEAD)
        if (tid < 2u && c->fa_pos % 32u == 31u) for (uint32_t m = 0; m < 2u; m++) /* 32 whole rows: to memory with them */
            qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)((m ? c->fa_v_dst : c->fa_k_dst) + (size_t)tid * (c->fa_seq_max / 16u) * 4608u + (size_t)(c->fa_pos - 31u) * 288u), 9216u, QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
#endif
        return 0;
    }
#ifdef SC3_QWEN4_FA_ROWS
    {
#ifdef SC3_QWEN4_AHEAD
    if (part == 3u) {
        struct sc3_fa_loads *R = &L->rows; struct sc3_fa_part *w = (struct sc3_fa_part *)(vt + SC3_FAE_ROWS + tid * SC3_FAE_ROWS_T);
        if ((rc = sc3_fa_rows_begin(c->fa_q_normed, c->fa_scale, w, R->kv)) != 0) return rc;
        for (; R->done < R->n; R->done++) { const uint32_t s = R->done % R->slots, b = R->b0 + R->done, n = c->fa_n_vis - b * 32u < 32u ? c->fa_n_vis - b * 32u : 32u;
            if ((rc = sc3_qk_fifo_to(&L->f, R->seq[s])) != 0) return rc;
            sc3_fa_rows_block(w, c->fa_k_cache + R->head, c->fa_v_cache + R->head, R->sel ? R->sel + b * 32u : NULL, b * 32u, n, R->at[s][0], R->at[s][1]);
            if (c->fa_kept && b < SC3_FAK_GROUPS / 8u) sc3_fak_store(c, c->fa_kept, R->kv, R->head, b);
            if (R->pushed < R->n && (rc = sc3_fae_load(c, L, tid)) != 0) return rc; /* into the slot just read */
            if (R->pushed == R->n) { q[3].cap = q[3].n; if ((rc = sc3_qk_run_push(&q[3], &L->f)) != 0 || (rc = sc3_fak_copy(c, L)) != 0) return rc; }
        }
        q[3].cap = q[3].n; return sc3_fa_rows_end(w);
    }
#else
    if (part == 3u) return sc3_fa_rows_worker(c->fa_q_normed, c->fa_k_cache, c->fa_v_cache, c->fa_n_vis, c->fa_seq_max, c->fa_scale, SC3_FAE_SEL, (struct sc3_fa_part *)(vt + SC3_FAE_ROWS + tid * SC3_FAE_ROWS_T), tid, c->nth);
#endif
    if (part == 4u) {
        rc = sc3_fa_rows_merge((const struct sc3_fa_part *)(vt + SC3_FAE_ROWS), SC3_FAE_ROWS_T, c->fa_qgate, c->fa_pregate, c->fa_gated, tid, c->nth);
        return rc ? rc : sc3_qk_act(q[3].mode, c->fa_job[3].x, vt + SC3_FAE_ACT, 2u * tid, 2u * tid + 2u); /* the two heads just written */
    }
    }
#else
    if (part == 3u) {
        rc = SC3_FA_DECODE(c->fa_q_normed, c->fa_qgate, c->fa_k_cache, c->fa_v_cache, c->fa_n_vis, c->fa_seq_max, c->fa_scale, c->fa_pregate, c->fa_gated, tid, c->nth);
        return rc ? rc : sc3_qk_act(q[3].mode, c->fa_job[3].x, vt + SC3_FAE_ACT, 2u * tid, 2u * tid + 2u); /* the two heads just written */
    }
#endif
    while (q[3].done < q[3].n) {
        if ((rc = sc3_qk_run_push(&q[3], &L->f)) != 0) return rc;
#ifdef SC3_QWEN4_AHEAD
        if (q[3].pushed == q[3].n && (rc = sc3_ahead_queue(c, r, tid)) != 0) return rc;
#endif
        if ((rc = sc3_qk_run_take(&q[3], &L->f)) != 0) return rc;
    }
    return sc3_qk_fifo_to(&L->f, L->f.in); /* the copies of new rows, too */
}
#ifdef SC3_QK_PROF
static uint64_t sc3_fae_pf[8][8][4] __attribute__((aligned(128))); /* as sc3_moeo_pf, by part */
#endif
static int sc3_fa_early_share(struct sc3_ctx *c, uint32_t kind, dma_ring *r, uint32_t tid) {
    if (kind == 45u) { while (r->push_idx != r->pop_idx) if (gg_pop_timeout(r, 2000000ull) <= 0) return -41; return 0; }
    for (uint32_t p = 0;; p++) {
#ifdef SC3_QK_PROF
        const uint64_t c0 = sc3_pf_cycles(), w0 = r->pf_wait;
        const int rc = sc3_fa_early_part(c, p, r, tid);
        const uint64_t c1 = sc3_pf_cycles(); sc3_fae_pf[tid][p][0] += c1 - c0; sc3_fae_pf[tid][p][1] += r->pf_wait - w0;
#else
        const int rc = sc3_fa_early_part(c, p, r, tid);
#endif
        if (p + 1u == SC3_FAE_PARTS) return rc;
        if (rc) atomic_store_explicit(&c->qk_err, rc, memory_order_relaxed);
        (void)atomic_fetch_add_explicit(&c->qk_ready, 1u, memory_order_acq_rel);
        const uint64_t t0 = HAP_perf_get_qtimer_count();
        while (atomic_load_explicit(&c->qk_ready, memory_order_acquire) < SC3_QK_NT * (p + 1u))
            if (HAP_perf_get_qtimer_count() - t0 > 384000000ull) return -38;
#ifdef SC3_QK_PROF
        sc3_fae_pf[tid][p][2] += sc3_pf_cycles() - c1;
#endif
        const int err = atomic_load_explicit(&c->qk_err, memory_order_relaxed);
        if (err) return err;
    }
}
