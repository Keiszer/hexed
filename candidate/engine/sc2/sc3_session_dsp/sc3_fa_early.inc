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
static int sc3_fak_move(struct sc3_fa_early *L, uint8_t *dst, const uint8_t *src, const uint32_t *to, const uint32_t *from, uint32_t n, uint32_t gb) { /* gb: bytes of a group at src; at dst each has 1,152 */
    for (uint32_t i = 0; i < n;) {
        const uint32_t two = i + 1u < n && from[i + 1u] - from[i] <= 0xFFFFFFu / gb; /* a transfer's rows lie less than 16 MiB apart */
        if (!gg_push2d(L->f.r, (dma_addr_t)(uintptr_t)(dst + (size_t)to[i] * 1152u), (dma_addr_t)(uintptr_t)(src + (size_t)from[i] * gb), gb, two ? (from[i + 1u] - from[i]) * gb : gb,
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
    for (uint32_t m = 0; m < 2u && rc == 0; m++) rc = sc3_fak_move(L, K->rows + (2u * m + R->kv) * (size_t)SC3_FAK_TABLE, (m ? c->fa_v_cache : c->fa_k_cache) + R->head, to, from, n, SC3_KV_FULL);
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
/* A block of rows in 5 or 4 bits, only where the tiles are not used (a text's first tokens, a list out of order): 0 brings it closer, 1 makes whole groups of it in the slot; not before this token's
 * rows are stored. A list consists of groups, the last may be unfinished. Places behind the last group repeat it: they get no weight, but their scales are looked at. Without a place sc3_fa_rows_block
 * would take rows of 288 bytes there, and in this cache those are codes of rows an earlier conversation left: read as a scale, one in 256 is not finite, and the token was refused (-55, found 2026-12-27). */
static int sc3_fae_whole(const struct sc3_ctx *c, struct sc3_fa_loads *R, uint8_t *slot, uint32_t b, uint32_t s, uint32_t n, uint32_t now) {
    const uint32_t *r = R->sel ? R->sel + b * 32u : NULL;
    for (uint32_t m = 0; m < 2u; m++) { const uint32_t t = m ? SC3_KV_V(c->fa_kv) : SC3_KV_K(c->fa_kv), gb = sc3_kv_group(t); const uint8_t *src = (m ? c->fa_v_cache : c->fa_k_cache) + R->kv * (size_t)sc3_kv_plane(t, c->fa_seq_max); uint8_t *d = slot + m * (SC3_FAE_LOAD_B / 2u);
        for (uint32_t g = 0; g < 8u; g++) { R->at[s][m][g] = NULL; if (4u * g >= n) { if (now) R->at[s][m][g] = R->at[s][m][g - 1u]; continue; } const uint32_t p = r ? r[4u * g] : b * 32u + 4u * g; if (p % 4u) return -44;
            const uint8_t *f = src + (size_t)(p / 4u) * gb; if (now) { sc3_kv_full(t, f, d + g * 1152u, 1u); R->at[s][m][g] = d + g * 1152u; } else Q6_l2fetch_AP((void *)(uintptr_t)f, ((uint64_t)gb << 32) | (gb << 16) | 1u); } }
    return 0;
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
        for (uint32_t m = 0; m < 2u && rc == 0; m++) rc = sc3_fak_move(L, slot + SC3_FAE_LOAD_B + m * (SC3_FAE_LOAD_B / 2u), (m ? c->fa_v_cache : c->fa_k_cache) + R->head, to, from, k, SC3_KV_FULL);
        R->seq[s] = L->f.in; R->pushed++; return rc;
    }
    if (c->fa_kv) { R->seq[s] = L->f.in; R->pushed++; return sc3_fae_whole(c, R, slot, b, s, n, 0u); }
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
#ifdef SC3_QWEN4_FA_TILES
/* The cached rows on the matrix unit (sc3_qwen4_fa_tiles.h) instead of parts 3 and 4 above; the other parts and the output matrix's places stay as they are. A layer keeps its rows
 * arranged as tiles in ordinary memory, and which group of four rows lies in which place. The blocks of 32 rows pass through fast memory in rounds, a block for each thread:
 *   thread t   queues block t of every round up to SC3_FAT_SLOTS rounds ahead, and the cache rows of the new groups in it; when they are there it arranges the new groups in the block,
 *              queues those tiles back to the layer's memory, and says so (in[t]). Later: largest scores, weights.
 *   thread 7   has HMX as well: the scores of a round when all its blocks are there, and, after the weights, the sums of SC3_FAT_JOIN rounds at a time.
 * Order of the rounds: keys of head 0, of head 1, values of head 0, of head 1. The tables in memory are written by transfer only; no thread reads them through the cache.
 * New groups that are not in memory yet, and the up to three rows of the unfinished group, come through the cache as before; the latter are a block of their own, never kept.
 * Fast memory: blocks in the slots behind the output matrix's strips (11 of 16 KiB a thread), cache rows of new groups where the input of the key and value matrices was, the rest
 * where the rows' sums were. No thread waits for another inside sc3_fat_step, so a test can call the threads in any order. */
#define SC3_FAT_SLOTS 11u
#define SC3_FAT_JOIN 2u
#ifndef SC3_FAT_STRIP
#define SC3_FAT_STRIP 6u /* after the first SC3_FAT_SLOTS rounds, one more strip of the output matrix for so many rounds queued */
#endif
#define SC3_FAT_AT(vt, t, i) ((vt) + SC3_FAE_LOAD + (t) * SC3_FAE_KV_T + (i) % SC3_FAT_SLOTS * SC3_FAT_BLOCK) /* thread t's block of round i */
#define SC3_FAT_RAW   SC3_FAE_ACT_KV
#define SC3_FAT_RAW_T 0x8000u
#define SC3_FAT_RAWS  28u                               /* groups of 1,152 bytes a thread */
#define SC3_FAT_Q     SC3_FAE_ROWS                      /* [2] 8 tiles: the queries */
#define SC3_FAT_REST  (SC3_FAT_Q + 2u * SC3_FAT_BLOCK)  /* [4] blocks: the unfinished group */
#define SC3_FAT_O     (SC3_FAT_REST + 4u * SC3_FAT_BLOCK) /* [2][4] 8 tiles: sums */
#define SC3_FAT_S     (SC3_FAT_O + 8u * SC3_FAT_BLOCK)  /* [2][65] tiles: scores, then weights */
#define SC3_FAT_SCL   (SC3_FAT_S + 2u * 65u * 2048u)    /* [3] 256 bytes: for the scores, for the sums of each head */
#define SC3_FAT_TOP   (SC3_FAT_SCL + 1024u)             /* [2][8 threads] vectors, then the same for the sums of the weights */
_Static_assert(SC3_FAE_OUT_B + SC3_FAT_SLOTS * SC3_FAT_BLOCK <= SC3_FAE_KV_T && SC3_FAT_RAW + 8u * SC3_FAT_RAW_T <= SC3_FAE_KV && SC3_FAT_RAWS * 1152u <= SC3_FAT_RAW_T, "blocks and new groups beside the output matrix");
_Static_assert(SC3_FAT_TOP + 4096u <= SC3_GDN_EARLY_VTCM && (SC3_FAE_LOAD & 0x3FFFu) == 0u && (SC3_FAT_Q & 0x3FFFu) == 0u && SC3_FAT_BLOCKS / 8u <= 4u * SC3_FAT_JOIN, "memory of the attention's tiles");
#define SC3_FAT_TELL(a, v) do { asm volatile("release(%0):at" :: "r"(a) : "memory"); atomic_store_explicit(a, v, memory_order_release); } while (0) /* the compiler makes a plain store of memory_order_release */
#define SC3_FAT_COUNT(a) do { asm volatile("release(%0):at" :: "r"(a) : "memory"); atomic_fetch_add_explicit(a, 1u, memory_order_release); } while (0)
static void sc3_fat_free(struct sc3_ctx *c, uint32_t li) { struct sc3_fa_tiles *K = c->fa_tiles[li]; if (K) { free(K->tab); free(K->place); free(K); c->fa_tiles[li] = NULL; } }
/* Places for this token's rows. NULL: not for this list, or no memory: the other way. For the main thread. */
static struct sc3_fa_tiles *sc3_fat_plan(struct sc3_ctx *c, uint32_t li, uint32_t pos, const uint32_t *sel, uint32_t n, uint32_t seq_max) {
    const uint32_t m = sel ? 512u : n / 4u, open = n - 4u * m, pools = seq_max / 4u;
    if (li >= SC3_QSA_ATTN_LAYERS || c->fat_none || (sel ? c->qsa_plain[li] != pos + 1u || n < 2048u || n > 2051u : n != pos + 1u || n > 2051u)) return NULL;
    struct sc3_fa_tiles *K = c->fa_tiles[li];
    if (!K || K->pools != pools) {
        sc3_fat_free(c, li);
        K = memalign(128, sizeof *K); uint8_t *tab = memalign(4096, 4u * SC3_FAT_TAB); uint32_t *place = memalign(128, (size_t)pools * 4u + 128u);
        if (!K || !tab || !place) { free(K); free(tab); free(place); c->fat_none = 1u; return NULL; }
        qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)tab, 4u * SC3_FAT_TAB, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE); /* no old line may be written back over what transfers bring */
        memset(K, 0, sizeof *K); memset(place, 0, (size_t)pools * 4u); K->tab = tab; K->place = place; K->pools = pools; c->fa_tiles[li] = K;
    }
    if (K->next != pos || pos == 0u) memset(K->group, 0xFF, sizeof K->group); /* rows may have changed since: all are new */
    K->next = 0u; memset(K->fresh, 1, sizeof K->fresh);
    static uint32_t news[512]; uint32_t w = 0;
    for (uint32_t i = 0; i < m; i++) { const uint32_t g = sel ? sel[4u * i] >> 2 : i, s = K->place[g]; if (s < m && K->group[s] == g) K->fresh[s] = 0u; else news[w++] = g; }
    for (uint32_t s = 0, i = 0; i < w; s++) if (K->fresh[s]) { K->group[s] = news[i]; K->place[news[i++]] = s; } /* both rising */
    K->m = m; K->open = open; K->last = open ? (sel ? sel[4u * m] >> 2 : m) : 0u; K->news = w; K->rounds = m ? (m + 63u) / 64u : 1u;
    struct sc3_fat_run *u = &c->fat_run; for (uint32_t t = 0; t < 8u; t++) atomic_store_explicit(&u->in[t].v, 0u, memory_order_relaxed);
    atomic_store_explicit(&u->hmx.v, 0u, memory_order_relaxed); atomic_store_explicit(&u->tops.v, 0u, memory_order_relaxed); atomic_store_explicit(&u->soft.v, 0u, memory_order_relaxed); u->held = u->ready = 0u;
    return K;
}
#define SC3_FAT_SCORE(vt, h, b) ((vt) + SC3_FAT_S + ((h) * 65u + (b)) * 2048u) /* b = 64: the unfinished group */
static inline uint32_t sc3_fat_kind(const struct sc3_ctx *c, uint32_t tab) { return tab >= 2u ? SC3_KV_V(c->fa_kv) : SC3_KV_K(c->fa_kv); }
static inline const uint8_t *sc3_fat_rows(const struct sc3_ctx *c, uint32_t tab, uint32_t group) { const uint32_t t = sc3_fat_kind(c, tab); return (tab >= 2u ? c->fa_v_cache : c->fa_k_cache) + (tab & 1u) * (size_t)sc3_kv_plane(t, c->fa_seq_max) + (size_t)group * sc3_kv_group(t); }
/* rows 0 to n - 1 of a group from the cache, or from raw, where it may be changed, as sc3_fat_arrange takes them */
static __attribute__((noinline)) void sc3_fat_take(const struct sc3_ctx *c, uint32_t tab, uint32_t group, uint8_t *raw, uint32_t n, uint32_t g, uint8_t *at) {
    const uint32_t t = sc3_fat_kind(c, tab); const uint8_t *p = raw ? raw : sc3_fat_rows(c, tab, group); if (t == SC3_KV_Q8) { sc3_fat_arrange(p, n, g, at); return; }
    uint8_t own[SC3_KV_FULL] __attribute__((aligned(128))), *const w = raw ? raw : own; sc3_kv_full(t, p, w, 1u); sc3_fat_arrange(w, n, g, at);
}
/* room for n more transfers in this thread's queue */
static int sc3_fat_room(struct sc3_fa_early *L, uint32_t n) { const dma_ring *r = L->f.r; int rc = 0; while (rc == 0 && ((r->push_idx - r->pop_idx) & r->idx_mask) + n >= r->idx_mask) rc = sc3_qk_fifo_to(&L->f, L->f.out + 1u); return rc; }
/* queues this thread's block of its next round: 1, or 0 if that must wait for HMX or for a place for cache rows */
static int sc3_fat_load(struct sc3_ctx *c, uint32_t tid) {
    struct sc3_fa_early *L = &c->fa_early[tid]; struct sc3_fat_thread *T = &c->fat_thread[tid]; const struct sc3_fa_tiles *K = c->fat; const uint32_t i = T->pushed, R = K->rounds, s = i % SC3_FAT_SLOTS, tab = i / R, b = i % R * 8u + tid; int rc;
    if (i >= 4u * R || i >= atomic_load_explicit(&c->fat_run.hmx.v, memory_order_acquire) + SC3_FAT_SLOTS) return 0;
    uint32_t from[8], n = 0, old = 0; const uint32_t n8 = K->m > 8u * b ? (K->m - 8u * b < 8u ? K->m - 8u * b : 8u) : 0u;
    for (uint32_t g = 0; g < n8; g++) if (!K->fresh[8u * b + g]) old = 1u; else if (sc3_fak_there(c, K->group[8u * b + g])) from[n++] = K->group[8u * b + g];
    if (T->raw_in - T->raw_out + n > SC3_FAT_RAWS) return 0;
    if ((rc = sc3_qk_fifo_to(&L->f, T->back[s])) != 0 || (rc = sc3_fat_room(L, 10u)) != 0) return rc; /* the slot's last new tiles are stored */
    if (old) { if (!gg_push(L->f.r, (dma_addr_t)(uintptr_t)SC3_FAT_AT(c->vtcm_base, tid, i), (dma_addr_t)(uintptr_t)(K->tab + tab * (size_t)SC3_FAT_TAB + (size_t)b * SC3_FAT_BLOCK), SC3_FAT_BLOCK)) return -41; L->f.in++; }
    uint8_t *raw = c->vtcm_base + SC3_FAT_RAW + tid * SC3_FAT_RAW_T; uint32_t to[8], cut = 0;
    for (uint32_t k = 0; k < n; k++) { to[k] = (T->raw_in + k) % SC3_FAT_RAWS; if (k && to[k] == 0u) cut = k; }
    const uint32_t gb = sc3_kv_group(sc3_fat_kind(c, tab));
    if ((rc = sc3_fak_move(L, raw, sc3_fat_rows(c, tab, 0u), to, from, cut ? cut : n, gb)) != 0 || (cut && (rc = sc3_fak_move(L, raw, sc3_fat_rows(c, tab, 0u), to + cut, from + cut, n - cut, gb)) != 0)) return rc;
    for (uint32_t g = 0; g < n8; g++) if (K->fresh[8u * b + g] && !sc3_fak_there(c, K->group[8u * b + g])) Q6_l2fetch_AP((void *)(uintptr_t)sc3_fat_rows(c, tab, K->group[8u * b + g]), ((uint64_t)gb << 32) | (gb << 16) | 1u);
    T->first[s] = T->raw_in; T->raw_in += n; T->seq[s] = L->f.in; T->pushed++; return 1;
}
/* waits for the block of round T->done and completes it */
static int sc3_fat_fill(struct sc3_ctx *c, uint32_t tid) {
    struct sc3_fa_early *L = &c->fa_early[tid]; struct sc3_fat_thread *T = &c->fat_thread[tid]; const struct sc3_fa_tiles *K = c->fat; const uint32_t i = T->done, R = K->rounds, s = i % SC3_FAT_SLOTS, tab = i / R, b = i % R * 8u + tid; int rc;
    if ((rc = sc3_qk_fifo_to(&L->f, T->seq[s])) != 0) return rc;
    uint8_t *at = SC3_FAT_AT(c->vtcm_base, tid, i), *raw = c->vtcm_base + SC3_FAT_RAW + tid * SC3_FAT_RAW_T; uint32_t k = T->first[s];
    if (8u * b < K->m) {
        uint32_t run = 0; if ((rc = sc3_fat_room(L, 8u)) != 0) return rc;
        for (uint32_t g = 0; g <= 8u; g++) { const uint32_t p = 8u * b + g, fresh = g < 8u && p < K->m && K->fresh[p];
            if (fresh) { sc3_fat_take(c, tab, K->group[p], sc3_fak_there(c, K->group[p]) ? raw + k++ % SC3_FAT_RAWS * 1152u : NULL, 4u, g, at); run++; }
            else { if (g < 8u && p >= K->m) sc3_fat_arrange(NULL, 0u, g, at); /* zeros where no group is: a weight of 0 times an old infinity is not 0 */
                if (run) { const size_t of = (g - run) * 256u; /* neighbours in one transfer */
                    if (!gg_push2d(L->f.r, (dma_addr_t)(uintptr_t)(K->tab + tab * (size_t)SC3_FAT_TAB + (size_t)b * SC3_FAT_BLOCK + of), (dma_addr_t)(uintptr_t)(at + of), run * 256u, 2048u, 2048u, 8u)) return -41;
                    L->f.in++; run = 0; T->back[s] = T->stored = L->f.in; } } }
    }
    T->raw_out = k; T->done++; SC3_FAT_TELL(&c->fat_run.in[tid].v, T->done); return 1;
}
/* thread 7, HMX: 1 something done, 0 not possible yet (or nothing left) */
static int sc3_fat_hmx(struct sc3_ctx *c) {
    struct sc3_fat_run *u = &c->fat_run; const struct sc3_fa_tiles *K = c->fat; uint8_t *vt = c->vtcm_base; const uint32_t i = atomic_load_explicit(&u->hmx.v, memory_order_relaxed), R = K->rounds, r = i % R, h = i / R & 1u, tab = i / R;
    const uint32_t blocks = (K->m + 7u) / 8u, join = i < 2u * R ? 1u : R - r < SC3_FAT_JOIN ? R - r : SC3_FAT_JOIN; uint8_t *s[8u * SC3_FAT_JOIN + 1u]; const uint8_t *b[8u * SC3_FAT_JOIN + 1u]; uint32_t n = 0;
    if (i >= 4u * R) return 0;
    for (uint32_t t = 0; t < 8u; t++) if (atomic_load_explicit(&u->in[t].v, memory_order_acquire) < i + join) return 0;
    if (i >= 2u * R && !u->ready) { /* the weights are there: their sums, and the power of two that keeps the results in range */
        if (atomic_load_explicit(&u->soft.v, memory_order_acquire) < 8u) return 0;
        for (uint32_t k = 0; k < 2u; k++) { const HVX_Vector *a = (const HVX_Vector *)(vt + SC3_FAT_TOP) + 8u * k; float f[32] __attribute__((aligned(128))), most = 0.0f; uint16_t hi[64] __attribute__((aligned(128)));
            for (uint32_t t = 0; t < 8u; t++) { *(HVX_Vector *)hi = a[t]; for (uint32_t j = 0; j < 64u; j++) if ((hi[j] & 0x7C00u) == 0x7C00u) return -55; } /* a score is not finite */
            HVX_Vector t = a[16]; for (uint32_t j = 17; j < 24u; j++) t = Q6_Vsf_vadd_VsfVsf(t, a[j]);
            t = Q6_Vsf_vadd_VsfVsf(t, Q6_V_vror_VR(t, 64)); *(HVX_Vector *)f = Q6_Vsf_vadd_VsfVsf(t, Q6_V_vror_VR(t, 32));
            uint32_t e = 0; for (uint32_t j = 0; j < 8u; j++) { if (!(f[j] >= 0.5f && f[j] < 4096.0f)) return -55; if (f[j] > most) most = f[j]; } /* the largest weight is 1; NaN and infinity end here */
            while (e < 7u && most > (float)(32u << e)) e++;
            for (uint32_t j = 0; j < 8u; j++) u->f[8u * k + j] = (float)(1u << e) / f[j];
            sc3_fat_scl(vt + SC3_FAT_SCL + 256u * (1u + k), e); }
        u->ready = 1u;
    }
    for (uint32_t j = 0; j < join; j++) for (uint32_t t = 0; t < 8u; t++) if ((r + j) * 8u + t < blocks) { s[n] = SC3_FAT_SCORE(vt, h, (r + j) * 8u + t); b[n++] = SC3_FAT_AT(vt, t, i + j); }
    if (r + join == R && K->open) { s[n] = SC3_FAT_SCORE(vt, h, 64u); b[n++] = vt + SC3_FAT_REST + tab * SC3_FAT_BLOCK; }
    if (i < 2u * R) sc3_fat_scores(s, b, vt + SC3_FAT_Q + h * SC3_FAT_BLOCK, vt + SC3_FAT_SCL, n);
    else sc3_fat_sums(vt + SC3_FAT_O + (h * 4u + r / SC3_FAT_JOIN) * SC3_FAT_BLOCK, (const uint8_t *const *)s, b, vt + SC3_FAT_SCL + 256u * (1u + h), n);
    SC3_FAT_TELL(&u->hmx.v, i + join); return 1;
}
/* part 2: the first rounds, before the output matrix's strips */
static int sc3_fat_first(struct sc3_ctx *c, uint32_t tid) { int rc; c->fat_thread[tid] = (struct sc3_fat_thread){ 0 }; for (uint32_t s = 0; s < SC3_FAT_SLOTS; s++) c->fat_thread[tid].back[s] = c->fa_early[tid].f.out; c->fat_thread[tid].stored = c->fa_early[tid].f.out;
    while ((rc = sc3_fat_load(c, tid)) == 1) { } return rc; }
/* part 3 */
static int sc3_fat_begin(struct sc3_ctx *c, uint32_t tid) {
    const struct sc3_fa_tiles *K = c->fat; uint8_t *vt = c->vtcm_base;
    if (tid == 7u) { if (HAP_compute_res_hmx_lock(c->vtcm_rctx) != 0) return -42; c->fat_run.held = 1u; sc3_fat_scl(vt + SC3_FAT_SCL, 0u); }
    for (uint32_t h = 0; h < 2u; h++) { HVX_Vector *a = (HVX_Vector *)(vt + SC3_FAT_TOP) + 8u * h + tid; a[0] = Q6_V_vsplat_R(SC3_FAT_NONE); a[16] = Q6_V_vzero(); }
    if (tid < 4u && K->open) { uint8_t *at = vt + SC3_FAT_REST + tid * SC3_FAT_BLOCK; sc3_fat_take(c, tid, K->last, NULL, K->open, 0u, at); for (uint32_t g = 1; g < 8u; g++) sc3_fat_arrange(NULL, 0u, g, at); }
    return sc3_fat_query(c->fa_q_normed + tid / 4u * 2048u, c->fa_scale, tid % 4u, vt + SC3_FAT_Q + tid / 4u * SC3_FAT_BLOCK) ? 0 : -55;
}
/* 2 something done, 0 waiting for others, 1 all done, or an error */
static int sc3_fat_step(struct sc3_ctx *c, uint32_t tid) {
    struct sc3_fa_early *L = &c->fa_early[tid]; struct sc3_fat_thread *T = &c->fat_thread[tid]; struct sc3_fat_run *u = &c->fat_run; struct sc3_qk_run *q = &L->m[3]; const struct sc3_fa_tiles *K = c->fat; const uint32_t R = K->rounds, blocks = (K->m + 7u) / 8u;
    uint8_t *vt = c->vtcm_base; HVX_Vector *top = (HVX_Vector *)(vt + SC3_FAT_TOP); int rc;
    if (tid == 7u && (rc = sc3_fat_hmx(c)) != 0) return rc < 0 ? rc : 2;
    const uint32_t now = atomic_load_explicit(&u->hmx.v, memory_order_acquire);
    if (T->topped < 2u * R && T->topped < now) { const uint32_t i = T->topped++, h = i / R, b = i % R * 8u + tid;
        if (b < blocks) sc3_fat_top(SC3_FAT_SCORE(vt, h, b), K->m - 8u * b < 8u ? 4u * (K->m - 8u * b) : 32u, top + 8u * h + tid);
        if (tid == 0u && i % R == R - 1u && K->open) sc3_fat_top(SC3_FAT_SCORE(vt, h, 64u), K->open, top + 8u * h);
        if (T->topped == 2u * R) SC3_FAT_COUNT(&u->tops.v);
        return 2; }
    if (T->topped == 2u * R && !T->soft && atomic_load_explicit(&u->tops.v, memory_order_acquire) == 8u) {
        for (uint32_t h = 0; h < 2u; h++) { const HVX_Vector best = sc3_fat_best(top + 8u * h, 8u); for (uint32_t b = tid; b < blocks; b += 8u) sc3_fat_soft(SC3_FAT_SCORE(vt, h, b), best, top + 16u + 8u * h + tid);
            if (tid == 0u && K->open) sc3_fat_soft(SC3_FAT_SCORE(vt, h, 64u), best, top + 16u + 8u * h); }
        T->soft = 1u; SC3_FAT_COUNT(&u->soft.v); return 2; }
    if ((rc = sc3_fat_load(c, tid)) != 0) { if (rc < 0) return rc;
        q->cap = T->pushed == 4u * R ? q->n : 2u + (T->pushed > SC3_FAT_SLOTS ? (T->pushed - SC3_FAT_SLOTS) / SC3_FAT_STRIP : 0u); if (q->cap > q->n) q->cap = q->n;
        return (rc = sc3_fat_room(L, 10u)) != 0 || (rc = sc3_qk_run_push(q, &L->f)) != 0 ? rc : 2; }
    if (T->done < T->pushed && (tid != 7u || T->done < now + 2u)) return (rc = sc3_fat_fill(c, tid)) < 0 ? rc : 2; /* thread 7 does not wait for later blocks while HMX could work */
    if (now < 4u * R) return 0;
    q->cap = q->n; if ((rc = sc3_fat_room(L, 10u)) != 0 || (rc = sc3_qk_run_push(q, &L->f)) != 0) return rc;
    if (tid == 7u && (rc = sc3_qk_fifo_to(&L->f, T->stored)) != 0) return rc; /* its blocks lie where the next mix's chunks come during part 5: the new tiles in them must be stored */
    return 1;
}
static void sc3_fat_end(struct sc3_ctx *c, uint32_t tid) { if (tid == 7u && c->fat_run.held) { HAP_compute_res_hmx_unlock(c->vtcm_rctx); c->fat_run.held = 0u; } }
static int sc3_fat_all(struct sc3_ctx *c, uint32_t tid) {
    int rc = sc3_fat_begin(c, tid); uint32_t idle = 0; uint64_t t0 = 0;
#ifdef SC3_QK_PROF
#define SC3_FAT_IDLE(x) do { const uint64_t p0_ = sc3_pf_cycles(); x; c->fa_early[tid].f.r->pf_wait += sc3_pf_cycles() - p0_; } while (0) /* counts as waiting */
#else
#define SC3_FAT_IDLE(x) do { x; } while (0)
#endif
    while (rc == 0 && (rc = sc3_fat_step(c, tid)) != 1) { if (rc < 0) break; if (rc == 2) { rc = 0; idle = 0; t0 = 0; continue; }
        if ((rc = atomic_load_explicit(&c->qk_err, memory_order_relaxed)) != 0) break; /* another thread has given up */
        SC3_FAT_IDLE((void)gg_dmpoll(); SC3_YIELD(); asm volatile("pause(#16)")); /* a transfer can pause until its thread looks */
        if ((++idle & 1023u) == 0u) { const uint64_t t = HAP_perf_get_qtimer_count(); if (!t0) t0 = t; else if (t - t0 > 384000000ull) rc = -38; } }
    sc3_fat_end(c, tid); return rc == 1 ? 0 : rc;
}
/* part 4 */
static int sc3_fat_merge(struct sc3_ctx *c, uint32_t tid) {
    const uint32_t n = (c->fat->rounds + SC3_FAT_JOIN - 1u) / SC3_FAT_JOIN;
    for (uint32_t h = 2u * tid; h < 2u * tid + 2u; h++) if (!sc3_fat_out(c->vtcm_base + SC3_FAT_O + h / 8u * 4u * SC3_FAT_BLOCK, n, h % 8u, c->fat_run.f[h], c->fa_qgate + (size_t)h * 512u + 256u, c->fa_pregate + (size_t)h * 256u, c->fa_gated + (size_t)h * 256u)) return -55;
    return 0;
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
#ifdef SC3_QWEN4_FA_TILES
        if (c->fat) { if ((rc = sc3_fat_first(c, tid)) != 0) return rc; q[3].cap = 2u; } else {
#endif
        struct sc3_fa_loads *R = &L->rows; uint32_t to; *R = (struct sc3_fa_loads){ .sel = SC3_FAE_SEL }; sc3_fa_rows_share((c->fa_n_vis + 31u) / 32u, tid, c->nth, &R->kv, &R->b0, &to);
        R->slots = c->fa_kept ? SC3_FAK_LOADS : SC3_FAE_LOADS; R->n = to - R->b0; R->head = (size_t)R->kv * (c->fa_seq_max / 16u) * 4608u;
        while (R->pushed < R->n && R->pushed < R->slots) if ((rc = sc3_fae_load(c, L, tid)) != 0) return rc;
        q[3].cap = R->pushed == R->n ? q[3].n : 2u; /* two strips fill the time until the first slots are free again */
#ifdef SC3_QWEN4_FA_TILES
        }
#endif
#endif
        if ((rc = sc3_qk_run_push(&q[3], &L->f)) != 0) return rc;
        sc3_fa_qk_norm_rope_worker(c->fa_qgate, c->fa_k_in, c->fa_q_norm, c->fa_k_norm, c->fa_cos, c->fa_sin, c->fa_eps, c->fa_q_out, c->fa_k_out, tid, c->nth);
        if (tid < 2u) sc3_fa_kv_append(c->fa_k_out, c->fa_v_in, c->fa_k_dst, c->fa_v_dst, c->fa_pos, c->fa_seq_max, tid, c->fa_kv);
#if defined(SC3_QWEN4_FA_ROWS) && defined(SC3_QWEN4_AHEAD)
        if (tid < 2u && c->fa_pos % 32u == 31u) for (uint32_t m = 0; m < 2u; m++) /* 32 whole rows: to memory with them */
            { const uint32_t t = m ? SC3_KV_V(c->fa_kv) : SC3_KV_K(c->fa_kv), gb = sc3_kv_group(t); qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)((m ? c->fa_v_dst : c->fa_k_dst) + tid * (size_t)sc3_kv_plane(t, c->fa_seq_max) + (size_t)(c->fa_pos / 32u) * 8u * gb), 8u * gb, QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE); }
#endif
        return 0;
    }
#ifdef SC3_QWEN4_FA_ROWS
    {
#ifdef SC3_QWEN4_AHEAD
#ifdef SC3_QWEN4_FA_TILES
    if (part == 3u && c->fat) return sc3_fat_all(c, tid);
#endif
    if (part == 3u) {
        struct sc3_fa_loads *R = &L->rows; struct sc3_fa_part *w = (struct sc3_fa_part *)(vt + SC3_FAE_ROWS + tid * SC3_FAE_ROWS_T);
        if ((rc = sc3_fa_rows_begin(c->fa_q_normed, c->fa_scale, w, R->kv)) != 0) return rc;
        for (; R->done < R->n; R->done++) { const uint32_t s = R->done % R->slots, b = R->b0 + R->done, n = c->fa_n_vis - b * 32u < 32u ? c->fa_n_vis - b * 32u : 32u;
            if ((rc = sc3_qk_fifo_to(&L->f, R->seq[s])) != 0) return rc;
            if (c->fa_kv && (rc = sc3_fae_whole(c, R, vt + SC3_FAE_LOAD + tid * SC3_FAE_KV_T + s * SC3_FAE_LOAD_B, b, s, n, 1u)) != 0) return rc;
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
#ifdef SC3_QWEN4_FA_TILES
        if (c->fat) rc = sc3_fat_merge(c, tid); else
#endif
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
            if (SC3_YIELD(), HAP_perf_get_qtimer_count() - t0 > 384000000ull) return -38;
#ifdef SC3_QK_PROF
        sc3_fae_pf[tid][p][2] += sc3_pf_cycles() - c1;
#endif
        const int err = atomic_load_explicit(&c->qk_err, memory_order_relaxed);
        if (err) return err;
    }
}
