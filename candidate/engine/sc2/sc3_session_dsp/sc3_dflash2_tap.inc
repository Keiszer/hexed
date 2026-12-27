/* Included by sc3session_impl.c. What the drafter reads from the target (SC3_DFLASH2, default OFF): the input of the attention step, right after the first mix, of the five GDN layers that carry
 * SC3_CHAIN_F_TAP; one row of 2,048 halves a token and layer at SC3_DF2_TAP_OFF. The drafter reads them by DMA or through the cache, so they are written back at once.
 * A session without the flags pays one test a layer; a build without the switch nothing. */
#ifdef SC3_DFLASH2
#ifndef SC3_PP_BATCH
#error "SC3_DFLASH2 needs SC3_PP_BATCH"
#endif
static inline __fp16 *sc3_df2_row(struct sc3_ctx *c, uint32_t k, uint32_t pos) { return (__fp16 *)(SC3_DF2_PTR(c, SC3_DF2_TAP_OFF(c->hdr) + (uint64_t)(pos % 2048u) * SC3_DF2_TAP_ROW + (uint64_t)k * 4096u)); }
static int sc3_df2_tap(struct sc3_ctx *c, uint32_t k, uint32_t pos, const float *x) {
    __fp16 *y = sc3_df2_row(c, k, pos); if (sc3_main_hvx_enter(c) != 0) return -38;
    sc3_pp_to_hf(y, x); sc3_main_hvx_exit(c); sc3_lean_out(y, 4096u); return 0;
}
static uint32_t sc3_df2_no_tap; /* SC3_PP_NO_TAP of the batch at work */
/* a batch: x is [M][2048] in memory. Only its last 2,048 tokens can matter */
static int sc3_df2_tap_batch(struct sc3_ctx *c, uint32_t k, uint32_t pos, uint32_t M, const __fp16 *x) {
    if (sc3_main_hvx_enter(c) != 0) return -38;
    for (uint32_t t = M > 2048u ? M - 2048u : 0u; t < M; t++) { __fp16 *y = sc3_df2_row(c, k, pos + t); sc3_df2_copy(y, x + (size_t)t * 2048u); sc3_lean_out(y, 4096u); }
    sc3_main_hvx_exit(c); return 0;
}
#endif
