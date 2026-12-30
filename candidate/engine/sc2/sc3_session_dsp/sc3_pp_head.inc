/* The target's output layer for a draft (SC3_PP_SCORES): the last mix, then the big matrix times up to 8 tokens on the matrix unit (sc3_pp_mat_few.h), in slices of as many outputs as that takes.
 * Included by sc3session_impl.c. Results are rounded as in prompt batches, not the bits of the one-token output layer. The pool is awake. */
#ifdef SC3_PXF
/* Outputs a slice. Between two slices nothing is loaded: the threads meet, the inputs are made anew, the first strips are on their way. So few large ones, as long as VTCM has places for all 32 unpacked
 * pairs (752: 32 with 36,864 outputs, 25 with 49,664); if a format leaves too little room, the small ones. */
#define SC3_HEAD_SLICE 12288u
#define SC3_HEAD_LARGE (SC3_PXF_PAIRS * 64u)
#define SC3_HEAD_PLACES 16u /* fewer, and the threads would wait for places */
static uint64_t sc3_pp_head_off(const struct sc3_header *h, uint32_t cap) { return SC3_PP_WORK_OFF(h, cap); }
static int sc3_pp_head_ok(struct sc3_ctx *c, uint32_t M, uint32_t cap, uint32_t end) {
    const struct sc3_header *h = c->hdr; if (!(h->ma_flags & SC3_MA_FLAG_HEAD) || end != h->chain_n) return 0;
    const struct sc3_desc *d = &h->desc[h->head_desc]; return d->K == 2048u && d->R == h->vocab && d->R % 256u == 0u && sc3_pp_head_off(h, cap) + (uint64_t)M * d->R * 2u <= SC3_PP_X_OFF(h) + SC3_PP_BYTES(cap, h->ma_flags);
}
__attribute__((noinline)) static int sc3_pp_head_run(struct sc3_ctx *c, const float *res, uint32_t M, uint32_t cap) {
    const struct sc3_header *h = c->hdr; const struct sc3_desc *d = &h->desc[h->head_desc]; __fp16 *x = (__fp16 *)SC3_S_PTR(c, SC3_PP_X_OFF(h)); struct sc3_ppx *o = &c->ppx; uint64_t w; int rc;
    if ((rc = sc3_moe_slice_va(c, d, 0, &w)) != 0) return rc;
    float *one = (float *)SC3_S_PTR(c, h->raw_act_f32_off);
#ifdef SC3_TWO_STAGE
    const float *in[SC3_TS_ROWS]; const int ts = c->ts && c->ts_k && M <= SC3_TS_ROWS && (M < 2u || (uint64_t)h->vocab * 2u >= sizeof(struct sc3_ts_out)); /* the replies lie one behind the other */
#endif
    for (uint32_t t = 0; t < M; t++) { /* this mix has 8 groups, which the batch step does not know: token by token, as sc3_head_run */
        if ((rc = sc3_hc_mix(c, (const struct sc3_hc_site *)(c->w_base + h->hc_tab_off) + h->head_site, res + (size_t)t * 8192u, one)) != 0) return rc;
        if (sc3_main_hvx_enter(c) != 0) return -38;
        sc3_pp_to_hf(x + (size_t)t * 2048u, one); sc3_main_hvx_exit(c);
#ifdef SC3_TWO_STAGE
        if (ts) in[t] = memcpy(c->ts->xs[t], one, 8192u);
#endif
    }
#ifdef SC3_TWO_STAGE
    if (ts) { rc = sc3_ts_go(c, in, M, (struct sc3_ts_out *)SC3_S_PTR(c, sc3_pp_head_off(h, cap))); if (rc <= 0) { if (!rc) c->ts_rows = M; return rc; } rc = 0; }
#endif
    qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)x, (qurt_size_t)M * 4096u, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE); /* the inputs go by DMA */
    memset(c->pp_ticks, 0, sizeof c->pp_ticks); c->last_act_mode = 0u; c->pxf_on = 1u;
    uint32_t most = FEW_ON(SC3_FEW_SLICE) ? SC3_HEAD_LARGE : SC3_HEAD_SLICE;
    for (uint32_t r = 0; r < d->R && rc == 0; r += o->R) {
        memset(o, 0, sizeof *o); o->vtcm = c->vtcm_base; o->M = M; o->K = 2048u; o->R = d->R - r < most ? d->R - r : most; o->mode = d->mode; o->check = 1u; o->x = x; o->xs = 2048u;
        o->w = w + (uint64_t)(r / 32u) * 64u * sc3_qk_tile_bytes(d->mode); o->y = (__fp16 *)SC3_S_PTR(c, sc3_pp_head_off(h, cap)) + r; o->ys = d->R;
        if ((rc = sc3_ppx_reset(o, c->vtcm_size)) != 0) break;
        o->dma = 1u; rc = sc3_pxf_reset(&c->pxf, o, c->vtcm_size);
        if (most > SC3_HEAD_SLICE && (rc != 0 || c->pxf.ns < SC3_HEAD_PLACES)) { most = SC3_HEAD_SLICE; o->R = 0u; rc = 0; continue; } /* this slice again, smaller */
        if (rc == 0) rc = sc3_tok_phase(c, 52u);
    }
    c->pxf_on = 0u; return rc;
}
#else
#define sc3_pp_head_ok(c, M, cap, end) 0
#define sc3_pp_head_off(h, cap) 0ull
#define sc3_pp_head_run(c, res, M, cap) (-77)
#endif
