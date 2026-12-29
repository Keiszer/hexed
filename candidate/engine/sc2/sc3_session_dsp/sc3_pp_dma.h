#ifndef SC3_PP_DMA_H
#define SC3_PP_DMA_H
/* Several transfers of a thread, handed to the DMA engine with one dmlink: each dmlink waits for the engine, filling a descriptor does not. chain_push2d takes what
 * gg_push2d takes, in the same ring, so counting and waiting stay as they are; but nothing starts before chain_go, which must come before any wait for these transfers. */
struct dma_chain { void *tail, *first; };
#if defined(gg_push2d) || defined(SC3_PPM_LANDED) || defined(SC3_PP_DMA_ONE) /* tests with their own transfers: one by one */
#define chain_push2d(r, c, ...) ((void)(c), gg_push2d(r, __VA_ARGS__))
static inline void chain_go(struct dma_chain *c) { (void)c; }
#elif __HVX_ARCH__ < 75
/* the older descriptors of gg_push2d: 32-bit addresses, 16-bit sizes and strides (in pieces beyond, gg_pieces); one block as a 1D descriptor with 24 */
static inline bool chain_push2d(dma_ring *r, struct dma_chain *c, dma_addr_t dst, dma_addr_t src, size_t row_size, size_t src_stride, size_t dst_stride, size_t nrows) {
    const int one = nrows == 1 || (row_size == src_stride && row_size == dst_stride);
    if (((r->push_idx + 1) & r->idx_mask) == r->pop_idx || GG_DMA_TOO_FAR(dst, src) || (one && row_size * nrows >= (1u << 24))) return false;
    dma_descriptor_2d *const d = &r->desc[r->push_idx], *first = d;
    if (one) { memset(d, 0, sizeof *d); d->src = (uint32_t)src; d->dst = (uint32_t)dst; d->src_bypass = 1; d->dst_bypass = 1; d->dst_stride_1d = (uint32_t)(row_size * nrows); }
    else if (!(first = gg_pieces(r, d, dst, src, row_size, src_stride, dst_stride, nrows))) return false; /* one 2D block, or pieces when it does not fit */
    r->data[r->push_idx].dst = dst; r->data[r->push_idx].src = src;
    if (c->first) ((dma_descriptor_2d *)GG_TAIL(r))->next = first; else { c->tail = GG_TAIL(r); c->first = first; }
    GG_TAIL(r) = d; r->push_idx = (r->push_idx + 1) & r->idx_mask; return true;
}
static inline void chain_go(struct dma_chain *c) { if (c->first) { gg_dmlink(c->tail, c->first); c->first = NULL; } }
#else
static inline bool chain_push2d(dma_ring *r, struct dma_chain *c, dma_addr_t dst, dma_addr_t src, size_t row_size, size_t src_stride, size_t dst_stride, size_t nrows) {
    if (((r->push_idx + 1) & r->idx_mask) == r->pop_idx) return false;
    dma_descriptor_2d *d = &r->desc[r->push_idx]; const uint32_t sh = (uint32_t)(src >> 32), dh = (uint32_t)(dst >> 32);
    *d = (dma_descriptor_2d){ .next = NULL, .dst_stride = (uint32_t)dst_stride, .desc_size = 1, .dst_bypass = 1, .src_bypass = 1, .src = (uint32_t)src, .dst = (uint32_t)dst, .desc_type = (sh | dh) ? 10 : 9, .src_upper = sh, .dst_upper = dh,
                              .row_size = (uint32_t)row_size, .nrows_lo = (uint32_t)(nrows & 0xFF), .nrows_hi = (uint32_t)(nrows >> 8 & 0xFF), .src_stride = (uint32_t)src_stride };
    r->data[r->push_idx].dst = dst; r->data[r->push_idx].src = src;
    if (c->first) ((dma_descriptor_2d *)GG_TAIL(r))->next = d; else { c->tail = GG_TAIL(r); c->first = d; }
    GG_TAIL(r) = d; r->push_idx = (r->push_idx + 1) & r->idx_mask; return true;
}
static inline void chain_go(struct dma_chain *c) { if (c->first) { gg_dmlink(c->tail, c->first); c->first = NULL; } }
#endif
#endif
