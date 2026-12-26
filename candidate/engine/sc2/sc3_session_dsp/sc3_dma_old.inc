/* sc3_hmx_prefill.c's DMA ring on a DSP before v81, in place of filling the v81 descriptor: SC3_DMA_OLD(...) in sc3_dma_push2d(). Nothing on v81.
 * Up to v79 there are no 40-bit addresses. Before v75 sizes and strides have 16 bits, and a contiguous block goes as a 1D descriptor with 24. All
 * descriptors have 32 bytes with the same first four words (next; size, flags, done; src; dst). Everything pushed here fits: blocks below 16 MB, result rows
 * below 64 KB. (An own file, so that the line numbers in the messages of sc3_hmx_prefill.c stay as they are.) */
#if __HVX_ARCH__ >= 81
#define SC3_DMA_OLD(r, dst, src, row, ss, ds, n, tag_)
#elif __HVX_ARCH__ >= 75
#define SC3_DMA_OLD(r, dst, src, row, ss, ds, n, tag_) if (((dst) | (src)) >> 32) return false;
#else
#define SC3_DMA_OLD(r, dst, src, row, ss, ds, n, tag_) { \
    const bool one = (n) == 1u || ((row) == (ss) && (row) == (ds)); \
    if ((((dst) | (src)) >> 32) || (one ? (uint64_t) (row) * (n) >= (1u << 24) : (((row) | (ss) | (ds) | (n)) >> 16) != 0u)) return false; \
    uint32_t *w = (uint32_t *) &(r)->desc[(r)->push_idx]; \
    w[0] = 0u; w[1] = (one ? (row) * (n) : 1u << 24) | 3u << 28; /* 2D; both sides past the cache */ \
    w[2] = (uint32_t) (src); w[3] = (uint32_t) (dst); w[4] = 0u; w[5] = one ? 0u : (row) | (n) << 16; w[6] = one ? 0u : (ss) | (ds) << 16; w[7] = 0u; \
    (r)->tag[(r)->push_idx] = (tag_); sc3_dmlink((r)->tail, w); (r)->tail = &(r)->desc[(r)->push_idx]; (r)->push_idx = ((r)->push_idx + 1u) & (r)->idx_mask; \
    return true; }
#endif
