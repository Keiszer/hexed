#ifndef SC3_PP_MAT_FEW_H
#define SC3_PP_MAT_FEW_H
/* A big matrix of a GDN layer times 1 to 8 tokens, to check a draft (SC3_PP_SMALL with SC3_PP_INT, bit SC3_FEW_MATRIX). Included by sc3_pp_mat.h.
 *
 * sc3_ppx_poll, made for hundreds of tokens, takes the weights in chunks of 2 to 8 strips, and every thread has a share of every chunk: with a few tokens the threads mostly wait for each other.
 * Here the results of all strips fit in VTCM at once, and a thread works on its own:
 *   - it takes the next strip that nobody has, loads it into one of its own three buffers and turns it into bytes, with its bias bank and scales, in the place of its pair of strips;
 *   - thread 7 multiplies the pairs in their order as soon as both strips are there. When none is, it does what the others do;
 *   - the results are taken in units (a head for the convolution) as soon as they are multiplied: by a thread that waits for its transfer, and at the end by all.
 * Nobody waits for another thread but for a pair's place, which is free again when the pair before in it is multiplied. The places follow the order of the strips, and every thread unpacks its
 * strips in the order it took them, so the thread with the first unfinished strip can always go on.
 * A matrix in half precision goes the same way (sc3_pxf_reset_any): a strip alone then takes the place of a pair, and "pair" below means that strip.
 * Same bytes, same products and the same arithmetic after them as sc3_ppx_poll: the same results to the last bit. */
#if defined SC3_PP_SMALL && defined SC3_PP_INT
#define SC3_PXF 1
#define SC3_PXF_T     8u  /* threads; the last drives HMX, too */
#define SC3_PXF_M     8u  /* tokens */
#define SC3_PXF_NRAW  3u  /* stored strips a thread: one is unpacked while two are on their way */
#define SC3_PXF_PAIRS 576u /* in a matrix or a slice of it; GDN has 192 at most, the output layer fills them (sc3_pp_head.inc) */
#define SC3_PXF_SLOTS 32u /* unpacked pairs at most, */
#define SC3_PXF_LEAST 10u /* and at least: the threads hold up to eight at a time */
#define SC3_PXF_NEAR  12288u
struct sc3_ppx;
struct sc3_pxf {
    struct sc3_ppx *m; /* after sc3_ppx_reset, dma = 1: the matrix, its inputs and results */
    /* set after reset, which clears them */
    uint32_t nu, ps;                                                            /* units of results and pairs of strips in each; reset: the strips by eight, stored in m->y */
    void (*take)(const struct sc3_pxf *o, uint32_t u, uint32_t tid); const void *arg; uint32_t ntake; /* takes the first ntake units from VTCM instead */
    void (*ahead)(const struct sc3_pxf *o, uint32_t k); uint32_t nahead;        /* asks for what take will read from memory, in nahead parts, one at each thread's start and after each of the first strips */
    void (*side)(const struct sc3_pxf *o, uint32_t k, uint32_t tid); uint32_t nside; uint64_t side_w; uint8_t *side_v; uint32_t side_b; /* other work in nside parts, which needs side_b bytes (a multiple of 1,024) from side_w at side_v in VTCM */
    uint8_t *top; uint32_t top_have;                                            /* or NULL: 128 bytes a strip for its largest weights, format 752: have 0: this pass writes them, 1: it uses them (sc3_qk_bytes_kept) */
    int (*after)(const struct sc3_pxf *o, void *ring, uint32_t tid);            /* or NULL: once a thread, when every strip is on its way and the places of sc3_pxf_gap are free: asks for transfers of a later step, which this one neither counts nor waits for. Negative: an error */
#ifdef SC3_PP_PROF
    uint64_t (*pf)[48]; uint32_t pw, pd;                                        /* times by thread: waiting for transfers goes from column pd to pw */
#endif
    /* set by reset: places in VTCM; the inputs stand at 0 */
    uint32_t q, na, rb; /* strips a place: 2, or 1 in half precision; threads that make inputs; bytes from a stored strip to the next in VTCM */
    uint32_t np, ns, sb, pb, nf, rot, o_out, o_bank, o_scl, o_near, o_pair, o_raw; /* nf, rot: see sc3_pxf_gap; pairs, places for them, bytes of a stored strip and of an unpacked pair */
    _Alignas(128) atomic_uint mul, acts, loaded; atomic_uint strip, unit, part, side_n; /* pairs multiplied; pairs of tokens ready; shares of side_w there; the next strip, unit, part and other work to take */
    struct { _Alignas(128) uint32_t begun, pushed, popped, in, side, nload, ndec, nside, sent, strip[SC3_PXF_NRAW], wq[SC3_PXF_NRAW]; } th[SC3_PXF_T]; /* in, side, wq: the transfer that finishes them; begun: 1 asked for transfers, 2 has its inputs ready, too */
    atomic_uint ready[SC3_PXF_PAIRS];                                           /* strips of a pair that are unpacked; the last member: reset clears only as many as there are */
};
int sc3_pxf_reset(struct sc3_pxf *o, struct sc3_ppx *m, uint32_t room); /* before the threads start, in the first room bytes of m->vtcm; 0, or -77: this matrix goes the old way */
int sc3_pxf_reset_any(struct sc3_pxf *o, struct sc3_ppx *m, uint32_t room); /* the same for half precision, too, for strips of any length and with m->dma = 0, inputs through the cache */
/* After reset: the places of pairs that touch the bytes from..to of VTCM are used only once, by the last of the first ns pairs, and are free when those are multiplied. The pairs behind them go through the
 * other nf places. 1, or 0: too few would be left, and nothing changes */
int sc3_pxf_gap(struct sc3_pxf *o, uint32_t from, uint32_t to);
#ifndef SC3_PPX_CTL
int sc3_pxf_poll(struct sc3_pxf *o, dma_ring *r, uint32_t tid); /* as sc3_ppx_poll, but all eight rings are used; the caller stops the others after an error */
#endif
#endif
#endif
