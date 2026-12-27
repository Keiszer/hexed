#ifndef SC3_FA_TOKENS_H
#define SC3_FA_TOKENS_H
/* Two consecutive tokens through one attention block (SC3_TWO_TOK, default off): the thread work, job kind 35.
 * Each token goes through the one-token functions, so its bits are the same. */
#include "sc3_qwen4_fa.h"
#include "sc3_kv_rows.h"
struct sc3_fa2 {
    const float *qgate[2], *k[2], *v[2], *rope[2], *q_norm, *k_norm;
    float *qn[2], *kn[2], *pregate[2], *gated[2];
    uint8_t *k_cache, *v_cache;
    const uint32_t *sel[2]; /* rows each token attends to, NULL: rows 0 .. n-1 */
    uint32_t n[2], pos, seq_max, phase, kinds; /* kinds: of the cache, sc3_kv_rows.h */
    float eps, scale;
};
static inline int sc3_fa2_share(const struct sc3_fa2 *f, uint32_t tid, uint32_t nth) {
    if (f->phase == 0u) { /* normalize, rotate, append at pos and pos + 1 */
        for (uint32_t i = 0; i < 2u; i++) {
            sc3_fa_qk_norm_rope_worker(f->qgate[i], f->k[i], f->q_norm, f->k_norm, f->rope[i], f->rope[i] + 32u, f->eps, f->qn[i], f->kn[i], tid, nth);
            if (tid < 2u) sc3_fa_kv_append(f->kn[i], f->v[i], f->k_cache, f->v_cache, f->pos + i, f->seq_max, tid, f->kinds);
        }
        return 0;
    }
    for (uint32_t i = 0; i < 2u; i++) { /* both rows are stored by now; the first token stops at its own */
#ifdef SC3_QWEN4_QSA_ATTN
        const uint32_t *const sel = f->sel[i];
#else
        const uint32_t *const sel = NULL;
#endif
        const int rc = f->kinds ? sc3_fa_kv_decode_worker(f->qn[i], f->qgate[i], f->k_cache, f->v_cache, f->n[i], f->seq_max, f->scale, f->pregate[i], f->gated[i], sel, f->kinds, tid) : sc3_fa_opt_decode_worker(f->qn[i], f->qgate[i], f->k_cache, f->v_cache, f->n[i], f->seq_max, f->scale, f->pregate[i], f->gated[i],
#ifdef SC3_QWEN4_QSA_ATTN
                                                f->sel[i],
#endif
                                                tid, nth);
        if (rc) return rc;
    }
    return 0;
}
#endif
