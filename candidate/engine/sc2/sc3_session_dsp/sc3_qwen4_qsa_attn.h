#ifndef SC3_QWEN4_QSA_ATTN_H
#define SC3_QWEN4_QSA_ATTN_H
/* SC3_QWEN4_QSA_ATTN: which rows the attention of one layer reads for the token at pos. */
#include <stddef.h>
#include <stdint.h>
#include "../sc3_session_layout.h"

/* selected_at: position + 1 the saved selection was made for, 0 for none. On success *rows is the indexer's list and *n
 * its length, or NULL and pos + 1: all rows, also when the list holds them all. All rows are right only while the model
 * would select them all; past that, a missing or stale selection is refused (-65). The newest row need not be in the list: the model picks by pool. */
static inline int sc3_qsa_attn_rows(const struct sc3_qsa_state *st, const uint32_t *sel, uint32_t selected_at, uint32_t pos,
                                    const uint32_t **rows, uint32_t *n) {
    *rows = NULL; *n = pos + 1u;
    if (selected_at == pos + 1u && st->magic == SC3_QSA_STATE_MAGIC && st->valid == pos + 1u &&
        st->sel_count != 0u && st->sel_count <= SC3_QSA_MAX_SEL && sel[st->sel_count - 1u] <= pos) {
        if (st->sel_count != pos + 1u) *rows = sel; /* a list of every row is read faster without the list */
        *n = st->sel_count;
        return 0;
    }
    return pos + 1u > SC3_QSA_MAX_SEL ? -65 : 0;
}
#endif
