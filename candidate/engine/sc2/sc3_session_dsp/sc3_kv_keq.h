/* SC3_M6_KV_Q8_KEQ: even out the key dimensions before the one-scale 8-bit rounding.
 * key * 1/w is stored, query * w is scored: the dot product is unchanged, only the rounding error shrinks.
 * Off: the macros are the plain pointers, so the compiled code does not change. */
#ifndef SC3_KV_KEQ_H
#define SC3_KV_KEQ_H
#ifdef SC3_M6_KV_Q8_KEQ
#ifndef SC3_M6_KV_Q8
#error "SC3_M6_KV_Q8_KEQ requires SC3_M6_KV_Q8"
#endif
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include "sc3_kv_keq_table.h"
static inline const float *sc3_keq_mul(const float *x, const float *w, float *t) {
    for (int c = 0; c < 4; c++)
        *(HVX_UVector *)(t + c * 32) = Q6_Vsf_vmpy_VsfVsf(*(const HVX_UVector *)(x + c * 32), *(const HVX_Vector *)(w + c * 32));
    return t;
}
#define SC3_KEQ_ROW(l, kv) ((((size_t)(l)) * 8u + (kv)) * 128u)
#define SC3_KEQ_K(x, l, kv) sc3_keq_mul((x), sc3_keq_iw + SC3_KEQ_ROW(l, kv), (float[128]){0})
#define SC3_KEQ_Q(x, l, kv) sc3_keq_mul((x), sc3_keq_w + SC3_KEQ_ROW(l, kv), (float[128]){0})
#else
#define SC3_KEQ_K(x, l, kv) (x)
#define SC3_KEQ_Q(x, l, kv) (x)
#endif
#endif
