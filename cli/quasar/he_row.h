/* he_row.h: a row of scores and the highest of every 64 of them, made where the scores are copied anyway. Whoever chooses a token then looks at a few blocks, not at 248,320 numbers.
 * A block with a number that is infinite or none has NaN as its highest: such a row must not be used. Test: test/row_test.c */
#ifndef HE_ROW_H
#define HE_ROW_H
#include <arm_neon.h>
#include <math.h>
#include <stdint.h>
#define HE_BLOCK 64u
#define HE_BLOCKS(n) (((n) + HE_BLOCK - 1u) / HE_BLOCK)
/* What an output layer in two stages left in a row (he_twostage.h, ts_row): so many blocks of 32, all other places hold TS_NONE. n = 0: something else; everyone who writes a row in another way sets that. Shared by the sessions like the row */
struct ts_was { uint32_t n, vocab; uint16_t strip[256]; };
/* from half floats: v[n] and high[HE_BLOCKS(n)] */
static inline void he_row_half(float *v, const __fp16 *p, uint32_t n, float *high) {
    uint32_t i = 0; for (; i + HE_BLOCK <= n; i += HE_BLOCK) { float32x4_t m = vdupq_n_f32(-INFINITY); uint16x8_t w = vdupq_n_u16(0);
        for (uint32_t j = 0; j < HE_BLOCK; j += 8u) { const float16x8_t h = vld1q_f16(p + i + j); const float32x4_t a = vcvt_f32_f16(vget_low_f16(h)), b = vcvt_high_f32_f16(h); vst1q_f32(v + i + j, a); vst1q_f32(v + i + j + 4u, b);
            m = vmaxq_f32(m, vmaxq_f32(a, b)); w = vmaxq_u16(w, vandq_u16(vreinterpretq_u16_f16(h), vdupq_n_u16(0x7FFFu))); }
        high[i / HE_BLOCK] = vmaxvq_u16(w) < 0x7C00u ? vmaxvq_f32(m) : NAN; }
    if (i < n) { float m = -INFINITY; int bad = 0; for (uint32_t j = i; j < n; j++) { v[j] = p[j]; bad |= !isfinite(v[j]); m = v[j] > m ? v[j] : m; } high[i / HE_BLOCK] = bad ? NAN : m; }
}
/* the same from floats; v may be p */
static inline void he_row_full(float *v, const float *p, uint32_t n, float *high) {
    uint32_t i = 0; for (; i + HE_BLOCK <= n; i += HE_BLOCK) { float32x4_t m = vdupq_n_f32(-INFINITY); uint32x4_t w = vdupq_n_u32(0);
        for (uint32_t j = 0; j < HE_BLOCK; j += 8u) { const float32x4_t a = vld1q_f32(p + i + j), b = vld1q_f32(p + i + j + 4u); vst1q_f32(v + i + j, a); vst1q_f32(v + i + j + 4u, b); m = vmaxq_f32(m, vmaxq_f32(a, b));
            const uint32x4_t s = vdupq_n_u32(0x7FFFFFFFu); w = vmaxq_u32(w, vmaxq_u32(vandq_u32(vreinterpretq_u32_f32(a), s), vandq_u32(vreinterpretq_u32_f32(b), s))); }
        high[i / HE_BLOCK] = vmaxvq_u32(w) < 0x7F800000u ? vmaxvq_f32(m) : NAN; }
    if (i < n) { float m = -INFINITY; int bad = 0; for (uint32_t j = i; j < n; j++) { v[j] = p[j]; bad |= !isfinite(v[j]); m = v[j] > m ? v[j] : m; } high[i / HE_BLOCK] = bad ? NAN : m; }
}
#endif
