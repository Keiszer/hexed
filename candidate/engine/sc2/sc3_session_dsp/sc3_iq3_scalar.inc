/* Kernels 761 (IQ3_XXS) and 762 (IQ3_S) with the inputs in scalar registers (SC3_IQ3_SCALAR, default off), for one to three inputs. Part of sc3_quasar_kern.c; stored weights and
 * results are the same as without it, bit for bit. For matrices of 512 to 2,048 inputs. On the NPU three inputs at once
 * take a third less time than a pair and one more; one or two take a little more with 2,048 inputs, a little less with 512.
 *
 * vrmpy(Vu.ub, Rt.b) wants unsigned weights, and these have signs. So the table gives weight + 64 (the weights lie between -62 and 62), and a tile's sum starts from -64 times the sum of its
 * inputs. All of that is exact in whole numbers. A tile is unpacked once for all inputs and its eight weight vectors stay in registers.
 *
 * Staged input of a block, 18 vectors instead of 72: [2 vectors: the bytes, four words for either half of a tile in the order the unpacked weights have][8 starts][8 scales].
 * The bytes are copied to the stack before use, as for 740 (sc3_qk_scalar.inc). */
#define IQS_AV 18u
#define IQS_MOST 3u
_Static_assert(SC3_IQ3S_ACT(256u) == IQS_AV * 128u, "room for an input");
#ifndef IQS_BUG /* planted by sim-test/qk/iqs.sh */
#define IQS_BUG 0
#endif
__attribute__((noinline)) int sc3_iq3s_act(const float *x, uint8_t *act, uint32_t b0, uint32_t b1) {
    for (uint32_t b = b0; b < b1; b++) {
        const HVX_Vector *xv = (const HVX_Vector *)(x + b * 256u); HVX_Vector *o = (HVX_Vector *)act + (uint64_t)b * IQS_AV, w[8];
        if (aw_quant(xv, w, o + 10)) return -55;
        #pragma unroll
        for (uint32_t i = 0; i < 2u; i++) { const HVX_Vector *p = w + 4u * i, q = Q6_Vb_vpack_VhVh_sat(Q6_Vh_vpack_VwVw_sat(p[3], p[2]), Q6_Vh_vpack_VwVw_sat(p[1], p[0]));
            o[i] = Q6_V_vrdelta_VV(Q6_V_vdelta_VV(q, *(const HVX_Vector *)aw_turn_a), *(const HVX_Vector *)aw_turn_b);
            HVX_Vector y = Q6_Vw_vrmpy_VbVb(q, B(1)); y = Q6_Vw_vadd_VwVw(y, Q6_V_vror_VR(y, 4)); y = Q6_Vw_vadd_VwVw(y, Q6_V_vror_VR(y, 8)); y = Q6_Vw_vadd_VwVw(y, Q6_V_vror_VR(y, 16)); /* word 8 k: the sum of tile k */
            y = Q6_Vw_vsub_VwVw(Q6_V_vzero(), Q6_Vw_vasl_VwR(y, IQS_BUG == 1 ? 5 : 6));
            #pragma unroll
            for (uint32_t k = 0; k < 4u; k++) o[2u + 4u * i + k] = Q6_V_vdelta_VV(y, aw_ctl(8u * k)); }
    }
    return 0;
}
#ifdef SC3_LOOPS73 /* v73: split for one shift a packet (sim-test/chip/split73.py, CMakeLists.txt) */
#include "v73/sc3_iq3s_loops.inc"
#else
#include "sc3_iq3s_loops.inc"
#endif
/* n strips for N inputs of at most 2,048 numbers; the loops are scheduled by sim-test/iq3/scheds.py. 2,048 bytes a token on the stack, token k's at k * 2,048 whatever K is. */
#define IQS_N(M, N, TB, BV, OUT) static __attribute__((noinline)) void iqs_##M##_##N(const uint8_t *s, const uint8_t *const *act, uint32_t nb, uint32_t n, HVX_Vector *const *out) { \
    HVX_Vector near_[N][16], r[N]; const void *at[N + 2]; at[0] = near_; at[N + 1] = r; \
    for (uint32_t k = 0; k < N; k++) { const HVX_Vector *a = (const HVX_Vector *)act[k]; at[k + 1u] = (const HVX_Vector *)act[IQS_BUG == 3 ? 0u : k] + 10; for (uint32_t b = 0; b < nb; b++) { near_[k][2u * b] = a[IQS_AV * b]; near_[k][2u * b + 1u] = a[IQS_AV * b + (IQS_BUG != 2)]; } } \
    for (uint32_t i = 0; i < n; i++, s += (size_t)nb * 8u * TB) { sc3_iq3_##M##s##N(s, s + nb * BV * 128u, s + nb * (BV + 1u) * 128u, at, nb, sc3_iq3_##M##s##N##_C); for (uint32_t k = 0; k < N; k++) { const HVX_Vector v = r[IQS_BUG == 4 ? 0u : k]; out[k][i] = OUT; } } }
#define IQS_761(N) IQS_N(761, N, 408u, 24u, Q6_Vsf_vmpy_VsfVsf(v, Q6_V_vsplat_R(0x3E800000)))
#define IQS_762(N) IQS_N(762, N, 472u, 28u, v)
IQS_761(1) IQS_761(2) IQS_761(3) IQS_762(1) IQS_762(2) IQS_762(3)
#undef IQS_761
#undef IQS_762
void sc3_iq3s_strips(uint32_t mode, const uint8_t *s, const uint8_t *const *act, uint32_t K, uint32_t n, HVX_Vector *const *out, uint32_t users) {
    const uint32_t nb = K / 256u;
    while (users) { const uint32_t u = users == 4u ? 2u : users < IQS_MOST ? users : IQS_MOST; /* four are cheaper as two and two */
        if (mode == 761u) (u == 1u ? iqs_761_1 : u == 2u ? iqs_761_2 : iqs_761_3)(s, act, nb, n, out); else (u == 1u ? iqs_762_1 : u == 2u ? iqs_762_2 : iqs_762_3)(s, act, nb, n, out);
        users -= u; act += u; out += u; }
}
