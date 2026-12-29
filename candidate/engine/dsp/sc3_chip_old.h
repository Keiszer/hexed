#ifndef SC3_CHIP_OLD_H
#define SC3_CHIP_OLD_H
/* For DSPs before v81. The build puts it in front of every source there (-include), and only there: for v81 no source sees it.
 * v79 (Snapdragon 8 Elite) lacks one instruction, see below. The rest is for v73 (Snapdragon X, first generation): HVX before v79 has no IEEE floating point: its results come as qf32 or qf16 and are turned back to sf or hf after each step.
 * Same names, same places of the lanes; the last bit may differ, and so do NaN and infinity: the engine checks for those before and after.
 * Compared with the real instructions by sim-test/chip/ops.sh. */
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>
#if __HVX_ARCH__ >= 81
#error "sc3_chip_old.h is for DSPs before v81"
#endif
#define C7 static inline __attribute__((always_inline))
/* v73: n bytes of nop in a function before its long loops, so that none of them ends on a 128-byte line (sim-test/loops.py). Functions begin on such lines (SC3_ALIGN128), so this holds
 * whatever comes before; with v73 builds of these functions only, it was found by shifting the loops of one build (2026-12-29). Check again after a change in such a function */
#if defined SC3_ALIGN128 && __HVX_ARCH__ < 75
#define SC3_V73_PAD(n) __asm__ __volatile__(".rept " #n " / 4\n{ nop }\n.endr");
#else
#define SC3_V73_PAD(n)
#endif
#if __HVX_ARCH__ >= 79
/* Half numbers to 16-bit integers, to nearest, ties to even, saturating: an instruction from v81 on. For v79 the compiler would call __qf_convert_hf_to_h_rne,
 * which the NPU does not have, and the library would not load. Exact here: widened without loss, then the sum with 1.5 * 2^23 rounds. */
C7 HVX_Vector c9_i1(HVX_Vector x) { const HVX_Vector big = Q6_V_vsplat_R(0x4B400000); return Q6_Vw_vsub_VwVw(Q6_Vsf_vadd_VsfVsf(x, big), big); }
C7 HVX_Vector c9_toint(HVX_Vector h) { const HVX_VectorPair p = Q6_Wsf_vcvt_Vhf(h); return Q6_Vh_vsat_VwVw(c9_i1(Q6_V_hi_W(p)), c9_i1(Q6_V_lo_W(p))); }
#undef Q6_Vh_vcvt_Vhf
#define Q6_Vh_vcvt_Vhf(h) c9_toint(h)
#else
C7 HVX_Vector c7_sf(HVX_Vector q) { return Q6_Vsf_equals_Vqf32(q); }
C7 HVX_Vector c7_add(HVX_Vector a, HVX_Vector b) { return c7_sf(Q6_Vqf32_vadd_VsfVsf(a, b)); }
C7 HVX_Vector c7_sub(HVX_Vector a, HVX_Vector b) { return c7_sf(Q6_Vqf32_vsub_VsfVsf(a, b)); }
C7 HVX_Vector c7_mpy(HVX_Vector a, HVX_Vector b) { return c7_sf(Q6_Vqf32_vmpy_VsfVsf(a, b)); }
C7 HVX_Vector c7_w1(HVX_Vector x) { /* a half number in the upper 16 bits of each word, to sf: exact, by integers (a product with 1.0 in qf32 is not) */
    const HVX_Vector a = Q6_V_vand_VV(x, Q6_V_vsplat_R(0x7FFFFFFF)), n = Q6_Vw_vadd_VwVw(Q6_Vuw_vlsr_VuwR(a, 3), Q6_V_vsplat_R(0x38000000));
    const HVX_Vector i = Q6_Vuw_vlsr_VuwR(a, 16), t = Q6_Vw_vsub_VwVw(Q6_Vsf_equals_Vw(i), Q6_V_vsplat_R(24 << 23)); /* below 2^-14: i times 2^-24 */
    const HVX_Vector tiny = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(i, Q6_V_vzero()), Q6_V_vzero(), t);
    return Q6_V_vor_VV(Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VuwVuw(Q6_V_vsplat_R(0x400), i), tiny, n), Q6_V_vand_VV(x, Q6_V_vsplat_R((int)0x80000000u)));
}
C7 HVX_VectorPair c7_widen(HVX_Vector h) { return Q6_W_vcombine_VV(c7_w1(Q6_V_vand_VV(h, Q6_V_vsplat_R((int)0xFFFF0000u))), c7_w1(Q6_Vw_vasl_VwR(h, 16))); }
/* products of half numbers: over sf, since the direct product (qf32 from hf) is inexact for halves below 2^-14, which F8_E4M3 weights have */
#ifdef C7_DIRECT
C7 HVX_VectorPair c7_wmpy(HVX_Vector a, HVX_Vector b) { const HVX_VectorPair m = Q6_Wqf32_vmpy_VhfVhf(a, b); return Q6_W_vcombine_VV(c7_sf(Q6_V_hi_W(m)), c7_sf(Q6_V_lo_W(m))); }
C7 HVX_VectorPair c7_wmpyacc(HVX_VectorPair x, HVX_Vector a, HVX_Vector b) { const HVX_VectorPair m = Q6_Wqf32_vmpy_VhfVhf(a, b); return Q6_W_vcombine_VV(c7_sf(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_hi_W(m), Q6_V_hi_W(x))), c7_sf(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_lo_W(m), Q6_V_lo_W(x)))); }
#else
C7 HVX_VectorPair c7_wmpy(HVX_Vector a, HVX_Vector b) { const HVX_VectorPair x = c7_widen(a), y = c7_widen(b); return Q6_W_vcombine_VV(c7_mpy(Q6_V_hi_W(x), Q6_V_hi_W(y)), c7_mpy(Q6_V_lo_W(x), Q6_V_lo_W(y))); }
C7 HVX_VectorPair c7_wmpyacc(HVX_VectorPair s, HVX_Vector a, HVX_Vector b) {
    const HVX_VectorPair x = c7_widen(a), y = c7_widen(b);
    return Q6_W_vcombine_VV(c7_sf(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(x), Q6_V_hi_W(y)), Q6_V_hi_W(s))), c7_sf(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(x), Q6_V_lo_W(y)), Q6_V_lo_W(s))));
}
#endif
C7 HVX_Vector c7_narrow(HVX_Vector even, HVX_Vector odd) { /* sf to hf, rounded once; the first operand goes to the even places */
    const HVX_Vector z = Q6_V_vzero(); return Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vadd_VsfVsf(odd, z), Q6_Vqf32_vadd_VsfVsf(even, z)));
}
C7 HVX_Vector c7_hmpy(HVX_Vector a, HVX_Vector b) { const HVX_VectorPair p = c7_wmpy(a, b); return c7_narrow(Q6_V_lo_W(p), Q6_V_hi_W(p)); }
C7 HVX_Vector c7_hsub(HVX_Vector a, HVX_Vector b) { const HVX_VectorPair p = c7_widen(a), q = c7_widen(b); return c7_narrow(c7_sub(Q6_V_lo_W(p), Q6_V_lo_W(q)), c7_sub(Q6_V_hi_W(p), Q6_V_hi_W(q))); } /* over sf: a difference in qf16 keeps the larger exponent and loses bits */
C7 HVX_Vector c7_i1(HVX_Vector f) { /* sf from hf, to a whole number, halves to the even one: 14 bits of fraction are more than a half number has from 0.5 on */
    const HVX_Vector w = Q6_Vw_equals_Vsf(Q6_Vw_vadd_VwVw(f, Q6_V_vsplat_R(14 << 23))), odd = Q6_V_vand_VV(Q6_Vw_vasr_VwR(w, 14), Q6_V_vsplat_R(1));
    return Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw_sat(Q6_Vw_vadd_VwVw(w, odd), Q6_V_vsplat_R(8191)), 14);
}
C7 HVX_Vector c7_toint(HVX_Vector h) { const HVX_VectorPair p = c7_widen(h); return Q6_Vh_vsat_VwVw(c7_i1(Q6_V_hi_W(p)), c7_i1(Q6_V_lo_W(p))); } /* saturating */
#undef Q6_Vsf_vadd_VsfVsf
#define Q6_Vsf_vadd_VsfVsf(a, b) c7_add(a, b)
#undef Q6_Vsf_vsub_VsfVsf
#define Q6_Vsf_vsub_VsfVsf(a, b) c7_sub(a, b)
#undef Q6_Vsf_vmpy_VsfVsf
#define Q6_Vsf_vmpy_VsfVsf(a, b) c7_mpy(a, b)
#undef Q6_Vhf_vsub_VhfVhf
#define Q6_Vhf_vsub_VhfVhf(a, b) c7_hsub(a, b)
#undef Q6_Vhf_vmpy_VhfVhf
#define Q6_Vhf_vmpy_VhfVhf(a, b) c7_hmpy(a, b)
#undef Q6_Wsf_vmpy_VhfVhf
#define Q6_Wsf_vmpy_VhfVhf(a, b) c7_wmpy(a, b)
#undef Q6_Wsf_vmpyacc_WsfVhfVhf
#define Q6_Wsf_vmpyacc_WsfVhfVhf(x, a, b) c7_wmpyacc(x, a, b)
#undef Q6_Wsf_vcvt_Vhf
#define Q6_Wsf_vcvt_Vhf(h) c7_widen(h)
#undef Q6_Vhf_vcvt_VsfVsf
#define Q6_Vhf_vcvt_VsfVsf(e, o) c7_narrow(e, o)
#undef Q6_Vh_vcvt_Vhf
#define Q6_Vh_vcvt_Vhf(h) c7_toint(h)
#undef Q6_Vhf_vcvt_Vh
#define Q6_Vhf_vcvt_Vh(h) Q6_Vhf_equals_Vh(h)
#undef Q6_Vsf_vfmax_VsfVsf
#define Q6_Vsf_vfmax_VsfVsf(a, b) Q6_Vsf_vmax_VsfVsf(a, b)
#undef Q6_Vsf_vfmin_VsfVsf
#define Q6_Vsf_vfmin_VsfVsf(a, b) Q6_Vsf_vmin_VsfVsf(a, b)
#undef Q6_Vhf_vfmax_VhfVhf
#define Q6_Vhf_vfmax_VhfVhf(a, b) Q6_Vhf_vmax_VhfVhf(a, b)
#undef Q6_Vhf_vfmin_VhfVhf
#define Q6_Vhf_vfmin_VhfVhf(a, b) Q6_Vhf_vmin_VhfVhf(a, b)
#undef Q6_Vsf_vabs_Vsf
#define Q6_Vsf_vabs_Vsf(a) Q6_V_vand_VV(a, Q6_V_vsplat_R(0x7FFFFFFF))
/* The two IEEE half operations the steps loader needs (2026-12-29, sc3_pp_elem.c and sc3_pp_att_one.inc), over the same sf steps as the products above:
 * a sum of halves, widened, added and narrowed once; and a pairwise product of halves into an sf sum, what vdmpy does in one step. The last steps of the
 * sums are inexact before v79, as everywhere here: a few places of sf, never a place of hf, and the engine checks the finite ones only. */
C7 HVX_Vector c7_hadd(HVX_Vector a, HVX_Vector b) { const HVX_VectorPair A = c7_widen(a), B = c7_widen(b);
    return c7_narrow(Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(A), Q6_V_lo_W(B)), Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(A), Q6_V_hi_W(B))); }
C7 HVX_Vector c7_vdpa(HVX_Vector x, HVX_Vector a, HVX_Vector b) { const HVX_VectorPair A = c7_widen(a), B = c7_widen(b);
    return Q6_Vsf_vadd_VsfVsf(x, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(A), Q6_V_lo_W(B)), Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(A), Q6_V_hi_W(B)))); }
#undef Q6_Vhf_vadd_VhfVhf
#define Q6_Vhf_vadd_VhfVhf(a, b) c7_hadd(a, b)
#undef Q6_Vsf_vdmpyacc_VsfVhfVhf
#define Q6_Vsf_vdmpyacc_VsfVhfVhf(x, a, b) c7_vdpa(x, a, b)
#undef C7
#endif /* before v79 */
#ifdef SC3_CHIP_NPU /* the library itself, not the tests in the simulator */
/* Two functions that the system of a Snapdragon 8 Elite's NPU does not have (AYN Odin 3 Portal, 2026-12-26). A loader there takes the address of a missing optional function for one outside the
 * library and refuses it all: "RX VA 0xFFF00000 outside ELF segment". sim-test/chip/loads.sh compares with the list of what it has. */
#include <qurt_sem.h>
#include <HAP_compute_res.h>
/* without the end of the wait: every wake-up of a sleeping thread signals its semaphore, the end of the pool, too */
#define qurt_sem_down_timed(sem, us) ((void)(us), qurt_sem_down(sem), 0)
#define HAP_compute_res_attr_init(attr) (compute_resource_attr_init ? compute_resource_attr_init(attr) : HAP_COMPUTE_RES_NOT_SUPPORTED)
#endif
#endif
