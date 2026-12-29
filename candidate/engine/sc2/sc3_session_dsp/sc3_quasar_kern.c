/* See sc3_quasar_kern.h. DSP-only. Tables and the tile arithmetic of the pk
 * modes come from m2_impl.c (pk_block, tiled_753_run);
 * 646 and 649 use their stored layouts with whole-number scale math. */
#include "sc3_quasar_kern.h"
#include <string.h>

#define PKT(a,b,c,d,e,f,g,h) a,0,b,0,c,0,d,0,e,0,f,0,g,0,h,0
static const uint8_t __attribute__((aligned(128))) pk_iq3xxs[128] = { PKT(4,12,20,28,36,44,52,62),PKT(252,244,236,228,220,212,204,194),PKT(4,12,20,28,36,44,52,62),PKT(252,244,236,228,220,212,204,194) };
static const uint8_t __attribute__((aligned(128))) pk_750_t[256] = {61,61,142,147,177,163,143,189,154,177,1,6,179,116,51,198,81,95,240,175,27,242,115,48,67,65,83,186,223,139,139,183,129,123,167,253,79,24,145,213,134,225,33,226,160,2,54,247,205,232,181,0,216,149,88,69,56,51,11,6,56,111,16,21,71,158,119,243,189,135,55,180,238,55,25,22,65,118,60,7,242,111,237,53,235,207,94,110,49,17,18,163,180,16,103,119,155,222,35,84,41,251,169,47,240,124,66,44,250,197,187,235,249,80,4,146,18,189,142,236,212,208,83,151,223,146,39,204,6,148,250,171,229,221,235,237,47,126,162,191,47,192,175,152,101,68,24,33,137,84,142,204,34,215,188,82,167,232,224,248,96,162,168,248,65,62,73,234,212,237,203,9,234,164,161,211,227,85,82,191,195,115,61,193,139,82,100,205,64,242,245,166,185,19,59,183,76,80,114,79,58,167,74,250,20,30,62,216,172,202,115,63,1,12,93,18,114,46,70,146,22,62,2,96,128,117,72,25,33,96,201,85,21,63,23,242,234,237,13,31,43,214,37,145,98,152,95,189,86,22,67,132,32,161,85,11};
static const uint8_t __attribute__((aligned(128))) pk_750_f[256] = {4,0,4,0,12,0,4,0,12,0,20,0,20,0,20,0,44,0,28,0,28,0,44,0,52,0,36,0,36,0,62,0,4,0,4,0,12,0,4,0,12,0,20,0,20,0,20,0,44,0,28,0,28,0,44,0,52,0,36,0,36,0,62,0,4,0,20,0,36,0,44,0,4,0,12,0,28,0,36,0,4,0,12,0,28,0,52,0,4,0,12,0,20,0,62,0,4,0,20,0,36,0,44,0,4,0,12,0,28,0,36,0,4,0,12,0,28,0,52,0,4,0,12,0,20,0,62,0,12,0,4,0,4,0,4,0,28,0,12,0,20,0,12,0,36,0,20,0,44,0,20,0,44,0,62,0,52,0,28,0,12,0,4,0,4,0,4,0,28,0,12,0,20,0,12,0,36,0,20,0,44,0,20,0,44,0,62,0,52,0,28,0,4,0,20,0,28,0,62,0,4,0,12,0,36,0,44,0,4,0,20,0,28,0,36,0,4,0,12,0,20,0,52,0,4,0,20,0,28,0,62,0,4,0,12,0,36,0,44,0,4,0,20,0,28,0,36,0,4,0,12,0,20,0,52,0};
static const uint8_t __attribute__((aligned(128))) pk_751_t[256] = {23,183,251,114,124,39,210,221,182,76,80,110,47,146,1,46,99,155,254,53,147,175,39,6,3,91,198,152,166,196,11,210,156,149,170,63,97,195,178,27,165,42,166,252,224,67,104,175,251,243,113,162,196,108,76,202,151,32,83,169,250,86,252,224,54,151,67,187,75,113,105,38,245,81,72,29,63,110,229,103,73,156,4,112,121,254,163,171,230,242,35,151,158,77,136,233,28,18,249,193,228,146,119,177,52,198,246,144,148,107,86,254,67,110,252,222,97,146,239,94,76,38,231,80,223,0,57,213,126,30,182,214,71,123,27,152,237,46,239,184,222,22,223,7,229,147,100,34,199,103,254,138,116,111,102,134,111,146,31,119,194,228,148,65,69,187,33,139,135,15,151,81,61,195,26,183,230,7,235,141,30,150,160,77,57,107,207,69,201,204,187,219,173,12,76,30,72,174,61,211,166,186,214,87,141,10,29,6,164,109,114,59,194,161,127,74,221,147,48,225,115,142,117,19,124,211,107,93,190,19,25,172,35,177,155,135,228,72,22,229,170,1,27,222,142,237,208,255,118,81,238,75,215,161,182,181};
static const uint8_t __attribute__((aligned(128))) pk_751_f[256] = {5,0,5,0,9,0,5,0,3,0,7,0,1,0,3,0,11,0,1,0,11,0,1,0,7,0,9,0,5,0,11,0,1,0,11,0,1,0,3,0,7,0,3,0,13,0,1,0,15,0,13,0,7,0,15,0,3,0,15,0,9,0,5,0,3,0,5,0,7,0,3,0,11,0,3,0,9,0,1,0,11,0,7,0,1,0,13,0,9,0,15,0,7,0,5,0,3,0,11,0,15,0,5,0,3,0,5,0,1,0,9,0,15,0,13,0,1,0,7,0,3,0,11,0,9,0,1,0,9,0,7,0,1,0,9,0,11,0,9,0,3,0,13,0,7,0,3,0,5,0,1,0,3,0,1,0,7,0,15,0,13,0,1,0,11,0,1,0,7,0,5,0,1,0,15,0,9,0,3,0,5,0,5,0,1,0,7,0,5,0,11,0,3,0,7,0,9,0,1,0,11,0,11,0,7,0,15,0,7,0,11,0,5,0,1,0,5,0,3,0,13,0,1,0,5,0,1,0,3,0,7,0,3,0,9,0,5,0,5,0,3,0,15,0,1,0,9,0,13,0,1,0,3,0,7,0};
static const uint8_t __attribute__((aligned(128))) iq4nl_lut[128] = {
    0x81,0,0x98,0,0xAD,0,0xBF,0,0xCF,0,0xDD,0,0xEA,0,0xF6,0,
    0x01,0,0x0D,0,0x19,0,0x26,0,0x35,0,0x45,0,0x59,0,0x71,0
};

static const uint8_t __attribute__((aligned(128))) iq3_s_lut[128] = {
    0x01,0,0x03,0,0x05,0,0x07,0,0x09,0,0x0B,0,0x0D,0,0x0F,0,
    0xFF,0,0xFD,0,0xFB,0,0xF9,0,0xF7,0,0xF5,0,0xF3,0,0xF1,0
};

/* 745: signed values of codes 0..5. 757: label -> four 2-bit magnitude codes, bit 6 of a label = odd number of middle
 * values (even labels in even bytes); then the magnitudes. Made with itertools.product(range(3), repeat=4), even ones first. */
static const uint8_t __attribute__((aligned(128))) pk_iq2[128] = { PKT(213,231,248,8,25,43,0,0),PKT(0,0,0,0,0,0,0,0),PKT(0,0,0,0,0,0,0,0),PKT(0,0,0,0,0,0,0,0) };
static const uint8_t __attribute__((aligned(128))) pk_mag2[128] = { PKT(8,25,43,0,8,25,43,0),PKT(8,25,43,0,8,25,43,0),PKT(8,25,43,0,8,25,43,0),PKT(8,25,43,0,8,25,43,0) };
static const uint8_t __attribute__((aligned(128))) pk_757_t[128] = {0,64,128,16,80,144,32,96,160,4,68,132,20,84,148,36,100,164,8,72,136,24,88,152,40,104,168,1,65,129,17,81,145,33,97,161,5,69,133,21,85,149,37,101,165,9,73,137,25,89,153,41,105,169,2,66,130,18,82,146,34,98,162,6,70,134,22,86,150,38,102,166,10,74,138,26,90,154,42,106,170,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};

#define DMA_US 20000000ull
#define B(x)      Q6_Vb_vsplat_R(x)
#define AND(a, b) Q6_V_vand_VV(a, b)
#define OR(a, b)  Q6_V_vor_VV(a, b)
#define SHR(x, n) Q6_Vub_vlsr_VubR((x), (n))
#define LUT(x, t) Q6_Vb_vlut32_VbVbR_nomatch((x), (t), 0)
#define INL static inline __attribute__((always_inline))

#define DENSE(m) ((m) == 763u || (m) == 764u) /* IQ2_XS and IQ2_S at the size they have in the file: grid number and signs as they are, see pk_dense */
/* weight vectors per tile, scale vectors per block, input-sum vectors per block */
INL uint32_t wv_of(uint32_t m) { return m == 756u ? 6u : m == 752u ? 5u : m == 748u ? 4u : (m == 757u || DENSE(m)) ? 2u : 3u; }
INL uint32_t sv_of(uint32_t m) { return (m == 740u || m == 752u || m == 756u) ? 4u : (m == 745u || m == 757u || DENSE(m)) ? 2u : 1u; }
INL uint32_t bv_of(uint32_t m) { return 8u * wv_of(m) + (m == 751u ? 4u : m == 757u ? 5u : m == 764u ? 2u : 0u); }
#ifdef SC3_ALL_FORMATS
INL uint32_t xv_of(uint32_t m) { return m == 740u ? 16u : m == 752u ? 6u : m == 741u ? 12u : m == 742u ? 14u : m == 743u ? 40u : (m == 733u || m == 707u || m == 754u || m == 755u) ? 8u : (m == 700u || m == 719u) ? 64u : 0u; }
#else
INL uint32_t xv_of(uint32_t m) { return (m == 740u || m == 733u) ? 8u : m == 752u ? 4u : 0u; }
#endif
/* inputs rounded with one scale per 32 columns, as the format's own blocks are; the others use one per 256 */
#ifdef SC3_ALL_FORMATS
INL int act_s32(uint32_t m) { return m == 646u || m == 649u || m == 740u || m == 748u || m == 750u || m == 751u || m == 752u || m == 756u || m == 733u || m == 753u || m == 628u || m == 647u || m == 650u || m == 684u || m == 685u || m == 754u || m == 755u || (m >= 741u && m <= 743u) || (m >= 745u && m <= 747u) || m == 757u || m == 765u || DENSE(m); }
#else
#define act_s32(m) ((m) == 753u)
#endif
/* a block's input: 64 splats, the sums, then the scale (act_s32: one per tile) */
#ifdef SC3_ALL_FORMATS
#define ACT_MIN(m) ((m) == 733u || ACT_DIG(m)) /* sums already scaled: sum * scale as integers, then their common factor */
#define ACT_DIG(m) ((m) == 752u || ((m) >= 741u && (m) <= 743u)) /* those integers as three digits, 128 * (128 * h + m) + l */
#else
#define ACT_MIN(m) 0
#define ACT_DIG(m) 0
#endif
#if defined SC3_QK_SCALAR && defined SC3_ALL_FORMATS && !defined SC3_QK_SWITCH /* with the switch both inputs take the room of the larger one */
#define AV_740(m) (m) == 740u ? 26u : /* sc3_qk_scalar.inc */
#else
#define AV_740(m)
#endif
#ifdef SC3_IQ3_SCALAR
uint32_t sc3_qk_iq3s;
#endif
#ifdef SC3_QK_SWITCH
uint32_t sc3_qk_off;
#endif
INL uint32_t av_of(uint32_t m) { return AV_740(m) 64u + xv_of(m) + (act_s32(m) ? 8u : 1u) + (ACT_MIN(m) ? 1u : 0u); }

#ifdef SC3_ALL_FORMATS
/* IQ2_XS is stored exactly like IQ2_S; input order and sums each format expects */
INL uint32_t canon(uint32_t m) { return m == 744u ? 745u : (m == 758u || DENSE(m) || m == 766u || m == 767u || m == 769u) ? 757u : m == 761u ? 750u : m == 762u ? 751u : m == 768u ? 765u : m; } /* 761, 762, 768: only the input is shared; strips and tiles look at the mode first */
INL int act_fp16(uint32_t m) { return m == 700u || m == 719u; }
INL int act_ord740(uint32_t m) { return m == 740u || m == 745u || m == 752u || m == 753u || (m >= 741u && m <= 743u) || m == 746u; }
INL int act_plain_sums(uint32_t m) { return m == 733u || m == 707u || m == 754u || m == 755u; }
INL uint32_t sum_len(uint32_t m) { return m == 743u ? 8u : (m == 740u || m == 741u) ? 16u : 32u; }
#else
#define canon(m) (m)
#define act_ord740(m) ((m) == 740u || (m) == 745u || (m) == 752u || (m) == 753u)
#define act_plain_sums(m) ((m) == 733u)
#define sum_len(m) ((m) == 740u ? 16u : 32u)
#endif
uint32_t sc3_qk_tile_bytes(uint32_t mode) {
    switch (mode) {
#ifdef SC3_ALL_FORMATS
    case 628u: return 576u;  case 647u: return 576u;  case 650u: return 704u;
    case 684u: return 576u;  case 685u: return 640u;  case 687u: return 256u;
    case 688u: return 192u;  case 700u: return 2048u; case 707u: return 288u;
    case 719u: return 1024u; case 741u: return 336u;  case 742u: return 280u;
    case 743u: return 312u;  case 744u: return 424u;  case 746u: return 408u;
    case 747u: return 280u;  case 754u: return 640u;  case 755u: return 768u;
    case 758u: return 376u;  case 763u: return 296u;  case 764u: return 328u;
#if (__HVX_ARCH__ >= 79 || defined SC3_LOOPS73) /* their loops are scheduled by hand for two shifts a packet; v73 has them split (SC3_LOOPS73) */
    case 761u: return 408u;  case 762u: return 472u;  case 765u: return 280u;
    case 766u: return 296u;  case 767u: return 328u;  case 768u: return 264u;
    case 769u: return 360u;
#endif
#endif
    case 646u: return 552u;  case 649u: return 536u;  case 740u: return 456u;
    case 748u: return 536u;  case 750u: return 408u;  case 751u: return 472u;
    case 752u: return 720u;  case 753u: return 1088u; case 756u: return 840u;
    case 733u: return 592u;  case 745u: return 424u;  case 757u: return 376u;
    case 701u: return 2048u; case 702u: return 4096u;
    default: return 0u;
    }
}
#define AV_OK(m, x, s) _Static_assert(64u + (x) + (s) <= SC3_QK_AV_MAX, "SC3_QK_AV_MAX too small for " #m)
#ifdef SC3_ALL_FORMATS
AV_OK(743, 40u, 9u);
#endif
AV_OK(740, 8u, 1u); AV_OK(733, 8u, 1u); AV_OK(752, 4u, 1u); AV_OK(753, 0u, 8u);
_Static_assert(SC3_QK_NT * SC3_QK_SLOT_T <= SC3_QK_ACT_OFF && SC3_QK_ACT_OFF + SC3_QK_KMAX * 128u <= SC3_QK_VTCM && SC3_QK_KMAX / 256u * SC3_QK_AV_MAX * 128u <= SC3_QK_VTCM - SC3_QK_ACT_OFF, "multiply map overlaps");
#ifdef SC3_ALL_FORMATS
struct sc3_qk_map sc3_qk_map_of(uint32_t mode, uint32_t K) {
    struct sc3_qk_map m = { SC3_QK_ACT_OFF, SC3_QK_SLOT_T, SC3_QK_VTCM };
    const uint64_t act = sc3_qk_act_bytes(mode, K);
    uint64_t strip = (uint64_t)(K / 32u) * sc3_qk_tile_bytes(mode); /* the shipped kernels move wide strips in 128 KiB parts */
    if ((mode == 701u || mode == 702u) && strip > 0x20000u) strip = 0x20000u;
    strip = (strip + 0x3FFFu) & ~0x3FFFull;
    if (act <= SC3_QK_VTCM - SC3_QK_ACT_OFF && 2u * strip <= SC3_QK_SLOT_T) return m;
    m.need = 0x700000u;
    if (act > 0x200000u) { m.need = 0; return m; }
    m.act_off = (uint32_t)((m.need - act) & ~0x3FFFull); m.slot_t = (m.act_off / SC3_QK_NT) & ~0x3FFFu;
    if (((mode == 701u || mode == 702u) ? 2u * strip : strip) > m.slot_t) m.need = 0;
    return m;
}
#endif
uint32_t sc3_qk_act_bytes(uint32_t mode, uint32_t K) {
    return (mode == 701u || mode == 702u) ? K * 128u : K / 256u * av_of(canon(mode)) * 128u;
}

/* ---- input staging ---- */
INL HVX_Vector vsf(float f) { int32_t b; memcpy(&b, &f, 4); return Q6_V_vsplat_R(b); }
INL uint32_t amax_bits(const HVX_Vector *x, uint32_t n) {
    const HVX_Vector mask = Q6_V_vsplat_R(0x7fffffff);
    HVX_Vector a = Q6_V_vzero();
    uint32_t t[32] __attribute__((aligned(128)));
    for (uint32_t i = 0; i < n; i++) a = Q6_Vw_vmax_VwVw(a, AND(x[i], mask));
    for (int s = 64; s >= 4; s >>= 1) a = Q6_Vw_vmax_VwVw(a, Q6_V_vror_VR(a, s));
    *(HVX_Vector *)t = a;
    return t[0];
}
/* round half away from zero; |v| <= 127 after the scale */
INL HVX_Vector quant(HVX_Vector x, HVX_Vector is) {
    const HVX_Vector sign = Q6_V_vsplat_R((int32_t)0x80000000), half = Q6_V_vsplat_R(0x3F000000);
    HVX_Vector p = Q6_Vsf_vmpy_VsfVsf(x, is);
    p = Q6_Vsf_vadd_VsfVsf(p, OR(half, AND(p, sign)));
    return Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(Q6_Vw_equals_Vsf(p), Q6_V_vsplat_R(127)), Q6_V_vsplat_R(-127));
}
/* 0 or -55; *is = 0 stages zeros */
INL int scale_of(uint32_t bits, float *is, float *s) {
    float a; memcpy(&a, &bits, 4);
    if (bits >= 0x7F800000u) return -55;
    if (a < 1e-30f) { *is = *s = 0.0f; return 0; }
    *is = 127.0f / a; *s = a / 127.0f;
    return 0;
}

#ifdef SC3_ALL_FORMATS
static int fk_act_float(const float *x, uint8_t *act, uint32_t b0, uint32_t b1);
#ifdef SC3_QK_SCALAR
static int sca_act(const float *x, uint8_t *act, uint32_t b0, uint32_t b1);
#endif
#endif
#if defined SC3_QK_ACT_FAST && defined SC3_ALL_FORMATS
#include "sc3_qk_act_fast.inc"
#endif
int sc3_qk_act(uint32_t mode, const float *x, uint8_t *act, uint32_t b0, uint32_t b1) { SC3_V73_PAD(32) /* with the fast options a long loop ends on a line without it (sim-test/loop-starts.py, 2026-12-29) */
#if defined SC3_ALIGN128 && __HEXAGON_ARCH__ >= 81
    __asm__ __volatile__(".rept 16\n{ nop }\n.endr"); /* 64 bytes: since canon() knows 769 a long loop ends on a line without them, with 32 another one (sim-test/loop-starts.py, 2026-12-28) */
#endif
    mode = canon(mode);
#ifdef SC3_ALL_FORMATS
    if (act_fp16(mode)) return fk_act_float(x, act, b0, b1);
#ifdef SC3_QK_SCALAR
    if (mode == 740u && SC3_QK_ON(SC3_QK_P_SCALAR)) return sca_act(x, act, b0, b1);
#endif
#ifdef SC3_QK_ACT_FAST
    if (act_fast_ok(mode) && SC3_QK_ON(SC3_QK_P_ACT)) return act_fast(mode, x, act, b0, b1);
#endif
#endif
    if (mode == 701u || mode == 702u) {
        for (uint32_t b = b0; b < b1; b++) {
            const HVX_Vector *xv = (const HVX_Vector *)(x + b * 256u);
            const int32_t *xi = (const int32_t *)(x + b * 256u);
            HVX_Vector *o = (HVX_Vector *)(act + (uint64_t)b * 32768u);
            if (amax_bits(xv, 8u) >= 0x7F800000u) return -55;
            for (uint32_t i = 0; i < 256u; i++) o[i] = Q6_V_vsplat_R(xi[i]);
        }
        return 0;
    }
    const uint32_t av = av_of(mode), nx = xv_of(mode);
    for (uint32_t b = b0; b < b1; b++) {
        const HVX_Vector *xv = (const HVX_Vector *)(x + b * 256u);
        HVX_Vector *o = (HVX_Vector *)act + (uint64_t)b * av, *sc = o + 64u + nx;
        int8_t q[256] __attribute__((aligned(128)));
        HVX_Vector w[8];
        float is, s;
        if (act_s32(mode)) {
            for (uint32_t t = 0; t < 8u; t++) {
                if (scale_of(amax_bits(xv + t, 1u), &is, &s)) return -55;
                w[t] = quant(xv[t], vsf(is));
                sc[t] = vsf(s);
            }
        } else {
            if (scale_of(amax_bits(xv, 8u), &is, &s)) return -55;
            const HVX_Vector isv = vsf(is);
            for (uint32_t t = 0; t < 8u; t++) w[t] = quant(xv[t], isv);
            sc[0] = vsf(s);
        }
        for (uint32_t i = 0; i < 2u; i++) {
            const HVX_Vector *p = w + 4u * i;
            ((HVX_Vector *)q)[i] = Q6_Vb_vpack_VhVh_sat(Q6_Vh_vpack_VwVw_sat(p[3], p[2]), Q6_Vh_vpack_VwVw_sat(p[1], p[0]));
        }
        const int32_t *qw = (const int32_t *)q;
        if (mode == 750u || mode == 751u || mode == 757u) { /* vector k = columns 16*(k/4) + k%4 + {0, 4, 8, 12} */
            for (uint32_t t = 0; t < 8u; t++)
                for (uint32_t k = 0; k < 8u; k++) {
                    const uint8_t *p = (const uint8_t *)q + 32u * t + (k >> 2) * 16u + (k & 3u);
                    o[8u * t + k] = Q6_V_vsplat_R((int32_t)((uint32_t)p[0] | (uint32_t)p[4] << 8 | (uint32_t)p[8] << 16 | (uint32_t)p[12] << 24));
                }
        }
#ifdef SC3_ALL_FORMATS
        else if (mode == 747u || mode == 765u) { /* vector j = columns j, 8 + j, 16 + j, 24 + j; 765: j, 16 + j, 8 + j, 24 + j */
            const uint32_t o1 = mode == 765u ? 16u : 8u, o2 = 24u - o1;
            for (uint32_t t = 0; t < 8u; t++)
                for (uint32_t k = 0; k < 8u; k++) {
                    const uint8_t *p = (const uint8_t *)q + 32u * t + k;
                    o[8u * t + k] = Q6_V_vsplat_R((int32_t)((uint32_t)p[0] | (uint32_t)p[o1] << 8 | (uint32_t)p[o2] << 16 | (uint32_t)p[24] << 24));
                }
        }
#endif
        else if (act_ord740(mode)) { /* vector k = columns 16*(k%2) + 4*(k/2) + 0..3 */
            for (uint32_t t = 0; t < 8u; t++)
                for (uint32_t k = 0; k < 8u; k++) o[8u * t + k] = Q6_V_vsplat_R(qw[8u * t + ((k & 1u) << 2) + (k >> 1)]);
        } else { /* vector k = columns 4*k + 0..3 */
            for (uint32_t k = 0; k < 64u; k++) o[k] = Q6_V_vsplat_R(qw[k]);
        }
#ifdef SC3_ALL_FORMATS
        if (mode == 740u) { /* what each half tile's sum starts from: -4 and -32 times its inputs, as the codes are 4 too high and the second half counts 8 times */
            for (uint32_t k = 0; k < 16u; k++) { int32_t a = 0; for (uint32_t i = 0; i < 16u; i++) a += q[16u * k + i]; o[64u + k] = Q6_V_vsplat_R(a * ((k & 1u) ? -32 : -4)); }
        } else if (ACT_DIG(mode)) { /* sums of 32 (752, 742), 16 (741) or 8 (743) inputs times their scale, up to 2^20 (752) or 2000000 (the top digit still fits) of one common factor, in scale-slot order */
            static const uint8_t slot[4] = { 0, 2, 1, 3 };
            const uint32_t len = sum_len(mode), nv = 64u / len;
            const float full = mode == 752u ? 1048576.0f : 2000000.0f;
            float p[32], top = 0.0f; const float *sf = (const float *)sc;
            for (uint32_t k = 0; k < 4u * nv; k++) { /* 743: the first 8 columns of every 16, then the second 8 */
                const uint32_t c = mode == 743u ? 16u * (k & 15u) + 8u * (k >> 4) : len * k;
                int32_t a = 0; for (uint32_t i = 0; i < len; i++) a += q[c + i];
                p[k] = (float)a * sf[c & ~31u]; const float m = p[k] < 0.0f ? -p[k] : p[k]; if (m > top) top = m;
            }
            const float f = top < 1e-30f ? 0.0f : full / top;
            for (uint32_t v = 0; v < nv; v++) {
                uint32_t d[3] = { 0, 0, 0 };
                for (uint32_t y = 0; y < 4u; y++) {
                    const float g = p[4u * v + slot[y]] * f; const int32_t x = (int32_t)(g < 0.0f ? g - 0.5f : g + 0.5f), h1 = (x + 64) >> 7, h2 = (h1 + 64) >> 7;
                    d[0] |= (uint32_t)(uint8_t)h2 << (8u * y); d[1] |= (uint32_t)(uint8_t)(h1 - 128 * h2) << (8u * y); d[2] |= (uint32_t)(uint8_t)(x - 128 * h1) << (8u * y);
                }
                for (uint32_t k = 0; k < 3u; k++) o[64u + 3u * v + k] = Q6_V_vsplat_R((int32_t)d[k]);
            }
            sc[8] = vsf(top / (mode == 752u ? full : mode == 741u ? full * 0.25f : full * 2.0f)); /* 741: the codes' part is 4 times too large, 742 and 743: half */
            /* what 742's tile and 743's half tile sums start from: minus their inputs, in the sums' own units */
            if (mode == 742u) for (uint32_t t = 0; t < 8u; t++) { int32_t a = 0; for (uint32_t i = 0; i < 32u; i++) a += q[32u * t + i]; o[70u + t] = Q6_V_vsplat_R(-a); }
            if (mode == 743u) for (uint32_t k = 0; k < 16u; k++) { int32_t a = 0; for (uint32_t i = 0; i < 16u; i++) a += q[16u * k + i]; o[88u + k] = Q6_V_vsplat_R((k & 1u) ? -4 * a : -a); }
        } else if (ACT_MIN(mode)) { /* the sums times their scales, as integers up to 2^21 of one common factor: the minimums' share stays integer */
            float p[8], top = 0.0f; const float *sf = (const float *)sc;
            for (uint32_t t = 0; t < 8u; t++) { int32_t a = 0; for (uint32_t i = 0; i < 32u; i++) a += q[32u * t + i]; p[t] = (float)a * sf[32u * t]; const float m = p[t] < 0.0f ? -p[t] : p[t]; if (m > top) top = m; }
            const float f = top < 1e-30f ? 0.0f : 2097152.0f / top;
            for (uint32_t t = 0; t < 8u; t++) { const float v = p[t] * f; o[64u + t] = Q6_V_vsplat_R((int32_t)(v < 0.0f ? v - 0.5f : v + 0.5f)); }
            sc[8] = vsf(top / 2097152.0f);
        } else
#endif
        if (act_plain_sums(mode)) { /* plain sums, one per tile */
            for (uint32_t t = 0; t < 8u; t++) { int32_t a = 0; for (uint32_t i = 0; i < 32u; i++) a += q[32u * t + i]; o[64u + t] = Q6_V_vsplat_R(a); }
        } else if (nx) { /* sums of 16 (740) or 32 (752) inputs as 64*h + l, in scale-slot order {0,2,1,3} */
            const uint32_t len = sum_len(mode);
            static const uint8_t slot[4] = { 0, 2, 1, 3 };
            for (uint32_t v = 0; v < nx / 2u; v++) {
                uint32_t hv = 0, lv = 0;
                for (uint32_t y = 0; y < 4u; y++) {
                    const int8_t *p = q + (4u * v + slot[y]) * len;
                    int32_t t = 0;
                    for (uint32_t i = 0; i < len; i++) t += p[i];
                    const int32_t h = (t + 32) >> 6;
                    hv |= (uint32_t)(uint8_t)h << (8u * y);
                    lv |= (uint32_t)(uint8_t)(t - 64 * h) << (8u * y);
                }
                o[64u + 2u * v] = Q6_V_vsplat_R((int32_t)hv);
                o[65u + 2u * v] = Q6_V_vsplat_R((int32_t)lv);
            }
        }
    }
    return 0;
}

/* ---- strips ---- */
INL HVX_Vector hl(HVX_Vector h, HVX_Vector l) { return Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(h, 6), l); }
/* 32 fp16 scales (lower 64 bytes, halves interleaved) to sf */
INL HVX_Vector fp16_sf(HVX_Vector raw, HVX_Vector lo16) {
    HVX_VectorPair p = Q6_Wsf_vcvt_Vhf(raw);
    return OR(AND(Q6_V_lo_W(p), lo16), Q6_V_vror_VR(AND(Q6_V_hi_W(p), lo16), 64));
}
#define MAC(s, w, a) Q6_Vw_vrmpyacc_VwVbVb(s, w, a)
#define MACU(s, w, a) Q6_Vw_vrmpyacc_VwVubVb(s, w, a)
/* s * f for scales held in the even or odd halfwords of f */
#define MULE(i, s, f) Q6_Vw_vmpyieacc_VwVwVh(i, s, f)
#define MULO(i, s, f) Q6_Vw_vadd_VwVw(i, Q6_Vw_vmpyio_VwVh(s, f))

/* eight nibble-coded groups of one tile through a 16-entry table */
INL HVX_Vector nib_tile(const HVX_Vector *w, const HVX_Vector *a, HVX_Vector lut) {
    const HVX_Vector m4 = B(0x0F);
    HVX_Vector s0 = Q6_V_vzero(), s1 = s0;
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        s0 = MAC(s0, Q6_Vb_vlut32_VbVbI(AND(w[j], m4), lut, 0), a[2 * j]);
        s1 = MAC(s1, Q6_Vb_vlut32_VbVbI(SHR(w[j], 4), lut, 0), a[2 * j + 1]);
    }
    return Q6_Vw_vadd_VwVw(s0, s1);
}

#ifdef SC3_ALL_FORMATS
#define PK_S32(m) act_s32(m)
#else
#define PK_S32(m) 0
#endif
INL HVX_Vector lut256(HVX_Vector i, HVX_Vector a, HVX_Vector b) {
    HVX_Vector r = Q6_Vb_vlut32_VbVbI(i, a, 0);
    r = Q6_Vb_vlut32or_VbVbVbI(r, i, a, 1); r = Q6_Vb_vlut32or_VbVbVbI(r, i, a, 2); r = Q6_Vb_vlut32or_VbVbVbI(r, i, a, 3);
    r = Q6_Vb_vlut32or_VbVbVbI(r, i, b, 4); r = Q6_Vb_vlut32or_VbVbVbI(r, i, b, 5); r = Q6_Vb_vlut32or_VbVbVbI(r, i, b, 6);
    return Q6_Vb_vlut32or_VbVbVbI(r, i, b, 7);
}
#ifdef SC3_ALL_FORMATS
/* 763 (IQ2_XS), 764 (IQ2_S): lane j of a tile holds the four groups of 8 columns of row j in the bytes 0, 2, 1, 3. w[0]: the low 8 bits of the grid number. w[1]: the signs, position 0 lowest; for 763
 * bit 7 is bit 8 of the number instead, and the last sign makes the count of minuses even. ex, for 764: bits 8 and 9 of the number at 2 * (t % 4), one vector for four tiles.
 * g[c], sn[c]: for the columns 16c + 4h + k (h = byte) the magnitude code at bits 2k and the sign at bit k, the order of 757. */
#include "sc3_iq2_dense.inc"
INL void pk_dense(const uint32_t m, const HVX_Vector *w, HVX_Vector ex, const int t, HVX_Vector *g, HVX_Vector *sn) {
    const HVX_Vector *T = (const HVX_Vector *)(m == 763u ? pk_763_t : pk_764_t), i = w[0], m4 = B(0x0F); HVX_Vector lh[2], sg = w[1];
    if (m == 763u) {
        const HVX_VectorPred hi = Q6_Q_vand_VR(sg, (int32_t)0x80808080u);
        #pragma unroll
        for (int k = 0; k < 2; k++) lh[k] = Q6_V_vmux_QVV(hi, lut256(i, T[4 * k + 2], T[4 * k + 3]), lut256(i, T[4 * k], T[4 * k + 1]));
        sg = AND(sg, B(0x7F)); HVX_Vector p = Q6_V_vxor_VV(sg, SHR(sg, 4)); p = Q6_V_vxor_VV(p, SHR(p, 2)); p = Q6_V_vxor_VV(p, SHR(p, 1)); sg = OR(sg, Q6_Vh_vasl_VhR(AND(p, B(1)), 7));
    } else {
        const HVX_VectorPred q8 = Q6_Q_vand_VR(ex, (int32_t)(0x01010101u << (2 * (t & 3)))), q9 = Q6_Q_vand_VR(ex, (int32_t)(0x02020202u << (2 * (t & 3))));
        #pragma unroll
        for (int k = 0; k < 2; k++) lh[k] = Q6_V_vmux_QVV(q9, Q6_V_vmux_QVV(q8, lut256(i, T[8 * k + 6], T[8 * k + 7]), lut256(i, T[8 * k + 4], T[8 * k + 5])), Q6_V_vmux_QVV(q8, lut256(i, T[8 * k + 2], T[8 * k + 3]), lut256(i, T[8 * k], T[8 * k + 1])));
    }
    const HVX_Vector sl = AND(sg, m4), sh = SHR(sg, 4);
    g[0] = Q6_Vb_vshuffe_VbVb(lh[1], lh[0]); g[1] = Q6_Vb_vshuffo_VbVb(lh[1], lh[0]); sn[0] = Q6_Vb_vshuffe_VbVb(sh, sl); sn[1] = Q6_Vb_vshuffo_VbVb(sh, sl);
}
#endif
/* PK_S32: the float sum instead, inputs scaled per tile, and for 752 the sum of the offsets.
 * Exact integer sum of weight * scale * input over one 256-column block of a
 * pk mode; 752 also returns the sum of its mins. Layout: pk_pack_host. */
INL HVX_Vector pk_block(const uint32_t m, const HVX_Vector *W, const HVX_Vector *S, const HVX_Vector *A,
                        HVX_Vector vt, HVX_Vector vt2, HVX_Vector t0a, HVX_Vector t0b, HVX_Vector *msum) {
    const HVX_Vector zero = Q6_V_vzero(), lowb = Q6_Vh_vsplat_R(0x00FF);
    const HVX_Vector *X = A + 64;
    HVX_Vector F[8], i0 = zero, i1 = zero, mh = zero, ml = zero, mm = zero, fs = zero;
    if (m == 740u) {
        #pragma unroll
        for (int v = 0; v < 4; v++) {
            F[2 * v] = Q6_Vh_vasr_VhR(Q6_Vh_vasl_VhR(S[v], 8), 8); F[2 * v + 1] = Q6_Vh_vasr_VhR(S[v], 8);
            if (!PK_S32(m)) { mh = MAC(mh, S[v], X[2 * v]); ml = MAC(ml, S[v], X[2 * v + 1]); }
        }
    } else if (m == 756u) {
        #pragma unroll
        for (int v = 0; v < 4; v++) { F[2 * v] = Q6_Vh_vasr_VhR(Q6_Vh_vasl_VhR(S[v], 8), 8); F[2 * v + 1] = Q6_Vh_vasr_VhR(S[v], 8); }
    } else if (m == 752u) {
        #pragma unroll
        for (int v = 0; v < 2; v++) {
            F[2 * v] = AND(S[v], lowb); F[2 * v + 1] = Q6_Vuh_vlsr_VuhR(S[v], 8);
            if (ACT_DIG(m)) { mh = MAC(mh, S[2 + v], X[3 * v]); mm = MAC(mm, S[2 + v], X[3 * v + 1]); ml = MAC(ml, S[2 + v], X[3 * v + 2]); }
            else { mh = MAC(mh, S[2 + v], X[2 * v]); ml = MAC(ml, S[2 + v], X[2 * v + 1]); }
        }
    } else { /* nibble n of a scale vector -> 2n + 1 */
        const HVX_Vector one = B(1);
        #pragma unroll
        for (int v = 0; v < (int)sv_of(m); v++) {
        HVX_Vector L = OR(Q6_Vb_vadd_VbVb(AND(S[v], B(0x0F)), AND(S[v], B(0x0F))), one), t = SHR(S[v], 4), H = OR(Q6_Vb_vadd_VbVb(t, t), one);
        F[4 * v] = AND(L, lowb); F[4 * v + 1] = Q6_Vuh_vlsr_VuhR(L, 8); F[4 * v + 2] = AND(H, lowb); F[4 * v + 3] = Q6_Vuh_vlsr_VuhR(H, 8);
        }
    }
    #pragma unroll
    for (int t = 0; t < 8; t++) {
        const HVX_Vector *w = W + t * (int)wv_of(m), *a = A + t * 8;
        HVX_Vector s0, s1;
        if (m == 740u) { /* 3-bit codes; the odd fields stay shifted: s1 is 8x */
            HVX_Vector p = w[0], q = w[1], r = w[2], lo = B(0x07), hi = B(0x38);
            HVX_Vector D = OR(OR(SHR(p, 6), AND(SHR(q, 4), B(0x0C))), AND(SHR(r, 2), B(0x30)));
            if (PK_S32(m)) { s0 = MACU(X[2 * t], AND(p, lo), a[0]); s1 = MACU(X[2 * t + 1], AND(p, hi), a[1]); }
            else { s0 = Q6_Vw_vrmpy_VubVb(AND(p, lo), a[0]); s1 = Q6_Vw_vrmpy_VubVb(AND(p, hi), a[1]); }
            s0 = MACU(s0, AND(q, lo), a[2]); s1 = MACU(s1, AND(q, hi), a[3]);
            s0 = MACU(s0, AND(r, lo), a[4]); s1 = MACU(s1, AND(r, hi), a[5]);
            s0 = MACU(s0, AND(D, lo), a[6]); s1 = MACU(s1, AND(D, hi), a[7]);
        } else if (m == 756u) { /* every byte is 4 * (code - 32) */
            const HVX_Vector top = B(0xFC), low = B(0x03);
#define THREE(x, y, z) OR(OR(Q6_Vh_vasl_VhR(AND(x, low), 2), Q6_Vh_vasl_VhR(AND(y, low), 4)), Q6_Vh_vasl_VhR(AND(z, low), 6))
            s0 = Q6_Vw_vrmpy_VbVb(AND(w[0], top), a[0]); s1 = Q6_Vw_vrmpy_VbVb(AND(w[4], top), a[4]);
            s0 = MAC(s0, AND(w[1], top), a[1]); s1 = MAC(s1, AND(w[5], top), a[5]);
            s0 = MAC(s0, AND(w[2], top), a[2]); s1 = MAC(s1, THREE(w[0], w[1], w[2]), a[6]);
            s0 = MAC(s0, AND(w[3], top), a[3]); s1 = MAC(s1, THREE(w[3], w[4], w[5]), a[7]);
#undef THREE
        } else if (m == 752u) { /* bit k of a plane byte is the fifth bit of column group k */
            const HVX_Vector pl = w[4], m4 = B(0x0F), b4 = B(0x10);
            s0 = zero; s1 = zero;
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                HVX_Vector q = (k & 1) ? SHR(w[k >> 1], 4) : AND(w[k >> 1], m4);
                q = OR(q, AND(k < 4 ? Q6_Vh_vasl_VhR(pl, 4 - k) : k == 4 ? pl : SHR(pl, k - 4), b4));
                if (k & 1) s1 = MAC(s1, q, a[k]); else s0 = MAC(s0, q, a[k]);
            }
        } else if (m == 745u || m == 746u) { /* 3-bit codes through a table */
            HVX_Vector p = w[0], q = w[1], r = w[2], m5 = B(0x07);
            HVX_Vector D = OR(OR(SHR(p, 6), AND(SHR(q, 4), B(0x0C))), AND(SHR(r, 2), B(0x30)));
#define V3(x) Q6_Vb_vlut32_VbVbI(AND(x, m5), vt, 0)
            s0 = Q6_Vw_vrmpy_VbVb(V3(p), a[0]); s1 = Q6_Vw_vrmpy_VbVb(V3(SHR(p, 3)), a[1]);
            s0 = MAC(s0, V3(q), a[2]); s1 = MAC(s1, V3(SHR(q, 3)), a[3]);
            s0 = MAC(s0, V3(r), a[4]); s1 = MAC(s1, V3(SHR(r, 3)), a[5]);
            s0 = MAC(s0, V3(D), a[6]); s1 = MAC(s1, V3(SHR(D, 3)), a[7]);
#undef V3
        } else if (m == 757u) { /* see the layout in sc3_quasar_kern.h */
            HVX_Vector sum[2] = { zero, zero }, g[2];
            const HVX_Vector x0 = AND(w[0], Q6_Vh_vsplat_R(0x3F7F)), x1 = AND(w[1], Q6_Vh_vsplat_R(0x7F3F));
            const HVX_Vector j0 = Q6_Vh_vaslacc_VhVhR(x0, AND(x0, Q6_Vh_vsplat_R(0x0040)), 8), j1 = OR(x1, Q6_Vuh_vlsr_VuhR(AND(x1, Q6_Vh_vsplat_R(0x4000)), 8));
            g[0] = OR(OR(Q6_Vb_vlut32_VbVbI(j0, t0a, 0), Q6_Vb_vlut32_VbVbI(j0, t0a, 1)), OR(Q6_Vb_vlut32_VbVbI(j0, t0a, 2), Q6_Vb_vlut32_VbVbI(j0, t0a, 3)));
            g[1] = OR(OR(Q6_Vb_vlut32_VbVbI(j1, t0a, 0), Q6_Vb_vlut32_VbVbI(j1, t0a, 1)), OR(Q6_Vb_vlut32_VbVbI(j1, t0a, 2), Q6_Vb_vlut32_VbVbI(j1, t0a, 3)));
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                #pragma unroll
                for (int c = 0; c < 2; c++) {
                    HVX_VectorPred neg;
                    if (k == 3) neg = Q6_Q_vand_VR(w[c], (int32_t)0x80808080u);
                    else {
                        const int b = 5 * t + (k == 2 ? 4 : 2 * c + k);
                        const uint32_t bit = 0x01010101u << (b & 7);
                        neg = Q6_Q_vand_VR(W[16 + (b >> 3)], (int32_t)(k == 2 ? bit & (c ? 0xFF00FF00u : 0x00FF00FFu) : bit));
                        if (k == 2) neg = Q6_Q_vandor_QVR(neg, w[c], c ? 0x00400040 : 0x40004000);
                    }
                    sum[c] = MAC(sum[c], LUT(k ? SHR(g[c], 2 * k) : g[c], vt), Q6_V_vmux_QVV(neg, Q6_Vb_vsub_VbVb(zero, a[4 * c + k]), a[4 * c + k]));
                }
            }
            s0 = sum[0]; s1 = sum[1];
#ifdef SC3_ALL_FORMATS
        } else if (DENSE(m)) {
            HVX_Vector sum[2] = { zero, zero }, g[2], sn[2]; pk_dense(m, w, W[16 + (t >> 2)], t, g, sn);
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                #pragma unroll
                for (int c = 0; c < 2; c++) sum[c] = MAC(sum[c], LUT(k ? SHR(g[c], 2 * k) : g[c], vt), Q6_V_vmux_QVV(Q6_Q_vand_VR(sn[c], (int32_t)(0x01010101u << k)), Q6_Vb_vsub_VbVb(zero, a[4 * c + k]), a[4 * c + k]));
            }
            s0 = sum[0]; s1 = sum[1];
#endif
        } else if (m == 748u) {
            s0 = zero; s1 = zero;
            #pragma unroll
            for (int j = 0; j < 4; j++) { s0 = MAC(s0, LUT(w[j], vt), a[2 * j]); s1 = MAC(s1, LUT(SHR(w[j], 4), vt), a[2 * j + 1]); }
        } else { /* 750, 751: relabelled grid index; vt, vt2 = magnitudes of positions 0,1 and 2,3 */
            const HVX_Vector f1 = Q6_V_vror_VR(vt, 64), f3 = Q6_V_vror_VR(vt2, 64), sg = w[2], m4 = B(0x0F), b4 = B(0x10);
            s0 = zero; s1 = zero;
            #pragma unroll
            for (int j = 0; j < 2; j++) {
                HVX_Vector l = w[j], g = lut256(l, t0a, t0b), x = AND(Q6_V_vxor_VV(g, l), B(0xCC));
                HVX_Vector p13 = Q6_V_vxor_VV(g, x), p02 = Q6_V_vxor_VV(l, x), p2 = SHR(p02, 4), p3 = SHR(p13, 4);
                if (m == 751u) { /* two high label bits: byte bits 4*(t&1) + 2*j and the next, one vector per 2 tiles */
                    const HVX_Vector h = W[24 + (t >> 1)]; const int sh = 4 * (t & 1) + 2 * j;
                    HVX_Vector b8 = AND(sh < 4 ? Q6_Vh_vasl_VhR(h, 4 - sh) : sh == 4 ? h : SHR(h, sh - 4), b4);
                    HVX_Vector b9 = AND(sh < 3 ? Q6_Vh_vasl_VhR(h, 3 - sh) : SHR(h, sh - 3), b4);
                    p02 = OR(AND(p02, m4), b8); p2 = OR(p2, b8); p13 = OR(AND(p13, m4), b9); p3 = OR(p3, b9);
                }
#define SGN(n) Q6_V_vmux_QVV(Q6_Q_vand_VR(sg, 0x01010101 << (4 * j + (n))), Q6_Vb_vsub_VbVb(zero, a[4 * j + (n)]), a[4 * j + (n)])
                s0 = MAC(s0, LUT(p02, vt), SGN(0)); s1 = MAC(s1, LUT(p13, f1), SGN(1));
                s0 = MAC(s0, LUT(p2, vt2), SGN(2)); s1 = MAC(s1, LUT(p3, f3), SGN(3));
#undef SGN
            }
        }
        if (PK_S32(m)) { /* one input scale per tile: added up as floats */
            HVX_Vector i;
            if (m == 740u || m == 756u || m == 745u || m == 757u || DENSE(m)) {
                if (m != 757u && !DENSE(m)) __asm__ __volatile__("" ::: "memory"); /* as below */
                i0 = MULE(zero, s0, F[t]); i1 = Q6_Vw_vmpyio_VwVh(s1, F[t]);
                i = m == 740u ? Q6_Vw_vaslacc_VwVwR(i1, i0, 3) : Q6_Vw_vadd_VwVw(i0, i1);
            } else {
                HVX_Vector s = Q6_Vw_vadd_VwVw(s0, s1);
                i = (t & 1) ? Q6_Vw_vmpyio_VwVh(s, F[t >> 1]) : MULE(zero, s, F[t >> 1]);
            }
            fs = Q6_Vsf_vadd_VsfVsf(fs, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(i), X[xv_of(m) + t]));
        } else if (m == 740u || m == 756u || m == 745u || m == 757u || DENSE(m)) {
            if (m != 757u && !DENSE(m)) __asm__ __volatile__("" ::: "memory"); /* keeps the scheduler inside one tile: fewer vector spills */
            i0 = MULE(i0, s0, F[t]); i1 = MULO(i1, s1, F[t]);
        } else {
            HVX_Vector s = Q6_Vw_vadd_VwVw(s0, s1);
            if (t & 1) i1 = MULO(i1, s, F[t >> 1]); else i0 = MULE(i0, s, F[t >> 1]);
        }
    }
    if (PK_S32(m)) {
        if (ACT_DIG(m)) *msum = Q6_Vw_vaslacc_VwVwR(ml, Q6_Vw_vaslacc_VwVwR(mm, mh, 7), 7);
        return fs;
    }
    if (m == 740u) return Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(i0, 3), i1), Q6_Vw_vasl_VwR(hl(mh, ml), 5));
    if (m == 752u) *msum = hl(mh, ml);
    return Q6_Vw_vadd_VwVw(i0, i1);
}

INL HVX_Vector strip_pk(const uint32_t m, const uint8_t *strip, const uint8_t *act, uint32_t nblk) {
    const HVX_Vector lo16 = Q6_V_vand_QR(Q6_Q_vsetq_R(64), -1);
    const uint8_t *f = m == 750u ? pk_750_f : m == 751u ? pk_751_f : (m == 745u || m == 746u) ? pk_iq2 : (m == 757u || DENSE(m)) ? pk_mag2 : pk_iq3xxs, *tb = m == 751u ? pk_751_t : m == 757u ? pk_757_t : pk_750_t;
    const HVX_Vector vt = ((const HVX_Vector *)f)[0], vt2 = (m == 750u || m == 751u) ? ((const HVX_Vector *)f)[1] : vt;
    const HVX_Vector t0a = ((const HVX_Vector *)tb)[0], t0b = m == 757u ? t0a : ((const HVX_Vector *)tb)[1];
    const HVX_Vector *W = (const HVX_Vector *)strip, *S = W + nblk * bv_of(m), *D = S + nblk * sv_of(m), *A = (const HVX_Vector *)act;
    HVX_Vector acc = Q6_V_vzero();
    for (uint32_t b = 0; b < nblk; b++) {
        HVX_Vector ms = acc, raw, c;
        const HVX_Vector is = pk_block(m, W, S, A, vt, vt2, t0a, t0b, &ms);
        if (PK_S32(m)) {
            const HVX_Vector *X = A + 64u + xv_of(m) + 8u;
            if (m == 752u) {
                raw = D[b];
                c = Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(is, fp16_sf(raw, lo16)), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(ms), X[0]), fp16_sf(Q6_V_vror_VR(raw, 64), lo16)));
            } else {
                raw = D[b >> 1]; if (b & 1u) raw = Q6_V_vror_VR(raw, 64);
                c = Q6_Vsf_vmpy_VsfVsf(is, fp16_sf(raw, lo16));
            }
            acc = Q6_Vsf_vadd_VsfVsf(acc, c);
            W += bv_of(m); S += sv_of(m); A += av_of(m);
            continue;
        }
        if (m == 752u) {
            raw = D[b];
            c = Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(is), fp16_sf(raw, lo16)),
                                   Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(ms), fp16_sf(Q6_V_vror_VR(raw, 64), lo16)));
        } else {
            raw = D[b >> 1]; if (b & 1u) raw = Q6_V_vror_VR(raw, 64);
            c = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(is), fp16_sf(raw, lo16));
        }
        acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vmpy_VsfVsf(c, A[64u + xv_of(m)]));
        W += bv_of(m); S += sv_of(m); A += av_of(m);
    }
    if (m == 751u || m == 752u) return acc;
    return Q6_Vsf_vmpy_VsfVsf(acc, Q6_V_vsplat_R((m == 740u || m == 745u || m == 746u || m == 757u || DENSE(m)) ? 0x3E000000 : 0x3E800000)); /* 1/8, 1/4 */
}
/* 646: [nibbles 512/tile][int8 scale - 32, 32/tile][fp16 d, 64/block]. 649: [nibbles][block: fp16 d 64, scale nibbles 4 x 32]. */
INL HVX_Vector strip_nib(const uint32_t m, const uint8_t *strip, const uint8_t *act, uint32_t nblk) {
    const HVX_Vector lo16 = Q6_V_vand_QR(Q6_Q_vsetq_R(64), -1), lut = *(const HVX_Vector *)(m == 646u ? iq4nl_lut : iq3_s_lut);
    const HVX_Vector *W = (const HVX_Vector *)strip, *A = (const HVX_Vector *)act;
    const uint8_t *sc = strip + nblk * 4096u, *d646 = sc + nblk * 256u;
    HVX_Vector acc = Q6_V_vzero();
    for (uint32_t b = 0; b < nblk; b++) {
        HVX_Vector i = Q6_V_vzero(), d, F[8];
        if (m == 646u) {
            #pragma unroll
            for (int v = 0; v < 2; v++) {
                HVX_VectorPair h = Q6_Wh_vunpack_Vb(((const HVX_Vector *)(sc + b * 256u))[v]);
                HVX_VectorPair l = Q6_Ww_vunpack_Vh(Q6_V_lo_W(h)), u = Q6_Ww_vunpack_Vh(Q6_V_hi_W(h));
                F[4 * v] = Q6_V_lo_W(l); F[4 * v + 1] = Q6_V_hi_W(l); F[4 * v + 2] = Q6_V_lo_W(u); F[4 * v + 3] = Q6_V_hi_W(u);
            }
            d = *(const HVX_UVector *)(d646 + b * 64u);
        } else {
            const HVX_Vector p = *(const HVX_UVector *)(sc + b * 192u + 64u);
            #pragma unroll
            for (int v = 0; v < 2; v++) {
                HVX_Vector n = v ? SHR(p, 4) : AND(p, B(0x0F));
                HVX_VectorPair h = Q6_Wh_vunpack_Vb(OR(Q6_Vb_vadd_VbVb(n, n), B(1)));
                HVX_VectorPair l = Q6_Ww_vunpack_Vh(Q6_V_lo_W(h)), u = Q6_Ww_vunpack_Vh(Q6_V_hi_W(h));
                F[v] = Q6_V_lo_W(l); F[2 + v] = Q6_V_hi_W(l); F[4 + v] = Q6_V_lo_W(u); F[6 + v] = Q6_V_hi_W(u);
            }
            d = *(const HVX_UVector *)(sc + b * 192u);
        }
#ifdef SC3_ALL_FORMATS /* one input scale per tile */
        HVX_Vector fs = Q6_V_vzero();
        #pragma unroll
        for (int t = 0; t < 8; t++) {
            const HVX_Vector n = nib_tile(W + 4 * t, A + 8 * t, lut), v = m == 649u ? Q6_Vw_vmpyie_VwVuh(n, F[t]) : MULE(i, n, F[t]); /* 649's scales are 1 to 31, 646's are signed */
            fs = Q6_Vsf_vadd_VsfVsf(fs, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v), A[64 + t]));
        }
        acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vmpy_VsfVsf(fs, fp16_sf(d, lo16)));
        W += 32; A += 72;
        continue;
#endif
        #pragma unroll
        for (int t = 0; t < 8; t++) i = MULE(i, nib_tile(W + 4 * t, A + 8 * t, lut), F[t]);
        acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(i), fp16_sf(d, lo16)), A[64]));
        W += 32; A += 65;
    }
    return acc;
}
/* 733: [nibbles 512/tile][per 2 tiles: scale 32, 32, min 32, 32 bytes][per block: fp16 d, min d interleaved, 128] */
INL HVX_Vector strip_733(const uint8_t *strip, const uint8_t *act, uint32_t nblk) {
    const HVX_Vector *W = (const HVX_Vector *)strip, *S = W + nblk * 32u, *D = S + nblk * 4u, *A = (const HVX_Vector *)act;
    const HVX_Vector m4 = B(0x0F);
    HVX_Vector acc = Q6_V_vzero();
    for (uint32_t b = 0; b < nblk; b++) {
        HVX_Vector is = Q6_V_vzero(), ms = is;
        #pragma unroll
        for (int t = 0; t < 8; t += 2) {
            const HVX_VectorPair h = Q6_Wuh_vunpack_Vub(S[t >> 1]), sc = Q6_Wuw_vunpack_Vuh(Q6_V_lo_W(h)), mn = Q6_Wuw_vunpack_Vuh(Q6_V_hi_W(h));
            #pragma unroll
            for (int u = 0; u < 2; u++) {
                const HVX_Vector *w = W + 4 * (t + u), *a = A + 8 * (t + u);
                HVX_Vector s0 = Q6_Vw_vrmpy_VubVb(AND(w[0], m4), a[0]), s1 = Q6_Vw_vrmpy_VubVb(SHR(w[0], 4), a[1]);
                s0 = MACU(s0, AND(w[1], m4), a[2]); s1 = MACU(s1, SHR(w[1], 4), a[3]);
                s0 = MACU(s0, AND(w[2], m4), a[4]); s1 = MACU(s1, SHR(w[2], 4), a[5]);
                s0 = MACU(s0, AND(w[3], m4), a[6]); s1 = MACU(s1, SHR(w[3], 4), a[7]);
                is = MULE(is, Q6_Vw_vadd_VwVw(s0, s1), u ? Q6_V_hi_W(sc) : Q6_V_lo_W(sc));
                ms = MULE(ms, A[64 + t + u], u ? Q6_V_hi_W(mn) : Q6_V_lo_W(mn));
            }
        }
        const HVX_VectorPair d = Q6_Wsf_vcvt_Vhf(D[b]);
        const HVX_Vector c = Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(is), Q6_V_lo_W(d)), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(ms), Q6_V_hi_W(d)));
        acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vmpy_VsfVsf(c, A[72]));
        W += 32; S += 4; A += 73;
    }
    return acc;
}
#ifdef SC3_ALL_FORMATS
/* the same layout, one input scale per tile: A = [64 splats][8 scaled sums][8 scales][the sums' factor] */
INL HVX_Vector strip_733s(const uint8_t *strip, const uint8_t *act, uint32_t nblk) {
    const HVX_Vector *W = (const HVX_Vector *)strip, *S = W + nblk * 32u, *D = S + nblk * 4u, *A = (const HVX_Vector *)act;
    const HVX_Vector m4 = B(0x0F);
    HVX_Vector acc = Q6_V_vzero();
    for (uint32_t b = 0; b < nblk; b++) {
        HVX_Vector ms = Q6_V_vzero(), c[8];
        #pragma unroll
        for (int t = 0; t < 8; t += 2) {
            const HVX_VectorPair h = Q6_Wuh_vunpack_Vub(S[t >> 1]), sc = Q6_Wuw_vunpack_Vuh(Q6_V_lo_W(h)), mn = Q6_Wuw_vunpack_Vuh(Q6_V_hi_W(h));
            #pragma unroll
            for (int u = 0; u < 2; u++) {
                const HVX_Vector *w = W + 4 * (t + u), *a = A + 8 * (t + u);
                HVX_Vector s0 = Q6_Vw_vrmpy_VubVb(AND(w[0], m4), a[0]), s1 = Q6_Vw_vrmpy_VubVb(SHR(w[0], 4), a[1]);
                s0 = MACU(s0, AND(w[1], m4), a[2]); s1 = MACU(s1, SHR(w[1], 4), a[3]);
                s0 = MACU(s0, AND(w[2], m4), a[4]); s1 = MACU(s1, SHR(w[2], 4), a[5]);
                s0 = MACU(s0, AND(w[3], m4), a[6]); s1 = MACU(s1, SHR(w[3], 4), a[7]);
                const HVX_Vector is = MULE(Q6_V_vzero(), Q6_Vw_vadd_VwVw(s0, s1), u ? Q6_V_hi_W(sc) : Q6_V_lo_W(sc));
                c[t + u] = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(is), A[72 + t + u]);
                ms = MULE(ms, A[64 + t + u], u ? Q6_V_hi_W(mn) : Q6_V_lo_W(mn));
            }
        }
        #pragma unroll
        for (int g = 4; g; g >>= 1) for (int t = 0; t < g; t++) c[t] = Q6_Vsf_vadd_VsfVsf(c[t], c[t + g]);
        const HVX_VectorPair d = Q6_Wsf_vcvt_Vhf(D[b]);
        const HVX_Vector y = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(ms), A[80]), Q6_V_hi_W(d));
        acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(c[0], Q6_V_lo_W(d)), y));
        W += 32; S += 4; A += 81;
    }
    return acc;
}
#define strip_733 strip_733s
#endif
/* [8 int8 vectors per tile][fp16 d, 64 bytes per tile] */
INL HVX_Vector strip_753(const uint8_t *strip, const uint8_t *act, uint32_t nblk) {
    const HVX_Vector lo16 = Q6_V_vand_QR(Q6_Q_vsetq_R(64), -1);
    const HVX_Vector *W = (const HVX_Vector *)strip, *D = W + nblk * 64u, *A = (const HVX_Vector *)act;
    HVX_Vector acc = Q6_V_vzero();
    for (uint32_t b = 0; b < nblk; b++, A += 72) {
        #pragma unroll(2)
        for (uint32_t t = 0; t < 8u; t++, W += 8) {
            const HVX_Vector *a = A + 8u * t;
            HVX_Vector raw = D[4u * b + (t >> 1)]; if (t & 1u) raw = Q6_V_vror_VR(raw, 64);
            HVX_Vector s0 = Q6_Vw_vrmpy_VbVb(W[0], a[0]), s1 = Q6_Vw_vrmpy_VbVb(W[1], a[1]);
            s0 = MAC(s0, W[2], a[2]); s1 = MAC(s1, W[3], a[3]);
            s0 = MAC(s0, W[4], a[4]); s1 = MAC(s1, W[5], a[5]);
            s0 = MAC(s0, W[6], a[6]); s1 = MAC(s1, W[7], a[7]);
            HVX_Vector c = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vw_vadd_VwVw(s0, s1)), Q6_Vsf_vmpy_VsfVsf(fp16_sf(raw, lo16), A[64u + t]));
            acc = Q6_Vsf_vadd_VsfVsf(acc, c);
        }
    }
    return acc;
}
#ifdef SC3_ALL_FORMATS
#include "sc3_fmt_kern.inc"
#endif
#define STRIPS(M, CALL) static __attribute__((noinline)) SC3_LOOP_PLACE void strips_##M(const uint8_t *s, const uint8_t *act, uint32_t nb, uint32_t n, HVX_Vector *out) { \
    for (uint32_t i = 0; i < n; i++, s += nb * 8u * sc3_tb_##M) out[i] = CALL; }
enum { sc3_tb_733 = 592, sc3_tb_745 = 424, sc3_tb_757 = 376, sc3_tb_646 = 552, sc3_tb_649 = 536, sc3_tb_740 = 456, sc3_tb_748 = 536, sc3_tb_750 = 408, sc3_tb_751 = 472, sc3_tb_752 = 720, sc3_tb_753 = 1088, sc3_tb_756 = 840 };
STRIPS(733, strip_733(s, act, nb)) STRIPS(745, strip_pk(745u, s, act, nb)) STRIPS(757, strip_pk(757u, s, act, nb))
STRIPS(646, strip_nib(646u, s, act, nb)) STRIPS(649, strip_nib(649u, s, act, nb)) STRIPS(753, strip_753(s, act, nb))
#if defined SC3_QK_SCALAR && defined SC3_ALL_FORMATS
#ifdef SC3_QK_SWITCH
STRIPS(740, strip_pk(740u, s, act, nb))
#endif
#include "sc3_qk_scalar.inc"
#else
STRIPS(740, strip_pk(740u, s, act, nb))
#endif
STRIPS(748, strip_pk(748u, s, act, nb)) STRIPS(750, strip_pk(750u, s, act, nb))
STRIPS(751, strip_pk(751u, s, act, nb)) STRIPS(752, strip_pk(752u, s, act, nb)) STRIPS(756, strip_pk(756u, s, act, nb))
#ifdef SC3_ALL_FORMATS
enum { sc3_tb_628 = 576, sc3_tb_647 = 576, sc3_tb_650 = 704, sc3_tb_684 = 576, sc3_tb_685 = 640, sc3_tb_687 = 256, sc3_tb_688 = 192, sc3_tb_700 = 2048, sc3_tb_707 = 288, sc3_tb_719 = 1024,
       sc3_tb_741 = 336, sc3_tb_742 = 280, sc3_tb_743 = 312, sc3_tb_746 = 408, sc3_tb_747 = 280, sc3_tb_754 = 640, sc3_tb_755 = 768, sc3_tb_763 = 296, sc3_tb_764 = 328 };
#define FT(M) STRIPS(M, fk_tiles(M##u, s, act, nb))
#define STRIPS_PAD(M, P, CALL) static __attribute__((noinline)) SC3_LOOP_PLACE void strips_##M(const uint8_t *s, const uint8_t *act, uint32_t nb, uint32_t n, HVX_Vector *out) { SC3_V73_PAD(P) \
    for (uint32_t i = 0; i < n; i++, s += nb * 8u * sc3_tb_##M) out[i] = CALL; }
#define FT_OLD(M) static __attribute__((noinline)) SC3_LOOP_PLACE void strips_##M(const uint8_t *s, const uint8_t *act, uint32_t nb, uint32_t n, HVX_Vector *out) { SC3_OLD_SHIFT(1) \
    for (uint32_t i = 0; i < n; i++, s += nb * 8u * sc3_tb_##M) out[i] = fk_tiles(M##u, s, act, nb); }
FT(628) FT_OLD(647) FT(650) FT_OLD(684) FT(685) FT(687) STRIPS_PAD(688, 64, fk_tiles(688u, s, act, nb)) FT(707) FT(754) FT(755)
STRIPS_PAD(700, 64, fk_float(700u, s, act, nb)) STRIPS_PAD(719, 64, fk_float(719u, s, act, nb)) STRIPS(741, fk_two_bit(741u, s, act, nb)) STRIPS(742, fk_two_bit(742u, s, act, nb))
STRIPS(763, strip_pk(763u, s, act, nb)) STRIPS(764, strip_pk(764u, s, act, nb))
STRIPS(743, fk_two_bit(743u, s, act, nb)) STRIPS(746, strip_pk(746u, s, act, nb)) STRIPS(747, strip_747(s, act, nb))
#endif
#if (__HVX_ARCH__ >= 79 || defined SC3_LOOPS73)
#ifdef SC3_LOOPS73 /* v73: split for one shift a packet (sim-test/chip/split73.py, CMakeLists.txt) */
#include "v73/sc3_iq3_loops.inc"
#else
#include "sc3_iq3_loops.inc"
#endif
#ifdef SC3_IQ3_SCALAR
#include "sc3_iq3_scalar.inc"
#endif
#ifdef SC3_ALL_FORMATS
#ifdef SC3_LOOPS73 /* v73: split for one shift a packet (sim-test/chip/split73.py, CMakeLists.txt) */
#include "v73/sc3_iq2_loops.inc"
#else
#include "sc3_iq2_loops.inc"
#endif
#endif
#endif
void sc3_qk_strips(uint32_t mode, const uint8_t *s, const uint8_t *act, uint32_t K, uint32_t n, HVX_Vector *out) {
    const uint32_t nb = K / 256u;
#ifdef SC3_ALL_FORMATS
    if (mode == 763u) { strips_763(s, act, nb, n, out); return; } /* only the input is that of 757 */
    if (mode == 764u) { strips_764(s, act, nb, n, out); return; }
#endif
#if (__HVX_ARCH__ >= 79 || defined SC3_LOOPS73)
    if (mode == 761u) { strips_761(s, act, nb, n, out); return; }
    if (mode == 762u) { strips_762(s, act, nb, n, out); return; }
#ifdef SC3_ALL_FORMATS
    if (mode == 765u) { strips_765(s, act, nb, n, out); return; }
    if (mode == 766u) { strips_766(s, act, nb, n, out); return; }
    if (mode == 767u) { strips_767(s, act, nb, n, out); return; }
    if (mode == 768u) { strips_768(s, act, nb, n, out); return; }
    if (mode == 769u) { strips_769(s, act, nb, n, out); return; }
#endif
#endif
    switch (canon(mode)) {
#define C(M) case M##u: strips_##M(s, act, nb, n, out); break;
    C(733) C(745) C(757) C(646) C(649) C(740) C(748) C(750) C(751) C(752) C(753) C(756)
#ifdef SC3_ALL_FORMATS
    C(628) C(647) C(650) C(684) C(685) C(687) C(688) C(700) C(707) C(719) C(741) C(742) C(743) C(746) C(747) C(754) C(755)
#endif
#undef C
    default: break;
    }
}

/* ---- streaming ---- */
static int drain(dma_ring *r, uint32_t n) {
    while (n--) if (gg_pop_timeout(r, DMA_US) <= 0) break;
    return -41;
}
int sc3_qk_rows(dma_ring *r, uint8_t *slots, uint32_t slot_bytes, uint32_t depth, uint32_t pushed,
                uint32_t mode, uint32_t K, uint64_t src, uint32_t nstrips, uint32_t per,
                const uint8_t *act, HVX_Vector *out) {
    const uint32_t bytes = per * (K / 32u) * sc3_qk_tile_bytes(mode), n = nstrips / per;
    for (uint32_t i = 0; i < n; i++) {
        for (; pushed < n && pushed < i + depth; pushed++)
            if (!gg_push(r, (dma_addr_t)(uintptr_t)(slots + (pushed % depth) * slot_bytes), (dma_addr_t)(src + (uint64_t)pushed * bytes), bytes))
                return drain(r, pushed - i);
        if (gg_pop_timeout(r, DMA_US) <= 0) return -41;
        sc3_qk_strips(mode, slots + (i % depth) * slot_bytes, act, K, per, out + i * per);
    }
    return 0;
}

struct plan { uint32_t bytes, n, slot, depth; uint64_t src;
#ifdef SC3_ALL_FORMATS
    uint32_t first, slot_t, act_off;
#endif
};
static inline struct plan plan_of(const struct sc3_qk_job *j, uint32_t tid) {
    struct plan p;
    p.bytes = j->K / 32u * sc3_qk_tile_bytes(j->mode);
#ifdef SC3_ALL_FORMATS /* strips lie back to back; with 256k rows this is the 8-share layout */
    p.slot = (p.bytes + 0x3FFFu) & ~0x3FFFu;
    const uint32_t S = (j->R + 31u) / 32u; const struct sc3_qk_map m = sc3_qk_map_of(j->mode, j->K);
    p.first = S * tid / SC3_QK_NT; p.n = S * (tid + 1u) / SC3_QK_NT - p.first; p.slot_t = m.slot_t; p.act_off = m.act_off;
    p.depth = m.slot_t / p.slot; if (p.depth > 4u) p.depth = 4u;
    p.src = j->w + (uint64_t)p.first * p.bytes;
#else
    p.n = j->R / (SC3_QK_NT * 32u);
    p.slot = (p.bytes + 0x3FFFu) & ~0x3FFFu;
    p.depth = SC3_QK_SLOT_T / p.slot; if (p.depth > 4u) p.depth = 4u;
    p.src = j->w + (uint64_t)tid * p.n * p.bytes;
#endif
    return p;
}
#ifdef SC3_ALL_FORMATS
#define P_FIRST(p, tid) ((p).first)
#define P_SLOT_T(p) ((p).slot_t)
#define P_ACT(p) ((p).act_off)
#else
#define P_FIRST(p, tid) ((tid) * (p).n)
#define P_SLOT_T(p) SC3_QK_SLOT_T
#define P_ACT(p) SC3_QK_ACT_OFF
#endif
static inline int shipped(uint32_t mode) { return mode == 701u || mode == 702u; }
static inline uint32_t queued(const struct sc3_qk_job *j, uint32_t tid) { const struct plan p = plan_of(j, tid); return shipped(j->mode) ? 0u : p.n < p.depth ? p.n : p.depth; }

int sc3_qk_start(const struct sc3_qk_job *j, dma_ring *r, uint32_t tid) {
    const struct plan p = plan_of(j, tid);
    const uint32_t nq = queued(j, tid), nb = j->K / 256u;
    for (uint32_t i = 0; i < nq; i++)
        if (!gg_push(r, (dma_addr_t)(uintptr_t)(j->vtcm + tid * P_SLOT_T(p) + i * p.slot), (dma_addr_t)(p.src + (uint64_t)i * p.bytes), p.bytes))
            return drain(r, i);
    if (j->reuse) return 0;
    const int rc = sc3_qk_act(j->mode, j->x, j->vtcm + P_ACT(p), nb * tid / SC3_QK_NT, nb * (tid + 1u) / SC3_QK_NT);
    if (rc) (void)drain(r, nq);
    return rc;
}
#ifdef SC3_ALL_FORMATS
void sc3_qk_cancel(const struct sc3_qk_job *j, dma_ring *r) { (void)j; (void)drain(r, (r->push_idx - r->pop_idx) & r->idx_mask); }
#else
void sc3_qk_cancel(const struct sc3_qk_job *j, dma_ring *r) { (void)drain(r, queued(j, 0)); }
#endif
/* Highest of n*32 values, or +Inf when any of them is not finite. */
static __attribute__((noinline)) void top_of(const float *y, uint32_t n, uint32_t row0, struct sc3_qk_top *t) {
    const HVX_Vector *v = (const HVX_Vector *)y, one = Q6_V_vsplat_R(1), ex = Q6_V_vsplat_R(0x7F800000);
    HVX_Vector big = Q6_V_vand_VV(v[0], ex), m = v[0], at = Q6_V_vzero(), cur = Q6_V_vzero();
    for (uint32_t i = 1; i < n; i++) {
        const HVX_Vector x = v[i];
        cur = Q6_Vw_vadd_VwVw(cur, one);
        big = Q6_Vw_vmax_VwVw(big, Q6_V_vand_VV(x, ex));
        const HVX_VectorPred q = Q6_Q_vcmp_gt_VsfVsf(x, m);
        m = Q6_V_vmux_QVV(q, x, m);
        at = Q6_V_vmux_QVV(q, cur, at);
    }
    float mv[32] __attribute__((aligned(128)));
    uint32_t iv[32] __attribute__((aligned(128))), bv[32] __attribute__((aligned(128))), bad = 0;
    *(HVX_Vector *)mv = m; *(HVX_Vector *)iv = at; *(HVX_Vector *)bv = Q6_V_vand_QR(Q6_Q_vcmp_eq_VwVw(big, ex), -1);
    float best = mv[0]; uint32_t row = iv[0] * 32u;
    for (uint32_t k = 1; k < 32u; k++) {
        const uint32_t rk = iv[k] * 32u + k;
        if (mv[k] > best || (mv[k] == best && rk < row)) { best = mv[k]; row = rk; }
    }
    for (uint32_t k = 0; k < 32u; k++) bad |= bv[k];
    if (bad) best = __builtin_inff();
    t->v = best; t->row = row0 + row;
}
#ifdef SC3_ALL_FORMATS
static void finish_rows(const struct sc3_qk_job *j, float *out, const struct plan *p) {
    if (j->mul) {
        const HVX_Vector *f = (const HVX_Vector *)(j->mul + p->first * 32u); HVX_Vector *o = (HVX_Vector *)out;
        for (uint32_t i = 0; i < p->n; i++) o[i] = Q6_Vsf_vmpy_VsfVsf(o[i], f[i]);
    }
    if (j->add) {
        const HVX_Vector *a = (const HVX_Vector *)(j->add + p->first * 32u); HVX_Vector *o = (HVX_Vector *)out;
        for (uint32_t i = 0; i < p->n; i++) o[i] = Q6_Vsf_vadd_VsfVsf(a[i], o[i]);
    }
    for (uint32_t r = j->R; r < (p->first + p->n) * 32u; r++) out[r - p->first * 32u] = -3.4028235e38f; /* rows past the matrix never win */
}
#endif
int sc3_qk_finish(const struct sc3_qk_job *j, dma_ring *r, uint32_t tid) {
    const struct plan p = plan_of(j, tid);
    uint8_t *slots = j->vtcm + tid * P_SLOT_T(p), *act = j->vtcm + P_ACT(p);
    float *out = j->out + P_FIRST(p, tid) * 32u;
#ifdef SC3_ALL_FORMATS
    if (p.n == 0u) { if (j->top) { j->top[tid].v = -3.4028235e38f; j->top[tid].row = 0; } return 0; }
#endif
    if (!shipped(j->mode)) {
        const int rc = sc3_qk_rows(r, slots, p.slot, p.depth, queued(j, tid), j->mode, j->K, p.src, p.n, 1u, act, (HVX_Vector *)out);
#ifdef SC3_ALL_FORMATS
        if (rc == 0) finish_rows(j, out, &p);
#endif
        if (rc == 0 && j->top) top_of(out, p.n, P_FIRST(p, tid) * 32u, &j->top[tid]);
        return rc;
    }
    struct gemv_params w;
    uint8_t vtmp[256] __attribute__((aligned(128)));
    memset(&w, 0, sizeof(w));
    w.vtcm = j->vtcm;
#ifdef SC3_MULTI_PD_EXTVA
#ifdef SC3_ALL_FORMATS
    w.ddr64 = p.src;
#else
    w.ddr64 = j->w;
#endif
#else
#ifdef SC3_ALL_FORMATS
    w.ddr = (uint8_t *)(uintptr_t)p.src;
#else
    w.ddr = (uint8_t *)(uintptr_t)j->w;
#endif
#endif
    w.R = j->R; w.K = j->K; w.mode = j->mode; w.nth = SC3_QK_NT; w.reps = 1;
    w.rows0 = P_FIRST(p, tid) * 32u; w.rows1 = w.rows0 + p.n * 32u; w.tidx = tid;
#ifdef SC3_ALL_FORMATS
    w.tidx = 0; /* w.ddr is already this share's first strip */
    const int krc = (gemv_kernels_run_tiled(&w, r, slots, act, out, vtmp, p.n * 32u) != 0 || w.bad) ? -40 : 0;
    if (krc == 0) { finish_rows(j, out, &p); if (j->top) top_of(out, p.n, p.first * 32u, &j->top[tid]); }
    return krc;
#endif
    return (gemv_kernels_run_tiled(&w, r, slots, act, out, vtmp, p.n * 32u) != 0 || w.bad) ? -40 : 0;
}
#ifdef SC3_QWEN4_GDN_EARLY
#include "sc3_qk_ahead.inc"
#endif
#ifdef SC3_ALL_FORMATS
#include "sc3_fmt_tiles.inc"
#ifdef SC3_PP_INT
#include "sc3_fmt_bytes.inc"
#if defined SC3_PP_SMALL || defined SC3_PP_BYTES_FAST
#include "sc3_fmt_bytes_few.inc"
asm(".globl sc3_ib_752\n.hidden sc3_ib_752\n"); /* for sc3_pp_code.inc, which asks for the loops' code ahead */
#endif
#endif
#endif
#ifdef SC3_TWO_TOK
#include "sc3_two_tok.inc"
#endif
#ifdef SC3_QK_SWITCH /* last in the file: the two names mean the old kernels again */
#undef strips_740
#undef strips2_740
uint32_t sc3_qk_code(uint32_t mode, uint32_t what, const void **at) {
#define CODE(f, lines) do { *at = (const void *)(uintptr_t)(f); return lines; } while (0)
#if defined SC3_ALL_FORMATS && defined SC3_TWO_TOK && defined SC3_QK_SCALAR && defined SC3_QK_ACT_FAST && (__HVX_ARCH__ >= 79 || defined SC3_LOOPS73)
    const int sca = mode == 740u && SC3_QK_ON(SC3_QK_P_SCALAR);
#ifdef SC3_IQ3_SCALAR
    if (what >= 3u && !SC3_QK_IQ3S) return 0u;
    if (mode == 761u || mode == 762u) { const int x = mode == 761u; if (what == 3u) CODE(x ? sc3_iq3_761s3 : sc3_iq3_762s3, x ? 34u : 36u); if (what == 4u) CODE(sc3_iq3s_act, 20u); if (what == 5u) CODE(x ? sc3_iq3_761s1 : sc3_iq3_762s1, x ? 24u : 27u); if (what == 6u) CODE(x ? sc3_iq3_761s2 : sc3_iq3_762s2, x ? 29u : 31u); }
#endif
    if (what >= 3u) { if (sca && what == 3u && SC3_QK_IQ3S) CODE(sca_3, 32u); return 0u; }
    if (what == 0u) { if (sca) CODE(sca_act, 23u); if (act_fast_ok(mode) && SC3_QK_ON(SC3_QK_P_ACT)) CODE(act_fast, 48u); return 0u; }
    if (what == 2u && !sc3_qk_two_ok(mode)) return 0u;
    switch (mode) {
    case 740u: if (sca) { if (what == 1u) CODE(sca_1, 17u); CODE(sca_2, 24u); } if (what == 1u) CODE(strips_740, 17u); CODE(strips2_740, 27u);
    case 761u: if (what == 1u) CODE(sc3_iq3_761, 24u); CODE(sc3_iq3_761x2, 29u);
    case 762u: if (what == 1u) CODE(sc3_iq3_762, 27u); CODE(sc3_iq3_762x2, 38u);
    case 646u: if (what == 1u) CODE(strips_646, 17u); return 0u;
    default: return 0u; }
#else
    (void)mode; (void)what; (void)at; return 0u;
#endif
#undef CODE
}
#endif
