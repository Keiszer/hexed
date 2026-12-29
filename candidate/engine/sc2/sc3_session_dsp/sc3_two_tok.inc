/* Two tokens through one matrix (SC3_TWO_TOK, default OFF, test only): every tile is fetched and unpacked once, then multiplied by both staged inputs.
 * Same operations in the same order as the one-token kernels, so each token's result is the same bits. Included at the end of sc3_quasar_kern.c. */
#define EACH _Pragma("unroll") for (int k = 0; k < 2; k++)
INL void strip2_753(const uint8_t *strip, const uint8_t *const act[2], uint32_t nblk, HVX_Vector *out[2], uint32_t at) {
    const HVX_Vector lo16 = Q6_V_vand_QR(Q6_Q_vsetq_R(64), -1);
    const HVX_Vector *W = (const HVX_Vector *)strip, *D = W + nblk * 64u, *A[2] = { (const HVX_Vector *)act[0], (const HVX_Vector *)act[1] };
    HVX_Vector acc[2] = { Q6_V_vzero(), Q6_V_vzero() };
    for (uint32_t b = 0; b < nblk; b++, A[0] += 72, A[1] += 72) {
        #pragma unroll(2)
        for (uint32_t t = 0; t < 8u; t++, W += 8) {
            HVX_Vector raw = D[4u * b + (t >> 1)]; if (t & 1u) raw = Q6_V_vror_VR(raw, 64);
            const HVX_Vector d = fp16_sf(raw, lo16);
            HVX_Vector s0[2], s1[2];
            EACH { const HVX_Vector *a = A[k] + 8u * t; s0[k] = Q6_Vw_vrmpy_VbVb(W[0], a[0]); s1[k] = Q6_Vw_vrmpy_VbVb(W[1], a[1]); }
            #pragma unroll
            for (int i = 2; i < 8; i += 2) { const HVX_Vector w0 = W[i], w1 = W[i + 1]; EACH { const HVX_Vector *a = A[k] + 8u * t; s0[k] = MAC(s0[k], w0, a[i]); s1[k] = MAC(s1[k], w1, a[i + 1]); } }
            EACH acc[k] = Q6_Vsf_vadd_VsfVsf(acc[k], Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vw_vadd_VwVw(s0[k], s1[k])), Q6_Vsf_vmpy_VsfVsf(d, A[k][64u + t])));
        }
    }
    EACH out[k][at] = acc[k];
}
/* 740, 752, 756: pk_block and strip_pk with one input scale per tile */
INL void strip2_pk(const uint32_t m, const uint8_t *strip, const uint8_t *const act[2], uint32_t nblk, HVX_Vector *out[2], uint32_t at) {
    const HVX_Vector lo16 = Q6_V_vand_QR(Q6_Q_vsetq_R(64), -1), lowb = Q6_Vh_vsplat_R(0x00FF), zero = Q6_V_vzero();
    const HVX_Vector *W = (const HVX_Vector *)strip, *S = W + nblk * bv_of(m), *D = S + nblk * sv_of(m), *A[2] = { (const HVX_Vector *)act[0], (const HVX_Vector *)act[1] };
    HVX_Vector acc[2] = { zero, zero };
    for (uint32_t b = 0; b < nblk; b++) {
        HVX_Vector F[8], fs[2] = { zero, zero }, mh[2] = { zero, zero }, mm[2] = { zero, zero }, ml[2] = { zero, zero };
        if (m == 752u) {
            #pragma unroll
            for (int v = 0; v < 2; v++) {
                F[2 * v] = AND(S[v], lowb); F[2 * v + 1] = Q6_Vuh_vlsr_VuhR(S[v], 8); const HVX_Vector mn = S[2 + v];
                EACH { const HVX_Vector *X = A[k] + 64; mh[k] = MAC(mh[k], mn, X[3 * v]); mm[k] = MAC(mm[k], mn, X[3 * v + 1]); ml[k] = MAC(ml[k], mn, X[3 * v + 2]); }
            }
        } else {
            #pragma unroll
            for (int v = 0; v < 4; v++) { F[2 * v] = Q6_Vh_vasr_VhR(Q6_Vh_vasl_VhR(S[v], 8), 8); F[2 * v + 1] = Q6_Vh_vasr_VhR(S[v], 8); }
        }
        #pragma unroll
        for (int t = 0; t < 8; t++) {
            const HVX_Vector *w = W + t * (int)wv_of(m);
            HVX_Vector s0[2], s1[2];
            __asm__ __volatile__("" ::: "memory"); /* keeps the scheduler inside one tile */
            if (m == 740u) {
                const HVX_Vector p = w[0], q = w[1], r = w[2], lo = B(0x07), hi = B(0x38);
                const HVX_Vector E = OR(OR(SHR(p, 6), AND(SHR(q, 4), B(0x0C))), AND(SHR(r, 2), B(0x30)));
                EACH { s0[k] = A[k][64 + 2 * t]; s1[k] = A[k][65 + 2 * t]; }
#define STEP(v, i) { const HVX_Vector x = AND(v, lo), y = AND(v, hi); EACH { s0[k] = MACU(s0[k], x, A[k][8 * t + i]); s1[k] = MACU(s1[k], y, A[k][8 * t + i + 1]); } }
                STEP(p, 0) STEP(q, 2) STEP(r, 4) STEP(E, 6)
#undef STEP
            } else if (m == 756u) {
                const HVX_Vector top = B(0xFC), low = B(0x03);
#define THREE(x, y, z) OR(OR(Q6_Vh_vasl_VhR(AND(x, low), 2), Q6_Vh_vasl_VhR(AND(y, low), 4)), Q6_Vh_vasl_VhR(AND(z, low), 6))
                { const HVX_Vector x = AND(w[0], top), y = AND(w[4], top); EACH { s0[k] = Q6_Vw_vrmpy_VbVb(x, A[k][8 * t]); s1[k] = Q6_Vw_vrmpy_VbVb(y, A[k][8 * t + 4]); } }
#define STEP(v0, v1, i) { const HVX_Vector x = v0, y = v1; EACH { s0[k] = MAC(s0[k], x, A[k][8 * t + i]); s1[k] = MAC(s1[k], y, A[k][8 * t + i + 4]); } }
                STEP(AND(w[1], top), AND(w[5], top), 1) STEP(AND(w[2], top), THREE(w[0], w[1], w[2]), 2) STEP(AND(w[3], top), THREE(w[3], w[4], w[5]), 3)
#undef STEP
#undef THREE
            } else {
                const HVX_Vector pl = w[4], m4 = B(0x0F), b4 = B(0x10);
                EACH { s0[k] = zero; s1[k] = zero; }
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    HVX_Vector q = (i & 1) ? SHR(w[i >> 1], 4) : AND(w[i >> 1], m4);
                    q = OR(q, AND(i < 4 ? Q6_Vh_vasl_VhR(pl, 4 - i) : i == 4 ? pl : SHR(pl, i - 4), b4));
                    EACH { if (i & 1) s1[k] = MAC(s1[k], q, A[k][8 * t + i]); else s0[k] = MAC(s0[k], q, A[k][8 * t + i]); }
                }
            }
            EACH {
                HVX_Vector i;
                if (m == 752u) { const HVX_Vector s = Q6_Vw_vadd_VwVw(s0[k], s1[k]); i = (t & 1) ? Q6_Vw_vmpyio_VwVh(s, F[t >> 1]) : MULE(zero, s, F[t >> 1]); }
                else { const HVX_Vector i0 = MULE(zero, s0[k], F[t]), i1 = Q6_Vw_vmpyio_VwVh(s1[k], F[t]); i = m == 740u ? Q6_Vw_vaslacc_VwVwR(i1, i0, 3) : Q6_Vw_vadd_VwVw(i0, i1); }
                fs[k] = Q6_Vsf_vadd_VsfVsf(fs[k], Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(i), A[k][64u + xv_of(m) + t]));
            }
        }
        if (m == 752u) {
            const HVX_Vector raw = D[b], d = fp16_sf(raw, lo16), dm = fp16_sf(Q6_V_vror_VR(raw, 64), lo16);
            EACH { const HVX_Vector ms = Q6_Vw_vaslacc_VwVwR(ml[k], Q6_Vw_vaslacc_VwVwR(mm[k], mh[k], 7), 7);
                acc[k] = Q6_Vsf_vadd_VsfVsf(acc[k], Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(fs[k], d), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(ms), A[k][64u + xv_of(m) + 8u]), dm))); }
        } else {
            HVX_Vector raw = D[b >> 1]; if (b & 1u) raw = Q6_V_vror_VR(raw, 64);
            const HVX_Vector d = fp16_sf(raw, lo16);
            EACH acc[k] = Q6_Vsf_vadd_VsfVsf(acc[k], Q6_Vsf_vmpy_VsfVsf(fs[k], d));
        }
        W += bv_of(m); S += sv_of(m); EACH A[k] += av_of(m);
    }
    EACH out[k][at] = m == 752u ? acc[k] : Q6_Vsf_vmpy_VsfVsf(acc[k], Q6_V_vsplat_R(m == 740u ? 0x3E000000 : 0x3E800000));
}
/* 701 (BF16): tiled_701_run with two sums; 16 vectors per tile, each with two columns of 32 rows */
INL void strip2_701(const uint8_t *strip, const uint8_t *const act[2], uint32_t nblk, HVX_Vector *out[2], uint32_t at) {
    const HVX_Vector *W = (const HVX_Vector *)strip, *A[2] = { (const HVX_Vector *)act[0], (const HVX_Vector *)act[1] };
    HVX_Vector acc[2] = { Q6_V_vzero(), Q6_V_vzero() };
    for (uint32_t t = 0; t < nblk * 8u; t++, W += 16, A[0] += 32, A[1] += 32) {
        #pragma unroll
        for (int c = 0; c < 16; c++) {
            const HVX_VectorPair p = Q6_Ww_vunpack_Vh(W[c]);
            const HVX_Vector w0 = Q6_Vw_vasl_VwR(Q6_V_lo_W(p), 16), w1 = Q6_Vw_vasl_VwR(Q6_V_hi_W(p), 16);
            EACH acc[k] = Q6_Vsf_vadd_VsfVsf(acc[k], Q6_Vsf_vmpy_VsfVsf(w0, A[k][2 * c]));
            EACH acc[k] = Q6_Vsf_vadd_VsfVsf(acc[k], Q6_Vsf_vmpy_VsfVsf(w1, A[k][2 * c + 1]));
        }
    }
    EACH out[k][at] = acc[k];
}
#define STRIPS2(M, CALL) static __attribute__((noinline)) SC3_LOOP_PLACE void strips2_##M(const uint8_t *s, const uint8_t *const act[2], uint32_t nb, uint32_t n, HVX_Vector *out[2]) { if (M == 756) { SC3_LOOP_NOP } \
    for (uint32_t i = 0; i < n; i++, s += nb * 8u * sc3_tb_##M) CALL; }
STRIPS2(753, strip2_753(s, act, nb, out, i)) STRIPS2(752, strip2_pk(752u, s, act, nb, out, i)) STRIPS2(756, strip2_pk(756u, s, act, nb, out, i))
#if !defined SC3_QK_SCALAR || !defined SC3_ALL_FORMATS || defined SC3_QK_SWITCH /* else in sc3_qk_scalar.inc */
STRIPS2(740, strip2_pk(740u, s, act, nb, out, i))
#endif
#if defined SC3_QK_SCALAR && defined SC3_ALL_FORMATS && defined SC3_QK_SWITCH
static void strips2_740_any(const uint8_t *s, const uint8_t *const act[2], uint32_t nb, uint32_t n, HVX_Vector *out[2]) { if (SC3_QK_ON(SC3_QK_P_SCALAR)) strips2_740_sca(s, act, nb, n, out); else strips2_740(s, act, nb, n, out); }
#define strips2_740 strips2_740_any
#endif
#define sc3_tb_701 2048u
STRIPS2(701, strip2_701(s, act, nb, out, i))
#if (__HVX_ARCH__ >= 79 || defined SC3_LOOPS73)
#ifdef SC3_LOOPS73 /* v73: split for one shift a packet (sim-test/chip/split73.py, CMakeLists.txt) */
#include "v73/sc3_iq3_loops2.inc"
#else
#include "sc3_iq3_loops2.inc"
#endif
#define IQ3_TWO(m) ((m) == 761u || (m) == 762u)
#define IQ3_CASES(...) case 761u: strips2_761(__VA_ARGS__); break; default: strips2_762(__VA_ARGS__); break; /* as before: the last case */
#ifdef SC3_LOOPS73 /* v73: split for one shift a packet (sim-test/chip/split73.py, CMakeLists.txt) */
#include "v73/sc3_iq2_loops2.inc"
#else
#include "sc3_iq2_loops2.inc"
#endif
#define IQ2_TWO(m) ((m) >= 765u && (m) <= 769u)
#define IQ2_CASES(...) case 765u: strips2_765(__VA_ARGS__); break; case 766u: strips2_766(__VA_ARGS__); break; case 767u: strips2_767(__VA_ARGS__); break; case 768u: strips2_768(__VA_ARGS__); break; case 769u: strips2_769(__VA_ARGS__); break;
#else
#define IQ2_TWO(m) 0
#define IQ2_CASES(...)
#define IQ3_TWO(m) 0
#define IQ3_CASES(...)
#endif
int sc3_qk_two_ok(uint32_t mode) { return mode == 701u || mode == 740u || mode == 752u || mode == 753u || mode == 756u || IQ3_TWO(mode) || IQ2_TWO(mode); }
void sc3_qk_strips2(uint32_t mode, const uint8_t *s, const uint8_t *const act[2], uint32_t K, uint32_t n, HVX_Vector *const o[2]) {
    const uint32_t nb = K / 256u; HVX_Vector *out[2] = { o[0], o[1] };
    switch (mode) {
    case 701u: strips2_701(s, act, nb, n, out); break;
    case 740u: strips2_740(s, act, nb, n, out); break; case 752u: strips2_752(s, act, nb, n, out); break;
    case 753u: strips2_753(s, act, nb, n, out); break; case 756u: strips2_756(s, act, nb, n, out); break;
    IQ2_CASES(s, act, nb, n, out)
    IQ3_CASES(s, act, nb, n, out)
    }
}
/* the one-token map with room for two staged inputs */
struct sc3_qk_map sc3_qk_map2_of(uint32_t mode, uint32_t K) {
    struct sc3_qk_map m = { SC3_QK_ACT_OFF, SC3_QK_SLOT_T, SC3_QK_VTCM };
    const uint64_t act = 2ull * sc3_qk_act_bytes(mode, K), strip = ((uint64_t)(K / 32u) * sc3_qk_tile_bytes(mode) + 0x3FFFu) & ~0x3FFFull;
    if (act <= SC3_QK_VTCM - SC3_QK_ACT_OFF && 2u * strip <= SC3_QK_SLOT_T) return m;
    m.need = 0x700000u; if (act > 0x200000u) { m.need = 0; return m; }
    m.act_off = (uint32_t)((m.need - act) & ~0x3FFFull); m.slot_t = (m.act_off / SC3_QK_NT) & ~0x3FFFu; if (strip > m.slot_t) m.need = 0;
    return m;
}
static struct plan plan2_of(const struct sc3_qk_job *j, uint32_t tid) {
    struct plan p = plan_of(j, tid); const struct sc3_qk_map m = sc3_qk_map2_of(j->mode, j->K);
    p.slot_t = m.slot_t; p.act_off = m.act_off; p.depth = m.slot_t / p.slot; if (p.depth > 4u) p.depth = 4u;
    return p;
}
/* Like sc3_qk_start and sc3_qk_finish for inputs x and x2, results out and out2. mul and add are not handled, nor a top for only one input: -40. */
int sc3_qk_start2(const struct sc3_qk_job2 *q, dma_ring *r, uint32_t tid) {
    const struct sc3_qk_job *j = &q->j; if (!sc3_qk_two_ok(j->mode) || j->mul || j->add || !j->top != !q->top2) return -40;
    const struct plan p = plan2_of(j, tid); const uint32_t nq = p.n < p.depth ? p.n : p.depth, nb = j->K / 256u;
    for (uint32_t i = 0; i < nq; i++)
        if (!gg_push(r, (dma_addr_t)(uintptr_t)(j->vtcm + tid * p.slot_t + i * p.slot), (dma_addr_t)(p.src + (uint64_t)i * p.bytes), p.bytes)) return drain(r, i);
    if (j->reuse) return 0;
    uint8_t *act = j->vtcm + p.act_off; const uint32_t b0 = nb * tid / SC3_QK_NT, b1 = nb * (tid + 1u) / SC3_QK_NT;
    int rc = sc3_qk_act(j->mode, j->x, act, b0, b1); if (!rc) rc = sc3_qk_act(j->mode, q->x2, act + sc3_qk_act_bytes(j->mode, j->K), b0, b1);
    if (rc) (void)drain(r, nq);
    return rc;
}
/* after a start2 that returned 0, when another share's failed */
void sc3_qk_cancel2(const struct sc3_qk_job2 *q, dma_ring *r) { (void)q; (void)drain(r, (r->push_idx - r->pop_idx) & r->idx_mask); }
int sc3_qk_finish2(const struct sc3_qk_job2 *q, dma_ring *r, uint32_t tid) {
    const struct sc3_qk_job *j = &q->j; const struct plan p = plan2_of(j, tid); uint8_t *slots = j->vtcm + tid * p.slot_t; const uint32_t nb = j->K / 256u;
    if (p.n == 0u) { if (j->top) { j->top[tid].v = -3.4028235e38f; j->top[tid].row = 0; q->top2[tid] = j->top[tid]; } return 0; }
    const uint8_t *const act[2] = { j->vtcm + p.act_off, j->vtcm + p.act_off + sc3_qk_act_bytes(j->mode, j->K) };
    for (uint32_t i = 0, pushed = p.n < p.depth ? p.n : p.depth; i < p.n; i++) {
        for (; pushed < p.n && pushed < i + p.depth; pushed++)
            if (!gg_push(r, (dma_addr_t)(uintptr_t)(slots + (pushed % p.depth) * p.slot), (dma_addr_t)(p.src + (uint64_t)pushed * p.bytes), p.bytes)) return drain(r, pushed - i);
        if (gg_pop_timeout(r, DMA_US) <= 0) return -41;
        const uint8_t *s = slots + (i % p.depth) * p.slot; HVX_Vector *out[2] = { (HVX_Vector *)(j->out + (p.first + i) * 32u), (HVX_Vector *)(q->out2 + (p.first + i) * 32u) };
        switch (j->mode) {
        case 701u: strips2_701(s, act, nb, 1u, out); break;
        case 740u: strips2_740(s, act, nb, 1u, out); break; case 752u: strips2_752(s, act, nb, 1u, out); break;
        case 753u: strips2_753(s, act, nb, 1u, out); break; case 756u: strips2_756(s, act, nb, 1u, out); break;
        IQ2_CASES(s, act, nb, 1u, out)
        IQ3_CASES(s, act, nb, 1u, out)
        }
    }
    finish_rows(j, j->out + p.first * 32u, &p); finish_rows(j, q->out2 + p.first * 32u, &p); /* rows past the matrix never win */
    if (j->top) { top_of(j->out + p.first * 32u, p.n, p.first * 32u, &j->top[tid]); top_of(q->out2 + p.first * 32u, p.n, p.first * 32u, &q->top2[tid]); }
    return 0;
}
#undef EACH
