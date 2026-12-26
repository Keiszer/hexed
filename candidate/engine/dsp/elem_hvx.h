#ifndef ENGINE_ELEM_HVX_H
#define ENGINE_ELEM_HVX_H
/* M4-3 production-shaped DSP elementwise kernels W3-W6 (engine/dsp).
 *
 * Plan: the engine-integration-plan design note sec.4.2
 *   W3 RMSNorm (fuse into act-prep where possible)
 *   W4 RoPE epilogue + trig source (64 freq pairs; leader/host 512B)
 *   W5 SwiGLU silu(g)*u, exp2 sigmoid (probe vs expf), silu-out reuse
 *   W6 residual-fused GEMV epilogues (x+=o, x+=down)
 * Evidence/base algorithms: E5 probe (e5_impl.c,
 *   a kernel harness log, and its review):
 *   HVX RMS/SwiGLU/residual/sigmoid relmax <= 1.64e-7 vs double oracle,
 *   RoPE host-table relmax 7.1e-8, f32 self-trig degrades ~linearly in pos
 *   (2.5e-4 @8191) so self-trig is NOT the >8191 production source.
 * Math spec (the contract, identical to Slice-B host oracle
 * tests/cpu_ref.c + tests/test_slice_b.c host helpers):
 *   RMSNorm: y[i] = x[i] * (1/sqrt(mean(x^2)+eps)) * gamma[i], eps passed
 *     by caller (Slice-B SLICEB_RMS_EPS=1e-5; Qwen3-class models use their
 *     own gguf eps -- the kernel does not bake a model default).
 *   RoPE: llama pair convention, pair i (0<=i<hd/2): (a,b)=(v[i],v[i+hd/2]);
 *     a' = a*cos(pos*freq_i) - b*sin(pos*freq_i)
 *     b' = a*sin(pos*freq_i) + b*cos(pos*freq_i),
 *     freq_i = theta^(-2i/hd). Applied in place per head.
 *   SwiGLU: y[i] = silu(g[i]) * u[i], silu(g)=g/(1+exp(-g)), computed as
 *     g * sigmoid(g) with the exp2-polynomial sigmoid below (HVX v81 has
 *     no vector exp/div/rsqrt intrinsics; verified in hvx_hexagon_protos.h).
 *   Residual: y = a + b (in-place form a+=b).
 *
 *STATUS / WIRING (additive, uncalled by default): this TU is linked into
 * the engine e1-v81 .so (engine/dsp/CMakeLists.txt) but no shipped caller
 * invokes it yet: e1 behavior and all m2 defaults are unchanged. Slice C
 * (engine_impl.c graph walk) is the intended caller. Nothing here is
 * reached from any existing mode/idispatch path.
 *
 *THREADING / PRECONDITIONS (same conventions as the other DSP code here):
 *  - Caller must hold qurt_hvx_lock(QURT_HVX_MODE_128B) on the calling
 *    thread (the m2 worker-thread / e5 invoke pattern). Kernels neither
 *    lock nor spawn threads.
 *  - Buffers: 128B-aligned bases are preferred for full HVX throughput.
 *    Loads/stores go through aligned(1) may_alias vector types, so
 *    correctness does NOT depend on alignment (any float* works; a
 *    4B-aligned base is merely slower). Never store HVX_Vector state in
 *    malloc'd structs (malloc guarantees 16B, HVX_Vector needs 128B --
 *    E5 pitfall #1 corrupted adjacent state with no fault): all vector
 *    scratch here is stack locals or aligned(128) stack arrays.
 *  - n / dims may be any positive value; HVX main loops run in 32-wide
 *    chunks with exact scalar tails (no multiple-of-32 precondition).
 *  - Aliasing: documented per function. RMSNorm allows out==x (in-place);
 *    SwiGLU allows out==gate or out==up (each 32-wide chunk is fully
 *    loaded before its store); residual in-place form is a+=b by design.
 *    RoPE is in-place by design (v is rotated in its own storage).
 *  - Inputs must be finite for the accuracy contract (production hidden
 *    states). NaN/Inf propagate per IEEE lane ops; RMSNorm of an all-zero
 *    vector returns zeros (inv = rsqrt(eps), 0*inv*gamma == 0); with
 *    eps==0 and ss==0 inv is defined as 0, yielding zeros instead of NaN.
 *
 *DSP-only header (Hexagon intrinsics); not host-compilable. */
#include <stdint.h>
#include <string.h>
#include <hexagon_types.h>
#include <hexagon_protos.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Slice-B eps (tests/synth_model.h SLICEB_RMS_EPS). Convenience constant
 * only -- production callers pass their model's eps explicitly. */
#define ELEM_RMS_EPS_SLICEB 1e-5f

/* M4-3fix C1: hard runtime bound for the f32 self-trig RoPE variant
 * (see elem_rope_apply_selftrig_f32 below). pos > POS_MAX is REFUSED
 * (error return, v untouched); the host-built table path
 * (elem_rope_apply_table) is the only production trig source above
 * the bound (and preferred at every pos). */
#define ELEM_ROPE_SELFTRIG_POS_MAX 8191u
#define ELEM_ROPE_OK              0
#define ELEM_ROPE_ERR_POS_LIMIT   (-1) /* pos > ELEM_ROPE_SELFTRIG_POS_MAX */
#define ELEM_ROPE_ERR_BAD_ARG     (-2) /* NULL v or freq */
#define ELEM_ROPE_ERR_BAD_DIM     (-3) /* head_dim/2 == 0 or > 1024 */

/* ---------- unaligned-safe vector load/store (E5 idiom) ---------- */
typedef HVX_Vector elem_vvec1 __attribute__((aligned(1), may_alias));
static inline HVX_Vector elem_vload(const void *p) { return *(const elem_vvec1 *)p; }
static inline void elem_vstore(void *p, HVX_Vector v) { *(elem_vvec1 *)p = v; }
static inline uint32_t elem_fbits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float elem_frd32(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline HVX_Vector elem_splatf(float f) { return Q6_V_vsplat_R((int32_t)elem_fbits(f)); }

/* ---------- scalar helpers (also used for tails and RMSNorm scale) ---------- */
/* Reciprocal: bit-seed + 3 Newton iterations (E5 srecip). */
float elem_recip_f32(float d);
/* rsqrt: bit-seed + 3 Newton iterations; returns 0 for m<=0/NaN instead of
 * propagating a magic-seed NaN (RMSNorm zero-vector guard). */
float elem_rsqrt_f32(float m);
/* exp2: range-reduce n=round(z) via trunc+frac-adjust (NOT the 2^23 magic
 * round -- W2 measured that wrong on-device), degree-7 Taylor for 2^f on
 * f in [-0.5,0.5], exponent reconstruction. z clamped to [-126,126]
 * (saturates outside; sigmoid arguments in production never exceed this
 * after the -g*log2e scaling below -- see E5 exp2 sweep, interior maxrel
 * 9.4e-8 over [-126,126]). */
float elem_exp2_f32(float z);
float elem_sigmoid_f32(float g);
/* Vector exp2 / sigmoid / reciprocal (no HVX exp/div intrinsics on v81). */
HVX_Vector elem_exp2_hvx(HVX_Vector z);
HVX_Vector elem_sigmoid_hvx(HVX_Vector g);
HVX_Vector elem_recip_hvx(HVX_Vector d);

/* ---------- W3: RMSNorm ---------- */
/* inv = 1/sqrt(mean(x^2)+eps), exactly the scale in the Slice-B formula.
 * Two-phase split enables the act-prep fusion (plan W3 "fuse into
 * act-prep where possible"): a Slice-C act-prep pass can call this once,
 * then fold (inv*gamma[i]) into its own per-element input read while it
 * quantizes/permutes, avoiding a separate normalized-f32 round-trip.
 * Standalone callers use elem_rmsnorm() below. */
float elem_rmsnorm_inv(const float *x, uint32_t n, float eps);
/* out[i] = x[i] * inv * gamma[i]. out may alias x (in-place). */
void elem_rmsnorm_apply(const float *x, const float *gamma, float *out,
                        uint32_t n, float inv);
/* Full RMSNorm: out = x * elem_rmsnorm_inv(x,n,eps) * gamma. out==x OK. */
void elem_rmsnorm(const float *x, const float *gamma, float *out,
                  uint32_t n, float eps);

/* ---------- W3 act-prep fusion (M4-3fix C3): RMSNorm -> Q8 act ----------
 * Fused form of the two-phase API for quantized GEMV act-prep (plan W3
 * "fuse into act-prep where possible"): computes inv ONCE, then for
 * each element computes y[i] = x[i]*inv*gamma[i] in-register (the same
 * association as elem_rmsnorm_apply) and quantizes it per the W2/host
 * convention (asc = amax(y)/127, qa = clamp(round_half_away(y/asc),
 * +-127), natural element order), WITHOUT materializing a normalized
 * f32 act buffer for the quantizer to re-read. out_y (if non-NULL)
 * receives that same y[i] stream for callers that also need the true
 * F32A-class staging source; out_y may alias x (per-element RHS is
 * fully evaluated before qa/y stores of that element).
 * Rounding uses a true scalar division y/asc + manual
 * trunc+frac half-away adjust, i.e. exactly the scalar-exact semantics
 * W2's guard band redoes (gemv_kernels.c w2_quant32 danger lanes) and
 * C lroundf defines; the W2 vector recip fast path is bit-equivalent
 * under that guard band by W2's own proof/sweep. All-zero y
 * (zero x, zero gamma, or eps==0 with zero x) -> asc==0, qa all zero
 * (the W2/host all-zero-act convention). stats (if non-NULL) receives
 * {inv, amax(y), asc}. Returns 0 on success, <0 on NULL x/gamma/qa
 * with n>0 (nothing written in the error case beyond maybe stats
 * zeroing -- callers must check the return). n==0 is a no-op success
 * with zeroed stats. Alias note: qa must not overlap x/gamma/out_y;
 * gamma must not overlap x[out-of-place is the caller's staging].
 * Slice-C integration (concrete hook points, the elem_hvx harness):
 *  - Q8L/natural qa staging: feed this function's qa words into the
 *    existing W2 packing permutations (gemv_kernels.c w2_prep_quant).
 *  - T1152/T1024 broadcast staging: fold (inv and gamma) into
 *    w2_quant32's vector load instead (v = load(x)*splat(inv)*load(g)),
 *    with amax taken over the normalized chunk; asc/asum then follow
 *    W2 exactly. This function is the scalar-exact reference for
 *    that vector form.
 *  - F32A/F16A classes: fusion = elem_rmsnorm_apply (two-phase) as the
 *    act source; w2_prep_f32/w2_prep_f16 then splat the normalized
 *    values directly (no separate apply-to-DDR round-trip needed
 *    when Slice-C stages act in VTCM). */
typedef struct {
    float inv;  /* 1/sqrt(mean(x^2)+eps) */
    float amax; /* max |x[i]*inv*gamma[i]| (0 if n==0 or all-zero) */
    float asc;  /* amax/127 (0 if amax==0) */
} elem_rmsnorm_actprep_stats;
int32_t elem_rmsnorm_actprep_q8(const float *x, const float *gamma,
                                int8_t *qa, uint32_t n, float eps,
                                elem_rmsnorm_actprep_stats *stats,
                                float *out_y);

/* ---------- W4: RoPE (llama pairs) ---------- */
/* Trig source layout (production): host-built f32 tables, one position at
 * a time, shared by every q/k head rotated at that position:
 *   cos_tab[i] = (f32)cos((double)pos * freq_i)
 *   sin_tab[i] = (f32)sin((double)pos * freq_i),  i in [0, hd/2)
 *   freq_i = pow((double)theta, -(double)(2*i)/(double)hd)
 * For hd=128 that is 64 pairs = 512B per position (256B cos + 256B sin),
 * carried in the opbatch/arena slot (plan sec.4.2 W4) or precomputed
 * host-side for a position range. Host double trig keeps the angle exact
 * at any pos (E5: table arm relmax 7.1e-8 at pos 0..8191, and the table
 * mechanism itself has no pos degradation -- probe verifies pos>8191).
 * The kernels below consume such tables; they never compute trig. */
void elem_rope_apply_table(float *v, uint32_t n_head, uint32_t head_dim,
                           const float *cos_tab, const float *sin_tab);
/* f32 self-trig variant (E5 ssincos: float range reduction + quadrant +
 * Taylor). RETAINED ONLY as a <=8191 convenience: E5 measured relmax
 * growing ~linearly with pos (2.6e-6 @127 -> 2.5e-4 @8191) because f32
 * range reduction of ang=pos*freq loses mantissa bits.
 * M4-3fix C1 (runtime guard): returns ELEM_ROPE_ERR_POS_LIMIT when
 * pos > ELEM_ROPE_SELFTRIG_POS_MAX (8191) and leaves v BIT-UNTOUCHED
 * (the guard runs before any read/write of v and before any trig),
 * ELEM_ROPE_ERR_BAD_ARG for NULL v/freq, ELEM_ROPE_ERR_BAD_DIM for
 * head_dim/2 == 0 or > 1024, else ELEM_ROPE_OK after rotating in
 * place. Callers MUST check the return; a non-zero return means "not
 * rotated" -- fall back to elem_rope_apply_table with a host-built
 * table (the only production trig source). The previous void API had
 * no guard and silently produced degraded trig for pos>8191
 * (2.68e-3 relmax @131072, M4-3 review C1); the signature change is
 * safe because this TU is uncalled by shipped e1 code (probe-only
 * caller, updated in the same commit). freq[] is f32
 * theta^(-2i/hd) (host supplied). */
int32_t elem_rope_apply_selftrig_f32(float *v, uint32_t n_head, uint32_t head_dim,
                                     const float *freq, uint32_t pos);

/* ---------- W5: SwiGLU ---------- */
/* out[i] = silu(gate[i]) * up[i] via the exp2 sigmoid. out may alias
 * gate (silu-out-over-gate reuse, plan sec.4.4) or up. */
void elem_swiglu(const float *gate, const float *up, float *out, uint32_t n);

/* ---------- W6: residual add + GEMV-epilogue fuse primitives ---------- */
/* Standalone forms (bounds the unfused pass; production form fuses). */
void elem_residual_add(const float *a, const float *b, float *out, uint32_t n);
void elem_residual_add_inplace(float *a, const float *b, uint32_t n); /* a+=b */
/* Fused-epilogue primitives for the M4-1 engine/gemv_kernels integration:
 * the tiled_*_run kernels finish each 32-row strip with a store of the
 * HVX accumulator vacc to oV (VTCM scratch), e.g.
 *     if (cnt==32) { *(HVX_Vector *)(oV+r0) = vacc; }
 * Slice C replaces that store in the *fused* call sites (attn-output
 * x+=o and ffn-down x+=down) with one of (resid = hidden-state pointer
 * at the same row offset, vacc = the GEMV accumulator):
 *     elem_epilogue_add_resid_vacc(vacc, resid + r0)            // x += o
 *     elem_epilogue_resid_plus_scaled(resid + r0, vacc, scale)  // x += scale*o
 * i.e. the residual vector (VTCM-resident hidden state) is loaded once,
 * added to the accumulator in a register, and the plain oV store carries
 * the sum -- no extra DDR pass and no change to any existing kernel body
 * until Slice C opts a call site in. The scalar-tail equivalents are
 * elem_residual_add_inplace() on the oV row after the store. */
static inline HVX_Vector elem_epilogue_add_resid_vacc(HVX_Vector vacc, const float *resid32) {
    return Q6_Vsf_vadd_VsfVsf(vacc, elem_vload(resid32));
}
static inline HVX_Vector elem_epilogue_resid_plus_scaled(const float *resid32,
                                                          HVX_Vector vacc, float scale) {
    return Q6_Vsf_vadd_VsfVsf(elem_vload(resid32),
                              Q6_Vsf_vmpy_VsfVsf(vacc, elem_splatf(scale)));
}
/* M4-3fix C2: array forms of the epilogue primitives above (the
 * primitives themselves remain the Slice-C GEMV-store hook; these
 * wrappers are the probe/DDR-resident form and apply the primitives
 * per 32-wide chunk with exact scalar tails). vacc is the GEMV
 * accumulator output (the o/down vector), resid is the hidden state:
 *   elem_epilogue_resid_add_fused:    out[i] = vacc[i] + resid[i]
 *   elem_epilogue_resid_scaled_fused: out[i] = resid[i] + scale*vacc[i]
 * out may alias vacc or resid (each chunk / element is fully loaded
 * or evaluated before its store). Unfused equivalents for dump
 * parity: elem_residual_add, and store-of-scaled-vacc followed by
 * elem_residual_add_inplace (fused and unfused are bit-identical:
 * same mul, same add, add commutativity is exact in IEEE f32). */
void elem_epilogue_resid_add_fused(const float *vacc, const float *resid,
                                   float *out, uint32_t n);
void elem_epilogue_resid_scaled_fused(const float *resid, const float *vacc,
                                      float scale, float *out, uint32_t n);

#ifdef __cplusplus
}
#endif
#endif /* ENGINE_ELEM_HVX_H */
