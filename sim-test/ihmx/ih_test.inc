/* TEST ONLY (never in the shared branch): integer products of the matrix unit, see sim-test/ihmx */
#include "ih_case.h"
static struct { struct ih_case k; uint8_t *v; int on; uint64_t t; } ih;
#define IH_L(A, W) for (uint32_t t = 0; t < k->kt; t += 32u) { const uint32_t n = k->kt - t < 32u ? k->kt - t : 32u, ar = 2048u * n - 1u, wb = n * k->wgt_step, wr = ((wb - 128u) & ~127u) | 0x7Fu; \
    asm volatile("{ activation.ub = mxmem(%0, %1)" A "\n weight." W " }" :: "r"(a + t * 2048u), "r"(ar), "r"(w + t * k->wgt_step), "r"(wr) : "memory"); } break
#define IH_BK(c) do { if (k->banks == 4u) asm volatile("bias = mxmem2(%0)" :: "r"((uint32_t)(uintptr_t)(v + IH_BIAS + ((c) >> 12 & 3u) * 256u)) : "memory"); } while (0) /* the bank a cvt names, loaded right before it */
#define IH_CS(C, S) IH_BK(c0); asm volatile(C :: "r"(c0) : "memory"); asm volatile(S :: "r"(o), "r"(rt) : "memory"); IH_BK(c1); asm volatile(C :: "r"(c1) : "memory"); asm volatile(S :: "r"(o + 2048u), "r"(rt) : "memory"); \
    if (c2) { IH_BK(c2); asm volatile(C :: "r"(c2) : "memory"); asm volatile(S :: "r"(o + 4096u), "r"(rt) : "memory"); } if (c3) { IH_BK(c3); asm volatile(C :: "r"(c3) : "memory"); asm volatile(S :: "r"(o + 6144u), "r"(rt) : "memory"); } break
static __attribute__((noinline)) void ih_mul(const struct ih_case *k, uint8_t *v) {
    const uint8_t *a = v, *w = v + IH_WGT; uint8_t *o = v + 0x200000u; const uint32_t c0 = k->ctrl[0], c1 = k->ctrl[1], c2 = k->ctrl[2], c3 = k->ctrl[3], rt = k->out_rt;
    if (k->load == 20u) asm volatile("mxclracc.hf" ::: "memory"); else asm volatile("mxclracc" ::: "memory");
    switch (k->load) {
    case 0: IH_L(":deep", "b = mxmem(%2, %3)");
    case 1: IH_L(":deep:cm", "b = mxmem(%2, %3)");
    case 2: IH_L(":deep", "b = mxmem(%2, %3):deep");
    case 3: IH_L(":deep:cm", "b = mxmem(%2, %3):deep");
    case 4: IH_L(":deep", "n = mxmem(%2, %3):2x");
    case 5: IH_L(":deep:cm", "n = mxmem(%2, %3):2x");
    case 6: IH_L(":deep", "n = mxmem(%2, %3):2x:deep");
    case 7: IH_L(":deep:cm", "n = mxmem(%2, %3):2x:deep");
    case 8: IH_L(":deep", "n = mxmem(%2, %3)");
    case 9: IH_L(":deep:cm", "n = mxmem(%2, %3)");
    default: for (uint32_t t = 0; t < k->kt; t += 32u) { const uint32_t n = k->kt - t < 32u ? k->kt - t : 32u, r = 2048u * n - 1u; asm volatile("{ activation.hf = mxmem(%0, %1):deep\n weight.hf = mxmem(%2, %1) }" :: "r"(a + t * 2048u), "r"(r), "r"(w + t * 2048u) : "memory"); }
    }
    switch (k->store) {
    case 0: IH_CS("cvt.ub = acc(%0)", "mxmem(%0, %1):cm = cvt");
    case 1: IH_CS("cvt.ub = acc(%0)", "mxmem(%0, %1) = cvt");
    case 2: IH_CS("cvt.uh = acc(%0):2x1", "mxmem(%0, %1):cm = cvt");
    case 3: IH_CS("cvt.uh = acc(%0):2x1", "mxmem(%0, %1) = cvt");
    case 4: IH_CS("cvt.uh = acc(%0):2x2", "mxmem(%0, %1):2x2 = cvt");
    case 5: asm volatile("mxmem(%0, %1):after.uh = acc:2x1" :: "r"(o), "r"(rt) : "memory"); break;
    case 6: asm volatile("mxmem(%0, %1):after:sat.uh = acc:2x1" :: "r"(o), "r"(rt) : "memory"); break;
    default: asm volatile("mxmem(%0, %1):after.hf = acc" :: "r"(o), "r"(0u) : "memory");
    }
}
static int sc3_ih_share(struct sc3_ctx *c, uint32_t tid) {
    if (tid < SC3_PPL_HVX) return 0;
    if (HAP_compute_res_hmx_lock(c->vtcm_rctx) != 0) return -42;
    for (uint32_t b = 0; b < 4u; b++) { const uint32_t ad = (uint32_t)(uintptr_t)(ih.v + IH_BIAS + b * 256u), w = ih.k.banks; /* 0: four by the address's low bits; 1: bias = mxmem, the first only; 2: mxmem, four; 3 and 4: the first, without bits */
        if (w == 0u) asm volatile("bias = mxmem2(%0)" :: "r"(ad | b) : "memory");
        else if (w == 2u) asm volatile("bias = mxmem(%0)" :: "r"(ad | b) : "memory");
        else if (!b) { if (w == 1u) asm volatile("bias = mxmem(%0)" :: "r"(ad) : "memory"); else asm volatile("bias = mxmem2(%0)" :: "r"(ad) : "memory"); } }
    ih_mul(&ih.k, ih.v); asm volatile("syncht" ::: "memory"); const uint64_t t0 = HAP_perf_get_qtimer_count(); for (uint32_t i = 0; i < ih.k.reps; i++) ih_mul(&ih.k, ih.v); asm volatile("syncht" ::: "memory"); ih.t = HAP_perf_get_qtimer_count() - t0;
    HAP_compute_res_hmx_unlock(c->vtcm_rctx); return 0;
}
int sc3_ih_run(struct sc3_ctx *c, uint32_t cap) {
    const struct sc3_header *hdr = c->hdr; uint8_t *x = (uint8_t *)SC3_S_PTR(c, SC3_PP_X_OFF(hdr)), *y = (uint8_t *)SC3_S_PTR(c, SC3_PP_Y_OFF(hdr, cap, cap)); if (c->pool_created != SC3_P3_NWORKERS || c->nth != SC3_PPL_HVX + 1u || c->vtcm_size < 0x800000u) return -38;
    sc3_lean_in(x, IH_END); memcpy(&ih.k, x, sizeof ih.k); const struct ih_case *k = &ih.k; if (!k->kt || k->kt > 64u || k->reps > 100000u || k->wgt_step > 4096u || k->load > 20u || k->store > 7u) return -77;
    ih.v = c->vtcm_base; memcpy(ih.v, x + IH_ACT, 64u * 2048u); memcpy(ih.v + IH_WGT, x + IH_WGT, 64u * 4096u); memcpy(ih.v + IH_BIAS, x + IH_BIAS, 1024u); memset(ih.v + 0x200000u, 0xEE, 8192u);
    qurt_mem_cache_clean((qurt_addr_t)0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE);
    ih.on = 1; sc3_moe_pool_wake(c); const int rc = sc3_tok_phase(c, 49u); atomic_store_explicit(&c->pool_active, 0u, memory_order_release); ih.on = 0; c->last_act_mode = 0u;
    struct ih_out z = { ih.t, (uint32_t)rc, 0 }; memcpy(y, &z, sizeof z); memcpy(y + 256, ih.v + 0x200000u, 8192u); sc3_lean_out(y, 256u + 8192u); return rc;
}
