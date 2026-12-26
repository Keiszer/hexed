/* Included by sc3session_impl.c: the control side of sc3_moe_two.h. */
struct sc3_moe2_route_ctx { struct sc3_ctx *c; const struct sc3_moe_layer *ml; };
static int sc3_moe2_route_cb(void *p) {
    const struct sc3_moe2_route_ctx *a = p; struct sc3_ctx *c = a->c; struct sc3_moe2 *o = &c->moe2; int rc;
    for (uint32_t i = 0; i < o->ne; i++) {
        const uint64_t e = o->expert[i];
        if (e >= a->ml->n_experts) return -77;
        if ((rc = sc3_moe_slice_va(c, &c->hdr->desc[a->ml->gate_desc], e * a->ml->stride_gate, &o->gate[i])) != 0 ||
            (rc = sc3_moe_slice_va(c, &c->hdr->desc[a->ml->up_desc], e * a->ml->stride_up, &o->up[i])) != 0 ||
            (rc = sc3_moe_slice_va(c, &c->hdr->desc[a->ml->down_desc], e * a->ml->stride_down, &o->down[i])) != 0) return rc;
    }
    return 0;
}
/* 1 if the layer can take two tokens per pass; its formats are then in c->moe2.mode */
static int sc3_moe_pair_ok(struct sc3_ctx *c, const struct sc3_moe_layer *ml) {
    const uint32_t di[7] = { ml->router_desc, ml->gate_desc, ml->up_desc, ml->down_desc, ml->shexp_gate_desc, ml->shexp_up_desc, ml->shexp_down_desc };
    if (ml->layout_tag != 1u || ml->n_experts != 256u || ml->topk != SC3_MOEP_TOPK) return 0;
    for (uint32_t k = 0; k < 7u; k++) c->moe2.mode[k] = c->hdr->desc[di[k]].mode;
    return sc3_moe2_ok(c->moe2.mode, c->vtcm_size);
}
/* Two tokens through one layer that sc3_moe_pair_ok accepted, workers awake. probs is scratch, 256 floats each. On an error both results are undefined. */
static int sc3_moe_run_pair(struct sc3_ctx *c, const struct sc3_moe_layer *ml, const float *const x[2], float *const logits[2], float *const probs[2], float *const out[2]) {
    const struct sc3_header *hdr = c->hdr; struct sc3_moe2 *o = &c->moe2; int rc;
    struct sc3_moe2_route_ctx a = { .c = c, .ml = ml };
    if (c->pool_created != SC3_P3_NWORKERS || c->nth != SC3_MOEP_NTH || SC3_P3_NWORKERS + 1u != SC3_MOEP_NTH) return -38;
    for (uint32_t t = 0; t < 2u; t++) {
        if ((((uintptr_t)x[t] | (uintptr_t)logits[t] | (uintptr_t)probs[t] | (uintptr_t)out[t]) & 127u) != 0) return -77;
        o->x[t] = x[t]; o->logits[t] = logits[t]; o->probs[t] = probs[t]; o->out[t] = out[t];
    }
    o->vtcm = c->vtcm_base; o->sync.route = sc3_moe2_route_cb; o->sync.ctx = &a;
    o->gate_vec = (const float *)(c->arena_base[ml->shexp_gate_arena] + ml->shexp_gate_vec_off);
    if ((rc = sc3_moe_slice_va(c, &hdr->desc[ml->router_desc], 0, &o->router)) != 0 || (rc = sc3_moe_slice_va(c, &hdr->desc[ml->shexp_gate_desc], 0, &o->sh_gate)) != 0 ||
        (rc = sc3_moe_slice_va(c, &hdr->desc[ml->shexp_up_desc], 0, &o->sh_up)) != 0 || (rc = sc3_moe_slice_va(c, &hdr->desc[ml->shexp_down_desc], 0, &o->sh_down)) != 0) return rc;
    sc3_moe2_reset(o);
    rc = sc3_tok_phase(c, 33u);
    c->last_act_mode = 0u; /* the block overwrote any staged act in VTCM */
    return rc;
}
/* Tokens t and t + 1 of the token loop's buffers, which the block reads and writes directly. ticks: half of the pass each. */
static int sc3_moe_loop_pair(struct sc3_ctx *c, const struct sc3_moe_layer *ml, uint32_t t) {
    const struct sc3_header *hdr = c->hdr;
    const float *act = (const float *)SC3_S_PTR(c, SC3_MOE_TL_ACT_OFF(hdr)) + (size_t)t * 2048u;
    float *lg = (float *)SC3_S_PTR(c, SC3_MOE_TL_LOGITS_OFF(hdr)) + (size_t)t * 256u, *y = (float *)SC3_S_PTR(c, SC3_MOE_TL_OUT_OFF(hdr)) + (size_t)t * 2048u, *pr = (float *)SC3_S_PTR(c, hdr->raw_resid_off);
    uint64_t *rt = (uint64_t *)SC3_S_PTR(c, SC3_MOE_TL_RTICKS_OFF(hdr)), *tt = (uint64_t *)SC3_S_PTR(c, SC3_MOE_TL_TICKS_OFF(hdr));
    const uint64_t t0 = HAP_perf_get_qtimer_count();
    const int rc = sc3_moe_run_pair(c, ml, (const float *const[2]){ act, act + 2048 }, (float *const[2]){ lg, lg + 256 }, (float *const[2]){ pr, pr + 256 }, (float *const[2]){ y, y + 2048 });
    if (rc) return rc;
    tt[t] = tt[t + 1u] = (HAP_perf_get_qtimer_count() - t0) / 2u + 1u; rt[t] = rt[t + 1u] = 0u;
    for (uint32_t k = 0; k < 2u; k++) {
        memcpy((uint32_t *)SC3_S_PTR(c, SC3_MOE_TL_IDS_OFF(hdr)) + (size_t)(t + k) * 8u, c->moe2.ids[k], 32u);
        memcpy((float *)SC3_S_PTR(c, SC3_MOE_TL_WGT_OFF(hdr)) + (size_t)(t + k) * 8u, c->moe2.wgt[k], 32u);
    }
    return 0;
}
