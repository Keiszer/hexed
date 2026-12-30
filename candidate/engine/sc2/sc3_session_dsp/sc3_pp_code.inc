/* SC3_FEW_STEPS: the code of the steps of a check asked for ahead. Included by sc3session_impl.c before sc3_pp_session.inc.
 * A check runs every step's code once a layer; in between the state of a GDN layer (2 MB, read through the cache) or an emptied cache throws it out, and each line of 128 bytes then costs about 200 ns, one after
 * the other (NPU 2026-12-27, SC3_FEW_CODE). A mix lasts long enough to bring the next step's code, and the main thread asks for the mix's own when it has emptied the cache.
 * A piece: lines from a function that other files can see; the code of a file lies together. sim-test/checkgap/code.py checks a finished library: every function named behind a piece lies in a piece of its step.
 * Between the two pieces of sc3_ppe_score_reset lies hk_levels (9 KB), the row choice of long prompts, which no check needs.
 * SC3_BY(from v81 on, before): the same functions are longer or shorter in the library of an older chip, so its places differ (v79, 2026-12-28). code_spans.py reads the ones of the library it checks.
 * SC3_ALL(with the steps of any model, without): SC3_STEPS puts functions between the ones of a check (v81 and v79, 2026-12-29).
 * Only hints: a wrong place costs time, never a result. One request a thread, since a second one may replace the first. */
struct sc3_code { const void *at; uint32_t from, n; };
#if __HEXAGON_ARCH__ >= 81
#define SC3_BY(v81, v79) v81
#else
#define SC3_BY(v81, v79) v79
#endif
#ifdef SC3_STEPS
#define SC3_ALL(with, without) with
#else
#define SC3_ALL(with, without) without
#endif
enum { SC3_CODE_NONE, SC3_CODE_MIX, SC3_CODE_ATT, SC3_CODE_EXP, SC3_CODE_GDN }; /* GDN has a bit of its own, SC3_FEW_GDN_CODE */
#ifdef SC3_PP_SMALL_SWITCH
extern void sc3_ib_752(const void *, void *, uint32_t, void *, uint32_t) __attribute__((visibility("hidden"))); /* sc3_ib_loops.inc, through sc3_quasar_kern.c */
static void sc3_code_ahead(uint32_t step, uint32_t part) {
#define AT(f) (const void *)(uintptr_t)(f)
    static const struct sc3_code
        mix[] = { { AT(sc3_pph_kind), 0, 90 } }, /* sc3_pph_kind few_down few_strips sc3_pph_poll */
        att[] = { { AT(sc3_ppe_score_reset), 100, SC3_BY(91, 93) }, /* sc3_ppe_mat_poll sc3_ppe_share hk_pair */
                  { AT(sc3_ppe_score_reset), 0, 24 }, /* sc3_ppe_score_poll hk_queries */
                  { AT(sc3_ppa_reset), 0, 96 }, { AT(sc3_ppa_reset), 96, 96 }, { AT(sc3_ppa_reset), 192, SC3_BY(195, 203) }, /* sc3_ppa_poll_lists step matrix plan_blocks ai_soft ai_gate ai_group list_load list_tile plan_sets */
                  { AT(sc3_ppx_reset), 0, SC3_ALL(140, 131) } }, /* sc3_pxf_poll sc3_pxf_reset sc3_pxf_reset_any hmx_int push_chunk feed act_share */
        ex[] = { { AT(sc3_moef_poll), 0, 64 }, { AT(sc3_moef_poll), 64, 66 }, /* sc3_moef_poll sc3_moef_step stage_few router_few swiglu_few sc3_moef_run */
                 { AT(sc3_moeu_gu_strip), 0, 26 }, /* sc3_moeu_gu_strip sc3_moeu_gu_mul sc3_moeu_x sc3_moeu_h sc3_moeu_gu sc3_moeu_dn */
                 { AT(sc3_moeo_pick), 0, 10 } }, /* sc3_moeo_pick */
        gdn[] = { { AT(sc3_ppl_reset), 0, SC3_BY(32, 33) }, /* sc3_ppl_reset sc3_ppl_poll prepare early_load early_set next_load */
                  { AT(sc3_pxf_reset), 0, SC3_BY(SC3_ALL(104, 102), 105) }, /* sc3_pxf_poll act_share few_to few_ask few_unit */
                  { AT(sc3_ib_752), 0, 161 }, /* sc3_ib_752 sc3_ib_756 sc3_ib_753 */
                  { AT(sc3_qk_bytes), SC3_BY(SC3_ALL(176, 158), SC3_ALL(170, 151)), SC3_BY(75, 65) }, /* ib_strips_756 sc3_qk_bytes_few sc3_qk_bytes_kept ib_few_752 ib_kept_752 ib_few_753 */
                  { AT(sc3_ppl_ba_side), 0, SC3_BY(34, 35) }, /* sc3_ppl_ba_side sc3_ppl_tiles */
                  { AT(sc3_ppl_conv_few), 0, SC3_BY(SC3_ALL(118, 42), SC3_ALL(76, 52)) }, /* sc3_ppl_conv_few norms_few sc3_ppl_conv_ahead sc3_ppl_coef */
                  { AT(sc3_ppg_poll), 0, SC3_BY(SC3_ALL(39, 38), 38) }, /* sc3_ppg_poll */
                  { AT(sc3_ppg_poll), SC3_BY(SC3_ALL(134, 88), 88), SC3_BY(SC3_ALL(84, 45), 48) } }; /* few_in4 few_mid4 */
#undef AT
    static const struct { const struct sc3_code *p; uint32_t n; } all[] = { { NULL, 0 }, { mix, sizeof mix / sizeof *mix }, { att, sizeof att / sizeof *att }, { ex, sizeof ex / sizeof *ex }, { gdn, sizeof gdn / sizeof *gdn } };
    if (step > SC3_CODE_GDN || part >= all[step].n) return;
    const struct sc3_code *k = all[step].p + part; Q6_l2fetch_AP((void *)(((uintptr_t)k->at & ~(uintptr_t)127) + k->from * 128u), 128ull << 32 | 128u << 16 | k->n);
}
#endif
#ifdef SC3_ONE /* sc3_one.inc: single tokens */
static uint32_t sc3_one_piece(uint32_t step, uint32_t k, const void **at) {
#define AT(f) (const void *)(uintptr_t)(f)
    static const struct sc3_code
        one_start[] = { { AT(sc3_hc_opt_down_finish), 0, 100 }, /* sc3_hc_opt_down_finish sc3_hc_early_down sc3_hc_early_up sc3_hc_early_sum */
                        { AT(sc3_chain_run), 0, SC3_ALL(51, 40) }, /* sc3_chain_run */
                        { AT(sc3_gdn_early_plan), 0, 5 } }, /* sc3_gdn_early_plan */
        one_gdn[] = { { AT(sc3_gdn_opt2_prefetch), 0, 45 }, /* sc3_gdn_opt2_prefetch sc3_gdn_opt2_prefetch_ring sc3_gdn_opt_ba_gate_worker bf16_rows4 q80_rows4 sc3_gdn_opt_conv_norm_worker */
                      { AT(sc3_gdn_lazy_take), 0, SC3_BY(35, 36) }, /* sc3_gdn_lazy_take sc3_gdn_lazy_ahead sc3_gdn_lazy_fold sc3_gdn_lazy_step sc3_gdn_lazy_head */
                      { AT(sc3_gdn_early_share), 0, SC3_BY(17, 19) }, /* sc3_gdn_early_share */
                      { AT(sc3_qk_fifo_to), 0, SC3_BY(11, 14) }, /* sc3_qk_fifo_to sc3_qk_run_slots sc3_qk_run_init sc3_qk_run_push sc3_qk_run_take */
                      { AT(sc3_qk_strips), 0, SC3_BY(8, 5) }, /* sc3_qk_strips */
                      { AT(sc3_qk_strips), 323, SC3_BY(46, 47) }, /* strips_752 strips_753 strips_756 */
                      { AT(sc3_qk_act), SC3_BY(79, 78), 48 }, /* act_fast */
                      { AT(sc3_gdn_run_one_token), 0, 12 } }, /* sc3_gdn_run_one_token */
        one_exp[] = { { AT(sc3_moeo_pick), 0, SC3_BY(53, 59) }, /* sc3_moeo_pick sc3_moeo_step */
                      { AT(sc3_moeo_step), SC3_BY(53, 76), SC3_BY(18, 17) }, /* down_stream sc3_moeo_run meet */
                      { AT(sc3_moeo_step), SC3_BY(275, 296), 16 } }, /* next_share own_rows wait_share */
        one_att[] = { { AT(sc3_fa_early_share), 0, 75 }, /* sc3_fa_early_share */
                      { AT(sc3_fat_load), 0, 50 }, /* sc3_fat_load sc3_fae_load sc3_fat_take sc3_fak_move sc3_fat_rows */
                      { AT(sc3_fat_plan), 0, 24 }, /* sc3_fat_plan sc3_fak_plan */
                      { AT(sc3_fat_arrange), 0, 20 }, /* sc3_fat_arrange sc3_fat_query sc3_fat_scl sc3_fat_scores sc3_fat_sums */
                      { AT(sc3_fa_run_token), 0, 29 }, /* sc3_fa_run_token sc3_qsa_run_token */
                      { AT(sc3_qsa_hvx_commit), 0, 19 }, /* sc3_qsa_hvx_commit qsa_rmsnorm_rope128 */
                      { AT(sc3_qsa_opt_start), 0, SC3_BY(36, 37) }, /* sc3_qsa_opt_start sc3_qsa_opt_proj_worker sc3_qsa_blk_look sc3_qsa_blk_list sc3_qsa_blk_score_worker */
                      { AT(sc3_qsa_opt_finish), 0, 12 } }; /* sc3_qsa_opt_finish qsa8_finish */
#undef AT
#define L(l) { l, sizeof l / sizeof *l }
    static const struct { const struct sc3_code *p; uint32_t n; } all[SC3_ONE_STEPS] = { { NULL, 0 }, L(one_start), L(one_gdn), L(one_exp), L(one_att) };
#undef L
    _Static_assert(sizeof one_gdn <= 8u * sizeof *one_gdn && sizeof one_exp <= (8u - SC3_ONE_KERN) * sizeof *one_exp && sizeof one_att <= 8u * sizeof *one_att, "a piece a thread");
    if (step >= SC3_ONE_STEPS || k >= all[step].n) return 0u;
    const struct sc3_code *p = all[step].p + k; *at = (const uint8_t *)((uintptr_t)p->at & ~(uintptr_t)127) + p->from * 128u; return p->n;
}
#endif
