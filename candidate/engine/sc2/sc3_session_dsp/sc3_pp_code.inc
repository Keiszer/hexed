/* SC3_FEW_STEPS: the code of the steps of a check asked for ahead. Included by sc3session_impl.c before sc3_pp_session.inc.
 * A check runs every step's code once a layer; in between the state of a GDN layer (2 MB, read through the cache) or an emptied cache throws it out, and each line of 128 bytes then costs about 200 ns, one after
 * the other (NPU 2026-12-27, SC3_FEW_CODE). A mix lasts long enough to bring the next step's code, and the main thread asks for the mix's own when it has emptied the cache.
 * A piece: lines from a function that other files can see; the code of a file lies together. sim-test/checkgap/code.py checks a finished library: every function named behind a piece lies in a piece of its step.
 * Only hints: a wrong place costs time, never a result. One request a thread, since a second one may replace the first. */
struct sc3_code { const void *at; uint32_t from, n; };
enum { SC3_CODE_NONE, SC3_CODE_MIX, SC3_CODE_ATT, SC3_CODE_EXP, SC3_CODE_GDN }; /* GDN has a bit of its own, SC3_FEW_GDN_CODE */
#ifdef SC3_PP_SMALL_SWITCH
extern void sc3_ib_752(const void *, void *, uint32_t, void *, uint32_t) __attribute__((visibility("hidden"))); /* sc3_ib_loops.inc, through sc3_quasar_kern.c */
static void sc3_code_ahead(uint32_t step, uint32_t part) {
#define AT(f) (const void *)(uintptr_t)(f)
    static const struct sc3_code
        mix[] = { { AT(sc3_pph_kind), 0, 90 } }, /* sc3_pph_kind few_down few_strips sc3_pph_poll */
        att[] = { { AT(sc3_ppe_score_reset), 0, 120 }, /* sc3_ppe_score_poll sc3_ppe_mat_poll sc3_ppe_share hk_pair */
                  { AT(sc3_ppa_reset), 0, 96 }, { AT(sc3_ppa_reset), 96, 96 }, { AT(sc3_ppa_reset), 192, 92 }, /* sc3_ppa_poll_lists step matrix plan_blocks ai_soft ai_gate ai_group list_load list_tile plan_sets */
                  { AT(sc3_ppx_reset), 0, 126 } }, /* sc3_pxf_poll sc3_pxf_reset hmx_int push_chunk feed act_share */
        ex[] = { { AT(sc3_moef_poll), 0, 64 }, { AT(sc3_moef_poll), 64, 60 }, /* sc3_moef_poll sc3_moef_step stage_few router_few swiglu_few sc3_moef_run */
                 { AT(sc3_moeu_gu_strip), 0, 26 }, /* sc3_moeu_gu_strip sc3_moeu_gu_mul sc3_moeu_x sc3_moeu_h sc3_moeu_gu sc3_moeu_dn */
                 { AT(sc3_moeo_pick), 0, 10 } }, /* sc3_moeo_pick */
        gdn[] = { { AT(sc3_ppl_reset), 0, 32 }, /* sc3_ppl_reset sc3_ppl_poll prepare early_load early_set next_load */
                  { AT(sc3_pxf_reset), 0, 96 }, /* sc3_pxf_poll act_share few_to few_ask few_unit */
                  { AT(sc3_ib_752), 0, 161 }, /* sc3_ib_752 sc3_ib_756 sc3_ib_753 */
                  { AT(sc3_qk_bytes), 143, 53 }, /* ib_strips_756 sc3_qk_bytes_few ib_few_752 ib_few_753 */
                  { AT(sc3_ppl_ba_side), 0, 29 }, /* sc3_ppl_ba_side sc3_ppl_tiles */
                  { AT(sc3_ppl_conv_few), 0, 40 }, /* sc3_ppl_conv_few sc3_ppl_conv_ahead sc3_ppl_coef */
                  { AT(sc3_ppg_poll), 0, 38 }, /* sc3_ppg_poll */
                  { AT(sc3_ppg_poll), 76, 51 } }; /* few_in few_mid */
#undef AT
    static const struct { const struct sc3_code *p; uint32_t n; } all[] = { { NULL, 0 }, { mix, sizeof mix / sizeof *mix }, { att, sizeof att / sizeof *att }, { ex, sizeof ex / sizeof *ex }, { gdn, sizeof gdn / sizeof *gdn } };
    if (step > SC3_CODE_GDN || part >= all[step].n) return;
    const struct sc3_code *k = all[step].p + part; Q6_l2fetch_AP((void *)(((uintptr_t)k->at & ~(uintptr_t)127) + k->from * 128u), 128ull << 32 | 128u << 16 | k->n);
}
#endif
