/* MoE layers with two tokens per pass against one at a time (needs a library with SC3_TWO_TOK), on a pack of consecutive layers.
 *   1. real inputs of consecutive tokens: results, router logits, chosen experts and weights byte for byte, for an even and an odd number of tokens
 *   2. refusals, and that the next request is right again
 *   3. DSP time per token inside the block: one token per pass, and two by how many distinct experts the pair needs
 * usage: <so> <pack dir> <ref file> <rounds> */
#define QUASAR_MAIN quasar_unused_main
#include "sc3_quasar_dev_main.c"
static int loop(uint32_t layer, uint32_t pos0, uint32_t M, uint32_t per, struct sc3_rsp *rsp) {
    struct sc3_req r = { .seq = S.seq++, .op = SC3_OP_QWEN4_MOE_TOKENLOOP, .flags = pos0, .magic = SC3_MAGIC_PKT, .token = layer, .pos = M, .mode = per };
    uint32_t fl = 0, nb = 0, len = 0; memset(rsp, 0, sizeof *rsp);
    if (dspqueue_write(S.q, 0, 0, NULL, sizeof r, (const uint8_t *)&r, 2000000u) || dspqueue_read(S.q, &fl, 0, &nb, NULL, sizeof *rsp, &len, (uint8_t *)rsp, 20000000u) || len != sizeof *rsp) { printf("TRANSPORT_FAIL\n"); exit(1); }
    last_dsp = (double)rsp->dsp_ticks / 19.2; if (last_dsp > 50 && n_clk < 8192) clk_mhz[n_clk++] = (double)rsp->reserved[0] / last_dsp;
    return rsp->status;
}
int main(int argc, char **argv) {
    if (argc != 5) return 2;
    const int rounds = atoi(argv[4]); lean = 1; if (rounds < 1 || rounds > 200) return 2;
    setvbuf(stdout, NULL, _IOLBF, 0); struct remote_rpc_control_unsigned_module um = { .domain = dom, .enable = 1 }; if (remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &um, sizeof um)) return 1;
    rpcmem_init(); if (qsetup(argv[1], argv[2], 0)) { printf("MOETOK_OVERALL=FAIL setup\n"); return 1; }
    uint32_t h[4]; int f = open(argv[3], O_RDONLY); if (f < 0) return 2; rd(f, h, 16, 0); ref_t = h[2]; if (h[0] != (uint32_t)first_blk || h[1] != (uint32_t)NL || ref_t < 4 || ref_t > 64) { printf("reference is for other layers\n"); return 2; }
    const size_t rn = (size_t)ref_t * (size_t)(2 * NL) * REC; ref = malloc(rn * 4); rd(f, ref, rn * 4, 16); close(f);
    if (H->stage_off < H->kv_k_off || H->stage_off - H->kv_k_off < SC3_MOE_TL_BYTES) { printf("MOETOK_OVERALL=FAIL no room for the loop's buffers\n"); return 1; }
    uint8_t *sb = S.b[3]; float *x = (float *)(sb + SC3_MOE_TL_ACT_OFF(H)); struct sc3_rsp r; const uint32_t T = ref_t & ~1u;
    struct { const char *n; uint8_t *p; size_t each; uint8_t *want; } A[4] = { { "results", sb + SC3_MOE_TL_OUT_OFF(H), 8192, 0 }, { "logits", sb + SC3_MOE_TL_LOGITS_OFF(H), 1024, 0 }, { "experts", sb + SC3_MOE_TL_IDS_OFF(H), 32, 0 }, { "weights", sb + SC3_MOE_TL_WGT_OFF(H), 32, 0 } };
    const uint64_t *tick = (const uint64_t *)(sb + SC3_MOE_TL_TICKS_OFF(H)), *rt = (const uint64_t *)(sb + SC3_MOE_TL_RTICKS_OFF(H)); for (int k = 0; k < 4; k++) A[k].want = malloc(T * A[k].each);
    for (int l = 0; l < NL; l++) {
        for (uint32_t t = 0; t < T; t++) memcpy(x + t * 2048u, rec(t, l, 1) + 8192, 8192);
        if (loop((uint32_t)l, 0, T, 0, &r)) QFAIL("layer %d one token status %d aux %u", l, r.status, r.aux);
        for (int k = 0; k < 4; k++) memcpy(A[k].want, A[k].p, T * A[k].each);
        for (uint32_t k = 0; k < T * 2048u; k++) if (!(fabsf(((float *)(void *)A[0].want)[k]) < 1e30f)) { QFAIL("layer %d result %u not finite", l, k); break; }
        uint32_t shared = 0; const uint32_t *id = (const uint32_t *)(void *)A[2].want; for (uint32_t t = 0; t < T; t += 2) for (int a = 0; a < 8; a++) for (int b = 0; b < 8; b++) shared += id[t * 8 + (uint32_t)a] == id[t * 8 + 8 + (uint32_t)b];
        for (uint32_t odd = 0; odd < 2; odd++) { /* odd: tokens 1..T-1, so other pairs and a last token alone */
            for (int k = 0; k < 4; k++) memset(A[k].p, 0xA5, T * A[k].each);
            memset(sb + SC3_MOE_TL_RTICKS_OFF(H), 0xA5, T * 8);
            if (loop((uint32_t)l, odd, T - odd, 2, &r)) QFAIL("layer %d two tokens status %d aux %u", l, r.status, r.aux);
            int d[4], paired = 0; for (int k = 0; k < 4; k++) { d[k] = memcmp(A[k].p + odd * A[k].each, A[k].want + odd * A[k].each, (T - odd) * A[k].each) != 0; if (d[k]) fails++; }
            for (uint32_t t = odd; t < T; t++) paired += rt[t] == 0;
            printf("SAME blk %d tokens %u paired %d: results differ %d logits %d experts %d weights %d\n", first_blk + l, T - odd, paired, d[0], d[1], d[2], d[3]);
        }
        for (int p = 0; p < 2; p++) { const float was = x[p * 2048 + 9]; x[p * 2048 + 9] = NAN; if (loop((uint32_t)l, 0, 2, 2, &r) != SC3_ST_GEMV_BAD || r.aux != 55u) QFAIL("layer %d NaN in token %d: status %d aux %u", l, p, r.status, r.aux); x[p * 2048 + 9] = was; }
        if (loop((uint32_t)l, 0, 4, 3, &r) != SC3_ST_BAD_ARG) QFAIL("three tokens per pass accepted");
        memset(A[0].p, 0xA5, 16384); if (loop((uint32_t)l, 0, 2, 2, &r) || memcmp(A[0].p, A[0].want, 16384)) QFAIL("layer %d is wrong after a refusal", l);
        /* every ordered pair of the first 8 inputs, so 8 to 16 distinct experts per pair */
        static double one[200 * 8], two[17][200 * 64]; int n1 = 0, n2[17] = { 0 }, nd[64]; const uint32_t E = T < 8 ? T : 8, np = E * E;
        for (uint32_t i = 0; i < np; i++) { const uint32_t a = i % E, b = i / E; int c = 16; for (int u = 0; u < 8; u++) for (int v = 0; v < 8; v++) c -= id[a * 8 + (uint32_t)u] == id[b * 8 + (uint32_t)v]; nd[i] = c; }
        for (int i = 0; i < rounds; i++) for (int q = 0; q < 2; q++) if ((q + i) & 1) {
            for (uint32_t k = 0; k < np; k++) { memcpy(x + 2 * k * 2048u, rec(k % E, l, 1) + 8192, 8192); memcpy(x + (2 * k + 1) * 2048u, rec(k / E, l, 1) + 8192, 8192); }
            if (loop((uint32_t)l, 0, 2 * np, 2, &r)) QFAIL("timing status %d aux %u", r.status, r.aux);
            for (uint32_t k = 0; k < np; k++) two[nd[k]][n2[nd[k]]++] = (double)tick[2 * k] / 19.2;
        } else {
            for (uint32_t t = 0; t < E; t++) memcpy(x + t * 2048u, rec(t, l, 1) + 8192, 8192);
            if (loop((uint32_t)l, 0, E, 0, &r)) QFAIL("timing status %d aux %u", r.status, r.aux);
            for (uint32_t t = 0; t < E; t++) one[n1++] = (double)tick[t] / 19.2;
        }
        qsort(one, (size_t)n1, 8, cmpd); printf("PAIRS blk %d us per token by distinct experts:", first_blk + l); for (int c = 8; c <= 16; c++) if (n2[c]) { qsort(two[c], (size_t)n2[c], 8, cmpd); printf(" %d=%.1f/%d", c, two[c][n2[c] / 2], n2[c]); } printf("\n");
        const struct sc3_moe_layer *m = (const struct sc3_moe_layer *)(S.b[0] + H->moe_tab_off) + l;
        printf("TIMING blk %d us per token: one=%.1f shared experts per real pair %.2f formats %d %d %d %d %d %d\n", first_blk + l, one[n1 / 2], (double)shared / (T / 2), (int)H->desc[m->gate_desc].mode, (int)H->desc[m->up_desc].mode, (int)H->desc[m->down_desc].mode, (int)H->desc[m->shexp_gate_desc].mode, (int)H->desc[m->shexp_up_desc].mode, (int)H->desc[m->shexp_down_desc].mode);
    }
    packet(SC3_OP_QUIT, 0, 0, 0, &r); int32_t sr = 0; uint32_t cr = 0, jr = 0; uint64 pk = 0; engine_iface_session_stop(S.h, &sr, &cr, &jr, &pk); dspqueue_close(S.q);
    for (int i = 0; i < n_ar; i++) fastrpc_munmap((int)dom, afd[i], ar[i], asz[i]);
    fastrpc_munmap((int)dom, S.fd[3], S.b[3], S.sz[3]); engine_iface_close(S.h); for (int i = 0; i < n_ar; i++) rpcmem_free(ar[i]); rpcmem_free(S.b[3]);
    if (n_clk) { qsort(clk_mhz, (size_t)n_clk, 8, cmpd); printf("CLOCK MHz n=%d min=%.0f p5=%.0f med=%.0f\n", n_clk, clk_mhz[0], clk_mhz[n_clk / 20], clk_mhz[n_clk / 2]); }
    printf("MOETOK_OVERALL=%s\n", fails ? "FAIL" : "PASS"); fflush(stdout); return fails != 0;
}
