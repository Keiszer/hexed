/* Hyper-connection mixes with two tokens per request against one at a time (needs a library with SC3_TWO_TOK), on a
 * pack of consecutive layers: both mix sites of every layer.
 *   1. real residuals of consecutive tokens: block input and scatter weights byte for byte, each token in both places
 *   2. refusals, and that the next request is right again
 *   3. DSP time of two one-token requests against one two-token request
 * usage: <so> <pack dir> <ref file> <rounds> */
#define QUASAR_MAIN quasar_unused_main
#include "sc3_quasar_dev_main.c"
static int mix_req(uint32_t site, uint32_t per, uint32_t flags, struct sc3_rsp *rsp) {
    struct sc3_req r = { .seq = S.seq++, .op = SC3_OP_QWEN4_HC, .flags = flags, .magic = SC3_MAGIC_PKT, .token = site, .mode = per };
    uint32_t fl = 0, nb = 0, len = 0; memset(rsp, 0, sizeof *rsp);
    if (dspqueue_write(S.q, 0, 0, NULL, sizeof r, (const uint8_t *)&r, 2000000u) || dspqueue_read(S.q, &fl, 0, &nb, NULL, sizeof *rsp, &len, (uint8_t *)rsp, 20000000u) || len != sizeof *rsp) { printf("TRANSPORT_FAIL\n"); exit(1); }
    last_dsp = (double)rsp->dsp_ticks / 19.2; if (last_dsp > 50 && n_clk < 8192) clk_mhz[n_clk++] = (double)rsp->reserved[0] / last_dsp;
    return rsp->status;
}
int main(int argc, char **argv) {
    if (argc != 5) return 2;
    const int rounds = atoi(argv[4]); lean = 1; if (rounds < 1 || rounds > 200) return 2;
    setvbuf(stdout, NULL, _IOLBF, 0); struct remote_rpc_control_unsigned_module um = { .domain = dom, .enable = 1 }; if (remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &um, sizeof um)) return 1;
    rpcmem_init(); if (qsetup(argv[1], argv[2], 0)) { printf("HCTOK_OVERALL=FAIL setup\n"); return 1; }
    uint32_t h[4]; int f = open(argv[3], O_RDONLY); if (f < 0) return 2; rd(f, h, 16, 0); ref_t = h[2]; if (h[0] != (uint32_t)first_blk || h[1] != (uint32_t)NL || ref_t < 4 || ref_t > 64) { printf("reference is for other layers\n"); return 2; }
    const size_t rn = (size_t)ref_t * (size_t)(2 * NL) * REC; ref = malloc(rn * 4); rd(f, ref, rn * 4, 16); close(f);
    if (SC3_HC_TOK_OFF(H) + SC3_HC_TOK_BYTES > H->x_off) { printf("HCTOK_OVERALL=FAIL no room for the second token\n"); return 1; }
    uint8_t *b = S.b[3], *t1 = b + SC3_HC_TOK_OFF(H); struct sc3_rsp r; const uint32_t E = ref_t < 8 ? ref_t : 8;
    float *res[2] = { (float *)(b + SC3_HC_RES_OFF(H)), (float *)t1 };
    float *x[2] = { (float *)(b + H->raw_act_f32_off), (float *)(t1 + SC3_HC_TOK_X) };
    float *inj[2] = { (float *)(b + SC3_HC_INJ_OFF(H)), (float *)(t1 + SC3_HC_TOK_INJ) };
    static float wx[8][2048], wi[8][4];
    for (int l = 0; l < NL; l++) for (int half = 0; half < 2; half++) {
        const uint32_t site = 2u * (uint32_t)l + (uint32_t)half; int dx = 0, di = 0;
        for (uint32_t t = 0; t < E; t++) { memcpy(res[0], rec(t, l, half), 32768); if (mix_req(site, 0, 0, &r)) QFAIL("site %u one token status %d aux %u", site, r.status, r.aux); memcpy(wx[t], x[0], 8192); memcpy(wi[t], inj[0], 16);
            for (int i = 0; i < 2048; i++) if (!(fabsf(wx[t][i]) < 1e30f)) { QFAIL("site %u result %d not finite", site, i); break; } }
        for (uint32_t a = 0; a < E; a++) { const uint32_t c = (a + 1u) % E, who[2] = { a, c }; /* every input first once and second once */
            for (int n = 0; n < 2; n++) { memcpy(res[n], rec(who[n], l, half), 32768); memset(x[n], 0xA5, 8192); memset(inj[n], 0xA5, 16); }
            if (mix_req(site, 2, 0, &r)) QFAIL("site %u two tokens status %d aux %u", site, r.status, r.aux);
            for (int n = 0; n < 2; n++) { dx += memcmp(x[n], wx[who[n]], 8192) != 0; di += memcmp(inj[n], wi[who[n]], 16) != 0; } }
        fails += dx + di;
        printf("SAME blk %d site %d pairs %u: block input differs %d scatter weights differ %d\n", first_blk + l, half, E, dx, di);
        for (int n = 0; n < 2; n++) { memcpy(res[0], rec(0, l, half), 32768); memcpy(res[1], rec(1, l, half), 32768); const float was = res[n][4097]; res[n][4097] = NAN;
            if (mix_req(site, 2, 0, &r) != SC3_ST_GEMV_BAD || r.aux != 55u) QFAIL("site %u NaN in token %d: status %d aux %u", site, n, r.status, r.aux);
            res[n][4097] = was; }
        if (mix_req(site, 3, 0, &r) != SC3_ST_BAD_ARG) QFAIL("three tokens accepted");
        if (mix_req(site, 2, 1, &r) != SC3_ST_BAD_ARG) QFAIL("two-token combine accepted");
        if (mix_req(site, 2, 0, &r) || memcmp(x[0], wx[0], 8192) || memcmp(x[1], wx[1], 8192)) QFAIL("site %u is wrong after a refusal", site);
        static double one[200 * 8], two[200 * 8]; int n1 = 0, n2 = 0;
        for (int i = 0; i < rounds; i++) for (int q = 0; q < 2; q++) if ((q + i) & 1) {
            for (uint32_t a = 0; a < E; a++) { memcpy(res[0], rec(a, l, half), 32768); memcpy(res[1], rec((a + 1u) % E, l, half), 32768); if (mix_req(site, 2, 0, &r)) QFAIL("timing status %d aux %u", r.status, r.aux); two[n2++] = last_dsp; }
        } else {
            for (uint32_t a = 0; a < E; a++) { memcpy(res[0], rec(a, l, half), 32768); if (mix_req(site, 0, 0, &r)) QFAIL("timing status %d aux %u", r.status, r.aux); one[n1++] = last_dsp; }
        }
        qsort(one, (size_t)n1, 8, cmpd); qsort(two, (size_t)n2, 8, cmpd);
        printf("TIMING blk %d site %d us per request: one token %.1f two tokens %.1f\n", first_blk + l, half, one[n1 / 2], two[n2 / 2]);
    }
    packet(SC3_OP_QUIT, 0, 0, 0, &r); int32_t sr = 0; uint32_t cr = 0, jr = 0; uint64 pk = 0; engine_iface_session_stop(S.h, &sr, &cr, &jr, &pk); dspqueue_close(S.q);
    for (int i = 0; i < n_ar; i++) fastrpc_munmap((int)dom, afd[i], ar[i], asz[i]);
    fastrpc_munmap((int)dom, S.fd[3], S.b[3], S.sz[3]); engine_iface_close(S.h); for (int i = 0; i < n_ar; i++) rpcmem_free(ar[i]); rpcmem_free(S.b[3]);
    if (n_clk) { qsort(clk_mhz, (size_t)n_clk, 8, cmpd); printf("CLOCK MHz n=%d min=%.0f p5=%.0f med=%.0f\n", n_clk, clk_mhz[0], clk_mhz[n_clk / 20], clk_mhz[n_clk / 2]); }
    printf("HCTOK_OVERALL=%s\n", fails ? "FAIL" : "PASS"); fflush(stdout); return fails != 0;
}
