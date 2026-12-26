/* The engram step for two tokens per request against one at a time (needs a library with SC3_TWO_TOK), on a pack of layers with the step in it.
 *   1. a run of tokens from an empty history: the first ones against the reference, then residuals and the whole saved state byte for byte,
 *      with pairs starting at an even and at an odd token, so that every row of the history of 9 is written first and second in a pair
 *   2. refusals that change nothing, and that the next request is right again
 *   3. DSP time of one-token requests against two-token requests
 * usage: <so> <pack dir> <ref file> <table rows file> <rounds> */
#define QUASAR_MAIN quasar_unused_main
#include "sc3_quasar_dev_main.c"
static int areq(uint32_t op, uint32_t layer, uint32_t pos, uint32_t per, struct sc3_rsp *rsp) {
    struct sc3_req r = { .seq = S.seq++, .op = op, .magic = SC3_MAGIC_PKT, .token = layer, .pos = pos, .mode = per };
    uint32_t fl = 0, nb = 0, len = 0; memset(rsp, 0, sizeof *rsp);
    if (dspqueue_write(S.q, 0, 0, NULL, sizeof r, (const uint8_t *)&r, 2000000u) || dspqueue_read(S.q, &fl, 0, &nb, NULL, sizeof *rsp, &len, (uint8_t *)rsp, 20000000u) || len != sizeof *rsp) { printf("TRANSPORT_FAIL\n"); exit(1); }
    last_dsp = (double)rsp->dsp_ticks / 19.2; if (last_dsp > 50 && n_clk < 8192) clk_mhz[n_clk++] = (double)rsp->reserved[0] / last_dsp;
    return rsp->status;
}
enum { T = 24, NB = 8 }; /* tokens of the comparison and of one timing round */
static float ar_[T][8192], ae[T][2048], ao[T][8192]; /* residuals and table rows in, residuals out, one token at a time */
int main(int argc, char **argv) {
    if (argc != 6) return 2;
    const int rounds = atoi(argv[5]); lean = 1; if (rounds < 1 || rounds > 200) return 2;
    setvbuf(stdout, NULL, _IOLBF, 0); struct remote_rpc_control_unsigned_module um = { .domain = dom, .enable = 1 }; if (remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &um, sizeof um)) return 1;
    emb_file = argv[4]; rpcmem_init(); if (qsetup(argv[1], argv[2], 0) || PL < 1) { printf("PLETOK_OVERALL=FAIL setup\n"); return 1; }
    uint32_t h[4]; int f = open(argv[3], O_RDONLY); if (f < 0) return 2; rd(f, h, 16, 0); ref_t = h[2]; if (h[0] != (uint32_t)first_blk || h[1] != (uint32_t)NL || ref_t < 4 || ref_t > 64) { printf("reference is for other layers\n"); return 2; }
    const size_t rn = (size_t)ref_t * (size_t)(2 * NL) * REC; ref = malloc(rn * 4); rd(f, ref, rn * 4, 16); close(f);
    struct stat sb; f = open(emb_file, O_RDONLY); if (f < 0 || fstat(f, &sb) || sb.st_size != (off_t)ref_t * 8192) { printf("table rows are for something else\n"); return 2; } emb = malloc((size_t)ref_t * 8192u); rd(f, emb, (size_t)ref_t * 8192u, 0); close(f);
    uint8_t *b = S.b[3]; struct sc3_rsp r; float *res[2] = { (float *)(b + SC3_HC_RES_OFF(H)), (float *)(b + SC3_HC_TOK_OFF(H)) }, *in[2] = { (float *)(b + SC3_PLE_IN_OFF(H)), (float *)(b + SC3_PLE_IN2_OFF(H)) };
    if (SC3_PLE_IN2_OFF(H) + 8192u > H->stage_off || SC3_HC_TOK_OFF(H) + SC3_HC_TOK_BYTES > H->x_off) { printf("PLETOK_OVERALL=FAIL no room\n"); return 1; }
    const uint32_t OP = SC3_OP_QWEN4_PLE; const size_t sz = S.sz[2]; uint8_t *zero = malloc(sz), *first = malloc(sz), *end = malloc(sz), *kept = malloc(sz); sync_state(); memcpy(zero, S.b[2], sz);
    for (uint32_t t = 0; t < T; t++) { const float *before = rec(t % ref_t, PL - 1, 1) + 8192 + 2048 + 4 + 2048, k = 1.f + .05f * (float)(t / ref_t);
        for (int i = 0; i < 8192; i++) ar_[t][i] = before[i] * k;
        for (int i = 0; i < 2048; i++) ae[t][i] = emb[(size_t)(t % ref_t) * 2048u + (size_t)i] * k; }
    double worst = 0;
    for (uint32_t t = 0; t < T; t++) { memcpy(res[0], ar_[t], 32768); memcpy(in[0], ae[t], 8192);
        if (areq(OP, 0, 0, 0, &r)) { QFAIL("one-token request at %u: status %d aux %u", t, r.status, r.aux); break; }
        memcpy(ao[t], res[0], 32768); if (t < ref_t) { const double e = derr(ao[t], rec(t, PL, 0), ar_[t]); if (!(e <= worst)) worst = e; }
        if (t == 0) { sync_state(); memcpy(first, S.b[2], sz); }
        if (t == T - 2) { sync_state(); memcpy(kept, S.b[2], sz); } }
    sync_state(); memcpy(end, S.b[2], sz); if (!memcmp(end, zero, sz) || !memcmp(ao[0], ar_[0], 32768)) QFAIL("one-token run changed nothing");
    printf("ENGRAM one token against the reference, worst of %u: %.1e of what it adds\n", ref_t, worst); if (!(worst < 1e-3)) QFAIL("engram accuracy %.2e", worst);
    int dr = 0, ds = 0, pairs = 0;
    for (uint32_t odd = 0; odd < 2; odd++) { memcpy(S.b[2], odd ? first : zero, sz);
        for (uint32_t t = odd; t + 1 < T; t += 2, pairs++) { for (uint32_t n = 0; n < 2; n++) { memcpy(res[n], ar_[t + n], 32768); memcpy(in[n], ae[t + n], 8192); }
            if (areq(OP, 0, 0, 2, &r)) { QFAIL("two-token request at %u: status %d aux %u", t, r.status, r.aux); break; }
            for (uint32_t n = 0; n < 2; n++) dr += memcmp(res[n], ao[t + n], 32768) != 0; }
        sync_state(); ds += memcmp(S.b[2], odd ? kept : end, sz) != 0; } /* odd pairs stop one token earlier */
    fails += dr + ds; printf("SAME engram blk %d tokens %d pairs %d: residuals differ %d saved states differ %d\n", first_blk + PL, (int)T, pairs, dr, ds);
    memcpy(S.b[2], first, sz); static float kr[2][8192]; /* refusals after one token */
    for (int k = 0; k < 8; k++) { for (int n = 0; n < 2; n++) { memcpy(res[n], ar_[1 + n], 32768); memcpy(in[n], ae[1 + n], 8192); }
        if (k < 2) in[k][1500] = NAN;
        else if (k < 4) res[k - 2][5000] = INFINITY;
        for (int n = 0; n < 2; n++) memcpy(kr[n], res[n], 32768);
        const int rc = areq(OP, k == 5, k == 6, k == 4 ? 3 : 2, &r), want = k < 4 ? SC3_ST_GEMV_BAD : k < 7 ? SC3_ST_BAD_ARG : SC3_ST_OK;
        if (rc != want || (k < 4 && r.aux != 55u)) QFAIL("request %d after one token: status %d aux %u", k, rc, r.aux);
        if (k < 7) { if (memcmp(kr[0], res[0], 32768) || memcmp(kr[1], res[1], 32768)) QFAIL("refused request %d changed a residual", k); sync_state(); if (memcmp(S.b[2], first, sz)) QFAIL("refused request %d changed the saved state", k); }
        else if (memcmp(res[0], ao[1], 32768) || memcmp(res[1], ao[2], 32768)) QFAIL("wrong after a refusal"); }
    static double tm[2][200 * NB]; int n[2] = { 0, 0 };
    for (int i = 0; i < rounds; i++) for (int k = 0; k < 2; k++) { const uint32_t per = (uint32_t)((i + k) & 1) + 1u;
        for (uint32_t t = 0; t < NB; t += per) { for (uint32_t m = 0; m < per; m++) { memcpy(res[m], ar_[t + m], 32768); memcpy(in[m], ae[t + m], 8192); }
            if (areq(OP, 0, 0, per == 2 ? 2u : 0u, &r)) QFAIL("timing status %d aux %u", r.status, r.aux);
            tm[per - 1][n[per - 1]++] = last_dsp; } }
    for (int i = 0; i < 2; i++) qsort(tm[i], (size_t)n[i], 8, cmpd);
    printf("TIMING blk %d us per request: engram one token %.1f two tokens %.1f\n", first_blk + PL, tm[0][n[0] / 2], tm[1][n[1] / 2]);
    packet(SC3_OP_QUIT, 0, 0, 0, &r); int32_t sr = 0; uint32_t cr = 0, jr = 0; uint64 pk = 0; engine_iface_session_stop(S.h, &sr, &cr, &jr, &pk); dspqueue_close(S.q);
    for (int i = 0; i < n_ar; i++) fastrpc_munmap((int)dom, afd[i], ar[i], asz[i]);
    fastrpc_munmap((int)dom, S.fd[3], S.b[3], S.sz[3]); engine_iface_close(S.h); for (int i = 0; i < n_ar; i++) rpcmem_free(ar[i]); rpcmem_free(S.b[3]);
    if (n_clk) { qsort(clk_mhz, (size_t)n_clk, 8, cmpd); printf("CLOCK MHz n=%d min=%.0f p5=%.0f med=%.0f\n", n_clk, clk_mhz[0], clk_mhz[n_clk / 20], clk_mhz[n_clk / 2]); }
    printf("PLETOK_OVERALL=%s\n", fails ? "FAIL" : "PASS"); fflush(stdout); return fails != 0;
}
