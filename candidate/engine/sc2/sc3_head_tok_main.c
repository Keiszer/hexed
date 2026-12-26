/* The output layer for two tokens per request against one at a time (needs a library with SC3_TWO_TOK), on a pack of
 * consecutive layers and the output layer's pack.
 *   1. real residuals: mixed input, every score and the top token byte for byte, each token in both places
 *   2. refusals, and that the next request is right again
 *   3. DSP time of one-token requests against two-token requests
 * usage: <so> <pack dir> <ref file> <head pack dir> <rounds> */
#define QUASAR_MAIN quasar_unused_main
#include "sc3_quasar_dev_main.c"
static int head_req(uint32_t per, struct sc3_rsp *rsp) {
    struct sc3_req r = { .seq = S.seq++, .op = SC3_OP_QWEN4_HEAD, .magic = SC3_MAGIC_PKT, .mode = per };
    uint32_t fl = 0, nb = 0, len = 0; memset(rsp, 0, sizeof *rsp);
    if (dspqueue_write(S.q, 0, 0, NULL, sizeof r, (const uint8_t *)&r, 2000000u) || dspqueue_read(S.q, &fl, 0, &nb, NULL, sizeof *rsp, &len, (uint8_t *)rsp, 20000000u) || len != sizeof *rsp) { printf("TRANSPORT_FAIL\n"); exit(1); }
    last_dsp = (double)rsp->dsp_ticks / 19.2; if (last_dsp > 50 && n_clk < 8192) clk_mhz[n_clk++] = (double)rsp->reserved[0] / last_dsp;
    return rsp->status;
}
int main(int argc, char **argv) {
    if (argc != 6) return 2;
    const int rounds = atoi(argv[5]); lean = 1; head_dir = argv[4]; if (rounds < 1 || rounds > 200) return 2;
    setvbuf(stdout, NULL, _IOLBF, 0); struct remote_rpc_control_unsigned_module um = { .domain = dom, .enable = 1 }; if (remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &um, sizeof um)) return 1;
    rpcmem_init(); if (qsetup(argv[1], argv[2], 0)) { printf("HEADTOK_OVERALL=FAIL setup\n"); return 1; }
    uint32_t h[4]; int f = open(argv[3], O_RDONLY); if (f < 0) return 2; rd(f, h, 16, 0); ref_t = h[2]; if (h[0] != (uint32_t)first_blk || h[1] != (uint32_t)NL || ref_t < 4 || ref_t > 64) { printf("reference is for other layers\n"); return 2; }
    const size_t rn = (size_t)ref_t * (size_t)(2 * NL) * REC; ref = malloc(rn * 4); rd(f, ref, rn * 4, 16); close(f);
    const size_t lb = (size_t)VOC * 4u;
    if (SC3_HEAD_TOK_OFF(H) + (((uint64_t)VOC + 31u) & ~31ull) * 4u > H->x_off) { printf("HEADTOK_OVERALL=FAIL no room for the second token\n"); return 1; }
    uint8_t *b = S.b[3], *t1 = b + SC3_HC_TOK_OFF(H); struct sc3_rsp r; const uint32_t E = ref_t < 8 ? ref_t : 8;
    float *res[2] = { (float *)(b + SC3_HC_RES_OFF(H)), (float *)t1 };
    float *x[2] = { (float *)(b + H->raw_act_f32_off), (float *)(t1 + SC3_HC_TOK_X) };
    float *lg[2] = { (float *)(b + SC3_HEAD_LOGITS_OFF(H)), (float *)(b + SC3_HEAD_TOK_OFF(H)) };
    static float wx[8][2048]; float *wl = malloc(E * lb); uint32_t top[8];
#define LAST(t) (rec((t), NL - 1, 1) + 8192 + 2048 + 4 + 2048) /* the residual after the last layer */
    for (uint32_t t = 0; t < E; t++) { memcpy(res[0], LAST(t), 32768); memset(lg[0], 0xA5, lb); if (head_req(0, &r) || r.logits_off != SC3_HEAD_LOGITS_OFF(H)) QFAIL("token %u one token status %d aux %u", t, r.status, r.aux);
        memcpy(wx[t], x[0], 8192); memcpy(wl + (size_t)t * VOC, lg[0], lb); top[t] = r.argmax; if (top[t] != first_top(lg[0])) QFAIL("token %u: reported top %u is not the top of its own scores", t, top[t]);
        for (uint32_t i = 0; i < VOC; i++) if (!(fabsf(lg[0][i]) < 1e30f)) { QFAIL("token %u score %u not finite", t, i); break; } }
    int dx = 0, ds = 0, dt = 0;
    for (uint32_t a = 0; a < E; a++) { const uint32_t c = (a + 1u) % E, who[2] = { a, c }; /* every input first once and second once */
        for (int n = 0; n < 2; n++) { memcpy(res[n], LAST(who[n]), 32768); memset(x[n], 0xA5, 8192); memset(lg[n], 0xA5, lb); }
        if (head_req(2, &r) || r.logits_off != SC3_HEAD_LOGITS_OFF(H)) QFAIL("two tokens status %d aux %u", r.status, r.aux);
        const uint32_t got[2] = { r.argmax, r.aux };
        for (int n = 0; n < 2; n++) { dx += memcmp(x[n], wx[who[n]], 8192) != 0; ds += memcmp(lg[n], wl + (size_t)who[n] * VOC, lb) != 0; dt += got[n] != top[who[n]]; } }
    fails += dx + ds + dt;
    printf("SAME head vocab %u pairs %u: mixed input differs %d scores differ %d top differs %d\n", VOC, E, dx, ds, dt);
    for (int n = 0; n < 2; n++) { memcpy(res[0], LAST(0), 32768); memcpy(res[1], LAST(1), 32768); const float was = res[n][4097]; res[n][4097] = NAN;
        if (head_req(2, &r) != SC3_ST_GEMV_BAD || r.aux != 55u) QFAIL("NaN in token %d: status %d aux %u", n, r.status, r.aux);
        res[n][4097] = was; }
    if (head_req(3, &r) != SC3_ST_BAD_ARG) QFAIL("three tokens accepted");
    if (head_req(2, &r) || r.argmax != top[0] || r.aux != top[1] || memcmp(lg[1], wl + VOC, lb)) QFAIL("wrong after a refusal");
    static double one[200 * 8], two[200 * 8]; int n1 = 0, n2 = 0;
    for (int i = 0; i < rounds; i++) for (int q = 0; q < 2; q++) if ((q + i) & 1) {
        for (uint32_t a = 0; a < E; a++) { memcpy(res[0], LAST(a), 32768); memcpy(res[1], LAST((a + 1u) % E), 32768); if (head_req(2, &r)) QFAIL("timing status %d aux %u", r.status, r.aux); two[n2++] = last_dsp; }
    } else {
        for (uint32_t a = 0; a < E; a++) { memcpy(res[0], LAST(a), 32768); if (head_req(0, &r)) QFAIL("timing status %d aux %u", r.status, r.aux); one[n1++] = last_dsp; }
    }
    qsort(one, (size_t)n1, 8, cmpd); qsort(two, (size_t)n2, 8, cmpd);
    printf("TIMING head us per request: one token %.1f two tokens %.1f\n", one[n1 / 2], two[n2 / 2]);
    packet(SC3_OP_QUIT, 0, 0, 0, &r); int32_t sr = 0; uint32_t cr = 0, jr = 0; uint64 pk = 0; engine_iface_session_stop(S.h, &sr, &cr, &jr, &pk); dspqueue_close(S.q);
    for (int i = 0; i < n_ar; i++) fastrpc_munmap((int)dom, afd[i], ar[i], asz[i]);
    fastrpc_munmap((int)dom, S.fd[3], S.b[3], S.sz[3]); engine_iface_close(S.h); for (int i = 0; i < n_ar; i++) rpcmem_free(ar[i]); rpcmem_free(S.b[3]);
    if (n_clk) { qsort(clk_mhz, (size_t)n_clk, 8, cmpd); printf("CLOCK MHz n=%d min=%.0f p5=%.0f med=%.0f\n", n_clk, clk_mhz[0], clk_mhz[n_clk / 20], clk_mhz[n_clk / 2]); }
    printf("HEADTOK_OVERALL=%s\n", fails ? "FAIL" : "PASS"); fflush(stdout); return fails != 0;
}
