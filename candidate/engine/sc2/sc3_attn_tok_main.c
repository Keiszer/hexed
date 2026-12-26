/* Attention and indexer for two tokens per request against one at a time (needs a library with SC3_TWO_TOK), on a pack of consecutive layers
 * with one or more attention layers. Positions stay below KV_CAP (1,024).
 *   1. a run of tokens from an empty cache: outputs, normalized queries and the whole saved state (both caches, the indexer's state) byte for
 *      byte, with pairs starting at an even and at an odd position, so that pools of 4 and blocks of 16 also fill up between two tokens
 *   2. refusals that change nothing, and that the next request is right again
 *   3. DSP time of one-token requests against two-token requests, early and at about 1,000 tokens
 * usage: <so> <pack dir> <ref file> <rounds> */
#define QUASAR_MAIN quasar_unused_main
#include "sc3_quasar_dev_main.c"
static int areq(uint32_t op, uint32_t layer, uint32_t pos, uint32_t per, struct sc3_rsp *rsp) {
    struct sc3_req r = { .seq = S.seq++, .op = op, .magic = SC3_MAGIC_PKT, .token = layer, .pos = pos, .mode = per };
    uint32_t fl = 0, nb = 0, len = 0; memset(rsp, 0, sizeof *rsp);
    if (dspqueue_write(S.q, 0, 0, NULL, sizeof r, (const uint8_t *)&r, 2000000u) || dspqueue_read(S.q, &fl, 0, &nb, NULL, sizeof *rsp, &len, (uint8_t *)rsp, 20000000u) || len != sizeof *rsp) { printf("TRANSPORT_FAIL\n"); exit(1); }
    last_dsp = (double)rsp->dsp_ticks / 19.2; if (last_dsp > 50 && n_clk < 8192) clk_mhz[n_clk++] = (double)rsp->reserved[0] / last_dsp;
    return rsp->status;
}
enum { T = 40, LATE = 1000, NB = 8 }; /* tokens of the comparison, start of the late timing */
static float ax[T][2048], ay[T][2048], aq[T][512]; /* one token at a time */
static void ain(float *x, int l, uint32_t t) { const float *b = rec(t % ref_t, l, 0) + 8192; for (int i = 0; i < 2048; i++) x[i] = b[i] * (1.f + .001f * (float)((t * 7u + (uint32_t)i) % 13u) * (float)(t / ref_t)); }
int main(int argc, char **argv) {
    if (argc != 5) return 2;
    const int rounds = atoi(argv[4]); lean = 1; if (rounds < 1 || rounds > 200) return 2;
    setvbuf(stdout, NULL, _IOLBF, 0); struct remote_rpc_control_unsigned_module um = { .domain = dom, .enable = 1 }; if (remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &um, sizeof um)) return 1;
    rpcmem_init(); if (qsetup(argv[1], argv[2], 0)) { printf("ATTNTOK_OVERALL=FAIL setup\n"); return 1; }
    uint32_t h[4]; int f = open(argv[3], O_RDONLY); if (f < 0) return 2; rd(f, h, 16, 0); ref_t = h[2]; if (h[0] != (uint32_t)first_blk || h[1] != (uint32_t)NL || ref_t < 4 || ref_t > 64) { printf("reference is for other layers\n"); return 2; }
    const size_t rn = (size_t)ref_t * (size_t)(2 * NL) * REC; ref = malloc(rn * 4); rd(f, ref, rn * 4, 16); close(f);
    uint8_t *b = S.b[3]; struct sc3_rsp r; float *x[2] = { (float *)(b + H->raw_act_f32_off), (float *)(b + SC3_HC_TOK_OFF(H) + SC3_HC_TOK_X) }, *y[2] = { (float *)(b + H->raw_out_off), (float *)(b + SC3_FA_TOK_Y_OFF(H)) };
    float *q[2] = { (float *)(b + H->raw_act_off), (float *)(b + SC3_FA_TOK_QN_OFF(H)) };
    if (SC3_FA_TOK_QN_OFF(H) + 2048u > H->x_off || SC3_HC_TOK_OFF(H) + SC3_HC_TOK_BYTES > H->x_off || LATE + NB + 2 > (int)KV_CAP) { printf("ATTNTOK_OVERALL=FAIL no room\n"); return 1; }
    const uint32_t IX = SC3_OP_QWEN4_QSA_DECODE, FA = SC3_OP_QWEN4_FA_DECODE; const size_t sz = S.sz[2];
    uint8_t *zero = malloc(sz), *first = malloc(sz), *end = malloc(sz), *kept = malloc(sz); sync_state(); memcpy(zero, S.b[2], sz); int layers = 0;
    for (int l = 0; l < NL; l++) if (is_fa(l)) {
        const uint32_t a = ((const struct sc3_chain_layer *)(S.b[0] + H->chain_tab_off) + l)->attn; layers++;
        sync_state(); memcpy(S.b[2], zero, sz);
        for (uint32_t t = 0; t < T; t++) { ain(ax[t], l, t); memcpy(x[0], ax[t], 8192);
            if (areq(IX, a, t, 0, &r)) { QFAIL("one-token indexer at %u: status %d aux %u", t, r.status, r.aux); break; }
            memcpy(aq[t], y[0], 2048);
            if (areq(FA, a, t, 0, &r)) { QFAIL("one-token attention at %u: status %d aux %u", t, r.status, r.aux); break; }
            memcpy(ay[t], y[0], 8192);
            for (int i = 0; i < 2048; i++) if (!(fabsf(ay[t][i]) < 1e30f)) { QFAIL("one-token output %u is not finite", t); break; }
            if (t == 0) { sync_state(); memcpy(first, S.b[2], sz); } if (t == T - 2) { sync_state(); memcpy(kept, S.b[2], sz); } }
        sync_state(); memcpy(end, S.b[2], sz); if (!memcmp(end, zero, sz) || !memcmp(ay[0], ay[1], 8192)) QFAIL("one-token run changed nothing");
        int dy = 0, dq = 0, ds = 0, pairs = 0;
        for (uint32_t odd = 0; odd < 2; odd++) { memcpy(S.b[2], odd ? first : zero, sz);
            for (uint32_t t = odd; t + 1 < T; t += 2, pairs++) { for (int n = 0; n < 2; n++) { memcpy(x[n], ax[t + (uint32_t)n], 8192); memset(y[n], 0xA5, 8192); memset(q[n], 0xA5, 2048); }
                if (areq(IX, a, t, 2, &r)) { QFAIL("two-token indexer at %u: status %d aux %u", t, r.status, r.aux); break; } for (int n = 0; n < 2; n++) dq += memcmp(q[n], aq[t + (uint32_t)n], 2048) != 0;
                if (areq(FA, a, t, 2, &r)) { QFAIL("two-token attention at %u: status %d aux %u", t, r.status, r.aux); break; } for (int n = 0; n < 2; n++) dy += memcmp(y[n], ay[t + (uint32_t)n], 8192) != 0; }
            sync_state(); ds += memcmp(S.b[2], odd ? kept : end, sz) != 0; } /* odd pairs stop one token earlier */
        fails += dy + dq + ds; printf("SAME attention blk %d tokens %d pairs %d: outputs differ %d queries differ %d saved states differ %d\n", first_blk + l, (int)T, pairs, dy, dq, ds);
        memcpy(S.b[2], first, sz); /* refusals after one token */
        for (int ix = 1; ix >= 0; ix--) for (int n = 0; n < 2; n++) { memcpy(x[0], ax[1], 8192); memcpy(x[1], ax[2], 8192); x[n][77] = NAN; if (areq(ix ? IX : FA, a, 1, 2, &r) != SC3_ST_GEMV_BAD || r.aux != 55u) QFAIL("NaN in token %d: status %d aux %u", n, r.status, r.aux); }
        memcpy(x[0], ax[1], 8192); memcpy(x[1], ax[2], 8192);
        for (int ix = 0; ix < 2; ix++) { if (areq(ix ? IX : FA, a, 1, 3, &r) != SC3_ST_BAD_ARG) QFAIL("three tokens accepted");
            if (areq(ix ? IX : FA, a, KV_CAP - 1, 2, &r) != SC3_ST_POS_RANGE) QFAIL("two tokens at the last place accepted"); }
        if (areq(IX, a, 2, 2, &r) != SC3_ST_POS_RANGE) QFAIL("a gap in the indexer accepted");
        sync_state(); if (memcmp(S.b[2], first, sz)) QFAIL("a refused request changed the saved state");
        if (areq(IX, a, 1, 2, &r) || areq(FA, a, 1, 2, &r) || memcmp(y[0], ay[1], 8192) || memcmp(y[1], ay[2], 8192)) QFAIL("wrong after a refusal");
        /* times: attention repeats the same places, the indexer goes on from a saved state */
        static double tm[4][200 * NB]; for (int late = 0; late < 2; late++) { int n[4] = { 0 }; const uint32_t at = late ? LATE : T;
            sync_state(); memcpy(S.b[2], end, sz); /* sync first: the DSP may still hold newer lines of its own */
            if (late) for (uint32_t t = T; t < LATE; t++) { ain(x[0], l, t % T); if (areq(IX, a, t, 0, &r) || areq(FA, a, t, 0, &r)) { QFAIL("filling up at %u: status %d aux %u", t, r.status, r.aux); break; } }
            sync_state(); memcpy(kept, S.b[2], sz);
            for (int i = 0; i < rounds; i++) for (int k = 0; k < 2; k++) { const uint32_t per = (uint32_t)((i + k) & 1) + 1u; memcpy(S.b[2], kept, sz);
                for (uint32_t t = 0; t < NB; t += per) { for (uint32_t m = 0; m < per; m++) memcpy(x[m], ax[t + m], 8192); const uint32_t w = per == 2 ? 2u : 0u;
                    if (areq(IX, a, at + t, w, &r)) QFAIL("timing status %d aux %u", r.status, r.aux);
                    tm[per - 1][n[per - 1]++] = last_dsp;
                    if (areq(FA, a, at + t, w, &r)) QFAIL("timing status %d aux %u", r.status, r.aux);
                    tm[per + 1][n[per + 1]++] = last_dsp; } sync_state(); }
            for (int i = 0; i < 4; i++) qsort(tm[i], (size_t)n[i], 8, cmpd);
            printf("TIMING blk %d at %u us per request: attention one token %.1f two tokens %.1f indexer one token %.1f two tokens %.1f\n", first_blk + l, at, tm[2][n[2] / 2], tm[3][n[3] / 2], tm[0][n[0] / 2], tm[1][n[1] / 2]); }
    }
    if (!layers) QFAIL("no attention layer in this pack");
    packet(SC3_OP_QUIT, 0, 0, 0, &r); int32_t sr = 0; uint32_t cr = 0, jr = 0; uint64 pk = 0; engine_iface_session_stop(S.h, &sr, &cr, &jr, &pk); dspqueue_close(S.q);
    for (int i = 0; i < n_ar; i++) fastrpc_munmap((int)dom, afd[i], ar[i], asz[i]);
    fastrpc_munmap((int)dom, S.fd[3], S.b[3], S.sz[3]); engine_iface_close(S.h); for (int i = 0; i < n_ar; i++) rpcmem_free(ar[i]); rpcmem_free(S.b[3]);
    if (n_clk) { qsort(clk_mhz, (size_t)n_clk, 8, cmpd); printf("CLOCK MHz n=%d min=%.0f p5=%.0f med=%.0f\n", n_clk, clk_mhz[0], clk_mhz[n_clk / 20], clk_mhz[n_clk / 2]); }
    printf("ATTNTOK_OVERALL=%s\n", fails ? "FAIL" : "PASS"); fflush(stdout); return fails != 0;
}
