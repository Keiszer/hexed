/* Whole layers (SC3_OP_QWEN4_CHAIN) for two tokens per request against one at a time (needs a library with SC3_TWO_TOK), on a pack of consecutive
 * layers, with the engram step if the pack has it and the output layer if its pack is given.
 *   1. a run of tokens from empty caches: residuals, scores, top tokens and the whole saved state byte for byte, with pairs starting at an even
 *      token (all layers in one request) and at an odd one (in two requests)
 *   2. refusals that change nothing, and that the next request is right again
 *   3. DSP time of one-token requests against two-token requests, early and at about 1,000 tokens, and by stage
 * usage: <so> <pack dir> <ref file> <table rows file or -> <output layer's pack dir or -> <rounds> */
#define QUASAR_MAIN quasar_unused_main
#include "sc3_quasar_dev_main.c"
static int creq(uint32_t layer, uint32_t fl_, uint32_t pos, uint32_t per, uint32_t keep, struct sc3_rsp *rsp) {
    struct sc3_req r = { .seq = S.seq++, .op = SC3_OP_QWEN4_CHAIN, .magic = SC3_MAGIC_PKT, .token = layer, .pos = pos, .mode = per, .flags = fl_, .R = keep };
    uint32_t fl = 0, nb = 0, len = 0; memset(rsp, 0, sizeof *rsp);
    if (dspqueue_write(S.q, 0, 0, NULL, sizeof r, (const uint8_t *)&r, 2000000u) || dspqueue_read(S.q, &fl, 0, &nb, NULL, sizeof *rsp, &len, (uint8_t *)rsp, 20000000u) || len != sizeof *rsp) { printf("TRANSPORT_FAIL\n"); exit(1); }
    last_dsp = (double)rsp->dsp_ticks / 19.2; if (last_dsp > 50 && n_clk < 8192) clk_mhz[n_clk++] = (double)rsp->reserved[0] / last_dsp;
    return rsp->status;
}
enum { TM = 24, NBM = 8 };
static uint32_t T = TM, NB = NBM; /* tokens of the comparison and of one timing round; CHAIN_T, CHAIN_NB: fewer, CPU stand-in only */
static uint32_t LATE = 1000; /* start of the late timing; CHAIN_LATE: earlier, CPU stand-in only */
static float ci[TM][8192], co[TM][8192]; /* residuals in, and out one token at a time */
static float *res_[2], *row_[2];
static void put(int n, uint32_t t) { memcpy(res_[n], ci[t % T], 32768); if (emb) memcpy(row_[n], emb + (size_t)(t % ref_t) * 2048u, 8192); }
int main(int argc, char **argv) {
    if (argc != 7) return 2;
    const int rounds = atoi(argv[6]); lean = 1; if (rounds < 1 || rounds > 200) return 2;
    setvbuf(stdout, NULL, _IOLBF, 0); struct remote_rpc_control_unsigned_module um = { .domain = dom, .enable = 1 }; if (remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &um, sizeof um)) return 1;
    if (getenv("CHAIN_T")) T = (uint32_t)atoi(getenv("CHAIN_T"));
    if (getenv("CHAIN_NB")) NB = (uint32_t)atoi(getenv("CHAIN_NB"));
    if (T < 4 || T > TM || (T & 1u) || NB < 2 || NB > NBM || (NB & 1u)) return 2;
    if (getenv("CHAIN_LATE")) LATE = (uint32_t)atoi(getenv("CHAIN_LATE"));
    if (strcmp(argv[4], "-")) emb_file = argv[4];
    if (strcmp(argv[5], "-")) head_dir = argv[5];
    rpcmem_init(); if (qsetup(argv[1], argv[2], 0)) { printf("CHAINTOK_OVERALL=FAIL setup\n"); return 1; }
    uint32_t h[4]; int f = open(argv[3], O_RDONLY); if (f < 0) return 2; rd(f, h, 16, 0); ref_t = h[2]; if (h[0] != (uint32_t)first_blk || h[1] != (uint32_t)NL || ref_t < 4 || ref_t > 64) { printf("reference is for other layers\n"); return 2; }
    const size_t rn = (size_t)ref_t * (size_t)(2 * NL) * REC; ref = malloc(rn * 4); rd(f, ref, rn * 4, 16); close(f);
    if (emb_file) { struct stat sb; f = open(emb_file, O_RDONLY); if (f < 0 || fstat(f, &sb) || sb.st_size != (off_t)ref_t * 8192) { printf("table rows are for something else\n"); return 2; } emb = malloc((size_t)ref_t * 8192u); rd(f, emb, (size_t)ref_t * 8192u, 0); close(f); }
    uint8_t *b = S.b[3]; struct sc3_rsp r; const uint32_t hd = head_dir ? SC3_CHAIN_HEAD : 0u, all = (uint32_t)NL | hd; const size_t lb = head_dir ? (size_t)VOC * 4u : 0u;
    res_[0] = (float *)(b + SC3_HC_RES_OFF(H)); res_[1] = (float *)(b + SC3_HC_TOK_OFF(H)); row_[0] = (float *)(b + SC3_PLE_IN_OFF(H)); row_[1] = (float *)(b + SC3_PLE_IN2_OFF(H));
    float *lg[2] = { (float *)(b + SC3_HEAD_LOGITS_OFF(H)), (float *)(b + SC3_HEAD_TOK_OFF(H)) }, *wl = malloc(lb * T + 4); uint32_t top[TM] = { 0 };
    if (SC3_HC_TOK_OFF(H) + SC3_HC_TOK_BYTES > H->x_off || SC3_HEAD_TOK_OFF(H) + lb + 128u > H->x_off || LATE < T || LATE + NB + 2 > KV_CAP || NL < 2) { printf("CHAINTOK_OVERALL=FAIL no room\n"); return 1; }
    const size_t sz = S.sz[2]; uint8_t *zero = malloc(sz), *first = malloc(sz), *end = malloc(sz), *kept = malloc(sz); sync_state(); memcpy(zero, S.b[2], sz);
    for (uint32_t t = 0; t < T; t++) { input(res_[0], t); memcpy(ci[t], res_[0], 32768); }
    for (uint32_t t = 0; t < T; t++) { put(0, t); if (hd) memset(lg[0], 0xA5, lb);
        if (creq(0, all, t, 0, 0, &r)) { QFAIL("one-token request at %u: status %d aux %u layer %u", t, r.status, r.aux, r.argmax); break; }
        memcpy(co[t], res_[0], 32768); if (hd) { memcpy(wl + (size_t)t * VOC, lg[0], lb); top[t] = r.argmax; if (top[t] != first_top(lg[0])) QFAIL("token %u: top %u is not the top of its scores", t, top[t]); }
        for (int i = 0; i < 8192; i++) if (!(fabsf(co[t][i]) < 1e30f)) { QFAIL("one-token residual %u is not finite", t); break; }
        if (t == 0) { sync_state(); memcpy(first, S.b[2], sz); }
        if (t == T - 2) { sync_state(); memcpy(kept, S.b[2], sz); } }
    sync_state(); memcpy(end, S.b[2], sz); if (!memcmp(end, zero, sz) || !memcmp(co[0], ci[0], 32768)) QFAIL("one-token run changed nothing");
    int dr = 0, ds = 0, dl = 0, dt = 0, pairs = 0;
    for (uint32_t odd = 0; odd < 2; odd++) { memcpy(S.b[2], odd ? first : zero, sz);
        for (uint32_t t = odd; t + 1 < T; t += 2, pairs++) { for (uint32_t n = 0; n < 2; n++) { put((int)n, t + n); if (hd) memset(lg[n], 0xA5, lb); }
            int rc = odd ? creq(0, 2, t, 2, 0, &r) : 0; if (!rc) rc = odd ? creq(2, all - 2u, t, 2, 0, &r) : creq(0, all, t, 2, 0, &r);
            if (rc) { QFAIL("two-token request at %u: status %d aux %u layer %u", t, r.status, r.aux, r.argmax); break; }
            for (uint32_t n = 0; n < 2; n++) { dr += memcmp(res_[n], co[t + n], 32768) != 0; if (hd) { dl += memcmp(lg[n], wl + (size_t)(t + n) * VOC, lb) != 0; dt += (n ? r.aux : r.argmax) != top[t + n]; } } }
        sync_state(); ds += memcmp(S.b[2], odd ? kept : end, sz) != 0; } /* odd pairs stop one token earlier */
    fails += dr + ds + dl + dt;
    printf("SAME layers blk %d-%d engram %d head %d tokens %d pairs %d: residuals differ %d scores differ %d top differs %d saved states differ %d\n", first_blk, first_blk + NL - 1, PL >= 0, hd != 0, (int)T, pairs, dr, dl, dt, ds);
    memcpy(S.b[2], first, sz); /* refusals after one token; the first layer refuses before anything is stored */
    for (int k = 0; k < 7; k++) { put(0, 1); put(1, 2); if (k < 2) res_[k][4097] = NAN;
        const int rc = k == 2 ? creq(0, all, 1, 3, 0, &r) : k == 3 ? creq(0, all, 1, 2, 1, &r) : k == 4 ? creq(0, all, KV_CAP - 1, 2, 0, &r) : k == 5 ? creq(0, all + 1u, 1, 2, 0, &r) : creq(0, all, 1, 2, 0, &r);
        const int want = k < 2 ? SC3_ST_GEMV_BAD : k == 4 ? SC3_ST_POS_RANGE : k < 6 ? SC3_ST_BAD_ARG : SC3_ST_OK;
        if (rc != want || (k < 2 && (r.aux != 55u || r.argmax != 0u))) QFAIL("request %d after one token: status %d aux %u layer %u", k, rc, r.aux, r.argmax);
        if (k < 6) { sync_state(); if (memcmp(S.b[2], first, sz)) QFAIL("refused request %d changed the saved state", k); }
        else if (memcmp(res_[0], co[1], 32768) || memcmp(res_[1], co[2], 32768)) QFAIL("wrong after a refusal"); }
    static double tm[2][200 * NBM]; static const char *sn[SC3_CHAIN_STAGES] = { "mix", "indexer or engram", "attention", "combine", "mix", "moe", "combine", "output" };
    for (int late = 0; late < 2; late++) { int n[2] = { 0, 0 }; const uint32_t at = late ? LATE : T; double st[2][SC3_CHAIN_STAGES] = { { 0 } };
        sync_state(); memcpy(S.b[2], end, sz); /* sync first: the DSP may still hold newer lines of its own */
        if (late) for (uint32_t t = T; t < LATE; t++) { put(0, t); if (creq(0, (uint32_t)NL, t, 0, 0, &r)) { QFAIL("filling up at %u: status %d aux %u", t, r.status, r.aux); break; } }
        sync_state(); memcpy(kept, S.b[2], sz);
        for (int i = 0; i < rounds; i++) for (int k = 0; k < 2; k++) { const uint32_t per = (uint32_t)((i + k) & 1) + 1u; memcpy(S.b[2], kept, sz);
            for (uint32_t t = 0; t < NB; t += per) { for (uint32_t m = 0; m < per; m++) put((int)m, at + t + m);
                if (creq(0, all, at + t, per == 2 ? 2u : 0u, 0, &r)) QFAIL("timing status %d aux %u", r.status, r.aux);
                tm[per - 1][n[per - 1]++] = last_dsp; const uint32_t *q = (const uint32_t *)(b + SC3_CHAIN_TICKS_OFF(H)); for (int l = 0; l < NL; l++) for (uint32_t j = 0; j < SC3_CHAIN_STAGES; j++) st[per - 1][j] += q[(uint32_t)l * SC3_CHAIN_STAGES + j] / 19.2; }
            sync_state(); }
        for (int i = 0; i < 2; i++) qsort(tm[i], (size_t)n[i], 8, cmpd);
        printf("TIMING blk %d-%d at %u us per request: one token %.1f two tokens %.1f\n", first_blk, first_blk + NL - 1, at, tm[0][n[0] / 2], tm[1][n[1] / 2]);
        printf("STAGES at %u, mean us per request, one and two tokens:", at); for (uint32_t j = 0; j < SC3_CHAIN_STAGES; j++) printf(" %s %.1f %.1f%s", sn[j], st[0][j] / n[0], st[1][j] / n[1], j + 1 < SC3_CHAIN_STAGES ? "," : "\n"); }
    packet(SC3_OP_QUIT, 0, 0, 0, &r); int32_t sr = 0; uint32_t cr = 0, jr = 0; uint64 pk = 0; engine_iface_session_stop(S.h, &sr, &cr, &jr, &pk); dspqueue_close(S.q);
    for (int i = 0; i < n_ar; i++) fastrpc_munmap((int)dom, afd[i], ar[i], asz[i]);
    fastrpc_munmap((int)dom, S.fd[3], S.b[3], S.sz[3]); engine_iface_close(S.h); for (int i = 0; i < n_ar; i++) rpcmem_free(ar[i]); rpcmem_free(S.b[3]);
    if (n_clk) { qsort(clk_mhz, (size_t)n_clk, 8, cmpd); printf("CLOCK MHz n=%d min=%.0f p5=%.0f med=%.0f\n", n_clk, clk_mhz[0], clk_mhz[n_clk / 20], clk_mhz[n_clk / 2]); }
    printf("CHAINTOK_OVERALL=%s\n", fails ? "FAIL" : "PASS"); fflush(stdout); return fails != 0;
}
