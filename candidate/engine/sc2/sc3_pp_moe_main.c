/* The MoE block for a whole batch of prompt tokens on the matrix unit (needs a library with SC3_PP_BATCH), on a pack of consecutive layers.
 *   1. results of batches of 1 token up to all of the reference (512 to 2,048) against the exact ones, beside the error of one token at a time; a batch gives the same bytes twice, and the tokens of a smaller batch the same as in a larger one
 *   2. refusals, and that the next batch is right again
 *   3. DSP time by batch size, and by kind of work and thread
 * usage: <so> <pack dir> <layer reference> <rounds> <batch reference, sim-test/ppmoe/batch_ref.c> */
#define QUASAR_MAIN quasar_unused_main
#include "sc3_quasar_dev_main.c"
enum { NK = 12 }; /* SC3_PPM_T_N */
static const char *const kname[NK] = { "router", "inputs", "choice", "sort", "decode", "store", "hidden", "sum", "hmx-router", "hmx-up", "hmx-down", "wait" };
static int ask(uint32_t op, uint32_t layer, uint32_t pos, uint32_t flags, uint32_t R, struct sc3_rsp *rsp) {
    struct sc3_req r = { .seq = S.seq++, .op = op, .flags = flags, .magic = SC3_MAGIC_PKT, .token = layer, .pos = pos, .R = R };
    uint32_t fl = 0, nb = 0, len = 0; memset(rsp, 0, sizeof *rsp);
    if (dspqueue_write(S.q, 0, 0, NULL, sizeof r, (const uint8_t *)&r, 2000000u) || dspqueue_read(S.q, &fl, 0, &nb, NULL, sizeof *rsp, &len, (uint8_t *)rsp, 40000000u) || len != sizeof *rsp) { printf("TRANSPORT_FAIL\n"); exit(1); }
    last_dsp = (double)rsp->dsp_ticks / 19.2; if (last_dsp > 50 && n_clk < 8192) clk_mhz[n_clk++] = (double)rsp->reserved[0] / last_dsp;
    return rsp->status;
}
static double rel(const float *y, const float *e) { double n = 0, d = 0; for (int i = 0; i < 2048; i++) { const double z = (double)y[i] - e[i]; n += z * z; d += (double)e[i] * e[i]; } const double q = sqrt(n / d); return isfinite(q) ? q : 1e9; }
static double relh(const __fp16 *y, const float *e) { float f[2048]; for (int i = 0; i < 2048; i++) f[i] = (float)y[i]; return rel(f, e); }
int main(int argc, char **argv) {
    if (argc != 6) return 2;
    const int rounds = atoi(argv[4]); lean = 1; if (rounds < 1 || rounds > 100) return 2;
    setvbuf(stdout, NULL, _IOLBF, 0); struct remote_rpc_control_unsigned_module um = { .domain = dom, .enable = 1 }; if (remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &um, sizeof um)) return 1;
    int f = open(argv[5], O_RDONLY); uint32_t h[4]; if (f < 0) return 2; rd(f, h, 16, 0); const uint32_t M = h[2]; if (M < 512 || M > 2048) return 2;
    pp_cap = M;
    rpcmem_init(); if (qsetup(argv[1], argv[2], 0)) { printf("PPMOE_OVERALL=FAIL setup\n"); return 1; }
    if (h[0] != (uint32_t)first_blk || h[1] != (uint32_t)NL) { printf("PPMOE_OVERALL=FAIL the reference is for other layers\n"); return 1; }
    const size_t each = (size_t)M * (4096 + 8192 + 32 + 32 + 4); uint8_t *ref_ = malloc(each * (size_t)NL); for (int l = 0; l < NL; l++) rd(f, ref_ + each * (size_t)l, each, (off_t)(16 + each * (size_t)l)); close(f);
    uint8_t *sb = S.b[3]; __fp16 *x = (__fp16 *)(sb + SC3_PP_X_OFF(H)), *y = (__fp16 *)(sb + SC3_PP_Y_OFF(H, M, M)); uint32_t *ids = (uint32_t *)(sb + SC3_PP_IDS_OFF(H, M)); float *w = (float *)(sb + SC3_PP_WGT_OFF(H, M)); const uint64_t *tk = (const uint64_t *)(sb + SC3_PP_TICKS_OFF(H, M));
    struct sc3_rsp r; uint32_t sizes[6] = { 1, 33, 256, 511, 1024 }; const int NS = M > 1024 ? 6 : 5; sizes[NS - 1] = M; __fp16 *keep = malloc(M * 4096u); uint32_t *kid = malloc(M * 32u); float *kw = malloc(M * 32u); double *er = malloc(M * 8u);
    for (int l = 0; l < NL; l++) {
        const uint8_t *q = ref_ + each * (size_t)l; const __fp16 *rx = (const void *)q; const float *ry = (const void *)(q + M * 4096u), *rw = (const void *)(q + M * 12320u), *mg = (const void *)(q + M * 12352u); const uint32_t *rid = (const void *)(q + M * 12288u); (void)rw;
        /* the largest first: the smaller ones must repeat its first tokens */
        for (int s = NS - 1; s >= 0; s--) { const uint32_t m = sizes[s]; memcpy(x, rx, M * 4096u); memset(y, 0x7E, M * 4096u); memset(ids, 0xFF, M * 32u); memset(w, 0xFF, M * 32u);
            if (ask(SC3_OP_QWEN4_MOE_BATCH, (uint32_t)l, m, 0, M, &r)) { QFAIL("layer %d batch %u status %d aux %u", l, m, r.status, r.aux); continue; }
            uint32_t other = 0, wide = 0, n = 0, past = 0; for (uint32_t t = 0; t < m; t++) { int same = 1; for (int a = 0; a < 8; a++) { int in = 0; for (int b = 0; b < 8; b++) in |= ids[t * 8 + (uint32_t)a] == rid[t * 8 + (uint32_t)b]; same &= in; } if (!same) { other++; if (mg[t] > 0.02f) wide++; } else er[n++] = relh(y + t * 2048u, ry + t * 2048u); }
            for (size_t i = (size_t)m * 2048u; i < (size_t)M * 2048u; i++) past += ((const uint16_t *)(const void *)y)[i] != 0x7E7Eu;
            if (past) QFAIL("layer %d batch %u wrote past its results", l, m);
            qsort(er, n, 8, cmpd); printf("BATCH blk %d tokens %u passes %llu: error median %.3e p99 %.3e worst %.3e; other experts %u, of them with a clear choice %u\n", first_blk + l, m, (unsigned long long)tk[1], n ? er[n / 2] : 1e9, n ? er[n - 1 - n / 100] : 1e9, n ? er[n - 1] : 1e9, other, wide);
            if (s == NS - 1) { memcpy(keep, y, M * 4096u); memcpy(kid, ids, M * 32u); memcpy(kw, w, M * 32u); memset(y, 0x7E, M * 4096u); if (ask(SC3_OP_QWEN4_MOE_BATCH, (uint32_t)l, m, 0, M, &r)) QFAIL("layer %d again: status %d", l, r.status); }
            const int d0 = memcmp(y, keep, m * 4096u) != 0, d1 = memcmp(ids, kid, m * 32u) != 0, d2 = memcmp(w, kw, m * 32u) != 0; printf("SAME blk %d tokens %u: results differ %d experts %d weights %d\n", first_blk + l, m, d0, d1, d2); fails += d0 | d1 | d2; }
        /* one token at a time */
        { const uint32_t n1 = 128; float *a = (float *)(sb + SC3_MOE_TL_ACT_OFF(H)); const float *o = (const float *)(sb + SC3_MOE_TL_OUT_OFF(H)); const uint32_t *oi = (const uint32_t *)(sb + SC3_MOE_TL_IDS_OFF(H)); const uint64_t *tt = (const uint64_t *)(sb + SC3_MOE_TL_TICKS_OFF(H)); double sum = 0; uint32_t n = 0, other = 0;
          for (uint32_t i = 0; i < n1 * 2048u; i++) a[i] = (float)rx[i];
          if (ask(SC3_OP_QWEN4_MOE_TOKENLOOP, (uint32_t)l, n1, 0, 0, &r)) QFAIL("layer %d one token status %d aux %u", l, r.status, r.aux);
          for (uint32_t t = 0; t < n1; t++) { int same = 1; for (int p = 0; p < 8; p++) { int in = 0; for (int b = 0; b < 8; b++) in |= oi[t * 8 + (uint32_t)p] == rid[t * 8 + (uint32_t)b]; same &= in; } if (same) er[n++] = rel(o + t * 2048u, ry + t * 2048u); else other++; sum += (double)tt[t] / 19.2; }
          qsort(er, n, 8, cmpd); printf("ONE blk %d tokens %u: error median %.3e p99 %.3e worst %.3e; other experts %u; %.1f us per token\n", first_blk + l, n1, n ? er[n / 2] : 1e9, n ? er[n - 1 - n / 100] : 1e9, n ? er[n - 1] : 1e9, other, sum / n1); }
        /* refusals */
        { memcpy(x, rx, M * 4096u); const __fp16 was = x[40 * 2048 + 9], nf[3] = { (__fp16)INFINITY, (__fp16)-INFINITY, (__fp16)NAN }; for (int k = 0; k < 3; k++) { x[40 * 2048 + 9] = nf[k]; int st = ask(SC3_OP_QWEN4_MOE_BATCH, (uint32_t)l, 300, 0, M, &r); if (st != SC3_ST_GEMV_BAD || r.aux != 55u) QFAIL("%s: status %d aux %u", k == 2 ? "not a number" : k ? "minus infinity" : "infinity", st, r.aux); } x[40 * 2048 + 9] = was;
          const uint32_t bad[5][4] = { { 0, 0, M, 0 }, { M + 1u, 0, M, 0 }, { 1, 0, SC3_PP_MAX_M, 0 }, { 1, 1, M, 0 }, { 1, 0, M, 1000 } }; for (int k = 0; k < 5; k++) if (ask(SC3_OP_QWEN4_MOE_BATCH, (uint32_t)l + bad[k][3], bad[k][0], bad[k][1], bad[k][2], &r) != SC3_ST_BAD_ARG) QFAIL("bad request %d accepted", k);
          memcpy(x, rx, M * 4096u); memset(y, 0x7E, 300 * 4096); if (ask(SC3_OP_QWEN4_MOE_BATCH, (uint32_t)l, 300, 0, M, &r) || memcmp(y, keep, 300 * 4096)) QFAIL("layer %d is wrong after a refusal", l); printf("REFUSALS blk %d checked\n", first_blk + l); }
        /* times: the median round of each size */
        for (int s = 0; s < NS; s++) { const uint32_t m = sizes[s]; static double us[100], k[100][8][NK]; static int ix[100]; if (m < 256) continue;
            for (int i = 0; i < rounds; i++) { if (ask(SC3_OP_QWEN4_MOE_BATCH, (uint32_t)l, m, 0, M, &r)) QFAIL("timing status %d aux %u", r.status, r.aux); us[i] = (double)tk[0] / 19.2; for (int t = 0; t < 8; t++) for (int j = 0; j < NK; j++) k[i][t][j] = (double)tk[2 + t * NK + j] / 19.2; ix[i] = i; }
            for (int i = 1; i < rounds; i++) for (int j = i; j > 0 && us[ix[j]] < us[ix[j - 1]]; j--) { const int z = ix[j]; ix[j] = ix[j - 1]; ix[j - 1] = z; }
            const int md = ix[rounds / 2];
            printf("TIMING blk %d tokens %u: %.1f us, %.2f us per token, best %.1f\n", first_blk + l, m, us[md], us[md] / m, us[ix[0]]);
            printf("WORK blk %d tokens %u us, threads 0-6 on average:", first_blk + l, m); for (int j = 0; j < NK; j++) if (j < 8 || j == NK - 1) { double a = 0; for (int t = 0; t < 7; t++) a += k[md][t][j] / 7; printf(" %s=%.0f", kname[j], a); } printf(" | matrix unit:"); for (int j = 8; j < NK; j++) printf(" %s=%.0f", kname[j], k[md][7][j]); printf("\n"); }
        const struct sc3_moe_layer *m = (const struct sc3_moe_layer *)(S.b[0] + H->moe_tab_off) + l; printf("FORMATS blk %d %d %d %d %d\n", first_blk + l, (int)H->desc[m->router_desc].mode, (int)H->desc[m->gate_desc].mode, (int)H->desc[m->up_desc].mode, (int)H->desc[m->down_desc].mode);
    }
    packet(SC3_OP_QUIT, 0, 0, 0, &r); int32_t sr = 0; uint32_t cr = 0, jr = 0; uint64 pk = 0; engine_iface_session_stop(S.h, &sr, &cr, &jr, &pk); dspqueue_close(S.q);
    for (int i = 0; i < n_ar; i++) fastrpc_munmap((int)dom, afd[i], ar[i], asz[i]);
    fastrpc_munmap((int)dom, S.fd[3], S.b[3], S.sz[3]); engine_iface_close(S.h); for (int i = 0; i < n_ar; i++) rpcmem_free(ar[i]); rpcmem_free(S.b[3]);
    if (n_clk) { qsort(clk_mhz, (size_t)n_clk, 8, cmpd); printf("CLOCK MHz n=%d min=%.0f p5=%.0f med=%.0f\n", n_clk, clk_mhz[0], clk_mhz[n_clk / 20], clk_mhz[n_clk / 2]); }
    printf("PPMOE_OVERALL=%s\n", fails ? "FAIL" : "PASS"); fflush(stdout); return fails != 0;
}
