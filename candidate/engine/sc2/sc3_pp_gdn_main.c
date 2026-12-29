/* GDN layers for a whole batch of prompt tokens on the matrix unit (needs a library with SC3_PP_BATCH), on a pack of consecutive layers. All from empty history and state unless said otherwise.
 *   1. outputs, history and state of batches of 1 token up to all of the reference (128 to 2,048) against the exact ones, beside the error of one token at a time; the same batch twice gives the same bytes
 *   2. a prompt in pieces, some of them one token at a time
 *   3. refusals leave history and state alone
 *   4. DSP time by batch size, and by phase
 * usage: <so> <pack dir> <layer reference> <rounds> <batch reference, sim-test/ppgdn/batch_ref.c> */
#define QUASAR_MAIN quasar_unused_main
#include "sc3_quasar_dev_main.c"
enum { NK = 12, NP = 6 };
static const char *const pname[NP] = { "tiles", "input-matrix", "gates-matrix", "convolution", "state", "output-matrix" };
static int ask(uint32_t op, uint32_t layer, uint32_t pos, uint32_t flags, uint32_t R, struct sc3_rsp *rsp) {
    struct sc3_req r = { .seq = S.seq++, .op = op, .flags = flags, .magic = SC3_MAGIC_PKT, .token = layer, .pos = pos, .R = R };
    uint32_t fl = 0, nb = 0, len = 0; memset(rsp, 0, sizeof *rsp);
    if (dspqueue_write(S.q, 0, 0, NULL, sizeof r, (const uint8_t *)&r, 2000000u) || dspqueue_read(S.q, &fl, 0, &nb, NULL, sizeof *rsp, &len, (uint8_t *)rsp, 40000000u) || len != sizeof *rsp) { printf("TRANSPORT_FAIL\n"); exit(1); }
    last_dsp = (double)rsp->dsp_ticks / 19.2; if (last_dsp > 50 && n_clk < 8192) clk_mhz[n_clk++] = (double)rsp->reserved[0] / last_dsp;
    return rsp->status;
}
static double rel(const float *y, const float *e, size_t c) { double n = 0, d = 0; for (size_t i = 0; i < c; i++) { const double z = (double)y[i] - e[i]; n += z * z; d += (double)e[i] * e[i]; } const double q = sqrt(n / d); return isfinite(q) ? q : 1e9; }
static double relh(const __fp16 *y, const float *e) { float f[2048]; for (int i = 0; i < 2048; i++) f[i] = (float)y[i]; return rel(f, e, 2048); }
static void clear(const struct sc3_gdn_layer *g) { sync_state(); memset(S.b[2] + g->ring_off, 0, 98304); memset(S.b[2] + g->state_off, 0, 2097152); }
static void save(const struct sc3_gdn_layer *g, uint8_t *to) { sync_state(); memcpy(to, S.b[2] + g->ring_off, 98304); memcpy(to + 98304, S.b[2] + g->state_off, 2097152); }
static uint32_t M; static __fp16 *x, *y; static const __fp16 *rx; static const float *ry; static double *er;
static int batch(uint32_t l, uint32_t from, uint32_t n) { struct sc3_rsp r; memcpy(x, rx + (size_t)from * 2048u, (size_t)n * 4096u); memset(y, 0x7E, (size_t)M * 4096u); const int st = ask(SC3_OP_QWEN4_GDN_BATCH, l, n, 0, M, &r); if (st) { QFAIL("gdn layer %u batch %u status %d aux %u", l, n, st, r.aux); return 1; }
    for (size_t i = (size_t)n * 2048u; i < (size_t)M * 2048u; i++) if (((const uint16_t *)(const void *)y)[i] != 0x7E7Eu) { QFAIL("gdn layer %u batch %u wrote past its results", l, n); return 1; }
    for (uint32_t t = 0; t < n; t++) er[from + t] = relh(y + (size_t)t * 2048u, ry + (size_t)(from + t) * 2048u);
    return 0;
}
static double one_us; static int single(uint32_t l, uint32_t from, uint32_t n) { struct sc3_rsp r; float *a = (float *)(S.b[3] + SC3_GDN_TL_ACT_OFF(H)); const float *o = (const float *)(S.b[3] + SC3_GDN_TL_OUT_OFF(H)); for (size_t i = 0; i < (size_t)n * 2048u; i++) a[i] = (float)rx[(size_t)from * 2048u + i];
    if (ask(SC3_OP_QWEN4_GDN_TOKENLOOP, l, n, 0, 0, &r)) { QFAIL("gdn layer %u one token status %d aux %u", l, r.status, r.aux); return 1; } one_us = last_dsp / n; for (uint32_t t = 0; t < n; t++) er[from + t] = rel(o + (size_t)t * 2048u, ry + (size_t)(from + t) * 2048u, 2048); return 0; }
static void errors(const char *what, int b, uint32_t n) { double *q = malloc(n * 8u); memcpy(q, er, n * 8u); qsort(q, n, 8, cmpd); printf("%s blk %d tokens %u: error median %.3e p99 %.3e worst %.3e", what, b, n, q[n / 2], q[n - 1 - n / 100], q[n - 1]); free(q); }
int main(int argc, char **argv) {
    if (argc != 6) return 2;
    const int rounds = atoi(argv[4]); lean = 1; if (rounds < 1 || rounds > 100) return 2;
    setvbuf(stdout, NULL, _IOLBF, 0); struct remote_rpc_control_unsigned_module um = { .domain = dom, .enable = 1 }; if (remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &um, sizeof um)) return 1;
    int f = open(argv[5], O_RDONLY); uint32_t h[4]; if (f < 0) return 2; rd(f, h, 16, 0); M = h[2]; const uint32_t N1 = h[3]; if (M < 128 || M > 2048 || N1 != 128) return 2;
    pp_cap = M; rpcmem_init(); if (qsetup(argv[1], argv[2], 0)) { printf("PPGDN_OVERALL=FAIL setup\n"); return 1; }
    if (h[0] != (uint32_t)first_blk || h[1] != (uint32_t)NL) { printf("PPGDN_OVERALL=FAIL the reference is for other layers\n"); return 1; }
    const size_t SB = 98304u + 2097152u, each = (size_t)M * 12288u + 2u * SB; uint8_t *ref_ = malloc(each); er = malloc(M * 8u); x = (__fp16 *)(S.b[3] + SC3_PP_X_OFF(H)); y = (__fp16 *)(S.b[3] + SC3_PP_Y_OFF(H, M, M)); const uint64_t *tk = (const uint64_t *)(S.b[3] + SC3_PP_TICKS_OFF(H, M));
    uint32_t sizes[7] = { 1, 33, 128, 256, 511, 1024, 2048 }; int NS = 0; while (NS < 7 && sizes[NS] < M) NS++; sizes[NS++] = M;
    __fp16 *keep = malloc((size_t)M * 4096u); uint8_t *s0 = malloc(SB), *s1 = malloc(SB); struct sc3_rsp r; const struct sc3_gdn_layer *gt = (const struct sc3_gdn_layer *)(S.b[0] + H->gdn_tab_off); int gi = -1;
    for (int l = 0; l < NL; l++) if (!is_fa(l)) {
        const uint32_t L = (uint32_t)++gi; const struct sc3_gdn_layer *g = gt + gi; const int b = first_blk + l; rd(f, ref_, each, (off_t)(16 + each * (size_t)gi)); rx = (const void *)ref_; ry = (const void *)(ref_ + (size_t)M * 4096u); const float *es[2] = { (const void *)(ref_ + (size_t)M * 12288u), (const void *)(ref_ + (size_t)M * 12288u + SB) };
        clear(g); if (!single(L, 0, N1)) { save(g, s0); errors("ONE", b, N1); printf("; history %.3e state %.3e; %.1f us per token\n", rel((float *)(void *)s0, es[0], 24576), rel((float *)(void *)s0 + 24576, es[0] + 24576, 524288), one_us); }
        for (int s = NS - 1; s >= 0; s--) { const uint32_t m = sizes[s]; clear(g); if (batch(L, 0, m)) continue; save(g, s0); errors("BATCH", b, m); const float *e = m == M ? es[1] : m == N1 ? es[0] : NULL;
            if (e) printf("; history %.3e state %.3e\n", rel((float *)(void *)s0, e, 24576), rel((float *)(void *)s0 + 24576, e + 24576, 524288)); else printf("\n");
            const int first = s == NS - 1 ? 0 : memcmp(y, keep, (size_t)m * 4096u) != 0; if (s == NS - 1) memcpy(keep, y, (size_t)M * 4096u); __fp16 *was = malloc((size_t)m * 4096u); memcpy(was, y, (size_t)m * 4096u);
            clear(g); if (batch(L, 0, m)) { free(was); continue; } save(g, s1); const int d0 = memcmp(y, was, (size_t)m * 4096u) != 0, d1 = memcmp(s0, s1, SB) != 0; free(was); fails += d0 | d1; printf("SAME blk %d tokens %u: outputs differ %d state differs %d; from the largest batch %d\n", b, m, d0, d1, first); }
        /* in pieces: 5 tokens one at a time, a batch, 3 one at a time, the rest */
        clear(g); if (!single(L, 0, 5) && !batch(L, 5, M / 2u) && !single(L, 5 + M / 2u, 3) && !batch(L, 8 + M / 2u, M - 8 - M / 2u)) { save(g, s0); errors("PIECES", b, M); printf("; history %.3e state %.3e\n", rel((float *)(void *)s0, es[1], 24576), rel((float *)(void *)s0 + 24576, es[1] + 24576, 524288)); }
        /* refusals: s0 is what history and state hold */
        save(g, s0); const uint32_t n = M < 300 ? 100 : 300; memcpy(x, rx, (size_t)M * 4096u); const __fp16 v = x[40 * 2048 + 9], nf[3] = { (__fp16)INFINITY, (__fp16)-INFINITY, (__fp16)NAN }; for (int k = 0; k < 3; k++) { x[40 * 2048 + 9] = nf[k]; const int st = ask(SC3_OP_QWEN4_GDN_BATCH, L, n, 0, M, &r); if (st != SC3_ST_GEMV_BAD || r.aux != 55u) QFAIL("%s: status %d aux %u", k == 2 ? "not a number" : k ? "minus infinity" : "infinity", st, r.aux); } x[40 * 2048 + 9] = v;
        const uint32_t bad[5][4] = { { 0, 0, M, 0 }, { M + 1u, 0, M, 0 }, { 1, 0, SC3_PP_MAX_M, 0 }, { 1, 1, M, 0 }, { 1, 0, M, 1000 } }; for (int k = 0; k < 5; k++) if (ask(SC3_OP_QWEN4_GDN_BATCH, L + bad[k][3], bad[k][0], bad[k][1], bad[k][2], &r) != SC3_ST_BAD_ARG) QFAIL("bad request %d accepted", k);
        save(g, s1); if (memcmp(s0, s1, SB)) QFAIL("layer %d: a refusal changed history or state", l); clear(g); if (!batch(L, 0, n) && memcmp(y, keep, (size_t)(n / 32u * 32u) * 4096u)) printf("NOTE blk %d: after a refusal the first results differ from the largest batch\n", b); errors("AFTER", b, n); printf("\nREFUSALS blk %d checked\n", b);
        /* times: the median round of each size; history and state go on */
        for (int s = 0; s < NS; s++) { const uint32_t m = sizes[s]; static double us[100], k[100][8][NK]; static int ix[100]; if (m < 128) continue; clear(g); memcpy(x, rx, (size_t)m * 4096u);
            for (int i = 0; i < rounds; i++) { if (ask(SC3_OP_QWEN4_GDN_BATCH, L, m, 0, M, &r)) { QFAIL("timing status %d aux %u", r.status, r.aux); } us[i] = (double)tk[0] / 19.2; for (int t = 0; t < 8; t++) for (int j = 0; j < NK; j++) k[i][t][j] = (double)tk[2 + t * NK + j] / 19.2; ix[i] = i; }
            for (int i = 1; i < rounds; i++) for (int j = i; j > 0 && us[ix[j]] < us[ix[j - 1]]; j--) { const int z = ix[j]; ix[j] = ix[j - 1]; ix[j - 1] = z; }
            const int md = ix[rounds / 2]; printf("TIMING blk %d tokens %u: %.1f us, %.2f us per token, best %.1f\n", b, m, us[md], us[md] / m, us[ix[0]]);
            printf("WORK blk %d tokens %u us, threads 0-6 work+wait, matrix unit work+wait:", b, m); for (int p = 0; p < NP; p++) { double a = 0, w = 0; for (int t = 0; t < 7; t++) { a += k[md][t][p] / 7; w += k[md][t][NP + p] / 7; } printf(" %s=%.0f+%.0f,%.0f+%.0f", pname[p], a, w, k[md][7][p], k[md][7][NP + p]); } printf("\n"); }
        printf("FORMATS blk %d %d %d %d\n", b, (int)H->desc[g->qkvz_desc].mode, (int)H->desc[g->ba_desc].mode, (int)H->desc[g->ssm_out_desc].mode);
    }
    close(f); packet(SC3_OP_QUIT, 0, 0, 0, &r); int32_t sr = 0; uint32_t cr = 0, jr = 0; uint64 pk = 0; engine_iface_session_stop(S.h, &sr, &cr, &jr, &pk); dspqueue_close(S.q);
    for (int i = 0; i < n_ar; i++) fastrpc_munmap((int)dom, afd[i], ar[i], asz[i]);
    fastrpc_munmap((int)dom, S.fd[3], S.b[3], S.sz[3]); engine_iface_close(S.h); for (int i = 0; i < n_ar; i++) rpcmem_free(ar[i]); rpcmem_free(S.b[3]);
    if (n_clk) { qsort(clk_mhz, (size_t)n_clk, 8, cmpd); printf("CLOCK MHz n=%d min=%.0f p5=%.0f med=%.0f\n", n_clk, clk_mhz[0], clk_mhz[n_clk / 20], clk_mhz[n_clk / 2]); }
    printf("PPGDN_OVERALL=%s\n", fails ? "FAIL" : "PASS"); fflush(stdout); return fails != 0;
}
