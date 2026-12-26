/* Whole layers for a batch of prompt tokens (needs a library with SC3_PP_BATCH) against one token at a time, on a pack of consecutive layers without an engram step.
 *   1. residuals of every token: a batch after some single tokens, then single tokens after it, beside the same prompt one token at a time
 *   2. the same twice: same bytes; malformed requests
 *   3. DSP time by batch size, and by stage
 * usage: <so> <pack dir> <layer reference> <rounds> */
#define QUASAR_MAIN quasar_unused_main
#include "sc3_quasar_dev_main.c"
enum { BCAP = 512, NT_ = 200, PRE = 4 };
static int askc(uint32_t op, uint32_t first, uint32_t count, uint32_t pos, uint32_t mode, uint32_t R, struct sc3_rsp *rsp) {
    struct sc3_req r = { .seq = S.seq++, .op = op, .flags = count, .magic = SC3_MAGIC_PKT, .token = first, .pos = pos, .mode = mode, .R = R };
    uint32_t fl = 0, nb = 0, len = 0; memset(rsp, 0, sizeof *rsp);
    if (dspqueue_write(S.q, 0, 0, NULL, sizeof r, (const uint8_t *)&r, 2000000u) || dspqueue_read(S.q, &fl, 0, &nb, NULL, sizeof *rsp, &len, (uint8_t *)rsp, 60000000u) || len != sizeof *rsp) { printf("TRANSPORT_FAIL\n"); exit(1); }
    last_dsp = (double)rsp->dsp_ticks / 19.2; if (last_dsp > 50 && n_clk < 8192) clk_mhz[n_clk++] = (double)rsp->reserved[0] / last_dsp;
    return rsp->status;
}
static double rel8(const float *y, const float *e) { double n = 0, d = 0; for (int i = 0; i < 8192; i++) { const double z = (double)y[i] - e[i]; n += z * z; d += (double)e[i] * e[i]; } const double q = sqrt(n / d); return isfinite(q) ? q : 1e9; }
static float *in_, *out; static uint8_t *zero;
static void fresh(void) { sync_state(); memcpy(S.b[2], zero, S.sz[2]); }
static int singles(uint32_t from, uint32_t n) { float *res = (float *)(S.b[3] + SC3_HC_RES_OFF(H)); struct sc3_rsp r; for (uint32_t t = from; t < from + n; t++) { memcpy(res, in_ + (size_t)t * 8192u, 32768); if (askc(SC3_OP_QWEN4_CHAIN, 0, (uint32_t)NL, t, 0, 0, &r)) { QFAIL("one token at %u status %d aux %u layer %u", t, r.status, r.aux, r.argmax); return 1; } memcpy(out + (size_t)t * 8192u, res, 32768); } return 0; }
static int batch(uint32_t from, uint32_t m) { float *res = (float *)(S.b[3] + SC3_PP_RES_OFF(H, BCAP)); struct sc3_rsp r; memcpy(res, in_ + (size_t)from * 8192u, (size_t)m * 32768u); if (askc(SC3_OP_QWEN4_CHAIN_BATCH, 0, (uint32_t)NL, from, m, BCAP, &r)) { QFAIL("batch of %u at %u status %d aux %u layer %u", m, from, r.status, r.aux, r.argmax); return 1; } memcpy(out + (size_t)from * 8192u, res, (size_t)m * 32768u); return 0; }
int main(int argc, char **argv) {
    if (argc != 5) return 2;
    const int rounds = atoi(argv[4]); lean = 1; if (rounds < 1 || rounds > 50) return 2;
    setvbuf(stdout, NULL, _IOLBF, 0); struct remote_rpc_control_unsigned_module um = { .domain = dom, .enable = 1 }; if (remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &um, sizeof um)) return 1;
    pp_cap = BCAP; pp_whole = 1; rpcmem_init(); if (qsetup(argv[1], argv[2], 0)) { printf("PPCHAIN_OVERALL=FAIL setup\n"); return 1; }
    uint32_t h[4]; int f = open(argv[3], O_RDONLY); if (f < 0) return 2; rd(f, h, 16, 0); ref_t = h[2]; if (h[0] != (uint32_t)first_blk || h[1] != (uint32_t)NL || !ref_t || ref_t > 64) { printf("reference is for other layers\n"); return 2; }
    const size_t rn = (size_t)ref_t * (size_t)(2 * NL) * REC; ref = malloc(rn * 4); rd(f, ref, rn * 4, 16); close(f); const int big = getenv("PP_NT") ? atoi(getenv("PP_NT")) : NT_, BB = big - PRE - 6; if (big < 14 || big > NT_ || big % 2) return 2;
    const size_t TB = (size_t)BCAP * 32768u; in_ = malloc(TB); out = malloc(TB); float *one = malloc(TB), *first = malloc(TB); zero = malloc(S.sz[2]); sync_state(); memcpy(zero, S.b[2], S.sz[2]); uint8_t *st = malloc(S.sz[2]);
    for (uint32_t t = 0; t < BCAP; t++) input(in_ + (size_t)t * 8192u, t);
    struct sc3_rsp r; double e[NT_]; if (singles(0, (uint32_t)big)) goto end; memcpy(one, out, TB); const double us1 = last_dsp;
    for (int k = 0; k < 2; k++) { fresh(); memset(out, 0, TB); if (singles(0, PRE) || batch(PRE, (uint32_t)BB) || singles((uint32_t)(PRE + BB), 6)) goto end; sync_state();
        if (!k) { memcpy(first, out, TB); memcpy(st, S.b[2], S.sz[2]); } else { const int d0 = memcmp(first, out, TB) != 0, d1 = memcmp(st, S.b[2], S.sz[2]) != 0; fails += d0 | d1; printf("SAME results differ %d state differs %d\n", d0, d1); } }
    if (getenv("PP_DUMP")) { /* inputs, one token at a time, with the batch: for an exact calculation, sim-test/ppgdn/chain_exact.py */
        FILE *g = fopen(getenv("PP_DUMP"), "wb"); const uint32_t n_ = (uint32_t)big; if (!g || fwrite(&n_, 4, 1, g) != 1 || fwrite(in_, 32768, n_, g) != n_ || fwrite(one, 32768, n_, g) != n_ || fwrite(out, 32768, n_, g) != n_ || fclose(g)) QFAIL("no dump"); }
    { double wb = 0, wa = 0; int nan_ = 0; for (int t = PRE; t < big; t++) { e[t - PRE] = rel8(out + (size_t)t * 8192u, one + (size_t)t * 8192u); nan_ += !(e[t - PRE] < 1e8); if (t < PRE + BB) wb = fmax(wb, e[t - PRE]); else wa = fmax(wa, e[t - PRE]); } double q[NT_]; memcpy(q, e, sizeof q); qsort(q, (size_t)BB, 8, cmpd); printf("AGAINST one token at a time: batch of %d after %d: median %.3e worst %.3e; single tokens after it: worst %.3e; not finite %d\n", BB, PRE, q[BB / 2], wb, wa, nan_);
      double same = 0; for (int t = PRE; t < big; t++) same = fmax(same, rel8(in_ + (size_t)t * 8192u, one + (size_t)t * 8192u)); printf("CHANGE by the layers themselves: worst %.3e\n", same); if (nan_ || wb > 1 || wa > 1) fails++; /* only nonsense: small roundings grow over the layers, so accuracy is judged against the exact result, chain_exact.py judge */ }
    { const uint32_t bad[6][5] = { { 0, (uint32_t)NL, 3, BCAP, 0 }, { 0, (uint32_t)NL, 0, BCAP, 0 }, { 0, (uint32_t)NL, BCAP + 2u, BCAP, 0 }, { 0, (uint32_t)NL, 8, 1024, 0 }, { 0, (uint32_t)NL + 1u, 8, BCAP, 0 }, { 0, (uint32_t)NL, 8, BCAP, KV_CAP - 4u } }; for (int k = 0; k < 6; k++) if (askc(SC3_OP_QWEN4_CHAIN_BATCH, bad[k][0], bad[k][1], bad[k][4], bad[k][2], bad[k][3], &r) == SC3_ST_OK || r.status == SC3_ST_GEMV_BAD) QFAIL("bad request %d: status %d", k, r.status); printf("REFUSALS checked\n"); }
    { fresh(); if (batch(0, 32)) goto end; const uint32_t sz[3] = { 64, 256, BCAP }; static double d[50]; static const char *const sn[8] = { "mix", "indexer/engram", "attention", "combine", "mix", "experts", "combine", "-" };
      for (int s = 0; s < 3; s++) { if (rounds < 3 && sz[s] > 64) continue; for (int i = 0; i < rounds; i++) { fresh(); if (batch(0, sz[s])) goto end; d[i] = last_dsp; } const uint32_t *tk = (const uint32_t *)(S.b[3] + SC3_CHAIN_TICKS_OFF(H)); qsort(d, (size_t)rounds, 8, cmpd); printf("TIMING tokens %u: %.1f us per token (%d layers); one at a time %.1f\n", sz[s], d[rounds / 2] / sz[s], NL, us1);
        for (int l = 0; l < NL; l++) { printf("STAGES blk %d %s us per token:", first_blk + l, is_fa(l) ? "attention" : "gdn"); for (int k = 0; k < 7; k++) printf(" %s %.1f", sn[k], tk[l * 8 + k] / 19.2 / sz[s]); printf("\n"); } } }
end:
    packet(SC3_OP_QUIT, 0, 0, 0, &r); int32_t sr = 0; uint32_t cr = 0, jr = 0; uint64 pk = 0; engine_iface_session_stop(S.h, &sr, &cr, &jr, &pk); dspqueue_close(S.q);
    for (int i = 0; i < n_ar; i++) fastrpc_munmap((int)dom, afd[i], ar[i], asz[i]);
    fastrpc_munmap((int)dom, S.fd[3], S.b[3], S.sz[3]); engine_iface_close(S.h); for (int i = 0; i < n_ar; i++) rpcmem_free(ar[i]); rpcmem_free(S.b[3]);
    if (n_clk) { qsort(clk_mhz, (size_t)n_clk, 8, cmpd); printf("CLOCK MHz n=%d min=%.0f p5=%.0f med=%.0f\n", n_clk, clk_mhz[0], clk_mhz[n_clk / 20], clk_mhz[n_clk / 2]); }
    printf("PPCHAIN_OVERALL=%s\n", fails ? "FAIL" : "PASS"); fflush(stdout); return fails != 0;
}
