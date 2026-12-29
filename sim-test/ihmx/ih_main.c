/* TEST ONLY: usage: <so> <pack dir> <cases file> <results file>. Cases: records of IH_END bytes as the engine takes them; results: 256 + 8192 bytes each. */
#include "gdn_part.c" /* sc3_pp_gdn_main.c with its main renamed */
#include "ih_case.h"
int main(int argc, char **argv) {
    if (argc != 5) return 2;
    lean = 1; setvbuf(stdout, NULL, _IOLBF, 0); FILE *f = fopen(argv[3], "rb"), *o = fopen(argv[4], "wbx"); if (!f || !o) return 2;
    struct remote_rpc_control_unsigned_module um = { .domain = dom, .enable = 1 }; if (remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &um, sizeof um)) return 1;
    M = 2048; pp_cap = M; rpcmem_init(); if (qsetup(argv[1], argv[2], 0)) { printf("IH_OVERALL=FAIL setup\n"); return 1; }
    uint8_t *in = S.b[3] + SC3_PP_X_OFF(H); const uint8_t *res = S.b[3] + SC3_PP_Y_OFF(H, M, M); struct sc3_rsp r; int n = 0;
    static uint8_t rec[IH_END]; while (fread(rec, 1, IH_END, f) == IH_END) { memcpy(in, rec, IH_END); const int st = ask(SC3_OP_QWEN4_GDN_BATCH, 0, M, IH_FLAG, M, &r); if (st) { QFAIL("case %d: status %d aux %u", n, st, r.aux); break; } fwrite(res, 1, 256 + 8192, o); fflush(o); n++; }
    fclose(o); packet(SC3_OP_QUIT, 0, 0, 0, &r); int32_t sr = 0; uint32_t cr = 0, jr = 0; uint64 pk = 0; engine_iface_session_stop(S.h, &sr, &cr, &jr, &pk); dspqueue_close(S.q);
    for (int i = 0; i < n_ar; i++) fastrpc_munmap((int)dom, afd[i], ar[i], asz[i]);
    fastrpc_munmap((int)dom, S.fd[3], S.b[3], S.sz[3]); engine_iface_close(S.h); for (int i = 0; i < n_ar; i++) rpcmem_free(ar[i]);
    rpcmem_free(S.b[3]); if (n_clk) { qsort(clk_mhz, (size_t)n_clk, 8, cmpd); printf("CLOCK MHz n=%d p5=%.0f med=%.0f\n", n_clk, clk_mhz[n_clk / 20], clk_mhz[n_clk / 2]); }
    printf("%d cases\nIH_OVERALL=%s\n", n, fails ? "FAIL" : "PASS"); return fails != 0;
}
