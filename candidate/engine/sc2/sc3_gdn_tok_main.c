/* GDN layers with several tokens per pass against one at a time (needs a library with SC3_TWO_TOK), on a pack of consecutive layers.
 *   1. 24 real inputs per layer: outputs, history and state byte for byte, for 2 to 4 tokens per pass, without and with a copy after each token
 *   2. refusals leave the state alone
 *   3. DSP time per token, one and several tokens per pass taking turns
 * A layer's second state slot is the next GDN layer's; its content is cleared before every use.
 * usage: <so> <pack dir> <ref file> <rounds> */
#define QUASAR_MAIN quasar_unused_main
#define engine_iface_open tok_open /* the header then declares tok_open, and qsetup calls it */
#include "sc3_quasar_dev_main.c"
#undef engine_iface_open
AEEResult engine_iface_open(const char *uri, remote_handle64 *h);
enum { T1 = 24, TT = 32 };
AEEResult tok_open(const char *uri, remote_handle64 *h) { /* the header is complete, the session not yet set up: give layers a second slot */
    struct sc3_gdn_layer *g = (struct sc3_gdn_layer *)(S.b[0] + H->gdn_tab_off);
    for (uint32_t i = 0; i + 1u < H->gdn_n_layers; i++) { const uint32_t d = g[i + 1].ring_off - g[i].ring_off; if (d >= 98304u + 2097152u && !(d & 127u)) { g[i].reserved = d; g[i].flags |= 1u << 8; } }
    return engine_iface_open(uri, h);
}
static int loop(uint32_t layer, uint32_t M, uint32_t per, uint32_t keep, struct sc3_rsp *rsp) {
    struct sc3_req r = { .seq = S.seq++, .op = SC3_OP_QWEN4_GDN_TOKENLOOP, .flags = 0, .magic = SC3_MAGIC_PKT, .token = layer, .pos = M, .mode = per, .R = keep };
    uint32_t fl = 0, nb = 0, len = 0; memset(rsp, 0, sizeof *rsp);
    if (dspqueue_write(S.q, 0, 0, NULL, sizeof r, (const uint8_t *)&r, 2000000u) || dspqueue_read(S.q, &fl, 0, &nb, NULL, sizeof *rsp, &len, (uint8_t *)rsp, 20000000u) || len != sizeof *rsp) { printf("TRANSPORT_FAIL\n"); exit(1); }
    last_dsp = (double)rsp->dsp_ticks / 19.2; if (last_dsp > 50 && n_clk < 8192) clk_mhz[n_clk++] = (double)rsp->reserved[0] / last_dsp;
    return rsp->status;
}
static void clear(const struct sc3_gdn_layer *g) { sync_state(); for (uint32_t i = 0; i <= SC3_GDN_SPARE(g); i++) { memset(S.b[2] + g->ring_off + i * g->reserved, 0, 98304); memset(S.b[2] + g->state_off + i * g->reserved, 0, 2097152); } }
static int same(const struct sc3_gdn_layer *g, uint32_t slot, const uint8_t *want) { const uint8_t *b = S.b[2] + slot * g->reserved; return !memcmp(b + g->ring_off, want, 98304) && !memcmp(b + g->state_off, want + 98304, 2097152); }
static void save(const struct sc3_gdn_layer *g, uint8_t *to) { memcpy(to, S.b[2] + g->ring_off, 98304); memcpy(to + 98304, S.b[2] + g->state_off, 2097152); }
int main(int argc, char **argv) {
    if (argc != 5) return 2;
    const int rounds = atoi(argv[4]); lean = 1; if (rounds < 1 || rounds > 200) return 2;
    setvbuf(stdout, NULL, _IOLBF, 0); struct remote_rpc_control_unsigned_module um = { .domain = dom, .enable = 1 }; if (remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &um, sizeof um)) return 1;
    rpcmem_init(); if (qsetup(argv[1], argv[2], 0)) { printf("GDNTOK_OVERALL=FAIL setup\n"); return 1; }
    uint32_t h[4]; int f = open(argv[3], O_RDONLY); if (f < 0) return 2; rd(f, h, 16, 0); ref_t = h[2]; if (h[0] != (uint32_t)first_blk || h[1] != (uint32_t)NL || !ref_t || ref_t > 64) { printf("reference is for other layers\n"); return 2; }
    const size_t rn = (size_t)ref_t * (size_t)(2 * NL) * REC; ref = malloc(rn * 4); rd(f, ref, rn * 4, 16); close(f);
    float *x = (float *)(S.b[3] + SC3_GDN_TL_ACT_OFF(H)), *y = (float *)(S.b[3] + SC3_GDN_TL_OUT_OFF(H)), *want = malloc(TT * 8192); uint8_t *end = malloc(2195456), *prev = malloc(2195456); struct sc3_rsp r;
    const struct sc3_gdn_layer *gt = (const struct sc3_gdn_layer *)(S.b[0] + H->gdn_tab_off); static const struct { uint32_t n, keep; } P[] = { {2,0}, {2,1}, {3,0}, {4,0} }; int gi = -1, copies = 0;
    for (int l = 0; l < NL; l++) if (!is_fa(l)) {
        const struct sc3_gdn_layer *g = gt + ++gi; const uint32_t sp = SC3_GDN_SPARE(g); copies += sp > 0;
        for (uint32_t t = 0; t < TT; t++) { fill(0x51u * t + (uint32_t)l, 2048); const float *b = rec(t % ref_t, l, 0) + 8192; for (int k = 0; k < 2048; k++) x[t * 2048u + k] = b[k] * (t < ref_t ? 1.f : 1.f + in_buf[k]); }
        clear(g); if (loop((uint32_t)gi, T1 - 1, 0, 0, &r)) QFAIL("layer %d one token status %d aux %u", l, r.status, r.aux); sync_state(); save(g, prev);
        clear(g); if (loop((uint32_t)gi, T1, 0, 0, &r)) QFAIL("layer %d one token status %d aux %u", l, r.status, r.aux); sync_state(); save(g, end); memcpy(want, y, T1 * 8192);
        for (int k = 0; k < T1 * 2048; k++) if (!(fabsf(want[k]) < 1e30f)) { QFAIL("layer %d result %d not finite", l, k); break; }
        for (int k = 0; k < 4; k++) {
            if (P[k].keep && !sp) continue;
            clear(g); memset(y, 0, T1 * 8192); if (loop((uint32_t)gi, T1, P[k].n, P[k].keep, &r)) QFAIL("layer %d pass of %u status %d aux %u", l, P[k].n, r.status, r.aux); sync_state();
            const int out = memcmp(y, want, T1 * 8192) != 0, st = !same(g, 0, end) || (P[k].keep && !same(g, 1, prev)); printf("SAME blk %d tokens per pass %u copies %u: outputs differ %d state differs %d\n", first_blk + l, P[k].n, P[k].keep, out, st); if (out || st) fails++;
        }
        /* 2: state now holds `end` */
        clear(g); if (loop((uint32_t)gi, T1, 0, 0, &r)) fails++;
        const float was = x[2048 + 9]; x[2048 + 9] = NAN; if (loop((uint32_t)gi, 2, 2, sp > 0, &r) != SC3_ST_GEMV_BAD || r.aux != 55u) QFAIL("layer %d NaN in the second token: status %d aux %u", l, r.status, r.aux);
        x[2048 + 9] = was;
        if (loop((uint32_t)gi, 8, 5, 0, &r) == SC3_ST_OK) QFAIL("five tokens per pass accepted");
        if (loop((uint32_t)gi, 8, sp ? 3 : 2, 1, &r) == SC3_ST_OK) QFAIL("copies without slots accepted");
        sync_state(); if (!same(g, 0, end)) QFAIL("layer %d a refusal changed the state", l);
        /* 3 */
        static double d[5][200]; clear(g);
        for (int i = 0; i < rounds; i++) for (int q = 0; q < 5; q++) { const int k = (q + i) % 5; if (k && P[k - 1].keep && !sp) continue; if (loop((uint32_t)gi, TT, k ? P[k - 1].n : 0, k ? P[k - 1].keep : 0, &r)) QFAIL("timing status %d aux %u", r.status, r.aux); d[k][i] = last_dsp / TT; }
        printf("TIMING blk %d us per token:", first_blk + l); for (int k = 0; k < 5; k++) { if (k && P[k - 1].keep && !sp) continue; qsort(d[k], (size_t)rounds, 8, cmpd); printf(" %s%u%s=%.1f", k ? "n" : "one", k ? P[k - 1].n : 1, k && P[k - 1].keep ? "+copies" : "", d[k][rounds / 2]); }
        printf(" matrices %d %d\n", (int)H->desc[g->qkvz_desc].mode, (int)H->desc[g->ssm_out_desc].mode);
    }
    if (!copies) QFAIL("no layer had a second slot");
    packet(SC3_OP_QUIT, 0, 0, 0, &r); int32_t sr = 0; uint32_t cr = 0, jr = 0; uint64 pk = 0; engine_iface_session_stop(S.h, &sr, &cr, &jr, &pk); dspqueue_close(S.q);
    for (int i = 0; i < n_ar; i++) fastrpc_munmap((int)dom, afd[i], ar[i], asz[i]);
    fastrpc_munmap((int)dom, S.fd[3], S.b[3], S.sz[3]); engine_iface_close(S.h); for (int i = 0; i < n_ar; i++) rpcmem_free(ar[i]); rpcmem_free(S.b[3]);
    if (n_clk) { qsort(clk_mhz, (size_t)n_clk, 8, cmpd); printf("CLOCK MHz n=%d min=%.0f p5=%.0f med=%.0f\n", n_clk, clk_mhz[0], clk_mhz[n_clk / 20], clk_mhz[n_clk / 2]); }
    printf("GDNTOK_OVERALL=%s\n", fails ? "FAIL" : "PASS"); fflush(stdout); return fails != 0;
}
