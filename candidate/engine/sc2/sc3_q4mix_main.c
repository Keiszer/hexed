/* All four Qwen4 blocks (MoE, GDN, full attention, indexer) in one session,
 * one real layer each, in a seeded random order. Every step the host writes a
 * fresh input and poisons the output area, so a missing cache operation shows
 * up as stale input, stale output or overwritten input. Run it on a full-flush
 * and a lean-cache library and compare outputs.bin and steps.txt.
 * With a block name as last argument the session holds only that block (fa
 * includes the indexer) and runs only its steps of the same schedule: its
 * steps.txt lines must equal the mixed session's.
 * Built with SC3_QWEN4_HC and given the output directory of sim-test/hc/hc_ref,
 * it also checks the hyper-connections against fp64 and runs layer 0 whole
 * (mix, GDN, combine, mix, MoE, combine) as separate packets.
 * usage: <so> <shard6.gguf> <plan-moe dir> <pack.bin> <out dir> <lean 0|1> [all|moe|gdn|fa] [hc data dir] */
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wunused-variable"
#define main sc3_q4b_unused_main
#include "sc3_q4b_qsa_main.c"
#undef main
#ifdef Q4MIX_MAIN /* included for its helpers */
#define main Q4MIX_MAIN
#endif
#include <fcntl.h>
#include <unistd.h>

#define CAP 1024u
#define N_STEPS 240
#define SNAP_AT 80
#define REPLAY 24
#define RESTORE_AT 160
enum { OP_MOE, OP_MOE_TL, OP_GDN, OP_GDN_TL, OP_FA, OP_QSA, N_OPS };
static const char *op_name[N_OPS] = { "moe", "moe_loop", "gdn", "gdn_loop", "fa", "qsa" };

static struct {
    remote_handle64 h; dspqueue_t q; uint8_t *b[4]; int fd[4]; uint64_t sz[4]; uint32_t seq;
} S; /* b: weights 0, weights 1, state, S */
static struct sc3_header *H;
static FILE *fout, *fstep; static const char *out_dir; static int lean, fails;
static uint32_t have = 7u; /* blocks in the session: 1 MoE, 2 GDN, 4 FA + indexer */
static uint32_t fa_state; static uint32_t pos_fa, pos_q; static double last_dsp, last_host;
static float in_buf[256 * 2048]; static const char *hc_dir;

static uint64_t fnv(uint64_t h, const void *p, size_t n) {
    const uint8_t *b = p; for (size_t i = 0; i < n; i++) h = (h ^ b[i]) * 1099511628211ull; return h;
}
static double us(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec * 1e6 + (double)t.tv_nsec / 1e3; }
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static uint32_t mix(uint32_t *s) { *s ^= *s << 13; *s ^= *s >> 17; *s ^= *s << 5; return *s; }

static double clk_mhz[8192]; static int n_clk; /* core clock of every request over 50 us, where the library reports it */
static void (*on_lost)(void); /* the DSP does not answer any more: what the program does instead of exit(), which waits in the fastrpc library for ever */
static int packet(uint32_t op, uint32_t token, uint32_t pos, uint32_t flags, struct sc3_rsp *rsp) {
    struct sc3_req r = { .seq = S.seq++, .op = op, .flags = flags, .magic = SC3_MAGIC_PKT, .token = token, .pos = pos };
    uint32_t fl = 0, nb = 0, len = 0; memset(rsp, 0, sizeof *rsp);
    double t0 = us();
    if (dspqueue_write(S.q, 0, 0, NULL, sizeof r, (const uint8_t *)&r, 2000000u) ||
        dspqueue_read(S.q, &fl, 0, &nb, NULL, sizeof *rsp, &len, (uint8_t *)rsp, 20000000u) || len != sizeof *rsp) {
        printf("TRANSPORT_FAIL op=%u\n", op); if (on_lost) on_lost(); exit(1);
    }
    last_host = us() - t0; last_dsp = (double)rsp->dsp_ticks / 19.2;
    if (last_dsp > 50 && n_clk < 8192) clk_mhz[n_clk++] = (double)rsp->reserved[0] / last_dsp;
    return rsp->status;
}
/* The host may touch the state arena only after this. */
static void sync_state(void) {
    struct sc3_rsp r;
    if (lean && packet(SC3_OP_QWEN4_STATE_SYNC, 0, 0, 0, &r) != SC3_ST_OK) { fails++; printf("SYNC_FAIL\n"); }
}

/* ---- setup ---- */
static void rd(int fd, void *p, size_t n, off_t off) {
    for (size_t k = 0; k < n;) {
        size_t w = n - k > (64u << 20) ? (64u << 20) : n - k;
        ssize_t g = pread(fd, (uint8_t *)p + k, w, off + (off_t)k);
        if (g <= 0) { fprintf(stderr, "short read\n"); exit(2); }
        k += (size_t)g;
    }
}
static uint64_t blob(uint32_t R, uint32_t K, uint32_t mode) {
    uint64_t e = 0, a = 0, b = 0; sc3_blob_bytes_checked(R, K, mode, 8u, &e, &a, &b); return e;
}
static int runs(int op) { return (int)(have >> (op <= OP_MOE_TL ? 0 : op <= OP_GDN_TL ? 1 : 2) & 1u); }
static int setup(const char *so, const char *gguf, const char *plan, const char *pack) {
    char path[1024]; static const uint32_t moe[7][3] = { {702,256,2048}, {647,512,2048}, {647,512,2048}, {647,2048,512}, {670,512,2048}, {670,512,2048}, {670,2048,512} };
    uint64_t dst[7], src[7], len[7], w0_end = 0; int n = 0;
    snprintf(path, sizeof path, "%s/arena_fill.tsv", plan);
    FILE *f = fopen(path, "r"); if (!f) return 1;
    char line[512];
    while (fgets(line, sizeof line, f)) {
        unsigned a; unsigned long long d, s, l;
        if (!strstr(line, "name=blk.0.") || sscanf(line, "#FILL arena_id=%u dst_off=%llu src_off=%llu len=%llu", &a, &d, &s, &l) != 4) continue;
        if (a != 0 || n >= 7) return 1;
        dst[n] = d; src[n] = s; len[n++] = l; if (d + l > w0_end) w0_end = d + l;
    }
    fclose(f); if (n != 7) return 1;
    const uint64_t norms = align128(w0_end);
    struct blk11_raw *fa = calloc(1, sizeof *fa); if (load_blk11(gguf, fa)) return 1;
    struct gguf_tinfo gw[7] = { {.name = "blk.0.attn_qkv_gate.weight"}, {.name = "blk.0.ssm_beta_alpha.weight"}, {.name = "blk.0.ssm_conv1d.weight"},
        {.name = "blk.0.ssm_dt.bias"}, {.name = "blk.0.ssm_a"}, {.name = "blk.0.ssm_norm.weight"}, {.name = "blk.0.ssm_out.weight"} };
    static const size_t gl[7] = { 17301504, 139264, 131072, 128, 128, 512, 6881280 }; uint8_t *gd[7]; uint64_t doff = 0;
    if (gguf_find_tensors(gguf, gw, 7, &doff)) return 1;
    int g = open(gguf, O_RDONLY); if (g < 0) return 1;
    for (int i = 0; i < 7; i++) { gd[i] = malloc(gl[i]); rd(g, gd[i], gl[i], (off_t)(doff + gw[i].off)); }
    close(g);
    /* weights 1: GDN, FA, rope, indexer */
#ifdef SC3_QWEN4_HC
    uint8_t *hcb[3] = {0}; uint32_t hch[3][8]; uint64_t hcs[3] = {0}, hco[3] = {0};
    for (int i = 0; i < 3 && hc_dir; i++) {
        snprintf(path, sizeof path, "%s/site%d.bin", hc_dir, i); int hf = open(path, O_RDONLY); if (hf < 0) return 1;
        rd(hf, hch[i], 32, 0); hcs[i] = 32768ull + hch[i][1] + hch[i][2]; hcb[i] = malloc(hcs[i]); rd(hf, hcb[i], hcs[i], 32); close(hf);
    }
#endif
    enum { Q, B, C, SO, WQ, WK, WV, WO, RT, IQ, IK, NW };
    const uint64_t ext[NW] = { blob(12288, 2048, 650), 139264, 131072, blob(2048, 4096, 670), blob(8192, 2048, 670), blob(512, 2048, 670),
                               blob(512, 2048, 670), blob(2048, 4096, 670), CAP * 256ull, 2097152, 524288 };
    uint32_t o[NW]; uint64_t e = 0; for (int i = 0; i < NW; i++) { o[i] = (uint32_t)e; e = align128(e + ext[i]); }
#ifdef SC3_QWEN4_HC
    for (int i = 0; i < 3 && hc_dir; i++) { hco[i] = e; e = align128(e + hcs[i]); }
#endif
    /* state: GDN ring + state, KV planes, indexer */
    const uint64_t plane = align128(2ull * (CAP / 16u) * 4608ull);
    uint32_t st[8]; uint64_t z = align128(98304ull + 2097152ull); /* k, v, qsa state, raw, pool, meta, score, sel */
    const uint64_t sl[8] = { plane, plane, sizeof(struct sc3_qsa_state), CAP * 256ull, CAP / 4u * 256ull, CAP * 8ull, CAP / 4u * 4ull, SC3_QSA_MAX_SEL * 4ull };
    for (int i = 0; i < 8; i++) { st[i] = (uint32_t)z; z = align128(z + sl[i]); }
    fa_state = st[0]; S.sz[0] = align4k(norms + 8192); S.sz[1] = align4k(e + 4096); S.sz[2] = align4k(z + 4096); 
    /* Probe-S layout: the f32 router act (K 2048 x 128 B + stats) needs a larger raw_act than the static map. */
    const uint32_t raw_act = (uint32_t)align128(262144ull + 8ull), raw_out = SC3_S_RAW_ACT_OFF + raw_act, raw_resid = raw_out + SC3_VOCAB * 4u + 4096u;
    S.sz[3] = raw_resid + 8192u;
    for (int i = 0; i < 4; i++) {
        S.b[i] = rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)S.sz[i]);
        if (!S.b[i]) { fprintf(stderr, "rpcmem_alloc %d failed\n", i); return 1; }
        memset(S.b[i], 0, S.sz[i]);
    }
    uint8_t *w0 = S.b[0], *w1 = S.b[1];
    int p = open(pack, O_RDONLY); if (p < 0) return 1;
    for (int i = 0; i < 7; i++) rd(p, w0 + dst[i], len[i], (off_t)src[i]);
    close(p);
    sc3_write_blob_650(w1 + o[Q], gd[0], 12288, 2048, 8); sc3_write_blob_510(w1 + o[B], gd[1], 64, 2048);
    for (int c = 0; c < 8192; c++) for (int t = 0; t < 4; t++) ((float *)(w1 + o[C]))[t * 8192 + c] = ((float *)gd[2])[c * 4 + t];
    sc3_write_blob_670(w1 + o[SO], gd[6], 2048, 4096, 8);
    sc3_write_blob_670(w1 + o[WQ], fa->wq, 8192, 2048, 8); sc3_write_blob_670(w1 + o[WK], fa->wk, 512, 2048, 8);
    sc3_write_blob_670(w1 + o[WV], fa->wv, 512, 2048, 8); sc3_write_blob_670(w1 + o[WO], fa->wo, 2048, 4096, 8);
    float basis[256] = {0}; for (int i = 0; i < 32; i++) basis[i] = 1;
    ggml_rotate(basis, (float *)(w1 + o[RT]), (int)CAP, NULL);
    memcpy(w1 + o[IQ], fa->iq, 2097152); memcpy(w1 + o[IK], fa->ik, 524288);
    const uint32_t nb = (uint32_t)norms; /* dt, a, ssm_norm, q_norm, k_norm, iq_norm, ik_norm */
    memcpy(w0 + nb, gd[3], 128); memcpy(w0 + nb + 128, gd[4], 128); memcpy(w0 + nb + 256, gd[5], 512);
    memcpy(w0 + nb + 768, fa->q_norm, 1024); memcpy(w0 + nb + 1792, fa->k_norm, 1024);
    memcpy(w0 + nb + 2816, fa->iq_norm, 512); memcpy(w0 + nb + 3328, fa->ik_norm, 512);

    H = (struct sc3_header *)w0;
    H->magic = SC3_MAGIC_ARENA; H->version = SC3_VERSION_MA; H->header_bytes = sizeof *H; H->nth = 8;
    H->d_model = SC3_D_MODEL; H->n_layer = SC3_N_LAYER; H->n_head = SC3_N_HEAD; H->n_kv_head = SC3_N_KV_HEAD; H->head_dim = SC3_HEAD_DIM; H->ffn_dim = SC3_FFN_DIM;
    H->vocab = SC3_VOCAB; H->seq_max = SC3_SEQ_MAX; H->eps_bits = SC3_EPS_BITS; H->theta_bits = SC3_THETA_BITS;
    H->kv_blocks = SC3_KV_NBLOCKS; H->kv_layout = SC3_KV_LAYOUT_STAGED; H->kv_type = SC3_KV_TYPE_ACTIVE;
    H->n_desc = 16; H->w_size = (uint32_t)S.sz[0]; H->s_size = (uint32_t)S.sz[3];
    H->kv_table_off = SC3_S_KV_TABLE_OFF; H->kv_k_off = SC3_S_KV_K_OFF; H->kv_v_off = SC3_S_KV_V_OFF; H->stage_off = SC3_S_STAGE_OFF;
    H->x_off = SC3_S_X_OFF; H->stage_emb_off = SC3_S_STAGE_EMB_OFF; H->xfin_off = SC3_S_XFIN_OFF; H->logits_off = SC3_S_LOGITS_OFF;
    H->zero_off = SC3_S_ZERO_OFF; H->trig_off = SC3_S_TRIG_OFF; H->rowcache_off = SC3_S_ROWCACHE_OFF; H->rowcache_ids_off = SC3_S_ROWCACHE_IDS_OFF;
    H->raw_act_f32_off = SC3_S_RAW_ACT_F32_OFF; H->raw_act_off = SC3_S_RAW_ACT_OFF; H->raw_out_off = raw_out; H->raw_resid_off = raw_resid;
    struct sc3_kv_block *kv = (struct sc3_kv_block *)(S.b[3] + SC3_S_KV_TABLE_OFF);
    for (uint32_t i = 0; i < SC3_KV_NBLOCKS; i++)
        kv[i] = (struct sc3_kv_block){ .layer = i / (SC3_N_KV_HEAD * SC3_KV_BLOCKS_PER_HEAD), .kv_head = (i / SC3_KV_BLOCKS_PER_HEAD) % SC3_N_KV_HEAD,
            .pos_lo = (i % SC3_KV_BLOCKS_PER_HEAD) * SC3_KV_BLOCK_TOKENS, .type_k = SC3_KV_TYPE_ACTIVE, .type_v = SC3_KV_TYPE_ACTIVE,
            .k_plane_off = SC3_S_KV_K_OFF + i * SC3_KV_BLOCK_BYTES, .v_plane_off = SC3_S_KV_V_OFF + i * SC3_KV_BLOCK_BYTES };
    uint32_t *ids = (uint32_t *)(S.b[3] + SC3_S_ROWCACHE_IDS_OFF);
    for (uint32_t i = 0; i < SC3_ROWCACHE_SLOTS; i++) ids[i] = H->rowcache_ids_hdr[i] = 0xFFFFFFFFu;

    H->ma_flags = 1u | SC3_MA_FLAG_PROBE | SC3_MA_FLAG_PROBE_S | SC3_MA_FLAG_MOE | SC3_MA_FLAG_GDN | SC3_MA_FLAG_FA | SC3_MA_FLAG_QSA;
    H->ma_arena_table_off = (uint32_t)align128(sizeof *H); H->ma_n_weight_arenas = 3; H->ma_n_arenas_total = 4; H->ma_n_s_arenas = 1;
    const uint64_t tot = S.sz[0] + S.sz[1] + S.sz[2]; H->ma_total_lo = (uint32_t)tot; H->ma_total_hi = (uint32_t)(tot >> 32);
    static const uint32_t kind[4] = { SC3_ARENA_KIND_W_NORMAL, SC3_ARENA_KIND_W_NORMAL, SC3_ARENA_KIND_STATE_NORMAL, SC3_ARENA_KIND_S_NORMAL };
    struct sc3_arena *at = (struct sc3_arena *)(w0 + H->ma_arena_table_off);
    for (uint32_t i = 0; i < 4; i++) at[i] = (struct sc3_arena){ .id = i, .kind = kind[i], .size = S.sz[i] };
    H->moe_tab_off = (uint32_t)align128(H->ma_arena_table_off + 4u * sizeof(struct sc3_arena)); H->moe_n_layers = 1;
    const uint32_t vec = (uint32_t)align128(H->moe_tab_off + sizeof(struct sc3_moe_layer));
    snprintf(path, sizeof path, "%s/moe_table.bin", plan); /* 4 entries, then 4 gate vectors */
    int m = open(path, O_RDONLY); if (m < 0) return 1;
    rd(m, w0 + H->moe_tab_off, sizeof(struct sc3_moe_layer), 0); rd(m, w0 + vec, 8192, 4 * sizeof(struct sc3_moe_layer)); close(m);
    ((struct sc3_moe_layer *)(w0 + H->moe_tab_off))->shexp_gate_vec_off = vec;
    H->gdn_tab_off = (uint32_t)align128(vec + 8192u); H->gdn_n_layers = 1;
    H->fa_tab_off = (uint32_t)align128(H->gdn_tab_off + sizeof(struct sc3_gdn_layer)); H->fa_n_layers = 1;
    H->qsa_tab_off = (uint32_t)align128(H->fa_tab_off + sizeof(struct sc3_fa_layer));
    for (int i = 0; i < 7; i++) H->desc[i] = (struct sc3_desc){ .blob_off = (uint32_t)dst[i], .R = moe[i][1], .K = moe[i][2], .mode = moe[i][0], .arena_id = 0 };
#define D(i, w, r, k, md) H->desc[i] = (struct sc3_desc){ .blob_off = o[w], .R = r, .K = k, .mode = md, .arena_id = 1 }
    D(7, Q, 12288, 2048, 650); D(8, B, 64, 2048, 510); D(9, SO, 2048, 4096, 736);
    D(10, WQ, 8192, 2048, 736); D(11, WK, 512, 2048, 736); D(12, WV, 512, 2048, 736); D(13, WO, 2048, 4096, 736);
    D(14, IQ, 512, 2048, 703); D(15, IK, 128, 2048, 703);
#undef D
    uint32_t eps, sc; float ef = 1e-6f, sf = 0.0625f; memcpy(&eps, &ef, 4); memcpy(&sc, &sf, 4);
    *(struct sc3_gdn_layer *)(w0 + H->gdn_tab_off) = (struct sc3_gdn_layer){ .qkvz_desc = 7, .ba_desc = 8, .ssm_out_desc = 9, .conv1d_arena = 1, .conv1d_off = o[C],
        .dt_bias_off = nb, .ssm_a_off = nb + 128, .ssm_norm_off = nb + 256, .state_arena = 2, .ring_off = 0, .state_off = 98304, .eps_bits = eps, .d_conv = 4, .s_v = 128 };
    *(struct sc3_fa_layer *)(w0 + H->fa_tab_off) = (struct sc3_fa_layer){ .wq_desc = 10, .wk_desc = 11, .wv_desc = 12, .wo_desc = 13, .q_norm_off = nb + 768, .k_norm_off = nb + 1792,
        .kv_arena = 2, .k_cache_off = st[0], .v_cache_off = st[1], .rope_arena = 1, .rope_tab_off = o[RT], .rope_max_pos = CAP, .kv_seq_max = CAP,
        .eps_bits = eps, .scale_bits = sc, .head_dim = 256, .n_head = 16, .n_kv_head = 2, .n_rot = 64 };
    *(struct sc3_qsa_layer *)(w0 + H->qsa_tab_off) = (struct sc3_qsa_layer){ .iq_desc = 14, .ik_desc = 15, .q_norm_off = nb + 2816, .k_norm_off = nb + 3328, .cache_arena = 2,
        .state_off = st[2], .raw_off = st[3], .pool_off = st[4], .meta_off = st[5], .score_off = st[6], .sel_off = st[7], .capacity = CAP, .eps_bits = eps,
        .rope_arena = 1, .rope_tab_off = o[RT] };

#ifdef SC3_QWEN4_HC
    if (hc_dir) {
        H->ma_flags |= SC3_MA_FLAG_HC; H->hc_n_sites = 3; H->hc_tab_off = (uint32_t)align128(H->qsa_tab_off + sizeof(struct sc3_qsa_layer));
        struct sc3_hc_site *ht = (struct sc3_hc_site *)(w0 + H->hc_tab_off);
        for (int i = 0; i < 3; i++) {
            memcpy(w1 + hco[i], hcb[i], hcs[i]); free(hcb[i]);
            ht[i] = (struct sc3_hc_site){ .arena = 1, .gamma_off = (uint32_t)hco[i], .down_off = (uint32_t)hco[i] + 32768u, .up_off = (uint32_t)hco[i] + 32768u + hch[i][1], .groups = (hch[i][0] + 31u) / 32u, .eps_bits = eps };
        }
    }
#endif
#ifdef SC3_QWEN4_CHAIN
    if (hc_dir && have == 7u) { /* three "layers" from the one set of weights: GDN, FA + indexer, GDN */
        H->ma_flags |= SC3_MA_FLAG_CHAIN; H->chain_n = 3; H->chain_tab_off = (uint32_t)align128(H->hc_tab_off + 3u * sizeof(struct sc3_hc_site));
        struct sc3_chain_layer *ct = (struct sc3_chain_layer *)(w0 + H->chain_tab_off);
        for (int i = 0; i < 3; i++) ct[i] = (struct sc3_chain_layer){ .kind = i == 1 ? SC3_CHAIN_FA : SC3_CHAIN_GDN, .hc_attn = 0, .hc_ffn = 1, .flags = i == 1 ? SC3_CHAIN_F_INDEXER : 0u };
    }
#endif
    /* one block only: drop the other flags and tables, and the descriptors they own */
    if (!(have & 1u)) { H->ma_flags &= ~SC3_MA_FLAG_MOE; H->moe_tab_off = H->moe_n_layers = 0; }
    if (!(have & 2u)) { H->ma_flags &= ~SC3_MA_FLAG_GDN; H->gdn_tab_off = H->gdn_n_layers = 0; }
    if (!(have & 4u)) { H->ma_flags &= ~(SC3_MA_FLAG_FA | SC3_MA_FLAG_QSA); H->fa_tab_off = H->fa_n_layers = H->qsa_tab_off = 0; H->n_desc = have & 2u ? 10u : 7u; }
    for (uint32_t i = H->n_desc; i < 16; i++) memset(&H->desc[i], 0, sizeof H->desc[i]);

    char uri[1200]; snprintf(uri, sizeof uri, "file:///%s?engine_iface_skel_handle_invoke&_modver=1.0&_dom=cdsp&_session=0", so);
    int rc = engine_iface_open(uri, &S.h); if (rc) { fprintf(stderr, "open rc=%d\n", rc); return 1; }
    struct remote_rpc_control_latency lat = { .enable = 1 }; (void)remote_handle64_control(S.h, DSPRPC_CONTROL_LATENCY, &lat, sizeof lat);
    for (int i = 0; i < 4; i++) {
        S.fd[i] = rpcmem_to_fd(S.b[i]);
        if (fastrpc_mmap(CDSP_DOMAIN_ID, S.fd[i], S.b[i], 0, S.sz[i], FASTRPC_MAP_FD_DELAYED)) { fprintf(stderr, "mmap %d failed\n", i); return 1; }
    }
    if (dspqueue_create(CDSP_DOMAIN_ID, 0, 16384, 16384, NULL, NULL, NULL, &S.q)) return 1;
    uint64_t qid = 0; dspqueue_export(S.q, &qid);
    int32_t stage = -1; uint32_t imp = 0, pwr = 0, vrc = 0, arc = 0, wt = 0, vsz = 0; uint64 vb = 0, wv = 0, sv = 0;
    rc = engine_iface_session_init_ma(S.h, qid, 8, (uint32_t)S.fd[0], S.sz[0], (uint32_t)S.fd[1], S.sz[1], (uint32_t)S.fd[2], S.sz[2],
        0,0,0,0,0,0,0,0,0,0, (uint32_t)S.fd[3], S.sz[3], &stage, &imp, &pwr, &vrc, &arc, &wt, &vb, &vsz, &wv, &sv);
    printf("SESSION rc=%d stage=%d arena_rc=%u vtcm=%u w0=%llu w1=%llu state=%llu\n", rc, stage, arc, vsz,
           (unsigned long long)S.sz[0], (unsigned long long)S.sz[1], (unsigned long long)S.sz[2]);
    return rc != 0 || stage != SC3_STAGE_OK;
}

/* ---- steps ---- */
struct step { int op; uint32_t M, p0, seed; };
static void fill(uint32_t seed, uint32_t n) {
    uint32_t s = seed | 1u; for (uint32_t i = 0; i < n; i++) in_buf[i] = ((float)(mix(&s) >> 8) / 16777216.0f) - 0.5f;
}
static uint64_t take(uint64_t h, const void *p, size_t n, int keep) { if (keep && fwrite(p, 1, n, fout) != n) exit(2); return fnv(h, p, n); }
/* Run one step; returns a hash of everything the host may read back. */
static uint64_t run_step(const struct step *t, int keep) {
    uint8_t *b = S.b[3], *x = b + H->raw_act_f32_off, *y = b + H->raw_out_off, *lg = b + H->logits_off, *pre = b + H->kv_k_off + SC3_FA_WS_PREGATE_OFF;
    const int loop = t->op == OP_MOE_TL || t->op == OP_GDN_TL; const uint32_t M = loop ? t->M : 1u, p0 = loop ? t->p0 : 0u;
    struct sc3_rsp r; uint64_t h = 14695981039346656037ull; int rc = -1; uint8_t *o = y; size_t on = M * 8192u;
    fill(t->seed, M * 2048u);
    if (loop) {
        x = b + (t->op == OP_MOE_TL ? SC3_MOE_TL_ACT_OFF(H) : SC3_GDN_TL_ACT_OFF(H)) + p0 * 8192u;
        o = b + (t->op == OP_MOE_TL ? SC3_MOE_TL_OUT_OFF(H) : SC3_GDN_TL_OUT_OFF(H)) + p0 * 8192u;
    }
    if (t->op == OP_QSA) on = 2048;
    memset(o, 0xA5, on);
    if (t->op == OP_MOE) memset(lg, 0xA5, 8192);
    if (t->op == OP_FA) memset(pre, 0xA5, 16384);
    if (t->op == OP_MOE_TL) {
        memset(b + SC3_MOE_TL_IDS_OFF(H) + p0 * 32u, 0xA5, M * 32u); memset(b + SC3_MOE_TL_WGT_OFF(H) + p0 * 32u, 0xA5, M * 32u);
        memset(b + SC3_MOE_TL_LOGITS_OFF(H) + p0 * 1024u, 0xA5, M * 1024u);
    }
    memcpy(x, in_buf, M * 8192u);
    switch (t->op) {
    case OP_MOE:    rc = packet(SC3_OP_QWEN4_MOE, 0, 0, 0, &r); break;
    case OP_MOE_TL: rc = packet(SC3_OP_QWEN4_MOE_TOKENLOOP, 0, M, p0, &r); break;
    case OP_GDN:    rc = packet(SC3_OP_QWEN4_GDN_DECODE, 0, 0, 0, &r); break;
    case OP_GDN_TL: rc = packet(SC3_OP_QWEN4_GDN_TOKENLOOP, 0, M, p0, &r); break;
    case OP_FA:     rc = packet(SC3_OP_QWEN4_FA_DECODE, 0, pos_fa++, 0, &r); break;
    case OP_QSA:    rc = packet(SC3_OP_QWEN4_QSA_DECODE, 0, pos_q++, 0, &r); break;
    }
    if (rc != SC3_ST_OK) { fails++; printf("STEP_FAIL op=%s status=%d aux=%u\n", op_name[t->op], rc, r.aux); }
    if (memcmp(x, in_buf, M * 8192u)) { fails++; printf("INPUT_OVERWRITTEN op=%s\n", op_name[t->op]); }
    h = take(h, o, on, keep);
    if (t->op == OP_MOE) { h = take(h, lg, 1024, keep); h = take(h, lg + 2048, 32, keep); h = take(h, lg + 4096, 32, keep); }
    if (t->op == OP_MOE_TL) {
        h = take(h, b + SC3_MOE_TL_IDS_OFF(H) + p0 * 32u, M * 32u, keep); h = take(h, b + SC3_MOE_TL_WGT_OFF(H) + p0 * 32u, M * 32u, keep);
        h = take(h, b + SC3_MOE_TL_LOGITS_OFF(H) + p0 * 1024u, M * 1024u, keep);
    }
    if (t->op == OP_FA) h = take(h, pre, 16384, keep);
    if (t->op == OP_QSA) h = fnv(h, &r.aux, 4);
    return h;
}
static void state_check(int step) {
    sync_state();
    if (have & 2u) fprintf(fstep, "%d state_gdn %016llx\n", step, (unsigned long long)fnv(14695981039346656037ull, S.b[2], fa_state));
    if (have & 4u) fprintf(fstep, "%d state_fa %016llx\n", step, (unsigned long long)fnv(14695981039346656037ull, S.b[2] + fa_state, S.sz[2] - fa_state));
}

#ifdef SC3_QWEN4_HC
static double rerr(const float *a, const float *r, int n) { double d = 0, s = 0; for (int i = 0; i < n; i++) { double e = (double)a[i] - r[i]; d += e * e; s += (double)r[i] * r[i]; } return sqrt(d / (s + 1e-300)); }
/* packet with poisoned outputs; the host-visible results land in S */
static int hc_op(uint32_t site, uint32_t comb, struct sc3_rsp *r) {
    uint8_t *b = S.b[3]; if (!comb) { memset(b + H->raw_act_f32_off, 0xA5, 8192); memset(b + SC3_HC_INJ_OFF(H), 0xA5, 16); }
    return packet(SC3_OP_QWEN4_HC, site, 0, comb, r);
}
#define HC_FAIL(...) do { fails++; printf("HC_FAIL " __VA_ARGS__); printf("\n"); } while (0)
static void hc_test(void) {
    enum { FL = 8192 + 2048 + 256 + 4 + 8192 + 2048 + 8192 + 2048 }; /* hc_ref.c record */
    static float c[FL]; char p[1100]; uint8_t *b = S.b[3]; struct sc3_rsp r;
    float *res = (float *)(b + SC3_HC_RES_OFF(H)), *x = (float *)(b + H->raw_act_f32_off), *y = (float *)(b + H->raw_out_off), *inj = (float *)(b + SC3_HC_INJ_OFF(H));
    double wx = 0, wi = 0, wr = 0; static double t[4][64]; static float l0[8192];
    for (int k = 0; k < 3; k++) for (int n = 0; n < 6; n++) {
        snprintf(p, sizeof p, "%s/case%d_%d.bin", hc_dir, k, n); int f = open(p, O_RDONLY); if (f < 0) { HC_FAIL("no case file"); return; } rd(f, c, sizeof c, 0); close(f);
        if (k == 0 && n == 1) memcpy(l0, c, 32768);
        memcpy(res, c, 32768); memcpy(y, c + 8192, 8192);
        if (hc_op((uint32_t)k, 0, &r)) HC_FAIL("mix site %d case %d status %d aux %u", k, n, r.status, r.aux);
        if (memcmp(res, c, 32768)) HC_FAIL("mix changed its input");
        const double ex = rerr(x, c + 18692, 2048), ei = k < 2 ? rerr(inj, c + 10496, 4) : 0; wx = ex > wx ? ex : wx; wi = ei > wi ? ei : wi;
        fwrite(x, 1, 8192, fout); fwrite(inj, 1, 16, fout);
        if (k == 2) { if (hc_op(2, 1, &r) != SC3_ST_BAD_ARG) HC_FAIL("combine on the head accepted"); continue; }
        if (hc_op((uint32_t)k, 1, &r)) HC_FAIL("combine site %d case %d status %d", k, n, r.status);
        const double er = rerr(res, c + 20740, 8192); wr = er > wr ? er : wr; fwrite(res, 1, 32768, fout);
    }
    printf("HC cases=18 worst relative error vs fp64: x %.2e inj %.2e res %.2e\n", wx, wi, wr);
    if (!(wx < 1e-3) || !(wi < 1e-4) || !(wr < 1e-5)) HC_FAIL("accuracy");
    memcpy(res, l0, 32768); res[4097] = NAN; if (hc_op(0, 0, &r) != SC3_ST_GEMV_BAD || r.aux != 55u) HC_FAIL("NaN input: status %d aux %u", r.status, r.aux);
    if (hc_op(3, 0, &r) != SC3_ST_BAD_ARG) HC_FAIL("bad site accepted");
    if (have == 7u) { /* layer 0 from separate packets, twice from the same GDN state */
        static uint8_t *gs; gs = malloc(fa_state); sync_state(); memcpy(gs, S.b[2], fa_state); uint64_t h[2] = {0};
        for (int q = 0; q < 2; q++) {
            sync_state(); memcpy(S.b[2], gs, fa_state); memcpy(res, l0, 32768); int rc = 0;
            for (int tok = 0; tok < 4; tok++) {
                rc |= hc_op(0, 0, &r); t[0][q * 4 + tok] = last_host; memset(y, 0xA5, 8192); rc |= packet(SC3_OP_QWEN4_GDN_DECODE, 0, 0, 0, &r); rc |= hc_op(0, 1, &r);
                rc |= hc_op(1, 0, &r); memset(y, 0xA5, 8192); rc |= packet(SC3_OP_QWEN4_MOE, 0, 0, 0, &r); rc |= hc_op(1, 1, &r);
                h[q] = fnv(h[q], res, 32768); if (!q) fwrite(res, 1, 32768, fout);
            }
            for (int i = 0; i < 8192; i++) if (!isfinite(res[i])) { rc |= 1; break; }
            if (rc) HC_FAIL("layer 0 pass %d", q);
        }
        if (h[0] != h[1]) HC_FAIL("layer 0 does not repeat");
        printf("LAYER0 4 tokens, hash %016llx\n", (unsigned long long)h[0]);
        sync_state(); memcpy(S.b[2], gs, fa_state); free(gs); /* the GDN state checks that follow must match a session without this test */
    }
    for (int i = 0; i < 64; i++) { memcpy(res, l0, 32768); if (hc_op(0, 0, &r)) fails++; t[0][i] = last_dsp; t[1][i] = last_host; if (hc_op(0, 1, &r)) fails++; t[2][i] = last_dsp; t[3][i] = last_host; }
    for (int i = 0; i < 4; i++) qsort(t[i], 64, sizeof(double), cmpd);
    printf("TIMING hc mix n=64 dsp_med=%.1f dsp_min=%.1f host_med=%.1f | combine dsp_med=%.1f host_med=%.1f us\n", t[0][32], t[0][0], t[1][32], t[2][32], t[3][32]);
}
#endif

#ifdef SC3_QWEN4_CHAIN
#define CHAIN_FAIL(...) do { fails++; printf("CHAIN_FAIL " __VA_ARGS__); printf("\n"); } while (0)
enum { CT = 40 }; /* tokens per pass: 10 indexer pools; the timing part goes on to 232 */
static double sep_dsp, sep_host;
/* One table layer as separate packets, res -> res. */
static int sep_layer(uint32_t i, uint32_t pos) {
    const struct sc3_chain_layer *cl = (const struct sc3_chain_layer *)(S.b[0] + H->chain_tab_off) + i; struct sc3_rsp r; int rc = 0;
#define P(op, t, p, f) do { rc |= packet(op, t, p, f, &r); sep_dsp += last_dsp; sep_host += last_host; } while (0)
    P(SC3_OP_QWEN4_HC, cl->hc_attn, 0, 0);
    if (cl->kind == SC3_CHAIN_GDN) P(SC3_OP_QWEN4_GDN_DECODE, cl->attn, 0, 0);
    else { if (cl->flags) P(SC3_OP_QWEN4_QSA_DECODE, cl->attn, pos, 0); P(SC3_OP_QWEN4_FA_DECODE, cl->attn, pos, 0); }
    P(SC3_OP_QWEN4_HC, cl->hc_attn, 0, 1); P(SC3_OP_QWEN4_HC, cl->hc_ffn, 0, 0);
    P(SC3_OP_QWEN4_MOE, cl->moe, 0, 0); P(SC3_OP_QWEN4_HC, cl->hc_ffn, 0, 1);
#undef P
    return rc;
}
static void chain_test(void) {
    static float l0[8192]; char p[1100]; struct sc3_rsp r; uint8_t *b = S.b[3]; float *res = (float *)(b + SC3_HC_RES_OFF(H));
    snprintf(p, sizeof p, "%s/case0_1.bin", hc_dir); int f = open(p, O_RDONLY); if (f < 0) { CHAIN_FAIL("no case file"); return; } rd(f, l0, sizeof l0, 0); close(f);
    const struct sc3_qsa_layer *ql = (const struct sc3_qsa_layer *)(S.b[0] + H->qsa_tab_off); const uint32_t keep_fa = pos_fa;
    uint8_t *old = malloc(S.sz[2]), *base = malloc(S.sz[2]), *end = malloc(S.sz[2]); float *out = malloc(CT * 32768u); uint64_t mixed[CT / 8] = {0};
    sync_state(); memcpy(old, S.b[2], S.sz[2]); memcpy(base, old, S.sz[2]); memset(base + ql->state_off, 0, sizeof(struct sc3_qsa_state)); /* indexer starts at 0 */
#define INPUT(t) do { fill(0x9E37u * (uint32_t)(t) + 5u, 8192); for (int i_ = 0; i_ < 8192; i_++) res[i_] = l0[i_] * (1.f + in_buf[i_]); } while (0)
#define LOAD(from) do { sync_state(); memcpy(S.b[2], from, S.sz[2]); pos_fa = 500; } while (0)
    int bad_res = 0, bad_mix = 0;
    for (int pass = 0; pass < 3; pass++) { /* 0 separate packets, 1 one call, 2 split calls (1 + 2 layers, then 2 + 1) */
        LOAD(base);
        for (uint32_t t = 0; t < CT; t++) {
            INPUT(t); int rc = 0;
            if (pass == 0) for (uint32_t i = 0; i < 3; i++) rc |= sep_layer(i, t);
            else if (pass == 1) rc = packet(SC3_OP_QWEN4_CHAIN, 0, t, 3, &r);
            else { const uint32_t k = 1u + (t & 1u); rc = packet(SC3_OP_QWEN4_CHAIN, 0, t, k, &r); rc |= packet(SC3_OP_QWEN4_CHAIN, k, t, 3u - k, &r); }
            if (rc) { CHAIN_FAIL("pass %d token %u rc %d aux %u layer %u", pass, t, rc, r.aux, r.argmax); goto done; }
            if (pass == 0) { memcpy(out + t * 8192u, res, 32768); fwrite(res, 1, 32768, fout); for (int i = 0; i < 8192; i++) if (!isfinite(res[i])) { CHAIN_FAIL("non-finite output"); break; } }
            else if (memcmp(out + t * 8192u, res, 32768)) bad_res++;
            if (t % 8u == 7u) { /* a block of its own in between: catches leftovers in shared scratch */
                static const int op[3] = { OP_MOE_TL, OP_GDN_TL, OP_FA }; struct step s = { .op = op[t / 8u % 3u], .M = 12, .p0 = 7u * t % 200u, .seed = 77u + t };
                const uint64_t h = run_step(&s, 0); if (!pass) mixed[t / 8u] = h; else if (h != mixed[t / 8u]) bad_mix++;
            }
        }
        sync_state();
        if (!pass) memcpy(end, S.b[2], S.sz[2]); else if (memcmp(end, S.b[2], S.sz[2])) CHAIN_FAIL("saved state differs, pass %d", pass);
        if (bad_res || bad_mix) CHAIN_FAIL("pass %d: %d outputs and %d blocks in between differ so far", pass, bad_res, bad_mix);
    }
    printf("CHAIN 3 layers x %d tokens, one call and split calls vs separate: outputs differ %d, in between %d\n", CT, bad_res, bad_mix);
    /* refusals: nothing may run */
    LOAD(base); INPUT(0);
    const struct { uint32_t first, n, pos; int want; } bad[5] = { {0, 0, 0, SC3_ST_BAD_ARG}, {3, 1, 0, SC3_ST_BAD_ARG}, {1, 3, 0, SC3_ST_BAD_ARG}, {1, 0xFFFFFFFFu, 0, SC3_ST_BAD_ARG}, {0, 3, CAP, SC3_ST_POS_RANGE} };
    for (int i = 0; i < 5; i++) { int rc = packet(SC3_OP_QWEN4_CHAIN, bad[i].first, bad[i].pos, bad[i].n, &r); if (rc != bad[i].want) CHAIN_FAIL("refusal %d status %d", i, rc); }
    res[4097] = NAN; int rc = packet(SC3_OP_QWEN4_CHAIN, 1, 0, 2, &r); if (rc != SC3_ST_GEMV_BAD || r.aux != 55u || r.argmax != 1u) CHAIN_FAIL("NaN: status %d aux %u layer %u", rc, r.aux, r.argmax);
    sync_state(); if (memcmp(S.b[2], base, S.sz[2])) CHAIN_FAIL("a refused call changed saved state");
    INPUT(0); rc = packet(SC3_OP_QWEN4_CHAIN, 0, 5, 3, &r); /* position gap: layer 0 runs, the indexer of layer 1 refuses */
    if (rc != SC3_ST_GEMV_BAD || (r.aux != 61u && r.aux != 62u) || r.argmax != 1u) CHAIN_FAIL("position gap: status %d aux %u layer %u", rc, r.aux, r.argmax);
    LOAD(base); INPUT(0); if (packet(SC3_OP_QWEN4_CHAIN, 0, 0, 3, &r) || memcmp(out, res, 32768)) CHAIN_FAIL("not usable after a failed call");
    { /* timing, interleaved; host = round trip */
        static double t[8][64]; static double tk[3][SC3_CHAIN_STAGES][64]; uint32_t pos = CT; LOAD(end);
        for (int i = 0; i < 64; i++) {
            INPUT(i); rc = packet(SC3_OP_QWEN4_CHAIN, 0, 0, 1, &r); t[0][i] = last_dsp; t[1][i] = last_host;
            INPUT(i); rc |= packet(SC3_OP_QWEN4_CHAIN, 1, pos++, 1, &r); t[2][i] = last_dsp; t[3][i] = last_host;
            INPUT(i); rc |= packet(SC3_OP_QWEN4_CHAIN, 0, pos++, 3, &r); t[4][i] = last_dsp; t[5][i] = last_host;
            const uint32_t *q = (const uint32_t *)(b + SC3_CHAIN_TICKS_OFF(H)); for (int l = 0; l < 3; l++) for (int k = 0; k < (int)SC3_CHAIN_STAGES; k++) tk[l][k][i] = q[l * SC3_CHAIN_STAGES + k] / 19.2;
            INPUT(i); sep_dsp = sep_host = 0; for (uint32_t l = 0; l < 3; l++) rc |= sep_layer(l, pos); pos++; t[6][i] = sep_dsp; t[7][i] = sep_host;
            if (rc) { CHAIN_FAIL("timing step %d", i); goto done; }
        }
        for (int i = 0; i < 8; i++) qsort(t[i], 64, sizeof(double), cmpd);
        static const char *nm[4] = { "gdn_layer", "fa_layer", "three_layers", "three_separate" };
        for (int i = 0; i < 4; i++) printf("TIMING chain %-14s n=64 dsp_med=%.1f dsp_min=%.1f host_med=%.1f host_min=%.1f us\n", nm[i], t[2 * i][32], t[2 * i][0], t[2 * i + 1][32], t[2 * i + 1][0]);
        for (int l = 0; l < 3; l++) { printf("TIMING chain stage layer %d:", l); static const char *sn[7] = { "mix", "indexer", "attention", "combine", "mix", "moe", "combine" };
            for (int k = 0; k < 7; k++) { qsort(tk[l][k], 64, sizeof(double), cmpd); printf(" %s %.1f", sn[k], tk[l][k][32]); } printf(" us\n"); }
    }
done:
    LOAD(old); pos_fa = keep_fa; free(old); free(base); free(end); free(out);
#undef INPUT
#undef LOAD
}
#endif

int main(int argc, char **argv) {
    if (argc == 9) { hc_dir = argv[8]; argc = 8; }
    if (argc == 8) have = !strcmp(argv[7], "moe") ? 1u : !strcmp(argv[7], "gdn") ? 2u : !strcmp(argv[7], "fa") ? 4u : !strcmp(argv[7], "all") ? 7u : 0u;
    if ((argc != 7 && argc != 8) || !have) { fprintf(stderr, "usage: %s <so> <shard6.gguf> <plan-moe> <pack.bin> <out dir> <lean 0|1> [all|moe|gdn|fa]\n", argv[0]); return 2; }
    out_dir = argv[5]; lean = atoi(argv[6]); setvbuf(stdout, NULL, _IOLBF, 0);
    char p[1024]; snprintf(p, sizeof p, "%s/outputs.bin", out_dir); fout = fopen(p, "wb"); snprintf(p, sizeof p, "%s/steps.txt", out_dir); fstep = fopen(p, "w");
    if (!fout || !fstep) return 2;
    struct remote_rpc_control_unsigned_module um = { .domain = CDSP_DOMAIN_ID, .enable = 1 };
    if (remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &um, sizeof um)) return 1;
    rpcmem_init();
    if (setup(argv[1], argv[2], argv[3], argv[4])) { printf("Q4MIX_OVERALL=FAIL setup\n"); return 1; }

    static struct step sched[N_STEPS]; static uint64_t hash[N_STEPS]; uint32_t rs = 0x2545F491u;
    for (int i = 0; i < N_STEPS; i++)
        sched[i] = (struct step){ .op = (int)(mix(&rs) % N_OPS), .M = 1u + mix(&rs) % 16u, .p0 = mix(&rs) % 240u, .seed = mix(&rs) };
    uint8_t *snap = malloc(S.sz[2]); uint32_t snap_fa = 0, snap_q = 0; int replay_bad = 0;
    for (int i = 0; i < N_STEPS; i++) {
        if (i == SNAP_AT) { sync_state(); memcpy(snap, S.b[2], S.sz[2]); snap_fa = pos_fa; snap_q = pos_q; }
        if (i == RESTORE_AT) { /* restore over live state, replay, and expect the same outputs */
            sync_state(); memcpy(S.b[2], snap, S.sz[2]); pos_fa = snap_fa; pos_q = snap_q;
            for (int k = 0; k < REPLAY; k++) if (runs(sched[SNAP_AT + k].op) && run_step(&sched[SNAP_AT + k], 0) != hash[SNAP_AT + k]) replay_bad++;
            state_check(1000);
        }
        if (i == 120 && runs(OP_GDN)) { /* a refused input must leave the session usable */
            struct sc3_rsp r; float *x = (float *)(S.b[3] + H->raw_act_f32_off); fill(7, 2048); in_buf[17] = NAN; memcpy(x, in_buf, 8192);
            int rc = packet(SC3_OP_QWEN4_GDN_DECODE, 0, 0, 0, &r);
            if (rc != SC3_ST_GEMV_BAD || r.aux != 55u) { fails++; printf("NAN_FAIL status=%d aux=%u\n", rc, r.aux); }
        }
        if (runs(sched[i].op)) hash[i] = run_step(&sched[i], 1);
        if (runs(sched[i].op)) fprintf(fstep, "%d %s M=%u p0=%u %016llx\n", i, op_name[sched[i].op], sched[i].M, sched[i].p0, (unsigned long long)hash[i]);
        if (i % 40 == 39) state_check(i);
    }
    printf("MIXED steps=%d replay=%d replay_bad=%d fails=%d\n", N_STEPS, REPLAY, replay_bad, fails);
    fails += replay_bad;

#ifdef SC3_QWEN4_HC
    if (hc_dir) hc_test();
#ifdef SC3_QWEN4_CHAIN
    if (hc_dir && have == 7u) chain_test();
#endif
#endif
    /* Timing: runs of one block, then a layer-like rotation; DSP timer and host wall clock */
    static double td[N_OPS][64], th[N_OPS][64]; static const int single[4] = { OP_MOE, OP_GDN, OP_FA, OP_QSA };
    for (int rot = 0; rot < 2; rot++) {
        for (int a = 0; a < 4 * 64; a++) {
            int op = rot ? single[a % 4] : single[a / 64], k = rot ? a / 4 : a % 64;
            struct step t = { .op = op, .M = 1, .seed = mix(&rs) }; if (!runs(op)) continue;
            (void)run_step(&t, 0); td[op][k] = last_dsp; th[op][k] = last_host;
        }
        for (int a = 0; a < 4; a++) {
            int op = single[a]; if (!runs(op)) continue;
            qsort(td[op], 64, sizeof(double), cmpd); qsort(th[op], 64, sizeof(double), cmpd);
            printf("TIMING %-8s %-4s n=64 dsp_med=%.1f dsp_min=%.1f host_med=%.1f host_min=%.1f us\n", rot ? "rotation" : "same", op_name[op], td[op][32], td[op][0], th[op][32], th[op][0]);
        }
    }
    state_check(2000);
    struct sc3_rsp r; packet(SC3_OP_QUIT, 0, 0, 0, &r);
    int32_t sr = 0; uint32_t cr = 0, jr = 0; uint64 pk = 0; engine_iface_session_stop(S.h, &sr, &cr, &jr, &pk);
    dspqueue_close(S.q); for (int i = 0; i < 4; i++) fastrpc_munmap(CDSP_DOMAIN_ID, S.fd[i], S.b[i], S.sz[i]);
    engine_iface_close(S.h); for (int i = 0; i < 4; i++) rpcmem_free(S.b[i]);
    if (fclose(fout) || fclose(fstep)) fails++;
    printf("Q4MIX_OVERALL=%s\n", fails ? "FAIL" : "PASS");
    return fails != 0;
}
