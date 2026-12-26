/* QW4-Q4a dense hd=256 full-attention decode verification harness.
 * Tests blk.11 (all 6 Q4a tensors in shard 6 of 20gbfit):
 *   P1: Per-shape GEMV probes (wq/wk/wv/wo) vs fp64 dequant oracle
 *   P2: NEOX partial IMRoPE table oracle (pos 0..8192, dims 64..255 bit-untouched)
 *   P3: Full 6-stage dense FA block (n=1..64, checking boundaries n=1,15,16,17,32,33,64)
 *       reporting pre-gate, post-gate, final wo, and Q8_0-vs-FP32 cache error separately
 *   P4: 8/8 loud negatives (hd!=256, G!=8, n_rot!=64, Q4_0-K, pos>=seq_max, pos>=rope_max, layer OOB, NaN) */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <ggml.h>
#include <ggml-cpu.h>

static FILE *vectors;
static void dump(const void *p, size_t bytes) {
    if (fwrite(p, 1, bytes, vectors) != bytes) exit(2);
}

/* Text-only IMRoPE. A basis head extracts the table; real Q and K
   projections below are evaluated separately by the CPU graph. */
static void ggml_rotate(const float *src, float *dst, int count, const uint32_t *pos) {
    struct ggml_context *ctx = ggml_init((struct ggml_init_params){.mem_size = 32u << 20});
    if (!ctx) exit(2);
    struct ggml_tensor *x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 1, count);
    struct ggml_tensor *p = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4*count);
    for (int j = 0; j < count; ++j) {
        memcpy((float *)x->data + j*256, src, 1024);
        for (int k = 0; k < 4; ++k)
            ((int32_t *)p->data)[k*count+j] = pos ? (int32_t)pos[j] : j;
    }
    int sections[GGML_MROPE_SECTIONS] = {11,11,10,0};
    struct ggml_tensor *y = ggml_rope_multi(ctx,x,p,NULL,64,sections,GGML_ROPE_TYPE_IMROPE,
                                           32768,1e7f,1,0,1,32,1);
    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    if (ggml_graph_compute_with_ctx(ctx, graph, 1) != GGML_STATUS_SUCCESS) exit(2);
    for (int j = 0; j < count; ++j) {
        int width = pos ? 256 : 64;
        memcpy(dst+j*width, (float *)y->data+j*256, width*sizeof(float));
    }
    ggml_free(ctx);
}

#include "remote.h"
#include "rpcmem.h"
#include "dspqueue.h"
#include "sc3session_iface.h"
#include "sc3_session_layout.h"
#include "sc3_repack.h"

#ifndef CDSP_DOMAIN_ID
#define CDSP_DOMAIN_ID 3
#endif

static uint64_t align128(uint64_t x) { return (x + 127ull) & ~127ull; }
static uint64_t align4k(uint64_t x)  { return (x + 4095ull) & ~4095ull; }

static uint32_t rng_s = 0x13572468u;
static float randf(float lo, float hi) {
    rng_s = rng_s * 1664525u + 1013904223u;
    return lo + (hi - lo) * ((float)(rng_s >> 8) / 16777216.0f);
}

static float fp16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 31u, m = h & 1023u;
    uint32_t f;
    if (e == 0) {
        if (m == 0) f = s;
        else { e = 113; while (!(m & 1024u)) { m <<= 1; e--; } m &= 1023u; f = s | (e << 23) | (m << 13); }
    } else if (e == 31) f = s | 0x7F800000u | (m << 13);
    else f = s | ((e + 112u) << 23) | (m << 13);
    float out; memcpy(&out, &f, 4); return out;
}

static void dequant_q6k_row(const uint8_t *src, int K, double *out) {
    int nb = K / 256;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = src + b * 210;
        const uint8_t *ql = blk, *qh = blk + 128;
        const int8_t *sc = (const int8_t *)(blk + 192);
        uint16_t dh; memcpy(&dh, blk + 208, 2);
        double d = (double)fp16_to_f32(dh);
        for (int n = 0; n < 2; n++) {
            const uint8_t *qln = ql + n * 64, *qhn = qh + n * 32;
            const int8_t *scn = sc + n * 8;
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                int8_t q1 = (int8_t)((qln[l]      & 0xF) | (((qhn[l] >> 0) & 3) << 4)) - 32;
                int8_t q2 = (int8_t)((qln[l + 32] & 0xF) | (((qhn[l] >> 2) & 3) << 4)) - 32;
                int8_t q3 = (int8_t)((qln[l]      >> 4)  | (((qhn[l] >> 4) & 3) << 4)) - 32;
                int8_t q4 = (int8_t)((qln[l + 32] >> 4)  | (((qhn[l] >> 6) & 3) << 4)) - 32;
                out[b*256 + n*128 + l +  0] = d * (double)scn[is + 0] * (double)q1;
                out[b*256 + n*128 + l + 32] = d * (double)scn[is + 2] * (double)q2;
                out[b*256 + n*128 + l + 64] = d * (double)scn[is + 4] * (double)q3;
                out[b*256 + n*128 + l + 96] = d * (double)scn[is + 6] * (double)q4;
            }
        }
    }
}

static void gemv_q6k_f64(const uint8_t *W, const float *x, int R, int K, double *y) {
    double *row = (double *)malloc((size_t)K * sizeof(double));
    size_t rb = (size_t)(K / 256) * 210u;
    for (int r = 0; r < R; r++) {
        dequant_q6k_row(W + (size_t)r * rb, K, row);
        double s = 0.0;
        for (int k = 0; k < K; k++) s += row[k] * (double)x[k];
        y[r] = s;
    }
    free(row);
}

struct metrics { double cos, rel_err, maxabs; };
static struct metrics cmp_f32_f64(const float *a, const double *b, int n) {
    double dot = 0, na = 0, nb = 0, diff2 = 0, ma = 0;
    for (int i = 0; i < n; i++) {
        double da = (double)a[i], db = b[i], d = fabs(da - db);
        dot += da * db; na += da * da; nb += db * db; diff2 += d * d;
        if (d > ma) ma = d;
    }
    struct metrics m;
    m.cos = dot / (sqrt(na) * sqrt(nb) + 1e-30);
    m.rel_err = sqrt(diff2) / (sqrt(nb) + 1e-30);
    m.maxabs = ma;
    return m;
}

/* Minimal GGUF reader */
struct gguf_tinfo { char name[128]; uint64_t dims[4]; uint32_t nd, tt; uint64_t off; };
static void gguf_skip_val(FILE *f, uint32_t vt) {
    static const size_t sz[13] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
    if (vt < 13 && sz[vt]) { fseeko(f, (off_t)sz[vt], SEEK_CUR); return; }
    if (vt == 8) { uint64_t n; if (fread(&n, 8, 1, f) != 1) return; fseeko(f, (off_t)n, SEEK_CUR); return; }
    if (vt == 9) { uint32_t et; uint64_t cnt; if (fread(&et, 4, 1, f) != 1 || fread(&cnt, 8, 1, f) != 1) return;
        if (et < 13 && sz[et]) fseeko(f, (off_t)(cnt * sz[et]), SEEK_CUR);
        else for (uint64_t i = 0; i < cnt; i++) gguf_skip_val(f, et);
    }
}
static int gguf_find_tensors(const char *path, struct gguf_tinfo *want, int nwant, uint64_t *data_off_out) {
    FILE *f = fopen(path, "rb"); if (!f) return -1;
    char magic[4]; uint32_t ver; uint64_t nt, nkv;
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "GGUF", 4) != 0) { fclose(f); return -1; }
    if (fread(&ver, 4, 1, f) != 1 || fread(&nt, 8, 1, f) != 1 || fread(&nkv, 8, 1, f) != 1) { fclose(f); return -1; }
    for (uint64_t i = 0; i < nkv; i++) {
        uint64_t kl; if (fread(&kl, 8, 1, f) != 1) { fclose(f); return -1; }
        fseeko(f, (off_t)kl, SEEK_CUR);
        uint32_t vt; if (fread(&vt, 4, 1, f) != 1) { fclose(f); return -1; }
        gguf_skip_val(f, vt);
    }
    int found = 0;
    for (uint64_t i = 0; i < nt; i++) {
        uint64_t nl; if (fread(&nl, 8, 1, f) != 1) { fclose(f); return -1; }
        char nm[256] = {0};
        size_t r = nl < 255 ? (size_t)nl : 255;
        if (fread(nm, 1, r, f) != r) { fclose(f); return -1; }
        if (nl > r) fseeko(f, (off_t)(nl - r), SEEK_CUR);
        uint32_t nd; uint64_t dims[4] = {0}; uint32_t tt; uint64_t off;
        if (fread(&nd, 4, 1, f) != 1) { fclose(f); return -1; }
        for (uint32_t d = 0; d < nd; d++) { uint64_t v; if (fread(&v, 8, 1, f) != 1) { fclose(f); return -1; } if (d < 4) dims[d] = v; }
        if (fread(&tt, 4, 1, f) != 1 || fread(&off, 8, 1, f) != 1) { fclose(f); return -1; }
        for (int w = 0; w < nwant; w++) {
            if (strcmp(nm, want[w].name) == 0) {
                want[w].nd = nd; memcpy(want[w].dims, dims, sizeof dims); want[w].tt = tt; want[w].off = off; found++;
            }
        }
    }
    off_t cur = ftello(f);
    *data_off_out = ((uint64_t)cur + 31ull) & ~31ull;
    fclose(f);
    return (found == nwant) ? 0 : -2;
}

struct blk11_raw {
    uint8_t *wq, *wk, *wv, *wo;
    float q_norm[256], k_norm[256];
    uint8_t *iq, *ik; /* BF16 [512,2048], [128,2048] */
    float iq_norm[128], ik_norm[128];
};

static int load_blk11(const char *path, struct blk11_raw *lr) {
    struct gguf_tinfo want[10] = {
        {.name = "blk.11.attn_q.weight"},
        {.name = "blk.11.attn_k.weight"},
        {.name = "blk.11.attn_v.weight"},
        {.name = "blk.11.attn_output.weight"},
        {.name = "blk.11.attn_q_norm.weight"},
        {.name = "blk.11.attn_k_norm.weight"},
        {.name = "blk.11.indexer.q_proj.weight"},
        {.name = "blk.11.indexer.k_proj.weight"},
        {.name = "blk.11.indexer.q_norm.weight"},
        {.name = "blk.11.indexer.k_norm.weight"},
    };
    uint64_t doff = 0;
    if (gguf_find_tensors(path, want, 10, &doff)) return -1;
    FILE *f = fopen(path, "rb"); if (!f) return -1;
    lr->wq = malloc(13762560); lr->wk = malloc(860160); lr->wv = malloc(860160); lr->wo = malloc(6881280);
    lr->iq = malloc(2097152); lr->ik = malloc(524288);
    fseeko(f, (off_t)(doff + want[0].off), SEEK_SET); if (fread(lr->wq, 1, 13762560, f) != 13762560) return -1;
    fseeko(f, (off_t)(doff + want[1].off), SEEK_SET); if (fread(lr->wk, 1, 860160, f)   != 860160)   return -1;
    fseeko(f, (off_t)(doff + want[2].off), SEEK_SET); if (fread(lr->wv, 1, 860160, f)   != 860160)   return -1;
    fseeko(f, (off_t)(doff + want[3].off), SEEK_SET); if (fread(lr->wo, 1, 6881280, f)  != 6881280)  return -1;
    fseeko(f, (off_t)(doff + want[4].off), SEEK_SET); if (fread(lr->q_norm, 1, 1024, f) != 1024)     return -1;
    fseeko(f, (off_t)(doff + want[5].off), SEEK_SET); if (fread(lr->k_norm, 1, 1024, f) != 1024)     return -1;
    fseeko(f, (off_t)(doff + want[6].off), SEEK_SET); if (fread(lr->iq, 1, 2097152, f) != 2097152)  return -1;
    fseeko(f, (off_t)(doff + want[7].off), SEEK_SET); if (fread(lr->ik, 1, 524288, f) != 524288)    return -1;
    fseeko(f, (off_t)(doff + want[8].off), SEEK_SET); if (fread(lr->iq_norm, 1, 512, f) != 512)     return -1;
    fseeko(f, (off_t)(doff + want[9].off), SEEK_SET); if (fread(lr->ik_norm, 1, 512, f) != 512)     return -1;
    fclose(f);
    return 0;
}

static int submit_sync(dspqueue_t q, const struct sc3_req *req, struct sc3_rsp *rsp) {
    struct dspqueue_buffer dbuf; memset(&dbuf, 0, sizeof dbuf);
    int err = dspqueue_write(q, 0, 0, &dbuf, sizeof(*req), (const uint8_t *)req, DSPQUEUE_TIMEOUT_NONE);
    if (err) return err;
    uint32_t fl = 0, nb = 0, rsz = sizeof(*rsp);
    return dspqueue_read(q, &fl, 0, &nb, NULL, rsz, &rsz, (uint8_t *)rsp, DSPQUEUE_TIMEOUT_NONE);
}

#define QSA_CAP 2056u
struct fa_session {
    remote_handle64 h; dspqueue_t q;
    uint8_t *w0, *w1, *w2, *sb;
    int fd_w0, fd_w1, fd_w2, fd_sb;
    uint64_t w0_sz, w1_sz, kv_sz, s_sz;
    uint32_t seq, kv_seq_max, rope_max_pos;
    uint32_t k_cache_off, v_cache_off;
    uint32_t qsa_state_off, qsa_raw_off, qsa_pool_off, qsa_meta_off, qsa_score_off, qsa_sel_off;
    uint32_t qsa_capacity;
};

static int open_fa_sess(struct fa_session *fs, const char *so_path, const struct blk11_raw *lr,
                        uint32_t kv_seq_max, uint32_t rope_max_pos, int neg_mode, uint32_t *arc_out) {
    memset(fs, 0, sizeof *fs);
    const uint32_t nth = 8u;
    fs->kv_seq_max = kv_seq_max; fs->rope_max_pos = rope_max_pos;

    uint64_t ext_q = 0, ext_k = 0, ext_v = 0, ext_o = 0, nt_d = 0, rp_d = 0;
    sc3_blob_bytes_checked(8192, 2048, 670u, nth, &ext_q, &nt_d, &rp_d);
    sc3_blob_bytes_checked(512,  2048, 670u, nth, &ext_k, &nt_d, &rp_d);
    sc3_blob_bytes_checked(512,  2048, 670u, nth, &ext_v, &nt_d, &rp_d);
    sc3_blob_bytes_checked(2048, 4096, 670u, nth, &ext_o, &nt_d, &rp_d);
    uint64_t ext_iq = 2097152ull, ext_ik = 524288ull;
    uint64_t ext_rope = (uint64_t)rope_max_pos * 256ull;
    uint64_t plane_bytes = 2ull * (uint64_t)(kv_seq_max / 16u) * 4608ull;
    fs->qsa_capacity = QSA_CAP;
    fs->qsa_state_off = align128(2ull * align128(plane_bytes) + 4096ull);
    fs->qsa_raw_off = (uint32_t)align128((uint64_t)fs->qsa_state_off + sizeof(struct sc3_qsa_state));
    fs->qsa_pool_off = (uint32_t)align128((uint64_t)fs->qsa_raw_off + (uint64_t)QSA_CAP * 256ull);
    fs->qsa_meta_off = (uint32_t)align128((uint64_t)fs->qsa_pool_off + (uint64_t)(QSA_CAP / 4u) * 256ull);
    fs->qsa_score_off = (uint32_t)align128((uint64_t)fs->qsa_meta_off + (uint64_t)QSA_CAP * 8ull);
    fs->qsa_sel_off = (uint32_t)align128((uint64_t)fs->qsa_score_off + (uint64_t)(QSA_CAP / 4u) * 4ull);
    uint64_t qsa_end = align128((uint64_t)fs->qsa_sel_off + (uint64_t)SC3_QSA_MAX_SEL * 4ull);

    fs->w0_sz = 262144ull;
    fs->w1_sz = align4k(align128(ext_q) + align128(ext_k) + align128(ext_v) + align128(ext_o) + align128(ext_iq) + align128(ext_ik) + align128(ext_rope) + 4096ull);
    fs->kv_sz = align4k(qsa_end + 4096ull);
    fs->s_sz  = SC3_S_TOTAL_BYTES;

    fs->w0 = (uint8_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)fs->w0_sz);
    fs->w1 = (uint8_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)fs->w1_sz);
    fs->w2 = (uint8_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)fs->kv_sz);
    fs->sb = (uint8_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)fs->s_sz);
    if (!fs->w0 || !fs->w1 || !fs->w2 || !fs->sb) { fprintf(stderr, "open_fa_sess: rpcmem_alloc failed\n"); return -1; }
    memset(fs->w0, 0, fs->w0_sz); memset(fs->w1, 0, fs->w1_sz); memset(fs->w2, 0, fs->kv_sz); memset(fs->sb, 0, fs->s_sz);

    struct sc3_header *hdr = (struct sc3_header *)fs->w0;
    hdr->magic = SC3_MAGIC_ARENA; hdr->version = SC3_VERSION_MA;
    hdr->header_bytes = (uint32_t)sizeof(struct sc3_header); hdr->nth = nth;
    hdr->d_model = SC3_D_MODEL; hdr->n_layer = SC3_N_LAYER; hdr->n_head = SC3_N_HEAD;
    hdr->n_kv_head = SC3_N_KV_HEAD; hdr->head_dim = SC3_HEAD_DIM; hdr->ffn_dim = SC3_FFN_DIM;
    hdr->vocab = SC3_VOCAB; hdr->seq_max = SC3_SEQ_MAX; hdr->eps_bits = SC3_EPS_BITS;
    hdr->theta_bits = SC3_THETA_BITS; hdr->kv_blocks = SC3_KV_NBLOCKS;
    hdr->kv_layout = SC3_KV_LAYOUT_STAGED; hdr->kv_type = SC3_KV_TYPE_ACTIVE; hdr->cache_mode = 0u;
    hdr->n_desc = 6u; hdr->w_size = (uint32_t)fs->w0_sz; hdr->s_size = (uint32_t)fs->s_sz;
    hdr->kv_table_off = SC3_S_KV_TABLE_OFF; hdr->kv_k_off = SC3_S_KV_K_OFF; hdr->kv_v_off = SC3_S_KV_V_OFF;
    hdr->stage_off = SC3_S_STAGE_OFF; hdr->x_off = SC3_S_X_OFF; hdr->stage_emb_off = SC3_S_STAGE_EMB_OFF;
    hdr->xfin_off = SC3_S_XFIN_OFF; hdr->logits_off = SC3_S_LOGITS_OFF; hdr->zero_off = SC3_S_ZERO_OFF;
    hdr->trig_off = SC3_S_TRIG_OFF; hdr->rowcache_off = SC3_S_ROWCACHE_OFF; hdr->rowcache_ids_off = SC3_S_ROWCACHE_IDS_OFF;
    hdr->raw_act_f32_off = SC3_S_RAW_ACT_F32_OFF; hdr->raw_act_off = SC3_S_RAW_ACT_OFF;
    hdr->raw_out_off = SC3_S_RAW_OUT_OFF; hdr->raw_resid_off = SC3_S_RAW_RESID_OFF;

    struct sc3_kv_block *kv = (struct sc3_kv_block *)(fs->sb + SC3_S_KV_TABLE_OFF);
    for (uint32_t i = 0; i < SC3_KV_NBLOCKS; i++) {
        kv[i].layer = i / (SC3_N_KV_HEAD * SC3_KV_BLOCKS_PER_HEAD);
        kv[i].kv_head = (i / SC3_KV_BLOCKS_PER_HEAD) % SC3_N_KV_HEAD;
        kv[i].pos_lo = (i % SC3_KV_BLOCKS_PER_HEAD) * SC3_KV_BLOCK_TOKENS;
        kv[i].type_k = SC3_KV_TYPE_ACTIVE; kv[i].type_v = SC3_KV_TYPE_ACTIVE;
        kv[i].k_plane_off = SC3_S_KV_K_OFF + i * SC3_KV_BLOCK_BYTES;
        kv[i].v_plane_off = SC3_S_KV_V_OFF + i * SC3_KV_BLOCK_BYTES;
    }
    uint32_t *rids = (uint32_t *)(fs->sb + SC3_S_ROWCACHE_IDS_OFF);
    for (uint32_t i = 0; i < SC3_ROWCACHE_SLOTS; i++) { rids[i] = 0xFFFFFFFFu; hdr->rowcache_ids_hdr[i] = 0xFFFFFFFFu; }

    hdr->ma_flags = 1u | SC3_MA_FLAG_PROBE | SC3_MA_FLAG_PROBE_S | SC3_MA_FLAG_FA | SC3_MA_FLAG_QSA;
    hdr->ma_arena_table_off = (uint32_t)align128(sizeof(struct sc3_header));
    hdr->ma_n_weight_arenas = 3u; hdr->ma_n_arenas_total = 4u; hdr->ma_n_s_arenas = 1u;
    uint64_t tot_w = fs->w0_sz + fs->w1_sz + fs->kv_sz;
    hdr->ma_total_lo = (uint32_t)tot_w; hdr->ma_total_hi = (uint32_t)(tot_w >> 32);

    struct sc3_arena *tab = (struct sc3_arena *)(fs->w0 + hdr->ma_arena_table_off);
    tab[0] = (struct sc3_arena){ .id = 0, .kind = SC3_ARENA_KIND_W_NORMAL,     .size = fs->w0_sz, .va = 0 };
    tab[1] = (struct sc3_arena){ .id = 1, .kind = SC3_ARENA_KIND_W_NORMAL,     .size = fs->w1_sz, .va = 0 };
    tab[2] = (struct sc3_arena){ .id = 2, .kind = SC3_ARENA_KIND_STATE_NORMAL, .size = fs->kv_sz, .va = 0 };
    tab[3] = (struct sc3_arena){ .id = 3, .kind = SC3_ARENA_KIND_S_NORMAL,     .size = fs->s_sz,  .va = 0 };

    hdr->fa_tab_off = (uint32_t)align128(hdr->ma_arena_table_off + 4u * sizeof(struct sc3_arena));
    hdr->fa_n_layers = 1u;
    struct sc3_fa_layer *ft = (struct sc3_fa_layer *)(fs->w0 + hdr->fa_tab_off);
    hdr->qsa_tab_off = (uint32_t)align128((uint64_t)hdr->fa_tab_off + sizeof(struct sc3_fa_layer));
    struct sc3_qsa_layer *qt = (struct sc3_qsa_layer *)(fs->w0 + hdr->qsa_tab_off);

    uint64_t off_q = 0, off_k = align128(ext_q), off_v = align128(off_k + ext_k),
             off_o = align128(off_v + ext_v), off_r = align128(off_o + ext_o),
             off_iq = align128(off_r + align128(ext_rope)),
             off_ik = align128(off_iq + ext_iq);
    if (neg_mode == 0) {
        sc3_write_blob_670(fs->w1 + off_q, lr->wq, 8192, 2048, nth);
        sc3_write_blob_670(fs->w1 + off_k, lr->wk, 512,  2048, nth);
        sc3_write_blob_670(fs->w1 + off_v, lr->wv, 512,  2048, nth);
        sc3_write_blob_670(fs->w1 + off_o, lr->wo, 2048, 4096, nth);
        memcpy(fs->w1 + off_iq, lr->iq, (size_t)ext_iq);
        memcpy(fs->w1 + off_ik, lr->ik, (size_t)ext_ik);
        float *rt = (float *)(fs->w1 + off_r);
        float basis[256] = {0};
        for (int i = 0; i < 32; ++i) basis[i] = 1;
        ggml_rotate(basis, rt, (int)rope_max_pos, NULL);
        dump(rt, (size_t)rope_max_pos*256);
    }
    memcpy(fs->w0 + 131072u, lr->q_norm, 1024);
    memcpy(fs->w0 + 132096u, lr->k_norm, 1024);
    memcpy(fs->w0 + 133120u, lr->iq_norm, 512);
    memcpy(fs->w0 + 133632u, lr->ik_norm, 512);

    hdr->desc[0] = (struct sc3_desc){ .blob_off = (uint32_t)off_q, .R = 8192, .K = 2048, .mode = 736u, .arena_id = 1u };
    hdr->desc[1] = (struct sc3_desc){ .blob_off = (uint32_t)off_k, .R = 512,  .K = 2048, .mode = 736u, .arena_id = 1u };
    hdr->desc[2] = (struct sc3_desc){ .blob_off = (uint32_t)off_v, .R = 512,  .K = 2048, .mode = 736u, .arena_id = 1u };
    hdr->desc[3] = (struct sc3_desc){ .blob_off = (uint32_t)off_o, .R = 2048, .K = 4096, .mode = 736u, .arena_id = 1u };
    hdr->desc[4] = (struct sc3_desc){ .blob_off = (uint32_t)off_iq, .R = 512, .K = 2048, .mode = 703u, .arena_id = 1u };
    hdr->desc[5] = (struct sc3_desc){ .blob_off = (uint32_t)off_ik, .R = 128, .K = 2048, .mode = 703u, .arena_id = 1u };

    uint32_t eps_u, sc_u; float eps_f = 1e-6f, sc_f = 0.0625f;
    memcpy(&eps_u, &eps_f, 4); memcpy(&sc_u, &sc_f, 4);
    fs->k_cache_off = 0u;
    fs->v_cache_off = (uint32_t)align128(plane_bytes);
    ft[0] = (struct sc3_fa_layer){
        .wq_desc = 0, .wk_desc = 1, .wv_desc = 2, .wo_desc = 3,
        .q_norm_off = 131072u, .k_norm_off = 132096u,
        .kv_arena = 2u, .k_cache_off = fs->k_cache_off, .v_cache_off = fs->v_cache_off,
        .rope_arena = 1u, .rope_tab_off = (uint32_t)off_r, .rope_max_pos = rope_max_pos,
        .kv_seq_max = kv_seq_max, .eps_bits = eps_u, .scale_bits = sc_u,
        .head_dim = 256u, .n_head = 16u, .n_kv_head = 2u, .n_rot = 64u, .kv_type = 0u,
    };
    if (neg_mode == 1) ft[0].head_dim = 128u;
    if (neg_mode == 2) ft[0].n_kv_head = 4u;
    if (neg_mode == 3) ft[0].n_rot = 128u;
    if (neg_mode == 4) ft[0].kv_type = 1u; /* Q4_0-K refusal */
    qt[0] = (struct sc3_qsa_layer){
        .iq_desc = 4u, .ik_desc = 5u, .q_norm_off = 133120u, .k_norm_off = 133632u,
        .cache_arena = 2u, .state_off = fs->qsa_state_off, .raw_off = fs->qsa_raw_off,
        .pool_off = fs->qsa_pool_off, .meta_off = fs->qsa_meta_off,
        .score_off = fs->qsa_score_off, .sel_off = fs->qsa_sel_off,
        .capacity = fs->qsa_capacity, .eps_bits = eps_u,
        .rope_arena = 1u, .rope_tab_off = (uint32_t)off_r, .flags = 0u,
    };

    char uri[1024]; snprintf(uri, sizeof uri, "file:///%s?engine_iface_skel_handle_invoke&_modver=1.0&_dom=cdsp&_session=0", so_path);
    int oerr = engine_iface_open(uri, &fs->h);
    if (oerr) { fprintf(stderr, "open_fa_sess: engine_iface_open err=%d\n", oerr); return -2; }
    struct remote_rpc_control_latency lat; memset(&lat, 0, sizeof lat); lat.enable = 1;
    (void)remote_handle64_control(fs->h, DSPRPC_CONTROL_LATENCY, (void *)&lat, sizeof lat);
    fs->fd_w0 = rpcmem_to_fd(fs->w0); fs->fd_w1 = rpcmem_to_fd(fs->w1);
    fs->fd_w2 = rpcmem_to_fd(fs->w2); fs->fd_sb = rpcmem_to_fd(fs->sb);
    if (fastrpc_mmap(CDSP_DOMAIN_ID, fs->fd_w0, fs->w0, 0, (size_t)fs->w0_sz, FASTRPC_MAP_FD_DELAYED) ||
        fastrpc_mmap(CDSP_DOMAIN_ID, fs->fd_w1, fs->w1, 0, (size_t)fs->w1_sz, FASTRPC_MAP_FD_DELAYED) ||
        fastrpc_mmap(CDSP_DOMAIN_ID, fs->fd_w2, fs->w2, 0, (size_t)fs->kv_sz, FASTRPC_MAP_FD_DELAYED) ||
        fastrpc_mmap(CDSP_DOMAIN_ID, fs->fd_sb, fs->sb, 0, (size_t)fs->s_sz,  FASTRPC_MAP_FD_DELAYED)) { fprintf(stderr, "open_fa_sess: fastrpc_mmap failed\n"); return -3; }
    if (dspqueue_create(CDSP_DOMAIN_ID, 0, 16384, 16384, NULL, NULL, NULL, &fs->q)) { fprintf(stderr, "open_fa_sess: dspqueue_create failed\n"); return -4; }
    uint64_t qid = 0; dspqueue_export(fs->q, &qid);
    int32_t stage = -1; uint32_t imp=0, pwr=0, vrc=0, arc=0, wt=0, vsz=0; uint64 vb=0, wv=0, sv=0;
    int err = engine_iface_session_init_ma(fs->h, qid, nth,
        (uint32_t)fs->fd_w0, fs->w0_sz, (uint32_t)fs->fd_w1, fs->w1_sz, (uint32_t)fs->fd_w2, fs->kv_sz,
        0,0,0,0,0,0,0,0,0,0, (uint32_t)fs->fd_sb, fs->s_sz,
        &stage, &imp, &pwr, &vrc, &arc, &wt, &vb, &vsz, &wv, &sv);
    if (arc_out) *arc_out = arc;
    printf("SESSION neg=%d stage=%d arc=%u vtcm_pool=%u mapped=%llu\n",
           neg_mode, stage, arc, vsz, (unsigned long long)(tot_w+fs->s_sz));
    if (err != 0 || stage != SC3_STAGE_OK) {
        if (neg_mode == 0) fprintf(stderr, "open_fa_sess FAIL err=%d stage=%d arc=%u\n", err, stage, arc);
        dspqueue_close(fs->q);
        fastrpc_munmap(CDSP_DOMAIN_ID, fs->fd_w0, fs->w0, (size_t)fs->w0_sz);
        fastrpc_munmap(CDSP_DOMAIN_ID, fs->fd_w1, fs->w1, (size_t)fs->w1_sz);
        fastrpc_munmap(CDSP_DOMAIN_ID, fs->fd_w2, fs->w2, (size_t)fs->kv_sz);
        fastrpc_munmap(CDSP_DOMAIN_ID, fs->fd_sb, fs->sb, (size_t)fs->s_sz);
        engine_iface_close(fs->h);
        rpcmem_free(fs->w0); rpcmem_free(fs->w1); rpcmem_free(fs->w2); rpcmem_free(fs->sb);
        return -5;
    }
    return 0;
}

static void close_fa_sess(struct fa_session *fs) {
    struct sc3_req req = {0}; struct sc3_rsp rsp = {0};
    req.magic = SC3_MAGIC_PKT; req.seq = fs->seq++; req.op = SC3_OP_QUIT;
    submit_sync(fs->q, &req, &rsp);
    int32_t sr=0; uint32_t cr=0, jr=0; uint64 pk=0;
    engine_iface_session_stop(fs->h, &sr, &cr, &jr, &pk);
    dspqueue_close(fs->q);
    fastrpc_munmap(CDSP_DOMAIN_ID, fs->fd_w0, fs->w0, (size_t)fs->w0_sz);
    fastrpc_munmap(CDSP_DOMAIN_ID, fs->fd_w1, fs->w1, (size_t)fs->w1_sz);
    fastrpc_munmap(CDSP_DOMAIN_ID, fs->fd_w2, fs->w2, (size_t)fs->kv_sz);
    fastrpc_munmap(CDSP_DOMAIN_ID, fs->fd_sb, fs->sb, (size_t)fs->s_sz);
    engine_iface_close(fs->h);
    rpcmem_free(fs->w0); rpcmem_free(fs->w1); rpcmem_free(fs->w2); rpcmem_free(fs->sb);
}

static void rmsnorm_f64(const double *x, const float *w, int d, double eps, double *y) {
    double ss = 0.0;
    for (int i = 0; i < d; i++) ss += x[i] * x[i];
    double inv = 1.0 / sqrt(ss / (double)d + eps);
    for (int i = 0; i < d; i++) y[i] = x[i] * inv * (double)w[i];
}
static void rope_f64(double *x, int pos) {
    for (int i = 0; i < 32; i++) {
        double ang = (double)pos * pow(1e7, -2.0 * (double)i / 64.0);
        double c = cos(ang), s = sin(ang), x0 = x[i], x1 = x[i + 32];
        x[i] = x0 * c - x1 * s; x[i + 32] = x0 * s + x1 * c;
    }
}
static double bf16_f64(uint16_t h) {
    uint32_t u = ((uint32_t)h) << 16; float f; memcpy(&f, &u, 4); return (double)f;
}
static void gemv_bf16_f64(const uint8_t *w, const float *x, int R, int K, double *y) {
    const uint16_t *wu = (const uint16_t *)w;
    for (int r = 0; r < R; r++) {
        double s = 0.0;
        for (int k = 0; k < K; k++) s += bf16_f64(wu[(size_t)r * K + k]) * (double)x[k];
        y[r] = s;
    }
}
static void rmsnorm_rope128_f64(const double *in, const float *w, double eps, int pos, double *out) {
    double ss = 0.0;
    for (int i = 0; i < 128; i++) ss += in[i] * in[i];
    double inv = 1.0 / sqrt(ss / 128.0 + eps);
    for (int i = 0; i < 128; i++) out[i] = in[i] * inv * (double)w[i];
    for (int i = 0; i < 32; i++) {
        double ang = (double)pos * pow(1e7, -2.0 * (double)i / 64.0);
        double c = cos(ang), s = sin(ang), x0 = out[i], x1 = out[i + 32];
        out[i] = x0 * c - x1 * s; out[i + 32] = x0 * s + x1 * c;
    }
}
struct sc3_qsa_state;
static void oracle_qsa_select(const double *sc, int npools, const uint32_t *meta,
                              int valid, uint32_t *out, int *count) {
    int k = npools < 512 ? npools : 512;
    int *idx = malloc((size_t)(npools > 0 ? npools : 1) * sizeof(int));
    for (int i = 0; i < npools; i++) idx[i] = i;
    for (int i = 1; i < npools; i++) {
        int v = idx[i], j = i;
        while (j > 0 && (sc[idx[j-1]] < sc[v] || (sc[idx[j-1]] == sc[v] && idx[j-1] > v))) {
            idx[j] = idx[j-1]; j--;
        }
        idx[j] = v;
    }
    int n = 0;
    for (int i = 0; i < k; i++)
        for (int m = 0; m < 4; m++) out[n++] = meta[(size_t)(idx[i] * 4 + m) * 2 + 1];
    for (int r = npools * 4; r < valid; r++) out[n++] = meta[(size_t)r * 2 + 1];
    for (int i = 1; i < n; i++) {
        uint32_t v = out[i]; int j = i;
        while (j > 0 && out[j-1] > v) { out[j] = out[j-1]; j--; }
        out[j] = v;
    }
    *count = n;
    free(idx);
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s <libsc3session-v81.so> <shard6.gguf>\n", argv[0]); return 2; }
    const char *so_path = argv[1], *gguf_path = argv[2];
    if (argc != 4 || !(vectors = fopen(argv[3], "wbx"))) return 2;
    struct remote_rpc_control_unsigned_module um = { .domain = CDSP_DOMAIN_ID, .enable = 1 };
    if (remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &um, sizeof um)) { fprintf(stderr, "FAIL unsigned_module\n"); return 1; }
    rpcmem_init();
    setvbuf(stdout, NULL, _IONBF, 0);

    struct blk11_raw lr;
    if (load_blk11(gguf_path, &lr)) { fprintf(stderr, "FAIL load blk.11\n"); return 1; }

    int all_pass = 1;
    struct fa_session fs;
    if (open_fa_sess(&fs, so_path, &lr, 64u, 8200u, 0, NULL)) return 1;

    /* P1: Per-shape GEMV probes (wq, wk, wv, wo) */
    float x2048[2048], x4096[4096];
    for (int i = 0; i < 2048; i++) x2048[i] = randf(-0.5f, 0.5f);
    for (int i = 0; i < 4096; i++) x4096[i] = randf(-0.5f, 0.5f);
    const char *pnames[4] = {"wq", "wk", "wv", "wo"};
    const uint8_t *pws[4] = {lr.wq, lr.wk, lr.wv, lr.wo};
    const int pR[4] = {8192, 512, 512, 2048}, pK[4] = {2048, 2048, 2048, 4096};
    int p1_ok = 1;
    float captures[2][256];
    for (int d = 0; d < 4; d++) {
        const float *xin = (pK[d] == 2048) ? x2048 : x4096;
        memcpy(fs.sb + SC3_S_RAW_ACT_F32_OFF, xin, (size_t)pK[d] * 4u);
        struct sc3_req req = {0}; struct sc3_rsp rsp = {0};
        req.magic = SC3_MAGIC_PKT; req.seq = fs.seq++; req.op = SC3_OP_SESSION_GEMV;
        req.token = (uint32_t)d; req.mode = 736u; req.R = (uint32_t)pR[d]; req.K = (uint32_t)pK[d];
        submit_sync(fs.q, &req, &rsp);
        double *ref = malloc((size_t)pR[d] * sizeof(double));
        gemv_q6k_f64(pws[d], xin, pR[d], pK[d], ref);
        struct metrics m = cmp_f32_f64((const float *)(fs.sb + SC3_S_RAW_OUT_OFF), ref, pR[d]);
        int ok = (rsp.status == SC3_ST_OK && m.cos >= 0.9999 && m.rel_err < 1e-2);
        const float *out = (const float *)(fs.sb + SC3_S_RAW_OUT_OFF);
        dump(out,pR[d]*sizeof(float)); dump(ref,pR[d]*sizeof(double));
        if (d < 2) {
            double a[256], b[256];
            for (int i=0;i<256;i++) a[i]=out[i];
            rmsnorm_f64(a,d ? lr.k_norm : lr.q_norm,256,1e-6,b);
            for (int i=0;i<256;i++) captures[d][i]=(float)b[i];
        }
        if (d == 0) {
            float g[4096]; double gr[4096];
            for (int h=0;h<16;h++) {
                memcpy(g+h*256,out+h*512+256,256*sizeof(float));
                memcpy(gr+h*256,ref+h*512+256,256*sizeof(double));
            }
            struct metrics gm=cmp_f32_f64(g,gr,4096);
            printf("P1_GATE cos=%.9f rel=%.9g\n",gm.cos,gm.rel_err);
            ok &= gm.cos >= 0.9999 && gm.rel_err < 1e-2;
        }
        if (!ok) p1_ok = 0;
        printf("P1_GEMV_%s R=%4d K=%4d cos=%.7f rel=%.3e us=%.1f [%s]\n",
               pnames[d], pR[d], pK[d], m.cos, m.rel_err, (double)rsp.dsp_ticks / 19.2, ok ? "PASS" : "FAIL");
        free(ref);
    }
    if (!p1_ok) all_pass = 0;

    /* P2: mRoPE table oracle (pos 0,1,15,16,31,32,63,8192; dims 64..255 bit-untouched) */
    const uint32_t rpos[8] = {0, 1, 15, 16, 31, 32, 63, 8192};
    float rin[256];
    for (int i = 0; i < 256; i++) rin[i] = randf(-1.5f, 1.5f);
    double r_maxabs = 0.0; int r_untouched = 1, p2_ok = 1;
    for (int head = -1; head < 2; ++head) {
      if (head >= 0) memcpy(rin,captures[head],sizeof rin);
      float oracle[8][256];
      ggml_rotate(rin,&oracle[0][0],8,rpos);
      dump(rin,sizeof rin); dump(oracle,sizeof oracle);
      for (int pi = 0; pi < 8; pi++) {
        memcpy(fs.sb + SC3_S_RAW_ACT_F32_OFF, rin, 1024);
        struct sc3_req req = {0}; struct sc3_rsp rsp = {0};
        req.magic = SC3_MAGIC_PKT; req.seq = fs.seq++; req.op = SC3_OP_QWEN4_FA_DECODE;
        req.token = 0; req.pos = rpos[pi]; req.flags = 1u;
        submit_sync(fs.q, &req, &rsp);
        const float *ref = oracle[pi];
        const float *got = (const float *)(fs.sb + SC3_S_RAW_OUT_OFF);
        dump(got,1024);
        for (int i=0;i<256;i++) if (!isfinite(got[i]) || !isfinite(ref[i])) p2_ok=0;
        for (int i = 0; i < 64; i++) { double d = fabs((double)got[i] - ref[i]); if (d > r_maxabs) r_maxabs = d; }
        if (memcmp(got + 64, rin + 64, 192 * sizeof(float)) != 0) r_untouched = 0;
        if (rsp.status != SC3_ST_OK) p2_ok = 0;
      }
    }
    if (r_maxabs >= 1e-5 || !r_untouched) p2_ok = 0;
    printf("P2_MROPE_ORACLE npos=8 max_pos=8192 maxabs=%.3e dims64_255_bit_untouched=%d [%s]\n",
           r_maxabs, r_untouched, p2_ok ? "PASS" : "FAIL");
    if (!p2_ok) all_pass = 0;

    /* P3: Full 6-stage dense FA decode over t=0..63 (n=1..64) */
    double (*k_fp32_hist)[2][256] = calloc(64, sizeof *k_fp32_hist);
    double (*v_fp32_hist)[2][256] = calloc(64, sizeof *v_fp32_hist);
    int p3_ok = 1;
    for (uint32_t t = 0; t < 64; t++) {
        float xt[2048]; for (int i = 0; i < 2048; i++) xt[i] = randf(-0.4f, 0.4f);
        memcpy(fs.sb + SC3_S_RAW_ACT_F32_OFF, xt, 8192);
        struct sc3_req req = {0}; struct sc3_rsp rsp = {0};
        req.magic = SC3_MAGIC_PKT; req.seq = fs.seq++; req.op = SC3_OP_QWEN4_FA_DECODE;
        req.token = 0; req.pos = t; req.flags = 0u;
        if (submit_sync(fs.q, &req, &rsp)) return 2;
        double us = (double)rsp.dsp_ticks / 19.2;
        if (rsp.status != SC3_ST_OK || !rsp.aux || rsp.aux > 8388608u) return 1;
        if (!t) printf("FA_GEMV_PEAK_BYTES=%u\n",rsp.aux);

        /* FP64 projections for current token */
        double qgate[8192], kcur[512], vcur[512], qn[16][256], kn[2][256];
        gemv_q6k_f64(lr.wq, xt, 8192, 2048, qgate);
        gemv_q6k_f64(lr.wk, xt, 512,  2048, kcur);
        gemv_q6k_f64(lr.wv, xt, 512,  2048, vcur);
        for (int h = 0; h < 16; h++) { rmsnorm_f64(qgate + h*512, lr.q_norm, 256, 1e-6, qn[h]); rope_f64(qn[h], (int)t); }
        for (int kv = 0; kv < 2; kv++) {
            rmsnorm_f64(kcur + kv*256, lr.k_norm, 256, 1e-6, kn[kv]); rope_f64(kn[kv], (int)t);
            memcpy(k_fp32_hist[t][kv], kn[kv], 256 * sizeof(double));
            memcpy(v_fp32_hist[t][kv], vcur + kv*256, 256 * sizeof(double));
        }

        uint32_t n = t + 1u;
        int is_chk = (n == 1 || n == 15 || n == 16 || n == 17 || n == 32 || n == 33 || n == 64);
        if (is_chk) {
            double pre_q8[4096], gat_q8[4096], wo_q8[2048], pre_fp[4096], pre_half[4096];
            const uint32_t nb = fs.kv_seq_max / 16u;
            for (int h = 0; h < 16; h++) {
                int kv = h / 8;
                double sc_q8[64], sc_fp[64], m_q8 = -1e30, m_fp = -1e30;
                double half_scores[64], half_max = -1e30, half_sum = 0;
                for (uint32_t s = 0; s < n; s++) {
                    size_t ro = ((size_t)kv * nb + (s >> 4)) * 4608u + (size_t)(s & 15u) * 288u;
                    const int8_t *kq = (const int8_t *)(fs.w2 + fs.k_cache_off + ro);
                    const float  *ks = (const float  *)(fs.w2 + fs.k_cache_off + ro + 256u);
                    double dq = 0.0, df = 0.0;
                    double dh = 0;
                    for (int i = 0; i < 256; i++) {
                        dq += qn[h][i] * ((double)kq[i] * (double)ks[i >> 5]);
                        df += qn[h][i] * k_fp32_hist[s][kv][i];
                        dh += qn[h][i] * (_Float16)k_fp32_hist[s][kv][i];
                    }
                    sc_q8[s] = dq * 0.0625; sc_fp[s] = df * 0.0625;
                    half_scores[s] = dh * 0.0625;
                    if (half_scores[s] > half_max) half_max = half_scores[s];
                    if (sc_q8[s] > m_q8) m_q8 = sc_q8[s];
                    if (sc_fp[s] > m_fp) m_fp = sc_fp[s];
                }
                double l_q8 = 0.0, l_fp = 0.0;
                for (uint32_t s=0;s<n;s++) half_sum += (half_scores[s]=exp(half_scores[s]-half_max));
                for (uint32_t s = 0; s < n; s++) { sc_q8[s] = exp(sc_q8[s] - m_q8); l_q8 += sc_q8[s]; sc_fp[s] = exp(sc_fp[s] - m_fp); l_fp += sc_fp[s]; }
                for (int i = 0; i < 256; i++) {
                    double aq = 0.0, af = 0.0;
                    double ah = 0;
                    for (uint32_t s = 0; s < n; s++) {
                        size_t ro = ((size_t)kv * nb + (s >> 4)) * 4608u + (size_t)(s & 15u) * 288u;
                        const int8_t *vq = (const int8_t *)(fs.w2 + fs.v_cache_off + ro);
                        const float  *vs = (const float  *)(fs.w2 + fs.v_cache_off + ro + 256u);
                        aq += sc_q8[s] * ((double)vq[i] * (double)vs[i >> 5]);
                        af += sc_fp[s] * v_fp32_hist[s][kv][i];
                        ah += half_scores[s] * (_Float16)v_fp32_hist[s][kv][i];
                    }
                    pre_q8[h*256 + i] = aq / l_q8;
                    pre_fp[h*256 + i] = af / l_fp;
                    pre_half[h*256+i] = ah / half_sum;
                    double sig = 1.0 / (1.0 + exp(-qgate[h*512 + 256 + i]));
                    gat_q8[h*256 + i] = pre_q8[h*256 + i] * sig;
                }
            }
            const float *dsp_pre = (const float *)(fs.sb + SC3_S_KV_K_OFF + SC3_FA_WS_PREGATE_OFF);
            const float *dsp_gat = (const float *)(fs.sb + SC3_S_KV_K_OFF + SC3_FA_WS_GATED_OFF);
            const float *dsp_out = (const float *)(fs.sb + SC3_S_RAW_OUT_OFF);
            double wo_step[2048];
            gemv_q6k_f64(lr.wo, dsp_gat, 2048, 4096, wo_step);
            float gat_f32[4096]; for (int i = 0; i < 4096; i++) gat_f32[i] = (float)gat_q8[i];
            gemv_q6k_f64(lr.wo, gat_f32, 2048, 4096, wo_q8);

            struct metrics mp = cmp_f32_f64(dsp_pre, pre_q8, 4096);
            struct metrics mg = cmp_f32_f64(dsp_gat, gat_q8, 4096);
            struct metrics ms = cmp_f32_f64(dsp_out, wo_step, 2048);
            struct metrics mo = cmp_f32_f64(dsp_out, wo_q8,  2048);
            struct metrics mq = cmp_f32_f64(dsp_pre, pre_fp, 4096);
            float q8_ref[4096];
            for (int i=0;i<4096;i++) q8_ref[i]=(float)pre_q8[i];
            printf("Q8_vs_FP16 n=%u rel=%.9g\n",n,cmp_f32_f64(q8_ref,pre_half,4096).rel_err);
            dump(dsp_pre,16384); dump(pre_q8,sizeof pre_q8);
            dump(dsp_gat,16384); dump(gat_q8,sizeof gat_q8);
            dump(dsp_out,8192); dump(wo_q8,sizeof wo_q8); dump(wo_step,sizeof wo_step);
            int ok = (rsp.status == SC3_ST_OK &&
                      mp.cos >= 0.9999 && mp.rel_err < 1e-2 &&
                      mg.cos >= 0.9999 && mg.rel_err < 1e-2 &&
                      mo.cos >= 0.9999 && mo.rel_err < 1e-2 &&
                      ms.cos >= 0.9999 && ms.rel_err < 1e-2);
            if (!ok) p3_ok = 0;
            printf("P3_FA_n=%2u pre(cos=%.7f rel=%.2e) post_gate(cos=%.7f rel=%.2e) wo_e2e(cos=%.7f rel=%.2e) wo_step(rel=%.2e) q8_vs_fp32(rel=%.2e) us=%.1f [%s]\n",
                   n, mp.cos, mp.rel_err, mg.cos, mg.rel_err, mo.cos, mo.rel_err, ms.rel_err, mq.rel_err, us, ok ? "PASS" : "FAIL");
        }
    }
    if (!p3_ok) all_pass = 0;

    /* P5: Q4b QSA indexer cache/pooling/selection through n=2055 */
    int p5_ok = 1;
    const uint32_t qck[] = {1,4,15,16,17,64,2047,2048,2049,2050,2051,2052,2053,2054,2055};
    double worst_score_maxabs = 0.0, worst_score_rel = 0.0;
    uint32_t last_sel_count = 0;
    float xt[2048];
    for (uint32_t t = 0; t < 2055u; t++) {
        for (int i = 0; i < 2048; i++) xt[i] = randf(-0.4f, 0.4f);
        memcpy(fs.sb + SC3_S_RAW_ACT_F32_OFF, xt, 8192);
        struct sc3_req qreq = {0}; struct sc3_rsp qrsp = {0};
        qreq.magic = SC3_MAGIC_PKT; qreq.seq = fs.seq++; qreq.op = SC3_OP_QWEN4_QSA_DECODE;
        qreq.token = 0; qreq.pos = t; qreq.flags = 0;
        if (submit_sync(fs.q, &qreq, &qrsp)) return 2;
        if (qrsp.status != SC3_ST_OK) {
            printf("P5_FAIL n=%u status=%d aux=%u\n", t + 1u, qrsp.status, qrsp.aux);
            p5_ok = 0; break;
        }
        last_sel_count = qrsp.aux;
        uint32_t n = t + 1u;
        int ck = 0; for (unsigned ci = 0; ci < sizeof(qck)/sizeof(qck[0]); ci++) if (qck[ci] == n) ck = 1;
        if (!ck) continue;
        struct sc3_qsa_state *st = (struct sc3_qsa_state *)(fs.w2 + fs.qsa_state_off);
        const uint16_t *rawp = (const uint16_t *)(fs.w2 + fs.qsa_raw_off);
        const uint16_t *poolp = (const uint16_t *)(fs.w2 + fs.qsa_pool_off);
        const uint32_t *metap = (const uint32_t *)(fs.w2 + fs.qsa_meta_off);
        const float *scoresp = (const float *)(fs.w2 + fs.qsa_score_off);
        const uint32_t *selp = (const uint32_t *)(fs.w2 + fs.qsa_sel_off);
        uint32_t pools = st->pools;
        if (st->valid != n || pools != n / 4u) { p5_ok = 0; }
        const float *qdsp = (const float *)(fs.sb + SC3_S_RAW_OUT_OFF);
        double *qref = malloc(512 * sizeof(double));
        gemv_bf16_f64(lr.iq, xt, 512, 2048, qref);
        for (int h = 0; h < 4; h++) {
            double qn[128];
            rmsnorm_rope128_f64(qref + h * 128, lr.iq_norm, 1e-6, (int)t, qn);
            memcpy(qref + h * 128, qn, sizeof qn);
        }
        struct metrics mq = cmp_f32_f64(qdsp, qref, 512);
        float *pdsp = malloc((size_t)(pools ? pools * 128u : 1u) * sizeof(float));
        double *pref = malloc((size_t)(pools ? pools * 128u : 1u) * sizeof(double));
        for (uint32_t pj = 0; pj < pools; pj++) {
            double mean[128], pn[128];
            for (int i = 0; i < 128; i++) {
                double s = 0.0;
                for (int m = 0; m < 4; m++) {
                    uint16_t hv; memcpy(&hv, (const uint8_t *)rawp + ((size_t)pj * 4 + m) * 256 + i * 2, 2);
                    s += (double)fp16_to_f32(hv);
                }
                mean[i] = s * 0.25;
            }
            uint32_t p0 = metap[(size_t)(pj * 4) * 2];
            rmsnorm_rope128_f64(mean, lr.ik_norm, 1e-6, (int)p0, pn);
            for (int i = 0; i < 128; i++) {
                pref[(size_t)pj * 128 + i] = pn[i];
                uint16_t hv; memcpy(&hv, (const uint8_t *)poolp + (size_t)pj * 256 + i * 2, 2);
                pdsp[(size_t)pj * 128 + i] = fp16_to_f32(hv);
            }
        }
        struct metrics mp = {0, 0, 0};
        if (pools) mp = cmp_f32_f64(pdsp, pref, (int)(pools * 128u));
        double *sref = malloc((size_t)(pools ? pools : 1u) * sizeof(double));
        for (uint32_t pj = 0; pj < pools; pj++) {
            double sum = 0.0;
            for (int h = 0; h < 4; h++) {
                double d = 0.0;
                for (int i = 0; i < 128; i++)
                    d += (double)qdsp[h * 128 + i] * (double)pdsp[(size_t)pj * 128 + i];
                if (d > 0.0) sum += d;
            }
            sref[pj] = sum / sqrt(128.0);
        }
        struct metrics ms = {1, 0, 0};
        if (pools) ms = cmp_f32_f64(scoresp, sref, (int)pools);
        if (ms.maxabs > worst_score_maxabs) worst_score_maxabs = ms.maxabs;
        if (pools && ms.rel_err > worst_score_rel) worst_score_rel = ms.rel_err;
        uint32_t *osel = malloc((size_t)n * sizeof(uint32_t));
        int ocount = 0;
        oracle_qsa_select(sref, (int)pools, metap, (int)n, osel, &ocount);
        int sel_exact = ((int)st->sel_count == ocount && memcmp(selp, osel, (size_t)ocount * 4u) == 0);
        if (!sel_exact) {
            printf("P5_SEL_MISMATCH n=%u dsp=%u oracle=%d\n", n, st->sel_count, ocount);
            for (uint32_t i = 0; i < st->sel_count && i < 4; i++) printf(" d%u", selp[i]);
            for (int i = 0; i < ocount && i < 4; i++) printf(" o%u", osel[i]);
            printf("\n");
        }
        int ok = (mq.cos >= 0.9999 && mq.rel_err < 1e-2 &&
                  (pools == 0 || (mp.cos >= 0.9999 && mp.rel_err < 1e-2)) &&
                  (pools == 0 || ms.cos >= 0.9999) && sel_exact);
        if (!ok) p5_ok = 0;
        printf("P5_QSA n=%4u sel=%4u pools=%3u q(cos=%.7f rel=%.2e max=%.2e) pool(cos=%.7f rel=%.2e max=%.2e) score(cos=%.7f rel=%.2e maxabs=%.3e) sel_exact=%d us=%.1f [%s]\n",
               n, st->sel_count, pools, mq.cos, mq.rel_err, mq.maxabs,
               mp.cos, mp.rel_err, mp.maxabs, ms.cos, ms.rel_err, ms.maxabs,
               sel_exact, (double)qrsp.dsp_ticks / 19.2, ok ? "PASS" : "FAIL");
        dump(&n, 4); dump(xt, 8192); dump(qdsp, 2048); dump(qref, sizeof(double) * 512);
        dump(rawp, (size_t)n * 256); dump(metap, (size_t)n * 8);
        dump(poolp, (size_t)pools * 256);
        if (pools) dump(scoresp, (size_t)pools * 4);
        if (pools) dump(sref, (size_t)pools * 8);
        uint32_t scnt = st->sel_count;
        dump(&scnt, 4); dump(selp, (size_t)scnt * 4);
        uint32_t uoc = (uint32_t)ocount;
        dump(&uoc, 4); dump(osel, (size_t)ocount * 4);
        free(qref); free(pdsp); free(pref); free(sref); free(osel);
    }
    printf("P5_SUMMARY sel_at_2055=%u worst_score_maxabs=%.6e worst_score_rel=%.6e\n",
           last_sel_count, worst_score_maxabs, worst_score_rel);
    if (!p5_ok) all_pass = 0;

    /* P4: Runtime negatives (pos>=seq_max, pos>=rope_max, layer OOB, NaN input) */
    int rn1, rn2, rn3, rn4;
    struct sc3_req req = {0}; struct sc3_rsp rsp = {0};
    req.magic = SC3_MAGIC_PKT; req.seq = fs.seq++; req.op = SC3_OP_QWEN4_FA_DECODE; req.token = 0; req.pos = 64; submit_sync(fs.q, &req, &rsp); rn1 = (rsp.status == SC3_ST_POS_RANGE);
    memset(&req, 0, sizeof req); req.magic = SC3_MAGIC_PKT; req.seq = fs.seq++; req.op = SC3_OP_QWEN4_FA_DECODE; req.token = 0; req.flags = 1; req.pos = 8200; rn2 = !submit_sync(fs.q, &req, &rsp) && rsp.status == SC3_ST_POS_RANGE;
    memset(&req, 0, sizeof req); req.magic = SC3_MAGIC_PKT; req.seq = fs.seq++; req.op = SC3_OP_QWEN4_FA_DECODE; req.token = 1; req.pos = 0; submit_sync(fs.q, &req, &rsp); rn3 = (rsp.status == SC3_ST_BAD_ARG);
    float xnan[2048] = {0}; xnan[7] = NAN; memcpy(fs.sb + SC3_S_RAW_ACT_F32_OFF, xnan, 8192);
    memset(&req, 0, sizeof req); req.magic = SC3_MAGIC_PKT; req.seq = fs.seq++; req.op = SC3_OP_QWEN4_FA_DECODE; req.token = 0; req.pos = 0; submit_sync(fs.q, &req, &rsp); rn4 = (rsp.status == SC3_ST_GEMV_BAD && rsp.aux == 55u);
    /* P6: QSA negatives and suffix replacement/regroup */
    struct sc3_qsa_state *qst = (struct sc3_qsa_state *)(fs.w2 + fs.qsa_state_off);
    int qn1 = 0, qn2 = 0, qn3 = 0, qn4 = 0, qr1 = 0, qr2 = 0, qr3 = 0;
    memset(&req, 0, sizeof req); req.magic = SC3_MAGIC_PKT; req.seq = fs.seq++; req.op = SC3_OP_QWEN4_QSA_DECODE; req.token = 0; req.pos = QSA_CAP; req.flags = 0; submit_sync(fs.q, &req, &rsp); qn1 = (rsp.status == SC3_ST_POS_RANGE);
    memset(&req, 0, sizeof req); req.magic = SC3_MAGIC_PKT; req.seq = fs.seq++; req.op = SC3_OP_QWEN4_QSA_DECODE; req.token = 0; req.pos = 0; req.flags = 2; submit_sync(fs.q, &req, &rsp); qn2 = (rsp.status == SC3_ST_BAD_ARG);
    memset(&req, 0, sizeof req); req.magic = SC3_MAGIC_PKT; req.seq = fs.seq++; req.op = SC3_OP_QWEN4_QSA_DECODE; req.token = 1; req.pos = 0; req.flags = 0; submit_sync(fs.q, &req, &rsp); qn3 = (rsp.status == SC3_ST_BAD_ARG);
    uint32_t before_valid = qst->valid, before_sel = qst->sel_count;
    memcpy(fs.sb + SC3_S_RAW_ACT_F32_OFF, xnan, 8192);
    memset(&req, 0, sizeof req); req.magic = SC3_MAGIC_PKT; req.seq = fs.seq++; req.op = SC3_OP_QWEN4_QSA_DECODE; req.token = 0; req.pos = before_valid; req.flags = 0;
    submit_sync(fs.q, &req, &rsp);
    qn4 = (rsp.status == SC3_ST_GEMV_BAD && rsp.aux == 55u && qst->valid == before_valid && qst->sel_count == before_sel);
    for (int i = 0; i < 2048; i++) xt[i] = 0.02f * (float)((i * 13) % 41 - 20);
    memcpy(fs.sb + SC3_S_RAW_ACT_F32_OFF, xt, 8192);
    memset(&req, 0, sizeof req); req.magic = SC3_MAGIC_PKT; req.seq = fs.seq++; req.op = SC3_OP_QWEN4_QSA_DECODE; req.token = 0; req.pos = 15; req.flags = 1;
    submit_sync(fs.q, &req, &rsp);
    uint32_t gen1 = qst->generation;
    qr1 = (rsp.status == SC3_ST_OK && qst->valid == 16u && qst->pools == 4u && qst->sel_count == 16u && gen1 >= 1u);
    uint32_t sel0 = ((const uint32_t *)(fs.w2 + fs.qsa_sel_off))[0];
    uint32_t sel15 = ((const uint32_t *)(fs.w2 + fs.qsa_sel_off))[15];
    qr2 = (sel0 == 0u && sel15 == 15u);
    for (int i = 0; i < 2048; i++) xt[i] = randf(-0.4f, 0.4f);
    memcpy(fs.sb + SC3_S_RAW_ACT_F32_OFF, xt, 8192);
    memset(&req, 0, sizeof req); req.magic = SC3_MAGIC_PKT; req.seq = fs.seq++; req.op = SC3_OP_QWEN4_QSA_DECODE; req.token = 0; req.pos = 16; req.flags = 0;
    submit_sync(fs.q, &req, &rsp);
    qr3 = (rsp.status == SC3_ST_OK && qst->valid == 17u && qst->pools == 4u && qst->sel_count == 17u);
    int qn5 = 0;
    memset(&req, 0, sizeof req); req.magic = SC3_MAGIC_PKT; req.seq = fs.seq++; req.op = SC3_OP_QWEN4_QSA_DECODE; req.token = 0; req.pos = 19; req.flags = 0;
    submit_sync(fs.q, &req, &rsp); qn5 = (rsp.status == SC3_ST_POS_RANGE);
    int p6_ok = (qn1 && qn2 && qn3 && qn4 && qn5 && qr1 && qr2 && qr3);
    printf("P6_QSA_NEG overflow=%d badflags=%d layer=%d nan=%d regroup=%d regsel=%d append=%d gap=%d [%s]\n",
           qn1, qn2, qn3, qn4, qr1, qr2, qr3, qn5, p6_ok ? "PASS" : "FAIL");
    if (!p6_ok) all_pass = 0;
    close_fa_sess(&fs);

    /* Init-time negatives (hd!=256, G!=8, n_rot!=64, Q4_0-K) */
    uint32_t a1=0, a2=0, a3=0, a4=0;
    int in1 = (open_fa_sess(&fs, so_path, &lr, 64u, 64u, 1, &a1) != 0 && a1 == 7200u);
    int in2 = (open_fa_sess(&fs, so_path, &lr, 64u, 64u, 2, &a2) != 0 && a2 == 7200u);
    int in3 = (open_fa_sess(&fs, so_path, &lr, 64u, 64u, 3, &a3) != 0 && a3 == 7200u);
    int in4 = (open_fa_sess(&fs, so_path, &lr, 64u, 64u, 4, &a4) != 0 && a4 == 7300u);
    int p4_ok = (in1 && in2 && in3 && in4 && rn1 && rn2 && rn3 && rn4);
    printf("P4_NEGATIVES hd=%d G=%d rot=%d q4k=%d pos_seq=%d pos_rope=%d layer=%d nan=%d [%s]\n",
           in1, in2, in3, in4, rn1, rn2, rn3, rn4, p4_ok ? "PASS" : "FAIL");
    if (!p4_ok) all_pass = 0;

    free(k_fp32_hist); free(v_fp32_hist);
    free(lr.wq); free(lr.wk); free(lr.wv); free(lr.wo); free(lr.iq); free(lr.ik);
    if (fclose(vectors)) return 2;
    printf("\nQ4B_QSA_OVERALL=%s\n", all_pass ? "PASS" : "FAIL");
    return all_pass ? 0 : 1;
}
