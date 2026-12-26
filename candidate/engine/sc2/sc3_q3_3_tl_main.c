#define _GNU_SOURCE
#include <stdio.h>
#include <time.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <inttypes.h>

#include "rpcmem.h"
#include "remote.h"
#include "dspqueue.h"
#include "sc3session_iface.h"
#include "sc3_session_layout.h"
#include "sc3_repack.h"

/* Q3-3 GDN prefill token-loop verifier (labelled "token-loop, not HMX"):
 *   T1: Prefill-vs-Decode byte-equivalence (M=8 token-loop vs 8 single DECODE calls)
 *   T2: Split continuity (3+5 vs 8; 16+16 vs 32) -- 100% byte-equal
 *   T3: Cross-PD split continuity (M=32 PD1 -> snapshot kind=3 -> fresh PD2 M=32 vs M=64 unint) -- 100% byte-equal
 *   T4: FP64 iterated oracle (M=32 on real blk.0)
 *   T5: Timing ("token-loop, not HMX") for M in {8, 32, 256}
 *   T6: Negatives (M=0, M=257, pos0+M>256, layer OOB, NaN at tok=3) */

static inline uint64_t align128(uint64_t x) { return (x + 127ull) & ~127ull; }
static inline uint64_t align4k(uint64_t x)  { return (x + 4095ull) & ~4095ull; }

static float fp16_to_f32(uint16_t h) {
    uint32_t s = ((uint32_t)(h & 0x8000u)) << 16, e = (h >> 10) & 0x1Fu, m = h & 0x03FFu, f;
    if (e == 0) { if (m == 0) f = s; else { e = 1; while ((m & 0x0400u) == 0) { m <<= 1; e--; } m &= 0x03FFu; f = s | ((e + 112u) << 23) | (m << 13); } }
    else if (e == 31u) f = s | 0x7F800000u | (m << 13);
    else f = s | ((e + 112u) << 23) | (m << 13);
    float out; memcpy(&out, &f, sizeof out); return out;
}

static int gguf_read_u64(FILE *f, uint64_t *v) { return fread(v, 8, 1, f) == 1 ? 0 : -1; }
static int gguf_read_u32(FILE *f, uint32_t *v) { return fread(v, 4, 1, f) == 1 ? 0 : -1; }
static int gguf_skip_str(FILE *f) { uint64_t n = 0; if (gguf_read_u64(f, &n)) return -1; return fseeko(f, (off_t)n, SEEK_CUR); }
static int gguf_skip_val(FILE *f, uint32_t vt) {
    static const int sz[13] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
    if (vt == 8) return gguf_skip_str(f);
    if (vt == 9) {
        uint32_t et = 0; uint64_t cnt = 0;
        if (gguf_read_u32(f, &et) || gguf_read_u64(f, &cnt)) return -1;
        if (et < 13 && sz[et] > 0) return fseeko(f, (off_t)(cnt * (uint64_t)sz[et]), SEEK_CUR);
        for (uint64_t i = 0; i < cnt; i++) if (gguf_skip_val(f, et)) return -1;
        return 0;
    }
    return (vt < 13 && sz[vt] > 0) ? fseeko(f, sz[vt], SEEK_CUR) : -1;
}

struct gguf_tinfo { char name[128]; uint64_t dims[4]; uint32_t nd, tt; uint64_t off; };
static int gguf_find_tensors(const char *path, struct gguf_tinfo *want, int nwant, uint64_t *data_off_out) {
    FILE *f = fopen(path, "rb"); if (!f) return -1;
    char magic[4]; uint32_t ver = 0; uint64_t nt = 0, nkv = 0;
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "GGUF", 4) != 0) { fclose(f); return -1; }
    if (gguf_read_u32(f, &ver) || gguf_read_u64(f, &nt) || gguf_read_u64(f, &nkv)) { fclose(f); return -1; }
    uint64_t align = 32;
    for (uint64_t i = 0; i < nkv; i++) {
        uint64_t klen = 0; if (gguf_read_u64(f, &klen)) { fclose(f); return -1; }
        char key[256] = {0};
        if (klen < sizeof(key)) { if (fread(key, 1, klen, f) != klen) { fclose(f); return -1; } }
        else { if (fseeko(f, (off_t)klen, SEEK_CUR)) { fclose(f); return -1; } }
        uint32_t vt = 0; if (gguf_read_u32(f, &vt)) { fclose(f); return -1; }
        if (strcmp(key, "general.alignment") == 0 && vt == 4) { uint32_t a32 = 0; if (gguf_read_u32(f, &a32)) { fclose(f); return -1; } align = a32; }
        else if (gguf_skip_val(f, vt)) { fclose(f); return -1; }
    }
    int found = 0;
    for (uint64_t i = 0; i < nt; i++) {
        uint64_t nlen = 0; if (gguf_read_u64(f, &nlen)) { fclose(f); return -1; }
        char tname[256] = {0};
        if (nlen < sizeof(tname)) { if (fread(tname, 1, nlen, f) != nlen) { fclose(f); return -1; } }
        else { if (fseeko(f, (off_t)nlen, SEEK_CUR)) { fclose(f); return -1; } }
        uint32_t nd = 0, tt = 0; uint64_t dims[4] = {0}, off = 0;
        if (gguf_read_u32(f, &nd)) { fclose(f); return -1; }
        for (uint32_t d = 0; d < nd; d++) { uint64_t dv = 0; if (gguf_read_u64(f, &dv)) { fclose(f); return -1; } if (d < 4) dims[d] = dv; }
        if (gguf_read_u32(f, &tt) || gguf_read_u64(f, &off)) { fclose(f); return -1; }
        for (int w = 0; w < nwant; w++) if (strcmp(tname, want[w].name) == 0) {
            want[w].nd = nd; want[w].tt = tt; want[w].off = off; memcpy(want[w].dims, dims, sizeof dims); found++;
        }
    }
    off_t pos = ftello(f); *data_off_out = (((uint64_t)pos + align - 1ull) / align) * align;
    fclose(f); return (found == nwant) ? 0 : -1;
}

static void oracle_q5_0(const uint8_t *raw, const double *x, double *y, uint32_t R, uint32_t K) {
    uint32_t nb = K / 32u;
    for (uint32_t r = 0; r < R; r++) {
        const uint8_t *rp = raw + (uint64_t)r * nb * 22ull; double acc = 0.0;
        for (uint32_t b = 0; b < nb; b++) {
            const uint8_t *blk = rp + (uint64_t)b * 22ull;
            double d = (double)fp16_to_f32((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
            uint32_t qh = (uint32_t)blk[2] | ((uint32_t)blk[3] << 8) | ((uint32_t)blk[4] << 16) | ((uint32_t)blk[5] << 24);
            const uint8_t *qs = blk + 6;
            for (int j = 0; j < 16; j++) {
                int q0 = (int)((qs[j] & 0x0Fu) | (((qh >> j) & 1u) << 4)) - 16;
                int q1 = (int)((qs[j] >> 4)    | (((qh >> (j + 16)) & 1u) << 4)) - 16;
                acc += d * (double)q0 * x[b * 32u + j] + d * (double)q1 * x[b * 32u + j + 16];
            }
        }
        y[r] = acc;
    }
}
static void oracle_q6_k(const uint8_t *raw, const double *x, double *y, uint32_t R, uint32_t K) {
    uint32_t nb = K / 256u;
    for (uint32_t r = 0; r < R; r++) {
        const uint8_t *rp = raw + (uint64_t)r * nb * 210ull; double acc = 0.0;
        for (uint32_t b = 0; b < nb; b++) {
            const uint8_t *blk = rp + (uint64_t)b * 210ull, *ql = blk, *qh = blk + 128;
            const int8_t *sc = (const int8_t *)(blk + 192);
            double d = (double)fp16_to_f32((uint16_t)blk[208] | ((uint16_t)blk[209] << 8));
            for (int n = 0; n < 2; n++) {
                const uint8_t *qlp = ql + n * 64, *qhp = qh + n * 32; const int8_t *scp = sc + n * 8;
                const double *xp = x + b * 256u + n * 128u;
                for (int l = 0; l < 32; l++) {
                    int is = l / 16;
                    int q1 = (int)((qlp[l] & 0xFu) | (((qhp[l] >> 0) & 3u) << 4)) - 32;
                    int q2 = (int)((qlp[l + 32] & 0xFu) | (((qhp[l] >> 2) & 3u) << 4)) - 32;
                    int q3 = (int)((qlp[l] >> 4) | (((qhp[l] >> 4) & 3u) << 4)) - 32;
                    int q4 = (int)((qlp[l + 32] >> 4) | (((qhp[l] >> 6) & 3u) << 4)) - 32;
                    acc += d * (double)scp[is + 0] * (double)q1 * xp[l + 0]
                         + d * (double)scp[is + 2] * (double)q2 * xp[l + 32]
                         + d * (double)scp[is + 4] * (double)q3 * xp[l + 64]
                         + d * (double)scp[is + 6] * (double)q4 * xp[l + 96];
                }
            }
        }
        y[r] = acc;
    }
}
static void oracle_q8_0(const uint8_t *raw, const double *x, double *y, uint32_t R, uint32_t K) {
    uint32_t nb = K / 32u;
    for (uint32_t r = 0; r < R; r++) {
        const uint8_t *rp = raw + (uint64_t)r * nb * 34ull; double acc = 0.0;
        for (uint32_t b = 0; b < nb; b++) {
            const uint8_t *blk = rp + (uint64_t)b * 34ull;
            double d = (double)fp16_to_f32((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
            const int8_t *qs = (const int8_t *)(blk + 2);
            for (int j = 0; j < 32; j++) acc += d * (double)qs[j] * x[b * 32u + j];
        }
        y[r] = acc;
    }
}

struct layer_raw { uint8_t *qkvz, *ba, *ssm_out; float *conv1d, dt_bias[32], ssm_a[32], ssm_norm[128]; };
struct oracle_state { double ring[3 * 8192]; double S[32 * 128 * 128]; };
static double sig_f64(double x) { return 1.0 / (1.0 + exp(-x)); }
static double sp_f64(double x) { return (x > 20.0) ? x : log1p(exp(x)); }

static void oracle_gdn_step(const struct layer_raw *lr, struct oracle_state *st, const float *x_f32, double *y_out) {
    double xd[2048], qkvz[12288], ba[64], conv_out[8192], step_out[4096], gated[4096], beta[32], g[32];
    for (int i = 0; i < 2048; i++) xd[i] = (double)x_f32[i];
    oracle_q5_0(lr->qkvz, xd, qkvz, 12288, 2048);
    oracle_q8_0(lr->ba, xd, ba, 64, 2048);
    for (int h = 0; h < 32; h++) { beta[h] = sig_f64(ba[h]); g[h] = sp_f64(ba[32 + h] + (double)lr->dt_bias[h]) * (double)lr->ssm_a[h]; }
    for (int c = 0; c < 8192; c++) {
        double w0 = st->ring[c], w1 = st->ring[8192 + c], w2 = st->ring[16384 + c], w3 = qkvz[c];
        double acc = w0 * lr->conv1d[c] + w1 * lr->conv1d[8192 + c] + w2 * lr->conv1d[16384 + c] + w3 * lr->conv1d[24576 + c];
        conv_out[c] = acc * sig_f64(acc);
        st->ring[c] = w1; st->ring[8192 + c] = w2; st->ring[16384 + c] = w3;
    }
    for (int h = 0; h < 16; h++) {
        double sq = 0, sk = 0;
        for (int i = 0; i < 128; i++) { sq += conv_out[h*128+i]*conv_out[h*128+i]; sk += conv_out[2048+h*128+i]*conv_out[2048+h*128+i]; }
        double iq = 1.0/sqrt(sq+1e-6), ik = 1.0/sqrt(sk+1e-6);
        for (int i = 0; i < 128; i++) { conv_out[h*128+i] *= iq; conv_out[2048+h*128+i] *= ik; }
    }
    const double scale = 1.0 / sqrt(128.0);
    for (int h = 0; h < 32; h++) {
        int qkh = h % 16; double dec = exp(g[h]), bh = beta[h];
        const double *qh = conv_out + qkh*128, *kh = conv_out + 2048 + qkh*128, *vh = conv_out + 4096 + h*128;
        for (int j = 0; j < 128; j++) {
            double *row = st->S + (size_t)h*16384 + j*128, dk = 0, dq = 0;
            for (int i = 0; i < 128; i++) { row[i] *= dec; dk += row[i]*kh[i]; }
            double delta = (vh[j] - dk) * bh;
            for (int i = 0; i < 128; i++) { row[i] += delta*kh[i]; dq += row[i]*qh[i]; }
            step_out[h*128 + j] = dq * scale;
        }
    }
    for (int h = 0; h < 32; h++) {
        double ss = 0; for (int i = 0; i < 128; i++) ss += step_out[h*128+i]*step_out[h*128+i];
        double inv = 1.0/sqrt(ss/128.0 + 1e-6);
        for (int i = 0; i < 128; i++) gated[h*128+i] = step_out[h*128+i] * inv * (double)lr->ssm_norm[i] * sig_f64(qkvz[8192+h*128+i]);
    }
    oracle_q6_k(lr->ssm_out, gated, y_out, 2048, 4096);
}

struct metrics { double cos, rel_err; };
static struct metrics cmp_f32_f64(const float *got, const double *ref, uint64_t n) {
    double dot = 0, ng = 0, nr = 0, err2 = 0;
    for (uint64_t i = 0; i < n; i++) { double a = got[i], b = ref[i], d = a - b; dot += a*b; ng += a*a; nr += b*b; err2 += d*d; }
    return (struct metrics){ (ng>0&&nr>0) ? dot/(sqrt(ng)*sqrt(nr)) : 0, nr>0 ? sqrt(err2/nr) : sqrt(err2) };
}

static uint64_t prng_s = 0x55AA33CC99661122ull;
static float randf(float lo, float hi) {
    prng_s = prng_s * 6364136223846793005ull + 1442695040888963407ull;
    return (float)(lo + (hi - lo) * ((double)(prng_s >> 11) * (1.0 / 9007199254740992.0)));
}
static uint64_t tiled_extent(uint32_t mode, uint32_t R, uint32_t K, uint32_t nth) {
    uint64_t tb = (mode == 650) ? 704ull : 896ull;
    return (uint64_t)nth * (((R / nth) + 31ull) / 32ull) * (uint64_t)(K / 32u) * tb;
}
static int submit_sync(dspqueue_t q, const struct sc3_req *req, struct sc3_rsp *rsp) {
    uint32_t flags = 0, nb = 0, mlen = 0;
    if (dspqueue_write(q, 0, 0, NULL, sizeof(*req), (const uint8_t *)req, 2000000u)) return -1;
    if (dspqueue_read(q, &flags, 0, &nb, NULL, sizeof(*rsp), &mlen, (uint8_t *)rsp, 20000000u) || mlen != sizeof(*rsp)) return -1;
    return 0;
}

struct gdn_session {
    remote_handle64 h; dspqueue_t q;
    uint8_t *w0, *w1, *w2, *sb;
    int fd_w0, fd_w1, fd_w2, fd_sb;
    uint64_t w0_sz, w1_sz, st_sz, s_sz;
    uint32_t seq;
};

static int open_sess(struct gdn_session *gs, const char *so_path, const struct layer_raw *lr) {
    memset(gs, 0, sizeof *gs);
    const uint32_t nth = SC3_NTH;
    uint64_t ext_650 = tiled_extent(650, 12288, 2048, nth);
    uint64_t ext_736 = tiled_extent(736, 2048, 4096, nth);
    uint64_t ext_510 = 64ull * (2048ull / 32ull) * 34ull;
    uint64_t ext_conv = 131072ull;
    gs->w0_sz = 262144ull;
    gs->w1_sz = align4k(align128(ext_650) + align128(ext_736) + align128(ext_510) + align128(ext_conv) + 4096ull);
    gs->st_sz = align4k(2195456ull);
    gs->s_sz  = SC3_S_TOTAL_BYTES;

    gs->w0 = (uint8_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)gs->w0_sz);
    gs->w1 = (uint8_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)gs->w1_sz);
    gs->w2 = (uint8_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)gs->st_sz);
    gs->sb = (uint8_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)gs->s_sz);
    if (!gs->w0 || !gs->w1 || !gs->w2 || !gs->sb) return -1;
    memset(gs->w0, 0, gs->w0_sz); memset(gs->w1, 0, gs->w1_sz); memset(gs->w2, 0, gs->st_sz); memset(gs->sb, 0, gs->s_sz);

    struct sc3_header *hdr = (struct sc3_header *)gs->w0;
    hdr->magic = SC3_MAGIC_ARENA; hdr->version = SC3_VERSION_MA;
    hdr->header_bytes = (uint32_t)sizeof(struct sc3_header); hdr->nth = nth;
    hdr->d_model = SC3_D_MODEL; hdr->n_layer = SC3_N_LAYER; hdr->n_head = SC3_N_HEAD;
    hdr->n_kv_head = SC3_N_KV_HEAD; hdr->head_dim = SC3_HEAD_DIM; hdr->ffn_dim = SC3_FFN_DIM;
    hdr->vocab = SC3_VOCAB; hdr->seq_max = SC3_SEQ_MAX; hdr->eps_bits = SC3_EPS_BITS;
    hdr->theta_bits = SC3_THETA_BITS; hdr->kv_blocks = SC3_KV_NBLOCKS;
    hdr->kv_layout = SC3_KV_LAYOUT_STAGED; hdr->kv_type = SC3_KV_TYPE_ACTIVE; hdr->cache_mode = 0u;
    hdr->n_desc = 3u; hdr->w_size = (uint32_t)gs->w0_sz; hdr->s_size = (uint32_t)gs->s_sz;
    hdr->kv_table_off = SC3_S_KV_TABLE_OFF; hdr->kv_k_off = SC3_S_KV_K_OFF; hdr->kv_v_off = SC3_S_KV_V_OFF;
    hdr->stage_off = SC3_S_STAGE_OFF; hdr->x_off = SC3_S_X_OFF; hdr->stage_emb_off = SC3_S_STAGE_EMB_OFF;
    hdr->xfin_off = SC3_S_XFIN_OFF; hdr->logits_off = SC3_S_LOGITS_OFF; hdr->zero_off = SC3_S_ZERO_OFF;
    hdr->trig_off = SC3_S_TRIG_OFF; hdr->rowcache_off = SC3_S_ROWCACHE_OFF; hdr->rowcache_ids_off = SC3_S_ROWCACHE_IDS_OFF;
    hdr->raw_act_f32_off = SC3_S_RAW_ACT_F32_OFF; hdr->raw_act_off = SC3_S_RAW_ACT_OFF;
    hdr->raw_out_off = SC3_S_RAW_OUT_OFF; hdr->raw_resid_off = SC3_S_RAW_RESID_OFF;

    struct sc3_kv_block *kv = (struct sc3_kv_block *)(gs->sb + SC3_S_KV_TABLE_OFF);
    for (uint32_t i = 0; i < SC3_KV_NBLOCKS; i++) {
        kv[i].layer = i / (SC3_N_KV_HEAD * SC3_KV_BLOCKS_PER_HEAD);
        kv[i].kv_head = (i / SC3_KV_BLOCKS_PER_HEAD) % SC3_N_KV_HEAD;
        kv[i].pos_lo = (i % SC3_KV_BLOCKS_PER_HEAD) * SC3_KV_BLOCK_TOKENS;
        kv[i].type_k = SC3_KV_TYPE_ACTIVE; kv[i].type_v = SC3_KV_TYPE_ACTIVE;
        kv[i].k_plane_off = SC3_S_KV_K_OFF + i * SC3_KV_BLOCK_BYTES;
        kv[i].v_plane_off = SC3_S_KV_V_OFF + i * SC3_KV_BLOCK_BYTES;
    }
    uint32_t *rids = (uint32_t *)(gs->sb + SC3_S_ROWCACHE_IDS_OFF);
    for (uint32_t i = 0; i < SC3_ROWCACHE_SLOTS; i++) { rids[i] = 0xFFFFFFFFu; hdr->rowcache_ids_hdr[i] = 0xFFFFFFFFu; }

    hdr->ma_flags = 1u | SC3_MA_FLAG_PROBE | SC3_MA_FLAG_PROBE_S | SC3_MA_FLAG_GDN;
    hdr->ma_arena_table_off = (uint32_t)align128(sizeof(struct sc3_header));
    hdr->ma_n_weight_arenas = 3u; hdr->ma_n_arenas_total = 4u; hdr->ma_n_s_arenas = 1u;
    uint64_t tot_w = gs->w0_sz + gs->w1_sz + gs->st_sz;
    hdr->ma_total_lo = (uint32_t)tot_w; hdr->ma_total_hi = (uint32_t)(tot_w >> 32);

    struct sc3_arena *tab = (struct sc3_arena *)(gs->w0 + hdr->ma_arena_table_off);
    tab[0] = (struct sc3_arena){ .id = 0, .kind = SC3_ARENA_KIND_W_NORMAL,     .size = gs->w0_sz, .va = 0 };
    tab[1] = (struct sc3_arena){ .id = 1, .kind = SC3_ARENA_KIND_W_NORMAL,     .size = gs->w1_sz, .va = 0 };
    tab[2] = (struct sc3_arena){ .id = 2, .kind = SC3_ARENA_KIND_STATE_NORMAL, .size = gs->st_sz, .va = 0 };
    tab[3] = (struct sc3_arena){ .id = 3, .kind = SC3_ARENA_KIND_S_NORMAL,     .size = gs->s_sz,  .va = 0 };

    hdr->gdn_tab_off = (uint32_t)align128(hdr->ma_arena_table_off + 4u * sizeof(struct sc3_arena));
    hdr->gdn_n_layers = 1u;
    struct sc3_gdn_layer *gt = (struct sc3_gdn_layer *)(gs->w0 + hdr->gdn_tab_off);

    uint64_t off_650 = 0, off_736 = align128(ext_650), off_510 = align128(off_736 + ext_736), off_cnv = align128(off_510 + ext_510);
    sc3_write_blob_650(gs->w1 + off_650, lr->qkvz, 12288, 2048, nth);
    sc3_write_blob_670(gs->w1 + off_736, lr->ssm_out, 2048, 4096, nth);
    sc3_write_blob_510(gs->w1 + off_510, lr->ba, 64, 2048);
    memcpy(gs->w1 + off_cnv, lr->conv1d, ext_conv);

    memcpy(gs->w0 + 131072u, lr->dt_bias, 128);
    memcpy(gs->w0 + 131200u, lr->ssm_a, 128);
    memcpy(gs->w0 + 131328u, lr->ssm_norm, 512);

    hdr->desc[0] = (struct sc3_desc){ .blob_off = (uint32_t)off_650, .R = 12288, .K = 2048, .mode = 650u, .arena_id = 1u };
    hdr->desc[1] = (struct sc3_desc){ .blob_off = (uint32_t)off_510, .R = 64,    .K = 2048, .mode = 510u, .arena_id = 1u };
    hdr->desc[2] = (struct sc3_desc){ .blob_off = (uint32_t)off_736, .R = 2048,  .K = 4096, .mode = 736u, .arena_id = 1u };
    uint32_t eps_u32; float eps_f = 1e-6f; memcpy(&eps_u32, &eps_f, 4);
    gt[0] = (struct sc3_gdn_layer){
        .qkvz_desc = 0u, .ba_desc = 1u, .ssm_out_desc = 2u,
        .conv1d_arena = 1u, .conv1d_off = (uint32_t)off_cnv,
        .dt_bias_off = 131072u, .ssm_a_off = 131200u, .ssm_norm_off = 131328u,
        .state_arena = 2u, .ring_off = 0u, .state_off = 98304u,
        .eps_bits = eps_u32, .flags = 0u, .d_conv = 4u, .s_v = 128u, .reserved = 0u,
    };

    char uri[1024]; snprintf(uri, sizeof uri, "file:///%s?engine_iface_skel_handle_invoke&_modver=1.0&_dom=cdsp&_session=0", so_path);
    int oerr = engine_iface_open(uri, &gs->h);
    if (oerr) { fprintf(stderr, "open_sess: engine_iface_open err=%d\n", oerr); return -2; }
    struct remote_rpc_control_latency lat; memset(&lat, 0, sizeof lat); lat.enable = 1;
    (void)remote_handle64_control(gs->h, DSPRPC_CONTROL_LATENCY, (void *)&lat, sizeof lat);
    gs->fd_w0 = rpcmem_to_fd(gs->w0); gs->fd_w1 = rpcmem_to_fd(gs->w1); gs->fd_w2 = rpcmem_to_fd(gs->w2); gs->fd_sb = rpcmem_to_fd(gs->sb);
    if (fastrpc_mmap(CDSP_DOMAIN_ID, gs->fd_w0, gs->w0, 0, (size_t)gs->w0_sz, FASTRPC_MAP_FD_DELAYED) ||
        fastrpc_mmap(CDSP_DOMAIN_ID, gs->fd_w1, gs->w1, 0, (size_t)gs->w1_sz, FASTRPC_MAP_FD_DELAYED) ||
        fastrpc_mmap(CDSP_DOMAIN_ID, gs->fd_w2, gs->w2, 0, (size_t)gs->st_sz, FASTRPC_MAP_FD_DELAYED) ||
        fastrpc_mmap(CDSP_DOMAIN_ID, gs->fd_sb, gs->sb, 0, (size_t)gs->s_sz,  FASTRPC_MAP_FD_DELAYED)) {
        fprintf(stderr, "open_sess: fastrpc_mmap failed\n"); return -3;
    }
    if (dspqueue_create(CDSP_DOMAIN_ID, 0, 16384, 16384, NULL, NULL, NULL, &gs->q)) {
        fprintf(stderr, "open_sess: dspqueue_create failed\n"); return -4;
    }
    uint64_t qid = 0; dspqueue_export(gs->q, &qid);
    int32_t stage = -1; uint32_t imp=0, pwr=0, vrc=0, arc=0, wt=0, vsz=0; uint64 vb=0, wv=0, sv=0;
    int err = engine_iface_session_init_ma(gs->h, qid, nth,
        (uint32_t)gs->fd_w0, gs->w0_sz, (uint32_t)gs->fd_w1, gs->w1_sz, (uint32_t)gs->fd_w2, gs->st_sz,
        0,0,0,0,0,0,0,0,0,0, (uint32_t)gs->fd_sb, gs->s_sz,
        &stage, &imp, &pwr, &vrc, &arc, &wt, &vb, &vsz, &wv, &sv);
    if (err != 0 || stage != SC3_STAGE_OK) {
        fprintf(stderr, "open_sess: session_init_ma err=%d stage=%d imp=%u\n", err, stage, imp);
        return -5;
    }
    return 0;
}

static void close_sess(struct gdn_session *gs) {
    struct sc3_req req = {0}; struct sc3_rsp rsp = {0};
    req.magic = SC3_MAGIC_PKT; req.seq = gs->seq++; req.op = SC3_OP_QUIT;
    submit_sync(gs->q, &req, &rsp);
    int32_t sr=0; uint32_t cr=0, jr=0; uint64 pk=0;
    engine_iface_session_stop(gs->h, &sr, &cr, &jr, &pk);
    dspqueue_close(gs->q);
    fastrpc_munmap(CDSP_DOMAIN_ID, gs->fd_w0, gs->w0, (size_t)gs->w0_sz);
    fastrpc_munmap(CDSP_DOMAIN_ID, gs->fd_w1, gs->w1, (size_t)gs->w1_sz);
    fastrpc_munmap(CDSP_DOMAIN_ID, gs->fd_w2, gs->w2, (size_t)gs->st_sz);
    fastrpc_munmap(CDSP_DOMAIN_ID, gs->fd_sb, gs->sb, (size_t)gs->s_sz);
    engine_iface_close(gs->h);
    rpcmem_free(gs->w0); rpcmem_free(gs->w1); rpcmem_free(gs->w2); rpcmem_free(gs->sb);
}

static int load_blk0(const char *path, struct layer_raw *lr) {
    struct gguf_tinfo want[7] = {
        {.name = "blk.0.attn_qkv_gate.weight"}, {.name = "blk.0.ssm_beta_alpha.weight"}, {.name = "blk.0.ssm_conv1d.weight"},
        {.name = "blk.0.ssm_dt.bias"}, {.name = "blk.0.ssm_a"}, {.name = "blk.0.ssm_norm.weight"}, {.name = "blk.0.ssm_out.weight"},
    };
    uint64_t doff = 0; if (gguf_find_tensors(path, want, 7, &doff)) return -1;
    FILE *f = fopen(path, "rb"); if (!f) return -1;
    lr->qkvz = malloc(17301504); lr->ba = malloc(139264); lr->conv1d = malloc(131072); lr->ssm_out = malloc(6881280);
    float *cr = malloc(131072);
    fseeko(f, (off_t)(doff+want[0].off), SEEK_SET); if (fread(lr->qkvz,1,17301504,f)!=17301504) return -1;
    fseeko(f, (off_t)(doff+want[1].off), SEEK_SET); if (fread(lr->ba,1,139264,f)!=139264) return -1;
    fseeko(f, (off_t)(doff+want[2].off), SEEK_SET); if (fread(cr,1,131072,f)!=131072) return -1;
    fseeko(f, (off_t)(doff+want[3].off), SEEK_SET); if (fread(lr->dt_bias,1,128,f)!=128) return -1;
    fseeko(f, (off_t)(doff+want[4].off), SEEK_SET); if (fread(lr->ssm_a,1,128,f)!=128) return -1;
    fseeko(f, (off_t)(doff+want[5].off), SEEK_SET); if (fread(lr->ssm_norm,1,512,f)!=512) return -1;
    fseeko(f, (off_t)(doff+want[6].off), SEEK_SET); if (fread(lr->ssm_out,1,6881280,f)!=6881280) return -1;
    fclose(f);
    for (int c = 0; c < 8192; c++) for (int t = 0; t < 4; t++) lr->conv1d[t*8192+c] = cr[c*4+t];
    free(cr); return 0;
}

/* Optional third argument: directory for raw outputs (cross-build compare). */
static int dump_raw(const char *dir, const char *name, const void *p, size_t n) {
    char path[1024];
    if (!dir) return 0;
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    size_t w = fwrite(p, 1, n, f);
    return (fclose(f) == 0 && w == n) ? 0 : -1;
}

static double now_us(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec / 1e3;
}
static int cmp_dbl(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }

int main(int argc, char **argv) {
    const char *dump_dir = argc > 3 ? argv[3] : NULL;
    int dump_bad = 0;
    double us_dec[8];
    if (argc < 3) { fprintf(stderr, "usage: %s <libsc3session-v81.so> <shard6.gguf>\n", argv[0]); return 2; }
    const char *so_path = argv[1], *gguf_path = argv[2];
    struct remote_rpc_control_unsigned_module um = { .domain = CDSP_DOMAIN_ID, .enable = 1 };
    if (remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &um, sizeof um)) return 1;
    rpcmem_init();

    struct layer_raw lr; if (load_blk0(gguf_path, &lr)) { fprintf(stderr, "FAIL load blk.0\n"); return 1; }
    float (*xs)[2048] = malloc(256 * 2048 * sizeof(float));
    for (int t = 0; t < 256; t++) for (int i = 0; i < 2048; i++) xs[t][i] = randf(-0.5f, 0.5f);

    int all_pass = 1;
    struct gdn_session gs;
    const uint64_t tl_act_off = SC3_S_KV_K_OFF + 262144ull;
    const uint64_t tl_out_off = SC3_S_KV_K_OFF + 262144ull + 2097152ull;

    /* T1: Prefill-vs-Decode byte-equivalence (M=8) */
    float (*y_dec8)[2048] = malloc(8 * 2048 * sizeof(float));
    uint8_t *st_dec8 = malloc(2195456);
    if (open_sess(&gs, so_path, &lr)) return 1;
    for (int t = 0; t < 8; t++) {
        memcpy(gs.sb + SC3_S_RAW_ACT_F32_OFF, xs[t], 8192);
        struct sc3_req req = {0}; struct sc3_rsp rsp = {0};
        req.magic = SC3_MAGIC_PKT; req.seq = gs.seq++; req.op = SC3_OP_QWEN4_GDN_DECODE;
        submit_sync(gs.q, &req, &rsp);
        us_dec[t] = (double)rsp.dsp_ticks / 19.2;
        memcpy(y_dec8[t], gs.sb + SC3_S_RAW_OUT_OFF, 8192);
    }
    memcpy(st_dec8, gs.w2, 2195456);
    close_sess(&gs);
    dump_bad |= dump_raw(dump_dir, "y_dec8.f32", y_dec8, 8 * 8192) | dump_raw(dump_dir, "st_dec8.bin", st_dec8, 2195456);

    if (open_sess(&gs, so_path, &lr)) return 1;
    memcpy(gs.sb + tl_act_off, xs, 8 * 8192);
    struct sc3_req req = {0}; struct sc3_rsp rsp = {0};
    req.magic = SC3_MAGIC_PKT; req.seq = gs.seq++; req.op = SC3_OP_QWEN4_GDN_TOKENLOOP; req.pos = 8; req.flags = 0;
    submit_sync(gs.q, &req, &rsp);
    double us_m8 = (double)rsp.dsp_ticks / 19.2;
    int t1_y = (memcmp(y_dec8, gs.sb + tl_out_off, 8 * 8192) == 0);
    int t1_s = (memcmp(st_dec8, gs.w2, 2195456) == 0);
    int t1_ok = (rsp.status == SC3_ST_OK && t1_y && t1_s);
    printf("T1_DECODE_EQUIV_M8 y_byte_eq=%d state_ring_byte_eq=%d [%s]\n", t1_y, t1_s, t1_ok ? "PASS" : "FAIL");
    if (!t1_ok) all_pass = 0;
    close_sess(&gs);

    /* T2a: Split continuity 3+5 vs 8 */
    if (open_sess(&gs, so_path, &lr)) return 1;
    memcpy(gs.sb + tl_act_off, xs, 8 * 8192);
    memset(&req, 0, sizeof req); req.magic = SC3_MAGIC_PKT; req.seq = gs.seq++; req.op = SC3_OP_QWEN4_GDN_TOKENLOOP; req.pos = 3; req.flags = 0;
    submit_sync(gs.q, &req, &rsp);
    memset(&req, 0, sizeof req); req.magic = SC3_MAGIC_PKT; req.seq = gs.seq++; req.op = SC3_OP_QWEN4_GDN_TOKENLOOP; req.pos = 5; req.flags = 3;
    submit_sync(gs.q, &req, &rsp);
    int t2a = (memcmp(y_dec8, gs.sb + tl_out_off, 8 * 8192) == 0 && memcmp(st_dec8, gs.w2, 2195456) == 0);
    close_sess(&gs);

    /* T2b & T4: M=32 uninterrupted vs 16+16 split AND FP64 oracle */
    float (*y_m32)[2048] = malloc(32 * 2048 * sizeof(float));
    uint8_t *st_m32 = malloc(2195456);
    if (open_sess(&gs, so_path, &lr)) return 1;
    memcpy(gs.sb + tl_act_off, xs, 32 * 8192);
    memset(&req, 0, sizeof req); req.magic = SC3_MAGIC_PKT; req.seq = gs.seq++; req.op = SC3_OP_QWEN4_GDN_TOKENLOOP; req.pos = 32; req.flags = 0;
    submit_sync(gs.q, &req, &rsp);
    double us_m32 = (double)rsp.dsp_ticks / 19.2;
    memcpy(y_m32, gs.sb + tl_out_off, 32 * 8192);
    memcpy(st_m32, gs.w2, 2195456);
    close_sess(&gs);

    if (open_sess(&gs, so_path, &lr)) return 1;
    memcpy(gs.sb + tl_act_off, xs, 32 * 8192);
    memset(&req, 0, sizeof req); req.magic = SC3_MAGIC_PKT; req.seq = gs.seq++; req.op = SC3_OP_QWEN4_GDN_TOKENLOOP; req.pos = 16; req.flags = 0;
    submit_sync(gs.q, &req, &rsp);
    memset(&req, 0, sizeof req); req.magic = SC3_MAGIC_PKT; req.seq = gs.seq++; req.op = SC3_OP_QWEN4_GDN_TOKENLOOP; req.pos = 16; req.flags = 16;
    submit_sync(gs.q, &req, &rsp);
    int t2b = (memcmp(y_m32, gs.sb + tl_out_off, 32 * 8192) == 0 && memcmp(st_m32, gs.w2, 2195456) == 0);
    close_sess(&gs);
    printf("T2_SPLIT_CONTINUITY split_3_5=%d split_16_16=%d [%s]\n", t2a, t2b, (t2a && t2b) ? "PASS" : "FAIL");
    if (!(t2a && t2b)) all_pass = 0;

    /* T3: Cross-PD split (M=32 PD1 -> snapshot -> fresh PD2 M=32 vs M=64 uninterrupted) */
    float (*y_m64)[2048] = malloc(64 * 2048 * sizeof(float));
    uint8_t *st_m64 = malloc(2195456);
    if (open_sess(&gs, so_path, &lr)) return 1;
    memcpy(gs.sb + tl_act_off, xs, 64 * 8192);
    memset(&req, 0, sizeof req); req.magic = SC3_MAGIC_PKT; req.seq = gs.seq++; req.op = SC3_OP_QWEN4_GDN_TOKENLOOP; req.pos = 64; req.flags = 0;
    submit_sync(gs.q, &req, &rsp);
    memcpy(y_m64, gs.sb + tl_out_off, 64 * 8192);
    memcpy(st_m64, gs.w2, 2195456);
    close_sess(&gs);

    if (open_sess(&gs, so_path, &lr)) return 1;
    memcpy(gs.w2, st_m32, 2195456); /* restore snapshot from M=32 PD1 */
    memcpy(gs.sb + tl_act_off + 32 * 8192, xs[32], 32 * 8192);
    memset(&req, 0, sizeof req); req.magic = SC3_MAGIC_PKT; req.seq = gs.seq++; req.op = SC3_OP_QWEN4_GDN_TOKENLOOP; req.pos = 32; req.flags = 32;
    submit_sync(gs.q, &req, &rsp);
    int t3_y = (memcmp(y_m64[32], gs.sb + tl_out_off + 32 * 8192, 32 * 8192) == 0);
    int t3_s = (memcmp(st_m64, gs.w2, 2195456) == 0);
    printf("T3_CROSS_PD_SPLIT_32_32 y_byte_eq=%d state_ring_byte_eq=%d [%s]\n", t3_y, t3_s, (t3_y && t3_s) ? "PASS" : "FAIL");
    if (!(t3_y && t3_s)) all_pass = 0;
    close_sess(&gs);

    /* T7: the host overwrites state and ring between packets of one live session.
     * Each round first runs other tokens, so the DSP has just used the old state. */
    int t7_dec = 1, t7_tl = 1;
    uint8_t *st_t7 = malloc(2195456);
    if (open_sess(&gs, so_path, &lr)) return 1;
    for (int round = 0; round < 3; round++) {
        for (int t = 0; t < 3; t++) {
            memcpy(gs.sb + SC3_S_RAW_ACT_F32_OFF, xs[100 + 3 * round + t], 8192);
            memset(&req, 0, sizeof req); req.magic = SC3_MAGIC_PKT; req.seq = gs.seq++; req.op = SC3_OP_QWEN4_GDN_DECODE;
            if (submit_sync(gs.q, &req, &rsp) || rsp.status != SC3_ST_OK) t7_dec = 0;
        }
        memcpy(gs.w2, st_m32, 2195456);
        for (int t = 0; t < 8; t++) {
            memcpy(gs.sb + SC3_S_RAW_ACT_F32_OFF, xs[32 + t], 8192);
            memset(&req, 0, sizeof req); req.magic = SC3_MAGIC_PKT; req.seq = gs.seq++; req.op = SC3_OP_QWEN4_GDN_DECODE;
            if (submit_sync(gs.q, &req, &rsp) || rsp.status != SC3_ST_OK) t7_dec = 0;
            if (memcmp(y_m64[32 + t], gs.sb + SC3_S_RAW_OUT_OFF, 8192)) t7_dec = 0;
        }
        if (round == 0) memcpy(st_t7, gs.w2, 2195456);
        else if (memcmp(st_t7, gs.w2, 2195456)) t7_dec = 0;
        memcpy(gs.w2, st_m32, 2195456);
        memcpy(gs.sb + tl_act_off + 32 * 8192, xs[32], 32 * 8192);
        memset(&req, 0, sizeof req); req.magic = SC3_MAGIC_PKT; req.seq = gs.seq++; req.op = SC3_OP_QWEN4_GDN_TOKENLOOP; req.pos = 32; req.flags = 32;
        if (submit_sync(gs.q, &req, &rsp) || rsp.status != SC3_ST_OK) t7_tl = 0;
        if (memcmp(y_m64[32], gs.sb + tl_out_off + 32 * 8192, 32 * 8192) || memcmp(st_m64, gs.w2, 2195456)) t7_tl = 0;
    }
    printf("T7_HOST_OVERWRITE_SAME_SESSION decode=%d tokenloop=%d [%s]\n", t7_dec, t7_tl, (t7_dec && t7_tl) ? "PASS" : "FAIL");
    if (!(t7_dec && t7_tl)) all_pass = 0;
    dump_bad |= dump_raw(dump_dir, "st_t7.bin", st_t7, 2195456);
    free(st_t7);

    /* T8: single-token packets, DSP timer against host wall clock */
    double t8_dsp[65], t8_host[65];
    for (int t = 0; t < 65; t++) {
        memcpy(gs.sb + SC3_S_RAW_ACT_F32_OFF, xs[t], 8192);
        memset(&req, 0, sizeof req); req.magic = SC3_MAGIC_PKT; req.seq = gs.seq++; req.op = SC3_OP_QWEN4_GDN_DECODE;
        double h0 = now_us();
        if (submit_sync(gs.q, &req, &rsp) || rsp.status != SC3_ST_OK) { all_pass = 0; printf("T8_PACKET t=%d status=%d [FAIL]\n", t, (int)rsp.status); }
        t8_host[t] = now_us() - h0; t8_dsp[t] = (double)rsp.dsp_ticks / 19.2;
    }
    close_sess(&gs);
    qsort(t8_dsp, 65, sizeof(double), cmp_dbl); qsort(t8_host, 65, sizeof(double), cmp_dbl);
    printf("T8_DECODE_TIMING n=65 dsp_med=%.1f dsp_min=%.1f dsp_max=%.1f host_med=%.1f host_min=%.1f host_max=%.1f us\n",
           t8_dsp[32], t8_dsp[0], t8_dsp[64], t8_host[32], t8_host[0], t8_host[64]);

    /* T4: FP64 iterated oracle (M=32) */
    struct oracle_state *ost = calloc(1, sizeof *ost);
    double y_ref[2048], min_ycos = 1.0, max_yrel = 0.0;
    for (int t = 0; t < 32; t++) {
        oracle_gdn_step(&lr, ost, xs[t], y_ref);
        struct metrics my = cmp_f32_f64(y_m32[t], y_ref, 2048);
        if (my.cos < min_ycos) min_ycos = my.cos;
        if (my.rel_err > max_yrel) max_yrel = my.rel_err;
    }
    struct metrics ms32 = cmp_f32_f64((const float *)(st_m32 + 98304), ost->S, 32 * 128 * 128);
    int t4_ok = (min_ycos >= 0.9997 && max_yrel < 2.5e-2 && ms32.cos >= 0.9999 && ms32.rel_err < 1e-2);
    printf("T4_FP64_ORACLE_M32 min_y_cos=%.7f max_y_rel=%.3e st_cos=%.7f st_rel=%.3e [%s]\n",
           min_ycos, max_yrel, ms32.cos, ms32.rel_err, t4_ok ? "PASS" : "FAIL");
    if (!t4_ok) all_pass = 0;

    /* T5: Timing (M=256) + T6: Negatives (5/5) */
    if (open_sess(&gs, so_path, &lr)) return 1;
    memcpy(gs.sb + tl_act_off, xs, 256 * 8192);
    memset(&req, 0, sizeof req); req.magic = SC3_MAGIC_PKT; req.seq = gs.seq++; req.op = SC3_OP_QWEN4_GDN_TOKENLOOP; req.pos = 256; req.flags = 0;
    submit_sync(gs.q, &req, &rsp);
    double us_m256 = (double)rsp.dsp_ticks / 19.2;
    dump_bad |= dump_raw(dump_dir, "y_m256.f32", gs.sb + tl_out_off, 256 * 8192) | dump_raw(dump_dir, "st_m256.bin", gs.w2, 2195456);
    if (rsp.status != SC3_ST_OK || dump_bad) { printf("M256_STATUS_OR_DUMP status=%d dump_bad=%d [FAIL]\n", (int)rsp.status, dump_bad); all_pass = 0; }
    printf("T5_TIMING (token-loop, not HMX):\n");
    printf("  M=  8: %.2f us/tok (%.2f ms/1L, %.1f ms/30L)\n", us_m8/8.0, us_m8/1e3, us_m8*30.0/1e3);
    printf("  M= 32: %.2f us/tok (%.2f ms/1L, %.1f ms/30L)\n", us_m32/32.0, us_m32/1e3, us_m32*30.0/1e3);
    printf("  M=256: %.2f us/tok (%.2f ms/1L, %.1f ms/30L)\n", us_m256/256.0, us_m256/1e3, us_m256*30.0/1e3);

    printf("  decode packets (dsp ticks):");
    for (int t = 0; t < 8; t++) printf(" %.1f", us_dec[t]);
    printf(" us\n");

    int n1, n2, n3, n4, n5;
    memset(&req,0,sizeof req); req.magic=SC3_MAGIC_PKT; req.seq=gs.seq++; req.op=SC3_OP_QWEN4_GDN_TOKENLOOP; req.pos=0; req.flags=0; submit_sync(gs.q,&req,&rsp); n1=(rsp.status==SC3_ST_BAD_ARG);
    memset(&req,0,sizeof req); req.magic=SC3_MAGIC_PKT; req.seq=gs.seq++; req.op=SC3_OP_QWEN4_GDN_TOKENLOOP; req.pos=257; req.flags=0; submit_sync(gs.q,&req,&rsp); n2=(rsp.status==SC3_ST_BAD_ARG);
    memset(&req,0,sizeof req); req.magic=SC3_MAGIC_PKT; req.seq=gs.seq++; req.op=SC3_OP_QWEN4_GDN_TOKENLOOP; req.pos=10; req.flags=250; submit_sync(gs.q,&req,&rsp); n3=(rsp.status==SC3_ST_BAD_ARG);
    memset(&req,0,sizeof req); req.magic=SC3_MAGIC_PKT; req.seq=gs.seq++; req.op=SC3_OP_QWEN4_GDN_TOKENLOOP; req.token=1; req.pos=8; req.flags=0; submit_sync(gs.q,&req,&rsp); n4=(rsp.status==SC3_ST_BAD_ARG);
    float *act3 = (float *)(gs.sb + tl_act_off + 3 * 8192); act3[5] = NAN;
    memset(&req,0,sizeof req); req.magic=SC3_MAGIC_PKT; req.seq=gs.seq++; req.op=SC3_OP_QWEN4_GDN_TOKENLOOP; req.pos=8; req.flags=0; submit_sync(gs.q,&req,&rsp); n5=(rsp.status==SC3_ST_GEMV_BAD && rsp.aux==55u);
    int t6_ok = (n1 && n2 && n3 && n4 && n5);
    printf("T6_NEGATIVES m0=%d m257=%d pos_oob=%d layer_oob=%d nan3=%d [%s]\n", n1, n2, n3, n4, n5, t6_ok ? "PASS" : "FAIL");
    if (!t6_ok) all_pass = 0;
    close_sess(&gs);

    free(xs); free(y_dec8); free(st_dec8); free(y_m32); free(st_m32); free(y_m64); free(st_m64); free(ost);
    free(lr.qkvz); free(lr.ba); free(lr.conv1d); free(lr.ssm_out);
    printf("\nQ3_3_TOKENLOOP_OVERALL=%s\n", all_pass ? "PASS" : "FAIL");
    return all_pass ? 0 : 1;
}
