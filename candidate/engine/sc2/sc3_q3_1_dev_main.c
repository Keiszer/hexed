#define _GNU_SOURCE
#include <stdio.h>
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

/* Q3-1 dev verification suite (Contract §4, §7.2):
 *   0. kind=3 explicit zero-init check (poison -> init -> FNV all-zero)
 *   1. Gate-prep unit oracle (softplus [-30,+30] incl. >20 exact + sigmoid)
 *   2. Gated RMSNorm sigmoid-vs-SiLU separating z-pattern (z < 0)
 *   3. Full 11-op decode block oracle on real blk.0 weights (64-step drift curve)
 *   4. Cross-token split-run continuity (0..63 unint vs 0..31 -> snapshot -> fresh PD -> 32..63: 100% BYTE-EQUAL)
 *   5. Cross-layer interleaved (blk.0 + blk.1 real weights, 8 tokens each, zero aliasing)
 *   6. Negatives (init-time: KDA, separate-form, d_conv!=4, s_v!=128, eps==0, state OOB, norm outside arena0;
 *                 runtime: layer OOB, NaN input, positive ssm_a) */

static inline uint64_t align128(uint64_t x) { return (x + 127ull) & ~127ull; }
static inline uint64_t align4k(uint64_t x)  { return (x + 4095ull) & ~4095ull; }

static float fp16_to_f32(uint16_t h) {
    uint32_t s = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t f;
    if (e == 0) {
        if (m == 0) f = s;
        else { e = 1; while ((m & 0x0400u) == 0) { m <<= 1; e--; } m &= 0x03FFu; f = s | ((e + 112u) << 23) | (m << 13); }
    } else if (e == 31u) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + 112u) << 23) | (m << 13);
    }
    float out; memcpy(&out, &f, sizeof out); return out;
}

static uint64_t fnv1a_64(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < len; i++) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

/* Minimal GGUF v3 tensor locator */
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
    if (vt < 13 && sz[vt] > 0) return fseeko(f, sz[vt], SEEK_CUR);
    return -1;
}

struct gguf_tinfo { char name[128]; uint64_t dims[4]; uint32_t nd, tt; uint64_t off; };

static int gguf_find_tensors(const char *path, struct gguf_tinfo *want, int nwant, uint64_t *data_off_out) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror("fopen gguf"); return -1; }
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
        if (strcmp(key, "general.alignment") == 0 && vt == 4) {
            uint32_t a32 = 0; if (gguf_read_u32(f, &a32)) { fclose(f); return -1; }
            align = a32;
        } else {
            if (gguf_skip_val(f, vt)) { fclose(f); return -1; }
        }
    }
    int found = 0;
    for (uint64_t i = 0; i < nt; i++) {
        uint64_t nlen = 0; if (gguf_read_u64(f, &nlen)) { fclose(f); return -1; }
        char tname[256] = {0};
        if (nlen < sizeof(tname)) { if (fread(tname, 1, nlen, f) != nlen) { fclose(f); return -1; } }
        else { if (fseeko(f, (off_t)nlen, SEEK_CUR)) { fclose(f); return -1; } }
        uint32_t nd = 0, tt = 0; uint64_t dims[4] = {0}, off = 0;
        if (gguf_read_u32(f, &nd)) { fclose(f); return -1; }
        for (uint32_t d = 0; d < nd; d++) {
            uint64_t dv = 0; if (gguf_read_u64(f, &dv)) { fclose(f); return -1; }
            if (d < 4) dims[d] = dv;
        }
        if (gguf_read_u32(f, &tt) || gguf_read_u64(f, &off)) { fclose(f); return -1; }
        for (int w = 0; w < nwant; w++) {
            if (strcmp(tname, want[w].name) == 0) {
                want[w].nd = nd; want[w].tt = tt; want[w].off = off;
                memcpy(want[w].dims, dims, sizeof dims);
                found++;
            }
        }
    }
    off_t pos = ftello(f);
    *data_off_out = (((uint64_t)pos + align - 1ull) / align) * align;
    fclose(f);
    return (found == nwant) ? 0 : -1;
}

/* Independent CPU fp64 oracles */
static void oracle_q5_0(const uint8_t *raw, const double *x, double *y, uint32_t R, uint32_t K) {
    uint32_t nb = K / 32u;
    for (uint32_t r = 0; r < R; r++) {
        const uint8_t *rp = raw + (uint64_t)r * nb * 22ull;
        double acc = 0.0;
        for (uint32_t b = 0; b < nb; b++) {
            const uint8_t *blk = rp + (uint64_t)b * 22ull;
            uint16_t d16 = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
            double d = (double)fp16_to_f32(d16);
            uint32_t qh = (uint32_t)blk[2] | ((uint32_t)blk[3] << 8) | ((uint32_t)blk[4] << 16) | ((uint32_t)blk[5] << 24);
            const uint8_t *qs = blk + 6;
            for (int j = 0; j < 16; j++) {
                int q0 = (int)((qs[j] & 0x0Fu) | (((qh >> j) & 1u) << 4)) - 16;
                int q1 = (int)((qs[j] >> 4)    | (((qh >> (j + 16)) & 1u) << 4)) - 16;
                acc += d * (double)q0 * x[b * 32u + j];
                acc += d * (double)q1 * x[b * 32u + j + 16];
            }
        }
        y[r] = acc;
    }
}

static void oracle_q6_k(const uint8_t *raw, const double *x, double *y, uint32_t R, uint32_t K) {
    uint32_t nb = K / 256u;
    for (uint32_t r = 0; r < R; r++) {
        const uint8_t *rp = raw + (uint64_t)r * nb * 210ull;
        double acc = 0.0;
        for (uint32_t b = 0; b < nb; b++) {
            const uint8_t *blk = rp + (uint64_t)b * 210ull;
            const uint8_t *ql = blk, *qh = blk + 128;
            const int8_t *sc = (const int8_t *)(blk + 192);
            double d = (double)fp16_to_f32((uint16_t)blk[208] | ((uint16_t)blk[209] << 8));
            for (int n = 0; n < 2; n++) {
                const uint8_t *qlp = ql + n * 64, *qhp = qh + n * 32;
                const int8_t *scp = sc + n * 8;
                const double *xp = x + b * 256u + n * 128u;
                for (int l = 0; l < 32; l++) {
                    int is = l / 16;
                    int q1 = (int)((qlp[l]      & 0xFu) | (((qhp[l] >> 0) & 3u) << 4)) - 32;
                    int q2 = (int)((qlp[l + 32] & 0xFu) | (((qhp[l] >> 2) & 3u) << 4)) - 32;
                    int q3 = (int)((qlp[l]      >> 4)   | (((qhp[l] >> 4) & 3u) << 4)) - 32;
                    int q4 = (int)((qlp[l + 32] >> 4)   | (((qhp[l] >> 6) & 3u) << 4)) - 32;
                    acc += d * (double)scp[is + 0] * (double)q1 * xp[l + 0];
                    acc += d * (double)scp[is + 2] * (double)q2 * xp[l + 32];
                    acc += d * (double)scp[is + 4] * (double)q3 * xp[l + 64];
                    acc += d * (double)scp[is + 6] * (double)q4 * xp[l + 96];
                }
            }
        }
        y[r] = acc;
    }
}

static void oracle_q8_0(const uint8_t *raw, const double *x, double *y, uint32_t R, uint32_t K) {
    uint32_t nb = K / 32u;
    for (uint32_t r = 0; r < R; r++) {
        const uint8_t *rp = raw + (uint64_t)r * nb * 34ull;
        double acc = 0.0;
        for (uint32_t b = 0; b < nb; b++) {
            const uint8_t *blk = rp + (uint64_t)b * 34ull;
            double d = (double)fp16_to_f32((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
            const int8_t *qs = (const int8_t *)(blk + 2);
            for (int j = 0; j < 32; j++) acc += d * (double)qs[j] * x[b * 32u + j];
        }
        y[r] = acc;
    }
}

struct layer_raw {
    uint8_t *qkvz;     /* Q5_0 [2048,12288] */
    uint8_t *ba;       /* Q8_0 [2048,64] */
    float   *conv1d;   /* tap-major [4][8192] */
    float    dt_bias[32];
    float    ssm_a[32];
    float    ssm_norm[128];
    uint8_t *ssm_out;  /* Q6_K [4096,2048] */
};

struct oracle_state {
    double ring[3 * 8192];
    double S[32 * 128 * 128];
};

static double sig_f64(double x) { return 1.0 / (1.0 + exp(-x)); }
static double sp_f64(double x) { return (x > 20.0) ? x : log1p(exp(x)); }

/* Full 11-op CPU fp64 oracle matching Contract §5.2 */
static void oracle_gdn_decode_step(const struct layer_raw *lr, struct oracle_state *st,
                                   const float *x_f32, double eps, double *y_out) {
    double xd[2048], qkvz[12288], ba[64], conv_out[8192], step_out[4096], gated[4096];
    for (int i = 0; i < 2048; i++) xd[i] = (double)x_f32[i];

    /* 1. qkvz, 2. ba */
    oracle_q5_0(lr->qkvz, xd, qkvz, 12288, 2048);
    oracle_q8_0(lr->ba, xd, ba, 64, 2048);

    /* 3. gate-prep */
    double beta[32], g[32];
    for (int h = 0; h < 32; h++) {
        beta[h] = sig_f64(ba[h]);
        g[h] = sp_f64(ba[32 + h] + (double)lr->dt_bias[h]) * (double)lr->ssm_a[h];
    }

    /* 4+5+6. conv K=4 + SiLU + ring shift */
    for (int c = 0; c < 8192; c++) {
        double w0 = st->ring[0 * 8192 + c];
        double w1 = st->ring[1 * 8192 + c];
        double w2 = st->ring[2 * 8192 + c];
        double w3 = qkvz[c];
        double acc = w0 * lr->conv1d[0 * 8192 + c] + w1 * lr->conv1d[1 * 8192 + c]
                   + w2 * lr->conv1d[2 * 8192 + c] + w3 * lr->conv1d[3 * 8192 + c];
        conv_out[c] = acc * sig_f64(acc);
        st->ring[0 * 8192 + c] = w1;
        st->ring[1 * 8192 + c] = w2;
        st->ring[2 * 8192 + c] = w3;
    }

    /* 7+8. L2-norm q (16x128), k (16x128) */
    for (int h = 0; h < 16; h++) {
        double sq = 0.0, sk = 0.0;
        for (int i = 0; i < 128; i++) {
            double qv = conv_out[h * 128 + i], kv = conv_out[2048 + h * 128 + i];
            sq += qv * qv; sk += kv * kv;
        }
        double iq = 1.0 / sqrt(sq + eps), ik = 1.0 / sqrt(sk + eps);
        for (int i = 0; i < 128; i++) {
            conv_out[h * 128 + i] *= iq;
            conv_out[2048 + h * 128 + i] *= ik;
        }
    }

    /* 9. Recurrent step */
    const double scale = 1.0 / sqrt(128.0);
    for (int h = 0; h < 32; h++) {
        int qkh = h % 16;
        double dec = exp(g[h]);
        double bh = beta[h];
        const double *qh = conv_out + qkh * 128;
        const double *kh = conv_out + 2048 + qkh * 128;
        const double *vh = conv_out + 4096 + h * 128;
        for (int j = 0; j < 128; j++) {
            double *row = st->S + (size_t)h * 16384 + j * 128;
            double dk = 0.0;
            for (int i = 0; i < 128; i++) { row[i] *= dec; dk += row[i] * kh[i]; }
            double delta = (vh[j] - dk) * bh;
            double dq = 0.0;
            for (int i = 0; i < 128; i++) { row[i] += delta * kh[i]; dq += row[i] * qh[i]; }
            step_out[h * 128 + j] = dq * scale;
        }
    }

    /* 10. Gated RMSNorm with sigmoid(z) (NOT SiLU) */
    for (int h = 0; h < 32; h++) {
        const double *oh = step_out + h * 128;
        const double *zh = qkvz + 8192 + h * 128;
        double ss = 0.0;
        for (int i = 0; i < 128; i++) ss += oh[i] * oh[i];
        double inv = 1.0 / sqrt(ss / 128.0 + eps);
        for (int i = 0; i < 128; i++) {
            gated[h * 128 + i] = oh[i] * inv * (double)lr->ssm_norm[i] * sig_f64(zh[i]);
        }
    }

    /* 11. ssm_out GEMV */
    oracle_q6_k(lr->ssm_out, gated, y_out, 2048, 4096);
}

struct metrics { double cos, rel_err, max_abs; };
static struct metrics cmp_f32_f64(const float *got, const double *ref, uint64_t n) {
    double dot = 0.0, ng = 0.0, nr = 0.0, err2 = 0.0, maxa = 0.0;
    for (uint64_t i = 0; i < n; i++) {
        double a = (double)got[i], b = ref[i], d = fabs(a - b);
        dot += a * b; ng += a * a; nr += b * b; err2 += d * d;
        if (d > maxa) maxa = d;
    }
    struct metrics m;
    m.cos = (ng > 0 && nr > 0) ? (dot / (sqrt(ng) * sqrt(nr))) : 0.0;
    m.rel_err = (nr > 0) ? sqrt(err2 / nr) : sqrt(err2);
    m.max_abs = maxa;
    return m;
}

static uint64_t prng_s = 0xCAFEBABE12345678ull;
static float randf(float lo, float hi) {
    prng_s = prng_s * 6364136223846793005ull + 1442695040888963407ull;
    double u = (double)(prng_s >> 11) * (1.0 / 9007199254740992.0);
    return (float)(lo + (hi - lo) * u);
}

static uint64_t tiled_extent(uint32_t mode, uint32_t R, uint32_t K, uint32_t nth) {
    uint64_t tb = (mode == 650) ? 704ull : ((mode == 670 || mode == 736) ? 896ull : 0ull);
    uint64_t rows_per = R / nth;
    return (uint64_t)nth * ((rows_per + 31ull) / 32ull) * (uint64_t)(K / 32u) * tb;
}

static int submit_sync(dspqueue_t q, const struct sc3_req *req, struct sc3_rsp *rsp) {
    uint32_t flags = 0, nb = 0, mlen = 0;
    int err = dspqueue_write(q, 0, 0, NULL, sizeof(*req), (const uint8_t *)req, 2000000u);
    if (err) return -1;
    err = dspqueue_read(q, &flags, 0, &nb, NULL, sizeof(*rsp), &mlen, (uint8_t *)rsp, 20000000u);
    if (err || mlen != sizeof(*rsp)) return -1;
    return 0;
}

struct gdn_session {
    remote_handle64 h;
    dspqueue_t q;
    uint8_t *w0, *w1, *w2, *sb;
    int fd_w0, fd_w1, fd_w2, fd_sb;
    uint64_t w0_sz, w1_sz, st_sz, s_sz;
    uint32_t seq;
};

static int open_gdn_session(struct gdn_session *gs, const char *so_path,
                            const struct layer_raw layers[2], uint32_t n_layers,
                            int poison_state,
                            int neg_mode, /* 0=normal, 1=kda, 2=sep, 3=dconv, 4=sv, 5=eps0, 6=st_oob, 7=norm_oob */
                            int32_t *stage_out, uint32_t *arena_rc_out) {
    memset(gs, 0, sizeof *gs);
    const uint32_t nth = SC3_NTH;
    uint64_t ext_650 = tiled_extent(650, 12288, 2048, nth);
    uint64_t ext_736 = tiled_extent(736, 2048, 4096, nth);
    uint64_t ext_510 = 64ull * (2048ull / 32ull) * 34ull;
    uint64_t ext_conv = 4ull * 8192ull * 4ull; /* 131,072 B */
    uint64_t per_layer_w1 = align128(ext_650) + align128(ext_736) + align128(ext_510) + align128(ext_conv);

    gs->w0_sz = 262144ull;
    gs->w1_sz = align4k(per_layer_w1 * n_layers + 4096ull);
    gs->st_sz = align4k(2195456ull * n_layers);
    gs->s_sz  = SC3_S_TOTAL_BYTES;

    gs->w0 = (uint8_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)gs->w0_sz);
    gs->w1 = (uint8_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)gs->w1_sz);
    gs->w2 = (uint8_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)gs->st_sz);
    gs->sb = (uint8_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)gs->s_sz);
    if (!gs->w0 || !gs->w1 || !gs->w2 || !gs->sb) return -1;
    memset(gs->w0, 0, gs->w0_sz); memset(gs->w1, 0, gs->w1_sz);
    memset(gs->w2, poison_state ? 0xA5 : 0, gs->st_sz);
    memset(gs->sb, 0, gs->s_sz);

    struct sc3_header *hdr = (struct sc3_header *)gs->w0;
    hdr->magic = SC3_MAGIC_ARENA; hdr->version = SC3_VERSION_MA;
    hdr->header_bytes = (uint32_t)sizeof(struct sc3_header); hdr->nth = nth;
    hdr->d_model = SC3_D_MODEL; hdr->n_layer = SC3_N_LAYER;
    hdr->n_head = SC3_N_HEAD; hdr->n_kv_head = SC3_N_KV_HEAD;
    hdr->head_dim = SC3_HEAD_DIM; hdr->ffn_dim = SC3_FFN_DIM;
    hdr->vocab = SC3_VOCAB; hdr->seq_max = SC3_SEQ_MAX;
    hdr->eps_bits = SC3_EPS_BITS; hdr->theta_bits = SC3_THETA_BITS;
    hdr->kv_blocks = SC3_KV_NBLOCKS; hdr->kv_layout = SC3_KV_LAYOUT_STAGED;
    hdr->kv_type = SC3_KV_TYPE_ACTIVE; hdr->cache_mode = 0u;
    hdr->n_desc = 3u * n_layers;
    hdr->w_size = (uint32_t)gs->w0_sz; hdr->s_size = (uint32_t)gs->s_sz;
    hdr->kv_table_off = SC3_S_KV_TABLE_OFF; hdr->kv_k_off = SC3_S_KV_K_OFF;
    hdr->kv_v_off = SC3_S_KV_V_OFF; hdr->stage_off = SC3_S_STAGE_OFF;
    hdr->x_off = SC3_S_X_OFF; hdr->stage_emb_off = SC3_S_STAGE_EMB_OFF;
    hdr->xfin_off = SC3_S_XFIN_OFF; hdr->logits_off = SC3_S_LOGITS_OFF;
    hdr->zero_off = SC3_S_ZERO_OFF; hdr->trig_off = SC3_S_TRIG_OFF;
    hdr->rowcache_off = SC3_S_ROWCACHE_OFF; hdr->rowcache_ids_off = SC3_S_ROWCACHE_IDS_OFF;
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
    hdr->ma_n_weight_arenas = 3u;
    hdr->ma_n_arenas_total = 4u;
    hdr->ma_n_s_arenas = 1u;
    uint64_t tot_w = gs->w0_sz + gs->w1_sz + gs->st_sz;
    hdr->ma_total_lo = (uint32_t)tot_w; hdr->ma_total_hi = (uint32_t)(tot_w >> 32);

    struct sc3_arena *tab = (struct sc3_arena *)(gs->w0 + hdr->ma_arena_table_off);
    tab[0] = (struct sc3_arena){ .id = 0, .kind = SC3_ARENA_KIND_W_NORMAL,     .size = gs->w0_sz, .va = 0 };
    tab[1] = (struct sc3_arena){ .id = 1, .kind = SC3_ARENA_KIND_W_NORMAL,     .size = gs->w1_sz, .va = 0 };
    tab[2] = (struct sc3_arena){ .id = 2, .kind = SC3_ARENA_KIND_STATE_NORMAL, .size = gs->st_sz, .va = 0 };
    tab[3] = (struct sc3_arena){ .id = 3, .kind = SC3_ARENA_KIND_S_NORMAL,     .size = gs->s_sz,  .va = 0 };

    hdr->gdn_tab_off = (uint32_t)align128(hdr->ma_arena_table_off + 4u * sizeof(struct sc3_arena));
    hdr->gdn_n_layers = n_layers;
    struct sc3_gdn_layer *gt = (struct sc3_gdn_layer *)(gs->w0 + hdr->gdn_tab_off);

    uint64_t w0_cur = 131072ull; /* arena 0 post-header pinned norms/vectors */
    uint64_t w1_cur = 0ull;
    uint32_t eps_u32; float eps_1e6 = 1e-6f; memcpy(&eps_u32, &eps_1e6, 4);

    for (uint32_t L = 0; L < n_layers; L++) {
        uint64_t off_650 = w1_cur; w1_cur += align128(ext_650);
        uint64_t off_736 = w1_cur; w1_cur += align128(ext_736);
        uint64_t off_510 = w1_cur; w1_cur += align128(ext_510);
        uint64_t off_cnv = w1_cur; w1_cur += align128(ext_conv);

        sc3_write_blob_650(gs->w1 + off_650, layers[L].qkvz, 12288, 2048, nth);
        sc3_write_blob_670(gs->w1 + off_736, layers[L].ssm_out, 2048, 4096, nth);
        sc3_write_blob_510(gs->w1 + off_510, layers[L].ba, 64, 2048);
        memcpy(gs->w1 + off_cnv, layers[L].conv1d, ext_conv);

        uint32_t dt_off = (uint32_t)w0_cur; memcpy(gs->w0 + dt_off, layers[L].dt_bias, 128); w0_cur += 128;
        uint32_t sa_off = (uint32_t)w0_cur; memcpy(gs->w0 + sa_off, layers[L].ssm_a, 128);   w0_cur += 128;
        uint32_t nm_off = (uint32_t)w0_cur; memcpy(gs->w0 + nm_off, layers[L].ssm_norm, 512); w0_cur += 512;

        hdr->desc[3u * L + 0u] = (struct sc3_desc){ .blob_off = (uint32_t)off_650, .R = 12288, .K = 2048, .mode = 650u, .arena_id = 1u };
        hdr->desc[3u * L + 1u] = (struct sc3_desc){ .blob_off = (uint32_t)off_510, .R = 64,    .K = 2048, .mode = 510u, .arena_id = 1u };
        hdr->desc[3u * L + 2u] = (struct sc3_desc){ .blob_off = (uint32_t)off_736, .R = 2048,  .K = 4096, .mode = 736u, .arena_id = 1u };

        gt[L] = (struct sc3_gdn_layer){
            .qkvz_desc = 3u * L + 0u, .ba_desc = 3u * L + 1u, .ssm_out_desc = 3u * L + 2u,
            .conv1d_arena = 1u, .conv1d_off = (uint32_t)off_cnv,
            .dt_bias_off = dt_off, .ssm_a_off = sa_off, .ssm_norm_off = nm_off,
            .state_arena = 2u,
            .ring_off  = (uint32_t)(L * 2195456ull + 0ull),
            .state_off = (uint32_t)(L * 2195456ull + 98304ull),
            .eps_bits = eps_u32, .flags = 0u, .d_conv = 4u, .s_v = 128u, .reserved = 0u,
        };
    }

    if (neg_mode == 1) gt[0].flags = 1u;              /* KDA refusal */
    if (neg_mode == 2) gt[0].flags = 2u;              /* separate-form refusal */
    if (neg_mode == 3) gt[0].d_conv = 3u;             /* d_conv != 4 */
    if (neg_mode == 4) gt[0].s_v = 64u;               /* s_v != 128 */
    if (neg_mode == 5) gt[0].eps_bits = 0u;           /* unpinned eps */
    if (neg_mode == 6) gt[0].state_off = (uint32_t)gs->st_sz; /* state OOB */
    if (neg_mode == 7) gt[0].ssm_norm_off = 1024u;    /* norm inside header reserve (<131072) */

    char uri[1024];
    snprintf(uri, sizeof uri, "file:///%s?engine_iface_skel_handle_invoke&_modver=1.0&_dom=cdsp&_session=0", so_path);
    int err = engine_iface_open(uri, &gs->h);
    if (err) return -2;
    struct remote_rpc_control_latency lat; memset(&lat, 0, sizeof lat); lat.enable = 1;
    (void)remote_handle64_control(gs->h, DSPRPC_CONTROL_LATENCY, (void *)&lat, sizeof lat);

    gs->fd_w0 = rpcmem_to_fd(gs->w0); gs->fd_w1 = rpcmem_to_fd(gs->w1);
    gs->fd_w2 = rpcmem_to_fd(gs->w2); gs->fd_sb = rpcmem_to_fd(gs->sb);
    if (fastrpc_mmap(CDSP_DOMAIN_ID, gs->fd_w0, gs->w0, 0, (size_t)gs->w0_sz, FASTRPC_MAP_FD_DELAYED) ||
        fastrpc_mmap(CDSP_DOMAIN_ID, gs->fd_w1, gs->w1, 0, (size_t)gs->w1_sz, FASTRPC_MAP_FD_DELAYED) ||
        fastrpc_mmap(CDSP_DOMAIN_ID, gs->fd_w2, gs->w2, 0, (size_t)gs->st_sz, FASTRPC_MAP_FD_DELAYED) ||
        fastrpc_mmap(CDSP_DOMAIN_ID, gs->fd_sb, gs->sb, 0, (size_t)gs->s_sz,  FASTRPC_MAP_FD_DELAYED)) return -3;

    err = dspqueue_create(CDSP_DOMAIN_ID, 0, 16384, 16384, NULL, NULL, NULL, &gs->q);
    if (err) return -4;
    uint64_t qid = 0; dspqueue_export(gs->q, &qid);

    int32_t stage = -1;
    uint32_t import_rc = 0, power_rc = 0, vtcm_rc = 0, arena_rc = 0, wt = 0, vtcm_size = 0;
    uint64 vtcm_base = 0, w_va = 0, s_va = 0;
    err = engine_iface_session_init_ma(gs->h, qid, nth,
        (uint32_t)gs->fd_w0, gs->w0_sz, (uint32_t)gs->fd_w1, gs->w1_sz, (uint32_t)gs->fd_w2, gs->st_sz,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        (uint32_t)gs->fd_sb, gs->s_sz,
        &stage, &import_rc, &power_rc, &vtcm_rc, &arena_rc, &wt, &vtcm_base, &vtcm_size, &w_va, &s_va);
    if (stage_out) *stage_out = stage;
    if (arena_rc_out) *arena_rc_out = arena_rc;
    return (err == 0 && stage == SC3_STAGE_OK) ? 0 : -5;
}

static void close_gdn_session(struct gdn_session *gs, int send_quit) {
    if (send_quit && gs->q) {
        struct sc3_req req = {0}; struct sc3_rsp rsp = {0};
        req.magic = SC3_MAGIC_PKT; req.seq = gs->seq++; req.op = SC3_OP_QUIT;
        submit_sync(gs->q, &req, &rsp);
        int32_t stop_rc = 0; uint32_t close_rc = 0, join_rc = 0; uint64 pkts = 0;
        engine_iface_session_stop(gs->h, &stop_rc, &close_rc, &join_rc, &pkts);
    }
    if (gs->q) dspqueue_close(gs->q);
    if (gs->w0) fastrpc_munmap(CDSP_DOMAIN_ID, gs->fd_w0, gs->w0, (size_t)gs->w0_sz);
    if (gs->w1) fastrpc_munmap(CDSP_DOMAIN_ID, gs->fd_w1, gs->w1, (size_t)gs->w1_sz);
    if (gs->w2) fastrpc_munmap(CDSP_DOMAIN_ID, gs->fd_w2, gs->w2, (size_t)gs->st_sz);
    if (gs->sb) fastrpc_munmap(CDSP_DOMAIN_ID, gs->fd_sb, gs->sb, (size_t)gs->s_sz);
    if (gs->h) engine_iface_close(gs->h);
    if (gs->w0) rpcmem_free(gs->w0);
    if (gs->w1) rpcmem_free(gs->w1);
    if (gs->w2) rpcmem_free(gs->w2);
    if (gs->sb) rpcmem_free(gs->sb);
}

static int load_layer_from_gguf(const char *path, int lid, struct layer_raw *lr) {
    struct gguf_tinfo want[7];
    snprintf(want[0].name, sizeof want[0].name, "blk.%d.attn_qkv_gate.weight", lid);
    snprintf(want[1].name, sizeof want[1].name, "blk.%d.ssm_beta_alpha.weight", lid);
    snprintf(want[2].name, sizeof want[2].name, "blk.%d.ssm_conv1d.weight", lid);
    snprintf(want[3].name, sizeof want[3].name, "blk.%d.ssm_dt.bias", lid);
    snprintf(want[4].name, sizeof want[4].name, "blk.%d.ssm_a", lid);
    snprintf(want[5].name, sizeof want[5].name, "blk.%d.ssm_norm.weight", lid);
    snprintf(want[6].name, sizeof want[6].name, "blk.%d.ssm_out.weight", lid);
    uint64_t doff = 0;
    if (gguf_find_tensors(path, want, 7, &doff) != 0) return -1;
    FILE *f = fopen(path, "rb");
    if (!f) return -1;

    lr->qkvz = (uint8_t *)malloc(17301504ull);
    lr->ba   = (uint8_t *)malloc(139264ull);
    lr->conv1d = (float *)malloc(131072ull);
    lr->ssm_out = (uint8_t *)malloc(6881280ull);
    float *conv_raw = (float *)malloc(131072ull);
    if (!lr->qkvz || !lr->ba || !lr->conv1d || !lr->ssm_out || !conv_raw) { fclose(f); return -1; }

    fseeko(f, (off_t)(doff + want[0].off), SEEK_SET); if (fread(lr->qkvz, 1, 17301504ull, f) != 17301504ull) return -1;
    fseeko(f, (off_t)(doff + want[1].off), SEEK_SET); if (fread(lr->ba, 1, 139264ull, f) != 139264ull) return -1;
    fseeko(f, (off_t)(doff + want[2].off), SEEK_SET); if (fread(conv_raw, 1, 131072ull, f) != 131072ull) return -1;
    fseeko(f, (off_t)(doff + want[3].off), SEEK_SET); if (fread(lr->dt_bias, 1, 128, f) != 128) return -1;
    fseeko(f, (off_t)(doff + want[4].off), SEEK_SET); if (fread(lr->ssm_a, 1, 128, f) != 128) return -1;
    fseeko(f, (off_t)(doff + want[5].off), SEEK_SET); if (fread(lr->ssm_norm, 1, 512, f) != 512) return -1;
    fseeko(f, (off_t)(doff + want[6].off), SEEK_SET); if (fread(lr->ssm_out, 1, 6881280ull, f) != 6881280ull) return -1;
    fclose(f);

    /* Transpose GGUF [8192][4] -> tap-major [4][8192] */
    for (int c = 0; c < 8192; c++)
        for (int t = 0; t < 4; t++)
            lr->conv1d[t * 8192 + c] = conv_raw[c * 4 + t];
    free(conv_raw);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s <libsc3session-v81.so> <shard6.gguf>\n", argv[0]); return 2; }
    const char *so_path = argv[1], *gguf_path = argv[2];

    struct remote_rpc_control_unsigned_module um = { .domain = CDSP_DOMAIN_ID, .enable = 1 };
    if (remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, (void *)&um, sizeof um) != 0) {
        fprintf(stderr, "FAIL: unsigned_module\n"); return 1;
    }
    rpcmem_init();

    struct layer_raw layers[2];
    if (load_layer_from_gguf(gguf_path, 0, &layers[0]) != 0 ||
        load_layer_from_gguf(gguf_path, 1, &layers[1]) != 0) {
        fprintf(stderr, "FAIL: load blk.0 / blk.1 from %s\n", gguf_path); return 1;
    }
    printf("Q3_1_LOADED blk.0 + blk.1 real GGUF tensors OK\n");

    int all_pass = 1;
    struct gdn_session gs;
    int32_t stg = 0; uint32_t arc = 0;

    /* === CHECK 0: kind=3 explicit zero-init === */
    if (open_gdn_session(&gs, so_path, layers, 1, /*poison=*/1, 0, &stg, &arc) != 0) {
        fprintf(stderr, "FAIL: open_gdn_session stage=%d arc=%u\n", stg, arc); return 1;
    }
    uint8_t *zref = (uint8_t *)calloc(1, (size_t)gs.st_sz);
    int zero_ok = (memcmp(gs.w2, zref, (size_t)gs.st_sz) == 0);
    printf("CHECK0_ZERO_INIT fnv_got=0x%016" PRIx64 " fnv_zero=0x%016" PRIx64 " [%s]\n",
           fnv1a_64(gs.w2, (size_t)gs.st_sz), fnv1a_64(zref, (size_t)gs.st_sz), zero_ok ? "PASS" : "FAIL");
    free(zref);
    if (!zero_ok) all_pass = 0;

    /* === CHECK 1: Gate-prep softplus + sigmoid unit oracle === */
    {
        float *in_s = (float *)(gs.sb + SC3_S_RAW_ACT_F32_OFF);
        float *out_s = (float *)(gs.sb + SC3_S_RAW_OUT_OFF);
        for (int i = 0; i < 64; i++) in_s[i] = -30.0f + (60.0f * (float)i / 63.0f);
        struct sc3_req req = {0}; struct sc3_rsp rsp = {0};
        req.magic = SC3_MAGIC_PKT; req.seq = gs.seq++; req.op = SC3_OP_QWEN4_GDN_DECODE; req.flags = 1u; req.token = 0u;
        int rc = submit_sync(gs.q, &req, &rsp);
        double max_sp_rel = 0.0, max_sig_abs = 0.0;
        int sat_exact = 1;
        for (int i = 0; i < 64; i++) {
            double x = (double)in_s[i];
            double sp_r = sp_f64(x), sig_r = sig_f64(x);
            if (in_s[i] > 20.0f && out_s[i] != in_s[i]) sat_exact = 0;
            double rel = (fabs(sp_r) > 1e-12) ? fabs((double)out_s[i] - sp_r) / fabs(sp_r) : fabs((double)out_s[i] - sp_r);
            if (rel > max_sp_rel) max_sp_rel = rel;
            double da = fabs((double)out_s[64 + i] - sig_r);
            if (da > max_sig_abs) max_sig_abs = da;
        }
        int ok = (rc == 0 && rsp.status == SC3_ST_OK && sat_exact && max_sp_rel < 1e-5 && max_sig_abs < 1e-6);
        printf("CHECK1_GATE_PREP sat_exact=%d sp_maxrel=%.3e sig_maxabs=%.3e [%s]\n",
               sat_exact, max_sp_rel, max_sig_abs, ok ? "PASS" : "FAIL");
        if (!ok) all_pass = 0;
    }

    /* === CHECK 2: Gated RMSNorm sigmoid-vs-SiLU separating z-pattern === */
    {
        float *ws = (float *)(gs.sb + SC3_S_KV_K_OFF);
        float *out_s = (float *)(gs.sb + SC3_S_RAW_OUT_OFF);
        for (int i = 0; i < 4096; i++) {
            ws[i] = randf(-1.0f, 1.0f);
            ws[4096 + i] = (i % 2 == 0) ? randf(-4.0f, -0.5f) : randf(0.5f, 3.0f);
        }
        for (int i = 0; i < 128; i++) ws[8192 + i] = layers[0].ssm_norm[i];
        struct sc3_req req = {0}; struct sc3_rsp rsp = {0};
        req.magic = SC3_MAGIC_PKT; req.seq = gs.seq++; req.op = SC3_OP_QWEN4_GDN_DECODE; req.flags = 1u; req.token = 1u;
        int rc = submit_sync(gs.q, &req, &rsp);
        double ref_sig[4096], ref_silu[4096];
        for (int h = 0; h < 32; h++) {
            double ss = 0.0;
            for (int i = 0; i < 128; i++) ss += (double)ws[h * 128 + i] * ws[h * 128 + i];
            double inv = 1.0 / sqrt(ss / 128.0 + 1e-6);
            for (int i = 0; i < 128; i++) {
                double base = (double)ws[h * 128 + i] * inv * (double)ws[8192 + i];
                double z = (double)ws[4096 + h * 128 + i];
                ref_sig[h * 128 + i] = base * sig_f64(z);
                ref_silu[h * 128 + i] = base * (z * sig_f64(z));
            }
        }
        struct metrics msig = cmp_f32_f64(out_s, ref_sig, 4096);
        struct metrics msil = cmp_f32_f64(out_s, ref_silu, 4096);
        int ok = (rc == 0 && rsp.status == SC3_ST_OK && msig.rel_err < 1e-5 && msil.rel_err > 0.5);
        printf("CHECK2_GATED_RMSNORM_SIGMOID_VS_SILU sig_rel=%.3e silu_rel=%.3e [%s]\n",
               msig.rel_err, msil.rel_err, ok ? "PASS" : "FAIL");
        if (!ok) all_pass = 0;
    }

    /* === CHECK 3: Full 11-op decode block oracle (64-step drift curve) + save for split-run === */
    float (*xs_64)[2048] = malloc(64 * 2048 * sizeof(float));
    float (*ys_unint)[2048] = malloc(64 * 2048 * sizeof(float));
    for (int t = 0; t < 64; t++)
        for (int i = 0; i < 2048; i++) xs_64[t][i] = randf(-0.5f, 0.5f);

    struct oracle_state *ost = (struct oracle_state *)calloc(1, sizeof *ost);
    double y_ref[2048];
    double total_ticks = 0.0;
    int full_ok = 1;
    printf("CHECK3_FULL_BLOCK_64STEP_DRIFT_CURVE (real blk.0):\n");
    for (int t = 0; t < 64; t++) {
        memcpy(gs.sb + SC3_S_RAW_ACT_F32_OFF, xs_64[t], 2048 * sizeof(float));
        struct sc3_req req = {0}; struct sc3_rsp rsp = {0};
        req.magic = SC3_MAGIC_PKT; req.seq = gs.seq++; req.op = SC3_OP_QWEN4_GDN_DECODE; req.token = 0u;
        if (submit_sync(gs.q, &req, &rsp) != 0 || rsp.status != SC3_ST_OK) {
            printf("  FAIL step=%d status=%d aux=%u\n", t, rsp.status, rsp.aux);
            full_ok = 0; break;
        }
        total_ticks += (double)rsp.dsp_ticks;
        memcpy(ys_unint[t], gs.sb + SC3_S_RAW_OUT_OFF, 2048 * sizeof(float));
        oracle_gdn_decode_step(&layers[0], ost, xs_64[t], 1e-6, y_ref);
        if (t == 0 || t == 1 || t == 7 || t == 15 || t == 31 || t == 63) {
            struct metrics my = cmp_f32_f64(ys_unint[t], y_ref, 2048);
            struct metrics mr = cmp_f32_f64((const float *)gs.w2, ost->ring, 3 * 8192);
            struct metrics ms = cmp_f32_f64((const float *)(gs.w2 + 98304), ost->S, 32 * 128 * 128);
            printf("  step=%2d y_cos=%.7f y_rel=%.3e ring_rel=%.3e st_cos=%.7f st_rel=%.3e\n",
                   t, my.cos, my.rel_err, mr.rel_err, ms.cos, ms.rel_err);
            if (t == 0 && !(my.cos >= 0.9998 && my.rel_err < 2e-2 && ms.cos >= 0.9999 && ms.rel_err < 1e-2)) full_ok = 0;
            if (t == 63 && !(my.cos >= 0.9995 && my.rel_err < 3e-2 && ms.cos >= 0.9999 && ms.rel_err < 1e-2)) full_ok = 0;
        }
    }
    printf("  avg_decode_block_time=%.2f us/tok (64 steps) [%s]\n", (total_ticks / 19.2) / 64.0, full_ok ? "PASS" : "FAIL");
    if (!full_ok) all_pass = 0;

    uint8_t *final_st_unint = (uint8_t *)malloc(2195456);
    memcpy(final_st_unint, gs.w2, 2195456);
    close_gdn_session(&gs, 1);

    /* === CHECK 4: Cross-token split-run continuity (0..31 -> snapshot -> fresh PD -> 32..63: BYTE-EQUAL) === */
    uint8_t *snap_32 = (uint8_t *)malloc(2195456);
    float (*ys_split)[2048] = malloc(64 * 2048 * sizeof(float));
    if (open_gdn_session(&gs, so_path, layers, 1, 0, 0, &stg, &arc) != 0) { fprintf(stderr, "FAIL split PD1\n"); return 1; }
    for (int t = 0; t < 32; t++) {
        memcpy(gs.sb + SC3_S_RAW_ACT_F32_OFF, xs_64[t], 2048 * sizeof(float));
        struct sc3_req req = {0}; struct sc3_rsp rsp = {0};
        req.magic = SC3_MAGIC_PKT; req.seq = gs.seq++; req.op = SC3_OP_QWEN4_GDN_DECODE; req.token = 0u;
        submit_sync(gs.q, &req, &rsp);
        memcpy(ys_split[t], gs.sb + SC3_S_RAW_OUT_OFF, 2048 * sizeof(float));
    }
    memcpy(snap_32, gs.w2, 2195456);
    close_gdn_session(&gs, 1);

    /* Fresh PD #2: restore snapshot into kind=3 after init, run tokens 32..63 */
    if (open_gdn_session(&gs, so_path, layers, 1, 0, 0, &stg, &arc) != 0) { fprintf(stderr, "FAIL split PD2\n"); return 1; }
    memcpy(gs.w2, snap_32, 2195456);
    for (int t = 32; t < 64; t++) {
        memcpy(gs.sb + SC3_S_RAW_ACT_F32_OFF, xs_64[t], 2048 * sizeof(float));
        struct sc3_req req = {0}; struct sc3_rsp rsp = {0};
        req.magic = SC3_MAGIC_PKT; req.seq = gs.seq++; req.op = SC3_OP_QWEN4_GDN_DECODE; req.token = 0u;
        submit_sync(gs.q, &req, &rsp);
        memcpy(ys_split[t], gs.sb + SC3_S_RAW_OUT_OFF, 2048 * sizeof(float));
    }
    int y_eq = (memcmp(ys_unint, ys_split, 64 * 2048 * sizeof(float)) == 0);
    int r_eq = (memcmp(final_st_unint, gs.w2, 98304) == 0);
    int s_eq = (memcmp(final_st_unint + 98304, gs.w2 + 98304, 2097152) == 0);
    int split_ok = (y_eq && r_eq && s_eq);
    printf("CHECK4_SPLIT_RUN_CONTINUITY y_byte_eq=%d ring_byte_eq=%d state_byte_eq=%d [%s]\n",
           y_eq, r_eq, s_eq, split_ok ? "PASS" : "FAIL");
    if (!split_ok) all_pass = 0;

    /* === CHECK 6b: Runtime negatives (layer OOB, NaN input, positive ssm_a) === */
    {
        struct sc3_req req = {0}; struct sc3_rsp rsp = {0};
        req.magic = SC3_MAGIC_PKT; req.seq = gs.seq++; req.op = SC3_OP_QWEN4_GDN_DECODE; req.token = 5u;
        submit_sync(gs.q, &req, &rsp);
        int n_oob = (rsp.status == SC3_ST_BAD_ARG);

        float x_nan[2048]; memcpy(x_nan, xs_64[0], sizeof x_nan); x_nan[7] = NAN;
        memcpy(gs.sb + SC3_S_RAW_ACT_F32_OFF, x_nan, sizeof x_nan);
        memset(&req, 0, sizeof req); req.magic = SC3_MAGIC_PKT; req.seq = gs.seq++; req.op = SC3_OP_QWEN4_GDN_DECODE; req.token = 0u;
        submit_sync(gs.q, &req, &rsp);
        int n_nan = (rsp.status == SC3_ST_GEMV_BAD && rsp.aux == 55u);

        /* Corrupt ssm_a[0] to +0.5f in arena 0 */
        const struct sc3_header *h0 = (const struct sc3_header *)gs.w0;
        const struct sc3_gdn_layer *gl0 = (const struct sc3_gdn_layer *)(gs.w0 + h0->gdn_tab_off);
        float *sa_ptr = (float *)(gs.w0 + gl0->ssm_a_off);
        sa_ptr[0] = +0.5f;
        memcpy(gs.sb + SC3_S_RAW_ACT_F32_OFF, xs_64[0], sizeof x_nan);
        memset(&req, 0, sizeof req); req.magic = SC3_MAGIC_PKT; req.seq = gs.seq++; req.op = SC3_OP_QWEN4_GDN_DECODE; req.token = 0u;
        submit_sync(gs.q, &req, &rsp);
        int n_posa = (rsp.status == SC3_ST_GEMV_BAD && rsp.aux == 56u);

        int rneg_ok = (n_oob && n_nan && n_posa);
        printf("CHECK6B_RUNTIME_NEGATIVES layer_oob=%d nan=%d pos_ssm_a=%d [%s]\n",
               n_oob, n_nan, n_posa, rneg_ok ? "PASS" : "FAIL");
        if (!rneg_ok) all_pass = 0;
    }
    close_gdn_session(&gs, 1);

    /* === CHECK 5: Cross-layer interleaved (blk.0 + blk.1 real weights, 8 tokens each) === */
    if (open_gdn_session(&gs, so_path, layers, 2, 0, 0, &stg, &arc) != 0) { fprintf(stderr, "FAIL 2-layer\n"); return 1; }
    struct oracle_state *ost2[2] = { calloc(1, sizeof(struct oracle_state)), calloc(1, sizeof(struct oracle_state)) };
    double min_cos2 = 1.0, max_rel2 = 0.0;
    for (int t = 0; t < 8; t++) {
        for (int L = 0; L < 2; L++) {
            memcpy(gs.sb + SC3_S_RAW_ACT_F32_OFF, xs_64[t * 2 + L], 2048 * sizeof(float));
            struct sc3_req req = {0}; struct sc3_rsp rsp = {0};
            req.magic = SC3_MAGIC_PKT; req.seq = gs.seq++; req.op = SC3_OP_QWEN4_GDN_DECODE; req.token = (uint32_t)L;
            submit_sync(gs.q, &req, &rsp);
            oracle_gdn_decode_step(&layers[L], ost2[L], xs_64[t * 2 + L], 1e-6, y_ref);
            struct metrics m = cmp_f32_f64((const float *)(gs.sb + SC3_S_RAW_OUT_OFF), y_ref, 2048);
            if (m.cos < min_cos2) min_cos2 = m.cos;
            if (m.rel_err > max_rel2) max_rel2 = m.rel_err;
        }
    }
    int cl_ok = (min_cos2 >= 0.9997 && max_rel2 < 2.5e-2);
    printf("CHECK5_CROSS_LAYER_INTERLEAVED (blk.0+blk.1 x 8 toks) min_cos=%.7f max_rel=%.3e [%s]\n",
           min_cos2, max_rel2, cl_ok ? "PASS" : "FAIL");
    if (!cl_ok) all_pass = 0;
    free(ost2[0]); free(ost2[1]);
    close_gdn_session(&gs, 1);

    /* === CHECK 6a: Init-time negatives (7/7 loud refusals) === */
    const char *neg_names[7] = { "KDA", "SEP_FORM", "DCONV_NE4", "SV_NE128", "EPS_ZERO", "STATE_OOB", "NORM_OOB" };
    int ineg_ok = 1;
    printf("CHECK6A_INIT_NEGATIVES:");
    for (int nm = 1; nm <= 7; nm++) {
        int32_t ns = 0; uint32_t na = 0;
        int rc = open_gdn_session(&gs, so_path, layers, 1, 0, nm, &ns, &na);
        int ok = (rc != 0 && ns == SC3_STAGE_DESC && na >= 5200u);
        printf(" %s=%s(%d/%u)", neg_names[nm - 1], ok ? "OK" : "FAIL", ns, na);
        if (!ok) ineg_ok = 0;
        close_gdn_session(&gs, 0);
    }
    printf(" [%s]\n", ineg_ok ? "PASS" : "FAIL");
    if (!ineg_ok) all_pass = 0;

    free(xs_64); free(ys_unint); free(ys_split); free(final_st_unint); free(snap_32); free(ost);
    for (int L = 0; L < 2; L++) { free(layers[L].qkvz); free(layers[L].ba); free(layers[L].conv1d); free(layers[L].ssm_out); }

    printf("\nQ3_1_DEV_OVERALL=%s\n", all_pass ? "PASS" : "FAIL");
    return all_pass ? 0 : 1;
}
