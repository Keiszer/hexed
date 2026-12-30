/* Which kernel layout each tensor of a GGUF gets (docs/kernel-pairs.tsv), the packers for all of them, and a read-back.
 * Shared by the Qwen4 loader (sc3_quasar_main.c) and the Qwen3 one (sc3_fmt_host.c). Host only.
 * Include ggml-quants.h with GGML_COMMON_IMPL_C, and ggml-impl.h, first. */
#include "sc3_repack.h"
#include "sc2_writers.h"
#include "sc3_hc_pack.h"
#include "sc3_kern_pack.h"
#include "sc3_iq3_pack.h"
#include "sc3_iq2_pack.h"
#include "sc3_table_pack.h"
#include "sc3_kern_pairs.h"
enum { L_RAW = 0, L_HOST = 1, L_HC = 900, L_BAD = -1 };
#define NTH 1u /* strips lie back to back, rows rounded up to 32; for multiples of 256 rows this equals 8 separate shares */
#define SESSION_CAP 15569256448ull /* 14.5 GiB */
static int g_compact, g_with; static uint32_t g_wtype; /* opt-in; test only */
static const sc3_tensor_t *g_f16b[256]; static int g_nf16b, g_nf32; /* F32 matrices that are exactly BF16 */
typedef struct { const uint8_t *map; sc3_gguf_t g; } shard;
typedef struct { int layout; uint64_t K, R, n, native, bytes; } place; /* n slices, native and packed bytes per slice */
static int kp(uint32_t t) { for (int i = 0; i < (int)(sizeof kern_pairs/sizeof *kern_pairs); i++) if (kern_pairs[i].type == t) return i; return -1; }
static const char *tname(uint32_t t) { return kp(t) >= 0 ? kern_pairs[kp(t)].name : t == 7 ? "Q5_1" : "?"; }
static uint64_t strip_tile(int m) { if (m >= 765 && m <= 768) return m == 765 ? 280 : m == 766 ? 296 : m == 767 ? 328 : 264; if (m == 769) return 360; if (m == 761) return 408; if (m == 762) return 472; if (m == 649) return 536; /* no longer in the table */ if (m >= 740) return pk_tile_bytes((uint32_t)m); for (size_t i = 0; i < sizeof kern_pairs/sizeof *kern_pairs; i++) { if (kern_pairs[i].fast == m) return 4ull*kern_pairs[i].fast_b; if (kern_pairs[i].compact == m) return 4ull*kern_pairs[i].compact_b; } return 0; } /* bytes per 32x32 */
/* Kernels the session engine contains (sc3_quasar_kern.c, sc3_qk_tile_bytes; test/engine_kernels.py keeps this list equal to it).
 * plan, blob and check cover every kernel in the pairs table; pack writes weights for the engine, so it takes only these. */
static const int engine_kernels[] = { 628, 646, 647, 649, 650, 684, 685, 687, 688, 700, 701, 702, 707, 719, 733, 740, 741, 742, 743, 744, 745, 746, 747, 748, 750, 751, 752, 753, 754, 755, 756, 757, 758, 761, 762, 763, 764, 765, 766, 767, 768, 769 };
static int g_dsp = 81; /* version of the DSP the weights are for: sc3_fmt_dsp(), sc3_ql_dsp() */
/* The table's pairs are those of the X2 (v81). The IQ2 kernels without a loop scheduled by hand, by what they replace: for older chips, whose packets have one shift, and with QUASAR_IQ2_OLD=1 everywhere, to look for a fault */
static int iq2_old(int m) { return m == 765 ? 746 : m == 768 ? 747 : m == 766 ? 763 : m == 767 ? 764 : m == 769 ? 745 : m; }
static int g_steps; /* the general steps: an indexer's matrices are matrices like any other */
/* 765 and 769 are the X2's fast kernels only for a model that is a list of steps. The other path (QUASAR) keeps 746 and 745: its prompt batches would unpack 769 into halves in 193 instead of 134 cycles a tile, or, as bytes (83),
 * get slightly different results. QUASAR_IQ2_NEW=1: there, too, to measure that */
static int pick(int i, int compact) {
    const int m = compact ? kern_pairs[i].compact : kern_pairs[i].fast; const uint32_t type = kern_pairs[i].type;
    static int old = -1; if (old < 0) { const char *e = getenv("QUASAR_IQ2_OLD"); old = e && *e == '1'; }
    if (old || g_dsp < 79) return g_dsp >= 79 ? iq2_old(m) : m == 761 ? 750 : m == 762 ? 751 : iq2_old(m);
    static int new = -1; if (new < 0) { const char *e = getenv("QUASAR_IQ2_NEW"); new = e && *e == '1'; }
    if (g_dsp >= 81 && !compact && !g_steps && !new) return iq2_old(m);
    if (g_dsp == 79) return type == 16 ? 768 : type == 17 ? 766 : type == 22 && !compact ? 745 : m; /* the 8 Elite's own times of 2026-12-27 (docs/kernel-pairs.tsv); 769 there: fast_s() */
    return m;
}
/* v79 with the smallest kernels: experts in IQ2_S that take a faster kernel all the same (769, 90 bytes per 256 weights, or with QUASAR_S_90=0 745, 106, as until 2026-12-27, instead of 767, 82), a bit per tensor: gate 1, up 2, down 4. The same results; chosen by sc3_ql_fast_s */
static uint8_t g_fast_s[64];
static int fast_s_kernel(void) { static int k; if (!k) { const char *e = getenv("QUASAR_S_90"); k = e && *e == '0' ? 745 : 769; } return k; }
static uint32_t s_expert(const sc3_tensor_t *t, int *layer) { /* the tensor's bit, or 0 */
    char r[8]; return t->type_id == 22 && !t->repacked && sscanf(t->name, "blk.%d.ffn_%7[a-z]_exps.weight", layer, r) == 2 && *layer >= 0 && *layer < 64 ? !strcmp(r, "gate") ? 1u : !strcmp(r, "up") ? 2u : !strcmp(r, "down") ? 4u : 0u : 0u; }
static int fast_s(const sc3_tensor_t *t) { int b; const uint32_t bit = s_expert(t, &b); return bit && g_dsp == 79 && (g_fast_s[b] & bit) != 0u; }
static int engine_has(int m) { if (m < 500 || m == L_HC) return 1; for (size_t i = 0; i < sizeof engine_kernels/sizeof *engine_kernels; i++) if (engine_kernels[i] == m) return 1; return 0; }
static int g_tied; /* the embedding table is the output matrix, too: packed like any other */
static int (*g_small)(const char *); /* 1: this tensor gets the smallest kernel, whatever g_compact says */
/* Tensors made small because not all of them fit in memory: on the X2 IQ2_S takes its fast kernel (769, so only for a list of steps) all the same, 90 instead of 82 bytes per 256 weights in 53 % of the time. That saves more than the few additional missing experts cost;
 * with IQ2_XS (106 for 74 bytes) and IQ2_XXS (hardly faster) it is the other way round. QUASAR_FAST_S=0: the smallest for all */
static int small_enough(uint32_t type) { static int on = -1; if (on < 0) { const char *e = getenv("QUASAR_FAST_S"); on = !(e && *e == '0'); } return on && g_steps && g_dsp >= 81 && type == 22; }
static place place_of(const sc3_tensor_t *t) {
    place p = { L_BAD, t->dims[0], t->ndims > 1 ? t->dims[1] : 1, t->ndims > 2 ? t->dims[2] : 1, 0, 0 };
    if (t->ndims > 3) return p;
    p.native = t->nbytes / p.n;
    if (strstr(t->name, "token_embd") && !g_tied) { p.layout = L_HOST; return p; } /* row lookups, stay in the file on the host */
    if (t->repacked) { /* cli/gguf_repacked.h: the kernel is the file's choice, and the slices must be exactly what it reads */
        const int k = (int)t->repacked; if (k < 500 || k == 510 || k == L_HC || !engine_has(k) || p.K % 256 || p.R % NTH) return p;
        p.bytes = (uint64_t)NTH * ((p.R / NTH + 31) / 32) * (p.K / 32) * strip_tile(k); if (p.native == ((p.bytes + 4095u) & ~4095ull)) p.layout = k; return p; }
    if (t->ndims == 1 || p.K < 32) { if (t->type_id > 1) return p; p.layout = L_RAW; p.bytes = p.native; return p; }
    int i = kp(t->type_id), m = i < 0 ? L_BAD : fast_s(t) ? fast_s_kernel() : pick(i, g_compact || (g_small && g_small(t->name) && !small_enough(t->type_id)));
    if (g_with && t->type_id == g_wtype) m = g_with;
    if (t->type_id == 0) for (int k = 0; k < g_nf16b; k++) if (g_f16b[k] == t) m = 701;
    if (t->type_id == 30 && ((strstr(t->name, ".indexer.") && !g_steps) || strstr(t->name, ".ssm_beta_alpha."))) m = L_RAW; /* the engine's indexer (mode 703) and beta/alpha steps read plain BF16 rows */
    if (t->type_id == 8 && p.K == SC3_HC_K && (p.R == 256 || p.R == 260)) m = L_HC;
    if (m == L_RAW) { p.layout = m; p.bytes = p.native; return p; }
    if (m == L_BAD || p.K % 256 || (m != L_HC && p.R % NTH)) return p;
    p.layout = m;
    p.bytes = m == L_HC ? sc3_hc_down_bytes((uint32_t)p.R) : m == 510 ? p.R * (p.K / 32) * 34 : (uint64_t)NTH * ((p.R / NTH + 31) / 32) * (p.K / 32) * strip_tile(m);
    return p;
}
static int bad_scale(uint32_t type, const uint8_t *q, uint64_t bytes) { /* Inf/NaN block scales */
    uint64_t bb, o, o2; switch (type) { case 2: bb=18;o=o2=0;break; case 3: bb=20;o=0;o2=2;break; case 7: bb=24;o=0;o2=2;break; case 6: bb=22;o=o2=0;break; case 10: bb=84;o=80;o2=82;break; case 17: bb=74;o=o2=0;break; case 19: bb=50;o=o2=0;break; case 41: case 42: bb=18;o=o2=0;break;
        case 39: for (uint64_t i = 0; i < bytes; i += 17) if (q[i] < 104 || q[i] > 143) return 1; return 0; /* the kernel's fp16 scale is exact only here */
        case 40: for (uint64_t i = 0; i < bytes; i += 36) for (int k = 0; k < 4; k++) if (q[i+k] >= 0x7F) return 1; return 0;
        case 43: for (uint64_t i = 0; i < bytes; i++) if ((q[i] & 0x7F) == 0x7F) return 1; return 0;
        case 29: for (uint64_t i = 0; i < bytes; i += 56) if ((q[i+55] & 0x70) == 0x70 && (q[i+53] & 0xC0) == 0xC0) return 1; return 0; /* the scale is the top nibbles of the four sc words: exponent = 3 bits of sc[3], 2 of sc[2] */
        case 8: bb=34;o=o2=0;break; case 11: bb=110;o=o2=108;break; case 12: bb=144;o=0;o2=2;break; case 13: bb=176;o=0;o2=2;break; case 14: bb=210;o=o2=208;break; case 16: bb=66;o=o2=0;break; case 18: bb=98;o=o2=0;break; case 20: bb=18;o=o2=0;break; case 21: bb=110;o=o2=0;break; case 22: bb=82;o=o2=0;break; case 23: bb=136;o=o2=0;break; default: return 0; }
    for (uint64_t i = 0; i < bytes; i += bb) if ((q[i+o+1] & 0x7C) == 0x7C || (q[i+o2+1] & 0x7C) == 0x7C) return 1;
    return 0;
}
static const uint8_t ord719[4] = {0,2,1,3};
/* Small layouts, as host_main.c writes them. s = strip, j = lane, w = 32 columns of row r. */
static void pack_small(int m, uint8_t *blob, const uint8_t *wq, uint64_t R, uint64_t K) {
    const uint64_t nkt = K/32, rp = R/NTH, nt = (rp+31)/32;
    for (uint64_t r = 0; r < R; r++) { const uint64_t j = r%rp%32; uint8_t *s = blob + (r/rp*nt + r%rp/32)*nkt*strip_tile(m); const int hp = j < 16 ? 2*(int)j : 2*((int)j-16)+1;
        for (uint64_t kt = 0; kt < nkt; kt++) {
            if (m == 700) { const uint8_t *q = wq + (r*K + kt*32)*2; for (int c = 0; c < 32; c++) memcpy(s + kt*2048 + c/2*128 + 2*(2*j + c%2), q + 2*c, 2); }
            else if (m == 719) { const uint8_t *q = wq + r*K + kt*32; for (int c = 0; c < 32; c++) s[kt*1024 + c/4*128 + 4*j + c%4] = q[c/4*4 + ord719[c%4]]; }
            else if (m == 684) { const block_mxfp4 *b = (const block_mxfp4 *)(wq + (r*nkt + kt)*17); uint16_t h = ggml_compute_fp32_to_fp16(GGML_E8M0_TO_FP32_HALF(b->e)); memcpy(s + nkt*512 + kt*64 + 2*j, &h, 2);
                for (int c = 0; c < 32; c++) s[kt*512 + c/8*128 + 4*j + c%4] |= (uint8_t)((c < 16 ? b->qs[c] & 15 : b->qs[c-16] >> 4) << (c%8 >= 4 ? 4 : 0)); }
            else if (m == 685) { const block_nvfp4 *b = (const block_nvfp4 *)(wq + (r*(nkt/2) + kt/2)*36); const int g = 2*(int)(kt&1);
                for (int k = 0; k < 2; k++) { uint16_t h = ggml_compute_fp32_to_fp16(ggml_ue4m3_to_fp32(b->d[g+k])); memcpy(s + nkt*512 + kt*128 + k*64 + 2*j, &h, 2); }
                for (int c = 0; c < 32; c++) { uint8_t v = b->qs[(g + c/16)*8 + c%8]; s[kt*512 + c/8*128 + 4*j + c%4] |= (uint8_t)((c%16 < 8 ? v & 15 : v >> 4) << (c%8 >= 4 ? 4 : 0)); } }
            else if (m == 707) { const block_q2_0 *b = (const block_q2_0 *)(wq + (r*(nkt/2) + kt/2)*18); if (!(kt&1)) memcpy(s + nkt*256 + kt/2*64 + 2*hp, &b->d, 2);
                for (int c = 0; c < 32; c++) s[kt*256 + c/16*128 + 4*j + c%4] |= (uint8_t)(q2_0_qu_host(b, (int)(kt&1)*32 + c) << (2*(c/4%4))); }
            else { const block_q1_0 *b = (const block_q1_0 *)(wq + (r*(nkt/4) + kt/4)*18); uint8_t *x = s + kt*(m == 687 ? 256 : 192); float d = sc3_fp16_to_f32(b->d); if (m == 687) memcpy(x + 128 + 4*j, &d, 4); else memcpy(x + 128 + 2*j, &b->d, 2);
                for (int c = 0; c < 32; c++) x[4*j + c%4] |= (uint8_t)(q1_0_bit_host(b, (int)(kt%4)*32 + c) << (c/4)); } } }
}
/* 649 strip, as host_main.c writes it */
static void pack_649(uint8_t *blob, const uint8_t *wq, uint64_t R, uint64_t K) {
    const uint64_t nkt = K/32, nb = K/256, rp = R/NTH, nt = (rp+31)/32;
    for (uint64_t r = 0; r < R; r++) { uint64_t j = r%rp%32; uint8_t *s = blob + (r/rp*nt + r%rp/32)*nkt*536; int hp = j < 16 ? 2*(int)j : 2*((int)j-16)+1;
        for (uint64_t b = 0; b < nb; b++) { const block_iq3_s *q = (const block_iq3_s *)(wq + (r*nb+b)*110); uint8_t *x = s + nkt*512 + b*192; memcpy(x + 2*hp, &q->d, 2); for (int i = 0; i < 4; i++) x[64 + 32*i + j] = q->scales[i];
            for (int e = 0; e < 256; e++) { int c = e%32; s[(b*8+e/32)*512 + 128*(c/8) + 4*j + c%4] |= (uint8_t)(iq3s_nib_host(q, e/32, c) << (c%8 >= 4 ? 4 : 0)); } } }
}
/* 646 and 733 strips, as host_main.c writes them */
static void pack_nibble_strips(int m, uint8_t *blob, const uint8_t *wq, uint64_t R, uint64_t K) {
    const uint64_t nkt = K/32, nb = K/256, rp = R/NTH, nt = (rp+31)/32, bb = m == 646 ? 136 : 144;
    for (uint64_t r = 0; r < R; r++) { uint64_t j = r%rp%32; uint8_t *s = blob + (r/rp*nt + r%rp/32)*nkt*strip_tile(m);
        for (uint64_t kt = 0; kt < nkt; kt++) { const uint8_t *q = wq + (r*nb + kt/8)*bb; int sb = (int)(kt%8);
            const uint8_t *qs; uint8_t *w = s + kt*512 + 4*j; int hp = j < 16 ? 2*(int)j : 2*((int)j-16)+1;
            if (m == 646) { const block_iq4_xs *b = (const block_iq4_xs *)q; qs = b->qs + sb*16; s[nkt*512 + kt*32 + j] = (uint8_t)((((b->scales_l[sb/2] >> (4*(sb%2))) & 15) | (((b->scales_h >> (2*sb)) & 3) << 4)) - 32); if (!sb) memcpy(s + nkt*544 + kt/8*64 + 2*hp, &b->d, 2); }
            else { const block_q4_K *b = (const block_q4_K *)q; uint8_t c, mn; get_scale_min_k4_host(sb, b->scales, &c, &mn); qs = b->qs + sb/2*32; uint8_t *x = s + nkt*512 + kt/2*128 + (kt&1)*32 + j; x[0] = c; x[64] = mn; if (!sb) { uint8_t *d = s + nkt*576 + kt/8*128 + 4*j; memcpy(d, &b->d, 2); memcpy(d+2, &b->dmin, 2); } }
            for (int c = 0; c < 32; c++) { uint8_t v = m == 646 ? (c < 16 ? qs[c] & 15 : qs[c-16] >> 4) : (sb&1 ? qs[c] >> 4 : qs[c] & 15); w[128*(c/8) + c%4] |= (uint8_t)(v << (c%8 >= 4 ? 4 : 0)); } } }
}
static int pack_slice(const place *p, const uint8_t *src, uint8_t *dst) {
    const uint64_t R = p->R, K = p->K; const int m = p->layout; memset(dst, 0, p->bytes);
    if (m == L_RAW || m == 510) memcpy(dst, src, p->native);
    else if (m == L_HC) return sc3_hc_pack_down(dst, src, (uint32_t)R);
    else if (m == 670) sc3_write_blob_670(dst, src, R, K, NTH);
    else if (m == 647) sc3_write_blob_647(dst, src, R, K, NTH);
    else if (m == 701 && p->native == R*K*4) { uint16_t *h = malloc(R*K*2); if (!h) return 1; for (uint64_t i = 0; i < R*K; i++) { uint32_t u; memcpy(&u, src + 4*i, 4); if (u & 0xFFFF) { free(h); return 1; } h[i] = (uint16_t)(u >> 16); } sc3_write_blob_701(dst, (const uint8_t *)h, R, K, NTH); free(h); }
    else if (m == 701) sc3_write_blob_701(dst, src, R, K, NTH);
    else if (m == 702) sc2_write_blob_702(dst, (const float *)src, (int)R, (int)K, (int)NTH);
    else if (m == 649) pack_649(dst, src, R, K);
    else if (m == 628) sc2_write_blob_628(dst, src, (int)R, (int)K, (int)NTH);
    else if (m == 731) sc3_write_blob_731(dst, src, R, K, NTH);
    else if (m == 650) sc3_write_blob_650(dst, src, R, K, NTH);
    else if (m == 700 || m == 719 || (m >= 684 && m <= 688) || m == 707) pack_small(m, dst, src, R, K);
    else if (m == 646 || m == 733) pack_nibble_strips(m, dst, src, R, K);
    else { const uint64_t nb = K/256, rp = R/NTH, nt = (rp+31)/32, st = nb*8*strip_tile(m);
#ifndef PK_SLOW /* test: weight by weight */
        if (tp_pack(m, src, dst, R, nb, rp, nt, st)) return 0;
#endif
        for (uint64_t r = 0; r < R; r++) for (uint64_t b = 0; b < nb; b++) (m >= 765 && m <= 769 ? iq2_pack : m == 761 || m == 762 ? iq3_pack : pk_pack_host)((uint32_t)m, src, r*nb+b, dst + (r/rp*nt + r%rp/32)*st, nb, b, (uint32_t)(r%rp%32)); }
    return 0;
}
/* ---- read-back from the layout text, separate from the packers ---- */
static float hf(const uint8_t *p) { uint16_t h; memcpy(&h, p, 2); return sc3_fp16_to_f32(h); }
static int invx[256], invs[1024];
static float read_back(const place *p, const uint8_t *blob, uint64_t r, uint64_t c) {
    static const float V2[6] = {-43,-25,-8,8,25,43}, NL[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113}; static const int SL[4] = {0,2,1,3};
    const int m = p->layout; const uint64_t K = p->K, nkt = K/32, nb = K/256, kt = c/32, b = c/256, rp = p->R/NTH; const int cc = (int)(c%32), t = (int)(kt%8);
    if (m == L_RAW) { float f; memcpy(&f, blob + 4*c, 4); return f; }
    if (m == 510) { const uint8_t *q = blob + (r*nkt + kt)*34; return hf(q) * (int8_t)q[2+cc]; }
    if (m == L_HC) { const uint8_t *q = blob + (kt*((p->R+31)/32) + r/32)*1152; float s; memcpy(&s, q + 1024 + r%32*4, 4); return s * (int8_t)q[cc*32 + r%32]; }
    const uint64_t j = r%rp%32; const uint8_t *s = blob + (r/rp*((rp+31)/32) + r%rp/32)*nkt*strip_tile(m); const int hp = j < 16 ? 2*(int)j : 2*((int)j-16)+1;
    if (m == 701) { uint16_t h; memcpy(&h, s + kt*2048 + cc/2*128 + 2*((cc&1)*32 + j), 2); uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f; }
    if (m == 702) { float f; memcpy(&f, s + kt*4096 + cc*128 + 4*j, 4); return f; }
    if (m == 754 || m == 755) { const uint8_t *q = s + kt*(m == 755 ? 768 : 640), *e = q + (m == 755 ? 640 : 512) + 4*j; int v = (q[cc/8*128 + 4*j + cc%4] >> (cc%8 >= 4 ? 4 : 0)) & 15; if (m == 755) v |= ((q[512 + 4*j + cc%4] >> (cc/4)) & 1) << 4; return hf(e)*(float)v + hf(e + 2); }
    if (m == 756) { const uint8_t *q = s + b*6144 + t*768 + 4*j + cc%4, *z = s + nb*6144 + b*512; int g = cc/4, v = g < 6 ? q[128*g] >> 2 : (q[128*(3*g-18)] & 3) | (q[128*(3*g-17)] & 3) << 2 | (q[128*(3*g-16)] & 3) << 4, n = 2*t + (cc >= 16);
        return hf(s + nb*6656 + b*64 + 2*hp) * (float)(int8_t)z[n/4*128 + 4*j + SL[n%4]] * (float)(v > 31 ? v - 64 : v); }
    if (m == 753) return hf(s + nkt*1024 + kt*64 + 2*hp) * (float)(int8_t)s[kt*1024 + (cc/16 + cc%16/4*2)*128 + 4*j + cc%4];
    static const float MX[8] = {0,1,2,3,4,6,8,12};
    if (m == 700) return hf(s + kt*2048 + cc/2*128 + 4*j + 2*(cc&1));
    if (m == 719) { float f; dequantize_row_f8_e4m3((const void *)(s + kt*1024 + cc/4*128 + 4*j + (const int[]){0,2,1,3}[cc%4]), &f, 1); return f; }
    if (m == 687 || m == 688) { const uint8_t *q = s + kt*(m == 687 ? 256 : 192); float d; if (m == 687) memcpy(&d, q + 128 + 4*j, 4); else d = hf(q + 128 + 2*j); return (q[4*j + cc%4] >> (cc/4)) & 1 ? d : -d; }
    if (m == 707) return hf(s + nkt*256 + kt/2*64 + 2*hp) * (float)(((s[kt*256 + cc/16*128 + 4*j + cc%4] >> (cc/4%4*2)) & 3) - 1);
    if (m == 628 || m == 684 || m == 685 || m == 731 || m == 650) { const uint8_t *q = s + kt*(m == 731 ? 768 : m == 650 ? 704 : 512); int v = (q[cc/8*128 + 4*j + cc%4] >> (cc%8 >= 4 ? 4 : 0)) & 15; float x = v&8 ? -MX[v&7] : MX[v&7], d, o;
        if (m == 628) return hf(s + nkt*512 + kt/2*128 + 4*j + 2*(kt&1)) * (float)(v-8);
        if (m == 684) return hf(s + nkt*512 + kt*64 + 2*j) * x;
        if (m == 685) return hf(s + nkt*512 + kt*128 + cc/16*64 + 2*j) * x;
        if (m == 731) { memcpy(&d, q + 512 + 4*j, 4); memcpy(&o, q + 640 + 4*j, 4); return d * (float)v + o; }
        return hf(q + 640 + 2*j) * (float)(v - 16*((q[512 + 4*j + cc%4] >> (cc/4)) & 1)); }
    if (m == 670) { const uint8_t *q = s + kt*896; int g = cc/4; uint64_t L = 4*j + cc%4; int v = ((q[g/2*128+L] >> (4*(g&1))) & 15) | ((q[512 + g/4*128 + L] >> (2*(g&3))) & 3) << 4; return hf(q + 768 + (cc >= 16 ? 64 : 0) + 2*j) * (float)(v-32); }
    if (m == 646 || m == 647 || m == 733) { int v = (s[kt*512 + cc/8*128 + 4*j + cc%4] >> (cc%8 >= 4 ? 4 : 0)) & 15; const uint8_t *q = s + nkt*512;
        if (m == 647) return hf(q + kt*64 + 2*j) * NL[v];
        if (m == 646) return hf(q + nkt*32 + b*64 + 2*hp) * (float)(int8_t)q[kt*32+j] * NL[v];
        const uint8_t *x = q + kt/2*128 + (kt&1)*32 + j, *d = q + nkt*64 + b*128 + 4*j; return hf(d) * (float)x[0] * (float)v - hf(d+2) * (float)x[64]; }
    if (m == 649 || m == 748) { const uint8_t *q = m == 649 ? s + kt*512 : s + (b*32 + t*4)*128; int v = (q[cc/8*128 + 4*j + cc%4] >> (cc%8 >= 4 ? 4 : 0)) & 15; static const float X[8] = {4,12,20,28,36,44,52,62};
        float mag, d; int sc; if (m == 649) { const uint8_t *x = s + nkt*512 + b*192; d = hf(x + 2*hp); sc = (x[64 + t/2*32 + j] >> (4*(t&1))) & 15; mag = (float)(2*(v&7)+1); } else { d = hf(s + nb*33*128 + b*64 + 2*hp); sc = (s[nb*32*128 + b*128 + 4*j + SL[t&3]] >> (t>>2)*4) & 15; mag = 0.25f*X[v&7]; }
        return d * (float)(2*sc+1) * (v&8 ? -mag : mag); }
    if (m == 765 || m == 768) { /* the layout text in sc3_iq2_loops.inc; the label's grid entry by search, the signs from the stored bits */
        const uint8_t *w = s + (b*16 + t*2)*128 + 4*j + SL[cc/8], l = w[0], S66 = m == 768; uint8_t x = (uint8_t)(w[128] ^ l ^ iq2_765_tab[l]); uint32_t u; if (!S66) memcpy(&u, s + (nb*16 + b)*128 + 4*j, 4);
        else { x &= 127; x |= (uint8_t)(__builtin_parity(x) << 7); u = 0; for (int i = 0; i < 4; i++) u |= (uint32_t)(s[(b*16 + t*2 + 1)*128 + 4*j + i] >> 7) << (4*t + i); }
        int e = 0; while (e < 256 && iq2_765_label[e] != l) e++; if (e == 256) return NAN;
        const float g = ((const uint8_t *)(iq2xxs_grid + e))[cc%8]; return hf(s + nb*(S66 ? 2048 : 2176) + b*64 + 2*hp) / 8.f * (float)(2*(u >> 4*t & 15) + 1) * (x >> iq2_765_sbit[cc%8] & 1 ? -g : g); }
    if (m == 766 || m == 767 || m == 769) { /* the same with two scales a tile; a label of 9 bits and 7 signs, or of 10 bits and 8 signs */
        const int S3 = m != 766, S4 = m == 769; const uint64_t bv = S4 ? 20 : S3 ? 18 : 16, L = 4*j + SL[cc/8]; const uint8_t *B = s + b*bv*128, *w = B + (S4 ? t/2*5 + 1 + t%2*2 : S3 ? t/4*9 + 1 + t%4*2 : t*2)*128 + L; uint32_t u; memcpy(&u, s + (nb*bv + b*2 + (cc >= 16))*128 + 4*j, 4);
        const int l = w[0] | (S4 ? (B[t/2*640 + L] >> 4*(t%2) & 15) << 8 : S3 ? (B[t/4*1152 + L] >> 2*(t%4) & 3) << 8 : (w[128] >> 7) << 8), n = S3 ? 1024 : 512; uint8_t x = (uint8_t)(w[128] ^ l ^ (S3 ? iq2_s_tab((uint32_t)m, (uint32_t)l) : iq2_766_tab[l])); int e = 0; while (e < n && (S4 ? iq2_769_label : S3 ? iq2_767_label : iq2_766_label)[e] != l) e++; if (e == n) return NAN;
        if (!S3) { x &= 127; x |= (uint8_t)(__builtin_parity(x) << 7); } const float g = S3 ? ((const uint8_t *)(iq2s_grid + e))[cc%8] : ((const uint8_t *)(iq2xs_grid + e))[cc%8];
        return hf(s + nb*(bv + 2)*128 + b*64 + 2*hp) / 8.f * (float)(2*(u >> 4*t & 15) + 1) * (x >> iq2_766_sbit[cc%8] & 1 ? -g : g); }
    if (m == 761 || m == 762) { /* the layout text in sc3_iq3_loops.inc, undone bit by bit */
        const int v = cc/16, L = 4*(int)j + cc%16/4, k = cc%4, S3 = m == 762; const uint64_t bv = S3 ? 28 : 24; const uint8_t *B = s + b*bv*128, *w = B + (S3 ? (t/2*7 + 1 + t%2*3) : t*3)*128; uint32_t u; memcpy(&u, s + (nb*bv + b)*128 + 4*j, 4);
        const int sc = (int)((u >> 1 | u << 31) >> 4*t & 15), l = w[128*v + L], ex = S3 ? B[t/2*896 + L] >> (4*v + t%2) : 0, b8 = ex & 1, b9 = ex >> 2 & 1, g = (S3 ? iq3_762_tab : iq3_761_tab)[l], f = l ^ (b8 ? 0x11 : 0) ^ (b9 ? 0x44 : 0);
        const int e = S3 ? l | b8 << 8 | b9 << 9 : l; int ge = -1; for (int i = 0; i < (S3 ? 512 : 256) && ge < 0; i++) if ((S3 ? iq3_762_label[i] : iq3xxs_label[i]) == e) ge = i; if (ge < 0) return NAN;
        const float mag = S3 ? (float)((const uint8_t *)(iq3s_grid + ge))[k] : 0.25f*(float)((const uint8_t *)(iq3xxs_grid + ge))[k];
        const int inq = S3 ? k >> 1 : k & 1, hi = S3 ? k & 1 : k >> 1, word = inq ? (g & 0x33) | (f & 0xCC) : (f & 0x33) | (g & 0xCC); uint32_t z; memcpy(&z, w + 256 + 4*j, 4);
        z = 2*v + inq == 0 ? z : 2*v + inq == 1 ? z >> 2 : 2*v + inq == 2 ? z << 2 : z << 4 | z >> 28; const int bit = hi ? 3 : 4, neg = ((int)(z >> (8*(cc%16/4) + bit)) ^ word >> bit) & 1;
        return hf(s + nb*(bv + 1)*128 + b*64 + 2*hp) * (float)(2*sc + 1) * (neg ? -mag : mag); }
    const uint64_t bv = pk_bv((uint32_t)m), wv = pk_wv((uint32_t)m), sv = pk_sv((uint32_t)m); const uint8_t *B = s + b*bv*128, *w = B + t*wv*128, *S = s + nb*bv*128 + b*sv*128 + 4*j, *Dd = s + nb*(bv+sv)*128 + b*(m == 741 || m == 752 ? 128 : 64) + 2*hp;
    const float d = hf(Dd);
    if (m == 750 || m == 751) { int v = cc/16, q = cc%16/4, k = 4*v + cc%4; uint64_t L = 4*j + q; int l = w[v*128+L], sc = (S[SL[t&3]] >> (t>>2)*4) & 15; float mag;
        if (m == 750) mag = 0.25f * ((const uint8_t *)(iq3xxs_grid + invx[l]))[cc%4]; else { l |= ((B[(24 + t/2)*128 + L] >> (4*(t&1) + 2*v)) & 3) << 8; mag = ((const uint8_t *)(iq3s_grid + invs[l]))[cc%4]; }
        return d * (float)(2*sc+1) * ((w[256+L] >> k) & 1 ? -mag : mag); }
    if (m == 747) { const uint64_t L = 4*j + cc/8; float g = ((const uint8_t *)(iq2xxs_grid + w[L]))[cc%8]; return d / 8.f * (float)(2*((S[SL[t&3]] >> (t>>2)*4) & 15) + 1) * ((w[128+L] >> (cc%8)) & 1 ? -g : g); }
    if (m == 763 || m == 764) { static const uint8_t at[4] = {0,2,1,3}; const uint64_t L = 4*j + at[cc/8]; const int k = cc%8, n = 2*t + (cc >= 16); const uint8_t lo = w[L], sb = w[128+L]; const int p = __builtin_parity(sb & 127);
        const uint32_t ix = m == 763 ? lo | (uint32_t)(sb >> 7) << 8 : lo | (uint32_t)(B[(16 + t/4)*128 + L] >> (2*(t&3)) & 3) << 8; const float g = m == 763 ? ((const uint8_t *)(iq2xs_grid + ix))[k] : ((const uint8_t *)(iq2s_grid + ix))[k];
        const int neg = m == 763 && k == 7 ? p : sb >> k & 1; return d / 8.f * (float)(2*((S[n/8*128 + SL[n&3]] >> (n/4&1)*4) & 15) + 1) * (neg ? -g : g); }
    if (m == 757 || m == 758) { const int h = cc%16/4, p = cc%4, c = cc >= 16, full = (h&1) == c, n = 2*t + c; const uint64_t L = 4*j + h; const uint8_t me = w[128*c + L], mate = w[128*c + 4*j + (h^1)];
        const int odd = ((full ? me : mate) >> 6) & 1, lab = me & 63; int r = -1, y = 0; for (int i = 0; i < 81; i++) if (((i/27 + i/9%3 + i/3%3 + i%3) & 1) == odd && ++r == lab) { y = i / (int[]){27,9,3,1}[p] % 3; break; }
        const int bit = 5*t + (p == 2 ? 4 : 2*c + p), neg = p == 3 ? me >> 7 : p == 2 && !full ? (me >> 6) & 1 : (B[(16 + bit/8)*128 + L] >> (bit%8)) & 1; const float g = (float[]){8,25,43}[y];
        return d / 8.f * (float)(2*((S[n/8*128 + SL[n&3]] >> (n/4&1)*4) & 15) + 1) * (neg ? -g : g); }
    const int k = 2*(cc%16/4) + (cc >= 16); const uint64_t L = 4*j + cc%4;
    if (m == 752) { int v = ((w[k/2*128+L] >> (4*(k&1))) & 15) | ((w[512+L] >> k) & 1) << 4; return d * (float)(S[t/4*128 + SL[t&3]] * v) - hf(Dd+64) * (float)S[(2 + t/4)*128 + SL[t&3]]; }
    if (m >= 741 && m <= 743) { const int v = (w[(k/4)*128 + L] >> (2*(k&3))) & 3, n = 2*t + (cc >= 16); int x;
        if (m == 741) { x = S[n/4*128 + SL[n&3]]; return d * (float)((x&15)*v) - hf(Dd+64) * (float)(x>>4); }
        if (m == 742) x = S[SL[t&3]] >> (t/4*4); else { x = S[n/8*128 + SL[n&3]] >> (n/4&1)*4; if (cc%16 >= 8) x = (x&7) | ((S[256 + SL[n&3]] >> ((n/4&1)*4 + 3 - n/8)) & 1) << 3; }
        return d * (float)(2*(x&7)+1) * ((float)(v-1) + (x&8 ? -0.125f : 0.125f)); }
    const int a = w[L], q = w[128+L], z = w[256+L], v = k == 0 ? a&7 : k == 1 ? a>>3&7 : k == 2 ? q&7 : k == 3 ? q>>3&7 : k == 4 ? z&7 : k == 5 ? z>>3&7 : k == 6 ? a>>6 | (q>>6&1)<<2 : q>>7 | (z>>6)<<1, n = 2*t + (cc >= 16);
    if (m == 740) return d * (float)((int8_t)S[n/4*128 + SL[n&3]] * (v-4));
    if (m == 746) return d / 8.f * (float)(2*((S[SL[t&3]] >> (t>>2)*4) & 15) + 1) * V2[v];
    return d / 8.f * (float)(2*((S[n/8*128 + SL[n&3]] >> (n/4&1)*4) & 15) + 1) * V2[v];
}
static void ggml_row(uint32_t ty, const uint8_t *q, float *y, int64_t K) {
    switch (ty) { case 0: memcpy(y, q, (size_t)K*4); break; case 8: dequantize_row_q8_0((const void *)q, y, K); break; case 11: dequantize_row_q3_K((const void *)q, y, K); break; case 12: dequantize_row_q4_K((const void *)q, y, K); break; case 13: dequantize_row_q5_K((const void *)q, y, K); break; case 14: dequantize_row_q6_K((const void *)q, y, K); break;
        case 1: for (int64_t i = 0; i < K; i++) y[i] = hf(q + 2*i); break; case 2: dequantize_row_q4_0((const void *)q, y, K); break; case 3: dequantize_row_q4_1((const void *)q, y, K); break; case 7: dequantize_row_q5_1((const void *)q, y, K); break; case 6: dequantize_row_q5_0((const void *)q, y, K); break; case 10: dequantize_row_q2_K((const void *)q, y, K); break; case 17: dequantize_row_iq2_xs((const void *)q, y, K); break;
        case 19: dequantize_row_iq1_s((const void *)q, y, K); break; case 29: dequantize_row_iq1_m((const void *)q, y, K); break; case 39: dequantize_row_mxfp4((const void *)q, y, K); break; case 40: dequantize_row_nvfp4((const void *)q, y, K); break; case 41: dequantize_row_q1_0((const void *)q, y, K); break; case 42: dequantize_row_q2_0((const void *)q, y, K); break; case 43: dequantize_row_f8_e4m3((const void *)q, y, K); break;
        case 16: dequantize_row_iq2_xxs((const void *)q, y, K); break; case 18: dequantize_row_iq3_xxs((const void *)q, y, K); break; case 20: dequantize_row_iq4_nl((const void *)q, y, K); break; case 21: dequantize_row_iq3_s((const void *)q, y, K); break; case 22: dequantize_row_iq2_s((const void *)q, y, K); break; case 23: dequantize_row_iq4_xs((const void *)q, y, K); break;
        case 30: for (int64_t i = 0; i < K; i++) { uint32_t u = (uint32_t)(q[2*i] | q[2*i+1] << 8) << 16; memcpy(y+i, &u, 4); } break; default: abort(); }
}
/* F32 matrices whose weights all fit BF16 exactly: place_of stores them as BF16 */
static void find_f16b(const sc3_gguf_t *g, const uint8_t *map) {
    for (uint64_t k = 0; k < g->n_tensors; k++) { const sc3_tensor_t *t = g->tensors + k; if (t->type_id || t->repacked || t->ndims < 2 || t->dims[0] % 256 || t->nbytes > (256u<<20)) continue;
        const uint32_t *u = (const uint32_t *)(map + t->file_offset); uint32_t lo = 0, any = 0; for (uint64_t j = 0; j < t->nbytes/4; j++) { lo |= u[j] & 0xFFFF; any |= u[j]; }
        g_nf32++; if (!lo && any && g_nf16b < 256) g_f16b[g_nf16b++] = t; } /* all zero = a header-only file: unknown, stays F32 */
}
static int block_no(const char *n) { int b; return sscanf(n, "blk.%d.", &b) == 1 ? b : -1; }
