/* Q1-2 independent validator (host-only; links NO sc3_repack code).
 *
 * Own GGUF parser, own trait table (pinned against upstream
 * ggml-common.h/ggml.c by the generated trait test in
 * sc3_q1b_negative.py), own integer fp16 conversions, own inverse
 * readers for every Q1-2 pack mode. Per tensor: poisoned destination
 * chunks, pack-dequant vs native-dequant compare (bit-exact except
 * 670, which is codes+dv-bits exact plus the recorded 1e-3*maxref
 * float tolerance of the Phase-1 validator), pad-lane zero asserts.
 *
 * Modes:
 *   --selftest-traits
 *   --census --shard-list a,b,... --out F
 *   --validate --shard-list a,b,... --manifest2 M --pack-dir D
 *              [--slices all|sample8]
 */
#define _POSIX_C_SOURCE 200809L
#define _GNU_SOURCE 1
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <math.h>
/* Q1-3 stream-all only: frozen writers (in-memory repack; inverse
 * readers above remain this tool's own). --validate/--census paths
 * never call these. */
#include "sc3_repack.h"
#include "sc2_writers.h"

static int fail2(const char *field, const char *detail) {
    fprintf(stderr, "SC3Q1BVALIDATE_REFUSE field=%s detail=%s\n", field, detail);
    return 2;
}

/* ---------------- own trait table (generated-test pinned) ---------------- */
typedef struct { uint32_t id; uint32_t blck; uint32_t bytes; const char *name; } trait_t;
static const trait_t TRAITS[] = {
    {0,1,4,"F32"},{1,1,2,"F16"},{2,32,18,"Q4_0"},{3,32,20,"Q4_1"},
    {6,32,22,"Q5_0"},{7,32,24,"Q5_1"},{8,32,34,"Q8_0"},{9,32,36,"Q8_1"},
    {10,256,84,"Q2_K"},{11,256,110,"Q3_K"},{12,256,144,"Q4_K"},{13,256,176,"Q5_K"},
    {14,256,210,"Q6_K"},{15,256,292,"Q8_K"},{16,256,66,"IQ2_XXS"},{17,256,74,"IQ2_XS"},
    {18,256,98,"IQ3_XXS"},{19,256,50,"IQ1_S"},{20,32,18,"IQ4_NL"},{21,256,110,"IQ3_S"},
    {22,256,82,"IQ2_S"},{23,256,136,"IQ4_XS"},{24,1,1,"I8"},{25,1,2,"I16"},
    {26,1,4,"I32"},{27,1,8,"I64"},{28,1,8,"F64"},{29,256,56,"IQ1_M"},
    {30,1,2,"BF16"},{34,256,54,"TQ1_0"},{35,256,66,"TQ2_0"},
    {39,32,17,"MXFP4"},{40,64,36,"NVFP4"},{41,128,18,"Q1_0"},{42,64,18,"Q2_0"},
    {43,1,1,"F8_E4M3"},
};
static const trait_t *trait_of(uint32_t id) {
    for (size_t i = 0; i < sizeof(TRAITS)/sizeof(TRAITS[0]); i++)
        if (TRAITS[i].id == id) return &TRAITS[i];
    return NULL;
}
static const char *type_name_of(uint32_t id) {
    const trait_t *t = trait_of(id);
    return t ? t->name : "UNKNOWN";
}

/* ---------------- own fp16 conversions (integer code) ---------------- */
static float h2f_own(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t frac = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0x1Fu) {
        bits = sign | 0x7F800000u | (frac << 13);
        if (frac) bits |= 0x00400000u;
    } else if (exp == 0) {
        if (!frac) bits = sign;
        else {
            int e = -14;
            uint32_t f = frac;
            while (!(f & 0x400u)) { f <<= 1; e--; }
            f &= 0x3FFu;
            bits = sign | ((uint32_t)(e + 127) << 23) | (f << 13);
        }
    } else {
        bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    float f; memcpy(&f, &bits, 4); return f;
}
static uint16_t f2h_rne_own(float fv) {
    uint32_t x; memcpy(&x, &fv, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = (int)((x >> 23) & 0xFFu) - 127;
    uint32_t frac = x & 0x7FFFFFu;
    if (exp == 128) return (uint16_t)(sign | 0x7C00u | (frac ? 0x200u : 0));
    if (exp > 15) return (uint16_t)(sign | 0x7C00u);
    if (exp >= -14) {
        uint32_t h = sign | ((uint32_t)(exp + 15) << 10) | (frac >> 13);
        uint32_t rem = frac & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) h++;
        return (uint16_t)h;
    }
    if (exp < -24) return (uint16_t)sign;
    uint32_t m = frac | 0x800000u;
    int shift = (-14 - exp) + 13;
    uint32_t h = sign | (m >> shift);
    uint32_t rem = m & ((1u << shift) - 1u);
    uint32_t halfway = 1u << (shift - 1);
    if (rem > halfway || (rem == halfway && (h & 1u))) h++;
    return (uint16_t)h;
}
static float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f;
}

/* ---------------- own GGUF parser ---------------- */
typedef struct {
    char name[160];
    uint32_t ndims, type_id;
    uint64_t dims[4];
    uint64_t nbytes;
    uint64_t file_offset; /* absolute */
} vtensor_t;
typedef struct {
    vtensor_t *tensors;
    uint64_t n_tensors;
    uint64_t alignment, data_start, file_size;
    int has_split;
    int64_t split_no, split_count, split_tensors_count;
    uint8_t *map;
} vgguf_t;

typedef struct { const uint8_t *p; const uint8_t *end; } vrdr_t;
static int vr_bytes(vrdr_t *r, uint8_t *dst, uint64_t n) {
    if ((uint64_t)(r->end - r->p) < n) return -1;
    memcpy(dst, r->p, (size_t)n); r->p += n; return 0;
}
static int vr_u32(vrdr_t *r, uint32_t *v) {
    uint8_t b[4]; if (vr_bytes(r, b, 4)) return -1;
    *v = (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
    return 0;
}
static int vr_u64(vrdr_t *r, uint64_t *v) {
    uint8_t b[8]; if (vr_bytes(r, b, 8)) return -1;
    uint64_t x = 0; for (int i = 7; i >= 0; i--) x = (x << 8) | b[i];
    *v = x; return 0;
}
static int vr_str(vrdr_t *r, char *buf, size_t cap) {
    uint64_t n; if (vr_u64(r, &n) || n >= cap) return -1;
    if (vr_bytes(r, (uint8_t *)buf, n)) return -1;
    buf[n] = 0; return 0;
}
static int vr_skip(vrdr_t *r, uint32_t vt, int depth) {
    static const uint64_t sz[13] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
    if (vt == 8) { /* string: u64 length + bytes */
        uint64_t n; if (vr_u64(r, &n)) return -1;
        if ((uint64_t)(r->end - r->p) < n) return -1;
        r->p += n; return 0; }
    if (vt == 9) {
        if (depth > 0) return -1;
        uint32_t et; uint64_t len;
        if (vr_u32(r, &et) || vr_u64(r, &len)) return -1;
        if (et == 8) {
            for (uint64_t i = 0; i < len; i++) if (vr_skip(r, 8, 1)) return -1;
            return 0;
        }
        if (et > 12) return -1;
        __uint128_t tot = (__uint128_t)sz[et] * len;
        if (tot > (uint64_t)(r->end - r->p)) return -1;
        r->p += (uint64_t)tot; return 0;
    }
    if (vt > 12) return -1;
    if ((uint64_t)(r->end - r->p) < sz[vt]) return -1;
    r->p += sz[vt]; return 0;
}
static int vr_int(vrdr_t *r, uint32_t vt, int64_t *out) {
    uint8_t b[8];
    switch (vt) {
    case 0: if (vr_bytes(r, b, 1)) return -1; *out = b[0]; return 0;
    case 1: if (vr_bytes(r, b, 1)) return -1; *out = (int8_t)b[0]; return 0;
    case 2: if (vr_bytes(r, b, 2)) return -1; *out = (uint16_t)(b[0] | (b[1] << 8)); return 0;
    case 3: if (vr_bytes(r, b, 2)) return -1; *out = (int16_t)(b[0] | (b[1] << 8)); return 0;
    case 4: { uint32_t v; if (vr_u32(r, &v)) return -1; *out = v; return 0; }
    case 5: { uint32_t v; if (vr_u32(r, &v)) return -1; *out = (int32_t)v; return 0; }
    case 10: { uint64_t v; if (vr_u64(r, &v)) return -1; if (v > (uint64_t)INT64_MAX) return -1; *out = (int64_t)v; return 0; }
    case 11: { uint64_t v; if (vr_u64(r, &v)) return -1; *out = (int64_t)v; return 0; }
    default: return -1;
    }
}
static int v_parse(const char *path, vgguf_t *g, char *err, size_t cap) {
    memset(g, 0, sizeof *g);
    int fd = open(path, O_RDONLY);
    if (fd < 0) { snprintf(err, cap, "open_failed %s", path); return -1; }
    struct stat st;
    if (fstat(fd, &st)) { snprintf(err, cap, "stat_failed"); close(fd); return -1; }
    g->file_size = (uint64_t)st.st_size;
    g->map = mmap(NULL, (size_t)g->file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (g->map == MAP_FAILED) { snprintf(err, cap, "mmap_failed"); return -1; }
    vrdr_t r = { g->map, g->map + g->file_size };
    uint8_t magic[4];
    if (vr_bytes(&r, magic, 4) || memcmp(magic, "GGUF", 4)) { snprintf(err, cap, "magic_bad"); return -1; }
    uint32_t ver; if (vr_u32(&r, &ver) || ver != 3) { snprintf(err, cap, "version_bad %u", ver); return -1; }
    uint64_t nt = 0, nkv = 0;
    if (vr_u64(&r, &nt) || vr_u64(&r, &nkv)) { snprintf(err, cap, "header_truncated"); return -1; }
    if (nt > 100000) { snprintf(err, cap, "tensor_count_implausible"); return -1; }
    uint64_t align = 32;
    for (uint64_t i = 0; i < nkv; i++) {
        char key[512]; uint32_t vt;
        if (vr_str(&r, key, sizeof key) || vr_u32(&r, &vt)) { snprintf(err, cap, "kv_truncated"); return -1; }
        if (!strcmp(key, "general.alignment")) {
            if (vt != 4) { snprintf(err, cap, "alignment_type %u", vt); return -1; }
            if (vr_u32(&r, (uint32_t *)&align)) { snprintf(err, cap, "alignment_read"); return -1; }
        } else if (!strcmp(key, "split.no") || !strcmp(key, "split.count") || !strcmp(key, "split.tensors.count")) {
            int64_t v;
            if (vr_int(&r, vt, &v)) { snprintf(err, cap, "split_kv_bad %s type=%u", key, vt); return -1; }
            g->has_split = 1;
            if (!strcmp(key, "split.no")) g->split_no = v;
            else if (!strcmp(key, "split.count")) g->split_count = v;
            else g->split_tensors_count = v;
        } else if (vr_skip(&r, vt, 0)) { snprintf(err, cap, "kv_skip_fail key=%s", key); return -1; }
    }
    if (!align || align > 65536 || (align & (align - 1))) { snprintf(err, cap, "alignment_invalid %llu", (unsigned long long)align); return -1; }
    g->alignment = align;
    g->tensors = calloc(nt ? nt : 1, sizeof(vtensor_t));
    g->n_tensors = nt;
    uint64_t offs[100000];
    (void)offs;
    for (uint64_t i = 0; i < nt; i++) {
        vtensor_t *t = &g->tensors[i];
        uint32_t nd = 0, tid = 0; uint64_t off = 0;
        if (vr_str(&r, t->name, sizeof t->name) || vr_u32(&r, &nd)) { snprintf(err, cap, "tensor_info_truncated"); return -1; }
        if (nd > 4) { snprintf(err, cap, "ndims_invalid %s", t->name); return -1; }
        t->ndims = nd;
        for (uint32_t d = 0; d < nd; d++) if (vr_u64(&r, &t->dims[d])) { snprintf(err, cap, "dims_truncated"); return -1; }
        if (vr_u32(&r, &tid) || vr_u64(&r, &off)) { snprintf(err, cap, "tensor_type_truncated"); return -1; }
        t->type_id = tid;
        for (uint64_t j = 0; j < i; j++)
            if (!strcmp(g->tensors[j].name, t->name)) { snprintf(err, cap, "duplicate_name %s", t->name); return -1; }
        const trait_t *tr = trait_of(tid);
        if (!tr) { snprintf(err, cap, "unmapped_type %s type=%u", t->name, tid); return -1; }
        __uint128_t elems = 1;
        for (uint32_t d = 0; d < nd; d++) {
            if (!t->dims[d]) { snprintf(err, cap, "zero_dim %s", t->name); return -1; }
            elems *= t->dims[d];
        }
        if (nd == 0) elems = 1;
        if (tr->blck > 1 && elems % tr->blck) { snprintf(err, cap, "elems_not_multiple_of_block %s", t->name); return -1; }
        __uint128_t nb = elems / tr->blck * tr->bytes;
        if (nb > UINT64_MAX) { snprintf(err, cap, "nbytes_overflow %s", t->name); return -1; }
        t->nbytes = (uint64_t)nb;
        if (align && (off % align)) { snprintf(err, cap, "offset_alignment %s", t->name); return -1; }
        /* stash relative offset; absolute after data_start known */
        t->file_offset = off;
    }
    uint64_t header_end = (uint64_t)(r.p - g->map);
    uint64_t ds = (header_end + align - 1) / align * align;
    if (ds > g->file_size) { snprintf(err, cap, "data_start_past_eof"); return -1; }
    g->data_start = ds;
    for (uint64_t i = 0; i < nt; i++) {
        __uint128_t fo = (__uint128_t)ds + g->tensors[i].file_offset;
        if (fo + g->tensors[i].nbytes > g->file_size) { snprintf(err, cap, "span_past_eof %s", g->tensors[i].name); return -1; }
        g->tensors[i].file_offset = (uint64_t)fo;
    }
    /* sorted span overlap/gap (own implementation) */
    {
        uint64_t *idx = malloc((nt ? nt : 1) * sizeof *idx);
        for (uint64_t i = 0; i < nt; i++) idx[i] = i;
        for (uint64_t i = 1; i < nt; i++) {
            uint64_t v = idx[i], j = i;
            while (j > 0 && g->tensors[idx[j-1]].file_offset > g->tensors[v].file_offset) { idx[j] = idx[j-1]; j--; }
            idx[j] = v;
        }
        uint64_t prev_end = 0; int have = 0;
        for (uint64_t ii = 0; ii < nt; ii++) {
            vtensor_t *t = &g->tensors[idx[ii]];
            uint64_t start = t->file_offset - ds;
            uint64_t end = start + t->nbytes;
            if (have) {
                if (start < prev_end) { snprintf(err, cap, "span_overlap %s", t->name); free(idx); return -1; }
                uint64_t allowed = (prev_end + align - 1) / align * align;
                if (start > allowed) { snprintf(err, cap, "span_gap %s", t->name); free(idx); return -1; }
            }
            prev_end = end; have = 1;
        }
        free(idx);
    }
    return 0;
}

/* ---------------- mode/shape from tensor (own table) ---------------- */
static uint32_t tb_of(uint32_t mode) {
    switch (mode) {
    case 628: return 576; case 731: return 768; case 670: return 896;
    case 647: return 576; case 650: return 704; case 701: return 2048; case 702: return 4096;
    default: return 0;
    }
}
#define VMODE_NONE 0xFFFFFFFFu
#define VMODE_RAW 0xFFFFFFFEu
static uint32_t vmode_of(const vtensor_t *t) {
    if (t->type_id == 0 && t->ndims == 1) return VMODE_RAW;
    uint32_t m;
    switch (t->type_id) {
    case 20: m = 647; break; case 6: m = 650; break; case 14: m = 670; break;
    case 8: m = 510; break; case 30: m = 701; break; case 2: m = 628; break;
    case 3: m = 731; break; case 0: m = 702; break;
    default: return VMODE_NONE;
    }
    if (t->ndims >= 2 && (t->dims[0] % 32)) return VMODE_NONE;
    return m;
}
static uint64_t vpack_bytes(uint32_t mode, const vtensor_t *t, uint64_t *Rs, uint64_t *Ks, uint64_t *ns) {
    uint64_t K = t->ndims >= 2 ? t->dims[0] : 1;
    uint64_t R = t->ndims >= 2 ? t->dims[1] : t->dims[0];
    uint64_t nsl = t->ndims == 3 ? t->dims[2] : 1;
    *Rs = R; *Ks = K; *ns = nsl;
    if (mode == VMODE_NONE) return t->nbytes;
    if (mode == VMODE_RAW) return t->nbytes;
    if (mode == 510) {
        uint64_t Rp = ((R + 7) / 8) * 8;
        return Rp * (K + (K / 32) * 2) * nsl;
    }
    uint32_t tb = tb_of(mode);
    uint64_t rows_per = (((R + 7) / 8) * 8) / 8;
    uint64_t ntiles = (rows_per + 31) / 32;
    return 8 * ntiles * (K / 32) * tb * nsl;
}

/* ---------------- dequant readers (native + pack) ---------------- */
static const int8_t IQ4NL_LUT[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
static int nib_q4(const uint8_t *qs, int c) {
    return (c < 16) ? (qs[c] & 0xF) : (qs[c - 16] >> 4);
}
static int q6k_code(const uint8_t *blk, int e) {
    int c = e / 128, w = e % 128, g = w / 32, l = w % 32;
    const uint8_t *ql = blk + c * 64, *qh = blk + 128 + c * 32;
    int lo, hi;
    switch (g) {
    case 0: lo = ql[l] & 15; hi = (qh[l] >> 0) & 3; break;
    case 1: lo = ql[l + 32] & 15; hi = (qh[l] >> 2) & 3; break;
    case 2: lo = ql[l] >> 4; hi = (qh[l] >> 4) & 3; break;
    default: lo = ql[l + 32] >> 4; hi = (qh[l] >> 6) & 3; break;
    }
    return lo | (hi << 4);
}
/* native slice -> out rows [r0, r0+nrows) */
static void deq_native(uint32_t mode, const uint8_t *src, uint64_t R, uint64_t K,
                       uint64_t r0, uint64_t nrows, float *out) {
    uint64_t nkt = K / 32, nb = K / 256;
    for (uint64_t rr = 0; rr < nrows; rr++) {
        uint64_t r = r0 + rr;
        float *orow = out + rr * K;
        switch (mode) {
        case 647: case 628: {
            for (uint64_t kt = 0; kt < nkt; kt++) {
                const uint8_t *blk = src + (r * nkt + kt) * 18;
                uint16_t dh; memcpy(&dh, blk, 2);
                float d = h2f_own(dh);
                const uint8_t *qs = blk + 2;
                for (int c = 0; c < 32; c++) {
                    int code = nib_q4(qs, c);
                    orow[kt * 32 + c] = (mode == 647) ? d * (float)IQ4NL_LUT[code] : d * (float)(code - 8);
                }
            }
            break; }
        case 650: {
            for (uint64_t kt = 0; kt < nkt; kt++) {
                const uint8_t *blk = src + (r * nkt + kt) * 22;
                uint16_t dh; memcpy(&dh, blk, 2);
                float d = h2f_own(dh);
                uint32_t qh; memcpy(&qh, blk + 2, 4);
                const uint8_t *qs = blk + 6;
                for (int c = 0; c < 32; c++) {
                    int code = nib_q4(qs, c) | (int)(((qh >> c) & 1u) << 4);
                    orow[kt * 32 + c] = d * (float)(code - 16);
                }
            }
            break; }
        case 731: {
            for (uint64_t kt = 0; kt < nkt; kt++) {
                const uint8_t *blk = src + (r * nkt + kt) * 20;
                uint16_t dh, mh; memcpy(&dh, blk, 2); memcpy(&mh, blk + 2, 2);
                float d = h2f_own(dh), mf = h2f_own(mh);
                const uint8_t *qs = blk + 4;
                for (int c = 0; c < 32; c++)
                    orow[kt * 32 + c] = d * (float)nib_q4(qs, c) + mf;
            }
            break; }
        case 670: {
            for (uint64_t b = 0; b < nb; b++) {
                const uint8_t *blk = src + (r * nb + b) * 210;
                uint16_t dh; memcpy(&dh, blk + 208, 2);
                float df = h2f_own(dh);
                for (int e = 0; e < 256; e++) {
                    int sb = e / 32, lk = e % 32;
                    int si = sb * 2 + (lk >= 16 ? 1 : 0);
                    float sc = (float)(int8_t)blk[192 + si];
                    orow[b * 256 + e] = (df * sc) * (float)(q6k_code(blk, e) - 32);
                }
            }
            break; }
        case 510: {
            for (uint64_t kt = 0; kt < nkt; kt++) {
                const uint8_t *blk = src + (r * nkt + kt) * 34;
                uint16_t dh; memcpy(&dh, blk, 2);
                float d = h2f_own(dh);
                for (int c = 0; c < 32; c++)
                    orow[kt * 32 + c] = d * (float)(int8_t)blk[2 + c];
            }
            break; }
        case 701: {
            const uint16_t *wr = (const uint16_t *)(src + r * K * 2);
            for (uint64_t c = 0; c < K; c++) orow[c] = bf16_to_f32(wr[c]);
            break; }
        case 702: {
            memcpy(orow, src + r * K * 4, (size_t)K * 4);
            break; }
        default: memset(orow, 0, (size_t)K * 4); break;
        }
    }
    (void)R;
}
/* pack slice -> out rows [r0, r0+nrows) */
static void deq_pack(uint32_t mode, const uint8_t *blob, uint64_t R, uint64_t K,
                     uint64_t r0, uint64_t nrows, float *out) {
    uint64_t nth = 8, rows_per = R / nth, ntiles = (rows_per + 31) / 32, nkt = K / 32;
    for (uint64_t rr = 0; rr < nrows; rr++) {
        uint64_t r = r0 + rr;
        uint64_t t = r / rows_per, rem = r % rows_per, ti = rem / 32, j = rem % 32;
        uint64_t segoff = ((t * ntiles + ti) * nkt);
        float *orow = out + rr * K;
        switch (mode) {
        case 647: {
            const uint8_t *seg = blob + segoff * 576;
            for (uint64_t kt = 0; kt < nkt; kt++) {
                const uint8_t *tile = seg + kt * 512;
                uint16_t dh; memcpy(&dh, seg + nkt * 512 + kt * 64 + 2 * j, 2);
                float d = h2f_own(dh);
                for (int c = 0; c < 32; c++) {
                    int i = c / 8, jj = c % 8;
                    uint8_t by = tile[128 * i + 4 * j + (jj & 3)];
                    int code = (jj < 4) ? (by & 15) : (by >> 4);
                    orow[kt * 32 + c] = d * (float)IQ4NL_LUT[code];
                }
            }
            break; }
        case 628: {
            const uint8_t *seg = blob + segoff * 576;
            for (uint64_t kt = 0; kt < nkt; kt++) {
                const uint8_t *tile = seg + kt * 512;
                const uint8_t *scb = seg + nkt * 512 + (kt / 2) * 128 + 2 * (2 * (int)j + (int)(kt & 1));
                uint16_t dh; memcpy(&dh, scb, 2);
                float d = h2f_own(dh);
                for (int c = 0; c < 32; c++) {
                    int i = c / 8, jj = c % 8;
                    uint8_t by = tile[128 * i + 4 * j + (jj & 3)];
                    int code = (jj < 4) ? (by & 15) : (by >> 4);
                    orow[kt * 32 + c] = d * (float)(code - 8);
                }
            }
            break; }
        case 650: {
            for (uint64_t kt = 0; kt < nkt; kt++) {
                const uint8_t *tile = blob + (segoff + kt) * 704;
                uint16_t dh; memcpy(&dh, tile + 640 + 2 * j, 2);
                float d = h2f_own(dh);
                for (int c = 0; c < 32; c++) {
                    int i = c / 8, jj = c % 8;
                    uint8_t by = tile[128 * i + 4 * j + (jj & 3)];
                    int lo = (jj < 4) ? (by & 15) : (by >> 4);
                    int lc = c, g = lc / 4, jjp = lc % 4;
                    int bit = 2 * (lc / 8) + ((lc % 8 >= 4) ? 1 : 0);
                    uint8_t pb = tile[512 + 4 * j + jjp];
                    int hi = ((pb >> bit) & 1) ? 0 : 1;
                    (void)g;
                    orow[kt * 32 + c] = d * (float)((lo | (hi << 4)) - 16);
                }
            }
            break; }
        case 731: {
            for (uint64_t kt = 0; kt < nkt; kt++) {
                const uint8_t *tile = blob + (segoff + kt) * 768;
                float dv, coef;
                memcpy(&dv, tile + 512 + j * 4, 4);
                memcpy(&coef, tile + 640 + j * 4, 4);
                for (int c = 0; c < 32; c++) {
                    int i = c / 8, jj = c % 8;
                    uint8_t by = tile[128 * i + 4 * j + (jj & 3)];
                    int code = (jj < 4) ? (by & 15) : (by >> 4);
                    orow[kt * 32 + c] = dv * (float)code + coef;
                }
            }
            break; }
        case 670: {
            uint64_t nb = K / 256;
            for (uint64_t b = 0; b < nb; b++) {
                for (int e = 0; e < 256; e++) {
                    int kt = b * 8 + e / 32, lk = e % 32;
                    const uint8_t *tile = blob + (segoff + kt) * 896;
                    int g = lk >> 2, pos = (int)(j * 4 + (lk & 3));
                    int lo = (tile[(g >> 1) * 128 + pos] >> ((g & 1) * 4)) & 15;
                    int hi = (tile[512 + (g >> 2) * 128 + pos] >> ((g & 3) * 2)) & 3;
                    int code = lo | (hi << 4);
                    uint16_t dvh;
                    if (lk < 16) memcpy(&dvh, tile + 768 + j * 2, 2);
                    else memcpy(&dvh, tile + 768 + 64 + j * 2, 2);
                    float dv = h2f_own(dvh);
                    orow[b * 256 + e] = dv * (float)(code - 32);
                }
            }
            break; }
        case 701: {
            for (uint64_t kt = 0; kt < nkt; kt++) {
                const uint8_t *tile = blob + (segoff + kt) * 2048;
                for (int c = 0; c < 32; c++) {
                    int cp = c / 2, pp = c % 2;
                    uint16_t hv; memcpy(&hv, tile + cp * 128 + 2 * (pp * 32 + (int)j), 2);
                    orow[kt * 32 + c] = bf16_to_f32(hv);
                }
            }
            break; }
        case 702: {
            for (uint64_t kt = 0; kt < nkt; kt++) {
                const uint8_t *tile = blob + (segoff + kt) * 4096;
                for (int c = 0; c < 32; c++) {
                    float v; memcpy(&v, tile + c * 128 + j * 4, 4);
                    orow[kt * 32 + c] = v;
                }
            }
            break; }
        case 510: {
            uint64_t rowbytes = nkt * 34;
            const uint8_t *row = blob + r * rowbytes;
            for (uint64_t kt = 0; kt < nkt; kt++) {
                const uint8_t *blk = row + kt * 34;
                uint16_t dh; memcpy(&dh, blk, 2);
                float d = h2f_own(dh);
                for (int c = 0; c < 32; c++)
                    orow[kt * 32 + c] = d * (float)(int8_t)blk[2 + c];
            }
            break; }
        default: memset(orow, 0, (size_t)K * 4); break;
        }
    }
}

/* ---------------- JSON helpers (own scanner) ---------------- */
static const char *json_key_pos(const char *obj, const char *key) {
    char pat[64]; snprintf(pat, sizeof pat, "\"%s\"", key);
    const char *p = strstr(obj, pat); if (!p) return NULL;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
    if (*p != ':') return NULL;
    p++;
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
    return p;
}
static int json_ll(const char *obj, const char *key, long long *out) {
    const char *p = json_key_pos(obj, key); if (!p) return -1;
    char *e = NULL; long long v = strtoll(p, &e, 10);
    if (e == p) return -1;
    *out = v; return 0;
}
static int json_str(const char *obj, const char *key, char *out, size_t cap) {
    const char *p = json_key_pos(obj, key); if (!p || *p != '"') return -1; p++;
    size_t n = 0;
    while (*p && *p != '"') {
        char c = *p++;
        if (c == '\\' && *p) { char e2 = *p++; c = (e2 == 'n') ? '\n' : (e2 == 't') ? '\t' : (e2 == 'r') ? '\r' : e2; }
        if (n + 1 >= cap) return -1;
        out[n++] = c;
    }
    if (*p != '"') return -1;
    out[n] = 0; return 0;
}
static char *read_whole(const char *path, size_t *len_out) {
    FILE *f = fopen(path, "rb"); if (!f) return NULL;
    if (fseek(f, 0, SEEK_END)) { fclose(f); return NULL; }
    long sz = ftell(f); if (sz < 0) { fclose(f); return NULL; }
    rewind(f);
    char *buf = malloc((size_t)sz + 1);
    if (sz > 0 && fread(buf, 1, (size_t)sz, f) != (size_t)sz) { free(buf); fclose(f); return NULL; }
    fclose(f); buf[sz] = 0;
    *len_out = (size_t)sz; return buf;
}
static int json_array_objects(const char *text, const char *key, char ***out_objs, uint64_t *out_n) {
    const char *arr = json_key_pos(text, key); if (!arr || *arr != '[') return -1; arr++;
    char **objs = NULL; uint64_t n = 0, cap = 0;
    const char *p = arr;
    while (*p && *p != ']') {
        if (*p != '{') { p++; continue; }
        const char *start = p; int depth = 0, instr = 0, esc = 0;
        while (*p) {
            char c = *p;
            if (instr) { if (esc) esc = 0; else if (c == '\\') esc = 1; else if (c == '"') instr = 0; }
            else if (c == '"') instr = 1;
            else if (c == '{') depth++;
            else if (c == '}') { depth--; if (depth == 0) { p++; break; } }
            p++;
        }
        if (depth != 0) { for (uint64_t i = 0; i < n; i++) free(objs[i]); free(objs); return -1; }
        size_t len = (size_t)(p - start);
        char *copy = malloc(len + 1);
        if (!copy) { for (uint64_t i = 0; i < n; i++) free(objs[i]); free(objs); return -1; }
        memcpy(copy, start, len); copy[len] = 0;
        if (n == cap) { cap = cap ? cap * 2 : 64; objs = realloc(objs, cap * sizeof *objs); }
        objs[n++] = copy;
    }
    *out_objs = objs; *out_n = n; return 0;
}

/* ---------------- modes ---------------- */
static char **split_list(const char *s, size_t *n_out) {
    char *copy = strdup(s);
    char **arr = NULL; size_t n = 0, cap = 0;
    char *sv = NULL;
    for (char *tok = strtok_r(copy, ",", &sv); tok; tok = strtok_r(NULL, ",", &sv)) {
        if (n == cap) { cap = cap ? cap * 2 : 8; arr = realloc(arr, cap * sizeof *arr); }
        arr[n++] = tok;
    }
    *n_out = n; return arr;
}
static void json_escape_f(FILE *f, const char *s) {
    for (; *s; s++) {
        unsigned char c = (unsigned char)*s;
        if (c == '"' || c == '\\') fprintf(f, "\\%c", c);
        else if (c < 32) fprintf(f, "\\u%04x", c);
        else fputc(c, f);
    }
}

static int do_census(const char *shard_list, const char *out_path) {
    size_t ns = 0; char **paths = split_list(shard_list, &ns);
    if (!ns) return fail2("shard_list", "empty");
    FILE *of = fopen(out_path, "wx");
    if (!of) return fail2("out_open", out_path);
    fprintf(of, "{\n  \"format\": \"sc3-q1b-census/v1\",\n  \"shards\": [\n");
    /* first pass: parse all, collect tensors */
    vgguf_t *gs = calloc(ns, sizeof *gs);
    char err[512];
    for (size_t s = 0; s < ns; s++) {
        if (v_parse(paths[s], &gs[s], err, sizeof err)) {
            fprintf(stderr, "SC3Q1BVALIDATE_REFUSE field=parse shard=%zu detail=%s\n", s, err);
            return 2;
        }
    }
    uint64_t tot_n = 0, tot_nat = 0, tot_pack = 0;
    for (size_t s = 0; s < ns; s++) {
        fprintf(of, "    {\"path\": \"");
        json_escape_f(of, paths[s]);
        fprintf(of, "\", \"shard_index\": %zu, \"alignment\": %llu, \"data_start\": %llu, \"file_size\": %llu, \"split_no\": %lld, \"split_count\": %lld, \"split_tensors_count\": %lld, \"has_split\": %d, \"n_tensors\": %llu}%s\n",
                s, (unsigned long long)gs[s].alignment, (unsigned long long)gs[s].data_start,
                (unsigned long long)gs[s].file_size,
                (long long)gs[s].split_no, (long long)gs[s].split_count,
                (long long)gs[s].split_tensors_count, gs[s].has_split ? 1 : 0,
                (unsigned long long)gs[s].n_tensors, s + 1 < ns ? "," : "");
        tot_n += gs[s].n_tensors;
    }
    fprintf(of, "  ],\n  \"tensors\": [\n");
    int first = 1;
    for (size_t s = 0; s < ns; s++) {
        for (uint64_t i = 0; i < gs[s].n_tensors; i++) {
            vtensor_t *t = &gs[s].tensors[i];
            uint32_t mode = vmode_of(t);
            uint64_t Rs, Ks, nsl;
            uint64_t pb = vpack_bytes(mode, t, &Rs, &Ks, &nsl);
            uint64_t Rp = ((Rs + 7) / 8) * 8;
            uint64_t pad_rows = (mode == VMODE_NONE || mode == VMODE_RAW) ? 0 : (Rp - Rs);
            fprintf(of, "%s    {\"name\": \"", first ? "" : ",\n");
            json_escape_f(of, t->name);
            fprintf(of, "\", \"type_id\": %u, \"type_name\": \"%s\", \"ndims\": %u, \"dims\": [",
                    t->type_id, type_name_of(t->type_id), t->ndims);
            for (uint32_t d = 0; d < t->ndims; d++)
                fprintf(of, "%s%llu", d ? ", " : "", (unsigned long long)t->dims[d]);
            fprintf(of, "], \"mode\": ");
            if (mode == VMODE_NONE) fprintf(of, "null");
            else if (mode == VMODE_RAW) fprintf(of, "\"RAW_1D\"");
            else fprintf(of, "%u", mode);
            fprintf(of, ", \"R\": %llu, \"K\": %llu, \"slice_R\": %llu, \"slice_K\": %llu, \"n_slices\": %llu, \"expert_stride_bytes\": %llu, \"pad_rows\": %llu, \"native_bytes\": %llu, \"pack_bytes\": %llu, \"shard_index\": %zu, \"file_offset\": %llu}",
                    (unsigned long long)Rs, (unsigned long long)Ks,
                    (unsigned long long)Rs, (unsigned long long)Ks,
                    (unsigned long long)nsl,
                    (unsigned long long)(nsl ? pb / nsl : pb),
                    (unsigned long long)pad_rows,
                    (unsigned long long)t->nbytes,
                    (unsigned long long)pb, s,
                    (unsigned long long)t->file_offset);
            first = 0;
            tot_nat += t->nbytes;
            tot_pack += pb;
        }
    }
    fprintf(of, "\n  ],\n  \"total_tensors\": %llu,\n  \"total_native_bytes\": %llu,\n  \"total_pack_bytes\": %llu\n}\n",
            (unsigned long long)tot_n, (unsigned long long)tot_nat, (unsigned long long)tot_pack);
    fclose(of);
    printf("SC3Q1BCENSUS_OK tensors=%llu native=%llu pack=%llu\n",
           (unsigned long long)tot_n, (unsigned long long)tot_nat, (unsigned long long)tot_pack);
    return 0;
}

/* pad-lane check for one slice (tiled modes); returns nonzero count */
static uint64_t pad_check(uint32_t mode, const uint8_t *blob, uint64_t R, uint64_t K) {
    uint64_t nth = 8, rows_per = R / nth, ntiles = (rows_per + 31) / 32, nkt = K / 32;
    uint64_t j0 = rows_per % 32;
    if (!j0) return 0;
    uint64_t bad = 0;
    for (uint64_t t = 0; t < nth; t++)
        for (uint64_t kt = 0; kt < nkt; kt++) {
            uint64_t ti = ntiles - 1;
            uint64_t segoff = ((t * ntiles + ti) * nkt);
            for (uint64_t j = j0; j < 32; j++) {
                if (mode == 647 || mode == 628) {
                    const uint8_t *seg = blob + segoff * 576;
                    const uint8_t *tile = seg + kt * 512;
                    for (int i = 0; i < 4; i++) for (int jj = 0; jj < 4; jj++)
                        if (tile[128 * i + 4 * j + jj]) bad++;
                    if (mode == 647) {
                        const uint8_t *scb = seg + nkt * 512 + kt * 64 + 2 * j;
                        if (scb[0] || scb[1]) bad++;
                    } else {
                        const uint8_t *scb = seg + nkt * 512 + (kt / 2) * 128 + 2 * (2 * (int)j + (int)(kt & 1));
                        if (scb[0] || scb[1]) bad++;
                    }
                } else if (mode == 650) {
                    const uint8_t *tile = blob + (segoff + kt) * 704;
                    for (int x = 0; x < 4; x++) if (tile[512 + 4 * j + x]) bad++;
                    if (tile[640 + 2 * j] || tile[640 + 2 * j + 1]) bad++;
                    for (int i = 0; i < 4; i++) for (int jj = 0; jj < 4; jj++)
                        if (tile[128 * i + 4 * j + jj]) bad++;
                } else if (mode == 731) {
                    const uint8_t *tile = blob + (segoff + kt) * 768;
                    for (int i = 0; i < 4; i++) for (int jj = 0; jj < 4; jj++)
                        if (tile[128 * i + 4 * j + jj]) bad++;
                    for (int x = 0; x < 8; x++) if (tile[512 + j * 4 + x] && x < 4) bad++;
                    for (int x = 0; x < 4; x++) if (tile[640 + j * 4 + x]) bad++;
                } else if (mode == 670) {
                    const uint8_t *tile = blob + (segoff + kt) * 896;
                    for (int g = 0; g < 4; g++) for (int x = 0; x < 4; x++) {
                        if (tile[(g >> 1) * 128 + 4 * j + x]) bad++;
                        if (g < 2 && tile[512 + (g >> 2) * 128 + 4 * j + x]) bad++;
                    }
                    if (tile[768 + j * 2] || tile[768 + j * 2 + 1] ||
                        tile[768 + 64 + j * 2] || tile[768 + 64 + j * 2 + 1]) bad++;
                } else if (mode == 701) {
                    const uint8_t *tile = blob + (segoff + kt) * 2048;
                    for (int cp = 0; cp < 16; cp++) for (int pp = 0; pp < 2; pp++) {
                        const uint8_t *hp = tile + cp * 128 + 2 * (pp * 32 + (int)j);
                        if (hp[0] || hp[1]) bad++;
                    }
                } else if (mode == 702) {
                    const uint8_t *tile = blob + (segoff + kt) * 4096;
                    for (int c = 0; c < 32; c++)
                        for (int x = 0; x < 4; x++) if (tile[c * 128 + j * 4 + x]) bad++;
                }
            }
        }
    return bad;
}

typedef struct {
    char name[160];
    uint32_t type_id, ndims;
    uint64_t dims[4];
    char mode_str[32];
    uint64_t R, K, slice_R, slice_K, n_slices, expert_stride, pad_rows;
    uint64_t pack_offset, pack_nbytes, native_bytes;
    long long shard_index;
    uint64_t file_offset;
} ment_t;

static int parse_manifest2(const char *path, ment_t **out, uint64_t *n_out, uint64_t *pack_bytes_out, char *pack_file, size_t pf_cap) {
    size_t len = 0;
    char *text = read_whole(path, &len);
    if (!text) return -1;
    long long pb = -1;
    if (json_ll(text, "pack_bytes", &pb)) { free(text); return -1; }
    if (json_str(text, "pack_file", pack_file, pf_cap)) { free(text); return -1; }
    char **objs = NULL; uint64_t n = 0;
    if (json_array_objects(text, "tensors", &objs, &n)) { free(text); return -1; }
    ment_t *ents = calloc(n ? n : 1, sizeof(ment_t));
    for (uint64_t i = 0; i < n; i++) {
        ment_t *e = &ents[i];
        long long v;
        if (json_str(objs[i], "name", e->name, sizeof e->name)) goto bad;
        if (json_ll(objs[i], "type_id", &v)) goto bad; e->type_id = (uint32_t)v;
        if (json_ll(objs[i], "ndims", &v)) goto bad; e->ndims = (uint32_t)v;
        const char *dp = json_key_pos(objs[i], "dims");
        if (!dp || *dp != '[') goto bad;
        dp++;
        for (uint32_t d = 0; d < 4 && d < e->ndims; d++) {
            char *end = NULL;
            long long dv = strtoll(dp, &end, 10);
            if (end == dp) goto bad;
            e->dims[d] = (uint64_t)dv; dp = end;
            while (*dp == ',' || *dp == ' ') dp++;
        }
        {
            const char *mp = json_key_pos(objs[i], "mode");
            if (!mp) goto bad;
            if (*mp == '"') {
                if (json_str(objs[i], "mode", e->mode_str, sizeof e->mode_str)) goto bad;
            } else {
                long long mv;
                if (json_ll(objs[i], "mode", &mv)) goto bad;
                snprintf(e->mode_str, sizeof e->mode_str, "%lld", mv);
            }
        }
        if (json_ll(objs[i], "R", &v)) goto bad; e->R = (uint64_t)v;
        if (json_ll(objs[i], "K", &v)) goto bad; e->K = (uint64_t)v;
        if (json_ll(objs[i], "slice_R", &v)) goto bad; e->slice_R = (uint64_t)v;
        if (json_ll(objs[i], "slice_K", &v)) goto bad; e->slice_K = (uint64_t)v;
        if (json_ll(objs[i], "n_slices", &v)) goto bad; e->n_slices = (uint64_t)v;
        if (json_ll(objs[i], "expert_stride_bytes", &v)) goto bad; e->expert_stride = (uint64_t)v;
        if (json_ll(objs[i], "pad_rows", &v)) goto bad; e->pad_rows = (uint64_t)v;
        if (json_ll(objs[i], "pack_offset", &v)) goto bad; e->pack_offset = (uint64_t)v;
        if (json_ll(objs[i], "pack_nbytes", &v)) goto bad; e->pack_nbytes = (uint64_t)v;
        if (json_ll(objs[i], "native_bytes", &v)) goto bad; e->native_bytes = (uint64_t)v;
        if (json_ll(objs[i], "shard_index", &v)) goto bad; e->shard_index = v;
        if (json_ll(objs[i], "file_offset", &v)) goto bad; e->file_offset = (uint64_t)v;
        free(objs[i]);
        continue;
    bad:
        fprintf(stderr, "SC3Q1BVALIDATE_REFUSE field=manifest2_parse idx=%llu\n", (unsigned long long)i);
        return -1;
    }
    free(objs);
    free(text);
    *out = ents; *n_out = n; *pack_bytes_out = (uint64_t)pb;
    return 0;
}

static int do_validate(const char *shard_list, const char *manifest2, const char *pack_dir, int sample8) {
    size_t ns = 0; char **paths = split_list(shard_list, &ns);
    if (!ns) return fail2("shard_list", "empty");
    vgguf_t *gs = calloc(ns, sizeof *gs);
    char err[512];
    for (size_t s = 0; s < ns; s++)
        if (v_parse(paths[s], &gs[s], err, sizeof err)) {
            fprintf(stderr, "SC3Q1BVALIDATE_REFUSE field=parse shard=%zu detail=%s\n", s, err);
            return 2;
        }
    ment_t *ents = NULL; uint64_t nent = 0, pack_bytes = 0;
    char pack_file[256];
    if (parse_manifest2(manifest2, &ents, &nent, &pack_bytes, pack_file, sizeof pack_file))
        return fail2("manifest2", "parse_failed");
    char packpath[1700];
    snprintf(packpath, sizeof packpath, "%s/%s", pack_dir, pack_file);
    int pfd = open(packpath, O_RDONLY);
    if (pfd < 0) return fail2("pack_open", packpath);
    struct stat pst;
    if (fstat(pfd, &pst) || (uint64_t)pst.st_size != pack_bytes) return fail2("pack_size", packpath);
    uint8_t *packmap = mmap(NULL, (size_t)pack_bytes, PROT_READ, MAP_PRIVATE, pfd, 0);
    close(pfd);
    if (packmap == MAP_FAILED) return fail2("pack_mmap", packpath);

    int fails = 0;
    uint64_t total_elems = 0;
    const uint64_t CHUNK_ROWS = 512;
    for (uint64_t ei = 0; ei < nent; ei++) {
        ment_t *e = &ents[ei];
        if (e->shard_index < 0 || (uint64_t)e->shard_index >= ns) {
            fprintf(stderr, "VALIDATE_FAIL tensor=%s field=shard_index\n", e->name);
            fails++; continue;
        }
        vgguf_t *g = &gs[e->shard_index];
        vtensor_t *t = NULL;
        for (uint64_t i = 0; i < g->n_tensors; i++)
            if (!strcmp(g->tensors[i].name, e->name)) { t = &g->tensors[i]; break; }
        if (!t) { fprintf(stderr, "VALIDATE_FAIL tensor=%s field=not_in_shard\n", e->name); fails++; continue; }
        if (t->file_offset != e->file_offset || t->nbytes != e->native_bytes || t->type_id != e->type_id) {
            fprintf(stderr, "VALIDATE_FAIL tensor=%s field=manifest_vs_gguf\n", e->name);
            fails++; continue;
        }
        uint32_t mode;
        if (!strcmp(e->mode_str, "RAW_1D")) mode = VMODE_RAW;
        else mode = (uint32_t)strtoul(e->mode_str, NULL, 10);
        if (mode == VMODE_RAW) {
            if (memcmp(packmap + e->pack_offset, g->map + t->file_offset, (size_t)t->nbytes)) {
                fprintf(stderr, "VALIDATE_FAIL tensor=%s field=raw_bytes\n", e->name);
                fails++;
            } else {
                printf("VALIDATE_OK tensor=%s mode=RAW_1D elems=%llu\n", e->name, (unsigned long long)t->nbytes / 4);
            }
            total_elems += t->nbytes / 4;
            continue;
        }
        /* slice list */
        uint64_t slices[256]; uint64_t nslices_sel = 0;
        if (e->n_slices <= 1) { slices[0] = 0; nslices_sel = 1; }
        else if (!sample8) {
            for (uint64_t sl = 0; sl < e->n_slices; sl++) slices[sl] = sl;
            nslices_sel = e->n_slices;
        } else {
            uint64_t want[8] = {0, 1, 2, 127, 128, 253, 254, 255};
            for (int k = 0; k < 8; k++) if (want[k] < e->n_slices) slices[nslices_sel++] = want[k];
        }
        uint64_t slice_native = e->n_slices ? t->nbytes / e->n_slices : t->nbytes;
        uint64_t slice_pack = e->n_slices ? e->pack_nbytes / e->n_slices : e->pack_nbytes;
        uint64_t R = e->slice_R, K = e->slice_K;
        uint64_t tensor_bad = 0;
        double maxdiff670 = 0, maxref670 = 0;
        float *bufA = malloc((size_t)CHUNK_ROWS * K * 4);
        float *bufB = malloc((size_t)CHUNK_ROWS * K * 4);
        if (!bufA || !bufB) { fprintf(stderr, "VALIDATE_FAIL tensor=%s field=alloc\n", e->name); free(bufA); free(bufB); fails++; continue; }
        for (uint64_t si = 0; si < nslices_sel; si++) {
            uint64_t sl = slices[si];
            const uint8_t *nsrc = g->map + t->file_offset + sl * slice_native;
            const uint8_t *psrc = packmap + e->pack_offset + sl * slice_pack;
            for (uint64_t r0 = 0; r0 < R; r0 += CHUNK_ROWS) {
                uint64_t nr = R - r0 < CHUNK_ROWS ? R - r0 : CHUNK_ROWS;
                memset(bufA, 0xA5, (size_t)nr * K * 4);
                memset(bufB, 0xA5, (size_t)nr * K * 4);
                deq_native(mode, nsrc, R, K, r0, nr, bufA);
                deq_pack(mode, psrc, R, K, r0, nr, bufB);
                if (mode == 670) {
                    /* codes+dv exact handled below via second pass markers:
                     * float compare with tol accumulated here */
                    for (uint64_t x = 0; x < nr * K; x++) {
                        double d = fabs((double)bufB[x] - (double)bufA[x]);
                        double rf = fabs((double)bufA[x]);
                        if (d > maxdiff670) maxdiff670 = d;
                        if (rf > maxref670) maxref670 = rf;
                    }
                    /* exact code/dv check for this chunk */
                    uint64_t nkt = K / 32, nb = K / 256;
                    uint64_t rows_per = R / 8, ntiles = (rows_per + 31) / 32;
                    for (uint64_t rr = 0; rr < nr; rr++) {
                        uint64_t r = r0 + rr;
                        uint64_t tt = r / rows_per, rem = r % rows_per, ti = rem / 32, j = rem % 32;
                        uint64_t segoff = ((tt * ntiles + ti) * nkt);
                        for (uint64_t b = 0; b < nb; b++) {
                            const uint8_t *blk = nsrc + (r * nb + b) * 210;
                            uint16_t dh; memcpy(&dh, blk + 208, 2);
                            float df = h2f_own(dh);
                            for (int e2 = 0; e2 < 256; e2++) {
                                int kt = (int)(b * 8 + e2 / 32), lk = e2 % 32;
                                const uint8_t *tile = psrc + (segoff + kt) * 896;
                                int gg = lk >> 2, pos = (int)(j * 4 + (lk & 3));
                                int lo = (tile[(gg >> 1) * 128 + pos] >> ((gg & 1) * 4)) & 15;
                                int hi = (tile[512 + (gg >> 2) * 128 + pos] >> ((gg & 3) * 2)) & 3;
                                int codep = lo | (hi << 4);
                                int coden = q6k_code(blk, e2);
                                if (codep != coden) {
                                    if (tensor_bad < 3)
                                        fprintf(stderr, "VALIDATE_FAIL tensor=%s field=670_code row=%llu col=%llu pack=%d native=%d\n",
                                                e->name, (unsigned long long)r, (unsigned long long)(b * 256 + e2), codep, coden);
                                    tensor_bad++;
                                }
                                int sb2 = (e2 % 256) / 32;
                                int sii = sb2 * 2 + (lk >= 16 ? 1 : 0);
                                float expect_dv = df * (float)(int8_t)blk[192 + sii];
                                uint16_t exp_h = f2h_rne_own(expect_dv);
                                uint16_t pack_h;
                                if (lk < 16) memcpy(&pack_h, tile + 768 + j * 2, 2);
                                else memcpy(&pack_h, tile + 768 + 64 + j * 2, 2);
                                if (pack_h != exp_h) {
                                    if (tensor_bad < 3)
                                        fprintf(stderr, "VALIDATE_FAIL tensor=%s field=670_dv row=%llu col=%llu pack=%04x expect=%04x\n",
                                                e->name, (unsigned long long)r, (unsigned long long)(b * 256 + e2), pack_h, exp_h);
                                    tensor_bad++;
                                }
                            }
                        }
                    }
                } else {
                    if (memcmp(bufA, bufB, (size_t)nr * K * 4)) {
                        uint64_t x = 0;
                        while (x < nr * K && !memcmp(bufA + x, bufB + x, 4)) x++;
                        fprintf(stderr, "VALIDATE_FAIL tensor=%s field=dequant_exact slice=%llu row=%llu col=%llu native=%a pack=%a\n",
                                e->name, (unsigned long long)sl,
                                (unsigned long long)(r0 + (K ? x / K : 0)),
                                (unsigned long long)(K ? x % K : x),
                                bufA[x], bufB[x]);
                        tensor_bad++;
                    }
                }
            }
            /* pad lanes per slice */
            if (mode == 510) {
                uint64_t rowbytes = (K / 32) * 34;
                uint64_t Rp = ((R + 7) / 8) * 8;
                for (uint64_t r = R; r < Rp; r++)
                    for (uint64_t x = 0; x < rowbytes; x++)
                        if (psrc[r * rowbytes + x]) { tensor_bad++; break; }
            } else {
                tensor_bad += pad_check(mode, psrc, R, K);
            }
        }
        free(bufA); free(bufB);
        if (mode == 670 && maxdiff670 > 1e-3 * maxref670) {
            fprintf(stderr, "VALIDATE_FAIL tensor=%s field=670_float_tol maxdiff=%g maxref=%g\n", e->name, maxdiff670, maxref670);
            tensor_bad++;
        }
        uint64_t elems = R * K * (sample8 && e->n_slices > 1 ? nslices_sel : e->n_slices);
        total_elems += elems;
        if (tensor_bad) {
            fprintf(stderr, "VALIDATE_FAIL tensor=%s mode=%u bad=%llu\n", e->name, mode, (unsigned long long)tensor_bad);
            fails++;
        } else {
            printf("VALIDATE_OK tensor=%s mode=%u slices=%llu elems=%llu\n", e->name, mode,
                   (unsigned long long)nslices_sel, (unsigned long long)elems);
            fflush(stdout);
        }
    }
    printf("SC3Q1BVALIDATE_%s tensors=%llu elems=%llu sample8=%d\n", fails ? "FAIL" : "PASS",
           (unsigned long long)nent, (unsigned long long)total_elems, sample8 ? 1 : 0);
    return fails ? 1 : 0;
}

/* ---------------- Q1-3 stream-all (full-file, no pack staging) ---------------- */
static uint64_t stream_compare_slice(uint32_t mode, const char *tname,
                                     const uint8_t *nsrc, const uint8_t *blob,
                                     uint64_t R, uint64_t K) {
    const uint64_t CHUNK_ROWS = 512;
    uint64_t bad = 0;
    double maxdiff670 = 0, maxref670 = 0;
    float *bufA = malloc((size_t)CHUNK_ROWS * K * 4);
    float *bufB = malloc((size_t)CHUNK_ROWS * K * 4);
    if (!bufA || !bufB) { free(bufA); free(bufB); fprintf(stderr, "STREAM_FAIL tensor=%s field=alloc\n", tname); return 1; }
    for (uint64_t r0 = 0; r0 < R; r0 += CHUNK_ROWS) {
        uint64_t nr = R - r0 < CHUNK_ROWS ? R - r0 : CHUNK_ROWS;
        memset(bufA, 0xA5, (size_t)nr * K * 4);
        memset(bufB, 0xA5, (size_t)nr * K * 4);
        deq_native(mode, nsrc, R, K, r0, nr, bufA);
        deq_pack(mode, blob, R, K, r0, nr, bufB);
        if (mode == 670) {
            for (uint64_t x = 0; x < nr * K; x++) {
                double d = fabs((double)bufB[x] - (double)bufA[x]);
                double rf = fabs((double)bufA[x]);
                if (d > maxdiff670) maxdiff670 = d;
                if (rf > maxref670) maxref670 = rf;
            }
            uint64_t nkt = K / 32, nb = K / 256;
            uint64_t rows_per = R / 8, ntiles = (rows_per + 31) / 32;
            for (uint64_t rr = 0; rr < nr; rr++) {
                uint64_t r = r0 + rr;
                uint64_t tt = r / rows_per, rem = r % rows_per, ti = rem / 32, j = rem % 32;
                uint64_t segoff = ((tt * ntiles + ti) * nkt);
                for (uint64_t b = 0; b < nb; b++) {
                    const uint8_t *blk = nsrc + (r * nb + b) * 210;
                    uint16_t dh; memcpy(&dh, blk + 208, 2);
                    float df = h2f_own(dh);
                    for (int e2 = 0; e2 < 256; e2++) {
                        int kt = (int)(b * 8 + e2 / 32), lk = e2 % 32;
                        const uint8_t *tile = blob + (segoff + kt) * 896;
                        int gg = lk >> 2, pos = (int)(j * 4 + (lk & 3));
                        int lo = (tile[(gg >> 1) * 128 + pos] >> ((gg & 1) * 4)) & 15;
                        int hi = (tile[512 + (gg >> 2) * 128 + pos] >> ((gg & 3) * 2)) & 3;
                        int codep = lo | (hi << 4);
                        int coden = q6k_code(blk, e2);
                        if (codep != coden) {
                            if (bad < 3)
                                fprintf(stderr, "STREAM_FAIL tensor=%s field=670_code row=%llu col=%llu\n",
                                        tname, (unsigned long long)r, (unsigned long long)(b * 256 + e2));
                            bad++;
                        }
                        int sb2 = (e2 % 256) / 32;
                        int sii = sb2 * 2 + (lk >= 16 ? 1 : 0);
                        float expect_dv = df * (float)(int8_t)blk[192 + sii];
                        uint16_t exp_h = f2h_rne_own(expect_dv);
                        uint16_t pack_h;
                        if (lk < 16) memcpy(&pack_h, tile + 768 + j * 2, 2);
                        else memcpy(&pack_h, tile + 768 + 64 + j * 2, 2);
                        if (pack_h != exp_h) {
                            if (bad < 3)
                                fprintf(stderr, "STREAM_FAIL tensor=%s field=670_dv row=%llu col=%llu\n",
                                        tname, (unsigned long long)r, (unsigned long long)(b * 256 + e2));
                            bad++;
                        }
                    }
                }
            }
        } else {
            if (memcmp(bufA, bufB, (size_t)nr * K * 4)) {
                uint64_t x = 0;
                while (x < nr * K && !memcmp(bufA + x, bufB + x, 4)) x++;
                fprintf(stderr, "STREAM_FAIL tensor=%s field=dequant_exact row=%llu col=%llu native=%a pack=%a\n",
                        tname, (unsigned long long)(r0 + (K ? x / K : 0)),
                        (unsigned long long)(K ? x % K : x), bufA[x], bufB[x]);
                bad++;
            }
        }
    }
    free(bufA); free(bufB);
    if (mode == 670 && maxdiff670 > 1e-3 * maxref670) {
        fprintf(stderr, "STREAM_FAIL tensor=%s field=670_float_tol maxdiff=%g maxref=%g\n", tname, maxdiff670, maxref670);
        bad++;
    }
    if (mode == 510) {
        uint64_t rowbytes = (K / 32) * 34;
        uint64_t Rp = ((R + 7) / 8) * 8;
        for (uint64_t r = R; r < Rp; r++)
            for (uint64_t x = 0; x < rowbytes; x++)
                if (blob[r * rowbytes + x]) { bad++; break; }
    } else if (mode != VMODE_RAW) {
        bad += pad_check(mode, blob, R, K);
    }
    return bad;
}

static int do_stream_all(const char *shard_list) {
    size_t ns = 0; char **paths = split_list(shard_list, &ns);
    if (!ns) return fail2("shard_list", "empty");
    vgguf_t *gs = calloc(ns, sizeof *gs);
    int *fds = calloc(ns, sizeof *fds);
    char err[512];
    for (size_t s = 0; s < ns; s++) {
        if (v_parse(paths[s], &gs[s], err, sizeof err)) {
            fprintf(stderr, "SC3Q1BVALIDATE_REFUSE field=parse shard=%zu detail=%s\n", s, err);
            return 2;
        }
        fds[s] = open(paths[s], O_RDONLY);
    }
    uint64_t n_pass = 0, n_excluded = 0, total_elems = 0, fails = 0;
    for (size_t s = 0; s < ns; s++) {
        vgguf_t *g = &gs[s];
        for (uint64_t ti = 0; ti < g->n_tensors; ti++) {
            vtensor_t *t = &g->tensors[ti];
            uint32_t mode = vmode_of(t);
            if (mode == VMODE_NONE) {
                const char *cls = (t->type_id == 12) ? "native-handle-gather"
                                : (t->ndims >= 1 && t->dims[0] == 4) ? "converter-fallback-K4"
                                : "unmapped-type-or-shape";
                printf("STREAM_EXCLUDED tensor=%s type=%u ndims=%u class=%s\n",
                       t->name, t->type_id, t->ndims, cls);
                fflush(stdout);
                n_excluded++;
                continue;
            }
            if (mode == VMODE_RAW) {
                /* identity repack: chunked FNV over native bytes */
                uint64_t fnv = 14695981039346656037ull;
                const uint8_t *p = g->map + t->file_offset;
                uint64_t done = 0;
                while (done < t->nbytes) {
                    uint64_t chunk = t->nbytes - done;
                    if (chunk > (1ull << 20)) chunk = 1ull << 20;
                    for (uint64_t i = 0; i < chunk; i++) { fnv ^= p[done + i]; fnv *= 1099511628211ull; }
                    done += chunk;
                }
                printf("STREAM_OK tensor=%s mode=RAW_1D bytes=%llu fnv=0x%016llx\n",
                       t->name, (unsigned long long)t->nbytes, (unsigned long long)fnv);
                fflush(stdout);
                n_pass++;
                total_elems += t->nbytes / 4;
                if (fds[s] >= 0) posix_fadvise(fds[s], (off_t)t->file_offset, (off_t)t->nbytes, POSIX_FADV_DONTNEED);
                continue;
            }
            uint64_t Rs, Ks, nsl;
            uint64_t pack_total = vpack_bytes(mode, t, &Rs, &Ks, &nsl);
            uint64_t slice_native = nsl ? t->nbytes / nsl : t->nbytes;
            uint64_t slice_pack = nsl ? pack_total / nsl : pack_total;
            uint64_t tbad = 0;
            for (uint64_t sl = 0; sl < nsl; sl++) {
                const uint8_t *nsrc = g->map + t->file_offset + sl * slice_native;
                uint8_t *blob = calloc(1, (size_t)slice_pack);
                if (!blob) { fprintf(stderr, "STREAM_FAIL tensor=%s field=alloc slice=%llu\n", t->name, (unsigned long long)sl); tbad++; break; }
                switch (mode) {
                case 647: sc3_write_blob_647(blob, nsrc, Rs, Ks, 8); break;
                case 628: sc2_write_blob_628(blob, nsrc, (int)Rs, (int)Ks, 8); break;
                case 650: sc3_write_blob_650(blob, nsrc, Rs, Ks, 8); break;
                case 701: sc3_write_blob_701(blob, nsrc, Rs, Ks, 8); break;
                case 702: sc2_write_blob_702(blob, (const float *)nsrc, (int)Rs, (int)Ks, 8); break;
                case 670: sc3_write_blob_670(blob, nsrc, Rs, Ks, 8); break;
                case 731: sc3_write_blob_731(blob, nsrc, Rs, Ks, 8); break;
                case 510: sc3_write_blob_510(blob, nsrc, Rs, Ks); break;
                default: fprintf(stderr, "STREAM_FAIL tensor=%s field=writer_mode mode=%u\n", t->name, mode); tbad++; break;
                }
                if (!tbad) tbad += stream_compare_slice(mode, t->name, nsrc, blob, Rs, Ks);
                free(blob);
                if (tbad) break;
            }
            if (fds[s] >= 0) posix_fadvise(fds[s], (off_t)t->file_offset, (off_t)t->nbytes, POSIX_FADV_DONTNEED);
            total_elems += Rs * Ks * nsl;
            if (tbad) {
                printf("STREAM_FAIL tensor=%s mode=%u bad=%llu\n", t->name, mode, (unsigned long long)tbad);
                fflush(stdout);
                fails++;
            } else {
                printf("STREAM_OK tensor=%s mode=%u slices=%llu elems=%llu\n",
                       t->name, mode, (unsigned long long)nsl, (unsigned long long)(Rs * Ks * nsl));
                fflush(stdout);
                n_pass++;
            }
        }
    }
    for (size_t s = 0; s < ns; s++) if (fds[s] >= 0) close(fds[s]);
    printf("SC3Q1CSTREAM_%s tensors=%llu excluded=%llu elems=%llu\n", fails ? "FAIL" : "PASS",
           (unsigned long long)n_pass, (unsigned long long)n_excluded, (unsigned long long)total_elems);
    return fails ? 1 : 0;
}

/* ---------------- Q1-3 gather-ids (Q4_K embed rows, host-only) ---------------- */
static void get_scale_min_k4_own(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}
static void deq_q4k_row(const uint8_t *row, float *out) {
    /* ggml dequantize_row_q4_K order (block_q4_K: d,dmin,scales[12],qs[128]) */
    for (int nb = 0; nb < 8; nb++) {
        const uint8_t *blk = row + nb * 144;
        uint16_t dh, mh; memcpy(&dh, blk, 2); memcpy(&mh, blk + 2, 2);
        float d = h2f_own(dh), minv = h2f_own(mh);
        const uint8_t *scales = blk + 4;
        const uint8_t *qs = blk + 16;
        float *y = out + nb * 256;
        int is = 0;
        for (int j = 0; j < 4; j++) {
            uint8_t sc, m;
            get_scale_min_k4_own(is + 0, scales, &sc, &m);
            float d1 = d * (float)sc; float m1 = minv * (float)m;
            get_scale_min_k4_own(is + 1, scales, &sc, &m);
            float d2 = d * (float)sc; float m2 = minv * (float)m;
            for (int l = 0; l < 32; l++) y[l] = d1 * (float)(qs[l] & 0xF) - m1;
            for (int l = 0; l < 32; l++) y[32 + l] = d2 * (float)(qs[l] >> 4) - m2;
            y += 64; qs += 32; is += 2;
        }
    }
}
static int do_gather(const char *shard_list, const char *ids_str, long long vocab_arg, const char *out_path) {
    if (!shard_list || !ids_str || !out_path) return fail2("gather_args", "missing");
    size_t ns = 0; char **paths = split_list(shard_list, &ns);
    if (!ns) return fail2("shard_list", "empty");
    /* parse ids first: any out-of-range id refuses before output creation */
    long long ids[64]; size_t nids = 0;
    {
        char *copy = strdup(ids_str); char *sv = NULL;
        for (char *tok = strtok_r(copy, ",", &sv); tok; tok = strtok_r(NULL, ",", &sv)) {
            if (nids >= 64) { free(copy); return fail2("ids", "too_many"); }
            char *end = NULL; long long v = strtoll(tok, &end, 10);
            if (end == tok || v < 0) { free(copy); return fail2("token_id", tok); }
            ids[nids++] = v;
        }
        free(copy);
    }
    if (!nids) return fail2("ids", "empty");
    vgguf_t *gs = calloc(ns, sizeof *gs);
    char err[512];
    for (size_t s = 0; s < ns; s++)
        if (v_parse(paths[s], &gs[s], err, sizeof err)) {
            fprintf(stderr, "SC3Q1BVALIDATE_REFUSE field=parse shard=%zu detail=%s\n", s, err);
            return 2;
        }
    const vtensor_t *emb = NULL; vgguf_t *embg = NULL;
    for (size_t s = 0; s < ns; s++)
        for (uint64_t i = 0; i < gs[s].n_tensors; i++)
            if (!strcmp(gs[s].tensors[i].name, "token_embd.weight")) {
                if (emb) return fail2("embed_shape", "duplicate token_embd");
                emb = &gs[s].tensors[i]; embg = &gs[s];
            }
    if (!emb) return fail2("embed_shape", "token_embd_missing");
    if (emb->type_id != 12 || emb->ndims != 2 || emb->dims[0] != 2048 ||
        emb->nbytes != emb->dims[1] * 1152ull)
        return fail2("embed_shape", "want Q4_K [2048,vocab] 1152B/row");
    uint64_t vocab_tensor = emb->dims[1];
    uint64_t bound = vocab_arg > 0 ? (uint64_t)vocab_arg : vocab_tensor;
    if (bound > vocab_tensor) bound = vocab_tensor;
    for (size_t i = 0; i < nids; i++)
        if ((uint64_t)ids[i] >= bound || (uint64_t)ids[i] >= vocab_tensor)
            return fail2("token_id", "id_out_of_vocab_bound");
    FILE *of = fopen(out_path, "wx");
    if (!of) return fail2("out_open", out_path);
    float rowbuf[2048];
    for (size_t i = 0; i < nids; i++) {
        const uint8_t *row = embg->map + emb->file_offset + (uint64_t)ids[i] * 1152ull;
        deq_q4k_row(row, rowbuf);
        if (fwrite(rowbuf, 4, 2048, of) != 2048) { fclose(of); return fail2("out_write", out_path); }
        uint64_t fnv = 14695981039346656037ull;
        const uint8_t *bp = (const uint8_t *)rowbuf;
        for (size_t b = 0; b < 8192; b++) { fnv ^= bp[b]; fnv *= 1099511628211ull; }
        printf("GATHER_ROW id=%lld fnv=0x%016llx\n", ids[i], (unsigned long long)fnv);
        fflush(stdout);
    }
    fclose(of);
    printf("SC3Q1CGATHER_OK ids=%zu vocab=%llu bound=%llu out=%s\n",
           nids, (unsigned long long)vocab_tensor, (unsigned long long)bound, out_path);
    return 0;
}

int main(int argc, char **argv) {
    const char *shard_list = NULL, *out = NULL, *manifest2 = NULL, *pack_dir = NULL;
    const char *ids_str = NULL;
    long long vocab_arg = -1;
    int mode = 0; /* 1 traits, 2 census, 3 validate, 4 stream-all, 5 gather-ids */
    int sample8 = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--selftest-traits")) mode = 1;
        else if (!strcmp(argv[i], "--census")) mode = 2;
        else if (!strcmp(argv[i], "--validate")) mode = 3;
        else if (!strcmp(argv[i], "--stream-all")) mode = 4;
        else if (!strcmp(argv[i], "--gather-ids")) mode = 5;
        else if (!strcmp(argv[i], "--ids") && i + 1 < argc) ids_str = argv[++i];
        else if (!strcmp(argv[i], "--vocab") && i + 1 < argc) vocab_arg = strtoll(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--shard-list") && i + 1 < argc) shard_list = argv[++i];
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
        else if (!strcmp(argv[i], "--manifest2") && i + 1 < argc) manifest2 = argv[++i];
        else if (!strcmp(argv[i], "--pack-dir") && i + 1 < argc) pack_dir = argv[++i];
        else if (!strcmp(argv[i], "--slices") && i + 1 < argc) {
            const char *v = argv[++i];
            if (!strcmp(v, "all")) sample8 = 0;
            else if (!strcmp(v, "sample8")) sample8 = 1;
            else return fail2("slices", v);
        } else { fprintf(stderr, "usage: sc3_q1b_validate --selftest-traits | --census --shard-list F --out O | --validate --shard-list F --manifest2 M --pack-dir D [--slices all|sample8] | --stream-all --shard-list F | --gather-ids --shard-list F --ids a,b,.. [--vocab N] --out O\n"); return 2; }
    }
    if (mode == 1) {
        for (size_t i = 0; i < sizeof(TRAITS)/sizeof(TRAITS[0]); i++)
            printf("TRAIT id=%u type=%s blck=%u bytes=%u\n", TRAITS[i].id, TRAITS[i].name, TRAITS[i].blck, TRAITS[i].bytes);
        printf("SC3Q1BTRAITS_PASS count=%zu\n", sizeof(TRAITS)/sizeof(TRAITS[0]));
        return 0;
    }
    if (mode == 2) {
        if (!shard_list || !out) return fail2("census_args", "missing");
        return do_census(shard_list, out);
    }
    if (mode == 3) {
        if (!shard_list || !manifest2 || !pack_dir) return fail2("validate_args", "missing");
        return do_validate(shard_list, manifest2, pack_dir, sample8);
    }
    if (mode == 4) {
        if (!shard_list) return fail2("stream_args", "missing");
        return do_stream_all(shard_list);
    }
    if (mode == 5) {
        if (!shard_list || !ids_str || !out) return fail2("gather_args", "missing");
        return do_gather(shard_list, ids_str, vocab_arg, out);
    }
    return fail2("mode", "none");
}
