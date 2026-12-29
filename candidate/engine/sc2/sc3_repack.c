/* S-C3 Phase 1: checked GGUF parser, sizing switch, 731/670 writers,
 * arena-plan metadata. See sc3_repack.h for the pinned contract.
 * Host-only C; no DSP arena symbols; Python is offline tooling only. */
#define _POSIX_C_SOURCE 200809L
#include "sc3_repack.h"
#include "../../../cli/gguf_repacked.h"
#include "sc2_loader.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>

/* ---------------- SHA-256 (streaming file digest) ---------------- */
typedef struct { uint32_t h[8]; uint64_t len; uint8_t buf[64]; size_t nbuf; } sha256_ctx;
static const uint32_t k256[64] = {
 0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
 0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
 0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
 0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
 0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
 0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
 0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
 0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u};
static uint32_t rotr32(uint32_t x, unsigned n) { return (x >> n) | (x << (32 - n)); }
static void sha256_block(sha256_ctx *c, const uint8_t *p) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++)
        w[i] = ((uint32_t)p[4*i] << 24) | ((uint32_t)p[4*i+1] << 16) | ((uint32_t)p[4*i+2] << 8) | p[4*i+3];
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(w[i-15],7) ^ rotr32(w[i-15],18) ^ (w[i-15] >> 3);
        uint32_t s1 = rotr32(w[i-2],17) ^ rotr32(w[i-2],19) ^ (w[i-2] >> 10);
        w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    uint32_t a=c->h[0],b=c->h[1],cc=c->h[2],d=c->h[3],e=c->h[4],f=c->h[5],g=c->h[6],h=c->h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = rotr32(e,6) ^ rotr32(e,11) ^ rotr32(e,25);
        uint32_t ch = (e & f) ^ (~e & g);
        uint32_t t1 = h + S1 + ch + k256[i] + w[i];
        uint32_t S0 = rotr32(a,2) ^ rotr32(a,13) ^ rotr32(a,22);
        uint32_t mj = (a & b) ^ (a & cc) ^ (b & cc);
        uint32_t t2 = S0 + mj;
        h=g; g=f; f=e; e=d+t1; d=cc; cc=b; b=a; a=t1+t2;
    }
    c->h[0]+=a; c->h[1]+=b; c->h[2]+=cc; c->h[3]+=d; c->h[4]+=e; c->h[5]+=f; c->h[6]+=g; c->h[7]+=h;
}
static void sha256_update(sha256_ctx *c, const uint8_t *p, size_t n) {
    c->len += n;
    while (n) {
        size_t take = 64 - c->nbuf; if (take > n) take = n;
        memcpy(c->buf + c->nbuf, p, take); c->nbuf += take; p += take; n -= take;
        if (c->nbuf == 64) { sha256_block(c, c->buf); c->nbuf = 0; }
    }
}
static void sha256_final(sha256_ctx *c, uint8_t out[32]) {
    uint64_t bits = c->len * 8u;
    uint8_t pad = 0x80; sha256_update(c, &pad, 1);
    uint8_t zero = 0;
    while (c->nbuf != 56) sha256_update(c, &zero, 1);
    /* length block without counting it in c->len semantics below */
    uint8_t lb[8];
    for (int i = 0; i < 8; i++) lb[i] = (uint8_t)(bits >> (56 - 8*i));
    /* feed directly (nbuf is 56, +8 = 64 -> block) */
    memcpy(c->buf + c->nbuf, lb, 8); c->nbuf += 8;
    sha256_block(c, c->buf);
    for (int i = 0; i < 8; i++) {
        out[4*i] = (uint8_t)(c->h[i] >> 24); out[4*i+1] = (uint8_t)(c->h[i] >> 16);
        out[4*i+2] = (uint8_t)(c->h[i] >> 8); out[4*i+3] = (uint8_t)c->h[i];
    }
}
int sc3_sha256_file(const char *path, char out_hex[65]) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    sha256_ctx c; memset(&c, 0, sizeof c);
    c.h[0]=0x6a09e667u; c.h[1]=0xbb67ae85u; c.h[2]=0x3c6ef372u; c.h[3]=0xa54ff53au;
    c.h[4]=0x510e527fu; c.h[5]=0x9b05688cu; c.h[6]=0x1f83d9abu; c.h[7]=0x5be0cd19u;
    uint8_t buf[65536]; size_t got;
    while ((got = fread(buf, 1, sizeof buf, f)) > 0) sha256_update(&c, buf, got);
    int bad = ferror(f); fclose(f);
    if (bad) return -1;
    uint8_t dig[32]; sha256_final(&c, dig);
    static const char hx[] = "0123456789abcdef";
    for (int i = 0; i < 32; i++) { out_hex[2*i] = hx[dig[i] >> 4]; out_hex[2*i+1] = hx[dig[i] & 15]; }
    out_hex[64] = 0;
    return 0;
}
uint64_t sc3_mem_available_bytes(void) {
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return (uint64_t)-1;
    char line[256]; uint64_t v = (uint64_t)-1;
    while (fgets(line, sizeof line, f)) {
        if (strncmp(line, "MemAvailable:", 13) == 0) {
            unsigned long long kb = strtoull(line + 13, NULL, 10);
            if (kb <= (UINT64_MAX / 1024ull)) v = kb * 1024ull;
            break;
        }
    }
    fclose(f);
    return v;
}

/* ---------------- checked reader ---------------- */
static char *g_err; static size_t g_errcap;
static int failf(const char *fmt, ...) {
    if (g_err && g_errcap) {
        va_list ap; va_start(ap, fmt);
        vsnprintf(g_err, g_errcap, fmt, ap);
        va_end(ap);
    }
    return -1;
}
typedef struct { int fd; uint64_t size; uint64_t pos; } reader_t;
static int rd_advance(reader_t *r, uint64_t n) {
    if ((unsigned __int128)r->pos + n > r->size)
        return failf("bounds_truncated pos=%llu need=%llu file_size=%llu",
                     (unsigned long long)r->pos, (unsigned long long)n, (unsigned long long)r->size);
    r->pos += n; return 0;
}
static int rd_bytes(reader_t *r, uint8_t *dst, uint64_t n) {
    if (rd_advance(r, n)) return -1;
    uint64_t done = 0;
    while (done < n) {
        ssize_t k = pread(r->fd, dst + done, (size_t)(n - done), (off_t)(r->pos - n + done));
        if (k <= 0) return failf("bounds_read_failed at pos=%llu", (unsigned long long)r->pos);
        done += (uint64_t)k;
    }
    return 0;
}
static int rd_skip(reader_t *r, uint64_t n) { return rd_advance(r, n); }
static int rd_u32(reader_t *r, uint32_t *v) { uint8_t b[4]; if (rd_bytes(r,b,4)) return -1; *v=(uint32_t)b[0]|((uint32_t)b[1]<<8)|((uint32_t)b[2]<<16)|((uint32_t)b[3]<<24); return 0; }
static int rd_u64(reader_t *r, uint64_t *v) { uint8_t b[8]; if (rd_bytes(r,b,8)) return -1; uint64_t x=0; for(int i=7;i>=0;i--) x=(x<<8)|b[i]; *v=x; return 0; }
static int rd_str(reader_t *r, char *buf, size_t cap, const char *what) {
    uint64_t n; if (rd_u64(r,&n)) return -1;
    if (n >= cap) return failf("string_too_long %s len=%llu cap=%zu", what, (unsigned long long)n, cap);
    if (rd_bytes(r,(uint8_t*)buf,n)) return -1;
    buf[n]=0; return 0;
}
static int kv_elem_size(uint32_t type, uint64_t *sz) {
    switch (type) {
    case 0: case 1: case 7: *sz=1; return 0;
    case 2: case 3: *sz=2; return 0;
    case 4: case 5: case 6: *sz=4; return 0;
    case 10: case 11: case 12: *sz=8; return 0;
    default: return -1;
    }
}
static int skip_kv_value(reader_t *r, uint32_t type, const char *key, int depth) {
    uint64_t sz;
    if (type == 8) { uint64_t n; if (rd_u64(r,&n)) return -1; return rd_skip(r,n); }
    if (type == 9) {
        if (depth > 0) return failf("kv_array_nested key=%s", key);
        uint32_t et; uint64_t len;
        if (rd_u32(r,&et) || rd_u64(r,&len)) return -1;
        if (et == 8) {
            for (uint64_t i=0;i<len;i++) { uint64_t n; if (rd_u64(r,&n)) return -1; if (rd_skip(r,n)) return -1; }
            return 0;
        }
        if (kv_elem_size(et,&sz)) return failf("kv_array_bad_elem_type key=%s elem_type=%u", key, et);
        unsigned __int128 tot = (unsigned __int128)sz * len;
        if (tot > UINT64_MAX) return failf("kv_array_overflow key=%s", key);
        return rd_skip(r,(uint64_t)tot);
    }
    if (kv_elem_size(type,&sz)) return failf("kv_unknown_type key=%s type=%u", key, type);
    return rd_skip(r,sz);
}

static int tensor_cmp_offset(const void *a, const void *b) {
    const sc3_tensor_t *ta = *(sc3_tensor_t * const *)a;
    const sc3_tensor_t *tb = *(sc3_tensor_t * const *)b;
    if (ta->file_offset != tb->file_offset) return ta->file_offset < tb->file_offset ? -1 : 1;
    if (ta->idx != tb->idx) return ta->idx < tb->idx ? -1 : 1;
    return 0;
}

int sc3_parse_gguf(const char *path, sc3_gguf_t *gguf, char *err, size_t errcap) {
    g_err = err; g_errcap = errcap;
    if (err && errcap) err[0]=0;
    memset(gguf, 0, sizeof *gguf);
    int fd = open(path, O_RDONLY);
    if (fd < 0) return failf("open_failed path=%s", path);
    struct stat st;
    if (fstat(fd,&st) || st.st_size < 0) { close(fd); return failf("stat_failed path=%s", path); }
    reader_t r; r.fd=fd; r.size=(uint64_t)st.st_size; r.pos=0;
    gguf->file_size = r.size;
    uint8_t magic[4];
    if (rd_bytes(&r,magic,4)) { close(fd); return -1; }
    if (memcmp(magic,"GGUF",4)!=0) { close(fd); return failf("magic_bad expected_GGUF"); }
    uint32_t version; if (rd_u32(&r,&version)) { close(fd); return -1; }
    if (version != 3) { close(fd); return failf("version_unsupported version=%u expected=3", version); }
    uint64_t n_tensors=0, n_kv=0;
    if (rd_u64(&r,&n_tensors) || rd_u64(&r,&n_kv)) { close(fd); return -1; }
    if (n_tensors > 100000) { close(fd); return failf("tensor_count_implausible count=%llu", (unsigned long long)n_tensors); }
    gguf->n_kv = n_kv;
    uint64_t alignment = 32; int have_align = 0;
    for (uint64_t i=0;i<n_kv;i++) {
        char key[512]; uint32_t vt;
        if (rd_str(&r,key,sizeof key,"kv_key") || rd_u32(&r,&vt)) { close(fd); return -1; }
        if (strcmp(key,"general.alignment")==0) {
            if (vt != 4) { close(fd); return failf("alignment_type key=general.alignment type=%u expected=UINT32(4)", vt); }
            uint32_t av; if (rd_u32(&r,&av)) { close(fd); return -1; }
            alignment = av; have_align = 1;
        } else if (skip_kv_value(&r,vt,key,0)) { close(fd); return -1; }
    }
    (void)have_align;
    /* D-ALIGN (W11-strict): power of two in [1,65536]. */
    if (alignment==0 || alignment>65536 || (alignment & (alignment-1))!=0) {
        close(fd); return failf("alignment_invalid general.alignment=%llu not_pow2_in_[1,65536]", (unsigned long long)alignment);
    }
    gguf->alignment = alignment;
    sc3_tensor_t *ts = calloc(n_tensors?n_tensors:1, sizeof *ts);
    if (!ts) { close(fd); return failf("alloc_failed tensors=%llu", (unsigned long long)n_tensors); }
    gguf->tensors = ts; gguf->n_tensors = n_tensors;
    for (uint64_t i=0;i<n_tensors;i++) {
        sc3_tensor_t *t = &ts[i]; t->idx=(uint32_t)i;
        uint32_t nd=0; uint32_t type_id=0; uint64_t off=0;
        if (rd_str(&r,t->name,sizeof t->name,"tensor_name") || rd_u32(&r,&nd)) goto fail;
        t->ndims = nd;
        if (nd > 4) { failf("ndims_invalid tensor=%s ndims=%u max=4", t->name, nd); goto fail; }
        for (uint32_t d=0;d<nd;d++) if (rd_u64(&r,&t->dims[d])) goto fail;
        if (rd_u32(&r,&type_id) || rd_u64(&r,&off)) goto fail;
        t->type_id = type_id;
        for (uint64_t j=0;j<i;j++)
            if (strcmp(ts[j].name,t->name)==0) { failf("duplicate_name tensor=%s first_idx=%llu", t->name, (unsigned long long)j); goto fail; }
        for (uint32_t d=0;d<nd;d++)
            if (t->dims[d]==0) { failf("zero_dim tensor=%s dim=%u", t->name, d); goto fail; }
        uint64_t be=0, bb=0;
        if (sc2_loader_type_traits(type_id,&be,&bb)) {
            failf("unmapped_type_traits tensor=%s type_id=%u", t->name, type_id); goto fail;
        }
        /* elems product in u128 with a divide-before-multiply guard so a
         * hostile dims tuple cannot wrap the accumulator itself */
        unsigned __int128 elems128 = 1;
        for (uint32_t d=0;d<nd;d++) {
            if (elems128 > (unsigned __int128)UINT64_MAX / t->dims[d]) { failf("elems_overflow tensor=%s", t->name); goto fail; }
            elems128 *= t->dims[d];
        }
        if (nd==0) elems128 = 1;
        for (uint32_t d=0;d<nd;d++)
            if (t->dims[d] > 0xffffffffull) { failf("dim_too_large tensor=%s dim=%llu", t->name, (unsigned long long)t->dims[d]); goto fail; }
        t->elems = (uint64_t)elems128;
        if (be>1 && (t->elems % be)!=0) {
            failf("elems_not_multiple_of_block tensor=%s elems=%llu block_elems=%llu", t->name,
                  (unsigned long long)t->elems, (unsigned long long)be); goto fail;
        }
        unsigned __int128 nb128 = (unsigned __int128)(t->elems/be)*bb;
        if (nb128 > UINT64_MAX) { failf("nbytes_overflow tensor=%s", t->name); goto fail; }
        t->nbytes = (uint64_t)nb128;
        if (nd==2) {
            uint64_t K=t->dims[0], R=t->dims[1];
            if (sc2_loader_shape_gate((uint32_t)R,(uint32_t)K,SC3_NTH,t->name)!=0) {
                failf("shape_gate tensor=%s K=%llu R=%llu nth=%u needs K%%256==0_and_R%%nth==0",
                      t->name,(unsigned long long)K,(unsigned long long)R,SC3_NTH); goto fail;
            }
        }
        if (alignment && (off % alignment)!=0) {
            failf("offset_alignment tensor=%s offset=%llu alignment=%llu", t->name,
                  (unsigned long long)off,(unsigned long long)alignment); goto fail;
        }
        if (off > UINT64_MAX - t->nbytes) { failf("offset_wrap tensor=%s offset=%llu nbytes=%llu", t->name,(unsigned long long)off,(unsigned long long)t->nbytes); goto fail; }
        /* stash the relative offset in file_offset until data_start known */
        t->file_offset = off;
        t->layer = sc2_loader_layer_of(t->name);
    }
    gguf->header_end = r.pos;
    {
        unsigned __int128 ds128 = ((unsigned __int128)r.pos + alignment - 1) / alignment * alignment;
        if (ds128 > r.size) { failf("data_start_past_eof data_start>file_size header_end=%llu", (unsigned long long)r.pos); goto fail; }
        gguf->data_start = (uint64_t)ds128;
    }
    for (uint64_t i=0;i<n_tensors;i++) {
        sc3_tensor_t *t=&ts[i];
        unsigned __int128 fo = (unsigned __int128)gguf->data_start + t->file_offset;
        if (fo > UINT64_MAX - t->nbytes) { failf("offset_wrap tensor=%s file_offset_overflow", t->name); goto fail; }
        t->file_offset = (uint64_t)fo;
    }
    /* spans: pass 1 overlap/gap (sorted), pass 2 EOF, then trailing rule */
    sc3_tensor_t **sorted = NULL;
    if (n_tensors) {
        sorted = malloc(n_tensors*sizeof *sorted);
        if (!sorted) { failf("alloc_failed spans"); goto fail; }
        for (uint64_t i=0;i<n_tensors;i++) sorted[i]=&ts[i];
        qsort(sorted,n_tensors,sizeof *sorted,tensor_cmp_offset);
        unsigned __int128 prev_end=0; int have_prev=0;
        for (uint64_t i=0;i<n_tensors;i++) {
            sc3_tensor_t *t=sorted[i];
            unsigned __int128 start=(unsigned __int128)t->file_offset - gguf->data_start;
            unsigned __int128 end=start + t->nbytes;
            if (have_prev) {
                if (start < prev_end) {
                    failf("span_overlap tensor=%s starts_before_prev_end prev_end_rel=%llu", t->name,(unsigned long long)prev_end);
                    free(sorted); goto fail;
                }
                unsigned __int128 allowed=(prev_end + alignment - 1)/alignment*alignment;
                if (start > allowed) {
                    failf("span_gap tensor=%s gap_exceeds_alignment_padding", t->name);
                    free(sorted); goto fail;
                }
            }
            prev_end=end; have_prev=1;
        }
        uint64_t max_end_rel=0;
        for (uint64_t i=0;i<n_tensors;i++) {
            sc3_tensor_t *t=sorted[i];
            unsigned __int128 end128=(unsigned __int128)t->file_offset + t->nbytes;
            if (end128 > r.size) {
                failf("span_past_eof tensor=%s file_offset=%llu nbytes=%llu file_size=%llu", t->name,
                      (unsigned long long)t->file_offset,(unsigned long long)t->nbytes,(unsigned long long)r.size);
                free(sorted); goto fail;
            }
            uint64_t er=(uint64_t)(end128 - gguf->data_start);
            if (er>max_end_rel) max_end_rel=er;
        }
        unsigned __int128 expected=(unsigned __int128)gguf->data_start + max_end_rel;
        if ((unsigned __int128)r.size > expected) {
            uint64_t trailing=(uint64_t)(r.size-expected);
            if (trailing >= alignment) {
                failf("trailing_ge_alignment trailing=%llu alignment=%llu",(unsigned long long)trailing,(unsigned long long)alignment);
                free(sorted); goto fail;
            }
            for (uint64_t k=0;k<trailing;k++) {
                uint8_t z; ssize_t got=pread(fd,&z,1,(off_t)(gguf->data_start+max_end_rel+k));
                if (got!=1 || z!=0) { failf("trailing_nonzero"); free(sorted); goto fail; }
            }
        }
        free(sorted);
    }
    close(fd);
    return 0;
fail:
    close(fd);
    /* tensors stay allocated in gguf for the caller to free; n reflects dict order read */
    return -1;
}
void sc3_free_gguf(sc3_gguf_t *gguf) {
    if (!gguf) return;
    free(gguf->tensors); gguf->tensors=NULL; gguf->n_tensors=0;
}

/* ---------------- sizing / modes ---------------- */
int sc3_tb_for_mode(uint32_t mode, uint32_t *tb_out) {
    switch (mode) {
    case 628: *tb_out=576; return 0;
    case 731: *tb_out=768; return 0;
    case 670: *tb_out=896; return 0;
    case 702: *tb_out=4096; return 0;
    case 647: *tb_out=576; return 0;  /* IQ4_NL split tile-equiv (m2) */
    case 650: *tb_out=704; return 0;  /* Q5_0 in-tile (m2) */
    case 701: *tb_out=2048; return 0; /* BF16 (m2) */
    case 510: *tb_out=1088; return 0; /* Q8_0 tile-equiv (=native row bytes
                                        when rows_per%32==0; 510 blob sizing
                                        uses the padded-native formula in
                                        the q1b pack driver, not this tb) */
    default: return -1;
    }
}
int sc3_blob_bytes_checked(uint64_t R, uint64_t K, uint32_t mode, uint32_t nth,
                           uint64_t *out_bytes, uint64_t *ntiles_per_seg_out, uint64_t *rows_per_out) {
    uint32_t tb; if (sc3_tb_for_mode(mode,&tb)) return -1;
    if (!nth || R==0 || K==0 || (R%nth)!=0 || (K%32)!=0) return -1;
    uint64_t rows_per=R/nth;
    uint64_t ntiles=(rows_per+31)/32;
    unsigned __int128 total=(unsigned __int128)nth*ntiles*(K/32)*tb;
    if (total > UINT64_MAX) return -1;
    if (out_bytes) *out_bytes=(uint64_t)total;
    if (ntiles_per_seg_out) *ntiles_per_seg_out=ntiles;
    if (rows_per_out) *rows_per_out=rows_per;
    return 0;
}
const char *sc3_mode_name(uint32_t mode_pack) {
    switch (mode_pack) {
    case 628: return "628";
    case 731: return "731";
    case 670: return "670";
    case 647: return "647";
    case 650: return "650";
    case 701: return "701";
    case 510: return "510";
    case 702: return "702";
    case SC3_MODE_RAW_1D: return "RAW_1D";
    default: return "UNKNOWN";
    }
}
int sc3_pack_mode_for_type(uint32_t type_id, uint32_t ndims, uint32_t *mode_out) {
    switch (type_id) {
    case 2: if (ndims!=2) return -1; *mode_out=SC3_MODE_Q40_PACK; return 0;   /* Q4_0 */
    case 3: if (ndims!=2) return -1; *mode_out=SC3_MODE_Q41_PACK; return 0;   /* Q4_1 -> 731 explicit */
    case 14: if (ndims!=2) return -1; *mode_out=SC3_MODE_Q6K_PACK; return 0;  /* Q6_K */
    case 0:
        if (ndims==1) { *mode_out=SC3_MODE_RAW_1D; return 0; }                /* F32 1-D raw */
        if (ndims==2) { *mode_out=702; return 0; }                            /* Q1-2: F32 2-D -> 702 */
        return -1;
    case 20: if (ndims!=2 && ndims!=3) return -1; *mode_out=SC3_MODE_IQ4NL_PACK; return 0; /* IQ4_NL */
    case 6: if (ndims!=2) return -1; *mode_out=SC3_MODE_Q50_PACK; return 0;   /* Q5_0 */
    case 8: if (ndims!=2) return -1; *mode_out=SC3_MODE_Q80_PACK; return 0;   /* Q8_0 */
    case 30: if (ndims!=2) return -1; *mode_out=SC3_MODE_BF16_PACK; return 0; /* BF16 */
    default: return -1;
    }
}

/* ---------------- fp16 (packer side: compiler casts) ---------------- */
float sc3_fp16_to_f32(uint16_t hv) { _Float16 h; memcpy(&h,&hv,2); return (float)h; }
uint16_t sc3_f32_to_fp16_rne(float f) { _Float16 h=(_Float16)f; uint16_t u; memcpy(&u,&h,2); return u; }

/* ---------------- writers ---------------- */
static int q41_qu(const uint8_t *qs, int p) { return p<16 ? (qs[p]&0xF) : (qs[p-16]>>4); }
void sc3_write_blob_731(uint8_t *blob, const uint8_t *wq, uint64_t R, uint64_t K, uint32_t nth) {
    uint64_t rows_per=R/nth;
    uint64_t ntiles=(rows_per+31)/32;
    uint64_t nkt=K/32;
    for (uint32_t t=0;t<nth;t++)
      for (uint64_t ti=0;ti<ntiles;ti++)
        for (uint64_t kt=0;kt<nkt;kt++) {
            uint8_t *tile = blob + (((uint64_t)t*ntiles+ti)*nkt+kt)*768ull;
            for (uint32_t j=0;j<32;j++) {
                uint64_t r=(uint64_t)t*rows_per + ti*32 + j;
                /* segment-local pad lanes (ti*32+j >= rows_per) stay zero:
                 * the DSP discards them (cnt-limited last tile) and the
                 * Phase-1 contract pins zero-filled pad tiles. Valid
                 * lanes are byte-identical to the host_main harness. */
                if (r>=R || ti*32 + j >= rows_per) continue;
                const uint8_t *blk = wq + (r*nkt+kt)*20ull;
                uint16_t dh,mh; memcpy(&dh,blk,2); memcpy(&mh,blk+2,2);
                float dv=sc3_fp16_to_f32(dh);
                float coef=sc3_fp16_to_f32(mh); /* static coef m, never folded */
                memcpy(tile+512+j*4,&dv,4);
                memcpy(tile+640+j*4,&coef,4);
                const uint8_t *qs=blk+4;
                for (int i=0;i<4;i++) for (int jj=0;jj<4;jj++) {
                    int plo=8*i+jj, phi=8*i+4+jj;
                    tile[128*i+4*j+jj]=(uint8_t)(q41_qu(qs,plo) | (q41_qu(qs,phi)<<4));
                }
            }
        }
}
static uint8_t q6k_get_quant(const uint8_t *blk, int e) {
    const int c=e/128, w=e%128, g=w/32, l=w%32;
    const uint8_t *ql=blk + c*64, *qh=blk + 128 + c*32;
    uint8_t lo,hi;
    switch (g) {
    case 0: lo=ql[l]&0xF; hi=(qh[l]>>0)&3; break;
    case 1: lo=ql[l+32]&0xF; hi=(qh[l]>>2)&3; break;
    case 2: lo=ql[l]>>4; hi=(qh[l]>>4)&3; break;
    default: lo=ql[l+32]>>4; hi=(qh[l]>>6)&3; break;
    }
    return (uint8_t)(lo|(hi<<4));
}
void sc3_write_blob_670(uint8_t *blob, const uint8_t *wq, uint64_t R, uint64_t K, uint32_t nth) {
    uint64_t rows_per=R/nth;
    uint64_t ntiles=(rows_per+31)/32;
    uint64_t nkt=K/32;
    uint64_t nb=K/256;
    for (uint32_t t=0;t<nth;t++)
      for (uint64_t ti=0;ti<ntiles;ti++)
        for (uint64_t kt=0;kt<nkt;kt++) {
            uint8_t *tile = blob + (((uint64_t)t*ntiles+ti)*nkt+kt)*896ull;
            uint64_t b256=kt/8; int sb=(int)(kt%8); int si=sb*2;
            for (uint32_t j=0;j<32;j++) {
                uint64_t r=(uint64_t)t*rows_per + ti*32 + j;
                /* segment-local pad lanes stay zero (see 731 writer note) */
                if (r>=R || ti*32 + j >= rows_per) continue;
                const uint8_t *blk = wq + (r*nb+b256)*210ull;
                uint16_t dh; memcpy(&dh,blk+208,2);
                float df=sc3_fp16_to_f32(dh);
                int8_t sc0=(int8_t)blk[192+si], sc1=(int8_t)blk[192+si+1];
                float p0=df*(float)sc0, p1=df*(float)sc1;
                uint16_t dv0=sc3_f32_to_fp16_rne(p0), dv1=sc3_f32_to_fp16_rne(p1);
                memcpy(tile+768+j*2,&dv0,2);
                memcpy(tile+768+64+j*2,&dv1,2);
                for (int lk=0;lk<32;lk++) {
                    uint8_t q6=q6k_get_quant(blk, sb*32+lk);
                    int g=lk>>2; int pos=(int)(j*4+(lk&3));
                    tile[(g>>1)*128+pos] |= (uint8_t)((q6&0xF)<<((g&1)*4));
                    tile[512+(g>>2)*128+pos] |= (uint8_t)((q6>>4)<<((g&3)*2));
                }
            }
        }
}

/* Q1-2 writers (host_main.c tile formats; segment order t,ti,kt).
 * Pad lanes (segment-local rows >= rows_per) stay zero; the caller
 * zeroes the blob. Valid lanes mirror m2 byte-for-byte. */
void sc3_write_blob_647(uint8_t *blob, const uint8_t *wq, uint64_t R, uint64_t K, uint32_t nth) {
    uint64_t rows_per=R/nth;
    uint64_t ntiles=(rows_per+31)/32;
    uint64_t nkt=K/32;
    for (uint32_t t=0;t<nth;t++)
      for (uint64_t ti=0;ti<ntiles;ti++)
        for (uint64_t kt=0;kt<nkt;kt++) {
            uint64_t segoff = (((uint64_t)t*ntiles+ti)*nkt)*576ull;
            uint8_t *tile = blob + segoff + kt*512ull;
            uint8_t *scbase = blob + segoff + nkt*512ull + kt*64ull;
            for (uint32_t j=0;j<32;j++) {
                uint64_t r=(uint64_t)t*rows_per + ti*32 + j;
                if (r>=R || ti*32 + j >= rows_per) continue;
                const uint8_t *blk = wq + (r*nkt+kt)*18ull; /* {fp16 d; qs[16]} */
                memcpy(scbase + 2*j, blk, 2);
                const uint8_t *qs = blk + 2;
                for (int i=0;i<4;i++) for (int jj=0;jj<4;jj++) {
                    int plo=8*i+jj, phi=8*i+4+jj;
                    uint8_t lo=(plo<16)?(qs[plo]&0xF):(qs[plo-16]>>4);
                    uint8_t hi=(phi<16)?(qs[phi]&0xF):(qs[phi-16]>>4);
                    tile[128*i+4*j+jj]=(uint8_t)(lo | (hi<<4));
                }
            }
        }
}
void sc3_write_blob_650(uint8_t *blob, const uint8_t *wq, uint64_t R, uint64_t K, uint32_t nth) {
    uint64_t rows_per=R/nth;
    uint64_t ntiles=(rows_per+31)/32;
    uint64_t nkt=K/32;
    for (uint32_t t=0;t<nth;t++)
      for (uint64_t ti=0;ti<ntiles;ti++)
        for (uint64_t kt=0;kt<nkt;kt++) {
            uint8_t *tile = blob + (((uint64_t)t*ntiles+ti)*nkt+kt)*704ull;
            for (uint32_t j=0;j<32;j++) {
                uint64_t r=(uint64_t)t*rows_per + ti*32 + j;
                if (r>=R || ti*32 + j >= rows_per) continue;
                const uint8_t *blk = wq + (r*nkt+kt)*22ull; /* {fp16 d; qh[4]; qs[16]} */
                uint32_t qh; memcpy(&qh, blk+2, 4);
                memcpy(tile+640+j*2, blk, 2);
                for (int jj=0;jj<4;jj++) {
                    uint8_t pb=0;
                    for (int g=0;g<8;g++) {
                        int c=4*g+jj;
                        int hb=(int)((qh>>c)&1u);
                        int bit=2*(c/8)+((c%8>=4)?1:0);
                        if (!hb) pb|=(uint8_t)(1u<<bit);
                    }
                    tile[512+4*j+jj]=pb;
                }
                const uint8_t *qs = blk + 6;
                for (int i=0;i<4;i++) for (int jj=0;jj<4;jj++) {
                    int plo=8*i+jj, phi=8*i+4+jj;
                    uint8_t lo=(plo<16)?(qs[plo]&0xF):(qs[plo-16]>>4);
                    uint8_t hi=(phi<16)?(qs[phi]&0xF):(qs[phi-16]>>4);
                    tile[128*i+4*j+jj]=(uint8_t)(lo | (hi<<4));
                }
            }
        }
}
void sc3_write_blob_701(uint8_t *blob, const uint8_t *wq, uint64_t R, uint64_t K, uint32_t nth) {
    uint64_t rows_per=R/nth;
    uint64_t ntiles=(rows_per+31)/32;
    uint64_t nkt=K/32;
    for (uint32_t t=0;t<nth;t++)
      for (uint64_t ti=0;ti<ntiles;ti++)
        for (uint64_t kt=0;kt<nkt;kt++) {
            uint8_t *tile = blob + (((uint64_t)t*ntiles+ti)*nkt+kt)*2048ull;
            for (uint32_t j=0;j<32;j++) {
                uint64_t r=(uint64_t)t*rows_per + ti*32 + j;
                if (r>=R || ti*32 + j >= rows_per) continue;
                const uint16_t *wr = (const uint16_t *)(wq + r*K*2ull);
                for (int cp=0;cp<16;cp++) for (int pp=0;pp<2;pp++) {
                    uint16_t hv=wr[kt*32+2*cp+pp];
                    memcpy(tile+cp*128+2*(pp*32+(int)j), &hv, 2);
                }
            }
        }
}
void sc3_write_blob_510(uint8_t *blob, const uint8_t *wq, uint64_t R, uint64_t K) {
    uint64_t nkt=K/32;
    uint64_t rowbytes=nkt*34ull;
    uint64_t Rp=((R+7)/8)*8;
    for (uint64_t r=0;r<R;r++)
        memcpy(blob + r*rowbytes, wq + r*rowbytes, (size_t)rowbytes);
    for (uint64_t r=R;r<Rp;r++)
        memset(blob + r*rowbytes, 0, (size_t)rowbytes);
}

/* Q1-2 multi-shard parser (see header). Structurally a copy of
 * sc3_parse_gguf with: split.* capture (any int kv type), no 2-D
 * shape gate, q1b trait fallback for IQ4_NL. Span-gap invariant and
 * trailing rule are identical (W11-strict). */
static int q1b_traits(uint32_t type_id, uint64_t *be, uint64_t *bb) {
    if (sc2_loader_type_traits(type_id, be, bb)==0) return 0;
    switch (type_id) {
    case 20: *be=32; *bb=18; return 0; /* IQ4_NL */
    case 16: *be=256; *bb=66; return 0; /* IQ2_XXS */
    case 17: *be=256; *bb=74; return 0; /* IQ2_XS */
    case 18: *be=256; *bb=98; return 0; /* IQ3_XXS */
    case 21: *be=256; *bb=110; return 0; /* IQ3_S */
    case 22: *be=256; *bb=82; return 0; /* IQ2_S */
    case 23: *be=256; *bb=136; return 0; /* IQ4_XS */
    case 19: *be=256; *bb=50; return 0; /* IQ1_S */
    case 29: *be=256; *bb=56; return 0; /* IQ1_M */
    case 39: *be=32; *bb=17; return 0; /* MXFP4 */
    case 40: *be=64; *bb=36; return 0; /* NVFP4 */
    case 41: *be=128; *bb=18; return 0; /* Q1_0 */
    case 42: *be=64; *bb=18; return 0; /* Q2_0 */
    case 43: *be=1; *bb=1; return 0; /* F8_E4M3 */
    default: return -1;
    }
}
static int q1b_read_int_kv(reader_t *r, uint32_t vt, int64_t *out) {
    uint8_t b[8]; uint64_t u=0; int64_t s=0;
    switch (vt) {
    case 0: if (rd_bytes(r,b,1)) return -1; *out=b[0]; return 0;
    case 1: if (rd_bytes(r,b,1)) return -1; *out=(int8_t)b[0]; return 0;
    case 2: if (rd_bytes(r,b,2)) return -1; *out=(uint16_t)(b[0]|(b[1]<<8)); return 0;
    case 3: if (rd_bytes(r,b,2)) return -1; u=(uint16_t)(b[0]|(b[1]<<8)); *out=(int16_t)u; return 0;
    case 4: if (rd_bytes(r,b,4)) return -1; *out=(uint32_t)(b[0]|(b[1]<<8)|(b[2]<<16)|((uint32_t)b[3]<<24)); return 0;
    case 5: { uint32_t x; if (rd_u32(r,&x)) return -1; *out=(int32_t)x; return 0; }
    case 10: if (rd_u64(r,&u)) return -1; if (u>(uint64_t)INT64_MAX) return -1; *out=(int64_t)u; return 0;
    case 11: if (rd_u64(r,&u)) return -1; *out=(int64_t)u; return 0;
    default: (void)s; return -1;
    }
}
int sc3_parse_gguf_q1b(const char *path, sc3_gguf_t *gguf, char *err, size_t errcap) {
    g_err = err; g_errcap = errcap;
    if (err && errcap) err[0]=0;
    memset(gguf, 0, sizeof *gguf);
    int fd = open(path, O_RDONLY);
    if (fd < 0) return failf("open_failed path=%s", path);
    struct stat st;
    if (fstat(fd,&st) || st.st_size < 0) { close(fd); return failf("stat_failed path=%s", path); }
    reader_t r; r.fd=fd; r.size=(uint64_t)st.st_size; r.pos=0;
    gguf->file_size = r.size;
    uint8_t magic[4];
    if (rd_bytes(&r,magic,4)) { close(fd); return -1; }
    if (memcmp(magic,"GGUF",4)!=0) { close(fd); return failf("magic_bad expected_GGUF"); }
    uint32_t version; if (rd_u32(&r,&version)) { close(fd); return -1; }
    if (version != 3) { close(fd); return failf("version_unsupported version=%u expected=3", version); }
    uint64_t n_tensors=0, n_kv=0;
    if (rd_u64(&r,&n_tensors) || rd_u64(&r,&n_kv)) { close(fd); return -1; }
    if (n_tensors > 100000) { close(fd); return failf("tensor_count_implausible count=%llu", (unsigned long long)n_tensors); }
    gguf->n_kv = n_kv;
    uint64_t alignment = 32, strides[GGUF_REPACKED_MOST], n_strides = 0, at_stride = 0;
    for (uint64_t i=0;i<n_kv;i++) {
        char key[512]; uint32_t vt;
        if (rd_str(&r,key,sizeof key,"kv_key") || rd_u32(&r,&vt)) { close(fd); return -1; }
        if (strcmp(key,"general.alignment")==0) {
            if (vt != 4) { close(fd); return failf("alignment_type key=general.alignment type=%u expected=UINT32(4)", vt); }
            uint32_t av; if (rd_u32(&r,&av)) { close(fd); return -1; }
            alignment = av;
        } else if (!strcmp(key,"split.no") || !strcmp(key,"split.count") || !strcmp(key,"split.tensors.count")) {
            int64_t v;
            if (q1b_read_int_kv(&r, vt, &v)) { close(fd); return failf("split_kv_bad key=%s type=%u", key, vt); }
            gguf->has_split = 1;
            if (!strcmp(key,"split.no")) gguf->split_no = v;
            else if (!strcmp(key,"split.count")) gguf->split_count = v;
            else gguf->split_tensors_count = v;
        } else if (!strcmp(key,GGUF_REPACKED_KEY "version") || !strcmp(key,GGUF_REPACKED_KEY "chip")) {
            uint32_t v; if (vt != 4) { close(fd); return failf("its notes about repacking are damaged"); }
            if (rd_u32(&r,&v)) { close(fd); return -1; }
            if (key[strlen(GGUF_REPACKED_KEY)] == 'v') gguf->repacked_version = v; else gguf->repacked_chip = v;
        } else if (!strcmp(key,GGUF_REPACKED_KEY "strides")) {
            uint32_t et; if (vt != 9) { close(fd); return failf("its notes about repacking are damaged"); }
            if (rd_u32(&r,&et) || rd_u64(&r,&n_strides)) { close(fd); return -1; }
            if (et != 10 || n_strides > GGUF_REPACKED_MOST) { close(fd); return failf("its notes about repacking are damaged"); }
            for (uint64_t k=0;k<n_strides;k++) if (rd_u64(&r,strides+k)) { close(fd); return -1; }
        } else if (skip_kv_value(&r,vt,key,0)) { close(fd); return -1; }
    }
    if (alignment==0 || alignment>65536 || (alignment & (alignment-1))!=0) {
        close(fd); return failf("alignment_invalid general.alignment=%llu not_pow2_in_[1,65536]", (unsigned long long)alignment);
    }
    gguf->alignment = alignment;
    if (gguf->repacked_version > GGUF_REPACKED_VERSION) { close(fd); return failf("it was repacked by a newer hexed (version %u of such files, this one reads %u). Repack the original model again, or update hexed", gguf->repacked_version, GGUF_REPACKED_VERSION); }
    if (gguf->repacked_version && (gguf->has_split || alignment % GGUF_REPACKED_PAGE)) { close(fd); return failf("its notes about repacking are damaged"); }
    sc3_tensor_t *ts = calloc(n_tensors?n_tensors:1, sizeof *ts);
    if (!ts) { close(fd); return failf("alloc_failed tensors=%llu", (unsigned long long)n_tensors); }
    gguf->tensors = ts; gguf->n_tensors = n_tensors;
    for (uint64_t i=0;i<n_tensors;i++) {
        sc3_tensor_t *t = &ts[i]; t->idx=(uint32_t)i;
        uint32_t nd=0; uint32_t type_id=0; uint64_t off=0;
        if (rd_str(&r,t->name,sizeof t->name,"tensor_name") || rd_u32(&r,&nd)) goto qfail;
        t->ndims = nd;
        if (nd > 4) { failf("ndims_invalid tensor=%s ndims=%u max=4", t->name, nd); goto qfail; }
        for (uint32_t d=0;d<nd;d++) if (rd_u64(&r,&t->dims[d])) goto qfail;
        if (rd_u32(&r,&type_id) || rd_u64(&r,&off)) goto qfail;
        t->repacked = gguf_repacked_kernel(type_id); t->type_id = type_id = gguf_plain_type(type_id);
        for (uint64_t j=0;j<i;j++)
            if (strcmp(ts[j].name,t->name)==0) { failf("duplicate_name tensor=%s first_idx=%llu", t->name, (unsigned long long)j); goto qfail; }
        for (uint32_t d=0;d<nd;d++)
            if (t->dims[d]==0) { failf("zero_dim tensor=%s dim=%u", t->name, d); goto qfail; }
        uint64_t be=0, bb=0;
        if (q1b_traits(type_id,&be,&bb)) {
            failf("unmapped_type_traits tensor=%s type_id=%u", t->name, type_id); goto qfail;
        }
        unsigned __int128 elems128 = 1;
        for (uint32_t d=0;d<nd;d++) {
            if (elems128 > (unsigned __int128)UINT64_MAX / t->dims[d]) { failf("elems_overflow tensor=%s", t->name); goto qfail; }
            elems128 *= t->dims[d];
        }
        if (nd==0) elems128 = 1;
        for (uint32_t d=0;d<nd;d++)
            if (t->dims[d] > 0xffffffffull) { failf("dim_too_large tensor=%s dim=%llu", t->name, (unsigned long long)t->dims[d]); goto qfail; }
        t->elems = (uint64_t)elems128;
        if (be>1 && (t->elems % be)!=0) {
            failf("elems_not_multiple_of_block tensor=%s elems=%llu block_elems=%llu", t->name,
                  (unsigned long long)t->elems, (unsigned long long)be); goto qfail;
        }
        unsigned __int128 nb128 = (unsigned __int128)(t->elems/be)*bb;
        if (nb128 > UINT64_MAX) { failf("nbytes_overflow tensor=%s", t->name); goto qfail; }
        t->nbytes = (uint64_t)nb128;
        if (t->repacked) { /* its size in this file comes from the list of strides */
            const uint64_t s = at_stride < n_strides ? strides[at_stride++] : 0;
            if (!gguf->repacked_version || nd != 3 || !s || s % GGUF_REPACKED_PAGE || s > UINT64_MAX / t->dims[2]) { failf("its notes about repacking are damaged"); goto qfail; }
            t->plain_nbytes = t->nbytes; t->nbytes = s * t->dims[2];
        }
        /* NO 2-D shape gate in q1b (per-mode validation in pack driver) */
        if (alignment && (off % alignment)!=0) {
            failf("offset_alignment tensor=%s offset=%llu alignment=%llu", t->name,
                  (unsigned long long)off,(unsigned long long)alignment); goto qfail;
        }
        if (off > UINT64_MAX - t->nbytes) { failf("offset_wrap tensor=%s offset=%llu nbytes=%llu", t->name,(unsigned long long)off,(unsigned long long)t->nbytes); goto qfail; }
        t->file_offset = off;
        t->layer = sc2_loader_layer_of(t->name);
    }
    if (at_stride != n_strides) { failf("its notes about repacking are damaged"); goto qfail; }
    gguf->header_end = r.pos;
    {
        unsigned __int128 ds128 = ((unsigned __int128)r.pos + alignment - 1) / alignment * alignment;
        if (ds128 > r.size) { failf("data_start_past_eof data_start>file_size header_end=%llu", (unsigned long long)r.pos); goto qfail; }
        gguf->data_start = (uint64_t)ds128;
    }
    for (uint64_t i=0;i<n_tensors;i++) {
        sc3_tensor_t *t=&ts[i];
        unsigned __int128 fo = (unsigned __int128)gguf->data_start + t->file_offset;
        if (fo > UINT64_MAX - t->nbytes) { failf("offset_wrap tensor=%s file_offset_overflow", t->name); goto qfail; }
        t->file_offset = (uint64_t)fo;
    }
    {
        sc3_tensor_t **sorted = NULL;
        if (n_tensors) {
            sorted = malloc(n_tensors*sizeof *sorted);
            if (!sorted) { failf("alloc_failed spans"); goto qfail; }
            for (uint64_t i=0;i<n_tensors;i++) sorted[i]=&ts[i];
            qsort(sorted,n_tensors,sizeof *sorted,tensor_cmp_offset);
            unsigned __int128 prev_end=0; int have_prev=0;
            for (uint64_t i=0;i<n_tensors;i++) {
                sc3_tensor_t *t=sorted[i];
                unsigned __int128 start=(unsigned __int128)t->file_offset - gguf->data_start;
                unsigned __int128 end=start + t->nbytes;
                if (have_prev) {
                    if (start < prev_end) {
                        failf("span_overlap tensor=%s starts_before_prev_end prev_end_rel=%llu", t->name,(unsigned long long)prev_end);
                        free(sorted); goto qfail;
                    }
                    unsigned __int128 allowed=(prev_end + alignment - 1)/alignment*alignment;
                    if (start > allowed) {
                        failf("span_gap tensor=%s gap_exceeds_alignment_padding", t->name);
                        free(sorted); goto qfail;
                    }
                }
                prev_end=end; have_prev=1;
            }
            uint64_t max_end_rel=0;
            for (uint64_t i=0;i<n_tensors;i++) {
                sc3_tensor_t *t=sorted[i];
                unsigned __int128 end128=(unsigned __int128)t->file_offset + t->nbytes;
                if (end128 > r.size) {
                    failf("span_past_eof tensor=%s file_offset=%llu nbytes=%llu file_size=%llu", t->name,
                          (unsigned long long)t->file_offset,(unsigned long long)t->nbytes,(unsigned long long)r.size);
                    free(sorted); goto qfail;
                }
                uint64_t er=(uint64_t)(end128 - gguf->data_start);
                if (er>max_end_rel) max_end_rel=er;
            }
            unsigned __int128 expected=(unsigned __int128)gguf->data_start + max_end_rel;
            if ((unsigned __int128)r.size > expected) {
                uint64_t trailing=(uint64_t)(r.size-expected);
                if (trailing >= alignment) {
                    failf("trailing_ge_alignment trailing=%llu alignment=%llu",(unsigned long long)trailing,(unsigned long long)alignment);
                    free(sorted); goto qfail;
                }
                for (uint64_t k=0;k<trailing;k++) {
                    uint8_t z; ssize_t got=pread(fd,&z,1,(off_t)(gguf->data_start+max_end_rel+k));
                    if (got!=1 || z!=0) { failf("trailing_nonzero"); free(sorted); goto qfail; }
                }
            }
            free(sorted);
        }
    }
    close(fd);
    return 0;
qfail:
    close(fd);
    return -1;
}

/* ---------------- arena plans ---------------- */
static int arena512x3_id_for(const sc3_tensor_t *t) {
    if (t->layer <= 8) return 0;          /* token_embd (-2) + blk.0-8 */
    if (t->layer <= 26) return 1;         /* blk.9-26 */
    return 2;                             /* blk.27 + output (9999) */
}
static int relocated2_id_for(const sc3_tensor_t *t) {
    if (strcmp(t->name,"token_embd.weight")==0) return 0;
    if (t->layer>=0 && t->layer<=8 && t->mode_pack!=SC3_MODE_RAW_1D) return 0;
    if (strcmp(t->name,"blk.9.attn_k.weight")==0 || strcmp(t->name,"blk.9.attn_v.weight")==0) return 0;
    return 1;
}
int sc3_assign_arena_plans(sc3_tensor_t *ordered, uint64_t n, uint64_t header_reserve) {
    unsigned __int128 x3[3]={0,0,0}, r2[2]={0,0};
    for (uint64_t i=0;i<n;i++) {
        sc3_tensor_t *t=&ordered[i];
        unsigned __int128 o1=(unsigned __int128)header_reserve + t->pack_offset;
        if (o1>UINT64_MAX) return -1;
        t->arena_1gib_id=0; t->arena_1gib_off=(uint64_t)o1;
        int a3=arena512x3_id_for(t);
        unsigned __int128 o3=(unsigned __int128)header_reserve + x3[a3];
        if (o3>UINT64_MAX) return -1;
        t->arena_512x3_id=(uint32_t)a3; t->arena_512x3_off=(uint64_t)o3;
        x3[a3]+=t->pack_nbytes; if (x3[a3]>UINT64_MAX) return -1;
        int a2=relocated2_id_for(t);
        unsigned __int128 o2=(unsigned __int128)header_reserve + r2[a2];
        if (o2>UINT64_MAX) return -1;
        t->arena_2x512_reloc_id=(uint32_t)a2; t->arena_2x512_reloc_off=(uint64_t)o2;
        r2[a2]+=t->pack_nbytes; if (r2[a2]>UINT64_MAX) return -1;
    }
    return 0;
}
uint64_t sc3_strict2_feasible_count(const sc3_tensor_t *ordered, uint64_t n,
                                    uint64_t header_reserve, int header_in_both) {
    unsigned __int128 total=0;
    for (uint64_t i=0;i<n;i++) total+=ordered[i].pack_nbytes;
    uint64_t feasible=0;
    unsigned __int128 prefix=0;
    for (uint64_t b=0;b<=n;b++) {
        unsigned __int128 suffix=total-prefix;
        unsigned __int128 a0=prefix+header_reserve;
        unsigned __int128 a1=suffix+(header_in_both?(unsigned __int128)header_reserve:0);
        if (a0<=SC3_512_MIB && a1<=SC3_512_MIB) feasible++;
        if (b<n) prefix+=ordered[b].pack_nbytes;
    }
    return feasible;
}
