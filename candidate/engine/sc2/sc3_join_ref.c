/* sc3_join_ref.c - S-C3 S0 join host reference tool (host gcc only).
 *
 * Contract: the sc3-join design note. Two main
 * subcommands:
 *   plan   J0 host-only: manifest slice extraction + asserts, act/
 *          resid generation, host staging bytes, grouped+true refs
 *          from pack tiles, Python-sample dumps, VTCM-need
 *          reimplementation, S-arena layout emission, 670 edge/pad
 *          host asserts, tied-gather host leg (labelled non-DSP).
 *   verify Post-run: recomputes the same refs/staging from pack+acts
 *          and gates the DSP dumps per element (tolerance FORM
 *          preregistered: maxabs <= 1e-3*max|ref_scaled|).
 * Plus small check-* subcommands backing the JN host negatives
 * No rpcmem/fastrpc symbols (host-only; audited by runner).
 *
 * Independence: inverse tile readers below are written fresh from
 * the kernel/validator tile addressing (628 split-scale strip
 * layout; 731 contiguous 768B tiles dv@512/coef@640; 670 lo/hi
 * planes + fp16 dv@768). This TU never calls packer writer
 * functions (no sc3_repack linkage). Grouped refs use tile dequant
 * x qa integers in double, then the per-mode epilogue in double
 * (628 asc*g; 731 resid+asc*g; 670 asc*g) -- the kernels emit
 * pre-asc qa units, so the epilogue placement is explicit here.
 *
 * Sizes are uint64_t end to end. Blobs/GGUF are mmap read-only;
 * slice FNVs are computed in place (no second pack copy is made).
 */
#define _POSIX_C_SOURCE 200809L
#define _DEFAULT_SOURCE 1
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <inttypes.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>
#include <sys/stat.h>
#include <sys/mman.h>

#define JOIN_W_BYTES 1072926720ULL
#define JOIN_BLOBS_BYTES 1072795648ULL
#define JOIN_HDR_RESERVE 131072ULL
#define JOIN_NTENSORS 310
#define JOIN_VOCAB 151936ULL
#define JOIN_GUARD_BYTES 4096ULL

static int fail2(const char *where, const char *detail) {
    fprintf(stderr, "SC3JOINREF_FAIL where=%s detail=%s\n", where, detail);
    return 2;
}

/* ---------------- small utilities ---------------- */
static uint16_t rd16(const uint8_t *p) { return (uint16_t)p[0] | ((uint16_t)p[1] << 8); }
static uint32_t rd32b(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static float f32_of_bits(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static uint32_t bits_of_f32(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static uint64_t align128(uint64_t x) { return (x + 127ull) & ~127ull; }

/* fp16 -> f32 (exact widening, integer form) */
static float fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    int exp = (h >> 10) & 0x1f;
    uint32_t frac = h & 0x3ffu;
    uint32_t bits;
    if (exp == 31) bits = sign | (0xffu << 23) | (frac << 13);
    else if (exp == 0) {
        if (!frac) return sign ? -0.0f : 0.0f;
        int e = -14;
        while (!(frac & 0x400u)) { frac <<= 1; e--; }
        frac &= 0x3ffu;
        bits = sign | ((uint32_t)(e + 127) << 23) | (frac << 13);
    } else bits = sign | ((uint32_t)(exp + 112) << 23) | (frac << 13);
    return f32_of_bits(bits);
}
/* f32 -> fp16 round-to-nearest-even (integer form) */
static uint16_t f32_to_fp16_rne(float f) {
    uint32_t x = bits_of_f32(f);
    uint32_t sign = (x >> 16) & 0x8000u;
    int xf = (int)((x >> 23) & 0xff);
    int e = xf - 112;
    uint32_t m = x & 0x7fffffu;
    if (xf == 255) {
        if (!m) return (uint16_t)(sign | 0x7c00u);
        uint32_t p = m >> 13; if (!p) p = 1;
        return (uint16_t)(sign | 0x7c00u | p);
    }
    if (e >= 31) return (uint16_t)(sign | 0x7c00u);
    if (e <= 0) {
        m |= 0x800000u;
        int shift = 14 - e;
        if (shift > 24) return (uint16_t)sign;
        uint32_t res = m >> shift;
        uint32_t rem = m & ((1u << shift) - 1u);
        uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (res & 1u))) res++;
        return (uint16_t)(sign | res);
    }
    uint32_t res = ((uint32_t)e << 10) | (m >> 13);
    uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (res & 1u))) res++;
    return (uint16_t)(sign | res);
}

/* ---------------- SHA-256 (streaming file) ---------------- */
typedef struct { uint32_t s[8]; uint64_t total; uint8_t block[64]; size_t used; } jsha;
static uint32_t jr_(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
static void jsha_compress(jsha *c, const uint8_t *p) {
    static const uint32_t KK[64]={
     0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
     0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
     0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
     0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
     0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
     0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
     0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
     0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u};
    uint32_t w[64];
    for (int i=0;i<16;i++) w[i]=((uint32_t)p[4*i]<<24)|((uint32_t)p[4*i+1]<<16)|((uint32_t)p[4*i+2]<<8)|p[4*i+3];
    for (int i=16;i<64;i++)
        w[i]=w[i-16]+(jr_(w[i-15],7)^jr_(w[i-15],18)^(w[i-15]>>3))+w[i-7]+(jr_(w[i-2],17)^jr_(w[i-2],19)^(w[i-2]>>10));
    uint32_t a=c->s[0],b=c->s[1],cc=c->s[2],d=c->s[3],e=c->s[4],f=c->s[5],g=c->s[6],h=c->s[7];
    for (int i=0;i<64;i++){
        uint32_t t1=h+(jr_(e,6)^jr_(e,11)^jr_(e,25))+((e&f)^(~e&g))+KK[i]+w[i];
        uint32_t t2=(jr_(a,2)^jr_(a,13)^jr_(a,22))+((a&b)^(a&cc)^(b&cc));
        h=g;g=f;f=e;e=d+t1;d=cc;cc=b;b=a;a=t1+t2;
    }
    c->s[0]+=a;c->s[1]+=b;c->s[2]+=cc;c->s[3]+=d;c->s[4]+=e;c->s[5]+=f;c->s[6]+=g;c->s[7]+=h;
}
static void jsha_feed(jsha *c, const uint8_t *p, size_t n, int count_it) {
    if (count_it) c->total += n;
    while (n) {
        size_t room = 64 - c->used; if (room > n) room = n;
        memcpy(c->block + c->used, p, room); c->used += room; p += room; n -= room;
        if (c->used == 64) { jsha_compress(c, c->block); c->used = 0; }
    }
}
static int jsha_file(const char *path, char hex[65]) {
    FILE *f = fopen(path, "rb"); if (!f) return -1;
    jsha c; memset(&c, 0, sizeof c);
    c.s[0]=0x6a09e667u;c.s[1]=0xbb67ae85u;c.s[2]=0x3c6ef372u;c.s[3]=0xa54ff53au;
    c.s[4]=0x510e527fu;c.s[5]=0x9b05688cu;c.s[6]=0x1f83d9abu;c.s[7]=0x5be0cd19u;
    uint8_t buf[1048576]; size_t got;
    while ((got = fread(buf, 1, sizeof buf, f)) > 0) jsha_feed(&c, buf, got, 1);
    int bad = ferror(f); fclose(f); if (bad) return -1;
    uint64_t bits = c.total * 8u;
    uint8_t one = 0x80, zero = 0; jsha_feed(&c, &one, 1, 0);
    while (c.used != 56) jsha_feed(&c, &zero, 1, 0);
    uint8_t lb[8]; for (int i=0;i<8;i++) lb[i]=(uint8_t)(bits>>(56-8*i));
    memcpy(c.block + c.used, lb, 8); jsha_compress(&c, c.block);
    static const char hx[] = "0123456789abcdef";
    for (int i=0;i<8;i++) for (int j=0;j<4;j++){ uint8_t by=(uint8_t)(c.s[i]>>(24-8*j)); hex[8*i+2*j]=hx[by>>4]; hex[8*i+2*j+1]=hx[by&15]; }
    hex[64] = 0; return 0;
}

/* ---------------- word-wise FNV-1a (P1 dma_sum definition) ---------------- */
static uint64_t fnv_of(const uint8_t *p, uint64_t len) {
    uint64_t h = 14695981039346656037ULL;
    uint64_t i = 0;
    while (i + 8 <= len) { uint64_t w; memcpy(&w, p + i, 8); h ^= w; h *= 1099511628211ULL; i += 8; }
    while (i < len) { h ^= p[i]; h *= 1099511628211ULL; i++; }
    return h;
}

/* ---------------- file helpers ---------------- */
static char *read_all(const char *path, size_t *leno) {
    FILE *f = fopen(path, "rb"); if (!f) return NULL;
    if (fseek(f, 0, SEEK_END)) { fclose(f); return NULL; }
    long sz = ftell(f); if (sz < 0) { fclose(f); return NULL; }
    rewind(f);
    char *b = malloc((size_t)sz + 1); if (!b) { fclose(f); return NULL; }
    if (sz > 0 && fread(b, 1, (size_t)sz, f) != (size_t)sz) { free(b); fclose(f); return NULL; }
    fclose(f); b[sz] = 0; if (leno) *leno = (size_t)sz; return b;
}
static uint8_t *mmap_ro(const char *path, uint64_t *size_out) {
    int fd = open(path, O_RDONLY); if (fd < 0) return NULL;
    struct stat st; if (fstat(fd, &st) != 0 || st.st_size <= 0) { close(fd); return NULL; }
    uint8_t *p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (p == MAP_FAILED) return NULL;
    *size_out = (uint64_t)st.st_size;
    return p;
}
static int write_file(const char *path, const void *data, uint64_t len) {
    FILE *f = fopen(path, "wb"); if (!f) return -1;
    if (len && fwrite(data, 1, (size_t)len, f) != (size_t)len) { fclose(f); return -1; }
    return fclose(f) == 0 ? 0 : -1;
}
static uint8_t *read_file(const char *path, uint64_t *len_out) {
    size_t len = 0; char *b = read_all(path, &len);
    if (!b) return NULL;
    *len_out = len; return (uint8_t *)b;
}

/* ---------------- manifest parsing ---------------- */
typedef struct {
    char name[160], mode_pack[16], roles[256], type[16];
    uint64_t R, K, pack_off, pack_bytes, tb, off_arena, native_off, pad_rows, ntiles_seg;
} mtensor_t;

static const char *m_key(const char *o, const char *key) {
    char pat[80]; snprintf(pat, sizeof pat, "\"%s\"", key);
    const char *p = strstr(o, pat); if (!p) return NULL; p += strlen(pat);
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
    if (*p != ':') return NULL;
    p++;
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
    return p;
}
static int m_ull(const char *o, const char *k, uint64_t *v) {
    const char *p = m_key(o, k); if (!p) return -1;
    char *e = NULL; unsigned long long x = strtoull(p, &e, 10);
    if (e == p) return -1;
    *v = x; return 0;
}
static int m_str(const char *o, const char *k, char *out, size_t cap) {
    const char *p = m_key(o, k); if (!p || *p != '"') return -1; p++;
    size_t n = 0;
    while (*p && *p != '"') { char ch = *p++; if (ch == '\\' && *p) { char e2 = *p++; ch = (e2 == 'n') ? '\n' : (e2 == 't') ? '\t' : (e2 == 'r') ? '\r' : e2; } if (n + 1 >= cap) return -1; out[n++] = ch; }
    if (*p != '"') return -1;
    out[n] = 0; return 0;
}
static int parse_manifest(const char *path, mtensor_t **out, int *nout) {
    size_t len = 0; char *text = read_all(path, &len);
    if (!text) return fail2("manifest_read", path);
    const char *p = m_key(text, "tensors"); if (!p || *p != '[') { free(text); return fail2("manifest_tensors", "missing tensors array"); }
    p++;
    mtensor_t *arr = NULL; int n = 0, cap = 0;
    while (*p) {
        while (*p && *p != '{' && *p != ']') p++;
        if (!*p || *p == ']') break;
        const char *start = p; int depth = 0, instr = 0, esc = 0;
        while (*p) {
            char ch = *p;
            if (instr) { if (esc) esc = 0; else if (ch == '\\') esc = 1; else if (ch == '"') instr = 1 - 1; }
            else if (ch == '"') instr = 1;
            else if (ch == '{') depth++;
            else if (ch == '}') { depth--; if (!depth) { p++; break; } }
            p++;
        }
        if (depth) { free(text); return fail2("manifest_obj", "unbalanced tensor object"); }
        size_t olen = (size_t)(p - start);
        char *obj = malloc(olen + 1); if (!obj) { free(text); return fail2("manifest_obj", "oom"); }
        memcpy(obj, start, olen); obj[olen] = 0;
        if (n == cap) { cap = cap ? cap * 2 : 64; mtensor_t *nb = realloc(arr, (size_t)cap * sizeof *nb); if (!nb) { free(obj); free(text); return fail2("manifest_obj", "oom"); } arr = nb; }
        mtensor_t *t = &arr[n]; memset(t, 0, sizeof *t);
        int bad = 0;
        bad |= m_str(obj, "name", t->name, sizeof t->name);
        bad |= m_str(obj, "mode_pack", t->mode_pack, sizeof t->mode_pack);
        bad |= m_str(obj, "type", t->type, sizeof t->type);
        bad |= m_str(obj, "role_flags", t->roles, sizeof t->roles);
        bad |= m_ull(obj, "R", &t->R);
        bad |= m_ull(obj, "K", &t->K);
        bad |= m_ull(obj, "pack_offset", &t->pack_off);
        bad |= m_ull(obj, "pack_nbytes", &t->pack_bytes);
        bad |= m_ull(obj, "tb", &t->tb);
        bad |= m_ull(obj, "off_in_arena_1gib", &t->off_arena);
        bad |= m_ull(obj, "native_file_offset", &t->native_off);
        if (m_ull(obj, "pad_rows", &t->pad_rows) != 0) t->pad_rows = 0;
        if (m_ull(obj, "ntiles_per_seg", &t->ntiles_seg) != 0) t->ntiles_seg = 0;
        free(obj);
        if (bad) { free(text); return fail2("manifest_obj_fields", t->name[0] ? t->name : "?"); }
        n++;
    }
    free(text);
    *out = arr; *nout = n;
    return 0;
}
static const mtensor_t *find_tensor(const mtensor_t *ts, int n, const char *name) {
    for (int i = 0; i < n; i++) if (!strcmp(ts[i].name, name)) return &ts[i];
    return NULL;
}

/* ---------------- P1 plan cross-check ---------------- */
typedef struct { char name[160]; uint64_t pack_off, pack_len, arena_off, pack_cs; } p1row_t;
static int parse_p1plan(const char *path, p1row_t **out, int *nout, uint64_t *arena_total) {
    char *text = NULL; size_t len = 0;
    { FILE *f = fopen(path, "r"); if (!f) return fail2("p1plan_read", path);
      /* read via read_all on the same path */
      fclose(f); }
    text = read_all(path, &len);
    if (!text) return fail2("p1plan_read", path);
    p1row_t *arr = NULL; int n = 0, cap = 0;
    uint64_t total = 0;
    char *save = NULL;
    char *line = strtok_r(text, "\n", &save);
    while (line) {
        if (!strncmp(line, "#SC3PLAN", 8)) {
            char *eq = strstr(line, "arena0_total=");
            if (eq) total = strtoull(eq + strlen("arena0_total="), NULL, 10);
        } else if (line[0] >= '0' && line[0] <= '9') {
            char *sv = NULL;
            char *f[8]; int nf = 0;
            char *tok = strtok_r(line, "\t\r\n", &sv);
            while (tok && nf < 8) { f[nf++] = tok; tok = strtok_r(NULL, "\t\r\n", &sv); }
            if (nf != 8) { free(text); return fail2("p1plan_row", "field count"); }
            if (n == cap) { cap = cap ? cap * 2 : 64; p1row_t *nb = realloc(arr, (size_t)cap * sizeof *nb); if (!nb) { free(text); return fail2("p1plan_row", "oom"); } arr = nb; }
            p1row_t *r = &arr[n]; memset(r, 0, sizeof *r);
            snprintf(r->name, sizeof r->name, "%s", f[1]);
            r->pack_off = strtoull(f[3], NULL, 10);
            r->pack_len = strtoull(f[4], NULL, 10);
            r->arena_off = strtoull(f[6], NULL, 10);
            r->pack_cs = strtoull(f[7], NULL, 0);
            n++;
        }
        line = strtok_r(NULL, "\n", &save);
    }
    free(text);
    *out = arr; *nout = n; *arena_total = total;
    return 0;
}

/* ---------------- act / resid generation ---------------- */
typedef struct { uint32_t s; } lcg_t;
static float lcg01(lcg_t *g) {
    g->s = g->s * 1664525u + 1013904223u;
    return (float)((g->s >> 8) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}
static int check_act_values(const float *act, uint64_t K, const char *tag, float *asc_out) {
    float amax = 0;
    for (uint64_t i = 0; i < K; i++) {
        if (!isfinite(act[i])) return fail2(tag, "nonfinite act lane");
        float a = fabsf(act[i]); if (a > amax) amax = a;
    }
    float asc = amax / 127.0f;
    if (!(amax > 0.0f) || !(asc >= 1e-30f))
        return fail2(tag, "amax==0 or asc<1e-30 (JN5 class)");
    if (asc_out) *asc_out = asc;
    return 0;
}
static int gen_act(uint32_t arm_no, int pattern_p1, uint64_t K, float *act, float *asc_out) {
    lcg_t g; g.s = 0x1234567u ^ (arm_no * 0x9E3779B9u) ^ (uint32_t)K ^ (pattern_p1 ? 0x51AB0000u : 0u);
    if (!pattern_p1) {
        for (uint64_t i = 0; i < K; i++) act[i] = (lcg01(&g) + lcg01(&g) - 1.0f) * 1.5f;
        float mx = 0; for (uint64_t i = 0; i < K; i++) { float a = fabsf(act[i]); if (a > mx) mx = a; }
        act[0] = mx; act[K - 1] = -mx;
    } else {
        for (uint64_t i = 0; i < K; i++) act[i] = (lcg01(&g) - 0.5f) * 2.0f;
        float amax0 = 0; for (uint64_t i = 0; i < K; i++) { float a = fabsf(act[i]); if (a > amax0) amax0 = a; }
        float asc0 = amax0 / 127.0f;
        act[0] = amax0; act[1] = -amax0;
        for (uint64_t i = 2; i < K; i++) {
            int m = (int)((i * 37u) % 253u) - 126;
            if (i % 3u == 0) act[i] = ((float)m + 0.5f) * asc0;
            else if (i % 3u == 1) act[i] = (float)m * asc0;
        }
    }
    return check_act_values(act, K, "gen_act", asc_out);
}
static void gen_resid(uint32_t arm_no, uint64_t R, float *resid) {
    lcg_t g; g.s = 0x77AA55u ^ (arm_no * 0x85EBCA6Bu) ^ (uint32_t)(R * 31ull);
    for (uint64_t i = 0; i < R; i++) resid[i] = (lcg01(&g) + lcg01(&g) - 1.0f) * 2.0f;
    resid[0] = 2.0f;
}
/* qa + host staging (cls0 T1152 / cls1 T1024 broadcast forms) */
static int stage_act(const float *act, uint64_t K, uint32_t cls, float asc,
                     uint8_t **staged_out, uint64_t *staged_len_out, int8_t *qa_out) {
    uint64_t nkt = K / 32;
    uint64_t stride = cls == 0 ? 1152ull : 1024ull;
    uint64_t len = nkt * stride;
    uint8_t *st = calloc(1, (size_t)len);
    if (!st) return fail2("stage_act", "oom");
    for (uint64_t i = 0; i < K; i++) {
        int v = (int)lroundf(act[i] / asc);
        if (v > 127) v = 127; else if (v < -127) v = -127;
        qa_out[i] = (int8_t)v;
    }
    for (uint64_t kt = 0; kt < nkt; kt++) {
        /* 8 broadcast vecs per kt: vec 2i = qa[8i..8i+3] splat, vec
         * 2i+1 = qa[8i+4..8i+7] splat, i = 0..3 (m2 host form). */
        for (int g8 = 0; g8 < 4; g8++) {
            for (int rep = 0; rep < 32; rep++) {
                memcpy(st + kt * stride + (uint64_t)(2 * g8) * 128 + (uint64_t)rep * 4, &qa_out[kt * 32 + (uint64_t)(8 * g8)], 4);
                memcpy(st + kt * stride + (uint64_t)(2 * g8 + 1) * 128 + (uint64_t)rep * 4, &qa_out[kt * 32 + (uint64_t)(8 * g8 + 4)], 4);
            }
        }
        if (cls == 0) {
            int32_t asum = 0;
            for (int p = 0; p < 32; p++) asum += qa_out[kt * 32 + (uint64_t)p];
            for (int rep = 0; rep < 32; rep++)
                memcpy(st + kt * stride + 1024 + (uint64_t)rep * 4, &asum, 4);
        }
    }
    *staged_out = st; *staged_len_out = len;
    return 0;
}

/* ---------------- VTCM need reimplementation ---------------- */
static uint64_t tb_for_mode(uint32_t mode) {
    if (mode == 628) return 576;
    if (mode == 731 || mode == 682) return 768;
    if (mode == 670) return 896;
    return 0;
}
static uint64_t act_per_kt(uint32_t mode) { return mode == 731 ? 1152ull : 1024ull; }
static uint64_t vtcm_need_for(uint32_t mode, uint64_t R, uint64_t K) {
    uint64_t nb = K / 256;
    uint64_t tb = tb_for_mode(mode);
    uint64_t strip = nb * 8ull * tb;
    uint64_t stride = ((strip + 32767ull) / 32768ull) * 32768ull;
    uint64_t wb = 2ull * stride; /* tiled depth-2 */
    uint64_t rows_per = R / 8;
    uint64_t act_off = 8ull * wb; /* sb = 0 for tiled modes */
    uint64_t act_bytes = (K / 32ull) * act_per_kt(mode);
    uint64_t scr_base = align128(act_off + act_bytes);
    uint64_t scr_bytes = align128(1024ull + 4ull * rows_per);
    return scr_base + 8ull * scr_bytes + 4096ull;
}

/* ---------------- grouped / true refs from pack tiles ---------------- */
/* One row's grouped (qa-unit) + true (f32-act) GEMV sums in double.
 * Tile addressing follows the validator inverse readers. */
static void ref_row(const uint8_t *pack_slice, uint32_t mode, uint64_t R, uint64_t K,
                    uint64_t row, const int8_t *qa, const float *act,
                    double *grouped_out, double *true_out) {
    uint64_t rows_per = R / 8;
    uint64_t ntiles = (rows_per + 31ull) / 32ull;
    uint64_t nkt = K / 32;
    uint64_t t = row / rows_per;
    uint64_t rem = row % rows_per;
    uint64_t ti = rem / 32;
    uint32_t j = (uint32_t)(rem % 32);
    double gsum = 0, tsum = 0;
    if (mode == 628) {
        uint64_t group_off = ((t * ntiles + ti) * nkt) * 576ull;
        const uint8_t *tilew_base = pack_slice + group_off;
        const uint8_t *sc_base = pack_slice + group_off + nkt * 512ull;
        for (uint64_t kt = 0; kt < nkt; kt++) {
            const uint8_t *tilew = tilew_base + kt * 512ull;
            const uint8_t *scb = sc_base + (kt / 2) * 128ull;
            double d = (double)fp16_to_f32(rd16(scb + 2 * (2 * j + (int)(kt & 1))));
            int64_t dot = 0;
            double tdot = 0;
            for (int i = 0; i < 4; i++) for (int jj = 0; jj < 4; jj++) {
                uint8_t byte = tilew[128 * i + 4 * j + jj];
                int plo = 8 * i + jj;
                int qlo = (byte & 15) - 8, qhi = (byte >> 4) - 8;
                dot += (int64_t)qlo * qa[kt * 32 + (uint64_t)plo];
                dot += (int64_t)qhi * qa[kt * 32 + (uint64_t)(plo + 4)];
                tdot += (double)qlo * (double)act[kt * 32 + (uint64_t)plo];
                tdot += (double)qhi * (double)act[kt * 32 + (uint64_t)(plo + 4)];
            }
            gsum += d * (double)dot;
            tsum += d * tdot;
        }
    } else if (mode == 731) {
        for (uint64_t kt = 0; kt < nkt; kt++) {
            const uint8_t *tile = pack_slice + (((t * ntiles + ti) * nkt + kt) * 768ull);
            double dv = (double)f32_of_bits(rd32b(tile + 512 + (uint64_t)j * 4));
            double coef = (double)f32_of_bits(rd32b(tile + 640 + (uint64_t)j * 4));
            int64_t dot = 0; int64_t asum = 0;
            double tdot = 0;
            for (uint64_t c = 0; c < 32; c++) asum += qa[kt * 32 + c];
            for (int i = 0; i < 4; i++) for (int jj = 0; jj < 4; jj++) {
                uint8_t byte = tile[128 * i + 4 * j + jj];
                int plo = 8 * i + jj;
                int qlo = byte & 15, qhi = byte >> 4;
                dot += (int64_t)qlo * qa[kt * 32 + (uint64_t)plo];
                dot += (int64_t)qhi * qa[kt * 32 + (uint64_t)(plo + 4)];
                tdot += (double)qlo * (double)act[kt * 32 + (uint64_t)plo];
                tdot += (double)qhi * (double)act[kt * 32 + (uint64_t)(plo + 4)];
            }
            gsum += dv * (double)dot + coef * (double)asum;
            tsum += dv * tdot;
            /* coef*sum(act) term of the true ref: coef * sum of true acts
             * (the +m part of dequant q4_1 = dv*q + coef). */
            double asum_t = 0;
            for (uint64_t c = 0; c < 32; c++) asum_t += (double)act[kt * 32 + c];
            tsum += coef * asum_t;
        }
    } else { /* 670 */
        for (uint64_t kt = 0; kt < nkt; kt++) {
            const uint8_t *tile = pack_slice + (((t * ntiles + ti) * nkt + kt) * 896ull);
            double dv0 = (double)fp16_to_f32(rd16(tile + 768 + (uint64_t)j * 2));
            double dv1 = (double)fp16_to_f32(rd16(tile + 768 + 64ull + (uint64_t)j * 2));
            double gacc = 0, tacc = 0;
            for (int lk = 0; lk < 32; lk++) {
                int g = lk >> 2, pos = (int)(j * 4 + (uint32_t)(lk & 3));
                int lo = (tile[(g >> 1) * 128 + pos] >> ((g & 1) * 4)) & 15;
                int hi = (tile[512 + (g >> 2) * 128 + pos] >> ((g & 3) * 2)) & 3;
                int qp = (lo | (hi << 4)) - 32;
                double dv = lk >= 16 ? dv1 : dv0;
                uint64_t col = kt * 32 + (uint64_t)lk;
                gacc += dv * (double)qp * (double)qa[col];
                tacc += dv * (double)qp * (double)act[col];
            }
            gsum += gacc; tsum += tacc;
        }
    }
    *grouped_out = gsum;
    *true_out = tsum;
}
static double apply_epilogue(uint32_t mode, double grouped_qa_units, double asc,
                             double resid_v) {
    if (mode == 628) return asc * grouped_qa_units;
    if (mode == 731) return resid_v + asc * grouped_qa_units;
    return asc * grouped_qa_units; /* 670 */
}

/* ---------------- arms ---------------- */
typedef struct {
    const char *arm; const char *tensor; uint32_t mode;
    int pattern_p1; uint32_t cls; uint32_t arm_no;
} arm_spec_t;
static const arm_spec_t ARMS[7] = {
    { "A1", "blk.0.attn_q.weight",   628, 0, 1, 1 },
    { "A2", "blk.0.attn_q.weight",   628, 1, 1, 2 },
    { "A3", "blk.0.ffn_down.weight", 731, 0, 0, 3 },
    { "A4", "blk.0.ffn_down.weight", 731, 1, 0, 4 },
    { "A5", "blk.1.ffn_down.weight", 731, 0, 0, 5 },
    { "A6", "blk.2.ffn_down.weight", 731, 0, 0, 6 },
    { "A7", "token_embd.weight",     670, 0, 1, 7 },
};
typedef struct { const char *arm, *base; uint32_t kernel_mode, cls, epi_kind, neg_flag; int64_t blob_delta; int flip; } neg_spec_t;
/* epi_kind: 0 AUTO, 1 SCALE_ONLY, 2 RAW */
static const neg_spec_t NEGARMS[6] = {
    { "DJ1", "A1", 628, 1, 0, 0, +128, 0 },
    { "DJ2", "A3", 682, 1, 0, 1, 0, 0 },
    { "DJ3", "A3", 731, 1, 0, 1, 0, 0 },
    { "DJ4", "A3", 731, 0, 1, 1, 0, 0 },
    { "DJ5", "A7", 670, 1, 2, 1, 0, 0 },
    { "DJ6", "A3", 731, 0, 0, 1, 0, 1 },
};

/* S layout: stats 4096 | act K6144*4 | staged max+pad+tail |
 * resid 8192 | zero 8192 | out 607744+guard 4096 */
typedef struct {
    uint64_t off_stats, off_act, off_stage, off_resid, off_zero, off_out, total;
} slayout_t;
static slayout_t make_slayout(void) {
    slayout_t L; uint64_t cur = 0;
    L.off_stats = cur; cur += 4096;
    L.off_act = align128(cur); cur = L.off_act + 24576ull;
    L.off_stage = align128(cur); cur = L.off_stage + 221184ull + 128ull + 64ull;
    L.off_resid = align128(cur); cur = L.off_resid + 8192ull;
    L.off_zero = align128(cur); cur = L.off_zero + 8192ull;
    L.off_out = align128(cur); cur = L.off_out + 607744ull + JOIN_GUARD_BYTES;
    L.total = align128(cur);
    return L;
}

/* ---------------- 670 pad + gather host legs ---------------- */
static int q6k_native_code(const uint8_t *blk, int e) {
    const int c = e / 128, w = e % 128, g = w / 32, l = w % 32;
    const uint8_t *ql = blk + c * 64, *qh = blk + 128 + c * 32;
    int lo, hi;
    switch (g) {
    case 0: lo = ql[l] & 15; hi = (qh[l] >> 0) & 3; break;
    case 1: lo = ql[l+32] & 15; hi = (qh[l] >> 2) & 3; break;
    case 2: lo = ql[l] >> 4; hi = (qh[l] >> 4) & 3; break;
    default: lo = ql[l+32] >> 4; hi = (qh[l] >> 6) & 3; break;
    }
    return lo | (hi << 4);
}
static int check_670_pad(const uint8_t *pack_slice, uint64_t R, uint64_t K, uint64_t *nonzero_out) {
    uint64_t rows_per = R / 8, ntiles = (rows_per + 31) / 32, nkt = K / 32;
    uint64_t nz = 0;
    for (uint32_t t = 0; t < 8; t++) for (uint64_t ti = 0; ti < ntiles; ti++)
        for (uint64_t kt = 0; kt < nkt; kt++) {
            const uint8_t *tile = pack_slice + (((uint64_t)t * ntiles + ti) * nkt + kt) * 896ull;
            for (uint32_t j = 0; j < 32; j++) {
                if (ti * 32 + j < rows_per) continue;
                if (rd16(tile + 768 + j * 2)) nz++;
                if (rd16(tile + 768 + 64 + j * 2)) nz++;
                for (int lk = 0; lk < 32; lk++) {
                    int g = lk >> 2, pos = (int)(j * 4 + (uint32_t)(lk & 3));
                    if (tile[(g >> 1) * 128 + pos]) nz++;
                    if (tile[512 + (g >> 2) * 128 + pos]) nz++;
                }
            }
        }
    *nonzero_out = nz;
    return nz == 0 ? 0 : 2;
}
static int gather_row(const uint8_t *pack_slice, const uint8_t *gguf_base,
                      const mtensor_t *tok, uint64_t row, uint64_t *codebad_out,
                      uint64_t *dvbad_out, double *maxdiff_out, double *maxref_out) {
    if (row >= JOIN_VOCAB) return fail2("gather_row", "row >= 151936 refused (JN8)");
    uint64_t R = tok->R, K = tok->K;
    uint64_t rows_per = R / 8, ntiles = (rows_per + 31) / 32, nkt = K / 32, nb = K / 256;
    if (tok->ntiles_seg && tok->ntiles_seg != ntiles) return fail2("gather_row", "ntiles_per_seg mismatch");
    uint64_t t = row / rows_per, rem = row % rows_per, ti = rem / 32;
    uint32_t j = (uint32_t)(rem % 32);
    uint64_t codebad = 0, dvbad = 0;
    double md = 0, mr = 0;
    for (uint64_t kt = 0; kt < nkt; kt++) {
        const uint8_t *tile = pack_slice + (((t * ntiles + ti) * nkt + kt) * 896ull);
        uint64_t b256 = kt / 8; int sb = (int)(kt % 8), si = sb * 2;
        const uint8_t *nblk = gguf_base + tok->native_off + (row * nb + b256) * 210ull;
        float df = fp16_to_f32(rd16(nblk + 208));
        int8_t sc0 = (int8_t)nblk[192 + si], sc1 = (int8_t)nblk[192 + si + 1];
        uint16_t dv0 = rd16(tile + 768 + j * 2), dv1 = rd16(tile + 768 + 64 + j * 2);
        uint16_t e0 = f32_to_fp16_rne(df * (float)sc0), e1 = f32_to_fp16_rne(df * (float)sc1);
        if (dv0 != e0 || dv1 != e1) dvbad++;
        float dv0f = fp16_to_f32(dv0), dv1f = fp16_to_f32(dv1);
        float dn0 = df * (float)sc0, dn1 = df * (float)sc1;
        for (int lk = 0; lk < 32; lk++) {
            int g = lk >> 2, pos = (int)(j * 4 + (uint32_t)(lk & 3));
            int lo = (tile[(g >> 1) * 128 + pos] >> ((g & 1) * 4)) & 15;
            int hi = (tile[512 + (g >> 2) * 128 + pos] >> ((g & 3) * 2)) & 3;
            int qp = lo | (hi << 4);
            int qn = q6k_native_code(nblk, sb * 32 + lk);
            if (qp != qn) codebad++;
            int half1 = lk >= 16;
            double vn = (double)((half1 ? dn1 : dn0) * (float)(qn - 32));
            double vp = (double)((half1 ? dv1f : dv0f) * (float)(qp - 32));
            double d = fabs(vn - vp); if (d > md) md = d;
            double rf = fabs(vn); if (rf > mr) mr = rf;
        }
    }
    *codebad_out = codebad; *dvbad_out = dvbad; *maxdiff_out = md; *maxref_out = mr;
    return 0;
}

/* ---------------- plan ---------------- */
static int slice_gate(const mtensor_t *ts, int n) {
    int c628 = 0, c731 = 0, c670 = 0, craw = 0, tied = 0, head = 0;
    const char *expect_q41[3] = { "blk.0.ffn_down.weight", "blk.1.ffn_down.weight", "blk.2.ffn_down.weight" };
    int found_q41[3] = { 0, 0, 0 };
    for (int i = 0; i < n; i++) {
        const mtensor_t *t = &ts[i];
        if (!strcmp(t->mode_pack, "628")) c628++;
        else if (!strcmp(t->mode_pack, "731")) { c731++; for (int k = 0; k < 3; k++) if (!strcmp(t->name, expect_q41[k])) found_q41[k] = 1; }
        else if (!strcmp(t->mode_pack, "670")) c670++;
        else if (!strcmp(t->mode_pack, "RAW_1D")) craw++;
        else return fail2("manifest_mode_counts", t->name);
        if (strstr(t->roles, "EMBED_GATHER_ALIAS")) tied++;
        if (strstr(t->roles, "LM_HEAD_GEMV_670")) head++;
        if (t->off_arena != t->pack_off + JOIN_HDR_RESERVE)
            return fail2("manifest_arena_off", t->name);
        if (t->pack_off + t->pack_bytes > JOIN_BLOBS_BYTES)
            return fail2("manifest_pack_extent", t->name);
    }
    if (c628 != 193 || c731 != 3 || c670 != 1 || craw != 113)
        return fail2("manifest_mode_counts", "expected {628:193,731:3,670:1,RAW_1D:113}");
    if (!found_q41[0] || !found_q41[1] || !found_q41[2])
        return fail2("manifest_q41_names", "q41_names not exactly blk.{0,1,2}.ffn_down");
    if (tied != 1 || head != 1) return fail2("manifest_tied", "tied_count != 1");
    const mtensor_t *tok = find_tensor(ts, n, "token_embd.weight");
    if (!tok || strcmp(tok->mode_pack, "670") || tok->pad_rows != 128 || tok->ntiles_seg != 594)
        return fail2("manifest_670", "token_embd pad/ntiles mismatch");
    /* tied alias must be the SAME tensor as the head consumer */
    if (!strstr(tok->roles, "EMBED_GATHER_ALIAS") || !strstr(tok->roles, "LM_HEAD_GEMV_670"))
        return fail2("manifest_tied_alias", "token_embd lacks dual role");
    printf("SC3JOINSLICE counts628=%d counts731=%d counts670=%d countsRAW=%d tied=%d head=%d pad_rows=128 ntiles_per_seg=594\n",
           c628, c731, c670, craw, tied, head);
    return 0;
}

static int do_plan(const char *manifest, const char *blobs, const char *gguf,
                   const char *p1plan, const char *outdir,
                   const char *exp_man_sha, const char *exp_blobs_sha) {
    struct stat ost;
    if (stat(outdir, &ost) == 0)
        return fail2("plan_outdir_exists", outdir); /* JN6: refuse, untouched */
    char man_sha[65] = "", blobs_sha[65] = "";
    if (jsha_file(manifest, man_sha) != 0) return fail2("manifest_sha", manifest);
    if (jsha_file(blobs, blobs_sha) != 0) return fail2("blobs_sha", blobs);
    if (exp_man_sha && strcmp(exp_man_sha, man_sha))
        return fail2("manifest_sha_mismatch", man_sha);
    if (exp_blobs_sha && strcmp(exp_blobs_sha, blobs_sha))
        return fail2("blobs_sha_mismatch", blobs_sha);
    printf("SC3JOINPIN manifest_sha256=%s blobs_sha256=%s\n", man_sha, blobs_sha);
    mtensor_t *ts = NULL; int n = 0;
    int rc = parse_manifest(manifest, &ts, &n);
    if (rc) return rc;
    if (n != JOIN_NTENSORS) { free(ts); return fail2("manifest_count", "tensors != 310"); }
    rc = slice_gate(ts, n);
    if (rc) { free(ts); return rc; }
    uint64_t blobs_size = 0, gguf_size = 0;
    uint8_t *blob_mm = mmap_ro(blobs, &blobs_size);
    if (!blob_mm || blobs_size != JOIN_BLOBS_BYTES) { free(ts); return fail2("blobs_size", "blobs.bin size mismatch"); }
    uint8_t *gguf_mm = mmap_ro(gguf, &gguf_size);
    if (!gguf_mm) { free(ts); return fail2("gguf_map", gguf); }
    /* P1 plan cross-check (slice offsets + FNV vs arena plan rows) */
    p1row_t *rows = NULL; int nrows = 0; uint64_t p1_total = 0;
    rc = parse_p1plan(p1plan, &rows, &nrows, &p1_total);
    if (rc) { free(ts); return rc; }
    if (nrows != JOIN_NTENSORS || p1_total != JOIN_W_BYTES) {
        fprintf(stderr, "SC3JOINREF_FAIL where=p1plan rows=%d total=%" PRIu64 "\n", nrows, p1_total);
        free(ts); free(rows); return 2;
    }
    for (int a = 0; a < 7; a++) {
        const mtensor_t *t = find_tensor(ts, n, ARMS[a].tensor);
        const p1row_t *pr = NULL;
        for (int i = 0; i < nrows; i++) if (!strcmp(rows[i].name, t->name)) pr = &rows[i];
        if (!pr) { free(ts); free(rows); return fail2("p1plan_slice_missing", t->name); }
        if (pr->pack_off != t->pack_off || pr->pack_len != t->pack_bytes || pr->arena_off != t->off_arena) {
            fprintf(stderr, "SC3JOINREF_FAIL where=p1plan_offset_disagree tensor=%s\n", t->name);
            free(ts); free(rows); return 2; /* JN3 class */
        }
        uint64_t fnv = fnv_of(blob_mm + t->pack_off, t->pack_bytes);
        if (fnv != pr->pack_cs) {
            fprintf(stderr, "SC3JOINREF_FAIL where=p1plan_slice_fnv tensor=%s fnv=0x%016" PRIx64 " plan=0x%016" PRIx64 "\n",
                    t->name, fnv, pr->pack_cs);
            free(ts); free(rows); return 2;
        }
        printf("SC3JOINP1X arm=%s tensor=%s pack_off=%" PRIu64 " arena_off=%" PRIu64 " fnv=0x%016" PRIx64 " match=1\n",
               ARMS[a].arm, t->name, t->pack_off, t->off_arena, fnv);
    }
    free(rows);
    /* VTCM table: kernel-helper-derived constants cross-checked.
     * NOTE (recorded deviation): the contract's table lists 731 need
     * 2600960 (wb 294912 = 2*147456 unrounded strip), but the shipped
     * gemv_kernels_wbuf_bytes_for rounds the strip to a 32768 multiple
     * (147456 -> 163840, wb 327680), giving need 2863104. The contract's own
     * cross-check rule ("J0 must agree with the DSP-side helper
     * values") makes the kernel helper authoritative; the DSP op
     * calls the same helper, so host and DSP agree at 2863104. */
    static const uint64_t want_need[3] = { 1134592ull, 2863104ull, 1734656ull }; /* 628,731,670 */
    uint64_t n628 = vtcm_need_for(628, 2048, 2048);
    uint64_t n731 = vtcm_need_for(731, 2048, 6144);
    uint64_t n670 = vtcm_need_for(670, 151936, 2048);
    if (n628 != want_need[0] || n731 != want_need[1] || n670 != want_need[2]) {
        fprintf(stderr, "SC3JOINREF_FAIL where=vtcm_table n628=%" PRIu64 " n731=%" PRIu64 " n670=%" PRIu64 "\n", n628, n731, n670);
        free(ts); return 2;
    }
    printf("SC3JOINVT N628=%" PRIu64 " N731=%" PRIu64 " N670=%" PRIu64 "\n", n628, n731, n670);
    slayout_t L = make_slayout();
    printf("SC3JOINS layout_total=%" PRIu64 " act_off=%" PRIu64 " stage_off=%" PRIu64 " resid_off=%" PRIu64 " zero_off=%" PRIu64 " out_off=%" PRIu64 "\n",
           L.total, L.off_act, L.off_stage, L.off_resid, L.off_zero, L.off_out);
    /* create outputs (absent-checked above) */
    if (mkdir(outdir, 0755) != 0) { free(ts); return fail2("plan_mkdir", outdir); }
    char refsdir[1024]; snprintf(refsdir, sizeof refsdir, "%s/refs", outdir);
    if (mkdir(refsdir, 0755) != 0) { free(ts); return fail2("plan_mkdir_refs", refsdir); }
    char planpath[1024]; snprintf(planpath, sizeof planpath, "%s/plan.tsv", outdir);
    FILE *pf = fopen(planpath, "wb");
    if (!pf) { free(ts); return fail2("plan_open", planpath); }
    fprintf(pf, "#SC3JOINPLAN\tmanifest_sha256=%s\tblobs_sha256=%s\tblobs_bytes=%" PRIu64 "\tw_bytes=%" PRIu64 "\ts_bytes=%" PRIu64 "\theader_reserve=%" PRIu64 "\n",
            man_sha, blobs_sha, (uint64_t)JOIN_BLOBS_BYTES, (uint64_t)JOIN_W_BYTES, L.total, (uint64_t)JOIN_HDR_RESERVE);
    fprintf(pf, "#S_LAYOUT\tstats_off=%" PRIu64 "\tstats_bytes=4096\tact_off=%" PRIu64 "\tact_bytes=24576\tstage_off=%" PRIu64 "\tstage_alloc_bytes=221376\tresid_off=%" PRIu64 "\tresid_bytes=8192\tzero_off=%" PRIu64 "\tzero_bytes=8192\tout_off=%" PRIu64 "\tout_bytes=607744\tguard_bytes=4096\ttotal_bytes=%" PRIu64 "\n",
            L.off_stats, L.off_act, L.off_stage, L.off_resid, L.off_zero, L.off_out, L.total);
    /* per-arm artifacts + refs */
    for (int a = 0; a < 7; a++) {
        const arm_spec_t *sp = &ARMS[a];
        const mtensor_t *t = find_tensor(ts, n, sp->tensor);
        if (!t) { fclose(pf); free(ts); return fail2("plan_tensor_missing", sp->tensor); }
        if (atoi(t->mode_pack) != (int)sp->mode || t->R == 0 || t->K == 0) {
            fclose(pf); free(ts);
            fprintf(stderr, "SC3JOINREF_FAIL where=plan_mode tensor=%s manifest_mode=%s\n", sp->tensor, t->mode_pack);
            return 2;
        }
        uint64_t R = t->R, K = t->K;
        const uint8_t *slice = blob_mm + t->pack_off;
        float *act = malloc(K * 4), *resid = calloc(R, 4);
        int8_t *qa = malloc(K);
        if (!act || !resid || !qa) { fclose(pf); free(ts); return fail2("plan_oom", sp->arm); }
        float asc = 0;
        rc = gen_act(sp->arm_no, sp->pattern_p1, K, act, &asc);
        if (rc) { fclose(pf); free(ts); return rc; }
        if (sp->mode == 731) gen_resid(sp->arm_no, R, resid);
        uint8_t *staged = NULL; uint64_t staged_len = 0;
        rc = stage_act(act, K, sp->cls, asc, &staged, &staged_len, qa);
        if (rc) { fclose(pf); free(ts); return rc; }
        double *refg = malloc(R * 8), *reft = malloc(R * 8);
        if (!refg || !reft) { fclose(pf); free(ts); return fail2("plan_oom", sp->arm); }
        double maxref = 0, maxresid = 0;
        for (uint64_t r = 0; r < R; r++) {
            double g, tr;
            ref_row(slice, sp->mode, R, K, r, qa, act, &g, &tr);
            double rv = sp->mode == 731 ? (double)resid[r] : 0.0;
            refg[r] = apply_epilogue(sp->mode, g, (double)asc, rv);
            reft[r] = tr;
            if (fabs(refg[r]) > maxref) maxref = fabs(refg[r]);
            if (sp->mode == 731 && fabs((double)resid[r]) > maxresid) maxresid = fabs((double)resid[r]);
        }
        double tol = 1e-3 * maxref;
        if (sp->mode == 731) {
            if (!(maxresid > 10.0 * tol)) { fclose(pf); free(ts); return fail2("plan_resid_separation", sp->arm); }
            if (!(asc > 0.0f && asc < 0.5f)) { fclose(pf); free(ts); return fail2("plan_asc_separation", sp->arm); }
        }
        char path[1200];
        snprintf(path, sizeof path, "%s/%s.actf32.bin", refsdir, sp->arm);
        if (write_file(path, act, K * 4)) { fclose(pf); free(ts); return fail2("plan_write", path); }
        if (sp->mode == 731) {
            snprintf(path, sizeof path, "%s/%s.resid.bin", refsdir, sp->arm);
            if (write_file(path, resid, R * 4)) { fclose(pf); free(ts); return fail2("plan_write", path); }
        }
        snprintf(path, sizeof path, "%s/%s.staged.bin", refsdir, sp->arm);
        if (write_file(path, staged, staged_len)) { fclose(pf); free(ts); return fail2("plan_write", path); }
        snprintf(path, sizeof path, "%s/%s.refg.bin", refsdir, sp->arm);
        if (write_file(path, refg, R * 8)) { fclose(pf); free(ts); return fail2("plan_write", path); }
        snprintf(path, sizeof path, "%s/%s.reft.bin", refsdir, sp->arm);
        if (write_file(path, reft, R * 8)) { fclose(pf); free(ts); return fail2("plan_write", path); }
        /* sample rows  */
        uint64_t srows[6]; int ns = 0;
        if (sp->mode == 628) { srows[0] = 0; srows[1] = R - 1; ns = 2; }
        else if (sp->mode == 731 && !strcmp(sp->tensor, "blk.0.ffn_down.weight")) { srows[0] = 0; srows[1] = R - 1; ns = 2; }
        else if (sp->mode == 670) { srows[0]=0; srows[1]=75; srows[2]=18991; srows[3]=18992; srows[4]=151934; srows[5]=151935; ns = 6; }
        if (ns) {
            snprintf(path, sizeof path, "%s/%s.samples.tsv", refsdir, sp->arm);
            FILE *sf = fopen(path, "wb"); if (!sf) { fclose(pf); free(ts); return fail2("plan_write", path); }
            for (int i = 0; i < ns; i++)
                fprintf(sf, "%s\t%" PRIu64 "\t%.17g\n", sp->arm, srows[i], refg[srows[i]]);
            fclose(sf);
        }
        uint64_t need = vtcm_need_for(sp->mode, R, K);
        fprintf(pf, "#ARM\tarm=%s\ttensor=%s\tmode=%u\tpattern=%s\tcls=%u\tR=%" PRIu64 "\tK=%" PRIu64
                    "\tblob_off=%" PRIu64 "\tvtcm_need=%" PRIu64 "\tstaged_bytes=%" PRIu64
                    "\tout_bytes=%" PRIu64 "\tasc_bits=0x%08x\tmaxref=%.17g\ttol=%.17g\n",
                sp->arm, sp->tensor, sp->mode, sp->pattern_p1 ? "P1" : "P0", sp->cls,
                R, K, t->off_arena, need, staged_len, R * 4, bits_of_f32(asc), maxref, tol);
        printf("SC3JOINARM arm=%s tensor=%s mode=%u R=%" PRIu64 " K=%" PRIu64 " blob_off=%" PRIu64
               " pattern=%s cls=%u asc_bits=0x%08x staged_bytes=%" PRIu64 " vtcm_need=%" PRIu64
               " maxref=%.6g tol=%.6g\n",
               sp->arm, sp->tensor, sp->mode, R, K, t->off_arena,
               sp->pattern_p1 ? "P1" : "P0", sp->cls, bits_of_f32(asc), staged_len, need, maxref, tol);
        free(act); free(resid); free(qa); free(staged); free(refg); free(reft);
        if (sp->mode == 670) {
            uint64_t nz = 0;
            rc = check_670_pad(slice, R, K, &nz);
            printf("SC3JOIN670PAD pad_rows=%" PRIu64 " nonzero=%" PRIu64 " ok=%d\n",
                   t->pad_rows, nz, rc == 0);
            if (rc) { fclose(pf); free(ts); return fail2("670_pad_nonzero", sp->tensor); }
        }
    }
    for (int a = 0; a < 6; a++) {
        fprintf(pf, "#NEGARM\tarm=%s\tbase=%s\tkernel_mode=%u\tcls=%u\tepi_kind=%u\tneg_flag=%u\tblob_delta=%" PRIi64 "\tflip=%d\n",
                NEGARMS[a].arm, NEGARMS[a].base, NEGARMS[a].kernel_mode, NEGARMS[a].cls,
                NEGARMS[a].epi_kind, NEGARMS[a].neg_flag, NEGARMS[a].blob_delta, NEGARMS[a].flip);
    }
    fclose(pf);
    /* tied-gather host leg (labelled non-DSP) */
    {
        const mtensor_t *tok = find_tensor(ts, n, "token_embd.weight");
        const uint8_t *slice = blob_mm + tok->pack_off;
        static const uint64_t grows[10] = { 0, 75, 369, 374, 3881, 71337, 18991, 18992, 151934, 151935 };
        char gpath[1200]; snprintf(gpath, sizeof gpath, "%s/gather.tsv", refsdir);
        FILE *gf = fopen(gpath, "wb");
        if (!gf) { free(ts); return fail2("plan_gather_open", gpath); }
        int gfail = 0;
        for (int i = 0; i < 10; i++) {
            uint64_t cb = 0, db = 0; double md = 0, mr = 0;
            rc = gather_row(slice, gguf_mm, tok, grows[i], &cb, &db, &md, &mr);
            if (rc) { fclose(gf); free(ts); return rc; }
            double tol = 1e-3 * mr;
            int ok = (cb == 0 && db == 0 && md <= tol);
            if (!ok) gfail = 1;
            fprintf(gf, "row=%" PRIu64 "\tcodebad=%" PRIu64 "\tdvbad=%" PRIu64 "\tmaxdiff=%.17g\tmaxref=%.17g\tok=%d\n",
                    grows[i], cb, db, md, mr, ok);
            printf("SC3JOINGATHER consumer=host_gather_leg row=%" PRIu64 " codebad=%" PRIu64 " dvbad=%" PRIu64
                   " maxdiff=%.6g maxref=%.6g ok=%d\n", grows[i], cb, db, md, mr, ok);
        }
        fclose(gf);
        if (gfail) { free(ts); return fail2("gather_leg", "host gather leg check failed"); }
    }
    printf("SC3JOINPLAN_OK outdir=%s s_bytes=%" PRIu64 " arms=7 negarms=6\n", outdir, L.total);
    fflush(stdout);
    free(ts);
    return 0;
}

/* ---------------- plan.tsv parsing (verify / check-need) ---------------- */
typedef struct {
    char arm[16], tensor[160];
    uint32_t mode, cls, epi_kind, neg_flag, kernel_mode;
    int pattern_p1;
    int64_t blob_delta; int flip, is_neg;
    uint64_t R, K, blob_off, vtcm_need, staged_bytes, out_bytes;
    uint32_t asc_bits;
    char base[16];
} planarm_t;
static int kv_u64(const char *tok, const char *key, uint64_t *v) {
    size_t kl = strlen(key);
    if (strncmp(tok, key, kl) || tok[kl] != '=') return -1;
    *v = strtoull(tok + kl + 1, NULL, 10);
    return 0;
}
static int kv_str(const char *tok, const char *key, char *out, size_t cap) {
    size_t kl = strlen(key);
    if (strncmp(tok, key, kl) || tok[kl] != '=') return -1;
    snprintf(out, cap, "%s", tok + kl + 1);
    return 0;
}
static int parse_plan_tsv(const char *path, planarm_t **out, int *nout,
                          slayout_t *Lout, uint64_t *s_bytes_out) {
    char *text = read_all(path, NULL);
    if (!text) return fail2("plan_tsv_read", path);
    planarm_t *arr = NULL; int n = 0, cap = 0;
    slayout_t L; memset(&L, 0, sizeof L);
    char *save = NULL;
    char *line = strtok_r(text, "\n", &save);
    while (line) {
        char *sv = NULL;
        char *fields[24]; int nf = 0;
        char *tok = strtok_r(line, "\t\r\n", &sv);
        while (tok && nf < 24) { fields[nf++] = tok; tok = strtok_r(NULL, "\t\r\n", &sv); }
        if (nf >= 1 && !strcmp(fields[0], "#S_LAYOUT")) {
            uint64_t v;
            for (int i = 1; i < nf; i++) {
                if (!kv_u64(fields[i], "stats_off", &v)) L.off_stats = v;
                else if (!kv_u64(fields[i], "act_off", &v)) L.off_act = v;
                else if (!kv_u64(fields[i], "stage_off", &v)) L.off_stage = v;
                else if (!kv_u64(fields[i], "resid_off", &v)) L.off_resid = v;
                else if (!kv_u64(fields[i], "zero_off", &v)) L.off_zero = v;
                else if (!kv_u64(fields[i], "out_off", &v)) L.off_out = v;
                else if (!kv_u64(fields[i], "total_bytes", &v)) L.total = v;
            }
        } else if (nf >= 1 && (!strcmp(fields[0], "#ARM") || !strcmp(fields[0], "#NEGARM"))) {
            if (n == cap) { cap = cap ? cap * 2 : 16; planarm_t *nb = realloc(arr, (size_t)cap * sizeof *nb); if (!nb) { free(text); return fail2("plan_tsv", "oom"); } arr = nb; }
            planarm_t *pa = &arr[n]; memset(pa, 0, sizeof *pa);
            pa->is_neg = !strcmp(fields[0], "#NEGARM");
            pa->kernel_mode = 0;
            for (int i = 1; i < nf; i++) {
                uint64_t v; char sbuf[160];
                if (!kv_str(fields[i], "arm", pa->arm, sizeof pa->arm)) {}
                else if (!kv_str(fields[i], "tensor", pa->tensor, sizeof pa->tensor)) {}
                else if (!kv_str(fields[i], "base", pa->base, sizeof pa->base)) {}
                else if (!kv_u64(fields[i], "mode", &v)) pa->mode = pa->kernel_mode = (uint32_t)v;
                else if (!kv_u64(fields[i], "kernel_mode", &v)) pa->kernel_mode = (uint32_t)v;
                else if (!kv_u64(fields[i], "cls", &v)) pa->cls = (uint32_t)v;
                else if (!kv_u64(fields[i], "epi_kind", &v)) pa->epi_kind = (uint32_t)v;
                else if (!kv_u64(fields[i], "neg_flag", &v)) pa->neg_flag = (uint32_t)v;
                else if (!kv_u64(fields[i], "R", &v)) pa->R = v;
                else if (!kv_u64(fields[i], "K", &v)) pa->K = v;
                else if (!kv_u64(fields[i], "blob_off", &v)) pa->blob_off = v;
                else if (!kv_u64(fields[i], "vtcm_need", &v)) pa->vtcm_need = v;
                else if (!kv_u64(fields[i], "staged_bytes", &v)) pa->staged_bytes = v;
                else if (!kv_u64(fields[i], "out_bytes", &v)) pa->out_bytes = v;
                else if (sscanf(fields[i], "blob_delta=%" PRIi64, &pa->blob_delta) == 1) {}
                else if (sscanf(fields[i], "flip=%d", &pa->flip) == 1) {}
                else if (!kv_str(fields[i], "pattern", sbuf, sizeof sbuf)) pa->pattern_p1 = !strcmp(sbuf, "P1");
                else if (sscanf(fields[i], "asc_bits=%x", &pa->asc_bits) == 1) {}
            }
            n++;
        }
        line = strtok_r(NULL, "\n", &save);
    }
    free(text);
    *out = arr; *nout = n;
    if (Lout) *Lout = L;
    if (s_bytes_out) *s_bytes_out = L.total;
    return 0;
}
static const planarm_t *find_planarm(const planarm_t *a, int n, const char *name) {
    for (int i = 0; i < n; i++) if (!strcmp(a[i].arm, name)) return &a[i];
    return NULL;
}

/* ---------------- verify ---------------- */
static int do_verify(const char *manifest, const char *blobs, const char *plan_tsv,
                     const char *dumps_dir, const char *only_arm) {
    mtensor_t *ts = NULL; int n = 0;
    int rc = parse_manifest(manifest, &ts, &n);
    if (rc) return rc;
    uint64_t blobs_size = 0;
    uint8_t *blob_mm = mmap_ro(blobs, &blobs_size);
    if (!blob_mm || blobs_size != JOIN_BLOBS_BYTES) { free(ts); return fail2("blobs_size_verify", blobs); }
    planarm_t *pa = NULL; int npa = 0; slayout_t L;
    rc = parse_plan_tsv(plan_tsv, &pa, &npa, &L, NULL);
    if (rc) { free(ts); return rc; }
    int any_fail = 0, checked = 0;
    for (int i = 0; i < npa; i++) {
        const planarm_t *row = &pa[i];
        /* resolve base arm spec */
        const planarm_t *base = row;
        if (row->is_neg) {
            base = find_planarm(pa, npa, row->base);
            if (!base) { fprintf(stderr, "SC3JOINREF_FAIL where=verify_base arm=%s\n", row->arm); any_fail = 1; continue; }
        }
        if (only_arm && strcmp(only_arm, row->arm)) continue;
        /* Default (no --arm): positives only. NEGARM rows are checked
         * only when explicitly requested (--arm DJn), since their
         * dumps exist only in neg-arm attempts. */
        if (!only_arm && row->is_neg) continue;
        checked++;
        const mtensor_t *t = find_tensor(ts, n, base->tensor[0] ? base->tensor : row->tensor);
        if (!t) { fprintf(stderr, "SC3JOINREF_FAIL where=verify_tensor arm=%s\n", row->arm); any_fail = 1; continue; }
        /* arm_no from base name A1..A7 */
        uint32_t arm_no = (uint32_t)(base->arm[1] - '0');
        int pattern_p1 = base->pattern_p1;
        uint64_t R = t->R, K = t->K;
        const uint8_t *slice = blob_mm + t->pack_off;
        float *act = malloc(K * 4), *resid = calloc(R, 4);
        int8_t *qa = malloc(K);
        if (!act || !resid || !qa) { free(ts); return fail2("verify_oom", row->arm); }
        float asc = 0;
        rc = gen_act(arm_no, pattern_p1, K, act, &asc);
        if (rc) { free(ts); return rc; }
        if (base->mode == 731) gen_resid(arm_no, R, resid);
        /* invoke cls: neg rows override; staged expectation uses invoke cls */
        uint32_t invoke_cls = row->is_neg ? row->cls : base->cls;
        uint8_t *staged = NULL; uint64_t staged_len = 0;
        rc = stage_act(act, K, invoke_cls, asc, &staged, &staged_len, qa);
        if (rc) { free(ts); return rc; }
        /* dumps */
        char path[1400];
        snprintf(path, sizeof path, "%s/%s.out.bin", dumps_dir, row->arm);
        uint64_t out_len = 0; uint8_t *out_raw = read_file(path, &out_len);
        if (!out_raw) {
            printf("SC3JOINVERIFY arm=%s missing_dump=%s pass=0\n", row->arm, path);
            any_fail = 1; free(act); free(resid); free(qa); free(staged); continue;
        }
        snprintf(path, sizeof path, "%s/%s.act.bin", dumps_dir, row->arm);
        uint64_t act_len = 0; uint8_t *act_raw = read_file(path, &act_len);
        uint64_t staged_mismatch = UINT64_MAX;
        if (act_raw) {
            uint64_t cmpn = staged_len < act_len ? staged_len : act_len;
            staged_mismatch = 0;
            for (uint64_t x = 0; x < cmpn; x++) if (act_raw[x] != staged[x]) staged_mismatch++;
            if (act_len != staged_len) staged_mismatch += 1;
        }
        /* grouped ref (POSITIVE epilogue always -- negatives must fail
         * against the correct ref) + true ref, per element */
        double maxabs = 0, maxref = 0, maxabs_true = 0;
        uint64_t worst = 0, poisoned = 0, nonfinite = 0;
        uint64_t guard_bad = 0;
        double *refg = malloc(R * 8); if (!refg) { free(ts); return fail2("verify_oom", row->arm); }
        for (uint64_t r = 0; r < R; r++) {
            double g, tr;
            ref_row(slice, base->mode, R, K, r, qa, act, &g, &tr);
            double rv = base->mode == 731 ? (double)resid[r] : 0.0;
            refg[r] = apply_epilogue(base->mode, g, (double)asc, rv);
            if (fabs(refg[r]) > maxref) maxref = fabs(refg[r]);
        }
        if (out_len < R * 4 + JOIN_GUARD_BYTES) { guard_bad = 1; }
        const float *y = (const float *)out_raw;
        for (uint64_t r = 0; r < R; r++) {
            if (!isfinite(y[r])) { nonfinite++; if (r < R) { /* worst tracked below */ } }
            uint32_t bits; memcpy(&bits, &y[r], 4);
            if (bits == 0xABABABABu) poisoned++;
            if (isfinite(y[r])) {
                double e = fabs((double)y[r] - refg[r]);
                if (e > maxabs) { maxabs = e; worst = r; }
            }
        }
        if (nonfinite) maxabs = INFINITY;
        /* true-ref informational maxabs (labelled; never gated) */
        for (uint64_t r = 0; r < R; r++) {
            double g, tr;
            ref_row(slice, base->mode, R, K, r, qa, act, &g, &tr);
            if (isfinite(y[r])) {
                double e = fabs((double)y[r] - tr);
                if (e > maxabs_true) maxabs_true = e;
            }
        }
        if (!guard_bad) {
            const uint8_t *g = out_raw + R * 4;
            for (uint64_t x = 0; x < JOIN_GUARD_BYTES; x++) if (g[x] != 0xAB) guard_bad++;
        } else {
            guard_bad = UINT64_MAX - 1;
        }
        double tol = 1e-3 * maxref;
        double margin = (maxabs > 0 && isfinite(maxabs)) ? tol / maxabs : INFINITY;
        int pass = (isfinite(maxabs) && maxabs <= tol && poisoned == 0 && nonfinite == 0
                    && guard_bad == 0 && staged_mismatch == 0 && out_len >= R * 4 + JOIN_GUARD_BYTES);
        printf("SC3JOINVERIFY arm=%s tensor=%s mode=%u maxabs=%.9g tol=%.9g margin=%.6g worst_row=%" PRIu64
               " poison_left=%" PRIu64 " nonfinite=%" PRIu64 " guard_bad=%" PRIu64
               " staged_mismatch=%" PRIu64 " staged_bytes=%" PRIu64 " asc_bits=0x%08x asc_host_bits=0x%08x pass=%d\n",
               row->arm, t->name, base->mode, maxabs, tol, margin, worst, poisoned, nonfinite,
               guard_bad, staged_mismatch, staged_len, bits_of_f32(asc), bits_of_f32(asc), pass);
        printf("SC3JOINTRUE arm=%s true_maxabs_vs_dsp=%.9g label=act-quantization_error_expected_here resid_excluded_for_731=%d gated=0\n",
               row->arm, maxabs_true, base->mode == 731);
        if (base->mode == 670) {
            static const uint64_t edges[5] = { 0, 18991, 18992, 151934, 151935 };
            uint64_t am_dsp = 0, am_ref = 0; float bv_d = 0, bv_r = 0; int have = 0;
            for (uint64_t r = 0; r < R; r++) {
                if (!have || y[r] > bv_d) { bv_d = y[r]; am_dsp = r; }
                if (!have || refg[r] > (double)bv_r) { bv_r = (float)refg[r]; am_ref = r; }
                have = 1;
            }
            for (int e2 = 0; e2 < 5; e2++) {
                uint64_t r = edges[e2];
                double e = isfinite(y[r]) ? fabs((double)y[r] - refg[r]) : INFINITY;
                printf("SC3JOIN670EDGE row=%" PRIu64 " err=%.9g\n", r, e);
            }
            printf("SC3JOIN670ARGMAX dsp_idx=%" PRIu64 " ref_idx=%" PRIu64 " match=%d\n",
                   am_dsp, am_ref, am_dsp == am_ref);
        }
        fflush(stdout);
        if (!pass) any_fail = 1;
        free(act); free(resid); free(qa); free(staged); free(refg);
        free(out_raw); free(act_raw);
    }
    printf("SC3JOINVERIFYSUM checked=%d any_fail=%d\n", checked, any_fail);
    free(ts); free(pa);
    if (checked == 0) return fail2("verify_no_arms", only_arm ? only_arm : "?");
    return any_fail ? 1 : 0;
}

/* ---------------- check subcommands (JN) ---------------- */
static int do_check_pins(const char *manifest, const char *blobs,
                         const char *exp_man, const char *exp_blobs) {
    char man_sha[65] = "", blobs_sha[65] = "";
    if (!exp_man || !exp_blobs) return fail2("check_pins", "expectations required");
    if (jsha_file(manifest, man_sha) != 0) return fail2("check_pins", "manifest unreadable");
    printf("SC3JOINPIN field=manifest_sha256 actual=%s expect=%s ok=%d\n", man_sha, exp_man, !strcmp(man_sha, exp_man));
    if (strcmp(man_sha, exp_man)) return fail2("manifest_sha256_mismatch", man_sha);
    if (jsha_file(blobs, blobs_sha) != 0) return fail2("check_pins", "blobs unreadable");
    printf("SC3JOINPIN field=blobs_sha256 actual=%s expect=%s ok=%d\n", blobs_sha, exp_blobs, !strcmp(blobs_sha, exp_blobs));
    if (strcmp(blobs_sha, exp_blobs)) return fail2("blobs_sha256_mismatch", blobs_sha);
    struct stat st;
    if (stat(blobs, &st) != 0 || (uint64_t)st.st_size != JOIN_BLOBS_BYTES)
        return fail2("blobs_size_mismatch", "size != 1072795648");
    printf("SC3JOINPIN_OK\n");
    return 0;
}
static int do_check_need(const char *plan_tsv, uint64_t vtcm_bytes) {
    planarm_t *pa = NULL; int npa = 0;
    int rc = parse_plan_tsv(plan_tsv, &pa, &npa, NULL, NULL);
    if (rc) return rc;
    int bad = 0;
    for (int i = 0; i < npa; i++) {
        if (pa[i].is_neg) continue;
        uint64_t need = vtcm_need_for(pa[i].mode, pa[i].R, pa[i].K);
        printf("SC3JOINNEED arm=%s mode=%u R=%" PRIu64 " K=%" PRIu64 " need=%" PRIu64 " vtcm=%" PRIu64 " ok=%d\n",
               pa[i].arm, pa[i].mode, pa[i].R, pa[i].K, need, vtcm_bytes, need <= vtcm_bytes);
        if (need > vtcm_bytes) bad = 1;
    }
    free(pa);
    if (bad) return fail2("vtcm_need_over", "recomputed need exceeds vtcm bytes (JN4)");
    printf("SC3JOINNEED_OK\n");
    return 0;
}
static int do_check_act(const char *file, uint64_t K) {
    uint64_t len = 0; uint8_t *raw = read_file(file, &len);
    if (!raw || len < K * 4) return fail2("check_act_read", file);
    float asc = 0;
    int rc = check_act_values((const float *)raw, K, "check_act", &asc);
    free(raw);
    if (rc) return rc;
    printf("SC3JOINACTOK K=%" PRIu64 " asc_bits=0x%08x\n", K, bits_of_f32(asc));
    return 0;
}
static int do_check_slice_fnv(const char *file, uint64_t expect_fnv) {
    uint64_t len = 0; uint8_t *raw = read_file(file, &len);
    if (!raw) return fail2("check_slice_read", file);
    uint64_t fnv = fnv_of(raw, len);
    free(raw);
    printf("SC3JOINSLICEFNVS actual=0x%016" PRIx64 " expect=0x%016" PRIx64 " ok=%d\n", fnv, expect_fnv, fnv == expect_fnv);
    if (fnv != expect_fnv) return fail2("slice_fnv_mismatch", "JN7 class");
    return 0;
}
static int do_gather_one(const char *manifest, const char *blobs, const char *gguf, uint64_t row) {
    if (row >= JOIN_VOCAB) return fail2("gather_row_refused", "row >= 151936 (JN8)");
    mtensor_t *ts = NULL; int n = 0;
    int rc = parse_manifest(manifest, &ts, &n);
    if (rc) return rc;
    const mtensor_t *tok = find_tensor(ts, n, "token_embd.weight");
    if (!tok) { free(ts); return fail2("gather_tensor", "token_embd missing"); }
    uint64_t bs = 0, gs = 0;
    uint8_t *bm = mmap_ro(blobs, &bs), *gm = mmap_ro(gguf, &gs);
    if (!bm || !gm) { free(ts); return fail2("gather_map", "mmap failed"); }
    uint64_t cb = 0, db = 0; double md = 0, mr = 0;
    rc = gather_row(bm + tok->pack_off, gm, tok, row, &cb, &db, &md, &mr);
    printf("SC3JOINGATHER consumer=host_gather_leg row=%" PRIu64 " codebad=%" PRIu64 " dvbad=%" PRIu64 " maxdiff=%.9g maxref=%.9g ok=%d\n",
           row, cb, db, md, mr, rc == 0 && cb == 0 && db == 0 && md <= 1e-3 * mr);
    free(ts);
    return rc;
}

/* ---------------- main ---------------- */
static void usage(const char *a0) {
    fprintf(stderr,
      "usage:\n"
      "  %s plan --manifest M --blobs B --gguf G --p1plan P --outdir D [--expect-manifest-sha256 H --expect-blobs-sha256 H]\n"
      "  %s verify --manifest M --blobs B --plan P --dumps D [--arm A1..A7|DJ1..DJ6]\n"
      "  %s check-pins --manifest M --blobs B --expect-manifest-sha256 H --expect-blobs-sha256 H\n"
      "  %s check-need --plan P --vtcm-bytes N\n"
      "  %s check-act --file F --K N\n"
      "  %s check-slice-fnv --file F --expect-fnv 0x...\n"
      "  %s gather --manifest M --blobs B --gguf G --row N\n", a0, a0, a0, a0, a0, a0, a0);
}
int main(int argc, char **argv) {
    if (argc < 2) { usage(argv[0]); return 2; }
    const char *cmd = argv[1];
    const char *manifest = NULL, *blobs = NULL, *gguf = NULL, *p1plan = NULL;
    const char *outdir = NULL, *plan = NULL, *dumps = NULL, *only_arm = NULL;
    const char *file = NULL, *exp_man = NULL, *exp_blobs = NULL;
    uint64_t K = 0, row = 0, vtcm_bytes = 0, expect_fnv = 0;
    int have_K = 0, have_row = 0, have_vtcm = 0, have_fnv = 0;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--manifest") && i + 1 < argc) manifest = argv[++i];
        else if (!strcmp(argv[i], "--blobs") && i + 1 < argc) blobs = argv[++i];
        else if (!strcmp(argv[i], "--gguf") && i + 1 < argc) gguf = argv[++i];
        else if (!strcmp(argv[i], "--p1plan") && i + 1 < argc) p1plan = argv[++i];
        else if (!strcmp(argv[i], "--outdir") && i + 1 < argc) outdir = argv[++i];
        else if (!strcmp(argv[i], "--plan") && i + 1 < argc) plan = argv[++i];
        else if (!strcmp(argv[i], "--dumps") && i + 1 < argc) dumps = argv[++i];
        else if (!strcmp(argv[i], "--arm") && i + 1 < argc) only_arm = argv[++i];
        else if (!strcmp(argv[i], "--file") && i + 1 < argc) file = argv[++i];
        else if (!strcmp(argv[i], "--expect-manifest-sha256") && i + 1 < argc) exp_man = argv[++i];
        else if (!strcmp(argv[i], "--expect-blobs-sha256") && i + 1 < argc) exp_blobs = argv[++i];
        else if (!strcmp(argv[i], "--K") && i + 1 < argc) { K = strtoull(argv[++i], NULL, 10); have_K = 1; }
        else if (!strcmp(argv[i], "--row") && i + 1 < argc) { row = strtoull(argv[++i], NULL, 10); have_row = 1; }
        else if (!strcmp(argv[i], "--vtcm-bytes") && i + 1 < argc) { vtcm_bytes = strtoull(argv[++i], NULL, 10); have_vtcm = 1; }
        else if (!strcmp(argv[i], "--expect-fnv") && i + 1 < argc) { expect_fnv = strtoull(argv[++i], NULL, 0); have_fnv = 1; }
        else { usage(argv[0]); return 2; }
    }
    if (!strcmp(cmd, "plan")) {
        if (!manifest || !blobs || !gguf || !p1plan || !outdir) { usage(argv[0]); return 2; }
        return do_plan(manifest, blobs, gguf, p1plan, outdir, exp_man, exp_blobs);
    }
    if (!strcmp(cmd, "verify")) {
        if (!manifest || !blobs || !plan || !dumps) { usage(argv[0]); return 2; }
        return do_verify(manifest, blobs, plan, dumps, only_arm);
    }
    if (!strcmp(cmd, "check-pins")) {
        if (!manifest || !blobs) { usage(argv[0]); return 2; }
        return do_check_pins(manifest, blobs, exp_man, exp_blobs);
    }
    if (!strcmp(cmd, "check-need")) {
        if (!plan || !have_vtcm) { usage(argv[0]); return 2; }
        return do_check_need(plan, vtcm_bytes);
    }
    if (!strcmp(cmd, "check-act")) {
        if (!file || !have_K) { usage(argv[0]); return 2; }
        return do_check_act(file, K);
    }
    if (!strcmp(cmd, "check-slice-fnv")) {
        if (!file || !have_fnv) { usage(argv[0]); return 2; }
        return do_check_slice_fnv(file, expect_fnv);
    }
    if (!strcmp(cmd, "gather")) {
        if (!manifest || !blobs || !gguf || !have_row) { usage(argv[0]); return 2; }
        return do_gather_one(manifest, blobs, gguf, row);
    }
    usage(argv[0]);
    return 2;
}
