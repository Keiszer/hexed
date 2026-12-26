/* sc3_actb_ref.c - S-C3 ACTB M1 host reference tool (host gcc only).
 *
 * Contract: the sc3-engineonly design note M1 (prep-only).
 * Subcommands:
 *   plan      extent table + grown-layout asserts; writes plan.tsv +
 *             refs/<ARM>.actf32.bin (synthetic generated here, frozen
 *             SCI extracts size-asserted + sha256-printed + copied).
 *   fixtures  host unit checks of stage_act_b against frozen expected
 *             bits (Q8_0/Q8_1 ties, Q8_1 amax=100 s-discriminator
 *             sa=0x57d3 vs wrong-form 0x57d4, zero blocks, Q8_K signed
 *             first-max + ties). Exit 0 iff all pass.
 *   stage     stage one act file (B law; --g = shipped global-asc G
 *             staging for the label-swap negative). O_EXCL output.
 *   verify    byte-compare DSP staged dumps vs host stage_act_b
 *             (byte_mismatch / first_off per arm; no tolerance).
 *   check-act size-asserted act read; refuse nonfinite / whole-zero.
 * No rpc symbols (host-only; audited by runner).
 *
 * B arithmetic mirrors the pinned replay oracle exactly (f32 steps):
 * per-32 dpre=f32(amax/127), id=f32(1/dpre), prod=f32(x*id) stored
 * through volatile float, RNE via trunc+frac ties-to-even (explicit
 * in C; no libm rounding-mode dependence); da=fp16(dpre) widened;
 * cls7 sa=fp16(f32(dpre*f32(asum))) from UNROUNDED dpre. cls8:
 * signed first-max scalar scan, iscale=f32(-127/signed_max),
 * upper clamp 127 only, da=f32(1/iscale).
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

#define ACTB_STAGE_BYTES_MAX 245760ULL /* cls7 @ K6144: 192kt * 1280 */
#define ACTB_STAGE_GUARD_BYTES (128ull + 64ull)
#define ACTB_STAGE_ALLOC (ACTB_STAGE_BYTES_MAX + ACTB_STAGE_GUARD_BYTES)
#define ACTB_GUARD_BYTES 4096ULL

static int fail2(const char *where, const char *detail) {
    fprintf(stderr, "SC3ACTBREF_FAIL where=%s detail=%s\n", where, detail);
    return 2;
}

/* ---------------- small utilities ---------------- */
static uint16_t rd16(const uint8_t *p) { uint16_t v; memcpy(&v, p, 2); return v; }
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

/* RNE via trunc+frac ties-to-even (exact for |prod| < 2^23). */
static int32_t rne_scalar(float prod) {
    int32_t n = (int32_t)prod; /* C truncates toward zero */
    float frac = prod - (float)n; /* exact in this range */
    if (frac > 0.5f || (frac == 0.5f && (n % 2 != 0))) n += 1;
    else if (frac < -0.5f || (frac == -0.5f && (n % 2 != 0))) n -= 1;
    return n;
}

/* ---------------- SHA-256 (streaming file) ---------------- */
typedef struct { uint32_t s[8]; uint64_t total; uint8_t block[64]; size_t used; } asha;
static uint32_t ar_(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
static void asha_compress(asha *c, const uint8_t *p) {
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
        w[i]=w[i-16]+(ar_(w[i-15],7)^ar_(w[i-15],18)^(w[i-15]>>3))+w[i-7]+(ar_(w[i-2],17)^ar_(w[i-2],19)^(w[i-2]>>10));
    uint32_t a=c->s[0],b=c->s[1],cc=c->s[2],d=c->s[3],e=c->s[4],f=c->s[5],g=c->s[6],h=c->s[7];
    for (int i=0;i<64;i++){
        uint32_t t1=h+(ar_(e,6)^ar_(e,11)^ar_(e,25))+((e&f)^(~e&g))+KK[i]+w[i];
        uint32_t t2=(ar_(a,2)^ar_(a,13)^ar_(a,22))+((a&b)^(a&cc)^(b&cc));
        h=g;g=f;f=e;e=d+t1;d=cc;cc=b;b=a;a=t1+t2;
    }
    c->s[0]+=a;c->s[1]+=b;c->s[2]+=cc;c->s[3]+=d;c->s[4]+=e;c->s[5]+=f;c->s[6]+=g;c->s[7]+=h;
}
static void asha_feed(asha *c, const uint8_t *p, size_t n, int count_it) {
    if (count_it) c->total += n;
    while (n) {
        size_t room = 64 - c->used; if (room > n) room = n;
        memcpy(c->block + c->used, p, room); c->used += room; p += room; n -= room;
        if (c->used == 64) { asha_compress(c, c->block); c->used = 0; }
    }
}
static void asha_bytes(const uint8_t *p, uint64_t n, char hex[65]) {
    asha c; memset(&c, 0, sizeof c);
    c.s[0]=0x6a09e667u;c.s[1]=0xbb67ae85u;c.s[2]=0x3c6ef372u;c.s[3]=0xa54ff53au;
    c.s[4]=0x510e527fu;c.s[5]=0x9b05688cu;c.s[6]=0x1f83d9abu;c.s[7]=0x5be0cd19u;
    asha_feed(&c, p, (size_t)n, 1);
    uint64_t bits = c.total * 8u;
    uint8_t one = 0x80, zero = 0; asha_feed(&c, &one, 1, 0);
    while (c.used != 56) asha_feed(&c, &zero, 1, 0);
    uint8_t lb[8]; for (int i=0;i<8;i++) lb[i]=(uint8_t)(bits>>(56-8*i));
    memcpy(c.block + c.used, lb, 8); asha_compress(&c, c.block);
    static const char hx[] = "0123456789abcdef";
    for (int i=0;i<8;i++) for (int j=0;j<4;j++){ uint8_t by=(uint8_t)(c.s[i]>>(24-8*j)); hex[8*i+2*j]=hx[by>>4]; hex[8*i+2*j+1]=hx[by&15]; }
    hex[64] = 0;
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
static uint8_t *read_file(const char *path, uint64_t *len_out) {
    size_t len = 0; char *b = read_all(path, &len);
    if (!b) return NULL;
    *len_out = len; return (uint8_t *)b;
}
static int write_file_excl(const char *path, const void *data, uint64_t len) {
    int fd = open(path, O_WRONLY | O_CREAT | O_EXCL, 0644);
    if (fd < 0) return -1;
    uint64_t done = 0;
    while (done < len) {
        ssize_t r = write(fd, (const uint8_t *)data + done, (size_t)(len - done));
        if (r < 0) { if (errno == EINTR) continue; close(fd); return -1; }
        done += (uint64_t)r;
    }
    return close(fd) == 0 ? 0 : -1;
}
static int read_act_exact(const char *path, uint64_t K, float **out) {
    uint64_t len = 0; uint8_t *raw = read_file(path, &len);
    if (!raw) return fail2("act_read", path);
    if (len != K * 4ull) { free(raw); return fail2("act_size", path); }
    *out = (float *)raw;
    return 0;
}
/* M1F1 tiny-block refusal: a quantization block whose nonzero amax
 * is below 1e-30 is refused host-side before any cast/staging. At
 * such magnitudes dpre/iscale reciprocals approach f32 overflow and
 * RNE casts become unsafe; no validated input is anywhere near this
 * (smallest nonzero per-kt amax in the frozen 22 is ~0.047). Zero
 * blocks (amax==0) remain legal. The DSP twin has no such guard
 * (guarded kernels unchanged); DSP behaviour on tiny nonzero inputs
 * is deferred generalization, never claimed here. */
#define ACTB_TINY_AMAX 1e-30f
static int check_act_values_b(const float *act, uint64_t K, const char *tag) {
    uint32_t ab = 0;
    for (uint64_t i = 0; i < K; i++) {
        if (!isfinite(act[i])) return fail2(tag, "nonfinite act lane");
        uint32_t b = bits_of_f32(act[i]) & 0x7fffffffu;
        if (b > ab) ab = b;
    }
    if (ab == 0) return fail2(tag, "whole-zero act refused");
    for (uint64_t base = 0; base < K; base += 32) {
        uint32_t bab = 0;
        uint64_t n = (K - base < 32) ? (K - base) : 32;
        for (uint64_t j = 0; j < n; j++) {
            uint32_t b = bits_of_f32(act[base + j]) & 0x7fffffffu;
            if (b > bab) bab = b;
        }
        if (bab != 0 && f32_of_bits(bab) < ACTB_TINY_AMAX)
            return fail2(tag, "tiny_unsafe_nonzero_block");
    }
    return 0;
}

/* ---------------- B staging (replay law) ---------------- */
static uint64_t b_stride(uint32_t cls) { return cls == 7 ? 1280ull : 1152ull; }
static uint64_t b_staged_bytes(uint32_t cls, uint64_t K) { return (K / 32ull) * b_stride(cls); }
static void splat4(uint8_t *dst, const void *v4) {
    for (int rep = 0; rep < 32; rep++) memcpy(dst + (uint64_t)rep * 4, v4, 4);
}
static void stage_broadcast(uint8_t *st, uint64_t kt, uint64_t stride, const int8_t *qa32) {
    uint8_t *dst = st + kt * stride;
    for (int g8 = 0; g8 < 4; g8++) {
        splat4(dst + (uint64_t)(2 * g8) * 128, qa32 + 8 * g8);
        splat4(dst + (uint64_t)(2 * g8 + 1) * 128, qa32 + 8 * g8 + 4);
    }
}
static int stage_act_b(const float *act, uint64_t K, uint32_t cls,
                       uint8_t **staged_out, uint64_t *len_out, int8_t *qa_out) {
    if (cls < 6 || cls > 8 || K == 0 || (K % 256ull) != 0)
        return fail2("stage_act_b", "bad cls/K");
    int rc = check_act_values_b(act, K, "stage_act_b");
    if (rc) return rc;
    uint64_t stride = b_stride(cls);
    uint64_t len = (K / 32ull) * stride;
    uint8_t *st = calloc(1, (size_t)len);
    if (!st) return fail2("stage_act_b", "oom");
    if (cls == 8) {
        uint64_t nb = K / 256ull;
        for (uint64_t b = 0; b < nb; b++) {
            const float *xp = act + b * 256;
            uint32_t best_bits = 0; int best_idx = 0;
            for (int j = 0; j < 256; j++) {
                uint32_t ab = bits_of_f32(xp[j]) & 0x7fffffffu;
                if (ab > best_bits) { best_bits = ab; best_idx = j; }
            }
            float da = 0.0f;
            int8_t *qablk = qa_out + b * 256;
            if (best_bits == 0) {
                memset(qablk, 0, 256);
            } else {
                float smax = xp[best_idx];
                if (f32_of_bits(best_bits) < ACTB_TINY_AMAX) { free(st); return fail2("stage_act_b", "tiny_unsafe_block_cls8"); }
                volatile float isc = -127.0f / smax;
                float iscale = isc;
                volatile float dav = 1.0f / iscale;
                da = dav;
                for (int j = 0; j < 256; j++) {
                    volatile float pf = xp[j] * iscale;
                    int32_t v = rne_scalar(pf);
                    if (v > 127) v = 127; /* upper clamp only (replay C1) */
                    if (v < -127 || v > 127) { free(st); return fail2("stage_act_b", "q8k qa range (replay assert)"); }
                    qablk[j] = (int8_t)v;
                }
            }
            uint32_t dab = bits_of_f32(da);
            for (uint64_t kt = 0; kt < 8; kt++) {
                stage_broadcast(st, b * 8 + kt, stride, qablk + kt * 32);
                splat4(st + (b * 8 + kt) * stride + 1024, &dab);
            }
        }
    } else {
        uint64_t nkt = K / 32ull;
        for (uint64_t kt = 0; kt < nkt; kt++) {
            const float *xp = act + kt * 32;
            uint32_t ab = 0;
            for (int j = 0; j < 32; j++) {
                uint32_t b2 = bits_of_f32(xp[j]) & 0x7fffffffu;
                if (b2 > ab) ab = b2;
            }
            int8_t *qakt = qa_out + kt * 32;
            float da = 0.0f, sa = 0.0f;
            if (ab == 0) {
                memset(qakt, 0, 32);
            } else {
                float amax = f32_of_bits(ab);
                if (amax < ACTB_TINY_AMAX) { free(st); return fail2("stage_act_b", "tiny_unsafe_block"); }
                volatile float dpv = amax / 127.0f;
                float dpre = dpv;
                volatile float idv = 1.0f / dpre;
                float id = idv;
                int32_t asum = 0;
                for (int j = 0; j < 32; j++) {
                    volatile float pf = xp[j] * id;
                    int32_t v = rne_scalar(pf);
                    if (v > 127) v = 127; else if (v < -127) v = -127;
                    qakt[j] = (int8_t)v;
                    asum += v;
                }
                da = fp16_to_f32(f32_to_fp16_rne(dpre));
                if (cls == 7) {
                    volatile float sp = dpre * (float)asum; /* UNROUNDED dpre */
                    sa = fp16_to_f32(f32_to_fp16_rne(sp));
                }
            }
            stage_broadcast(st, kt, stride, qakt);
            uint32_t dab = bits_of_f32(da);
            splat4(st + kt * stride + 1024, &dab);
            if (cls == 7) {
                uint32_t sab = bits_of_f32(sa);
                splat4(st + kt * stride + 1152, &sab);
            }
        }
    }
    *staged_out = st; *len_out = len;
    return 0;
}
/* Shipped G staging clone (global asc, lroundf true division) for the
 * label-swap negative only. gcls 0 (T1152+asum) or 1 (T1024). */
static int stage_act_g(const float *act, uint64_t K, uint32_t gcls,
                       uint8_t **staged_out, uint64_t *len_out) {
    uint64_t stride = gcls == 0 ? 1152ull : 1024ull;
    uint64_t nkt = K / 32ull;
    uint64_t len = nkt * stride;
    float amax = 0;
    for (uint64_t i = 0; i < K; i++) { float a = fabsf(act[i]); if (a > amax) amax = a; }
    float asc = amax / 127.0f;
    if (!(amax > 0.0f)) return fail2("stage_act_g", "zero act");
    uint8_t *st = calloc(1, (size_t)len);
    int8_t *qa = malloc((size_t)K);
    if (!st || !qa) { free(st); free(qa); return fail2("stage_act_g", "oom"); }
    for (uint64_t i = 0; i < K; i++) {
        int v = (int)lroundf(act[i] / asc);
        if (v > 127) v = 127; else if (v < -127) v = -127;
        qa[i] = (int8_t)v;
    }
    for (uint64_t kt = 0; kt < nkt; kt++) {
        stage_broadcast(st, kt, stride, qa + kt * 32);
        if (gcls == 0) {
            int32_t asum = 0;
            for (int p = 0; p < 32; p++) asum += qa[kt * 32 + p];
            splat4(st + kt * stride + 1024, &asum);
        }
    }
    free(qa);
    *staged_out = st; *len_out = len;
    return 0;
}
static int qa_at(const uint8_t *st, uint64_t stride, uint32_t kt, int lane) {
    int g8 = lane / 8, rem = lane % 8;
    int vec = (rem < 4) ? 2 * g8 : 2 * g8 + 1;
    int wb = rem % 4;
    uint32_t w = rd32b(st + (uint64_t)kt * stride + (uint64_t)vec * 128 + (uint64_t)wb * 4);
    return (int)(int8_t)((w >> (8 * wb)) & 0xffu);
}
static float side_at(const uint8_t *st, uint64_t stride, uint32_t kt, uint64_t off) {
    uint32_t u = rd32b(st + (uint64_t)kt * stride + off);
    return f32_of_bits(u);
}

/* ---------------- synthetic vectors (shared plan/fixtures) ---------------- */
static float synth_lane(uint32_t idx) {
    uint32_t kt = idx / 32, l = idx % 32;
    int v = (int)((kt * 37u + l * 13u + 7u) % 29u) - 14;
    return (float)v * (0.25f + 0.125f * (float)(kt % 4u));
}
static void fill_synth(float *act, uint64_t K) {
    for (uint64_t i = 0; i < K; i++) act[i] = synth_lane((uint32_t)i);
}
static void plant_tie127(float *xp) {
    memset(xp, 0, 32 * 4);
    xp[0] = 127.0f; xp[1] = 0.5f; xp[2] = 1.5f; xp[3] = 2.5f;
    xp[4] = -0.5f; xp[5] = -1.5f; xp[6] = -2.5f; xp[7] = -127.0f;
}
static void plant_amax100(float *xp) {
    memset(xp, 0, 32 * 4);
    xp[0] = 100.0f; xp[1] = 50.0f; xp[2] = -25.0f;
}
static void gen_s6tie(float *act) { /* K256 */
    fill_synth(act, 256);
    plant_tie127(act);
    plant_amax100(act + 32);
    memset(act + 64, 0, 32 * 4); /* kt2 zero block */
}
static void gen_s8sgn(float *act) { /* K512 */
    fill_synth(act, 512);
    memset(act, 0, 256 * 4);
    act[3] = -127.0f; act[100] = 127.0f;
    act[10] = 0.5f; act[11] = 1.5f; act[12] = 2.5f; act[13] = -0.5f;
    act[14] = -2.5f; act[15] = 3.5f; act[16] = -3.5f;
    act[20] = 64.0f; act[21] = -64.0f;
    for (int j = 0; j < 256; j++) if (act[j] == 0.0f) act[j] = (float)((j % 5) - 2);
    act[3] = -127.0f; act[100] = 127.0f;
    act[10] = 0.5f; act[11] = 1.5f; act[12] = 2.5f; act[13] = -0.5f;
    act[14] = -2.5f; act[15] = 3.5f; act[16] = -3.5f;
    act[20] = 64.0f; act[21] = -64.0f;
    /* block1: positive first-max 127 at rel7, ties at rel10..16 */
    float *b1 = act + 256;
    b1[7] = 127.0f;
    b1[10] = 0.5f; b1[11] = 1.5f; b1[12] = 2.5f; b1[13] = -0.5f;
    b1[14] = -2.5f; b1[15] = 3.5f; b1[16] = -3.5f;
}
static void gen_s6zb(float *act) { /* K512 */
    fill_synth(act, 512);
    plant_amax100(act + 5 * 32);
    memset(act + 9 * 32, 0, 32 * 4); /* kt9 zero block */
}

/* ---------------- fixtures ---------------- */
static int fix_ok_all;
static void fix_line(const char *id, int ok, const char *detail) {
    printf("SC3ACTBFIX id=%s ok=%d %s\n", id, ok ? 1 : 0, detail);
    fflush(stdout);
    if (!ok) fix_ok_all = 0;
}
static int do_fixtures(void) {
    fix_ok_all = 1;
    char detail[1024];
    /* F1 Q8_0 ties (cls6, dpre=1 block) */
    {
        float *act = malloc(256 * 4); int8_t *qa = malloc(256);
        uint8_t *st = NULL; uint64_t slen = 0;
        gen_s6tie(act);
        if (stage_act_b(act, 256, 6, &st, &slen, qa) == 0) {
            static const int want[8] = { 127, 0, 2, 2, 0, -2, -2, -127 };
            int ok = 1;
            for (int j = 0; j < 8; j++) if (qa_at(st, 1152, 0, j) != want[j]) ok = 0;
            for (int j = 8; j < 32; j++) if (qa_at(st, 1152, 0, j) != 0) ok = 0;
            float da = side_at(st, 1152, 0, 1024);
            if (bits_of_f32(da) != 0x3f800000u) ok = 0;
            snprintf(detail, sizeof detail, "qa8=[%d %d %d %d %d %d %d %d] da_bits=0x%08x",
                     qa_at(st,1152,0,0),qa_at(st,1152,0,1),qa_at(st,1152,0,2),qa_at(st,1152,0,3),
                     qa_at(st,1152,0,4),qa_at(st,1152,0,5),qa_at(st,1152,0,6),qa_at(st,1152,0,7),
                     bits_of_f32(da));
            fix_line("q80_tie_cls6", ok, detail);
            /* zero block kt2 in same vector */
            int zok = 1;
            for (int j = 0; j < 32; j++) if (qa_at(st, 1152, 2, j) != 0) zok = 0;
            if (bits_of_f32(side_at(st, 1152, 2, 1024)) != 0) zok = 0;
            fix_line("q80_zero_block_cls6", zok, "kt2 qa=0 da=0");
        } else fix_line("q80_tie_cls6", 0, "stage failed");
        free(act); free(qa); free(st);
    }
    /* F2 Q8_1 s discriminator (cls7, amax=100 kt1) */
    {
        float *act = malloc(256 * 4); int8_t *qa = malloc(256);
        uint8_t *st = NULL; uint64_t slen = 0;
        gen_s6tie(act); /* same vector; kt1 = amax100 plant */
        if (stage_act_b(act, 256, 7, &st, &slen, qa) == 0) {
            int sum = 0;
            for (int j = 0; j < 32; j++) sum += qa_at(st, 1280, 1, j);
            float da = side_at(st, 1280, 1, 1024);
            float sa = side_at(st, 1280, 1, 1152);
            uint16_t da16 = f32_to_fp16_rne(da);
            uint16_t sab = f32_to_fp16_rne(sa);
            volatile float wrongp = da * (float)sum;
            uint16_t wrong16 = f32_to_fp16_rne(wrongp);
            int ok = (qa_at(st,1280,1,0) == 127 && qa_at(st,1280,1,1) == 64
                   && qa_at(st,1280,1,2) == -32 && sum == 159
                   && da16 == 0x3a4d && sab == 0x57d3 && wrong16 == 0x57d4
                   && sab != wrong16);
            snprintf(detail, sizeof detail,
                     "qa3=[%d %d %d] sum=%d da16=0x%04x sa_bits=0x%04x sa_wrong_bits=0x%04x discriminates=%d",
                     qa_at(st,1280,1,0),qa_at(st,1280,1,1),qa_at(st,1280,1,2),sum,da16,sab,wrong16,sab!=wrong16);
            fix_line("q81_s_amax100_cls7", ok, detail);
            int zok = 1;
            for (int j = 0; j < 32; j++) if (qa_at(st, 1280, 2, j) != 0) zok = 0;
            if (bits_of_f32(side_at(st, 1280, 2, 1024)) != 0) zok = 0;
            if (bits_of_f32(side_at(st, 1280, 2, 1152)) != 0) zok = 0;
            fix_line("q81_zero_block_cls7", zok, "kt2 qa=0 da=0 sa=0");
        } else fix_line("q81_s_amax100_cls7", 0, "stage failed");
        free(act); free(qa); free(st);
    }
    /* F3 Q8_K signed first-max (cls8, -127 at idx3 beats +127 at idx100) */
    {
        float *act = calloc(256, 4); int8_t *qa = malloc(256);
        uint8_t *st = NULL; uint64_t slen = 0;
        for (int j = 0; j < 256; j++) act[j] = (float)((j % 5) - 2);
        act[3] = -127.0f; act[100] = 127.0f;
        act[10] = 0.5f; act[11] = 1.5f; act[12] = 2.5f; act[13] = -0.5f;
        act[14] = -2.5f; act[15] = 3.5f; act[16] = -3.5f;
        act[20] = 64.0f; act[21] = -64.0f;
        if (stage_act_b(act, 256, 8, &st, &slen, qa) == 0) {
            static const int want[7] = { 0, 2, 2, 0, -2, 4, -4 };
            int ok = 1;
            if (qa_at(st, 1152, 0, 3) != -127) ok = 0;   /* signed lane */
            if (qa_at(st, 1152, 3, 4) != 127) ok = 0;    /* lane100: kt3 lane4 */
            for (int j = 0; j < 7; j++) {
                int lane = 10 + j;
                if (qa_at(st, 1152, (uint32_t)(lane / 32), lane % 32) != want[j]) ok = 0;
            }
            float da = side_at(st, 1152, 0, 1024);
            if (bits_of_f32(da) != 0x3f800000u) ok = 0; /* iscale=1 -> da=1 */
            if (bits_of_f32(side_at(st, 1152, 5, 1024)) != 0x3f800000u) ok = 0; /* repeated per-kt */
            snprintf(detail, sizeof detail,
                     "qa3=%d qa100=%d ties=[%d %d %d %d %d %d %d] da_bits=0x%08x",
                     qa_at(st,1152,0,3), qa_at(st,1152,3,4),
                     qa_at(st,1152,0,10),qa_at(st,1152,0,11),qa_at(st,1152,0,12),qa_at(st,1152,0,13),
                     qa_at(st,1152,0,14),qa_at(st,1152,0,15),qa_at(st,1152,0,16), bits_of_f32(da));
            fix_line("q8k_signed_firstmax_cls8", ok, detail);
        } else fix_line("q8k_signed_firstmax_cls8", 0, "stage failed");
        free(act); free(qa); free(st);
    }
    /* F4 Q8_K zero block (block1 zero in K512 vector) */
    {
        float *act = malloc(512 * 4); int8_t *qa = malloc(512);
        uint8_t *st = NULL; uint64_t slen = 0;
        fill_synth(act, 512);
        memset(act + 256, 0, 256 * 4);
        if (stage_act_b(act, 512, 8, &st, &slen, qa) == 0) {
            int ok = 1;
            for (int kt = 8; kt < 16; kt++) {
                if (bits_of_f32(side_at(st, 1152, (uint32_t)kt, 1024)) != 0) ok = 0;
                for (int j = 0; j < 32; j++) if (qa_at(st, 1152, (uint32_t)kt, j) != 0) ok = 0;
            }
            fix_line("q8k_zero_block_cls8", ok, "block1 qa=0 da=0 all kt");
        } else fix_line("q8k_zero_block_cls8", 0, "stage failed");
        free(act); free(qa); free(st);
    }
    /* F5 Q8_K positive first-max consistency (smax=+100 at idx7) */
    {
        float *act = calloc(256, 4); int8_t *qa = malloc(256);
        uint8_t *st = NULL; uint64_t slen = 0;
        act[7] = 100.0f; act[9] = -50.0f; act[1] = 25.0f;
        if (stage_act_b(act, 256, 8, &st, &slen, qa) == 0) {
            volatile float isc = -127.0f / 100.0f;
            volatile float dav = 1.0f / isc;
            float da = side_at(st, 1152, 0, 1024);
            int ok = (qa_at(st, 1152, 0, 7) == -127
                   && bits_of_f32(da) == bits_of_f32(dav));
            snprintf(detail, sizeof detail, "qa7=%d da_bits=0x%08x want_bits=0x%08x",
                     qa_at(st,1152,0,7), bits_of_f32(da), bits_of_f32(dav));
            fix_line("q8k_positive_max_cls8", ok, detail);
        } else fix_line("q8k_positive_max_cls8", 0, "stage failed");
        free(act); free(qa); free(st);
    }
    /* F6 M1F1 tiny unsafe nonzero blocks refused before cast (cls6/7
     * per-32 and cls8 per-256 paths); a normal-magnitude control in
     * the same shape stages fine. */
    {
        float *act = calloc(256, 4); int8_t *qa = malloc(256);
        uint8_t *st = NULL; uint64_t slen = 0;
        act[0] = 1e-35f; /* kt0 tiny nonzero, rest zero */
        int rc6 = stage_act_b(act, 256, 6, &st, &slen, qa);
        fix_line("tiny_block_refused_cls6", rc6 != 0, "amax=1e-35 block refused");
        free(st); st = NULL;
        memset(act, 0, 256 * 4); act[3] = -1e-35f;
        int rc8 = stage_act_b(act, 256, 8, &st, &slen, qa);
        fix_line("tiny_block_refused_cls8", rc8 != 0, "smax=-1e-35 block refused");
        free(st); st = NULL;
        memset(act, 0, 256 * 4); act[0] = 1.0f;
        int rctl = stage_act_b(act, 256, 6, &st, &slen, qa);
        printf("SC3ACTBFIX id=%s ok=%d %s\n", "tiny_control_ok", rctl == 0 ? 1 : 0,
               "amax=1 control stages");
        if (rctl != 0) fix_ok_all = 0;
        free(act); free(qa); free(st);
    }
    printf("SC3ACTBFIXSUM ok_all=%d\n", fix_ok_all);
    return fix_ok_all ? 0 : 1;
}

/* ---------------- layout + plan ---------------- */
typedef struct { uint64_t off_stats, off_act, off_stage, off_resid, off_zero, off_out, total; } slayout_t;
static slayout_t make_slayout(void) {
    slayout_t L; uint64_t cur = 0;
    L.off_stats = cur; cur += 4096;
    L.off_act = align128(cur); cur = L.off_act + 24576ull;
    L.off_stage = align128(cur); cur = L.off_stage + ACTB_STAGE_ALLOC;
    L.off_resid = align128(cur); cur = L.off_resid + 8192ull;
    L.off_zero = align128(cur); cur = L.off_zero + 8192ull;
    L.off_out = align128(cur); cur = L.off_out + 607744ull + ACTB_GUARD_BYTES;
    L.total = align128(cur);
    return L;
}
typedef struct { const char *arm; uint32_t cls; uint32_t kmode; uint64_t K; const char *src; } parm_t;
static const parm_t SYNTH_ARMS[4] = {
    { "S6TIE", 6, 734, 256, NULL },
    { "S7TIE", 7, 735, 256, NULL },
    { "S8SGN", 8, 736, 512, NULL },
    { "S6ZB",  6, 734, 512, NULL },
};
static int gen_synth_arm(const char *arm, float *act) {
    if (!strcmp(arm, "S6TIE") || !strcmp(arm, "S7TIE")) { gen_s6tie(act); return 0; }
    if (!strcmp(arm, "S8SGN")) { gen_s8sgn(act); return 0; }
    if (!strcmp(arm, "S6ZB")) { gen_s6zb(act); return 0; }
    return -1;
}
static int do_plan(const char *outdir, const char *frozen_dir) {
    struct stat ost;
    if (stat(outdir, &ost) == 0)
        return fail2("plan_outdir_exists", outdir);
    /* extent table (frozen criteria) */
    struct { uint32_t cls; uint64_t K; } ext[3] = { {6, 2048}, {7, 6144}, {8, 2048} };
    for (int i = 0; i < 3; i++) {
        uint64_t sb = b_staged_bytes(ext[i].cls, ext[i].K);
        uint64_t extent = align128(sb) + 8ull;
        printf("SC3ACTBEXTENT cls=%u K=%" PRIu64 " staged_bytes=%" PRIu64 " extent=%" PRIu64 "\n",
               ext[i].cls, ext[i].K, sb, extent);
        if (extent > ACTB_STAGE_ALLOC)
            return fail2("extent_over_stage_alloc", "cls/K extent exceeds stage region");
    }
    slayout_t L = make_slayout();
    uint64_t gap = L.off_resid - L.off_stage;
    int layout_ok = (ACTB_STAGE_ALLOC == 245952ull
                  && gap >= 245952ull
                  && ACTB_STAGE_BYTES_MAX == 245760ull);
    printf("SC3ACTBLAYOUT stage_bytes_max=%" PRIu64 " stage_alloc=%" PRIu64
           " off_stage=%" PRIu64 " off_resid=%" PRIu64 " resid_stage_gap=%" PRIu64
           " off_act=%" PRIu64 " off_out=%" PRIu64 " total=%" PRIu64 " ok=%d\n",
           (uint64_t)ACTB_STAGE_BYTES_MAX, (uint64_t)ACTB_STAGE_ALLOC,
           L.off_stage, L.off_resid, gap, L.off_act, L.off_out, L.total, layout_ok);
    if (!layout_ok) return fail2("layout_assert", "stage region/gap assert failed");
    if (!frozen_dir) return fail2("plan_frozen_dir", "required --frozen-dir");
    if (mkdir(outdir, 0755) != 0) return fail2("plan_mkdir", outdir);
    char refsdir[1024]; snprintf(refsdir, sizeof refsdir, "%s/refs", outdir);
    if (mkdir(refsdir, 0755) != 0) return fail2("plan_mkdir_refs", refsdir);
    char planpath[1024]; snprintf(planpath, sizeof planpath, "%s/plan.tsv", outdir);
    FILE *pf = fopen(planpath, "wb");
    if (!pf) return fail2("plan_open", planpath);
    fprintf(pf, "#SC3ACTBPLAN\tstage_bytes_max=%" PRIu64 "\tstage_alloc_bytes=%" PRIu64 "\n",
            (uint64_t)ACTB_STAGE_BYTES_MAX, (uint64_t)ACTB_STAGE_ALLOC);
    fprintf(pf, "#S_LAYOUT\tstats_off=%" PRIu64 "\tact_off=%" PRIu64 "\tstage_off=%" PRIu64
                "\tstage_alloc_bytes=%" PRIu64 "\tresid_off=%" PRIu64 "\tzero_off=%" PRIu64
                "\tout_off=%" PRIu64 "\ttotal_bytes=%" PRIu64 "\n",
            L.off_stats, L.off_act, L.off_stage, (uint64_t)ACTB_STAGE_ALLOC,
            L.off_resid, L.off_zero, L.off_out, L.total);
    int narms = 0;
    /* synthetic arms */
    for (int a = 0; a < 4; a++) {
        const parm_t *sp = &SYNTH_ARMS[a];
        float *act = malloc((size_t)sp->K * 4);
        if (!act) { fclose(pf); return fail2("plan_oom", sp->arm); }
        gen_synth_arm(sp->arm, act);
        char path[1200];
        snprintf(path, sizeof path, "%s/%s.actf32.bin", refsdir, sp->arm);
        if (write_file_excl(path, act, sp->K * 4) != 0) { free(act); fclose(pf); return fail2("plan_write", path); }
        fprintf(pf, "#ARM\tarm=%s\tcls=%u\tkernel_mode=%u\tK=%" PRIu64 "\tstaged_bytes=%" PRIu64 "\tact_file=%s.actf32.bin\n",
                sp->arm, sp->cls, sp->kmode, sp->K, b_staged_bytes(sp->cls, sp->K), sp->arm);
        printf("SC3ACTBPLANARM arm=%s cls=%u kernel_mode=%u K=%" PRIu64 " staged_bytes=%" PRIu64 " src=synthetic\n",
               sp->arm, sp->cls, sp->kmode, sp->K, b_staged_bytes(sp->cls, sp->K));
        narms++;
        free(act);
    }
    /* frozen arms: F6P{0..6} ffn_norm cls6 K2048; F7P{0..6} ffn_swiglu
     * cls7 K6144; F8P{3..6} result_norm cls8 K2048 */
    typedef struct { char arm[8]; const char *base; int pos; uint32_t cls; uint32_t kmode; uint64_t K; } farm_t;
    farm_t farms[18]; int nf = 0;
    for (int p = 0; p < 7; p++) { snprintf(farms[nf].arm, 8, "F6P%d", p); farms[nf].base = "ffn_norm"; farms[nf].pos = p; farms[nf].cls = 6; farms[nf].kmode = 734; farms[nf].K = 2048; nf++; }
    for (int p = 0; p < 7; p++) { snprintf(farms[nf].arm, 8, "F7P%d", p); farms[nf].base = "ffn_swiglu"; farms[nf].pos = p; farms[nf].cls = 7; farms[nf].kmode = 735; farms[nf].K = 6144; nf++; }
    for (int p = 3; p < 7; p++) { snprintf(farms[nf].arm, 8, "F8P%d", p); farms[nf].base = "result_norm"; farms[nf].pos = p; farms[nf].cls = 8; farms[nf].kmode = 736; farms[nf].K = 2048; nf++; }
    for (int a = 0; a < nf; a++) {
        char srcpath[1200], dstpath[1200];
        snprintf(srcpath, sizeof srcpath, "%s/%s_pos%d.f32bin", frozen_dir, farms[a].base, farms[a].pos);
        uint64_t len = 0; uint8_t *raw = read_file(srcpath, &len);
        if (!raw) { fclose(pf); return fail2("plan_frozen_read", srcpath); }
        if (len != farms[a].K * 4ull) { free(raw); fclose(pf); return fail2("plan_frozen_size", srcpath); }
        int rc = check_act_values_b((const float *)raw, farms[a].K, "plan_frozen");
        if (rc) { free(raw); fclose(pf); return rc; }
        char hex[65]; asha_bytes(raw, len, hex);
        if (snprintf(dstpath, sizeof dstpath, "%s/%s.actf32.bin", refsdir, farms[a].arm) >= (int)sizeof dstpath) { free(raw); fclose(pf); return fail2("plan_path_trunc", farms[a].arm); }
        if (write_file_excl(dstpath, raw, len) != 0) { free(raw); fclose(pf); return fail2("plan_write", dstpath); }
        fprintf(pf, "#ARM\tarm=%s\tcls=%u\tkernel_mode=%u\tK=%" PRIu64 "\tstaged_bytes=%" PRIu64 "\tact_file=%s.actf32.bin\n",
                farms[a].arm, farms[a].cls, farms[a].kmode, farms[a].K,
                b_staged_bytes(farms[a].cls, farms[a].K), farms[a].arm);
        printf("SC3ACTBFROZEN arm=%s src=%s_pos%d.f32bin bytes=%" PRIu64 " sha256=%s staged_bytes=%" PRIu64 "\n",
               farms[a].arm, farms[a].base, farms[a].pos, len, hex,
               b_staged_bytes(farms[a].cls, farms[a].K));
        narms++;
        free(raw);
    }
    fclose(pf);
    printf("SC3ACTBPLAN_OK outdir=%s s_bytes=%" PRIu64 " arms=%d\n", outdir, L.total, narms);
    fflush(stdout);
    return 0;
}

/* ---------------- stage subcommand ---------------- */
static int do_stage(const char *file, uint64_t K, uint32_t cls, const char *out, int gmode) {
    float *act = NULL;
    int rc = read_act_exact(file, K, &act);
    if (rc) return rc;
    uint8_t *st = NULL; uint64_t slen = 0;
    if (gmode) {
        uint32_t gcls = (cls == 6 || cls == 7) ? 0 : cls; /* 6->G cls0 same stride */
        rc = stage_act_g(act, K, gcls, &st, &slen);
    } else {
        int8_t *qa = malloc((size_t)K);
        if (!qa) { free(act); return fail2("stage", "oom"); }
        rc = stage_act_b(act, K, cls, &st, &slen, qa);
        free(qa);
    }
    if (rc) { free(act); return rc; }
    if (write_file_excl(out, st, slen) != 0) {
        printf("SC3ACTBSTAGE_FAIL out=%s reason=write_or_exists\n", out);
        free(act); free(st); return 2;
    }
    printf("SC3ACTBSTAGE file=%s K=%" PRIu64 " cls=%u g=%d out=%s staged_bytes=%" PRIu64 "\n",
           file, K, cls, gmode, out, slen);
    free(act); free(st);
    return 0;
}

/* ---------------- verify ---------------- */
typedef struct { char arm[16], act_file[64]; uint32_t cls, kmode; uint64_t K, staged_bytes; } vararm_t;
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
static int do_verify(const char *plan_tsv, const char *refs, const char *dumps, const char *only_arm) {
    char *text = read_all(plan_tsv, NULL);
    if (!text) return fail2("verify_plan_read", plan_tsv);
    vararm_t arms[32]; int n = 0;
    char *save = NULL;
    char *line = strtok_r(text, "\n", &save);
    while (line) {
        char *sv = NULL; char *fields[16]; int nf = 0;
        char *tok = strtok_r(line, "\t\r\n", &sv);
        while (tok && nf < 16) { fields[nf++] = tok; tok = strtok_r(NULL, "\t\r\n", &sv); }
        if (nf >= 1 && !strcmp(fields[0], "#ARM") && n < 32) {
            vararm_t *pa = &arms[n]; memset(pa, 0, sizeof *pa);
            for (int i = 1; i < nf; i++) {
                uint64_t v;
                if (!kv_str(fields[i], "arm", pa->arm, sizeof pa->arm)) {}
                else if (!kv_str(fields[i], "act_file", pa->act_file, sizeof pa->act_file)) {}
                else if (!kv_u64(fields[i], "cls", &v)) pa->cls = (uint32_t)v;
                else if (!kv_u64(fields[i], "kernel_mode", &v)) pa->kmode = (uint32_t)v;
                else if (!kv_u64(fields[i], "K", &v)) pa->K = v;
                else if (!kv_u64(fields[i], "staged_bytes", &v)) pa->staged_bytes = v;
            }
            n++;
        }
        line = strtok_r(NULL, "\n", &save);
    }
    free(text);
    int any_fail = 0, checked = 0;
    for (int i = 0; i < n; i++) {
        vararm_t *pa = &arms[i];
        if (only_arm && strcmp(only_arm, pa->arm)) continue;
        checked++;
        char path[1400];
        snprintf(path, sizeof path, "%s/%s", refs, pa->act_file);
        float *act = NULL;
        int rc = read_act_exact(path, pa->K, &act);
        uint64_t mismatch = UINT64_MAX; int64_t first_off = -2;
        uint64_t dump_len = 0;
        if (rc == 0) {
            int8_t *qa = malloc((size_t)pa->K);
            uint8_t *st = NULL; uint64_t slen = 0;
            rc = qa ? stage_act_b(act, pa->K, pa->cls, &st, &slen, qa) : fail2("verify", "oom");
            free(qa);
            if (rc == 0) {
                if (snprintf(path, sizeof path, "%s/%s.act.bin", dumps, pa->arm) >= (int)sizeof path) {
                    printf("SC3ACTBVERIFY arm=%s missing_dump=path_trunc pass=0\n", pa->arm);
                    any_fail = 1; free(act); free(st); continue;
                }
                uint8_t *dump = read_file(path, &dump_len);
                if (!dump) {
                    printf("SC3ACTBVERIFY arm=%s missing_dump=%s pass=0\n", pa->arm, path);
                    any_fail = 1; free(act); free(st); continue;
                }
                uint64_t cmpn = slen < dump_len ? slen : dump_len;
                mismatch = 0; first_off = -1;
                for (uint64_t x = 0; x < cmpn; x++) {
                    if (dump[x] != st[x]) { mismatch++; if (first_off < 0) first_off = (int64_t)x; }
                }
                if (dump_len != slen) mismatch += (dump_len > slen ? dump_len - slen : slen - dump_len);
                free(dump);
            }
            free(st);
        }
        free(act);
        int pass = (rc == 0 && mismatch == 0 && dump_len == pa->staged_bytes);
        printf("SC3ACTBVERIFY arm=%s cls=%u kernel_mode=%u K=%" PRIu64 " staged_bytes=%" PRIu64
               " dump_bytes=%" PRIu64 " byte_mismatch=%" PRIu64 " first_off=%" PRId64 " pass=%d\n",
               pa->arm, pa->cls, pa->kmode, pa->K, pa->staged_bytes, dump_len,
               mismatch == UINT64_MAX ? ~(uint64_t)0 : mismatch, first_off, pass);
        fflush(stdout);
        if (!pass) any_fail = 1;
    }
    printf("SC3ACTBVERIFYSUM checked=%d any_fail=%d\n", checked, any_fail);
    if (checked == 0) return fail2("verify_no_arms", only_arm ? only_arm : "?");
    return any_fail ? 1 : 0;
}

/* ---------------- witness-plan + decode (M1F1) ----------------
 * Fingerprint A/B writers per pair (W6 cls6 K2048, W7 cls7 K6144,
 * W8 cls8 K2048). cls6/7: per-(writer,kt) integer pattern, staged
 * A!=B asserted per kt. cls8: shared-amax design (adjust sec C):
 * lane 3 of every kt := -100 both writers; other lanes
 * v=((lane*13+kt*29+block*7)%81)-40+(B?7:0), |v|<=47<100, so any
 * per-kt splice keeps first-max (kt0 lane3,-100), identical da, and
 * decodes per-kt (G8-1..G8-4 asserted host-side). A-arm golden
 * staged bytes emitted to golden/<arm>.staged.bin. */
typedef struct { const char *pair; const char *armA; const char *armB; uint32_t cls; uint32_t kmode; uint64_t K; } wparm_t;
static const wparm_t WPARMS[3] = {
    { "W6", "W6A", "W6B", 6, 734, 2048 },
    { "W7", "W7A", "W7B", 7, 735, 6144 },
    { "W8", "W8A", "W8B", 8, 736, 2048 },
};
static void witness_fill(const wparm_t *wp, int writerB, float *act) {
    uint64_t K = wp->K;
    if (wp->cls == 8) {
        for (uint64_t lane = 0; lane < K; lane++) {
            uint64_t kt = lane / 32, block = lane / 256;
            int v = (int)(((lane * 13ull + kt * 29ull + block * 7ull) % 81ull)) - 40 + (writerB ? 7 : 0);
            act[lane] = (float)v;
        }
        for (uint64_t kt = 0; kt < K / 32; kt++) act[kt * 32 + 3] = -100.0f; /* marker last */
    } else {
        for (uint64_t lane = 0; lane < K; lane++) {
            uint64_t kt = lane / 32; uint32_t l = (uint32_t)(lane % 32);
            uint32_t r = (uint32_t)((kt * 31ull + (uint64_t)l * 17ull + (writerB ? 13ull : 0ull)) % 97ull);
            act[lane] = (float)((int)r - 48);
        }
    }
}
static int witness8_block_ok(const float *A, const float *B, uint64_t block,
                             const uint8_t *stA, const uint8_t *stB) {
    /* G8-1 signed first-max identical (idx3,-100); G8-2 non-marker
     * abs-bits < marker abs-bits both writers. */
    const float *acts[2] = { A, B };
    uint32_t marker_bits = bits_of_f32(-100.0f) & 0x7fffffffu;
    for (int w = 0; w < 2; w++) {
        const float *xp = acts[w] + block * 256;
        uint32_t best_bits = 0; int best_idx = 0;
        for (int j = 0; j < 256; j++) {
            uint32_t ab = bits_of_f32(xp[j]) & 0x7fffffffu;
            if (ab > best_bits) { best_bits = ab; best_idx = j; }
        }
        if (best_idx != 3 || bits_of_f32(xp[best_idx]) != bits_of_f32(-100.0f)) return 0;
        for (int j = 0; j < 256; j++) {
            if ((j % 32) == 3) continue;
            if ((bits_of_f32(xp[j]) & 0x7fffffffu) >= marker_bits) return 0;
        }
    }
    /* G8-3 staged da full 128-byte splat bits A == B across all 8 kt
     * of the block (not just the first 4-byte word). */
    for (uint64_t kt = 0; kt < 8; kt++) {
        uint64_t gkt = block * 8 + kt;
        if (memcmp(stA + gkt * 1152 + 1024, stB + gkt * 1152 + 1024, 128) != 0) return 0;
    }
    /* G8-4 per-kt qa slice (first 1024 B of stride) A != B. */
    for (uint64_t kt = 0; kt < 8; kt++) {
        uint64_t gkt = block * 8 + kt;
        if (memcmp(stA + gkt * 1152, stB + gkt * 1152, 1024) == 0) return 0;
    }
    return 1;
}
static int do_witness_plan(const char *outdir) {
    struct stat ost;
    if (stat(outdir, &ost) == 0) return fail2("witness_outdir_exists", outdir);
    slayout_t L = make_slayout();
    if (mkdir(outdir, 0755) != 0) return fail2("witness_mkdir", outdir);
    char refsdir[1024], golddir[1024], planpath[1024];
    snprintf(refsdir, sizeof refsdir, "%s/refs", outdir);
    snprintf(golddir, sizeof golddir, "%s/golden", outdir);
    snprintf(planpath, sizeof planpath, "%s/plan.tsv", outdir);
    if (mkdir(refsdir, 0755) != 0 || mkdir(golddir, 0755) != 0) return fail2("witness_mkdir_sub", outdir);
    FILE *pf = fopen(planpath, "wb");
    if (!pf) return fail2("witness_plan_open", planpath);
    fprintf(pf, "#SC3ACTBPLAN\tstage_bytes_max=%" PRIu64 "\tstage_alloc_bytes=%" PRIu64 "\n",
            (uint64_t)ACTB_STAGE_BYTES_MAX, (uint64_t)ACTB_STAGE_ALLOC);
    fprintf(pf, "#S_LAYOUT\tstats_off=%" PRIu64 "\tact_off=%" PRIu64 "\tstage_off=%" PRIu64
                "\tstage_alloc_bytes=%" PRIu64 "\tresid_off=%" PRIu64 "\tzero_off=%" PRIu64
                "\tout_off=%" PRIu64 "\ttotal_bytes=%" PRIu64 "\n",
            L.off_stats, L.off_act, L.off_stage, (uint64_t)ACTB_STAGE_ALLOC,
            L.off_resid, L.off_zero, L.off_out, L.total);
    int narms = 0;
    for (int p = 0; p < 3; p++) {
        const wparm_t *wp = &WPARMS[p];
        float *actA = malloc((size_t)wp->K * 4), *actB = malloc((size_t)wp->K * 4);
        int8_t *qaA = malloc((size_t)wp->K), *qaB = malloc((size_t)wp->K);
        if (!actA || !actB || !qaA || !qaB) { fclose(pf); return fail2("witness_oom", wp->pair); }
        witness_fill(wp, 0, actA);
        witness_fill(wp, 1, actB);
        uint8_t *stA = NULL, *stB = NULL; uint64_t lenA = 0, lenB = 0;
        int rc = stage_act_b(actA, wp->K, wp->cls, &stA, &lenA, qaA);
        if (rc == 0) rc = stage_act_b(actB, wp->K, wp->cls, &stB, &lenB, qaB);
        if (rc != 0) { fclose(pf); return fail2("witness_stage", wp->pair); }
        uint64_t stride = b_stride(wp->cls);
        if (wp->cls == 8) {
            for (uint64_t b = 0; b < wp->K / 256; b++) {
                int ok = witness8_block_ok(actA, actB, b, stA, stB);
                printf("SC3ACTBWITNESS8 block=%" PRIu64 " ok=%d\n", b, ok ? 1 : 0);
                fflush(stdout);
                if (!ok) { fclose(pf); return fail2("witness_g8", wp->pair); }
            }
        } else {
            int uniq = 1;
            for (uint64_t kt = 0; kt < wp->K / 32; kt++)
                if (memcmp(stA + kt * stride, stB + kt * stride, (size_t)stride) == 0) uniq = 0;
            printf("SC3ACTBWITNESSARM arm=%s uniq_ok=%d\n", wp->armB, uniq);
            fflush(stdout);
            if (!uniq) { fclose(pf); return fail2("witness_uniq", wp->pair); }
        }
        const char *arms[2] = { wp->armA, wp->armB };
        float *acts[2] = { actA, actB };
        for (int w = 0; w < 2; w++) {
            char path[1200];
            snprintf(path, sizeof path, "%s/%s.actf32.bin", refsdir, arms[w]);
            if (write_file_excl(path, acts[w], wp->K * 4) != 0) { fclose(pf); return fail2("witness_write_ref", path); }
            fprintf(pf, "#ARM\tarm=%s\tcls=%u\tkernel_mode=%u\tK=%" PRIu64 "\tstaged_bytes=%" PRIu64 "\tact_file=%s.actf32.bin\n",
                    arms[w], wp->cls, wp->kmode, wp->K, b_staged_bytes(wp->cls, wp->K), arms[w]);
            narms++;
        }
        char gpath[1200];
        snprintf(gpath, sizeof gpath, "%s/%s.staged.bin", golddir, wp->armA);
        if (write_file_excl(gpath, stA, lenA) != 0) { fclose(pf); return fail2("witness_write_golden", gpath); }
        printf("SC3ACTBWITNESSGOLDEN arm=%s staged_bytes=%" PRIu64 " path=%s\n", wp->armA, lenA, gpath);
        fflush(stdout);
        free(actA); free(actB); free(qaA); free(qaB); free(stA); free(stB);
    }
    fclose(pf);
    printf("SC3ACTBWITNESSPLAN_OK outdir=%s arms=%d\n", outdir, narms);
    fflush(stdout);
    return narms == 6 ? 0 : fail2("witness_arm_count", outdir);
}
static int do_decode(const char *plan_tsv, const char *refs, const char *dumps) {
    char *text = read_all(plan_tsv, NULL);
    if (!text) return fail2("decode_plan_read", plan_tsv);
    vararm_t arms[32]; int n = 0;
    char *save = NULL;
    char *line = strtok_r(text, "\n", &save);
    while (line) {
        char *sv = NULL; char *fields[16]; int nf = 0;
        char *tok = strtok_r(line, "\t\r\n", &sv);
        while (tok && nf < 16) { fields[nf++] = tok; tok = strtok_r(NULL, "\t\r\n", &sv); }
        if (nf >= 1 && !strcmp(fields[0], "#ARM") && n < 32) {
            vararm_t *pa = &arms[n]; memset(pa, 0, sizeof *pa);
            for (int i = 1; i < nf; i++) {
                uint64_t v;
                if (!kv_str(fields[i], "arm", pa->arm, sizeof pa->arm)) {}
                else if (!kv_str(fields[i], "act_file", pa->act_file, sizeof pa->act_file)) {}
                else if (!kv_u64(fields[i], "cls", &v)) pa->cls = (uint32_t)v;
                else if (!kv_u64(fields[i], "kernel_mode", &v)) pa->kmode = (uint32_t)v;
                else if (!kv_u64(fields[i], "K", &v)) pa->K = v;
                else if (!kv_u64(fields[i], "staged_bytes", &v)) pa->staged_bytes = v;
            }
            n++;
        }
        line = strtok_r(NULL, "\n", &save);
    }
    free(text);
    int rc_all = 0;
    for (int p = 0; p < 3; p++) {
        const wparm_t *wp = &WPARMS[p];
        const vararm_t *paA = NULL, *paB = NULL;
        for (int i = 0; i < n; i++) {
            if (!strcmp(arms[i].arm, wp->armA)) paA = &arms[i];
            if (!strcmp(arms[i].arm, wp->armB)) paB = &arms[i];
        }
        if (!paA || !paB) { printf("SC3ACTBDECODE_FAIL pair=%s reason=arm_missing\n", wp->pair); return 2; }
        uint8_t *stA = NULL, *stB = NULL; uint64_t lenA = 0, lenB = 0;
        int8_t *qa = malloc((size_t)wp->K);
        float *act = NULL; char path[1400];
        snprintf(path, sizeof path, "%s/%s", refs, paA->act_file);
        int rc = read_act_exact(path, wp->K, &act);
        if (rc == 0) rc = stage_act_b(act, wp->K, wp->cls, &stA, &lenA, qa);
        free(act); act = NULL;
        if (rc == 0) { snprintf(path, sizeof path, "%s/%s", refs, paB->act_file); rc = read_act_exact(path, wp->K, &act); }
        if (rc == 0) rc = stage_act_b(act, wp->K, wp->cls, &stB, &lenB, qa);
        free(act); free(qa);
        if (rc != 0) { printf("SC3ACTBDECODE_FAIL pair=%s reason=stage\n", wp->pair); free(stA); free(stB); return 2; }
        uint64_t dlenA = 0, dlenB = 0;
        snprintf(path, sizeof path, "%s/%s.act.bin", dumps, wp->armA);
        uint8_t *dumpA = read_file(path, &dlenA);
        snprintf(path, sizeof path, "%s/%s.act.bin", dumps, wp->armB);
        uint8_t *dumpB = read_file(path, &dlenB);
        if (!dumpA || !dumpB || dlenA != lenA || dlenB != lenB) {
            printf("SC3ACTBDECODE_FAIL pair=%s reason=dump_missing_or_size\n", wp->pair);
            free(dumpA); free(dumpB); free(stA); free(stB); return 2;
        }
        int prime_ok = (memcmp(dumpA, stA, (size_t)lenA) == 0);
        printf("SC3ACTBDECODEPRIME arm=%s ok=%d\n", wp->armA, prime_ok ? 1 : 0);
        uint64_t nkt = wp->K / 32, ma = 0, mb = 0, mo = 0;
        uint64_t stride = b_stride(wp->cls);
        if (wp->cls == 8) {
            for (uint64_t b = 0; b < wp->K / 256; b++) {
                uint8_t shared[128];
                memcpy(shared, stA + (b * 8) * stride + 1024, 128);
                int da_ok = 1;
                /* full 128-byte da splat (32 copies of the block's da
                 * word) must be identical in staged A, staged B and
                 * all 8 kt of the dump; a single mismatched byte in
                 * the splat counts the whole block as match_other. */
                for (uint64_t kt = 0; kt < 8; kt++) {
                    uint64_t gkt = b * 8 + kt;
                    if (memcmp(stA + gkt * stride + 1024, shared, 128) != 0) da_ok = 0;
                    if (memcmp(stB + gkt * stride + 1024, shared, 128) != 0) da_ok = 0;
                    if (memcmp(dumpB + gkt * stride + 1024, shared, 128) != 0) da_ok = 0;
                }
                if (!da_ok) { mo += 8; continue; }
                for (uint64_t kt = 0; kt < 8; kt++) {
                    uint64_t gkt = b * 8 + kt;
                    const uint8_t *dq = dumpB + gkt * stride;
                    if (memcmp(dq, stA + gkt * stride, 1024) == 0) ma++;
                    else if (memcmp(dq, stB + gkt * stride, 1024) == 0) mb++;
                    else mo++;
                }
            }
        } else {
            for (uint64_t kt = 0; kt < nkt; kt++) {
                const uint8_t *db = dumpB + kt * stride;
                if (memcmp(db, stA + kt * stride, (size_t)stride) == 0) ma++;
                else if (memcmp(db, stB + kt * stride, (size_t)stride) == 0) mb++;
                else mo++;
            }
        }
        printf("SC3ACTBDECODE arm=%s nkt=%" PRIu64 " match_a=%" PRIu64 " match_b=%" PRIu64 " match_other=%" PRIu64 "\n",
               wp->armB, nkt, ma, mb, mo);
        fflush(stdout);
        free(dumpA); free(dumpB); free(stA); free(stB);
    }
    return rc_all;
}

/* ---------------- check-act ---------------- */
static int do_check_act(const char *file, uint64_t K) {
    float *act = NULL;
    int rc = read_act_exact(file, K, &act);
    if (rc) return rc;
    rc = check_act_values_b(act, K, "check_act");
    free(act);
    if (rc) return rc;
    printf("SC3ACTBACTOK file=%s K=%" PRIu64 "\n", file, K);
    return 0;
}


/* ================= S-C3 ACTB M2 bench-plan / bench-verify (additive) ================= */
/* Compact FIPS 180-4 SHA-256 (self-contained, no OpenSSL dep). */
typedef struct { uint32_t h[8]; uint64_t bitlen; uint8_t buf[64]; size_t buflen; } sha256_ctx_t;
static const uint32_t SHA256_K[64] = {
    0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
    0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
    0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
    0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
    0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
    0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
    0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
    0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
};
static inline uint32_t sha_rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }
static void sha256_init(sha256_ctx_t *c) {
    c->h[0]=0x6a09e667u; c->h[1]=0xbb67ae85u; c->h[2]=0x3c6ef372u; c->h[3]=0xa54ff53au;
    c->h[4]=0x510e527fu; c->h[5]=0x9b05688cu; c->h[6]=0x1f83d9abu; c->h[7]=0x5be0cd19u;
    c->bitlen = 0; c->buflen = 0;
}
static void sha256_transform(sha256_ctx_t *c, const uint8_t *m) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++)
        w[i] = ((uint32_t)m[i*4]<<24)|((uint32_t)m[i*4+1]<<16)|((uint32_t)m[i*4+2]<<8)|(uint32_t)m[i*4+3];
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = sha_rotr(w[i-15],7)^sha_rotr(w[i-15],18)^(w[i-15]>>3);
        uint32_t s1 = sha_rotr(w[i-2],17)^sha_rotr(w[i-2],19)^(w[i-2]>>10);
        w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    uint32_t a=c->h[0],b=c->h[1],cc=c->h[2],d=c->h[3],e=c->h[4],f=c->h[5],g=c->h[6],hh=c->h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = sha_rotr(e,6)^sha_rotr(e,11)^sha_rotr(e,25);
        uint32_t ch = (e&f)^((~e)&g);
        uint32_t t1 = hh + S1 + ch + SHA256_K[i] + w[i];
        uint32_t S0 = sha_rotr(a,2)^sha_rotr(a,13)^sha_rotr(a,22);
        uint32_t maj = (a&b)^(a&cc)^(b&cc);
        uint32_t t2 = S0 + maj;
        hh=g; g=f; f=e; e=d+t1; d=cc; cc=b; b=a; a=t1+t2;
    }
    c->h[0]+=a; c->h[1]+=b; c->h[2]+=cc; c->h[3]+=d; c->h[4]+=e; c->h[5]+=f; c->h[6]+=g; c->h[7]+=hh;
}
static void sha256_update(sha256_ctx_t *c, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    c->bitlen += (uint64_t)len * 8ull;
    while (len > 0) {
        size_t take = 64 - c->buflen;
        if (take > len) take = len;
        memcpy(c->buf + c->buflen, p, take);
        c->buflen += take; p += take; len -= take;
        if (c->buflen == 64) { sha256_transform(c, c->buf); c->buflen = 0; }
    }
}
static void sha256_final_hex(sha256_ctx_t *c, char out[65]) {
    uint64_t bl = c->bitlen;
    c->buf[c->buflen++] = 0x80;
    if (c->buflen > 56) {
        while (c->buflen < 64) c->buf[c->buflen++] = 0;
        sha256_transform(c, c->buf); c->buflen = 0;
    }
    while (c->buflen < 56) c->buf[c->buflen++] = 0;
    for (int i = 7; i >= 0; i--) c->buf[c->buflen++] = (uint8_t)((bl >> (i * 8)) & 0xffu);
    sha256_transform(c, c->buf);
    for (int i = 0; i < 8; i++) snprintf(out + i * 8, 9, "%08x", c->h[i]);
    out[64] = 0;
}
static void sha256_bytes_hex(const void *data, size_t len, char out[65]) {
    sha256_ctx_t c; sha256_init(&c); sha256_update(&c, data, len); sha256_final_hex(&c, out);
}

/* ---- F-736 probe-rows.bin pins (actbgemv-head.md §2, E1-E7) ---- */
#define PROBE_ROWS_SIZE 2430976ull
#define PROBE_ROW_BYTES 607744ull
#define PROBE_VOCAB 151936ull
static const char *PIN_PROBE_ROWS_SHA = "cf4789e2417a23b96435ca4a8534daa307d33e3ca95f51a13a85ef31fd0f4416";
static const char *PIN_PROBE_SEG_SHA[4] = {
    "7eaed73e3a346f9c9981435048e5484aa46160689cc6e9b31ac58c43f3ac3b6e",
    "64ec495fd0013ba470c8923b73ae727d78d684158debd8f432173c35c362986f",
    "5eec6d61a0b54bd79a46fab830ef5fdb8b41e653ca70893ffee677b9d9179fd5",
    "36f908fe2b8a5a6900d54290bb05708cfde4b19007ab75cc134ac94c41dd5ad0"
};
static const uint32_t PIN_PROBE_TOKENS[4] = { 1181u, 32976u, 8592u, 1947u };
static const double PIN_PROBE_AMAX[4] = {
    25.2397060394287109375,
    19.913074493408203125,
    21.846466064453125,
    26.3520298004150390625
};

/* ---- Manifest parser (ported from sc3_join_ref.c) ---- */
typedef struct {
    char name[160], mode_pack[16], type[16];
    uint64_t R, K, pack_off, pack_bytes, tb, off_arena;
} bm_tensor_t;
static const char *bm_key(const char *o, const char *key) {
    char pat[80]; snprintf(pat, sizeof pat, "\"%s\"", key);
    const char *p = strstr(o, pat); if (!p) return NULL; p += strlen(pat);
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
    if (*p != ':') return NULL;
    p++;
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
    return p;
}
static int bm_ull(const char *o, const char *k, uint64_t *v) {
    const char *p = bm_key(o, k); if (!p) return -1;
    char *e = NULL; unsigned long long x = strtoull(p, &e, 10);
    if (e == p) return -1;
    *v = x;
    return 0;
}
static int bm_str(const char *o, const char *k, char *out, size_t cap) {
    const char *p = bm_key(o, k); if (!p || *p != '"') return -1; p++;
    size_t n = 0;
    while (*p && *p != '"') {
        char ch = *p++;
        if (ch == '\\' && *p) { char e2 = *p++; ch = (e2 == 'n') ? '\n' : (e2 == 't') ? '\t' : (e2 == 'r') ? '\r' : e2; }
        if (n + 1 >= cap) return -1;
        out[n++] = ch;
    }
    if (*p != '"') return -1;
    out[n] = 0;
    return 0;
}
static int bm_parse_manifest(const char *path, bm_tensor_t **out, int *nout) {
    size_t len = 0; char *text = read_all(path, &len);
    if (!text) return fail2("manifest_read", path);
    const char *p = bm_key(text, "tensors");
    if (!p || *p != '[') { free(text); return fail2("manifest_tensors", path); }
    p++;
    bm_tensor_t *arr = NULL; int n = 0, cap = 0;
    while (*p) {
        while (*p && *p != '{' && *p != ']') p++;
        if (!*p || *p == ']') break;
        const char *start = p; int depth = 0, instr = 0, esc = 0;
        while (*p) {
            char ch = *p;
            if (instr) { if (esc) esc = 0; else if (ch == '\\') esc = 1; else if (ch == '"') instr = 0; }
            else if (ch == '"') instr = 1;
            else if (ch == '{') depth++;
            else if (ch == '}') { depth--; if (!depth) { p++; break; } }
            p++;
        }
        if (depth) { free(text); free(arr); return fail2("manifest_obj", "unbalanced"); }
        size_t olen = (size_t)(p - start);
        char *obj = malloc(olen + 1); memcpy(obj, start, olen); obj[olen] = 0;
        if (n == cap) { cap = cap ? cap * 2 : 64; arr = realloc(arr, (size_t)cap * sizeof *arr); }
        bm_tensor_t *t = &arr[n]; memset(t, 0, sizeof *t);
        int bad = 0;
        bad |= bm_str(obj, "name", t->name, sizeof t->name);
        bad |= bm_str(obj, "mode_pack", t->mode_pack, sizeof t->mode_pack);
        bad |= bm_str(obj, "type", t->type, sizeof t->type);
        bad |= bm_ull(obj, "R", &t->R);
        bad |= bm_ull(obj, "K", &t->K);
        bad |= bm_ull(obj, "pack_offset", &t->pack_off);
        bad |= bm_ull(obj, "pack_nbytes", &t->pack_bytes);
        bad |= bm_ull(obj, "tb", &t->tb);
        bad |= bm_ull(obj, "off_in_arena_1gib", &t->off_arena);
        free(obj);
        if (bad) { char nm[160]; snprintf(nm, sizeof nm, "%s", t->name[0] ? t->name : "?"); free(text); free(arr); return fail2("manifest_fields", nm); }
        n++;
    }
    free(text); *out = arr; *nout = n; return 0;
}
static const bm_tensor_t *bm_find(const bm_tensor_t *ts, int n, const char *name) {
    for (int i = 0; i < n; i++) if (!strcmp(ts[i].name, name)) return &ts[i];
    return NULL;
}

/* ---- Verbatim join LCG + gen_act / gen_resid ---- */
typedef struct { uint32_t s; } blcg_t;
static float blcg01(blcg_t *g) {
    g->s = g->s * 1664525u + 1013904223u;
    return (float)((g->s >> 8) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}
static void b_gen_act(uint32_t arm_no, uint64_t K, float *act) {
    blcg_t g; g.s = 0x1234567u ^ (arm_no * 0x9E3779B9u) ^ (uint32_t)K;
    for (uint64_t i = 0; i < K; i++) act[i] = (blcg01(&g) + blcg01(&g) - 1.0f) * 1.5f;
    float mx = 0; for (uint64_t i = 0; i < K; i++) { float a = fabsf(act[i]); if (a > mx) mx = a; }
    act[0] = mx; act[K - 1] = -mx;
}
static void b_gen_resid(uint32_t arm_no, uint64_t R, float *resid) {
    blcg_t g; g.s = 0x77AA55u ^ (arm_no * 0x85EBCA6Bu) ^ (uint32_t)(R * 31ull);
    for (uint64_t i = 0; i < R; i++) resid[i] = (blcg01(&g) + blcg01(&g) - 1.0f) * 2.0f;
    resid[0] = 2.0f;
}

/* ---- B/G sizing + VTCM need ---- */
static uint64_t b_tb_for_mode(uint32_t mode) {
    if (mode == 628 || mode == 734) return 576ull;
    if (mode == 731 || mode == 735) return 768ull;
    if (mode == 670 || mode == 736) return 896ull;
    return 0ull;
}
static uint64_t b_act_per_kt(uint32_t mode) {
    if (mode == 734 || mode == 736 || mode == 731) return 1152ull;
    if (mode == 735) return 1280ull;
    return 1024ull;
}
static uint64_t b_vtcm_need(uint32_t mode, uint64_t R, uint64_t K) {
    uint64_t nb = K / 256ull;
    uint64_t tb = b_tb_for_mode(mode);
    uint64_t strip = nb * 8ull * tb;
    uint64_t stride = ((strip + 32767ull) / 32768ull) * 32768ull;
    uint64_t wb = 2ull * stride;
    uint64_t rows_per = R / 8ull;
    uint64_t act_off = 8ull * wb;
    uint64_t act_bytes = (K / 32ull) * b_act_per_kt(mode);
    uint64_t scr_base = align128(act_off + act_bytes);
    uint64_t scr_bytes = align128(1024ull + 4ull * rows_per);
    return scr_base + 8ull * scr_bytes + 4096ull;
}

/* ---- Grouped-G and Grouped-B f64 ref row from HOST STAGED BYTES ---- */
static void bm_ref_row_from_staged(const uint8_t *pack_slice, uint32_t mode, uint64_t R, uint64_t K,
                                   uint64_t row, const uint8_t *staged, double asc_g,
                                   double resid_v, double *out_ref) {
    uint64_t rows_per = R / 8ull, ntiles = (rows_per + 31ull) / 32ull, nkt = K / 32ull;
    uint64_t t = row / rows_per, rem = row % rows_per, ti = rem / 32ull;
    uint32_t j = (uint32_t)(rem % 32ull);
    uint64_t stride = b_act_per_kt(mode);
    double gsum = 0.0;
    if (mode == 628 || mode == 734) {
        uint64_t group_off = ((t * ntiles + ti) * nkt) * 576ull;
        const uint8_t *tilew_base = pack_slice + group_off;
        const uint8_t *sc_base = pack_slice + group_off + nkt * 512ull;
        for (uint64_t kt = 0; kt < nkt; kt++) {
            const uint8_t *tilew = tilew_base + kt * 512ull;
            const uint8_t *scb = sc_base + (kt / 2) * 128ull;
            double dw = (double)fp16_to_f32(rd16(scb + 2 * (2 * j + (int)(kt & 1))));
            int64_t dot = 0;
            for (int i = 0; i < 4; i++) for (int jj = 0; jj < 4; jj++) {
                uint8_t byte = tilew[128 * i + 4 * j + jj];
                int plo = 8 * i + jj;
                dot += (int64_t)((byte & 15) - 8) * qa_at(staged, stride, (uint32_t)kt, plo);
                dot += (int64_t)((byte >> 4) - 8) * qa_at(staged, stride, (uint32_t)kt, plo + 4);
            }
            if (mode == 734) {
                double da = (double)side_at(staged, stride, (uint32_t)kt, 1024);
                gsum += (dw * da) * (double)dot;
            } else {
                gsum += dw * (double)dot;
            }
        }
        *out_ref = (mode == 734) ? gsum : (asc_g * gsum);
    } else if (mode == 731 || mode == 735) {
        for (uint64_t kt = 0; kt < nkt; kt++) {
            const uint8_t *tile = pack_slice + (((t * ntiles + ti) * nkt + kt) * 768ull);
            double dv = (double)f32_of_bits(rd32b(tile + 512 + (uint64_t)j * 4));
            double coef = (double)f32_of_bits(rd32b(tile + 640 + (uint64_t)j * 4));
            int64_t dot = 0;
            for (int i = 0; i < 4; i++) for (int jj = 0; jj < 4; jj++) {
                uint8_t byte = tile[128 * i + 4 * j + jj];
                int plo = 8 * i + jj;
                dot += (int64_t)(byte & 15) * qa_at(staged, stride, (uint32_t)kt, plo);
                dot += (int64_t)(byte >> 4) * qa_at(staged, stride, (uint32_t)kt, plo + 4);
            }
            if (mode == 735) {
                double da = (double)side_at(staged, stride, (uint32_t)kt, 1024);
                double sa = (double)side_at(staged, stride, (uint32_t)kt, 1152);
                gsum += dv * (da * (double)dot) + coef * sa;
            } else {
                int32_t asum = (int32_t)rd32b(staged + kt * stride + 1024);
                gsum += dv * (double)dot + coef * (double)asum;
            }
        }
        *out_ref = (mode == 735) ? (resid_v + gsum) : (resid_v + asc_g * gsum);
    } else { /* 670 || 736 */
        for (uint64_t kt = 0; kt < nkt; kt++) {
            const uint8_t *tile = pack_slice + (((t * ntiles + ti) * nkt + kt) * 896ull);
            double dv0 = (double)fp16_to_f32(rd16(tile + 768 + (uint64_t)j * 2));
            double dv1 = (double)fp16_to_f32(rd16(tile + 768 + 64ull + (uint64_t)j * 2));
            double acc = 0.0;
            for (int lk = 0; lk < 32; lk++) {
                int g = lk >> 2, pos = (int)(j * 4 + (uint32_t)(lk & 3));
                int lo = (tile[(g >> 1) * 128 + pos] >> ((g & 1) * 4)) & 15;
                int hi = (tile[512 + (g >> 2) * 128 + pos] >> ((g & 3) * 2)) & 3;
                int qp = (lo | (hi << 4)) - 32;
                double dv = lk >= 16 ? dv1 : dv0;
                acc += dv * (double)qp * (double)qa_at(staged, stride, (uint32_t)kt, lk);
            }
            if (mode == 736) {
                double da = (double)side_at(staged, stride, (uint32_t)kt, 1024);
                gsum += da * acc;
            } else {
                gsum += acc;
            }
        }
        *out_ref = (mode == 736) ? gsum : (asc_g * gsum);
    }
}

/* ---- Bench arm table (27 invokes, fixed list) ---- */
typedef struct {
    const char *arm, *aclass, *tensor;
    uint32_t mode, cls, seed;
    int is_frozen, pos;
    const char *in_base, *resid_base, *cpu_base;
} bspec_t;
static const bspec_t BSPECS[27] = {
    { "S-G1", "synth", "blk.0.attn_q.weight",   628, 1, 1, 0, -1, NULL, NULL, NULL },
    { "S-B1", "synth", "blk.0.attn_q.weight",   734, 6, 1, 0, -1, NULL, NULL, NULL },
    { "S-G2", "synth", "blk.0.ffn_down.weight", 731, 0, 3, 0, -1, NULL, NULL, NULL },
    { "S-B3", "synth", "blk.0.ffn_down.weight", 735, 7, 3, 0, -1, NULL, NULL, NULL },
    { "S-B2", "synth", "blk.0.ffn_gate.weight", 734, 6, 8, 0, -1, NULL, NULL, NULL },
    { "S-B4", "synth", "blk.1.ffn_down.weight", 735, 7, 5, 0, -1, NULL, NULL, NULL },
    { "S-B5", "synth", "blk.2.ffn_down.weight", 735, 7, 6, 0, -1, NULL, NULL, NULL },
    { "S-G3", "synth", "token_embd.weight",     670, 1, 7, 0, -1, NULL, NULL, NULL },
    { "S-B6", "synth", "token_embd.weight",     736, 8, 7, 0, -1, NULL, NULL, NULL },
    { "F-734-p0", "frozen", "blk.0.ffn_gate.weight", 734, 6, 0, 1, 0, "ffn_norm", NULL, "ffn_gate" },
    { "F-734-p1", "frozen", "blk.0.ffn_gate.weight", 734, 6, 0, 1, 1, "ffn_norm", NULL, "ffn_gate" },
    { "F-734-p2", "frozen", "blk.0.ffn_gate.weight", 734, 6, 0, 1, 2, "ffn_norm", NULL, "ffn_gate" },
    { "F-734-p3", "frozen", "blk.0.ffn_gate.weight", 734, 6, 0, 1, 3, "ffn_norm", NULL, "ffn_gate" },
    { "F-734-p4", "frozen", "blk.0.ffn_gate.weight", 734, 6, 0, 1, 4, "ffn_norm", NULL, "ffn_gate" },
    { "F-734-p5", "frozen", "blk.0.ffn_gate.weight", 734, 6, 0, 1, 5, "ffn_norm", NULL, "ffn_gate" },
    { "F-734-p6", "frozen", "blk.0.ffn_gate.weight", 734, 6, 0, 1, 6, "ffn_norm", NULL, "ffn_gate" },
    { "F-735-p0", "frozen", "blk.0.ffn_down.weight", 735, 7, 0, 1, 0, "ffn_swiglu", "ffn_inp", "l_out" },
    { "F-735-p1", "frozen", "blk.0.ffn_down.weight", 735, 7, 0, 1, 1, "ffn_swiglu", "ffn_inp", "l_out" },
    { "F-735-p2", "frozen", "blk.0.ffn_down.weight", 735, 7, 0, 1, 2, "ffn_swiglu", "ffn_inp", "l_out" },
    { "F-735-p3", "frozen", "blk.0.ffn_down.weight", 735, 7, 0, 1, 3, "ffn_swiglu", "ffn_inp", "l_out" },
    { "F-735-p4", "frozen", "blk.0.ffn_down.weight", 735, 7, 0, 1, 4, "ffn_swiglu", "ffn_inp", "l_out" },
    { "F-735-p5", "frozen", "blk.0.ffn_down.weight", 735, 7, 0, 1, 5, "ffn_swiglu", "ffn_inp", "l_out" },
    { "F-735-p6", "frozen", "blk.0.ffn_down.weight", 735, 7, 0, 1, 6, "ffn_swiglu", "ffn_inp", "l_out" },
    { "F-736-p3", "frozen", "token_embd.weight", 736, 8, 0, 1, 3, "result_norm", NULL, "probe_rows" },
    { "F-736-p4", "frozen", "token_embd.weight", 736, 8, 0, 1, 4, "result_norm", NULL, "probe_rows" },
    { "F-736-p5", "frozen", "token_embd.weight", 736, 8, 0, 1, 5, "result_norm", NULL, "probe_rows" },
    { "F-736-p6", "frozen", "token_embd.weight", 736, 8, 0, 1, 6, "result_norm", NULL, "probe_rows" },
};

static int do_bench_plan(const char *outdir, const char *frozen_dir, const char *manifest_path) {
    struct stat ost;
    if (stat(outdir, &ost) == 0) return fail2("bench_plan_outdir_exists", outdir);
    bm_tensor_t *ts = NULL; int nts = 0;
    if (bm_parse_manifest(manifest_path, &ts, &nts) != 0) return 2;
    slayout_t L = make_slayout();
    uint64_t gap = L.off_resid - L.off_stage;
    if (ACTB_STAGE_ALLOC != 245952ull || gap < 245952ull || ACTB_STAGE_BYTES_MAX != 245760ull) {
        free(ts); return fail2("bench_layout_assert", "stage region/gap assert failed");
    }
    if (mkdir(outdir, 0755) != 0) { free(ts); return fail2("bench_plan_mkdir", outdir); }
    char refsdir[1024], planpath[1024];
    snprintf(refsdir, sizeof refsdir, "%s/refs", outdir);
    snprintf(planpath, sizeof planpath, "%s/plan.tsv", outdir);
    if (mkdir(refsdir, 0755) != 0) { free(ts); return fail2("bench_plan_mkdir_refs", refsdir); }
    FILE *pf = fopen(planpath, "wx");
    if (!pf) { free(ts); return fail2("bench_plan_open", planpath); }
    fprintf(pf, "#S_LAYOUT\tstats_off=%" PRIu64 "\tact_off=%" PRIu64 "\tstage_off=%" PRIu64 "\tstage_alloc_bytes=%" PRIu64 "\tresid_off=%" PRIu64 "\tzero_off=%" PRIu64 "\tout_off=%" PRIu64 "\ttotal_bytes=%" PRIu64 "\n",
            L.off_stats, L.off_act, L.off_stage, (uint64_t)ACTB_STAGE_ALLOC,
            L.off_resid, L.off_zero, L.off_out, L.total);
    printf("SC3ACTBLAYOUT stage_bytes_max=%" PRIu64 " stage_alloc=%" PRIu64 " off_stage=%" PRIu64 " off_resid=%" PRIu64 " resid_stage_gap=%" PRIu64 " off_act=%" PRIu64 " off_out=%" PRIu64 " total=%" PRIu64 " ok=1\n",
           (uint64_t)ACTB_STAGE_BYTES_MAX, (uint64_t)ACTB_STAGE_ALLOC, L.off_stage, L.off_resid, gap, L.off_act, L.off_out, L.total);
    int bad = 0;
    for (int i = 0; i < 27; i++) {
        const bspec_t *sp = &BSPECS[i];
        const bm_tensor_t *t = bm_find(ts, nts, sp->tensor);
        if (!t) { fclose(pf); free(ts); return fail2("bench_plan_tensor_missing", sp->tensor); }
        uint64_t need = b_vtcm_need(sp->mode, t->R, t->K);
        uint64_t staged_bytes = (t->K / 32ull) * b_act_per_kt(sp->mode);
        uint64_t extent = align128(staged_bytes) + 8ull;
        int need_ok = (need <= 8388608ull);
        int ext_ok = (extent <= ACTB_STAGE_ALLOC);
        printf("SC3ACTBBENCHNEED arm=%s mode=%u R=%" PRIu64 " K=%" PRIu64 " staged=%" PRIu64 " vtcm_need=%" PRIu64 " granted_cap=8388608 ok=%d\n",
               sp->arm, sp->mode, t->R, t->K, staged_bytes, need, need_ok && ext_ok);
        if (!need_ok || !ext_ok) { bad = 1; continue; }
        float *act = NULL;
        char act_name[96], resid_name[96];
        snprintf(act_name, sizeof act_name, "%s.actf32.bin", sp->arm);
        resid_name[0] = 0;
        int has_resid = (sp->mode == 731 || sp->mode == 735);
        if (!sp->is_frozen) {
            act = malloc((size_t)(t->K * 4ull));
            b_gen_act(sp->seed, t->K, act);
        } else {
            char fpath[1200];
            snprintf(fpath, sizeof fpath, "%s/%s_pos%d.f32bin", frozen_dir, sp->in_base, sp->pos);
            if (read_act_exact(fpath, t->K, &act) != 0) { fclose(pf); free(ts); return fail2("bench_plan_frozen_act", fpath); }
        }
        if (check_act_values_b(act, t->K, sp->arm) != 0) { free(act); fclose(pf); free(ts); return 2; }
        char outp[1200];
        snprintf(outp, sizeof outp, "%s/%s", refsdir, act_name);
        if (write_file_excl(outp, act, t->K * 4ull) != 0) { free(act); fclose(pf); free(ts); return fail2("bench_plan_write_act", outp); }
        uint32_t asc_bits = 0;
        if (sp->cls < 6) {
            float amax = 0;
            for (uint64_t k = 0; k < t->K; k++) { float a = fabsf(act[k]); if (a > amax) amax = a; }
            float asc = amax / 127.0f;
            asc_bits = bits_of_f32(asc);
        }
        free(act);
        if (has_resid) {
            snprintf(resid_name, sizeof resid_name, "%s.resid.bin", sp->arm);
            float *res = NULL;
            if (!sp->is_frozen) {
                res = malloc((size_t)(t->R * 4ull));
                b_gen_resid(sp->seed, t->R, res);
            } else {
                char rpath[1200];
                snprintf(rpath, sizeof rpath, "%s/%s_pos%d.f32bin", frozen_dir, sp->resid_base, sp->pos);
                if (read_act_exact(rpath, t->R, &res) != 0) { fclose(pf); free(ts); return fail2("bench_plan_frozen_resid", rpath); }
            }
            snprintf(outp, sizeof outp, "%s/%s", refsdir, resid_name);
            if (write_file_excl(outp, res, t->R * 4ull) != 0) { free(res); fclose(pf); free(ts); return fail2("bench_plan_write_resid", outp); }
            free(res);
        }
        fprintf(pf, "#BARM\tarm=%s\tclass=%s\ttensor=%s\tkernel_mode=%u\tcls=%u\tblob_off=%" PRIu64 "\tR=%" PRIu64 "\tK=%" PRIu64 "\tvtcm_need=%" PRIu64 "\tstaged_bytes=%" PRIu64 "\thas_resid=%d\tasc_bits=0x%08x\tact_file=%s\tresid_file=%s\n",
                sp->arm, sp->aclass, sp->tensor, sp->mode, sp->cls, t->off_arena, t->R, t->K,
                need, staged_bytes, has_resid, asc_bits, act_name, has_resid ? resid_name : "none");
    }
    fclose(pf); free(ts);
    if (bad) return fail2("bench_plan_need_over_cap", "one or more arms exceed 8MiB VTCM or stage alloc");
    printf("SC3ACTBBENCHPLAN_OK outdir=%s arms=27\n", outdir);
    return 0;
}

static int probe_rows_validate_and_load(const char *path, uint8_t **buf_out) {
    struct stat st;
    if (stat(path, &st) != 0) {
        printf("SC3ACTBPROBEREFS refuse=E1_stat path=%s\n", path); return -1;
    }
    if ((uint64_t)st.st_size != PROBE_ROWS_SIZE) {
        printf("SC3ACTBPROBEREFS refuse=E1_size got=%lld want=%llu\n", (long long)st.st_size, (unsigned long long)PROBE_ROWS_SIZE);
        return -1;
    }
    uint64_t len = 0; uint8_t *buf = read_file(path, &len);
    if (!buf || len != PROBE_ROWS_SIZE) {
        free(buf); printf("SC3ACTBPROBEREFS refuse=E1_read\n"); return -1;
    }
    char hex[65]; sha256_bytes_hex(buf, (size_t)len, hex);
    if (strcmp(hex, PIN_PROBE_ROWS_SHA) != 0) {
        printf("SC3ACTBPROBEREFS refuse=E2_file_sha got=%s want=%s\n", hex, PIN_PROBE_ROWS_SHA);
        free(buf); return -1;
    }
    for (int j = 0; j < 4; j++) {
        const uint8_t *seg = buf + (uint64_t)j * PROBE_ROW_BYTES;
        sha256_bytes_hex(seg, (size_t)PROBE_ROW_BYTES, hex);
        if (strcmp(hex, PIN_PROBE_SEG_SHA[j]) != 0) {
            printf("SC3ACTBPROBEREFS refuse=E3_seg_sha j=%d got=%s want=%s\n", j, hex, PIN_PROBE_SEG_SHA[j]);
            free(buf); return -1;
        }
        const float *fv = (const float *)seg;
        double amax = 0.0; float best = -1e38f; uint32_t argmax = 0;
        for (uint64_t r = 0; r < PROBE_VOCAB; r++) {
            float v = fv[r];
            if (!isfinite(v)) {
                printf("SC3ACTBPROBEREFS refuse=E4_nonfinite j=%d r=%llu\n", j, (unsigned long long)r);
                free(buf); return -1;
            }
            double av = fabs((double)v);
            if (av > amax) amax = av;
            if (r == 0 || v > best) { best = v; argmax = (uint32_t)r; }
        }
        if (argmax != PIN_PROBE_TOKENS[j]) {
            printf("SC3ACTBPROBEREFS refuse=E5_argmax j=%d got=%u want=%u\n", j, argmax, PIN_PROBE_TOKENS[j]);
            free(buf); return -1;
        }
        if (amax != PIN_PROBE_AMAX[j]) {
            printf("SC3ACTBPROBEREFS refuse=E6_amax j=%d got=%.17g want=%.17g\n", j, amax, PIN_PROBE_AMAX[j]);
            free(buf); return -1;
        }
    }
    printf("SC3ACTBPROBEREFS ok=1 size=%llu sha=%s\n", (unsigned long long)len, PIN_PROBE_ROWS_SHA);
    *buf_out = buf;
    return 0;
}

static int do_bench_verify(const char *plan_tsv, const char *refs_dir, const char *dumps_dir,
                           const char *manifest_path, const char *blobs_path,
                           const char *frozen_dir, const char *probe_rows_path,
                           const char *only_arm, int swap_class_neg) {
    bm_tensor_t *ts = NULL; int nts = 0;
    if (bm_parse_manifest(manifest_path, &ts, &nts) != 0) return 2;
    int bfd = open(blobs_path, O_RDONLY);
    if (bfd < 0) { free(ts); return fail2("bverify_blobs_open", blobs_path); }
    uint8_t *probe_buf = NULL;
    int need_probe = 0;
    for (int i = 0; i < 27; i++) if (BSPECS[i].mode == 736 && BSPECS[i].is_frozen && (!only_arm || !strcmp(only_arm, BSPECS[i].arm))) need_probe = 1;
    if (need_probe) {
        if (!probe_rows_path) { close(bfd); free(ts); return fail2("bverify_probe_rows_missing", "F-736 requires --probe-rows"); }
        if (probe_rows_validate_and_load(probe_rows_path, &probe_buf) != 0) { close(bfd); free(ts); return 1; }
    }
    (void)plan_tsv;
    /* Cache loaded slices (max 5 unique tensors, token_embd ~272MiB loaded once). */
    const char *slice_names[8]; uint8_t *slice_bufs[8]; int nslices = 0;
    int all_ok = 1;
    for (int i = 0; i < 27; i++) {
        const bspec_t *sp = &BSPECS[i];
        if (only_arm && strcmp(only_arm, sp->arm) != 0) continue;
        const bm_tensor_t *t = bm_find(ts, nts, sp->tensor);
        if (!t) { all_ok = 0; continue; }
        /* Load slice if not cached */
        int si = -1;
        for (int k = 0; k < nslices; k++) if (!strcmp(slice_names[k], sp->tensor)) { si = k; break; }
        if (si < 0) {
            uint8_t *buf = malloc((size_t)t->pack_bytes);
            uint64_t got = 0;
            while (got < t->pack_bytes) {
                ssize_t r = pread(bfd, buf + got, (size_t)(t->pack_bytes - got), (off_t)(t->pack_off + got));
                if (r <= 0) { free(buf); close(bfd); free(probe_buf); free(ts); return fail2("bverify_slice_read", sp->tensor); }
                got += (uint64_t)r;
            }
            si = nslices++; slice_names[si] = sp->tensor; slice_bufs[si] = buf;
        }
        const uint8_t *pack_slice = slice_bufs[si];
        char p[1400];
        snprintf(p, sizeof p, "%s/%s.actf32.bin", refs_dir, sp->arm);
        float *act = NULL;
        if (read_act_exact(p, t->K, &act) != 0) { printf("SC3ACTBBENCHVERIFY arm=%s err=read_act pass=0\n", sp->arm); all_ok = 0; continue; }
        uint8_t *gold_st = NULL; uint64_t gold_len = 0; double asc_g = 0.0; uint32_t asc_word = 0;
        if (sp->cls >= 6) {
            int8_t *qa_tmp = malloc((size_t)t->K);
            int rc = stage_act_b(act, t->K, sp->cls, &gold_st, &gold_len, qa_tmp);
            free(qa_tmp);
            if (rc != 0) { free(act); all_ok = 0; continue; }
        } else {
            uint32_t gcls = (sp->mode == 731) ? 0u : 1u;
            if (stage_act_g(act, t->K, gcls, &gold_st, &gold_len) != 0) { free(act); all_ok = 0; continue; }
            float amax = 0; for (uint64_t k = 0; k < t->K; k++) { float a = fabsf(act[k]); if (a > amax) amax = a; }
            asc_g = (double)(amax / 127.0f);
            asc_word = bits_of_f32(amax / 127.0f);
        }
        free(act);
        /* Read staged dump */
        snprintf(p, sizeof p, "%s/%s.act.bin", dumps_dir, sp->arm);
        uint64_t dlen = 0; uint8_t *dump_st = read_file(p, &dlen);
        int64_t first_off = -1; uint64_t smis = 0;
        if (!dump_st || dlen != gold_len) {
            smis = gold_len; first_off = 0;
            if (dump_st && dlen != gold_len && swap_class_neg) {
                /* keep smis > 0 */
            }
        } else {
            for (uint64_t x = 0; x < gold_len; x++) {
                if (dump_st[x] != gold_st[x]) { if (first_off < 0) first_off = (int64_t)x; smis++; }
            }
        }
        free(dump_st);
        /* Read resid if needed */
        float *resid = NULL;
        if (sp->mode == 731 || sp->mode == 735) {
            snprintf(p, sizeof p, "%s/%s.resid.bin", refs_dir, sp->arm);
            if (read_act_exact(p, t->R, &resid) != 0) { free(gold_st); all_ok = 0; continue; }
        }
        /* Read out dump */
        snprintf(p, sizeof p, "%s/%s.out.bin", dumps_dir, sp->arm);
        uint64_t olen = 0; uint8_t *out_raw = read_file(p, &olen);
        uint64_t poison_left = 0, nonfinite = 0, guard_bad = 0;
        double maxabs = 0.0, maxref = 0.0; uint64_t worst_row = 0;
        if (!out_raw || olen != t->R * 4ull + ACTB_GUARD_BYTES) {
            guard_bad = ACTB_GUARD_BYTES;
        } else {
            for (uint64_t x = t->R * 4ull; x < t->R * 4ull + ACTB_GUARD_BYTES; x++)
                if (out_raw[x] != 0xAB) guard_bad++;
            for (uint64_t r = 0; r < t->R; r++) {
                uint32_t wb = rd32b(out_raw + r * 4ull);
                if (wb == 0xABABABABu) poison_left++;
                float got = f32_of_bits(wb);
                if (!isfinite(got)) nonfinite++;
                double ref = 0.0;
                bm_ref_row_from_staged(pack_slice, sp->mode, t->R, t->K, r, gold_st, asc_g,
                                       resid ? (double)resid[r] : 0.0, &ref);
                double ar = fabs(ref); if (ar > maxref) maxref = ar;
                double d = fabs((double)got - ref);
                if (d > maxabs) { maxabs = d; worst_row = r; }
            }
        }
        double tol = 1e-3 * maxref;
        double margin = (maxabs > 0.0) ? (tol / maxabs) : 1e30;
        int grp_pass = (smis == 0 && first_off == -1 && poison_left == 0 && nonfinite == 0
                        && guard_bad == 0 && maxabs <= tol);
        int asc_ok = (sp->cls >= 6) ? 1 : (asc_word != 0);
        printf("SC3ACTBBENCHVERIFY arm=%s class=%s mode=%u cls=%u staged_mismatch=%" PRIu64
               " first_off=%" PRId64 " staged_bytes=%" PRIu64 " maxabs=%.8g tol=%.8g margin=%.4f"
               " worst_row=%" PRIu64 " poison_left=%" PRIu64 " nonfinite=%" PRIu64
               " guard_bad=%" PRIu64 " asc_word=0x%08x asc_ok=%d pass=%d\n",
               sp->arm, sp->aclass, sp->mode, sp->cls, smis, first_off, gold_len,
               maxabs, tol, margin, worst_row, poison_left, nonfinite, guard_bad,
               asc_word, asc_ok, grp_pass);
        if (!grp_pass) all_ok = 0;
        /* Frozen CPU per-line PT gates */
        if (sp->is_frozen && out_raw && olen == t->R * 4ull + ACTB_GUARD_BYTES) {
            if (sp->mode == 734 || sp->mode == 735) {
                char cpath[1200];
                snprintf(cpath, sizeof cpath, "%s/%s_pos%d.f32bin", frozen_dir, sp->cpu_base, sp->pos);
                float *cref = NULL;
                if (read_act_exact(cpath, t->R, &cref) != 0) {
                    printf("SC3ACTBCPUPT arm=%s pos=%d ref=%s err=read pass=0\n", sp->arm, sp->pos, sp->cpu_base);
                    all_ok = 0;
                } else {
                    double cmx = 0.0, camax = 0.0;
                    for (uint64_t r = 0; r < t->R; r++) {
                        float got = f32_of_bits(rd32b(out_raw + r * 4ull));
                        double rv = (double)cref[r];
                        if (fabs(rv) > camax) camax = fabs(rv);
                        double d = fabs((double)got - rv);
                        if (d > cmx) cmx = d;
                    }
                    double pt = 1e-3 * camax;
                    double cmargin = (cmx > 0.0) ? (pt / cmx) : 1e30;
                    int cpass = (cmx <= pt);
                    printf("SC3ACTBCPUPT arm=%s pos=%d ref=%s maxabs=%.8g pt=%.8g margin=%.4f pass=%d\n",
                           sp->arm, sp->pos, sp->cpu_base, cmx, pt, cmargin, cpass);
                    if (!cpass) all_ok = 0;
                    free(cref);
                }
            } else if (sp->mode == 736) {
                int j = sp->pos - 3;
                if (j < 0 || j > 3 || !probe_buf) {
                    printf("SC3ACTBHEADPT arm=%s pos=%d refuse=E7_pairing pass=0\n", sp->arm, sp->pos);
                    all_ok = 0;
                } else {
                    const float *cref = (const float *)(probe_buf + (uint64_t)j * PROBE_ROW_BYTES);
                    double cmx = 0.0, camax = 0.0;
                    for (uint64_t r = 0; r < PROBE_VOCAB; r++) {
                        float got = f32_of_bits(rd32b(out_raw + r * 4ull));
                        double rv = (double)cref[r];
                        if (fabs(rv) > camax) camax = fabs(rv);
                        double d = fabs((double)got - rv);
                        if (d > cmx) cmx = d;
                    }
                    double pt = 1e-3 * camax;
                    double cmargin = (cmx > 0.0) ? (pt / cmx) : 1e30;
                    int cpass = (cmx <= pt);
                    printf("SC3ACTBHEADPT arm=%s pos=%d row=%d maxabs=%.8g pt=%.8g margin=%.4f pass=%d\n",
                           sp->arm, sp->pos, 412 + j, cmx, pt, cmargin, cpass);
                    if (!cpass) all_ok = 0;
                }
            }
        }
        free(out_raw); free(resid); free(gold_st);
    }
    for (int k = 0; k < nslices; k++) free(slice_bufs[k]);
    free(probe_buf); close(bfd); free(ts);
    printf("SC3ACTBBENCHVERIFYSUM verdict=%s\n", all_ok ? "PASS" : "FAIL");
    return all_ok ? 0 : 1;
}

/* ---------------- main ---------------- */
static void usage(const char *a0) {
    fprintf(stderr,
      "usage:\n"
      "  %s plan --outdir D --frozen-dir FD\n"
      "  %s fixtures\n"
      "  %s stage --file F --K N --cls C --out O [--g]\n"
      "  %s verify --plan P --refs R --dumps D [--arm A]\n"
      "  %s witness-plan --outdir D\n"
      "  %s decode --plan P --refs R --dumps D\n"
      "  %s check-act --file F --K N\n"
      "  %s bench-plan --outdir D --frozen-dir FD --manifest M\n"
      "  %s bench-verify --plan P --refs R --dumps D --manifest M --blobs B --frozen-dir FD [--probe-rows PR] [--arm A]\n",
      a0, a0, a0, a0, a0, a0, a0, a0, a0);
}
int main(int argc, char **argv) {
    if (argc < 2) { usage(argv[0]); return 2; }
    const char *cmd = argv[1];
    const char *outdir = NULL, *frozen_dir = NULL, *file = NULL, *out = NULL;
    const char *plan = NULL, *refs = NULL, *dumps = NULL, *only_arm = NULL;
    const char *manifest = NULL, *blobs = NULL, *probe_rows = NULL;
    uint64_t K = 0; uint32_t cls = 0; int have_K = 0, have_cls = 0, gmode = 0;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--outdir") && i + 1 < argc) outdir = argv[++i];
        else if (!strcmp(argv[i], "--frozen-dir") && i + 1 < argc) frozen_dir = argv[++i];
        else if (!strcmp(argv[i], "--file") && i + 1 < argc) file = argv[++i];
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
        else if (!strcmp(argv[i], "--plan") && i + 1 < argc) plan = argv[++i];
        else if (!strcmp(argv[i], "--refs") && i + 1 < argc) refs = argv[++i];
        else if (!strcmp(argv[i], "--dumps") && i + 1 < argc) dumps = argv[++i];
        else if (!strcmp(argv[i], "--arm") && i + 1 < argc) only_arm = argv[++i];
        else if (!strcmp(argv[i], "--manifest") && i + 1 < argc) manifest = argv[++i];
        else if (!strcmp(argv[i], "--blobs") && i + 1 < argc) blobs = argv[++i];
        else if (!strcmp(argv[i], "--probe-rows") && i + 1 < argc) probe_rows = argv[++i];
        else if (!strcmp(argv[i], "--K") && i + 1 < argc) { K = strtoull(argv[++i], NULL, 10); have_K = 1; }
        else if (!strcmp(argv[i], "--cls") && i + 1 < argc) { cls = (uint32_t)strtoul(argv[++i], NULL, 10); have_cls = 1; }
        else if (!strcmp(argv[i], "--g")) gmode = 1;
        else { usage(argv[0]); return 2; }
    }
    if (!strcmp(cmd, "plan")) {
        if (!outdir || !frozen_dir) { usage(argv[0]); return 2; }
        return do_plan(outdir, frozen_dir);
    }
    if (!strcmp(cmd, "fixtures")) return do_fixtures();
    if (!strcmp(cmd, "stage")) {
        if (!file || !out || !have_K || !have_cls) { usage(argv[0]); return 2; }
        return do_stage(file, K, cls, out, gmode);
    }
    if (!strcmp(cmd, "verify")) {
        if (!plan || !refs || !dumps) { usage(argv[0]); return 2; }
        return do_verify(plan, refs, dumps, only_arm);
    }
    if (!strcmp(cmd, "check-act")) {
        if (!file || !have_K) { usage(argv[0]); return 2; }
        return do_check_act(file, K);
    }
    if (!strcmp(cmd, "witness-plan")) {
        if (!outdir) { usage(argv[0]); return 2; }
        return do_witness_plan(outdir);
    }
    if (!strcmp(cmd, "decode")) {
        if (!plan || !refs || !dumps) { usage(argv[0]); return 2; }
        return do_decode(plan, refs, dumps);
    }
    if (!strcmp(cmd, "bench-plan")) {
        if (!outdir || !frozen_dir || !manifest) { usage(argv[0]); return 2; }
        return do_bench_plan(outdir, frozen_dir, manifest);
    }
    if (!strcmp(cmd, "bench-verify")) {
        if (!plan || !refs || !dumps || !manifest || !blobs || !frozen_dir) { usage(argv[0]); return 2; }
        return do_bench_verify(plan, refs, dumps, manifest, blobs, frozen_dir, probe_rows, only_arm, 0);
    }
    usage(argv[0]);
    return 2;
}
