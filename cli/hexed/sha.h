// SHA-1 and SHA-256 for checking downloads, with the processor's own instructions where it has them. Its own code, so that hexed-summon does not depend on one version of OpenSSL.
#pragma once
#include <cstdint>
#include <cstring>
#include <string>
#if defined(__aarch64__)
#include <arm_neon.h>
#include <sys/auxv.h>
#endif
class Sha {
  public:
    enum Kind { SHA1, SHA256 };
    explicit Sha(Kind k, bool plain = false) : kind(k) { // plain: without the instructions, for tests
#if defined(__aarch64__)
        fast = !plain && (getauxval(AT_HWCAP) & (k == SHA1 ? 1ul << 5 : 1ul << 6)); // HWCAP_SHA1, HWCAP_SHA2
#else
        (void) plain;
#endif
        static const uint32_t a[8] = { 0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0, 0, 0, 0 }, b[8] = { 0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19 };
        memcpy(h, k == SHA1 ? a : b, sizeof h);
    }
    void add(const void * data, size_t n) {
        const uint8_t * p = (const uint8_t *) data; total += n;
        if (used) { const size_t m = n < 64 - used ? n : 64 - used; memcpy(buf + used, p, m); used += m; p += m; n -= m; if (used < 64) return; blocks(buf, 1); used = 0; }
        blocks(p, n / 64); p += n / 64 * 64; n %= 64; if (n) memcpy(buf, p, n); used = n;
    }
    std::string hex() { // ends the sum
        const uint64_t bits = total * 8; const uint8_t one = 0x80, zero[64] = {}; uint8_t len[8]; for (int i = 0; i < 8; i++) len[i] = (uint8_t) (bits >> (56 - 8 * i));
        add(&one, 1); add(zero, (used <= 56 ? 56 : 120) - used); add(len, 8);
        std::string s; for (int i = 0; i < (kind == SHA1 ? 5 : 8); i++) for (int k = 28; k >= 0; k -= 4) s += "0123456789abcdef"[h[i] >> k & 15];
        return s;
    }

  private:
    Kind kind; bool fast = false; uint32_t h[8]; uint8_t buf[64]; size_t used = 0; uint64_t total = 0;
    static uint32_t rol(uint32_t x, int n) { return x << n | x >> (32 - n); }
    static uint32_t ror(uint32_t x, int n) { return x >> n | x << (32 - n); }
    static const uint32_t * K() {
        alignas(16) static const uint32_t k[64] = {
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
            0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
            0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
            0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2 };
        return k;
    }
    void blocks(const uint8_t * p, size_t n) {
        if (!n) return;
#if defined(__aarch64__)
        if (fast) { if (kind == SHA1) arm1(p, n); else arm256(p, n); return; }
#endif
        for (; n; n--, p += 64) {
            uint32_t w[80]; for (int i = 0; i < 16; i++) w[i] = (uint32_t) p[4 * i] << 24 | (uint32_t) p[4 * i + 1] << 16 | (uint32_t) p[4 * i + 2] << 8 | p[4 * i + 3];
            uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], x = h[7];
            if (kind == SHA1) {
                for (int i = 16; i < 80; i++) w[i] = rol(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
                for (int i = 0; i < 80; i++) { const uint32_t q = i < 20 ? (b & c) | (~b & d) : i < 40 || i >= 60 ? b ^ c ^ d : (b & c) | (b & d) | (c & d), t = rol(a, 5) + q + e + w[i] + (i < 20 ? 0x5A827999u : i < 40 ? 0x6ED9EBA1u : i < 60 ? 0x8F1BBCDCu : 0xCA62C1D6u); e = d; d = c; c = rol(b, 30); b = a; a = t; }
                h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; continue;
            }
            for (int i = 16; i < 64; i++) w[i] = w[i - 16] + w[i - 7] + (ror(w[i - 15], 7) ^ ror(w[i - 15], 18) ^ w[i - 15] >> 3) + (ror(w[i - 2], 17) ^ ror(w[i - 2], 19) ^ w[i - 2] >> 10);
            for (int i = 0; i < 64; i++) { const uint32_t t = x + (ror(e, 6) ^ ror(e, 11) ^ ror(e, 25)) + ((e & f) ^ (~e & g)) + K()[i] + w[i], u = (ror(a, 2) ^ ror(a, 13) ^ ror(a, 22)) + ((a & b) ^ (a & c) ^ (b & c)); x = g; g = f; f = e; e = d + t; d = c; c = b; b = a; a = t + u; }
            h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += x;
        }
    }
#if defined(__aarch64__)
    __attribute__((target("+crypto"))) void arm256(const uint8_t * p, size_t n) {
        uint32x4_t s0 = vld1q_u32(h), s1 = vld1q_u32(h + 4);
        for (; n; n--, p += 64) {
            uint32x4_t m[4]; for (int i = 0; i < 4; i++) m[i] = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p + 16 * i)));
            const uint32x4_t o0 = s0, o1 = s1;
            for (int i = 0; i < 16; i++) {
                const uint32x4_t k = vaddq_u32(m[i & 3], vld1q_u32(K() + 4 * i)), t = s0; s0 = vsha256hq_u32(s0, s1, k); s1 = vsha256h2q_u32(s1, t, k);
                if (i < 12) m[i & 3] = vsha256su1q_u32(vsha256su0q_u32(m[i & 3], m[(i + 1) & 3]), m[(i + 2) & 3], m[(i + 3) & 3]);
            }
            s0 = vaddq_u32(s0, o0); s1 = vaddq_u32(s1, o1);
        }
        vst1q_u32(h, s0); vst1q_u32(h + 4, s1);
    }
    __attribute__((target("+crypto"))) void arm1(const uint8_t * p, size_t n) {
        static const uint32_t c[4] = { 0x5A827999u, 0x6ED9EBA1u, 0x8F1BBCDCu, 0xCA62C1D6u }; uint32x4_t s = vld1q_u32(h); uint32_t e = h[4];
        for (; n; n--, p += 64) {
            uint32x4_t m[4]; for (int i = 0; i < 4; i++) m[i] = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p + 16 * i)));
            const uint32x4_t o = s; const uint32_t oe = e;
            for (int i = 0; i < 20; i++) {
                const uint32x4_t k = vaddq_u32(m[i & 3], vdupq_n_u32(c[i / 5])); const uint32_t ne = vsha1h_u32(vgetq_lane_u32(s, 0));
                s = i < 5 ? vsha1cq_u32(s, e, k) : i >= 10 && i < 15 ? vsha1mq_u32(s, e, k) : vsha1pq_u32(s, e, k); e = ne;
                if (i < 16) m[i & 3] = vsha1su1q_u32(vsha1su0q_u32(m[i & 3], m[(i + 1) & 3], m[(i + 2) & 3]), m[(i + 3) & 3]);
            }
            s = vaddq_u32(s, o); e += oe;
        }
        vst1q_u32(h, s); h[4] = e;
    }
#endif
};
