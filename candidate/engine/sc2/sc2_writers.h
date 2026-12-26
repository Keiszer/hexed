/* S-C2 (writers adapted from S-C1) host tile/act writers (host-only; included by sc2_host.c and
 * sc2_parity_m2.c). Adapted VERBATIM in arithmetic from the Slice-B
 * staging writers in tests/test_slice_b.c (dsp_gemv, 702/628 branches,
 * which mirror host_main.c): nth-segment tiled blobs and broadcast
 * act staging at explicit arena offsets. The blob region must be
 * zeroed by the caller first (tile padding rows are zero). */
#ifndef ENGINE_SC2_WRITERS_H
#define ENGINE_SC2_WRITERS_H

#include <stdint.h>
#include <string.h>
#include "sc2_layout.h"

static inline uint64_t sc2_blob_bytes(uint32_t mode, int R, int K, int nth) {
    const uint64_t tb = (mode == SC2_MODE_F32) ? 4096ull : 576ull;
    const uint64_t rows_per = (uint64_t)R / (uint64_t)nth;
    const uint64_t ntiles = (rows_per + 31) / 32;
    return (uint64_t)nth * ntiles * (uint64_t)(K / 32) * tb;
}
static inline uint64_t sc2_act_bytes(uint32_t mode, int K) {
    return (uint64_t)(K / 32) * (mode == SC2_MODE_F32 ? 4096ull : 1024ull);
}

/* 702 tile writer: segment ((t*ntiles+ti)*nkt+kt)*4096, vec k2 lane j =
 * W[row, kt*32+k2], row = t*rows_per + ti*32 + j (zero pad >= R). */
static inline void sc2_write_blob_702(uint8_t *blob, const float *Wf,
                                      int R, int K, int nth) {
    const uint32_t rows_per = (uint32_t)(R / nth);
    const uint32_t ntiles = (rows_per + 31) / 32;
    const uint32_t nkt = (uint32_t)(K / 32);
    for (uint32_t t = 0; t < (uint32_t)nth; t++)
        for (uint32_t ti = 0; ti < ntiles; ti++)
            for (uint32_t kt = 0; kt < nkt; kt++) {
                uint8_t *tile = blob + (((uint64_t)t * ntiles + ti) * nkt + kt) * 4096ull;
                for (uint32_t j = 0; j < 32; j++) {
                    uint32_t r = t * rows_per + ti * 32 + j;
                    if (r >= (uint32_t)R) continue;
                    const float *wr = Wf + (size_t)r * K + kt * 32;
                    for (int k2 = 0; k2 < 32; k2++)
                        memcpy(tile + k2 * 128 + j * 4, &wr[k2], 4);
                }
            }
}

/* 628 split tile writer (host_main.c mode 627/628 branch): weights at
 * seg+kt*512 (620 nibble layout), pair-interleaved fp16 scales at
 * seg+nkt*512+(kt/2)*128, h=2j+(kt&1). wq = Q4_0 blocks, 18B per
 * (row, kt) -- block_q4_0 layout {uint16 d; uint8 qs[16]} (ggml). */
static inline void sc2_write_blob_628(uint8_t *blob, const uint8_t *wq,
                                      int R, int K, int nth) {
    const uint32_t rows_per = (uint32_t)(R / nth);
    const uint32_t ntiles = (rows_per + 31) / 32;
    const uint32_t nkt = (uint32_t)(K / 32);
    for (uint32_t t = 0; t < (uint32_t)nth; t++)
        for (uint32_t ti = 0; ti < ntiles; ti++)
            for (uint32_t kt = 0; kt < nkt; kt++) {
                uint64_t segoff = (((uint64_t)t * ntiles + ti) * nkt) * 576ull;
                uint8_t *tile = blob + segoff + (uint64_t)kt * 512;
                uint8_t *scbase = blob + segoff + (uint64_t)nkt * 512 +
                                  (uint64_t)(kt / 2) * 128;
                for (uint32_t j = 0; j < 32; j++) {
                    uint32_t r = t * rows_per + ti * 32 + j;
                    if (r >= (uint32_t)R) continue;
                    const uint8_t *blk = wq + ((uint64_t)r * nkt + kt) * 18;
                    const uint16_t *bd = (const uint16_t *)blk;
                    const uint8_t *qs = blk + 2;
                    int h = 2 * (int)j + (int)(kt & 1);
                    memcpy(scbase + 2 * h, bd, 2);
                    for (int i = 0; i < 4; i++)
                        for (int jj = 0; jj < 4; jj++) {
                            int plo = 8 * i + jj, phi = 8 * i + 4 + jj;
                            uint8_t lo = (plo < 16) ? (qs[plo] & 0xF) : (qs[plo - 16] >> 4);
                            uint8_t hi = (phi < 16) ? (qs[phi] & 0xF) : (qs[phi - 16] >> 4);
                            tile[128 * i + 4 * j + jj] =
                                (uint8_t)(lo | (hi << 4));
                        }
                }
            }
}

/* 702 act staging: per kt, vec k2 all-lanes = act[kt*32+k2] (f32). */
static inline void sc2_write_act_702(uint8_t *at, const float *act, int K) {
    const uint32_t nkt = (uint32_t)(K / 32);
    for (uint32_t kt = 0; kt < nkt; kt++)
        for (int k2 = 0; k2 < 32; k2++) {
            float v = act[kt * 32 + k2];
            for (int lane = 0; lane < 32; lane++)
                memcpy(at + (uint64_t)kt * 4096 + k2 * 128 + lane * 4, &v, 4);
        }
}

/* 628 act staging: per kt, vec 2i = qa cols 8i..8i+3 broadcast,
 * vec 2i+1 = cols 8i+4..8i+7 broadcast (Slice-B host form). */
static inline void sc2_write_act_628(uint8_t *at, const int8_t *qa, int K) {
    const uint32_t nkt = (uint32_t)(K / 32);
    for (uint32_t kt = 0; kt < nkt; kt++)
        for (int i = 0; i < 4; i++)
            for (int rep = 0; rep < 32; rep++) {
                memcpy(at + ((uint64_t)kt * 8 + 2 * i) * 128 + rep * 4,
                       &qa[kt * 32 + 8 * i], 4);
                memcpy(at + ((uint64_t)kt * 8 + 2 * i + 1) * 128 + rep * 4,
                       &qa[kt * 32 + 8 * i + 4], 4);
            }
}

#endif /* ENGINE_SC2_WRITERS_H */
