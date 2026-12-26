#ifndef SC3_PP_HMX_H
#define SC3_PP_HMX_H
/* Products of half-precision tiles, for the prompt batches. A tile is 32 x 32: vector r / 2, half word 2 c + (r & 1) = row r, column c.
 * out[mt][nt] = act[mt][kt] * wgt[nt][kt], tile by tile; a weight tile has the inputs as rows and the outputs as columns.
 * scl: a vector of words 0x3C00, then a zero vector. The calling thread holds HMX. */
#include <stdint.h>
#ifndef TILE
#define TILE 2048u
#endif
#ifndef SC3_PPM_SOFT_HMX
static void hmx_mul(uint8_t *out, const uint8_t *act, const uint8_t *wgt, const uint8_t *scl, uint32_t mt, uint32_t nt, uint32_t kt) {
    const uint32_t loops = kt / 32u, rem = kt % 32u, rng = rem ? TILE * rem - 1u : 0u;
    asm volatile("bias = mxmem2(%0)" :: "r"(scl) : "memory");
    asm volatile("mxclracc.hf" ::: "memory"); /* once: storing a result clears the accumulator, and a clear per result costs 36 cycles */
    for (uint32_t m = 0; m < mt; m++) for (uint32_t n = 0; n < nt; n++) {
        const uint8_t *a = act + m * kt * TILE, *w = wgt + n * kt * TILE;
        for (uint32_t l = 0; l < loops; l++, a += 65536u, w += 65536u) asm volatile("{ activation.hf = mxmem(%0, %1):deep\n weight.hf = mxmem(%2, %1) }" :: "r"(a), "r"(65535u), "r"(w) : "memory");
        if (rem) asm volatile("{ activation.hf = mxmem(%0, %1):deep\n weight.hf = mxmem(%2, %1) }" :: "r"(a), "r"(rng), "r"(w) : "memory");
        asm volatile("mxmem(%0, %1):after.hf = acc" :: "r"(out + (m * nt + n) * TILE), "r"(0u) : "memory");
    }
    asm volatile("syncht" ::: "memory");
}
#else
void hmx_mul(uint8_t *out, const uint8_t *act, const uint8_t *wgt, const uint8_t *scl, uint32_t mt, uint32_t nt, uint32_t kt); /* the simulator's stand-in */
#endif
#endif
