#ifndef GGUF_REPACKED_H
#define GGUF_REPACKED_H
/* A repacked model file: a GGUF whose matrices of experts hold the bytes the NPU works with, so that an expert only has to be read. Made by steps_repack.h (hexed brew MODEL --repack). C and C++.
 * Such a tensor keeps its name and shape. Its type says so, and no other program knows it: GGUF_REPACKED | kernel << 6 | the format it was made from. Slices begin on GGUF_REPACKED_PAGE bytes of the file.
 * Settings: hexed.repacked.version; .chip, the NPU generation (81: Snapdragon X2); .strides, 64 bits each: bytes from expert to expert, for these tensors in the order of the list. */
#include <stdint.h>
#define GGUF_REPACKED         0x48580000u
#define GGUF_REPACKED_VERSION 1u   /* another one whenever a kernel wants its bytes laid out in a new way */
#define GGUF_REPACKED_PAGE    4096u
#define GGUF_REPACKED_MOST    1024u /* tensors */
#define GGUF_REPACKED_KEY     "hexed.repacked."
static inline int gguf_is_repacked(uint32_t type) { return (type & 0xFFFF0000u) == GGUF_REPACKED; }
static inline uint32_t gguf_repacked_kernel(uint32_t type) { return gguf_is_repacked(type) ? type >> 6 & 1023u : 0u; }
static inline uint32_t gguf_plain_type(uint32_t type) { return gguf_is_repacked(type) ? type & 63u : type; }
#endif
