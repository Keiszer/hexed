#pragma once
#include "fake.h"
typedef struct { uint8_t b[128]; } __attribute__((aligned(128))) HVX_Vector; typedef struct { uint32_t n; } dma_ring;
#define gg_ring_sizeof(n) sizeof(dma_ring)
static inline dma_ring *gg_ring_init(void *m, uint32_t n) { ((dma_ring *)m)->n = n; return m; }
