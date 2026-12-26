#ifndef SC3_FMT_HOST_H
#define SC3_FMT_HOST_H
/* Loads Qwen3-1.7B from a GGUF in any mix of formats: every matrix gets the
 * fastest kernel for its format (docs/kernel-pairs.tsv), or the smallest with
 * compact. Q4_0 layer matrices run as mode 734, the 628 layout in the engine's
 * fused form. Used by sc3_session_main.c with SC3_ALL_FORMATS. */
#include <stdint.h>
#include "sc3_session_layout.h"
void     sc3_fmt_dsp(int version); /* before opening: 81 (as built in), 79 or 73; older DSPs lack some kernels */
int      sc3_fmt_open(const char *gguf, int compact); /* 0, or -1 with the reason on stdout */
uint64_t sc3_fmt_w_bytes(void);                       /* size of the weight arena, header included */
void     sc3_fmt_header(struct sc3_header *h);        /* writes modes, offsets and w_size */
int      sc3_fmt_fill(uint8_t *arena);                /* packs everything after the header */
int      sc3_fmt_row(uint32_t token, float *out);     /* one embedding row */
int      sc3_fmt_batch_ok(void);                      /* 1: the batched prompt path supports every layer matrix */
void     sc3_fmt_close(void);
#endif
