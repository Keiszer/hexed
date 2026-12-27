#ifndef SC3_QUASAR_LOAD_H
#define SC3_QUASAR_LOAD_H
/* Packs a Qwen4 GGUF's weights for the DSP while loading: nothing is written to disk. Same layouts and bytes as
 * `sc3_quasar pack` (both use sc3_fmt_pack.h): the fast kernel of every format, or the smallest with compact. */
#include <stddef.h>
#include <stdint.h>
struct sc3_ql_ent { char name[80]; int mode; uint64_t K, R, n, off, bytes; }; /* one manifest line: n slices of `bytes` packed bytes, the first at `off` */
void sc3_ql_dsp(int version); /* before opening: 81 (as built in), 79 or 73; older DSPs lack some kernels */
int  sc3_ql_open(const char *gguf, int compact, char *err, size_t cap);                          /* 0, or -1 with the reason */
int  sc3_ql_list(int lo, int hi, struct sc3_ql_ent *out, int max, char *err, size_t cap);        /* blocks lo..hi, or -1,-1 for the output layer: number of entries, or -1 */
int  sc3_ql_fill(int n, const char *const *name, uint8_t *const *dst, int threads, char *err, size_t cap); /* packs n tensors, then drops their file pages from memory */
void sc3_ql_rate(double bytes); /* at most so many bytes of the file a second from now on; 0: as fast as it goes */
void sc3_ql_times(double *pack_s, double *in_bytes);
void sc3_ql_close(void);
#endif
