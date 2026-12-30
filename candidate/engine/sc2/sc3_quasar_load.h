#ifndef SC3_QUASAR_LOAD_H
#define SC3_QUASAR_LOAD_H
/* Packs a Qwen4 GGUF's weights for the DSP while loading: nothing is written to disk. Same layouts and bytes as
 * `sc3_quasar pack` (both use sc3_fmt_pack.h): the fast kernel of every format, or the smallest with compact. */
#include <stddef.h>
#include <stdint.h>
struct sc3_ql_ent { char name[80]; int mode; uint64_t K, R, n, off, bytes; }; /* one manifest line: n slices of `bytes` packed bytes, the first at `off` */
void sc3_ql_dsp(int version); /* before opening: 81 (as built in), 79 or 73; older DSPs lack some kernels */
void sc3_ql_tied(int on); /* 1: token_embd.weight is packed with the output layer, for models without an output matrix of their own */
int  sc3_ql_open(const char *gguf, int compact, char *err, size_t cap);                          /* 0, or -1 with the reason */
int  sc3_ql_list(int lo, int hi, struct sc3_ql_ent *out, int max, char *err, size_t cap);        /* blocks lo..hi, or -1,-1 for the output layer: number of entries, or -1 */
int  sc3_ql_half(uint8_t *dst, const uint16_t *h, uint32_t R, uint32_t K); /* packs a matrix of half-precision numbers made by the caller, as one of the file with that format: its bytes, a multiple of 128; dst NULL: only their number; -1: not possible */
void sc3_ql_halves(int (*of)(const char *name)); /* 1: slices of this tensor are two matrices each, one above the other, and are listed as twice as many; before sc3_ql_open */
void sc3_ql_as_half(int (*of)(const char *name)); /* 1: this matrix, F32 or BF16 in the file, is packed as half precision if every number of it fits (else as the file has it): kernel 700 calculates twice as many at a time as those for F32 and BF16. With it the matrices of an indexer get kernels, too; QUASAR reads those as plain rows. Before sc3_ql_open; not with sc3_ql_pad, sc3_ql_parts or sc3_ql_pairs for the same matrix */
void sc3_ql_small(int (*of)(const char *name)); /* 1: this tensor takes the smallest kernel of its format, as all do with compact, on v81 except IQ2_S in a list of steps (small_enough() in sc3_fmt_pack.h); NULL: none */
void sc3_ql_scales(int on); /* 1: the caller applies the .scale tensors itself, else a file with some is refused */
void sc3_ql_pad(int (*of)(const char *name, uint32_t *R, uint32_t *K)); /* a matrix, or every slice of it, made larger with zeros: 1 and the sizes to give it, both at least the file's; before sc3_ql_list. A zero block of a format has scale 0 */
int  sc3_ql_two(uint8_t *dst, const char *a, const char *b, uint32_t *mode); /* the rows of a, then those of b, as one matrix in the format of the file, if both have the same one: its bytes; dst NULL: only their number, and the mode; -1: not possible */
void sc3_ql_parts(uint32_t (*of)(const char *name)); /* into how many parts a matrix is cut by its inputs: it then counts as so many slices of K / parts inputs, whose products add up to the whole. 0 or 1, or NULL for all: not cut */
void sc3_ql_pairs(int (*of)(const char *name, uint32_t *head, uint32_t *rot)); /* which matrices have heads whose values 2i and 2i + 1 are turned together: their rows are packed as i and i + rot / 2. rot 0: the second half of each head comes behind the first halves of all heads (queries and their gates). NULL: none */
int  sc3_ql_fill(int n, const char *const *name, uint8_t *const *dst, int threads, char *err, size_t cap); /* packs n tensors, then drops their file pages from memory */
/* One slice at a time, for weights that are read while the model runs (cli/swap_reader.h). Where the slices of a matrix lie: slice e at `at` + e * raw in fd, raw bytes long; packed it has `bytes`. fd is closed by sc3_ql_close. For matrices that sc3_ql_fill takes apart by inputs or pairs of rows: -1 */
#define SC3_QL_PACKED 0x20000u /* in type: from a repacked file (cli/gguf_repacked.h), only to be copied; raw is then `bytes`, filled up to whole pages */
struct sc3_ql_src { int fd, mode; uint32_t n, type, in[4]; uint64_t at, raw, bytes; };
int  sc3_ql_src(const char *name, struct sc3_ql_src *o, char *err, size_t cap);
int  sc3_ql_slice(const struct sc3_ql_src *s, const uint8_t *raw, uint8_t *dst); /* the same bytes as sc3_ql_fill makes; any number of threads, also after sc3_ql_close; 0, or -1: a scale the kernel cannot hold, or no memory */
int  sc3_ql_rows(const struct sc3_ql_src *s, uint32_t k, uint32_t parts, struct sc3_ql_src *part, uint64_t *out); /* rows of a slice for one of several threads: part k as a source of its own (at: of slice 0; n stays), its bytes go to dst + *out; -1: this matrix, or so many parts, cannot be cut */
uint32_t sc3_ql_small_s(int layer, uint64_t *more); /* v79, opened with compact: the layer's tensors of experts for which a faster and larger kernel is there (bits: gate 1, up 2, down 4); more: what one of them would add, bytes */
void sc3_ql_fast_s(int layer, uint32_t bits); /* these take it; stays set when another file is opened. Layer below 0: none anywhere */
void sc3_ql_rate(double bytes); /* at most so many bytes of the file a second from now on; 0: as fast as it goes */
void sc3_ql_times(double *pack_s, double *in_bytes);
void sc3_ql_close(void);
#endif
