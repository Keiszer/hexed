#ifndef SC3_PLE_HOST_H
#define SC3_PLE_HOST_H
/* Host side of Qwen4's engram ("PLE") step: hash the last three tokens into 16 rows of the table and read them from disk.
 * The table is 11.5 GB (IQ4_NL) or 41 GB (BF16): it is never loaded or mapped, and a missing, short or mismatched
 * table is refused, never replaced by zeros. */
#include <stdint.h>
#define SC3_PLE_HEADS 16
#define SC3_PLE_DIM   128
#define SC3_PLE_EMB   2048
struct sc3_ple_keys { uint64_t mult[3]; uint64_t off[SC3_PLE_HEADS], mod[SC3_PLE_HEADS]; uint32_t eos, image; };
struct sc3_ple_table { struct sc3_ple_keys k; int fd; uint32_t type; uint64_t data, n_rows, row_bytes; };
/* Hash constants of any Qwen4 GGUF or of its split set, to pair a model with its table. 0, or -1 with a message. */
int sc3_ple_read_keys(const char *gguf, struct sc3_ple_keys *k, char err[200]);
/* Finds the table in this file or, if the file is a part of a split set (NAME-00001-of-00002.gguf), in another part. Its settings come from its own file or,
 * if that has none, from the other parts of its set. model may be NULL; otherwise its settings, found the same way, must equal the table's.
 * 0; -1 there is no table; -2 there is one, but it cannot be used. */
int sc3_ple_open(struct sc3_ple_table *t, const char *table_gguf, const char *model_gguf, char err[200]);
void sc3_ple_close(struct sc3_ple_table *t);
/* win = {this token, the one before, the one before that}; -1 = none. Image positions pass k.image. 0, or -1 for a bad token. */
int sc3_ple_rows(const struct sc3_ple_keys *k, const int32_t win[3], uint32_t rows[SC3_PLE_HEADS]);
/* The 16 rows as they are in the table, SC3_PLE_HEADS * row_bytes in head order. 0, or -1. */
int sc3_ple_read(const struct sc3_ple_table *t, const uint32_t rows[SC3_PLE_HEADS], uint8_t *raw);
/* The same as f32. 0, or -1 if a value is not finite (out untouched). */
int sc3_ple_floats(const struct sc3_ple_table *t, const uint8_t *raw, float out[SC3_PLE_EMB]);
/* Both: the 16 rows as f32, in head order. 0, or -1 (out untouched). */
int sc3_ple_gather(const struct sc3_ple_table *t, const uint32_t rows[SC3_PLE_HEADS], float out[SC3_PLE_EMB]);
#endif
