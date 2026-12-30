#ifndef SC3_TWOSTAGE_FILE_H
#define SC3_TWOSTAGE_FILE_H
/* What the DSP and the program both know of sc3_twostage.h: the file with the small matrix, and the scores of a row. */
#include <stdint.h>
/* ---- the file (hexed brew --two-stage; sim-test/head2/make.py): a page with this header, P, A. K: the model's width, a multiple of 256 ---- */
#define SC3_TS_MAGIC 0x32535433u /* "3TS2" */
struct sc3_ts_file { uint32_t magic, version, vocab, K, cols, n8, n4, n2; uint64_t bytes, p_off, a_off; uint32_t p_strip, a_strip; float err; /* error of a rough score on texts it was not made with */ };
/* A strip of 32 outputs. P: 32 scales (float), K / 4 vectors of bytes. A: 3 x 32 scales, then n8 / 4 vectors of bytes, n4 / 8 with two groups of half bytes (the low halves first), n2 / 16 with
 * four groups of two bits. A group: byte b of word i belongs to output i, input 4 g + b. Stored are w + 128, w + 8 and 0 to 3 for -1.5, -0.5, 0.5, 1.5 */
#define SC3_TS_P_STRIP(K)          (128u + (K) * 32u)
#define SC3_TS_A_STRIP(n8, n4, n2) (384u + (n8) * 32u + (n4) * 16u + (n2) * 8u)
#define SC3_TS_ROWS 8u
#define SC3_TS_K    512u  /* candidates at most */
#define SC3_TS_TOP  256u  /* the guard's place at most: so many of the best have to be certain */
#define SC3_TS_WIDE 8192u /* the widest model, and the most directions */
#define SC3_TS_EIGHT 4096u /* directions with 8 bits at most */
/* what the caller gets, for every row: the strips with exact scores and the scores, falling into the order in which they were asked for */
struct sc3_ts_out { uint32_t n, certain; float th, left, err, best; uint32_t top /* the first token of the best score */, us[6] /* ticks by phase, in row 0 */, pad[19]; uint16_t strip[SC3_TS_K]; float v[SC3_TS_K][32]; };
#endif
