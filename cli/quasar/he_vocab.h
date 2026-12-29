/* Text <-> token ids for host_engine: llama.cpp's own tokenizer (vendor/), vocabulary read from the model's GGUF. */
#pragma once
#include <stdint.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct he_vocab he_vocab;
he_vocab *he_vocab_open(const char *gguf, char *err, size_t err_cap);
void he_vocab_close(he_vocab *v);
int32_t he_vocab_size(const he_vocab *v);
/* parse_special: 1 turns markers such as <|im_end|> into their control token, 0 keeps them as plain text.
 * Add 2 for a piece of a longer text: the model's token for the start of a text, where it has one, is not put before it.
 * Returns the count, or -needed when out is too small. */
int32_t he_vocab_encode(const he_vocab *v, const char *text, size_t len, int parse_special, uint32_t *out, int32_t cap);
/* Raw bytes of one token (may be part of a UTF-8 character). Control tokens give nothing unless special is 1. */
int32_t he_vocab_piece(const he_vocab *v, uint32_t id, int special, char *out, int32_t cap);
int he_vocab_is_eog(const he_vocab *v, uint32_t id);
/* Beginning and end of text, or -1. */
int32_t he_vocab_bos(const he_vocab *v);
int32_t he_vocab_eos(const he_vocab *v);
/* Length of the longest marker token (such as <|im_end|> or <think>) that text starts with, and its id; 0 = none. */
size_t he_vocab_marker_at(const he_vocab *v, const char *text, size_t len, uint32_t *id);
/* The model's chat template text, or NULL. */
const char *he_vocab_chat_template(const he_vocab *v);
#ifdef __cplusplus
}
#endif
