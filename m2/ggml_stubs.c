/* Minimal stubs so ggml-quants.c (sibling tree, READ-ONLY, compiled into OUR
   host binary) links standalone. Only quantize_row_iq4_xs_ref /
   dequantize_row_iq4_xs are called; these stubs are never reached on that
   path (ggml_abort would have aborted inside ggml proper). */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>

void ggml_abort(const char *file, int line, const char *msg) {
    fprintf(stderr, "ggml_abort stub: %s:%d %s\n", file, line, msg);
    exit(99);
}
/* ggml_row_size / ggml_type_size* are referenced by unused-in-this-binary
   quantizers in ggml-quants.c; return IQ4_XS-correct values defensively. */
size_t ggml_row_size(size_t type, int64_t ne0) { (void)type; (void)ne0; return ne0 / 2; }
size_t ggml_type_size(size_t type) { (void)type; return 136; }
float ggml_type_sizef(size_t type) { (void)type; return 136.0f / 256.0f; }
const char * ggml_type_name(size_t type) { (void)type; return "IQ4_XS(stub)"; }
bool ggml_is_quantized(size_t type) { (void)type; return true; }
