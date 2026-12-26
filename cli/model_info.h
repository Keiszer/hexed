#ifndef MODEL_INFO_H
#define MODEL_INFO_H
/* What a GGUF holds, and which parts of the engine it needs: from its settings and its tensors, never from its file name. */
#include <stddef.h>
#include <stdint.h>
enum { MI_GDN = 1, MI_ATTN = 2, MI_MOE = 4, MI_FFN = 8, MI_HC = 16, MI_ENGRAM = 32, MI_INDEXER = 64, MI_QKNORM = 128, MI_MIXER = 256 }; /* parts of a layer */
enum { MI_NONE = 0, MI_QWEN3, MI_QWEN4 }; /* the layer sequence that can run it */
struct model_info {
    char arch[32], name[96];
    uint32_t layers, extra;      /* decoder layers; extra: draft layers after them, not run */
    uint32_t dim, heads, kv_heads, key_len, ffn, experts, experts_used, moe_ffn, shexp_ffn, vocab, ctx, hc, eps_bits;
    double theta;
    uint32_t split, tensors, tensors_all, here;  /* files of the model; tensors found, in the whole model, and in the file named */
    uint64_t weights;            /* bytes of all layers and the output, as stored */
    uint16_t part[256];          /* MI_* of each layer */
    int odd;                     /* layers holding a tensor this program does not know */
    char odd_name[96];
    int run;                     /* MI_QWEN3, MI_QWEN4 or MI_NONE */
    char why[400];               /* MI_NONE: what is missing */
    char gone[128];              /* the first part of a split model that is not there */
    uint64_t table;              /* bytes of the engram table, if it is in these files */
};
int  mi_read(const char *gguf, struct model_info *m, char *err, size_t cap); /* 0; -1: not a readable GGUF */
void mi_print(const struct model_info *m, void *file);
#endif
