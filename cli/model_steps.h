#ifndef MODEL_STEPS_H
#define MODEL_STEPS_H
/* A model as a list of steps, made from its settings and the shapes of its tensors (model_info.h). Nothing here looks at a model's name;
 * what a GGUF does not say (the activation, for example) comes from one table of traits by architecture, and an architecture that is not in it is refused.
 *
 * A step is a branch of the residual:  y = norm_out(operation(norm_in(residual))), then residual += y.
 * Without MS_ADD y waits and the next step's y is added to it: branches of several parts, closed by MS_SUM.
 * With hyper-connections (streams > 1) a mix takes the place of norm_in and of the addition; norm_in is then MI_T_NONE. */
#include <stddef.h>
#include "model_info.h"
enum ms_kind { MS_GDN = 1, MS_ATTENTION, MS_EXPERTS, MS_DENSE, MS_CONV, MS_SUM, MS_ENGRAM,
               MS_INPUT /* the layer's own input of every token (model_info.in_len): act(gate x residual) times those numbers, then a matrix back */,
               MS_INPUTS /* those numbers of all layers, made from the embeddings before the first layer */,
               MS_ROUTE /* no list from here has it: a loader may take the choice of experts out of their step (steps_gen.c) */,
               MS_JOIN /* the draft layer's first step (ms_add_draft): one matrix (nextn.eh_proj) times two rows side by side, the normalized embedding of a token and the normalized values the model ended with at the token before */ };
enum { MS_ADD = 1,          /* y goes to the residual now */
       MS_SCALE = 2,        /* then the residual is multiplied by the layer's own factor (MI_T_OUT_SCALE) */
       MS_INDEXER = 4,      /* attention over rows an indexer picks */
       MS_WINDOW = 8,       /* attention over the last .window positions only */
       MS_VALUE_NORM = 16,  /* attention: values are normalized, too, without weights */
       MS_SHARED = 32,      /* experts: one more expert that every token uses, with its gate */
       MS_ROUTER_BIAS = 64,
       MS_ROUTER_OWN = 128, /* the router reads the residual itself, normalized and scaled, not the step's input */
       MS_SPLIT_IN = 256,   /* GDN: gate, alpha and beta lie in matrices of their own */
       MS_STREAMS = 512,
       MS_PLAIN_QK = 2048,  /* attention: queries and keys without norms */
       MS_PAIRS = 4096,     /* attention: positions turn values 2i and 2i + 1 together, not i and i + rot / 2 */
       MS_FREQS = 1024,     /* attention: its frequencies are divided by the model's own table, rope_freqs.weight */
       MS_FUSED = 8192,     /* experts: gate above up in one matrix (MI_T_EXP_GATE_UP) */
       MS_BIAS = 65536,     /* attention: numbers of its own are added to queries, keys and values (MI_T_Q_BIAS, _K_, _V_) */
       MS_VALUE_KEY = 32768, /* attention: no matrix of its own for the values, they are what the key matrix gives */
       MS_CACHE_OF = 131072, /* attention: no keys and values of its own, it reads those that layer .source stored */
       MS_EXP_SCALE = 16384, /* experts: what each gives is multiplied by its own factor (MI_T_EXP_SCALE) */
       MS_NO_GATE = 1 << 18, /* dense, experts: up, activation, down; no gate matrix, neither the shared expert */
       MS_LATENT = 1 << 19, /* experts: they work in .latent numbers: a matrix down before them, a norm of their sum and a matrix up behind it */
       MS_EARLY = 1 << 20,  /* experts: router and the matrix down read the streams as they were before the layer's mixer, with weights and a norm of their own (MI_T_HC_EXP_READ, MI_T_EXP_IN_NORM) */
       MS_MIXED = 1 << 21,  /* streams with fixed numbers: input = norm_in(read . S), then S = mix S + write y^T (MI_T_HC_ATTN_READ, or MI_T_HC_FFN_READ, and the two behind it) */
       MS_GATE_FIRST = 1 << 22, /* GDN: the result times its gate, then a norm by heads with a weight a number; else the norm comes first */
       MS_IDX_WEIGHTS = 1 << 23, /* indexer: its heads are weighted by a matrix of their own, norms have a mean and a bias */
       MS_WEIGHTS_ONE = 1 << 24 /* experts: their weights are made to sum up to 1 */ };
enum { MS_SILU = 1, MS_GELU, MS_SIGMOID /* only what GDN is gated with */, MS_RELU2 /* relu(16 tanh(x / 16)) squared */ };
enum { MS_GATE_NONE, MS_GATE_VALUE, MS_GATE_HEAD, MS_GATE_OWN /* one a value, from a matrix of its own */ }; /* attention: no gate; one a value, behind each head's queries; one a head, from a matrix of its own */
struct ms_step {
    uint32_t kind, layer, flags;
    int norm_in, norm_out;                               /* MI_T_*, or MI_T_NONE */
    uint32_t heads, kv_heads, head, rot, window, gate;   /* attention (rot: rotated values of a head); GDN: value heads, key heads, size of a head */
    uint32_t source;                                     /* attention with MS_CACHE_OF: the layer whose keys and values it reads */
    double theta, scale;                                 /* attention: base of the positions, factor of the scores */
    uint32_t kernel;                                     /* GDN, short convolution: tokens it reaches over, the present one included */
    uint32_t updates, value;                             /* GDN: updates of the state a token (decay before the first, read after the last), size of a value head */
    double decay_min;                                    /* GDN: least logarithm of the decay, 0: none */
    double eps;                                          /* GDN: epsilon in the norms of queries and keys, 0: the model's */
    uint32_t latent, idx_heads, idx_len, idx_top;        /* experts: MS_LATENT; attention: the indexer with MS_IDX_WEIGHTS */
    double weight;                                       /* experts: factor of their weights */
    uint32_t width, act, experts, used, shared, sigmoid; /* dense, experts: inner width; experts: how many, how many a token uses, the shared one's width, sigmoid instead of softmax */
};
#define MS_MAX 1280
struct ms_list {
    uint32_t width, vocab, layers, streams, eps_bits, n;
    int emb_norm, eps_out;                               /* 1: embeddings are normalized; norms behind a step have the epsilon 10^-eps_out, 0: eps_bits */
    double logit_scale;                                  /* factor of the scores, before the cap; 1: none */
    double emb_scale, softcap;                           /* factor of the embeddings; cap of the scores, 0: none */
    uint32_t in_len;                                     /* numbers every layer gets of a token besides the residual (MS_INPUT); 0: none */
    int tied;                                            /* the output matrix is the embedding table */
    uint32_t bytes;                                      /* MS_BYTES_* */
    uint32_t draft;                                      /* how many of the steps, the last ones, are the draft layer's (ms_add_draft) */
    struct ms_step step[MS_MAX];
    char why[400];
};
/* what a GGUF does not say. .unused: settings that may be left unread, each with a blank before and after it */
enum { MS_BYTES_GDN = 1, MS_BYTES_ATTENTION = 2 };
struct ms_rules { uint32_t act, gdn_gate; /* of GDN's result; 0: MS_SILU */ uint32_t bytes; /* MS_BYTES_*: these steps' weights with 8 bits, too, where several tokens go at once (prompts, checks of guesses): faster, and rounded once more; only after a look at the model's scores. Dense layers and experts always */ int emb_sqrt /* 2: normalized instead */, value_norm, router_own, pairs, window_pos /* 1: only layers with a window have positions, 2: none has */, eps_out; double scale; /* of the scores; 0: 1 / sqrt(head) */ char unused[400]; };
int  ms_rules_read(const char *text, struct ms_rules *r, char *why, size_t cap); /* "like=lfm3 positions=pairs ...": blanks, commas or lines between them, # to the end of a line; starts from the common ones. 0, or -1 */
int  ms_known(const char *arch); /* its rules are in the table */
int  ms_build_with(const struct model_info *m, const struct ms_rules *r, struct ms_list *l); /* r NULL: from the table */
int  ms_build(const struct model_info *m, struct ms_list *l); /* 0; -1: l->why says what does not fit */
int  ms_add_draft(const struct model_info *m, const struct ms_rules *r, struct ms_list *l); /* the steps of the model's own first draft layer (MTP) behind the others: MS_JOIN, then a layer like any other. 0; -1: l is as before, l->why says why not */
void ms_print(const struct ms_list *l, void *file);
#endif
