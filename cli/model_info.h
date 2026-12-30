#ifndef MODEL_INFO_H
#define MODEL_INFO_H
/* What a GGUF holds, and which parts of the engine it needs: from its settings and its tensors, never from its file name. */
#include <stddef.h>
#include <stdint.h>
enum { MI_GDN = 1, MI_ATTN = 2, MI_MOE = 4, MI_FFN = 8, MI_HC = 16, MI_ENGRAM = 32, MI_INDEXER = 64, MI_QKNORM = 128, MI_MIXER = 256 }; /* parts of a layer */
enum { MI_NONE = 0, MI_QWEN3, MI_QWEN4, MI_STEPS /* the universal loader; mi_read() never says so, only its plan can (cli/hexed/engine_ask.h) */ }; /* the layer sequence that can run it */
/* the tensors of a layer that are known here, by role */
#define MI_TENSORS(X) \
    X(ATTN_NORM, "attn_norm.weight") X(POST_ATTN_NORM, "post_attention_norm.weight") X(FFN_NORM, "ffn_norm.weight") X(POST_FFN_NORM, "post_ffw_norm.weight") X(POST_FFN_NORM_1, "post_ffw_norm_1.weight") X(PRE_FFN_NORM_2, "pre_ffw_norm_2.weight") X(POST_FFN_NORM_2, "post_ffw_norm_2.weight") X(OUT_SCALE, "layer_output_scale.weight") \
    X(Q, "attn_q.weight") X(K, "attn_k.weight") X(V, "attn_v.weight") X(O, "attn_output.weight") X(Q_BIAS, "attn_q.bias") X(K_BIAS, "attn_k.bias") X(V_BIAS, "attn_v.bias") X(GATE, "attn_gate.weight") X(Q_NORM, "attn_q_norm.weight") X(K_NORM, "attn_k_norm.weight") X(IDX_Q, "indexer.q_proj.weight") X(IDX_K, "indexer.k_proj.weight") X(IDX_Q_NORM, "indexer.q_norm.weight") X(IDX_K_NORM, "indexer.k_norm.weight") \
    X(QKVZ, "attn_qkv_gate.weight") X(QKV, "attn_qkv.weight") X(BETA_ALPHA, "ssm_beta_alpha.weight") X(BETA, "ssm_beta.weight") X(ALPHA, "ssm_alpha.weight") X(CONV1D, "ssm_conv1d.weight") X(DT, "ssm_dt.bias") X(A, "ssm_a") X(SSM_NORM, "ssm_norm.weight") X(SSM_OUT, "ssm_out.weight") \
    X(SC_CONV, "shortconv.conv.weight") X(SC_IN, "shortconv.in_proj.weight") X(SC_OUT, "shortconv.out_proj.weight") \
    X(IN_GATE, "inp_gate.weight") X(IN_PROJ, "proj.weight") X(IN_NORM, "post_norm.weight") \
    X(FFN_GATE, "ffn_gate.weight") X(FFN_UP, "ffn_up.weight") X(FFN_DOWN, "ffn_down.weight") \
    X(ROUTER, "ffn_gate_inp.weight") X(ROUTER_BIAS, "exp_probs_b.bias") X(ROUTER_SCALE, "ffn_gate_inp.scale") X(EXP_GATE, "ffn_gate_exps.weight") X(EXP_UP, "ffn_up_exps.weight") X(EXP_DOWN, "ffn_down_exps.weight") X(EXP_GATE_UP, "ffn_gate_up_exps.weight") X(EXP_SCALE, "ffn_down_exps.scale") X(SH_GATE, "ffn_gate_shexp.weight") X(SH_UP, "ffn_up_shexp.weight") X(SH_DOWN, "ffn_down_shexp.weight") X(SH_VEC, "ffn_gate_inp_shexp.weight") \
    X(HC_ATTN, "hc_attn_norm.weight") X(HC_ATTN_DOWN, "hc_attn_down_inject.weight") X(HC_ATTN_UP, "hc_attn_up.weight") X(HC_FFN, "hc_ffn_norm.weight") X(HC_FFN_DOWN, "hc_ffn_down_inject.weight") X(HC_FFN_UP, "hc_ffn_up.weight") \
    X(PLE_KEY, "ple_key.weight") X(PLE_VALUE, "ple_value.weight") X(PLE_NORM_KEY, "ple_norm_key.weight") X(PLE_NORM_QUERY, "ple_norm_query.weight") X(PLE_NORM_CONV, "ple_norm_conv.weight") X(PLE_CONV, "ple_conv1d.weight") \
    X(HC_ATTN_READ, "hc_attn_read.weight") X(HC_ATTN_WRITE, "hc_attn_write.weight") X(HC_ATTN_MIX, "hc_attn_mix.weight") X(HC_FFN_READ, "hc_ffn_read.weight") X(HC_FFN_WRITE, "hc_ffn_write.weight") X(HC_FFN_MIX, "hc_ffn_mix.weight") X(HC_EXP_READ, "hc_moe_read.weight") \
    X(A_WEIGHT, "ssm_a.weight") X(EXP_IN_NORM, "ffn_pre_exp_norm.weight") X(LATENT_DOWN, "ffn_latent_down.weight") X(LATENT_UP, "ffn_latent_up.weight") X(LATENT_NORM, "ffn_routed_norm.weight") \
    X(IDX_QB, "indexer.attn_q_b.weight") X(IDX_KB, "indexer.attn_k.weight") X(IDX_PROJ, "indexer.proj.weight") X(IDX_Q_NORM_BIAS, "indexer.q_norm.bias") X(IDX_K_NORM_BIAS, "indexer.k_norm.bias")
#define MI_X(role, name) MI_T_##role,
enum { MI_T_NONE = -1, MI_TENSORS(MI_X) MI_T_N };
#undef MI_X
struct mi_matrix { uint32_t k, r, n, type; }; /* inputs, outputs, how many; the GGUF's format. k 0: not there */
struct mi_layer { uint32_t heads, kv_heads, ffn, window, recurrent, exp_ffn; struct mi_matrix t[MI_T_N]; }; /* window: attention sees only the last positions */
/* The first draft layer (MTP): from the values inside the model at one token and the token after it, it guesses the token after that. It is a layer like the others, lay[layers], behind
 * eh (norm(embedding), norm(values)). out, map: an output matrix of its own for fewer tokens, and which tokens of the model those are */
struct mi_draft { struct mi_matrix eh, e_norm, h_norm, norm, hc_norm, hc_down, hc_up, out, map; uint32_t part; int odd; char odd_name[96]; };
struct model_info {
    char arch[32], name[96];
    uint32_t layers, extra;      /* decoder layers; extra: draft layers after them */
    struct mi_draft draft;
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
    /* for model_steps.h: every size of every layer. 0 where the file says nothing */
    struct mi_layer lay[256];
    uint32_t key_len_swa, rope_dim, rope_dim_swa, window, conv_len, ssm_conv, ssm_state, ssm_groups, ssm_rank, hc_rank, gating, shared_kv, has_output, rope_freqs; /* rope_freqs: length of the table that divides the frequencies of positions, 0: none */
    double theta_swa, softcap, logit_scale; /* of the scores, before their cap; 0: none */
    uint32_t in_len;             /* embedding_length_per_layer_input: numbers a layer gets of every token besides the residual; 0: none */
    struct mi_matrix in_table, in_proj, in_norm; /* what they are made from: rows of all layers by token, the same number from the embedding, and the norm of those */
    uint32_t value_len;          /* attention.value_length, 0: not said */
    uint32_t ssm_inner, latent, exp_shared, idx_heads, idx_len, idx_top, head_read; /* GDN: values of all heads, 0: not said; experts: numbers they work in, 0: the model's width; shared ones; the indexer's heads, their size, rows it picks; streams that hc_head_read.weight reads */
    double exp_scale, decay_min; /* factor of the experts' weights, 0: not said; the least logarithm of GDN's decay, 0: none */
    uint32_t exp_norm, bias_logits; float idx_eps; /* the experts' weights are made to sum up to 1; the router's bias is added to its results before the sigmoid (router_bias_space); epsilon of norms with a mean */
    int unread; char unread_names[400]; /* settings of the architecture that nothing here reads and that may change the calculation: how many, and their names with a blank after each */
    int strays;                  /* tensors without a role here, of layers or outside them, and the first of them */
    char stray[96];
};
const char *mi_tensor_name(int role);
int  mi_read(const char *gguf, struct model_info *m, char *err, size_t cap); /* 0; -1: not a readable GGUF */
enum { MI_DRAFT_NONE, MI_DRAFT_INSIDE, MI_DRAFT_ALONE }; /* no draft layer; one in the model's own file; a file with nothing else, a head to use with another file */
int  mi_draft_in(const struct model_info *m);
int  mi_draft_fits(const struct model_info *head, const struct model_info *m, char *why, size_t cap); /* 1: the draft layer of `head` was made for models of this shape */
void mi_print(const struct model_info *m, void *file);
#endif
