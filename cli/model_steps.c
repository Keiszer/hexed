/* The list of steps of a model. See model_steps.h. */
#include <math.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "model_steps.h"

/* what the files do not say; the rest is read. Taken from llama.cpp b12977, src/models */
static const struct { const char *arch; struct ms_rules r; } TRAITS[] = {
    { "qwen3",    { .act = MS_SILU } }, { "qwen35", { .act = MS_SILU, .bytes = MS_BYTES_GDN | MS_BYTES_ATTENTION /* Qwen3.8-27B, 2026-12-30: KLD 0.005 after 16,128 tokens, docs/development.md */ } }, { "qwen4exp", { .act = MS_SILU, .gdn_gate = MS_SIGMOID } },
    { "lfm2",     { .act = MS_SILU } }, { "lfm2moe", { .act = MS_SILU } }, { "lfm3", { .act = MS_SILU } },
    { "qwen2",    { .act = MS_SILU } },
    { "gemma4",   { .act = MS_GELU, .emb_sqrt = 1, .value_norm = 1, .router_own = 1, .scale = 1.0 } },
    { "muse-glimmer", { .act = MS_SILU, .pairs = 1, .emb_sqrt = 2, .window_pos = 1, .eps_out = 8 } },
    { "nemochonk", { .act = MS_RELU2, .window_pos = 2 } }, /* llama.cpp b13805 */
};
static const struct ms_rules *in_table(const char *arch) { for (size_t i = 0; i < sizeof TRAITS / sizeof *TRAITS; i++) if (!strcmp(TRAITS[i].arch, arch)) return &TRAITS[i].r; return NULL; }
int ms_known(const char *arch) { return in_table(arch) != NULL; }
int ms_rules_read(const char *t, struct ms_rules *r, char *why, size_t cap) {
    memset(r, 0, sizeof *r); r->act = MS_SILU; strcpy(r->unused, " "); int first = 1;
    static const struct { const char *k, *v; size_t at; int to; } W[] = { {"activation", "silu", offsetof(struct ms_rules, act), MS_SILU}, {"activation", "gelu", offsetof(struct ms_rules, act), MS_GELU}, {"activation", "relu2", offsetof(struct ms_rules, act), MS_RELU2}, {"gdn", "silu", offsetof(struct ms_rules, gdn_gate), 0}, {"gdn", "sigmoid", offsetof(struct ms_rules, gdn_gate), MS_SIGMOID}, {"embeddings", "plain", offsetof(struct ms_rules, emb_sqrt), 0}, {"embeddings", "sqrt", offsetof(struct ms_rules, emb_sqrt), 1}, {"embeddings", "normed", offsetof(struct ms_rules, emb_sqrt), 2}, {"positions", "all", offsetof(struct ms_rules, window_pos), 0}, {"positions", "window", offsetof(struct ms_rules, window_pos), 1}, {"positions", "none", offsetof(struct ms_rules, window_pos), 2}, {"after", "same", offsetof(struct ms_rules, eps_out), 0}, {"after", "1e-8", offsetof(struct ms_rules, eps_out), 8},
        {"positions", "halves", offsetof(struct ms_rules, pairs), 0}, {"positions", "pairs", offsetof(struct ms_rules, pairs), 1}, {"values", "plain", offsetof(struct ms_rules, value_norm), 0}, {"values", "normed", offsetof(struct ms_rules, value_norm), 1}, {"router", "input", offsetof(struct ms_rules, router_own), 0}, {"router", "own", offsetof(struct ms_rules, router_own), 1},
        {"bytes", "no", offsetof(struct ms_rules, bytes), 0}, {"bytes", "gdn", offsetof(struct ms_rules, bytes), MS_BYTES_GDN}, {"bytes", "attention", offsetof(struct ms_rules, bytes), MS_BYTES_ATTENTION}, {"bytes", "gdn+attention", offsetof(struct ms_rules, bytes), MS_BYTES_GDN | MS_BYTES_ATTENTION} };
    for (;; first = 0) {
        for (;;) { t += strspn(t, " ,\t\r\n"); if (*t != '#') break; t += strcspn(t, "\n"); }
        if (!*t) return 0;
        char w[160]; const size_t n = strcspn(t, " ,\t\r\n#"); if (n >= sizeof w) { snprintf(why, cap, "a rule is too long: %.40s", t); return -1; } memcpy(w, t, n); w[n] = 0; t += n;
        char *v = strchr(w, '='); if (!v || !v[1]) { snprintf(why, cap, "%s: a rule is NAME=VALUE", w); return -1; } *v++ = 0; size_t i = 0;
        if (!strcmp(w, "like")) { const struct ms_rules *q = in_table(v); if (!q) { snprintf(why, cap, "like=%s: its rules are not known here", v); return -1; } if (!first) { snprintf(why, cap, "like= must be the first rule"); return -1; } *r = *q; strcpy(r->unused, " "); continue; }
        if (!strcmp(w, "unused")) { if (strlen(r->unused) + strlen(v) + 2 > sizeof r->unused) { snprintf(why, cap, "too many unused="); return -1; } strcat(r->unused, v); strcat(r->unused, " "); continue; }
        if (!strcmp(w, "scores")) { char *e; r->scale = strcmp(v, "head") ? strtod(v, &e) : 0; if (strcmp(v, "head") && (*e || !(r->scale > 0 && r->scale <= 1))) { snprintf(why, cap, "scores=%s: head, or a factor up to 1", v); return -1; } continue; }
        while (i < sizeof W / sizeof *W && (strcmp(W[i].k, w) || strcmp(W[i].v, v))) i++;
        if (i == sizeof W / sizeof *W) { snprintf(why, cap, "%s=%s: no such rule (activation, gdn, embeddings, positions, after, scores, values, router, bytes, like, unused)", w, v); return -1; }
        *(int *)((char *)r + W[i].at) = W[i].to;
    }
}

struct build { const struct model_info *m; struct ms_list *l; uint32_t layer; uint64_t used[2]; int bad; };

static int fail(struct build *b, const char *f, ...) {
    if (b->bad) return -1;
    va_list a; va_start(a, f); vsnprintf(b->l->why, sizeof b->l->why, f, a); va_end(a);
    b->bad = 1; return -1;
}
static const struct mi_matrix *mat(const struct build *b, int t) { return &b->m->lay[b->layer].t[t]; }
static int has(const struct build *b, int t) { return mat(b, t)->k != 0; }
static void use(struct build *b, int t) { b->used[t >> 6] |= 1ull << (t & 63); }
/* the tensor must be there with exactly this shape: k inputs, r outputs, n of them */
static void need(struct build *b, int t, uint64_t k, uint64_t r, uint64_t n) {
    const struct mi_matrix *x = mat(b, t); use(b, t);
    if (!x->k) fail(b, "layer %u has no %s", b->layer, mi_tensor_name(t));
    else if (x->k != k || x->r != r || x->n != n)
        fail(b, "layer %u: %s is %u x %u x %u, its settings ask for %llu x %llu x %llu", b->layer, mi_tensor_name(t), x->k, x->r, x->n, (unsigned long long)k, (unsigned long long)r, (unsigned long long)n);
}
static int norm(struct build *b, int t) { if (!has(b, t)) return MI_T_NONE; need(b, t, b->m->dim, 1, 1); return t; }
static struct ms_step *push(struct build *b, uint32_t kind) {
    if (b->l->n == MS_MAX) { fail(b, "more than %d steps", MS_MAX); return &b->l->step[MS_MAX - 1]; }
    struct ms_step *s = &b->l->step[b->l->n++]; memset(s, 0, sizeof *s);
    s->kind = kind; s->layer = b->layer; s->norm_in = s->norm_out = MI_T_NONE; return s;
}

static void attention(struct build *b, const struct ms_rules *q, struct ms_step *s) {
    const struct model_info *m = b->m; const struct mi_layer *y = &m->lay[b->layer]; const uint64_t D = m->dim;
    const int win = y->window != 0;
    s->heads = y->heads; s->kv_heads = y->kv_heads;
    s->head = win && m->key_len_swa ? m->key_len_swa : m->key_len ? m->key_len : y->heads ? m->dim / y->heads : 0;
    s->rot = win && m->rope_dim_swa ? m->rope_dim_swa : m->rope_dim && m->rope_dim <= s->head ? m->rope_dim : s->head;
    s->theta = win && m->theta_swa > 0 ? m->theta_swa : m->theta;
    if (!s->heads || !s->kv_heads || !s->head) { fail(b, "layer %u: attention without a number of heads", b->layer); return; }
    if (s->heads % s->kv_heads) { fail(b, "layer %u: %u heads cannot share %u key/value heads", b->layer, s->heads, s->kv_heads); return; }
    if (s->rot % 2 || s->rot > s->head) { fail(b, "layer %u: %u rotated values in a head of %u", b->layer, s->rot, s->head); return; }
    if (!(s->theta > 0)) { fail(b, "it does not say the base of its positions"); return; }
    if (win) { if (!m->window) { fail(b, "layer %u has a window, but its size is missing", b->layer); return; } s->flags |= MS_WINDOW; s->window = m->window; }
    if (m->rope_freqs && !win) { if (m->rope_freqs != s->rot / 2) { fail(b, "rope_freqs.weight has %u values, a head of layer %u needs %u", m->rope_freqs, b->layer, s->rot / 2); return; } s->flags |= MS_FREQS; } /* layers with a window have the plain frequencies */
    const uint64_t Q = (uint64_t)s->heads * s->head, V = (uint64_t)s->kv_heads * s->head;
    s->gate = mat(b, MI_T_Q)->r == 2 * Q ? MS_GATE_VALUE : has(b, MI_T_GATE) && mat(b, MI_T_GATE)->r == Q ? MS_GATE_OWN : has(b, MI_T_GATE) ? MS_GATE_HEAD : MS_GATE_NONE;
    need(b, MI_T_Q, D, s->gate == MS_GATE_VALUE ? 2 * Q : Q, 1); if (m->shared_kv && b->layer >= m->layers - m->shared_kv) { /* the last layer before them that has a cache, with a window or without as this one */
        uint32_t l = m->layers - m->shared_kv; while (l && !m->lay[l - 1u].window != !win) l--; if (!l) { fail(b, "layer %u reads the keys and values of another layer, but none before has them", b->layer); return; }
        s->source = l - 1u; s->flags |= MS_CACHE_OF; const struct mi_layer *o = &m->lay[s->source]; if (o->t[MI_T_CONV1D].k || o->t[MI_T_SC_CONV].k || o->heads != y->heads || o->kv_heads != y->kv_heads) { fail(b, "layer %u cannot read the keys and values of layer %u", b->layer, s->source); return; }
        for (int t = MI_T_K; t <= MI_T_V; t++) use(b, t); use(b, MI_T_K_NORM); /* the file may have them; nothing reads them */
    } else {
    need(b, MI_T_K, D, V, 1); if (!has(b, MI_T_V) && q->value_norm) s->flags |= MS_VALUE_KEY; else need(b, MI_T_V, D, V, 1); } need(b, MI_T_O, Q, D, 1);
    if (s->gate == MS_GATE_HEAD) need(b, MI_T_GATE, D, s->heads, 1); if (s->gate == MS_GATE_OWN) need(b, MI_T_GATE, D, Q, 1); if (q->window_pos == 2 || (q->window_pos && !win)) s->theta = 0;
    if (!has(b, MI_T_Q_NORM) && !has(b, MI_T_K_NORM)) s->flags |= MS_PLAIN_QK; else { need(b, MI_T_Q_NORM, s->head, 1, 1); if (!(s->flags & MS_CACHE_OF)) need(b, MI_T_K_NORM, s->head, 1, 1); }
    if (m->value_len && m->value_len != (m->key_len ? m->key_len : s->head)) { fail(b, "values of %u beside keys of %u", m->value_len, m->key_len ? m->key_len : s->head); return; }
    if (q->pairs) s->flags |= MS_PAIRS;
    if (has(b, MI_T_Q_BIAS) || has(b, MI_T_K_BIAS) || has(b, MI_T_V_BIAS)) { s->flags |= MS_BIAS; need(b, MI_T_Q_BIAS, Q, 1, 1); need(b, MI_T_K_BIAS, V, 1, 1); need(b, MI_T_V_BIAS, V, 1, 1); }
    s->scale = q->scale > 0 ? q->scale : 1.0 / sqrt((double)s->head);
    if (q->value_norm) s->flags |= MS_VALUE_NORM;
    if (has(b, MI_T_IDX_Q)) { /* the engine's indexer has fixed sizes, which it checks itself */
        s->flags |= MS_INDEXER; use(b, MI_T_IDX_Q);
        const int t[3] = { MI_T_IDX_K, MI_T_IDX_Q_NORM, MI_T_IDX_K_NORM }; for (int i = 0; i < 3; i++) { use(b, t[i]); if (!has(b, t[i])) fail(b, "layer %u has no %s", b->layer, mi_tensor_name(t[i])); }
    }
    if (has(b, MI_T_IDX_QB)) { const uint64_t h = m->idx_heads, d = m->idx_len; s->flags |= MS_INDEXER | MS_IDX_WEIGHTS; s->idx_heads = m->idx_heads; s->idx_len = m->idx_len; s->idx_top = m->idx_top; if (!h || !d || !m->idx_top || !(m->idx_eps > 0)) { fail(b, "it does not say the sizes of its indexer"); return; }
        need(b, MI_T_IDX_QB, D, h * d, 1); need(b, MI_T_IDX_KB, D, d, 1); need(b, MI_T_IDX_PROJ, D, h, 1); need(b, MI_T_IDX_Q_NORM, D, 1, 1); need(b, MI_T_IDX_Q_NORM_BIAS, D, 1, 1); need(b, MI_T_IDX_K_NORM, d, 1, 1); need(b, MI_T_IDX_K_NORM_BIAS, d, 1, 1); }
}
/* GDN with queries, keys and values in matrices of their own, and more than one update of the state a token. The matrices' shapes say how many */
static void gdn_updates(struct build *b, struct ms_step *s) {
    const struct model_info *m = b->m; const uint64_t D = m->dim, h = m->ssm_groups, K = h * m->ssm_state, V = m->ssm_inner, r = K ? mat(b, MI_T_K)->r / K : 0;
    s->flags |= MS_SPLIT_IN | MS_GATE_FIRST; s->heads = s->kv_heads = m->ssm_groups; s->head = m->ssm_state; s->kernel = m->ssm_conv; s->updates = (uint32_t)r; s->decay_min = m->decay_min; s->eps = 1e-6; /* the file has only that of the layers' norms */
    if (!K || !V || V % h || !r || r > 8 || m->ssm_rank != h || s->kernel < 2) { fail(b, "it does not say the sizes of its GDN layers"); return; }
    if (m->decay_min > 0) { fail(b, "a decay above 1 (%g)", m->decay_min); return; }
    s->value = (uint32_t)(V / h); if (s->value > s->head) { fail(b, "GDN: values of %u beside keys of %u", s->value, s->head); return; }
    need(b, MI_T_Q, D, K, 1); need(b, MI_T_K, D, r * K, 1); need(b, MI_T_V, D, r * V, 1); need(b, MI_T_GATE, D, V, 1); need(b, MI_T_O, V, D, 1); need(b, MI_T_ALPHA, D, h, 1); need(b, MI_T_BETA, D, h * r, 1);
    need(b, MI_T_CONV1D, s->kernel, K + r * (K + V), 1); need(b, MI_T_DT, h, 1, 1); need(b, MI_T_A_WEIGHT, h, 1, 1); need(b, MI_T_SSM_NORM, V, 1, 1);
}
static void gdn(struct build *b, struct ms_step *s) {
    const struct model_info *m = b->m; const uint64_t D = m->dim, h = m->ssm_state, K = m->ssm_groups * h, V = m->ssm_rank * h;
    s->heads = m->ssm_rank; s->kv_heads = m->ssm_groups; s->head = s->value = m->ssm_state; s->kernel = m->ssm_conv; s->updates = 1;
    if (!K || !V || s->kernel < 2) { fail(b, "it does not say the sizes of its GDN layers"); return; }
    if (s->heads % s->kv_heads) { fail(b, "GDN: %u value heads cannot share %u key heads", s->heads, s->kv_heads); return; }
    if (has(b, MI_T_QKVZ)) need(b, MI_T_QKVZ, D, 2 * K + 2 * V, 1); else { s->flags |= MS_SPLIT_IN; need(b, MI_T_QKV, D, 2 * K + V, 1); need(b, MI_T_GATE, D, V, 1); }
    if (has(b, MI_T_BETA_ALPHA)) need(b, MI_T_BETA_ALPHA, D, 2 * m->ssm_rank, 1); else { s->flags |= MS_SPLIT_IN; need(b, MI_T_BETA, D, m->ssm_rank, 1); need(b, MI_T_ALPHA, D, m->ssm_rank, 1); }
    need(b, MI_T_CONV1D, s->kernel, 2 * K + V, 1); need(b, MI_T_DT, m->ssm_rank, 1, 1); need(b, MI_T_A, m->ssm_rank, 1, 1); need(b, MI_T_SSM_NORM, h, 1, 1); need(b, MI_T_SSM_OUT, V, D, 1);
}
static void dense(struct build *b, const struct ms_rules *q, struct ms_step *s) {
    const uint64_t D = b->m->dim; s->act = q->act; s->width = b->m->lay[b->layer].ffn;
    if (!s->width) { fail(b, "it does not say the width of its dense layers"); return; }
    if (q->act == MS_RELU2) s->flags |= MS_NO_GATE; else need(b, MI_T_FFN_GATE, D, s->width, 1);
    need(b, MI_T_FFN_UP, D, s->width, 1); need(b, MI_T_FFN_DOWN, s->width, D, 1);
}
/* experts that work in fewer numbers than the model is wide, without gate matrices */
static void experts_latent(struct build *b, struct ms_step *s) {
    const struct model_info *m = b->m; const uint64_t D = m->dim, L = m->latent; s->flags |= MS_LATENT | MS_NO_GATE; s->latent = m->latent; s->width = m->lay[b->layer].exp_ffn; s->weight = m->exp_scale > 0 ? m->exp_scale : 1.0; if (m->exp_norm) s->flags |= MS_WEIGHTS_ONE;
    if (!s->width) { fail(b, "layer %u has experts, but it says their width is 0", b->layer); return; }
    if (s->act != MS_RELU2) { fail(b, "experts without gates, but with the activation of those that have them"); return; }
    if (m->bias_logits) { fail(b, "the router's bias is added in a way that is not known here"); return; }
    if (m->exp_shared > 1) { fail(b, "%u shared experts", m->exp_shared); return; }
    need(b, MI_T_ROUTER, D, s->experts, 1); need(b, MI_T_LATENT_DOWN, D, L, 1); need(b, MI_T_LATENT_UP, L, D, 1); need(b, MI_T_LATENT_NORM, L, 1, 1); need(b, MI_T_EXP_UP, L, s->width, s->experts); need(b, MI_T_EXP_DOWN, s->width, L, s->experts);
    if (has(b, MI_T_ROUTER_BIAS)) { s->flags |= MS_ROUTER_BIAS; need(b, MI_T_ROUTER_BIAS, s->experts, 1, 1); }
    if (m->exp_shared) { s->flags |= MS_SHARED; s->shared = s->width; need(b, MI_T_SH_UP, D, s->shared, 1); need(b, MI_T_SH_DOWN, s->shared, D, 1); }
    if (has(b, MI_T_HC_EXP_READ)) { s->flags |= MS_EARLY; need(b, MI_T_HC_EXP_READ, m->hc, 1, 1); need(b, MI_T_EXP_IN_NORM, D, 1, 1); }
}
static void experts(struct build *b, const struct ms_rules *q, struct ms_step *s) {
    const struct model_info *m = b->m; const uint64_t D = m->dim; s->act = q->act; s->width = m->moe_ffn; s->experts = m->experts; s->used = m->experts_used; s->sigmoid = m->gating == 2;
    if (!s->experts || !s->used || s->used > s->experts || !s->width) { fail(b, "experts: %u of width %u, %u a token, cannot be", s->experts, s->width, s->used); return; }
    if (m->gating > 2) { fail(b, "it weights its experts in a way that is not known here (%u)", m->gating); return; }
    if (m->latent) { experts_latent(b, s); return; }
    if (m->exp_scale > 0 && m->exp_scale != 1) { fail(b, "the weights of its experts times %g", m->exp_scale); return; }
    need(b, MI_T_ROUTER, D, s->experts, 1); if (has(b, MI_T_EXP_GATE_UP)) { s->flags |= MS_FUSED; need(b, MI_T_EXP_GATE_UP, D, 2u * s->width, s->experts); } else { need(b, MI_T_EXP_GATE, D, s->width, s->experts); need(b, MI_T_EXP_UP, D, s->width, s->experts); }
    if (has(b, MI_T_EXP_SCALE)) { s->flags |= MS_EXP_SCALE; need(b, MI_T_EXP_SCALE, s->experts, 1, 1); }
    need(b, MI_T_EXP_DOWN, s->width, D, s->experts);
    if (has(b, MI_T_ROUTER_BIAS)) { s->flags |= MS_ROUTER_BIAS; need(b, MI_T_ROUTER_BIAS, s->experts, 1, 1); }
    if (q->router_own) { s->flags |= MS_ROUTER_OWN; need(b, MI_T_ROUTER_SCALE, D, 1, 1); }
    if (has(b, MI_T_SH_GATE)) { s->flags |= MS_SHARED; s->shared = m->shexp_ffn; need(b, MI_T_SH_GATE, D, s->shared, 1); need(b, MI_T_SH_UP, D, s->shared, 1); need(b, MI_T_SH_DOWN, s->shared, D, 1); need(b, MI_T_SH_VEC, D, 1, 1); }
}
static void mix(struct build *b, int first) { /* a hyper-connection mix: norm, down with the scatter weights, up */
    const uint64_t S = (uint64_t)b->m->hc * b->m->dim, L = b->m->hc_rank; if (!L) { fail(b, "it does not say the size of its hyper-connections"); return; }
    need(b, first, S, 1, 1); need(b, first + 1, S, L + b->m->hc, 1); need(b, first + 2, L, S, 1);
}

/* streams mixed by fixed numbers: read, write, mix */
static void mixed(struct build *b, struct ms_step *s, int first) { const uint32_t n = b->m->hc; s->flags |= MS_STREAMS | MS_MIXED; need(b, first, n, 1, 1); need(b, first + 1, n, 1, 1); need(b, first + 2, n, n, 1); }

static int m_in(const struct build *b) { return b->m->in_len != 0; }
static void layer(struct build *b, const struct ms_rules *q) {
    const int fixed = b->m->hc > 1 && has(b, MI_T_HC_ATTN_READ), streams = b->m->hc > 1 && !fixed;
    if (has(b, MI_T_PLE_KEY)) { push(b, MS_ENGRAM); for (int t = MI_T_PLE_KEY; t <= MI_T_PLE_CONV; t++) { use(b, t); if (!has(b, t)) fail(b, "layer %u has no %s", b->layer, mi_tensor_name(t)); } }
    /* the mixer of positions: exactly one */
    const int g = has(b, MI_T_CONV1D), a = has(b, MI_T_Q) && !(g && !has(b, MI_T_QKV) && !has(b, MI_T_QKVZ)), c = has(b, MI_T_SC_CONV);
    if (g + a + c != 1) { fail(b, g + a + c ? "layer %u has more than one of attention, GDN and convolution" : "layer %u has neither attention nor GDN nor a convolution", b->layer); return; }
    struct ms_step *s = push(b, g ? MS_GDN : a ? MS_ATTENTION : MS_CONV);
    if (g) { if (has(b, MI_T_Q)) gdn_updates(b, s); else gdn(b, s); s->act = q->gdn_gate ? q->gdn_gate : MS_SILU; } else if (a) attention(b, q, s);
    else { const uint64_t D = b->m->dim; s->kernel = b->m->conv_len; if (s->kernel < 2) { fail(b, "it does not say how long its convolutions are"); return; }
        need(b, MI_T_SC_CONV, s->kernel, D, 1); need(b, MI_T_SC_IN, D, 3 * D, 1); need(b, MI_T_SC_OUT, D, D, 1); }
    s->flags |= MS_ADD;
    /* post_attention_norm stands behind the mixer if the next part has a norm of its own, else it is that part's */
    const int own = has(b, MI_T_FFN_NORM), after = has(b, MI_T_POST_ATTN_NORM);
    if (streams) { s->flags |= MS_STREAMS; mix(b, MI_T_HC_ATTN); }
    else { s->norm_in = norm(b, MI_T_ATTN_NORM); if (s->norm_in < 0) fail(b, "layer %u has no %s", b->layer, mi_tensor_name(MI_T_ATTN_NORM)); if (own && after) s->norm_out = norm(b, MI_T_POST_ATTN_NORM); if (fixed) mixed(b, s, MI_T_HC_ATTN_READ); }
    if (fixed && !own && !b->m->lay[b->layer].ffn && !b->m->lay[b->layer].exp_ffn) goto out; /* the file says that nothing follows */
    const int in = streams ? MI_T_NONE : own ? norm(b, MI_T_FFN_NORM) : norm(b, MI_T_POST_ATTN_NORM);
    if (!streams && in < 0) { fail(b, "layer %u has no %s", b->layer, mi_tensor_name(MI_T_FFN_NORM)); return; }
    const int d = has(b, MI_T_FFN_UP), e = has(b, MI_T_EXP_UP) || has(b, MI_T_EXP_GATE_UP); struct ms_step *z;
    if (!d && !e) { fail(b, "layer %u has neither a dense part nor experts", b->layer); return; }
    if (d && e) { /* side by side, each with its norms, then one for the sum */
        if (streams || fixed) { fail(b, "layer %u: a dense part beside experts, with hyper-connections", b->layer); return; }
        z = push(b, MS_DENSE); dense(b, q, z); z->norm_in = in; z->norm_out = norm(b, MI_T_POST_FFN_NORM_1);
        z = push(b, MS_EXPERTS); experts(b, q, z); z->norm_in = norm(b, MI_T_PRE_FFN_NORM_2); if (z->norm_in < 0) fail(b, "layer %u has no %s", b->layer, mi_tensor_name(MI_T_PRE_FFN_NORM_2)); z->norm_out = norm(b, MI_T_POST_FFN_NORM_2);
        z = push(b, MS_SUM);
    } else { z = push(b, d ? MS_DENSE : MS_EXPERTS); if (d) dense(b, q, z); else experts(b, q, z); z->norm_in = in; }
    z->flags |= MS_ADD; if (streams) { z->flags |= MS_STREAMS; mix(b, MI_T_HC_FFN); } else z->norm_out = norm(b, MI_T_POST_FFN_NORM); if (fixed) mixed(b, z, MI_T_HC_FFN_READ);
    if (m_in(b)) { if (streams) { fail(b, "layer %u: an input of its own, with hyper-connections", b->layer); return; } z = push(b, MS_INPUT); z->act = q->act; z->width = b->m->in_len; need(b, MI_T_IN_GATE, b->m->dim, z->width, 1); need(b, MI_T_IN_PROJ, z->width, b->m->dim, 1); z->norm_out = norm(b, MI_T_IN_NORM); z->flags |= MS_ADD; }
    if (has(b, MI_T_OUT_SCALE)) { need(b, MI_T_OUT_SCALE, 1, 1, 1); z->flags |= MS_SCALE; }
out:
    for (int t = 0; t < MI_T_N; t++) if (has(b, t) && !(b->used[t >> 6] >> (t & 63) & 1)) { fail(b, "layer %u: nothing here uses its %s", b->layer, mi_tensor_name(t)); return; }
}

int ms_add_draft(const struct model_info *m, const struct ms_rules *q, struct ms_list *l) {
    const uint32_t n = l->n, D = m->dim; struct build b = { m, l, m->layers, {0, 0}, 0 }; const struct mi_draft *d = &m->draft; if (!q) q = in_table(m->arch); l->draft = 0;
    if (mi_draft_in(m) != MI_DRAFT_INSIDE) return fail(&b, "the model's file has no draft layer");
    if (!q) return fail(&b, "architecture %s: its rules are not known here", m->arch);
    if (m->hc > 1 || d->hc_norm.k || d->hc_down.k || d->hc_up.k) return fail(&b, "draft layers of models with several streams are not built yet");
    if (d->out.k || d->map.k) return fail(&b, "a draft layer with an output matrix of its own is not built yet");
    if (m->in_len || m->shared_kv) return fail(&b, "a draft layer beside inputs or caches that layers share is not known here");
    if (d->odd) return fail(&b, "nothing here uses the draft layer's %s", d->odd_name);
    if (d->eh.k != 2u * D || d->eh.r != D || d->eh.n != 1u || d->e_norm.k != D || d->h_norm.k != D || (d->norm.k && d->norm.k != D)) return fail(&b, "the draft layer's matrix is %u x %u, its norms have %u and %u weights: not what a width of %u asks for", d->eh.k, d->eh.r, d->e_norm.k, d->h_norm.k, D);
    for (uint32_t i = 0; i < 2u; i++) { struct ms_step *s = push(&b, MS_JOIN); s->flags = MS_ADD; s->source = i; } /* of the embedding, of the values before: a matrix with twice the width of inputs would be too wide for the engine */ layer(&b, q);
    if (b.bad) { l->n = n; return -1; }
    l->draft = l->n - n; return 0;
}
int ms_build(const struct model_info *m, struct ms_list *l) { return ms_build_with(m, NULL, l); }
int ms_build_with(const struct model_info *m, const struct ms_rules *q, struct ms_list *l) {
    memset(l, 0, sizeof *l); struct build b = { m, l, 0, {0, 0}, 0 };
    if (!in_table(m->arch) && m->unread) { char w[402]; const char *p = m->unread_names; while (*p) { const size_t n = strcspn(p, " "); snprintf(w, sizeof w, " %.*s ", (int)n, p); if (!q || !strstr(q->unused, w)) return fail(&b, "architecture %s: nothing here reads its setting %.*s (%d such)", m->arch, (int)n, p, m->unread); p += n + 1; } }
    if (!q) q = in_table(m->arch); if (!q) return fail(&b, "architecture %s: its rules are not known here; give them (--rules), or let accept.py find them", m->arch[0] ? m->arch : "unnamed");
    if (!m->layers || !m->dim || !m->vocab) return fail(&b, "it does not say its layers, width or vocabulary");
    float eps; memcpy(&eps, &m->eps_bits, 4); if (!(eps > 0 && eps < 1)) return fail(&b, "it has no usable normalization epsilon");
    if (m->tensors + 1 < m->tensors_all) return fail(&b, "a part of the model is missing: %s", m->gone[0] ? m->gone : "the names of its files do not show which"); /* one: the engram table may lie elsewhere; a missing tensor of a layer is found below */
    if (m->strays) return fail(&b, "%d of its tensors are not known here, such as %s", m->strays, m->stray);
    if (m->head_read && m->head_read != m->hc) return fail(&b, "hc_head_read.weight reads %u of its %u streams", m->head_read, m->hc);
    if (m->hc > 1 && m->lay[0].t[MI_T_HC_ATTN_READ].k && !m->head_read) return fail(&b, "it does not say how its streams become one (hc_head_read.weight)");
    if (m->shared_kv >= m->layers) return fail(&b, "%u of its %u layers use the keys and values of others", m->shared_kv, m->layers);
    if (m->in_len) { const uint64_t all = (uint64_t)m->in_len * m->layers; if (m->in_table.k != all || m->in_table.r != m->vocab || m->in_proj.k != m->dim || m->in_proj.r != all || m->in_norm.k != m->in_len) return fail(&b, "the inputs of its layers, %u a token and layer: their table, matrix or norm is missing or has another size", m->in_len); l->in_len = m->in_len; }
    l->width = m->dim; l->vocab = m->vocab; l->layers = m->layers; l->streams = m->hc > 1 ? m->hc : 1; l->eps_bits = m->eps_bits; l->tied = !m->has_output;
    l->emb_norm = q->emb_sqrt == 2; l->eps_out = q->eps_out; l->bytes = q->bytes; l->logit_scale = m->logit_scale > 0 ? m->logit_scale : 1.0; l->emb_scale = q->emb_sqrt == 1 ? sqrt((double)m->dim) : 1.0; l->softcap = m->softcap;
    if (m->in_len) { struct ms_step *s = push(&b, MS_INPUTS); s->width = m->in_len; s->flags = MS_ADD; }
    for (b.layer = 0; b.layer < m->layers && !b.bad; b.layer++) { b.used[0] = b.used[1] = 0; layer(&b, q); }
    return b.bad ? -1 : 0;
}

static int alike(const struct ms_step *a, const struct ms_step *b) { struct ms_step x = *a; x.layer = b->layer; return !memcmp(&x, b, sizeof x); }
static const char *act_name(uint32_t a) { return a == MS_GELU ? "GELU" : a == MS_RELU2 ? "squared ReLU" : "SiLU"; }
static void one(FILE *f, const struct ms_step *s) {
    static const char *const kind[] = { "", "GDN", "attention", "experts", "dense", "convolution", "sum", "engram", "input of the layer", "inputs of all layers", "choice of experts", "joining" };
    fprintf(f, "%s", kind[s->kind]);
    if (s->kind == MS_ATTENTION) { fprintf(f, " %u x %u, %u for keys and values", s->heads, s->head, s->kv_heads); if (s->rot != s->head) fprintf(f, ", %u rotated", s->rot);
        if (s->flags & MS_WINDOW) fprintf(f, ", window %u", s->window); if (s->flags & MS_FREQS) fputs(", its own frequencies", f); if (s->flags & MS_CACHE_OF) fprintf(f, ", keys and values of layer %u", s->source); if (!(s->theta > 0)) fputs(", no positions", f); if (s->flags & MS_INDEXER) fputs(", indexer", f); if (s->flags & MS_IDX_WEIGHTS) fprintf(f, " of %u weighted heads beyond %u positions", s->idx_heads, s->idx_top); if (s->gate) fprintf(f, ", a gate a %s", s->gate == MS_GATE_HEAD ? "head" : "value"); if (s->flags & MS_VALUE_NORM) fputs(", values normalized", f); if (s->flags & MS_PLAIN_QK) fputs(", no norms of queries and keys", f); if (s->flags & MS_PAIRS) fputs(", positions in pairs", f); }
    else if (s->kind == MS_GDN) { fprintf(f, " %u value and %u key heads of %u, reach %u, %s gate%s", s->heads, s->kv_heads, s->head, s->kernel, s->act == MS_SIGMOID ? "sigmoid" : "SiLU", s->flags & MS_SPLIT_IN ? ", inputs in parts" : ""); if (s->updates > 1) fprintf(f, ", %u updates a token", s->updates); if (s->value != s->head) fprintf(f, ", values of %u", s->value); if (s->flags & MS_GATE_FIRST) fputs(", gate before the norm", f); }
    else if (s->kind == MS_CONV) fprintf(f, ", reach %u", s->kernel);
    else if (s->kind == MS_JOIN) fprintf(f, ", a token and the values before it");
    else if (s->kind == MS_INPUTS) fprintf(f, ", %u numbers each", s->width);
    else if (s->kind == MS_INPUT) fprintf(f, ", %u numbers, %s", s->width, act_name(s->act));
    else if (s->kind == MS_DENSE) fprintf(f, " %u, %s%s", s->width, act_name(s->act), s->flags & MS_NO_GATE ? ", no gate" : "");
    else if (s->kind == MS_EXPERTS) { fprintf(f, " %u of %u, width %u, %s", s->used, s->experts, s->width, act_name(s->act)); if (s->flags & MS_LATENT) fprintf(f, ", in %u numbers", s->latent); if (s->flags & MS_NO_GATE) fputs(", no gate", f); if (s->flags & MS_EARLY) fputs(", chosen before the mixer", f); if (s->weight > 0 && s->weight != 1) fprintf(f, ", weights times %.2f", s->weight); if (s->flags & MS_SHARED) fprintf(f, ", a shared one of %u", s->shared); if (s->flags & MS_ROUTER_BIAS) fputs(", biased router", f); if (s->flags & MS_ROUTER_OWN) fputs(", router with its own input", f); }
    if (s->flags & MS_MIXED) fputs(", streams by fixed numbers", f);
    if (s->norm_in >= 0) fputs(", norm before", f);
    if (s->norm_out >= 0) fputs(", norm after", f);
    if (!(s->flags & MS_ADD) && s->kind != MS_ENGRAM) fputs(", kept for the next", f);
    if (s->flags & MS_SCALE) fputs(", then a scale", f);
}
void ms_print(const struct ms_list *l, void *file) {
    FILE *f = file; if (l->why[0]) { fprintf(f, "steps      cannot be listed: %s\n", l->why); return; }
    fprintf(f, "steps      %u, width %u, %u residual stream%s%s", l->n, l->width, l->streams, l->streams > 1 ? "s" : "", l->tied ? ", output from the embedding table" : ""); if (l->softcap > 0) fprintf(f, ", scores capped at %g", l->softcap); if (l->emb_scale != 1) fprintf(f, ", embeddings times %.2f", l->emb_scale); if (l->emb_norm) fprintf(f, ", embeddings normalized"); if (l->logit_scale != 1) fprintf(f, ", scores times %.3f", l->logit_scale); if (l->eps_out) fprintf(f, ", 1e-%d in norms after", l->eps_out); if (l->bytes) fprintf(f, ", 8 bits for%s%s", l->bytes & MS_BYTES_GDN ? " GDN" : "", l->bytes & MS_BYTES_ATTENTION ? " attention" : ""); fputc('\n', f);
    for (uint32_t i = 0; i < l->n; i++) { /* each different step once, with how many layers have it */
        uint32_t k = 0, n = 0; while (k < i && !alike(&l->step[k], &l->step[i])) k++;
        if (k < i) continue;
        for (uint32_t j = i; j < l->n; j++) n += alike(&l->step[i], &l->step[j]);
        fprintf(f, "  %3u x    ", n); one(f, &l->step[i]); fputc('\n', f);
    }
}
#ifdef MS_MAIN
int main(int c, char **v) { int bad = 0, at = 1; static struct ms_rules r; char w[300]; const int own = c > 2 && !strcmp(v[1], "--rules"); if (own) { at = 3; if (ms_rules_read(v[2], &r, w, sizeof w)) { printf("%s\n", w); return 4; } } for (int i = at; i < c; i++) { static struct model_info m; static struct ms_list l; char e[4400]; if (mi_read(v[i], &m, e, sizeof e)) { printf("%s\n", e); bad = 2; continue; } if (ms_build_with(&m, own ? &r : NULL, &l)) bad = 3; ms_print(&l, stdout); if (!l.why[0] && mi_draft_in(&m) == MI_DRAFT_INSIDE) { if (ms_add_draft(&m, own ? &r : NULL, &l)) printf("draft layer  %s\n", l.why); else for (uint32_t k = l.n - l.draft; k < l.n; k++) { printf("draft layer  "); one(stdout, l.step + k); puts(""); } } } return bad; }
#endif
