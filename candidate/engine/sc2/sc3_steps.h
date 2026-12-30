#ifndef SC3_STEPS_H
#define SC3_STEPS_H
/* A model as a list of steps, for the DSP (SC3_STEPS, default OFF; host: cli/model_steps.h makes the list). For models with a plain residual; those with
 * hyper-connections keep struct sc3_chain_layer and its driver.
 *
 * With SC3_MA_FLAG_STEPS the table at chain_tab_off holds chain_n records of 32 bytes: a struct sc3_steps_head, then the steps in order. A step:
 *   y = norm_out(operation(norm_in(residual))); with SC3_STEP_ADD residual += y, then residual *= scale if there is one;
 *   without it y waits, and the next step's y is added to it before that one's own SC3_STEP_ADD (SC3_STEP_SUM: no operation, norm_out of what waits).
 * SC3_STEP_OUT, only as the last record and only with SC3_MA_FLAG_HEAD: norm_in for SC3_OP_QWEN4_HEAD, before the output matrix (header: head_desc, vocab x width). No request runs it as a step.
 * Needs sc3_session_layout.h before it. Everything here is plain C for both sides. */
#include <stdatomic.h>
#include <stdint.h>
#include <string.h>
#include "sc3_kv_rows.h"
#include "sc3_swap.h"
#ifdef __hexagon__
#include "sc3_pp_norm.h"
#include "sc3_pp_elem.h"
#include "sc3_pp_exps.h"
#include "sc3_pp_att.h"
#ifdef SC3_STEPS_MULTI
#include "sc3_pp_rows.h"
#endif
#include "sc3_moe_any.h"
#include "sc3_pp_gdn_any.h"
#endif
#define SC3_MA_FLAG_STEPS 262144u /* bit18; together with SC3_MA_FLAG_CHAIN, never with SC3_MA_FLAG_HC and what belongs to it: _PLE, _DF2 */
#define SC3_STEPS_MAGIC   0x53504553u
/* SC3_STEPS_MULTI (on for v81, set by build_sc3_session.sh; the host always knows it): several streams, layers without a gate, experts in fewer numbers that are chosen a step before, DeltaProduct, attention without positions. A library without it refuses their tables */
#if defined(SC3_STEPS_MULTI) || !defined(__hexagon__)
#define SC3_STEPS_KNOWS_MORE 1
#endif
#define SC3_STEPS_MAX     320u    /* records; a tick each in the rows of SC3_CHAIN_TICKS_OFF */
#define SC3_STEPS_WIDTH   8192u   /* the widest residual: one token's place is that of four streams of 2,048 */
#define SC3_STEPS_HEAD_NEXT (1u << 28) /* in K of a batch request of one token: its residual is also put where SC3_OP_QWEN4_HEAD reads it, so that both requests can be sent at once */
enum { SC3_STEP_GDN = 1, SC3_STEP_FA, SC3_STEP_MOE, SC3_STEP_SUM, SC3_STEP_DENSE, SC3_STEP_CONV, SC3_STEP_ATT, SC3_STEP_OUT, SC3_STEP_EXP, SC3_STEP_GDNX, SC3_STEP_IN, SC3_STEP_ROUTE /* only with SC3_STEPS_MULTI; the number is kept without it, too */, SC3_STEP_JOIN, SC3_STEP_KINDS }; /* GDNX: GDN of any size, struct sc3_gdnx_layer */
/* Kinds of steps whose matrices run in half precision in batches. The others, dense layers and experts, take weights of 8 bits an output (sc3_pp_int.h), about twice as fast on the matrix unit: Qwen3.8 reads 216 instead of 184 tokens/s,
 * KLD from llama.cpp 0.0029 instead of 0.0027. A short convolution multiplies results with each other: LFM3 0.146 instead of 0.007. Attention: LFM3 0.012, Gemma 4 26B 0.0041 instead of 0.0015, for 1 to 3 % of the time; GDN: Qwen3.8 0.0037, for 7 % (2026-12-27) */
#define SC3_STEPS_HALF    (~(1u << SC3_STEP_DENSE | 1u << SC3_STEP_EXP) & ((1u << SC3_STEP_KINDS) - 1u))
#define SC3_STEP_ADD      1u
#define SC3_STEP_EPS_OUT(n) ((uint32_t)(n) << 8) /* norm_out has the epsilon 10^-n, n 1 to 12; 0: that of eps_bits */
/* ticks of a batch request spent in feed-forward layers of one token, u32 each at SC3_PP_USE_OFF: choosing experts, before the stream, its phases (inputs, gate and up, products, down), after it, how many layers;
 * from 8 on in attention layers of one token: input matrices, before the threads, norms and turning, storing, pieces of the cache, joining, output matrix, how many layers;
 * 16: of the choice of experts, the matrix */
#define SC3_STEPS_TIMES   63u /* 58 to 61: a batch's experts in one stream, all vector threads together: inputs, unpacking, hidden values, results; 62: the matrix unit at work; 33: of one token, choosing the rows attention reads; from 34 on DeltaProduct of one token: input matrices, beta to convolution, state step, norm and gate, output matrix, how many layers;
 * from 40 on layers of experts of MORE than one token: the matrices before the choice, the choice, rows taken, gate and up, down, rows given, sorting and sums, waiting for the model file, how many experts, how many layers;
 * from 50 on attention of MORE than one token: choosing the rows, input matrices, attention itself, output matrix, how long a thread waited for the cache; with test bit 26 different rows that 32 neighbours read, how many such groups; how many layers;
 * with ONE token 42: of an SC3_STEP_ROUTE after its matrices, the scores to floats, 43: that and the choice, 44: counting the experts and asking for missing ones;
 * 17: of 12, how long a thread waited for data; 18: between two steps; of steps with an input from the host 19: the gate matrix, 20: the product, 21: the down matrix, 22: how many; 23 to 32: head_t */
#define SC3_STEPS_OF_BATCH 40u
#define SC3_STEP_NO_NORM  0xFFFFFFFFu
struct sc3_steps_tab { uint16_t at, n; }; /* rows from 128 at in arena 0 on */
#ifdef SC3_STEPS_KNOWS_MORE /* the same bytes: `more` is 0 in all other tables, and a library that does not know it finds more than 64 experts used */
struct sc3_steps_head { uint32_t magic, width; uint16_t n_steps; uint8_t used, more; struct sc3_steps_tab dense, conv, att, exp, gdn; };
#else
struct sc3_steps_head { uint32_t magic, width; uint16_t n_steps, used; struct sc3_steps_tab dense, conv, att, exp, gdn; }; /* used: experts a token of SC3_STEP_MOE uses, 0 without that kind; then the tables of the kinds that the header has no place for */
#endif
/* A check of guesses: a batch of up to SC3_STEPS_CHECK_M tokens with SC3_STEPS_CHECK in its mode, of which the text may keep fewer. Where the next request begins tells how many it has kept, from none to all;
 * that request has at most SC3_STEPS_CHECK_M tokens, too. Keys and values need nothing for it, a later row is written over them. States that cannot be counted back (GDN, convolutions) stay in memory without these
 * tokens, and what the tokens change waits at undo_off in the state's arena, behind the state, 128-aligned: a struct sc3_steps_undo, then the history and the inputs of the convolution, then for GDN the updates, as
 * lists of the kind that Quasar's engine has for its drafts (struct sc3_gdn_lazy). 0: no place, and a check is refused */
#define SC3_STEPS_CHECK    0x80000000u
#define SC3_STEPS_CHECK_M  8u
#define SC3_STEPS_UNDO_MARK "SC3-STEPS-UNDO-1: checks of guesses for GDN, DeltaProduct and convolutions" /* the loader looks for it in the library's file */
struct sc3_steps_undo { uint32_t pos, n, side, pad[29]; }; /* n tokens from pos on wait; 0: none. Who puts other states in place of these sets n to 0. side: which of the two sets of lists they are in */
#define SC3_STEPS_LIST_B   198912u /* a list: 8 updates of 32 heads */
#define SC3_STEPS_UNDO_PER(r)   (SC3_STEPS_CHECK_M / (r)) /* tokens a list has room for, with r updates a token */
#define SC3_STEPS_UNDO_LISTS(r) ((SC3_STEPS_CHECK_M + SC3_STEPS_UNDO_PER(r) - 1u) / SC3_STEPS_UNDO_PER(r))
#define SC3_STEPS_UNDO_ROWS(C)  (128ull + (3ull + SC3_STEPS_CHECK_M) * (C) * 2u) /* C channels in halves */
#define SC3_STEPS_UNDO_GDN(V)   (SC3_STEPS_UNDO_ROWS((32ull + (V)) * 128u) + 2ull * (((V) + 31u) / 32u) * SC3_STEPS_LIST_B)
#define SC3_STEPS_UNDO_GDP(H, r) (SC3_STEPS_UNDO_ROWS((H) * (128ull + (r) * 192ull)) + 2ull * SC3_STEPS_UNDO_LISTS(r) * SC3_STEPS_LIST_B)
#define SC3_STEPS_UNDO_CONV(len, W) (128ull + ((len) - 1ull + SC3_STEPS_CHECK_M) * (W) * 4u)
#if defined(SC3_STEPS_MULTI) && defined(SC3_PP_SMALL)
#define SC3_STEPS_UNDOES 1 /* this library can do it */
#endif
#if defined(SC3_STEPS_UNDOES) || !defined(__hexagon__)
static inline int sc3_steps_undo_ok(uint32_t off, uint64_t bytes, uint64_t behind, uint64_t size) { return !off || (!(off & 127u) && off >= behind && off + bytes <= size); }
#else
static inline int sc3_steps_undo_ok(uint32_t off, uint64_t bytes, uint64_t behind, uint64_t size) { return !off; }
#endif
#ifdef SC3_STEPS_KNOWS_MORE
#define SC3_STEPS_STREAMS  3u /* of `more`: how many streams, 0 or 1 for a plain residual. Stream j of a batch lies at SC3_PP_RES_OFF + j cap 8192, what waits in the fourth place. With SC3_STEPS_EMB the first step finds embeddings in the first stream alone and copies them to the others.
                               * Then a step's scale_bits is no factor but a place in its arena, 128-aligned: f32[16] = read [3], write [3], mix [3][3]. x = norm_in(read . S); with SC3_STEP_ADD S = mix S + write y^T. SC3_STEP_OUT reads, too: the last step's request leaves read . S in the first stream, for the output layer */
#define SC3_STEPS_EXP_MORE 4u /* behind the experts' table: a struct sc3_exp_more for each of its rows */
#define SC3_STEPS_GDN_MORE 8u /* behind the table of GDNX: a struct sc3_gdnx_more for each */
#define SC3_STEPS_EMB      16u /* with streams: the list has the model's first step. Without it another connection has made the streams */
#define SC3_STEPS_ATT_MORE 32u /* behind the table of attention: a struct sc3_att_more for each */
#define SC3_STEPS_MARK     "SC3-STEPS-MULTI-2: streams, DeltaProduct, early choice, choice of rows" /* the loader looks for it in the library's file */
#endif
#define SC3_STEPS_TAB(w0, tab) ((const void *)((const uint8_t *)(w0) + (tab).at * 128u))
static inline int sc3_steps_tab_ok(struct sc3_steps_tab t, uint32_t row) { return !t.n || (t.at * 128u >= sizeof(struct sc3_header) && t.at * 128u + (uint64_t)t.n * row <= 131072u); }
/* gate_desc SC3_STEP_NO_NORM: no gate, act (up x), then down; only with SC3_ACT_RELU2, and that only so.
 * act (gate x) times up x, then down. The three as hdr->desc[] indices: F x width twice, width x F */
/* up_desc SC3_STEP_NO_NORM: in its place stand numbers that every token brings along for this layer: in_row of them a token for all layers, this one's from in_at on (SC3_STEP_IN) */
struct sc3_dense_layer { uint32_t gate_desc, up_desc, down_desc, act, in_row, in_at, own /* sc3_steps_own_ok */, reserved; };
/* rows of gate and up that are more than padding: a width that is no multiple of 256 is filled up with rows of zeros, and nobody needs to load those. 0: none are */
static inline int sc3_steps_own_ok(uint32_t own, uint32_t F) { return !own || (own % 64u == 0u && own < F && F - own < 256u); }
/* SC3_STEP_JOIN, the first two steps of a draft layer (MTP): y = a matrix (index: its descriptor, width x width) times one half (arena: 0 or 1) of the row that the host has put at SC3_STEPS_IN_OFF for every token: f16[M][2 width], the normalized
 * embedding, then the normalized values the model ended with at the token before. Two matrices, as one may have at most SC3_DENSE_MAX inputs. They do not look at the residual, which the host has set to 0. The layer's other steps follow, all behind the model's own and before SC3_STEP_OUT; requests name
 * either the model's steps or these. Its scores come from SC3_OP_QWEN4_HEAD: a norm of its own is brought in by the host, which multiplies the residual by the quotient of the two norms' weights (all but a factor, which no norm and no argmax sees) */
#define SC3_STEPS_JOIN_MARK "SC3-STEPS-JOIN-1: draft layers" /* the loader looks for it in the library's file */
/* SC3_STEP_IN, only as the first record: makes those numbers while the residual is still the embedding. index: a matrix in_row x width; its result, normalized F numbers at a time (norm_out: F, not a place; eps_bits), times
 * the weights at norm_in (f32[F]), is added to what the host has put there for every token: f16[M][in_row] at SC3_STEPS_IN_OFF, room that is only used with several streams. Flags: SC3_STEP_ADD, nothing of it reaches the residual */
#define SC3_STEPS_IN_OFF(h, cap) (SC3_PP_RES_OFF(h, cap) + (uint64_t)(cap) * 16384u)
#define SC3_STEPS_IN_BYTES(cap)  ((uint64_t)(cap) * 24576u)
#define SC3_ACT_SILU 1u
#define SC3_ACT_GELU 2u /* the tanh form */
#define SC3_ACT_RELU2 3u /* (relu(16 tanh(x / 16)))^2 */
/* in: 3 width x width, the parts b, c, x; out[t] = c * sum of taps[k] (b x)[t - len + 1 + k]; then out. taps: f32[len][width], oldest first; state: f32[len - 1][width], zero at the start of a text */
struct sc3_conv_layer { uint32_t in_desc, out_desc, len, taps_arena, taps_off, state_arena, state_off, undo_off /* SC3_STEPS_CHECK */; };
/* attention over all earlier positions or a window of them (sc3_pp_att.h): q = heads x hd values, k and v = kv_heads x hd; norms f32[hd]; gate f32[heads][width] for a gate a head; rope f32[seq_max][rot], rot / 2 cosines and as many
 * sines a position; keys and values: SC3_ATT_PLANE bytes a key/value head, each. Every offset 128-aligned */
struct sc3_att_layer { uint32_t q_desc, k_desc, v_desc, o_desc, heads, kv_heads, hd, rot, window, gate, seq_max, eps_bits, scale_bits, w_arena, q_norm_off, k_norm_off, gate_off, rope_arena, rope_off, kv_arena, k_off, v_off, v_norm /* 1: values are normalized by their own size */, z_own /* 1, with SC3_ATT_GATE_VALUE: q has only the queries, the gates come from a matrix of their own */, z_desc, q_bias_off, k_bias_off, v_bias_off /* f32, one an output of that matrix, in w_arena; 0: none */, ring /* the caches have room for so many positions and start again from their beginning, 0: for seq_max; only with a window */, reads /* 1: no keys and values of its own (k_desc, v_desc and k_norm_off SC3_STEP_NO_NORM): it reads the caches at k_off and v_off, which an earlier step with the same sizes fills */, kv_type /* of both caches: SC3_KV_TYPES(keys, values) of SC3_KV_HALF (0) or SC3_KV_TILE* */, plain_keys /* 1: packed keys are cached as they are, not spread first (spread() in sc3_pp_att.c) */; };
#define SC3_ATT_GATE_NONE 0u
#define SC3_ATT_GATE_VALUE 1u /* q has 2 heads hd rows: the queries of all heads, then a gate for every value of the result */
#define SC3_ATT_GATE_HEAD 2u
#define SC3_ATT_PLANE(rows, hd, kind) ((uint64_t)((rows) + 31u) / 32u * ((hd) / 32u) * SC3_KV_TILE(kind))
_Static_assert(sizeof(struct sc3_att_layer) == 128, "table of attention");
_Static_assert(sizeof(struct sc3_dense_layer) == 32 && sizeof(struct sc3_conv_layer) == 32, "tables of the steps");
/* GDN (sc3_pp_gdn_any.h): 16 key heads and `heads` value heads of 128. qkv: (32 + heads) 128 x width, gate: heads 128 x width, ba: 2 heads, rounded up to 32, x width (beta's rows, then alpha's), out: width x heads 128.
 * taps f32[4][(32 + heads) 128], dt and a f32[heads] with room up to a multiple of 32, a below 0, norm f32[128]; history f32[3][(32 + heads) 128], state f32[heads][128][128], both zero at the start of a text. Every offset 128-aligned. After an error history and state are not usable */
struct sc3_gdnx_layer { uint32_t qkv_desc, gate_desc, ba_desc, out_desc, heads, eps_bits, w_arena, taps_off, dt_off, a_off, norm_off, state_arena, ring_off, state_off, gate, undo_off /* SC3_STEPS_CHECK */; };
#define SC3_GDN_GATE_SIGMOID 0u /* what the state step's normalized result is multiplied by: sigmoid of the gate matrix's values, or SiLU of them */
#define SC3_GDN_GATE_SILU    1u
_Static_assert(sizeof(struct sc3_gdnx_layer) == 64, "table of GDN layers of any size");
#define SC3_DENSE_MAX 9216u  /* gate x and up x of a token have 36,864 bytes in the batch area */
#define SC3_CONV_MAX_L 16u
/* n experts, each a dense layer of the same size; a token uses `used` of them (sc3_exp_route.h). Router: n x width; the others: n slices, one every stride_* bytes from the matrix's place on; bias: f32[n], or SC3_STEP_NO_NORM */
/* without a router (SC3_STEP_NO_NORM): n parts of one wide dense layer, n of them used, gating 0; every token takes all, each with weight 1 */
#define SC3_EXP_PART 6144u /* the most a part may be wide: gate x and up x of all tokens, their results and sums have to fit the batch area */
struct sc3_exp_layer { uint32_t router_desc, gate_desc, up_desc, down_desc, n, used, gating, act, w_arena, bias_off, stride_gate, stride_up, stride_down, router_norm /* 0: the router reads what the experts read; else weights f32[width] in w_arena: it reads the residual, normalized with them */, scale_off /* 0: none; else f32[n] in w_arena: what an expert gives is multiplied by its factor */, own /* as in struct sc3_dense_layer, of every expert; 0 for parts */; };
_Static_assert(sizeof(struct sc3_exp_layer) == 64, "table of experts");
#ifdef SC3_STEPS_KNOWS_MORE
/* Experts that work with L numbers instead of the width: gate and up F x L, down L x F; their sum, normalized with f32[L] at norm_off in the layer's w_arena, times out (width x L) is the step's y, and the step reads no x.
 * An SC3_STEP_ROUTE with the same index comes before it, in the same request: from its x the router (n x width) chooses the experts and in (L x width) makes what they read; nothing of it reaches the residual.
 * In between both lie at SC3_STEPS_KEPT_OFF, the place of the engram rows. in_desc SC3_STEP_NO_NORM: an ordinary row */
struct sc3_exp_more { uint32_t in_desc, out_desc, norm_off, eps_bits, reserved[4]; };
_Static_assert(sizeof(struct sc3_exp_more) == 32, "more about experts");
#define SC3_EXP_MAX_L 1024u
#define SC3_STEPS_KEPT_OFF(h, cap) SC3_PP_ENG_OFF(h, cap)
#define SC3_STEPS_KEPT(tc, L, k)   ((uint64_t)(tc) * (L) * 2u + 2ull * (((uint64_t)(tc) * (k) * 4u + 127u) & ~127ull)) /* bytes: f16[tc][L], u32[tc][k], f32[tc][k] */
/* DeltaProduct (sc3_pp_gdp.h): updates > 1 of them a token, heads key heads and as many value heads of 64. qkv_desc: q, heads 128 x width; k_desc: heads 128 updates x width, v_desc: heads 64 updates x width, both by updates, each matrix with its own format; gate: heads 64 x width; ba: (updates + 1) heads, rounded up to 32, beta by updates, then alpha;
 * out: width x heads 64; norm f32[heads][64], after the gate, which is SC3_GDN_GATE_SILU; history f16[3][rows of q, k and v] at the front of a place for as many f32, state f32[heads][64][128]. updates 0: an ordinary row */
struct sc3_gdnx_more { uint32_t updates, eps_out_bits, decay_min_bits, k_desc, v_desc, reserved[3]; };
_Static_assert(sizeof(struct sc3_gdnx_more) == 32, "more about GDN");
static inline const struct sc3_exp_more *sc3_steps_exp_more_at(const uint8_t *w0, const struct sc3_steps_head *q, uint32_t i) { const struct sc3_exp_more *m = (const struct sc3_exp_more *)((const struct sc3_exp_layer *)SC3_STEPS_TAB(w0, q->exp) + q->exp.n) + i; return q->more & SC3_STEPS_EXP_MORE && m->in_desc != SC3_STEP_NO_NORM ? m : NULL; }
static inline const struct sc3_gdnx_more *sc3_steps_gdn_more_at(const uint8_t *w0, const struct sc3_steps_head *q, uint32_t i) { const struct sc3_gdnx_more *m = (const struct sc3_gdnx_more *)((const struct sc3_gdnx_layer *)SC3_STEPS_TAB(w0, q->gdn) + q->gdn.n) + i; return q->more & SC3_STEPS_GDN_MORE && m->updates ? m : NULL; }
#endif
#ifdef SC3_STEPS_KNOWS_MORE
/* Attention that reads only the `top` best of the earlier positions, chosen by a small one of `heads` heads of d numbers with keys of its own (sc3_pp_rows.h). q_desc: heads d x width, k_desc: d x width. In the layer's w_arena:
 * norms with a mean, weights and biases f32[width] for the queries, f32[d] for the keys; proj f32[heads][width], what the heads count, all factors in it. k_off: the keys in the layer's kv_arena, SC3_ATT_PLANE(seq_max, d, 0) bytes. Not with a window or with
 * keys of another layer. heads 0: an ordinary row */
struct sc3_att_more { uint32_t q_desc, k_desc, heads, d, top, eps_bits, q_norm_off, q_bias_off, k_norm_off, k_bias_off, proj_off, k_off, reserved[4]; };
_Static_assert(sizeof(struct sc3_att_more) == 64, "more about attention");
#define SC3_ATT_MORE_H 32u
static inline const struct sc3_att_more *sc3_steps_att_more_at(const uint8_t *w0, const struct sc3_steps_head *q, uint32_t i) { const struct sc3_att_more *m = (const struct sc3_att_more *)((const struct sc3_att_layer *)SC3_STEPS_TAB(w0, q->att) + q->att.n) + i; return q->more & SC3_STEPS_ATT_MORE && m->heads ? m : NULL; }
/* Work area for M tokens up to position `end`: the bits stay at its beginning while attention itself runs behind them; the choice also needs keys, queries, head weights and either the normalized x or the scores of T tokens */
#define SC3_STEPS_ROWS_BITS(M, end) ((uint64_t)(M) * (((((uint64_t)(end) + 31u) / 32u + 31u) & ~31ull) * 4u))
#define SC3_STEPS_ROWS_WORK(M, end, H, d, W, T) (SC3_STEPS_ROWS_BITS(M, end) + (uint64_t)(M) * (((H) + 1ull) * (d) * 2u + 128u) + ((uint64_t)(M) * (W) * 2u + 4ull * ((W) + (uint64_t)(H) * (d)) > (uint64_t)(T) * ((end) + 32ull) * 4u ? (uint64_t)(M) * (W) * 2u + 4ull * ((W) + (uint64_t)(H) * (d)) : (uint64_t)(T) * ((end) + 32ull) * 4u))
#endif
#define SC3_EXP_MAX_F 4096u
struct sc3_step {
    uint32_t kind, index;        /* index: row in the table of that kind, which has the sizes */
    uint32_t flags;              /* SC3_STEP_ADD, SC3_STEP_EPS_OUT */
    uint32_t arena;              /* W-normal, of both norms */
    uint32_t norm_in, norm_out;  /* f32[width] there, 128-aligned, or SC3_STEP_NO_NORM */
    uint32_t eps_bits;           /* of both */
    uint32_t scale_bits;         /* f32 for the residual after SC3_STEP_ADD; 0: none */
};
static inline float sc3_step_eps_out(const struct sc3_step *p) { static const float t[13] = { 0.f, 1e-1f, 1e-2f, 1e-3f, 1e-4f, 1e-5f, 1e-6f, 1e-7f, 1e-8f, 1e-9f, 1e-10f, 1e-11f, 1e-12f }; const uint32_t n = p->flags >> 8 & 15u; union { uint32_t u; float f; } e = { p->eps_bits }; return n && n < 13u ? t[n] : e.f; }
_Static_assert(sizeof(struct sc3_step) == 32 && sizeof(struct sc3_steps_head) == 32 && sizeof(struct sc3_chain_layer) == 32, "records of the layer table");

/* Places in the batch area for any width: x and y fp16[cap][width], what the experts chose, times, work space, residual f32[cap][streams][width], then with four streams engram
 * rows and scatter weights; with one stream and held, f32[cap][width] for parts that wait (at eng). work: bytes a token of the hungriest other step. For width 2,048, 8 experts and four streams these are the SC3_PP_* macros (sim-test/steps/area.c). */
struct sc3_pp_area { uint64_t x, y, ids, wgt, ticks, work, res, eng, inj, end; };
static inline struct sc3_pp_area sc3_pp_area_of(uint64_t base, uint32_t cap, uint32_t width, uint32_t used, uint32_t streams, uint32_t work, uint32_t held) {
    struct sc3_pp_area a; const uint64_t c = cap, row = 2ull * width, rows = used ? (used + 1ull) * row : 0u, k = used > 8u ? used : 8u;
    a.x = SC3_PP_AL(base); a.y = a.x + c * row; a.ids = a.y + c * row; a.wgt = a.ids + SC3_PP_AL(c * k * 4u); a.ticks = a.wgt + SC3_PP_AL(c * k * 4u); a.work = a.ticks + 4096u;
    a.res = a.work + c * (rows > work ? rows : work) + 3ull * SC3_PP_AL(c * (k + 1u) * 4u) + 286720u;
    a.res = SC3_PP_AL(a.res); a.eng = a.res + c * streams * width * 4ull; a.inj = a.eng + (streams > 1u || held ? c * width * 4ull : 0u); a.end = a.inj + (streams > 1u ? SC3_PP_AL(c * 128ull) : 0u);
    a.end = SC3_PP_AL(a.end); return a;
}

/* The batch area is made for cap tokens of 2,048 values, and all its places grow with cap: a wider model runs with fewer tokens in it, a narrower one with no more */
/* What a step takes of the area between SC3_PP_WORK_OFF and SC3_PP_RES_OFF for M tokens of the tc = sc3_steps_tokens(cap, W) there is room for; the step itself refuses what does not fit (-77), so the loader has to ask before.
 * Attention: Q values of queries a row (with gates or zeros), K of keys; H heads of hd. Experts: F wide, N of them, k used */
#define SC3_STEPS_ATT_WORK(tc, M, Q, K, H, hd, W) ((uint64_t)(tc) * 2u * ((Q) + 2ull * (K)) + ((uint64_t)((M) + 31u) / 32u) * 32u * ((uint64_t)(H) * (hd) * 4u + (H) * 8u) + (uint64_t)(M) * 128u + 4096u + ((uint64_t)(Q) + (W)) * 4u)
#define SC3_STEPS_EXP_WORK(tc, W, F, N, k) ((uint64_t)(tc) * (8ull * (W) + 4ull * (F) + 2ull * (((N) + 63u) & ~63u) + 16ull * (k)) + (uint64_t)(N) * 8u + 2048u + 8ull * ((F) > (W) ? (F) : (W)))
#ifdef SC3_STEPS_KNOWS_MORE
/* DeltaProduct: C rows of qkv, bs of beta and alpha, rounded up to 64 */
#define SC3_STEPS_GDP_COEF(n) (((uint64_t)(n) + 31u) / 32u * 4096u)
#define SC3_STEPS_GDP_WORK(tc, H, r, bs, W) ((uint64_t)(tc) * 2u * ((H) * (128ull + (r) * 192ull) + (H) * 64ull + (bs) + (r) * (H) * 320ull + 2ull * (H) * 64ull) + 2u * SC3_STEPS_GDP_COEF((uint64_t)(tc) * (r)) + 7ull * 12288u + 8ull * ((H) * (128ull + (r) * 192ull) > (W) ? (H) * (128ull + (r) * 192ull) : (W)))
#endif
static inline uint32_t sc3_steps_tokens(uint32_t cap, uint32_t width) { return width <= 2048u ? cap : (uint32_t)((uint64_t)cap * 2048u / width); }

/* 0, or what is wrong with the table: 1 the flags or its place, 2 its head, 100 i + k: record i (from 1), k = 1 kind, 2 index, 3 flags, 4 epsilon, 5 scale, 6 area of the norms,
 * 7 a norm outside it, 8 the matrices of its row have another width, 9 a sum of nothing or nothing to add up, 10 y left over at the end, 11 a filter outside its area, 12 a state outside its area, 13 an output record that is not the last or not wanted, or its matrix; 14 an attention's norms, gate or positions outside their areas, 15 its cache; 16 the sizes of experts, 17 their bias or slices outside their areas; 3 no output record although the flags say so.
 * w0: arena 0; size, kind: of the n_w weight areas. Rows of the tables themselves are checked where they always were. */
/* may matrix i lie in extended memory? Those of dense layers, convolutions, attention and experts: only sc3_steps_mat_at reads them, by DMA with 64-bit addresses */
static inline int sc3_steps_far(const struct sc3_header *h, const uint8_t *w0, uint32_t i) {
    const struct sc3_steps_head *q = (const struct sc3_steps_head *)(w0 + h->chain_tab_off);
    for (uint32_t k = 0; k < q->dense.n; k++) { const struct sc3_dense_layer *g = (const struct sc3_dense_layer *)SC3_STEPS_TAB(w0, q->dense) + k; if (i == g->gate_desc || i == g->up_desc || i == g->down_desc) return 1; }
    for (uint32_t k = 0; k < q->conv.n; k++) { const struct sc3_conv_layer *g = (const struct sc3_conv_layer *)SC3_STEPS_TAB(w0, q->conv) + k; if (i == g->in_desc || i == g->out_desc) return 1; }
    for (uint32_t k = 0; k < q->att.n; k++) { const struct sc3_att_layer *g = (const struct sc3_att_layer *)SC3_STEPS_TAB(w0, q->att) + k; if (i == g->q_desc || i == g->k_desc || i == g->v_desc || i == g->o_desc || (g->z_own && i == g->z_desc)) return 1; }
    for (uint32_t k = 0; k < q->exp.n; k++) { const struct sc3_exp_layer *g = (const struct sc3_exp_layer *)SC3_STEPS_TAB(w0, q->exp) + k; if (i == g->router_desc || i == g->gate_desc || i == g->up_desc || i == g->down_desc) return 1; }
#ifdef SC3_STEPS_KNOWS_MORE
    for (uint32_t k = 0; k < q->exp.n; k++) { const struct sc3_exp_more *m = sc3_steps_exp_more_at(w0, q, k); if (m && (i == m->in_desc || i == m->out_desc)) return 1; }
    for (uint32_t k = 0; k < q->att.n; k++) { const struct sc3_att_more *m = sc3_steps_att_more_at(w0, q, k); if (m && (i == m->q_desc || i == m->k_desc)) return 1; }
#endif
    for (uint32_t k = 0; k < q->gdn.n; k++) { const struct sc3_gdnx_layer *g = (const struct sc3_gdnx_layer *)SC3_STEPS_TAB(w0, q->gdn) + k; if (i == g->qkv_desc || i == g->gate_desc || i == g->ba_desc || i == g->out_desc) return 1; }
#ifdef SC3_STEPS_KNOWS_MORE
    for (uint32_t k = 0; k < q->gdn.n; k++) { const struct sc3_gdnx_more *m = sc3_steps_gdn_more_at(w0, q, k); if (m && (i == m->k_desc || i == m->v_desc)) return 1; }
#endif
    { const struct sc3_step *s = (const struct sc3_step *)q + 1; if (q->n_steps && s->kind == SC3_STEP_IN && s->index == i) return 1; for (uint32_t k = 0; k < q->n_steps; k++) if (s[k].kind == SC3_STEP_JOIN && s[k].index == i) return 1; }
    return 0;
}
/* may matrix i have any number of whole strips of 32 outputs, not only multiples of 256? The router of an experts step, beta and alpha of a GDN step, what attention makes queries, keys, values and gates with, and the output matrix. Its strips lie back to back. Asked while a session opens, before sc3_steps_check: so the places are looked at first */
static inline int sc3_steps_router(const struct sc3_header *h, const uint8_t *w0, uint32_t i) {
    if (!(h->ma_flags & SC3_MA_FLAG_STEPS) || (h->chain_tab_off & 127u) || (uint64_t)h->chain_tab_off + sizeof(struct sc3_steps_head) > 131072u) return 0;
    const struct sc3_steps_head *q = (const struct sc3_steps_head *)(w0 + h->chain_tab_off); if (q->magic == SC3_STEPS_MAGIC && (h->ma_flags & SC3_MA_FLAG_HEAD) && i == h->head_desc) return 1; if (q->magic != SC3_STEPS_MAGIC || q->exp.at * 128ull + (uint64_t)q->exp.n * sizeof(struct sc3_exp_layer) > 131072u) return 0;
    const struct sc3_exp_layer *g = (const struct sc3_exp_layer *)SC3_STEPS_TAB(w0, q->exp); for (uint32_t k = 0; k < q->exp.n; k++) if (g[k].router_desc == i) return 1;
    if (q->gdn.at * 128ull + (uint64_t)q->gdn.n * sizeof(struct sc3_gdnx_layer) <= 131072u) { const struct sc3_gdnx_layer *d = (const struct sc3_gdnx_layer *)SC3_STEPS_TAB(w0, q->gdn); for (uint32_t k = 0; k < q->gdn.n; k++) if (d[k].ba_desc == i) return 1; }
    if (q->att.at * 128ull + (uint64_t)q->att.n * sizeof(struct sc3_att_layer) <= 131072u) { const struct sc3_att_layer *t = (const struct sc3_att_layer *)SC3_STEPS_TAB(w0, q->att); for (uint32_t k = 0; k < q->att.n; k++) if (t[k].q_desc == i || t[k].k_desc == i || t[k].v_desc == i || (t[k].z_own && t[k].z_desc == i)) return 1; }
#ifdef SC3_STEPS_KNOWS_MORE
    if (sc3_steps_tab_ok(q->att, sizeof(struct sc3_att_layer) + sizeof(struct sc3_att_more)))
    for (uint32_t k = 0; k < q->att.n; k++) { const struct sc3_att_more *m = sc3_steps_att_more_at(w0, q, k); if (m && (i == m->q_desc || i == m->k_desc)) return 1; }
#endif
    return 0;
}
#ifdef SC3_STEPS_KNOWS_MORE
#define SC3_STEPS_OR_ROUTE(p) || (p)->kind == SC3_STEP_ROUTE
#define SC3_STEPS_NO_ROT(g)   0 /* rot 0: positions change nothing */
#define SC3_STEPS_BARE(g)     ((g)->gate_desc == SC3_STEP_NO_NORM)
#define SC3_STEPS_ACT_OK(g)   (SC3_STEPS_BARE(g) ? (g)->act == SC3_ACT_RELU2 : (g)->act == SC3_ACT_SILU || (g)->act == SC3_ACT_GELU)
#define SC3_STEPS_FIRST(g)    (SC3_STEPS_BARE(g) ? (g)->up_desc : (g)->gate_desc) /* the matrix that says how wide a layer is */
#define SC3_STEPS_FIRST_AT(g) (SC3_STEPS_BARE(g) ? (g)->stride_up : (g)->stride_gate)
#else
#define SC3_STEPS_OR_ROUTE(p)
#define SC3_STEPS_NO_ROT(g)   !(g)->rot
#define SC3_STEPS_ACT_OK(g)   ((g)->act == SC3_ACT_SILU || (g)->act == SC3_ACT_GELU)
#define SC3_STEPS_FIRST(g)    (g)->gate_desc
#define SC3_STEPS_FIRST_AT(g) (g)->stride_gate
#endif
static inline int sc3_steps_check(const struct sc3_header *h, const uint8_t *w0, const uint64_t *size, const uint32_t *kind, uint32_t n_w) {
    const uint64_t at = h->chain_tab_off, n = h->chain_n;
    if (!(h->ma_flags & SC3_MA_FLAG_CHAIN) || (h->ma_flags & (SC3_MA_FLAG_HC | SC3_MA_FLAG_PLE | SC3_MA_FLAG_DF2)) || n < 2u || n > SC3_STEPS_MAX || (at & 127u) || at < sizeof *h || at + n * 32u > 131072u) return 1;
    const struct sc3_steps_head *q = (const struct sc3_steps_head *)(w0 + at); const uint32_t W = q->width;
    if (q->magic != SC3_STEPS_MAGIC || q->n_steps != n - 1u || W < 64u || W % 64u || W > SC3_STEPS_WIDTH || q->used > 64u ||
        !sc3_steps_tab_ok(q->dense, sizeof(struct sc3_dense_layer)) || !sc3_steps_tab_ok(q->conv, sizeof(struct sc3_conv_layer)) || !sc3_steps_tab_ok(q->att, sizeof(struct sc3_att_layer)) || !sc3_steps_tab_ok(q->exp, sizeof(struct sc3_exp_layer)) || !sc3_steps_tab_ok(q->gdn, sizeof(struct sc3_gdnx_layer))) return 2;
#ifdef SC3_STEPS_KNOWS_MORE
    const uint32_t ns = q->more & SC3_STEPS_STREAMS, me = q->more & SC3_STEPS_EXP_MORE, mg = q->more & SC3_STEPS_GDN_MORE, ma = q->more & SC3_STEPS_ATT_MORE; uint32_t chosen = SC3_STEP_NO_NORM; /* the row whose experts are chosen and not used yet */
    if (q->more > 63u || (ma && !sc3_steps_tab_ok(q->att, sizeof(struct sc3_att_layer) + sizeof(struct sc3_att_more))) || ((q->more & SC3_STEPS_EMB) && ns < 2u) || (me && !sc3_steps_tab_ok(q->exp, sizeof(struct sc3_exp_layer) + sizeof(struct sc3_exp_more))) || (mg && !sc3_steps_tab_ok(q->gdn, sizeof(struct sc3_gdnx_layer) + sizeof(struct sc3_gdnx_more))) || (ns > 1u && W > 8192u)) return 2;
#endif
    const struct sc3_step *s = (const struct sc3_step *)q; int waits = 0;
    for (int i = 1; i < (int)n; i++) {
        const struct sc3_step *p = s + i; const int e = 100 * i; float f;
        if (p->kind == 0u || p->kind >= SC3_STEP_KINDS) return e + 1;
#ifndef SC3_STEPS_KNOWS_MORE
        if (p->kind == SC3_STEP_ROUTE) return e + 1;
#endif
        const uint32_t rows = p->kind == SC3_STEP_GDN ? (h->ma_flags & SC3_MA_FLAG_GDN ? h->gdn_n_layers : 0u) : p->kind == SC3_STEP_FA ? (h->ma_flags & SC3_MA_FLAG_FA ? h->fa_n_layers : 0u)
                            : p->kind == SC3_STEP_MOE ? (h->ma_flags & SC3_MA_FLAG_MOE ? h->moe_n_layers : 0u) : p->kind == SC3_STEP_DENSE ? q->dense.n : p->kind == SC3_STEP_CONV ? q->conv.n : p->kind == SC3_STEP_ATT ? q->att.n : p->kind == SC3_STEP_EXP SC3_STEPS_OR_ROUTE(p) ? q->exp.n : p->kind == SC3_STEP_GDNX ? q->gdn.n : 1u;
        if (p->kind == SC3_STEP_IN) { const uint32_t F = p->norm_out, R = p->index < h->n_desc ? h->desc[p->index].R : 0u; memcpy(&f, &p->eps_bits, 4); if (i != 1 || p->flags != SC3_STEP_ADD || p->scale_bits) return e + 3; if (!(f > 0.0f && f < 1.0f)) return e + 4;
            if (F < 128u || F % 128u || F > 1024u || !R || R % F || R > 65536u || h->desc[p->index].K != W) return e + 8;
            if (p->arena >= n_w || kind[p->arena] != SC3_ARENA_KIND_W_NORMAL) return e + 6; if ((p->norm_in & 127u) || (p->arena == 0u && p->norm_in < 131072u) || p->norm_in + F * 4ull > size[p->arena]) return e + 7;
            waits = 0; continue; }
        if (p->kind == SC3_STEP_JOIN) {
#ifdef SC3_STEPS_KNOWS_MORE
            if ((q->more & SC3_STEPS_STREAMS) > 1u) return e + 3;
#endif
            memcpy(&f, &p->eps_bits, 4); if (i == 1 || waits || p->flags != SC3_STEP_ADD || p->scale_bits || p->norm_in != SC3_STEP_NO_NORM || p->norm_out != SC3_STEP_NO_NORM) return e + 3; if (!(f > 0.0f && f < 1.0f)) return e + 4;
            if (s[1].kind == SC3_STEP_IN || p->arena > 1u || p->index >= h->n_desc || h->desc[p->index].K != W || h->desc[p->index].R != W) return e + 8;
            continue; }
        if (p->index >= rows) return e + 2;
#ifdef SC3_STEPS_KNOWS_MORE
        if (ns > 1u) { /* its numbers */
            const int takes = p->kind != SC3_STEP_SUM && !(p->kind == SC3_STEP_EXP && sc3_steps_exp_more_at(w0, q, p->index)); if (p->kind == SC3_STEP_GDN || p->kind == SC3_STEP_FA || p->kind == SC3_STEP_MOE || (h->ma_flags & SC3_MA_FLAG_PP_LEAN)) return e + 1;
            if ((takes || (p->flags & SC3_STEP_ADD)) && !p->scale_bits) return e + 5;
            if (p->scale_bits && (p->arena >= n_w || kind[p->arena] != SC3_ARENA_KIND_W_NORMAL || (p->scale_bits & 127u) || (p->arena == 0u && p->scale_bits < 131072u) || p->scale_bits + 128ull > size[p->arena])) return e + 5; }
        if (p->kind == SC3_STEP_OUT && chosen != SC3_STEP_NO_NORM) return e + 13; /* experts chosen and never asked */
        if (p->kind == SC3_STEP_ROUTE) { const struct sc3_exp_more *m = sc3_steps_exp_more_at(w0, q, p->index); const struct sc3_exp_layer *g = (const struct sc3_exp_layer *)SC3_STEPS_TAB(w0, q->exp) + p->index; float r;
            if (!m || waits || s[1].kind == SC3_STEP_IN || chosen != SC3_STEP_NO_NORM || p->flags || p->norm_out != SC3_STEP_NO_NORM || (ns < 2u && p->scale_bits)) return e + 3; memcpy(&r, &p->eps_bits, 4); if (!(r > 0.0f && r < 1.0f)) return e + 4;
            if (p->norm_in != SC3_STEP_NO_NORM) { if (p->arena >= n_w || kind[p->arena] != SC3_ARENA_KIND_W_NORMAL) return e + 6; if ((p->norm_in & 127u) || (p->arena == 0u && p->norm_in < 131072u) || p->norm_in + W * 4ull > size[p->arena]) return e + 7; }
            if (g->router_desc >= h->n_desc || h->desc[g->router_desc].K != W || m->in_desc >= h->n_desc || h->desc[m->in_desc].K != W) return e + 8;
            chosen = p->index; continue; }
#else
        const uint32_t ns = 0u;
#endif
        if ((p->flags & ~(SC3_STEP_ADD | SC3_STEP_EPS_OUT(15))) || (p->flags >> 8) > 12u) return e + 3;
        memcpy(&f, &p->eps_bits, 4); if (!(f > 0.0f && f < 1.0f)) return e + 4;
        memcpy(&f, &p->scale_bits, 4); if (ns < 2u && p->scale_bits && (!(p->flags & SC3_STEP_ADD) || !(f > 0.0f && f < 65536.0f))) return e + 5;
        for (int k = 0; k < 2; k++) {
            const uint64_t o = k ? p->norm_out : p->norm_in; if (o == SC3_STEP_NO_NORM) continue;
            if (p->arena >= n_w || kind[p->arena] != SC3_ARENA_KIND_W_NORMAL) return e + 6;
            if ((o & 127u) || (p->arena == 0u && o < 131072u) || o + W * 4ull > size[p->arena]) return e + 7;
        }
        uint32_t in = h->n_desc, out = h->n_desc; /* the matrix that reads x, the one that writes y */
        if (p->kind == SC3_STEP_GDN) { const struct sc3_gdn_layer *g = (const struct sc3_gdn_layer *)(w0 + h->gdn_tab_off) + p->index; in = g->qkvz_desc; out = g->ssm_out_desc; }
        if (p->kind == SC3_STEP_FA) { const struct sc3_fa_layer *g = (const struct sc3_fa_layer *)(w0 + h->fa_tab_off) + p->index; in = g->wq_desc; out = g->wo_desc; }
        if (p->kind == SC3_STEP_MOE) { const struct sc3_moe_layer *g = (const struct sc3_moe_layer *)(w0 + h->moe_tab_off) + p->index; in = g->router_desc; out = g->down_desc; if (g->topk != q->used) return e + 8; }
        if (p->kind == SC3_STEP_OUT) {
            if (i != (int)n - 1 || waits || !(h->ma_flags & SC3_MA_FLAG_HEAD) || p->flags || (ns < 2u && p->scale_bits) || p->norm_out != SC3_STEP_NO_NORM || h->head_site || h->head_desc >= h->n_desc || h->desc[h->head_desc].K != W || h->desc[h->head_desc].R != h->vocab) return e + 13;
            return 0; }
        if (p->kind == SC3_STEP_DENSE) { const struct sc3_dense_layer *g = (const struct sc3_dense_layer *)SC3_STEPS_TAB(w0, q->dense) + p->index; in = SC3_STEPS_FIRST(g); out = g->down_desc;
            if (!SC3_STEPS_ACT_OK(g) || g->reserved || in >= h->n_desc || out >= h->n_desc) return e + 8; const int given = g->up_desc == SC3_STEP_NO_NORM; if (!given && (g->up_desc >= h->n_desc || g->in_row || g->in_at)) return e + 8;
            const uint32_t F = h->desc[in].R; if ((given && g->own) || !sc3_steps_own_ok(g->own, F) || F < 256u || F % 256u || F > SC3_DENSE_MAX || (!given && (h->desc[g->up_desc].R != F || h->desc[g->up_desc].K != W)) || h->desc[out].K != F) return e + 8;
            if (given && (s[1].kind != SC3_STEP_IN || s[1].norm_out != F || h->desc[s[1].index].R != g->in_row || g->in_at % F || g->in_at >= g->in_row)) return e + 8; }
        if (p->kind == SC3_STEP_EXP) { const struct sc3_exp_layer *g = (const struct sc3_exp_layer *)SC3_STEPS_TAB(w0, q->exp) + p->index; const int parts = g->router_desc == SC3_STEP_NO_NORM; in = parts ? SC3_STEPS_FIRST(g) : g->router_desc; out = g->down_desc;
#ifdef SC3_STEPS_KNOWS_MORE
            const struct sc3_exp_more *m = sc3_steps_exp_more_at(w0, q, p->index); const uint32_t L = m && m->in_desc < h->n_desc ? h->desc[m->in_desc].R : W;
            if (m) { float r; memcpy(&r, &m->eps_bits, 4); if (chosen != p->index || parts || g->router_norm || p->norm_in != SC3_STEP_NO_NORM || m->in_desc >= h->n_desc || m->out_desc >= h->n_desc || L < 256u || L % 256u || L > SC3_EXP_MAX_L || h->desc[m->out_desc].K != L || h->desc[m->out_desc].R != W || !(r > 0.0f && r < 1.0f) || m->reserved[0] || m->reserved[1] || m->reserved[2] || m->reserved[3]) return e + 8;
                if (g->w_arena >= n_w || kind[g->w_arena] != SC3_ARENA_KIND_W_NORMAL || (m->norm_off & 127u) || (g->w_arena == 0u && m->norm_off < 131072u) || m->norm_off + L * 4ull > size[g->w_arena]) return e + 17; chosen = SC3_STEP_NO_NORM; }
#else
            const uint32_t L = W;
#endif
            if (!SC3_STEPS_ACT_OK(g) || in >= h->n_desc || out >= h->n_desc || SC3_STEPS_FIRST(g) >= h->n_desc || g->up_desc >= h->n_desc) return e + 8;
            const uint32_t F = h->desc[SC3_STEPS_FIRST(g)].R; if ((parts && g->own) || !sc3_steps_own_ok(g->own, F) || F < 256u || F % 256u || F > (parts ? SC3_EXP_PART : SC3_EXP_MAX_F) || h->desc[SC3_STEPS_FIRST(g)].K != L || h->desc[g->up_desc].R != F || h->desc[g->up_desc].K != L || h->desc[out].K != F || h->desc[out].R != L) return e + 8;
            if (parts) { if (g->n < 2u || g->n > 32u || g->used != g->n || g->gating || g->bias_off != SC3_STEP_NO_NORM) return e + 16; }
            else if (!g->n || g->n > 1024u || g->n % 32u || h->desc[in].R != g->n || !g->used || g->used > 32u || g->used > g->n || (g->gating != 1u && g->gating != 2u)) return e + 16;
            if (g->bias_off != SC3_STEP_NO_NORM && (g->w_arena >= n_w || kind[g->w_arena] != SC3_ARENA_KIND_W_NORMAL || (g->bias_off & 127u) || (g->w_arena == 0u && g->bias_off < 131072u) || g->bias_off + g->n * 4ull > size[g->w_arena])) return e + 17;
            if (g->router_norm && (parts || g->w_arena >= n_w || kind[g->w_arena] != SC3_ARENA_KIND_W_NORMAL || (g->router_norm & 127u) || (g->w_arena == 0u && g->router_norm < 131072u) || g->router_norm + W * 4ull > size[g->w_arena])) return e + 17;
            if (g->scale_off && (parts || g->w_arena >= n_w || kind[g->w_arena] != SC3_ARENA_KIND_W_NORMAL || (g->scale_off & 127u) || (g->w_arena == 0u && g->scale_off < 131072u) || g->scale_off + g->n * 4ull > size[g->w_arena])) return e + 17;
            const uint32_t di[3] = { SC3_STEPS_FIRST(g), g->up_desc, g->down_desc }, st[3] = { SC3_STEPS_FIRST_AT(g), g->stride_up, g->stride_down };
#if defined(SC3_SWAP) || !defined(__hexagon__)
#define SC3_EXP_THERE there /* experts in memory (sc3_swap.h) */
            const uint32_t there = sc3_sw_slots(w0, h->ma_flags, p->index, g->n); if (there < g->used) return e + 17;
#else
#define SC3_EXP_THERE g->n
#endif
            for (int k = 0; k < 3; k++) { const struct sc3_desc *z = h->desc + di[k]; if (z->arena_id >= n_w || !st[k] || (st[k] & 127u) || z->blob_off + (uint64_t)SC3_EXP_THERE * st[k] > size[z->arena_id] || z->blob_off + (uint64_t)SC3_EXP_THERE * st[k] > 0xFFFFFFFFull) return e + 17; }
#ifdef SC3_STEPS_KNOWS_MORE
            if (m) out = m->out_desc;
#endif
        }
        if (p->kind == SC3_STEP_GDNX) { const struct sc3_gdnx_layer *g = (const struct sc3_gdnx_layer *)SC3_STEPS_TAB(w0, q->gdn) + p->index; in = g->qkv_desc; out = g->out_desc; float ep; memcpy(&ep, &g->eps_bits, 4); const uint32_t V = g->heads, C = (32u + V) * 128u;
#ifdef SC3_STEPS_KNOWS_MORE
            const struct sc3_gdnx_more *m = sc3_steps_gdn_more_at(w0, q, p->index); if (m) { float eo, dm; memcpy(&eo, &m->eps_out_bits, 4); memcpy(&dm, &m->decay_min_bits, 4); const uint32_t r = m->updates, C2 = V * (128u + r * 192u);
                if (g->gate != SC3_GDN_GATE_SILU || r < 2u || r > 8u || !V || V > 32u || V % 4u || C2 > 65536u || in >= h->n_desc || out >= h->n_desc || g->gate_desc >= h->n_desc || g->ba_desc >= h->n_desc || m->k_desc >= h->n_desc || m->v_desc >= h->n_desc || h->desc[in].R != V * 128u || h->desc[m->k_desc].R != V * r * 128u || h->desc[m->k_desc].K != W || h->desc[m->v_desc].R != V * r * 64u || h->desc[m->v_desc].K != W || h->desc[g->gate_desc].R != V * 64u || h->desc[g->gate_desc].K != W ||
                    h->desc[g->ba_desc].R != (((r + 1u) * V + 31u) & ~31u) || h->desc[g->ba_desc].K != W || h->desc[out].K != V * 64u || h->desc[out].R != W || h->desc[in].K != W || !(ep > 0.0f && ep < 1.0f) || !(eo > 0.0f && eo < 1.0f) || !(dm <= 0.0f && dm > -1e6f) || m->reserved[0] || m->reserved[1] || m->reserved[2]) return e + 8;
                const uint32_t off[4] = { g->taps_off, g->dt_off, g->a_off, g->norm_off }, len[4] = { C2 * 16u, 128u, 128u, V * 256u }; if (g->w_arena >= n_w || kind[g->w_arena] != SC3_ARENA_KIND_W_NORMAL) return e + 11;
                for (int k = 0; k < 4; k++) if ((off[k] & 127u) || (g->w_arena == 0u && off[k] < 131072u) || (uint64_t)off[k] + len[k] > size[g->w_arena]) return e + 11;
                const uint64_t r1 = g->ring_off + C2 * 12ull, s1 = g->state_off + V * 32768ull; if (g->state_arena >= n_w || !sc3_steps_undo_ok(g->undo_off, SC3_STEPS_UNDO_GDP(V, r), r1 > s1 ? r1 : s1, size[g->state_arena]) || kind[g->state_arena] != SC3_ARENA_KIND_STATE_NORMAL || ((g->ring_off | g->state_off) & 127u) || r1 > size[g->state_arena] || s1 > size[g->state_arena] || (g->ring_off < s1 && g->state_off < r1)) return e + 12;
                waits = !(p->flags & SC3_STEP_ADD); continue; }
#endif
            if (g->gate > SC3_GDN_GATE_SILU || in >= h->n_desc || out >= h->n_desc || g->gate_desc >= h->n_desc || g->ba_desc >= h->n_desc || !V || V > 96u || V % 2u || C > 65536u || h->desc[in].R != C || h->desc[g->gate_desc].R != V * 128u || h->desc[g->gate_desc].K != W ||
                h->desc[g->ba_desc].R != ((2u * V + 31u) & ~31u) || h->desc[g->ba_desc].K != W || h->desc[out].K != V * 128u || !(ep > 0.0f && ep < 1.0f)) return e + 8;
            const uint32_t off[4] = { g->taps_off, g->dt_off, g->a_off, g->norm_off }, len[4] = { C * 16u, ((V + 31u) & ~31u) * 4u, ((V + 31u) & ~31u) * 4u, 512u }; if (g->w_arena >= n_w || kind[g->w_arena] != SC3_ARENA_KIND_W_NORMAL) return e + 11;
            for (int k = 0; k < 4; k++) if ((off[k] & 127u) || (g->w_arena == 0u && off[k] < 131072u) || (uint64_t)off[k] + len[k] > size[g->w_arena]) return e + 11;
            const uint64_t r1 = g->ring_off + C * 12ull, s1 = g->state_off + V * 65536ull; if (g->state_arena >= n_w || !sc3_steps_undo_ok(g->undo_off, SC3_STEPS_UNDO_GDN(V), r1 > s1 ? r1 : s1, size[g->state_arena]) || kind[g->state_arena] != SC3_ARENA_KIND_STATE_NORMAL || ((g->ring_off | g->state_off) & 127u) || r1 > size[g->state_arena] || s1 > size[g->state_arena] || (g->ring_off < s1 && g->state_off < r1)) return e + 12; }
        if (p->kind == SC3_STEP_CONV) { const struct sc3_conv_layer *g = (const struct sc3_conv_layer *)SC3_STEPS_TAB(w0, q->conv) + p->index; in = g->in_desc; out = g->out_desc;
            if (in >= h->n_desc || out >= h->n_desc || h->desc[in].R != 3u * W || h->desc[out].K != W || g->len < 2u || g->len > SC3_CONV_MAX_L) return e + 8;
            if (g->taps_arena >= n_w || kind[g->taps_arena] != SC3_ARENA_KIND_W_NORMAL || (g->taps_off & 127u) || (g->taps_arena == 0u && g->taps_off < 131072u) || g->taps_off + g->len * W * 4ull > size[g->taps_arena]) return e + 11;
            if (g->state_arena >= n_w || kind[g->state_arena] != SC3_ARENA_KIND_STATE_NORMAL || (g->state_off & 127u) || g->state_off + (g->len - 1ull) * W * 4u > size[g->state_arena] || !sc3_steps_undo_ok(g->undo_off, SC3_STEPS_UNDO_CONV(g->len, W), g->state_off + (g->len - 1ull) * W * 4u, size[g->state_arena])) return e + 12; }
        if (p->kind == SC3_STEP_ATT) { const struct sc3_att_layer *g = (const struct sc3_att_layer *)SC3_STEPS_TAB(w0, q->att) + p->index; in = g->q_desc; out = g->o_desc; float ep, sc; memcpy(&ep, &g->eps_bits, 4); memcpy(&sc, &g->scale_bits, 4);
            if (g->v_norm > 1u || g->z_own > 1u || (g->z_own ? g->gate != SC3_ATT_GATE_VALUE || g->z_desc >= h->n_desc || h->desc[g->z_desc].R != g->heads * g->hd || h->desc[g->z_desc].K != W : g->z_desc != 0u)) return e + 8; if (g->reads > 1u) return e + 8; if (SC3_KV_K(g->kv_type) >= SC3_KV_TILES || SC3_KV_V(g->kv_type) >= SC3_KV_TILES || g->plain_keys > 1u) return e + 8;
            if (g->reads ? g->k_desc != SC3_STEP_NO_NORM || g->v_desc != SC3_STEP_NO_NORM || g->k_norm_off != SC3_STEP_NO_NORM || g->k_bias_off || g->v_bias_off : g->k_desc >= h->n_desc || g->v_desc >= h->n_desc) return e + 8;
            if (in >= h->n_desc || out >= h->n_desc || !g->heads || g->heads > 64u || !g->kv_heads || g->heads % g->kv_heads || (g->hd != 64u && g->hd != 128u && g->hd != 256u && g->hd != 512u) || SC3_STEPS_NO_ROT(g) || g->rot % 64u || g->rot > g->hd) return e + 8;
            const uint32_t Q = g->heads * g->hd, K = g->kv_heads * g->hd; if (h->desc[in].R != (g->gate == SC3_ATT_GATE_VALUE && !g->z_own ? 2u * Q : Q) || (h->desc[out].K != Q && (h->desc[out].K != ((Q + 255u) & ~255u) || g->gate == SC3_ATT_GATE_VALUE)) || /* rounded up: zeros behind the last head */ (!g->reads && (h->desc[g->k_desc].R != K || h->desc[g->v_desc].R != K || h->desc[g->k_desc].K != W || h->desc[g->v_desc].K != W))) return e + 8;
            if (g->gate > SC3_ATT_GATE_HEAD || (g->gate == SC3_ATT_GATE_HEAD && g->heads > 32u) || !g->seq_max || g->seq_max % 32u || (g->ring && (g->ring % 32u || !g->window || g->ring > g->seq_max || g->ring < g->window + 32u)) || !(ep > 0.0f && ep < 1.0f) || !(sc > 0.0f && sc <= 1.0f)) return e + 8;
            if (g->w_arena >= n_w || kind[g->w_arena] != SC3_ARENA_KIND_W_NORMAL || g->rope_arena >= n_w || kind[g->rope_arena] != SC3_ARENA_KIND_W_NORMAL) return e + 14;
            if (!g->reads && (g->q_norm_off == SC3_STEP_NO_NORM) != (g->k_norm_off == SC3_STEP_NO_NORM)) return e + 8; const uint32_t nb = g->q_norm_off == SC3_STEP_NO_NORM ? 0u : g->hd * 4u; /* both norms or none */
            { const uint32_t bo[3] = { g->q_bias_off, g->k_bias_off, g->v_bias_off }, br[3] = { h->desc[out].K, K, K }; if (bo[0] && g->gate == SC3_ATT_GATE_VALUE) return e + 8;
              for (int k = 0; k < 3; k++) if (bo[k]) { if (br[k] % 128u || br[k] > 8192u) return e + 8; if ((bo[k] & 127u) || (g->w_arena == 0u && bo[k] < 131072u) || bo[k] + br[k] * 4ull > size[g->w_arena]) return e + 14; } }
            const uint64_t len[4] = { nb, g->reads ? 0u : nb, g->gate == SC3_ATT_GATE_HEAD ? g->heads * 4ull * W : 0u, (uint64_t)g->seq_max * g->rot * 4u }; const uint32_t off[4] = { g->q_norm_off, g->k_norm_off, g->gate_off, g->rope_off };
            for (int k = 0; k < 4; k++) { const uint32_t a = k == 3 ? g->rope_arena : g->w_arena; if (len[k] && ((off[k] & 127u) || (a == 0u && off[k] < 131072u) || off[k] + len[k] > size[a])) return e + 14; }
            const uint64_t held = g->ring ? g->ring : g->seq_max, ks = g->kv_heads * SC3_ATT_PLANE(held, g->hd, SC3_KV_K(g->kv_type)), vs = g->kv_heads * SC3_ATT_PLANE(held, g->hd, SC3_KV_V(g->kv_type));
            if (g->kv_arena >= n_w || kind[g->kv_arena] != SC3_ARENA_KIND_STATE_NORMAL || ((g->k_off | g->v_off) & 127u) || (g->k_off < g->v_off ? g->k_off + ks > g->v_off : g->v_off + vs > g->k_off) || g->k_off + ks > size[g->kv_arena] || g->v_off + vs > size[g->kv_arena]) return e + 15;
            if (g->reads) { int from = 0; /* a row of an earlier step that stores there, with the same sizes */
                for (int k = 1; k < i && !from; k++) if (s[k].kind == SC3_STEP_ATT && s[k].index < q->att.n) { const struct sc3_att_layer *o = (const struct sc3_att_layer *)SC3_STEPS_TAB(w0, q->att) + s[k].index; from = !o->reads && o->kv_arena == g->kv_arena && o->k_off == g->k_off && o->v_off == g->v_off && o->kv_heads == g->kv_heads && o->hd == g->hd && o->window == g->window && o->ring == g->ring && o->seq_max == g->seq_max && o->kv_type == g->kv_type && o->plain_keys == g->plain_keys; }
                if (!from) return e + 15; }
#ifdef SC3_STEPS_KNOWS_MORE
            const struct sc3_att_more *m = sc3_steps_att_more_at(w0, q, p->index); if (m) { float em; memcpy(&em, &m->eps_bits, 4); const uint32_t d = m->d;
                if (g->window || g->ring || g->reads || m->heads > SC3_ATT_MORE_H || (d != 64u && d != 128u && d != 256u && d != 512u) || !m->top || !(em > 0.0f && em < 1.0f) || m->q_desc >= h->n_desc || m->k_desc >= h->n_desc || h->desc[m->q_desc].K != W || h->desc[m->q_desc].R != m->heads * d || h->desc[m->k_desc].K != W || h->desc[m->k_desc].R != d || m->reserved[0] || m->reserved[1] || m->reserved[2] || m->reserved[3]) return e + 8;
                const uint32_t mo[5] = { m->q_norm_off, m->q_bias_off, m->k_norm_off, m->k_bias_off, m->proj_off }; const uint64_t ml[5] = { W * 4ull, W * 4ull, d * 4ull, d * 4ull, m->heads * 4ull * W }; for (int k = 0; k < 5; k++) if ((mo[k] & 127u) || (g->w_arena == 0u && mo[k] < 131072u) || mo[k] + ml[k] > size[g->w_arena]) return e + 14;
                const uint64_t k0 = m->k_off, k1 = k0 + SC3_ATT_PLANE(g->seq_max, d, 0u); if ((k0 & 127u) || k1 > size[g->kv_arena] || (k0 < g->k_off + ks && g->k_off < k1) || (k0 < g->v_off + vs && g->v_off < k1)) return e + 15; }
#endif
        }
        if (p->kind != SC3_STEP_SUM && (in >= h->n_desc || out >= h->n_desc || h->desc[in].K != W || h->desc[out].R != W)) return e + 8;
        if (p->kind == SC3_STEP_SUM && (!waits || p->norm_in != SC3_STEP_NO_NORM || !(p->flags & SC3_STEP_ADD))) return e + 9;
        waits = !(p->flags & SC3_STEP_ADD);
    }
#ifdef SC3_STEPS_KNOWS_MORE
    if (chosen != SC3_STEP_NO_NORM) return 100 * ((int)n - 1) + 10;
#endif
    if (h->ma_flags & SC3_MA_FLAG_HEAD) return 3;
    return waits ? 100 * ((int)n - 1) + 10 : 0;
}
/* the places in sc3session_impl.c where steps come in; nothing without SC3_STEPS (sc3_session_layout.h) */
#define SC3_STEPS_DECL       static int sc3_steps_share(struct sc3_ctx *c, uint32_t kind, uint32_t tid); static int sc3_steps_picks_share(struct sc3_ctx *c, uint32_t tid); static int sc3_steps_exps_share(struct sc3_ctx *c, dma_ring *r, uint32_t tid); static int sc3_steps_att_share(struct sc3_ctx *c, dma_ring *r, uint32_t tid); static int sc3_steps_gdn_share(struct sc3_ctx *c, uint32_t kind, dma_ring *r, uint32_t tid); static int sc3_steps_run(struct sc3_ctx *c, uint32_t first, uint32_t n, uint32_t pos, uint32_t *at); \
                             static int32_t sc3_steps_range(const struct sc3_ctx *c, uint32_t first, uint32_t n, uint32_t pos); static void sc3_steps_batch(struct sc3_ctx *c, const struct sc3_req *req, struct sc3_rsp *rsp); static int sc3_steps_head_in(struct sc3_ctx *c, float *x);
#ifdef SC3_SWAP
#define SC3_STEPS_BLK        | SC3_MA_FLAG_STEPS | SC3_MA_FLAG_SWAP
#else
#define SC3_STEPS_BLK        | SC3_MA_FLAG_STEPS
#endif
#define SC3_STEPS_NEAR(i)    && !(SC3_STEPS_ON(hdr) && sc3_steps_far(hdr, c->w_base, (i)))
#define SC3_STEPS_HEAD_OR(mix) (SC3_STEPS_ON(hdr) ? sc3_steps_head_in(c, x) : (mix))
/* any vocabulary of whole strips of 32; matrices of more than 4,096 inputs, which only the batches take (sc3_pp_mat.h) */
#define SC3_STEPS_VOCAB      || (SC3_STEPS_ON(hdr) && hdr->vocab && hdr->vocab % 32u == 0u && hdr->vocab <= 1048576u)
#define SC3_STEPS_KMAX       (SC3_STEPS_ON(hdr) ? SC3_DENSE_MAX : 4096u)
#define SC3_STEPS_ROUTER(i)  || sc3_steps_router(hdr, c->w_base, (i))
#define SC3_STEPS_K256(K)    || (SC3_STEPS_ON(hdr) && (K) % 256u == 0u)
#define SC3_STEPS_ROUTER_EXT(i, d, ext) if (sc3_steps_router(hdr, c->w_base, (i))) ext = ((uint64_t)(d)->R + 31ull) / 32ull * (uint64_t)((d)->K / 32u) * sc3_tile_bytes(mode); else
#define SC3_STEPS_SKIP       if (SC3_STEPS_ON(hdr)) ; else
#ifdef SC3_SWAP
#define SC3_SWAP_CTX         struct sc3_sw sw;
#else
#define SC3_SWAP_CTX
#endif
#ifdef SC3_STEPS_MULTI
#include "sc3_pp_gdp.h"
#include "sc3_pp_gdn_rows.h"
#define SC3_STEPS_MORE_CTX   struct sc3_ppdp ppdp; struct sc3_dpb dpb; struct sc3_ppr ppr; uint32_t dp /* job 61 is ppdp's, 62 dpb's */, pr /* and job 58 ppr's */, check /* this batch is a check of guesses */;
#define SC3_STEPS_DP_NEAR    if (c->dp) sc3_ppdp_near(&c->ppdp, tid);
#else
#define SC3_STEPS_MORE_CTX
#define SC3_STEPS_DP_NEAR
#endif
/* job 65: the experts of M rows of ys scores. A thread takes `step` rows at a time from `next`, and has room for the scores of one, `wide` floats, at room + its number x wide; threads from `places` on have none and do nothing */
struct sc3_steps_picks { const struct sc3_exp_layer *g; const float *bias, *times; const __fp16 *sc; float *room; uint32_t *ids; float *wg; uint32_t index, ys, wide, places, step, M; atomic_uint next; };
#define SC3_STEPS_CTX        SC3_STEPS_MORE_CTX struct sc3_steps_picks picks; struct sc3_ppn ppn; struct sc3_ppc ppc; struct sc3_pps pps; struct sc3_ppt ppt; struct sc3_moea ffn; struct sc3_mats mats; struct sc3_ppd ppd; SC3_SWAP_CTX uint32_t steps_half, steps_kind, steps_t[SC3_STEPS_TIMES], head_t[10] /* the output matrix of the last token: each thread's ticks, then its address */; /* K of a batch request: a bit for every SC3_STEP_* whose matrices are multiplied in halves, not in integers; bit 16, for tests: one thread chooses the experts of a batch; bit 20: experts are chosen in a step of its own, and padding is loaded; the step at work */
/* the output matrix: its address (sess_gemv_qk_add) and each thread's ticks (sc3_qk_share) */
#define SC3_STEPS_HEAD_JOB   if (top) { c->head_t[8] = (uint32_t)c->qk_job.w; c->head_t[9] = (uint32_t)(c->qk_job.w >> 32); }
#define SC3_STEPS_HEAD_T0    const uint64_t head_t0 = HAP_perf_get_qtimer_count();
#define SC3_STEPS_HEAD_T1    if (j->top) c->head_t[tid] = (uint32_t)(HAP_perf_get_qtimer_count() - head_t0);
#define SC3_STEPS_ON(h)      ((h)->ma_flags & SC3_MA_FLAG_STEPS)
#ifdef SC3_PP_FIVE /* before v81: the threads' shares of the batch steps (sc3_pp_vec.h), in every job that counts them by SC3_PP_VEC; 65 does not */
#define SC3_STEPS_FIVE       if (kind == 58u || kind == 59u || kind == 62u || kind == 64u || kind == 66u) { tid = sc3_pp_tid(tid); if (tid == SC3_PP_NONE) return 0; }
#else
#define SC3_STEPS_FIVE
#endif
#define SC3_STEPS_SHARE      SC3_STEPS_FIVE if (kind == 65u) return sc3_steps_picks_share(c, tid); if (kind == 66u) return sc3_steps_exps_share(c, r, tid); if (kind == 64u || kind == 59u) return sc3_steps_share(c, kind, tid); if (kind == 58u) return sc3_steps_att_share(c, r, tid); if (kind == 60u) return sc3_moea_worker(&c->ffn, r, tid); if (kind == 63u) { SC3_STEPS_DP_NEAR return sc3_mats_worker(&c->mats, r, tid); } if (kind == 61u || kind == 62u) return sc3_steps_gdn_share(c, kind, r, tid);
#define SC3_STEPS_POOL(k)    || ((k) >= 58u && (k) <= 66u) /* the pool's threads take part in them; 56 is sc3_ahead_drain, 57 the output layer in two stages */
#define SC3_STEPS_RANGE      if (SC3_STEPS_ON(hdr)) return sc3_steps_range(c, first, n, pos);
#define SC3_STEPS_OR(run)    SC3_STEPS_ON(c->hdr) ? sc3_steps_run(c, first, n, pos, at) : run
#define SC3_STEPS_BATCH      if (SC3_STEPS_ON(c->hdr)) sc3_steps_batch(c, &req, &rsp); else
/* sc3_steps_batch has emptied the cache at its end, and behind it only the answer and counters of this context are written: not once more after the request's time was taken. Bit 19 of K: once more, to compare */
#define SC3_STEPS_LEAN       || (req.op == SC3_OP_QWEN4_CHAIN_BATCH && SC3_STEPS_ON(c->hdr) && !(req.K >> 19 & 1u))
#define SC3_STEPS_BEGAN      if (c->hdr && SC3_STEPS_ON(c->hdr)) rsp.reserved[7] = t0; /* when the request began, on the counter the processor reads as cntvct_el0; with dsp_ticks, when it ended */
#define SC3_STEPS_PER(h)     (SC3_STEPS_ON(h) ? 1u : 2u)
#ifdef SC3_PP_INT
#define SC3_STEPS_MORE       sc3_qk_more = SC3_STEPS_ON(hdr) != 0u; /* sc3_quasar_kern.h */
#else
#define SC3_STEPS_MORE
#endif
#define SC3_STEPS_INIT       SC3_STEPS_MORE if (SC3_STEPS_ON(hdr)) { const int sw_ = sc3_steps_check(hdr, c->w_base, c->arena_size, c->arena_kind, n_w); if (sw_) { *arena_rc = 9000u + (uint32_t)sw_; SC3_INIT_FAIL(SC3_STAGE_DESC); } } else
#endif
