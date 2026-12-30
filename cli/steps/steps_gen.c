/* steps_gen - runs a model with a plain residual on the Hexagon DSP from its list of steps (model_steps.h, sc3_steps.h). Everything it sets up comes from that list: no model's name, no sizes of its own.
 * A model too large for one connection to the DSP (SESSION_MOST) is shared out by layers over several, a process each (--parts N: at least so many). Every token goes through the layers in batches, at the end in batches of one; scores come from the output layer one token at a time.
 * usage: steps_gen ENGINE.so MODEL.gguf [--context N] [--batch N] [--ids 1,2,3 | --prompt TEXT] [-n N] [--scores FILE] [--from K] [--steps N] [--plan]
 *   --cache-type-k T, --cache-type-v T: how keys and values are cached: q8_0 (the default), q5_0, q4_0 or, for reference, f16 (sc3_kv_rows.h)
 *   --cache-rotation on|off: with keys in q8_0, q5_0 or q4_0: turn them and the queries first, so that a few large numbers cost less accuracy (on)
 *   --new-place N: an output matrix that is read slowly gets other memory, at most N times (new_place); default 8 from NPU v81 on, 0 before; --every-place: N times in any case (tests)
 *   --align N: 1, the default from NPU v81 on: areas of weights begin on 2 MB in physical memory (fill_to_2mb()); 0, before v81: they lie as they come; 2, a test: every second pair of them is shifted by 1 MB
 *   --join MS: weights in pieces of 2 MB joined by the kernel (sc3_heap_join.h), MS: how long it may take at most; 0: not. Default 12000 (0.2 s when large blocks are there), on a system without /dev/udmabuf 500: on the Odin 3 half a second found as much as four. Areas for which there are not enough come from the system heap, with --align
 *   --join-heap 1: a test, as on a system without /dev/udmabuf
 *   --share-work 1: one work area for all parts of a model that runs over several connections, the default; 0: each its own
 *   --align-work 1: the work area as well, after the weights; the default with --align
 *   --expert-ram GB: experts take so much memory at most, a model over several connections shares it; the others are read from the model file when a token chooses them (../swap_reader.h). 0, the default: all lie in memory. auto: all, or as many as fit beside --ram-headroom and into the free connections, once other programs were asked for idle memory (only hexed asks); free: the same without asking
 *   --expert-spare N: of it, N places (96) that all layers of a connection share: for the experts a batch lacks, which are read while the steps before theirs run, and for those single tokens use most, of whichever layer (sc3_swap.h). Fewer where memory is short, 0: none
 *   --repack OUT.gguf: writes a copy of the model with its experts as the NPU reads them, and ends (steps_repack.h)
 *   --areas: which areas of weights are read slower than others, from the single tokens of the run (areas(); with --plan only what lies where)
 *   --draft-mtp 1: also loads the draft layer in the model's file, if it has one that is known here (steps_draft.h); hexed-engine guesses with it
 *   -n: tokens to write, the likeliest each time; --scores: of the tokens from K on, as quasar_gen writes them; --steps: only the first N steps (tests), the residuals go to --scores; --plan: sizes, and the numbers of the tokens; nothing touches the DSP
 * Exit codes: 0 done, 1 engine failure, 2 refused. */
#define _GNU_SOURCE 1
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wunused-variable"
#define QUASAR_MAIN quasar_unused_main
static unsigned g_ctx = 4096u;
#define KV_CAP g_ctx
static unsigned g_raw_act; /* room for staged inputs, by the engine's rule (sc3_probe_s_fill_regs): plan() */
#define RAW_ACT g_raw_act
#include "sc3_quasar_dev_main.c"
#include "sc3_steps.h"
#include "sc3_heap_join.h"
#include "sc3_quasar_load.h"
#include "sc3_gguf_set.h"
#include "../swap_reader.h"
#include "../model_info.h"
#include "../model_steps.h"
#include "he_vocab.h"
#include "../quasar/he_wait.h"
#include "../quasar/he_cores.h"
#include "../quasar/he_row.h"
#include "../quasar/he_twostage.h"
static void (*told)(const char *); static void tell(const char *t) { if (told) told(t); else fprintf(stderr, "note: %s\n", t); }
static const char *ts_name; static uint64_t ts_bytes; /* --two-stage: the file, and its area in bytes, 0: none (ts_look) */
#include "../dsp_chip.h"
#include <errno.h>
#include <stdatomic.h>
#include <poll.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
static void refused(const char *text) __attribute__((noreturn));
#define DIE(...) do { char w_[1000]; snprintf(w_, sizeof w_, __VA_ARGS__); refused(w_); } while (0)
#ifdef HEXED_ENGINE /* the same program as a process of hexed: steps_serve.h */
#include <pthread.h>
static struct { int on, fd, out, end; uint64_t total; _Atomic int loading; pthread_t t; } hx = { .fd = -1, .out = -1 }; static volatile sig_atomic_t g_stop; /* out: where --check says what it found */
#else
static void refused(const char *text) { fprintf(stderr, "steps_gen: %s\n", text); exit(2); }
#endif
static struct sc3_gset gs; static struct model_info mi; static struct ms_list ml; static const char *so_, *gguf; static uint32_t g_most = 1024u /* tokens a batch */, g_cap /* the same in the engine's measure, for a width of 2,048 */, g_steps, g_half /* tests: bits for the engine */, g_wait /* and for this program */;
static const sc3_tensor_t *find(const char *n) { for (uint64_t i = 0; i < gs.g.n_tensors; i++) if (!strcmp(gs.g.tensors[i].name, n)) return gs.g.tensors + i; return NULL; }
static const char *in_layer(uint32_t l, int role) { static char s[4][120]; static int k; char *p = s[k++ & 3]; snprintf(p, sizeof s[0], "blk.%u.%s", l, mi_tensor_name(role)); return p; }
static int has_tensor(uint32_t l, int role) { return find(in_layer(l, role)) != NULL; }
/* n numbers of a tensor from element `at` on, as floats; whole rows */
static void floats(const char *name, uint64_t at, uint64_t n, float *to) {
    const sc3_tensor_t *t = find(name); if (!t) DIE("%s is missing", name); if (at + n > t->elems) DIE("%s has %llu numbers, not %llu", name, (unsigned long long)t->elems, (unsigned long long)(at + n));
    const uint64_t row = t->nbytes / (t->elems / t->dims[0]); const uint8_t *p = gs.map + t->file_offset + at / t->dims[0] * row; if (at % t->dims[0] || n % t->dims[0]) DIE("%s: part of a row", name);
    if (t->type_id == 0) { memcpy(to, p, n * 4u); return; } const struct ggml_type_traits *q = ggml_get_type_traits((enum ggml_type)t->type_id); if (!q || !q->to_float) DIE("%s: its format cannot be read here", name);
    for (uint64_t r = 0; r < n / t->dims[0]; r++) q->to_float(p + r * row, to + r * t->dims[0], (int64_t)t->dims[0]);
}
/* ---- the plan: what lies where. Area 0: header, tables, small numbers; 1: matrices and positions; 2: caches and states; from 3 on extended memory: experts, and matrices that area 1 has no room for ---- */
static struct sc3_ql_ent qe[SC3_DESC_SLOTS * 2]; static uint64_t qat[SC3_DESC_SLOTS * 2]; static int qar[SC3_DESC_SLOTS * 2], n_q, n_area = 3; static uint64_t used[AR_MAX - 1];
static double d_read[SC3_DESC_SLOTS]; static uint8_t d_kind[SC3_DESC_SLOTS]; static uint16_t d_step[SC3_DESC_SLOTS]; /* bytes of a matrix, as packed, that one token reads (of experts only those it uses), and the kind and number of the step it belongs to */
static struct sc3_desc dsc[SC3_DESC_SLOTS]; static uint32_t n_dsc; static struct sc3_step stp[SC3_STEPS_MAX]; static struct sc3_att_layer att[MS_MAX]; static struct sc3_att_more atm[MS_MAX]; static struct sc3_dense_layer den[MS_MAX]; static struct sc3_conv_layer con[MS_MAX]; static struct sc3_exp_layer xps[MS_MAX]; static struct sc3_gdnx_layer gdx[MS_MAX]; static struct sc3_exp_more xpm[MS_MAX]; static struct sc3_gdnx_more gdm[MS_MAX]; static uint32_t n_att, n_den, n_con, n_xp, n_gdx;
/* Experts of which only some lie in memory (--expert-ram). A layer of experts in xps, also those that are parts of a wide layer and always there: how many experts, how many slots, and its matrices, two of which may be the halves of one tensor */
static const char *g_repack; static double g_exp_ram, g_room = 1e9; /* bytes that stay free */ static int g_exp_way /* --expert-ram: 0 all in memory, 1 a size, 2 auto, 3 free */, g_exp_fit; /* the size was found here: 2 or 3, as asked for */ static uint8_t q_cut[SC3_DESC_SLOTS * 2]; /* this tensor has fewer places than slices */ static struct cut_layer { uint32_t n, slots, two; char name[3][96]; } sw_l[MS_MAX]; static int sw_on; static uint64_t sw_at; static uint32_t sw_bytes; static double sw_all, sw_in; static struct sr swr;
static uint32_t sp_ask = 96u, sp_n, sp_ar; static uint64_t sp_z, sp_at; /* --expert-spare: places that all layers of a part share (sc3_swap.h): asked for, given, their area, bytes of one, where they begin */
static int is_exps(const char *name) { return strstr(name, "_exps.weight") != NULL; }
static struct joined { uint32_t layer, beta, alpha /* rows */, own; uint64_t off; } jnd[MS_MAX]; static int n_jnd; /* matrices of beta and alpha, made into one, in their own format or in halves: the engine reads both at once */
static struct small { char name[120]; uint64_t off, n; uint32_t turn, pairs, pad; float times; } sm[4096]; static int n_sm; /* numbers to fill in; turn: [width][turn] in the file, [turn][width] here */
static struct numbers { char name[3][120]; uint64_t off; } nu[MS_MAX]; static int n_nu; /* f32[16] of a step in a model with streams (sc3_steps.h, SC3_STEPS_STREAMS): what it reads of each, what it writes to each, how they mix */
static struct ropes { double theta; uint32_t rot, freqs; uint64_t off; } rp[4]; static int n_rp;
static uint64_t place_in(int a, uint64_t bytes) { const uint64_t at = used[a]; used[a] = align128(at + bytes); return at; }
static uint32_t small_of(const char *name, uint64_t n, uint32_t turn) { const sc3_tensor_t *t = find(name); if (!t || t->elems != n) DIE("%s: %s", name, t ? "another size than expected" : "missing"); if (n_sm == 4096) DIE("too many tensors"); struct small *s = sm + n_sm++; snprintf(s->name, sizeof s->name, "%s", name); s->n = n; s->turn = turn; s->pairs = s->pad = 0; s->times = 1.0f; return (uint32_t)(s->off = place_in(0, n * 4u)); }
static uint32_t const_of(uint32_t n, double v) { if (n_sm == 4096) DIE("too many tensors"); struct small *s = sm + n_sm++; *s = (struct small){ .n = n, .times = (float)v }; return (uint32_t)(s->off = place_in(0, n * 4u)); } /* n times the same number */
static uint32_t numbers_of(const char *read, const char *write, const char *mix) { /* write and mix NULL: such a step only reads */
    const char *const t[3] = { read, write ? write : "", mix ? mix : "" }; for (int i = 0; i < n_nu; i++) { int same = 1; for (int k = 0; k < 3; k++) same &= !strcmp(nu[i].name[k], t[k]); if (same) return (uint32_t)nu[i].off; }
    if (n_nu == MS_MAX) DIE("too many tensors"); struct numbers *u = nu + n_nu++; for (int k = 0; k < 3; k++) snprintf(u->name[k], sizeof u->name[k], "%s", t[k]); return (uint32_t)(u->off = place_in(0, 128u)); }
static int g_places = -1, g_every; /* --new-place N (-1: not given), --every-place (new_place) */
static int g_links = 99; /* connections to the NPU that may be opened (npu_links.h) */ static int g_dsp = 81; /* the library's NPU version; far_ok (sc3_quasar_dev_main.c): extended memory, from v81 on */
#define NEAR_AREA 536870912ull /* without it: areas of at most this size, for each takes the next power of two of a program's 4 GB */
#define NEAR_PLACES 3758096384ull /* so many addresses the areas may take in all; seven of 512 MiB fit on an AYN Odin 3 (9028db28) */
static uint64_t place_size(uint64_t n) { uint64_t p = 4096u; while (p < n) p <<= 1; return p; }
#define AREA_MOST 1900000000ull /* one of the first three areas */
#define NEAR_MOST 2980000000ull /* v81: ordinary memory of one session, work area included; 3.33 GB does not start (quasar_gen's NEAR_MAX) */
static uint64_t near_need, near_mats = 1600000000ull; /* what a session needs of it besides its matrices, and what is left for those */
static uint32_t ring_of(const struct ms_step *m) { const uint32_t r = (m->window + g_cap + 93u) & ~31u; return m->window && r < g_ctx ? r : 0u; } /* a window: room for it and the largest batch */
static uint32_t g_plain; /* --cache-rotation off: 1 */
static uint32_t g_kind[2] = { SC3_KV_TILE8, SC3_KV_TILE8 }; /* --cache-type-k, --cache-type-v: how keys and values are cached, SC3_KV_HALF or SC3_KV_TILE*; for all layers */
static uint64_t cache_part(const struct ms_step *m, int value) { return m->kv_heads * SC3_ATT_PLANE(ring_of(m) ? ring_of(m) : g_ctx, m->head, g_kind[value]); }
static uint32_t gdn_rows(const struct ms_step *m) { return m->updates > 1u ? m->heads * (m->head + m->updates * (m->head + m->value)) : (2u * m->kv_heads + m->heads) * m->head; } /* queries, keys and values of a token */
static uint64_t gdn_state(const struct ms_step *m) { return m->updates > 1u ? 32768u : 65536u; } /* bytes of a head: values of 64 numbers or 128, keys of 128 */
static uint32_t gdn_betas(const struct ms_step *m) { return m->updates > 1u ? m->heads * m->updates : m->heads; }
static uint64_t rows_keys(const struct ms_step *m) { return m->flags & MS_IDX_WEIGHTS ? SC3_ATT_PLANE(g_ctx, m->idx_len, 0u) : 0u; } /* the keys by which it chooses its rows, in half precision */
static int g_mtp; /* --draft-mtp 1 */ static uint64_t mtp_bytes; /* its matrices */ static int g_undo; /* --undo 1: places for tokens that may be taken back, SC3_STEPS_CHECK */ static uint32_t g_check; /* the batches from now on are such checks */
static uint64_t undo_of(const struct ms_step *m) { return !g_undo ? 0 : m->kind == MS_CONV ? SC3_STEPS_UNDO_CONV(m->kernel, ml.width) : m->kind != MS_GDN ? 0 : m->updates > 1u ? SC3_STEPS_UNDO_GDP(m->heads, m->updates) : SC3_STEPS_UNDO_GDN(m->heads); }
static uint32_t undo_at(const struct ms_step *m) { return g_undo ? (uint32_t)place_in(2, undo_of(m)) : 0u; } /* behind the layer's state */
static uint64_t cache_of(const struct ms_step *m) { /* what a step keeps in area 2 */
    if (m->kind == MS_ATTENTION) return m->flags & MS_CACHE_OF ? 0 : align128(cache_part(m, 0)) + align128(cache_part(m, 1)) + rows_keys(m);
    if (m->kind == MS_CONV) return align128((m->kernel - 1ull) * ml.width * 4u) + align128(undo_of(m));
    return m->kind == MS_GDN ? align128(gdn_rows(m) * 12ull) + align128(m->heads * gdn_state(m)) + align128(undo_of(m)) : 0;
}
static uint64_t near_rest(uint32_t a, uint32_t b) { /* steps a to b */
    uint64_t z = s_bytes(ml.vocab) + 16000000ull /* small tables */;
    for (uint32_t i = a; i < b; i++) { const struct ms_step *m = ml.step + i; z += cache_of(m); if (m->kind == MS_GDN) z += (gdn_betas(m) + m->heads + 31u) / 32u * 278528ull; /* beta and alpha, joined */
        if (m->kind == MS_ATTENTION) { uint32_t k = a; while (k < i && !(ml.step[k].kind == MS_ATTENTION && ml.step[k].theta == m->theta && ml.step[k].rot == m->rot && !((ml.step[k].flags ^ m->flags) & MS_FREQS))) k++; if (k == i) z += (uint64_t)g_ctx * m->rot * 4u; } }
    return z;
}
static void place_matrix(int i, int stay) { /* stay: only from area 1 can the engine read it */
    const uint64_t z = qe[i].bytes * qe[i].n; qar[i] = 1;
    if (!far_ok) { if (!stay && z <= NEAR_AREA) { int a = 3; while (a < n_area && align128(used[a]) + z > NEAR_AREA) a++; if (a == AR_MAX - 1) DIE("more areas of memory than the engine takes: --parts"); if (a == n_area) n_area++; qar[i] = a; } qat[i] = place_in(qar[i], z); return; }
    if (!stay && (qe[i].n > 1 || used[1] + z > near_mats)) { if (z > EXT_MAX) DIE("%s: %.0f MB, more than one area of extended memory has", qe[i].name, (double)z / 1e6);
        int a = 3; while (a < n_area && align128(used[a]) + z > EXT_MAX) a++;
        if (a == AR_MAX - 1) { /* all in use: ordinary memory, where it has room left */
            for (a = 0; a < 2 && used[a] + z > 1850000000ull; a++) {} if (a == 2 || used[0] + used[1] + z + near_need > NEAR_MOST) DIE("more extended memory than the engine takes"); }
        else if (a == n_area) n_area++;
        qar[i] = a; }
    qat[i] = place_in(qar[i], z);
}
static uint32_t slices(const char *name, uint32_t R, uint32_t K, uint32_t n) {
    for (int i = 0; i < n_q; i++) if (!strcmp(qe[i].name, name)) { if (qe[i].R != R || qe[i].K != K || qe[i].n != n || !qe[i].mode) DIE("%s: %llu x %llu x %llu, not %u x %u x %u", name, (unsigned long long)qe[i].n, (unsigned long long)qe[i].R, (unsigned long long)qe[i].K, n, R, K); if (n_dsc == SC3_DESC_SLOTS - 1u) DIE("more matrices than the engine has places for");
        if (qat[i] == ~0ull) place_matrix(i, 0); dsc[n_dsc] = (struct sc3_desc){ .blob_off = (uint32_t)qat[i], .R = R, .K = K, .mode = (uint32_t)qe[i].mode, .arena_id = (uint32_t)qar[i] }; d_read[n_dsc] = (double)qe[i].bytes * (double)n; return n_dsc++; }
    DIE("%s is missing", name);
}
static uint32_t matrix(const char *name, uint32_t R, uint32_t K) { return slices(name, R, K, 1); }
static uint32_t stride_of(const char *name) { for (int i = 0; i < n_q; i++) if (!strcmp(qe[i].name, name)) return (uint32_t)qe[i].bytes; return 0; }
static uint32_t positions(double theta, uint32_t rot, uint32_t freqs) { for (int i = 0; i < n_rp; i++) if (rp[i].theta == theta && rp[i].rot == rot && rp[i].freqs == freqs) return (uint32_t)rp[i].off; if (n_rp == 4) DIE("more than four kinds of positions"); rp[n_rp] = (struct ropes){ theta, rot, freqs, place_in(1, (uint64_t)g_ctx * rot * 4u) }; return (uint32_t)rp[n_rp++].off; }
static uint32_t head_norm(const struct ms_step *m, int role) { if (m->flags & MS_PLAIN_QK) return SC3_STEP_NO_NORM; const uint32_t at = small_of(in_layer(m->layer, role), m->head, 0); if (m->flags & MS_PAIRS) sm[n_sm - 1].pairs = m->rot; return at; }
static int in_pairs(const char *name, uint32_t *head, uint32_t *rot) { for (uint32_t i = 0; i < ml.n; i++) { const struct ms_step *m = ml.step + i; if (m->kind == MS_ATTENTION && (m->flags & MS_PAIRS) && (!strcmp(name, in_layer(m->layer, MI_T_Q)) || !strcmp(name, in_layer(m->layer, MI_T_K)))) { *head = m->head; *rot = m->rot; return 1; } if (m->kind == MS_ATTENTION && m->gate == MS_GATE_VALUE && !strcmp(name, in_layer(m->layer, MI_T_Q))) { *head = 2u * m->head; *rot = 0u; return 1; } } return 0; }
/* a dense layer too wide for the engine is the sum of layers of a part of its width each: rows of gate and up, inputs of down. 1: whole */
static uint32_t parts_of(const struct ms_step *m) { if (m->width <= 8192u) return 1u; /* the most inputs a matrix may have */ for (uint32_t p = 2; p <= 32u; p++) if (m->width % (256u * p) == 0u && m->width / p <= SC3_EXP_PART) return p; DIE("layer %u: a dense layer of width %u cannot be cut into parts the engine takes", m->layer, m->width); }
static int role_of(const struct ms_step *m, int role) { return !(m->flags & MS_SHARED) ? role : role == MI_T_FFN_GATE ? MI_T_SH_GATE : role == MI_T_FFN_UP ? MI_T_SH_UP : MI_T_SH_DOWN; } /* a shared expert is a dense layer of its own here (engines_steps) */
static uint32_t in_parts(const char *name) { if (ml.draft && strstr(name, ".nextn.eh_proj.weight")) return 2u; for (uint32_t i = 0; i < ml.n; i++) { const struct ms_step *m = ml.step + i; if (m->kind == MS_DENSE && !strcmp(name, in_layer(m->layer, role_of(m, MI_T_FFN_DOWN)))) return parts_of(m); } return 1u; }
/* widths of dense layers and experts in the engine: the next multiple of 256, filled with zeros */
static uint32_t full(uint32_t F) { return (F + 255u) & ~255u; }
/* rows of gate and up that hold more than those zeros, for the tables (sc3_steps_own_ok); and what is read of the two then */
static uint32_t own_of(uint32_t F) { const uint32_t n = (F + 63u) & ~63u; return n < full(F) ? n : 0u; }
static void read_own(uint32_t gate, uint32_t up, uint32_t F) { const double k = own_of(F) ? (double)own_of(F) / full(F) : 1.0; d_read[gate] *= k; d_read[up] *= k; }
/* routers in halves: they are small, and with the kernel for halves the threads choose experts and load them in one go (sc3_moea_choice) */
static int in_half(const char *name) { for (uint32_t i = 0; i < ml.n; i++) if (ml.step[i].kind == MS_EXPERTS && !strcmp(name, in_layer(ml.step[i].layer, MI_T_ROUTER))) return 1; else if ((ml.step[i].flags & MS_IDX_WEIGHTS) && (!strcmp(name, in_layer(ml.step[i].layer, MI_T_IDX_QB)) || !strcmp(name, in_layer(ml.step[i].layer, MI_T_IDX_KB)))) return 1; return 0; }
/* a model's width that is no multiple of 256: rows are filled up with zeros. A norm divides by the mean over the longer row then, so its weights get sqrt(own / filled) and its epsilon own / filled: the same results */
static uint32_t g_in; /* numbers a token brings along for all layers, 0: none */ static uint32_t g_fit; /* tokens a batch may have here */ static uint32_t g_own; /* the width in the file; ml.width: the filled one */
static uint32_t norm_of(const char *name) { const uint32_t at = small_of(name, g_own, 0); if (g_own != ml.width) { struct small *s = sm + n_sm - 1; s->pad = ml.width - g_own; place_in(0, ml.width * 4u - (uint64_t)align128(g_own * 4u)); s->times = sqrtf((float)g_own / (float)ml.width); } return at; }
static uint32_t bias_of(const char *name, uint32_t n, uint32_t to) { const uint32_t at = small_of(name, n, 0); if (to != n) { sm[n_sm - 1].pad = to - n; place_in(0, to * 4u - (uint64_t)align128(n * 4u)); } return at; }
static uint32_t wide_eps(void) { float e; memcpy(&e, &ml.eps_bits, 4); e *= (float)g_own / (float)ml.width; uint32_t u; memcpy(&u, &e, 4); return u; }
static int two_in_one(const char *name) { const size_t l = strlen(name), k = strlen(mi_tensor_name(MI_T_EXP_GATE_UP)); return l > k && !strcmp(name + l - k, mi_tensor_name(MI_T_EXP_GATE_UP)); } /* rows of the gate, then those of up: two slices */
static int in_pad(const char *name, uint32_t *R, uint32_t *K) { const int w = g_own != ml.width; if (w && !strcmp(name, ml.tied ? "token_embd.weight" : "output.weight")) { *R = ml.vocab; *K = ml.width; return 1; }
    for (uint32_t i = 0; i < ml.n; i++) { const struct ms_step *m = ml.step + i;
        if (m->kind == MS_ATTENTION && m->gate == MS_GATE_NONE) { const uint32_t Q = m->heads * m->head; if (w && (!strcmp(name, in_layer(m->layer, MI_T_Q)) || !strcmp(name, in_layer(m->layer, MI_T_K)) || !strcmp(name, in_layer(m->layer, MI_T_V)))) { *R = !strcmp(name, in_layer(m->layer, MI_T_Q)) ? Q : m->kv_heads * m->head; *K = ml.width; return 1; }
            if ((w || Q % 256u) && !strcmp(name, in_layer(m->layer, MI_T_O))) { *R = ml.width; *K = full(Q); return 1; } } const int x = m->kind == MS_EXPERTS; if ((!x && m->kind != MS_DENSE) || (m->width % 256u == 0u && !w)) continue;
        if ((x && !strcmp(name, in_layer(m->layer, MI_T_EXP_GATE_UP))) || !strcmp(name, in_layer(m->layer, x ? MI_T_EXP_GATE : MI_T_FFN_GATE)) || !strcmp(name, in_layer(m->layer, x ? MI_T_EXP_UP : MI_T_FFN_UP))) { *R = full(m->width); *K = ml.width; return 1; }
        if (!strcmp(name, in_layer(m->layer, x ? MI_T_EXP_DOWN : MI_T_FFN_DOWN))) { *R = ml.width; *K = full(m->width); return 1; } } return 0; }
static uint32_t act_of(const struct ms_step *m) { return m->act == MS_RELU2 ? SC3_ACT_RELU2 : m->act == MS_GELU ? SC3_ACT_GELU : SC3_ACT_SILU; }
static uint32_t bits(double v) { const float f = (float)v; uint32_t u; memcpy(&u, &f, 4); return u; }
/* rules for what the file does not say: --rules, else those accept.py found for exactly this header, else the table by architecture */
static const char *g_rules_text; static struct ms_rules rules; static const struct ms_rules *g_rules;
static void rules_from(const char *text, const char *from) { static char b[4096]; char e[300]; if (*text == '@') { FILE *f = fopen(text + 1, "rb"); if (!f) DIE("%s cannot be read", text + 1); const size_t k = fread(b, 1, sizeof b - 1, f); fclose(f); b[k] = 0; if (k == sizeof b - 1) DIE("%s: too long for rules", text + 1); text = b; } if (ms_rules_read(text, &rules, e, sizeof e)) DIE("rules from %s: %s", from, e); g_rules = &rules; printf("RULES from %s\n", from); }
/* the kinds of step whose weights go with 8 bits in this model, too, as bits for the engine, which turn its choice round (SC3_STEPS_HALF); HEXED_BYTES=no, gdn, attention or gdn+attention instead. --half and half= turn them round once more */
static uint32_t g_bytes;
static void find_bytes(void) {
    const char *e = getenv("HEXED_BYTES"); if (e && *e) { char t[80], w[300]; struct ms_rules r; if (strpbrk(e, " ,\t\r\n#") || (size_t)snprintf(t, sizeof t, "bytes=%s", e) >= sizeof t || ms_rules_read(t, &r, w, sizeof w)) DIE("HEXED_BYTES=%s: no, gdn, attention or gdn+attention", e); ml.bytes = r.bytes; }
    g_bytes = (ml.bytes & MS_BYTES_GDN ? 1u << SC3_STEP_GDNX : 0u) | (ml.bytes & MS_BYTES_ATTENTION ? 1u << SC3_STEP_ATT : 0u); if (g_bytes) printf("BYTES in batches for%s%s, too\n", ml.bytes & MS_BYTES_GDN ? " GDN" : "", ml.bytes & MS_BYTES_ATTENTION ? " attention" : "");
}
static void find_rules(void) {
    if (g_rules_text) { rules_from(g_rules_text, "the command line"); return; } if (ms_known(mi.arch)) return;
    uint64_t h = 1469598103934665603ull; for (uint64_t i = 0; i < gs.g.n_tensors; i++) { const sc3_tensor_t *t = gs.g.tensors + i; for (const char *c = t->name; *c; c++) h = (h ^ (uint8_t)*c) * 1099511628211ull; h = (h ^ t->type_id) * 1099511628211ull; h = (h ^ (t->repacked ? t->plain_nbytes : t->nbytes)) * 1099511628211ull; }
    for (const char *c = mi.arch; *c; c++) h = (h ^ (uint8_t)*c) * 1099511628211ull; for (const char *c = mi.unread_names; *c; c++) h = (h ^ (uint8_t)*c) * 1099511628211ull;
    const char *d = getenv("HEXED_RULES"), *home = getenv("HOME"); char p[1100]; if (d) snprintf(p, sizeof p, "@%s/%016llx.rules", d, (unsigned long long)h); else snprintf(p, sizeof p, "@%s/.cache/hexed/rules/%016llx.rules", home ? home : ".", (unsigned long long)h);
    FILE *f = fopen(p + 1, "rb"); if (f) { fclose(f); rules_from(p, p + 1); } else fprintf(stderr, "RULES none yet: %s\n", p + 1);
}
/* ---- the description's steps as the engine has them. Experts that work in fewer numbers become up to three: the choice (before the layer's mixer, if it reads the streams as they are there), the shared expert as a dense layer that waits, the experts ---- */
static int g_multi; /* the model needs a library with SC3_STEPS_MULTI */
static void engines_steps(void) {
    static struct ms_step to[MS_MAX]; uint32_t n = 0; g_multi = ml.streams > 1u; if (ml.streams > 3u) DIE("%u residual streams, the engine takes 3", ml.streams);
#define TO_LIST(x) do { if (n == MS_MAX) DIE("too many steps"); to[n++] = (x); } while (0)
    for (uint32_t i = 0; i < ml.n; i++) { struct ms_step m = ml.step[i]; if (ml.streams > 1u && !(m.flags & MS_MIXED)) DIE("a model with %u residual streams mixed by matrices: quasar_gen runs those", ml.streams);
        for (uint32_t k = i; k < ml.n && ml.step[k].layer == m.layer && (!i || ml.step[i - 1u].layer != m.layer); k++) if (ml.step[k].kind == MS_EXPERTS && (ml.step[k].flags & MS_EARLY)) { struct ms_step r = ml.step[k]; r.kind = MS_ROUTE; r.norm_in = MI_T_EXP_IN_NORM; r.norm_out = MI_T_NONE; r.flags &= ~(uint32_t)MS_ADD; TO_LIST(r); }
        if ((m.flags & MS_IDX_WEIGHTS) && (m.window || m.idx_heads > SC3_ATT_MORE_H || (m.idx_len != 64u && m.idx_len != 128u && m.idx_len != 256u && m.idx_len != 512u) || (m.flags & (MS_WINDOW | MS_CACHE_OF)))) DIE("layer %u: an indexer of %u heads of %u numbers%s", m.layer, m.idx_heads, m.idx_len, m.flags & MS_WINDOW ? ", and a window" : "");
        g_multi |= (m.flags & (MS_NO_GATE | MS_IDX_WEIGHTS)) || (m.kind == MS_GDN && m.updates > 1u);
        if (m.kind == MS_EXPERTS && (m.flags & MS_LATENT)) { struct ms_step r = m; r.flags &= ~(uint32_t)MS_ADD; r.norm_out = MI_T_NONE; if (m.width % 256u || m.latent % 256u || m.latent < 256u || m.latent > SC3_EXP_MAX_L) DIE("layer %u: experts of width %u that work in %u numbers", m.layer, m.width, m.latent); if (!m.sigmoid || !(m.flags & MS_WEIGHTS_ONE)) DIE("layer %u: weights of experts that are not sigmoids made to sum up to 1", m.layer); if (m.norm_out >= 0) DIE("layer %u: a norm behind experts that work in fewer numbers", m.layer);
            if (!(m.flags & MS_EARLY)) { r.kind = MS_ROUTE; TO_LIST(r); } if (m.flags & MS_SHARED) { r.kind = MS_DENSE; r.width = m.shared; r.norm_in = m.norm_in; r.flags &= MS_NO_GATE | MS_SHARED | MS_STREAMS | MS_MIXED; TO_LIST(r); } m.norm_in = MI_T_NONE; m.flags &= ~(uint32_t)MS_SHARED; }
        TO_LIST(m); }
#undef TO_LIST
    memcpy(ml.step, to, n * sizeof *to); ml.n = n; ml.draft = 0; for (uint32_t i = 0; i < n; i++) if (to[i].kind == MS_JOIN && !ml.draft) ml.draft = n - i; }
/* do M tokens fit into the work area made for cap? */
static int batch_fits(uint32_t cap, uint32_t M) {
    static struct sc3_header z; const uint64_t room = SC3_PP_RES_OFF(&z, cap) - SC3_PP_WORK_OFF(&z, cap); const uint32_t W = ml.width, tc = sc3_steps_tokens(cap, W); if (M > tc) return 0;
    for (uint32_t i = 0; i < ml.n; i++) { const struct ms_step *m = ml.step + i; uint64_t need = 0; if (m->kind == MS_ATTENTION) { const uint32_t Q = m->heads * m->head; need = SC3_STEPS_ATT_WORK(tc, M, m->gate == MS_GATE_VALUE ? 2u * Q : full(Q), m->kv_heads * m->head, m->heads, m->head, W); if ((m->flags & MS_IDX_WEIGHTS) && g_ctx > m->idx_top) { const uint64_t rows = SC3_STEPS_ROWS_WORK(M, g_ctx, m->idx_heads, m->idx_len, W, 1u); need += SC3_STEPS_ROWS_BITS(M, g_ctx); if (rows > need) need = rows; } } else if (m->kind == MS_EXPERTS) { need = SC3_STEPS_EXP_WORK(tc, m->latent ? m->latent : W, full(m->width), m->experts, m->used) + (m->latent ? 8ull * W : 0u); if (m->latent && SC3_STEPS_KEPT(tc, m->latent, m->used) > cap * SC3_PP_ENG_B(0u)) return 0; } else if (m->kind == MS_GDN && m->updates > 1u) need = SC3_STEPS_GDP_WORK(M, m->heads, m->updates, (gdn_betas(m) + m->heads + 63u) & ~63u, W); else if (m->kind == MS_INPUTS) { const uint64_t row = (uint64_t)m->width * mi.layers; need = M * row * 2u + (row + W) * 4u; if (M * row * 2u > SC3_STEPS_IN_BYTES(cap)) return 0; } else if (m->kind == MS_JOIN && M * 4ull * W > SC3_STEPS_IN_BYTES(cap)) return 0; if (need > room) return 0; }
    return 1;
}
static uint32_t main_n(void) { return ml.n - ml.draft; } /* this part's steps without those of the draft layer, which stand behind them */
static const char *dl_name(const char *what) { static char s[4][96]; static int k; char *p = s[k++ & 3]; snprintf(p, sizeof s[0], "blk.%u.nextn.%s.weight", ml.layers, what); return p; }
static void dl_open(void);
/* ---- several connections. One maps at most 14.5 GiB (quasar_gen's split). The layers are cut into parts of about even size before anything touches the DSP; the parts before the last are helpers, processes of
 * their own with a pipe there and one back; the last is this program, with the output layer. The residual goes from part to part in the work area they share, or through other shared memory (--share-work 0). One part: none of this happens ---- */
#define SESSION_MOST (far_ok ? 15200000000ull /* of 15,569,256,448: the rest for tables and rounding */ : 2900000000ull /* before v81: 3.15 GB with everything were proven, less for the rounding of the areas */)
#define PARTS_MOST 6u
/* Written tokens (WAITS after WRITE): how the waits went, and when a request was sent, began and ended on the NPU, and when its answer was seen, all on the counter both sides have (sc3_steps.h, SC3_STEPS_BEGAN) */
enum { WK_PART /* the answer of an earlier part */, WK_TURN /* that part's own wait for its next turn */, WK_LAYERS, WK_HEAD, WK_KINDS };
struct wait_n { uint32_t n, blind /* without an estimate: asleep until it was there */, slept /* it had been there when we woke up */, tardy /* the processor woke us more than 0.3 ms late */, vain /* watched too long, then asleep */; };
struct way { uint64_t sent, begin, end, seen, take; /* take: of the NPU's time, until it had its fast memory */ };
static struct wait_n w_n[WK_KINDS]; static struct way w_req, w_head;
static uint64_t ticks(void) { uint64_t t; __asm__ volatile("isb; mrs %0, cntvct_el0" : "=r"(t)); return t; }
struct sw_n { uint32_t picks, misses; uint64_t waited, bytes, read, pack; uint32_t ahead; }; /* experts of a part, since its start */
struct ask { uint32_t what /* 1: open the session, 2: a batch, 3: end, 4: empty caches and states, 5: print areas(), 6 and 7: copy_states(), M: which copy, 8: cache_as(M) */, pos, M, n, half /* of the running text */, wait, check /* g_check */; };
static struct shared { struct shared_part { uint32_t n, mode[SC3_DESC_SLOTS]; double read[SC3_DESC_SLOTS]; uint8_t kind[SC3_DESC_SLOTS]; double t_kind[SC3_STEP_KINDS]; uint32_t t[SC3_STEPS_TIMES]; double dsp; struct way way; struct wait_n waits[WK_KINDS]; struct sw_n swaps; _Atomic uint64_t packed; /* bytes of weights that lie in their place */ uint64_t res_at, work; /* where this part has the residual in its work area, and how large that is */ } part[PARTS_MOST]; _Alignas(128) float res[]; } *sh;
static _Atomic uint64_t packed_; /* the same of a model in one part, and of the last one */ static uint32_t n_parts = 1u, part_, parts_least = 1u, n_all /* steps of the whole model */; static struct helper { pid_t pid; int to, from; uint32_t steps; } hp[PARTS_MOST]; static int to_me = -1, from_me = -1, sh_fd = -1; static char **g_av; static int g_ac; static struct ms_list whole;
static int g_only; /* --plan */ static int g_share = 1; /* --share-work: one work area for all parts, which take turns; a request leaves nothing there that a later one needs, and the engine empties its cache before it answers (as with quasar_gen's sessions, share_area()). The residual then stays where it is */
static int shares(void) { return g_share && n_parts > 1u; }
static uint32_t raw_act(int mode, uint32_t K) { return mode == SC3_MODE_BF16_PROBE || mode == SC3_MODE_F32_PROBE ? (uint32_t)align128((uint64_t)K / 32u * 4096u + 8u) : 0u; } /* all other formats are staged in VTCM */
static int share_work(void); /* the area, before the helpers start; its file, or -1 */
/* M rows of the residual, of every stream, to the shared memory between the parts (there: stream by stream without gaps) and back */
static void streams_go(uint8_t *res, uint32_t M, int out) { const size_t z = (size_t)M * ml.width * 4u; for (uint32_t j = 0; j < ml.streams; j++) { uint8_t *const a = res + (size_t)j * g_cap * 8192u, *const b = (uint8_t *)sh->res + j * z; if (out) memcpy(b, a, z); else memcpy(a, b, z); } }
static uint32_t has_head(void) { return part_ + 1u == n_parts; } /* only the last part has the output layer */
static int put_all(int fd, const void *p, size_t n) { for (const char *c = p; n; ) { const ssize_t k = write(fd, c, n); if (k < 0 && errno == EINTR) continue; if (k <= 0) return 1; c += k; n -= (size_t)k; } return 0; }
static int get_all(int fd, void *p, size_t n) { for (char *c = p; n; ) { const ssize_t k = read(fd, c, n); if (k < 0 && errno == EINTR) continue; if (k <= 0) return 1; c += k; n -= (size_t)k; } return 0; }
/* Waiting for something that takes about as long for every token (he_wait.h): asleep until shortly before, then watching. --wait, bits for this program alone (until 2026-12-29 they stood in --half, which the engine reads: a comparison changed both sides). Bit 27: asleep until it is there, to compare; bit 26: the last steps run for all tokens of a prompt; bit 19: a wait that was slept through forgets its estimate, and no wake-up behind the output layer's request, as before 2026-12-29; bit 18: the next connection is woken 0.9 ms ahead where that is not the default, and not where it is (wakes_early) */
static int waits_long(void) { return g_wait >> 27 & 1u; } static int forgets(void) { return g_wait >> 19 & 1u; }
static int wakes_early(void) { return !forgets() && (far_ok != 0) != (g_wait >> 18 & 1u); } /* v81: 0.2 ms a token less with two connections, and the NPU no slower; before v81 not measured */
static void relax(void) { __asm__ volatile("isb"); }
static int sleep_until(double t) { const double d = t - us(); if (d < 60) return 0; const struct timespec s = { (time_t)(d / 1e6), (long)(((uint64_t)d % 1000000u) * 1000u) }; nanosleep(&s, NULL); return us() - t > 300; } /* 1: woken up much too late */
/* the end of a wait: m what was expected, 0 nothing. One that was slept through took no longer than the sleep, so that is noted, and the next sleep is a margin shorter; with nothing noted the next three would be waited for asleep. Unless the processor woke us late: then the estimate may well be right and stays (lowered again and again, it ends below where watching helps) */
static void waited(uint32_t kind, struct he_est *e, double m, double took, int slept, int tardy, int vain) { struct wait_n *const w = w_n + kind; w->n++; w->blind += m <= 0; w->slept += slept != 0; w->tardy += tardy != 0; w->vain += vain != 0; if (slept && !forgets()) { if (!tardy) est_put(e, est_sleep(m), 0); } else est_put(e, took, slept); }
static int woken; /* the DSP was told that a request comes soon: once a request, a second one in a row would count as a request */
/* until fd has something; wake: this session's next request follows, so its DSP side is woken a little ahead: it then watches for as long as the message says */
static void await_fd(int fd, struct he_est *e, double t0, int wake, uint32_t kind) {
    const double m = waits_long() ? 0 : est_get(e); struct pollfd p = { .fd = fd, .events = POLLIN }; int late = 0, tardy = 0, vain = 0;
    if (m > 0) { if (wake && !woken && wakes_early() && m - 900 < est_sleep(m)) { sleep_until(t0 + m - 900); if (poll(&p, 1, 0) == 0) { woken = 1; (void)dspqueue_write_early_wakeup_noblock(S.q, 1500, 0); } }
        tardy = sleep_until(t0 + est_sleep(m)); late = est_sleep(m) > 0 && poll(&p, 1, 0) > 0; if (wake && !late && !woken) { woken = 1; (void)dspqueue_write_early_wakeup_noblock(S.q, 1000, 0); } while ((vain = poll(&p, 1, 0) == 0) && us() - t0 < est_watch(m)) relax(); }
    while (poll(&p, 1, -1) < 0 && errno == EINTR) { } waited(kind, e, m, us() - t0, late, tardy, vain);
}
static int32_t ask_part(uint32_t k, struct ask a) { static struct he_est est[PARTS_MOST]; int32_t rc = 1; const double t0 = us(); const int bad = put_all(hp[k].to, &a, sizeof a); if (!bad && a.what == 2u && a.M == 1u) await_fd(hp[k].from, est + k, t0, k + 2u == n_parts, WK_PART); if (bad || get_all(hp[k].from, &rc, sizeof rc)) { fprintf(stderr, "part %u of %u has ended\n", k + 1u, n_parts); return 1; } return rc; }
static void cuts(uint32_t *cut, const uint64_t *lb, uint64_t tail) { /* the first step of each part */
    uint32_t l = 0; uint64_t sum = 0, most = tail; for (uint32_t k = 0; k < ml.layers; k++) most += lb[k]; cut[0] = 0; cut[n_parts] = ml.n;
    for (uint32_t k = 1; k < n_parts; k++) { const uint32_t l0 = l; while (l < ml.layers - (n_parts - k) && (l == l0 || sum + lb[l] / 2u < most / n_parts * k)) sum += lb[l++]; cut[k] = cut[k - 1u]; while (cut[k] < ml.n && ml.step[cut[k]].layer < l) cut[k]++; if (cut[k] == cut[k - 1u] || cut[k] == ml.n) DIE("the layers cannot be shared out over %u connections", n_parts); }
}
static int parts_fit(const uint32_t *cut, uint64_t tail) { /* the caches into one area, and with extended memory the rest into the ordinary memory of a session; without it SESSION_MOST has seen to that */
    for (uint32_t k = 0; k < n_parts; k++) { uint64_t c = 0; for (uint32_t i = cut[k]; i < cut[k + 1u]; i++) c += cache_of(ml.step + i); if (c > AREA_MOST - 8192u || (far_ok && near_rest(cut[k], cut[k + 1u]) + (k + 1u == n_parts ? tail : 0) > NEAR_MOST)) return 0; }
    return 1;
}
/* what the connections share between them: matrices and caches, in bytes; lb: of each layer, tail: the output matrix. It lies in the last part, which gets fewer layers for it */
static uint64_t share_bytes(uint64_t *lb, uint64_t *tail) {
    const char *const out = ml.tied ? "token_embd.weight" : "output.weight"; uint64_t all = 0; memset(lb, 0, (MS_MAX + 1u) * sizeof *lb); *tail = mtp_bytes = 0;
    for (int i = 0; i < n_q; i++) { const uint64_t z = qe[i].bytes * qe[i].n; unsigned l; if (sscanf(qe[i].name, "blk.%u.", &l) == 1 && l < ml.layers) { lb[l] += z; all += z; } else if (!strcmp(qe[i].name, out)) { all += z; *tail = z; } else if (ml.draft && !strncmp(qe[i].name, "blk.", 4)) { all += z; mtp_bytes += z; } } /* the draft layer stands behind the last one, in the last part */
    for (uint32_t i = 0; i < ml.n; i++) if (ml.step[i].kind == MS_ATTENTION) all += rows_keys(ml.step + i) + ml.step[i].kv_heads * (SC3_ATT_PLANE(g_ctx, ml.step[i].head, g_kind[0]) + SC3_ATT_PLANE(g_ctx, ml.step[i].head, g_kind[1]));
    return all;
}
static void share_out(void) { /* the matrices are listed, none has a place yet */
    static uint64_t lb[MS_MAX + 1]; uint64_t tail = 0; n_all = ml.n - ml.draft; whole = ml; VOC = ml.vocab; pp_cap = g_cap; pp_whole = 1; const uint64_t all = share_bytes(lb, &tail), rest = s_bytes(VOC) + sp_n * sp_z; /* s_bytes() needs pp_cap */
    n_parts = parts_least; while (sh_fd < 0 && n_parts < PARTS_MOST && all / n_parts + all / 50u + rest > SESSION_MOST) n_parts++; if (n_parts > ml.layers) DIE("--parts: more than the model has layers");
    if (sh_fd < 0 && ts_bytes && (all + ts_bytes) / n_parts + (all + ts_bytes) / 50u + rest > SESSION_MOST) { ts_bytes = 0; tell("the small matrix of the output layer would need one more connection to the NPU: the whole one is read for every token"); } /* helpers are told, see below: all have to find the same cuts */
    uint32_t cut[PARTS_MOST + 1u]; for (cuts(cut, lb, tail + ts_bytes + mtp_bytes); sh_fd < 0 && !parts_fit(cut, tail); cuts(cut, lb, tail + ts_bytes + mtp_bytes)) if (++n_parts > PARTS_MOST || n_parts > ml.layers) DIE("a context of %u tokens and batches of %u need more ordinary memory than %u connections have: a shorter --context or a smaller --batch", g_ctx, g_most, n_parts - 1u);
    if (sh_fd < 0 && (int)n_parts > g_links) DIE("%u connections to the NPU needed, %d safe ones are free%s", n_parts, g_links, sw_on ? "; with a smaller --expert-ram fewer are needed" : ""); if (n_parts < 2u) return; /* 2 %: layers are not of one size */
    const size_t z = sizeof *sh + (size_t)sc3_steps_tokens(g_cap, ml.width) * ml.width * 4u * ml.streams; const int me = sh_fd >= 0; /* a helper: a new start of this program with --helper, not a copy of the running one, whose threads a copy would lack; it finds the same cuts */
    if (!me && ((sh_fd = memfd_create("steps_gen parts", 0)) < 0 || ftruncate(sh_fd, (off_t)z))) DIE("no shared memory"); sh = mmap(NULL, z, PROT_READ | PROT_WRITE, MAP_SHARED, sh_fd, 0); if (sh == MAP_FAILED) DIE("out of memory");
    if (shares()) { g_raw_act = SC3_S_RAW_ACT_BYTES; for (int i = 0; i < n_q; i++) { const uint32_t w = raw_act(qe[i].mode, qe[i].K); if (w > g_raw_act) g_raw_act = w; } } /* by all matrices of the model: every part lays the area out alike */
    const int work = !me && shares() && !g_only ? share_work() : -1; if (!me && shares() && !g_only && work < 0) DIE("not enough memory for the work area");
    fflush(stdout); fflush(stderr);
    if (!me) { for (uint32_t k = 0; k + 1u < n_parts; k++) { int a[2], b[2]; if (pipe2(a, O_CLOEXEC) || pipe2(b, O_CLOEXEC)) DIE("no pipe"); char h[80]; snprintf(h, sizeof h, "%u,%u,%d,%d,%d,%d", k, n_parts, a[0], b[1], sh_fd, work);
            char **v = calloc((size_t)g_ac + 9u, sizeof *v), cap[40], sp[16]; if (!v) DIE("out of memory"); memcpy(v, g_av, (size_t)g_ac * sizeof *v); v[g_ac] = (char *)"--helper"; v[g_ac + 1] = h; snprintf(cap, sizeof cap, "%.17g", g_exp_way ? g_exp_ram : 0.0); v[g_ac + 2] = (char *)"--expert-ram"; v[g_ac + 3] = cap; snprintf(sp, sizeof sp, "%u", sp_n); v[g_ac + 4] = (char *)"--expert-spare"; v[g_ac + 5] = sp; if (!ts_bytes) { v[g_ac + 6] = (char *)"--two-stage"; v[g_ac + 7] = (char *)""; } /* what was found here, not to be looked for again */
            const pid_t pid = fork(); if (pid < 0) DIE("no process for part %u", k + 1u); if (!pid) { fcntl(a[0], F_SETFD, 0); fcntl(b[1], F_SETFD, 0); if (work >= 0) fcntl(work, F_SETFD, 0); execv("/proc/self/exe", v); _exit(127); }
            free(v); close(a[0]); close(b[1]); hp[k] = (struct helper){ pid, a[1], b[0], cut[k + 1u] - cut[k] }; int32_t rc; if (get_all(b[0], &rc, sizeof rc) || rc) DIE("part %u of %u could not be planned", k + 1u, n_parts); }
        part_ = n_parts - 1u; }
    if (!has_head()) ml.draft = 0; ml.n = cut[part_ + 1u] - cut[part_]; memmove(ml.step, ml.step + cut[part_], ml.n * sizeof *ml.step);
}
#include "steps_repack.h"
/* ---- how many experts lie in memory ---- */
static uint64_t (*more_room)(uint64_t want, uint64_t must); /* hexed: has other programs give up idle memory, returns what is available then. must: what there is no start without, 0: nothing more than asking */
static int g_question; /* hexed asks whether this machine can run a model, not whether it can right now (--check) */
static uint64_t mem_free(void), mem_all(void); static uint64_t there_is(void) { const char *e = getenv("QUASAR_GEN_TEST_FREE"); return e ? strtoull(e, NULL, 10) : g_question ? mem_all() : mem_free(); } /* tests: bytes */
#define ROOM_SLACK 256000000ull /* what is available goes up and down between planning and loading */
static int is_loaded(const char *n) { return !strncmp(n, "blk.", 4) || !strcmp(n, ml.tied ? "token_embd.weight" : "output.weight") || !strncmp(n, "per_layer_model", 15); }
static uint64_t weights(void) { uint64_t z = 0; for (int i = 0; i < n_q; i++) if (is_loaded(qe[i].name)) z += qe[i].bytes * qe[i].n; return z; }
static uint64_t caches(const struct ms_list *m) { uint64_t z = 0; for (uint32_t i = 0; i < m->n; i++) z += cache_of(m->step + i); return z; }
/* memory for a whole model over so many connections, weights as listed */
static uint64_t need_of(const struct ms_list *m, uint32_t parts) { const int one = g_share || parts < 2u; return (one ? 1u : parts) * s_bytes(m->vocab) + caches(m) + weights() + parts * 40000000ull + (one ? 0u : (uint64_t)g_cap * m->width * 4u) + ts_bytes; }
/* ---- the output layer in two stages (sc3_twostage.h): --two-stage names the file of hexed brew --two-stage. It lies in the last area of the part with the output layer (ts_ar), and the sampling of each answer says whether it is
 * used (ts_set). Without a file, or with one that does not fit, all goes on with the whole matrix ---- */
static float *ts_v, *ts_h; static struct ts_was ts_left; /* a row with places for all tokens, the highest of every 64, and what the last row left there */
static void ts_look(void) {
    if (!ts_name || !*ts_name) return; char t[700]; const char *why = NULL; struct stat st; const int f = open(ts_name, O_RDONLY | O_CLOEXEC);
    if (f < 0 || fstat(f, &st) || pread(f, &ts_head, sizeof ts_head, 0) != (ssize_t)sizeof ts_head || ts_head.magic != SC3_TS_MAGIC || ts_head.version != 1u || ts_head.bytes != (uint64_t)st.st_size) why = "is no such file or cannot be read";
    else if (!ts_fits(ts_name, gguf) || ts_head.vocab != ml.vocab || ts_head.K != ml.width || ts_head.bytes > EXT_MAX) why = "was not made for this model file"; if (f >= 0) close(f);
    if (!why) { ts_bytes = (ts_head.bytes + EXT_UNIT - 1u) / EXT_UNIT * EXT_UNIT; return; }
    snprintf(t, sizeof t, "%s %s: the whole output layer is read for every token, which is a little slower. hexed brew MODEL.gguf --two-stage makes the right one", ts_name, why); tell(t); }
static void ts_area(void) { /* behind all other areas, so that it can be left out */
    if (!ts_bytes || !has_head()) return; if (n_area >= AR_MAX - 1) { ts_bytes = 0; tell("no area is left for the small matrix of the output layer: the whole one is read for every token"); return; } ts_ar = n_area; used[n_area++] = ts_bytes; }
static void ts_load(void) {
    if (ts_ar < 0) return; uint64_t at = 0; ssize_t g = 0; const int f = open(ts_name, O_RDONLY | O_CLOEXEC); while (f >= 0 && at < ts_head.bytes && (g = pread(f, ar[ts_ar] + at, ts_head.bytes - at, (off_t)at)) > 0) at += (uint64_t)g; if (f >= 0) { posix_fadvise(f, 0, 0, POSIX_FADV_DONTNEED); close(f); }
    if (at != ts_head.bytes || memcmp(ar[ts_ar], &ts_head, sizeof ts_head) || !(ts_v = malloc(((size_t)ml.vocab + HE_BLOCKS(ml.vocab)) * 4u))) DIE("%s: cannot be read", ts_name); ts_h = ts_v + ml.vocab; memset(ar[ts_ar] + at, 0, asz[ts_ar] - at); printf("TWO STAGES %.1f MB in area %d\n", (double)at / 1e6, ts_ar); }
static double experts(void) { double z = 0; for (int i = 0; i < n_q; i++) if (is_exps(qe[i].name)) z += (double)(qe[i].bytes * qe[i].n); return z; }
static uint64_t widest(void) { uint64_t z = 1; for (int i = 0; i < n_q; i++) if (is_exps(qe[i].name) && qe[i].bytes * qe[i].n > z) z = qe[i].bytes * qe[i].n; return z; }
/* libraries with SC3_SWAP=1 hold this text (sc3_swap.h) */
/* the library's file: a name without a folder is looked for as the NPU's loader does it, in the folders of ADSP_LIBRARY_PATH */
static int lib_open(void) {
    const char *p = strchr(so_, '/') ? NULL : getenv("ADSP_LIBRARY_PATH"); int f = open(so_, O_RDONLY | O_CLOEXEC); char t[4096];
    for (; f < 0 && p && *p; p += strcspn(p, ";:"), p += *p != 0) if (snprintf(t, sizeof t, "%.*s/%s", (int)strcspn(p, ";:"), p, so_) < (int)sizeof t) f = open(t, O_RDONLY | O_CLOEXEC);
    return f;
}
static int lib_holds(const char *mark, size_t len) { const int f = lib_open(); struct stat st; void *p = MAP_FAILED; if (f >= 0 && !fstat(f, &st) && st.st_size > 0) p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, f, 0); if (f >= 0) close(f); if (p == MAP_FAILED) return 0; const int k = memmem(p, (size_t)st.st_size, mark, len) != NULL; munmap(p, (size_t)st.st_size); return k; }
static int has_states(void) { for (uint32_t i = 0; i < ml.n; i++) if (ml.step[i].kind == MS_GDN || ml.step[i].kind == MS_CONV) return 1; return 0; } /* states that run on, which a wrong guess would spoil */
static int lib_swaps(void) { return lib_holds(SC3_SW_MARK, sizeof SC3_SW_MARK - 1u); }
/* bytes of one expert of the layer that has the largest */
static uint64_t expert_most(void) { static uint64_t z[MS_MAX]; uint64_t most = 0; unsigned l; memset(z, 0, sizeof z); for (int i = 0; i < n_q; i++) if (is_exps(qe[i].name) && sscanf(qe[i].name, "blk.%u.", &l) == 1 && l < MS_MAX) { z[l] += qe[i].bytes * (two_in_one(qe[i].name) ? 2u : 1u); if (z[l] > most) most = z[l]; } return most; }
/* The reserve comes out of the memory for experts, once a part: at most a sixteenth of it, and never what the layers need themselves. held: bytes that would lie in memory without it, least: that must. The number of parts is an estimate; the parts are told what came out */
static void cut_spare(double held, double least) {
    sp_n = 0; if (!sp_ask || !(held < sw_all) || !lib_holds(SC3_SW_MARK_SPARE, sizeof SC3_SW_MARK_SPARE - 1u)) return;
    const uint64_t z = weights() - (uint64_t)sw_all + (uint64_t)held + caches(&ml); uint32_t p = parts_least; sp_z = expert_most(); while (p < PARTS_MOST && z / p + z / 50u + s_bytes(ml.vocab) + sp_ask * sp_z > SESSION_MOST) p++;
    const double k = fmin(held / 16, held - least) / ((double)p * (double)sp_z); sp_n = k < 8 ? 0u : k < sp_ask ? (uint32_t)k : sp_ask; g_exp_ram = fmin(g_exp_ram, held / 1e9) - (double)sp_n * p * (double)sp_z / 1e9;
}
static void list_all(void) { char e[600]; const int max = (int)(sizeof qe / sizeof *qe); static struct sc3_ql_ent all[1024]; n_q = 0;
    for (int b = -1; b < (int)ml.layers + (ml.draft != 0); b++) { const int k = sc3_ql_list(b, b, all, 1024, e, sizeof e); if (k < 0) DIE("%s", e); for (int i = 0; i < k; i++) if (all[i].mode && all[i].R > 1u) { if (n_q == max) DIE("too many matrices"); qat[n_q] = ~0ull; qe[n_q++] = all[i]; } } }
/* bytes of experts that the free connections hold beside all else: share_out()'s rule for the number of connections, solved for them */
static double links_hold(void) { static uint64_t lb[MS_MAX + 1]; uint64_t tail; pp_cap = g_cap; pp_whole = 1; const double n = g_links < (int)PARTS_MOST ? g_links : (int)PARTS_MOST, others = (double)share_bytes(lb, &tail) - experts(); return ((double)SESSION_MOST - (double)s_bytes(ml.vocab)) / (1.0 / n + 1.0 / 50.0) - others - 1e6; }
/* The matrices are listed with their usual kernels. If all experts fit, nothing changes; otherwise the same share of every layer lies in memory, with the smallest kernels (sc3_ql_small): more experts fit, and most of them are packed faster */
static void cut_experts(void) {
    const double all = experts(), hold = links_hold(); uint64_t rest = 0, want = 0, have = 0; const int wide = widest() > EXT_MAX && lib_swaps(); /* one area does not hold all experts of a layer */ if (g_exp_way == 1 && all <= g_exp_ram * 1e9 && !wide) g_exp_way = 0; if (!(all > 0)) g_exp_way = 0;
    const int can = !g_exp_way || g_only || to_me >= 0 || lib_swaps(); if (!can && g_exp_way == 1) DIE("--expert-ram: the NPU library of this build cannot read experts from the model file");
    if (g_exp_way > 1) { uint32_t p = parts_least; const uint64_t z = weights() + caches(&ml); while (p < PARTS_MOST && z / p + z / 50u + s_bytes(ml.vocab) > SESSION_MOST) p++;
        want = need_of(&ml, p) + (uint64_t)g_room; rest = want - (uint64_t)all; have = there_is(); const int links = all > hold; /* not even with enough memory: there are too few connections */
        const uint64_t goal = links ? rest + ROOM_SLACK + (uint64_t)(hold > 0 ? hold : 0) : want; if (have < goal && g_exp_way == 2 && more_room && can) have = more_room(goal, 0);
        if ((have >= want && !links && !wide) || !can) g_exp_way = 0; else { g_exp_fit = g_exp_way; g_exp_way = 1; g_exp_ram = fmin((double)have - (double)rest - (double)ROOM_SLACK, hold) / 1e9; } }
    if (!g_exp_way) return;
    sc3_ql_small(is_exps); list_all(); sw_all = experts(); uint32_t most = 0, few = ~0u; for (uint32_t i = 0; i < ml.n; i++) if (ml.step[i].kind == MS_EXPERTS) { if (ml.step[i].used > most) most = ml.step[i].used; if (ml.step[i].experts < few) few = ml.step[i].experts; }
    const double least = (most + 2.05) / few * sw_all / 1e9; if (g_exp_fit && hold < least * 1e9) DIE("%d safe connections to the NPU are free, too few for this model even with as many experts as possible on the SSD. What helps: closing programs that use the NPU, a shorter --context, a smaller --batch, a smaller file of this model", g_links);
    if (g_exp_fit == 2 && g_exp_ram < least && more_room) { const uint64_t w = rest + ROOM_SLACK + (uint64_t)(least * 1e9); have = more_room(w, w); g_exp_ram = fmin((double)have - (double)rest - (double)ROOM_SLACK, hold) / 1e9; }
    const double area = (double)EXT_MAX / (double)widest(); if (to_me < 0) cut_spare(sw_all * fmin(g_exp_ram * 1e9 / sw_all, area), least * 1e9); else if (sp_n) sp_z = expert_most();
    const double f = fmin(g_exp_ram * 1e9 / sw_all, area);
    if (f < 1.0) for (int i = 0; i < n_q; i++) if (is_exps(qe[i].name)) { const uint32_t two = two_in_one(qe[i].name) ? 2u : 1u, n = (uint32_t)qe[i].n / two, k = f > 0 ? (uint32_t)(n * f) : 0u;
        if (k < most + 2u) { if (g_exp_fit) DIE("not enough free memory: %.1f GB available, and with as many experts as possible on the SSD this model needs %.1f GB, %.1f GB of it to stay free. What helps: closing programs, a shorter --context, a smaller file of this model", (double)have / 1e9, (double)(rest + ROOM_SLACK) / 1e9 + least, g_room / 1e9); DIE("--expert-ram %.2f: a token uses %u experts of a layer, so this model needs at least %.2f GB", g_exp_ram, most, least); }
        if (k >= n) continue; qe[i].n = k * two; q_cut[i] = 1; sw_on = 1; }
    sw_in = experts();
}
/* beta and alpha of a step as one matrix, which the engine reads both of at once: in their own format or in halves. Its number */
static uint32_t join_betas(const struct ms_step *m) {
    const uint32_t l = m->layer, W = ml.width, nb = gdn_betas(m), B = (nb + m->heads + 31u) & ~31u; uint32_t jm = 700u; int jb = (nb + m->heads) % 32u ? -1 : sc3_ql_two(NULL, in_layer(l, MI_T_BETA), in_layer(l, MI_T_ALPHA), &jm); const uint32_t own = jb > 0; if (!own) { jm = 700u; jb = sc3_ql_half(NULL, NULL, B, W); }
    if (jb < 0 || (uint32_t)jb / (B / 32u) > 278528u /* SC3_PPX_RAW_B, a strip in the batch step */) DIE("layer %u: its beta and alpha cannot be joined", l); if (n_dsc >= SC3_DESC_SLOTS - 2u) DIE("more matrices than the engine has places for");
    jnd[n_jnd] = (struct joined){ l, nb, m->heads, own, place_in(1, (uint64_t)jb) }; d_read[n_dsc] = jb; dsc[n_dsc] = (struct sc3_desc){ .blob_off = (uint32_t)jnd[n_jnd++].off, .R = B, .K = W, .mode = jm, .arena_id = 1u }; return n_dsc++; }
/* the reserve, in an area with room for it or one of its own; without room there is none */
static void place_spare(void) {
    const uint64_t z = sp_n * sp_z, most = far_ok ? EXT_MAX : NEAR_AREA; for (uint32_t i = 0; i < n_xp; i++) { const uint32_t t[3] = { xps[i].stride_gate, xps[i].stride_up, xps[i].stride_down }; uint32_t off[3]; if (sw_l[i].slots < sw_l[i].n && sc3_sw_parts(t, xps[i].gate_desc != SC3_STEP_NO_NORM, sw_l[i].two > 1u, off) > sp_z) DIE("the reserve for experts: a place is too small for layer %u", i); }
    int a = 3; while (a < n_area && align128(used[a]) + z > most) a++; if (z > most || a >= AR_MAX - 1) { sp_n = 0; return; }
    if (!far_ok) { uint64_t p = place_size(s_bytes(VOC)); for (int i = 0; i < n_area || i == a; i++) if (i != ts_ar) p += place_size((i < n_area ? align128(used[i]) : 0u) + (i == a ? z : 0u)); if (p > NEAR_PLACES) { sp_n = 0; return; } } /* every area takes a power of two of addresses: better no reserve than no start */
    if (a == n_area) n_area++; sp_ar = (uint32_t)a; sp_at = place_in(a, z);
}
static void plan(void) {
    char e[600]; if (mi_read(gguf, &mi, e, sizeof e) || sc3_gset_open(&gs, gguf, 1, e, sizeof e)) DIE("%s", e); find_rules(); if (ms_build_with(&mi, g_rules, &ml)) DIE("%s", ml.why); find_bytes();
    if (g_mtp) { const char *no = ml.width % 256u ? "its width is no multiple of 256" : !g_only && to_me < 0 && !lib_holds(SC3_STEPS_JOIN_MARK, sizeof SC3_STEPS_JOIN_MARK - 1u) ? "this NPU library does not know draft layers" : !g_only && to_me < 0 && has_states() && !lib_holds(SC3_STEPS_UNDO_MARK, sizeof SC3_STEPS_UNDO_MARK - 1u) ? "this NPU library cannot take back wrong guesses with a model of this kind" : ms_add_draft(&mi, g_rules, &ml) ? ml.why : NULL; if (no) { char t[600]; g_mtp = 0; snprintf(t, sizeof t, "--draft-mtp is left out: %s", no); if (to_me < 0) tell(t); } }
    g_own = ml.width; ml.width = full(g_own); if (g_own != ml.width) for (uint32_t i = 0; i < ml.n; i++) { const struct ms_step *m = ml.step + i; if ((m->kind != MS_DENSE && m->kind != MS_ATTENTION && m->kind != MS_SUM) || (m->flags & MS_CACHE_OF) || (m->kind == MS_ATTENTION && (m->gate != MS_GATE_NONE || (m->flags & MS_PAIRS))) || (m->kind == MS_DENSE && parts_of(m) != 1u) || (m->norm_out >= 0 && ml.eps_out)) DIE("layer %u: a width of %u is no multiple of 256, and one of its steps cannot be filled up", m->layer, g_own); }
    sc3_ql_pairs(in_pairs); sc3_ql_parts(in_parts); sc3_ql_pad(in_pad); sc3_ql_halves(two_in_one); sc3_ql_as_half(in_half); sc3_ql_small(g_repack ? is_exps : NULL); sc3_ql_scales(1); engines_steps(); if (g_multi && !g_only && to_me < 0 && !lib_holds(SC3_STEPS_MARK, sizeof SC3_STEPS_MARK - 1u)) DIE("the NPU library of this build does not know the steps of this model (SC3_STEPS_MULTI)");
    g_cap = ml.width <= 2048u ? g_most : (uint32_t)(((uint64_t)g_most * ml.width + 2047u) / 2048u); if (g_cap > SC3_PP_MAX_M) g_cap = SC3_PP_MAX_M; if (g_cap < 64u) g_cap = 64u; /* a single token needs the work area of some more */
    while (g_cap < SC3_PP_MAX_M && !batch_fits(g_cap, g_most)) g_cap = g_cap + 32u < SC3_PP_MAX_M ? g_cap + 32u : SC3_PP_MAX_M; g_fit = g_most; while (g_fit > 1u && !batch_fits(g_cap, g_fit)) g_fit = g_fit > 32u ? (g_fit - 1u) & ~31u : 1u; if (!batch_fits(g_cap, g_fit)) DIE("the engine's work area is too small for this model");
    if (g_ctx < 32u || g_ctx % 32u) DIE("--context: a multiple of 32");
    sc3_ql_tied(ml.tied); if (sc3_ql_open(gguf, 0, e, sizeof e)) DIE("%s", e); list_all();
    if (g_repack) { repack(g_repack); exit(0); }
    ts_look();
    if (g_exp_way) cut_experts();
    share_out(); uint32_t kept_row = 0; for (uint32_t i = 0; i < MS_MAX; i++) xpm[i].in_desc = SC3_STEP_NO_NORM; near_need = near_rest(0, ml.n); if (far_ok && near_need + near_mats > NEAR_MOST) near_mats = near_need < NEAR_MOST ? NEAR_MOST - near_need : 0; used[0] = 131072u; const uint32_t W = ml.width; uint32_t d0 = 0; const char *const out = ml.tied ? "token_embd.weight" : "output.weight"; for (int i = 0; i < n_q; i++) if (has_head() && !strcmp(qe[i].name, out)) place_matrix(i, 1); if (ml.n + 2u > SC3_STEPS_MAX) DIE("%u steps, more than the engine takes", ml.n);
    for (uint32_t i = 0; i < ml.n; i++) { const struct ms_step *m = ml.step + i; struct sc3_step *s = stp + i; const uint32_t l = m->layer; for (; d0 < n_dsc; d0++) { d_kind[d0] = (uint8_t)stp[i - 1u].kind; d_step[d0] = (uint16_t)(i - 1u); } /* those of the step before */ const int bare = (m->flags & MS_NO_GATE) != 0; if (m->flags & ~(uint32_t)(MS_ADD | MS_STREAMS | MS_MIXED | (m->flags & MS_IDX_WEIGHTS ? MS_IDX_WEIGHTS | MS_INDEXER : 0) /* asked above */ | MS_WINDOW | MS_FREQS | MS_PLAIN_QK | MS_PAIRS | MS_VALUE_NORM | MS_VALUE_KEY | MS_SCALE | MS_BIAS | MS_CACHE_OF | (m->kind == MS_EXPERTS ? MS_ROUTER_BIAS | MS_ROUTER_OWN | MS_FUSED | MS_EXP_SCALE | (m->latent ? MS_LATENT | MS_NO_GATE | MS_EARLY | MS_WEIGHTS_ONE : 0) : m->kind == MS_ROUTE ? ~0 : m->kind == MS_DENSE ? MS_NO_GATE | MS_SHARED : m->kind == MS_GDN ? MS_SPLIT_IN | (m->updates > 1u ? MS_GATE_FIRST : 0) : 0))) DIE("step %u, layer %u: a kind the engine does not know yet (flags %u)", i, l, m->flags);
        *s = (struct sc3_step){ .flags = (m->flags & MS_ADD ? SC3_STEP_ADD : 0u) | (m->norm_out < 0 ? 0u : SC3_STEP_EPS_OUT(ml.eps_out)), .norm_in = m->norm_in < 0 ? SC3_STEP_NO_NORM : norm_of(in_layer(l, m->norm_in)), .norm_out = m->norm_out < 0 ? SC3_STEP_NO_NORM : norm_of(in_layer(l, m->norm_out)), .eps_bits = wide_eps() };
        if (m->flags & MS_SCALE) { float f; floats(in_layer(l, MI_T_OUT_SCALE), 0, 1, &f); if (!(f > 0.0f)) DIE("layer %u: a scale of %g", l, (double)f); s->scale_bits = bits(f); }
        if (ml.streams > 1u) { const int mixer = m->kind == MS_GDN || m->kind == MS_ATTENTION || m->kind == MS_CONV, early = m->kind == MS_ROUTE && (m->flags & MS_EARLY), r = mixer ? MI_T_HC_ATTN_READ : MI_T_HC_FFN_READ; s->scale_bits = early ? numbers_of(in_layer(l, MI_T_HC_EXP_READ), NULL, NULL) : numbers_of(in_layer(l, r), in_layer(l, r + 1), in_layer(l, r + 2)); }
        if (m->kind == MS_ROUTE) { s->kind = SC3_STEP_ROUTE; s->index = kept_row = n_xp++; continue; } /* its row is filled in by the experts' step */
        if (m->kind == MS_INPUTS) { if (n_parts > 1u) DIE("inputs of the layers over several connections are not built yet"); g_in = m->width * mi.layers; s->kind = SC3_STEP_IN; s->norm_in = small_of("per_layer_proj_norm.weight", m->width, 0); sm[n_sm - 1].times = (float)sqrt(0.5); s->norm_out = m->width; float ep; memcpy(&ep, &ml.eps_bits, 4); s->eps_bits = bits((double)ep * W); /* the file's matrix gives sqrt(width) times what is meant */ s->index = matrix("per_layer_model_proj.weight", g_in, W); continue; }
        if (m->kind == MS_JOIN) { s->kind = SC3_STEP_JOIN; s->arena = m->source; const char *const eh = dl_name("eh_proj"); s->index = slices(eh, W, W, 2u); dsc[s->index].blob_off += m->source * stride_of(eh); d_read[s->index] /= 2; continue; } /* its two halves, by inputs (in_parts) */
        if (m->kind == MS_INPUT) { s->kind = SC3_STEP_DENSE; s->index = n_den; den[n_den++] = (struct sc3_dense_layer){ .gate_desc = matrix(in_layer(l, MI_T_IN_GATE), m->width, W), .up_desc = SC3_STEP_NO_NORM, .down_desc = matrix(in_layer(l, MI_T_IN_PROJ), W, m->width), .act = m->act == MS_GELU ? SC3_ACT_GELU : SC3_ACT_SILU, .in_row = g_in, .in_at = m->width * l }; continue; }
        if (m->kind == MS_DENSE) { const uint32_t P = parts_of(m);
            if (P > 1u) { const char *g = bare ? "" : in_layer(l, MI_T_FFN_GATE), *u = in_layer(l, role_of(m, MI_T_FFN_UP)), *d = in_layer(l, role_of(m, MI_T_FFN_DOWN)); const uint32_t zg = stride_of(g) / P, zu = stride_of(u) / P, zd = stride_of(d), F = m->width / P, dg = bare ? SC3_STEP_NO_NORM : matrix(g, m->width, W), du = matrix(u, m->width, W), dd = slices(d, W, F, P); if (!bare) dsc[dg].R = F; dsc[du].R = F;
                s->kind = SC3_STEP_EXP; s->index = n_xp; sw_l[n_xp].n = sw_l[n_xp].slots = P; xps[n_xp++] = (struct sc3_exp_layer){ .router_desc = SC3_STEP_NO_NORM, .gate_desc = dg, .up_desc = du, .down_desc = dd, .n = P, .used = P, .act = act_of(m), .stride_gate = zg, .stride_up = zu, .stride_down = zd, .bias_off = SC3_STEP_NO_NORM }; continue; }
            s->kind = SC3_STEP_DENSE; s->index = n_den; den[n_den++] = (struct sc3_dense_layer){ .gate_desc = bare ? SC3_STEP_NO_NORM : matrix(in_layer(l, role_of(m, MI_T_FFN_GATE)), full(m->width), W), .up_desc = matrix(in_layer(l, role_of(m, MI_T_FFN_UP)), full(m->width), W), .down_desc = matrix(in_layer(l, role_of(m, MI_T_FFN_DOWN)), W, full(m->width)), .act = act_of(m), .own = own_of(m->width) }; if (!bare) read_own(den[n_den - 1u].gate_desc, den[n_den - 1u].up_desc, m->width); }
        else if (m->kind == MS_CONV) { s->kind = SC3_STEP_CONV; s->index = n_con; con[n_con++] = (struct sc3_conv_layer){ .in_desc = matrix(in_layer(l, MI_T_SC_IN), 3u * W, W), .out_desc = matrix(in_layer(l, MI_T_SC_OUT), W, W), .len = m->kernel, .taps_off = small_of(in_layer(l, MI_T_SC_CONV), (uint64_t)m->kernel * W, m->kernel), .state_arena = 2u, .state_off = (uint32_t)place_in(2, (m->kernel - 1ull) * W * 4u) }; con[n_con - 1u].undo_off = undo_at(m); }
        else if (m->kind == MS_ATTENTION) { s->kind = SC3_STEP_ATT; s->index = n_att; struct sc3_att_layer *a = att + n_att++; const uint32_t Q = m->heads * m->head, K = m->kv_heads * m->head; const uint32_t ring = ring_of(m); const uint32_t gv = m->gate == MS_GATE_VALUE; if (gv && (m->flags & MS_PAIRS)) DIE("layer %u: positions in pairs and a gate a value are not known to the engine together", l);
            *a = (struct sc3_att_layer){ .q_desc = matrix(in_layer(l, MI_T_Q), gv ? 2u * Q : Q, W), .k_desc = m->flags & MS_CACHE_OF ? SC3_STEP_NO_NORM : matrix(in_layer(l, MI_T_K), K, W), .v_desc = m->flags & MS_CACHE_OF ? SC3_STEP_NO_NORM : m->flags & MS_VALUE_KEY ? 0u : matrix(in_layer(l, MI_T_V), K, W), .o_desc = matrix(in_layer(l, MI_T_O), W, m->gate == MS_GATE_NONE ? full(Q) : Q), .z_own = m->gate == MS_GATE_OWN, .z_desc = m->gate == MS_GATE_OWN ? matrix(in_layer(l, MI_T_GATE), Q, W) : 0u, .heads = m->heads, .kv_heads = m->kv_heads, .hd = m->head, .rot = g_multi && !(m->theta > 0) ? 0u /* no positions, and a library that takes none */ : m->rot, .window = m->flags & MS_WINDOW ? m->window : 0u, .gate = m->gate == MS_GATE_HEAD ? SC3_ATT_GATE_HEAD : gv || m->gate == MS_GATE_OWN ? SC3_ATT_GATE_VALUE : SC3_ATT_GATE_NONE,
                .seq_max = g_ctx, .ring = ring, .eps_bits = ml.eps_bits, .scale_bits = bits(m->scale), .q_norm_off = head_norm(m, MI_T_Q_NORM), .k_norm_off = m->flags & MS_CACHE_OF ? SC3_STEP_NO_NORM : head_norm(m, MI_T_K_NORM), .reads = m->flags & MS_CACHE_OF ? 1u : 0u, .kv_type = SC3_KV_TYPES(g_kind[0], g_kind[1]), .plain_keys = g_plain, .rope_arena = 1u, .rope_off = g_multi && !(m->theta > 0) ? 0u : positions(m->theta, m->rot, m->flags & MS_FREQS ? 1u : 0u), .kv_arena = 2u, .v_norm = m->flags & MS_VALUE_NORM ? 1u : 0u };
            if (m->flags & MS_VALUE_KEY) a->v_desc = a->k_desc; /* one matrix, calculated once */
            if (m->flags & MS_BIAS) { if (gv || a->reads || (m->flags & (MS_PAIRS | MS_VALUE_KEY))) DIE("layer %u: numbers added to queries and keys are not known to the engine together with these gates, positions or values", l); a->q_bias_off = bias_of(in_layer(l, MI_T_Q_BIAS), Q, dsc[a->o_desc].K); a->k_bias_off = small_of(in_layer(l, MI_T_K_BIAS), K, 0); a->v_bias_off = small_of(in_layer(l, MI_T_V_BIAS), K, 0); }
            if (a->gate == SC3_ATT_GATE_HEAD) a->gate_off = small_of(in_layer(l, MI_T_GATE), (uint64_t)m->heads * W, 0); if (a->reads) { const struct sc3_att_layer *o = NULL; for (uint32_t k = 0; k < i && !o; k++) if (ml.step[k].kind == MS_ATTENTION && ml.step[k].layer == m->source) o = att + stp[k].index; if (!o) DIE("layer %u reads the keys and values of layer %u, which is not in this connection", l, m->source); a->k_off = o->k_off; a->v_off = o->v_off; }
            else { a->k_off = (uint32_t)place_in(2, cache_part(m, 0)); a->v_off = (uint32_t)place_in(2, cache_part(m, 1)); }
            if (m->flags & MS_IDX_WEIGHTS) { atm[n_att - 1u] = (struct sc3_att_more){ .q_desc = matrix(in_layer(l, MI_T_IDX_QB), m->idx_heads * m->idx_len, W), .k_desc = matrix(in_layer(l, MI_T_IDX_KB), m->idx_len, W), .heads = m->idx_heads, .d = m->idx_len, .top = m->idx_top, .eps_bits = bits(mi.idx_eps),
                .q_norm_off = small_of(in_layer(l, MI_T_IDX_Q_NORM), W, 0), .q_bias_off = small_of(in_layer(l, MI_T_IDX_Q_NORM_BIAS), W, 0), .k_norm_off = small_of(in_layer(l, MI_T_IDX_K_NORM), m->idx_len, 0), .k_bias_off = small_of(in_layer(l, MI_T_IDX_K_NORM_BIAS), m->idx_len, 0), .k_off = (uint32_t)place_in(2, rows_keys(m)) };
                atm[n_att - 1u].proj_off = small_of(in_layer(l, MI_T_IDX_PROJ), (uint64_t)m->idx_heads * W, 0); sm[n_sm - 1].times = (float)(1.0 / sqrt((double)m->idx_heads * m->idx_len)); } }
        else if (m->kind == MS_EXPERTS) { if (full(m->width) > SC3_EXP_MAX_F) DIE("layer %u: experts of width %u, the engine takes %u", l, m->width, SC3_EXP_MAX_F); const uint32_t row = m->latent ? kept_row : n_xp++, L = m->latent ? m->latent : W; s->kind = SC3_STEP_EXP; s->index = row; const uint32_t two = m->flags & MS_FUSED ? 2u : 1u; const char *g = bare ? "" : in_layer(l, two > 1u ? MI_T_EXP_GATE_UP : MI_T_EXP_GATE), *u = two > 1u ? g : in_layer(l, MI_T_EXP_UP), *d = in_layer(l, MI_T_EXP_DOWN); const uint32_t zg = stride_of(g) * two, zu = stride_of(u) * two, zd = stride_of(d); /* now: in_layer keeps four names, and router and bias are two more */ uint32_t in = m->experts; for (int q = 0; q < n_q; q++) if (q_cut[q] && !strcmp(qe[q].name, d)) in = (uint32_t)qe[q].n; if (row >= SC3_SW_LAYERS && sw_on) DIE("--expert-ram: more layers of experts than the engine takes"); { struct cut_layer *y = sw_l + row; y->n = m->experts; y->slots = in; y->two = two; snprintf(y->name[0], sizeof y->name[0], "%s", g); snprintf(y->name[1], sizeof y->name[1], "%s", u); snprintf(y->name[2], sizeof y->name[2], "%s", d); } const uint32_t dg = bare ? SC3_STEP_NO_NORM : slices(g, full(m->width), L, two * in), du = slices(u, full(m->width), L, two * in), dd = slices(d, L, full(m->width), in); if (two > 1u) dsc[du].blob_off += stride_of(u); /* the second of each pair */ if (!bare) d_read[dg] *= (double)m->used / in / two; d_read[du] *= (double)m->used / in / two; d_read[dd] *= (double)m->used / in; if (!bare) read_own(dg, du, m->width);
            xps[row] = (struct sc3_exp_layer){ .router_desc = matrix(in_layer(l, MI_T_ROUTER), m->experts, W), .gate_desc = dg, .up_desc = du, .down_desc = dd, .n = m->experts, .used = m->used, .gating = m->sigmoid ? 2u : 1u, .act = act_of(m), .w_arena = 0, .own = own_of(m->width), .stride_gate = zg, .stride_up = zu, .stride_down = zd,
                .bias_off = m->flags & MS_ROUTER_BIAS ? small_of(in_layer(l, MI_T_ROUTER_BIAS), m->experts, 0) : SC3_STEP_NO_NORM };
            if (m->flags & MS_ROUTER_OWN) { xps[row].router_norm = small_of(in_layer(l, MI_T_ROUTER_SCALE), W, 0); sm[n_sm - 1].times = 1.0f / sqrtf((float)W); } if (m->flags & MS_EXP_SCALE) xps[row].scale_off = small_of(in_layer(l, MI_T_EXP_SCALE), m->experts, 0); else if (m->weight > 0 && m->weight != 1) xps[row].scale_off = const_of(m->experts, m->weight);
            if (m->latent) xpm[row] = (struct sc3_exp_more){ .in_desc = matrix(in_layer(l, MI_T_LATENT_DOWN), L, W), .out_desc = matrix(in_layer(l, MI_T_LATENT_UP), W, L), .norm_off = small_of(in_layer(l, MI_T_LATENT_NORM), L, 0), .eps_bits = ml.eps_bits }; }
        else if (m->kind == MS_GDN && m->updates > 1u) { const uint32_t V = m->heads, r = m->updates; if (m->head != 128u || m->value != 64u || m->kernel != 4u || V % 4u || V > 32u || r > 8u || m->act != MS_SILU) DIE("layer %u: GDN of %u updates a token with %u heads of %u and %u, reach %u: the engine takes up to 32 heads of 128 and 64, reach 4", l, r, V, m->head, m->value, m->kernel);
            s->kind = SC3_STEP_GDNX; s->index = n_gdx; gdm[n_gdx] = (struct sc3_gdnx_more){ .updates = r, .eps_out_bits = ml.eps_bits, .decay_min_bits = bits(m->decay_min), .k_desc = matrix(in_layer(l, MI_T_K), V * r * 128u, W), .v_desc = matrix(in_layer(l, MI_T_V), V * r * 64u, W) }; struct sc3_gdnx_layer *g = gdx + n_gdx++;
            *g = (struct sc3_gdnx_layer){ .qkv_desc = matrix(in_layer(l, MI_T_Q), V * 128u, W), .gate_desc = matrix(in_layer(l, MI_T_GATE), V * 64u, W), .out_desc = matrix(in_layer(l, MI_T_O), W, V * 64u), .heads = V, .eps_bits = bits(m->eps), .gate = SC3_GDN_GATE_SILU, .w_arena = 0u, .taps_off = small_of(in_layer(l, MI_T_CONV1D), 4ull * gdn_rows(m), 4u), .state_arena = 2u };
            g->dt_off = small_of(in_layer(l, MI_T_DT), V, 0); g->a_off = small_of(in_layer(l, MI_T_A_WEIGHT), V, 0); g->norm_off = small_of(in_layer(l, MI_T_SSM_NORM), V * 64u, 0); g->ring_off = (uint32_t)place_in(2, gdn_rows(m) * 12ull); g->state_off = (uint32_t)place_in(2, V * gdn_state(m)); g->undo_off = undo_at(m); g->ba_desc = join_betas(m); }
        else if (m->kind == MS_GDN) { const uint32_t V = m->heads, C = (2u * m->kv_heads + V) * m->head; if (m->kv_heads != 16u || m->head != 128u || m->kernel != 4u || V % 2u || V > 96u) DIE("layer %u: GDN with %u and %u heads of %u, reach %u: the engine takes 16 key heads and up to 96 value heads of 128, reach 4", l, m->kv_heads, V, m->head, m->kernel);
            if (!has_tensor(l, MI_T_QKV) || !has_tensor(l, MI_T_GATE) || !has_tensor(l, MI_T_BETA) || !has_tensor(l, MI_T_ALPHA)) DIE("layer %u: GDN with joined inputs: quasar_gen runs those", l);
            s->kind = SC3_STEP_GDNX; s->index = n_gdx; struct sc3_gdnx_layer *g = gdx + n_gdx++;             *g = (struct sc3_gdnx_layer){ .qkv_desc = matrix(in_layer(l, MI_T_QKV), C, W), .gate_desc = matrix(in_layer(l, MI_T_GATE), V * 128u, W), .out_desc = matrix(in_layer(l, MI_T_SSM_OUT), W, V * 128u), .heads = V, .eps_bits = ml.eps_bits, .gate = m->act == MS_SILU ? SC3_GDN_GATE_SILU : SC3_GDN_GATE_SIGMOID, .w_arena = 0u, .taps_off = small_of(in_layer(l, MI_T_CONV1D), 4ull * C, 4u), .state_arena = 2u };
            g->dt_off = small_of(in_layer(l, MI_T_DT), V, 0); g->a_off = small_of(in_layer(l, MI_T_A), V, 0); g->norm_off = small_of(in_layer(l, MI_T_SSM_NORM), 128u, 0); g->ring_off = (uint32_t)place_in(2, C * 12ull); g->state_off = (uint32_t)place_in(2, V * 65536ull); g->undo_off = undo_at(m); g->ba_desc = join_betas(m); }
        else if (m->kind == MS_SUM) s->kind = SC3_STEP_SUM;
        else DIE("step %u, layer %u: a kind that is not connected here yet", i, l); }
    for (; d0 < n_dsc; d0++) { d_kind[d0] = (uint8_t)stp[ml.n - 1u].kind; d_step[d0] = (uint16_t)(ml.n - 1u); }
    if (has_head()) { stp[ml.n] = (struct sc3_step){ .kind = SC3_STEP_OUT, .norm_in = norm_of(find("output_norm.weight") ? "output_norm.weight" : "token_embd_norm.weight" /* as LFM2 files call it */), .norm_out = SC3_STEP_NO_NORM, .eps_bits = wide_eps(), .scale_bits = ml.streams > 1u ? numbers_of("hc_head_read.weight", NULL, NULL) : 0u }; const uint32_t d = matrix(out, ml.vocab, W); d_kind[d] = SC3_STEP_OUT; d_step[d] = (uint16_t)ml.n; }
    if (sw_on) { uint32_t n[SC3_SW_LAYERS], k[SC3_SW_LAYERS]; for (uint32_t i = 0; i < n_xp; i++) { n[i] = sw_l[i].n; k[i] = sw_l[i].slots; } if (!n_xp) sp_n = 0; if (sp_n) place_spare(); sw_bytes = sc3_sw_layout_spare(NULL, n, k, n_xp, sp_n); if (n_xp && !sw_bytes) DIE("--expert-ram: these layers cannot be cut"); sw_at = place_in(0, sw_bytes); if (!n_xp) sw_on = 0; } /* in area 0: area 2 is emptied for every new text */
    uint64_t kept = 0, near = s_bytes(ml.vocab); for (uint32_t i = 0; i < ml.n; i++) kept += cache_of(ml.step + i); if (kept != used[2]) DIE("caches of %llu bytes were counted, %llu placed", (unsigned long long)kept, (unsigned long long)used[2]);
    for (int a = 0; a < 3; a++) { used[a] = align4k(used[a] + 4096u); near += used[a]; if (used[a] >= AREA_MOST) DIE("area %d needs %.2f GB, more than one can have: a shorter --context, or a smaller file", a, (double)used[a] / 1e9); }
    if (far_ok && near > NEAR_MOST) DIE("%.2f GB of ordinary memory, more than the %.2f one connection has: a shorter --context, a smaller --batch or more --parts", (double)near / 1e9, (double)NEAR_MOST / 1e9);
    if (ml.draft) dl_open();
    ts_area(); double far = 0; for (int a = 3; a < n_area; a++) { used[a] = (used[a] + EXT_UNIT - 1u) / EXT_UNIT * EXT_UNIT; far += (double)used[a]; }
    if (!shares()) g_raw_act = SC3_S_RAW_ACT_BYTES; for (uint32_t i = 0; i < n_dsc; i++) { const uint32_t w = raw_act((int)dsc[i].mode, dsc[i].K); if (w > g_raw_act) { if (shares()) DIE("a matrix of this part needs a larger work area than the list of all says"); g_raw_act = w; } }
    VOC = ml.vocab; pp_cap = g_cap; pp_whole = 1;
    if (!far_ok) { uint64_t p = place_size(s_bytes(VOC)), z = s_bytes(VOC); for (int a = 0; a < n_area; a++) { p += place_size(used[a]); z += used[a]; } if (ts_ar >= 0 && (p > NEAR_PLACES || z > 3150000000ull)) { p -= place_size(used[ts_ar]); z -= used[ts_ar]; n_area--; ts_ar = -1; ts_bytes = 0; tell("this NPU has no room for the small matrix of the output layer: the whole one is read for every token"); } printf("NPU v%d: %.2f GB in %d areas, which take %.2f GB of addresses\n", g_dsp, (double)z / 1e9, n_area + 1, (double)p / 1e9); if (p > NEAR_PLACES || z > 3150000000ull) DIE("more than one connection of this NPU can have: a shorter --context, a smaller --batch or more --parts"); }
    if (n_parts > 1u) printf("PART %u of %u: layers %u to %u\n", part_ + 1u, n_parts, ml.step[0].layer, ml.step[ml.n - 1u].layer);
    printf("BATCHES of up to %u tokens (asked for: %u), work area for %u\n", g_fit, g_most, g_cap); static const char *const kinds[SC3_KV_TILES] = { SC3_KV_TILE_NAMES }; printf("CACHE keys %s%s, values %s\n", kinds[g_kind[0]], g_kind[0] && g_plain ? " (not rotated)" : "", kinds[g_kind[1]]); printf("PLAN %u steps, %u matrices; MB: %.1f small, %.1f matrices and positions, %.1f caches for %u tokens, %.1f work, %.1f in %d areas of extended memory\n", ml.n, n_dsc, (double)used[0] / 1e6, (double)used[1] / 1e6, (double)used[2] / 1e6, g_ctx, (double)s_bytes(VOC) / 1e6, far / 1e6, n_area - 3);
    if (g_exp_way) printf("EXPERTS %.2f of %.2f GB in memory (%.0f %%)%s\n", sw_in / 1e9, sw_all / 1e9, sw_all > 0 ? 100 * sw_in / sw_all : 100, sw_in < sw_all ? ", the others are read from the model file" : ""); if (sw_on && sp_n) printf("RESERVE %u places of %.2f MB that all layers of a part share\n", sp_n, (double)sp_z / 1e6);
    if (sw_on && to_me < 0) { char t[300]; snprintf(t, sizeof t, "%.1f GB of the experts are in memory, the other %.1f GB are read from the SSD when they are needed, so answers are slower than with all in memory", sw_in / 1e9, (sw_all - sw_in) / 1e9); tell(t); if (!gs.g.repacked_version) tell("a repacked copy of this model reads experts faster and saves power: hexed brew MODEL.gguf --repack"); }
}
/* the slots, their reader and the experts that lie there at first */
static void fill_slots(void) {
    if (!sw_on) return; uint32_t n[SC3_SW_LAYERS], k[SC3_SW_LAYERS], a = 0, b = 0; char e[600]; const double t0 = us(); for (uint32_t i = 0; i < n_xp; i++) { n[i] = sw_l[i].n; k[i] = sw_l[i].slots; } struct sc3_sw_head *h = (struct sc3_sw_head *)(ar[0] + sw_at);
    if (sc3_sw_init_spare(h, sw_bytes, n, k, n_xp, 0.985f, NULL, sp_n) || sr_open(&swr, h)) DIE("the tables of the experts cannot be made");
    for (uint32_t i = 0; i < n_xp; i++) if (k[i] < n[i]) { const struct sc3_exp_layer *g = xps + i; const uint32_t d[3] = { g->gate_desc, g->up_desc, g->down_desc }, z[3] = { g->stride_gate, g->stride_up, g->stride_down }, two = sw_l[i].two; uint32_t off[3]; sc3_sw_parts(z, g->gate_desc != SC3_STEP_NO_NORM, two > 1u, off);
        for (uint32_t j = g->gate_desc == SC3_STEP_NO_NORM; j < 3u; j++) { uint8_t *const to = ar[dsc[d[j]].arena_id] + dsc[d[j]].blob_off; const uint32_t had = swr.layer[i].n; if (sr_add(&swr, i, sw_l[i].name[j], j < 2u ? two : 1u, two > 1u && j == 1u, to, z[j], e, sizeof e)) DIE("%s", e); if (sp_n) sr_reserve(&swr, i, had, to, ar[sp_ar] + sp_at + off[j], sp_z); } }
    if (sr_fill(&swr, 4, &a, &b)) DIE("expert %u of layer %u cannot be read or packed", b, a); if (sr_start(&swr, SR_THREADS)) DIE("no threads to read experts"); printf("SLOTS filled in %.1f s\n", (us() - t0) / 1e6);
}
/* since the last call: how often an expert was not there, and what that cost. For M tokens */
static struct sw_n swaps_now(void) { const struct sc3_sw_head *const h = swr.h; return !sw_on ? (struct sw_n){ 0 } : (struct sw_n){ h->picks, h->misses, h->waited, atomic_load(&swr.bytes), atomic_load(&swr.read_ns), atomic_load(&swr.pack_ns), h->ahead }; }
static double swap_say(const char *what, uint32_t tokens) { /* ms a token the NPU waited */
    static struct sw_n was; if (!sw_on || !tokens) return 0; struct sw_n n = swaps_now(); for (uint32_t i = 0; i + 1u < n_parts; i++) { const struct sw_n *const q = &sh->part[i].swaps; n.picks += q->picks; n.misses += q->misses; n.waited += q->waited; n.bytes += q->bytes; n.read += q->read; n.pack += q->pack; n.ahead += q->ahead; } /* all connections */
    const uint32_t p = n.picks - was.picks, m = n.misses - was.misses; const double t = tokens;
    printf("SWAP %s: %.1f %% of %u picks were not in memory; a token: %.2f experts, %.1f MB read, the NPU waited %.2f ms; threads: %.2f ms reading, %.2f packing; %.2f experts ordered at the choice of a batch\n", what, p ? 100.0 * m / p : 0, p, m / t, (double)(n.bytes - was.bytes) / 1e6 / t, (double)(n.waited - was.waited) / 19200.0 / t, (double)(n.read - was.read) / 1e6 / t, (double)(n.pack - was.pack) / 1e6 / t, (double)(n.ahead - was.ahead) / t); const double ms = (double)(n.waited - was.waited) / 19200.0 / t; was = n; return ms;
}
/* everything that is no matrix of the file as it is: norms and other small numbers, beta and alpha in one matrix, positions */
static void fill_small(void) {
    for (int i = 0; i < n_nu; i++) { float *d = (float *)(ar[0] + nu[i].off), t[9]; const uint32_t n = ml.streams; memset(d, 0, 128); floats(nu[i].name[0], 0, n, d); if (!*nu[i].name[1]) continue; floats(nu[i].name[1], 0, n, d + 3); floats(nu[i].name[2], 0, n * n, t); for (uint32_t j = 0; j < n; j++) for (uint32_t k = 0; k < n; k++) d[6u + 3u * j + k] = t[j * n + k]; }
    for (int i = 0; i < n_sm; i++) { float *d = (float *)(ar[0] + sm[i].off); if (!*sm[i].name) { for (uint64_t j = 0; j < sm[i].n; j++) d[j] = sm[i].times; continue; } if (!sm[i].turn) { floats(sm[i].name, 0, sm[i].n, d); memset(d + sm[i].n, 0, sm[i].pad * 4u); if (sm[i].times != 1.0f) for (uint64_t j = 0; j < sm[i].n; j++) d[j] *= sm[i].times; if (sm[i].pairs) { float t[1024]; const uint32_t r = sm[i].pairs; if (r > 1024u) DIE("%s: a head too large", sm[i].name); memcpy(t, d, r * 4u); for (uint32_t j = 0; j < r; j++) d[j / 2u + (j & 1u) * (r / 2u)] = t[j]; } continue; } float *t = malloc(sm[i].n * 4u); if (!t) DIE("out of memory"); floats(sm[i].name, 0, sm[i].n, t); const uint64_t w = sm[i].n / sm[i].turn; for (uint64_t c = 0; c < w; c++) for (uint32_t j = 0; j < sm[i].turn; j++) d[j * w + c] = t[c * sm[i].turn + j]; free(t); }
    for (int i = 0; i < n_jnd; i++) { const uint32_t V = jnd[i].beta, B = (V + jnd[i].alpha + 31u) & ~31u, W = ml.width; if (jnd[i].own) { uint32_t m; if (sc3_ql_two(ar[1] + jnd[i].off, in_layer(jnd[i].layer, MI_T_BETA), in_layer(jnd[i].layer, MI_T_ALPHA), &m) < 0) DIE("layer %u: beta and alpha cannot be packed", jnd[i].layer); continue; } float *f = malloc((size_t)V * W * 4u); uint16_t *h = calloc((size_t)B * W, 2u); if (!f || !h) DIE("out of memory");
        for (uint32_t k = 0; k < 2u; k++) { const char *nm_ = in_layer(jnd[i].layer, k ? MI_T_ALPHA : MI_T_BETA); const size_t z = (size_t)(k ? jnd[i].alpha : V) * W; floats(nm_, 0, z, f); ggml_fp32_to_fp16_row(f, (ggml_fp16_t *)h + (size_t)k * V * W, (int64_t)z); for (size_t j = 0; j < z; j++) if ((h[(size_t)k * V * W + j] & 0x7C00u) == 0x7C00u) DIE("%s: numbers too large for the engine", nm_); }
        if (sc3_ql_half(ar[1] + jnd[i].off, h, B, W) < 0) DIE("layer %u: beta and alpha cannot be packed", jnd[i].layer); free(f); free(h); }
    for (int i = 0; i < n_rp; i++) { const uint32_t h = rp[i].rot / 2u; float by[512]; for (uint32_t j = 0; j < h; j++) by[j] = 1.f; if (rp[i].freqs) floats("rope_freqs.weight", 0, h, by); float *d = (float *)(ar[1] + rp[i].off);
        for (uint32_t p = 0; p < g_ctx; p++) for (uint32_t j = 0; j < h; j++) { const double a = p * pow(rp[i].theta, -2.0 * j / rp[i].rot) / by[j]; if (!(rp[i].theta > 0)) { d[(size_t)p * 2u * h + j] = 1.f; d[(size_t)p * 2u * h + h + j] = 0.f; continue; } /* a layer without positions */ d[(size_t)p * 2u * h + j] = (float)cos(a); d[(size_t)p * 2u * h + h + j] = (float)sin(a); } }
}
/* ---- the session. The header's fixed part is qsetup's (sc3_quasar_dev_main.c) ---- */
static void fill_areas(void) {
    char e[600]; static const char *nm[SC3_DESC_SLOTS * 2]; static uint8_t *to[SC3_DESC_SLOTS * 2]; static uint64_t z[SC3_DESC_SLOTS * 2]; int k = 0; for (int i = 0; i < n_q; i++) if (qat[i] != ~0ull && !q_cut[i]) { z[k] = qe[i].bytes * qe[i].n; nm[k] = qe[i].name; to[k++] = ar[qar[i]] + qat[i]; } const double t0 = us();
    _Atomic uint64_t *const done = part_ + 1u < n_parts ? &sh->part[part_].packed : &packed_; for (int at = 0; at < k; at += 24) { const int n = k - at < 24 ? k - at : 24; if (sc3_ql_fill(n, nm + at, to + at, 4, e, sizeof e)) DIE("%s", e); for (int i = 0; i < n; i++) atomic_fetch_add(done, z[at + i]); } /* some at a time: those that are cut, turned or padded are copied first */
    ts_load(); printf("PACKED %d matrices in %.1f s\n", k, (us() - t0) / 1e6);
    fill_small();
}
/* areas, steps and their tables into the header area, and the engine's own check of them. Touches no DSP: --plan does it, too */
static int table(struct sc3_header *H, uint8_t *w0) {
    H->ma_arena_table_off = (uint32_t)align128(sizeof *H);
    struct sc3_arena *at = (struct sc3_arena *)(w0 + H->ma_arena_table_off); static uint32_t kd[AR_MAX]; const uint32_t na = (uint32_t)n_ar; for (uint32_t i = 0; i <= na; i++) { kd[i] = i == na ? SC3_ARENA_KIND_S_NORMAL : i == 2u ? SC3_ARENA_KIND_STATE_NORMAL : i > 2u && far_ok ? SC3_ARENA_KIND_W_EXT : SC3_ARENA_KIND_W_NORMAL; at[i] = (struct sc3_arena){ .id = i, .kind = kd[i], .size = i == na ? s_bytes(VOC) : asz[i] }; }
    uint32_t o = (uint32_t)align128(H->ma_arena_table_off + (na + 1u) * sizeof *at); struct sc3_steps_head hd = { .magic = SC3_STEPS_MAGIC, .width = ml.width, .n_steps = (uint16_t)(ml.n + has_head()) }; int xm = 0, gm = 0, am = 0; for (uint32_t i = 0; i < n_att; i++) am |= atm[i].heads != 0u; for (uint32_t i = 0; i < n_xp; i++) xm |= xpm[i].in_desc != SC3_STEP_NO_NORM; for (uint32_t i = 0; i < n_gdx; i++) gm |= gdm[i].updates != 0u; hd.more = (uint8_t)((ml.streams > 1u ? ml.streams | (part_ ? 0u : SC3_STEPS_EMB) : 0u) | (xm ? SC3_STEPS_EXP_MORE : 0u) | (gm ? SC3_STEPS_GDN_MORE : 0u) | (am ? SC3_STEPS_ATT_MORE : 0u)); H->chain_tab_off = o; H->chain_n = ml.n + 1u + has_head(); memcpy(w0 + o + 32u, stp, (ml.n + has_head()) * 32u); o = (uint32_t)align128(o + H->chain_n * 32u);
#define MORE(tab, rows, cnt, more, on) do { if ((cnt) && (on)) { hd.tab = (struct sc3_steps_tab){ (uint16_t)(o / 128u), (uint16_t)(cnt) }; if (o + (cnt) * (sizeof *(rows) + sizeof *(more)) > 131072u) DIE("the tables do not fit"); memcpy(w0 + o, rows, (cnt) * sizeof *(rows)); memcpy(w0 + o + (cnt) * sizeof *(rows), more, (cnt) * sizeof *(more)); o = (uint32_t)align128(o + (cnt) * (sizeof *(rows) + sizeof *(more))); } else TABLE(tab, rows, cnt); } while (0) /* a second table right behind the first */
#define TABLE(tab, rows, cnt) do { if (cnt) { hd.tab = (struct sc3_steps_tab){ (uint16_t)(o / 128u), (uint16_t)(cnt) }; if (o + (cnt) * sizeof *(rows) > 131072u) DIE("the tables do not fit"); memcpy(w0 + o, rows, (cnt) * sizeof *(rows)); o = (uint32_t)align128(o + (cnt) * sizeof *(rows)); } } while (0)
    TABLE(dense, den, n_den); TABLE(conv, con, n_con); MORE(att, att, n_att, atm, am); MORE(exp, xps, n_xp, xpm, xm); MORE(gdn, gdx, n_gdx, gdm, gm); memcpy(w0 + H->chain_tab_off, &hd, sizeof hd); memcpy(H->desc, dsc, n_dsc * sizeof *dsc); H->n_desc = n_dsc; H->head_desc = has_head() ? n_dsc - 1u : 0u;
    if (sw_on) { if (o > SC3_SW_WHERE_AT) DIE("the tables do not fit"); struct sc3_sw_where q = { .magic = SC3_SW_MAGIC, .bytes = sw_bytes, .off = sw_at, .layers = n_xp, .spare = (uint16_t)sp_n, .spare_area = (uint16_t)sp_ar, .spare_at = (uint32_t)sp_at, .spare_size = (uint32_t)sp_z }; for (uint32_t i = 0; i < n_xp; i++) q.slots[i] = (uint16_t)sw_l[i].slots; memcpy(w0 + SC3_SW_WHERE_AT, &q, sizeof q); H->ma_flags |= SC3_MA_FLAG_SWAP; }
    const int bad = sc3_steps_check(H, w0, asz, kd, na); if (bad) { fprintf(stderr, "the engine would refuse this table: %d\n", bad); return 1; }
    for (uint32_t i = 0; i < n_dsc; i++) if (kd[dsc[i].arena_id] == SC3_ARENA_KIND_W_EXT && !sc3_steps_far(H, w0, i)) { fprintf(stderr, "the engine would refuse matrix %u in extended memory\n", i); return 1; }
    return 0;
}
static int plan_check(void) { /* of a planned table in ordinary memory */
    n_ar = n_area; for (int i = 0; i < n_ar; i++) asz[i] = used[i]; uint8_t *w = aligned_alloc(4096, 262144); if (!w) DIE("out of memory"); memset(w, 0, 262144); struct sc3_header *h = (struct sc3_header *)w; h->vocab = VOC; h->ma_flags = SC3_MA_FLAG_CHAIN | SC3_MA_FLAG_STEPS | (has_head() ? SC3_MA_FLAG_HEAD : 0u); int rc = table(h, w); free(w);
    for (uint32_t i = 0; i < n_dsc; i++) { uint64_t z = 0; for (int j = 0; j < n_q; j++) if (qat[j] != ~0ull && (uint32_t)qar[j] == dsc[i].arena_id && dsc[i].blob_off >= qat[j] && dsc[i].blob_off < qat[j] + qe[j].bytes * qe[j].n) z = qe[j].bytes; /* as the engine looks: no matrix may lie on another */
        for (uint32_t k = 0; k < n_dsc && z; k++) if (k != i && dsc[k].arena_id == dsc[i].arena_id && dsc[k].blob_off >= dsc[i].blob_off && dsc[k].blob_off < dsc[i].blob_off + z) { fprintf(stderr, "matrices %u and %u lie on each other: the engine would refuse this\n", i, k); rc = 5000; } }
    return rc;
}
/* the system's free memory in MB (/proc/buddyinfo): in blocks of 4 MB and more, 2 MB, 1 MB, 64 KB and more, smaller; [5]: all of it outside the Normal zone. Before and after an allocation it shows what that was made of, a little blurred by other programs: the heap takes pieces of 1 MB, so fewer blocks of 4 MB mean pieces cut from one block (neighbours), fewer of 1 MB single ones that lie anywhere */
static void free_mb(double v[6]) {
    memset(v, 0, 6 * sizeof *v); FILE *f = fopen("/proc/buddyinfo", "r"); if (!f) return; char l[512], z[16]; int at;
    while (fgets(l, sizeof l, f)) { if (sscanf(l, "Node %*d, zone %15s%n", z, &at) != 1) continue; char *p = l + at, *e; uint64_t b = (uint64_t)sysconf(_SC_PAGESIZE);
        for (unsigned long n; n = strtoul(p, &e, 10), e != p; p = e, b *= 2) { const double mb = (double)n * (double)b / 1048576.; v[b >= 4194304u ? 0 : b >= 2097152u ? 1 : b >= 1048576u ? 2 : b >= 65536u ? 3 : 4] += mb; if (strcmp(z, "Normal")) v[5] += mb; } }
    fclose(f);
}
/* ---- --align: areas that begin on 2 MB ----
 * The heap hands out pieces of 1 MB at most: loose ones first, then halves of larger blocks, the lower one first. The DSP's address translation takes 2 MB at once only where physical and device address both lie on 2 MB, else 4 KB at a time. One loose piece before an area shifts all of it by 1 MB,
 * and leaves one over that shifts the next. So the loose pieces are held by a filler until the areas are there */
#define FILL_MOST 512
static int g_align = -1; /* --align N (-1: not given) */ static int g_work = -1; /* --align-work */ static double g_join = -1; /* --join (-1: not given) */ static struct sj_pool pool, wpool; /* of the weights; of the work area, only held */ /* jfd[i], from sc3_quasar_dev_main.c: dma-buf + 1 of an area in joined pieces, 0: from the system heap */
/* the dma-buf of area i, and its end */
static int area_dmabuf(int i) { return i < n_ar && jfd[i] ? jfd[i] - 1 : i == n_ar && s_fd >= 0 ? s_fd : rpcmem_to_fd(i < n_ar ? ar[i] : S.b[3]); }
static void area_drop(int i) { if (jfd[i]) { sj_free(&pool, ar[i], asz[i], jfd[i] - 1); jfd[i] = 0; } else rpcmem_free(ar[i]); } static uint8_t *filler[FILL_MOST]; static int n_filler, blocks_gone;
static uint64_t mem_free(void);
static long loose_mb(void) { double v[6]; free_mb(v); blocks_gone |= v[0] + v[1] < 256.; return (long)v[2]; } /* of all zones: when one has no large blocks left, the next is used. The kernel keeps the last 200 MB of large blocks */
static int fill_take(long mb) { if (n_filler == FILL_MOST) return 0; uint8_t *const p = rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)(mb << 20)); if (p) filler[n_filler++] = p; return p != NULL; }
static void fill_free(void) { while (n_filler) rpcmem_free(filler[--n_filler]); blocks_gone = 0; }
#define JOIN_SPARE (300u << 20) /* large blocks held beyond the areas: the kernel keeps the last 200 MB, and small tables take some */
static uint64_t held(const struct sj_pool *P) { return P->hold && P->n ? (uint64_t)(P->got - P->used) * P->piece : 0; }
/* before an area of n bytes is asked for: gives as much of what is held, and more until so many large blocks are free */
static void give_for(struct sj_pool *P, uint64_t n) { if (!held(P)) return; double v[6]; sj_give(P, n); free_mb(v); const double more = (double)n / 1048576. + 300. - v[0] - v[1]; if (more > 0) sj_give(P, (uint64_t)(more * 1048576.)); blocks_gone = 0; }
static int fill_to_2mb(uint64_t need) { /* 1: the next piece asked for begins a block of 2 MB. need: bytes of areas still to come */
    const uint64_t h = held(&pool) + held(&wpool), f = mem_free(), keep = (need > h ? need - h : 0) + (2ull << 30); /* what is held is there already */ long room = f > keep ? (long)((f - keep) >> 20) : 0, most = 1024;
    for (int k = 0; k < 64; k++) {
        const long c = loose_mb(); if (blocks_gone) { fill_free(); blocks_gone = 1; return 0; } /* loose pieces are the best that is left */ long n = (c + 1) / 2; if (n > most) n = most; if (n > room - 1) n = room - 1; if (n < 1) n = 1; if (n + 1 > room || !fill_take(n)) return 0; room -= n; const long d = loose_mb() - c;
        if (d == -n) continue; /* all of them loose ones */
        if (n > 1) { rpcmem_free(filler[--n_filler]); room += n; most = n / 2; continue; } /* larger blocks were cut: fewer at a time */
        if (d == 1 && fill_take(1)) { room--; if (loose_mb() == c) return 1; } } /* one block was cut, and its other half is taken as well */
    return 0;
}
static int unsigned_ok(void) { struct remote_rpc_control_unsigned_module um = { .domain = (int)dom, .enable = 1 }; if (remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &um, sizeof um)) { fprintf(stderr, "unsigned module refused\n"); return 1; } return 0; }
static void mem_start(void) { static int on; if (!on) rpcmem_init(); on = 1; } /* once: a second start forgets what was allocated before, and rpcmem_to_fd() no longer finds it */
static void work_free(void) { if (s_fd < 0) rpcmem_free(S.b[3]); else { remote_register_buf(S.b[3], (int)S.sz[3], -1); munmap(S.b[3], S.sz[3]); } }
static int share_work(void) { /* taken before all weights: no part's weights can use up the large blocks for it */
    const uint64_t n = S.sz[3] = s_bytes(ml.vocab); mem_start(); int ok = 0; if (g_join < 0) g_join = !sj_no_pin && !access("/dev/udmabuf", R_OK | W_OK) ? 12000 : 500;
    if (g_work && g_join > 0) { const int was = sj_no_pin; sj_no_pin = 1; const uint64_t w = sj_open(&wpool, n + JOIN_SPARE, g_join < 1000 ? g_join : 1000, 1ull << 30); sj_no_pin = was; printf("JOIN: %.0f of %.0f MB held for the shared work area after %.2f s (%s), %.0f MB swapped out\n", (double)w / 1048576., (double)(n + JOIN_SPARE) / 1048576., wpool.ms / 1e3, wpool.end, wpool.swapped / 1e6); }
    if (g_work) { give_for(&wpool, n); ok = fill_to_2mb(n); } S.b[3] = rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)n); fill_free(); sj_done(&wpool); if (!S.b[3]) return -1; memset(S.b[3], 0, n);
    printf("WORK: one area of %.0f MB for all %u parts, %s\n", (double)n / 1048576., n_parts, ok ? "begins on 2 MB" : "lies as it comes"); return rpcmem_to_fd(S.b[3]);
}
static int is_off; /* no connection: closed for a new one, or that one failed */
static int connect_dsp(void);
static int open_session(void) {
    n_ar = n_area; for (int i = 0; i < n_ar; i++) asz[i] = used[i]; ext = far_ok && n_ar > 3;
    if (ext) { struct remote_rpc_effective_domain_id q = { .domain_name = (char *)"nsp1000", .domain_name_len = 7, .session_id = 0 }; if (remote_session_control(FASTRPC_GET_EFFECTIVE_DOMAIN_ID, &q, sizeof q) || !q.effective_domain_id) { fprintf(stderr, "this DSP has no extended memory\n"); return 1; } dom = q.effective_domain_id; }
    if (S.b[3] && S.sz[3] != s_bytes(VOC)) { fprintf(stderr, "the shared work area has another size\n"); return 1; } S.sz[3] = s_bytes(VOC); mem_start(); if (unsigned_ok()) return 1;
    if (s_fd >= 0) { S.b[3] = mmap(NULL, S.sz[3], PROT_READ | PROT_WRITE, MAP_SHARED, s_fd, 0); if (S.b[3] == MAP_FAILED) { fprintf(stderr, "the shared work area cannot be mapped\n"); return 1; } remote_register_buf(S.b[3], (int)S.sz[3], s_fd); }
    int order[AR_MAX + 1], on_2mb = 0, hit = 0, disturbed = 0, work = 0; const int have = S.b[3] != NULL; /* the work area is there already */ const uint64_t later = have ? 0 : S.sz[3]; uint64_t need = later; for (int i = 0; i < n_ar; i++) need += asz[i]; for (int i = 0; i <= n_ar; i++) order[i] = i;
    if (g_align) { int k = 1; order[k++] = 2; if (!g_work) order[k++] = n_ar; order[k++] = 1; for (int i = 3; i < n_ar; i++) order[k++] = i; if (g_work) order[k++] = n_ar; } /* what is read little first: it uses up loose pieces */
    int joined = 0; const int pins = !sj_no_pin && !access("/dev/udmabuf", R_OK | W_OK); if (g_join < 0) g_join = pins ? 12000 : 500; if (g_join > 0) { uint64_t most = asz[1]; for (int i = 3; i < n_ar; i++) most += (asz[i] + (2u << 20) - 1) & ~(uint64_t)((2u << 20) - 1); most += pins ? 2u << 20 : JOIN_SPARE; const uint64_t others = asz[0] + asz[2] + later; const uint64_t there = sj_open(&pool, most, g_join, others + (1ull << 30));
        for (int i = 1; i < n_ar; i += i == 1 ? 2 : 1) { int f; uint8_t *const p = sj_take(&pool, asz[i], &f); if (p) { ar[i] = p; jfd[i] = f + 1; joined++; } } /* the output matrix and the matrices of every token first */
        printf("JOIN: %.0f of %.0f MB in pieces of %zu KB after %.2f s and %d rounds (%s), %.0f MB swapped out; ", (double)there / 1048576., (double)most / 1048576., pool.piece >> 10, pool.ms / 1e3, pool.rounds, pool.end, pool.swapped / 1e6);
        if (pool.hold && pool.n) { puts("no /dev/udmabuf: they go to the system heap area by area"); } else { printf("%d of %d areas of weights lie in them\n", joined, n_ar - 2); sj_done(&pool); }
        if (g_work && there && !have) { const int was = sj_no_pin; sj_no_pin = 1; const uint64_t w = sj_open(&wpool, S.sz[3] + JOIN_SPARE, pool.got < pool.n ? 1 : 1000, /* one round only when there were too few for the weights already */ asz[0] + asz[2] + (1ull << 30)); sj_no_pin = was; printf("JOIN: %.0f of %.0f MB held for the work area after %.2f s (%s), %.0f MB swapped out\n", (double)w / 1048576., (double)(S.sz[3] + JOIN_SPARE) / 1048576., wpool.ms / 1e3, wpool.end, wpool.swapped / 1e6); } }
    for (int k = 0; k <= n_ar; k++) { const int i = order[k]; if (i == n_ar && have) continue; if (i < n_ar && jfd[i]) { need -= asz[i]; continue; } if (i == 1 || (i > 2 && i < n_ar)) give_for(&pool, asz[i]); if (i == n_ar) { if (held(&wpool)) blocks_gone = 0; sj_done(&pool); sj_done(&wpool); } const int much = g_align && i != 0 && i != 2 && (i != n_ar || g_work), shift = much && g_align == 2 && i > 2 && i < n_ar && ((i - 3) / 2 & 1); uint8_t **q = i < n_ar ? ar + i : S.b + 3; const uint64_t n = i < n_ar ? asz[i] : S.sz[3]; double f0[6], f1[6];
        int ok = 0; if (much) { ok = fill_to_2mb(need); if (i == n_ar) work = ok; else on_2mb += ok && !shift; hit += ok && shift && fill_take(1); } need -= n; free_mb(f0); *q = rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)n); free_mb(f1); if (!*q) { fprintf(stderr, "no memory for area %d (%llu bytes)\n", i, (unsigned long long)n); return 1; } if (i < 3 || i == n_ar) memset(*q, 0, n); /* the others are filled with weights */ 
        disturbed += ok && n % (2ull << 20) == 0 && f0[2] != f1[2]; printf("PIECES area %d: %.0f MB; free memory fell by %.0f MB in blocks of 4 MB and more, %.0f of 2 MB, %.0f of 1 MB, %.0f of 64 KB and more, %.0f smaller (below 0: it grew); %.0f of all that outside the Normal zone\n", i, (double)n / 1048576., f0[0] - f1[0], f0[1] - f1[1], f0[2] - f1[2], f0[3] - f1[3], f0[4] - f1[4], f0[5] - f1[5]); }
    if (g_align) { printf("ALIGN %d: of %d areas of weights %d begin on 2 MB, %d are shifted on purpose, %d were disturbed; %d fillers given back; the work area %s\n", g_align, n_ar - 2, on_2mb, hit, disturbed, n_filler, have ? "is there already" : work ? "begins on 2 MB" : "lies as it comes"); fill_free(); }
    sj_done(&pool); fill_areas(); fill_slots(); S.b[0] = ar[0]; S.sz[0] = asz[0]; S.b[2] = ar[2]; S.sz[2] = asz[2]; return connect_dsp();
}
/* header, table and the connection itself, on memory that is there and filled */
static int connect_dsp(void) {
    H = (struct sc3_header *)ar[0]; uint8_t *w0 = ar[0]; ts_on = 0; /* a new session knows nothing of the two stages */
    const uint32_t raw_act = RAW_ACT, zero_off = SC3_S_LOGITS_OFF - s_cut() + 2u * VOC * 4u, trig_off = zero_off + 8192u, rc_off = trig_off + SC3_S_TRIG_BYTES, rci_off = rc_off + 262144u, af_off = rci_off + 512u, act_off = af_off + 24576u, raw_out = act_off + raw_act, raw_resid = raw_out + VOC * 4u + 4096u;
    H->magic = SC3_MAGIC_ARENA; H->version = SC3_VERSION_MA; H->power_mode = sc3_power_mode; H->header_bytes = sizeof *H; H->nth = 8; H->d_model = SC3_D_MODEL; H->n_layer = SC3_N_LAYER; H->n_head = SC3_N_HEAD; H->n_kv_head = SC3_N_KV_HEAD; H->head_dim = SC3_HEAD_DIM; H->ffn_dim = SC3_FFN_DIM; /* what every session says; the steps have their own sizes */
    H->vocab = VOC; H->seq_max = SC3_SEQ_MAX; H->eps_bits = SC3_EPS_BITS; H->theta_bits = SC3_THETA_BITS; H->kv_blocks = SC3_KV_NBLOCKS; H->kv_layout = SC3_KV_LAYOUT_STAGED; H->kv_type = SC3_KV_TYPE_ACTIVE; H->w_size = (uint32_t)asz[0]; H->s_size = (uint32_t)S.sz[3];
    H->kv_table_off = SC3_S_KV_TABLE_OFF; H->kv_k_off = SC3_S_KV_K_OFF; H->kv_v_off = SC3_S_KV_V_OFF; H->stage_off = SC3_S_STAGE_OFF; H->x_off = SC3_S_X_OFF - s_cut(); H->stage_emb_off = SC3_S_STAGE_EMB_OFF - s_cut(); H->xfin_off = SC3_S_XFIN_OFF - s_cut(); H->logits_off = SC3_S_LOGITS_OFF - s_cut();
#ifdef SC3_S_LEAN
    if (s_cut()) { H->kv_v_off = SC3_S_LEAN_V; H->stage_off = SC3_S_LEAN_STAGE; }
#endif
    H->zero_off = zero_off; H->trig_off = trig_off; H->rowcache_off = rc_off; H->rowcache_ids_off = rci_off; H->raw_act_f32_off = af_off; H->raw_act_off = act_off; H->raw_out_off = raw_out; H->raw_resid_off = raw_resid;
    struct sc3_kv_block *kv = (struct sc3_kv_block *)(S.b[3] + SC3_S_KV_TABLE_OFF);
    for (uint32_t i = 0; i < SC3_KV_NBLOCKS; i++) kv[i] = (struct sc3_kv_block){ .layer = i / (SC3_N_KV_HEAD * SC3_KV_BLOCKS_PER_HEAD), .kv_head = (i / SC3_KV_BLOCKS_PER_HEAD) % SC3_N_KV_HEAD, .pos_lo = (i % SC3_KV_BLOCKS_PER_HEAD) * SC3_KV_BLOCK_TOKENS, .type_k = SC3_KV_TYPE_ACTIVE, .type_v = SC3_KV_TYPE_ACTIVE, .k_plane_off = SC3_S_KV_K_OFF + i * SC3_KV_BLOCK_BYTES, .v_plane_off = H->kv_v_off + i * SC3_KV_BLOCK_BYTES };
    uint32_t *ids = (uint32_t *)(S.b[3] + rci_off); for (uint32_t i = 0; i < SC3_ROWCACHE_SLOTS; i++) ids[i] = H->rowcache_ids_hdr[i] = 0xFFFFFFFFu;
    H->ma_flags = 1u | SC3_MA_FLAG_PROBE | SC3_MA_FLAG_PROBE_S | SC3_MA_FLAG_CHAIN | SC3_MA_FLAG_STEPS | (has_head() ? SC3_MA_FLAG_HEAD : 0u) | SC3_MA_FLAG_YIELD | (ext ? SC3_MA_FLAG_EXTVA : 0u);
#ifdef SC3_S_LEAN
    if (s_cut()) H->ma_flags |= SC3_MA_FLAG_S_LEAN;
#endif
    H->ma_n_weight_arenas = (uint32_t)n_ar; H->ma_n_arenas_total = (uint32_t)n_ar + 1u; H->ma_n_s_arenas = 1u; uint64_t tot = 0; for (int i = 0; i < n_ar; i++) tot += asz[i]; H->ma_total_lo = (uint32_t)tot; H->ma_total_hi = (uint32_t)(tot >> 32);
    if (table(H, w0)) return 1;
    char uri[1200]; snprintf(uri, sizeof uri, "file:///%s?engine_iface_skel_handle_invoke&_modver=1.0&_dom=%s&_session=0", so_, ext ? "nsp1000" : "cdsp"); int rc = engine_iface_open(uri, &S.h); if (rc) { fprintf(stderr, "open rc=%d\n", rc); return 1; }
    struct remote_rpc_control_latency lat = { .enable = 1 }; (void)remote_handle64_control(S.h, DSPRPC_CONTROL_LATENCY, &lat, sizeof lat);
    int order[AR_MAX + 1]; for (int i = 0; i <= n_ar; i++) order[i] = i; /* the largest first: the kernel puts each at a multiple of the next power of two, and a small one could lie in the middle of a large one's only place */
    for (int i = 1; i <= n_ar; i++) for (int j = i; j && (order[j] < n_ar ? asz[order[j]] : S.sz[3]) > (order[j - 1] < n_ar ? asz[order[j - 1]] : S.sz[3]); j--) { const int t = order[j]; order[j] = order[j - 1]; order[j - 1] = t; }
    for (int o = 0; o <= n_ar; o++) { const int i = order[o]; uint8_t *p = i < n_ar ? ar[i] : S.b[3]; const uint64_t n = i < n_ar ? asz[i] : S.sz[3]; const int fd = area_dmabuf(i); if (i < n_ar) afd[i] = fd; else S.fd[3] = fd; if (fastrpc_mmap((int)dom, fd, p, 0, n, ext && i > 2 && i < n_ar ? FASTRPC_MAP_FD_DELAYED_EXTENDED : FASTRPC_MAP_FD_DELAYED)) { fprintf(stderr, "area %d cannot be mapped\n", i); return 1; } }
    if (dspqueue_create((int)dom, 0, 16384, 16384, NULL, NULL, NULL, &S.q)) return 1; uint64_t qid = 0; dspqueue_export(S.q, &qid);
    int32_t stage = -1; uint32_t imp = 0, pwr = 0, vrc = 0, arc = 0, wt = 0, vsz = 0; uint64 vb = 0, wv = 0, sv = 0;
    uint32_t F_[8]; uint64_t Z_[8]; const int more = n_ar > 8;
#define EIGHT F_[0], Z_[0], F_[1], Z_[1], F_[2], Z_[2], F_[3], Z_[3], F_[4], Z_[4], F_[5], Z_[5], F_[6], Z_[6], F_[7], Z_[7]
    for (int i = 0; i < 8; i++) { F_[i] = i < n_ar ? (uint32_t)afd[i] : 0u; Z_[i] = i < n_ar ? asz[i] : 0u; }
    rc = engine_iface_session_init_ma(S.h, qid, 8, EIGHT, more ? 0u : (uint32_t)S.fd[3], more ? 0u : S.sz[3], &stage, &imp, &pwr, &vrc, &arc, &wt, &vb, &vsz, &wv, &sv);
    for (int a = 8; !rc && stage == SC3_STAGE_INCOMPLETE && a <= n_ar; a += 8) { int k = 0; uint64 v0 = 0; memset(F_, 0, sizeof F_); memset(Z_, 0, sizeof Z_); for (; k < 8 && a + k <= n_ar; k++) { F_[k] = (uint32_t)(a + k < n_ar ? afd[a + k] : S.fd[3]); Z_[k] = a + k < n_ar ? asz[a + k] : S.sz[3]; } /* the rest in the table's order, the work area last */
        rc = engine_iface_session_add_arenas(S.h, (uint32_t)a, (uint32_t)k, EIGHT, &stage, &arc, &v0); }
    printf("SESSION rc=%d stage=%d arena_rc=%u vtcm=%u\n", rc, stage, arc, vsz); return rc != 0 || stage != SC3_STAGE_OK;
}
static int disconnect_dsp(void) {
    struct sc3_rsp r; int bad = packet(SC3_OP_QUIT, 0, 0, 0, &r) != SC3_ST_OK; int32_t sr = 0; uint32_t cr = 0, jr = 0; uint64 pk = 0; bad |= engine_iface_session_stop(S.h, &sr, &cr, &jr, &pk) != 0; bad |= sr != 0; dspqueue_close(S.q);
    for (int i = 0; i < n_ar; i++) bad |= fastrpc_munmap((int)dom, afd[i], ar[i], asz[i]) != 0; bad |= fastrpc_munmap((int)dom, S.fd[3], S.b[3], S.sz[3]) != 0; bad |= engine_iface_close(S.h) != 0; is_off = 1; return bad;
}
static int close_session(void) {
    if (is_off) { puts("CLOSE bad=1"); return 1; } /* the memory may still be mapped: the end of the program gives it back */
    ts_report(); sr_close(&swr); const int bad = disconnect_dsp(); for (int i = 0; i < n_ar; i++) area_drop(i); work_free(); printf("CLOSE bad=%d\n", bad); return bad;
}
/* devices of the NPU's driver this process has open */
static int links_open(void) { DIR *d = opendir("/proc/self/fd"); const struct dirent *e; char p[300], t[300]; int n = 0; if (!d) return -1;
    while ((e = readdir(d))) { snprintf(p, sizeof p, "/proc/self/fd/%.20s", e->d_name); const ssize_t k = readlink(p, t, sizeof t - 1); if (k > 0) { t[k] = 0; n += !strncmp(t, "/dev/fastrpc-cdsp", 17); } } closedir(d); return n; }
/* this part's connection is closed and a new one opened on the same memory with the same weights; the caches are empty afterwards. to: area a lies there from now on, with the same contents (NULL: as before; not areas 0 and 2). Tests: --runs, again=1 */
static int reconnect(int a, uint8_t *to) {
    const double t0 = us(); const int was = links_open(); if (disconnect_dsp()) { fprintf(stderr, "reconnect: closing failed\n"); return 1; } const int left = links_open();
    int before; if (nl_unsafe(NL_ROOT, &before) && before - nl_taken("/proc") < 1) { fprintf(stderr, "reconnect: no safe connection is free\n"); return 1; } /* never one without memory protection */
    if (to && sw_on) for (uint32_t l = 0; l < swr.layers; l++) for (uint32_t k = 0; k < swr.layer[l].n; k++) { struct sr_piece *p = swr.layer[l].p + k; if (p->to >= ar[a] && p->to < ar[a] + asz[a]) p->to = to + (p->to - ar[a]); if (p->spare && p->spare >= ar[a] && p->spare < ar[a] + asz[a]) p->spare = to + (p->spare - ar[a]); }
    if (to) ar[a] = to; memset(H, 0, sizeof *H); memset(ar[2], 0, asz[2]); memset(S.b[3], 0, S.sz[3]); S.seq = 0; if (unsigned_ok() || connect_dsp()) return 1;
    is_off = 0; printf("RECONNECT in %.0f ms; driver devices open: %d, after closing %d%s\n", (us() - t0) / 1e3, was, left, left ? " (NOT released: says nothing)" : ""); return 0;
}
/* another format for the cached keys and values within a load, SC3_KV_TYPES(keys, values), none larger than the plan's: its places stay; bit 30: keys not rotated. Tests: --runs, kv=KV */
static int cache_as(uint32_t kv) {
    const uint32_t plain = kv >> 30 & 1u; kv &= ~(1u << 30);
    if (SC3_KV_TILE(SC3_KV_K(kv)) > SC3_KV_TILE(g_kind[0]) || SC3_KV_TILE(SC3_KV_V(kv)) > SC3_KV_TILE(g_kind[1])) { fprintf(stderr, "kv: the caches were planned for smaller tiles\n"); return 1; }
    for (uint32_t i = 0; i < n_att; i++) { att[i].kv_type = kv; att[i].plain_keys = plain; } return reconnect(0, NULL); }
/* ---- running ---- */
static const char *kind_name(uint32_t k) { static const char *const n[] = { "", "GDN", "attention (rows)", "experts", "sum", "dense", "convolution", "attention", "output", "experts", "GDN", "inputs", "choice of experts", "joining" }; return k < sizeof n / sizeof *n ? n[k] : "?"; }
static double t_kind[SC3_STEP_KINDS], t_ffn[SC3_STEPS_TIMES]; static int g_areas; static uint32_t st_n; static double st_least[SC3_STEPS_MAX], st_sum[SC3_STEPS_MAX]; /* --areas: us of every step of this part, over st_n single tokens */ static uint32_t he_last[2]; /* address of the output matrix on the NPU */
static int head_after, head_waits; static struct he_est est_layers, est_head; static double head_from; /* head_after: a token is being written, its output layer's request goes out right behind that of the layers */
static uint64_t seen_at; /* ticks: the last answer was there */
static int answer(struct he_est *e, double t0, struct sc3_rsp *r) { /* e NULL: takes any time */
    const double m = e && !waits_long() ? est_get(e) : 0; int late = 0, tardy = 0, vain = 0, rc = AEE_EWOULDBLOCK; uint32_t fl = 0, nb = 0, len = 0; memset(r, 0, sizeof *r);
    if (m > 0) { tardy = sleep_until(t0 + est_sleep(m)); for (late = 1; (rc = dspqueue_read_noblock(S.q, &fl, 0, &nb, NULL, sizeof *r, &len, (uint8_t *)r)) == AEE_EWOULDBLOCK && us() - t0 < est_watch(m); late = 0) relax(); vain = rc == AEE_EWOULDBLOCK; }
    if (rc == AEE_EWOULDBLOCK) rc = dspqueue_read(S.q, &fl, 0, &nb, NULL, sizeof *r, &len, (uint8_t *)r, 60000000u);
    seen_at = ticks(); if (e) waited(e == &est_head ? WK_HEAD : WK_LAYERS, e, m, us() - t0, late && !vain && est_sleep(m) > 0, tardy, vain); return rc || len != sizeof *r; }
static struct way way_of(uint64_t sent, const struct sc3_rsp *r) { return (struct way){ sent, r->reserved[7], r->reserved[7] ? r->reserved[7] + r->dsp_ticks : 0, seen_at, r->reserved[1] }; }
/* the first step after which nothing is stored any more: from there on only the last token of a prompt matters. Steps are cut only where nothing waits to be added. Over several connections this process has the last layers, and its steps are the ones looked at */
static uint32_t last_only(void) { const uint32_t N = main_n(); uint32_t n = N; while (n > 1u) { const struct ms_step *m = ml.step + n - 1u; if (m->kind == MS_GDN || m->kind == MS_CONV || m->kind == MS_ENGRAM || m->kind == MS_INPUTS || (m->kind == MS_ATTENTION && !(m->flags & MS_CACHE_OF))) break; n--; } int chosen = 0; /* experts chosen and not used yet: what they read lies in the rows of this request */ for (uint32_t i = 0; i < n; i++) chosen = ml.step[i].kind == MS_ROUTE || (chosen && ml.step[i].kind != MS_EXPERTS);
    while (n < N && (chosen || !(ml.step[n - 1u].flags & MS_ADD))) { n++; if (ml.step[n - 1u].kind == MS_EXPERTS) chosen = 0; } return n; }
static int run_steps(uint32_t first, uint32_t pos, uint32_t M, uint32_t n) { /* n steps of this part from `first` on, on the residual in its work area */
    struct sc3_req q = { .seq = S.seq++, .op = SC3_OP_QWEN4_CHAIN_BATCH, .flags = n, .magic = SC3_MAGIC_PKT, .token = first, .pos = pos, .mode = M | g_check, .R = g_cap, .K = g_half ^ g_bytes }; if (head_waits) { fprintf(stderr, "the scores of the token before were not read\n"); return 1; } struct sc3_rsp r; const int behind = head_after && M == 1u && part_ + 1u == n_parts && first == 0u && n == main_n() && !waits_long(); const int draft = first >= main_n(); static struct he_est est_draft; if (behind) q.K |= SC3_STEPS_HEAD_NEXT; sr_run(&swr, 1); const double t0 = us(); const uint64_t sent = ticks(); woken = 0;
    int bad = dspqueue_write(S.q, 0, 0, NULL, sizeof q, (const uint8_t *)&q, 2000000u) != 0; if (behind && !bad) { const struct sc3_req h = { .seq = S.seq++, .op = SC3_OP_QWEN4_HEAD, .magic = SC3_MAGIC_PKT }; bad = dspqueue_write(S.q, 0, 0, NULL, sizeof h, (const uint8_t *)&h, 2000000u) != 0; head_waits = 1;
        if (!bad && n_parts == 1u && !forgets()) { woken = 1; (void)dspqueue_write_early_wakeup_noblock(S.q, 1000, 0); } } /* the same connection gets the next token: its NPU side finds this behind the output layer, still awake, and watches for up to 1 ms, so that the next request needs no signal, which goes through a thread of the driver library and a remote call */
    if (bad || answer(M != 1u ? NULL : draft ? &est_draft : n == main_n() ? &est_layers : NULL, t0, &r)) { fprintf(stderr, "the DSP does not answer (batch of %u at %u)\n", M, pos); _exit(1); }
    sr_run(&swr, 0); head_from = us(); w_req = way_of(sent, &r); last_dsp += (double)r.dsp_ticks / 19.2; if (r.status && head_waits) { struct sc3_rsp z; (void)answer(NULL, 0, &z); head_waits = 0; } if (r.status && sw_on) { const int e = (int)r.aux < 0 ? (int)r.aux : -(int)r.aux; const char *w = e == SC3_SW_E_READ ? "an expert could not be read from the model file" : e == SC3_SW_E_LATE ? "the model file did not answer in time" : e == SC3_SW_E_FULL ? "one token needs more experts than there is room for" : e == SC3_SW_E_TABLE ? "the tables of the experts are damaged" : NULL; if (w) fprintf(stderr, "steps_gen: %s\n", w); }
    if (r.status) { fprintf(stderr, "batch of %u at %u: status %d, reason %u, step %u (%s, layer %u)\n", M, pos, r.status, r.aux, r.argmax, r.argmax < ml.n ? kind_name(stp[r.argmax].kind) : "?", r.argmax < ml.n ? ml.step[r.argmax].layer : 0u); return 1; }
    if (draft) return 0; /* counted by itself (dl_dsp) */
    const uint32_t *tk = (const uint32_t *)(S.b[3] + SC3_CHAIN_TICKS_OFF(H)); for (uint32_t i = 0; i < n; i++) t_kind[stp[first + i].kind] += tk[i] / 19.2;
    if (g_areas && M == 1u && !first && n == main_n()) { for (uint32_t i = 0; i < n; i++) { const double t = tk[i] / 19.2; if (!st_n || t < st_least[i]) st_least[i] = t; st_sum[i] += t; } st_n++; }
    const uint32_t *tf = (const uint32_t *)(S.b[3] + SC3_PP_USE_OFF(H, g_cap)); for (uint32_t i = M == 1u ? 0u : SC3_STEPS_OF_BATCH; i < SC3_STEPS_TIMES; i++) t_ffn[i] += tf[i]; if (M == 1u) memcpy(he_last, tf + 31, sizeof he_last); return 0;
}
static uint64_t w_from; /* ticks: the last batch's way began */
static struct ways { double us[PARTS_MOST + 1][4], take, all; uint32_t n, odd; struct wait_n before[WK_KINDS]; } ways; /* of the written tokens; a part: until its request was sent, until that began, the NPU, until its answer was seen; the row behind the last part is the output layer's */
static void waits_all(struct wait_n *s) { memcpy(s, w_n, sizeof w_n); for (uint32_t k = 0; k + 1u < n_parts; k++) for (uint32_t i = 0; i < WK_KINDS; i++) { const struct wait_n *const w = sh->part[k].waits + i; s[i].n += w->n; s[i].blind += w->blind; s[i].slept += w->slept; s[i].tardy += w->tardy; s[i].vain += w->vain; } }
static void ways_begin(void) { memset(&ways, 0, sizeof ways); waits_all(ways.before); }
static void ways_add(void) { /* a token has been written. A time that goes backwards means that the counters are not the same, or an engine that does not tell: nothing is split then */
    double x[PARTS_MOST + 1][4] = { { 0 } }, take = w_head.take / 19.2; uint64_t at = w_from;
    for (uint32_t k = 0; k <= n_parts; k++) { const struct way *const w = k == n_parts ? &w_head : k + 1u < n_parts ? &sh->part[k].way : &w_req; const uint64_t sent = k == n_parts ? at : w->sent; /* the output layer's request is there already, so its beginning counts from the end of the layers, seen or not */
        if (sent < at || w->begin < sent || w->end < w->begin || w->seen < w->end) { ways.odd++; return; }
        x[k][0] = (sent - at) / 19.2; x[k][1] = (w->begin - sent) / 19.2; x[k][2] = (w->end - w->begin) / 19.2; x[k][3] = (w->seen - w->end) / 19.2; at = k + 1u == n_parts ? w->end : w->seen; if (k < n_parts) take += w->take / 19.2; }
    for (uint32_t k = 0; k <= n_parts; k++) for (uint32_t i = 0; i < 4u; i++) ways.us[k][i] += x[k][i];
    ways.take += take; ways.all += (at - w_from) / 19.2; ways.n++; }
static void ways_print(void) {
    const double n = ways.n; struct wait_n s[WK_KINDS]; waits_all(s);
    if (ways.n) { double npu = 0; printf("WAITS us a token:"); for (uint32_t k = 0; k < n_parts; k++) { npu += ways.us[k][2]; printf(" part %u sent after %.0f, begun after %.0f, NPU %.0f", k + 1u, ways.us[k][0] / n, ways.us[k][1] / n, ways.us[k][2] / n); if (k + 1u < n_parts) printf(", seen after %.0f", ways.us[k][3] / n); printf(";"); }
        npu += ways.us[n_parts][2]; printf(" output layer begun after %.0f, NPU %.0f, seen after %.0f; besides the NPU %.0f; of the NPU's time, taking its fast memory %.0f\n", ways.us[n_parts][1] / n, ways.us[n_parts][2] / n, ways.us[n_parts][3] / n, (ways.all - npu) / n, ways.take / n); }
    if (ways.odd) printf("WAITS: %u tokens could not be split\n", ways.odd);
    static const char *const nm[WK_KINDS] = { "earlier parts", "their next turns", "layers", "output layer" }; printf("WAITS (all, without estimate, slept through, woken 0.3 ms late, watched in vain):");
    for (uint32_t i = 0; i < WK_KINDS; i++) { const struct wait_n *const b = ways.before + i; if (s[i].n > b->n) printf(" %s %u %u %u %u %u;", nm[i], s[i].n - b->n, s[i].blind - b->blind, s[i].slept - b->slept, s[i].tardy - b->tardy, s[i].vain - b->vain); } puts(""); }
static int batch(const uint32_t *ids, uint32_t pos, uint32_t M, int need /* rows asked for: 0 none, 1 the last token's, which then stands in row 0, 2 and 3 all */) { /* 0, or 1 with the reason on stderr */
    if (head_waits) { fprintf(stderr, "the scores of the token before were not read\n"); return 1; } /* they lie in the area the first part is about to use */
    float *res = sh && !shares() ? sh->res : (float *)(S.b[3] + SC3_PP_RES_OFF(H, g_cap)); const char *en = "token_embd.weight"; for (uint32_t t = 0; t < M; t++) { floats(en, (uint64_t)ids[t] * g_own, g_own, res + (size_t)t * ml.width); memset(res + (size_t)t * ml.width + g_own, 0, (ml.width - g_own) * 4u); if (ml.emb_scale != 1.0) for (uint32_t i = 0; i < ml.width; i++) res[(size_t)t * ml.width + i] *= (float)ml.emb_scale; if (ml.emb_norm) { double z = 0; float *v = res + (size_t)t * ml.width, ep; memcpy(&ep, &ml.eps_bits, 4); for (uint32_t i = 0; i < ml.width; i++) z += (double)v[i] * v[i]; z = 1.0 / sqrt(z / g_own + ep); for (uint32_t i = 0; i < ml.width; i++) v[i] = (float)(v[i] * z); } }
    if (g_in) { static float *f; if (!f && !(f = malloc(g_in * 4u))) DIE("out of memory"); const float by = sqrtf((float)(g_in / mi.layers) / 2.0f); ggml_fp16_t *d = (ggml_fp16_t *)(S.b[3] + SC3_STEPS_IN_OFF(H, g_cap)); for (uint32_t t = 0; t < M; t++) { floats("per_layer_token_embd.weight", (uint64_t)ids[t] * g_in, g_in, f); for (uint32_t i = 0; i < g_in; i++) f[i] *= by; ggml_fp32_to_fp16_row(f, d + (size_t)t * g_in, g_in); } }
    uint32_t todo = g_steps ? g_steps : n_all; const double t0 = us(); w_from = ticks(); last_dsp = 0;
    for (uint32_t k = 0; k + 1u < n_parts && todo; k++) { const uint32_t n = todo < hp[k].steps ? todo : hp[k].steps; const struct shared_part *q = sh->part + k; if (ask_part(k, (struct ask){ 2u, pos, M, n, g_half, g_wait, g_check })) return 1; todo -= n; last_dsp += q->dsp; for (uint32_t i = 0; i < SC3_STEP_KINDS; i++) t_kind[i] += q->t_kind[i]; for (uint32_t i = M == 1u ? 0u : SC3_STEPS_OF_BATCH; i < SC3_STEPS_TIMES; i++) t_ffn[i] += q->t[i]; }
    if (sh && !shares()) streams_go(S.b[3] + SC3_PP_RES_OFF(H, g_cap), M, 0); const uint32_t cut = need >= 2 || M == 1u || g_steps || (g_wait >> 26 & 1u) ? todo : last_only(); int bad = todo ? run_steps(0, pos, M, cut) : 0;
    if (!bad && cut < todo && need) { uint8_t *r = S.b[3] + SC3_PP_RES_OFF(H, g_cap), *in = S.b[3] + SC3_STEPS_IN_OFF(H, g_cap); for (uint32_t j = 0; j < ml.streams; j++, r += (size_t)g_cap * 8192u) memcpy(r, r + (size_t)(M - 1u) * ml.width * 4u, ml.width * 4u); if (g_in) memcpy(in, in + (size_t)(M - 1u) * g_in * 2u, g_in * 2u); bad = run_steps(cut, pos + M - 1u, 1u, todo - cut); } else if (!bad && need == 1 && M > 1u) { uint8_t *r = (uint8_t *)(S.b[3] + SC3_PP_RES_OFF(H, g_cap)); memcpy(r, r + (size_t)(M - 1u) * ml.width * 4u, ml.width * 4u); } last_host = us() - t0; return bad;
}
/* ---- --areas: is every area of weights read equally fast? ----
 * Every step's shortest time over the single tokens of the run, against the fastest step alike: the same work on other memory. So a format whose kernel calculates longer than it reads does not look slow, and between two times of a step the token reads all the other weights: nothing comes from a cache */
static uint32_t next_mat(uint32_t i, uint32_t d) { while (d < n_dsc && d_step[d] != i) d++; return d; } /* of step i, from matrix d on; n_dsc: none */
static int alike(uint32_t i, uint32_t j) {
    const struct ms_step *a = ml.step + i, *b = ml.step + j;
    if (a->kind != b->kind || a->flags != b->flags || a->heads != b->heads || a->kv_heads != b->kv_heads || a->head != b->head || a->rot != b->rot || a->window != b->window || a->gate != b->gate || a->kernel != b->kernel || a->width != b->width || a->act != b->act || a->experts != b->experts || a->used != b->used) return 0;
    if ((i + 1u < ml.n ? a[1].kind : 0u) != (j + 1u < ml.n ? b[1].kind : 0u)) return 0; /* a step's time has the norm of the next one in it */
    for (uint32_t x = 0, y = 0;; x++, y++) { x = next_mat(i, x); y = next_mat(j, y); if (x == n_dsc || y == n_dsc) return x == y; if (dsc[x].mode != dsc[y].mode || dsc[x].R != dsc[y].R || dsc[x].K != dsc[y].K || d_read[x] != d_read[y]) return 0; }
}
static void areas(void) {
    static struct { double read, best; uint32_t alike; int home, more; } w[SC3_STEPS_MAX]; double all = 0, mean = 0, best = 0;
    for (uint32_t i = 0; i < main_n(); i++) { double in[AR_MAX + 1] = { 0 }; w[i].read = 0; w[i].home = -1; w[i].more = 0; w[i].alike = 0; w[i].best = st_least[i];
        for (uint32_t d = next_mat(i, 0); d < n_dsc; d = next_mat(i, d + 1u)) { in[dsc[d].arena_id] += d_read[d]; w[i].read += d_read[d]; }
        for (int a = 0; a < n_area; a++) if (in[a] > 0 && (w[i].home < 0 || in[a] > in[w[i].home])) w[i].home = a; /* where most of it lies */
        for (int a = 0; a < n_area; a++) if (in[a] > 0 && a != w[i].home) w[i].more = 1;
        for (uint32_t j = 0; j < main_n(); j++) if (j != i && alike(i, j)) { w[i].alike++; if (st_least[j] < w[i].best) w[i].best = st_least[j]; }
        all += st_least[i]; best += w[i].best; if (st_n) mean += st_sum[i] / st_n; }
    for (int a = 0; a < n_area; a++) { double read = 0, t = 0, r = 0, z = 0, lo = 1e9, hi = 0; uint32_t k = 0;
        for (uint32_t i = 0; i < main_n(); i++) if (w[i].home == a) { k++; read += w[i].read; t += st_least[i]; if (st_n && w[i].alike) { const double q = st_least[i] / w[i].best; r += q * w[i].read; z += w[i].read; if (q < lo) lo = q; if (q > hi) hi = q; } }
        if (!k) continue;
        printf("AREA %d of part %u: %.0f MB a token in %u steps", a, part_ + 1u, read / 1e6, k); if (st_n) printf(", %.1f GB/s", read / t / 1e3); if (z > 0) printf("; times the fastest alike: %.2f, %.2f to %.2f", r / z, lo, hi); printf(st_n ? ":" : "; steps alike:");
        for (uint32_t i = 0; i < main_n(); i++) if (w[i].home == a) { printf(" %c", kind_name(stp[i].kind)[0]); if (!w[i].alike) printf("-"); else if (st_n) printf("%.2f", st_least[i] / w[i].best); else printf("%u", w[i].alike + 1u); if (w[i].more) printf("+"); }
        puts(""); }
    if (st_n) printf("AREAS of part %u: all steps %.2f ms at their shortest over %u single tokens, %.2f on average; each as fast as the fastest alike: %.2f, so better places bring %.2f ms a token at most\n", part_ + 1u, all / 1e3, st_n, mean / 1e3, best / 1e3, (all - best) / 1e3); else puts("AREAS: no single tokens, no times");
    fflush(stdout);
}
/* the states of this part that cannot be counted back to an earlier token, GDN's and those of convolutions: into copy k, or back from it. The engine leaves nothing of them in its cache behind a request. 0, or 1: no memory, or no such copy */
static int copy_states(int back, uint32_t k) {
    static uint8_t *copy[4]; static struct { uint64_t at, n; } w[2 * MS_MAX]; static uint32_t n; static uint64_t all; if (k >= 4u) return 1;
    if (!n) for (uint32_t i = 0; i < ml.n; i++) { const uint32_t x = stp[i].index; if (stp[i].kind == SC3_STEP_CONV) { w[n].at = con[x].state_off; w[n++].n = (con[x].len - 1ull) * ml.width * 4u; }
        else if (stp[i].kind == SC3_STEP_GDNX) { w[n].at = gdx[x].ring_off; w[n++].n = (dsc[gdx[x].qkv_desc].R + (gdm[x].updates ? dsc[gdm[x].k_desc].R + dsc[gdm[x].v_desc].R : 0u)) * 12ull; w[n].at = gdx[x].state_off; w[n++].n = gdx[x].heads * (gdm[x].updates ? 32768ull : 65536ull); } }
    if (!all) for (uint32_t i = 0; i < n; i++) all += w[i].n;
    if (!n) return 0;
    if (!copy[k] && (back || !(copy[k] = malloc(all)))) return 1;
    uint8_t *c = copy[k]; for (uint32_t i = 0; i < n; c += w[i++].n) { uint8_t *const s = ar[2] + w[i].at; if (back) memcpy(s, c, w[i].n); else memcpy(c, s, w[i].n); }
#ifdef HX_MOCK
    if (HX_MOCK != 8)
#endif
    if (back && g_undo) for (uint32_t i = 0; i < ml.n; i++) { const uint32_t at = stp[i].kind == SC3_STEP_CONV ? con[stp[i].index].undo_off : stp[i].kind == SC3_STEP_GDNX ? gdx[stp[i].index].undo_off : 0u; if (at) ((struct sc3_steps_undo *)(void *)(ar[2] + at))->n = 0u; } /* what waited belongs to the states that were here */
    return 0;
}
/* a helper: its part of the layers, until the pipe closes */
static int helper(int only) {
    struct shared_part *q = sh->part + part_; q->n = n_dsc; for (uint32_t i = 0; i < n_dsc; i++) { q->mode[i] = dsc[i].mode; q->read[i] = d_kind[i] == SC3_STEP_OUT ? 0 : d_read[i]; q->kind[i] = d_kind[i]; } /* only the last part's output layer is used */
    int32_t rc = only ? plan_check() : 0; struct ask a; int is_open = 0; if (only && g_areas) areas(); if (put_all(from_me, &rc, sizeof rc) || only) return rc;
    struct he_est est = { .n = 0 }; double since = 0; int one = 0; /* the wait between a token and the next is as even as the token itself */
    while ((one ? await_fd(to_me, &est, since, 1, WK_TURN) : (void)0, !get_all(to_me, &a, sizeof a)) && a.what != 3u) { float *res = is_open ? (float *)(S.b[3] + SC3_PP_RES_OFF(H, g_cap)) : NULL;
        if (a.what == 1u) { rc = open_session(); is_open = !rc; if (is_open) { q->res_at = SC3_PP_RES_OFF(H, g_cap); q->work = S.sz[3]; } } else if (a.what == 4u) { memset(ar[2], 0, asz[2]); rc = 0; } else if (a.what == 5u) { areas(); rc = 0; } else if (a.what == 6u || a.what == 7u) rc = copy_states(a.what == 7u, a.M); else if (a.what == 8u) rc = cache_as(a.M); else { g_half = a.half; g_wait = a.wait; g_check = a.check; if (!shares()) streams_go((uint8_t *)res, a.M, 0); memset(t_kind, 0, sizeof t_kind); memset(t_ffn, 0, sizeof t_ffn); last_dsp = 0; rc = run_steps(0, a.pos, a.M, a.n); if (!shares()) streams_go((uint8_t *)res, a.M, 1); memcpy(q->t_kind, t_kind, sizeof t_kind); for (uint32_t i = 0; i < SC3_STEPS_TIMES; i++) q->t[i] = (uint32_t)t_ffn[i]; q->dsp = last_dsp; q->way = w_req; memcpy(q->waits, w_n, sizeof w_n); q->swaps = swaps_now(); }
        one = a.what == 2u && a.M == 1u; since = us(); if (put_all(from_me, &rc, sizeof rc)) break; }
    return is_open ? close_session() : 1;
}
static int end_parts(void) { int bad = 0; for (uint32_t k = 0; k + 1u < n_parts; k++) { const struct ask a = { .what = 3u }; int st = 1; (void)put_all(hp[k].to, &a, sizeof a); close(hp[k].to); if (waitpid(hp[k].pid, &st, 0) < 0 || st) bad = 1; } return bad; }
#define MEM_GBS (far_ok ? 127.0 : 66.6) /* what the NPU reads at most, measured: Snapdragon X2 Elite; 8 Elite (AYN Odin 3) */
/* The same matrix is read at full speed in one place of the physical memory and a third slower in another (Gemma 4 26B: 4.9 and 7.4 ms); a new connection to the same memory changes nothing. So the output matrix can move: its area gets new memory, asked for
 * before the memory of the move before is given back, else the allocator would hand out the same again. Timed on made-up numbers, the shortest of eight. Matrices whose kernel calculates longer than it reads look slow, too, and are moved in vain: at most g_places times */
static double head_us(void) { /* below 0: the output layer fails */
    float *x = (float *)(S.b[3] + SC3_HC_RES_OFF(H)); double t = 1e9; for (uint32_t i = 0; i < ml.width; i++) x[i] = (float)(i * 7919u % 2001u) / 1000.f - 1.f;
    for (int k = 0; k < 8; k++) { struct sc3_rsp r; if (packet(SC3_OP_QWEN4_HEAD, 0, 0, 0, &r)) { fprintf(stderr, "new place: output layer: status %d, reason %u\n", r.status, r.aux); return -1; } if ((double)r.dsp_ticks / 19.2 < t) t = (double)r.dsp_ticks / 19.2; }
    return t; }
static uint64_t mem_info(const char *what) { FILE *m = fopen("/proc/meminfo", "r"); char l[128]; uint64_t v = 0; const size_t n = strlen(what); while (m && fgets(l, sizeof l, m)) if (!strncmp(l, what, n)) v = strtoull(l + n, NULL, 10) << 10; if (m) fclose(m); return v; }
static uint64_t mem_free(void) { return mem_info("MemAvailable:"); } static uint64_t mem_all(void) { return mem_info("MemTotal:"); }
static int new_place(void) {
    uint32_t d = 0; while (d < n_dsc && !(d_kind[d] == SC3_STEP_OUT && d_read[d] > 0)) d++; if (d == n_dsc) return 0; const int a = (int)dsc[d].arena_id; const uint64_t n = asz[a]; if (a == 0 || a == 2) return 0;
    double t = head_us(); uint8_t *spare = NULL; int bad = t < 0; if (!bad) printf("PLACE 0: %.2f ms, %.1f GB/s\n", t / 1e3, d_read[d] / t / 1e3);
    for (int k = 1; k <= g_places && !bad && !jfd[a] && (g_every || d_read[d] / t / 1e3 < 0.85 * MEM_GBS); k++) {
        if (mem_free() < n + (1ull << 30)) { printf("PLACE %d: not tried, too little free memory\n", k); break; }
        const double t0 = us(); if (g_align) fill_to_2mb(n); uint8_t *const p = rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)n), *const old = ar[a]; fill_free(); if (spare) { rpcmem_free(spare); spare = NULL; } if (!p) { printf("PLACE %d: no memory\n", k); break; }
        memcpy(p, old, n); if (reconnect(a, p)) return 1; const double u = head_us(); if (u < 0) return 1; printf("PLACE %d: %.2f ms, %.1f GB/s; the move took %.0f ms\n", k, u / 1e3, d_read[d] / u / 1e3, (us() - t0) / 1e3);
        if (u > t * 1.03) { if (reconnect(a, old)) return 1; spare = p; } else { spare = old; t = u; } }
    if (spare) rpcmem_free(spare); return bad; }
static int open_all(void) { int bad = 0; for (uint32_t k = 0; k + 1u < n_parts && !bad; k++) bad = ask_part(k, (struct ask){ .what = 1u }) != 0; if (!bad) bad = open_session();
    for (uint32_t k = 0; k + 1u < n_parts && !bad && shares(); k++) if (sh->part[k].res_at != SC3_PP_RES_OFF(H, g_cap) || sh->part[k].work != S.sz[3]) { fprintf(stderr, "part %u lays the shared work area out differently\n", k + 1u); bad = 1; }
    if (!bad) bad = g_places && new_place(); if (bad) (void)end_parts(); return bad; }
static int close_all(void) { const int bad = close_session(); return end_parts() | bad; }
static double head_dsp; /* us of the DSP in the last output layer */
static const float *row_high; /* of the last scores: the highest of every 64, or NULL */
static const float *scores(uint32_t t, uint32_t *top, int all) { /* of token t of the last batch; all 0: only the highest is asked for, which the DSP finds, and the scores stay as the matrix gives them */
    struct sc3_rsp r; int bad; if (head_waits) { head_waits = 0; if (answer(&est_head, head_from, &r)) { fprintf(stderr, "the DSP does not answer (output layer)\n"); _exit(1); } bad = r.status != 0; } else { memcpy(S.b[3] + SC3_HC_RES_OFF(H), S.b[3] + SC3_PP_RES_OFF(H, g_cap) + (size_t)t * ml.width * 4u, ml.width * 4u); woken = 0; bad = packet(SC3_OP_QWEN4_HEAD, 0, 0, 0, &r); seen_at = ticks(); } if (bad) { fprintf(stderr, "output layer: status %d, reason %u\n", r.status, r.aux); return NULL; } head_dsp = (double)r.dsp_ticks / 19.2; w_head = way_of(0, &r); if (top) *top = r.argmax; float *z = (float *)(S.b[3] + r.logits_off); row_high = NULL;
    if (r.reserved0) { struct sc3_ts_out *const o = (struct sc3_ts_out *)(void *)z; const uint32_t n = o->n <= SC3_TS_K ? o->n : 0u; const float c = (float)ml.softcap, k = (float)ml.logit_scale; /* only what was scored is scaled: the mark of all others has to stay below */
        if (all && (k != 1.f || c > 0)) for (uint32_t i = 0; i < n; i++) for (uint32_t j = 0; j < 32u; j++) { float x = o->v[i][j] * k; o->v[i][j] = c > 0 ? c * tanhf(x / c) : x; }
        if (ts_ar < 0 || r.reserved0 != 1u || ts_row(ts_v, o, ml.vocab, ts_h, &ts_left)) { fprintf(stderr, "output layer: a row in two stages that cannot be used\n"); return NULL; } ts_note(o, 1u); row_high = ts_h; return ts_v; }
    if (ts_on) ts_all++;
    if (!all) return z; if (ml.logit_scale != 1.0) for (uint32_t i = 0; i < ml.vocab; i++) z[i] *= (float)ml.logit_scale; if (ml.softcap > 0) { const float c = (float)ml.softcap; for (uint32_t i = 0; i < ml.vocab; i++) z[i] = c * tanhf(z[i] / c); } return z;
}
/* bytes of weights a token reads, by kind of step and kernel, without the draft layer; with the times of a token (us; NULL: none) also how fast they came. 127 GB/s is the most that DMA was ever measured at here (2026-12-25) */
static void bandwidth(const double *t, double whole) {
    static struct { double read; uint32_t mode; uint8_t kind; } w[SC3_DESC_SLOTS * PARTS_MOST]; uint32_t n = 0; for (uint32_t i = 0; i < n_dsc; i++) { if (d_step[i] >= main_n() && d_kind[i] != SC3_STEP_OUT) continue; /* the draft layer's */ w[n].read = d_read[i]; w[n].mode = dsc[i].mode; w[n++].kind = d_kind[i]; } for (uint32_t k = 0; k + 1u < n_parts; k++) for (uint32_t i = 0; i < sh->part[k].n; i++) { w[n].read = sh->part[k].read[i]; w[n].mode = sh->part[k].mode[i]; w[n++].kind = sh->part[k].kind[i]; }
    double all = 0; for (uint32_t i = 0; i < n; i++) all += w[i].read;
    printf("MEMORY %.1f MB of weights a token", all / 1e6); if (t) printf(", %.1f GB/s over the whole token, %.0f %% of %.0f", all / whole / 1e3, all / whole / 10.0 / MEM_GBS, MEM_GBS); puts("");
    for (uint32_t k = 1; k < SC3_STEP_KINDS; k++) { double b = 0; for (uint32_t i = 0; i < n; i++) if (w[i].kind == k) b += w[i].read; if (b <= 0) continue;
        printf("MEMORY   %-12s %8.1f MB", kind_name(k), b / 1e6); if (t && t[k] > 0) printf(" in %6.2f ms: %5.1f GB/s, %3.0f %%", t[k] / 1e3, b / t[k] / 1e3, b / t[k] / 10.0 / MEM_GBS); printf("; kernels");
        for (uint32_t i = 0; i < n; i++) { if (w[i].kind != k) continue; uint32_t j = 0; while (j < i && !(w[j].kind == k && w[j].mode == w[i].mode)) j++; if (j < i) continue; double m = 0; for (j = i; j < n; j++) if (w[j].kind == k && w[j].mode == w[i].mode) m += w[j].read; printf(" %u %.1f", w[i].mode, m / 1e6); } puts(""); }
}
#include "steps_draft.h"
/* ---- one text: read, scores, written on. Several of them, --runs FILE, run in one session, each from empty caches: loading the model is what costs time and strain. A line of the file: a file with token ids, then any of
 * from=N scores=FILE n=N batch=N half=N wait=N steps=N, as the options of these names; guess=M:K: read in checks of M tokens, of which K are the text's and the others made up and taken back, K 0: by turns 1 to M; states need --undo 1; again=1: over a new connection of the last part (reconnect); kv=KV, a digit each for keys and values (0 f16, 1 q8_0, 2 q5_0, 3 q4_0) and p for keys not rotated: cached so from this line on, over new connections ---- */
struct text { uint32_t *ids, n, from, more, most, half, wait, steps, again, guess, stay, kv /* and 1 << 31, or 0: as before */; char *sf; const char *wf; char line[400]; }; static struct text txt[64]; static uint32_t n_txt; static he_vocab *v;
static int clear_all(void) { for (uint32_t k = 0; k + 1u < n_parts; k++) if (ask_part(k, (struct ask){ .what = 4u })) return 1; memset(ar[2], 0, asz[2]); return 0; }
static int one_text(const struct text *t_) { const uint32_t *ids = t_->ids; const uint32_t n = t_->n, from = t_->from, more = t_->more; const char *sf = t_->sf, *wf = t_->wf; memset(t_kind, 0, sizeof t_kind); memset(t_ffn, 0, sizeof t_ffn);
    FILE *f = sf ? fopen(sf, "wb") : NULL; if (sf && !f) DIE("%s cannot be written", sf); int bad = 0; uint32_t top = 0; double us_all = 0;
    if (!g_steps && ts_set(!f && more ? 20u : 0u)) {} /* the likeliest only; --scores: all */
    if (f && !g_steps) { const uint32_t h[4] = { 0x52435351u, n - from, ml.vocab, 0u }; fwrite(h, 4, 4, f); fwrite(ids + from, 4, n - from, f); } /* the format of quasar_gen --scores */
    for (uint32_t p = 0; p < n && !bad; ) { if (t_->guess) { uint32_t w[SC3_STEPS_CHECK_M]; static uint32_t nth; const uint32_t G = t_->guess, s_ = t_->stay ? t_->stay : 1u + 5u * nth++ % G, k = n - p < s_ ? n - p : s_; for (uint32_t t = 0; t < G; t++) w[t] = t < k ? ids[p + t] : (ids[p + k - 1u] * 31u + 977u * t + 5u) % ml.vocab;
            if (p + G > g_ctx) DIE("--runs: guess= needs a longer --context"); g_check = SC3_STEPS_CHECK; bad = batch(w, p, G, 2); g_check = 0; us_all += last_host; if (!bad) printf("CHECK %u at %u, %u stay: DSP %.2f ms\n", G, p, k, last_dsp / 1e3); for (uint32_t t = 0; t < k && !bad; t++) { if (p + t < from && p + t + 1u < n) continue; const float *s = scores(t, &top, f != NULL); bad = !s; if (f && s && p + t >= from) fwrite(s, 4, ml.vocab, f); } p += k; continue; }
        const uint32_t most = t_->most && t_->most < g_fit ? t_->most : g_fit, M = n - p < most ? n - p : most; /* a wider model has room for fewer */ const int need = g_steps || (f && from < p + M && from + 1u < n) ? 2 : p + M == n ? 1 : 0; bad = batch(ids + p, p, M, need); if (bad) break; us_all += last_host; printf("BATCH %u at %u: %.0f tokens/s, DSP %.2f ms\n", M, p, M / last_host * 1e6, last_dsp / 1e3);
        if (g_steps == 1u && g_in) { static float w[65536]; for (uint32_t t = 0; f && t < M; t++) { ggml_fp16_to_fp32_row((const ggml_fp16_t *)(S.b[3] + SC3_STEPS_IN_OFF(H, g_cap)) + (size_t)t * g_in, w, g_in); fwrite(w, 4, g_in, f); } } /* that step makes the inputs of the layers, not the residual */ else if (g_steps) { if (f) fwrite(S.b[3] + SC3_PP_RES_OFF(H, g_cap), 4, (size_t)M * ml.width, f);  if (f && getenv("STEPS_WORK")) { char nm[600]; snprintf(nm, sizeof nm, "%s.work", sf); FILE *k = fopen(nm, "wb"); if (k) { fwrite(S.b[3] + SC3_PP_WORK_OFF(H, g_cap), 1, 4u << 20, k); fclose(k); } } /* tests: what the last step left in its work area, the first 4 MB */ } else for (uint32_t t = from > p ? from - p : 0u; need && t < M && !bad; t++) { if (!f && p + t + 1u < n) continue; const float *s = scores(need == 1 ? 0u : t, &top, f != NULL); bad = !s; if (f && s) fwrite(s, 4, ml.vocab, f); }
        p += M; }
    if (wf && !bad) { FILE *w = fopen(wf, "wb"); if (!w) DIE("%s cannot be written", wf); fwrite(S.b[3] + SC3_PP_WORK_OFF(H, g_cap), 34816u, g_cap, w); fclose(w); } /* what the last step left in the work area (tests, with --steps) */
    if (!bad) { printf("READ %u tokens at %.0f tokens/s;", n, n / us_all * 1e6); for (uint32_t k = 1; k < SC3_STEP_KINDS; k++) if (t_kind[k] > 0) printf(" %s %.1f us a token", kind_name(k), t_kind[k] / n); puts("");
        if (t_ffn[57] > 0) { static const char *const nm[5] = { "choosing the rows", "input matrices", "attention itself", "output matrix", "waiting for the cache" }; printf("ATTENTION us a token:"); for (uint32_t j = 0; j < 5u; j++) printf(" %s %.1f", nm[j], t_ffn[50u + j] / 19.2 / n); printf("; %.0f layers in batches", t_ffn[57]); if (t_ffn[56] > 0) printf(", 32 neighbours read %.0f different rows", t_ffn[55] / t_ffn[56]); puts(""); }
        if (t_ffn[49] > 0) { static const char *const nm[8] = { "matrices of the choice", "choice", "rows taken", "gate and up", "down", "rows given", "sorting and sums", "waiting for the file" }; printf("EXPERTS us a token:"); for (uint32_t j = 0; j < 8u; j++) printf(" %s %.1f", nm[j], t_ffn[SC3_STEPS_OF_BATCH + j] / 19.2 / n); printf("; %.0f layers in batches, %.1f experts each\n", t_ffn[49], t_ffn[48] / t_ffn[49]);
            if (t_ffn[62] > 0) { static const char *const at[4] = { "inputs", "unpacking", "hidden values", "results" }; printf("STREAM us a token, all vector threads together:"); for (uint32_t j = 0; j < 4u; j++) printf(" %s %.1f", at[j], t_ffn[58u + j] / 19.2 / n); printf("; the matrix unit %.1f\n", t_ffn[62] / 19.2 / n); } }
        swap_say("reading", n); }
    if (more && !bad && !g_steps) { double t_b = 0, t_h = 0, t_hd = 0, t_ld = 0; uint32_t k = 0; memset(t_kind, 0, sizeof t_kind); memset(t_ffn, 0, sizeof t_ffn); ways_begin(); printf("WRITTEN"); char piece[256]; static char out[1 << 20]; size_t len = 0;
        for (; k < more; k++) { printf(" %u", top); if (v) { const int32_t c = he_vocab_piece(v, top, 0, piece, sizeof piece); if (c > 0 && len + (size_t)c < sizeof out) { memcpy(out + len, piece, (size_t)c); len += (size_t)c; } if (he_vocab_is_eog(v, top)) { k++; break; } } const uint32_t id = top; head_after = 1; bad = batch(&id, n + k, 1u, 2); head_after = 0; /* only here somebody reads the scores: an answer nobody takes stays in the queue, and 400 of them fill it */ if (bad) break; t_b += last_host; t_ld += last_dsp; const double t0 = us(); if (!scores(0, &top, 0)) { bad = 1; break; } t_h += us() - t0; t_hd += head_dsp; ways_add(); }
        printf("\nTEXT %.*s\n", (int)len, out); if (k) { printf("WRITE %u tokens at %.1f tokens/s, layers %.2f ms, of it the DSP %.2f, output layer %.2f ms, of it the DSP %.2f;", k, k / (t_b + t_h) * 1e6, t_b / k / 1e3, t_ld / k / 1e3, t_h / k / 1e3, t_hd / k / 1e3); for (uint32_t j = 1; j < SC3_STEP_KINDS; j++) if (t_kind[j] > 0) printf(" %s %.0f us", kind_name(j), t_kind[j] / k); puts(""); if (t_ffn[7] > 0) { static const char *const nm[7] = { "choice", "before", "inputs", "gate+up", "products", "down", "after" }; printf("FFN us a token, %.0f layers:", t_ffn[7] / k); for (uint32_t j = 0; j < 7u; j++) printf(" %s %.0f", nm[j], t_ffn[j] / 19.2 / k); if (t_ffn[16] > 0) printf("; of the choice, the matrix %.0f", t_ffn[16] / 19.2 / k); if (t_ffn[43] > 0) printf(", scores to floats %.0f, choosing %.0f, counting and requests %.0f", t_ffn[42] / 19.2 / k, (t_ffn[43] - t_ffn[42]) / 19.2 / k, t_ffn[44] / 19.2 / k); puts(""); }
        if (t_ffn[15] > 0) { static const char *const nm[7] = { "input matrices", "before", "norms", "storing", "cache", "joining", "output matrix" }; printf("ATT us a token, %.0f layers:", t_ffn[15] / k); for (uint32_t j = 0; j < 7u; j++) printf(" %s %.0f", nm[j], t_ffn[8u + j] / 19.2 / k); printf("; of the cache, waiting for data %.0f", t_ffn[17] / 19.2 / k); if (t_ffn[33] > 0) printf("; before them, choosing the rows %.0f", t_ffn[33] / 19.2 / k); puts(""); } if (t_ffn[18] > 0) { printf("REST us a token: between steps %.0f", t_ffn[18] / 19.2 / k); if (t_ffn[22] > 0) printf("; %.0f steps with inputs: gate matrix %.0f product %.0f down matrix %.0f", t_ffn[22] / k, t_ffn[19] / 19.2 / k, t_ffn[20] / 19.2 / k, t_ffn[21] / 19.2 / k); puts(""); }
        if (SC3_STEPS_TIMES > 39u && t_ffn[39] > 0) { static const char *const nm[5] = { "input matrices", "decay and convolution", "state step", "norm and gate", "output matrix" }; printf("GDP us a token, %.0f layers:", t_ffn[39] / k); for (uint32_t j = 0; j < 5u; j++) printf(" %s %.0f", nm[j], t_ffn[34u + j] / 19.2 / k); puts(""); }
        swap_say("writing", k); ways_print();
        if (k > 1u && t_ffn[23] > 0) { printf("HEAD us a thread:"); for (uint32_t j = 23; j < 31u; j++) printf(" %.0f", t_ffn[j] / 19.2 / k); printf("; the output matrix lies at 0x%llx\n", (unsigned long long)he_last[1] << 32 | he_last[0]); }
        double tk[SC3_STEP_KINDS]; for (uint32_t j = 0; j < SC3_STEP_KINDS; j++) tk[j] = t_kind[j] / k; tk[SC3_STEP_OUT] = t_hd / k; bandwidth(tk, (t_b + t_h) / k); } }
    if (f && fclose(f)) { fprintf(stderr, "%s: not written in full\n", sf); bad = 1; } return bad;
}
#ifdef HEXED_ENGINE
#include "steps_serve.h"
#endif
int main(int ac, char **av) {
#ifdef HEXED_ENGINE
    if (ac > 1 && !strncmp(av[1], "--", 2)) hx_options(&ac, &av); /* else a helper, or used as steps_gen */
#endif
    static uint32_t ids[262144]; uint32_t n = 0, from = ~0u, more = 0; const char *sf = NULL, *wf = NULL, *text = NULL, *runs = NULL; int only = 0; if (ac < 3) DIE("usage: steps_gen ENGINE.so MODEL.gguf [options], see the source"); so_ = av[1]; gguf = av[2]; g_av = av; g_ac = ac;
    for (int i = 3; i < ac; i++) { const char *a = av[i], *v = i + 1 < ac ? av[i + 1] : NULL; if (!strcmp(a, "--plan")) { only = g_only = 1; continue; } if (!strcmp(a, "--every-place")) { g_every = 1; continue; } if (!strcmp(a, "--areas")) { g_areas = 1; continue; } if (!v) DIE("%s: a value is missing", a); i++;
        if (!strcmp(a, "--expert-spare")) { const int k = atoi(v); if (k < 0 || k > (int)SC3_SW_SPARE) DIE("--expert-spare: 0 to %u", SC3_SW_SPARE); sp_ask = sp_n = (uint32_t)k; if (to_me < 0) sp_n = 0; } else
        if (!strcmp(a, "--align")) { g_align = atoi(v); if (g_align < 0 || g_align > 2) DIE("--align: 0 to 2"); } else if (!strcmp(a, "--join")) { g_join = atof(v); if (g_join < 0 || g_join > 60000) DIE("--join: 0 to 60000 ms"); } else if (!strcmp(a, "--share-work")) { g_share = atoi(v); if (g_share < 0 || g_share > 1) DIE("--share-work: 0 or 1"); } else if (!strcmp(a, "--repack")) { g_repack = v; only = g_only = 1; } else if (!strcmp(a, "--two-stage")) ts_name = v; else if (!strcmp(a, "--undo")) g_undo = atoi(v) != 0; else if (!strcmp(a, "--draft-mtp")) g_mtp = atoi(v) != 0; else if (!strcmp(a, "--expert-ram")) { char *end; g_exp_ram = strtod(v, &end); g_exp_way = !strcmp(v, "auto") ? 2 : !strcmp(v, "free") ? 3 : g_exp_ram > 0; if (g_exp_way < 2 && (end == v || *end || !(g_exp_ram >= 0 && g_exp_ram <= 1024))) DIE("--expert-ram: GB, 0 for all, auto or free"); } else if (!strcmp(a, "--join-heap")) sj_no_pin = atoi(v); else if (!strcmp(a, "--align-work")) { g_work = atoi(v); if (g_work < 0 || g_work > 1) DIE("--align-work: 0 or 1"); } else if (!strcmp(a, "--cache-rotation")) { if (strcmp(v, "on") && strcmp(v, "off")) DIE("--cache-rotation: on or off"); g_plain = !strcmp(v, "off"); } else if (!strncmp(a, "--cache-type-", 13) && (!strcmp(a + 13, "k") || !strcmp(a + 13, "v"))) { static const char *const nm[SC3_KV_TILES] = { SC3_KV_TILE_NAMES }; uint32_t k = 0; while (k < SC3_KV_TILES && strcmp(v, nm[k])) k++; if (k == SC3_KV_TILES) DIE("%s takes one of f16, q8_0, q5_0, q4_0", a); g_kind[a[13] == 'v'] = k; } else if (!strcmp(a, "--context")) g_ctx = (uint32_t)atoi(v); else if (!strcmp(a, "--parts")) { parts_least = (uint32_t)atoi(v); if (parts_least < 1u || parts_least > PARTS_MOST) DIE("--parts: 1 to %u", PARTS_MOST); } else if (!strcmp(a, "--helper")) { if (sscanf(v, "%u,%u,%d,%d,%d,%d", &part_, &parts_least, &to_me, &from_me, &sh_fd, &s_fd) != 6) DIE("--helper: only this program itself uses it"); } else if (!strcmp(a, "--new-place")) { g_places = atoi(v); if (g_places < 0 || g_places > 16) DIE("--new-place: 0 to 16"); } else if (!strcmp(a, "--batch")) g_most = (uint32_t)atoi(v); else if (!strcmp(a, "--scores")) sf = v; else if (!strcmp(a, "--work")) wf = v; else if (!strcmp(a, "--from")) from = (uint32_t)atoi(v); else if (!strcmp(a, "--half")) g_half = (uint32_t)strtoul(v, NULL, 0); /* tests: bits of SC3_STEP_* whose matrices run in halves in batches */ else if (!strcmp(a, "--wait")) g_wait = (uint32_t)strtoul(v, NULL, 0); else if (!strcmp(a, "--steps")) g_steps = (uint32_t)atoi(v); else if (!strcmp(a, "-n")) more = (uint32_t)atoi(v); else if (!strcmp(a, "--prompt")) text = v; else if (!strcmp(a, "--rules")) g_rules_text = v; else if (!strcmp(a, "--runs")) runs = v;
        else if (!strcmp(a, "--ids")) { for (char *e; *v; v = *e == ',' ? e + 1 : e) { ids[n++] = (uint32_t)strtoul(v, &e, 10); if (e == v || n == 262144u) DIE("--ids: numbers with commas between them"); } } else DIE("unknown option %s", a); }
    if (g_every && g_places < 1) DIE("--every-place needs --new-place");
    if (g_most < 1u || g_most > 8192u) DIE("--batch: 1 to 8192"); /* sc3_ppt_reset, sc3_ppc_reset; SC3_PP_MAX_M is larger */ signal(SIGPIPE, SIG_IGN); setvbuf(stdout, NULL, _IOLBF, 0); if (only) g_steps = 0; if (g_undo && !only && !lib_holds(SC3_STEPS_UNDO_MARK, sizeof SC3_STEPS_UNDO_MARK - 1u)) g_undo = 0;
    g_dsp = dsp_library_version(so_); if (!only && sh_fd < 0) { /* never a connection without memory protection: using one stops the whole device */
        int before; if (nl_unsafe(NL_ROOT, &before)) { g_links = before - nl_taken("/proc"); if (g_links < 1) DIE("%s", DSP_CHIP_FULL); }
        static char lib[PATH_MAX]; char w[400]; int ver = 0; if (dsp_library(so_, 1, lib, &ver, w, sizeof w)) DIE("%s", w); }
    { const char *t = only ? getenv("QUASAR_GEN_TEST_LINKS") : NULL; if (t) g_links = atoi(t); } /* tests, plans only: so many connections are free */
    far_ok = g_dsp >= 81; if (g_places < 0) g_places = far_ok ? 8 : 0; if (g_align < 0) g_align = 1; if (g_work < 0) g_work = g_align != 0; if (g_work && !g_align) DIE("--align-work needs --align"); sc3_ql_dsp(g_dsp); plan(); if (part_ + 1u < n_parts) return helper(only); if (g_steps > n_all) DIE("--steps: at most %u", n_all); 
#ifdef HEXED_ENGINE
    if (hx.on) { if (!only) return hx_serve(); if (plan_check()) DIE("the engine refuses the plan of this model"); dprintf(hx.out, "runs\n"); return 0; }
#endif
    if (only) { if (plan_check()) return 1; ms_print(&whole, stdout); bandwidth(NULL, 0); if (g_areas) areas(); if (!n && !text) return 0; }
    char e[400]; v = he_vocab_open(gguf, e, sizeof e); if (text) { if (!v) DIE("%s", e); const int32_t k = he_vocab_encode(v, text, strlen(text), 1, ids, 200000); if (k < 1) DIE("--prompt: no tokens"); n = (uint32_t)k; /* with a first token if the file asks for one */ }
    if (runs) { if (n || g_steps) DIE("--runs: without --ids, --prompt and --steps"); FILE *q = fopen(runs, "r"); if (!q) DIE("%s cannot be read", runs); char l[400]; while (fgets(l, sizeof l, q)) { l[strcspn(l, "\n")] = 0; if (!*l || *l == '#') continue; if (n_txt == 64u) DIE("--runs: at most 64"); struct text *t = txt + n_txt++; *t = (struct text){ .from = ~0u, .half = g_half, .wait = g_wait }; strcpy(t->line, l); char *w = strtok(l, " "); FILE *k = fopen(w, "r"); if (!k) DIE("%s cannot be read", w); if (!(t->ids = malloc(g_ctx * 4ull))) DIE("out of memory"); unsigned x; while (fscanf(k, "%u%*[, \n]", &x) == 1) { if (t->n == g_ctx || x >= ml.vocab) DIE("%s: too long, or a token that is not in the vocabulary", w); t->ids[t->n++] = x; } fclose(k);
            while ((w = strtok(NULL, " "))) { if (!strncmp(w, "from=", 5)) t->from = (uint32_t)atoi(w + 5); else if (!strncmp(w, "scores=", 7)) t->sf = strdup(w + 7); else if (!strncmp(w, "n=", 2)) t->more = (uint32_t)atoi(w + 2); else if (!strncmp(w, "batch=", 6)) t->most = (uint32_t)atoi(w + 6); else if (!strncmp(w, "half=", 5)) t->half = (uint32_t)strtoul(w + 5, NULL, 0); else if (!strncmp(w, "wait=", 5)) t->wait = (uint32_t)strtoul(w + 5, NULL, 0); else if (!strncmp(w, "guess=", 6)) { char *e; t->guess = (uint32_t)strtoul(w + 6, &e, 10); t->stay = *e == ':' ? (uint32_t)atoi(e + 1) : 0u; if (t->guess < 2u || t->guess > SC3_STEPS_CHECK_M || t->stay > t->guess) DIE("--runs: guess=TOKENS:RIGHT, 2 to %u tokens", SC3_STEPS_CHECK_M); } else if (!strncmp(w, "again=", 6)) t->again = (uint32_t)atoi(w + 6); else if (!strncmp(w, "kv=", 3)) { if (w[3] < '0' || w[3] > '3' || w[4] < '0' || w[4] > '3' || (w[5] && strcmp(w + 5, "p"))) DIE("--runs: %s", w); t->kv = 1u << 31 | (w[5] ? 1u << 30 : 0u) | SC3_KV_TYPES((uint32_t)(w[3] - '0'), (uint32_t)(w[4] - '0')); } else if (!strncmp(w, "steps=", 6)) { t->steps = (uint32_t)atoi(w + 6); if (t->steps > n_all) DIE("--runs: steps: at most %u", n_all); } else DIE("--runs: %s", w); }
            if (!t->n || t->n + t->more > g_ctx) DIE("--runs: %u tokens and %u more in a context of %u", t->n, t->more, g_ctx); if (t->from >= t->n) t->from = t->n - 1u; } fclose(q); if (!n_txt) DIE("--runs: nothing to run"); if (open_all()) return 1; goto go; }
    if (!n) DIE("--ids or --prompt"); if (n + more > g_ctx) DIE("%u tokens and %u more do not fit into a context of %u", n, more, g_ctx); for (uint32_t i = 0; i < n; i++) if (ids[i] >= ml.vocab) DIE("token %u is not in the vocabulary", ids[i]); if (from >= n) from = n - 1u;
    if (only) { printf("IDS "); for (uint32_t i = 0; i < n; i++) printf("%s%u", i ? "," : "", ids[i]); puts(""); return 0; }
    if (open_all()) return 1;
go:; const struct text t = { .ids = ids, .n = n, .from = from, .more = more, .half = g_half, .wait = g_wait, .sf = (char *)sf, .wf = wf }; int bad = 0;
    if (!n_txt) bad = one_text(&t); else for (uint32_t i = 0; i < n_txt && !bad; i++) { printf("RUN %u of %u: %s\n", i + 1u, n_txt, txt[i].line); if (i && (bad = clear_all())) break; if (txt[i].again && (bad = reconnect(0, NULL))) break; if (txt[i].kv) { const uint32_t kv = txt[i].kv & ~(1u << 31); for (uint32_t k = 0; k + 1u < n_parts && !bad; k++) bad = ask_part(k, (struct ask){ .what = 8u, .M = kv }) != 0; if (bad || (bad = cache_as(kv))) break; } g_half = txt[i].half; g_wait = txt[i].wait; g_steps = txt[i].steps; bad = one_text(txt + i); fflush(stdout); }
    if (g_areas && !bad) { for (uint32_t k = 0; k + 1u < n_parts; k++) bad |= ask_part(k, (struct ask){ .what = 5u }) != 0; areas(); }
    return close_all() | bad;
}
