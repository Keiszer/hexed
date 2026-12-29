/* quasar_gen - text in, text out for Qwen4 Quasar on the Hexagon DSP.
 * The layers are split over as many DSP sessions as the weights need (one process each, two for the 35B models). Every token passes straight
 * from one session to the next; the last one also runs the output layer and hands the result back to the first, which is this process.
 * The host does the rest: text to tokens, the embedding row (four copies start the four streams), the engram rows, and choosing the token.
 * stdout carries only the generated text; notes and errors go to stderr. The engine's own log is kept aside and shown on failure.
 * Exit codes: 0 done, 1 engine failure, 2 refused (options or files), 4 unclean DSP shutdown, 130 interrupted. */
#define _GNU_SOURCE 1
#pragma GCC diagnostic ignored "-Wunused-function"
#define QUASAR_MAIN quasar_unused_main
/* The context length is chosen at start-up (--context); the shared setup code reads it as KV_CAP. */
#ifdef SC3_QWEN4_QSA_ATTN
#define CTX_DEFAULT 16384u /* the longest tested in full on the DSP */
#else
#define CTX_DEFAULT 2048u
#endif
#define CTX_PLAIN 2048u /* longer contexts need the engine's sparse attention: the model attends to at most 2,051 rows */
static unsigned g_ctx = CTX_DEFAULT;
#define KV_CAP g_ctx
#include "sc3_quasar_dev_main.c"
#include "../model_info.h"
#include "../dsp_chip.h"
#include "../npu_links.h"
#include <errno.h>
#include <limits.h>
#include <linux/futex.h>
#include <signal.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <strings.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <sys/wait.h>
#include "sc3_repack.h"
#include "sc3_ple_host.h"
#include "sc3_gguf_set.h"
#include "sc3_quasar_load.h"
#include "ssd_awake.h"
#include "he_wait.h"
#include "he_plan.h"
#include "he_room.h"
#include <sys/ioctl.h>
#include <linux/dma-heap.h>
#include <sched.h>
#include <pthread.h>
#include <sys/prctl.h>
#include "AEEStdErr.h"
#include "he_vocab.h"
#include "he_chat.h"
#ifndef SC3_SESSION_YIELD
#error "quasar_gen needs the extended-memory session build"
#endif
#define HE_VOCAB_MAX 262144u

static struct { he_vocab *v; FILE *out, *log; double temp, top_p; uint64_t rng[4]; int special, ignore_eos, clean; } he;
#include "he_sample.h"
#include "he_row.h"
#include "he_cores.h"

/* ---- messages ---- */
#ifdef HEXED_ENGINE
static void hx_refused(const char *text);
#else
static void hx_refused(const char *text) { (void)text; }
#endif
static int refuse(const char *f, ...) { char t[1200]; va_list a; va_start(a, f); vsnprintf(t, sizeof t, f, a); va_end(a); fprintf(stderr, "quasar_gen: %s\n", t); hx_refused(t); return 2; }
enum { MAX_S = HP_SESSIONS, N_LAYER = HP_LAYERS }; /* ten: one attention layer each, for the longest context */ static FILE *g_slog[MAX_S]; /* the other sessions' logs */ static int NS, g_me, g_lo[MAX_S], g_hi[MAX_S]; /* sessions, this one, their layers */
static void tail_of(FILE *f, const char *who) {
    static char t[16][400]; int n = 0; char l[400]; if (!f) return; fflush(f); rewind(f); while (fgets(l, sizeof l, f)) memcpy(t[n++ % 16], l, sizeof l);
    fprintf(stderr, "quasar_gen: last lines of the engine log, %s:\n", who); for (int i = n > 16 ? n - 16 : 0; i < n; i++) fprintf(stderr, "  %s", t[i % 16]);
}
static pid_t g_parent, g_kid[MAX_S];
static volatile sig_atomic_t g_stop; static void on_stop(int s) { (void)s; g_stop = 1; }
static int g_threads; /* that pack the weights */
#include "he_start.h"

/* ---- memory ---- */
/* Saved state of an attention layer with n tokens: keys and values, the indexer's keys, pools, positions, scores and list; and of a GDN layer. */
#define CTX_BYTES(n) ((uint64_t)(n) * ((sc3_kv_group(SC3_KV_K(g_kinds)) + sc3_kv_group(SC3_KV_V(g_kinds))) / 2u + 256u + 97u + 8u + 1u) + 16384u)
#define GDN_BYTES (98304ull + 2097152ull)
#define MAX_LINKS 99
#ifndef NEAR_MAX
static int g_links = MAX_LINKS; /* safe connections to the NPU that are left (npu_links.h) */
static int g_near_dsp; /* the NPU's version, once it is known */
static uint64_t near_max(void) { const char *e = getenv("QUASAR_NEAR_MAX"); return e ? strtoull(e, NULL, 10) : g_links < MAX_LINKS ? g_near_dsp == 79 ? 3150000000ull : 3040000000ull : 2850000000ull; } /* few connections: larger parts. The variable: tests.
 * v79 (AYN Odin 3 Portal, 2026-12-27): planned at most 3.18 GB (3 of 3 starts), 3.26 GB starts, 3.35 GB does not (the kernel cannot map it; a clean refusal). 3.15 instead of 3.04 makes room for prompt batches of 2,048
 * instead of 1,024 tokens there: 9,371 tokens read in 7.03 instead of 8.79 s. Older NPUs keep the limit that was tried on them */
#define NEAR_MAX (near_max() + s_cut()) /* what the work area is smaller is there for the rest; ordinary memory of one session without its work area (0.11 GB): everything but the experts. Measured 2026-12-24, work area included: 2.98 GB starts, 3.33 GB does not */
#endif

/* ---- weights packed while loading ---- */
static int g_power_load = -1; static uint32_t g_power_run; /* --load-power-mode: the level until the whole model is loaded, below 0: the same; and the one after that */
static double g_headroom = -1; /* --ram-headroom, GB; below 0: not given */
static int g_tight; /* g_tight: sessions that reach only 4 GB each, and QUASAR_PARTS has bit 16: he_plan.h says how the model is spread */
static int pack_list(int head, struct ent *e, int max) {
    static struct sc3_ql_ent q[1024]; char err[600]; const int n = sc3_ql_list(head ? -1 : g_lo[g_me], head ? -1 : g_hi[g_me], q, max, err, sizeof err); if (n < 0) { printf("packing: %s\n", err); return -1; }
    for (int i = 0; i < n; i++) { memset(e + i, 0, sizeof *e); memcpy(e[i].name, q[i].name, sizeof e->name); e[i].mode = q[i].mode; e[i].K = q[i].K; e[i].R = q[i].R; e[i].n = q[i].n; e[i].off = q[i].off; e[i].bytes = q[i].bytes; } return n;
}
static void packed(uint64_t bytes);
static int pack_fill(const struct ent *const *e, uint8_t *const *dst, int n) {
    if (g_stop || (g_me && getppid() != g_parent)) { printf("loading stopped\n"); return -1; }
    static const char *name[1024]; char err[600]; for (int i = 0; i < n; i++) name[i] = e[i]->name;
#ifdef MOCK_QUASAR
    if (getenv("MOCK_NOFILL")) return 0; /* test/split-check.sh: only the sizes count */
#endif
    const int slow = cores_pack(1, g_tight), nt = slow && slow < g_threads ? slow : g_threads; int bad = 0; { static int said; if (slow && !g_me && !said++) fprintf(stderr, "[PACKING on %d cores, the fastest ones left out, %d threads]\n", slow, nt); }
    for (int i = 0, k; i < n && !bad; i = k) { /* the file pages of what is being packed lie in memory, too: with little of it only some tensors at a time */
        uint64_t z = 0; for (k = i; k < n && (k == i || !g_tight || z + (uint64_t)e[k]->n * e[k]->bytes <= HP_PACK); k++) z += (uint64_t)e[k]->n * e[k]->bytes;
        if (sc3_ql_fill(k - i, name + i, dst + i, nt, err, sizeof err)) { printf("packing: %s\n", err); bad = 1; } }
    cores_pack(0, 0); if (bad) return -1;
    uint64_t b = 0; for (int i = 0; i < n; i++) b += (uint64_t)e[i]->n * e[i]->bytes; packed(b); return 0;
}
static void pack_note(void) { double s, in; if (!live_list) return; sc3_ql_times(&s, &in); printf("PACKED %.2f GB of the model in %.1f s with %d threads\n", in / 1e9, s, g_threads); sc3_ql_close(); }

/* ---- the two sessions ---- */
static struct shared {
    uint32_t skip; /* g_skip of the batch */
    _Atomic uint32_t go[MAX_S]; /* go[k] = n: session k may work on token n; go[0]: token n is finished */
    _Atomic uint32_t up;        /* sessions loaded so far; they load one after the other */
    _Atomic uint32_t stop;
    _Atomic uint32_t full; uint32_t full_mb[2]; /* memory ran out while this part loaded; available, needed next */
    _Atomic uint64_t packed;    /* bytes of the weights that are in place */
    uint32_t prof[MAX_S][1024][SC3_CHAIN_STAGES * SC3_PF_LAYERS + SC3_PF_SLOTS * SC3_PF_F]; double prof_us[MAX_S][1024]; uint32_t one_set; uint64_t one_did[MAX_S]; /* QUASAR_ONE: R of the token that runs, and what each session asked for */ /* --profile: ticks of every layer and stage, then the counters */
    uint32_t pos, head, want, failed, n_prompt, longer, calm, iq3s, att_clean, no_table; /* calm: this check asks for SC3_FEW_CALM; no_table: not for SC3_PP_KV_TABLE and SC3_PP_SOFT_TWO */ int32_t status; uint32_t aux, layer, top; double dsp[MAX_S], host[MAX_S]; float res[2][8192], scores[HE_VOCAB_MAX], prev[HE_VOCAB_MAX], high[HE_BLOCKS(HE_VOCAB_MAX)]; struct ts_was was; /* of scores. */ /* high: the highest of every 64 scores (he_row.h) */ uint32_t some; /* the 20 best scores of a row are enough for this answer (he_twostage.h) */ uint32_t n, pf, cut; /* pf: PF_* */
    struct { double sent, took, early; uint32_t how; } pk[MAX_S]; /* a session's last request, for the step log: us() when it was sent, us until its answer was seen, of that waiting for the session in front inside the engine; how: 1 the answer was there at wake-up, 2 it was watched for in vain and slept for */
    double done; /* when the last session had finished its part of a check */ _Atomic uint32_t soon[MAX_S]; uint32_t keep; double due[MAX_S]; uint64_t at[MAX_S]; /* early requests (early_on): keep is the count of the token that is on its way through the sessions, n, pos and head are set. Session k has sent its request for count soon[k] and expects to be done at due[k], which the session behind it reads, and its residual stays in the work area they share; at: where each session looks for it */
} *sh; /* n: tokens in this pass, 1 or 2 (QUASAR_PAIRS); then res[1] is the second one's, scores and top the last one's, prev the scores of the first */
static int peer_gone(void) { if (g_me) return getppid() != g_parent; for (int k = 1; k < NS; k++) { if (!g_kid[k]) return 1; if (waitpid(g_kid[k], NULL, WNOHANG)) { g_kid[k] = 0; return 1; } } return 0; }
static void packed(uint64_t bytes) { atomic_fetch_add(&sh->packed, bytes); }
static void say(_Atomic uint32_t *a, uint32_t v) { atomic_store(a, v); syscall(SYS_futex, a, FUTEX_WAKE, INT_MAX, NULL, NULL, 0); }
/* Short hops between the sessions. The DSP's time per token hardly changes, so whoever waits for it sleeps until shortly before it is due, then watches, and falls
 * back to a plain blocking wait when it is late. QUASAR_GEN_HOP=old turns all of it off, to compare. */
static int g_fast = 1;
static void relax(void) {
#ifdef __aarch64__
    __asm__ volatile("isb");
#endif
}
static void sleep_until(double t) { const double d = t - us(); if (d < 60) return; const struct timespec s = { (time_t)(d / 1e6), (long)(((uint64_t)d % 1000000u) * 1000u) }; nanosleep(&s, NULL); }
static double hand_us[2][8192]; static int n_hand; /* single tokens: rsp.reserved[1], [2] */
static void on_exit_(void);
/* This process's DSP session is gone. Not exit(): what the fastrpc library does there waits for the dead session for ever, so the other processes would never notice */
static _Noreturn void lost(void) { fflush(stdout); on_exit_(); fflush(NULL); _exit(1); }
/* An early wake-up is on its way and no request has followed yet. Two in a row: the DSP takes the second for a request of 4 bytes, and the session fails when it ends (found by the drafter, 2026-12-26) */
static int g_woken;
/* QUASAR_KERN_OFF=0,2048: tests, engines with SC3_QK_SWITCH: parts of the kernels switched off for tokens written one at a time and pairs (SC3_QK_P_*, sc3_quasar_kern.h), another set
 * with every position, in turn: every session of a token takes the same one, and position % count tells which */
static uint32_t kern_off(uint32_t pos, uint32_t n_tok) { /* 32768 is the other way round: code asked for ahead, only for one token at a time (sc3_one.inc; docs/single-tokens.md). On by itself since 2026-12-27 (NPU, same scores: 0.24 ms a token); QUASAR_ONE_CODE=0 has it off, and QUASAR_KERN_OFF, whatever it says, decides alone. An engine without it ignores the bit */
    static uint32_t v[16], n; static int have; if (!have) { have = 1; const char *e = getenv("QUASAR_KERN_OFF"), *o = getenv("QUASAR_ONE_CODE"); if (!e && (!o || atoi(o))) v[n++] = SC3_ONE_CODE; while (e && *e && n < 16u) { char *z; v[n++] = (uint32_t)strtoul(e, &z, 10) & (30720u | SC3_ONE_CODE | SC3_ONE_EVEN); if (*z != ',') break; e = z + 1; } }
    return (n ? v[pos % n] : 0u) & ~(n_tok == 1u ? 0u : SC3_ONE_CODE | SC3_ONE_EVEN); /* EVEN: the experts' slots at 16 KB, a test: QUASAR_KERN_OFF=32768,98304 is without and with in turns */
}
/* QUASAR_ONE=FILE, a test in one load: one_rounds() below says which token gets the bit, not QUASAR_KERN_OFF */
static int one_mode(void) { static int on = -1; if (on < 0) { const char *e = getenv("QUASAR_ONE"); on = e && *e; } return on; }
/* What the engine asked for ahead, counted by what the request said (SC3_ONE_DID): one line for each combination at the end */
static struct { uint32_t set, n; uint64_t did; } one_did[16]; static uint32_t one_n;
static void one_note(uint32_t set, uint64_t did) { uint32_t i = 0; while (i < one_n && (one_did[i].set != set || one_did[i].did != did)) i++; if (i == 16u) i = 15u; else if (i == one_n) { one_did[i].set = set; one_did[i].did = did; one_n++; } one_did[i].n++; }
static void one_lines(void) { for (uint32_t i = 0; i < one_n; i++) printf("ONE set %u: %u tokens, engine %s, by the main thread %u, by the threads %u, kernels %u\n", one_did[i].set, one_did[i].n, one_did[i].did & SC3_ONE_DID ? "on" : "off", (uint32_t)one_did[i].did & 255u, (uint32_t)(one_did[i].did >> 8) & 255u, (uint32_t)(one_did[i].did >> 16) & 255u); one_n = 0; }
/* Early requests (sc3_session_layout.h, SC3_EARLY_*): a session's request is sent shortly before the session in front of it is done, and waits inside the NPU for the fast memory instead of behind two programs that have to wake up.
 * QUASAR_EARLY=1, the default; 0: off; several by commas: in turns. Session 0 decides (sh->keep); every session says when it will be done, and the one behind it follows (sh->soon, sh->due) */
static int g_shares; /* the sessions share their work area */ static uint32_t early_k; static int early_knows; static double early_took; /* bits for the next request; this session's engine has said that it understands them; us the last early request waited for the other session */
#define EARLY_US (sh->n > 1u ? 2000.0 : 500.0) /* sent at most so long before the other session is expected to be done; checks vary more than single tokens, and the engine waits by itself */
static uint32_t early_v[16], early_n;
static int early_may(void) { static int have = -1; if (have < 0) { const char *e = getenv("QUASAR_EARLY"); if (!e) e = "1"; have = 0; while (e && *e && early_n < 16u) { char *z; early_v[early_n] = strtoul(e, &z, 10) != 0u; have |= (int)early_v[early_n++]; if (*z != ',') break; e = z + 1; } have = have && g_shares && g_fast && NS >= 2 && NS <= 16 && !getenv("QUASAR_PICKS") && !one_mode(); } return have; }
static uint32_t early_turn;
/* Measuring several parts in one start: QUASAR_TURNS=sum of 1 early requests, 2 late rows, 4 a check's rows asked for ahead, 8 waiting awake for a check, 64 calm waiting inside the engine (QUASAR_CALM), 128 watching longer for an answer (QUASAR_WATCH), 256 the experts' IQ3 kernels with scalar inputs (QUASAR_IQ3S), 512 the 4-bit cache's tables and the softmax by two pairs (32768 and 65536 of QUASAR_PREFILL), 1024 attention without emptying the whole cache (QUASAR_ATT_CLEAN): these are on or off by chance, each for itself, in every step that writes text (the others as set);
 * QUASAR_STEP_LOG=F: a line for each: tokens, parts that were on (16: two stages; 32: an answer with the drafter), us of the step without the drafter, on the NPU, for the rows, of the drafter; then for each of two sessions: its request sent (us since the step began), waited inside the engine for the session in front, answer seen, how (struct shared, pk). a script not published finds what each part does */
enum { TURN_EARLY = 1, TURN_LATE = 2, TURN_ROWS = 4, TURN_WAIT = 8, TURN_TWO = 16, TURN_DRAFT = 32, TURN_CALM = 64, TURN_WATCH = 128, TURN_IQ3 = 256, TURN_TABLE = 512, TURN_ATT = 1024 };
#define IQ3S_BIT 0x2000000u /* SC3_FEW_IQ3S there: like CALM_BIT, only for an engine that says it knows it */
#define ATT_CLEAN_BIT 0x4000000u /* SC3_FEW_ATT_CLEAN there, in the same way */
#define CALM_BIT 0x1000000u /* SC3_FEW_CALM of sc3_pp_small.h, which the program is not built with. Never sent to an engine that does not know it: it would refuse the batch */
static struct { uint8_t m, how[2]; uint16_t on; float us, dsp, rows, draft, x[6]; } *step_t; static double step_from; /* us(): the step began */ static uint32_t step_n, step_no; static uint16_t step_on; static float step_draft; static int step_with; /* the answer is written with the drafter */
static int turn(int part, int set) { static int mask = -1; if (mask < 0) { const char *e = getenv("QUASAR_TURNS"); mask = e ? atoi(e) : 0; } if (mask & part) { uint32_t x = (step_no + 1u) * 2654435761u; x ^= x >> 15; x *= 2246822519u; x ^= x >> 13; set = set && (x >> 7 & (uint32_t)part) != 0u; } if (set) step_on |= (uint16_t)part; else step_on &= (uint16_t)~part; return set; }
static void step_note(uint32_t m, double t, double dsp, double rows) { static int log = -1; if (log < 0) log = getenv("QUASAR_STEP_LOG") != NULL; step_no++; if (log && (step_t || (step_t = calloc(65536, sizeof *step_t))) && step_n < 65536u) { step_t[step_n].m = (uint8_t)m; step_t[step_n].on = (uint16_t)(step_on | (sh->some ? TURN_TWO : 0) | (step_with ? TURN_DRAFT : 0)); step_t[step_n].us = (float)t; step_t[step_n].dsp = (float)dsp; step_t[step_n].rows = (float)rows; if (NS == 2) for (int k = 0; k < 2; k++) { step_t[step_n].how[k] = (uint8_t)sh->pk[k].how; step_t[step_n].x[3 * k] = (float)(sh->pk[k].sent - step_from); step_t[step_n].x[3 * k + 1] = (float)sh->pk[k].early; step_t[step_n].x[3 * k + 2] = (float)(sh->pk[k].sent + sh->pk[k].took - step_from); } step_t[step_n++].draft = step_draft; } step_draft = 0; step_on = 0; }
static void step_lines(void) { if (!step_t) return; FILE *o = fopen(getenv("QUASAR_STEP_LOG"), "a"); for (uint32_t i = 0; o && i < step_n; i++) { fprintf(o, "%u %u %.0f %.0f %.0f %.0f", step_t[i].m, step_t[i].on, step_t[i].us, step_t[i].dsp, step_t[i].rows, step_t[i].draft); for (int k = 0; k < 2; k++) fprintf(o, " %.0f %.0f %.0f %u", step_t[i].x[3 * k], step_t[i].x[3 * k + 1], step_t[i].x[3 * k + 2], step_t[i].how[k]); fprintf(o, "\n"); } if (o) fclose(o); step_n = 0; } /* after every answer, so that a restart of the computer loses one answer at most */
/* QUASAR_WATCH=1, the default since 2026-12-28 (NPU: 231 of 729 checks were slept for again without it, none of 683 with it, -0.26 +- 0.04 ms a check), 0: off: an answer that is late is watched for 30 % and 3 ms longer than usual before this process goes to sleep for it. Being woken by the NPU costs milliseconds, watching costs the core that much longer. Session 0 decides for a step (sh->longer) */
static double pk_watch(double m) { return sh->longer ? m * 1.3 + 3000 : est_watch(m); }
static void watch_set(void) { static int k = -1; if (k < 0) { const char *e = getenv("QUASAR_WATCH"); k = e ? atoi(e) : 1; } sh->longer = (uint32_t)turn(TURN_WATCH, k); }
static int calm_knows, iq3s_knows, att_knows; static int pk_vain; static void pk_note(double sent, double took, double early, int late, int vain) { sh->pk[g_me].sent = sent; sh->pk[g_me].took = took; sh->pk[g_me].early = early; sh->pk[g_me].how = (late ? 1u : 0u) | (vain ? 2u : 0u); }
static int early_same(void) { for (int k = 1; k < NS; k++) if (sh->at[k] != sh->at[0]) return 0; return 1; }
static int early_on(void) { return turn(TURN_EARLY, early_may() && early_same() && early_v[early_turn++ % early_n]); } /* session 0, once a step */
static void early_said(double due) { if (due <= 0 || !sh->keep || g_me + 1 >= NS) return; sh->due[g_me] = due; atomic_store(&sh->soon[g_me], sh->keep); syscall(SYS_futex, &sh->go[g_me + 1], FUTEX_WAKE, INT_MAX, NULL, NULL, 0); } /* behind this session's request; keep is the count that the next one's go will show */
static uint32_t early_tag(int batch, uint32_t n) { return batch ? (n << 2 | (uint32_t)g_me) << 24 & SC3_EARLY_SMALL : (n << 4 | (uint32_t)g_me) & SC3_EARLY_TAG; }
/* What a step took, from its rows to its scores, with and without an early request, by its tokens: medians at the end. The tests compare them within one start */
static struct { float v[4096]; uint32_t n; } *early_t; /* [output layer in two stages][early][9] */
static void early_note(int on, uint32_t m, double t) {
    static int two = -1; if (two < 0) { const char *e = getenv("QUASAR_TWO_STAGE"); two = e && *e; } if (!early_may() || m > 8u) return; if (!early_t && !(early_t = calloc(36, sizeof *early_t))) return;
    const uint32_t i = 18u * (two && sh->some) + 9u * !!on + m; if (early_t[i].n < 4096u) early_t[i].v[early_t[i].n++] = (float)t; }
static int early_cmp(const void *a, const void *b) { const float x = *(const float *)a, y = *(const float *)b; return (x > y) - (x < y); }
static FILE *early_out(void) { const char *f = getenv("QUASAR_EARLY_LOG"); FILE *o = f ? fopen(f, "a") : NULL; return o ? o : stdout; } /* QUASAR_EARLY_LOG=F: there instead of the log */
static void early_done(FILE *o) { if (o != stdout) fclose(o); }
static double rows_us[4][9]; static uint32_t rows_n[4][9]; static int rows_early; /* drafts: how long the rows of a check took by its size; [1]: asked for ahead (he_draft.h, dr_rows); [2]: all asked for before the first is read (batch_in); [3]: only the embeddings, the engram rows follow the request */
static double dr_part[5]; static uint32_t dr_part_n; static double back_us[2]; static uint32_t back_n[2]; /* the drafter: until session 1 has woken up, its inputs, request and answer, results, until the first process is back */
static void rows_lines(FILE *o) { for (int e = 0; e < 2; e++) if (back_n[e]) fprintf(o, "BACK from a check, waited %s: %u times, %.0f us\n", e ? "awake" : "asleep", back_n[e], back_us[e] / back_n[e]);
    if (dr_part_n) fprintf(o, "DRAFTER, %u times, us: session wakes %.0f, inputs %.0f, request and answer %.0f, results %.0f, back %.0f\n", dr_part_n, dr_part[0] / dr_part_n, dr_part[1] / dr_part_n, dr_part[2] / dr_part_n, dr_part[3] / dr_part_n, dr_part[4] / dr_part_n);
    for (int e = 0; e < 4; e++) for (uint32_t m = 2; m < 9u; m++) if (rows_n[e][m]) fprintf(o, "ROWS %s, a check of %u: %u times, %.0f us\n", e == 3 ? "behind the request" : e == 2 ? "all asked for first" : e ? "asked for ahead" : "read when needed", m, rows_n[e][m], rows_us[e][m] / rows_n[e][m]); }
static void early_lines(void) { if (!early_t) { rows_lines(stdout); return; } FILE *const o = early_out(); rows_lines(o); for (uint32_t i = 0; i < 36u; i++) if (early_t[i].n) { qsort(early_t[i].v, early_t[i].n, 4, early_cmp); fprintf(o, "EARLY %s, %s%u tokens a step: %u steps, quarter %.0f, median %.0f, three quarters %.0f us\n", i / 9u & 1u ? "on" : "off", i > 17u ? "two stages, " : "", i % 9u, early_t[i].n, early_t[i].v[early_t[i].n / 4u], early_t[i].v[early_t[i].n / 2u], early_t[i].v[early_t[i].n * 3u / 4u]); } if (est_slept) fprintf(o, "EARLY: session 0 slept too long %u times of %u\n", est_slept, est_puts); early_done(o); free(early_t); early_t = NULL; }
/* Late rows (sc3_session_layout.h, SC3_ROWS_OFF), from the 8 Elite's branch (2b45a756, 006f6556): the request for a single token goes out with its embedding only; its 16 engram rows, needed before layer 1, are asked for and read while the
 * NPU is at work on layer 0. QUASAR_ROWS_LATE=1, the default; 0: off; 2: also for a prompt's tokens, whose rows are there already (a test) */
static uint32_t late_due, late_tag; static int late_knows; static int late_finish(void);
/* The same for a check of a draft (QUASAR_DRAFT_ROWS=3): late_n of its tokens have rows to be read, once the request is out */
static uint32_t late_n; static int late_checks; /* the engine has said that it waits here, too */ static void late_check(void);
static int packet_fast(uint32_t op, uint32_t token, uint32_t pos, uint32_t flags, uint32_t n, struct sc3_rsp *rsp) { /* n = 2: two tokens in one request */
    static struct he_est ests[2]; struct he_est *const est = &ests[n == 2u]; if (!g_fast && n != 2u) return packet(op, token, pos, flags, rsp);
    const uint32_t k_ = early_k; early_k = 0u; const int early = (k_ & SC3_EARLY_WAITS) != 0u; const double e_ = g_fast ? est_get(est) : 0, w_ = early ? sh->due[g_me - 1] - us() : 0, m = e_ > 0 && w_ > 0 ? e_ + w_ : e_; int late = 0;
    struct sc3_req q = { .seq = S.seq++, .op = op, .flags = flags, .magic = SC3_MAGIC_PKT, .token = token, .pos = pos, .mode = n == 2u ? 2u : 0u, .R = op != SC3_OP_QWEN4_CHAIN ? 0u : one_mode() && n == 1u ? sh->one_set : kern_off(pos, n), .K = k_, .resid_scale_bits = late_due ? late_tag : 0u }; uint32_t fl = 0, nb = 0, len = 0; memset(rsp, 0, sizeof *rsp); const double t0 = us();
    hg_request("first request: layers for a token"); g_woken = 0; int rc = dspqueue_write(S.q, 0, 0, NULL, sizeof q, (const uint8_t *)&q, 2000000u); if (k_) early_said(m > 0 ? t0 + m : 0);
    if (late_due) { late_due = 0u; (void)late_finish(); } /* a failure goes to the engine, whose answer ends the run */
    if (!rc) { rc = AEE_EWOULDBLOCK; if (m > 0) { sleep_until(t0 + est_sleep(m)); for (late = 1; (rc = dspqueue_read_noblock(S.q, &fl, 0, &nb, NULL, sizeof *rsp, &len, (uint8_t *)rsp)) == AEE_EWOULDBLOCK && us() - t0 < pk_watch(m); late = 0) relax(); }
        pk_vain = rc == AEE_EWOULDBLOCK; if (pk_vain) rc = dspqueue_read(S.q, &fl, 0, &nb, NULL, sizeof *rsp, &len, (uint8_t *)rsp, 20000000u); }
    if (rc || len != sizeof *rsp) { printf("TRANSPORT_FAIL op=%u rc=%d\n", op, rc); lost(); }
    if (op == SC3_OP_QWEN4_CHAIN && n == 1u) { one_note(q.R, rsp->reserved[3]); sh->one_did[g_me] = rsp->reserved[3]; }
    last_host = us() - t0; pk_note(t0, last_host, early ? (double)rsp->reserved[1] / 19.2 : 0, late && est_sleep(m) > 0, pk_vain && m > 0); last_dsp = (double)rsp->dsp_ticks / 19.2; if (rsp->reserved[4] == SC3_EARLY_DID) early_knows = 1; if (rsp->reserved[5] == SC3_ROWS_DID) late_knows = 1;
    if (early) { early_took = (double)rsp->reserved[1] / 19.2; last_host -= early_took; last_dsp -= early_took; } /* that was the other session's time */
    if (rsp->status != SC3_ST_NOT_READY) { /* slept too long: the NPU's own time, which does not depend on when we woke up, instead of forgetting the estimate. Without one there is nothing to tell the next session, which then sends nothing ahead, and so on down the chain (8 Elite, four sessions: 336 of 600 requests sent ahead, now 597; 41.2 -> 40.7 ms a token) */
        const int slept = late && est_sleep(m) > 0; est_slept += (unsigned)slept; est_put(est, slept && last_dsp > 0 ? last_dsp : last_host, 0); }
    if (last_dsp > 50 && n_clk < 8192 && !early) { hand_us[0][n_clk] = (double)rsp->reserved[1] / 19.2; hand_us[1][n_clk] = (double)rsp->reserved[2] / 19.2; clk_mhz[n_clk++] = (double)rsp->reserved[0] / last_dsp; n_hand = n_clk; }
    return rsp->status;
}
static uint32_t g_batch; /* 0 without batches */
#include "he_twostage.h"
/* Parts of reading prompts faster, a bit each: QUASAR_PREFILL=N, the sum of those to use, 0 for none; without it PF_DEFAULT, measured with the v81 and the v79 library (2026-12-27, the latter on an X2 with six threads).
 *   1 the last layer makes only what later tokens need (SC3_PP_NO_RESULT)     2 waits for a batch end when it ends, not when batches usually do
 *   4 a prompt's last 3 to 8 tokens are one request with scores (hexed)       8 batches of any size, not only even ones
 *  16 the thread of the matrix unit helps the vector threads (SC3_PP_HELP)   32 keys and values in 5 and 4 bits are unpacked where they are used (SC3_PP_DIRECT) 
 *  64 the helper that reads the table ahead asks the SSD for the rows of 32 tokens at a time, not of one
 * 256 the rows of long prompts are chosen by levels of the scores (SC3_PP_LEVELS)
 * 1024 more slots for the experts' results on their way out (SC3_PP_DEEP)
 * 512 rows are chosen by the matrix unit's scores alone (SC3_PP_QUICK)
 * 2048 with 256 and 512: those scores are products of whole numbers, with keys in 8 bits (SC3_PP_PICK_INT)
 * 4096: the sums that no mix makes, three a token, load and store the residuals by DMA (SC3_PP_ADD_DMA)
 * 8192: the engram step with fewer changes of number format (SC3_PP_ENG_FAST)
 * 16384: threads of a prompt batch wait more calmly (SC3_FEW_CALM); not run yet, off
 * 32768, with 32: values, or keys and values, in 4 bits are arranged by tables of results (SC3_PP_KV_TABLE)
 * 65536: the softmax of long prompts takes two pairs of tokens at a time (SC3_PP_SOFT_TWO)
 * A list, as QUASAR_PREFILL=0,63: one after the other, the next for every prompt, and again from the start. So one start measures all of them */
enum { PF_LAST = 1, PF_WAIT = 2, PF_TAIL = 4, PF_ODD = 8, PF_HELP = 16, PF_DIRECT = 32, PF_ROWS = 64, PF_LEVELS = 256, PF_QUICK = 512, PF_DEEP = 1024, PF_PICK_INT = 2048, PF_ADD = 4096, PF_ENG = 8192, PF_CALM = 16384, PF_TABLE = 32768, PF_TWO = 65536,
#ifdef HS_FAULTS
    PF_ONCE = 128, PF_ALL = 131071 }; /* 128, for comparisons: the helper reads only for the first prompt after the start, as it did until 2026-12-27 */
#else
    PF_ONCE = 0, PF_ALL = 131071 - 128 };
#endif
#define PF_DEFAULT (far_ok ? "113519" : g_near_dsp == 79 ? "110703" : "111") /* 1 + 2 + 4 + 8 + 32 + 64, on v79 also 4096 + 8192 + 32768 + 65536, on v81 these and 256 + 512 + 2048 (long prompts) (run on the NPU and accuracy checked there only) */
static int g_even; /* the library has refused a batch of odd size (an older one, or little VTCM): only even ones from then on */
static const char *pf_env(void) { const char *e = getenv("QUASAR_PREFILL"); return e && *e ? e : PF_DEFAULT; }
static uint32_t batch_cut(uint32_t left);
static uint32_t pf_at(int k, int *n) { const char *e = pf_env(); uint32_t v = 0; int i = 0; while (e && *e) { char *z; const uint32_t x = (uint32_t)strtoul(e, &z, 10) & PF_ALL; if (z == e) break; if (k < 0) v |= x; else if (i == k) v = x; i++; e = *z == ',' ? z + 1 : z; if (*z != ',') break; } *n = i; return v; }
static uint32_t pf_any(void) { int n; return pf_at(-1, &n); }          /* what some prompt will use */
static uint32_t g_pf(void) { return sh->pf; }                          /* of the prompt being read: the same in every session */
/* tests: QUASAR_BATCH_TURNS=4096,4768: the largest batch of the 1st, 2nd, 3rd ... prompt in turns, so that one load compares sizes. Never above -b; memory is laid out for -b */
static void cut_next(void) { static int turn; const char *e = getenv("QUASAR_BATCH_TURNS"); sh->cut = 0; if (!e || !*e) return; int n = 1; for (const char *q = e; *q; q++) n += *q == ','; for (int i = turn++ % n; i; i--) e = strchr(e, ',') + 1;
    const uint32_t v = (uint32_t)strtoul(e, NULL, 10) & ~1u; if (v >= 4u && v <= g_batch) sh->cut = v; printf("BATCH turn %d: at most %u tokens\n", turn - 1, sh->cut ? sh->cut : g_batch); }
static void pf_next(void) { cut_next(); static int turn; int n; (void)pf_at(-1, &n); if (!n) return; sh->pf = pf_at(turn, &n); if (n > 1) printf("PREFILL turn %d: %u\n", turn, sh->pf); turn = (turn + 1) % n; }
#ifdef SC3_PP_BATCH
/* The prompt is read in batches of up to BATCH_DEFAULT tokens, the last token by itself. A short prompt gets a smaller batch area, and so does any prompt if memory is short, down to none.
 * QUASAR_BATCH=n takes exactly n (even, 4 to SC3_PP_MAX_M), 0 one token at a time. What looks at single tokens (--scores, --profile, the QUASAR_ test variables) gets batches only that way. */
#define BATCH_DEFAULT 4096u
#define BATCH_LEAST 512u
#define BATCH_AREA batch_area()
static int g_batch_given;
static int g_lv; /* the area grows with the context (SC3_MA_FLAG_PP_LV) */
static uint32_t area_flags(void) { return g_lv ? (pp_flags & ~SC3_MA_FLAG_PP_LV) | SC3_PP_LV_OF(g_ctx) : pp_flags; } /* for the context asked about, see batch_fits() */
static uint64_t batch_area(void) { const uint32_t f = area_flags(); return g_batch ? (uint64_t)SC3_PP_BYTES(g_batch, f) + SC3_PP_CHAIN_BYTES(g_batch, f) : 0; } /* per session */
/* QUASAR_BATCH_LEAN: a smaller area for prompt batches, the same results; by default 7 on v81 with SC3_S_LEAN, else 0 (not tried below v81; a library without SC3_S_LEAN refuses the flags). 1: what is never needed at the same time shares its place (SC3_MA_FLAG_PP_LEAN), 2: engram rows of a BF16 table stay BF16,
 * there and while they wait (SC3_MA_FLAG_PP_BF16), 4: the helper thread reads one batch ahead instead of two: a whole one while the engine works on the one before; the sum of them, 7 all. Not with sessions that keep an engine without these flags */
static int g_one_ahead; static struct sc3_ple_table ple; /* opened before lean_pick() is called */
static int lean_pick(void) { const char *e = getenv("QUASAR_BATCH_LEAN"); if (!e || !*e) e = "0";
#ifdef SC3_S_LEAN
    if (!(getenv("QUASAR_BATCH_LEAN") && *getenv("QUASAR_BATCH_LEAN")) && far_ok) e = "7";
#endif
    char *z; const unsigned long v = strtoul(e, &z, 10); if (*z || v > 7u) return refuse("QUASAR_BATCH_LEAN is 0 to 7");
    g_one_ahead = (v & 4u) != 0u;
    pp_flags = (v & 1u ? SC3_MA_FLAG_PP_LEAN : 0u) | (v & 2u && ple.type == 30u ? SC3_MA_FLAG_PP_BF16 : 0u);
    g_lv = v & 1u && far_ok && pf_any() & PF_LEVELS; pp_flags = area_flags(); /* more room only for a context that needs it */
    return 0; }
static int batch_pick(int single, uint32_t tokens) {
    const char *e = getenv("QUASAR_BATCH");
    if (e) {
        char *z; const unsigned long n = strtoul(e, &z, 10);
        if (*e < '0' || *e > '9' || *z || (n && (n < 4 || n > SC3_PP_MAX_M || n % 2))) return refuse("QUASAR_BATCH is even, 4 to %u, or 0 for none", SC3_PP_MAX_M);
        if (n && getenv("QUASAR_PICKS")) return refuse("QUASAR_BATCH does not go with QUASAR_PICKS");
        g_batch = (uint32_t)n; g_batch_given = 1; return 0;
    }
    if (single || getenv("QUASAR_PAIRS") || getenv("QUASAR_PICKS") || getenv("QUASAR_TIMES") || tokens < 5u) return 0;
    g_batch = BATCH_DEFAULT; while (g_batch > BATCH_LEAST && g_batch / 2u >= tokens - 1u) g_batch /= 2u;
    return 0;
}
static int batch_try(uint32_t n) { g_batch = n; return 1; } /* for --plan */
#define BATCH_SMALL 64u
static int batch_less(void) { if (g_batch_given || g_batch <= BATCH_SMALL) return 0; g_batch = g_batch / 2u & ~1u; if (g_batch < BATCH_SMALL) g_batch = BATCH_SMALL; return 1; } /* 1: there is a smaller one to try. A batch the user asked for stays as it is, and none at all is never chosen for them */
#else
#define BATCH_AREA 0ull
static int batch_pick(int single, uint32_t tokens) { (void)single; (void)tokens; return 0; }
static int batch_less(void) { return 0; }
static int batch_try(uint32_t n) { (void)n; return 0; }
#endif
/* What one more DSP session costs, measured with 2, 3 and 4 of them (2026-12-25-a1-sessions-dev, IQ3_S, 8,192 tokens), only on a Snapdragon X2 Elite; other NPUs may differ: us a generated token; us a prompt batch and us a token in it */
#define SPLIT_TOKEN 520.0
#define SPLIT_BATCH 0.0
#define SPLIT_BATCH_TOKEN 12.3
static void split_text(char *w, size_t n, int sessions, uint32_t batch) { /* against a single session, which would hold everything */
    const double k = sessions - 1; const int c = snprintf(w, n, "%.1f ms a generated token", k * SPLIT_TOKEN / 1e3);
    if (batch && c > 0 && (size_t)c < n) snprintf(w + c, n - (size_t)c, ", %.0f ms a prompt batch of %u", k * (SPLIT_BATCH + SPLIT_BATCH_TOKEN * batch) / 1e3, batch);
}
static uint32_t g_end; /* see packet_batch */
#ifdef SC3_PP_BATCH
/* QUASAR_BATCH: a whole batch of prompt tokens in one request per session; residuals pass through g_bres */
static float *g_bres; /* NULL: the sessions share their work area, the residuals stay there */
#ifdef SC3_PP_DRAFT
static struct { uint32_t want, vocab, draft; double us; struct ts_was was[8]; float v[]; } *g_bs; /* shared: the scores of a draft's tokens, [8][vocab], if want is set; behind them the highest of every 64, a row each (BS_HIGH) */
#define BS_HIGH(i) (g_bs->v + 8u * (size_t)HE_VOCAB_MAX + (size_t)(i) * HE_BLOCKS(HE_VOCAB_MAX))
static uint32_t draft_of(void) { static int k = -1; if (k < 0) { const char *e = getenv("QUASAR_DRAFT"); k = e ? atoi(e) : 0; if (k < 2 || k > 9) k = 0; } return (uint32_t)k; }
#endif
#ifdef SC3_PP_K_FEW
#define FEW_ALL (0x3F00FFFFu | SC3_PP_K_FEW)
#else
#define FEW_ALL 0xFFFFu
#endif
#ifdef SC3_PP_FEW_MORE
#define FEW_MORE(off) (SC3_PP_FEW_MORE(off) | SC3_PP_ASK(off))
#else
#define FEW_MORE(off) 0u
#endif
/* The drafter looks at no more than the last 2,048 tokens of a prompt. Batches before them need not keep what it is made of (SC3_PP_NO_TAP). g_end: tokens of the prompt being read, 0: none;
 * g_skip: the batch at work is such a one. QUASAR_TAP_ALL=1: keep it always (tests) */
static uint32_t g_skip;
static uint32_t pb_first, pb_count; /* packet_batch_sums: these layers only; 0: all */
static int packet_batch_(uint32_t pos, uint32_t m, struct sc3_rsp *rsp) {
#ifdef SC3_PP_DRAFT
    if (g_bs && g_bs->want && g_me == NS - 1) (void)ts_set(sh->some != 0u); /* before this request gets its number */
#endif
    struct sc3_req q = { .seq = S.seq++, .op = SC3_OP_QWEN4_CHAIN_BATCH, .flags = pb_count ? pb_count : (uint32_t)NL, .magic = SC3_MAGIC_PKT, .token = pb_first, .pos = pos, .mode = m, .R = g_batch, .K = g_skip | (g_pf() & PF_HELP ? SC3_PP_HELP : 0u) | (g_pf() & PF_DIRECT ? SC3_PP_DIRECT : 0u) | (g_pf() & PF_QUICK ? SC3_PP_QUICK : 0u) | (g_pf() & PF_LEVELS ? SC3_PP_LEVELS : 0u) | (g_pf() & PF_DEEP ? SC3_PP_DEEP : 0u) | (g_pf() & PF_PICK_INT ? SC3_PP_PICK_INT : 0u) | (g_pf() & PF_ADD ? SC3_PP_ADD_DMA : 0u) | (g_pf() & PF_ENG ? SC3_PP_ENG_FAST : 0u) | (sh->no_table && m <= 8u ? 0u : (g_pf() & PF_TABLE ? SC3_PP_KV_TABLE : 0u) | (g_pf() & PF_TWO ? SC3_PP_SOFT_TWO : 0u)) | (g_pf() & PF_LAST && g_me == NS - 1 && !pb_count ? SC3_PP_NO_RESULT : 0u), .resid_scale_bits = late_n ? late_tag : 0u }; { const char *e = getenv("QUASAR_INT_OFF"); if (e) q.R |= (uint32_t)strtoul(e, NULL, 10) << 16;
        static const char *few; static uint32_t turn; if (!turn++) few = getenv("QUASAR_FEW"); if (few && NL) { static const char *at; if (!at || !*at) at = few; char *z; const uint32_t off = (uint32_t)strtoul(at, &z, 10) & FEW_ALL; at = *z == ',' ? z + 1 : ""; q.R |= off << 24; q.mode |= FEW_MORE(off); q.K |= off & SC3_PP_K_FEW; printf("FEW at %u: off %u\n", pos, off); } } /* QUASAR_FEW=0,255,254: engines with SC3_PP_SMALL, parts switched off; the bits from 65536 on switch parts ON (sc3_pp_small.h), those from 16777216 on for prompt batches, too, another set with every batch, in turn. The first: tests, engines with SC3_PP_INT and SC3_PP_PROF: parts without integers (sc3_pp_int.h) */
#ifdef SC3_PP_DRAFT
    if ((m <= 8u && draft_of()) || (g_bs && g_bs->draft)) q.mode |= SC3_PP_DRAFT; /* a test's whole batches are none */
#ifdef SC3_PP_ASK
    if (sh->calm || (!(q.mode & SC3_PP_DRAFT) && g_pf() & PF_CALM)) q.mode |= SC3_PP_ASK(CALM_BIT);
    if (sh->iq3s && m <= 8u) q.mode |= SC3_PP_ASK(IQ3S_BIT);
    if (sh->att_clean && m <= 8u) q.mode |= SC3_PP_ASK(ATT_CLEAN_BIT);
#endif
#ifdef SC3_PP_K_FEW_ON /* of the layout: the program is not built with SC3_PP_SMALL */
    { static int own = -1; if (own < 0) own = getenv("QUASAR_FEW") != NULL; if (!own && (q.mode & SC3_PP_DRAFT)) q.K |= SC3_PP_K_FEW_ON; } /* on since 2026-12-27 (NPU, scores byte-equal, checks of 5 tokens): the matrix unit once a check and a short set-up, 1.67 of 44.94 ms; the code of the experts' kernels asked for ahead, 0.87 of 43.95 ms. QUASAR_FEW, whatever it says, decides alone: 0 has all of them off, 16711680 the closer map for checks of 8 as well (off: other texts and no faster in real answers, 2026-12-27) */
#endif
    const int with = g_bs && g_bs->want && g_me == NS - 1;
    if (with) q.mode |= SC3_PP_SCORES;
#endif
    const uint32_t k_ = early_k; early_k = 0u; const int early = (k_ & SC3_EARLY_WAITS) != 0u; q.K |= k_;
    uint32_t fl = 0, nb = 0, len = 0; memset(rsp, 0, sizeof *rsp); const double t0 = us();
    static struct he_sizes ests[2]; const int few = g_fast && m <= 8u; int late = 0; /* a draft takes about as long every time: watch for its end, as packet_fast */
#ifdef SC3_PP_DRAFT
    const uint32_t est = few ? m : 0; const double e_ = few ? sizes_get(&ests[with], est) : 0, w_ = early ? sh->due[g_me - 1] - t0 : 0, due = e_ > 0 && w_ > 0 ? e_ + w_ : e_;
#else
    const uint32_t est = 0; const int with = 0; const double due = 0, e_ = 0;
#endif
    hg_request("first request: layers for a batch"); g_woken = 0; int rc = dspqueue_write(S.q, 0, 0, NULL, sizeof q, (const uint8_t *)&q, 2000000u); if (k_) early_said(due > 0 ? t0 + due : 0);
    if (late_n) late_check(); /* a failure goes to the engine, whose answer ends the run */
    if (!rc) { rc = AEE_EWOULDBLOCK; if (due > 0) { sleep_until(t0 + est_sleep(due)); for (late = 1; (rc = dspqueue_read_noblock(S.q, &fl, 0, &nb, NULL, sizeof *rsp, &len, (uint8_t *)rsp)) == AEE_EWOULDBLOCK && us() - t0 < pk_watch(due); late = 0) relax(); }
        pk_vain = rc == AEE_EWOULDBLOCK; if (pk_vain) rc = dspqueue_read(S.q, &fl, 0, &nb, NULL, sizeof *rsp, &len, (uint8_t *)rsp, 60000000u); }
    if (rc || len != sizeof *rsp) { printf("TRANSPORT_FAIL batch rc=%d\n", rc); lost(); }
    if (rsp->reserved[4] == SC3_EARLY_DID) early_knows = 1;
    if (rsp->reserved[5] == SC3_ROWS_DID) late_checks = 1;
    early_took = early ? (double)rsp->reserved[1] / 19.2 : 0; if (rsp->status == SC3_ST_NOT_READY && early) return rsp->status;
#ifdef SC3_PP_DID_OFF
    if (few && !calm_knows && !rsp->status) { const uint32_t *d = (const uint32_t *)(S.b[3] + SC3_PP_DID_OFF(H, g_batch)); calm_knows = d[3] == SC3_PP_DID && (d[0] & CALM_BIT) != 0u; iq3s_knows = d[3] == SC3_PP_DID && (d[0] & IQ3S_BIT) != 0u; att_knows = d[3] == SC3_PP_DID && (d[0] & ATT_CLEAN_BIT) != 0u; }
#endif
    pk_note(t0, us() - t0, early_took, late && est_sleep(due) > 0, pk_vain && due > 0); if (few) sizes_put(&ests[with], est, us() - t0 - early_took, late && est_sleep(due) > 0);
#ifdef SC3_PP_DRAFT
    if (with && !rsp->status && rsp->reserved0) { const struct sc3_ts_out *o = (const struct sc3_ts_out *)(S.b[3] + rsp->logits_off); int bad = rsp->reserved0 != m; for (uint32_t i = 0; i < m && !bad; i++) bad = ts_row(g_bs->v + (size_t)i * g_bs->vocab, o + i, g_bs->vocab, BS_HIGH(i), &g_bs->was[i]); if (bad) { printf("two stages: a row that cannot be used\n"); lost(); } ts_note(o, m); g_bs->us = rsp->aux / 19.2; }
    else if (with && !rsp->status) { if (ts_on) ts_all += m; const __fp16 *p = (const __fp16 *)(S.b[3] + rsp->logits_off); for (uint32_t i = 0; i < m; i++) { g_bs->was[i].n = 0; he_row_half(g_bs->v + (size_t)i * g_bs->vocab, p + (size_t)i * g_bs->vocab, g_bs->vocab, BS_HIGH(i)); } g_bs->us = rsp->aux / 19.2; }
#endif
    last_host = us() - t0 - early_took; last_dsp = (double)rsp->dsp_ticks / 19.2 - early_took; if (n_clk < 8192 && !early) clk_mhz[n_clk++] = (double)rsp->reserved[0] / last_dsp;
#ifdef SC3_PP_DRAFT
    if (g_bs && g_bs->draft) { /* twenty times a second: nothing for the log, but once what the engine makes of the first one */
#ifdef SC3_PP_DID_OFF
        static int told; if (!told++ && !rsp->status) { const uint32_t *d = (const uint32_t *)(S.b[3] + SC3_PP_DID_OFF(H, g_batch)); if (d[3] == SC3_PP_DID) printf("DID at %u, the first draft: asked %u, engine %u, unit taken %u times, short set-ups %u\n", pos, q.K & SC3_PP_K_FEW, d[0] & SC3_PP_K_FEW, d[1] & 0xFFFFu, d[2] & 0xFFu); }
#endif
        return rsp->status; }
#endif
    if (!rsp->status) { /* per step: time a token, and how much of it HMX and the seven vector threads worked */
        static const char *const w[7] = { "mix", "indexer/engram", "gdn", "attention", "mix2", "experts", "last-add" }; const uint64_t (*u)[4] = (const uint64_t (*)[4])(S.b[3] + SC3_PP_USE_OFF(H, g_batch)); uint64_t z[3] = { 0, 0, 0 };
        if (m <= 8u) { /* a stage's whole time by the chain's clock, with what lies before and behind its threads' work; then the request before and after the layers */
            const uint32_t *t = (const uint32_t *)(S.b[3] + SC3_CHAIN_TICKS_OFF(H)); double l[SC3_CHAIN_STAGES] = { 0 }, z2 = 0; for (int i = 0; i < NL; i++) for (int k = 0; k < (int)SC3_CHAIN_STAGES; k++) l[k] += t[i * (int)SC3_CHAIN_STAGES + k] / 19.2;
            printf("LAPS at %u:", pos); for (int k = 0; k < 7; k++) { printf(" %.0f", l[k]); z2 += l[k]; } printf(" layers %.0f request %.0f taken %.0f host %.0f us\n", z2, last_dsp, (double)rsp->reserved[1] / 19.2, last_host); }
        { const uint32_t *n = (const uint32_t *)(S.b[3] + SC3_PP_USE_OFF(H, g_batch) + 1024u); if (m <= 8u && n[0] && n[0] <= 40u) { printf("USERS at %u: %u", pos, n[0]); for (int i = 1; i < 9; i++) printf(" %u", n[i]); puts(""); } }
#ifdef SC3_PP_DID_OFF
        if (m <= 8u) { const uint32_t *d = (const uint32_t *)(S.b[3] + SC3_PP_DID_OFF(H, g_batch)); if (d[3] == SC3_PP_DID) printf("DID at %u: asked %u, engine %u, unit taken %u times, short set-ups %u, mixes loaded ahead %u, GDN code ahead %u, kept weights used %u, layers laid out closer %u\n", pos, q.K & SC3_PP_K_FEW, d[0] & SC3_PP_K_FEW, d[1] & 0xFFFFu, d[2] & 0xFFu, d[2] >> 16 & 0xFFu, d[2] >> 24, d[2] >> 8 & 0xFFu, d[1] >> 16); }
#endif
        for (int i = 0; i < 7; i++) if (u[i][0]) { for (int k = 0; k < 3; k++) z[k] += u[i][k]; printf("USE at %u: %s %.2f us per token, HMX %.0f%%, vector threads %.0f%%\n", pos, w[i], (double)u[i][0] / 19.2 / m, 100.0 * u[i][1] / u[i][0], 100.0 / 7 * u[i][2] / u[i][0]); }
        printf("USE at %u: all steps %.2f us per token of %.2f, HMX %.0f%%, vector threads %.0f%%\n", pos, (double)z[0] / 19.2 / m, last_dsp / m, 100.0 * z[1] / (z[0] + !z[0]), 100.0 / 7 * z[2] / (z[0] + !z[0]));
#ifdef SC3_PP_DRAFT
        if (with) printf("HEAD at %u: %u tokens %.1f us\n", pos, m, rsp->aux / 19.2);
#endif
#ifdef SC3_PP_PROF
        for (uint32_t k = 0; k < SC3_PP_EDGE_K; k++) { const uint64_t *g = (const uint64_t *)(S.b[3] + SC3_PP_EDGE_OFF(H, g_batch)) + k * SC3_PP_EDGE_N; if (!g[0]) continue; printf("EDGES %u %u %u", pos, m, k); for (int i = 0; i < 10; i++) printf(" %llu", (unsigned long long)g[i]); printf("\n"); const uint32_t *w_ = (const uint32_t *)(S.b[3] + SC3_PP_ALONE_OFF(H, g_batch)) + k * SC3_PP_ALONE_N; printf("ALONE %u %u %u", pos, m, k); for (uint32_t i = 0; i < SC3_PP_ALONE_N; i++) printf(" %u", w_[i]); printf("\n"); }
        { static int told; const uint32_t *k = (const uint32_t *)(S.b[3] + SC3_PP_STACK_OFF(H, g_batch)); if (!told++) printf("STACK of the request thread: %u bytes, %u from its lowest address to the request's frame\n", k[0], k[1]); }
        int parts = 1;
#ifdef SC3_PP_DRAFT
        if (with) parts = 0; /* the scores lie where the other times would */
#endif
        if (!parts) return rsp->status;
        const uint64_t (*e)[48] = (const uint64_t (*)[48])(S.b[3] + SC3_PP_WORK_OFF(H, g_batch)); /* SC3_PPM_D_* of sc3_pp_moe.h */
        for (int i = 0; i < NL; i++) { printf("EXPERTS %u %u %d", pos, m, i); for (int k = 0; k < 48; k++) printf(" %llu", (unsigned long long)e[i][k]); printf("\n"); }
        if (e[0][1] == 1000u) { static const char *const w[6] = { "inputs", "router", "", "gate/up", "swiglu", "down" }; double t = 0; for (int i = 0; i < NL; i++) t += (double)e[i][0]; printf("FEWPARTS at %u: layer %.1f us;", pos, t / 19.2 / NL);
            for (int k = 0; k < 6; k++) if (k != 2) { double v[4] = { 0 }; for (int i = 0; i < NL; i++) for (int j = 0; j < 4; j++) v[j] += (double)e[i][2 + 4 * k + j] / 19.2 / NL; printf(" %s work %.1f longest %.1f others %.1f transfers %.1f;", w[k], v[0] / 8, v[1], v[2] / 8, v[3] / 8); }
            puts(""); }
        for (int i = 0; i < NL; i++) if (e[40 + i][0]) { const int a = e[40 + i][47] == 1u; printf("%s %u %u %d", a ? "ATTPARTS" : "GDNPARTS", pos, m, i); for (int k = 0; k < (a ? 47 : 45); k++) printf(" %llu", (unsigned long long)e[40 + i][k]); printf("\n"); } /* SC3_PPL_D_* of sc3_pp_gdn_layer.h, SC3_PPA_D_* of sc3_pp_fa.h */
        printf("MIXPARTS %u %u", pos, m); for (int k = 0; k < 29; k++) printf(" %llu", (unsigned long long)e[80][k]); printf("\n"); /* SC3_PPH_D_* of sc3_pp_hc.h */
        printf("PICKPARTS %u %u", pos, m); for (int k = 29; k < 48; k++) printf(" %llu", (unsigned long long)e[80][k]); printf("\n"); /* sc3_pp_ie_phase */
        { const char *dir = getenv("QUASAR_LISTS"), *step = getenv("QUASAR_LISTS_EVERY"); static uint32_t nth; const uint32_t ev = step ? (uint32_t)strtoul(step, NULL, 10) : 1u; /* tests: the pools every token chose, by attention layer of this session, to DIR/POS.SESSION: u32 position, tokens, layers, 0; u16[layers][tokens][512] */
          if (dir && m >= 1024u && pos >= 2051u && ev && nth++ % ev == 0u) { char f[PATH_MAX]; int na = 0; for (int i = 0; i < NL; i++) na += e[40 + i][0] && e[40 + i][47] == 1u; FILE *o = na && na <= (int)SC3_PP_PICKS_N && snprintf(f, sizeof f, "%s/%u.%d", dir, pos, g_me) < (int)sizeof f ? fopen(f, "wb") : NULL;
            if (o) { const uint32_t h[4] = { pos, m, (uint32_t)na, 0u }; fwrite(h, 1, sizeof h, o); for (int a = 0; a < na; a++) fwrite(S.b[3] + SC3_PP_PICKS_OFF(H, g_batch) + (size_t)a * g_batch * 1024u, 1024u, m, o); if (fclose(o)) printf("LISTS at %u: not written\n", pos); } } }
#endif
    }
    return rsp->status;
}
/* QUASAR_LAYER_DUMP=FILE beside it: the residuals behind every layer go to FILE.LAYER, 32,768 bytes a token, and the area of the steps' inputs and results to FILE.LAYER.work.
 * QUASAR_LAYER_SUMS=1, a test: every layer in a request of its own, and a sum of the residuals behind it, over all and by token. Two equal starts have to print the same */
static uint64_t sum64(const void *p, size_t n) { const uint64_t *v = p; uint64_t h = 1469598103934665603ull; for (size_t i = 0; i < n / 8u; i++) h = (h ^ v[i]) * 1099511628211ull, h ^= h >> 29; return h; }
static int packet_batch(uint32_t pos, uint32_t m, struct sc3_rsp *rsp) {
    static int on = -1; if (on < 0) { const char *e = getenv("QUASAR_LAYER_SUMS"); on = e && *e == '1'; } if (!on) return packet_batch_(pos, m, rsp);
    const uint8_t *res = S.b[3] + SC3_PP_RES_OFF(H, g_batch); int st = 0; double dsp = 0, host = 0;
    printf("SUM in at %u: %016llx\n", pos, (unsigned long long)sum64(res, (size_t)m * 32768u));
    for (uint32_t i = 0; i < (uint32_t)NL && !st; i++) { pb_first = i; pb_count = 1u; st = packet_batch_(pos, m, rsp); pb_first = pb_count = 0u; dsp += last_dsp; host += last_host; if (st) break;
        printf("SUM layer %d at %u: %016llx tokens", g_lo[g_me] + (int)i, pos, (unsigned long long)sum64(res, (size_t)m * 32768u)); for (uint32_t t = 0; t < m && t < 64u; t++) printf(" %04x", (unsigned)(sum64(res + (size_t)t * 32768u, 32768u) >> 48)); printf("\n");
        const char *const d = getenv("QUASAR_LAYER_DUMP"); if (d && m <= 64u) { char n[512]; snprintf(n, sizeof n, "%s.%02d", d, g_lo[g_me] + (int)i); FILE *f = fopen(n, "wb"); if (!f || fwrite(res, 32768u, m, f) != m) printf("%s: not written\n", n); if (f) fclose(f);
            strncat(n, ".work", sizeof n - strlen(n) - 1u); f = fopen(n, "wb"); const size_t z = (size_t)(SC3_PP_RES_OFF(H, g_batch) - SC3_PP_X_OFF(H)); if (!f || fwrite(S.b[3] + SC3_PP_X_OFF(H), 1, z, f) != z) printf("%s: not written\n", n); if (f) fclose(f); } } /* and what the last step, the experts, left in its work space */
    last_dsp = dsp; last_host = host; return st;
}
#endif
/* until *a == v; 0, 1 when all sessions are to stop, or -1 when another process is gone */
static int await(_Atomic uint32_t *a, uint32_t v);
/* the same for a wait that takes about as long every time; this process's own DSP session is told that a request is near */
/* as sleep_until, but a change of a ends it. Batches take from 0.05 to 2 s, and the last one of a prompt is nearly always shorter than those before it */
static void sleep_or(_Atomic uint32_t *a, uint32_t v, double t) {
    for (;;) { const uint32_t now = atomic_load(a); const double d = t - us(); if (now == v || d < 60 || atomic_load(&sh->stop)) return;
        const struct timespec s = { (time_t)(d / 1e6), (long)(((uint64_t)d % 1000000u) * 1000u) }; (void)syscall(SYS_futex, a, FUTEX_WAIT, now, &s, NULL, 0); }
}
static double wait_from; /* us(): the wait began then already; 0: it begins now. For one call */
static int await_soon(_Atomic uint32_t *a, uint32_t v, struct he_est *e) {
    const double t0 = wait_from > 0 ? wait_from : us(), m = est_get(e); wait_from = 0; int late = 0;
    if (g_fast && m > 0 && g_pf() & PF_WAIT && m > 5e3) { sleep_or(a, v, t0 + est_sleep(m)); if (atomic_load(a) == v) { est_put(e, us() - t0, 0); return 0; } }
    if (g_fast && m > 0) { sleep_until(t0 + est_sleep(m)); late = est_sleep(m) > 0 && atomic_load(a) == v; if (!late && !g_woken) { g_woken = 1; (void)dspqueue_write_early_wakeup_noblock(S.q, 1000, 0); } while (atomic_load(a) != v && !atomic_load(&sh->stop) && us() - t0 < est_watch(m)) relax(); }
    const int rc = await(a, v); est_put(e, us() - t0, late); return rc;
}
/* as await_soon, for the end of a check of m tokens: awake by the time it is due, instead of sleeping until woken. That costs only 14 to 19 us while the cores are busy (stand-in, 2026-12-27); on an idle laptop not measured. QUASAR_CHECK_WAIT=1: on; 0, the default: asleep, as before */
static int back_on; /* back_us: from the end of the last session's part to the main process, waited for asleep or awake */
static int await_check(_Atomic uint32_t *a, uint32_t v, uint32_t m) {
    static struct he_sizes e; static int k = -1; if (k < 0) { const char *s = getenv("QUASAR_CHECK_WAIT"); k = s ? atoi(s) : 0; } back_on = turn(TURN_WAIT, g_fast && k);
    const double t0 = us(), due = sizes_get(&e, m); int late = 0;
    if (back_on && due > 0) { sleep_or(a, v, t0 + est_sleep(due)); late = est_sleep(due) > 0 && atomic_load(a) == v; while (atomic_load(a) != v && !atomic_load(&sh->stop) && us() - t0 < est_watch(due)) relax(); }
    const int rc = await(a, v); const double t = us(); sizes_put(&e, m, t - t0, late); if (!rc && sh->done > 0) { back_us[back_on] += t - sh->done; back_n[back_on]++; } return rc;
}
/* as await_soon, for a session that may send its request early: 2 when token count v is on its way through the session in front of this one and will be done there in about EARLY_US. Not after a request that came too early: that one waits as always */
static int await_early(_Atomic uint32_t *a, uint32_t v, struct he_est *e) {
    const double t0 = us(), m = est_get(e); int slept = 0; _Atomic uint32_t *const front = &sh->soon[g_me - 1];
    for (;;) {
        const uint32_t now = atomic_load(a); if (now == v) { est_put(e, us() - t0, 0); return 0; } if (atomic_load(&sh->stop)) return 1;
        if (atomic_load(front) == v) { sleep_or(a, v, sh->due[g_me - 1] - EARLY_US); return atomic_load(a) == v ? 0 : atomic_load(&sh->stop) ? 1 : 2; }
        const double t = us() - t0, d = m > 0 && !slept ? est_sleep(m) - t : 100000.;
        if (d < 60) { slept = 1; if (!g_woken) { g_woken = 1; (void)dspqueue_write_early_wakeup_noblock(S.q, 1000, 0); } while (atomic_load(a) != v && atomic_load(front) != v && !atomic_load(&sh->stop) && us() - t0 < est_watch(m)) relax(); continue; }
        const double w = d < 100000. ? d : 100000.; const struct timespec s = { 0, (long)(w * 1e3) }; if (syscall(SYS_futex, a, FUTEX_WAIT, now, &s, NULL, 0) && errno == ETIMEDOUT && w >= 100000. && peer_gone() && atomic_load(a) != v) return -1;
    }
}
static int await(_Atomic uint32_t *a, uint32_t v) {
    for (;;) { const uint32_t now = atomic_load(a); if (now == v) return 0; if (atomic_load(&sh->stop)) return 1;
        const struct timespec t = { 0, 100000000 }; if (syscall(SYS_futex, a, FUTEX_WAIT, now, &t, NULL, 0) && errno == ETIMEDOUT && peer_gone() && atomic_load(a) != v) return -1; }
}
/* core clock of every request over 50 us, as the DSP reports it: first and last 20, lowest, 5th percentile, median, highest */
static void clock_line(void) {
    one_lines(); early_lines(); step_lines(); if (!n_clk) return;
    if (n_hand == n_clk) { qsort(hand_us[0], (size_t)n_clk, 8, cmpd); qsort(hand_us[1], (size_t)n_clk, 8, cmpd); printf("HANDOVER us, median (p95): the DSP memory taken %.0f (%.0f), part of the DSP time; given back %.0f (%.0f), after it\n", hand_us[0][n_clk/2], hand_us[0][n_clk - 1 - n_clk/20], hand_us[1][n_clk/2], hand_us[1][n_clk - 1 - n_clk/20]); }
    const int e = n_clk < 20 ? n_clk : 20; double a[20], z[20]; memcpy(a, clk_mhz, (size_t)e * 8); memcpy(z, clk_mhz + n_clk - e, (size_t)e * 8); qsort(a, (size_t)e, 8, cmpd); qsort(z, (size_t)e, 8, cmpd); qsort(clk_mhz, (size_t)n_clk, 8, cmpd);
    printf("CLOCK MHz n=%d first20=%.0f last20=%.0f min=%.0f p5=%.0f med=%.0f max=%.0f\n", n_clk, a[e/2], z[e/2], clk_mhz[0], clk_mhz[n_clk/20], clk_mhz[n_clk/2], clk_mhz[n_clk-1]); n_clk = 0;
}
static int session_close(void) {
    clock_line();
    struct sc3_rsp r; int bad = packet(SC3_OP_QUIT, 0, 0, 0, &r) != SC3_ST_OK; int32_t sr = 0; uint32_t cr = 0, jr = 0; uint64 pk = 0;
    bad |= engine_iface_session_stop(S.h, &sr, &cr, &jr, &pk) != 0; bad |= sr != 0; dspqueue_close(S.q);
    for (int i = 0; i < n_ar; i++) bad |= fastrpc_munmap((int)dom, afd[i], ar[i], asz[i]) != 0;
    bad |= fastrpc_munmap((int)dom, S.fd[3], S.b[3], S.sz[3]) != 0; bad |= engine_iface_close(S.h) != 0; for (int i = 0; i < n_ar; i++) area_free(i);
    if (s_fd < 0) rpcmem_free(S.b[3]); else { remote_register_buf(S.b[3], (int)S.sz[3], -1); munmap(S.b[3], S.sz[3]); }
    printf("CLOSE stop=%d checks=%u join=%u bad=%d\n", sr, cr, jr, bad); return bad;
}
static uint64_t g_planned; /* by he_plan.h: this session beside its work area */
/* Loading takes a minute, and in that time other programs fetch their memory back. The weights cannot make way, and a system without memory stands still before the kernel ends anything
 * (seen on an AYN Odin 3 Portal). So every area is preceded by a look: what goes out again is sent out, and if that does not do, the start ends here. */
#define ROOM_FLOOR 350000000ull
static int room_guard(uint64_t n) {
    if (getenv("QUASAR_GEN_TEST_FREE")) return 0;
    const char *e = getenv("QUASAR_GEN_TEST_FULL"); const int full = e && atoi(e) == g_me + 1; /* tests: no memory for this part */
    if (!full && mem_line("MemAvailable:") < n + ROOM_FLOOR) hr_make(n + 2u * ROOM_FLOOR, n + 2u * ROOM_FLOOR);
    const uint64_t a = mem_line("MemAvailable:"); if (!full && a >= n + ROOM_FLOOR) { hr_ready(n); return 0; }
    if (!atomic_load(&sh->full)) { sh->full_mb[0] = (uint32_t)(a / 1000000u); sh->full_mb[1] = (uint32_t)((n + ROOM_FLOOR) / 1000000u); atomic_store(&sh->full, (uint32_t)g_me + 1u); }
    return 1;
}
static uint64_t mats_behind(void);
static int session_open(const char *so, const char *pack) {
    at_step = hg_step; before_open = hg_before_open; if (hg.touch > 0) touch = hg_touch; if (hg.read > 0) { read_pace = hg_read; sc3_ql_rate(hg.read); } hg_step("ask the NPU's driver for a session, layers from", g_lo[g_me], 0);
    struct remote_rpc_effective_domain_id q = { .domain_name = (char *)(far_ok ? "nsp1000" : "cdsp"), .domain_name_len = far_ok ? 7 : 4, .session_id = 0 }; if (remote_session_control(FASTRPC_GET_EFFECTIVE_DOMAIN_ID, &q, sizeof q) || !q.effective_domain_id) { if (far_ok) { printf("no effective domain\n"); return 1; } q.effective_domain_id = CDSP_DOMAIN_ID; } /* drivers of older chips may not know the question */
    dom = q.effective_domain_id; ext = 1; lean = 1; later_mats = mats_behind(); struct remote_rpc_control_unsigned_module um = { .domain = dom, .enable = 1 }; if (remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &um, sizeof um)) { printf("unsigned module refused\n"); return 1; }
    rpcmem_init(); const int rc = qsetup(so, pack, 0); if (!rc) pack_note(); if (g_planned) printf("PLANNED at most %.3f GB\n", (double)(g_planned + S.sz[3]) / 1e9); return rc;
}
/* One work area for all sessions, made before their processes part. Tokens and batches pass through the sessions one after the other, and the engine writes back and forgets
 * what it cached of the area before it answers. So the residual of a batch also stays where it is. From the heap that rpcmem_alloc uses, too.
 * QUASAR_ALIGN_WORK=1, the default (NPU 2026-12-28: reading 2 % faster on v81, 1.5 % on v79): it begins on 2 MB in physical memory (sc3_heap_2mb.h); 2: a test, shifted by 1 MB on purpose; 0: as it comes. The heap's lock is gone before the processes part. */
#define HEAP "/dev/dma_heap/system"
static int share_area(uint32_t voc) {
    const int h = open(HEAP, O_RDONLY | O_CLOEXEC); struct dma_heap_allocation_data a = { .len = s_bytes(voc), .fd_flags = O_RDWR | O_CLOEXEC }; if (h < 0) return 1;
    const char *const e = getenv("QUASAR_ALIGN_WORK"); const int two = e ? atoi(e) : 1; if (two == 1 && join_ms() > 0) { const uint64_t b = aj_blocks(a.len, join_ms()); fprintf(stderr, "JOIN: %.2f GB in blocks of 2 MB for the work area of %.2f GB\n", (double)b / 1e9, (double)a.len / 1e9); }
    const int may = (two == 1 || two == 2) && h2_lock(), ok = may && h2_align(a.len) && (two == 1 || h2_take(1));
    const int bad = ioctl(h, DMA_HEAP_IOCTL_ALLOC, &a); close(h); if (may) h2_unlock(); if (bad) return 1;
    if (e && two) fprintf(stderr, "ALIGN WORK %d: the work area of %.2f GB %s\n", two, (double)a.len / 1e9, !ok ? "is where it came" : two == 1 ? "begins on 2 MB" : "is shifted by 1 MB on purpose");
    s_fd = (int)a.fd; s_voc = voc; return 0;
}
#ifdef SC3_DF2_OWN
#define DF2_APART 1
#else
#define DF2_APART 0
#endif
/* Also where the experts lie in extended memory (v81), unless HOST_ENGINE_SHARED_MEMORY=off (QUASAR_SHARE=0 in tests, 1 wins over the other). A prompt batch then needs its room once instead of in every session, and its residual is not copied. A drafter's
 * context stays between requests, so it needs an area of its own then: only with SC3_DF2_OWN, else there is no sharing with a drafter. On by default since 2026-12-26: 30,000 tokens with drafts, each answer twice the same, and four sessions. */
static int far_shares(void) { const char *e = getenv("QUASAR_SHARE"), *h = getenv("HOST_ENGINE_SHARED_MEMORY"); const int on = e && *e ? *e != '0' : !(h && (!strcmp(h, "off") || !strcmp(h, "0"))); return on && far_ok && (DF2_APART || !getenv("QUASAR_DFLASH")); }
static uint64_t batch_areas(int n) { return g_shares ? 1u : (uint64_t)n; } /* rooms for a prompt batch, with n sessions */
/* tests: QUASAR_PROFILE_FROM=N keeps the rows of --profile from position N on; 1,024 fit */
static uint32_t prof_from(void) { static int have; static uint32_t v; if (!have) { const char *e = getenv("QUASAR_PROFILE_FROM"); v = e ? (uint32_t)strtoul(e, NULL, 10) : 0u; have = 1; } return v; }
static void prof_row(int half, uint32_t pos) { const uint8_t *b = S.b[3]; if (one_mode()) pos %= 1024u; else if (pos < prof_from() || (pos -= prof_from()) >= 1024u) return; memcpy(sh->prof[half][pos], b + SC3_CHAIN_TICKS_OFF(H), sizeof sh->prof[0][0]); sh->prof_us[half][pos] = last_dsp; }
/* For tests, from the environment. QUASAR_PICKS=F (further sessions: F.2 ...), from position QUASAR_PICKS_FROM on: after every token, for each attention layer,
 * u32 position, layer, rows, pools, then the rows the indexer picked and its pool scores; after the last prompt token also every key and pooled key
 * (u32 position, layer, rows | 1<<31, pools, then f16 keys[rows][128], pooled[pools][128]). QUASAR_TIMES=F: per token, f64 DSP us of all sessions and f64 host us. */
static FILE *g_picks; static uint32_t g_picks_from, g_picks_end;
static int picks_open(uint32_t end) { const char *f = getenv("QUASAR_PICKS"), *o = getenv("QUASAR_PICKS_FROM"); char p[PATH_MAX]; if (!f) return 0; g_picks_from = o ? (uint32_t)strtoul(o, NULL, 10) : 0; g_picks_end = end;
    if (snprintf(p, sizeof p, g_me ? "%s.%d" : "%s", f, g_me + 1) >= PATH_MAX) return 1;
    return !(g_picks = fopen(p, "wbx")); }
static int picks_token(uint32_t pos) {
    if (!g_picks || pos < g_picks_from) return 0;
    const int was = fails; sync_state(); int bad = fails != was;
    for (int l = 0; l < NL && !bad; l++) if (is_fa(l)) { const uint8_t *b = st_at(l); const struct sc3_qsa_state *q = (const void *)(b + idx_at[l][0]);
        if (q->valid != pos + 1u || q->pools != q->valid / 4u || q->sel_count > SC3_QSA_MAX_SEL) { printf("indexer state of layer %d is damaged at %u\n", first_blk + l, pos); return 1; }
        uint32_t h[4] = { pos, (uint32_t)(first_blk + l), q->sel_count, q->pools }; bad |= fwrite(h, 4, 4, g_picks) != 4 || fwrite(b + idx_at[l][5], 4, q->sel_count, g_picks) != q->sel_count || fwrite(b + idx_at[l][4], 4, q->pools, g_picks) != q->pools;
        if (pos + 1u == g_picks_end) { h[2] = q->valid | 1u << 31; bad |= fwrite(h, 4, 4, g_picks) != 4 || fwrite(b + idx_at[l][1], 256, q->valid, g_picks) != q->valid || fwrite(b + idx_at[l][2], 256, q->pools, g_picks) != q->pools; } }
    if (bad) printf("picks: cannot sync or write at %u\n", pos);
    return bad;
}
/* tests: QUASAR_DUMP_KV=F writes the cached keys and values of this session's attention layers at the end (F.2, ... for the others): u32 block, rows, bytes a row, heads; then keys and then values, head by head */
static int kv_dump(void) { const char *f = getenv("QUASAR_DUMP_KV"); char p[PATH_MAX]; if (!f) return 0; if (g_kinds || snprintf(p, sizeof p, g_me ? "%s.%d" : "%s", f, g_me + 1) >= PATH_MAX) return 1; /* rows in 8 bits only */
    FILE *o = fopen(p, "wbx"); if (!o) return 1; const int was = fails; sync_state(); int bad = fails != was; const struct sc3_fa_layer *fl = (const struct sc3_fa_layer *)(S.b[0] + H->fa_tab_off);
    for (int l = 0, a = 0; l < NL && !bad; l++) if (is_fa(l)) { const struct sc3_fa_layer *t = fl + a++; const uint32_t n = ((const struct sc3_qsa_state *)(const void *)(st_at(l) + idx_at[l][0]))->valid, h[4] = { (uint32_t)(first_blk + l), n, 288u, 2u }; bad |= fwrite(h, 4, 4, o) != 4;
        for (int k = 0; k < 4; k++) bad |= fwrite(S.b[2] + (k > 1 ? t->v_cache_off : t->k_cache_off) + (size_t)(k & 1) * (t->kv_seq_max / 16u) * 4608u, 288, n, o) != n; }
    return bad | (fclose(o) != 0); }
static int picks_close(void) { const int bad = (g_picks && fclose(g_picks) != 0) | kv_dump(); g_picks = NULL; return bad; }
#include "he_state.h"
#include "he_draft.h"
/* The whole model is loaded: this part's session changes from the level for loading to the one for work */
static void power_run(void) {
    if (g_power_load < 0 || (uint32_t)g_power_load == g_power_run) return;
    hg_request("first request: power level"); struct sc3_rsp r; const int bad = packet(SC3_OP_POWER, g_power_run, 0, 0, &r); printf("POWER part %d: %s -> %s%s, refused %x\n", g_me + 1, sc3_power_name[g_power_load], sc3_power_name[g_power_run], bad ? " FAILED" : "", r.aux);
}
static void session_main(const char *so, const char *pack, const char *head) { /* every session but the first */
    const int k = g_me, last = k == NS - 1; if (await(&sh->up, (uint32_t)k)) _exit(1);
    head_dir = last ? head : NULL; if (session_open(so, pack)) { fflush(stdout); _exit(1); }
    if (VOC > HE_VOCAB_MAX || picks_open(sh->n_prompt)) _exit(1);
    if (!last && hg_wait("rest after the start of this part, seconds:", hg.rest)) _exit(1);
    h2_release(); hg_step("this part has started", -1, 0); say(&sh->up, (uint32_t)k + 1u); if (g_power_load >= 0) { if (await(&sh->up, (uint32_t)NS)) _exit(1); power_run(); } struct sc3_rsp r; struct he_est wait = { 0 }; uint8_t *b = S.b[3]; float *res = (float *)(b + SC3_HC_RES_OFF(H)), *res2 = (float *)(b + SC3_HC_TOK_OFF(H)); const float *lg = (const float *)(b + SC3_HEAD_LOGITS_OFF(H)), *lg2 = (const float *)(b + SC3_HEAD_TOK_OFF(H));
    uint32_t n_early = 0, n_late = 0, n_first = 0, n_unsaid = 0; /* early requests that went through, and those that came too early; steps without one: the session in front was done before the time to send it, or had no estimate */ sh->at[k] = SC3_EARLY_OFF(H);
    for (uint32_t n = 1;; n++) {
        int soon = 0, soon_st = 0; const int w_ = early_may() && early_knows ? await_early(&sh->go[k], n, &wait) : await_soon(&sh->go[k], n, &wait);
        if (w_ == 2) { /* the session in front is at work on this step: ask now */
            if (ts_ar < 0 || ts_on == (sh->some != 0u)) { /* the switch of the two stages is a request of its own */
                early_k = SC3_EARLY_WAITS | SC3_EARLY_PASS | early_tag(sh->n > 1u, n); g_skip = sh->skip;
                soon_st = sh->n > 1u ? packet_batch(sh->pos, sh->n, &r) : packet_fast(SC3_OP_QWEN4_CHAIN, 0, sh->pos, (uint32_t)NL | (last && sh->head ? SC3_CHAIN_HEAD : 0u), 1u, &r);
                if (soon_st == SC3_ST_NOT_READY) n_late++; else { soon = 1; n_early++; } }
            if (await(&sh->go[k], n)) break; /* behind an early one, too: the session in front writes down its times, or has to say that something failed. Then its tag is missing, and the early request has come back as too early */
        } else if (w_) break;
        else if (sh->keep == n && !hs->cmd && sh->head != 3u) { if (atomic_load(&sh->soon[k - 1]) == n) n_first++; else n_unsaid++; }
        if (hs->cmd) { hs_child(); continue; }
#ifdef HE_DRAFT
        if (sh->head == 3u) { if (!last) { say(&sh->go[k + 1], n); continue; } /* the last session drafts; the others only pass it on, so that all count the same */ const int st = dr_child(&r); if (st) { sh->status = st; sh->aux = r.aux; sh->layer = 0; sh->failed = (uint32_t)k; } say(&sh->go[0], n); dr_ahead(); continue; }
#endif
#ifdef SC3_PP_BATCH
        if (sh->n > 2u || sh->head == 2u) { /* a batch: no output layer; two tokens can be one, too */
            float *q = (float *)(b + SC3_PP_RES_OFF(H, g_batch)); const size_t z = (size_t)sh->n * 32768u; if (g_bres) memcpy(q, g_bres, z); g_skip = sh->skip; if (sh->keep && !soon) early_k = SC3_EARLY_PASS | early_tag(1, n); const int st = soon ? soon_st : packet_batch(sh->pos, sh->n, &r); sh->dsp[k] = last_dsp; sh->host[k] = last_host; prof_row(k, sh->pos);
            if (st) { sh->status = st; sh->aux = r.aux; sh->layer = r.argmax; sh->failed = (uint32_t)k; say(&sh->go[0], n); continue; }
            if (!last) { if (g_bres) memcpy(g_bres, q, z); say(&sh->go[k + 1], n); } else { sh->done = us(); say(&sh->go[0], n); }
            continue; }
#endif
        const uint32_t two = sh->n == 2u; if (!sh->keep) memcpy(res, sh->res[0], sizeof sh->res[0]); if (sh->keep && !soon) early_k = SC3_EARLY_PASS | early_tag(0, n); if (two) memcpy(res2, sh->res[1], sizeof sh->res[1]);
        if (last && sh->head) (void)ts_set(sh->some != 0u);
        const int st = soon ? soon_st : packet_fast(SC3_OP_QWEN4_CHAIN, 0, sh->pos, (uint32_t)NL | (last && sh->head ? SC3_CHAIN_HEAD : 0u), sh->n, &r); sh->dsp[k] = last_dsp; sh->host[k] = last_host; prof_row(k, sh->pos);
        if (st) { sh->status = st; sh->aux = r.aux; sh->layer = r.argmax; sh->failed = (uint32_t)k; say(&sh->go[0], n); continue; } /* the sessions after this one are not asked */
        if (picks_token(sh->pos)) { sh->status = -1; sh->failed = (uint32_t)k; say(&sh->go[0], n); continue; }
        if (!last) { if (!sh->keep) memcpy(sh->res[0], res, sizeof sh->res[0]); if (two) memcpy(sh->res[1], res2, sizeof sh->res[1]); say(&sh->go[k + 1], n); continue; }
        const float *const nl = two ? lg2 : lg; sh->top = two ? r.aux : r.argmax;
        if (sh->head && r.reserved0) { const struct sc3_ts_out *o = (const struct sc3_ts_out *)(S.b[3] + r.logits_off); if (r.reserved0 != 1u || two || ts_row(sh->scores, o, VOC, sh->high, &sh->was)) { printf("two stages: a row that cannot be used\n"); sh->status = -1; sh->failed = (uint32_t)k; say(&sh->go[0], n); continue; } ts_note(o, 1u); }
        else if (sh->head) { sh->was.n = 0; if (ts_on) ts_all += 1u + two; if (sh->want) { he_row_full(sh->scores, nl, VOC, sh->high); if (two) memcpy(sh->prev, lg, (size_t)VOC * 4u); } else if (sh->top < VOC) sh->scores[sh->top] = nl[sh->top]; }
        say(&sh->go[0], n);
    }
    if (n_early || n_late || n_first || n_unsaid) { FILE *const o = early_out(); fprintf(o, "EARLY session %d: %u requests sent ahead, %u of them asked again; not sent ahead: %u, the session in front was done first, %u without an estimate\n", k, n_early + n_late, n_late, n_first, n_unsaid); early_done(o); }
    ts_report(); const int bad = picks_close() | session_close(); fflush(stdout); _exit(bad ? 4 : 0);
}

/* ---- one token, or two, through the whole model ---- */
static int emb_fd; static uint32_t emb_n; /* rows of the table */ static uint64_t emb_at, emb_row; static ggml_to_float_t emb_conv; static struct sc3_ple_table ple; static int32_t win[3] = { -1, -1, -1 }; static uint32_t n_go; static double t_dsp, t_host;
/* time outside the DSP, per token: the embedding and engram rows; what the requests cost around the DSP's own time (first session, all others); all hops between processes */
static double *gap[4]; static uint32_t n_gap, g_nids;
static void gap_part(const char *who, uint32_t lo, uint32_t hi) { static const char *const n[4] = { "rows", "request 1", "other requests", "hops" }; const uint32_t k = hi - lo; if (hi <= lo) return; printf("OUTSIDE DSP us, %d sessions, %s, median (p95) of %u:", NS, who, k); for (int i = 0; i < 4; i++) { qsort(gap[i] + lo, k, 8, cmpd); printf(" %s %.0f (%.0f)", n[i], gap[i][lo + k/2], gap[i][hi - 1 - k/20]); } printf("\n"); }
static void gap_line(void) { const uint32_t p = n_gap < g_nids ? n_gap : g_nids; gap_part("prompt", 1, p); gap_part("answer", p, n_gap); n_gap = 0; }
/* The prompt's rows, read ahead by a helper thread while the engine loads and runs: at most PRE_WIN tokens ahead, or two batches if that is more, in a ring: with less than a batch the DSP would wait for the SSD in the middle of one. */
#ifndef PRE_WIN
#define PRE_WIN 4096u
#endif
/* QUASAR_ROWS_PACKED=1: the engram rows wait as they are in the table (BF16 4,096 bytes a token, IQ4_NL 1,152) and become floats (8,192) when they are used */
static int rows_packed(void) { static int on = -1; if (on < 0) { const char *e = getenv("QUASAR_ROWS_PACKED"); on = e && *e == '1'; } return on || pp_flags & SC3_MA_FLAG_PP_BF16; }
static uint64_t pre_eng_bytes(void) { return rows_packed() ? SC3_PLE_HEADS * ple.row_bytes : 8192u; }
static struct { uint8_t *eng, *emb; _Atomic uint32_t ready, used, stop; uint32_t n, w, at, far, took, own; int on; pthread_t t; } pre; /* at: the first token to be read (--load-state); far: so many tokens the SSD is asked for in advance; took, own: tokens whose rows were there, and that the main thread had to read */
static void last_three(int32_t *w, const uint32_t *ids, uint32_t at) { for (uint32_t i = 0; i < 3u; i++) w[i] = i < at ? (int32_t)ids[at - 1u - i] : -1; } /* before token at */
static uint32_t *g_ids;
static int pre_gather(const uint32_t *rows, uint8_t *to) { float v[2048]; /* the same check of the values either way */ return !rows_packed() ? sc3_ple_gather(&ple, rows, (float *)(void *)to) : sc3_ple_read(&ple, rows, to) || sc3_ple_floats(&ple, to, v); }
static void rows_ask(const int32_t w[3]) { /* w[0]: a token that is read soon, w[1], w[2]: those before it. Its embedding and engram rows are on their way from the SSD. Only a hint: whoever reads the rows reports what is wrong */
    uint32_t r[SC3_PLE_HEADS]; if (sc3_ple_rows(&ple.k, w, r)) return;
    (void)posix_fadvise(emb_fd, (off_t)(emb_at + (uint32_t)w[0] * emb_row), (off_t)emb_row, POSIX_FADV_WILLNEED); for (int h = 0; h < SC3_PLE_HEADS; h++) if (r[h] < ple.n_rows) (void)posix_fadvise(ple.fd, (off_t)(ple.data + r[h] * ple.row_bytes), (off_t)ple.row_bytes, POSIX_FADV_WILLNEED); }
static void pre_ask(uint32_t i) { int32_t w[3]; last_three(w, g_ids, i + 1u); rows_ask(w); }
static void *pre_main(void *u) { (void)u; cores_helper(); uint32_t asked = pre.at; int32_t w[3]; uint32_t rows[SC3_PLE_HEADS]; last_three(w, g_ids, hs_fault() == 98 ? 0u : pre.at);
    for (uint32_t i = pre.at; i < pre.n && !atomic_load(&pre.stop); i++) { w[2] = w[1]; w[1] = w[0]; w[0] = (int32_t)g_ids[i]; const size_t k = i % pre.w;
        while (i - atomic_load(&pre.used) >= pre.w && !atomic_load(&pre.stop)) usleep(200);
        if (atomic_load(&pre.stop)) break;
        for (; pre.far && asked < pre.n && asked <= i + pre.far; asked++) pre_ask(asked);
        if (pread(emb_fd, pre.emb + k * emb_row, emb_row, (off_t)(emb_at + g_ids[i] * emb_row)) != (ssize_t)emb_row || sc3_ple_rows(&ple.k, w, rows) || pre_gather(rows, pre.eng + k * pre_eng_bytes())) break; /* the main thread then reads it itself and reports */
        atomic_store(&pre.ready, i + 1); }
    atomic_store(&pre.stop, 1); return NULL; }
static void pre_start(void) { if (!g_fast) return; pre.far = g_pf() & PF_ROWS ? 32u : 0u; pre.took = pre.own = 0; if (!(g_pf() & PF_ONCE)) atomic_store(&pre.stop, 0); /* the last prompt has set it */ pre.n = g_nids; { const uint32_t w = (g_one_ahead ? 1u : 2u) * (uint32_t)g_batch; pre.w = w > PRE_WIN ? w : PRE_WIN; } if (pre.n - pre.at < pre.w) pre.w = pre.n - pre.at; atomic_store(&pre.ready, pre.at); atomic_store(&pre.used, pre.at); pre.eng = malloc((size_t)pre.w * pre_eng_bytes()); pre.emb = malloc((size_t)pre.w * emb_row); pre.on = pre.eng && pre.emb && !pthread_create(&pre.t, NULL, pre_main, NULL); }
static void pre_end(void) { if (pre.on && pre.took + pre.own > 4u) printf("ROWS: %u tokens read ahead, %u not\n", pre.took, pre.own); if (pre.on) { atomic_store(&pre.stop, 1); pthread_join(pre.t, NULL); } pre.on = 0; free(pre.eng); free(pre.emb); pre.eng = NULL; pre.emb = NULL; }
static int pre_has(uint32_t pos) { if (!pre.on || pos >= pre.n) return 0; atomic_store(&pre.used, pos); /* tokens come in order: all before this one are copied */ while (atomic_load(&pre.ready) <= pos) { if (atomic_load(&pre.stop)) return atomic_load(&pre.ready) > pos; relax(); } return 1; }
static FILE *g_times;
static int late_may; static uint32_t late_rows[SC3_PLE_HEADS]; /* late_may: this token goes alone, in a request of layers from the first on */
static int late_mode(void) { static int on = -1; if (on < 0) { const char *e = getenv("QUASAR_ROWS_LATE"); on = e ? atoi(e) : 1; } return g_fast && late_knows ? on : 0; }
static int late_finish(void) { float v[SC3_PLE_EMB]; uint8_t *const b = S.b[3]; /* all on their way before the first is waited for; asked for only now, because asking costs time, too */
    for (int h = 0; h < SC3_PLE_HEADS; h++) if (late_rows[h] < ple.n_rows) (void)posix_fadvise(ple.fd, (off_t)(ple.data + late_rows[h] * ple.row_bytes), (off_t)ple.row_bytes, POSIX_FADV_WILLNEED);
    int bad = sc3_ple_gather(&ple, late_rows, v); if (hs_fault() == 93) bad = 1; if (bad) printf("engram rows unreadable\n"); else memcpy(b + SC3_PLE_IN_OFF(H), v, sizeof v);
    atomic_store_explicit((_Atomic uint32_t *)(void *)(b + SC3_ROWS_OFF(H)), late_tag | (bad ? SC3_ROWS_BAD : 0u), memory_order_release); return bad; }
static struct { uint32_t rows[SC3_PLE_HEADS]; float *eng; } late_of[8]; static int late_asis, late_on; /* late_on: rows_in only notes the engram rows of its token */
static void late_check(void) { float v[SC3_PLE_EMB]; int bad = 0;
    for (uint32_t t = 0; t < late_n; t++) for (int h = 0; h < SC3_PLE_HEADS; h++) if (late_of[t].rows[h] < ple.n_rows) (void)posix_fadvise(ple.fd, (off_t)(ple.data + late_of[t].rows[h] * ple.row_bytes), (off_t)ple.row_bytes, POSIX_FADV_WILLNEED);
    for (uint32_t t = 0; t < late_n && !bad; t++) bad = late_asis ? sc3_ple_read(&ple, late_of[t].rows, (uint8_t *)(void *)late_of[t].eng) || sc3_ple_floats(&ple, (const uint8_t *)(const void *)late_of[t].eng, v) : sc3_ple_gather(&ple, late_of[t].rows, late_of[t].eng);
    if (hs_fault() == 93) bad = 1;
    if (bad) printf("engram rows unreadable\n");
    late_n = 0u; atomic_store_explicit((_Atomic uint32_t *)(void *)(S.b[3] + SC3_ROWS_OFF(H)), late_tag | (bad ? SC3_ROWS_BAD : 0u), memory_order_release); }
static int rows_mode(void) { static int k = -1; if (k < 0) { const char *e = getenv("QUASAR_DRAFT_ROWS"); k = e ? atoi(e) : g_near_dsp == 79 ? 0 /* not measured there */ : 3; } return k; } /* he_draft.h, dr_rows */
/* QUASAR_EMB_AHEAD=MB (no gain on the 8 Elite, 2026-12-27: 51 to 60 of 399 rows were not in memory without it, 2 with it, the step took 96 us either way): once the model is loaded, the embedding table goes into the page cache, so many MB a second (0, the default: off). A second after the start at the earliest, a piece of 1 MB at a time; it ends for good when less than the
 * free memory to be kept is available. Cached pages are given up like any others: nothing depends on them. Every token's row that is not there is counted, with and without this */
static uint32_t emb_all, emb_late; static struct { _Atomic uint32_t stop, mb; int on; pthread_t t; double rate; } ea;
static int emb_get(uint8_t *raw, uint32_t tok) { /* 0; -1 unreadable */
    const off_t at = (off_t)(emb_at + tok * emb_row); const struct iovec v = { raw, emb_row }; emb_all++; if (preadv2(emb_fd, &v, 1, at, RWF_NOWAIT) == (ssize_t)emb_row) return 0;
    emb_late++; return pread(emb_fd, raw, emb_row, at) == (ssize_t)emb_row ? 0 : -1; }
static void *ea_main(void *u) { (void)u; const uint64_t all = (uint64_t)emb_n * emb_row, keep = g_headroom < 0 ? 1000000000ull : (uint64_t)(g_headroom * 1e9); const double t0 = us() + 1e6;
    for (uint64_t at = 0; at < all; at += 1u << 20) { for (double w; (w = t0 + (double)(at >> 20) / ea.rate * 1e6 - us()) > 0;) { if (atomic_load(&ea.stop)) return NULL; usleep(w > 20000 ? 20000u : (useconds_t)w + 1u); }
        if (atomic_load(&ea.stop) || mem_line("MemAvailable:") < keep) return NULL;
        const uint64_t n = all - at < 1u << 20 ? all - at : 1u << 20; if (posix_fadvise(emb_fd, (off_t)(emb_at + at), (off_t)n, POSIX_FADV_WILLNEED)) return NULL; atomic_fetch_add(&ea.mb, 1u); }
    return NULL; }
static void ea_start(void) { const char *e = getenv("QUASAR_EMB_AHEAD"); ea.rate = e ? atof(e) : 0; if (ea.rate > 0 && ea.rate <= 1000 && !ea.on) ea.on = !pthread_create(&ea.t, NULL, ea_main, NULL); }
static void ea_end(void) { if (ea.on) { atomic_store(&ea.stop, 1u); pthread_join(ea.t, NULL); ea.on = 0; } if (emb_all) printf("EMBEDDING: %u rows read one at a time, %u of them not in memory; %u MB read ahead\n", emb_all, emb_late, atomic_load(&ea.mb)); emb_all = emb_late = 0; }
static int rows_in(uint32_t tok, uint32_t pos, float *res, float *eng, int as_is) { /* a token's embedding and engram rows; as_is: these as they are in the table */
    uint8_t raw[8192]; float v[2048]; uint32_t rows[SC3_PLE_HEADS];
    win[2] = win[1]; win[1] = win[0]; win[0] = (int32_t)tok;
    if (!late_on && !(late_may && late_mode() == 2) && pre_has(pos) && g_ids[pos] == tok) { /* a wrong token of a draft is not the text's */ const size_t k = pos % pre.w; pre.took++; memcpy(raw, pre.emb + k * emb_row, emb_row); if (as_is) memcpy(eng, pre.eng + k * pre_eng_bytes(), pre_eng_bytes()); /* pre_gather has checked them */ else if (!rows_packed()) memcpy(eng, pre.eng + k * 8192u, 8192); else if (sc3_ple_floats(&ple, pre.eng + k * pre_eng_bytes(), eng)) return -1; goto have; }
    pre.own++; const int later = late_may && turn(TURN_LATE, late_mode() != 0);
    if (later && !sc3_ple_rows(&ple.k, win, late_rows)) { if (emb_get(raw, tok)) { printf("embedding row %u unreadable\n", tok); return -1; }
        if (!late_tag) atomic_store((_Atomic uint32_t *)(void *)(S.b[3] + SC3_ROWS_OFF(H)), 0u);
        late_tag = late_tag % 0x7FFFFFFEu + 1u; late_due = 1u; goto have; }
    if (late_on) { if (sc3_ple_rows(&ple.k, win, late_of[late_n].rows) || emb_get(raw, tok)) { printf("table rows of token %u unreadable\n", tok); return -1; } late_of[late_n++].eng = eng; goto have; }
    if (g_fast) (void)posix_fadvise(emb_fd, (off_t)(emb_at + tok * emb_row), (off_t)emb_row, POSIX_FADV_WILLNEED); /* on its way while the engram rows are read */
    if (!g_fast && emb_get(raw, tok)) { printf("embedding row %u unreadable\n", tok); return -1; }
    if (sc3_ple_rows(&ple.k, win, rows) || (as_is ? sc3_ple_read(&ple, rows, (uint8_t *)(void *)eng) || sc3_ple_floats(&ple, (const uint8_t *)(const void *)eng, v) : sc3_ple_gather(&ple, rows, eng))) { printf("engram rows for token %u unreadable\n", tok); return -1; }
    if (g_fast && emb_get(raw, tok)) { printf("embedding row %u unreadable\n", tok); return -1; }
have:
    emb_conv(raw, res, 2048); for (int s = 1; s < 4; s++) memcpy(res + s * 2048, res, 8192);
    return 0;
}
static int tokens_in(const uint32_t *tok, uint32_t n, uint32_t pos, int head) { /* n = 1, or 2: at pos and pos + 1. 0; -1 engine failure */
    const double g0 = us(); struct sc3_rsp r; uint8_t *b = S.b[3]; float *res = (float *)(b + SC3_HC_RES_OFF(H)), *res2 = (float *)(b + SC3_HC_TOK_OFF(H));
    late_may = n == 1u; const int rows_rc = rows_in(tok[0], pos, res, (float *)(b + SC3_PLE_IN_OFF(H)), 0); late_may = 0; if (rows_rc || (n == 2u && rows_in(tok[1], pos + 1u, res2, (float *)(b + SC3_PLE_IN2_OFF(H)), 0))) return -1;
    watch_set(); const double g1 = us(); const int on = n == 1u && early_on(); sh->keep = on ? n_go + 1u : 0u;
    if (on) { sh->n = 1u; sh->pos = pos; sh->head = (uint32_t)head; early_k = SC3_EARLY_PASS | early_tag(0, n_go + 1u); } /* before the request: the next session may send its own while this one is at work */
    if (packet_fast(SC3_OP_QWEN4_CHAIN, 0, pos, (uint32_t)NL, n, &r)) { printf("layers %d-%d: position %u status %d aux %u layer %u\n", g_lo[0], g_hi[0], pos, r.status, r.aux, r.argmax); return -1; }
    const double g2 = us(), q1 = last_host - last_dsp, q0 = last_dsp; prof_row(0, pos);
    if (picks_token(pos)) return -1;
    if (!on) memcpy(sh->res[0], res, sizeof sh->res[0]);
    if (n == 2u) memcpy(sh->res[1], res2, sizeof sh->res[1]);
    sh->n = n; sh->pos = pos; sh->head = (uint32_t)head; t_dsp += q0; /* not last_dsp: recording picks sends a request of its own */ say(&sh->go[1], ++n_go);
    static struct he_est wait[2]; if (await_soon(&sh->go[0], n_go, &wait[n == 2u])) { printf("another session stopped\n"); return -1; }
    if (sh->status) { printf("layers %d-%d: position %u status %d aux %u layer %u\n", g_lo[sh->failed], g_hi[sh->failed], pos, sh->status, sh->aux, sh->layer); return -1; }
    double d = 0, h = 0; for (int k = 1; k < NS; k++) { d += sh->dsp[k]; h += sh->host[k]; }
    if (n_gap < KV_CAP) { gap[0][n_gap] = g1 - g0; gap[1][n_gap] = q1; gap[2][n_gap] = h - d; gap[3][n_gap++] = us() - g2 - h; }
    if (n == 1u) { early_note(on, 1u, us() - g0); step_from = g0; step_note(1u, us() - g0, d + q0, g1 - g0); }
    t_dsp += d; if (g_times) { const double v[2] = { d + q0, us() - g0 }; if (fwrite(v, 8, 2, g_times) != 2) { printf("times: disk full\n"); return -1; } }
    return 0;
}

#ifdef SC3_PP_BATCH
static double t_batch, d_batch; static uint32_t n_batch, k_batch;
static uint32_t batch_cut(uint32_t left) { const uint32_t m = left & (g_pf() & PF_ODD && !g_even ? ~0u : ~1u); const uint32_t most = sh->cut ? sh->cut : g_batch; return m > most ? most : m; } /* so many of the next tokens in one batch */
static int g_tail_try; /* the draft at work is the end of a prompt (hx_tail), which can be read in the usual way instead */
static int batch_in(const uint32_t *tok, uint32_t m, uint32_t pos) { /* m tokens at pos, no scores. 0; -1 engine failure; 2 odd size, or the end of a prompt as a draft, refused before anything changed: ask batch_cut again */
    static int keep = -1; if (keep < 0) { const char *e = getenv("QUASAR_TAP_ALL"); keep = e && *e == '1'; }
    g_skip = !keep && g_end >= 2048u && pos + m <= g_end - 2048u ? SC3_PP_NO_TAP : 0u; sh->skip = g_skip;
    const double g0 = us(); struct sc3_rsp r; float *res = (float *)(S.b[3] + SC3_PP_RES_OFF(H, g_batch)), *eng = (float *)(S.b[3] + SC3_PP_ENG_OFF(H, g_batch)); const int as_is = (H->ma_flags & SC3_MA_FLAG_PP_BF16) != 0; const size_t row = SC3_PP_ENG_B(H->ma_flags) / 4u;
    late_n = 0u; late_on = 0; if (m < 9u) {
        if (draft_of()) rows_early = rows_mode(); /* a test's drafts */
        if ((g_bs && g_bs->draft) || draft_of()) { late_on = rows_early == 3 && late_checks && g_fast; late_asis = as_is;
            if (late_on) { if (!late_tag) atomic_store((_Atomic uint32_t *)(void *)(S.b[3] + SC3_ROWS_OFF(H)), 0u); late_tag = late_tag % 0x7FFFFFFEu + 1u; for (uint32_t t = 0; t < m; t++) (void)posix_fadvise(emb_fd, (off_t)(emb_at + tok[t] * emb_row), (off_t)emb_row, POSIX_FADV_WILLNEED); }
            else if (rows_early >= 2) { int32_t w[3] = { win[0], win[1], win[2] }; for (uint32_t t = 0; t < m; t++) { w[2] = w[1]; w[1] = w[0]; w[0] = (int32_t)tok[t]; rows_ask(w); } } } } /* the reads of all tokens in flight at once, not token by token */
    for (uint32_t t = 0; t < m; t++) if (rows_in(tok[t], pos + t, res + (size_t)t * 8192u, eng + (size_t)t * row, as_is)) { late_on = 0; late_n = 0u; return -1; }
    late_on = 0;
    if (m < 9u && g_bs && g_bs->draft) { if (late_n) step_on |= TURN_LATE; const int e = late_n ? 3 : rows_early == 3 ? 2 : rows_early; rows_us[e][m] += us() - g0; rows_n[e][m]++; }
    if (m <= 8u) watch_set();
#ifdef SC3_PP_DRAFT
    { static int k = -1, own; if (k < 0) { const char *e = getenv("QUASAR_CALM"); own = e != NULL; k = e ? atoi(e) : 1; } static uint32_t nth; sh->calm = m <= 8u ? turn(TURN_CALM, own || calm_knows ? k : 0) /* on since 2026-12-28 (NPU: -0.11 +- 0.04 ms a check, the same bytes), once the engine has said that it knows it; QUASAR_CALM: at once */ : k > 1 && ((nth++ + 1u) & 2u); if (m > 8u && sh->calm) step_on |= TURN_CALM; }
    { static int k = -1, own; if (k < 0) { const char *e = getenv("QUASAR_IQ3S"); own = e != NULL; k = e ? atoi(e) : 1; } sh->iq3s = m <= 8u ? turn(TURN_IQ3, own || iq3s_knows ? k : 0) : 0; } /* on since 2026-12-29 (NPU: -0.21 +- 0.10 ms a check, the same texts), once the engine has said that it knows it; QUASAR_IQ3S: at once */
    { static int k = -1, own; if (k < 0) { const char *e = getenv("QUASAR_ATT_CLEAN"); own = e != NULL; k = e ? atoi(e) : far_ok; } sh->att_clean = m <= 8u ? turn(TURN_ATT, own || att_knows ? k : 0) : 0; } /* on since 2026-12-29 on v81 (NPU: -0.74 +- 0.12 ms a check, the same bytes), once the engine has said that it knows it; not measured on other chips; QUASAR_ATT_CLEAN=1: at once */
    sh->no_table = m <= 8u && !turn(TURN_TABLE, 1);
    const int on = m <= 8u && !g_bres && (draft_of() || (g_bs && g_bs->draft)) && early_knows && !g_tail_try && NS == 2 && early_on(); /* only two sessions: with more it has never run, and the tag of a check has room for four. Only once the engine has said that it knows the bits: another one would refuse the batch. Not for the end of a prompt, which may be refused */
#else
    const int on = 0;
#endif
    sh->keep = on ? n_go + 1u : 0u; if (on) { sh->n = m; sh->pos = pos; sh->head = 2; early_k = SC3_EARLY_PASS | early_tag(1, n_go + 1u); }
    const double g1 = us(); if (packet_batch(pos, m, &r)) { if (r.status == SC3_ST_BAD_ARG && m & 1u && !g_even && !draft_of() && !(g_bs && g_bs->draft)) { g_even = 1; printf("the engine library takes only even batches\n"); return 2; }
        if (r.status == SC3_ST_BAD_ARG && g_tail_try) { printf("the engine library does not take the end of a prompt in one step\n"); return 2; }
        printf("layers %d-%d: batch of %u at %u status %d aux %u layer %u\n", g_lo[0], g_hi[0], m, pos, r.status, r.aux, r.argmax); return -1; }
    const double q0 = last_dsp; prof_row(0, pos); if (g_bres) memcpy(g_bres, res, (size_t)m * 32768u); sh->n = m; sh->pos = pos; sh->head = 2; say(&sh->go[1], ++n_go);
    if (m <= 8u ? await_check(&sh->go[0], n_go, m) : await(&sh->go[0], n_go)) { printf("another session stopped\n"); return -1; }
    if (sh->status) { printf("layers %d-%d: batch at %u status %d aux %u layer %u\n", g_lo[sh->failed], g_hi[sh->failed], pos, sh->status, sh->aux, sh->layer); return -1; }
    double d = q0; for (int k = 1; k < NS; k++) d += sh->dsp[k]; const double all = us() - g0; if (m <= 8u) { early_note(on, m, all); step_from = g0; step_note(m, all, d, g1 - g0); } else if (m == g_batch) step_note(9u, all, d, g1 - g0); t_dsp += d; t_batch += all; d_batch += d; n_batch += m; k_batch++;
    if (m > 8u) printf("BATCH at %u: %u tokens in %.1f ms (%.1f tokens/s), %.1f ms on the DSP, %.1f ms for the rows\n", pos, m, all / 1e3, 1e6 * m / all, d / 1e3, (g1 - g0) / 1e3);
    return 0;
}
#endif

#define HE_DRAFT_LOOP
#include "he_draft.h"

/* As few DSP sessions as hold the model, with equal numbers of layers; want: just that many. 0: they do not hold it. top, near: what the fullest one needs in all and in ordinary memory */
static int split(int want, uint64_t hb, const uint64_t *lb, const uint64_t *nb, const uint64_t *sb, uint64_t *top, uint64_t *near) {
    for (int n = want ? want : 2;; n++) {
        int most = 0; *top = *near = 0;
        for (int k = 0; k < n; k++) {
            g_lo[k] = N_LAYER * k / n; g_hi[k] = N_LAYER * (k + 1) / n - 1;
            uint64_t z = k == n - 1 ? hb : 0, y = z + g_ctx * 256ull + BATCH_AREA;
            for (int b = g_lo[k]; b <= g_hi[k]; b++) { z += lb[b] + sb[b]; y += far_ok ? nb[b] : lb[b] + sb[b] + 4194304u; } /* before v81 the experts lie in ordinary memory, too; 4 MB: rounding of the areas */
            if (z > *top) *top = z;
            if (y > *near) *near = y;
            if (g_hi[k] - g_lo[k] + 1 > most) most = g_hi[k] - g_lo[k] + 1;
        }
        if (*top + (1ull << 30) <= 15569256448ull && *near <= NEAR_MAX && most <= QL_MAX) return n; /* 14.5 GiB per session, 1 GiB of it for work areas */
        if (want || n == MAX_S) return 0;
    }
}
/* ---- memory a model needs ---- */
static struct { uint64_t hb, lb[N_LAYER], nb[N_LAYER], sb[N_LAYER], x[N_LAYER][4]; uint8_t nx[N_LAYER]; } sz; /* the output layer; per layer: weights, ordinary memory with its state, the state alone, the tensors of experts */
static struct hp_model hpm;
static uint64_t mats_behind(void) { /* bytes of the matrices that every token reads, of the sessions behind this one, in whole 2 MB: they load later */
    uint64_t all = 0; for (int k = g_me + 1; k < NS; k++) { uint64_t z = k == NS - 1 ? sz.hb : 0; for (int b = g_lo[k]; b <= g_hi[k]; b++) z += sz.nb[b] - sz.sb[b]; all += (z / (2ull << 20) + 2u) * (2ull << 20); }
    static const char *const with_head[] = { "QUASAR_TWO_STAGE", "QUASAR_DFLASH" }; for (int i = 0; i < 2 && g_me < NS - 1; i++) { struct stat st; const char *f = getenv(with_head[i]); if (f && *f && !stat(f, &st)) all += ((uint64_t)st.st_size / (2ull << 20) + 2u) * (2ull << 20); } /* both lie in the last session */
    return all;
}
static int sizes(const char *model, int compact) { /* every tensor is checked and the memory added up before anything touches the DSP */
    static struct sc3_ql_ent q[1024]; char e[600]; if (sc3_ql_open(model, compact, e, sizeof e)) return refuse("--model: %s", e);
    const int hn = sc3_ql_list(-1, -1, q, 1024, e, sizeof e); if (hn < 0) return refuse("--model: %s", e); if (hn != 4) return refuse("--model: %d tensors in the output layer, expected 4", hn);
    memset(&sz, 0, sizeof sz); hpm = (struct hp_model){ .engram = -1 }; for (int i = 0; i < hn; i++) sz.hb += q[i].n * q[i].bytes;
    for (int b = 0; b < N_LAYER; b++) {
        const int k = sc3_ql_list(b, b, q, 1024, e, sizeof e); if (k < 0) return refuse("--model: %s", e); if (!k) return refuse("--model: layer %d is missing", b); int fa = 0;
        for (int i = 0; i < k; i++) { const uint64_t z = q[i].n * q[i].bytes; sz.lb[b] += z; if (q[i].n == 1) sz.nb[b] += z; else { if (sz.nx[b] == 4) return refuse("--model: layer %d has more tensors of experts than expected", b); sz.x[b][sz.nx[b]++] = (z + 127u) & ~127ull; if (z > hpm.big) hpm.big = z; } fa |= strstr(q[i].name, ".attn_q.weight") != NULL; if (strstr(q[i].name, ".ple_key.weight")) hpm.engram = b; }
        sz.sb[b] = fa ? CTX_BYTES(g_ctx) : GDN_BYTES; sz.nb[b] += sz.sb[b]; hpm.attention += fa; hpm.w[b] = sz.lb[b]; hpm.s[b] = sz.sb[b]; }
    hpm.head = sz.hb;
#ifdef HE_DRAFT
    if (df2_tail) { struct stat st; const char *f = getenv("QUASAR_DFLASH"); if (f && !stat(f, &st)) hpm.head += (uint64_t)st.st_size + HP_UNIT; } /* the drafter lies in the last session, beside the output layer */
#endif
    if (hpm.big >= HP_AREA / 2u) return g_tight ? refuse("--model: a tensor of experts takes %.0f MB, too much for an area", (double)hpm.big / 1e6) : 0;
    return 0;
}
static uint64_t mem_line(const char *what) { /* tests: QUASAR_GEN_TEST_FREE, bytes, stands in for what is available */
    const char *e = *what == 'M' && what[3] == 'A' ? getenv("QUASAR_GEN_TEST_FREE") : NULL; if (e) return strtoull(e, NULL, 10);
    FILE *m = fopen("/proc/meminfo", "r"); char l[128]; uint64_t v = 0; const size_t k = strlen(what); while (m && fgets(l, sizeof l, m)) if (!strncmp(l, what, k)) v = strtoull(l + k, NULL, 10) << 10; if (m) fclose(m); return v; }
/* the same for sessions that reach only 4 GB each (g_tight), by he_plan.h. voc: tokens of the vocabulary; most: tokens a prompt can have; marks: copies that let conversations go back */
static struct { uint32_t voc, most; uint64_t marks; int sessions; } ask;
static int few_links(int n) { return refuse("%d connections to the NPU needed, but only %d safe ones are free: this device's kernel gives the next one no memory protection, and using it stops the whole device. What helps: ending other programs that use the NPU (on Armada: sudo systemctl stop vela-npu, the FSR 4 upscaler), or a smaller file of this model", n, g_links); }
static int g_links_miss; /* how many parts it would take if connections were too few */
/* v79: how much a session may hold is no fixed number, but what finds a place: the plan lays its areas out as the kernel will (sc3_quasar_areas.h). near_cap: bytes a session may plan now */
#define PLACES (g_near_dsp == 79 && g_tight && !getenv("QUASAR_NEAR_MAX"))
#define NEAR_TOP 3750000000ull
static uint64_t near_cap;
static int session_lies(int k, int n, uint32_t *left) {
    uint64_t z[3 * N_LAYER + 1], o[3 * N_LAYER + 1], a[QA_MOST], one = 131072ull * (uint64_t)(g_hi[k] - g_lo[k] + 2) + g_ctx * 256ull, st = 1u << 20, sa[8]; uint8_t w[3 * N_LAYER + 1]; int c = 0, ns = 0; struct stat f; const char *e;
    for (int b = g_lo[k]; b <= g_hi[k]; b++) { for (int i = 0; i < sz.nx[b] && c < 3 * N_LAYER; i++) z[c++] = sz.x[b][i]; one += sz.nb[b] - sz.sb[b]; if (st > 1u << 20 && st + sz.sb[b] > QA_STATE && ns < 8) { sa[ns++] = st; st = 1u << 20; } st += sz.sb[b]; }
    int m = qa_pack(z, c, HP_AREA, 24, w, o, a); if (m < 0) return 0;
    for (int i = 0; i < m; i++) a[i] = (a[i] + HP_UNIT - 1u) / HP_UNIT * HP_UNIT;
    if (k == n - 1) { one += sz.hb; if (df2_tail && (e = getenv("QUASAR_DFLASH")) && !stat(e, &f)) a[m++] = (uint64_t)f.st_size + HP_UNIT; if ((e = getenv("QUASAR_TWO_STAGE")) && *e && !stat(e, &f)) a[m++] = (uint64_t)f.st_size + HP_UNIT; }
    a[m++] = one; a[m++] = st; while (ns) a[m++] = sa[--ns]; a[m++] = 1u << 20; a[m++] = s_bytes(ask.voc) + BATCH_AREA; return qa_fits(a, m, QA_KEEP, left); }
static int all_lie(int n) { for (int k = 0; k < n; k++) if (!session_lies(k, n, NULL)) return 0; return 1; }
static int tight_split(uint64_t *full) {
    int n = 0; for (near_cap = PLACES ? NEAR_TOP : NEAR_MAX;; near_cap -= 50000000ull) { n = hp_split(&hpm, ask.sessions, g_ctx * 256ull, BATCH_AREA + df2_tail, near_cap, QL_MAX, g_lo, g_hi, full); if (!PLACES || !n || all_lie(n)) break; }
    if (n <= g_links) return n; g_links_miss = n; return 0; }
static struct hp_need tight_need(int n) {
    uint32_t w = (g_one_ahead ? 1u : 2u) * g_batch; if (w < PRE_WIN) w = PRE_WIN; if (w > ask.most) w = ask.most;
    struct hp_need q = hp_need(&hpm, n, g_lo, g_hi, g_ctx * 256ull, s_bytes(ask.voc), BATCH_AREA, g_shares, g_batch * 32768ull, ask.marks, w * (pre_eng_bytes() + emb_row)); /* pp_cap is still 0: without the batch */
    /* The small matrix of the output layer (QUASAR_TWO_STAGE) lies in the last session, in the gap that the output layer leaves in its 1 GiB of addresses: 3.40 GB in all start there (AYN Odin 3, 2026-12-27). So it counts here and not in tight_split; where it does not fit, the session does without */
    { const char *e = getenv("QUASAR_TWO_STAGE"); struct stat st; if (e && *e && !stat(e, &st)) { q.weights += (uint64_t)st.st_size + HP_UNIT; q.all += (uint64_t)st.st_size + HP_UNIT; } }
    return q;
}
static void tight_text(char *t, size_t n, const struct hp_need *q) {
    snprintf(t, n, "weights %.2f, context %.2f, work areas %.2f, prompt batches %.2f, return points %.2f, rows read ahead %.2f, programs %.2f, to spare %.2f", (double)q->weights / 1e9, (double)q->state / 1e9, (double)q->work / 1e9, (double)q->batch / 1e9, (double)q->marks / 1e9, (double)q->rows / 1e9, (double)q->programs / 1e9, (double)q->spare / 1e9);
}
#ifdef SC3_PP_BATCH
static const uint32_t batch_sizes[] = { 8192, 6144, 4096, 3072, 2048, 1536, 1024, 768, 512, 448, 384, 320, 256, 192, 128, 96, 64 };
static int batch_fits(uint32_t ctx, uint32_t batch, uint64_t avail) { /* with the weights as they were counted last */
    const uint32_t c0 = g_ctx, n0 = g_batch; const struct hp_model m0 = hpm; uint64_t full; g_ctx = ctx; g_batch = batch;
    for (int b = 0; b < N_LAYER; b++) if (hpm.s[b] == CTX_BYTES(c0)) hpm.s[b] = CTX_BYTES(ctx);
    const int n = tight_split(&full), ok = n && tight_need(n).all <= avail; g_ctx = c0; g_batch = n0; hpm = m0; return ok; }
/* The batch asked for, or every one if none was, does not fit: no start, but what would */
static int batch_refuse(uint64_t avail) {
    const uint32_t want = g_batch_given ? g_batch : BATCH_LEAST; uint32_t b = 0, c = 0; char why[160], a[80] = "", d[120] = ""; uint64_t full = 0; const int links = !tight_split(&full) && g_links_miss, miss = g_links_miss;
    for (size_t i = 0; i < sizeof batch_sizes / sizeof *batch_sizes && !b; i++) if (batch_sizes[i] < g_batch && batch_fits(g_ctx, batch_sizes[i], avail)) b = batch_sizes[i];
    for (uint32_t x = (g_ctx - 1u) / 1024u * 1024u; x >= 1024u && !c; x -= 1024u) if (batch_fits(x, want, avail)) c = x;
    if (links) snprintf(why, sizeof why, "it takes %d connections to the NPU, and only %d safe ones are free", miss, g_links); else snprintf(why, sizeof why, "there is too little free memory (%.1f GB can be had)", (double)avail / 1e9);
    if (b) snprintf(a, sizeof a, " a batch of %u (-b %u);", b, b);
    if (c) snprintf(d, sizeof d, " a context of %u (-c %u) with batches of %u;", c, c, want);
    if (g_batch_given) return refuse("prompt batches of %u tokens do not fit beside a context of %u: %s. What fits:%s%s%s%s", g_batch, g_ctx, why, a, d, a[0] || d[0] ? "" : " nothing with this model;", links ? " or end other programs that use the NPU (on Armada: sudo systemctl stop vela-npu, the FSR 4 upscaler)" : " or close other programs");
    return refuse("no prompt batch fits beside a context of %u: %s. What fits:%s%s -b 0 reads the prompt one token at a time, which is very slow", g_ctx, why, d, d[0] ? "" : " nothing with this model;");
}
#endif
/* v79 with the smallest kernels: experts in IQ2_S need more arithmetic than the memory needs time to bring them, with the larger kernel it is the other way round. As many as fit get it, one after the other, always in the session with
 * the most room: 0.04 ms a token each on the 8 Elite (2026-12-27: 12 of them, 0.30 GB, 2.28 -> 1.80 ms). avail: as for tight_pick. QUASAR_FAST_S=n: at most n of them, 0: none; The kernel is 769, 8 bytes more per 256 weights than the smallest; QUASAR_S_90=0: 745, 24 more, so fewer of them fit (0.7 ms a token slower, 2026-12-27). Prompts, too: each saves 0.36 us a token in batches of 4,096, 1.2 in one of 1,155 (0 to 14 of them in 15 starts, 2026-12-28). Beside the experts' even shares: 14 of them, 0.35 GB, 41.70 -> 41.45 ms a token, reading 1,509 tokens 0.01 s slower (four pairs). Other NPUs: only if asked for, not measured */
/* v79: so much less than planned is really used, mostly: 0.36 to 0.55 GB in 21 of 22 starts, 0.27 in one (8 Elite, 32,768 tokens of context, batches of 4,096 and one of 128, 2026-12-28). Counts for the usual reserve only, not for the least a start needs */
#define PLAN_OVER (g_near_dsp == 79 ? 300000000ull : 0ull)
#define MIX_KEEP (g_headroom < 0 ? 1000000000ull + HP_PAGES - HP_SPARE - PLAN_OVER : 300000000ull)  /* memory that this leaves alone: the usual 1 GB if --ram-headroom was not given, of which the plan's HP_SPARE already holds a part; else beside what the plan keeps */
#define MIX_MORE 30000000ull   /* a session may grow so much beyond NEAR_MAX */
static int mix_n; static uint64_t mix_bytes;
static int tight_mix(const char *model, uint64_t avail) {
    const char *e = getenv("QUASAR_FAST_S"); const int most = e && *e ? atoi(e) : g_near_dsp == 79 ? 3 * N_LAYER : 0; if (most <= 0) { mix_n = 0; return 0; } uint8_t left[N_LAYER], took[N_LAYER]; uint64_t more[N_LAYER], room[MAX_S]; mix_n = 0; mix_bytes = 0; memset(took, 0, sizeof took);
    const uint64_t all = tight_need(NS).all; uint64_t spare = avail > all + MIX_KEEP ? avail - all - MIX_KEEP : 0;
    for (int b = 0; b < N_LAYER; b++) left[b] = (uint8_t)sc3_ql_small_s(b, more + b);
    for (int k = 0; k < NS; k++) { const uint64_t z = hp_session(&hpm, g_lo[k], g_hi[k], g_ctx * 256ull, BATCH_AREA + df2_tail) + HP_UNIT, l = near_cap + MIX_MORE; room[k] = l > z ? l - z : 0; }
    while (mix_n < most) {
        int s = -1, at = -1; for (int k = 0; k < NS; k++) { if (s >= 0 && room[k] <= room[s]) continue; for (int b = g_lo[k]; b <= g_hi[k]; b++) if (left[b] && more[b] <= room[k] && more[b] <= spare) { s = k; at = b; break; } }
        if (s < 0) break;
        const uint8_t bit = left[at] & (uint8_t)-left[at]; left[at] ^= bit; took[at] |= bit; room[s] -= more[at]; spare -= more[at]; mix_bytes += more[at]; mix_n++;
    }
    if (!mix_n) return 0;
    int lo[MAX_S], hi[MAX_S]; memcpy(lo, g_lo, sizeof lo); memcpy(hi, g_hi, sizeof hi); for (int b = 0; b < N_LAYER; b++) sc3_ql_fast_s(b, took[b]);
    if (sizes(model, 1)) return 2; /* the layers stay in the sessions they were in: room was counted for these */
    memcpy(g_lo, lo, sizeof lo); memcpy(g_hi, hi, sizeof hi); return 0;
}
/* Sessions, batch and kernels for the memory there is. Smaller batches go first, down to BATCH_LEAST; then the smallest kernels, if `may` allows them and the model has any; then batches down to 64. A batch that was asked for is taken or refused, never made smaller. 0, or refused */
static int tight_pick(const char *model, int *compact, int may, uint64_t avail) {
    const uint32_t b0 = g_batch; uint64_t w0 = hpm.head, full = 0, w1; struct hp_need q, least = { .all = ~0ull }; int tried = *compact; for (int b = 0; b < N_LAYER; b++) w0 += hpm.w[b];
    for (w1 = w0;;) {
        do { if ((NS = tight_split(&full)) && (q = tight_need(NS)).all <= avail) goto found; if (NS && q.all < least.all) least = q; } while (g_batch > BATCH_LEAST && batch_less());
        if (tried || !may) break;
        tried = 1; if (sizes(model, 1)) return 2;
        w1 = hpm.head; for (int b = 0; b < N_LAYER; b++) w1 += hpm.w[b];
        if (w1 == w0) break;
        *compact = 1; g_batch = b0; g_links_miss = 0;
    }
#ifdef SC3_PP_BATCH
    if (b0 && !g_batch_given) for (size_t i = 0; i < sizeof batch_sizes / sizeof *batch_sizes; i++) if (batch_sizes[i] < BATCH_LEAST && batch_sizes[i] < b0) { /* small ones still read a prompt many times as fast as single tokens */
        g_batch = batch_sizes[i]; if ((NS = tight_split(&full)) && (q = tight_need(NS)).all <= avail) goto found; if (NS && q.all < least.all) least = q; }
    if (b0) {
        /* connections would do, and the memory other programs can give up is only an estimate: hr_make tries, and what is then too little is refused */
        for (size_t i = 0; i < sizeof batch_sizes / sizeof *batch_sizes; i++) { const uint32_t b = batch_sizes[i]; if (g_batch_given ? i : b > BATCH_LEAST || b > b0) continue; g_batch = g_batch_given ? b0 : b;
            if (!getenv("QUASAR_GEN_TEST_FREE") && (NS = tight_split(&full)) && (q = tight_need(NS)).all + HR_KEEP < mem_line("MemTotal:")) goto found; }
        g_batch = 0; const int bare = (NS = tight_split(&full)) && tight_need(NS).all <= avail; if (NS && (q = tight_need(NS)).all < least.all) least = q;
        g_batch = b0; if (bare) return batch_refuse(avail); g_batch = 0; } /* not even without batches: said below */
#endif
    if (!b0 && (NS = tight_split(&full)) && (q = tight_need(NS)).all <= avail) goto found;
    if (NS && q.all < least.all) least = q;
    if (!b0 && NS && q.all == least.all && !getenv("QUASAR_GEN_TEST_FREE") && q.all + HR_KEEP < mem_line("MemTotal:")) goto found; /* the gain is only estimated: hr_make tries */
    if (least.all == ~0ull && g_links_miss) return few_links(g_links_miss);
    if (least.all == ~0ull) return refuse("the weights and %u tokens of context do not fit in %d DSP sessions of this NPU: one would need %.1f GB, and it reaches at most %.1f. %s", g_ctx, ask.sessions ? ask.sessions : MAX_S, (double)full / 1e9, (PLACES ? NEAR_TOP : NEAR_MAX) / 1e9, ask.sessions ? "Leave out --sessions" : "Take a smaller file of this model or a smaller --context");
    char t[300], c[80] = "", o[80] = ""; tight_text(t, sizeof t, &least); const uint64_t all = mem_line("MemTotal:"); const double miss = (double)(least.all - avail) / 1e9;
    if (!may && !*compact) snprintf(c, sizeof c, "; --compact may help"); /* with --save-state and --load-state it is not taken by itself: the file belongs to one kind of weights */
    if (least.state > 300000000ull) snprintf(o, sizeof o, "; a smaller --context than %u (it takes %.1f GB)", g_ctx, (double)least.state / 1e9);
    return refuse("not enough free memory: %.1f GB needed, %.1f GB available, %.1f GB missing (GB: %s). What helps: a smaller file of this model%s%s%s", (double)least.all / 1e9, (double)avail / 1e9, miss, t, c, o, least.all < all ? "; closing other programs" : ". This machine does not have that much, so closing programs is not enough");
found:
    if (*compact && w1 < w0) fprintf(stderr, "[little memory: the smallest kernels, as with --compact: %.1f GB of weights instead of %.1f, and slower]\n", (double)w1 / 1e9, (double)w0 / 1e9);
    if (*compact) { for (;;) { if (tight_mix(model, avail)) return 2; if (!mix_n || !PLACES || all_lie(NS)) break; /* larger tensors lie less close: fewer of them */ near_cap -= 50000000ull; sc3_ql_fast_s(-1, 0); int lo[MAX_S], hi[MAX_S]; memcpy(lo, g_lo, sizeof lo); memcpy(hi, g_hi, sizeof hi); if (sizes(model, 1)) return 2; memcpy(g_lo, lo, sizeof lo); memcpy(g_hi, hi, sizeof hi); }
        if (mix_n) fprintf(stderr, "[%d tensors of experts with the faster kernel all the same: %.2f GB more; by the plan %.2f of %.2f GB stay free]\n", mix_n, (double)mix_bytes / 1e9, ((double)avail - (double)tight_need(NS).all + (double)(HP_SPARE - HP_PAGES + PLAN_OVER)) / 1e9, (double)avail / 1e9); }
    return 0;
}
static int tight_plan(const char *model, int compact) { /* --plan */
    static const uint32_t size[] = { 0, 2048, 4096, 8192 }; char w[120], t[300] = ""; uint64_t full, w0 = 0, w1;
    for (int c = compact; c < 2; c++) {
        if (c > compact) { if (sizes(model, 1)) return 2; }
        w1 = hpm.head; for (int b = 0; b < N_LAYER; b++) w1 += hpm.w[b];
        if (c > compact && w1 == w0) break; /* no smaller kernels for this file */
        w0 = w1; printf("context %u tokens, %s kernels, %.2f GB of weights\n%8s %9s %10s   %s\n", g_ctx, c ? "the smallest" : "the fastest", (double)w1 / 1e9, "batch", "sessions", "memory", "splitting costs, about");
        for (size_t i = 0; i < sizeof size / sizeof *size; i++) {
            if (i ? !batch_try(size[i]) : (g_batch = 0)) continue;
            const int n = tight_split(&full); if (!n) { printf("%8u %9s\n", size[i], "too many"); continue; }
            const struct hp_need q = tight_need(n); if (size[i] == 4096u) tight_text(t, sizeof t, &q);
            split_text(w, sizeof w, n, size[i]); if (i) printf("%8u", size[i]); else printf("%8s", "none"); printf(" %9d %7.1f GB   %s\n", n, (double)q.all / 1e9, w);
            if (size[i] == 4096u) { printf("%8s layers", ""); for (int k = 0; k < n; k++) printf(" %d-%d", g_lo[k], g_hi[k]); printf(", the fullest session %.2f GB\n", (double)full / 1e9); } }
        if (t[0]) printf("at 4096, GB: %s\n", t);
    }
    printf("Each session of this NPU reaches only 4 GB. %.1f GB are available now. If they are too few, smaller batches are taken first, then the smallest\nkernels, if the file has any. Every session costs time; measured only on a Snapdragon X2 Elite.\n", (double)mem_line("MemAvailable:") / 1e9);
    return fflush(stdout) ? 1 : 0;
}
#ifdef HEXED_ENGINE
#include "he_serve.h"
#endif
/* ---- files ---- */
/* A pack must hold exactly the model's tensors of its layers, by name, format and shape, and its weights must be complete. */
static int check_pack(const sc3_gguf_t *g, const char *dir, int lo, int hi, const char *flag, uint64_t *bytes) {
    char p[PATH_MAX], ln[400]; if (snprintf(p, sizeof p, "%s/manifest.tsv", dir) >= PATH_MAX) return refuse("%s: path too long", flag); FILE *f = fopen(p, "r"); if (!f) return refuse("%s: cannot open %s", flag, p);
    int bad = 0; unsigned seen = 0, want = 0; uint64_t end = 0; if (!fgets(ln, sizeof ln, f)) bad = refuse("%s: empty list in %s", flag, p);
    while (!bad && fgets(ln, sizeof ln, f)) { char n[80], fmt[32], lay[32]; unsigned long long v[5]; int b = -1; if (sscanf(ln, "%79s %31s %31s %llu %llu %llu %llu %llu", n, fmt, lay, v, v+1, v+2, v+3, v+4) != 8) { bad = refuse("%s: damaged list in %s", flag, p); break; }
        const sc3_tensor_t *t = NULL; for (uint64_t i = 0; i < g->n_tensors; i++) if (!strcmp(g->tensors[i].name, n)) t = g->tensors + i;
        if (sscanf(n, "blk.%d.", &b) != 1) b = -1;
        if (!t || (lo < 0 ? b != -1 : b < lo || b > hi)) { bad = refuse("%s: %s holds %s, which does not belong there", flag, dir, n); break; }
        if (strcasecmp(ggml_type_name((enum ggml_type)t->type_id), fmt) || t->elems != v[0] * v[1] * v[2]) { bad = refuse("%s: %s was packed from another file (%s is %s there, %s in the model)", flag, dir, n, fmt, ggml_type_name((enum ggml_type)t->type_id)); break; }
        const uint64_t e = v[3] + v[2] * v[4]; if (e > end) end = e; seen++; }
    fclose(f); if (bad) return bad;
    if (lo >= 0) for (int b = lo; b <= hi; b++) { char s[48]; const int k = snprintf(s, sizeof s, "blk.%d.", b); for (uint64_t i = 0; i < g->n_tensors; i++) want += !strncmp(g->tensors[i].name, s, (size_t)k); } else want = 4;
    if (seen != want) return refuse("%s: %s holds %u tensors, the model has %u there", flag, dir, seen, want);
    struct stat st; if (snprintf(p, sizeof p, "%s/weights.bin", dir) >= PATH_MAX || stat(p, &st) || (uint64_t)st.st_size < end) return refuse("%s: %s/weights.bin is missing or cut short", flag, dir); *bytes += (uint64_t)st.st_size; return 0;
}

/* ---- prompt ---- */
static int add_text(const char *t, size_t n, int markers) {
    const int32_t k = he_vocab_encode(he.v, t, n, markers, g_ids + g_nids, (int32_t)(KV_CAP - g_nids)); if (k < 0) return refuse("the prompt is too long: at least %u tokens, and this engine holds %u including the answer", g_nids + (uint32_t)-k, KV_CAP);
    g_nids += (uint32_t)k; return 0;
}
static char *read_all(const char *path, size_t *n) {
    FILE *f = strcmp(path, "-") ? fopen(path, "rb") : stdin; char *b = NULL; size_t cap = 0; *n = 0; if (!f) return NULL;
    do { if (*n + 65536 > cap) { cap = *n + 65536 + cap; char *c = realloc(b, cap); if (!c) { free(b); return NULL; } b = c; } const size_t k = fread(b + *n, 1, 65536, f); *n += k; if (!k) break; } while (*n < (16u << 20));
    const int bad = ferror(f); if (f != stdin) fclose(f); if (bad) { free(b); return NULL; } return b;
}
static void help(void) {
    printf("quasar_gen - run Qwen4 Quasar on the Hexagon DSP\n\n"
      "  quasar_gen --model M --table T  (--prompt TEXT | --prompt-file F | --prompt-ids 1,2,3) [options]\n\n"
      "Files:\n  --model M          the model GGUF (vocabulary and embedding rows)\n  --table T          GGUF with the engram table; its settings must equal the model's\n"
      "  --compact          the smallest kernels instead of the fastest: less memory, slower\n  --ram-headroom GB  memory that has to stay free beside the model; idle memory of other programs goes to zram and swap for it\n                     (default: 1, or what they can give up)\n  --load-threads N   processor threads that pack the weights while loading (default: all available)\n"
      "  --start-trace F    write into F, a file on the disk, what is about to happen before every step of the start\n  --start-pause S    S seconds in every session between loading and the first use of the NPU; --start-rest S: S seconds\n                     after a session has started, before the next one loads\n  --load-rate MB     read at most so many MB a second while loading; --touch-rate MB: take new memory at most that fast\n"
      "  --ssd-awake S      keep the SSD out of its sleep states during a request and S seconds after the last one (default 10); always: as long as\n"
      "                     the model is loaded; off: leave the SSD alone. Needs the helper in cli/ssd-awake; without it the SSD sleeps as usual\n"
      "  --cache-type-k T   how the attention's cached keys are stored: q8_0 (as without it), q5_0 or q4_0. Smaller ones save\n                     memory and are less exact\n  --cache-type-v T   the same for the cached values\n"
      "  --power-mode P     clock and voltage of the DSP: " SC3_POWER_HELP ".\n                     Lower ones are slower and save power. Without it " SC3_POWER_ENV " counts\n  --load-power-mode P  the same until the model is loaded; without it --power-mode counts there, too\n"
      "  --sessions N       spread the layers over N DSP sessions, 2 to 10 (default: as few as weights and context fit in)\n"
      "  --npu              the NPU of this machine and the library for it, then exit\n  --pack DIR         weights packed beforehand with sc3_quasar: DIR/b0-19, DIR/b20-39 and DIR/head; loads faster, needs the disk space\n  --engine SO        DSP library (default: libsc3session-v81.so next to this program)\n\n"
      "Prompt:\n  --prompt TEXT      continue this text; markers such as <|im_end|> are recognised\n  --prompt-file F    the same from a file, or - for standard input\n  --prompt-ids CSV   token ids instead of text\n"
      "  --chat             treat the prompt as a question to the assistant, using the model's chat template\n  --chat-template F  use the Jinja chat template in F instead (implies --chat)\n  --messages F       a whole conversation: JSON list of {\"role\", \"content\"} (implies --chat)\n"
      "  --system TEXT      system message\n  --effort E         how much to reason first; the model's own template takes xhigh, high (default), low or off\n  --template-vars J  extra template variables as JSON, such as '{\"enable_thinking\": false}'\n  --show-prompt      print the finished prompt on stderr\n\n"
      "Generation:\n  --context N        tokens that prompt and answer may hold together, up to the model's own limit (default %u); each takes about 15 KB\n  --gen-tokens N     most tokens to produce (default 256)\n  --temp T           0 always takes the likeliest token (default); above 0 samples\n  --top-p P          sample only from the likeliest tokens holding this share (needs --temp above 0)\n"
      "  --seed N           repeatable sampling; without it a random seed is used and printed\n  --ignore-eos       keep going after the end of text\n\n"
      "Output:\n  --show-special     print control tokens too\n  --show-ids         list prompt and generated token ids on stderr\n  --tokenize         print the prompt's token ids and exit; the DSP is not used\n  --plan             print DSP sessions, memory and the cost of splitting for this model and --context, and exit; the DSP is not used\n"
      "  --scores F         no generation: write the scores after every prompt token to F\n  --save-state F     write the state after the prompt, all but its last token, to F (about 15 KB a token, readable text)\n  --load-state F     go on from such a file instead of reading that part of the prompt again; same model, table and engine\n  --profile F        write per-operation timings and counters to F\n  --log F            write the engine's log to F (further sessions: F.2, F.3 and so on)\n  --quiet            no summary\n\n"
      "Exit codes: 0 done, 1 engine failure, 2 refused, 4 unclean DSP shutdown, 130 interrupted.\n", CTX_DEFAULT);
}
static int number(const char *s, double lo, double hi, double *v) { char *e; errno = 0; *v = strtod(s, &e); return *s && !*e && !errno && *v >= lo && *v <= hi ? 0 : -1; }
static int finish(int rc) { /* both sessions down, logs on failure */
    if (sh) { atomic_store(&sh->stop, 1); for (int k = 1; k < NS; k++) say(&sh->go[k], atomic_load(&sh->go[k]) ^ 0x80000000u); } /* a changed value ends every wait */
    for (int k = 1; k < NS; k++) { int st = 0; if (g_kid[k] <= 0 || waitpid(g_kid[k], &st, 0) != g_kid[k] || !WIFEXITED(st) || WEXITSTATUS(st)) he.clean = 0; g_kid[k] = 0; }
    fflush(stdout); if (rc == 1 || !he.clean) { char who[40]; if (!he.clean) fprintf(stderr, "quasar_gen: a DSP session did not shut down cleanly\n"); for (int k = 0; k < NS; k++) { snprintf(who, sizeof who, "layers %d-%d", g_lo[k], g_hi[k]); tail_of(k ? g_slog[k] : he.log, who); } }
    return rc ? rc : he.clean ? 0 : 4;
}
static int g_armed; static void on_exit_(void) { /* does nothing in the other processes */ if (g_armed && getpid() == g_parent) { g_armed = 0; he.clean = 1; finish(1); } } /* the shared engine code calls exit() on a broken connection */

static int no_start(int k) { /* session k did not: its own reason if memory ran out, and then hexed does not try again */
    if (atomic_load(&sh->full)) return refuse("memory ran out while loading part %u of %d: %.2f GB available, %.2f GB needed next. Stopped before the system stands still. What helps: fewer other programs, best no desktop, or a smaller file of this model", atomic_load(&sh->full), NS, sh->full_mb[0] / 1e3, sh->full_mb[1] / 1e3);
    fprintf(stderr, "quasar_gen: %s DSP session did not start\n", k ? "another" : "the first"); return 1;
}

#ifdef SC3_PP_BATCH
/* QUASAR_ONE=FILE: code asked for ahead (SC3_ONE_CODE) against not, in one load; with QUASAR_ONE_BIT=65536 the experts' slots at 16 KB (SC3_ONE_EVEN) against not, both with code asked for ahead. The prompt goes in batches up to each place of QUASAR_ONE_AT; there the state is marked, and the next QUASAR_ONE_TOKENS tokens go in one at a time,
 * QUASAR_ONE_ROUNDS times from that same state. The bit changes from token to token, the other way round after every eight; rounds 0, 3, 4, 7 .. have one order, 1, 2, 5, 6 .. the other, so every token runs with and without it on
 * the same state. All rounds must give the same scores: compared by sums over all of a token's scores. FILE: 8 words ('ONE1', places, tokens, rounds, layers and stages of a session, 0, 0), then for each token u32 place, round,
 * position, set, u64 sum of the scores, u64 rsp.reserved[3] of both sessions, f64 us on the DSP of both, u32 ticks[2][layers][stages]. A script reads it.
 * With more than two sessions the seventh word is their number and each token has that many of the last three. */
static uint32_t one_num(const char *e, uint32_t d) { const char *v = getenv(e); return v ? (uint32_t)strtoul(v, NULL, 10) : d; }
static int one_rounds(uint32_t *pos) {
    const uint32_t N = one_num("QUASAR_ONE_TOKENS", 448u), K = one_num("QUASAR_ONE_ROUNDS", 4u), nv = VOC, W = SC3_CHAIN_STAGES * SC3_PF_LAYERS; uint32_t at[4], places = 0; const uint32_t bit = one_num("QUASAR_ONE_BIT", SC3_ONE_CODE), with = bit | SC3_ONE_CODE, without = bit == SC3_ONE_CODE ? 0u : SC3_ONE_CODE; if (bit != SC3_ONE_CODE && bit != SC3_ONE_EVEN) return refuse("QUASAR_ONE_BIT: 32768 or 65536"); const char *e = getenv("QUASAR_ONE_AT"); if (!e) e = "1920,7872";
    while (*e && places < 4u) { char *z; at[places++] = (uint32_t)strtoul(e, &z, 10); if (z == e || (*z && *z != ',')) return refuse("QUASAR_ONE_AT: places with commas"); e = *z ? z + 1 : z; }
    uint32_t need = *pos; for (uint32_t p = 0; p < places; p++) { if (at[p] < need + 4u || at[p] % 16u) return refuse("QUASAR_ONE_AT: multiples of 16, behind the tokens of the place before"); need = at[p] + N; }
    if (!g_batch || !places || !N || N % 16u || N > 1024u || K < 2u || K % 2u || need > g_nids) return refuse("QUASAR_ONE needs batches, tokens in sixteens up to 1,024, an even number of rounds and a text of %u tokens", need);
    FILE *f = fopen(getenv("QUASAR_ONE"), "wbx"); uint64_t *sum = malloc((size_t)N * 8u); const uint32_t h[8] = { 0x31454E4Fu, places, N, K, SC3_PF_LAYERS, SC3_CHAIN_STAGES, NS > 2 ? (uint32_t)NS : 0u, 0 }; int rc = !f || !sum || fwrite(h, 4, 8, f) != 8; uint32_t odd = 0;
    pre_end(); sh->want = 1u; /* the reader ahead cannot go back; all scores, not only the highest */
    for (uint32_t p = 0; !rc && p < places; p++) {
        while (!rc && !g_stop && *pos < at[p]) { uint32_t m = at[p] - *pos; if (m > g_batch) m = g_batch; if (batch_in(g_ids + *pos, m, *pos)) rc = 1; else *pos += m; }
        hs->slot = hs->mark = 0u; hs->h.tokens = at[p]; int st = rc || g_stop ? 0 : hs_run(HS_MARK); if (st) { refuse("QUASAR_ONE: the state at %u: %s", at[p], hs_why(st)); rc = 1; }
        for (uint32_t k = 0; !rc && k < K && !g_stop; k++) {
            hs->h.tokens = at[p]; if (k && (st = hs_run(HS_BACK)) != 0) { refuse("QUASAR_ONE: back to %u: %s", at[p], hs_why(st)); rc = 1; break; }
            last_three(win, g_ids, at[p]); const uint32_t turn = (k + 1u) >> 1 & 1u; uint32_t d = 0;
            for (uint32_t i = 0; !rc && i < N && !g_stop; i++) {
                const uint32_t q = at[p] + i; sh->one_set = (i ^ i >> 3 ^ turn) & 1u ? with : without; memset(sh->one_did, 0, sizeof sh->one_did); if (tokens_in(g_ids + q, 1, q, 1)) { rc = 1; break; }
                const uint64_t v = hs_sum(sh->scores, (size_t)nv * 4u, 0); if (!k) sum[i] = v; else d += sum[i] != v;
                const uint32_t a[4] = { p, k, q, sh->one_set }; int bad = fwrite(a, 4, 4, f) != 4 || fwrite(&v, 8, 1, f) != 1 || fwrite(sh->one_did, 8, (size_t)NS, f) != (size_t)NS;
                for (int j = 0; j < NS; j++) bad |= fwrite(&sh->prof_us[j][q % 1024u], 8, 1, f) != 1;
                for (int j = 0; j < NS; j++) bad |= fwrite(sh->prof[j][q % 1024u], 4, W, f) != W;
                if (bad) { refuse("QUASAR_ONE: disk full"); rc = 1; }
            }
            if (d) odd++;
            if (k && !rc && !g_stop) printf("ONE place %u round %u: %u of %u tokens with other scores than round 0\n", at[p], k, d, N);
        }
        *pos = at[p] + N;
    }
    sh->one_set = 0u; if (f && fclose(f)) rc = 1; free(sum); if (g_stop) rc = 1; if (!rc) fprintf(stderr, "[QUASAR_ONE: %u places, %u rounds of %u tokens, %u rounds differ]\n", places, K, N, odd); *pos = g_nids; return rc || odd;
}
#endif
int main(int argc, char **argv) {
    dsp_engine_other(argc, argv); /* before anything else: another program may take over */
    on_lost = lost; int have_power = 0; if (argc == 2 && !strcmp(argv[1], "--npu")) { int before; const char *const l = nl_unsafe(NL_ROOT, &before); const int r = dsp_chip_print(); if (l) { const int k = nl_taken("/proc"); printf("NPU connections: %d safe ones, %d taken by other programs; the next one has no memory protection and is never used\n", before, k); } return r; }
#ifdef HEXED_ENGINE
    uint32_t hx_batch = 4096; int hx_exact = 0; hx.slots = 1;
    { const char *e = getenv("HEXED_ENGINE_FD"); struct stat s; hx.fd = e ? atoi(e) : -1; if (hx.fd < 3 || fstat(hx.fd, &s) || !S_ISSOCK(s.st_mode)) { hx.fd = -1; return refuse("this program is started by hexed"); } atomic_store(&hx.loading, 2); fcntl(hx.fd, F_SETFD, FD_CLOEXEC); } /* before the options, so that hexed hears about a wrong one */
#endif
    const char *model = NULL, *table = NULL, *pack = NULL, *so = NULL, *prompt = NULL, *file = NULL, *csv = NULL, *sys = NULL, *effort = NULL, *tfile = NULL, *tvars = NULL, *mfile = NULL, *logp = NULL, *save = NULL, *load = NULL, *scores = NULL, *profile = NULL; const char *draft = NULL, *two_stage = NULL; int draft_max = -1, draft_text = 0; int chat = 0, showp = 0, ids = 0, tokz = 0, quiet = 0, compact = 0, plan = 0, sessions = 0, have_seed = 0, have_p = 0; uint64_t seed = 0; uint32_t max = 256; double x, awake = 10; he.top_p = 1;
    const struct { const char *n; const char **v; } O[] = {{"--model",&model},{"--table",&table},{"--pack",&pack},{"--engine",&so},{"--prompt",&prompt},{"--prompt-file",&file},{"--prompt-ids",&csv},{"--system",&sys},{"--effort",&effort},{"--chat-template",&tfile},{"--template-vars",&tvars},{"--messages",&mfile},{"--log",&logp},{"--scores",&scores},{"--profile",&profile},{"--save-state",&save},{"--load-state",&load}};
    const struct { const char *n; int *v; } B[] = {{"--chat",&chat},{"--ignore-eos",&he.ignore_eos},{"--draft-text",&draft_text},{"--show-special",&he.special},{"--show-ids",&ids},{"--show-prompt",&showp},{"--tokenize",&tokz},{"--quiet",&quiet},{"--compact",&compact},{"--plan",&plan}};
    for (int i = 1; i < argc; i++) { const char *o = argv[i]; int hit = 0;
        if (!strcmp(o, "--help") || !strcmp(o, "-h")) { help(); return 0; }
        for (size_t k = 0; k < sizeof B / sizeof *B; k++) if (!strcmp(o, B[k].n)) { *B[k].v = 1; hit = 1; }
        if (hit) continue;
        const char *a = i + 1 < argc ? argv[i + 1] : NULL;
        for (size_t k = 0; k < sizeof O / sizeof *O; k++) if (!strcmp(o, O[k].n)) { if (!a) return refuse("%s needs a value", o); if (*O[k].v) return refuse("%s given twice", o); *O[k].v = a; hit = 1; }
        if (!hit && !strcmp(o, "--gen-tokens")) { if (!a || number(a, 1, 1u << 20, &x) || x != floor(x)) return refuse("--gen-tokens takes a whole number from 1 to %u", 1u << 20); max = (uint32_t)x; hit = 1; }
        if (!hit && (!strcmp(o, "--context") || !strcmp(o, "--ctx-size"))) { if (!a || number(a, 16, 1u << 20, &x) || x != floor(x)) return refuse("--context takes a whole number from 16 to %u", 1u << 20); g_ctx = ((uint32_t)x + 15u) & ~15u; hit = 1; }
#ifdef HEXED_ENGINE
        if (!hit && !strcmp(o, "--conversations")) { if (!a || number(a, 1, HS_SLOTS, &x) || x != floor(x)) return refuse("--conversations takes 1 or %d", HS_SLOTS); hx.slots = (int)x; hit = 1; }
        if (!hit && !strcmp(o, "--ubatch-size")) { if (!a || number(a, 0, 65536, &x) || x != floor(x)) return refuse("--ubatch-size takes a whole number"); hx_batch = (uint32_t)x; hit = 1; }
        if (!hit && !strcmp(o, "--ubatch-exact")) { hx_exact = 1; continue; } /* the user asked for this size: that or no start */
#endif
        if (!hit && !strcmp(o, "--model-draft")) { if (!a || !*a) return refuse("--model-draft takes the drafter's file, made by df2_pack"); draft = a; hit = 1; }
        if (!hit && !strcmp(o, "--two-stage")) { if (!a || !*a) return refuse("--two-stage takes the output layer's small matrix, made by sim-test/head2"); two_stage = a; hit = 1; }
        if (!hit && !strcmp(o, "--draft-max")) { if (!a || number(a, 0, 7, &x) || x != floor(x)) return refuse("--draft-max takes a whole number from 0 to 7"); draft_max = (int)x; hit = 1; }
        if (!hit && !strcmp(o, "--ssd-awake")) { if (a && !strcmp(a, "off")) awake = SSD_OFF; else if (a && !strcmp(a, "always")) awake = SSD_ALWAYS; else if (!a || number(a, 0, 86400, &awake)) return refuse("--ssd-awake takes seconds, always or off"); hit = 1; }
        if (!hit && !strcmp(o, "--sessions")) { if (!a || number(a, 2, MAX_S, &x) || x != floor(x)) return refuse("--sessions takes a whole number from 2 to %d", MAX_S); sessions = (int)x; hit = 1; }
        if (!hit && !strcmp(o, "--ram-headroom")) { if (!a || number(a, 0, 64, &x)) return refuse("--ram-headroom takes GB from 0 to 64"); g_headroom = x; hit = 1; }
        { static const char *const v[][2] = { {"--start-trace", "QUASAR_START_TRACE"}, {"--start-pause", "QUASAR_START_PAUSE"}, {"--start-rest", "QUASAR_START_REST"}, {"--load-rate", "QUASAR_LOAD_RATE"}, {"--touch-rate", "QUASAR_TOUCH_RATE"} }; /* he_start.h */
          for (size_t k = 0; k < sizeof v / sizeof *v && !hit; k++) if (!strcmp(o, v[k][0])) { if (!a || !*a) return refuse("%s needs a value", o); setenv(v[k][1], a, 1); hit = 1; } }
        if (!hit && !strcmp(o, "--load-threads")) { if (!a || number(a, 1, 64, &x) || x != floor(x)) return refuse("--load-threads takes a whole number from 1 to 64"); g_threads = (int)x; hit = 1; }
        if (!hit && !strcmp(o, "--load-power-mode")) { const uint32_t was = sc3_power_mode; if (!a || !*a || sc3_power_pick(a)) return refuse("--load-power-mode takes one of " SC3_POWER_HELP); g_power_load = (int)sc3_power_mode; sc3_power_mode = was; hit = 1; }
        if (!hit && (!strcmp(o, "--cache-type-k") || !strcmp(o, "--cache-type-v"))) {
            static const char *const name[SC3_KV_N] = { SC3_KV_NAMES }; uint32_t t = 0; while (a && t < SC3_KV_N && strcmp(a, name[t])) t++;
            if (!a || t == SC3_KV_N) return refuse("%s takes one of q8_0, q5_0, q4_0", o);
            g_kinds = o[13] == 'v' ? SC3_KV_TYPES(SC3_KV_K(g_kinds), t) : SC3_KV_TYPES(t, SC3_KV_V(g_kinds)); hit = 1; }
        if (!hit && !strcmp(o, "--power-mode")) { if (!a || !*a || sc3_power_pick(a)) return refuse("--power-mode takes one of " SC3_POWER_HELP); have_power = hit = 1; }
        if (!hit && !strcmp(o, "--temp")) { if (!a || number(a, 0, 100, &he.temp) || (he.temp > 0 && he.temp < 0.01)) return refuse("--temp takes 0, or a number from 0.01 to 100"); hit = 1; }
        if (!hit && !strcmp(o, "--top-p")) { if (!a || number(a, 0, 1, &he.top_p) || he.top_p <= 0) return refuse("--top-p takes a number above 0, up to 1"); have_p = hit = 1; }
        if (!hit && !strcmp(o, "--seed")) { char *e = NULL; errno = 0; if (a) seed = strtoull(a, &e, 10); if (!a || *a < '0' || *a > '9' || *e || errno) return refuse("--seed takes a whole number"); have_seed = hit = 1; }
        if (!hit) return refuse("unknown option %s (see --help)", o);
        i++; }
    if (draft_text && draft_max) {
#ifdef HE_DRAFT
        setenv("QUASAR_DRAFT_TEXT", "1", 1);
#else
        return refuse("--draft-text: this engine was built without drafting");
#endif
    }
    if (hg_begin()) return 2;
    if (two_stage) { /* QUASAR_TWO_STAGE, for tests, takes any file */ if (model && ts_fits(two_stage, model)) setenv("QUASAR_TWO_STAGE", two_stage, 1); else { unsetenv("QUASAR_TWO_STAGE"); fprintf(stderr, "[%s was not made for this model file, or cannot be read: the whole output matrix is used, about 1 ms a token slower]\n", two_stage); printf("two stages: %s does not belong to this model file\n", two_stage); } }
    if (draft_max >= 0) { char t[16]; snprintf(t, sizeof t, "%d", draft_max); setenv("QUASAR_DFLASH_MOST", t, 1); }
    if (draft && draft_max) {
#ifdef HE_DRAFT
        struct stat ds_; if (stat(draft, &ds_) || !S_ISREG(ds_.st_mode)) return refuse("--model-draft: cannot read %s", draft);
        setenv("QUASAR_DFLASH", draft, 1); unsetenv("QUASAR_DFLASH_BOOKS");
#else
        return refuse("--model-draft: this engine was built without drafting");
#endif
    }
#ifdef HEXED_ENGINE
    const int serve = 1;
    if (plan || prompt || file || csv || mfile || chat || tokz || pack || scores || profile || save || load) return refuse("an option that does not belong to a server");
    csv = "0"; quiet = 1; /* the prompts come later */
#else
    const int serve = 0;
#endif
    if (plan && !prompt && !file && !csv && !mfile) csv = "0"; /* needs no prompt */
    if ((prompt != NULL) + (file != NULL) + (csv != NULL) + (mfile != NULL) != 1) return refuse("give exactly one of --prompt, --prompt-file, --prompt-ids and --messages (see --help)");
#ifndef SC3_QWEN4_QSA_ATTN
    if (g_ctx > CTX_PLAIN) return refuse("--context: more than %u tokens need an engine built with sparse attention (SC3_QWEN4_QSA_ATTN=1)", CTX_PLAIN);
#endif
    g_ids = calloc(g_ctx, 4); uint32_t *const out_ids = calloc(g_ctx + 1u, 4); for (int i = 0; i < 4; i++) gap[i] = malloc((size_t)g_ctx * 8u); if (!g_ids || !out_ids || !gap[0] || !gap[1] || !gap[2] || !gap[3]) return refuse("out of memory");
    if (tfile || mfile) chat = 1;
    if (mfile && sys) return refuse("--system does not go with --messages: put it in the list");
    if (!have_power && sc3_power_pick(NULL)) return refuse(SC3_POWER_ENV " takes one of " SC3_POWER_HELP);
    g_power_run = sc3_power_mode; if (g_power_load >= 0) sc3_power_mode = (uint32_t)g_power_load; /* the header gets the one for loading */
    if (!model) return refuse("--model is required");
    { static char first[PATH_MAX]; model = gguf_first_part(model, first, sizeof first); } /* whichever part of a split model is named */
#ifdef HEXED_ENGINE
    if (!table && !(table = hx_table(model))) return 2;
#endif
    if (!tokz && !table) return refuse("--table is required");
    if (pack && (compact || g_threads || sessions)) return refuse("%s does not go with --pack: those weights are packed already", compact ? "--compact" : sessions ? "--sessions" : "--load-threads");
    if (!chat && (sys || effort || tvars || showp)) return refuse("%s needs --chat", sys ? "--system" : effort ? "--effort" : tvars ? "--template-vars" : "--show-prompt");
    if (chat && csv) return refuse("--chat needs a text prompt");
    if (have_p && he.temp <= 0) return refuse("--top-p needs --temp above 0");
    char err[300] = ""; he.v = he_vocab_open(model, err, sizeof err); if (!he.v) return refuse("--model: %s: %s", model, err); const uint32_t nv = (uint32_t)he_vocab_size(he.v);
#ifdef HE_DRAFT
    if (getenv("QUASAR_DFLASH") && dr_check(getenv("QUASAR_DFLASH"), nv)) return 2;
#endif
    if (csv) { const char *c = csv; do { char *e; if (*c < '0' || *c > '9') return refuse("--prompt-ids takes numbers separated by commas"); const unsigned long id = strtoul(c, &e, 10); if (id >= nv) return refuse("--prompt-ids: %lu is not a token of this model", id); if (g_nids >= KV_CAP) return refuse("--prompt-ids: too many tokens"); g_ids[g_nids++] = (uint32_t)id; if (*e && *e != ',') return refuse("--prompt-ids takes numbers separated by commas"); c = e + (*e == ','); if (*e == ',' && !*c) return refuse("--prompt-ids ends with a comma"); } while (*c); }
    else { size_t n = 0; char *own = NULL; if (mfile) { own = read_all(mfile, &n); if (!own) return refuse("--messages: cannot read %s", mfile); } else if (file) { own = read_all(file, &n); if (!own) return refuse("--prompt-file: cannot read %s", file); prompt = own; } else n = strlen(prompt);
        if (chat) { char *ts = NULL, *text = NULL; size_t tn; const char *t = he_vocab_chat_template(he.v); if (tfile) { ts = read_all(tfile, &tn); if (!ts || !tn || memchr(ts, 0, tn)) return refuse("--chat-template: cannot use %s", tfile); ts = realloc(ts, tn + 1); if (!ts) return refuse("out of memory"); ts[tn] = 0; t = ts; }
            if (!t) return refuse("--chat: this model has no chat template; give one with --chat-template");
            if (mfile) { own = realloc(own, n + 1); if (!own) return refuse("out of memory"); own[n] = 0; }
            const struct he_chat c = { .tmpl = t, .system = sys, .user = prompt, .user_n = n, .messages = mfile ? own : NULL, .effort = effort, .vars = tvars }; char ce[1500] = ""; const int32_t k = he_chat_encode(he.v, &c, g_ids, (int32_t)KV_CAP, &text, ce, sizeof ce);
            if (showp && text) fprintf(stderr, "%s\n", text);
            if (k == INT32_MIN) return refuse("%s", ce);
            if (k < 0) return refuse("the prompt is too long: %d tokens, and this engine holds %u including the answer", -k, KV_CAP);
            g_nids = (uint32_t)k; free(text); free(ts); }
        else if (add_text(prompt, n, 1)) return 2;
        free(own); }
    if (!g_nids) return refuse("the prompt is empty");
    if (tokz) { for (uint32_t i = 0; i < g_nids; i++) printf("%s%u", i ? "," : "", g_ids[i]); puts(""); return fflush(stdout) ? 1 : 0; }
    if (!scores && g_nids >= KV_CAP) return refuse("the prompt is too long: %u tokens, and this engine holds %u including the answer", g_nids, KV_CAP);
    hg_step("ask the driver which NPU this is", -1, 0);
    char self[PATH_MAX], lib[PATH_MAX], chip[400]; int dsp = 81; if (dsp_library(so, 1, self, &dsp, chip, sizeof chip)) return refuse("%s", chip);
    { int before; const char *const l = nl_unsafe(NL_ROOT, &before); const char *const t = getenv("QUASAR_TEST_LINKS"); /* tests: so many are left */
        if (t || (l && !getenv("QUASAR_UNSAFE_LINKS"))) { g_links = t ? atoi(t) : before - nl_taken("/proc"); if (g_links < 0) g_links = 0; } }
    if (dsp < 79 && !getenv("QUASAR_TEST_LINKS")) { const int m = 8 - nl_taken("/proc"); if (g_links > m) g_links = m < 0 ? 0 : m; } /* X1E80100: the 9th NPU process is not created (AEE_EQURTMEMMAPCREATE), however small; cdsprpcd holds one */
    so = self; sc3_ql_dsp(dsp); g_near_dsp = dsp; far_ok = dsp >= 81 && !getenv("QUASAR_GEN_TEST_NEAR"); { const char *n = getenv("QUASAR_THREADS"); const char *const o = getenv("QUASAR_THREADS_ONE"); if (n) sc3_power_mode |= ((uint32_t)atoi(n) & 255u) << 8; if (o) sc3_power_mode |= ((uint32_t)atoi(o) & 255u) << 16; const char *const v = getenv("QUASAR_EVEN"); if (v && *v == '0') sc3_power_mode |= 1u << 24; const char *const f = getenv("QUASAR_EVEN_FEW"); if (f && *f == '0') sc3_power_mode |= 1u << 28; const char *const w = getenv("QUASAR_CUT"); if (w && *w) sc3_power_mode |= (~(uint32_t)atoi(w) & 7u) << 25; } /* QUASAR_CUT: 1 GDN's, 2 the attention's matrices in uneven shares, 4 GDN's heads and convolution shared out among the threads (default 7) */ /* QUASAR_EVEN=0: the experts of single tokens in eight equal shares; QUASAR_EVEN_FEW=0: those of checks */ /* tests: a library with SC3_TWINS on fewer threads */ /* tests: a v81 library without extended memory */
    if (!realpath(so, lib)) return refuse("--engine: cannot find %s", so);
    /* model, table and packs belong together */
    if (sc3_ple_open(&ple, table, model, err)) return refuse("--table: %s", err);
    for (uint32_t i = 0; i < g_nids; i++) if (g_ids[i] == ple.k.image && ple.k.image != ple.k.eos) return refuse("the prompt holds an image marker; this engine takes text only");
    { static struct model_info mi; if (mi_read(model, &mi, err, sizeof err)) return refuse("--model: %s", err); if (!mi.experts_used) return refuse("--model: it does not say how many experts a token uses"); moe_used = mi.experts_used; if (mi.ctx && g_ctx > ((mi.ctx + 15u) & ~15u)) return refuse("--context: this model holds at most %u tokens", mi.ctx); }
    static struct sc3_gset gs; if (sc3_gset_open(&gs, model, 0, err, sizeof err)) return refuse("--model: %s", err); const sc3_gguf_t g = gs.g;
    const sc3_tensor_t *te = NULL; for (uint64_t i = 0; i < g.n_tensors; i++) if (!strcmp(g.tensors[i].name, "token_embd.weight")) te = g.tensors + i;
    if (!te || te->ndims != 2 || te->dims[0] != 2048 || te->dims[1] != nv) return refuse("--model: unexpected embedding table");
    emb_n = nv; emb_row = ggml_row_size((enum ggml_type)te->type_id, 2048); emb_fd = sc3_gset_where(&gs, te->file_offset, &emb_at); emb_conv = ggml_get_type_traits((enum ggml_type)te->type_id)->to_float; if (!emb_conv || emb_row > 8192) return refuse("--model: unsupported embedding format");
    if (hs_open()) return refuse("out of memory");
    if (save || load || serve) {
        if (strcmp(g.tensors[0].name, "") == 0 || N_LAYER > HS_LAYERS) return refuse("--model: no layers");
        hs_n_layer = N_LAYER; for (int l = 0; l < N_LAYER; l++) { char q[2][40]; snprintf(q[0], sizeof q[0], "blk.%d.attn_q.weight", l); snprintf(q[1], sizeof q[1], "blk.%d.ple_key.weight", l); hs_kind[l] = HS_GDN; for (uint64_t i = 0; i < g.n_tensors; i++) { if (!strcmp(g.tensors[i].name, q[0])) hs_kind[l] = HS_ATTENTION; if (!strcmp(g.tensors[i].name, q[1])) hs_kind[HS_LAYERS] = HS_ENGRAM; } }
        if (!serve && hs_keys(&gs, ple.fd, lib, compact)) return refuse("--save-state, --load-state: cannot read the model, the table or the engine");
        if (load && !(pre.at = hs_check(load, g_ids, g_nids))) return 2;
    }
    if (batch_pick(scores || profile, serve ? g_ctx : g_nids - pre.at)) return 2;
#ifdef SC3_PP_BATCH
    if (lean_pick()) return 2;
#endif
#if defined(HEXED_ENGINE) && defined(SC3_PP_BATCH)
    if (!g_batch_given && hx_batch < BATCH_DEFAULT) g_batch = hx_batch < 4u ? 0u : hx_batch & ~1u; else if (!g_batch_given && hx_batch <= SC3_PP_MAX_M && g_batch == BATCH_DEFAULT) g_batch = hx_batch & ~1u;
    if (hx_exact && g_batch) g_batch_given = 1;
#endif
    const uint32_t batch0 = g_batch; uint64_t weights = 0; (void)weights;
    static char pk[MAX_S + 1][PATH_MAX]; const char *test = getenv("QUASAR_GEN_TEST_PACKS"); char nm[MAX_S][32]; uint64_t need = 3ull << 29; /* 1.5 GB to spare: work areas, this program, the system; weights and context are counted below */ /* "b0-3 0 3 b36-39 36 39": tests only, the text means nothing */
    if (test) { int at = 0, k = 0; for (NS = 0; NS < MAX_S && sscanf(test + at, "%31s %d %d%n", nm[NS], g_lo + NS, g_hi + NS, &k) == 3; at += k) NS++; if (NS < 2) return refuse("QUASAR_GEN_TEST_PACKS"); }
    else if (pack) NS = 2; /* as sc3_quasar's packs are cut */
    if (pack && !test) for (int k = 0; k < NS; k++) { g_lo[k] = N_LAYER * k / NS; g_hi[k] = N_LAYER * (k + 1) / NS - 1; snprintf(nm[k], sizeof nm[k], "b%d-%d", g_lo[k], g_hi[k]); }
    uint64_t avail = mem_line("MemAvailable:"); const uint64_t gain = hr_gain(); g_tight = !far_ok && !pack && hp_on(16); g_shares = (g_tight ? hp_on(32) : !pack && far_shares()) && !access(HEAP, R_OK);
#ifdef HE_DRAFT
    if (g_tight && g_shares && getenv("QUASAR_DFLASH")) df2_tail = SC3_DF2_AREA;
#endif
   
    if (!pack) { /* pack from the model itself */
        if (sizes(model, compact)) return 2;
        const uint64_t hb = sz.hb, *const lb = sz.lb, *const nb = sz.nb, *const sb = sz.sb;
        ask.voc = nv; ask.most = serve ? g_ctx : g_nids - pre.at; ask.sessions = sessions;
#ifdef HEXED_ENGINE
        ask.marks = 1u << 20; for (int b = 0; b < N_LAYER; b++) if (sb[b] == GDN_BYTES) ask.marks += GDN_BYTES;
        ask.marks *= (uint64_t)hx.slots * HS_MARKS; /* the copies that let a conversation go back (he_serve.h) */
        if (g_tight) ask.marks = 0; /* ordinary memory of this program: it can go to swap, too */
#endif
        if (g_tight && plan && !test) { ask.most = g_ctx; return tight_plan(model, compact); }
        uint64_t top = 0, near = 0;
        if (plan && !test) {
            printf("context %u tokens\n%8s %9s %10s   %s\n", g_ctx, "batch", "sessions", "memory", "splitting costs, about");
            static const uint32_t sizes[] = { 0, 2048, 4096, 8192 };
            for (size_t i = 0; i < sizeof sizes / sizeof *sizes; i++) {
                char w[120] = "-"; if (i && !batch_try(sizes[i])) continue;
                const int n = split(sessions, hb, lb, nb, sb, &top, &near); uint64_t all = need + hb + (uint64_t)n * g_ctx * 256ull + batch_areas(n) * BATCH_AREA; for (int b = 0; b < N_LAYER; b++) all += lb[b] + sb[b];
                if (!n) { printf("%8u %9s\n", sizes[i], "too many"); continue; }
                split_text(w, sizeof w, n, sizes[i]); if (i) printf("%8u", sizes[i]); else printf("%8s", "none"); printf(" %9d %7.1f GB   %s\n", n, (double)all / 1e9, w);
            }
            puts("Memory: weights, context, batches and 1.5 GB to spare. Every DSP session beyond the first costs time: layers that lie in\nanother session cannot load ahead, and each token or batch has to be handed on. Measured only on a Snapdragon X2 Elite;\nother NPUs, such as those of the X2 Elite Extreme or the X1 series, may differ.");
            return fflush(stdout) ? 1 : 0;
        }
        if (g_tight && !test && tight_pick(model, &compact, !save && !load, g_headroom <= 0.3 ? avail + gain : (double)(avail + gain) > (g_headroom - 0.3) * 1e9 ? avail + gain - (uint64_t)((g_headroom - 0.3) * 1e9) : 0)) return 2;
        if (!g_tight && !test) while (!(NS = split(sessions, hb, lb, nb, sb, &top, &near))) if (!batch_less()) return refuse("the weights and %u tokens of context do not fit in %d DSP sessions: one would need %.1f GB, %.1f GB of it ordinary memory (at most %.1f)", g_ctx, sessions ? sessions : MAX_S, (double)top / 1e9, (double)near / 1e9, NEAR_MAX / 1e9);
        need += sz.hb + (uint64_t)NS * g_ctx * 256ull + batch_areas(NS) * BATCH_AREA; for (int k = 0; k < NS; k++) for (int b = g_lo[k]; b <= g_hi[k]; b++) { need += lb[b] + sb[b]; weights += lb[b]; } weights += sz.hb;
#ifdef HE_DRAFT
        if (getenv("QUASAR_DRAFT_TEXT") && !getenv("QUASAR_DFLASH")) need += 32ull * nv; /* the scores of a draft */
        { const char *q = getenv("QUASAR_DFLASH"); struct stat st; if (q && !stat(q, &st)) need += (uint64_t)st.st_size + SC3_DF2_AREA + 32ull * nv; } /* the drafter, its context, the scores of a draft */
#endif
        { const char *q = getenv("QUASAR_TWO_STAGE"); struct stat st; if (q && *q && !stat(q, &st)) need += (uint64_t)st.st_size + EXT_UNIT; } /* the small matrix of the output layer */
        need += ask.marks; if (g_tight) need = tight_need(NS).all;
        if (!g_threads) { cpu_set_t c; g_threads = sched_getaffinity(0, sizeof c, &c) ? 4 : CPU_COUNT(&c); if (g_threads < 1) g_threads = 1; if (g_threads > 64) g_threads = 64; }
        live_list = pack_list; live_fill = pack_fill; }
    else for (int i = 0; i <= NS; i++) if (snprintf(pk[i], PATH_MAX, "%s/%s", pack, i < NS ? nm[i] : "head") >= PATH_MAX) return refuse("--pack: path too long");
    for (int k = 0; pack && k <= NS; k++) if (check_pack(&g, pk[k], k < NS ? g_lo[k] : -1, k < NS ? g_hi[k] : -1, "--pack", &need)) return 2;
    if (pack) need += 10u * CTX_BYTES(g_ctx) + 30u * GDN_BYTES + (uint64_t)NS * (g_ctx * 256ull + BATCH_AREA);
    /* room for all that, and what stays free beside it (--ram-headroom). Given: at least that much. Not given: 1 GB if other programs can make the room, else as much as they can */
    uint64_t low = need; if (g_tight) { need += HP_PAGES - HP_SPARE; low = g_headroom < 0 ? need + 50000000ull : need + (uint64_t)(g_headroom * 1e9); need += g_headroom < 0 ? 1000000000ull - PLAN_OVER : (uint64_t)(g_headroom * 1e9); }
    else if (g_headroom >= 0) low = need = need - 1000000000ull + (uint64_t)(g_headroom * 1e9);
    if (avail < need && !test) {
        if (!g_tight) for (uint64_t a = BATCH_AREA; avail + gain < need && batch_less(); a = BATCH_AREA) low = need -= batch_areas(NS) * (a - BATCH_AREA);
        const uint64_t was = avail; if (was < need) { fprintf(stderr, "[%.1f GB wanted, %.1f GB available: idle memory of other programs goes to zram and swap]\n", (double)need / 1e9, (double)avail / 1e9);
            hg_step("make room: idle memory of other programs to zram and swap", -1, need - was); const double t0 = hr_now(); hr_make(need, low); avail = mem_line("MemAvailable:"); if (avail > was) fprintf(stderr, "[%.1f GB more in %.1f s, %s: %.1f GB available]\n", (double)(avail - was) / 1e9, hr_now() - t0, hr_how(), (double)avail / 1e9); }
        const int f = open("/proc/self/oom_score_adj", O_WRONLY | O_CLOEXEC); if (f >= 0) { if (write(f, "500", 3) < 0) {} close(f); } /* if memory does run out: rather this program than the user's */
    }
    while (avail < low) { const uint64_t a = g_tight ? tight_need(NS).all : batch_areas(NS) * BATCH_AREA;
        if (!batch_less()) return refuse("not enough free memory: %.1f GB needed%s, %.1f GB available, and other programs cannot give up more. What helps: closing programs, more swap, a smaller --ram-headroom, --context or --ubatch-size, a smaller file of this model", (double)low / 1e9, g_headroom < 0 ? "" : " with the headroom asked for", (double)avail / 1e9);
        low -= a - (g_tight ? tight_need(NS).all : batch_areas(NS) * BATCH_AREA); }
    if (NS > g_links) return few_links(NS);
#ifdef HE_DRAFT
    if ((getenv("QUASAR_DFLASH") || getenv("QUASAR_DRAFT_TEXT")) && (NS < 2 || g_batch < 128u || (getenv("QUASAR_DFLASH") && !df2_tail && (NS != 2 || !far_ok || (g_shares && !DF2_APART))))) { /* a drafter needs two sessions and extended memory (v81), or sessions that share their work area (before v81, df2_tail); drafts from the text need neither, 2026-12-27 */ /* writing without it is better than not at all */
        fprintf(stderr, "[no drafting: a drafter needs exactly two DSP sessions on v81, drafts from the text at least two, both prompt batches of at least 128 tokens, and this is %d and %u]\n", NS, g_batch); printf("no drafting: %d sessions, batches of %u\n", NS, g_batch); unsetenv("QUASAR_DFLASH"); unsetenv("QUASAR_DRAFT_TEXT"); }
#endif
    if (!quiet && !test) { char w[120]; split_text(w, sizeof w, NS, g_batch); fprintf(stderr, "[%d DSP sessions; splitting the model costs about %s (measured on X2 Elite)]\n", NS, w); }
    if (g_batch < batch0) { char why[120] = "little memory"; if (g_links_miss) snprintf(why, sizeof why, "only %d safe NPU connections are free, and larger batches need %d", g_links, g_links_miss);
        fprintf(stderr, "[%s: the prompt goes in batches of %u tokens, not %u]\n", why, g_batch, batch0); }
    if (he.temp > 0) { if (!have_seed) { FILE *r = fopen("/dev/urandom", "rb"); if (!r || fread(&seed, 8, 1, r) != 1) return refuse("cannot get a random seed; use --seed"); fclose(r); seed >>= 11; } he_seed(seed); }
    FILE *sf = NULL; if (scores) { sf = fopen(scores, "wbx"); if (!sf) return refuse("--scores: cannot create %s", scores); }
    int pairs = 0; { const char *e = getenv("QUASAR_PAIRS"); /* tests: read the prompt two tokens at a time; 1: from the first token, 2: from the second. The rows of --profile and QUASAR_TIMES are then per pass, at its first token */
        if (e) { if ((*e != '1' && *e != '2') || e[1]) return refuse("QUASAR_PAIRS is 1 or 2"); pairs = *e - '0'; }
#ifndef SC3_TWO_TOK
        if (pairs) return refuse("QUASAR_PAIRS needs an engine and a program built with SC3_TWO_TOK");
#endif
        if (pairs && getenv("QUASAR_PICKS")) return refuse("QUASAR_PAIRS does not go with QUASAR_PICKS"); }
#ifdef SC3_PP_BATCH
    if (g_batch) { pp_cap = g_batch; pp_whole = 1; }
#endif
    if (g_shares) hg_step("allocate the shared work area", -1, 0);
    if (g_shares && share_area(nv)) return refuse("not enough memory for the work area: %.2f GB", (double)s_bytes(nv) / 1e9);
#ifdef SC3_PP_BATCH
    if (g_batch) {
#ifdef SC3_PP_DRAFT
        const int dflash = getenv("QUASAR_DFLASH") || getenv("QUASAR_DRAFT_TEXT"); /* with a drafter, or from the text alone */
        if (draft_of() || dflash || (pf_any() & PF_TAIL && NS == 2 && g_batch >= 128u && far_ok)) { g_bs = mmap(NULL, sizeof *g_bs + 32u * ((size_t)HE_VOCAB_MAX + HE_BLOCKS(HE_VOCAB_MAX)), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0); if ((void *)g_bs == MAP_FAILED) return refuse("out of memory"); }
#ifdef HE_DRAFT
        if (dflash) { g_dr = mmap(NULL, sizeof *g_dr, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0); if (g_dr == MAP_FAILED) return refuse("out of memory"); if (dr_open(nv)) return 2; }
#endif
#endif
    }
    if (g_batch && s_fd < 0) { g_bres = mmap(NULL, (size_t)g_batch * 32768u, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0); if (g_bres == MAP_FAILED) return refuse("out of memory"); }
#endif
    /* the engine prints its log on stdout: move that aside, keep the real stdout for the text */
    fflush(stdout); const int fd = dup(1); he.out = fd < 0 ? NULL : fdopen(fd, "wb"); int lbad = 0; for (int k = 1; k < NS; k++) { char l2[PATH_MAX]; if (logp && snprintf(l2, sizeof l2, "%s.%d", logp, k + 1) >= PATH_MAX) return refuse("--log: path too long"); g_slog[k] = logp ? fopen(l2, "w+") : tmpfile(); lbad |= !g_slog[k]; }
    he.log = logp ? fopen(logp, "w+") : tmpfile(); if (!he.out || !he.log || lbad) return refuse("%s", logp ? "--log: cannot write there" : "cannot set up output");
    struct sigaction sa; memset(&sa, 0, sizeof sa); sa.sa_handler = on_stop; sigaction(SIGINT, &sa, NULL); sigaction(SIGTERM, &sa, NULL); signal(SIGPIPE, SIG_IGN);
    sh = mmap(NULL, sizeof *sh, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0); if (sh == MAP_FAILED) return refuse("out of memory");
    { const char *w = cores_open(); if (w) return refuse("%s", w); }
    { const char *h = getenv("QUASAR_GEN_HOP"); g_fast = !h || strcmp(h, "old"); } if (g_fast) prctl(PR_SET_TIMERSLACK, 1000ul); sh->want = !g_fast || scores || he.temp > 0 || getenv("QUASAR_DFLASH") || getenv("QUASAR_DRAFT_TEXT"); sh->some = !scores && !(he.temp > 0);
    g_parent = getpid(); sh->n_prompt = g_nids; pf_next(); { const char *f = getenv("QUASAR_TIMES"); if (f && !(g_times = fopen(f, "wbx"))) return refuse("QUASAR_TIMES: cannot create %s", f); }
    if (!far_ok) room_for = room_guard;
    for (int k = 1; k < NS; k++) { const pid_t c = fork(); /* before anything touches the DSP */
        if (c < 0) { refuse("cannot start process %d", k + 1); return finish(1); }
        if (!c) { g_me = k; if (g_tight) g_planned = hp_session(&hpm, g_lo[k], g_hi[k], g_ctx * 256ull, 0);
#ifdef HEXED_ENGINE
            close(hx.fd); hx.fd = -1; /* or hexed would not see that the first process has ended */
#endif
            signal(SIGINT, SIG_IGN); signal(SIGTERM, SIG_IGN); if (dup2(fileno(g_slog[k]), 1) < 0) _exit(1); setvbuf(stdout, NULL, _IOLBF, 0); session_main(lib, pk[k], pk[NS]); }
        g_kid[k] = c; cores_child(c); }
    if (g_tight) g_planned = hp_session(&hpm, g_lo[0], g_hi[0], g_ctx * 256ull, 0);
    he.clean = 1; if (dup2(fileno(he.log), 1) < 0) return 1; setvbuf(stdout, NULL, _IOLBF, 0); fflush(stdout); /* what was printed before (settings in turns) is still in a buffer: only behind a flush glibc goes over to lines */ atexit(on_exit_); g_armed = 1; ssd_begin(awake); printf("SSD %s\n", ssd_busy() ? "kept awake" : awake == SSD_OFF ? "left alone" : "may sleep: no helper"); if (!serve) pre_start();
#ifdef HEXED_ENGINE
    hx_load_begin(weights);
#endif
    const double t0 = us(); emb_file = "live"; int rc = 0; const char *why = "context full"; uint32_t n = 0, pos = pre.at; double t1 = 0, t2 = 0, t3 = 0, dsp_p = 0;
    if (session_open(lib, pk[0]) || PL < 0) { const int why0 = no_start(0); g_armed = 0; pre_end(); return finish(why0); }
    if (picks_open(g_nids)) { fprintf(stderr, "quasar_gen: cannot create the picks file\n"); g_armed = 0; pre_end(); return finish(1); }
    if (hg_wait("rest after the start of this part, seconds:", hg.rest)) { g_armed = 0; pre_end(); return finish(130); }
    h2_release(); hg_step("this part has started", -1, 0); sh->at[0] = SC3_EARLY_OFF(H); say(&sh->up, 1); if (await(&sh->up, (uint32_t)NS)) rc = no_start(1); else power_run();
    if (!rc) ea_start();
#ifdef HEXED_ENGINE
    if (!rc) rc = hx_serve(nv);
    hx_load_end(); ssd_idle(); pre_end(); ea_end(); clock_line(); he.clean = !session_close(); g_armed = 0; if (rc) fprintf(stderr, "quasar_gen: the engine failed\n");
    rc = finish(rc); ssd_end(); return rc;
#endif
    t1 = us();
    uint32_t from = 0; { const char *e = getenv("QUASAR_SCORES_FROM"); if (e && scores) from = (uint32_t)strtoul(e, NULL, 10); } /* for long texts: write only the scores from this position on */
    if (!rc && scores && from >= g_nids) { refuse("QUASAR_SCORES_FROM is past the prompt"); rc = 1; }
    if (!rc && scores && from < pos) { refuse("--scores needs QUASAR_SCORES_FROM from %u on: the tokens before came with --load-state", pos); rc = 1; }
    if (!rc && load) { if (hs_load()) rc = 1; else if (hs_fault() != 99) last_three(win, g_ids, pos); t1 = us(); }
    if (!rc && scores) { const uint32_t h[4] = { 0x52435351u, g_nids - from, nv, 0 }; fwrite(h, 4, 4, sf); fwrite(g_ids + from, 4, g_nids - from, sf); }
#ifdef SC3_PP_BATCH
    if (!rc && one_mode()) { int dr = 0;
#ifdef HE_DRAFT
        dr = g_dr != NULL;
#endif
        if (scores || save || load || profile || dr) { refuse("QUASAR_ONE goes with no --scores, --profile, saved state or drafter"); rc = 1; } else if (one_rounds(&pos)) rc = 1; }
    if (g_batch && scores && !from) { refuse("QUASAR_BATCH with --scores needs QUASAR_SCORES_FROM"); rc = 1; }
#ifdef SC3_PP_DRAFT
    /* QUASAR_DRAFT=k, a test of engines with SC3_PP_SMALL: the text goes in as drafts of k tokens, of which 0 to k are the text's, in turn, and the others wrong. With QUASAR_DRAFT_ALL=1 all are
     * right. Scores must be those of the text alone. 9: 2 to 8 tokens, mixed */
    if (draft_of()) { uint32_t k = draft_of(), mix = 5; const int mixed = k == 9u; const uint32_t end = scores ? from : g_nids - 1u; const int all = getenv("QUASAR_DRAFT_ALL") != NULL; uint32_t turn = 0, wrong = 0, n = 0;
        /* QUASAR_DRAFT_FROM=N: the first N tokens go in as whole batches, no drafts. QUASAR_DRAFT_SCORES=N above 1: only so many of the scored tokens as drafts, the rest one at a time */
        const char *const df = getenv("QUASAR_DRAFT_FROM"); const uint32_t whole = df ? (uint32_t)strtoul(df, NULL, 10) : 0u; for (; !rc && !g_stop && pos + g_batch <= whole && whole <= end; pos += g_batch) if (batch_in(g_ids + pos, g_batch, pos)) rc = 1;
        while (g_batch >= k && !rc && !g_stop && pos + (mixed ? 8u : k) <= end) { if (mixed) { mix = mix * 1103515245u + 12345u; k = 2u + (mix >> 16) % 7u; } const uint32_t keep = all ? k : k - turn++ % (k + 1u); uint32_t t[8]; for (uint32_t i = 0; i < k; i++) t[i] = i < keep ? g_ids[pos + i] : g_ids[(pos * 5u + i * 37u + 11u) % g_nids];
            last_three(win, g_ids, pos); /* rejected tokens are no context of the engram rows */
            if (batch_in(t, k, pos)) rc = 1; else { pos += keep; wrong += k - keep; n++; } }
        /* QUASAR_SINGLE_FIRST=N: the first N scored tokens one at a time, straight behind the whole batches: no check has had a hand in what they build on */
        uint32_t first = 0; if (scores && pos == from) { const char *const sf_ = getenv("QUASAR_SINGLE_FIRST"); const uint32_t n1_ = sf_ ? (uint32_t)strtoul(sf_, NULL, 10) : 0u; for (; !rc && !g_stop && first < n1_ && pos < g_nids; pos++, first++) if (tokens_in(g_ids + pos, 1, pos, 1) || fwrite(sh->scores, 4, nv, sf) != nv) rc = 1; }
        /* QUASAR_DRAFT_SCORES=1: the rest of the text goes in the same way, k right tokens at a time, and the scores of each come from the draft */
        if (scores && !mixed && getenv("QUASAR_DRAFT_SCORES") && pos == from + first) { g_bs->want = 1; g_bs->vocab = nv; double u = 0; uint32_t c = 0; const uint32_t ds_ = (uint32_t)strtoul(getenv("QUASAR_DRAFT_SCORES"), NULL, 10), upto = ds_ > 1u && pos + ds_ < g_nids ? pos + ds_ : g_nids;
            while (!rc && !g_stop && pos + k <= upto) { if (batch_in(g_ids + pos, k, pos) || fwrite(g_bs->v, 4, (size_t)k * nv, sf) != (size_t)k * nv) rc = 1; else { pos += k; u += g_bs->us; c++; } }
            g_bs->want = 0; fprintf(stderr, "[output layer for %u tokens: %.3f ms, %u times]\n", k, u / 1e3 / (c + !c), c); }
        printf("DRAFTS: %u of %u tokens, %u wrong tokens taken back, text read up to %u\n", n, k, wrong, pos); }
    else
#endif
    for (const uint32_t end = scores ? from : g_nids - 1u; g_batch && !rc && !g_stop && pos + 4u <= end;) { const uint32_t m = batch_cut(end - pos); g_end = g_nids; const int no = batch_in(g_ids + pos, m, pos); g_end = 0; if (!no) pos += m; else if (no != 2) rc = 1; }
    if (n_batch) fprintf(stderr, "[prompt batches: %u tokens in %u, %.1f ms, %.1f tokens/s; %.3f ms per token on the DSP]\n", n_batch, k_batch, t_batch / 1e3, 1e6 * n_batch / t_batch, d_batch / 1e3 / n_batch);
#endif
    /* stability test: QUASAR_REPEAT=N with --load-state and --scores loads the state N times and feeds the rest of the prompt each time; every round must give the same scores. Then no scores are written */
    if (!rc && load && scores && getenv("QUASAR_REPEAT")) {
        const uint32_t N = (uint32_t)strtoul(getenv("QUASAR_REPEAT"), NULL, 10), n1 = g_nids - pre.at; uint64_t *const sum = calloc((size_t)N * n1 + 1u, 8); uint32_t odd = 0; pre_end(); if (!N || !sum) { refuse("QUASAR_REPEAT"); rc = 1; }
        for (uint32_t k = 0; !rc && k < N && !g_stop; k++) {
            if (k && hs_load()) { rc = 1; break; }
            last_three(win, g_ids, pre.at);
            for (uint32_t i = 0; !rc && i < n1; i++) { if (tokens_in(g_ids + pre.at + i, 1, pre.at + i, 1)) rc = 1; else sum[k * n1 + i] = hs_sum(sh->scores, (size_t)nv * 4u, 0); }
            if (rc || !k) continue;
            uint32_t d = 0; while (d < n1 && sum[k * n1 + d] == sum[d]) d++;
            if (d < n1) odd++;
            fprintf(stderr, d < n1 ? "ROUND %u differs from round 0 from token %u on\n" : "ROUND %u equal\n", k, d);
        }
        fprintf(stderr, "REPEAT %u rounds of %u tokens, %u differ\n", N, n1, odd); fclose(sf); sf = NULL; pos = g_nids;
    }
    uint32_t save_at = scores ? pos : g_nids - 1u; { const char *e = getenv("QUASAR_STATE_SAVE_AT"); if (e) save_at = (uint32_t)strtoul(e, NULL, 10); } const uint32_t batched = pos; /* tests: another place, not inside a batch */
    if (!rc && save && (!save_at || save_at < pos || save_at >= g_nids)) { refuse("--save-state: nothing to save at token %u", save_at); rc = 1; }
    for (uint32_t k = 0; !rc && pos < g_nids && !g_stop; pos += k) { if (save && pos == save_at && hs_save(save, g_ids, pos, pos != batched)) { rc = 1; break; } k = pairs && pos + 1 < g_nids && !(pairs == 2 && !pos) && !(save && pos + 1 == save_at) ? 2 : 1;
        if (tokens_in(g_ids + pos, k, pos, scores || pos + k == g_nids)) rc = 1;
        else if (scores) for (uint32_t i = 0; i < k; i++) if (pos + i >= from && fwrite(i + 1 < k ? sh->prev : sh->scores, 4, nv, sf) != nv) { refuse("--scores: disk full"); rc = 1; break; } }
    t2 = us(); dsp_p = t_dsp; t_dsp = 0; if (g_stop) why = "interrupted";
#ifdef HE_DRAFT
    if (!rc && !scores && !g_stop && g_dr && !one_mode()) { /* drafting: he_draft.h */
        uint32_t *txt = malloc(((size_t)KV_CAP + 64u) * 4u), k[DR_M + 1], t; dr_cand p[64]; double td = 0; if (!txt) rc = 1;
        else { memcpy(txt, g_ids, (size_t)g_nids * 4u); dc_reset(); dr_reset(pre.at); dr_read(pos); if (dr_context(pos)) rc = 1; const uint32_t m = rc ? 0u : dr_dist(sh->scores, sh->high, nv, p); if (!m) rc = 1; else { t = dr_draw(p, m); td = us(); int have = 1, i = 0; k[0] = t;
            while (!rc) { /* k[i .. have - 1] are written and not printed; the last is not read by the target */
                for (; i < have; i++) { t = k[i]; out_ids[n++] = t; if (!he.ignore_eos && he_vocab_is_eog(he.v, t)) { why = "end of text"; break; }
                    char b[512]; const int32_t q = he_vocab_piece(he.v, t, he.special, b, sizeof b); if (q > 0 && (fwrite(b, 1, (size_t)q, he.out) != (size_t)q || fflush(he.out))) { why = "output closed"; break; }
                    if (n >= max) { why = "token limit"; break; } txt[pos + (uint32_t)i] = t; }
                if (i < have || g_stop) { if (g_stop) why = "interrupted"; break; }
                pos += (uint32_t)have - 1u; if (pos + 2u >= g_ctx) { why = "context full"; break; }
                have = dr_step(txt, pos, k[have - 1], k); if (have < 0) rc = 1; i = 0; pos++; }
            } }
        if (td > 0) dr_report(n, us() - td);
        free(txt);
    } else
#endif
    if (!rc && !scores && !g_stop && !one_mode()) for (;;) {
        uint32_t t = sh->top; if (he.temp > 0 ? he_sample(sh->scores, nv, he.temp, he.top_p, (double)(he_rand() >> 11) * 0x1p-53, &t) : (t >= nv || !isfinite(sh->scores[t]))) { printf("unusable scores at position %u\n", pos); rc = 1; break; }
        out_ids[n++] = t; if (!he.ignore_eos && he_vocab_is_eog(he.v, t)) { why = "end of text"; break; }
        char b[512]; const int32_t q = he_vocab_piece(he.v, t, he.special, b, sizeof b); if (q > 0 && (fwrite(b, 1, (size_t)q, he.out) != (size_t)q || fflush(he.out))) { why = "output closed"; break; }
        if (g_stop) { why = "interrupted"; break; } if (n >= max) { why = "token limit"; break; } if (pos >= KV_CAP) break;
        if (tokens_in(&t, 1, pos, 1)) { rc = 1; break; } pos++; }
    t3 = us(); if (n) { fputc('\n', he.out); fflush(he.out); }
    if (profile && !rc) { FILE *f = fopen(profile, "wbx"); const uint32_t rows = pos > prof_from() ? pos - prof_from() : 0u, h[8] = { 0x464F5250u, rows, SC3_PF_LAYERS, SC3_CHAIN_STAGES, SC3_PF_SLOTS, SC3_PF_F, prof_from(), NS == 2 ? 0u : (uint32_t)NS }; /* 'PROF', tokens, ..., sessions (0: two), then per token and session: f64 DSP us, u32 ticks[layers][stages], u32 counters[slots][fields] */
        int bad = !f || fwrite(h, 4, 8, f) != 8; for (uint32_t t = 0; !bad && t < rows && t < 1024u; t++) for (int k = 0; k < NS; k++) bad |= fwrite(&sh->prof_us[k][t], 8, 1, f) != 1 || fwrite(sh->prof[k][t], sizeof sh->prof[0][0], 1, f) != 1;
        if (f) bad |= fclose(f) != 0;
        if (bad) { refuse("--profile: cannot write %s", profile); rc = 1; } }
    if (sf && fclose(sf)) { refuse("--scores: disk full"); rc = 1; }
    if (picks_close() || (g_times && fclose(g_times))) { refuse("test output: disk full"); rc = 1; }
    ssd_idle(); pre_end(); ea_end(); gap_line(); he.clean = !session_close(); g_armed = 0;
    if (rc) fprintf(stderr, "quasar_gen: the engine failed\n");
    if (ids) { fprintf(stderr, "prompt_ids="); for (uint32_t i = 0; i < g_nids; i++) fprintf(stderr, "%s%u", i ? "," : "", g_ids[i]); fprintf(stderr, "\nids="); for (uint32_t i = 0; i < n; i++) fprintf(stderr, "%s%u", i ? "," : "", out_ids[i]); fputc('\n', stderr); }
    if (!rc && !quiet) { fprintf(stderr, "[loaded in %.1f s; %u prompt tokens in %.2f s (%.1f ms each on the DSP)", (t1 - t0) / 1e6, g_nids, (t2 - t1) / 1e6, dsp_p / 1e3 / g_nids); if (n > 1) fprintf(stderr, "; %u generated at %.1f tokens/s (%.1f ms each, %.1f on the DSP)", n, 1e6 * (n - 1) / (t3 - t2), (t3 - t2) / 1e3 / (n - 1), t_dsp / 1e3 / (n - 1)); fprintf(stderr, "; stopped: %s", scores ? "scores written" : why); if (he.temp > 0) fprintf(stderr, "; seed %llu", (unsigned long long)seed); fprintf(stderr, "]\n"); }
    rc = finish(rc); ssd_end(); he_vocab_close(he.v); sc3_ple_close(&ple); return rc ? rc : !strcmp(why, "interrupted") ? 130 : 0;
}
