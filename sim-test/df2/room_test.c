/* room.sh: which requests may follow a checked draft? The engine's own sc3_draft_take and sc3_draft_room (cut out by room.py) and the two lines that call them, with random requests in the order in which a session gets
 * them. The list of GDN updates must never hold more than SC3_GDN_LAZY_T tokens, a single token must find a free place, and every accepted token must be counted once: in the list or in the state. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdatomic.h>
#include "sc3_session_layout.h"
#define SC3_GDN_LAZY_T 8u
#define NL 5u
#define FARF(...) (void)0
struct sc3_gdn_lazy { uint32_t n, cap; };
struct sc3_ctx { struct { uint32_t pos, n; } draft; uint32_t draft_full, draft_on; atomic_uint pool_active; const struct sc3_header *hdr; uint8_t *w_base, *arena_base[4]; __fp16 *draft_conv; struct sc3_gdn_lazy *gdn_lazy, L[NL]; };
static uint32_t state[NL], bad; /* tokens in each layer's state */
static struct sc3_gdn_lazy *sc3_gdn_lazy_of(struct sc3_ctx *c, const struct sc3_gdn_layer *gl) { return &c->L[gl - (const struct sc3_gdn_layer *)(c->w_base + c->hdr->gdn_tab_off)]; }
static void sc3_gdn_lazy_take(struct sc3_gdn_lazy *z, uint32_t n) { z->n = n; }
static int sc3_gdn_lazy_settle_all(struct sc3_ctx *c) { for (uint32_t i = 0; i < NL; i++) { state[i] += c->L[i].n; c->L[i].n = 0; } return 0; }
static void sc3_moe_pool_wake(struct sc3_ctx *c) { (void)c; }
static int sc3_main_hvx_enter(struct sc3_ctx *c) { (void)c; return 0; }
static void sc3_main_hvx_exit(struct sc3_ctx *c) { (void)c; }
static void sc3_ppl_keep_take(float *a, const __fp16 *b, uint32_t n) { (void)a; (void)b; (void)n; }
#include "room_code.inc"
static struct sc3_header H; static struct sc3_gdn_layer T[NL];
int main(void) {
    static struct sc3_ctx C, *c = &C; H.gdn_n_layers = NL; H.gdn_tab_off = 0; C.hdr = &H; C.w_base = (uint8_t *)T; C.gdn_lazy = C.L; uint32_t hit = 0, singles = 0;
    for (uint32_t run = 0; run < 4000 && bad < 5; run++) { srand(run); uint32_t at = 100, asked = 0, M = 0; const uint32_t drafter = run & 1u, most = 2u + run / 2u % 7u; /* tokens a check: 2 to 8 */
        memset(&c->draft, 0, sizeof c->draft); c->draft_full = 0; for (uint32_t i = 0; i < NL; i++) { c->L[i] = (struct sc3_gdn_lazy){ 0, 1u + i }; state[i] = at; }
        for (uint32_t step = 0; step < 300; step++) { struct sc3_req req; memset(&req, 0, sizeof req); const int away = 0, soon = 0, seq_ok = 1; const uint32_t was = c->draft.n; uint32_t kind = (uint32_t)rand() % 10u; /* what comes: 0-3 single, 4-7 check, 8 batch, 9 only context */
            if (M) { at += rand() % 3 ? M : 1u + (uint32_t)rand() % M; M = 0; } /* the target decides: all stay, or fewer */
            const uint32_t full = was && at == c->draft.pos + was && was == 8u;
#ifdef SC3_DFLASH2
            if (drafter && rand() % 4) { /* the drafter: context first, then, mostly, a proposal */
                for (int p = 0; p < 2; p++) { req.op = SC3_OP_QWEN4_DRAFT; req.pos = at; req.token = p ? 5u + 256u : 256u; if (p && rand() % 5 == 0) break;
                    CALLS
                    asked += p; } }
#endif
            memset(&req, 0, sizeof req); req.pos = at;
            if (kind < 4u || kind == 9u) { req.op = SC3_OP_QWEN4_CHAIN; CALLS
                singles++; hit += full; for (uint32_t i = 0; i < NL; i++) { struct sc3_gdn_lazy *z = &c->L[i]; if (z->n >= SC3_GDN_LAZY_T) { if (!bad++) printf("FAIL run %u step %u: a single token finds %u tokens in the list (check of %u, all kept: %u, drafter %u)\n", run, step, z->n, was, full, drafter); break; }
                    if (z->n + 1u >= z->cap) { state[i] += z->n + 1u; z->n = 0; z->cap = SC3_GDN_LAZY_T; } else z->n++; } if (bad >= 5) break; at++;
            } else { req.op = SC3_OP_QWEN4_CHAIN_BATCH; CALLS
                if (kind == 8u) { sc3_gdn_lazy_settle_all(c); const uint32_t n = 9u + (uint32_t)rand() % 40u; for (uint32_t i = 0; i < NL; i++) state[i] += n; at += n; }
                else { M = 2u + (uint32_t)rand() % (most - 1u); sc3_gdn_lazy_settle_all(c); c->draft.pos = at; c->draft.n = M; } } /* the check folds what waits into the state; its own tokens wait */
            for (uint32_t i = 0; i < NL && !M; i++) if (state[i] + c->L[i].n != at) { if (bad++ < 3) printf("FAIL run %u step %u: %u tokens counted, the text has %u\n", run, step, state[i] + c->L[i].n, at); break; } } }
    printf("%s: %u single tokens, %u right after a check of 8 with all kept\n", bad ? "FAIL" : "PASS", singles, hit); return bad != 0; }
