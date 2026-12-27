/* Which workspaces of the work area lie where: everything that Quasar's code reaches from kv_k_off on must end before the next region, and everything behind must keep its distances.
 * run.sh compiles it with the engine's switches; -DLESS=n plants a fault: n bytes fewer for the workspaces. */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "sc3_session_layout.h"
#ifndef LESS
#define LESS 0
#endif
static int bad; static uint64_t most;
#define END(what, end) do { const uint64_t e_ = (end); if (e_ > most) most = e_; if (e_ > room) { printf("FAIL %s ends at %llu, %llu there\n", what, (unsigned long long)e_, (unsigned long long)room); bad++; } } while (0)
int main(void) {
    for (int k = 0; k < 2; k++) {
        const uint32_t voc = k ? 262144u : 248320u; static struct sc3_header hd; struct sc3_header *h = &hd; memset(h, 0, sizeof hd); h->vocab = voc; h->kv_k_off = SC3_S_KV_K_OFF; h->ma_flags = SC3_MA_FLAG_CHAIN | SC3_MA_FLAG_S_LEAN;
        if (SC3_S_CUT(h) != SC3_S_LEAN_CUT) { printf("FAIL not lean\n"); bad++; }
        h->ma_flags = SC3_MA_FLAG_S_LEAN; if (SC3_S_CUT(h)) { printf("FAIL lean without chained layers\n"); bad++; } h->ma_flags = SC3_MA_FLAG_CHAIN; if (SC3_S_CUT(h)) { printf("FAIL lean without its flag\n"); bad++; }
        const uint64_t room = SC3_S_LEAN_V - LESS; most = 0;
        END("the step's workspace", h->kv_k_off + 115328ull); END("the mix", SC3_HC_WS_OFF(h) + SC3_HC_WS_BYTES); END("residual", SC3_HC_RES_OFF(h) + 32768u); END("engram rows", SC3_PLE_IN2_OFF(h) + 8192u);
        END("times", SC3_CHAIN_TICKS_OFF(h) + SC3_CHAIN_MAX * SC3_CHAIN_STAGES * 4u); END("GDN loop", SC3_GDN_TL_OUT_OFF(h) + SC3_GDN_TL_MAX_M * 8192ull); END("experts' loop", h->kv_k_off + (uint64_t)SC3_MOE_TL_BYTES);
        for (int i = 0; i < 4; i++) END("a token's workspace", SC3_GDN_TOK_WS_OFF(h, i) + 115328u);
        END("second token, attention", SC3_FA_TOK_QN_OFF(h) + 8192u); END("second token, chain", SC3_CHAIN_TOK_Y_OFF(h) + SC3_CHAIN_TOK_BYTES); END("second token, mix", SC3_HC_TOK_OFF(h) + SC3_HC_TOK_BYTES); END("second token, scores", SC3_HEAD_TOK_OFF(h) + voc * 4ull);
        printf("vocabulary %u: %llu of %u bytes used\n", voc, (unsigned long long)(most - h->kv_k_off), SC3_S_LEAN_K - LESS); }
    struct { uint32_t a, canon, bytes; const char *n; } r[16] = { [0] = { 0, SC3_S_KV_TABLE_OFF, SC3_S_KV_TABLE_BYTES, "" }, [1] = { 0, SC3_S_KV_K_OFF, SC3_KV_PLANE_BYTES, "" }, [2] = { 0, SC3_S_KV_V_OFF, SC3_KV_PLANE_BYTES, "" }, [3] = { 0, SC3_S_STAGE_OFF, SC3_S_STAGE_BYTES, "" }, [5] = { 0, SC3_S_X_OFF, 8192u, "" }, [6] = { 0, SC3_S_STAGE_EMB_OFF, 8192u, "" }, [7] = { 0, SC3_S_XFIN_OFF, 8192u, "" }, [8] = { 0, SC3_S_LOGITS_OFF, 8u, "" } };
    static struct sc3_header hd; hd.ma_flags = SC3_MA_FLAG_CHAIN | SC3_MA_FLAG_S_LEAN; SC3_S_LEAN_REGS(&hd, r)
    static const int o[] = { 0, 1, 2, 3, 5, 6, 7, 8 }; for (int i = 1; i < 8; i++) if (r[o[i]].canon != r[o[i - 1]].canon + r[o[i - 1]].bytes || (r[o[i]].canon & 4095u) != ((uint32_t[]){ SC3_S_KV_TABLE_OFF, SC3_S_KV_K_OFF, SC3_S_LEAN_V, SC3_S_LEAN_STAGE, SC3_S_X_OFF, SC3_S_STAGE_EMB_OFF, SC3_S_XFIN_OFF, SC3_S_LOGITS_OFF }[i] & 4095u)) { printf("FAIL region %d\n", o[i]); bad++; }
    printf("cut %u bytes\nEXTENTS %s\n", SC3_S_LEAN_CUT, bad ? "FAIL" : "PASS"); return bad != 0;
}
