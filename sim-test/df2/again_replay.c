/* again_replay.c PROMPT.pids TEXT.log [DRAFTER.log]: what drafts from the text itself (dc_* of he_draft.h) would have brought on a recorded answer. A guess stays exactly when it is the token that was
 * written: over many tokens that is how often it stays in a new answer, too. Where the drafter is asked, it brings what it brought in DRAFTER.log (QUASAR_DFLASH_LOG), step by step in turn.
 * ms: always the times of 2026-12-27 (DC_MS), so that the rules of QUASAR_DRAFT_RULE (0 or 1, one at a time) can be compared; how long the drafter's own drafts are comes from DRAFTER.log and does not change. Prints: tokens, ms a token with the drafter alone, with both, with the text alone, single; steps from the text, guesses in them and share kept */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
enum { DR_M = 8 };
static struct { uint32_t most; } dr = { 5 }; static struct { void *v; } he; static int he_vocab_is_eog(void *v, uint32_t x) { (void)v; return x == 248046 || x == 248044; }
static int g_near_dsp = 81; /* the prices of the X2 Elite */
#include "again_part.h"
static uint32_t t[1 << 18]; static int st[1 << 16][2]; static int ns;
int main(int c, char **v) {
    uint32_t n = 0, x; FILE *f = fopen(v[1], "r"); char line[4096]; while (f && fscanf(f, "%u%*[, \n]", &x) == 1) t[n++] = x; if (f) fclose(f);
    f = fopen(v[2], "r"); if (!f) return 2; uint32_t first = 0, last = 0; int o; unsigned p, k, a; while (fgets(line, sizeof line, f)) { if (sscanf(line, "%u %u %u%n", &p, &k, &a, &o) != 3) continue; if (!first) { first = p; if (p >= n) t[p] = ~0u; } char *s = line + o; uint32_t q = p + 1; int m; while (sscanf(s, "%u%n", &x, &m) == 1) { t[q++] = x; s += m; } last = q; } fclose(f);
    f = fopen(c > 3 ? v[3] : v[2], "r"); while (fgets(line, sizeof line, f)) if (sscanf(line, "%u %u %u", &p, &k, &a) == 3) { st[ns][0] = (int)k; st[ns++][1] = (int)a + 1; } fclose(f);
    double ms[4] = {0}; uint32_t tok[4] = {0}, again = 0, ahead = 0, stay = 0;
    for (int mode = 0; mode < 4; mode++) { dr.most = mode < 2 ? 5 : 0; unsetenv("QUASAR_DRAFT_AGAIN"); dc_reset(); int s = 0;
        for (uint32_t pos = first; pos + 9 < last;) { uint32_t d[DR_M], like = 0, g = mode == 1 || mode == 2 ? dc_take(t, pos, t[pos], 7, d, &like) : 0, got;
            if (g) { uint32_t i = 0; while (i < g && d[i] == t[pos + 1 + i]) i++; got = i + 1; ms[mode] += DC_MS[g + 1] + .1 + DC_PICK * g; dc_learn(like, g, i); if (mode == 1) { again++; ahead += g; stay += i; } }
            else { const int *q = st[s++ % ns]; const uint32_t kk = mode < 2 ? (uint32_t)q[0] : 0; got = mode < 2 ? (uint32_t)q[1] : 1; const double w = dc_check(kk + 1) + (dc_rule ? (mode < 2 ? DC_DRAFTER : .1) + DC_PICK * kk : (mode < 2 ? 5. : 1.) + .4 * kk); ms[mode] += DC_MS[kk + 1] + (mode < 2 ? DC_DRAFTER : .1) + DC_PICK * kk; dc.got = .9 * dc.got + got; dc.cost = .9 * dc.cost + w; }
            pos += got; tok[mode] += got; } }
    printf("%5u tokens | drafter %5.1f | both %5.1f | text alone %5.1f | single %5.1f tok/s | from the text %4u steps x %.2f, %3.0f %% kept\n", tok[3], 1e3 * tok[0] / ms[0], 1e3 * tok[1] / ms[1], 1e3 * tok[2] / ms[2], 1e3 * tok[3] / ms[3], again, (double)ahead / (again + !again), 100. * stay / (ahead + !ahead)); return 0; }
