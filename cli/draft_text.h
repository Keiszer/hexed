#ifndef DRAFT_TEXT_H
#define DRAFT_TEXT_H
/* Drafts from the text itself: what followed the last place that ends as the text does now. For every engine: cli/quasar/he_draft.h, cli/steps/steps_serve.h */
#include <stdint.h>
enum { DC_N = 7, DC_MOST = 64 };
static int dc_class(uint32_t n) { return n < 3u ? 0 : n < 4u ? 1 : n < 6u ? 2 : n < 9u ? 3 : n < 16u ? 4 : n < 32u ? 5 : 6; }
/* the longest run (up to DC_MOST, 2 or more; of equals the last) that ends before the text's end and equals its end, known included. at: where it goes on */
static uint32_t dc_find(const uint32_t *txt, uint32_t pos, uint32_t known, uint32_t *at) {
    uint32_t best = 1; if (pos < 2u) return 0; const uint32_t before = txt[pos - 1u];
    for (uint32_t e = pos - 1u; e >= 1u; e--) { if (txt[e] != known || txt[e - 1u] != before) continue; uint32_t n = 2; while (n < DC_MOST && n <= e && txt[e - n] == txt[pos - n]) n++; if (n > best) { best = n; *at = e + 1u; if (n == DC_MOST) break; } }
    return best > 1u ? best : 0u;
}
/* hit, all: how often such a token stayed, by the length of what is alike: a careful guess at first, then what this answer shows */
static void dc_begin(double *hit, double *all) { static const double a[DC_N] = { .10, .25, .40, .55, .72, .88, .95 }; for (int i = 0; i < DC_N; i++) { all[i] = 4; hit[i] = 4 * a[i]; } }
static void dc_seen(double *hit, double *all, uint32_t like, uint32_t k, uint32_t kept) { for (uint32_t i = 0; i < k && i <= kept; i++) { const int c = dc_class(like + i); all[c] = .97 * all[c] + 1; hit[c] = .97 * hit[c] + (i < kept); } }
#endif
