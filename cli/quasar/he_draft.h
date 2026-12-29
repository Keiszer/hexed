/* Drafting with DFlash2 (engines with SC3_DFLASH2 and SC3_PP_SMALL; off unless QUASAR_DFLASH names the file of df2_pack.c). Included twice by quasar_gen.c: first what the second session does, then,
 * with HE_DRAFT_LOOP, the first one's loop.
 * A step: the drafter proposes tokens behind the known one, tokens are drawn from its 16 candidates with the selector's bonus, as long as they are likely enough to be accepted; the target reads the
 * known token and the draft in one request with scores for each; a drafted token x stays with min(1, p(x) / q(x)), and the first that does not is replaced by one drawn from what p has more than q.
 * Where the text repeats something that stands in it already, the draft is taken from there, without the drafter. So the text has the target's own probabilities, whatever the drafter does. What rejected tokens left is taken back by the position of the next request. */
#ifndef HE_DRAFT_LOOP
#if defined SC3_DFLASH2 && defined SC3_PP_DRAFT
#define HE_DRAFT 1
enum { DR_M = 8, DR_K = 16, DR_R = 256, DR_MASK = 248077 /* of version 1 files, which do not say it */ };
static struct dr_shared { uint32_t n, M, pos, from; double us, at[4]; /* when session 1 had woken up, sent its request, had the answer, was done */ float emb[2][2048]; uint32_t ids[DR_M][DR_K]; float score[DR_M][DR_K], gate[DR_M][DR_R]; } *g_dr; /* shared: a drafting request and its answer */
static const float *dr_turns(uint32_t p) { /* cosines and sines of place p: kept for 64 places, because a step uses most of the last one's again and the next ones are made ahead (dr_ahead), while the check is at work */
    static float t[64][128], f[64]; static uint32_t at[64]; float *const v = t[p % 64u]; if (at[p % 64u] == p + 1u) return v;
    if (f[0] == 0.f) for (int j = 0; j < 64; j++) f[j] = (float)pow(1e7, -j / 64.0);
    for (int j = 0; j < 64; j++) { const double a = (double)p * f[j]; v[j] = (float)cos(a); v[64 + j] = (float)sin(a); } at[p % 64u] = p + 1u; return v; }
static void dr_ahead(void) { for (uint32_t i = 0; i < 2u * DR_M; i++) (void)dr_turns(g_dr->pos + i); }
static int dr_child(struct sc3_rsp *rsp) { /* in the session with the output layer. As the other packets: the status */
    static struct he_est ests[DR_M + 1];
    g_dr->at[0] = us(); uint8_t *io = df2_own >= 0 ? ar[df2_own] + (SC3_DF2_IO_OFF(H) - SC3_DF2_TAP_OFF(H)) : S.b[3] + SC3_DF2_IO_OFF(H); const uint32_t n = g_dr->n, M = g_dr->M; memcpy(io, ar[df2_ar], 4096); memcpy(io + SC3_DF2_IO_EMB, g_dr->emb, sizeof g_dr->emb);
    float *cs = (float *)(io + SC3_DF2_IO_CS); for (uint32_t i = 0; i < n + M; i++) memcpy(cs + i * 128u, dr_turns(g_dr->pos - n + i), 512);
    struct sc3_req q = { .seq = S.seq++, .op = SC3_OP_QWEN4_DRAFT, .flags = (uint32_t)df2_ar, .magic = SC3_MAGIC_PKT, .token = M + 256u * n, .pos = g_dr->pos, .R = g_dr->from }; uint32_t fl = 0, nb = 0, len = 0; memset(rsp, 0, sizeof *rsp); const double t0 = us();
    struct he_est *const est = &ests[M]; const double due = g_fast ? est_get(est) : 0; g_woken = 0; g_dr->at[1] = t0; int late = 0, rc = dspqueue_write(S.q, 0, 0, NULL, sizeof q, (const uint8_t *)&q, 2000000u);
    if (!rc) { rc = AEE_EWOULDBLOCK; if (due > 0) { sleep_until(t0 + est_sleep(due)); for (late = 1; (rc = dspqueue_read_noblock(S.q, &fl, 0, &nb, NULL, sizeof *rsp, &len, (uint8_t *)rsp)) == AEE_EWOULDBLOCK && us() - t0 < est_watch(due); late = 0) relax(); }
        if (rc == AEE_EWOULDBLOCK) rc = dspqueue_read(S.q, &fl, 0, &nb, NULL, sizeof *rsp, &len, (uint8_t *)rsp, 20000000u); }
    { static int fd = -2; if (fd == -2) { const char *e = getenv("QUASAR_DFLASH_TAPS"); fd = e ? open(e, O_WRONLY | O_CREAT | O_TRUNC, 0600) : -1; } /* tests: what the drafter reads from the target, SC3_DF2_TAP_ROW bytes at place p of the file for the token at p; FILE.ids: the tokens (dr_step). For sim-test/df2/ref.cpp */
      if (fd >= 0) for (uint32_t p = g_dr->pos - n; p < g_dr->pos; p++) if (pwrite(fd, io - SC3_DF2_IO_OFF(H) + SC3_DF2_TAP_OFF(H) + (p % 2048u) * SC3_DF2_TAP_ROW, SC3_DF2_TAP_ROW, (off_t)(p * SC3_DF2_TAP_ROW)) != (ssize_t)SC3_DF2_TAP_ROW) { printf("cannot write the taps\n"); close(fd); fd = -1; break; } }
    if (rc || len != sizeof *rsp) { printf("TRANSPORT_FAIL draft rc=%d\n", rc); lost(); }
    g_dr->at[2] = us(); est_put(est, g_dr->at[2] - t0, late && est_sleep(due) > 0); g_dr->us = (double)rsp->dsp_ticks / 19.2;
    if (!rsp->status && M) { memcpy(g_dr->ids, io + SC3_DF2_IO_IDS, M * sizeof g_dr->ids[0]); memcpy(g_dr->score, io + SC3_DF2_IO_SCORE, M * sizeof g_dr->score[0]); memcpy(g_dr->gate, io + SC3_DF2_IO_GATE, M * sizeof g_dr->gate[0]); }
    g_dr->at[3] = us(); return rsp->status;
}
#endif
#elif defined HE_DRAFT
typedef struct { uint32_t id; float p; } dr_cand;
/* ctx: tokens before it are in the drafter's own context, from `from` on. The target's inner values, which it is made of, are there for the last 2,048 tokens this session read: from seen on, as
 * long as nothing up to `far` was written over them. Another conversation, or going back, makes a new beginning: at most 128 short requests, about 60 ms */
static struct { uint32_t nv; const uint16_t *pre, *suc; double sharp, sharps[8], first, limit; int nsharp; uint32_t most, topk, ctx, from, seen, far; void *z; FILE *log; int again; } dr;
static void dr_reset(uint32_t at) { dr.ctx = dr.from = dr.seen = dr.far = at; }
static void dr_read(uint32_t to) { if (to > dr.far) dr.far = to; } /* tokens up to there were read, rejected ones included */
static uint32_t dr_low(void) { return dr.far > dr.seen + 2048u ? dr.far - 2048u : dr.seen; }
static void dr_back(uint32_t at) { if (at < dr_low()) dr_reset(at); else if (at < dr.ctx) { if (dr.ctx > dr.from + 2048u) dr.from = dr.ctx = dr_low(); else dr.ctx = at; } } /* the text goes on at `at`, unchanged before it */
static struct { uint32_t steps, single, drafted, kept, hist[DR_M + 1], again, ahead, stay; double draft, dsp, check, pick, all; } ds; /* again: steps with a draft from the text itself, ahead: tokens in them, stay: kept */
/* Drafts from the text itself: what followed the last place that ends as the text does now. hit, all: how often such a token stayed, by the length of what is alike; it begins with a careful guess and learns
 * during an answer (chosen by replaying recorded texts). got, cost: what the drafter's steps brought lately, in tokens and in the ms they are known to take. Nothing measured goes in: with the same seed the same text comes out */
enum { DC_N = 7, DC_MOST = 64 };
/* What requests take, in ms, fitted on each NPU: a single token, a check of n tokens (base + each n), the drafter. X2 Elite: nine runs at full clock, 2026-12-26, within 5 %. 8 Elite (AYN Odin 3, IQ2_XXS, four sessions): 208 checks, 2026-12-28 */
static const struct dc_costs { double one, base, each, draft, worth; } dc_x2 = { 26.2, 26., 5.1, 5., 5.4 }, dc_v79 = { 41.5, 41.9, 6.1, 7.5, 6.1 + .3 },
    dc_v73 = { 63., 73., 13.3, 8.2, 13.3 + .3 }; /* Snapdragon X (Yoga Slim 7x, IQ3_S, seven sessions, 1,402 MHz): 87 checks of 3 to 8 tokens, 2026-12-29 */
#define DC_NOW (g_near_dsp == 79 ? &dc_v79 : g_near_dsp == 73 ? &dc_v73 : &dc_x2)
#define DC_WORTH (DC_NOW->worth) /* each + .3, written out: 5.1 + .3 is not 5.4 in a double. ms that one more guess costs: it has to bring more than the same time does otherwise */
static struct { double hit[DC_N], all[DC_N], got, cost, sgot, scost, was, thought, tried; int off; } dc; /* sgot, scost: tokens and ms of all steps lately; tried, was, thought: guesses of the drafter lately, those that stayed, and how many should have */
/* QUASAR_DRAFT_RULE, how long a draft gets: 0 as fitted on 2026-12-26 (fixed limits); 1 what requests take today, and a guess has to bring more than its time does otherwise, by how often
 * guesses stay in this answer. On 13 recorded answers 0.35 % faster than 0, calculated; without what the answer shows it was 1.4 % slower. Several by commas: answers in turns. All of it is calculated from fixed times, the certainties and earlier tokens, never from the guess itself: the text keeps the target's
 * probabilities, and the same seed gives the same text */
static int dc_rule;
/* ms of a request with 1 to 8 tokens: medians of 5,300 steps in 32 real answers with two stages and early requests, 2026-12-27 (IQ3_S, X2 Elite, up to 5 GHz); from 2 on by comparing neighbouring steps */
static const double dc_ms_x2[DR_M + 1] = { 0, 22.6, 31.6, 35.0, 38.3, 42.2, 45.2, 49.6, 56. };
/* 8 Elite: from dc_v79, not measured one by one */
static const double dc_ms_v79[DR_M + 1] = { 0, 41.5, 54.1, 60.2, 66.3, 72.4, 78.5, 84.6, 90.7 };
/* Snapdragon X: medians of those checks; 2 tokens from base and each */
static const double dc_ms_v73[DR_M + 1] = { 0, 63., 99.6, 112.2, 125.6, 139.2, 151.3, 162.6, 180. };
#define DC_MS (g_near_dsp == 79 ? dc_ms_v79 : g_near_dsp == 73 ? dc_ms_v73 : dc_ms_x2)
#define DC_DRAFTER (g_near_dsp == 79 ? 4.8 : g_near_dsp == 73 ? 8.2 : 4.6) /* ms of the drafter in rule 1 */
#define DC_PICK .1     /* and of choosing, a guess */
static void dc_which(void) { static int v[8], n; static uint32_t at; if (!n) { const char *e = getenv("QUASAR_DRAFT_RULE"); char *z; while (e && *e && n < 8) { const long x = strtol(e, &z, 10); if (z == e) break; v[n++] = x == 1; if (*z != ',') break; e = z + 1; } if (!n) v[n++] = 0; } dc_rule = v[at++ % (uint32_t)n]; }
/* one more guess? f: how likely it stays together with all before it, k: guesses so far. Yes if some number of further ones brings more tokens than the time they take brings otherwise */
static int dc_go(double f, uint32_t k, uint32_t most) {
    const double ms = dc.scost / dc.sgot, next = (dc.was + 12 * .7) / (dc.tried + 12); /* how often one behind it stays */ double sum = 0; for (uint32_t m = k + 1u; m <= most && m < DR_M; m++) { sum += f; f *= next; if (sum * ms >= DC_MS[m + 1u] - DC_MS[k + 1u] + DC_PICK * (m - k)) return 1; } return 0; }
static double dc_sure(double c) { c *= (dc.was + 12) / (dc.thought + 12); return c < .98 ? c : .98; }
static void dc_judged(const double *c, uint32_t k, uint32_t kept) { for (uint32_t i = 0; i < k && i <= kept; i++) { dc.tried = .97 * dc.tried + 1; dc.thought = .97 * dc.thought + c[i]; dc.was = .97 * dc.was + (i < kept); } }
static void dc_reset(void) { static const double a[DC_N] = { .10, .25, .40, .55, .72, .88, .95 }; for (int i = 0; i < DC_N; i++) { dc.all[i] = 4; dc.hit[i] = 4 * a[i]; } dc_which(); dc.was = dc.thought = dc.tried = 0; dc.got = dr.most ? 4 * 2.6 : 4; dc.cost = 4 * (dc_rule ? dr.most ? g_near_dsp == 79 ? 62. : g_near_dsp == 73 ? 120. : 42. : DC_MS[1] : dr.most ? g_near_dsp == 79 ? 69. : g_near_dsp == 73 ? 130. : 49. : g_near_dsp == 79 ? 41.5 : g_near_dsp == 73 ? 63. : 26.); dc.sgot = 4 * dc.got; dc.scost = 4 * dc.cost; const char *e = getenv("QUASAR_DRAFT_AGAIN"); dc.off = e && !atoi(e); }
static int dc_class(uint32_t n) { return n < 3u ? 0 : n < 4u ? 1 : n < 6u ? 2 : n < 9u ? 3 : n < 16u ? 4 : n < 32u ? 5 : 6; }
static double dc_check(uint32_t n) { return dc_rule ? DC_MS[n < DR_M ? n : DR_M] : n < 2u ? DC_NOW->one : DC_NOW->base + DC_NOW->each * n; } /* ms of a request with n tokens */
/* the longest run (up to DC_MOST, 2 or more; of equals the last) that ends before the text's end and equals its end, known included. at: where it goes on */
static uint32_t dc_find(const uint32_t *txt, uint32_t pos, uint32_t known, uint32_t *at) {
    uint32_t best = 1; if (pos < 2u) return 0; const uint32_t before = txt[pos - 1u];
    for (uint32_t e = pos - 1u; e >= 1u; e--) { if (txt[e] != known || txt[e - 1u] != before) continue; uint32_t n = 2; while (n < DC_MOST && n <= e && txt[e - n] == txt[pos - n]) n++; if (n > best) { best = n; *at = e + 1u; if (n == DC_MOST) break; } }
    return best > 1u ? best : 0u;
}
/* how many tokens to take from there: as long as all of them together are likely enough to stay; 0 if the drafter promises more */
static uint32_t dc_take(const uint32_t *txt, uint32_t pos, uint32_t known, uint32_t most, uint32_t *d, uint32_t *like) {
    uint32_t at = 0, k = 0; const double extra = dc_rule ? .1 : 1., pick = dc_rule ? DC_PICK : .3; if (dc.off || !most || !(*like = dc_find(txt, pos, known, &at))) return 0; double f = 1, sum = 1;
    for (; k < most && at + k <= pos; k++) { const int c = dc_class(*like + k); f *= dc.hit[c] / dc.all[c]; if (f < (dc_rule ? DC_PICK + (k ? dc_check(k + 2u) - dc_check(k + 1u) : 3.4) : DC_WORTH) * dc.got / dc.cost) break; const uint32_t x = at + k == pos ? known : txt[at + k]; sum += f; d[k] = x; if (he_vocab_is_eog(he.v, x)) { k++; break; } }
    return k && sum / (dc_check(k + 1u) + extra + pick * k) > 1.05 * dc.got / dc.cost ? k : 0u;
}
static void dc_learn(uint32_t like, uint32_t k, uint32_t kept) { for (uint32_t i = 0; i < k && i <= kept; i++) { const int c = dc_class(like + i); dc.all[c] = .97 * dc.all[c] + 1; dc.hit[c] = .97 * dc.hit[c] + (i < kept); } }
static float dr_bf(uint16_t v) { const uint32_t u = (uint32_t)v << 16; float f; memcpy(&f, &u, 4); return f; }
/* how likely a guess is to stay, by the drafter's highest q: 3,520 guesses in six answers at temperature 1, 2026-12-26. It is too sure of itself between .5 and .95 */
static double dr_stays(float q) { static const float e[] = { .3f, .4f, .5f, .6f, .7f, .9f, .999f }; static const double c[] = { .16, .30, .34, .46, .49, .54, .65, .94 }, o[] = { .22, .30, .37, .43, .48, .56, .67, .93 }; /* o: IQ2_XXS on the Odin, 24 answers of 400 tokens with drafts of 7, 2026-12-28 */ int i = 0; while (i < 7 && q >= e[i]) i++; return (g_near_dsp == 79 ? o : c)[i]; }
static uint32_t dr_mask = DR_MASK; /* the drafter's mask token, from its file */
static int dr_check(const char *p, uint32_t nv) { /* before anything is loaded: can this engine draft with the file? */
    uint8_t page[4096] = { 0 }; char why[200]; struct stat st; const int f = open(p, O_RDONLY); if (f < 0 || fstat(f, &st) || pread(f, page, sizeof page, 0) < 0) { if (f >= 0) close(f); return refuse("cannot read the drafter's file %s", p); } close(f);
    return df2_fit(page, (uint64_t)st.st_size, nv, DR_MASK, &dr_mask, why, sizeof why) ? 0 : refuse("cannot draft with %s: %s. Without drafting: --draft-max 0", p, why); }
static int dr_open(uint32_t nv) { /* the selector's codebooks stay with the processor: mapped from the drafter's own file. Without a drafter (QUASAR_DRAFT_TEXT alone) drafts come from the text only */
    const char *p = getenv("QUASAR_DFLASH_BOOKS"), *e; static char beside[PATH_MAX]; const char *own = getenv("QUASAR_DFLASH"); const size_t on = own ? strlen(own) : 0; if (!p && on > 4 && on < sizeof beside - 8 && !strcmp(own + on - 4, ".df2")) { snprintf(beside, sizeof beside, "%.*s.books", (int)on - 4, own); p = beside; } if (!p && own) return refuse("the drafter's file has to end in .df2, with a file .books beside it"); dr.nv = nv; dr.sharp = .8; if ((e = getenv("QUASAR_DFLASH_TEMP"))) { char *z; while (dr.nsharp < 8) { const double x = strtod(e, &z); if (z == e || x < .1 || x > 4) return refuse("QUASAR_DFLASH_TEMP: one to eight numbers from 0.1 to 4, by commas; several are used in turns, a step each"); dr.sharps[dr.nsharp++] = x; if (*z != ',') break; e = z + 1; } dr.sharp = dr.sharps[0]; }
    const int v79 = g_near_dsp == 79; /* one more token costs less there against the whole step: longer drafts, test/draft_rules.py, 24 answers: 37.4 instead of 36.3 tokens/s, calculated; flat between .25 and .4 for the first */
    dr.limit = (e = getenv("QUASAR_DFLASH_LIMIT")) ? atof(e) : v79 ? .22 : .25; dr.first = (e = getenv("QUASAR_DFLASH_FIRST")) ? atof(e) : v79 ? .3 : .4; /* best by calib.py: the table of five texts judged on the sixth, +1.4 % against .45 and .2 with the older table */ dr.most = (e = getenv("QUASAR_DFLASH_MOST")) ? (uint32_t)atoi(e) : v79 ? 7u : 5u; dr.topk = (e = getenv("QUASAR_DFLASH_TOPK")) ? (uint32_t)atoi(e) : 20u;
    if (dr.most > DR_M - 1u || dr.topk < 1u || dr.topk > 64u || NS < 2 || (own && NS != 2 && !df2_tail) || g_batch < 128u) return refuse("drafting: 0 (single tokens, chosen the same way) to 7 tokens, top-k 1 to 64, two sessions (without a drafter: two or more), prompt batches of at least 128");
    dr.again = dr.most > 0; if (!own) { dr.most = 0; if ((e = getenv("QUASAR_DFLASH_LOG")) && !(dr.log = fopen(e, "w"))) return refuse("cannot write %s", e); return 0; }
    const int f = open(p, O_RDONLY); struct stat s; if (f < 0 || fstat(f, &s) || s.st_size < 16) return refuse("cannot read %s", p);
    const uint8_t *m = mmap(NULL, (size_t)s.st_size, PROT_READ, MAP_PRIVATE, f, 0); close(f); if (m == MAP_FAILED) return refuse("cannot map %s", p);
    uint64_t hn; memcpy(&hn, m, 8); if (hn > 1u << 24 || hn + 8u > (uint64_t)s.st_size) return refuse("%s is no .safetensors file", p); char *j = malloc(hn + 1u); if (!j) return refuse("out of memory"); memcpy(j, m + 8, hn); j[hn] = 0;
    for (int i = 0; i < 2; i++) { const char *t = strstr(j, i ? "\"candidate_selector.successor_codebook.weight\"" : "\"candidate_selector.predecessor_codebook.weight\""); if (!t) t = strstr(j, i ? "\"candidate_selector.successor_codebook\"" : "\"candidate_selector.predecessor_codebook\"");
        const char *o = t ? strstr(t, "\"data_offsets\"") : NULL; unsigned long long a, b; if (!o || !(o = strchr(o, '[')) || sscanf(o, "[%llu ,%llu", &a, &b) != 2 || b - a != (uint64_t)nv * DR_R * 2u || 8u + hn + b > (uint64_t)s.st_size) { free(j); return refuse("%s: no codebook for %u tokens", p, nv); }
        *(i ? &dr.suc : &dr.pre) = (const uint16_t *)(m + 8 + hn + a); }
    free(j); if ((e = getenv("QUASAR_DFLASH_LOG")) && !(dr.log = fopen(e, "w"))) return refuse("cannot write %s", e);
    uint8_t raw[8192]; if (pread(emb_fd, raw, emb_row, (off_t)(emb_at + (uint64_t)dr_mask * emb_row)) != (ssize_t)emb_row) return refuse("the mask token has no embedding"); emb_conv(raw, g_dr->emb[1], 2048); return 0;
}
static int dr_ask(uint32_t n, uint32_t M, uint32_t pos) { /* n new tokens of context before pos, then a proposal of M - 1 behind the known one at pos */
    g_dr->n = n; g_dr->M = M; g_dr->pos = pos; g_dr->from = dr.from; sh->n = 1; sh->pos = pos; sh->head = 3; const double t0 = us(); say(&sh->go[1], ++n_go); static struct he_est wait[2]; if (await_soon(&sh->go[0], n_go, &wait[!M])) { printf("another session stopped\n"); return -1; }
    if (sh->status) { printf("draft of %u with %u at %u: status %d aux %u\n", M, n, pos, sh->status, sh->aux); return -1; } ds.dsp += g_dr->us; t_dsp += g_dr->us; if (M) { const double *const a = g_dr->at; dr_part_n++; dr_part[0] += a[0] - t0; for (int i = 1; i < 4; i++) dr_part[i] += a[i] - a[i - 1]; dr_part[4] += us() - a[3]; } return 0;
}
static int dr_context(uint32_t pos) { /* all but the last few tokens before pos become the drafter's context, of the last 2,048 */
    if (!dr.most) return 0;
    { uint32_t low = dr_low(); if (pos > low + 2048u) low = pos - 2048u; if (dr.ctx < low) dr.from = dr.ctx = low; }
    while (pos - dr.ctx > 8u) { const uint32_t n = pos - dr.ctx > 16u ? 16u : pos - dr.ctx; if (dr_ask(n, 0, dr.ctx + n)) return -1; dr.ctx += n; } return 0;
}
static int dr_cmp(const void *a, const void *b) { const float x = ((const dr_cand *)a)->p, y = ((const dr_cand *)b)->p; return x < y ? 1 : x > y ? -1 : 0; }
/* the target's choice: the best top-k, their softmax at the temperature, top-p of it; falling. 0: unusable scores */
static uint32_t dr_dist(const float *l, const float *high, uint32_t nv, dr_cand *c) {
    const uint32_t k = he.temp > 0 ? dr.topk : 1u; uint32_t n = 0; float low = -INFINITY;
    for (uint32_t b = 0; b < nv; b += 64u) { const uint32_t e = b + 64u < nv ? b + 64u : nv; const float m = high[b / 64u]; if (m != m) return 0; if (n == k && m <= low) continue;
        for (uint32_t i = b; i < e; i++) if (n < k || l[i] > low) { uint32_t j = n < k ? n++ : k - 1u; for (; j && c[j - 1u].p < l[i]; j--) c[j] = c[j - 1u]; c[j] = (dr_cand){ i, l[i] }; low = c[n - 1u].p; } }
    if (k == 1u) { c[0].p = 1.f; return 1u; }
    const float top = c[0].p; double sum = 0, g = 0; for (uint32_t i = 0; i < n; i++) sum += c[i].p = (float)exp((c[i].p - top) / he.temp);
    uint32_t m = 0; while (m < n) { g += c[m++].p; if (g >= he.top_p * sum) break; } for (uint32_t i = 0; i < m; i++) c[i].p = (float)(c[i].p / g); return m;
}
static double dr_u(void) { return (double)(he_rand() >> 11) * 0x1p-53; }
static uint32_t dr_draw(const dr_cand *c, uint32_t n) { double r = dr_u(), s = 0; for (uint32_t i = 0; i < n; i++) s += c[i].p; r *= s; uint32_t i = 0; for (; i + 1u < n; i++) { r -= c[i].p; if (r < 0) break; } return c[i].id; }
static float dr_of(const dr_cand *c, uint32_t n, uint32_t id) { for (uint32_t i = 0; i < n; i++) if (c[i].id == id) return c[i].p; return 0.f; }
/* place t of the proposal behind token prev: the drafter's probabilities, falling; returns how many */
static uint32_t dr_q(uint32_t t, uint32_t prev, dr_cand *c) {
    float a[DR_R], top = -INFINITY; const uint16_t *b = dr.pre + (size_t)prev * DR_R; for (int r = 0; r < DR_R; r++) a[r] = dr_bf(b[r]) * g_dr->gate[t][r];
    for (int k = 0; k < DR_K; k++) { const uint32_t id = g_dr->ids[t][k]; float s = 0; if (id < dr.nv) { const uint16_t *u = dr.suc + (size_t)id * DR_R; for (int r = 0; r < DR_R; r++) s += a[r] * dr_bf(u[r]); } c[k] = (dr_cand){ id, g_dr->score[t][k] + s }; if (c[k].p > top) top = c[k].p; }
    const double T = he.temp > 0 ? dr.sharp * he.temp : 1.; double sum = 0, g = 0; for (int k = 0; k < DR_K; k++) sum += c[k].p = (float)exp((c[k].p - top) / T); qsort(c, DR_K, sizeof *c, dr_cmp);
    uint32_t m = 0; while (m < DR_K) { g += c[m++].p; if (g >= .95 * sum) break; } if (he.temp <= 0) { g = sum; m = DR_K; } for (uint32_t k = 0; k < m; k++) c[k].p = (float)(c[k].p / g); return m;
}
/* x was drawn from q (greedy: is q's best). 1: it stays; 0: *to is another one. Over all draws *to has the probabilities p; p is used up */
static int dr_judge(dr_cand *p, uint32_t m, const dr_cand *q, uint32_t nq, uint32_t x, uint32_t *to) {
    const float a = dr_of(p, m, x), b = he.temp > 0 ? dr_of(q, nq, x) : 1.f; *to = x; if (he.temp > 0 ? dr_u() * b < a : a > 0) return 1;
    if (he.temp > 0) for (uint32_t j = 0; j < m; j++) { const float r = p[j].p - dr_of(q, nq, p[j].id); p[j].p = r > 0 ? r : 0.f; } /* some is left: a < b means q has less than p elsewhere */
    *to = dr_draw(p, m); return 0;
}
/* The target's choice from a row of scores, and what it makes of a drafted token x; -1: unusable scores. In hexed its own sampler does both, with everything a request may ask for */
#ifdef HEXED_ENGINE
int64_t hx_sampler_pick(void *s, float *row, uint32_t n, const float *highest); void hx_sampler_accept(void *s, uint32_t id); int64_t hx_sampler_judge(void *s, float *row, uint32_t n, const uint32_t *ids, const float *q, uint32_t nq, uint32_t x, const float *highest);
int64_t hx_sampler_judge_all(void *s, float *const *rows, uint32_t n, const float *const *highest, const void *const *offers, const uint32_t *sizes, const uint32_t *d, uint32_t k, uint32_t *kept); void hx_sampler_kept(void *s, double *v);
#endif
static int64_t dr_pick(float *row, const float *high) {
#ifdef HEXED_ENGINE
    if (dr.z) { const int64_t t = hx_sampler_pick(dr.z, row, dr.nv, high); if (t >= 0) hx_sampler_accept(dr.z, (uint32_t)t); return t; }
#endif
    dr_cand p[64]; const uint32_t m = dr_dist(row, high, dr.nv, p); return m ? (int64_t)dr_draw(p, m) : -1;
}
static int64_t dr_try(float *row, const float *high, const dr_cand *q, uint32_t nq, uint32_t x) {
#ifdef HEXED_ENGINE
    if (dr.z) { uint32_t id[DR_K]; float w[DR_K]; for (uint32_t i = 0; i < nq; i++) { id[i] = q[i].id; w[i] = q[i].p; } const int64_t t = hx_sampler_judge(dr.z, row, dr.nv, id, w, nq, x, high); if (t >= 0) hx_sampler_accept(dr.z, (uint32_t)t); return t; }
#endif
    dr_cand p[64]; const uint32_t m = dr_dist(row, high, dr.nv, p); uint32_t to; if (!m) return -1; (void)dr_judge(p, m, q, nq, x, &to); return to;
}
/* the rows of token i of the next check (0: known) are asked for while the drafter works or as soon as a guess is made: read one token after the other they took 0.6 ms for 2 and 1.7 ms for 8 tokens, asked for
 * ahead 0.2 (rows_time.c, 2026-12-27), and the NPU waits meanwhile. But in real answers the drafter and the check lost what the rows gained (+0.02 +- 0.07 ms a check, 2026-12-27), so only with QUASAR_DRAFT_ROWS=1.
 * QUASAR_DRAFT_ROWS=2: all are asked for once the guesses stand, before the first is read (batch_in); the drafter is done by then. SSD alone, medians, 2026-12-28: 2 tokens 0.63 -> 0.47 ms, 4: 1.07 -> 0.66, 6: 1.44 -> 0.89, 8: 1.70 -> 0.87.
 * QUASAR_DRAFT_ROWS=3: only the embeddings before the request, the engram rows while the NPU is at work on layer 0 (sc3_session_layout.h, SC3_ROWS_OFF); as 2 until the engine has said that it knows this. The default but for v79 since 2026-12-29 (NPU, 1,175 checks in real answers, by chance in every check: a check -0.34 +- 0.11 ms, outside the NPU -0.50 +- 0.03; 2: -0.18 +- 0.11, -0.14 +- 0.03; the same texts). 0: one token after the other. 4: 2 or 3 by chance (a measurement; in the step log a check with 3 has the bit of late rows, too) */
static void dr_rows(const uint32_t *txt, uint32_t pos, uint32_t known, const uint32_t *d, uint32_t i) {
    if (rows_early != 1) return;
    int32_t w[3]; for (uint32_t j = 0; j < 3u; j++) w[j] = i >= j + 1u ? (int32_t)d[i - j - 1u] : i == j ? (int32_t)known : pos >= j - i ? (int32_t)txt[pos - (j - i)] : -1;
    rows_ask(w);
}
static void dr_rows_turn(void) { const int k = rows_mode(); rows_early = turn(TURN_ROWS, k) ? k == 4 ? 2 + (int)((step_no + 1u) * 2654435761u >> 27 & 1u) : k : 0; }
/* The whole draft at once (cli/hexed/block.h): the same probabilities, a few more tokens stay (block.py: 0.2 to 0.4 %). How many tokens in out, *kept of them drafted ones; 0: judge them one by one; -1: unusable scores.
 * QUASAR_DRAFT_BLOCK=0: off */
static int dr_block(const dr_cand (*q)[DR_K], const uint32_t *nq, const uint32_t *d, uint32_t k, uint32_t *out, uint32_t *kept) {
#ifdef HEXED_ENGINE
    static int on = -1; if (on < 0) { const char *e = getenv("QUASAR_DRAFT_BLOCK"); on = e ? atoi(e) : 1; } if (!dr.z || k < 2u || !on) return 0;
    float *row[DR_M]; const float *high[DR_M]; const void *of[DR_M]; for (uint32_t i = 0; i <= k; i++) { row[i] = g_bs->v + (size_t)i * dr.nv; high[i] = BS_HIGH(i); if (i < k) of[i] = q[i]; }
    const int64_t t = hx_sampler_judge_all(dr.z, row, dr.nv, high, of, nq, d, k, kept); if (t == -2) return 0; if (t < 0) return -1;
    int n = 0; for (uint32_t i = 0; i < *kept; i++) { out[n++] = d[i]; hx_sampler_accept(dr.z, d[i]); if (!he.ignore_eos && he_vocab_is_eog(he.v, d[i])) { *kept = i + 1u; return n; } } /* nothing counts behind the end of the text */
    out[n++] = (uint32_t)t; hx_sampler_accept(dr.z, (uint32_t)t); return n;
#else
    (void)q; (void)nq; (void)d; (void)k; (void)out; (void)kept; return 0;
#endif
}
/* One step: known stands at pos and is not read yet; txt holds the text before it. out: the tokens that follow it; all but the last are read by the target and stay. How many, or -1.
 * An end-of-text token is always the last. The state then holds pos + that many tokens: the next request's position, or that of a STATE_SYNC, says so */
static int dr_step(const uint32_t *txt, uint32_t pos, uint32_t known, uint32_t *out) {
    if (dr.nsharp > 1) dr.sharp = dr.sharps[ds.steps % (uint32_t)dr.nsharp];
    const double t0 = us(); uint8_t raw[8192]; uint32_t d[DR_M], nq[DR_M], k = 0; static dr_cand q[DR_M][DR_K]; float sure[DR_M]; double thought[DR_M]; uint32_t ns = 0; const int rule = dc_rule && he.temp > 0; /* the greedy choice keeps its own limits: no times of how often a guess stays there */ double f = 1; const uint32_t nv = dr.nv;
    uint32_t most = dr.most, room = dr.again ? DR_M - 1u : 0u, like = 0; const uint32_t left = pos + 3u > g_ctx ? 0u : g_ctx - pos - 2u; if (most > left) most = left; if (room > left) room = left;
    dr_rows_turn();
    if (room && (k = dc_take(txt, pos, known, room, d, &like))) { for (uint32_t i = 0; i <= k; i++) dr_rows(txt, pos, known, d, i); for (uint32_t i = 0; i < k; i++) { q[i][0] = (dr_cand){ d[i], 1.f }; nq[i] = 1; } ds.again++; ds.ahead += k; }
    else like = 0;
    if (most && !k) {
        dr_rows(txt, pos, known, d, 0); if (dr_context(pos)) return -1;
        if (pread(emb_fd, raw, emb_row, (off_t)(emb_at + known * emb_row)) != (ssize_t)emb_row) return -1;
        emb_conv(raw, g_dr->emb[0], 2048); if (dr_ask(pos - dr.ctx, most + 1u, pos)) return -1; dr.ctx = pos;
        const double t1 = us(); ds.draft += t1 - t0;
        for (uint32_t t = 1, prev = known; t <= most; t++) { nq[k] = dr_q(t, prev, q[k]); sure[ns++] = q[k][0].p; const double c = he.temp > 0 ? dr_stays(q[k][0].p) : q[k][0].p; thought[k] = c; f *= rule ? dc_sure(c) : c; if (rule ? !dc_go(f, k, most) : f < (k ? dr.limit : dr.first) * (he.temp > 0 ? 1 : k ? 2 : 1)) break;
            prev = d[k] = he.temp > 0 ? dr_draw(q[k], nq[k]) : q[k][0].id; k++; dr_rows(txt, pos, known, d, k); }
        ds.pick += us() - t1; }
    const double t2 = us(); step_draft = (float)(t2 - t0); ds.steps++; ds.drafted += k; last_three(win, txt, pos); int n = 0; int64_t t; uint32_t i = 0;
#define DR_LAST(x) (!he.ignore_eos && he_vocab_is_eog(he.v, (uint32_t)(x)))
    if (!k) { if (tokens_in(&known, 1, pos, 1)) return -1; dr_read(pos + 1u); ds.check += us() - t2; ds.single++; if ((t = dr_pick(sh->scores, sh->high)) < 0) return -1; out[n++] = (uint32_t)t; }
    else { uint32_t in[DR_M]; in[0] = known; memcpy(in + 1, d, k * 4u); g_bs->want = 1; g_bs->vocab = nv; g_bs->draft = 1; const int rc = batch_in(in, k + 1u, pos); g_bs->want = g_bs->draft = 0; if (rc) return -1; dr_read(pos + k + 1u); ds.check += us() - t2;
        const double t3 = us();
        if (!like && (n = dr_block(q, nq, d, k, out, &i))) { if (n < 0) return -1; goto end; }
        for (; i < k; i++) { if ((t = dr_try(g_bs->v + (size_t)i * nv, BS_HIGH(i), q[i], nq[i], d[i])) < 0) return -1; out[n++] = (uint32_t)t; if (t != (int64_t)d[i]) break; if (DR_LAST(t)) { i++; goto end; } }
        if (i == k) { if ((t = dr_pick(g_bs->v + (size_t)k * nv, BS_HIGH(k))) < 0) return -1; out[n++] = (uint32_t)t; }
end:    if (like) { dc_learn(like, k, i); ds.stay += i; } else dc_judged(thought, k, i); ds.kept += i; ds.hist[i]++; ds.pick += us() - t3; }
#undef DR_LAST
    if (!like) { dc.got = .9 * dc.got + n; dc.cost = .9 * dc.cost + dc_check(k + 1u) + (dc_rule ? (dr.most ? DC_DRAFTER : .1) + DC_PICK * k : (dr.most ? DC_NOW->draft : 1.) + .4 * k); }
    dc.sgot = .97 * dc.sgot + n; dc.scost = .97 * dc.scost + dc_check(k + 1u) + (like || !dr.most ? .1 : DC_DRAFTER) + DC_PICK * k;
    { static int fd = -2; if (fd == -2) { const char *e = getenv("QUASAR_DFLASH_TAPS"); char f[PATH_MAX]; fd = e && snprintf(f, sizeof f, "%s.ids", e) < (int)sizeof f ? open(f, O_WRONLY | O_CREAT | O_TRUNC, 0600) : -1; }
      if (fd >= 0 && (pwrite(fd, txt, pos * 4u, 0) != (ssize_t)(pos * 4u) || pwrite(fd, &known, 4, pos * 4u) != 4)) { close(fd); fd = -1; } }
    ds.all += us() - t0; if (dr.log) { fprintf(dr.log, "%u %u %d", pos, k, n - 1); for (int j = 0; j < n; j++) fprintf(dr.log, " %u", out[j]); if (like) fprintf(dr.log, " | text %u", like); else { fputs(" | q", dr.log); for (uint32_t j = 0; j < ns; j++) fprintf(dr.log, " %.3f", sure[j]); fprintf(dr.log, " | T %.2f", dr.sharp); } fputc('\n', dr.log); } /* behind the bar: how long the like passage is, or how sure the drafter was of each place, the one it stopped at included */
    return n;
}
static void dr_report(uint32_t made, double took) { if (!ds.steps) return;
    fprintf(stderr, "[drafting: %u tokens in %u steps, %.2f a step; %.2f drafted, %.0f%% kept, %u steps without a draft; a step %.1f ms: draft %.2f (NPU %.2f), check %.1f, choosing %.2f; %u steps from the text itself: %.2f drafted, %.0f%% kept; %.1f tokens/s]\n", made, ds.steps, (double)made / ds.steps, (double)ds.drafted / ds.steps, 100. * ds.kept / (ds.drafted + !ds.drafted), ds.single,
        ds.all / 1e3 / ds.steps, ds.draft / 1e3 / ds.steps, ds.dsp / 1e3 / ds.steps, ds.check / 1e3 / ds.steps, ds.pick / 1e3 / ds.steps, ds.again, (double)ds.ahead / (ds.again + !ds.again), 100. * ds.stay / (ds.ahead + !ds.ahead), 1e6 * made / took); if (dr.log) fclose(dr.log); }
#endif
