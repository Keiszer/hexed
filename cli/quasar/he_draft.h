/* Drafting with DFlash2 (engines with SC3_DFLASH2 and SC3_PP_SMALL; off unless QUASAR_DFLASH names the file of df2_pack.c). Included twice by quasar_gen.c: first what the second session does, then,
 * with HE_DRAFT_LOOP, the first one's loop.
 * A step: the drafter proposes tokens behind the known one, tokens are drawn from its 16 candidates with the selector's bonus, as long as they are likely enough to be accepted; the target reads the
 * known token and the draft in one request with scores for each; a drafted token x stays with min(1, p(x) / q(x)), and the first that does not is replaced by one drawn from what p has more than q.
 * Where the text repeats something that stands in it already, the draft is taken from there, without the drafter. So the text has the target's own probabilities, whatever the drafter does. What rejected tokens left is taken back by the position of the next request. */
#ifndef HE_DRAFT_LOOP
#if defined SC3_DFLASH2 && defined SC3_PP_DRAFT
#define HE_DRAFT 1
enum { DR_M = 8, DR_K = 16, DR_R = 256, DR_MASK = 248077 /* of version 1 files, which do not say it */ };
static struct dr_shared { uint32_t n, M, pos, from; double us; float emb[2][2048]; uint32_t ids[DR_M][DR_K]; float score[DR_M][DR_K], gate[DR_M][DR_R]; } *g_dr; /* shared: a drafting request and its answer */
static int dr_child(struct sc3_rsp *rsp) { /* in the session with the output layer. As the other packets: the status */
    static struct he_est ests[DR_M + 1]; static float f[64]; if (f[0] == 0.f) for (int j = 0; j < 64; j++) f[j] = (float)pow(1e7, -j / 64.0);
    uint8_t *io = df2_own >= 0 ? ar[df2_own] + (SC3_DF2_IO_OFF(H) - SC3_DF2_TAP_OFF(H)) : S.b[3] + SC3_DF2_IO_OFF(H); const uint32_t n = g_dr->n, M = g_dr->M; memcpy(io, ar[df2_ar], 4096); memcpy(io + SC3_DF2_IO_EMB, g_dr->emb, sizeof g_dr->emb);
    float *cs = (float *)(io + SC3_DF2_IO_CS); for (uint32_t i = 0; i < n + M; i++) for (int j = 0; j < 64; j++) { const double a = (double)(g_dr->pos - n + i) * f[j]; cs[i * 128u + (uint32_t)j] = (float)cos(a); cs[i * 128u + 64u + (uint32_t)j] = (float)sin(a); }
    struct sc3_req q = { .seq = S.seq++, .op = SC3_OP_QWEN4_DRAFT, .flags = (uint32_t)df2_ar, .magic = SC3_MAGIC_PKT, .token = M + 256u * n, .pos = g_dr->pos, .R = g_dr->from }; uint32_t fl = 0, nb = 0, len = 0; memset(rsp, 0, sizeof *rsp); const double t0 = us();
    struct he_est *const est = &ests[M]; const double due = g_fast ? est_get(est) : 0; g_woken = 0; int late = 0, rc = dspqueue_write(S.q, 0, 0, NULL, sizeof q, (const uint8_t *)&q, 2000000u);
    if (!rc) { rc = AEE_EWOULDBLOCK; if (due > 0) { sleep_until(t0 + est_sleep(due)); for (late = 1; (rc = dspqueue_read_noblock(S.q, &fl, 0, &nb, NULL, sizeof *rsp, &len, (uint8_t *)rsp)) == AEE_EWOULDBLOCK && us() - t0 < est_watch(due); late = 0) relax(); }
        if (rc == AEE_EWOULDBLOCK) rc = dspqueue_read(S.q, &fl, 0, &nb, NULL, sizeof *rsp, &len, (uint8_t *)rsp, 20000000u); }
    if (rc || len != sizeof *rsp) { printf("TRANSPORT_FAIL draft rc=%d\n", rc); lost(); }
    est_put(est, us() - t0, late && est_sleep(due) > 0); g_dr->us = (double)rsp->dsp_ticks / 19.2;
    if (!rsp->status && M) { memcpy(g_dr->ids, io + SC3_DF2_IO_IDS, M * sizeof g_dr->ids[0]); memcpy(g_dr->score, io + SC3_DF2_IO_SCORE, M * sizeof g_dr->score[0]); memcpy(g_dr->gate, io + SC3_DF2_IO_GATE, M * sizeof g_dr->gate[0]); }
    return rsp->status;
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
#define DC_WORTH 5.4 /* ms that one more guess costs: it has to bring more than the same time does otherwise */
static struct { double hit[DC_N], all[DC_N], got, cost; int off; } dc;
static void dc_reset(void) { static const double a[DC_N] = { .10, .25, .40, .55, .72, .88, .95 }; for (int i = 0; i < DC_N; i++) { dc.all[i] = 4; dc.hit[i] = 4 * a[i]; } dc.got = dr.most ? 4 * 2.6 : 4; dc.cost = dr.most ? 4 * 49. : 4 * 26.; const char *e = getenv("QUASAR_DRAFT_AGAIN"); dc.off = e && !atoi(e); }
static int dc_class(uint32_t n) { return n < 3u ? 0 : n < 4u ? 1 : n < 6u ? 2 : n < 9u ? 3 : n < 16u ? 4 : n < 32u ? 5 : 6; }
static double dc_check(uint32_t n) { return n < 2u ? 26.2 : 26. + 5.1 * n; } /* ms of a request with n tokens: fitted to nine runs at full clock, 2026-12-26, within 5 % */
/* the longest run (up to DC_MOST, 2 or more; of equals the last) that ends before the text's end and equals its end, known included. at: where it goes on */
static uint32_t dc_find(const uint32_t *txt, uint32_t pos, uint32_t known, uint32_t *at) {
    uint32_t best = 1; if (pos < 2u) return 0; const uint32_t before = txt[pos - 1u];
    for (uint32_t e = pos - 1u; e >= 1u; e--) { if (txt[e] != known || txt[e - 1u] != before) continue; uint32_t n = 2; while (n < DC_MOST && n <= e && txt[e - n] == txt[pos - n]) n++; if (n > best) { best = n; *at = e + 1u; if (n == DC_MOST) break; } }
    return best > 1u ? best : 0u;
}
/* how many tokens to take from there: as long as all of them together are likely enough to stay; 0 if the drafter promises more */
static uint32_t dc_take(const uint32_t *txt, uint32_t pos, uint32_t known, uint32_t most, uint32_t *d, uint32_t *like) {
    uint32_t at = 0, k = 0; if (dc.off || !most || !(*like = dc_find(txt, pos, known, &at))) return 0; double f = 1, sum = 1;
    for (; k < most && at + k <= pos; k++) { const int c = dc_class(*like + k); f *= dc.hit[c] / dc.all[c]; if (f < DC_WORTH * dc.got / dc.cost) break; const uint32_t x = at + k == pos ? known : txt[at + k]; sum += f; d[k] = x; if (he_vocab_is_eog(he.v, x)) { k++; break; } }
    return k && sum / (dc_check(k + 1u) + 1. + .3 * k) > 1.05 * dc.got / dc.cost ? k : 0u;
}
static void dc_learn(uint32_t like, uint32_t k, uint32_t kept) { for (uint32_t i = 0; i < k && i <= kept; i++) { const int c = dc_class(like + i); dc.all[c] = .97 * dc.all[c] + 1; dc.hit[c] = .97 * dc.hit[c] + (i < kept); } }
static float dr_bf(uint16_t v) { const uint32_t u = (uint32_t)v << 16; float f; memcpy(&f, &u, 4); return f; }
/* how likely a guess is to stay, by the drafter's highest q: 3,520 guesses in six answers at temperature 1, 2026-12-26. It is too sure of itself between .5 and .95 */
static double dr_stays(float q) { static const float e[] = { .3f, .4f, .5f, .6f, .7f, .9f, .999f }; static const double c[] = { .16, .30, .34, .46, .49, .54, .65, .94 }; int i = 0; while (i < 7 && q >= e[i]) i++; return c[i]; }
static uint32_t dr_mask = DR_MASK; /* the drafter's mask token, from its file */
static int dr_check(const char *p, uint32_t nv) { /* before anything is loaded: can this engine draft with the file? */
    uint8_t page[4096] = { 0 }; char why[200]; struct stat st; const int f = open(p, O_RDONLY); if (f < 0 || fstat(f, &st) || pread(f, page, sizeof page, 0) < 0) { if (f >= 0) close(f); return refuse("cannot read the drafter's file %s", p); } close(f);
    return df2_fit(page, (uint64_t)st.st_size, nv, DR_MASK, &dr_mask, why, sizeof why) ? 0 : refuse("cannot draft with %s: %s. Without drafting: --draft-max 0", p, why); }
static int dr_open(uint32_t nv) { /* the selector's codebooks stay with the processor: mapped from the drafter's own file. Without a drafter (QUASAR_DRAFT_TEXT alone) drafts come from the text only */
    const char *p = getenv("QUASAR_DFLASH_BOOKS"), *e; static char beside[PATH_MAX]; const char *own = getenv("QUASAR_DFLASH"); const size_t on = own ? strlen(own) : 0; if (!p && on > 4 && on < sizeof beside - 8 && !strcmp(own + on - 4, ".df2")) { snprintf(beside, sizeof beside, "%.*s.books", (int)on - 4, own); p = beside; } if (!p && own) return refuse("the drafter's file has to end in .df2, with a file .books beside it"); dr.nv = nv; dr.sharp = .8; if ((e = getenv("QUASAR_DFLASH_TEMP"))) { char *z; while (dr.nsharp < 8) { const double x = strtod(e, &z); if (z == e || x < .1 || x > 4) return refuse("QUASAR_DFLASH_TEMP: one to eight numbers from 0.1 to 4, by commas; several are used in turns, a step each"); dr.sharps[dr.nsharp++] = x; if (*z != ',') break; e = z + 1; } dr.sharp = dr.sharps[0]; }
    dr.limit = (e = getenv("QUASAR_DFLASH_LIMIT")) ? atof(e) : .25; dr.first = (e = getenv("QUASAR_DFLASH_FIRST")) ? atof(e) : .4; /* best by calib.py: the table of five texts judged on the sixth, +1.4 % against .45 and .2 with the older table */ dr.most = (e = getenv("QUASAR_DFLASH_MOST")) ? (uint32_t)atoi(e) : 5u; dr.topk = (e = getenv("QUASAR_DFLASH_TOPK")) ? (uint32_t)atoi(e) : 20u;
    if (dr.most > DR_M - 1u || dr.topk < 1u || dr.topk > 64u || NS != 2 || g_batch < 128u) return refuse("drafting: 0 (single tokens, chosen the same way) to 7 tokens, top-k 1 to 64, two sessions, prompt batches of at least 128");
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
    g_dr->n = n; g_dr->M = M; g_dr->pos = pos; g_dr->from = dr.from; sh->n = 1; sh->pos = pos; sh->head = 3; say(&sh->go[1], ++n_go); static struct he_est wait[2]; if (await_soon(&sh->go[0], n_go, &wait[!M])) { printf("another session stopped\n"); return -1; }
    if (sh->status) { printf("draft of %u with %u at %u: status %d aux %u\n", M, n, pos, sh->status, sh->aux); return -1; } ds.dsp += g_dr->us; t_dsp += g_dr->us; return 0;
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
/* One step: known stands at pos and is not read yet; txt holds the text before it. out: the tokens that follow it; all but the last are read by the target and stay. How many, or -1.
 * An end-of-text token is always the last. The state then holds pos + that many tokens: the next request's position, or that of a STATE_SYNC, says so */
static int dr_step(const uint32_t *txt, uint32_t pos, uint32_t known, uint32_t *out) {
    if (dr.nsharp > 1) dr.sharp = dr.sharps[ds.steps % (uint32_t)dr.nsharp];
    const double t0 = us(); uint8_t raw[8192]; uint32_t d[DR_M], nq[DR_M], k = 0; static dr_cand q[DR_M][DR_K]; float sure[DR_M]; uint32_t ns = 0; double f = 1; const uint32_t nv = dr.nv;
    uint32_t most = dr.most, room = dr.again ? DR_M - 1u : 0u, like = 0; const uint32_t left = pos + 3u > g_ctx ? 0u : g_ctx - pos - 2u; if (most > left) most = left; if (room > left) room = left;
    if (room && (k = dc_take(txt, pos, known, room, d, &like))) { for (uint32_t i = 0; i < k; i++) { q[i][0] = (dr_cand){ d[i], 1.f }; nq[i] = 1; } ds.again++; ds.ahead += k; }
    else like = 0;
    if (most && !k) {
        if (dr_context(pos)) return -1;
        if (pread(emb_fd, raw, emb_row, (off_t)(emb_at + known * emb_row)) != (ssize_t)emb_row) return -1;
        emb_conv(raw, g_dr->emb[0], 2048); if (dr_ask(pos - dr.ctx, most + 1u, pos)) return -1; dr.ctx = pos;
        const double t1 = us(); ds.draft += t1 - t0;
        for (uint32_t t = 1, prev = known; t <= most; t++) { nq[k] = dr_q(t, prev, q[k]); sure[ns++] = q[k][0].p; const double c = he.temp > 0 ? dr_stays(q[k][0].p) : q[k][0].p; f *= c; if (f < (k ? dr.limit : dr.first) * (he.temp > 0 ? 1 : k ? 2 : 1)) break;
            prev = d[k] = he.temp > 0 ? dr_draw(q[k], nq[k]) : q[k][0].id; k++; }
        ds.pick += us() - t1; }
    const double t2 = us(); ds.steps++; ds.drafted += k; last_three(win, txt, pos); int n = 0; int64_t t; uint32_t i = 0;
#define DR_LAST(x) (!he.ignore_eos && he_vocab_is_eog(he.v, (uint32_t)(x)))
    if (!k) { if (tokens_in(&known, 1, pos, 1)) return -1; dr_read(pos + 1u); ds.check += us() - t2; ds.single++; if ((t = dr_pick(sh->scores, sh->high)) < 0) return -1; out[n++] = (uint32_t)t; }
    else { uint32_t in[DR_M]; in[0] = known; memcpy(in + 1, d, k * 4u); g_bs->want = 1; g_bs->vocab = nv; g_bs->draft = 1; const int rc = batch_in(in, k + 1u, pos); g_bs->want = g_bs->draft = 0; if (rc) return -1; dr_read(pos + k + 1u); ds.check += us() - t2;
        const double t3 = us();
        for (; i < k; i++) { if ((t = dr_try(g_bs->v + (size_t)i * nv, BS_HIGH(i), q[i], nq[i], d[i])) < 0) return -1; out[n++] = (uint32_t)t; if (t != (int64_t)d[i]) break; if (DR_LAST(t)) { i++; goto end; } }
        if (i == k) { if ((t = dr_pick(g_bs->v + (size_t)k * nv, BS_HIGH(k))) < 0) return -1; out[n++] = (uint32_t)t; }
end:    if (like) { dc_learn(like, k, i); ds.stay += i; } ds.kept += i; ds.hist[i]++; ds.pick += us() - t3; }
#undef DR_LAST
    if (!like) { dc.got = .9 * dc.got + n; dc.cost = .9 * dc.cost + dc_check(k + 1u) + (dr.most ? 5. : 1.) + .4 * k; }
    ds.all += us() - t0; if (dr.log) { fprintf(dr.log, "%u %u %d", pos, k, n - 1); for (int j = 0; j < n; j++) fprintf(dr.log, " %u", out[j]); if (like) fprintf(dr.log, " | text %u", like); else { fputs(" | q", dr.log); for (uint32_t j = 0; j < ns; j++) fprintf(dr.log, " %.3f", sure[j]); fprintf(dr.log, " | T %.2f", dr.sharp); } fputc('\n', dr.log); } /* behind the bar: how long the like passage is, or how sure the drafter was of each place, the one it stopped at included */
    return n;
}
static void dr_report(uint32_t made, double took) { if (!ds.steps) return;
    fprintf(stderr, "[drafting: %u tokens in %u steps, %.2f a step; %.2f drafted, %.0f%% kept, %u steps without a draft; a step %.1f ms: draft %.2f (NPU %.2f), check %.1f, choosing %.2f; %u steps from the text itself: %.2f drafted, %.0f%% kept; %.1f tokens/s]\n", made, ds.steps, (double)made / ds.steps, (double)ds.drafted / ds.steps, 100. * ds.kept / (ds.drafted + !ds.drafted), ds.single,
        ds.all / 1e3 / ds.steps, ds.draft / 1e3 / ds.steps, ds.dsp / 1e3 / ds.steps, ds.check / 1e3 / ds.steps, ds.pick / 1e3 / ds.steps, ds.again, (double)ds.ahead / (ds.again + !ds.again), 100. * ds.stay / (ds.ahead + !ds.ahead), 1e6 * made / took); if (dr.log) fclose(dr.log); }
#endif
