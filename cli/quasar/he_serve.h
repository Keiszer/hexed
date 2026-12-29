/* he_serve.h: the engine as a process of hexed (cli/hexed/engine_protocol.h). Part of quasar_gen.c, built with HEXED_ENGINE.
 *
 * A conversation goes on where it stands if the new prompt repeats all of it. Usually it does not: chat templates leave out the reasoning
 * of earlier answers, so the prompt differs from the answer's first tokens on. Cached rows are cut off simply by counting fewer; the GDN
 * states and the engram history cannot go back. So copies of these are kept (marks): after the first turn of the prompt, where the
 * instructions and tools end, and shortly before the end of the last prompts. From the last fitting mark on the prompt is read again. */
#include <dirent.h>
#include "engine_protocol.h"
void *hx_sampler_new(const struct hx_generate *g, const uint32_t *prompt); int64_t hx_sampler_pick(void *s, float *row, uint32_t n, const float *highest); void hx_sampler_accept(void *s, uint32_t id); void hx_sampler_free(void *s); /* cli/hexed/engine_sampler.cpp */

#define HX_TAIL 8u /* what templates put after the last message, at most: "<|im_start|>assistant\n<think>\n" */
#ifndef HX_FIRST
#define HX_FIRST 256u /* a shorter first turn is not worth a mark */
#endif
#ifdef HS_FAULTS
#define HX_SUMS 1 /* tests (test/serve_check.py): a sum over all scores behind every token of an answer */
#else
#define HX_SUMS 0
#endif
static struct hx_conv { uint32_t *ids, n; int fd; struct hs_head head; struct { uint32_t at, order; } mark[HS_MARKS]; } hxc[HS_SLOTS]; /* n: tokens in the state; at 0: mark not used; fd: where the state lies while another conversation is in the engine */
static struct { int fd, slots, now, end; uint32_t order, vocab; uint64_t total; _Atomic int loading; pthread_t t; } hx = { .fd = -1 };

static pthread_mutex_t hx_lock = PTHREAD_MUTEX_INITIALIZER; /* a message goes out as a whole */
static int hx_out(uint32_t type, uint64_t id, const void *a, size_t an, const void *b, size_t bn) { pthread_mutex_lock(&hx_lock); const int e = hx_send(hx.fd, type, id, a, an, b, bn); pthread_mutex_unlock(&hx_lock); return e; }
#ifdef HE_DRAFT
/* A draft brings several tokens at once. They go out one by one, spread over the time the next step takes: the first at once, the last shortly before the next ones come */
static struct { pthread_t t; pthread_mutex_t m; pthread_cond_t c; uint32_t id[DR_M + 1], at, n; double due[DR_M + 1], last; uint64_t req; int on, gone, end; } hxp = { .m = PTHREAD_MUTEX_INITIALIZER };
static void hx_pace_one(void) { hxp.gone |= hx_out(HX_TOKENS, hxp.req, &hxp.id[hxp.at], 4, NULL, 0) != 0; hxp.at++; } /* with hxp.m held */
static void *hx_pace_main(void *u) { (void)u; pthread_mutex_lock(&hxp.m);
    while (!hxp.end) { if (hxp.at == hxp.n) { pthread_cond_wait(&hxp.c, &hxp.m); continue; }
        const double w = hxp.due[hxp.at]; if (us() < w) { const struct timespec t = { (time_t)(w / 1e6), (long)(fmod(w, 1e6) * 1e3) }; pthread_cond_timedwait(&hxp.c, &hxp.m, &t); continue; } /* looks again: others may have come meanwhile */
        hx_pace_one(); }
    pthread_mutex_unlock(&hxp.m); return NULL; }
static void hx_pace_flush(void) { pthread_mutex_lock(&hxp.m); while (hxp.at < hxp.n) hx_pace_one(); pthread_mutex_unlock(&hxp.m); }
static int hx_pace(uint64_t id, const uint32_t *t, uint32_t n) { /* 0; -1: the server is gone */
    const double now = us(); double span = now - hxp.last; hxp.last = now; if (span > 120e3) span = 0;
    pthread_mutex_lock(&hxp.m); while (hxp.at < hxp.n) hx_pace_one(); /* those of the step before are late */
    if (!hxp.on) { pthread_condattr_t a; pthread_condattr_init(&a); pthread_condattr_setclock(&a, CLOCK_MONOTONIC); pthread_cond_init(&hxp.c, &a); hxp.on = !pthread_create(&hxp.t, NULL, hx_pace_main, NULL); }
    hxp.req = id; hxp.at = 0; hxp.n = n; for (uint32_t i = 0; i < n; i++) { hxp.id[i] = t[i]; hxp.due[i] = now + .95 * span * i / n; }
    if (n) hx_pace_one();
    if (!hxp.on) while (hxp.at < hxp.n) hx_pace_one();
    pthread_cond_signal(&hxp.c); const int g = hxp.gone; pthread_mutex_unlock(&hxp.m); return g ? -1 : 0;
}
#endif
/* for people, instead of READY; trying again would not help */
static void hx_refused(const char *text) { if (hx.fd >= 0 && atomic_load(&hx.loading)) hx_out( HX_FAILED, 0, text, strlen(text), NULL, 0); }
static void *hx_loader(void *u) { (void)u;
    while (atomic_load(&hx.loading) == 1) { const uint64_t k = atomic_load(&sh->packed); const struct hx_loading l = { (uint32_t)(k >> 20), (uint32_t)(hx.total >> 20) }; if (hx_out( HX_LOADING, 0, &l, sizeof l, NULL, 0)) { g_stop = 1; break; } usleep(250000); }
    return NULL; }
static void hx_load_begin(uint64_t total) { hx.total = total; atomic_store(&hx.loading, 1); if (pthread_create(&hx.t, NULL, hx_loader, NULL)) atomic_store(&hx.loading, 3); }
static void hx_load_end(void) { if (atomic_exchange(&hx.loading, 0) == 1) pthread_join(hx.t, NULL); }

/* the engram table beside the model: in the model file itself, or the only fitting file of its folder */
static const char *hx_table(const char *model) {
    static char found[PATH_MAX]; char dir[PATH_MAX], p[PATH_MAX], err[300]; struct sc3_ple_table t; int n = 0;
    const int own = sc3_ple_open(&t, model, model, err); if (!own) { sc3_ple_close(&t); return model; } /* in the model's file or another part of its set: that one counts */
    if (own == -2) { refuse("the engram table of this model cannot be used: %s", err); return NULL; }
    struct stat had = {0}, st;
    if (snprintf(dir, sizeof dir, "%s", model) >= (int)sizeof dir) return NULL;
    char *cut = strrchr(dir, '/'); if (cut) cut[cut == dir] = 0; else strcpy(dir, ".");
    DIR *d = opendir(dir); if (!d) return NULL;
    for (struct dirent *e; (e = readdir(d));) { const size_t k = strlen(e->d_name); if (k < 6 || strcasecmp(e->d_name + k - 5, ".gguf") || snprintf(p, sizeof p, "%s/%s", dir, e->d_name) >= (int)sizeof p) continue;
        if (!sc3_ple_open(&t, p, model, err)) { const int known = !fstat(t.fd, &st) && n && st.st_dev == had.st_dev && st.st_ino == had.st_ino; sc3_ple_close(&t); if (known) continue; /* the same table by another name or part */ had = st; if (n++) { closedir(d); refuse("this model needs an engram table, and more than one in its folder fits: %s and %s. Name one with --table", found, p); return NULL; } strcpy(found, p); } }
    closedir(d); if (!n) refuse("this model needs an engram table, and there is none in its folder (%s). Name one with --table", dir);
    return n ? found : NULL;
}

/* ---- conversations ---- */
static int hx_step(uint32_t cmd, int slot, int mark, uint32_t tokens) { hs->slot = (uint32_t)slot; hs->mark = (uint32_t)mark; hs->h.tokens = tokens; hs->single = 1; const int e = hs_run(cmd); if (e) printf("conversation %d: step %u at %u tokens: %s\n", slot, cmd, tokens, hs_why(e)); return e; }
static void hx_drop(struct hx_conv *c) { if (c->fd >= 0) close(c->fd); c->fd = -1; c->n = 0; memset(c->mark, 0, sizeof c->mark); }
/* The first mark stays, of the others the oldest goes. Not being able to keep one is no failure: later more is read again */
static int hx_mark(int s) {
    struct hx_conv *c = hxc + s; int low = -1, old = -1, at = -1; for (int i = 0; i < HS_MARKS; i++) { if (c->mark[i].at == c->n) return 0; if (!c->mark[i].at) at = i; else if (low < 0 || c->mark[i].at < c->mark[low].at) low = i; }
    for (int i = 0; i < HS_MARKS; i++) if (i != low && (old < 0 || c->mark[i].order < c->mark[old].order)) old = i;
    if (at < 0) at = old;
    c->mark[at].at = 0; const int e = hx_step(HS_MARK, s, at, c->n); if (e == HS_NO_ROOM) return 0;
    if (!e) { c->mark[at].at = c->n; c->mark[at].order = ++hx.order; } return e;
}
static uint64_t hx_free(void) { return mem_line("MemAvailable:"); }
#define HX_SPARE (1ull << 30) /* bytes that stay free when a conversation is put aside */
/* the longest conversation that could be put aside now; told at the start (hx_ready) */
static uint32_t hx_aside(void) { static struct hs_head h; const uint64_t a = hx_free(); uint32_t lo = 0, hi = g_ctx; while (lo < hi) { const uint32_t m = lo + (hi - lo + 1u) / 2u; hs_layout(&h, m); if (a > h.size + HX_SPARE) lo = m; else hi = m - 1u; } return lo; }
/* the engine's state becomes that of conversation s with as much of the prompt as possible; hxc[s].n says how much. 0, or a failure */
static int hx_turn_to(int s, const uint32_t *p, uint32_t n) {
    struct hx_conv *c = hxc + s, *o = hxc + hx.now; int e;
    if (hx.now != s && o->n) { /* put the other one aside, if there is room */
        struct hs_head *h = &hs->h; hs_layout(h, o->n);
        o->fd = hx_free() > h->size + HX_SPARE ? memfd_create("hexed conversation", MFD_CLOEXEC) : -1;
        if (o->fd >= 0 && !ftruncate(o->fd, (off_t)h->size)) { snprintf(hs->path, sizeof hs->path, "/proc/%d/fd/%d", (int)getpid(), o->fd); if ((e = hx_step(HS_SAVE, hx.now, 0, o->n))) return e; o->head = *h; } else { printf("conversation %d: no room to put %u tokens aside\n", hx.now, o->n); hx_drop(o); }
    }
    uint32_t k = 0; const uint32_t most = c->n < n - 1u ? c->n : n - 1u; while (k < most && c->ids[k] == p[k]) k++; /* the last token is always read: its scores begin the answer */
    int best = -1; for (int i = 0; i < HS_MARKS; i++) if (c->mark[i].at && c->mark[i].at <= k && (best < 0 || c->mark[i].at > c->mark[best].at)) best = i;
    const int whole = k == c->n && k; if (hx.now != s) {
        if (c->fd >= 0 && (whole || best >= 0)) { hs->h = c->head; snprintf(hs->path, sizeof hs->path, "/proc/%d/fd/%d", (int)getpid(), c->fd); if ((e = hx_step(HS_LOAD, s, 0, c->n))) return e; }
        else if (c->n) hx_drop(c);
        if (c->fd >= 0) { close(c->fd); c->fd = -1; }
        hx.now = s; if (!c->n) { best = -1; if ((e = hx_step(HS_EMPTY, s, 0, 0))) return e; }
    } else if (!whole && best < 0 && c->n) { hx_drop(c); if ((e = hx_step(HS_EMPTY, s, 0, 0))) return e; }
    if (c->n && !whole) { c->n = c->mark[best].at; if ((e = hx_step(HS_BACK, s, best, c->n))) return e; }
    for (int i = 0; i < HS_MARKS; i++) if (c->mark[i].at > c->n) c->mark[i].at = 0;
    return 0;
}

/* ---- requests ---- */
/* 1: this request is to end. The server says nothing else during one */
static int hx_stopped(uint64_t id) {
    struct pollfd p = { hx.fd, POLLIN, 0 }; struct hx_head h; char skip[4096];
    while (!hx.end && poll(&p, 1, 0) > 0) {
        if (hx_read(hx.fd, &h, sizeof h)) { hx.end = 1; break; }
        for (uint32_t k = h.bytes; k; ) { const uint32_t w = k < sizeof skip ? k : (uint32_t)sizeof skip; if (hx_read(hx.fd, skip, w)) { hx.end = 1; break; } k -= w; }
        if (h.type == HX_QUIT) hx.end = 1;
        if (h.type == HX_CANCEL && h.request == id) return 1;
    }
    return hx.end || g_stop;
}
static int hx_done(uint64_t id, struct hx_done d, const char *text) { return hx_out( HX_DONE, id, &d, sizeof d, text, text ? strlen(text) : 0); }
#ifdef HE_DRAFT
#define HX_DRAFT(x) x
#else
#define HX_DRAFT(x)
#endif
static int hx_feed(struct hx_conv *c, uint32_t m, int head) { /* the next m tokens of c->ids */
#ifdef SC3_PP_BATCH
    if (m > 1u) { const int no = batch_in(c->ids + c->n, m, c->n); if (no) return no; c->n += m; HX_DRAFT(if (g_skip) dr_reset(c->n); else dr_read(c->n);) return 0; }
#endif
    if (tokens_in(c->ids + c->n, 1, c->n, head)) return -1;
    c->n++; HX_DRAFT(dr_read(c->n);) return 0;
}
#ifdef SC3_PP_DRAFT
/* The last m tokens of a prompt, 3 to 8, as a draft whose tokens are all right: one request in place of a batch and two or three single tokens. The scores behind the last one go where a
 * single token leaves its own; they are rounded as those of a checked draft */
static int hx_no_tail; /* the library has refused it: never again */
static int hx_tail(struct hx_conv *c, uint32_t m) { /* 0; 2 refused, nothing read; -1 failed */
    const uint32_t nv = hx.vocab; g_bs->want = 1; g_bs->vocab = nv; g_bs->draft = 1; g_tail_try = 1; const int no = batch_in(c->ids + c->n, m, c->n); g_bs->want = g_bs->draft = 0; g_tail_try = 0; if (no) { hx_no_tail = no == 2; return no; }
    c->n += m; HX_DRAFT(dr_read(c->n);)
    const float *v = g_bs->v + (size_t)(m - 1u) * nv; uint32_t top = 0; for (uint32_t i = 1; i < nv; i++) if (v[i] > v[top]) top = i;
    sh->was.n = 0; memcpy(sh->scores, v, (size_t)nv * 4u); memcpy(sh->high, BS_HIGH(m - 1u), sizeof sh->high); sh->top = top; return 0;
}
#endif
/* tests: HX_DUMP=DIR writes the scores behind a prompt to DIR/REQUEST.row */
static void hx_dump(uint64_t id) { const char *dir = getenv("HX_DUMP"); char f[PATH_MAX]; FILE *o = dir && snprintf(f, sizeof f, "%s/%llu.row", dir, (unsigned long long)id) < (int)sizeof f ? fopen(f, "wb") : NULL; if (o) { (void)!fwrite(sh->scores, 4, hx.vocab, o); fclose(o); } }
/* tells how much of the last quarter of a second or more the NPU was at work, by its own clock */
static void hx_busy(uint64_t id, double *at, double *had) {
    const double now = us(), all = t_dsp; if (now - *at < 250e3) return;
    const struct hx_busy b = { (uint32_t)(all - *had), (uint32_t)(now - *at) }; *at = now; *had = all; (void)hx_out( HX_BUSY, id, &b, sizeof b, NULL, 0);
}
/* 0, or 1 when the engine has failed */
static int hx_generate(uint64_t id, const struct hx_generate *g, const uint32_t *p) {
    struct hx_done d = { .why = HX_ERROR, .prompt = g->tokens }; const uint32_t n = g->tokens; const double t0 = us(); double t1 = t0;
    if (!n || n >= g_ctx) { hx_done(id, d, "the prompt is empty or longer than the context"); return 0; }
    for (uint32_t i = 0; i < n; i++) if (p[i] >= hx.vocab || (p[i] == ple.k.image && ple.k.image != ple.k.eos)) { hx_done(id, d, "the prompt holds a token this engine cannot use"); return 0; }
    (void)ssd_busy(); const int s = (int)g->slot; struct hx_conv *c = hxc + s; int stop = 0;
#ifdef HE_DRAFT
    const int had = hx.now;
#endif
    if (hx_turn_to(s, p, n)) { hx_done(id, d, "a conversation could not be brought back"); return 1; }
#ifdef HE_DRAFT
    if (g_dr) { dc_reset(); if (had != s || !c->n) dr_reset(c->n); else dr_back(c->n); he_seed(g->seed ^ 0x9E3779B97F4A7C15ull); he.temp = g->temp; he.top_p = g->top_p; dr.topk = 20u; }
#endif
    memcpy(c->ids, p, (size_t)n * 4u); d.reused = c->n;
    memcpy(g_ids, p, (size_t)n * 4u); g_nids = n; pre.at = c->n; last_three(win, g_ids, c->n); n_batch = k_batch = 0; t_batch = d_batch = 0; n_gap = 0; pf_next(); if (n - c->n > 1u) pre_start();
    double b_at = us(), b_had = t_dsp;
    uint32_t first = 1; while (first < n && p[first] != p[0]) first++; /* a prompt begins with the sign that begins a turn; where it comes again, the first turn has ended */
    if (first < HX_FIRST) first = 0;
    const uint32_t tail = n > HX_TAIL ? n - HX_TAIL : 0u; sh->want = HX_SUMS || HX_DRAFT(g_dr ||) !g_fast || g->temp > 0 || (g->repeat_last_n > 0 && (g->repeat_penalty != 1 || g->presence_penalty != 0));
    static int turns = -1; static uint32_t turn; if (turns < 0) turns = getenv("QUASAR_TWO_STAGE_TURNS") != NULL; /* tests: every second answer with the whole output matrix, the first one, too */
    sh->some = !(turns && turn++ % 2u == 0u) && !HX_SUMS && !getenv("HX_DUMP") && (g->temp <= 0 || (g->top_k > 0 && g->top_k <= 20)) && !(g->repeat_last_n > 0 && (g->repeat_penalty != 1 || g->presence_penalty != 0));
    if (turns) { const char *f = getenv("QUASAR_TWO_STAGE_LOG"); FILE *o = f ? fopen(f, "a") : NULL; if (o) { fprintf(o, "answer %u: %s\n", turn, sh->some ? "two stages" : "whole matrix"); fclose(o); } }
#ifdef SC3_PP_DRAFT
usual: /* also from below, when the library does not take the end in one step */
#endif
    while (c->n < n - 1u && !(stop = hx_stopped(id))) {
        uint32_t to = n - 1u, m = 1; if (first > c->n && first < to) to = first;
        if (tail > c->n && tail < to) to = tail;
#ifdef SC3_PP_DRAFT
        if (g_bs && !hx_no_tail && g_pf() & PF_TAIL && n - c->n <= 8u && n - c->n >= 3u) break; /* the rest in one go */
#endif
        if (g_batch && to - c->n >= 4u) { m = batch_cut(to - c->n); }
        g_end = n; const int no = hx_feed(c, m, 0); g_end = 0; if (no == 2) continue; /* cut it again, even */
        if (no || ((c->n == first || c->n == tail) && hx_mark(s))) { pre_end(); hx_done(id, d, "the engine failed while reading the prompt"); return 1; }
        if (c->n == n - 1u && getenv("HX_STATE_SUMS") && hx_step(HS_LOOK, s, 0, c->n)) { pre_end(); hx_done(id, d, "no sums of the state"); return 1; } /* tests: the state before a prompt's last token */
        const struct hx_reading r = { d.reused, c->n, n, 0 }; (void)hx_out( HX_READING, id, &r, sizeof r, NULL, 0); hx_busy(id, &b_at, &b_had);
    }
#ifdef SC3_PP_DRAFT
    if (!stop && n - c->n > 1u) { const int no = hx_tail(c, n - c->n); if (no == 2) goto usual; if (no) { pre_end(); hx_done(id, d, "the engine failed while reading the prompt"); return 1; } }
    else
#endif
    if (!stop && hx_feed(c, 1, 1)) { pre_end(); hx_done(id, d, "the engine failed while reading the prompt"); return 1; }
    pre_end(); t1 = us(); d.read_ms = (t1 - t0) / 1e3; d.why = HX_CANCELLED; int bad = 0;
    void *z = sh->want ? hx_sampler_new(g, p) : NULL;
#ifdef HE_DRAFT
    static int alone = -1; static uint32_t answers; if (alone < 0) alone = getenv("QUASAR_DRAFT_TURNS") != NULL; const int with = g_dr && !(alone && answers++ % 4u < 2u); step_with = with; /* tests: two answers without the drafter, then two with it, in one start */
    if (with && !stop) { /* drafting: a step reads the last token and a few guesses, and brings one to eight tokens */
        uint32_t k[DR_M + 1]; int have = 1; memset(&ds, 0, sizeof ds); dr.z = z; hxp.last = 0; hxp.gone = 0;
        if (HX_SUMS) { fprintf(stderr, "SUM %llu %u 0 %016llx\n", (unsigned long long)id, c->n, (unsigned long long)hs_sum(sh->scores, (size_t)hx.vocab * 4u, 0)); /* tests (test/serve_draft.py): the scores behind the prompt */
            hx_dump(id); }
        const int64_t t = dr_pick(sh->scores, sh->high); if (t < 0) { printf("unusable scores at position %u\n", c->n); bad = 1; } else k[0] = (uint32_t)t;
        while (!bad) { /* k: chosen, not sent; all but the last are read already */
            int m = 0, eog = 0, full = 0; const uint32_t at = c->n; for (; m < have && !full; m++) { if (he_vocab_is_eog(he.v, k[m])) { eog = 1; break; } d.made++; full = d.made >= g->most || at + (uint32_t)m >= g_ctx; }
            /* the state holds the tokens before the last one that was sent, or all of them before an end of the text */
            const uint32_t stay = eog || !m ? (uint32_t)m : (uint32_t)m - 1u; memcpy(c->ids + c->n, k, (size_t)stay * 4u); c->n += stay;
            if (m && hx_pace(id, k, (uint32_t)m)) { hx.end = 1; break; }
            if (eog || full) { d.why = eog ? HX_END : HX_LENGTH; break; }
            if (hx_stopped(id)) break;
            const uint32_t known = k[m - 1]; if ((have = dr_step(c->ids, c->n, known, k)) < 1) { bad = 1; break; }
            c->ids[c->n++] = known; hx_busy(id, &b_at, &b_had);
        }
        hx_pace_flush(); double as[2] = { 0, 0 }; if (z) hx_sampler_kept(z, as); dr.z = NULL; stop = 1; /* as: what judging drafts as a whole keeps, and one by one */
        if (ds.steps) printf("drafting: %.2f tokens a step (%+.3f by judging drafts as a whole), %.2f drafted, %.0f%% kept; a step %.1f ms: draft %.1f, check %.1f, choosing %.2f; rule %d\n", (double)d.made / ds.steps, (as[0] - as[1]) / ds.steps, (double)ds.drafted / ds.steps, 100. * ds.kept / (ds.drafted + !ds.drafted), ds.all / 1e3 / ds.steps, ds.draft / 1e3 / ds.steps, ds.check / 1e3 / ds.steps, ds.pick / 1e3 / ds.steps, dc_rule);
    }
#endif
    if (HX_SUMS && !stop) hx_dump(id);
    while (!stop) {
        int64_t t = z ? hx_sampler_pick(z, sh->scores, hx.vocab, sh->high) : (int64_t)sh->top; if (t < 0 || t >= (int64_t)hx.vocab || !isfinite(sh->scores[t])) { printf("unusable scores at position %u\n", c->n); bad = 1; break; }
        if (HX_SUMS) fprintf(stderr, "SUM %llu %u %u %016llx\n", (unsigned long long)id, c->n, (unsigned)t, (unsigned long long)hs_sum(sh->scores, (size_t)hx.vocab * 4u, 0));
        if (he_vocab_is_eog(he.v, (uint32_t)t)) { d.why = HX_END; break; }
        const uint32_t one = (uint32_t)t; if (hx_out( HX_TOKENS, id, &one, 4, NULL, 0)) { hx.end = 1; break; }
        d.made++; if (z) hx_sampler_accept(z, one);
        if (d.made >= g->most || c->n >= g_ctx) { d.why = HX_LENGTH; break; }
        if (hx_stopped(id)) break;
        c->ids[c->n] = one; if (hx_feed(c, 1, 1)) { bad = 1; break; }
        hx_busy(id, &b_at, &b_had);
    }
    hx_sampler_free(z); d.answer_ms = (us() - t1) / 1e3; ssd_idle(); if (bad) d.why = HX_ERROR;
    printf("request %llu: conversation %d, prompt %u (kept %u) in %.1f ms, answer %u in %.1f ms, end %u\n", (unsigned long long)id, s, n, d.reused, d.read_ms, d.made, d.answer_ms, d.why);
    step_lines(); (void)hx_done(id, d, bad ? "the engine failed while answering" : NULL);
    if (!bad && ftello(he.log) > (4 << 20)) { fflush(stdout); if (!ftruncate(fileno(he.log), 0)) (void)lseek(fileno(he.log), 0, SEEK_SET); } /* a server runs for a long time */
    return bad;
}
static int hx_serve(uint32_t vocab) { /* after all sessions have loaded. 0, or 1 when the engine has failed */
    hx.vocab = vocab; hx_load_end(); if (g_stop) return 0;
    for (int i = 0; i < hx.slots; i++) { hxc[i].fd = -1; hxc[i].ids = malloc(((size_t)g_ctx + 1u) * 4u); if (!hxc[i].ids) return 1; }
    if (hs_run(HS_FRESH)) { printf("the state is not empty at the start\n"); return 1; } /* HS_EMPTY relies on it */
    const struct hx_ready r = { HX_VERSION, vocab, g_ctx, (uint32_t)hx.slots, g_batch, hx_aside() + 1u }; if (hx_out( HX_READY, 0, &r, sizeof r, NULL, 0)) return 0;
    ssd_idle(); int rc = 0;
    while (!rc && !hx.end && !g_stop) {
        struct pollfd p = { hx.fd, POLLIN, 0 }; const int k = poll(&p, 1, 500); if (k <= 0) { if (peer_gone()) { printf("another session stopped\n"); rc = 1; } continue; }
        struct hx_head h; if (hx_read(hx.fd, &h, sizeof h) || h.bytes > HX_MOST_BYTES) break;
        uint8_t *b = malloc((size_t)h.bytes + 1u); if (!b || (h.bytes && hx_read(hx.fd, b, h.bytes))) { free(b); break; }
        if (h.type == HX_QUIT) hx.end = 1;
        else if (h.type == HX_FORGET && h.bytes == sizeof(struct hx_forget)) { struct hx_forget f; memcpy(&f, b, sizeof f); if (f.slot < (uint32_t)hx.slots) { hx_drop(hxc + f.slot); if ((int)f.slot == hx.now && hs_run(HS_EMPTY)) rc = 1; } }
        else if (h.type == HX_GENERATE && h.bytes >= sizeof(struct hx_generate)) { struct hx_generate g; memcpy(&g, b, sizeof g);
            if (g.slot >= (uint32_t)hx.slots || h.bytes != sizeof g + (uint64_t)g.tokens * 4u) { const struct hx_done d = { .why = HX_ERROR }; hx_done(h.request, d, "a damaged request"); }
            else rc = hx_generate(h.request, &g, (const uint32_t *)(const void *)(b + sizeof g)); }
        free(b);
    }
    return rc;
}
