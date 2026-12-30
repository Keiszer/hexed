/* steps_serve.h: the universal loader as a process of hexed (cli/hexed/engine_protocol.h). Part of steps_gen.c, built with HEXED_ENGINE: one of the two drivers in hexed-engine (../engine/engine_main.c).
 *
 * hexed-engine --model FILE --ctx-size N --ubatch-size N [--sessions N] [--ram-headroom GB] [--expert-ram GB|auto|free] [--two-stage FILE.ts]     serves on the socket HEXED_ENGINE_FD
 *              ... --check       plans only and prints "runs", or "NO: " and the reason. Nothing touches the NPU; hexed asks this of every model that is not Quasar's
 *              --model FILE --repack OUT.gguf       writes a repacked copy (steps_repack.h); for hexed brew
 *
 * One conversation. It goes on where it stands if the new prompt repeats all of it. Keys and values can be counted back to any earlier place, with a window only as far as the ring still holds what the
 * window needs there. The states of GDN and convolutions cannot: copies of them are kept (marks) after the first turn of the prompt, where the instructions and tools end (before the settings, if the template puts them there), and shortly before the end of
 * the last prompts. From the last fitting place on the prompt is read again.
 *
 * --draft-text [--draft-max N]: tokens are guessed from the text (../draft_text.h) and checked together, up to 8 in one request. From every row the sampler picks as it always does; a guess stays if the
 * pick is that token. So the answer is the one without guesses, whoever makes them. What stood behind a wrong guess is counted back, states with the places --undo makes.
 * --draft-mtp [--draft-max N]: the draft layer in the model's own file guesses (steps_draft.h), and the text where that promises more tokens in the same time. Without such a layer a note says so. */
static uint64_t mem_line(const char *what) { FILE *m = fopen("/proc/meminfo", "r"); char l[128]; uint64_t v = 0; const size_t n = strlen(what); while (m && fgets(l, sizeof l, m)) if (!strncmp(l, what, n)) v = strtoull(l + n, NULL, 10) << 10; if (m) fclose(m); return v; }
#include "../quasar/he_room.h"
#include "../quasar/he_talk.h"
#include "../draft_text.h"
#define HX_CHECK 8u /* tokens of a check at most, the known one included */
static int hx_text, hx_mtp; static uint32_t hx_guesses = 5; /* --draft-text, --draft-mtp, --draft-max */
#define HX_TAIL 16u /* what templates put after the last message, at most: "<|turn>model\n<|channel>thought\n<channel|>" */
#define HX_FIRST 256u /* a shorter first turn is not worth a mark */
static uint64_t hx_more(uint64_t want, uint64_t must); static void hx_note(const char *t) { fprintf(stderr, "note: %s\n", t); if (hx.fd >= 0) (void)hx_out(HX_NOTE, 0, t, strlen(t), NULL, 0); }

#ifdef HX_MOCK /* tests: test/serve_mock.h */
static int hx_states; static uint32_t hx_back;
#include "test/serve_mock.h"
#endif
/* why there is no start: for people. Every DIE of the loader comes here, too */
static void refused(const char *text) {
    char t[1200]; size_t n = 0; static const char *const own[][2] = { { "--context", "--ctx-size" }, { "--batch", "--ubatch-size" }, { "--parts", "--sessions" } }; /* hexed has other names for these options */
    for (const char *p = text; hx.on && *p && n + 20u < sizeof t;) { size_t i = 0; while (i < 3u && strncmp(p, own[i][0], strlen(own[i][0]))) i++; if (i == 3u) { t[n++] = *p++; continue; } n += (size_t)sprintf(t + n, "%s", own[i][1]); p += strlen(own[i][0]); }
    if (hx.on) { t[n] = 0; text = t; }
    fprintf(stderr, "%s: %s\n", hx.on == 2 ? "hexed" : "steps_gen", text); if (hx.out >= 0) dprintf(hx.out, "NO: %s\n", text);
    if (hx.fd >= 0) (void)hx_out(HX_FAILED, 0, text, strlen(text), NULL, 0); exit(2);
}
static void on_signal(int s) { (void)s; g_stop = 1; }

/* ---- hexed's options, turned into the loader's own: helper processes get those ---- */
static void hx_options(int *ac, char ***av) {
    char **a = *av; const int n = *ac; static char *w[32], ctx[24], most[24], lib[PATH_MAX]; const char *model = NULL, *parts = NULL, *kv[2] = { NULL, NULL }, *turn = NULL, *pack = NULL, *cap = NULL, *two = NULL; long long c = 32768, m = 0; int check = 0; const char *e = getenv("HEXED_ENGINE_FD"); hx.on = 1;
    for (int i = 1; i < n; i++) if (!strcmp(a[i], "--check")) check = 1; else if (!strcmp(a[i], "--repack")) check = 2;
    if (sc3_power_pick(getenv("HOST_ENGINE_POWER_MODE"))) DIE("HOST_ENGINE_POWER_MODE takes one of: default, burst, sustained_high_performance, high_performance, balanced, low_balanced, high_power_saver, power_saver, low_power_saver");
    if (check) dsp_engine_named(n, a, check == 2); /* its layout and its limits are those of the NPU in this machine */
    if (check == 2) hx.on = 2; else if (check) { hx.out = fcntl(1, F_DUPFD_CLOEXEC, 3); const int z = open("/dev/null", O_WRONLY); if (hx.out < 0 || z < 0) exit(2); dup2(z, 1); close(z); }
    else { dsp_engine_other(n, a); if (!e || (hx.fd = atoi(e)) < 3 || fcntl(hx.fd, F_SETFD, FD_CLOEXEC)) { hx.fd = -1; DIE("this program is a part of hexed: hexed here -m FILE"); } }
    for (int i = 1; i < n; i++) { const char *o = a[i], *x = i + 1 < n ? a[i + 1] : NULL; if (!strcmp(o, "--draft-text")) hx_text = 1; else if (!strcmp(o, "--draft-mtp")) hx_mtp = 1; if (!strcmp(o, "--check") || !strcmp(o, "--ubatch-exact") || !strcmp(o, "--draft-text") || !strcmp(o, "--draft-mtp")) continue; if (!x) DIE("%s: a value is missing", o); i++;
        if (!strcmp(o, "--model")) model = x; else if (!strcmp(o, "--repack")) pack = x; else if (!strcmp(o, "--ctx-size")) c = atoll(x); else if (!strcmp(o, "--ubatch-size")) m = atoll(x); else if (!strcmp(o, "--sessions")) parts = x; else if (!strcmp(o, "--draft-max")) { const long g = atol(x); if (g < 0 || g >= (long)HX_CHECK) DIE("--draft-max: 0 to %u", HX_CHECK - 1u); hx_guesses = (uint32_t)g; } else if (!strcmp(o, "--cache-type-k")) kv[0] = x; else if (!strcmp(o, "--cache-type-v")) kv[1] = x; else if (!strcmp(o, "--cache-rotation")) turn = x; else if (!strcmp(o, "--ram-headroom")) g_room = atof(x) * 1e9; else if (!strcmp(o, "--expert-ram")) cap = x; else if (!strcmp(o, "--two-stage")) two = x; else if (strcmp(o, "--conversations") /* one, READY says so */) DIE("%s: the universal loader does not have this option", o); }
    if (!model) DIE("no --model"); c &= ~31ll; if (c < 32 || c > 1048576) DIE("a context of %lld tokens: it has to be from 32 to 1048576", c); if (m < 0 || m > 8192) DIE("--batch: 1 to 8192"); if (!m) m = 4096; if (m > c) m = c;
    if (check) { static const int known[] = { 81, 79, 73 }; const ssize_t k = readlink("/proc/self/exe", lib, sizeof lib - 40); if (k <= 0) DIE("cannot find the folder of this program"); lib[k] = 0; char *b = strrchr(lib, '/') + 1; size_t i = 0; for (; i < 3u; i++) { snprintf(b, 40, "libsc3session-v%d.so", known[i]); if (!access(lib, R_OK)) break; } if (i == 3u) DIE("there is no NPU library beside this program"); }
    else { char why[400]; int v; if (dsp_library(NULL, 1, lib, &v, why, sizeof why)) DIE("%s", why); }
    snprintf(ctx, sizeof ctx, "%lld", c); snprintf(most, sizeof most, "%lld", m); int k = 0; w[k++] = a[0]; w[k++] = lib; w[k++] = (char *)model; w[k++] = (char *)"--context"; w[k++] = ctx; w[k++] = (char *)"--batch"; w[k++] = most; if (parts) { w[k++] = (char *)"--parts"; w[k++] = (char *)parts; } for (int i = 0; i < 2; i++) if (kv[i]) { w[k++] = (char *)(i ? "--cache-type-v" : "--cache-type-k"); w[k++] = (char *)kv[i]; } if (turn) { w[k++] = (char *)"--cache-rotation"; w[k++] = (char *)turn; } if (cap) { w[k++] = (char *)"--expert-ram"; w[k++] = (char *)cap; } if (two) { w[k++] = (char *)"--two-stage"; w[k++] = (char *)two; } if ((hx_text || hx_mtp) && hx_guesses) { w[k++] = (char *)"--undo"; w[k++] = (char *)"1"; } if (hx_mtp && hx_guesses) { w[k++] = (char *)"--draft-mtp"; w[k++] = (char *)"1"; } if (check) w[k++] = (char *)"--plan"; if (pack) { w[k++] = (char *)"--repack"; w[k++] = (char *)pack; } w[k] = NULL; *av = w; *ac = k; g_question = check == 1; if (!check) more_room = hx_more; /* a question has no other program give up memory */ told = hx_note;
}

/* ---- loading ---- */
static void *hx_loader(void *u) { (void)u;
    while (atomic_load(&hx.loading) == 1) { uint64_t k = atomic_load(&packed_); for (uint32_t i = 0; sh && i + 1u < n_parts; i++) k += atomic_load(&sh->part[i].packed); if (k > hx.total) k = hx.total; const struct hx_loading l = { (uint32_t)(k >> 20), (uint32_t)(hx.total >> 20) }; if (hx_out(HX_LOADING, 0, &l, sizeof l, NULL, 0)) { hx.end = 1; break; } usleep(250000); }
    return NULL; }
/* memory for all parts; what is missing, idle memory of other programs can give (he_room.h). By force only what there is no start without (must); else a model leaves experts on the SSD rather than let programs wait */
static uint64_t hx_more(uint64_t want, uint64_t must) {
    if (getenv("QUASAR_GEN_TEST_FREE")) return there_is();
    if (must) hr_make(want, must); else hr_try(want);
    const uint64_t have = there_is(); printf("ROOM: %.1f GB wanted, %.1f GB available, %s\n", (double)want / 1e9, (double)have / 1e9, hr_how()); return have; }
static void hx_make_room(void) {
    hx.total = weights(); const uint64_t need = need_of(&whole, n_parts), slack = g_exp_fit ? ROOM_SLACK : 0u, want = need + (uint64_t)g_room - (g_room > (double)slack ? slack : (uint64_t)g_room);
    uint64_t have = there_is(); if (have < want && g_exp_fit != 3) have = hx_more(want, want);
    if (have < want) DIE("not enough free memory: %.1f GB needed and %.1f GB to stay free, %.1f GB available, and other programs cannot give up more. What helps: closing programs, a shorter --context, a smaller file of this model%s", (double)need / 1e9, g_room / 1e9, (double)have / 1e9, ml.draft || whole.draft ? ", --no-draft-mtp (its draft layer)" : "");
}

/* ---- the conversation ---- */
#define HX_MARKS 3
static struct { uint32_t *ids, n /* tokens in the state */, high /* and how many there ever were since it was empty: so far the rings have been written */; struct { uint32_t at, order; } mark[HX_MARKS]; } co; static uint32_t hx_order; static int hx_states; static uint32_t hx_back = ~0u; /* states that cannot be counted back; how far rings can */
static void hx_know(void) { for (uint32_t i = 0; i < whole.n; i++) { const struct ms_step *m = whole.step + i; if (m->kind == MS_GDN || m->kind == MS_CONV) hx_states = 1; const uint32_t r = m->kind == MS_ATTENTION ? ring_of(m) : 0u, free_ = r > m->window + 64u ? r - m->window - 64u : 0u; if (r && free_ < hx_back) hx_back = free_; } }
#ifdef HX_MOCK
static void hx_fault(void) { if (HX_MOCK == 1) hx_back = ~0u; if (HX_MOCK == 2) hx_states = 0; }
#endif
static int hx_held; /* the last batch was a check: how many of its tokens stay, the next one tells, which has at most as many (SC3_STEPS_CHECK) */ _Static_assert(HX_CHECK == SC3_STEPS_CHECK_M, "tokens of a check");
static int hx_empty(void) { co.n = co.high = 0; hx_held = 0; dl_forget(); memset(co.mark, 0, sizeof co.mark); return clear_all(); }
static int hx_states_do(int back, uint32_t k) { if (back) hx_held = 0; for (uint32_t i = 0; i + 1u < n_parts; i++) if (ask_part(i, (struct ask){ .what = back ? 7u : 6u, .M = k })) return 1;
#ifdef HX_MOCK
    if (HX_MOCK == 3 && back) k ^= 1u;
#endif
    return copy_states(back, k); }
/* The first mark stays, of the others the oldest goes. Not being able to keep one is no failure: later more is read again */
static void hx_mark(void) {
    int low = -1, old = -1, at = -1; for (int i = 0; i < HX_MARKS; i++) { if (co.mark[i].at == co.n) return; if (!co.mark[i].at) at = i; else if (low < 0 || co.mark[i].at < co.mark[low].at) low = i; }
    for (int i = 0; i < HX_MARKS; i++) if (i != low && (old < 0 || co.mark[i].order < co.mark[old].order)) old = i;
    if (at < 0) at = old;
    co.mark[at].at = 0; if (hx_states_do(0, (uint32_t)at)) return; co.mark[at].at = co.n; co.mark[at].order = ++hx_order;
}
static int hx_turn_to(const uint32_t *p, uint32_t n) { /* as much of the prompt as possible is in the state afterwards: co.n. The last token is always read: its scores begin the answer */
    uint32_t k = 0; const uint32_t most = co.n < n - 1u ? co.n : n - 1u; while (k < most && co.ids[k] == p[k]) k++; if (k == co.n) return 0;
    int best = -1; for (int i = 0; i < HX_MARKS; i++) if (co.mark[i].at && co.mark[i].at <= k && (best < 0 || co.mark[i].at > co.mark[best].at)) best = i;
    const uint32_t to = !hx_states ? k : best < 0 ? 0u : co.mark[best].at; if (!to || co.high - to > hx_back) return hx_empty();
    if (hx_states && hx_states_do(1, (uint32_t)best)) return 1;
    co.n = to; for (int i = 0; i < HX_MARKS; i++) if (co.mark[i].at > to) co.mark[i].at = 0; return 0;
}

/* ---- requests ---- */
static double hx_dsp; /* us of the NPU's own clock */
static void hx_busy(uint64_t id, double *at, double *had) { const double now = us(); if (now - *at < 250e3) return; const struct hx_busy b = { (uint32_t)(hx_dsp - *had), (uint32_t)(now - *at) }; *at = now; *had = hx_dsp; (void)hx_out(HX_BUSY, id, &b, sizeof b, NULL, 0); }
static int hx_feed(const uint32_t *t, uint32_t m, int need) { hx_held = hx_states && need == 2 && m > 1u; g_check = hx_held ? SC3_STEPS_CHECK : 0u; const int bad = batch(t, co.n, m, need); g_check = 0; hx_dsp += last_dsp; if (bad) return 1; co.n += m; if (co.n > co.high) co.high = co.n; return 0; }
static uint32_t hx_settings(void) { /* the sign some templates put before settings such as the thinking level, behind instructions and tools; 0: the model has none */
    static uint32_t id; static int known; if (!known++) { static const char t[] = "[MODEL_SETTINGS]"; if (he_vocab_marker_at(v, t, sizeof t - 1u, &id) != sizeof t - 1u) id = 0;
#ifdef HX_MOCK
        id = HX_MOCK == 4 ? 0u : 901u;
#endif
    } return id; }
static uint32_t hx_first(const uint32_t *p, uint32_t n) { /* where the first turn ends: the sign that begins a turn comes first or, after the sign that begins a text, second, and comes again there. If settings stand before that place, where they begin: with another level all before them is still the same */
    uint32_t end = 0; for (uint32_t s = 0; s < 2u && s < n && !end; s++) for (uint32_t i = s + 1u; i < n; i++) if (p[i] == p[s]) { if (i >= HX_FIRST) end = i; break; }
    const uint32_t id = hx_settings(); for (uint32_t i = HX_FIRST; id && i < (end ? end : n); i++) if (p[i] == id) return i;
    return end; }
static double hx_draft_us; /* of this answer: time for the draft layer's guesses */
/* where the time of a written token went, all of it: us of n tokens, on the processor's clock (all, layers, head, pick) and on the NPU's (npu, npu_head; its steps in t_kind). ssd: ms a token of the experts' time */
struct hx_split { double all, layers, head, pick, npu, npu_head, draft /* the draft layer on the NPU; hx_draft_us: with all around it */; };
static void hx_split_say(const struct hx_split *w, uint32_t n, double ssd) {
    if (!n) return; const double t = 1e3 * n; double steps = 0; printf("TOKEN %.1f ms: NPU %.1f (", w->all / t, (w->npu + w->npu_head) / t);
    for (uint32_t k = 1; k < SC3_STEP_KINDS; k++) if (t_kind[k] > 0) { steps += t_kind[k]; printf("%s %.1f, ", kind_name(k), t_kind[k] / t); if (ssd > 0 && !strcmp(kind_name(k), "experts")) printf("of it waiting for the SSD %.1f, ", ssd); }
    printf("between steps %.1f, output layer %.1f), ", (w->npu - steps) / t, w->npu_head / t); if (hx_draft_us > 0) printf("the draft layer %.1f (NPU %.1f), ", hx_draft_us / t, w->draft / t);
    printf("handing over %.1f, choosing the token %.1f, the rest %.1f\n", (w->layers + w->head - w->npu - w->npu_head) / t, w->pick / t, (w->all - w->layers - w->head - w->pick - hx_draft_us) / t); }
/* ---- guesses ---- */
/* us of a request with n tokens, and of the scores of one row: taken once at the start, in sixteenths of a single token. Rounded, because a check's scores differ from a single token's in their last digits:
 * the same seed shall give the same text again */
/* draft: one guess of the draft layer, its scores included; p_hit, p_all: how often its first, second ... guess stayed, if those before it did; rate: the most tokens a sixteenth the text's guesses promise, or none */
static struct { double ms[HX_CHECK + 1u], row, hit[DC_N], all[DC_N], draft, p_hit[HX_CHECK], p_all[HX_CHECK], rate; uint32_t steps, drafted, kept, l_drafted, l_kept; int on, now, layer /* the guesses being checked are the draft layer's */; } gs_;
static int hx_eog(uint32_t t) { return he_vocab_is_eog(v, t); }
static int hx_costs(void) { /* on made-up tokens, in empty caches. 0, or 1 when the engine has failed */
    static const uint32_t n[] = { 1, 2, 3, 5, 8 }; uint32_t ids[HX_CHECK]; for (uint32_t i = 0; i < HX_CHECK; i++) ids[i] = (1000u + 37u * i) % ml.vocab; double t[5], h = 1e12;
    for (uint32_t k = 0; k < 5u; k++) { t[k] = 1e12; for (int j = 0; j < 3; j++) { uint32_t top; if (hx_feed(ids, n[k], 2)) return 1; if (last_host < t[k]) t[k] = last_host; const double a = us(); if (!scores(0, &top, 0)) return 1; if (us() - a < h) h = us() - a; } }
    const double u = t[0] / 16; gs_.row = round(h / u); for (uint32_t k = 0, m = 1; m <= HX_CHECK; m++) { while (n[k + 1u] < m) k++; const double x = m == 1u ? t[0] : t[k] + (t[k + 1u] - t[k]) * (m - n[k]) / (n[k + 1u] - n[k]); gs_.ms[m] = round(x / u); if (gs_.ms[m] < gs_.ms[m - 1u]) gs_.ms[m] = gs_.ms[m - 1u]; }
    if (ml.draft) { double g = 1e12; for (int j = 0; j < 4; j++) { uint32_t d, k; if (hx_feed(ids, 1u, 3)) return 1; dl_put(ids[0], co.n, 0); const double a = us(); if (dl_guess(1u, &d, &k, hx_eog)) return 1; if (us() - a < g) g = us() - a; } gs_.draft = round(g / u * 4) / 4; if (gs_.draft < .25) gs_.draft = .25; }
    printf("CHECKS ms of 1 to %u tokens:", HX_CHECK); for (uint32_t m = 1; m <= HX_CHECK; m++) printf(" %.1f", gs_.ms[m] * u / 1e3); printf("; scores of a row %.1f", h / 1e3); if (ml.draft) printf("; a guess of the draft layer %.1f", gs_.draft * u / 1e3); puts("");
#ifdef HX_MOCK
    memset(&mk_n, 0, sizeof mk_n); /* made-up tokens, of which the draft layer has not seen all */
#endif
    return hx_empty();
}
/* tests, QUASAR_DRAFT_TURNS=FILE: every second answer without guesses, the first one, too; which one had them goes into the file */
static int hx_turn(void) { static uint32_t n; const char *f = getenv("QUASAR_DRAFT_TURNS"); if (!f) return 1; const int on = n++ & 1u; FILE *o = fopen(f, "a"); if (o) { fprintf(o, "answer %u: %s\n", n, on ? "guesses" : "plain"); fclose(o); } return on; }
/* what may follow `known`, which stands at the text's end: how many guesses, and in *like how long the place they come from is alike. As many as bring the most tokens in the time they take, if that is more than without */
static uint32_t hx_guess(uint32_t known, uint32_t most, uint32_t *d, uint32_t *like) {
    uint32_t at = 0, best = 0; gs_.rate = 1.05 / (gs_.ms[1] + gs_.row); if (most > hx_guesses) most = hx_guesses; if (!gs_.now || !most || !(*like = dc_find(co.ids, co.n, known, &at))) return 0;
    double f = 1, sum = 1, rate = 1.05 / (gs_.ms[1] + gs_.row);
    for (uint32_t k = 0; k < most && at + k <= co.n; k++) { const int c = dc_class(*like + k); d[k] = at + k == co.n ? known : co.ids[at + k]; f *= gs_.hit[c] / gs_.all[c]; sum += f; const double r = sum / (gs_.ms[k + 2u] + gs_.row * sum); if (r > rate) { rate = r; best = k + 1u; } if (he_vocab_is_eog(v, d[k])) break; }
    gs_.rate = rate; return best;
}
/* the same from the draft layer, if it promises more than the text did (gs_.rate). Its list holds the tokens it has not seen yet; one guess each time that is nearly full, so that a layer that was wrong for a while gets another chance.
 * *n: how many, unchanged if none. 0, or 1 when the engine has failed */
#define HX_RATE(i) ((i) ? .6 : .7) /* how often the first and a later guess stay, before anything is known; as if seen 4 times */
static void hx_layer_begin(void) { for (uint32_t i = 0; i < HX_CHECK; i++) { gs_.p_all[i] = 4; gs_.p_hit[i] = 4 * HX_RATE(i); } gs_.layer = 0; gs_.l_drafted = gs_.l_kept = 0; }
static void hx_layer_seen(uint32_t k, uint32_t kept) { for (uint32_t i = 0; i < k && i <= kept; i++) { gs_.p_all[i] = .97 * gs_.p_all[i] + 1; gs_.p_hit[i] = .97 * gs_.p_hit[i] + (i < kept); } }
/* a step without guesses teaches nothing about them: what was learnt fades, or a few wrong ones would end the guessing for the rest of an answer */
static void hx_layer_fade(void) { for (uint32_t i = 0; i < HX_CHECK; i++) { gs_.p_all[i] += .07 * (4 - gs_.p_all[i]); gs_.p_hit[i] += .07 * (4 * HX_RATE(i) - gs_.p_hit[i]); } }
static int hx_layer(uint32_t most, uint32_t *d, uint32_t *n) {
    gs_.layer = 0; if (most > hx_guesses) most = hx_guesses; uint32_t best = 0; double f = 1, sum = 1, rate = gs_.rate;
    for (uint32_t k = 0; k < most; k++) { f *= gs_.p_hit[k] / gs_.p_all[k]; sum += f; const double r = sum / (gs_.ms[k + 2u] + gs_.row * sum + gs_.draft * (k + 1u)); if (r > rate) { rate = r; best = k + 1u; } }
    if (!best && !*n && most) hx_layer_fade();
    if (!best && dl_l.n < DL_FULL) return 0; const double t = us(); int bad; if (!best && (*n || !most)) bad = dl_flush(); else { uint32_t k = 0; bad = dl_guess(best ? best : 1u, d, &k, hx_eog); if (!bad && k) { *n = k; gs_.layer = 1; } } hx_draft_us += us() - t; return bad; }
/* the draft layer after the last m tokens of a prompt */
static int hx_layer_reads(const uint32_t *p, uint32_t m) { if (!ml.draft || !gs_.on) return 0; const double t = us(); const int bad = dl_read(p + co.n - m, co.n - m, m); hx_draft_us += us() - t; return bad; }
/* 0, or 1 when the engine has failed */
static int hx_generate(uint64_t id, const struct hx_generate *g, const uint32_t *p) {
    struct hx_done d = { .why = HX_ERROR, .prompt = g->tokens }; const uint32_t n = g->tokens; const double t0 = us(); double t1, b_at = t0, b_had = hx_dsp; int stop = 0, bad = 0;
    if (!n || n >= g_ctx) { hx_done(id, d, "the prompt is empty or longer than the context"); return 0; }
    for (uint32_t i = 0; i < n; i++) if (p[i] >= ml.vocab) { hx_done(id, d, "the prompt holds a token this engine cannot use"); return 0; }
    if (hx_turn_to(p, n)) { hx_done(id, d, "the conversation could not be brought back"); return 1; }
    (void)ts_set(ts_turn(ts_need(g->temp, g->top_k, g->top_p, g->min_p, g->repeat_last_n, g->repeat_penalty, g->presence_penalty, ml.logit_scale, ml.softcap)));
    memcpy(co.ids, p, (size_t)n * 4u); d.reused = co.n; hx_draft_us = 0; const uint32_t first = hx_states ? hx_first(p, n) : 0u, tail = hx_states && n > HX_TAIL ? n - HX_TAIL : 0u;
    while (co.n < n && !(stop = hx_stopped(id))) {
        uint32_t to = n; if (first > co.n && first < to) to = first;
        if (tail > co.n && tail < to) to = tail;
        const uint32_t fit =
#ifdef HX_MOCK
            HX_MOCK == 9 ? g_fit :
#endif
            hx_held && g_fit > HX_CHECK ? HX_CHECK : g_fit, m = to - co.n < fit ? to - co.n : fit; if (hx_feed(p + co.n, m, ml.draft && gs_.on ? 3 : co.n + m == n) || hx_layer_reads(p, m)) { hx_done(id, d, "the engine failed while reading the prompt"); return 1; }
        if (co.n < n && (co.n == first || co.n == tail)) hx_mark();
        const struct hx_reading r = { d.reused, co.n, n, 0 }; (void)hx_out(HX_READING, id, &r, sizeof r, NULL, 0); hx_busy(id, &b_at, &b_had); }
    t1 = us(); d.read_ms = (t1 - t0) / 1e3; if (hx_draft_us > 0) printf("READING %u tokens %.1f ms, of it the draft layer %.1f\n", co.n - d.reused, d.read_ms, hx_draft_us / 1e3); d.why = HX_CANCELLED; swap_say("reading", co.n - d.reused);
    void *z = g->temp > 0 || (g->repeat_last_n > 0 && (g->repeat_penalty != 1 || g->presence_penalty != 0)) ? hx_sampler_new(g, p) : NULL;
    struct hx_split w = { 0 }; memset(t_kind, 0, sizeof t_kind); uint32_t guess[HX_CHECK], ng = 0, row = 0, like = 0; dc_begin(gs_.hit, gs_.all); hx_layer_begin(); hx_draft_us = 0; dl_dsp = 0; const int layer = ml.draft && gs_.on; gs_.now = gs_.on && hx_turn(); gs_.steps = gs_.drafted = gs_.kept = 0; /* ng guesses are checked, row: the one whose scores come next. co.n counts only what has stayed */
    while (!stop) {
        const double a = us(); uint32_t top = 0; const float *s =
#ifdef HX_MOCK
            HX_MOCK == 6 && row ? scores(row - 1u, &top, z != NULL) :
#endif
            scores(row, &top, z != NULL); if (!s) { bad = 1; break; } hx_dsp += head_dsp; w.npu_head += head_dsp; const double b = us(); w.head += b - a;
        const int64_t t = z ? hx_sampler_pick(z, (float *)(uintptr_t)s, ml.vocab, row_high) : (int64_t)top; w.pick += us() - b; if (t < 0 || t >= (int64_t)ml.vocab || !isfinite(s[t])) { printf("unusable scores at position %u\n", co.n); bad = 1; break; }
        const uint32_t one = (uint32_t)t; if (he_vocab_is_eog(v, one)) { d.why = HX_END; break; }
        if (hx_out(HX_TOKENS, id, &one, 4, NULL, 0)) { hx.end = 1; break; }
        d.made++; if (z) hx_sampler_accept(z, one);
        if (d.made >= g->most || co.n >= g_ctx) { d.why = HX_LENGTH; break; }
        if (hx_stopped(id)) break;
#ifdef HX_MOCK
        if (HX_MOCK == 7 && row < ng) co.ids[co.n] = guess[row] = one;
#endif
        if (row < ng && one == guess[row]) { row++; co.n++; continue; } /* it is in the state already */
        if (ng) { if (gs_.layer) { hx_layer_seen(ng, row); gs_.l_kept += row; } else dc_seen(gs_.hit, gs_.all, like, ng, row); gs_.kept += row; }
        const uint32_t room = g_ctx - co.n - 1u, left = g->most - d.made - 1u; ng = hx_guess(one, room < left ? room : left, guess, &like); co.ids[co.n] = one;
        if (layer) { /* it sees what stayed, each with the model's own values before it, then the new token */
            for (uint32_t i =
#ifdef HX_MOCK
                HX_MOCK == 10 ? row :
#endif
                0u; i <= row; i++) dl_put(co.ids[co.n - row + i], co.n - row + i,
#ifdef HX_MOCK
                HX_MOCK == 11 && i ? i - 1u :
#endif
                i);
            if (gs_.now && (bad = hx_layer(room < left ? room : left, guess, &ng))) break; if (!gs_.now && dl_l.n >= DL_FULL && (bad = dl_flush())) break; hx_dsp += dl_dsp; w.draft += dl_dsp; dl_dsp = 0; }
        row = 0; gs_.steps++; gs_.drafted += ng; if (gs_.layer) gs_.l_drafted += ng;
        memcpy(co.ids + co.n + 1u, guess, ng * 4u); head_after = !ng; bad = hx_feed(co.ids + co.n, 1u + ng, 2); head_after = 0; if (bad) break;
#ifdef HX_MOCK
        if (HX_MOCK != 5)
#endif
        co.n -= ng;
        w.layers += last_host; w.npu += last_dsp;
        hx_busy(id, &b_at, &b_had); }
    if (layer && !bad) { for (uint32_t i = 0; i < row; i++) dl_put(co.ids[co.n - row + i], co.n - row + i, i); dl_end(co.n, row); if (dl_flush()) bad = 1; } /* what has stayed since the last guesses; the next prompt goes on from here */
    if (gs_.now) { gs_.kept += row; if (gs_.layer) gs_.l_kept += row; printf("GUESSES %u of %u stayed, %.2f tokens a step", gs_.kept, gs_.drafted, gs_.steps ? (double)d.made / gs_.steps : 0.); if (layer) { printf("; of the draft layer's %u of %u; its first, second ... guess:", gs_.l_kept, gs_.l_drafted); for (uint32_t i = 0; i < hx_guesses; i++) printf(" %.2f", gs_.p_hit[i] / gs_.p_all[i]); } puts(""); }
    hx_sampler_free(z); w.all = us() - t1; d.answer_ms = w.all / 1e3; if (bad) d.why = HX_ERROR; hx_split_say(&w, d.made, swap_say("writing", d.made));
    printf("request %llu: prompt %u (kept %u) in %.1f ms, answer %u in %.1f ms, end %u\n", (unsigned long long)id, n, d.reused, d.read_ms, d.made, d.answer_ms, d.why); (void)hx_done(id, d, bad ? "the engine failed while answering" : NULL);
    if (!bad && lseek(1, 0, SEEK_CUR) > (4 << 20)) { fflush(stdout); if (!ftruncate(1, 0)) (void)lseek(1, 0, SEEK_SET); } /* a server runs for a long time */
    return bad;
}
/* after plan(): loads and serves. The program's exit code */
static int hx_serve(void) {
    signal(SIGTERM, on_signal); signal(SIGINT, on_signal); char e[400]; v = he_vocab_open(gguf, e, sizeof e); if (!v) DIE("%s", e); hx_know();
#ifdef HX_MOCK
    hx_fault();
#endif
    if (!(co.ids = malloc(((size_t)g_ctx + 1u) * 4u))) DIE("out of memory");
    { const char *w = cores_open(); if (w) DIE("%s", w); } for (uint32_t k = 0; k + 1u < n_parts; k++) cores_child(hp[k].pid);
    hx_make_room(); atomic_store(&hx.loading, 1); const int told = !pthread_create(&hx.t, NULL, hx_loader, NULL); const int bad = open_all(); atomic_store(&hx.loading, 0); if (told) pthread_join(hx.t, NULL); if (bad) return 1;
    if ((hx_text || ml.draft) && hx_guesses) { if (hx_states && !g_undo) hx_note("drafting is left out: this NPU library cannot take back wrong guesses with a model of this kind"); else if (g_fit < HX_CHECK || g_ctx < 64u) hx_note("drafting is left out: the context or the batch is too small"); else if (hx_costs()) return 1; else gs_.on = 1; }
    const struct hx_ready r = { HX_VERSION, ml.vocab, g_ctx, 1u, g_fit, 0u }; int rc = 0; if (hx_out(HX_READY, 0, &r, sizeof r, NULL, 0)) hx.end = 1;
    while (!rc && !hx.end && !g_stop) {
        struct pollfd p = { hx.fd, POLLIN, 0 }; if (poll(&p, 1, 500) <= 0) { for (uint32_t k = 0; k + 1u < n_parts; k++) if (kill(hp[k].pid, 0) || waitpid(hp[k].pid, NULL, WNOHANG) > 0) { printf("part %u has ended\n", k + 1u); return 1; } continue; }
        struct hx_head h; if (hx_read(hx.fd, &h, sizeof h) || h.bytes > HX_MOST_BYTES) break;
        uint8_t *b = malloc((size_t)h.bytes + 1u); if (!b || (h.bytes && hx_read(hx.fd, b, h.bytes))) { free(b); break; }
        if (h.type == HX_QUIT) hx.end = 1; else if (h.type == HX_FORGET) rc = hx_empty();
        else if (h.type == HX_GENERATE && h.bytes >= sizeof(struct hx_generate)) { struct hx_generate g; memcpy(&g, b, sizeof g);
            if (g.slot || h.bytes != sizeof g + (uint64_t)g.tokens * 4u) { const struct hx_done d = { .why = HX_ERROR }; hx_done(h.request, d, "a damaged request"); } else { cores_begin(); rc = hx_generate(h.request, &g, (const uint32_t *)(const void *)(b + sizeof g)); cores_end(); } }
        free(b); }
    return close_all() | rc;
}
