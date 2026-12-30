/* serve_mock.h: in place of the NPU, for serve_check.py. Included by steps_serve.h with -DHX_MOCK=fault. The highest score after a token is a hash of everything the real engine would look at there:
 * the rows of keys and values that lie in each cache now (rings with what was written over), and the states in area 2. So a conversation wrongly gone back in answers differently from one read anew.
 * Faults: 1 rings count back as far as they like, 2 states are taken for something that can be counted back, 3 states are copied back from the wrong copy, 4 the first mark lies behind the settings, 5 a wrong guess stays in the state, 6 the row before the right one is read, 7 a guess stays unseen, 8 states are copied back and what waited of the last check stays,  9 a whole batch follows a check,
 * 10 the draft layer misses tokens that stayed, 11 it gets the values of the wrong row, 12 the scores after a prompt are read from its values. 0: none.
 * With a draft layer the rows of the residual hold numbers made from the place and the token (mk_row), and mock_draft looks whether the layer gets what it should: every token that stayed, and the values before each */
static struct { uint32_t ring, window; uint32_t *id; } mk[MS_MAX]; static int n_mk; static uint32_t mk_top[8192];
static uint64_t mk_mix(uint64_t h, uint64_t x) { h = (h ^ x) * 0xD6E8FEB86659FD93ull; return h ^ h >> 32; }
static int mock_open(void) {
    if (n_parts != 1u) { fprintf(stderr, "mock: a model in one part, please\n"); return 1; } asz[2] = used[2]; ar[2] = calloc(1, asz[2]); if (!ar[2]) return 1;
    for (uint32_t i = 0; i < ml.n; i++) if (ml.step[i].kind == MS_ATTENTION) { const uint32_t r = ring_of(ml.step + i); int k = 0; while (k < n_mk && !(mk[k].ring == (r ? r : g_ctx) && mk[k].window == ml.step[i].window)) k++; if (k == n_mk) { mk[n_mk].ring = r ? r : g_ctx; mk[n_mk].window = ml.step[i].window; if (!(mk[n_mk++].id = calloc(g_ctx, 4u))) return 1; } }
    if (ml.draft) { VOC = ml.vocab; if (!(H = calloc(1, sizeof *H)) || !(S.b[3] = calloc(1, s_bytes(VOC)))) return 1; H->ma_flags = 0; }
    for (int i = 0; i < 4; i++) { atomic_fetch_add(&packed_, hx.total / 4u); usleep(120000); } printf("mock: %d kinds of caches, states %d, back %u\n", n_mk, hx_states, hx_back); return 0;
}
static void mock_states(uint32_t id, uint64_t *h) { /* every piece of a state goes on by one token, or is looked at */
    for (uint32_t i = 0; i < ml.n; i++) { uint64_t at; if (ml.step[i].kind == MS_CONV) at = con[stp[i].index].state_off; else if (ml.step[i].kind == MS_GDN) at = gdx[stp[i].index].state_off; else continue; uint64_t x; memcpy(&x, ar[2] + at, 8); if (h) *h = mk_mix(*h, x); else { x = mk_mix(x + i, id + 1u); memcpy(ar[2] + at, &x, 8); } }
}
/* a check (g_check): the states in area 2 stay as they are, and what they would be after each of its tokens waits; the next batch takes what its position tells, as sc3_steps_kept does */
static uint64_t mk_wait[SC3_STEPS_CHECK_M + 1u][MS_MAX]; static struct sc3_steps_undo *mk_undo(void) { for (uint32_t i = 0; i < ml.n; i++) { const uint32_t at = ml.step[i].kind == MS_CONV ? con[stp[i].index].undo_off : ml.step[i].kind == MS_GDN ? gdx[stp[i].index].undo_off : 0u; if (at) return (struct sc3_steps_undo *)(void *)(ar[2] + at); } return NULL; }
static void mk_all(int back, uint64_t *v) { for (uint32_t i = 0; i < ml.n; i++) { const uint32_t at = ml.step[i].kind == MS_CONV ? con[stp[i].index].state_off : ml.step[i].kind == MS_GDN ? gdx[stp[i].index].state_off : ~0u; if (at != ~0u) { if (back) memcpy(ar[2] + at, v + i, 8); else memcpy(v + i, ar[2] + at, 8); } } }
static uint32_t mk_tok[1u << 15], mk_dr[1u << 15]; /* what the model and its draft layer saw last at each place */ static struct { uint32_t rows, zero, wrong, hole, scores; } mk_n; static float mk_v[8192]; static uint32_t mk_base; /* whose values stand in row 0 */
static const float *mk_row(uint32_t pos, uint32_t id, int own) { uint32_t z = pos * 2654435761u ^ id * 40503u ^ (own ? 77u : 0u); for (uint32_t i = 0; i < ml.width; i++) { z = z * 1664525u + 1013904223u; mk_v[i] = (float)(int)(z >> 12 & 1023u) / 512.f - 1.f; } return mk_v; }
static uint32_t mk_next(uint32_t a, uint32_t b) { uint64_t g = 5; g = mk_mix(g, a); g = mk_mix(g, b); return 1000u + (uint32_t)(g % 12u); }
static int mock_draft(const uint32_t *ids, uint32_t pos, uint32_t M) {
    static ggml_fp16_t h[8192]; const uint32_t W = ml.width; for (uint32_t p = 0; !dl_own && p < pos; p++) if (mk_dr[p] != mk_tok[p]) { mk_n.hole++; break; }
    for (uint32_t t = 0; t < M; t++) { const uint32_t p = pos + t; mk_n.rows++; const ggml_fp16_t *g = dl_in(t) + W; uint32_t z = 0; while (z < W && !g[z]) z++; if (z == W) mk_n.zero++; else { dl_half(h, mk_row(p - 1u, dl_own ? mk_dr[p - 1u] : mk_tok[p - 1u], dl_own), dl_o, dl_h); uint32_t off = 0; for (uint32_t i = 0; i < W; i++) off += abs((int)g[i] - (int)h[i]) > 2; if (off) mk_n.wrong++; }
        mk_dr[p] = ids[t]; }
    for (uint32_t t = 0; t < M; t++) { memcpy(dl_res(t), mk_row(pos + t, ids[t], 1), W * 4u); if (dl_by) for (uint32_t i = 0; i < W; i++) dl_res(t)[i] /= dl_by[i]; } mk_top[M - 1u] = pos + M > 1u ? mk_next(mk_dr[pos + M - 2u], mk_dr[pos + M - 1u]) : 1000u; last_dsp += 10; return 0; }
static void mock_say(void) { if (ml.draft) printf("mock: draft layer: %u rows, %u without the values before them, %u with wrong ones, %u times tokens missing, %u scores from other values\n", mk_n.rows, mk_n.zero, mk_n.wrong, mk_n.hole, mk_n.scores); }
static int mock_batch(const uint32_t *ids, uint32_t pos, uint32_t M, int need) {
    struct sc3_steps_undo *const u = hx_states ? mk_undo() : NULL; if (g_check && (!u || M > SC3_STEPS_CHECK_M)) { fprintf(stderr, "mock: a check of %u without a place\n", M); return 1; }
    if (u && u->n) { const uint32_t keep = pos - u->pos; if (keep > u->n || (keep && M > SC3_STEPS_CHECK_M)) { fprintf(stderr, "mock: %u tokens at %u after a check of %u at %u\n", M, pos, u->n, u->pos); return 1; } mk_all(1, mk_wait[keep]); u->n = 0; }
    if (g_check) mk_all(0, mk_wait[0]);
    if (!M || M > g_fit || pos + M > g_ctx) { fprintf(stderr, "mock: batch of %u at %u\n", M, pos); return 1; }
    for (uint32_t t = 0; t < M; t++) { for (int k = 0; k < n_mk; k++) mk[k].id[(pos + t) % mk[k].ring] = ids[t]; mock_states(ids[t], NULL); if (g_check) mk_all(0, mk_wait[t + 1u]); }
    mk_base = need == 2 ? pos : pos + M - 1u; if (ml.draft) { for (uint32_t t = 0; t < M; t++) mk_tok[pos + t] = ids[t]; for (uint32_t t = 0; t < M; t++) if (need >= 2 || t + 1u == M) memcpy(dl_res(need >= 2 ? t : 0u), mk_row(pos + t, ids[t], 0), ml.width * 4u); }
    last_dsp = 100; if (!need) return 0;
    /* a row for each token: what is written by now, seen from its place. MOCK_REPEAT: most tokens follow from the last two alone, so the text repeats itself and guesses stay; one in eight still depends on everything */
    static int rep = -1; if (rep < 0) rep = getenv("MOCK_REPEAT") != NULL; last_host = 20e3 + 3e3 * M;
    for (uint32_t t = need >= 2 ? 0u : M - 1u; t < M; t++) { const uint32_t end = pos + t + 1u; uint64_t h = end; for (int k = 0; k < n_mk; k++) { const uint32_t first = mk[k].window && end > mk[k].window ? end - mk[k].window : 0u; for (uint32_t p = first; p < end; p++) h = mk_mix(h, mk[k].id[p % mk[k].ring]); } if (g_check) mk_all(1, mk_wait[t + 1u]); if (g_check || t + 1u == M) mock_states(0, &h);
        uint32_t x = 1000u + (uint32_t)(h % 20000u); if (rep && end > 1u && h >> 20 & 7u) { x = mk_next(mk[0].id[(end - 2u) % mk[0].ring], mk[0].id[(end - 1u) % mk[0].ring]); }
        mk_top[need >= 2 ? t : 0u] = x; if (need == 3 && t + 1u == M) mk_top[0] = x; }
    if (g_check) { mk_all(1, mk_wait[0]); u->pos = pos; u->n = M; }
    return 0;
}
static const float *mock_scores(uint32_t t, uint32_t *top, int all) { static float *row; if (!row && !(row = malloc(ml.vocab * 4u))) return NULL; for (uint32_t i = 0; i < ml.vocab; i++) row[i] = i == mk_top[t] ? 50.f : 0.f; (void)all; *top = mk_top[t]; head_dsp = 10; return row; }
static const float *mock_scores_of(uint32_t t, uint32_t *top, int all) { if (ml.draft && memcmp(mk_row(mk_base + t, mk_tok[mk_base + t], 0), dl_res(t), ml.width * 4u)) mk_n.scores++; return mock_scores(t, top, all); }
static int mock_close(void) { mock_say(); return 0; }
static int mock_library(char *out, int *v) { const ssize_t k = readlink("/proc/self/exe", out, PATH_MAX - 40); if (k <= 0) return -1; out[k] = 0; strcpy(strrchr(out, '/') + 1, "libsc3session-v81.so"); *v = 81; return 0; }
#define open_all mock_open
#define close_all mock_close
#define batch mock_batch
#define scores mock_scores_of
#define dsp_library(a, b, out, v, why, n) mock_library(out, v)
#define dsp_engine_other(n, a) ((void)0)
#define dsp_engine_named(n, a, write) ((void)(write))
