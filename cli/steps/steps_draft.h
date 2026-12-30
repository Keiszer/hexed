/* steps_draft.h: guesses by a model's own draft layer (MTP), for every model whose file has one that model_steps.h can describe (ms_add_draft). Part of steps_gen.c; the server's part is in steps_serve.h.
 *
 * The layer takes a token t and h, the values the model ended with at the token before t, and ends with values from which the output layer reads the token after t. One matrix joins the two (SC3_STEP_JOIN); its row,
 * [weights * rms(embedding of t); weights * rms(h)], is made here. h is the model's row behind the output layer's norm; for a second guess in a row it is the draft layer's own, behind its own norm.
 *
 * It has a cache of its own, so it has to see every token that stays: those of a prompt right behind each batch (dl_read), those of an answer from a list (dl_put) before the next guess (dl_guess).
 * What it has not seen, or saw with another h, makes a guess worse and nothing else: a guess stays only if the model picks the same token. */
enum { DL_MOST = 64 /* tokens the list holds */, DL_FULL = DL_MOST - 16 };
static float *dl_e, *dl_h, *dl_o, *dl_by; /* weights: of the embedding's norm, of h's, of the output layer's norm, and what turns that one into the draft layer's own (NULL: it has none) */
static ggml_fp16_t *dl_last; static uint32_t dl_at; /* the second half of the row for the token at dl_at */ static struct { uint32_t n, pos, id[DL_MOST]; ggml_fp16_t *half; } dl_l; static double dl_dsp; /* us of the NPU */ static int dl_own; /* this row's h is the layer's own */
static void dl_forget(void) { dl_l.n = 0; dl_at = ~0u; }
static void dl_open(void) { /* at the plan, when the model file is open */
    const uint32_t W = ml.width; dl_e = malloc(W * 4u); dl_h = malloc(W * 4u); dl_o = malloc(W * 4u); dl_last = calloc(W, 2u); dl_l.half = malloc((size_t)DL_MOST * W * 2u); if (!dl_e || !dl_h || !dl_o || !dl_last || !dl_l.half) DIE("out of memory"); dl_forget();
    floats(dl_name("enorm"), 0, W, dl_e); floats(dl_name("hnorm"), 0, W, dl_h); floats(find("output_norm.weight") ? "output_norm.weight" : "token_embd_norm.weight", 0, W, dl_o);
    if (find(dl_name("shared_head_norm"))) { if (!(dl_by = malloc(W * 4u))) DIE("out of memory"); floats(dl_name("shared_head_norm"), 0, W, dl_by); for (uint32_t i = 0; i < W; i++) { dl_by[i] /= dl_o[i]; if (!isfinite(dl_by[i])) DIE("the output layer's norm has a weight of 0: --draft-mtp 0"); } } }
static float *dl_res(uint32_t t) { return (float *)(S.b[3] + SC3_PP_RES_OFF(H, g_cap)) + (size_t)t * ml.width; }
static ggml_fp16_t *dl_in(uint32_t t) { return (ggml_fp16_t *)(S.b[3] + SC3_STEPS_IN_OFF(H, g_cap)) + (size_t)t * 2u * ml.width; }
/* to = norm * rms(by * x). Bounded: a number too large for halves would end the engine, not only the guess */
static void dl_half(ggml_fp16_t *to, const float *x, const float *by, const float *norm) {
    static float v[8192]; const uint32_t W = ml.width; double z = 0; float ep; memcpy(&ep, &ml.eps_bits, 4); for (uint32_t i = 0; i < W; i++) { v[i] = by ? x[i] * by[i] : x[i]; z += (double)v[i] * v[i]; }
    const float f = (float)(1.0 / sqrt(z / W + ep)); for (uint32_t i = 0; i < W; i++) { const float a = v[i] * f * norm[i]; v[i] = a > 60000.f ? 60000.f : a > -60000.f ? a : -60000.f; } ggml_fp32_to_fp16_row(v, to, W); }
#ifdef HX_MOCK
static int mock_draft(const uint32_t *ids, uint32_t pos, uint32_t M);
#endif
/* the layer on M tokens from pos on, whose second halves lie there. Its values stand in the rows of the residual then. 0, or 1 with the reason on stderr */
static int dl_run(const uint32_t *ids, uint32_t pos, uint32_t M) {
    static float e[8192]; for (uint32_t t = 0; t < M; t++) { floats("token_embd.weight", (uint64_t)ids[t] * ml.width, ml.width, e); dl_half(dl_in(t), e, NULL, dl_e); } memset(dl_res(0), 0, (size_t)M * ml.width * 4u);
    const double was = last_dsp; last_dsp = 0;
#ifdef HX_MOCK
    const int bad = mock_draft(ids, pos, M);
#else
    const int bad = run_steps(main_n(), pos, M, ml.draft);
#endif
    dl_dsp += last_dsp; last_dsp = was; return bad; }
/* behind a batch of a prompt of which every row stands there. Afterwards the last one stands in row 0, for its scores */
static int dl_read(const uint32_t *ids, uint32_t pos, uint32_t m) {
    static float *keep; const uint32_t W = ml.width; if (!keep && !(keep = malloc(W * 4u))) return 1;
    if (dl_at == pos) memcpy(dl_in(0) + W, dl_last, W * 2u); else memset(dl_in(0) + W, 0, W * 2u); /* a text's first token, or gone back to: nothing before it is known */
    for (uint32_t t = 1; t < m; t++) dl_half(dl_in(t) + W, dl_res(t - 1u), dl_o, dl_h);
    memcpy(keep, dl_res(m - 1u), W * 4u); dl_half(dl_last, keep, dl_o, dl_h); dl_at = pos + m; const int bad = dl_run(ids, pos, m);
#ifdef HX_MOCK
    if (HX_MOCK != 12)
#endif
    memcpy(dl_res(0), keep, W * 4u);
    return bad; }
/* the token at pos goes into the list; row: where the one before it stands in the residual */
static void dl_put(uint32_t id, uint32_t pos, uint32_t row) {
    if (dl_l.n && (dl_l.pos + dl_l.n != pos || dl_l.n == DL_MOST)) dl_l.n = 0; if (!dl_l.n) dl_l.pos = pos; dl_half(dl_l.half + (size_t)dl_l.n * ml.width, dl_res(row), dl_o, dl_h); dl_l.id[dl_l.n++] = id; }
static void dl_end(uint32_t pos, uint32_t row) { dl_half(dl_last, dl_res(row), dl_o, dl_h); dl_at = pos; } /* no more tokens for now: the next one will come to pos */
static int dl_flush(void) { const uint32_t n = dl_l.n, W = ml.width; if (!n) return 0; for (uint32_t t = 0; t < n; t++) memcpy(dl_in(t) + W, dl_l.half + (size_t)t * W, W * 2u); dl_l.n = 0; return dl_run(dl_l.id, dl_l.pos, n); }
/* up to `most` tokens that may follow the last one of the list; *n: how many. stop: a token after which none follows. 0, or 1 when the engine has failed */
#ifdef HX_MOCK
static const float *mock_scores(uint32_t t, uint32_t *top, int all);
#endif
static int dl_guess(uint32_t most, uint32_t *d, uint32_t *n, int (*stop)(uint32_t)) {
    uint32_t row = dl_l.n - 1u, pos = dl_l.pos + dl_l.n; *n = 0; if (!dl_l.n) return 0; int bad = dl_flush();
    while (!bad) { float *x = dl_res(row); if (dl_by) for (uint32_t i = 0; i < ml.width; i++) x[i] *= dl_by[i]; /* the output layer puts its own norm on it; a common factor changes no order */
        uint32_t top; const double was = head_dsp; const float *s =
#ifdef HX_MOCK
            mock_scores(row, &top, 0);
#else
            scores(row, &top, 0);
#endif
        dl_dsp += head_dsp; head_dsp = was; if (!s) return 1; d[(*n)++] = top; if (*n == most || top >= ml.vocab || stop(top)) break;
        dl_half(dl_in(0) + ml.width, x, dl_o, dl_h); dl_own = 1; bad = dl_run(&top, pos++, 1u); dl_own = 0; row = 0; }
    if (*n && d[*n - 1u] >= ml.vocab) --*n; return bad; }
