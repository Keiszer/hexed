/* he_twostage.h: the output layer in two stages (sc3_twostage.h), the program's part. Off unless QUASAR_TWO_STAGE names the file. The session with the output layer is told when an answer needs all scores
 * (sh->whole) and when not. A token that was not scored gets TS_NONE: finite, for he_row.h's test, and so low that no sampler that asks for the 20 best can see it. */
#ifndef HE_TWOSTAGE_H
#define HE_TWOSTAGE_H
#define TS_NONE (-1e30f)
/* the scores of a row as if all had been made: v[n], high[HE_BLOCKS(n)]. 0, or -1: not such a row */
_Static_assert(SC3_TS_K <= 256u, "struct ts_was");
/* was: what the last call left there. Then only that is cleared; filling the whole row, 1 MB, took as long for every token of a check */
static int ts_row(float *v, const struct sc3_ts_out *o, uint32_t n, float *high, struct ts_was *was) {
    if (!o->n || o->n > SC3_TS_K || o->certain != 1u) return -1;
    const float32x4_t none = vdupq_n_f32(TS_NONE); uint32_t i = 0; const uint32_t left = was->n; was->n = 0;
    if (left && left <= SC3_TS_K && was->vocab == n) { for (uint32_t k = 0; k < left; k++) { const uint32_t s = was->strip[k]; for (uint32_t j = 0; j < 32u; j += 4u) vst1q_f32(v + s * 32u + j, none); } i = n; }
    for (; i + 16u <= n; i += 16u) { vst1q_f32(v + i, none); vst1q_f32(v + i + 4u, none); vst1q_f32(v + i + 8u, none); vst1q_f32(v + i + 12u, none); } for (; i < n; i++) v[i] = TS_NONE;
    for (i = 0; i < HE_BLOCKS(n); i++) high[i] = TS_NONE;
    for (uint32_t k = 0; k < o->n; k++) { const uint32_t s = o->strip[k]; if ((s + 1u) * 32u > n) return -1; memcpy(v + s * 32u, o->v[k], 128); float m = v[s * 32u]; for (uint32_t j = 1; j < 32u; j++) m = v[s * 32u + j] > m ? v[s * 32u + j] : m; float *h = high + s / 2u; if (m > *h) *h = m; }
    memcpy(was->strip, o->strip, o->n * sizeof o->strip[0]); was->vocab = n; was->n = o->n; return 0;
}
#ifndef TS_ROW_ONLY /* the test, test/twostage_test.c, takes only the function above */
/* which model file a small matrix belongs to, at byte 80 of its header (sim-test/head2/mark.py): FNV-1a over the model file's size, its first and its last 64 KB. A small matrix of another model would leave good tokens out */
static uint64_t ts_model_tag(const char *model) { /* 0: unreadable */
    static uint8_t b[8 + 2 * 65536]; struct stat st; const int f = open(model, O_RDONLY); uint64_t h = 0xcbf29ce484222325ull; if (f < 0) return 0;
    if (fstat(f, &st) || st.st_size < 65536) { close(f); return 0; }
    const uint64_t n = (uint64_t)st.st_size; memcpy(b, &n, 8); const int bad = pread(f, b + 8, 65536, 0) != 65536 || pread(f, b + 8 + 65536, 65536, (off_t)(n - 65536u)) != 65536; close(f); if (bad) return 0;
    for (size_t i = 0; i < sizeof b; i++) h = (h ^ b[i]) * 0x100000001b3ull;
    return h ? h : 1u; }
static int ts_fits(const char *file, const char *model) { uint64_t t = 0; const int f = open(file, O_RDONLY); if (f < 0) return 0; const int ok = pread(f, &t, 8, 80) == 8; close(f); return ok && t && t == ts_model_tag(model); }
static uint32_t ts_on, ts_n, ts_all; static double ts_us[6]; /* what the session does now; rows answered in two stages, and rows that were asked for so but needed the whole matrix; time by phase */
/* before a request that makes scores: 0, or the status of a refusal, after which all goes on with the whole matrix */
static int ts_set(int on) {
    if (ts_ar < 0 || (uint32_t)on == ts_on) return 0;
    static uint32_t K; static float far; if (!K) { const char *e = getenv("QUASAR_TWO_STAGE_K"); K = e ? (uint32_t)atoi(e) : 256u; /* as fast as 128 on the NPU, eight times closer (2026-12-27) */ e = getenv("QUASAR_TWO_STAGE_FAR"); far = e ? (float)atof(e) : 2.f; }
    uint32_t bits; memcpy(&bits, &far, 4); struct sc3_rsp r; memcpy(S.b[3] + SC3_HEAD_LOGITS_OFF(H), &ts_head, sizeof ts_head);
    const int st = packet(SC3_OP_QWEN4_TWO_STAGE, on ? K : 0u, bits, (uint32_t)ts_ar, &r); if (st) { printf("two stages refused: status %d; the whole output matrix is used\n", st); ts_ar = -1; ts_on = 0; return st; }
    ts_on = (uint32_t)on; return 0;
}
static void ts_note(const struct sc3_ts_out *o, uint32_t rows) { ts_n += rows; for (int i = 0; i < 6; i++) ts_us[i] += o->us[i] / 19.2; }
static void ts_report(void) { /* QUASAR_TWO_STAGE_LOG=F: into that file as well */
    if (!ts_n && !ts_all) return;
    char t[300]; int k = snprintf(t, sizeof t, "TWO STAGES: %u rows, %u more were not certain and needed the whole matrix; us a row:", ts_n, ts_all); for (int i = 0; i < 6; i++) k += snprintf(t + k, sizeof t - (size_t)k, " %.0f", ts_n ? ts_us[i] / ts_n : 0.); puts(t);
    const char *f = getenv("QUASAR_TWO_STAGE_LOG"); FILE *o = f ? fopen(f, "a") : NULL; if (o) { fprintf(o, "%s\n", t); fclose(o); } }
#endif
#endif
