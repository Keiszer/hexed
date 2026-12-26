/* host_engine - text in, text out for the Qwen3-1.7B session engine.
 * stdout carries only the generated text; notes and errors go to stderr. The engine's own log is kept aside and shown on failure.
 * Exit codes: 0 done, 1 engine failure, 2 refused (options or files), 4 unclean DSP shutdown, 130 interrupted. */
static void he_exit(int rc) __attribute__((noreturn));
#define SC3_HOST_ENGINE 1
#define main sc3_probe_main
#define _exit he_exit
#include "gguf_part.h"
#include "sc3_session_main.c"
#ifndef SC3_HOST_ENGINE_HOOKS
#error "sc3_session_main.c lacks the text-interface hooks (lost in a merge?): the program would generate but show nothing"
#endif
#undef main
#undef _exit
#include <limits.h>
#include <pthread.h>
#include <arm_neon.h>
#include <stdarg.h>
#include "he_vocab.h"
#include "he_pins.h"
#if !defined(SC3_ACTB_B) || !defined(SC3_P3_LIVE) || !defined(SC3_M5_PREFILL)
#error "host_engine needs SC3_ACTB_B, SC3_P3_LIVE and SC3_M5_PREFILL"
#endif
#ifdef SC3_M6_KV_Q8
#define HE_KV "q8"
#else
#define HE_KV "bf16"
#endif

static struct {
    he_vocab *v; FILE *out, *log; double temp, top_p; uint64_t rng[4], t0, t_first, t_last; uint32_t max, n, ids[SC3_SEQ_MAX + 1u]; int ignore_eos, special; const char *why;
    uint32_t n_prompt, steps; double prompt_ms, gen_ms;
} he;

/* ---- sampling: greedy, or temperature then top-p, on the host from the full score row ---- */
static uint64_t he_rand(void) { /* xoshiro256** */
    uint64_t *s = he.rng, x = s[1] * 5u, r = ((x << 7) | (x >> 57)) * 9u, t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = (s[3] << 45) | (s[3] >> 19); return r;
}
static void he_seed(uint64_t x) { for (int i = 0; i < 4; i++) { uint64_t z = (x += 0x9e3779b97f4a7c15ull); z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; he.rng[i] = z ^ (z >> 31); } }
typedef struct { float p; uint32_t id; } he_cand;
static int he_cmp(const void *a, const void *b) { const he_cand *x = a, *y = b; return x->p != y->p ? (x->p < y->p ? 1 : -1) : (x->id > y->id) - (x->id < y->id); }
static int he_sample(const float *l, uint32_t n, double temp, double top_p, double u, uint32_t *pick) {
    static float p[SC3_VOCAB]; static he_cand c[SC3_VOCAB]; float mx = -INFINITY; double sum = 0;
    for (uint32_t i = 0; i < n; i++) { if (!isfinite(l[i])) return -1; if (l[i] > mx) mx = l[i]; }
    const float k = (float)(1.0 / temp);
    for (uint32_t i = 0; i < n; i++) { p[i] = expf((l[i] - mx) * k); sum += p[i]; }
    /* Only the largest scores can be inside top-p, so sort just those: lower the cut until they hold enough. */
    const double want = top_p * sum; uint32_t m = 0; double got = 0;
    for (float cut = 1e-2f;; cut = cut > 1e-30f ? cut * 1e-3f : 0.f) { m = 0; got = 0; for (uint32_t i = 0; i < n; i++) if (p[i] >= cut) { c[m].p = p[i]; c[m++].id = i; got += p[i]; } if (got >= want || cut == 0.f) break; }
    if (top_p < 1.0) { qsort(c, m, sizeof *c, he_cmp); double s = 0; uint32_t e = 0; while (e < m) { s += c[e++].p; if (s >= want) break; } m = e; got = s; }
    double r = u * got; uint32_t i = 0;
    for (; i + 1u < m; i++) { r -= c[i].p; if (r < 0) break; }
    *pick = c[i].id; return 0;
}
static int he_pick(const float *logits, uint32_t argmax, uint32_t *pick) {
    *pick = argmax; if (scan_nan || scan_inf) return -1; /* counted by the scan just before */
    if (he.temp <= 0) return 0;
    return he_sample(logits, SC3_VOCAB, he.temp, he.top_p, (double)(he_rand() >> 11) * 0x1p-53, pick);
}
static int he_stopping(void) { if (g_stop) he.why = "interrupted"; return g_stop != 0; }
static int he_emit(uint32_t t) {
    he.t_last = now_ns(); if (!he.n) he.t_first = he.t_last;
    he.ids[he.n++] = t;
    if (!he.ignore_eos && he_vocab_is_eog(he.v, t)) { he.why = "end of text"; return 1; }
    char b[512]; const int32_t k = he_vocab_piece(he.v, t, he.special, b, sizeof b);
    if (k > 0 && (fwrite(b, 1, (size_t)k, he.out) != (size_t)k || fflush(he.out))) { he.why = "output closed"; return 1; }
    if (he_stopping()) return 1;
    if (he.n >= he.max) { he.why = "token limit"; return 1; }
    return 0;
}
static void he_timing(uint32_t np, double pms, uint32_t steps, double gms) { he.n_prompt = np; he.prompt_ms = pms; he.steps = steps; he.gen_ms = gms; }

/* ---- messages, engine log ---- */
static int refuse(const char *f, ...) { va_list a; va_start(a, f); fputs("host_engine: ", stderr); vfprintf(stderr, f, a); fputc('\n', stderr); va_end(a); return 2; }
static void show_log(void) {
    static char tail[24][400]; int n = 0; char l[400]; fflush(stdout); if (!he.log) return; rewind(he.log);
    while (fgets(l, sizeof l, he.log)) if (!strstr(l, "SC3LIVE_TOK")) memcpy(tail[n++ % 24], l, sizeof l);
    fputs("host_engine: last lines of the engine log:\n", stderr); for (int i = n > 24 ? n - 24 : 0; i < n; i++) fprintf(stderr, "  %s", tail[i % 24]);
}
static void he_exit(int rc) { if (he.log) { fputs("\nhost_engine: the DSP session did not shut down cleanly\n", stderr); show_log(); } _Exit(rc); }

/* ---- SHA-256 (Armv8 instructions): 2 GB of inputs are checked on every start ---- */
typedef struct { const char *path, *pin, *flag; char got[65]; int err; } he_file;
static void sha_blocks(uint32_t st[8], const uint8_t *p, size_t n) __attribute__((target("+sha2")));
static void sha_blocks(uint32_t st[8], const uint8_t *p, size_t n) {
    static const uint32_t K[64] = {0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
    uint32x4_t a = vld1q_u32(st), e = vld1q_u32(st + 4);
    for (; n; n--, p += 64) { uint32x4_t w[4], a0 = a, e0 = e; for (int i = 0; i < 4; i++) w[i] = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p + 16 * i)));
        for (int i = 0; i < 16; i++) { const uint32x4_t k = vaddq_u32(w[i & 3], vld1q_u32(K + 4 * i)), t = a; a = vsha256hq_u32(a, e, k); e = vsha256h2q_u32(e, t, k);
            if (i < 12) w[i & 3] = vsha256su1q_u32(vsha256su0q_u32(w[i & 3], w[(i + 1) & 3]), w[(i + 2) & 3], w[(i + 3) & 3]); }
        a = vaddq_u32(a, a0); e = vaddq_u32(e, e0); }
    vst1q_u32(st, a); vst1q_u32(st + 4, e);
}
static void *sha_file(void *arg) {
    he_file *f = arg; f->err = 1; int fd = open(f->path, O_RDONLY); if (fd < 0) return NULL; uint8_t *b = malloc((1u << 20) + 128); uint64_t tot = 0; size_t have = 0; ssize_t k;
    uint32_t st[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    while (b && (k = read(fd, b + have, (1u << 20) - have)) > 0) { tot += (uint64_t)k; have += (size_t)k; const size_t full = have / 64; sha_blocks(st, b, full); memmove(b, b + full * 64, have - full * 64); have -= full * 64; }
    if (b && k == 0) { b[have++] = 0x80; while (have % 64 != 56) b[have++] = 0; for (int i = 7; i >= 0; i--) b[have++] = (uint8_t)(tot * 8 >> (8 * i)); sha_blocks(st, b, have / 64); for (int i = 0; i < 8; i++) snprintf(f->got + 8 * i, 9, "%08x", st[i]); f->err = 0; }
    free(b); close(fd); return NULL;
}
static int check_files(he_file *f, int n) {
    pthread_t t[8]; int bad = 0; for (int i = 0; i < n; i++) if (pthread_create(&t[i], NULL, sha_file, &f[i])) return refuse("cannot start a checking thread"); for (int i = 0; i < n; i++) pthread_join(t[i], NULL);
    for (int i = 0; i < n; i++)
        if (f[i].err) bad = refuse("%s: cannot read %s", f[i].flag, f[i].path);
        else if (f[i].pin && strcmp(f[i].got, f[i].pin)) bad = refuse("%s: %s is not the supported file (sha256 %s, expected %s)", f[i].flag, f[i].path, f[i].got, f[i].pin);
    return bad;
}

/* ---- prompt ---- */
static uint32_t g_ids[SC3_SEQ_MAX]; static uint32_t g_nids;
static int add_text(const char *t, size_t n, int markers) {
    const int32_t cap = (int32_t)(SC3_SEQ_MAX - g_nids), k = he_vocab_encode(he.v, t, n, markers, g_ids + g_nids, cap);
    if (k < 0) return refuse("the prompt is too long: at least %u tokens, and this engine holds %u including the answer", g_nids + (uint32_t)-k, (unsigned)SC3_SEQ_MAX);
    g_nids += (uint32_t)k; return 0;
}
static int add_turn(const char *role, const char *text, size_t n) { /* the user's text never turns into control markers */
    char *b = malloc(strlen(role) + n + 2); if (!b) return refuse("out of memory"); const size_t r = (size_t)sprintf(b, "%s\n", role); memcpy(b + r, text, n);
    const int bad = add_text("<|im_start|>", 12, 1) || add_text(b, r + n, 0) || add_text("<|im_end|>", 10, 1) || add_text("\n", 1, 0); free(b); return bad ? 2 : 0;
}
static char *read_all(const char *path, size_t *n) {
    FILE *f = strcmp(path, "-") ? fopen(path, "rb") : stdin; char *b = NULL; size_t cap = 0; *n = 0; if (!f) return NULL;
    do { if (*n + 65536 > cap) { cap = *n + 65536 + cap; char *c = realloc(b, cap); if (!c) { free(b); return NULL; } b = c; } const size_t k = fread(b + *n, 1, 65536, f); *n += k; if (!k) break; } while (*n < (16u << 20));
    const int bad = ferror(f); if (f != stdin) fclose(f); if (bad) { free(b); return NULL; } return b;
}
static void help(void) {
#ifdef SC3_ALL_FORMATS
    printf("This build takes a Qwen3-1.7B GGUF in any mix of formats and picks the fastest kernel for each; --blobs is not needed.\n  --compact          use the smaller, slower kernels where a format has one\n\n");
#endif
    printf("host_engine - run Qwen3-1.7B (Q4_0) on the Hexagon DSP\n\n"
      "  host_engine --gguf M --plan-dir D --blobs B --a1act A  (--prompt TEXT | --prompt-file F | --prompt-ids 1,2,3) [options]\n\n"
      "Files (each is checked against its known checksum):\n  --gguf M           the model; also supplies the vocabulary\n  --plan-dir D       session plan (this build: %s attention cache, %u tokens)\n  --blobs B          repacked weights\n  --a1act A          reference activation\n  --engine SO        DSP library (default: libsc3session-v81.so next to this program)\n\n"
      "Prompt:\n  --prompt TEXT      continue this text; markers such as <|im_end|> are recognised\n  --prompt-file F    the same from a file, or - for standard input\n  --prompt-ids CSV   token ids instead of text\n  --chat             treat the prompt as a question to the assistant\n  --system TEXT      system message (with --chat)\n  --no-think         ask for the answer without a reasoning section (with --chat)\n\n"
      "Generation:\n  --gen-tokens N     most tokens to produce (default 256)\n  --temp T           0 always takes the likeliest token (default); above 0 samples\n  --top-p P          sample only from the likeliest tokens holding this share (needs --temp above 0)\n  --seed N           repeatable sampling; without it a random seed is used and printed\n  --ignore-eos       keep going past the end-of-text token\n\n"
      "Output:\n  --show-special     print control tokens too\n  --show-ids         list prompt and generated token ids on stderr\n  --tokenize         print the prompt's token ids and exit; the DSP is not used\n  --log F            write the engine's log to F\n  --power-mode P     clock and voltage of the DSP: " SC3_POWER_HELP "\n  --quiet            no summary\n  --help\n\nExit codes: 0 done, 1 engine failure, 2 refused, 4 unclean DSP shutdown, 130 interrupted.\n", HE_KV, (unsigned)SC3_SEQ_MAX);
}
static int number(const char *s, double lo, double hi, double *v) { char *e; errno = 0; *v = strtod(s, &e); return *s && !*e && !errno && *v >= lo && *v <= hi ? 0 : -1; }

#ifndef HE_NO_MAIN
int main(int argc, char **argv) {
    int have_power = 0;
    const char *gguf = NULL, *plan = NULL, *blobs = NULL, *a1 = NULL, *so = NULL, *prompt = NULL, *file = NULL, *csv = NULL, *sys = NULL, *logp = NULL; int chat = 0, nothink = 0, ids = 0, tokz = 0, quiet = 0, have_seed = 0, have_p = 0; uint64_t seed = 0; double x;
    he.max = 256; he.top_p = 1;
    const struct { const char *n; const char **v; } S[] = {{"--gguf",&gguf},{"--plan-dir",&plan},{"--blobs",&blobs},{"--a1act",&a1},{"--engine",&so},{"--prompt",&prompt},{"--prompt-file",&file},{"--prompt-ids",&csv},{"--system",&sys},{"--log",&logp}};
    const struct { const char *n; int *v; } B[] = {{"--chat",&chat},{"--no-think",&nothink},{"--ignore-eos",&he.ignore_eos},{"--show-special",&he.special},{"--show-ids",&ids},{"--tokenize",&tokz},{"--quiet",&quiet},
#ifdef SC3_ALL_FORMATS
        {"--compact",&g_fmt_compact},
#endif
    };
    for (int i = 1; i < argc; i++) { const char *o = argv[i]; int hit = 0;
        if (!strcmp(o, "--help") || !strcmp(o, "-h")) { help(); return 0; }
        for (size_t k = 0; k < sizeof B / sizeof *B; k++) if (!strcmp(o, B[k].n)) { *B[k].v = 1; hit = 1; }
        if (hit) continue;
        const char *a = i + 1 < argc ? argv[i + 1] : NULL;
        for (size_t k = 0; k < sizeof S / sizeof *S; k++) if (!strcmp(o, S[k].n)) { if (!a) return refuse("%s needs a value", o); if (*S[k].v) return refuse("%s given twice", o); *S[k].v = a; hit = 1; }
        if (!hit && !strcmp(o, "--gen-tokens")) { if (!a || number(a, 1, SC3_SEQ_MAX, &x) || x != floor(x)) return refuse("--gen-tokens takes a whole number from 1 to %u", (unsigned)SC3_SEQ_MAX); he.max = (uint32_t)x; hit = 1; }
        if (!hit && !strcmp(o, "--power-mode")) { if (!a || !*a || sc3_power_pick(a)) return refuse("--power-mode takes one of " SC3_POWER_HELP); have_power = hit = 1; }
        if (!hit && !strcmp(o, "--temp")) { if (!a || number(a, 0, 100, &he.temp) || (he.temp > 0 && he.temp < 0.01)) return refuse("--temp takes 0, or a number from 0.01 to 100"); hit = 1; }
        if (!hit && !strcmp(o, "--top-p")) { if (!a || number(a, 0, 1, &he.top_p) || he.top_p <= 0) return refuse("--top-p takes a number above 0, up to 1"); have_p = hit = 1; }
        if (!hit && !strcmp(o, "--seed")) { char *e = NULL; errno = 0; if (a) seed = strtoull(a, &e, 10); if (!a || *a < '0' || *a > '9' || *e || errno) return refuse("--seed takes a whole number"); have_seed = hit = 1; }
        if (!hit) return refuse("unknown option %s (see --help)", o);
        i++; }
    if ((prompt != NULL) + (file != NULL) + (csv != NULL) != 1) return refuse("give exactly one of --prompt, --prompt-file and --prompt-ids (see --help)");
    if (!have_power && sc3_power_pick(NULL)) return refuse(SC3_POWER_ENV " takes one of " SC3_POWER_HELP);
    if (!gguf) return refuse("--gguf is required");
    { static char first[PATH_MAX]; gguf = gguf_first_part(gguf, first, sizeof first); } /* whichever part of a split model is named */
#ifdef SC3_ALL_FORMATS
    if (!blobs) blobs = ""; /* the weights come from the GGUF */
#endif
    if (!tokz && (!plan || !blobs || !a1)) return refuse("%s is required", !plan ? "--plan-dir" : !blobs ? "--blobs" : "--a1act");
    if (!chat && (sys || nothink)) return refuse("%s needs --chat", sys ? "--system" : "--no-think");
    if (chat && csv) return refuse("--chat needs a text prompt");
    if (have_p && he.temp <= 0) return refuse("--top-p needs --temp above 0");
    char err[300] = ""; he.v = he_vocab_open(gguf, err, sizeof err); if (!he.v) return refuse("--gguf: %s: %s", gguf, err);
    if (he_vocab_size(he.v) != (int32_t)SC3_VOCAB) return refuse("--gguf: this engine is built for a vocabulary of %u tokens, the model has %d", (unsigned)SC3_VOCAB, he_vocab_size(he.v));
    if (csv) { const char *c = csv; do { char *e; if (*c < '0' || *c > '9') return refuse("--prompt-ids takes numbers separated by commas"); const unsigned long id = strtoul(c, &e, 10); if (id >= SC3_VOCAB) return refuse("--prompt-ids: %lu is not a token of this model", id); if (g_nids >= SC3_SEQ_MAX) return refuse("--prompt-ids: too many tokens"); g_ids[g_nids++] = (uint32_t)id; c = e; } while (*c == ',' && c++); if (*c) return refuse("--prompt-ids takes numbers separated by commas"); }
    else { size_t n; char *own = NULL; if (file) { own = read_all(file, &n); if (!own) return refuse("--prompt-file: cannot read %s", file); prompt = own; } else n = strlen(prompt);
        if (chat) { const char *t = he_vocab_chat_template(he.v); if (!t || !strstr(t, "<|im_start|>")) return refuse("--chat: this model has no chat format this program knows");
            if ((sys && add_turn("system", sys, strlen(sys))) || add_turn("user", prompt, n) || add_text("<|im_start|>assistant\n", 22, 1) || (nothink && add_text("<think>\n\n</think>\n\n", 19, 1))) return 2; }
        else if (add_text(prompt, n, 1)) return 2;
        free(own); }
    if (!g_nids) return refuse("the prompt is empty");
    if (tokz) { for (uint32_t i = 0; i < g_nids; i++) printf("%s%u", i ? "," : "", g_ids[i]); puts(""); return fflush(stdout) ? 1 : 0; }
    if (g_nids >= SC3_SEQ_MAX) return refuse("the prompt is too long: %u tokens, and this engine holds %u including the answer", g_nids, (unsigned)SC3_SEQ_MAX);
    char self[PATH_MAX], lib[PATH_MAX]; if (!so) { const ssize_t k = readlink("/proc/self/exe", self, sizeof self - 32); if (k < 0) return refuse("--engine is required here"); self[k] = 0; strcpy(strrchr(self, '/') + 1, "libsc3session-v81.so"); so = self; }
    if (!realpath(so, lib)) return refuse("--engine: cannot find %s", so);
    char pp[5][PATH_MAX]; he_file F[8] = {{gguf, HE_PIN_GGUF, "--gguf", "", 0}, {blobs, HE_PIN_BLOBS, "--blobs", "", 0}, {a1, HE_PIN_A1ACT, "--a1act", "", 0}};
    for (int i = 0; i < 5; i++) { if (snprintf(pp[i], PATH_MAX, "%s/%s", plan, he_plan_pins[i][0]) >= PATH_MAX) return refuse("--plan-dir: path too long"); F[3 + i] = (he_file){pp[i], he_plan_pins[i][1], "--plan-dir", "", 0}; }
#ifdef SC3_ALL_FORMATS
    F[1] = F[0]; F[1].pin = NULL; /* any Qwen3-1.7B GGUF: the loader checks its shape and scales */
    const int bad = check_files(F + 1, 7); if (bad) return bad;
    if (!quiet && strcmp(F[1].got, HE_PIN_GGUF)) fprintf(stderr, "host_engine: note: no known checksum for %s, so its contents are not verified\n", gguf);
#else
    const int bad = check_files(F, 8); if (bad) return bad;
#endif
    if (he.temp > 0) { if (!have_seed) { FILE *r = fopen("/dev/urandom", "rb"); if (!r || fread(&seed, 8, 1, r) != 1) return refuse("cannot get a random seed; use --seed"); fclose(r); seed >>= 11; } he_seed(seed); }
    /* the engine prints its log on stdout: move that aside, keep the real stdout for the text */
    fflush(stdout); const int fd = dup(1); he.out = fd < 0 ? NULL : fdopen(fd, "wb"); he.log = logp ? fopen(logp, "w+") : tmpfile();
    if (!he.out || !he.log || dup2(fileno(he.log), 1) < 0) { he.log = NULL; return refuse("%s", logp ? "--log: cannot write there" : "cannot set up output"); }
    struct sigaction sa; memset(&sa, 0, sizeof sa); sa.sa_handler = on_signal; sigaction(SIGINT, &sa, NULL); sigaction(SIGTERM, &sa, NULL); signal(SIGPIPE, SIG_IGN);
    char *list = malloc(g_nids * 8u + 8u), *w = list; if (!list) return refuse("out of memory"); for (uint32_t i = 0; i < g_nids; i++) w += sprintf(w, "%s%u", i ? "," : "", g_ids[i]);
    g_so_abs = lib; g_arm = "live-gen"; plan_t pl; const char *f;
    if (load_plan(plan, &pl) != 0) { show_log(); return refuse("--plan-dir: cannot load the plan"); }
    if ((f = validate_header(&pl.hdr, &pl.exp_hdr, 1, &pl)) != NULL) return refuse("--plan-dir: the plan does not fit this build (%s)", f);
    struct sess s; memset(&s, 0, sizeof s); s.w_fd = s.s_fd = -1; s.ma_mode = pl.is_ma; he.why = "context full";
    he.t0 = now_ns(); int rc = run_live_gen(&s, &pl, blobs, a1, gguf, list, he.max);
    if (he.n) { fputc('\n', he.out); fflush(he.out); }
    if (ids) { fprintf(stderr, "prompt_ids=%s\nids=", list); for (uint32_t i = 0; i < he.n; i++) fprintf(stderr, "%s%u", i ? "," : "", he.ids[i]); fputc('\n', stderr); }
    if (rc) { fprintf(stderr, "host_engine: the engine failed (%s)\n", g_fail_rung[0] ? g_fail_rung : "unknown"); show_log(); return rc == 2 ? 2 : 1; }
    if (!quiet) { fprintf(stderr, "[%u prompt tokens in %.0f ms, %u generated", he.n_prompt, he.prompt_ms, he.n); if (he.steps) fprintf(stderr, " at %.1f tokens/s on the DSP, %.1f overall", 1000.0 * he.steps / he.gen_ms, 1e9 * (he.n - 1) / (double)(he.t_last - he.t_first)); fprintf(stderr, "; stopped: %s", he.why); if (he.temp > 0) fprintf(stderr, "; seed %llu", (unsigned long long)seed); fputs("]\n", stderr); }
    he_vocab_close(he.v); return !strcmp(he.why, "interrupted") ? 130 : 0;
}
#endif
