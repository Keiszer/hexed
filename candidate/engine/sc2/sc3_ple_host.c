/* See sc3_ple_host.h. */
#define _GNU_SOURCE 1
#include "sc3_ple_host.h"
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

struct rd { FILE *f; int bad; };
static void get(struct rd *r, void *p, size_t n) { if (r->bad || fread(p, 1, n, r->f) != n) { r->bad = 1; memset(p, 0, n); } }
static uint32_t u32(struct rd *r) { uint32_t v; get(r, &v, 4); return v; }
static uint64_t u64(struct rd *r) { uint64_t v; get(r, &v, 8); return v; }
static void skip(struct rd *r, uint64_t n) { if (!r->bad && (n > INT64_MAX || fseeko(r->f, (off_t)n, SEEK_CUR))) r->bad = 1; }
static void str(struct rd *r, char *s, size_t cap) { /* longer names never match anything here */
    const uint64_t n = u64(r); if (n < cap) { get(r, s, (size_t)n); s[n] = 0; } else { s[0] = 0; skip(r, n); }
}
static uint64_t width(uint32_t t) { static const uint8_t w[13] = { 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8 }; return t < 13 ? w[t] : 0; }
static uint64_t integer(struct rd *r, uint32_t t) { uint64_t v = 0; const uint64_t w = width(t); if (!w || t == 6 || t == 7 || t == 12) { r->bad = 1; return 0; } get(r, &v, w); if ((t == 1 || t == 3 || t == 5 || t == 11) && (v >> (8 * w - 1))) r->bad = 1; return v; }

/* What one GGUF file says: settings of the engram step, its place in a split set, and the table if it is in this file. */
enum { S_MULT = 1, S_OFF = 2, S_MOD = 4, S_EOS = 8, S_NGRAM = 16, S_PER = 32, S_DIM = 64, S_ALL = 127 };
struct info { struct sc3_ple_keys k; unsigned have; uint64_t ngram, per, dim, part, parts, tensors; int found; uint32_t type; uint64_t rows, data; };
static const char *base_of(const char *p) { const char *b = strrchr(p, '/'); return b ? b + 1 : p; }
static const char *lacking(unsigned have) {
    static const char *n[] = { "layer_multipliers", "head_offsets", "head_vocab_sizes", "eos_token_id", "ngram_size", "heads_per_ngram", "embedding_length_per_layer_input" };
    for (int i = 0; i < 7; i++) if (!(have >> i & 1)) return n[i];
    return "";
}
static int scan(const char *path, struct info *o, char err[200]) {
    memset(o, 0, sizeof *o); struct sc3_ple_keys *k = &o->k; struct rd file = { fopen(path, "rb"), 0 }, *r = &file; if (!r->f) { snprintf(err, 200, "cannot open %.150s", path); return -1; }
    char m[4]; uint64_t align = 32; get(r, m, 4); const uint32_t ver = u32(r); const uint64_t nt = u64(r), nk = u64(r);
    if (r->bad || memcmp(m, "GGUF", 4) || (ver != 2 && ver != 3)) { fclose(r->f); snprintf(err, 200, "not a GGUF file"); return -1; }
    for (uint64_t i = 0; i < nk && !r->bad; i++) { /* settings nobody here knows are passed over */
        char n[96]; str(r, n, sizeof n); const uint32_t t = u32(r); const char *p = strstr(n, ".ple."); p = p ? p + 5 : "";
        if (t == 9) {
            const uint32_t e = u32(r); const uint64_t c = u64(r); uint64_t *d = NULL, want = 0; unsigned bit = 0;
            if (!strcmp(p, "layer_multipliers")) { d = k->mult; want = 3; bit = S_MULT; } else if (!strcmp(p, "head_offsets")) { d = k->off; want = SC3_PLE_HEADS; bit = S_OFF; } else if (!strcmp(p, "head_vocab_sizes")) { d = k->mod; want = SC3_PLE_HEADS; bit = S_MOD; }
            if (d) { if (c != want) { fclose(r->f); snprintf(err, 200, "%s has %llu entries, want %llu", n, (unsigned long long)c, (unsigned long long)want); return -1; } for (uint64_t j = 0; j < c; j++) d[j] = integer(r, e); o->have |= bit; }
            else if (e == 8) for (uint64_t j = 0; j < c && !r->bad; j++) skip(r, u64(r));
            else if (width(e) && c < INT64_MAX / 8) skip(r, c * width(e)); else r->bad = 1;
        } else if (t == 8) skip(r, u64(r));
        else if (!strcmp(p, "ngram_size")) { o->ngram = integer(r, t); o->have |= S_NGRAM; }
        else if (!strcmp(p, "heads_per_ngram")) { o->per = integer(r, t); o->have |= S_PER; }
        else if (!strcmp(p, "eos_token_id")) { k->eos = (uint32_t)integer(r, t); o->have |= S_EOS; }
        else if (!strcmp(p, "image_token_id")) k->image = (uint32_t)integer(r, t);
        else if (strstr(n, ".embedding_length_per_layer_input")) { o->dim = integer(r, t); o->have |= S_DIM; }
        else if (!strcmp(n, "general.alignment")) align = integer(r, t);
        else if (!strcmp(n, "split.no")) o->part = integer(r, t);
        else if (!strcmp(n, "split.count")) o->parts = integer(r, t);
        else if (!strcmp(n, "split.tensors.count")) o->tensors = integer(r, t);
        else if (width(t)) skip(r, width(t)); else r->bad = 1;
    }
    if (!align || (align & (align - 1))) r->bad = 1;
    for (uint64_t i = 0; i < nt && !r->bad; i++) {
        char n[96]; str(r, n, sizeof n); const uint32_t nd = u32(r); uint64_t d[4] = { 1, 1, 1, 1 }; if (nd > 4) { r->bad = 1; break; } for (uint32_t j = 0; j < nd; j++) d[j] = u64(r); const uint32_t ty = u32(r); const uint64_t off = u64(r);
        if (!strcmp(n, "per_layer_token_embd.scale")) { fclose(r->f); snprintf(err, 200, "table has a separate scale: not supported"); return -1; }
        if (!strcmp(n, "per_layer_token_embd.weight")) { o->found = nd == 2 && d[0] == SC3_PLE_DIM ? 1 : 2; o->type = ty; o->rows = d[1]; o->data = off; }
    }
    if (!r->bad && o->found) { const uint64_t base = ((uint64_t)ftello(r->f) + align - 1) & ~(align - 1); if (o->data > INT64_MAX - base) r->bad = 1; else o->data += base; }
    fclose(r->f); if (r->bad) { snprintf(err, 200, "damaged GGUF header"); return -1; }
    return 0;
}
/* The path of another part of the same split set, by the usual name NAME-00001-of-00002.gguf. 0, or -1 when this file does not say it is one. */
#define TAIL 20 /* -00001-of-00002.gguf */
static int part_path(const char *path, const struct info *o, uint64_t no, char *out, size_t cap) {
    char want[48]; const size_t n = strlen(path); if (o->parts < 2 || o->parts > 9999 || o->part >= o->parts || !o->tensors || n <= TAIL) return -1;
    snprintf(want, sizeof want, "-%05u-of-%05u.gguf", (unsigned)o->part + 1u, (unsigned)o->parts); if (strcmp(path + n - TAIL, want)) return -1;
    return snprintf(out, cap, "%.*s-%05u-of-%05u.gguf", (int)(n - TAIL), path, (unsigned)no + 1u, (unsigned)o->parts) < (int)cap ? 0 : -1;
}
/* Goes through the other parts of the set until one has the settings (table = 0) or the table (1). 1 found, 0 not; a part that belongs elsewhere is passed over. */
static int elsewhere(const char *path, const struct info *o, int table, char *where, size_t cap, struct info *out) {
    char e[200]; for (uint64_t i = 0; i < o->parts; i++) {
        if (i == o->part) continue;
        if (part_path(path, o, i, where, cap)) return 0;
        if (access(where, R_OK) || scan(where, out, e) || out->part != i || out->parts != o->parts || out->tensors != o->tensors) continue;
        if (table ? out->found : out->have != 0) return 1;
    }
    return 0;
}
/* The settings that go with a file: its own, otherwise those of its split set. */
static int settings(const char *path, const struct info *own, struct sc3_ple_keys *k, char err[200]) {
    struct info b; char where[4096]; const struct info *o = own; const char *in = path;
    if (!own->have && elsewhere(path, own, 0, where, sizeof where, &b)) { o = &b; in = where; }
    if (o->have != S_ALL) { const int set = !own->have && own->parts > 1; snprintf(err, 200, "engram settings missing: no %s in %.90s%s", lacking(o->have), base_of(in), set ? " or the other parts of its set that are here" : ""); return -1; }
    *k = o->k;
    if (o->ngram != 3 || o->per != 8 || o->dim != SC3_PLE_DIM) { snprintf(err, 200, "unsupported engram shape: n-gram %llu, %llu heads each, width %llu", (unsigned long long)o->ngram, (unsigned long long)o->per, (unsigned long long)o->dim); return -1; }
    for (int h = 0; h < SC3_PLE_HEADS; h++) if (!k->mod[h] || k->mod[h] > INT32_MAX || k->off[h] > INT32_MAX - k->mod[h]) { snprintf(err, 200, "engram head %d is out of range", h); return -1; }
    if (!k->image) k->image = k->eos;
    return 0;
}
static const char *format_name(uint32_t t, char b[24]) {
    static const struct { uint32_t t; const char *n; } N[] = { {0,"F32"},{1,"F16"},{2,"Q4_0"},{3,"Q4_1"},{6,"Q5_0"},{7,"Q5_1"},{8,"Q8_0"},{10,"Q2_K"},{11,"Q3_K"},{12,"Q4_K"},{13,"Q5_K"},{14,"Q6_K"},{16,"IQ2_XXS"},{17,"IQ2_XS"},{18,"IQ3_XXS"},{19,"IQ1_S"},{20,"IQ4_NL"},{21,"IQ3_S"},{22,"IQ2_S"},{23,"IQ4_XS"},{29,"IQ1_M"},{30,"BF16"},{34,"TQ1_0"},{35,"TQ2_0"} };
    for (size_t i = 0; i < sizeof N / sizeof *N; i++) if (N[i].t == t) return N[i].n;
    snprintf(b, 24, "number %u", t); return b;
}
int sc3_ple_read_keys(const char *path, struct sc3_ple_keys *k, char err[200]) { struct info o; return scan(path, &o, err) || settings(path, &o, k, err) ? -1 : 0; }
int sc3_ple_open(struct sc3_ple_table *t, const char *path, const char *model, char err[200]) {
    memset(t, 0, sizeof *t); t->fd = -1; struct info o, b; char where[4096], f[24]; if (scan(path, &o, err)) return -1;
    if (!o.found) { /* any part of a set may be named */
        if (!elsewhere(path, &o, 1, where, sizeof where, &b)) { snprintf(err, 200, "no engram table in this file%s", o.parts > 1 ? " or the other parts of its set that are here" : ""); return -1; }
        o = b; path = where;
    }
    if (o.found != 1) { snprintf(err, 200, "engram table has an unsupported shape"); return -2; }
    if (o.type != 20 && o.type != 30) { snprintf(err, 200, "engram table has the format %s; the engine reads IQ4_NL and BF16", format_name(o.type, f)); return -2; }
    if (settings(path, &o, &t->k, err)) return -2;
    t->type = o.type; t->n_rows = o.rows; t->data = o.data; t->row_bytes = t->type == 20 ? SC3_PLE_DIM / 32 * 18 : SC3_PLE_DIM * 2;
    for (int h = 0; h < SC3_PLE_HEADS; h++) if (t->k.off[h] + t->k.mod[h] > t->n_rows) { snprintf(err, 200, "engram table has too few rows"); return -2; }
    if (model) { struct sc3_ple_keys m; if (sc3_ple_read_keys(model, &m, err)) return -2; if (memcmp(&m, &t->k, sizeof m)) { snprintf(err, 200, "engram table does not belong to this model"); return -2; } }
    struct stat st; t->fd = open(path, O_RDONLY | O_CLOEXEC);
    if (t->fd < 0 || fstat(t->fd, &st) || t->data > (uint64_t)st.st_size || t->n_rows > ((uint64_t)st.st_size - t->data) / t->row_bytes) { sc3_ple_close(t); snprintf(err, 200, "engram table is cut short: %.120s", base_of(path)); return -2; }
    (void)posix_fadvise(t->fd, 0, 0, POSIX_FADV_RANDOM);
    return 0;
}
void sc3_ple_close(struct sc3_ple_table *t) { if (t->fd >= 0) close(t->fd); t->fd = -1; }

int sc3_ple_rows(const struct sc3_ple_keys *k, const int32_t win[3], uint32_t rows[SC3_PLE_HEADS]) {
    if (win[0] < 0) return -1;
    /* an end-of-text or missing token hides everything before it; the token itself does not */
    uint64_t c[3] = { (uint64_t)win[0], 0, 0 }; int cut = 0;
    for (int s = 1; s < 3; s++) { cut = cut || win[s] < 0 || (uint32_t)win[s] == k->eos; c[s] = cut ? k->eos : (uint64_t)win[s]; }
    const uint64_t two = c[0] * k->mult[0] ^ c[1] * k->mult[1], three = two ^ c[2] * k->mult[2];
    for (int h = 0; h < SC3_PLE_HEADS; h++) rows[h] = (uint32_t)((h < 8 ? two : three) % k->mod[h] + k->off[h]);
    return 0;
}
static float half(uint16_t h) { const int e = h >> 10 & 31, m = h & 1023; const float v = e == 31 ? (m ? NAN : INFINITY) : e ? ldexpf((float)(1024 + m), e - 25) : ldexpf((float)m, -24); return h >> 15 ? -v : v; }
int sc3_ple_read(const struct sc3_ple_table *t, const uint32_t rows[SC3_PLE_HEADS], uint8_t *raw) {
    for (int h = 0; h < SC3_PLE_HEADS; h++) if (rows[h] >= t->n_rows) return -1;
    for (int h = 0; h < SC3_PLE_HEADS; h++) (void)posix_fadvise(t->fd, (off_t)(t->data + rows[h] * t->row_bytes), (off_t)t->row_bytes, POSIX_FADV_WILLNEED); /* all 16 reads in flight at once */
    for (int h = 0; h < SC3_PLE_HEADS; h++, raw += t->row_bytes) for (size_t n = 0; n < t->row_bytes;) { const ssize_t g = pread(t->fd, raw + n, t->row_bytes - n, (off_t)(t->data + rows[h] * t->row_bytes + n)); if (g <= 0) return -1; n += (size_t)g; }
    return 0;
}
int sc3_ple_floats(const struct sc3_ple_table *t, const uint8_t *raw, float out[SC3_PLE_EMB]) {
    static const int8_t nl[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
    float v[SC3_PLE_EMB], *p = v;
    for (int h = 0; h < SC3_PLE_HEADS; h++, raw += t->row_bytes)
        if (t->type == 30) for (int i = 0; i < SC3_PLE_DIM; i++, p++) { const uint32_t u = (uint32_t)(raw[2*i] | raw[2*i+1] << 8) << 16; memcpy(p, &u, 4); }
        else for (int b = 0; b < SC3_PLE_DIM / 32; b++) { const uint8_t *q = raw + 18 * b; const float s = half((uint16_t)(q[0] | q[1] << 8)); for (int i = 0; i < 16; i++) { p[i] = s * nl[q[2+i] & 15]; p[16+i] = s * nl[q[2+i] >> 4]; } p += 32; }
    for (int i = 0; i < SC3_PLE_EMB; i++) if (!isfinite(v[i])) return -1;
    memcpy(out, v, sizeof v); return 0;
}
int sc3_ple_gather(const struct sc3_ple_table *t, const uint32_t rows[SC3_PLE_HEADS], float out[SC3_PLE_EMB]) {
    uint8_t raw[SC3_PLE_HEADS * SC3_PLE_DIM * 2]; return sc3_ple_read(t, rows, raw) || sc3_ple_floats(t, raw, out) ? -1 : 0;
}
