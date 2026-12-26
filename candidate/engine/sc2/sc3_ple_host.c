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

/* Header up to the tensor list: constants in *k, alignment, tensor count. */
static int header(struct rd *r, struct sc3_ple_keys *k, uint64_t *align, uint64_t *nt, char err[200]) {
    char m[4]; unsigned seen = 0; uint64_t ngram = 0, per = 0, dim = 0; memset(k, 0, sizeof *k); *align = 32;
    get(r, m, 4); const uint32_t ver = u32(r); *nt = u64(r); const uint64_t nk = u64(r);
    if (r->bad || memcmp(m, "GGUF", 4) || (ver != 2 && ver != 3)) { snprintf(err, 200, "not a GGUF file"); return -1; }
    for (uint64_t i = 0; i < nk && !r->bad; i++) {
        char n[96]; str(r, n, sizeof n); const uint32_t t = u32(r); const char *p = strstr(n, ".ple."); p = p ? p + 5 : "";
        if (t == 9) {
            const uint32_t e = u32(r); const uint64_t c = u64(r); uint64_t *d = NULL, want = 0; unsigned bit = 0;
            if (!strcmp(p, "layer_multipliers")) { d = k->mult; want = 3; bit = 1; } else if (!strcmp(p, "head_offsets")) { d = k->off; want = SC3_PLE_HEADS; bit = 2; } else if (!strcmp(p, "head_vocab_sizes")) { d = k->mod; want = SC3_PLE_HEADS; bit = 4; }
            if (d) { if (c != want) { snprintf(err, 200, "%s has %llu entries, want %llu", n, (unsigned long long)c, (unsigned long long)want); return -1; } for (uint64_t j = 0; j < c; j++) d[j] = integer(r, e); seen |= bit; }
            else if (e == 8) for (uint64_t j = 0; j < c && !r->bad; j++) skip(r, u64(r));
            else if (width(e)) skip(r, c * width(e)); else r->bad = 1;
        } else if (t == 8) skip(r, u64(r));
        else if (!strcmp(p, "ngram_size")) { ngram = integer(r, t); }
        else if (!strcmp(p, "heads_per_ngram")) { per = integer(r, t); }
        else if (!strcmp(p, "eos_token_id")) { k->eos = (uint32_t)integer(r, t); seen |= 8; }
        else if (!strcmp(p, "image_token_id")) k->image = (uint32_t)integer(r, t);
        else if (strstr(n, ".embedding_length_per_layer_input")) dim = integer(r, t);
        else if (!strcmp(n, "general.alignment")) *align = integer(r, t);
        else if (width(t)) skip(r, width(t)); else r->bad = 1;
    }
    if (r->bad) { snprintf(err, 200, "damaged GGUF header"); return -1; }
    if (seen != 15) { snprintf(err, 200, "engram settings missing"); return -1; }
    if (ngram != 3 || per != 8 || dim != SC3_PLE_DIM || !*align || (*align & (*align - 1))) { snprintf(err, 200, "unsupported engram shape: n-gram %llu, %llu heads each, width %llu", (unsigned long long)ngram, (unsigned long long)per, (unsigned long long)dim); return -1; }
    for (int h = 0; h < SC3_PLE_HEADS; h++) if (!k->mod[h] || k->mod[h] > INT32_MAX || k->off[h] > INT32_MAX - k->mod[h]) { snprintf(err, 200, "engram head %d is out of range", h); return -1; }
    if (!k->image) k->image = k->eos;
    return 0;
}
int sc3_ple_read_keys(const char *path, struct sc3_ple_keys *k, char err[200]) {
    struct rd r = { fopen(path, "rb"), 0 }; uint64_t a, n; if (!r.f) { snprintf(err, 200, "cannot open %.150s", path); return -1; }
    const int rc = header(&r, k, &a, &n, err); fclose(r.f); return rc;
}
int sc3_ple_open(struct sc3_ple_table *t, const char *path, const char *model, char err[200]) {
    memset(t, 0, sizeof *t); t->fd = -1;
    struct rd r = { fopen(path, "rb"), 0 }; uint64_t align, nt; int found = 0; if (!r.f) { snprintf(err, 200, "cannot open %.150s", path); return -1; }
    if (header(&r, &t->k, &align, &nt, err)) { fclose(r.f); return -1; }
    for (uint64_t i = 0; i < nt && !r.bad; i++) {
        char n[96]; str(&r, n, sizeof n); const uint32_t nd = u32(&r); uint64_t d[4] = { 1, 1, 1, 1 }; if (nd > 4) { r.bad = 1; break; } for (uint32_t j = 0; j < nd; j++) d[j] = u64(&r); const uint32_t ty = u32(&r); const uint64_t off = u64(&r);
        if (!strcmp(n, "per_layer_token_embd.scale")) { fclose(r.f); snprintf(err, 200, "table has a separate scale: not supported"); return -1; }
        if (!strcmp(n, "per_layer_token_embd.weight")) { found = 1; t->type = ty; t->n_rows = d[1]; t->data = off; if (nd != 2 || d[0] != SC3_PLE_DIM) found = 2; }
    }
    const uint64_t base = r.bad ? 0 : ((uint64_t)ftello(r.f) + align - 1) & ~(align - 1); fclose(r.f);
    if (r.bad) { snprintf(err, 200, "damaged GGUF header"); return -1; }
    if (found != 1 || (t->type != 20 && t->type != 30)) { snprintf(err, 200, found ? "engram table has an unsupported shape or format" : "no engram table in this file"); return -1; }
    t->row_bytes = t->type == 20 ? SC3_PLE_DIM / 32 * 18 : SC3_PLE_DIM * 2; t->data += base;
    for (int h = 0; h < SC3_PLE_HEADS; h++) if (t->k.off[h] + t->k.mod[h] > t->n_rows) { snprintf(err, 200, "engram table has too few rows"); return -1; }
    if (model) { struct sc3_ple_keys m; if (sc3_ple_read_keys(model, &m, err)) return -1; if (memcmp(&m, &t->k, sizeof m)) { snprintf(err, 200, "engram table does not belong to this model"); return -1; } }
    struct stat st; t->fd = open(path, O_RDONLY | O_CLOEXEC);
    if (t->fd < 0 || fstat(t->fd, &st) || t->n_rows > (uint64_t)st.st_size / t->row_bytes || t->data + t->n_rows * t->row_bytes > (uint64_t)st.st_size) { sc3_ple_close(t); snprintf(err, 200, "engram table is cut short"); return -1; }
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
int sc3_ple_gather(const struct sc3_ple_table *t, const uint32_t rows[SC3_PLE_HEADS], float out[SC3_PLE_EMB]) {
    static const int8_t nl[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
    uint8_t raw[SC3_PLE_HEADS][SC3_PLE_DIM * 2]; float v[SC3_PLE_EMB], *p = v;
    for (int h = 0; h < SC3_PLE_HEADS; h++) if (rows[h] >= t->n_rows) return -1;
    for (int h = 0; h < SC3_PLE_HEADS; h++) (void)posix_fadvise(t->fd, (off_t)(t->data + rows[h] * t->row_bytes), (off_t)t->row_bytes, POSIX_FADV_WILLNEED); /* all 16 reads in flight at once */
    for (int h = 0; h < SC3_PLE_HEADS; h++) for (size_t n = 0; n < t->row_bytes;) { const ssize_t g = pread(t->fd, raw[h] + n, t->row_bytes - n, (off_t)(t->data + rows[h] * t->row_bytes + n)); if (g <= 0) return -1; n += (size_t)g; }
    for (int h = 0; h < SC3_PLE_HEADS; h++)
        if (t->type == 30) for (int i = 0; i < SC3_PLE_DIM; i++, p++) { const uint32_t u = (uint32_t)(raw[h][2*i] | raw[h][2*i+1] << 8) << 16; memcpy(p, &u, 4); }
        else for (int b = 0; b < SC3_PLE_DIM / 32; b++) { const uint8_t *q = raw[h] + 18 * b; const float s = half((uint16_t)(q[0] | q[1] << 8)); for (int i = 0; i < 16; i++) { p[i] = s * nl[q[2+i] & 15]; p[16+i] = s * nl[q[2+i] >> 4]; } p += 32; }
    for (int i = 0; i < SC3_PLE_EMB; i++) if (!isfinite(v[i])) return -1;
    memcpy(out, v, sizeof v); return 0;
}
