#ifndef SC3_GGUF_SET_H
#define SC3_GGUF_SET_H
/* A model in one GGUF file or split into several, seen as one: all tensors in one list, and, if asked for, all files one after the other in one range of
 * addresses. file_offset of a tensor then counts from the start of that range; with a single file it is what it always was. */
#include "../../../cli/gguf_part.h"
#include "sc3_repack.h"
#include <fcntl.h>
#include <stdint.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
struct sc3_gset { sc3_gguf_t g; uint8_t *map; uint64_t size; int n; struct sc3_gpart { int fd; uint64_t base, size; int table_only; } *part; };
static void sc3_gset_close(struct sc3_gset *s) {
    if (s->map) munmap(s->map, s->size);
    for (int i = 0; i < s->n; i++) if (s->part[i].fd >= 0) close(s->part[i].fd);
    free(s->part); if (s->g.tensors) sc3_free_gguf(&s->g);
    memset(s, 0, sizeof *s);
}
/* file and place in it of an offset of the list */
static inline int sc3_gset_where(const struct sc3_gset *s, uint64_t off, uint64_t *at) { int i = s->n - 1; while (i > 0 && off < s->part[i].base) i--; *at = off - s->part[i].base; return s->part[i].fd; }
static int sc3_gset_no(struct sc3_gset *s, char *err, size_t cap, const char *file, const char *why, const char *what) { const char *b = strrchr(file, '/'); snprintf(err, cap, "%.120s: %s%.100s", b ? b + 1 : file, why, what); sc3_gset_close(s); return -1; }
static int sc3_gset_add(struct sc3_gset *s, const char *path, sc3_gguf_t *g, char *err, size_t cap) { /* takes the tensors of g */
    const uint64_t page = (uint64_t)sysconf(_SC_PAGESIZE); struct sc3_gpart *p = (struct sc3_gpart *)realloc(s->part, ((size_t)s->n + 1u) * sizeof *p); if (!p) { sc3_free_gguf(g); return sc3_gset_no(s, err, cap, path, "out of memory", ""); }
    s->part = p; p += s->n; p->fd = open(path, O_RDONLY | O_CLOEXEC); p->base = (s->size + page - 1u) & ~(page - 1u); p->size = g->file_size; p->table_only = g->n_tensors == 1 && !strcmp(g->tensors[0].name, "per_layer_token_embd.weight"); s->n++; s->size = p->base + p->size;
    if (p->fd < 0) { sc3_free_gguf(g); return sc3_gset_no(s, err, cap, path, "cannot open", ""); }
    if (s->n == 1) { s->g = *g; return 0; }
    sc3_tensor_t *t = (sc3_tensor_t *)realloc(s->g.tensors, (size_t)(s->g.n_tensors + g->n_tensors + 1u) * sizeof *t); if (!t) { sc3_free_gguf(g); return sc3_gset_no(s, err, cap, path, "out of memory", ""); }
    s->g.tensors = t; const uint64_t had = s->g.n_tensors;
    for (uint64_t i = 0; i < g->n_tensors; i++) {
        for (uint64_t j = 0; j < had; j++) if (!strcmp(t[j].name, g->tensors[i].name)) { char n[100]; snprintf(n, sizeof n, "%.99s", t[j].name); sc3_free_gguf(g); return sc3_gset_no(s, err, cap, path, "it holds a tensor that another part has, too: ", n); }
        t[had + i] = g->tensors[i]; t[had + i].idx = (uint32_t)(had + i); t[had + i].file_offset += p->base; }
    s->g.n_tensors = had + g->n_tensors; sc3_free_gguf(g); return 0;
}
static int sc3_gset_parse(const char *path, sc3_gguf_t *g, char *e, size_t cap) { /* the reader leaves its list behind when it refuses; its words are for its own logs */
    if (!sc3_parse_gguf_q1b(path, g, e, cap)) return 0;
    sc3_free_gguf(g); if (!strncmp(e, "span_past_eof", 13) || !strncmp(e, "data_start_past_eof", 19)) snprintf(e, cap, "the file is cut short");
    else if (!strncmp(e, "magic_bad", 9)) snprintf(e, cap, "it is not a GGUF file"); else if (!strncmp(e, "open_failed", 11)) snprintf(e, cap, "cannot open");
    return -1;
}
/* 0, or -1 with the reason and the file it is about. One tensor may be missing, together with its part: the engram table can lie elsewhere. */
static int sc3_gset_open(struct sc3_gset *s, const char *path, int map, char *err, size_t cap) {
    char e[400] = "", f[4096], gone[4096] = ""; memset(s, 0, sizeof *s); sc3_gguf_t g; if (sc3_gset_parse(path, &g, e, sizeof e)) return sc3_gset_no(s, err, cap, path, e, "");
    const int64_t n = g.has_split ? g.split_count : 1, all = g.split_tensors_count; unsigned a = 0, c = 0;
    const int named = gguf_part_numbers(path, &a, &c) && (int64_t)c == n && (int64_t)a == g.split_no + 1;
    if (n <= 1 || (!named && all > 0 && (int64_t)g.n_tensors + 1 >= all)) { if (sc3_gset_add(s, path, &g, err, cap)) return -1; }
    else {
        sc3_free_gguf(&g); if (!named || all <= 0) return sc3_gset_no(s, err, cap, path, "it is one of several parts, but its name or its settings do not say which (usual: NAME-00001-of-00003.gguf)", "");
        for (unsigned k = 1; k <= c; k++) {
            if (gguf_part_name(path, k, c, f, sizeof f)) return sc3_gset_no(s, err, cap, path, "path too long", "");
            if (access(f, F_OK)) { if (!gone[0]) memcpy(gone, f, sizeof gone); continue; }
            if (sc3_gset_parse(f, &g, e, sizeof e)) return sc3_gset_no(s, err, cap, f, e, "");
            if (!g.has_split || g.split_no != (int64_t)k - 1 || g.split_count != n || g.split_tensors_count != all) { sc3_free_gguf(&g); return sc3_gset_no(s, err, cap, f, "it does not belong to the other parts", ""); }
            if (sc3_gset_add(s, f, &g, err, cap)) return -1;
        }
        if (gone[0] && (int64_t)s->g.n_tensors + 1 < all) return sc3_gset_no(s, err, cap, gone, "this part of the model is missing", "");
        if ((int64_t)s->g.n_tensors > all || (!gone[0] && (int64_t)s->g.n_tensors != all)) return sc3_gset_no(s, err, cap, path, "the parts do not hold as many tensors as they say", "");
    }
    s->g.file_size = s->size; if (!map) return 0;
    if (s->n == 1) { s->map = (uint8_t *)mmap(NULL, s->size, PROT_READ, MAP_PRIVATE, s->part[0].fd, 0); if (s->map == MAP_FAILED) s->map = NULL; }
    else { s->map = (uint8_t *)mmap(NULL, s->size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0); if (s->map == MAP_FAILED) s->map = NULL;
        for (int i = 0; s->map && i < s->n; i++) if (mmap(s->map + s->part[i].base, s->part[i].size, PROT_READ, MAP_PRIVATE | MAP_FIXED, s->part[i].fd, 0) == MAP_FAILED) { munmap(s->map, s->size); s->map = NULL; } }
    return s->map ? 0 : sc3_gset_no(s, err, cap, path, "cannot map", "");
}
#endif
