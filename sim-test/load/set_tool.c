/* set_tool FILE : opens a model as one set, prints what it is made of, a checksum of every tensor's name, place and bytes, and what model_info says of it */
#define _GNU_SOURCE 1
#include "sc3_gguf_set.h"
#include "../../../cli/model_info.h"
static uint64_t sum(const void *p, size_t n, uint64_t h) { const uint8_t *b = p; while (n--) h = (h ^ *b++) * 1099511628211ull; return h; }
int main(int c, char **v) {
    char e[4400] = "", f[4096]; struct sc3_gset s; static struct model_info m; if (c != 2) return 2;
    if (mi_read(v[1], &m, e, sizeof e)) printf("INFO refused: %s\n", e); else printf("INFO %u of %u tensors, table %llu, gone [%s], why %s\n", m.tensors, m.tensors_all, (unsigned long long)m.table, m.gone, m.why);
    printf("FIRST %s\n", gguf_first_part(v[1], f, sizeof f));
    if (sc3_gset_open(&s, v[1], 1, e, sizeof e)) { printf("REFUSED %s\n", e); if (s.map || s.part || s.n) puts("LEFT OVER"); return 1; }
    uint64_t h = 1469598103934665603ull; int bad = 0;
    for (uint64_t i = 0; i < s.g.n_tensors; i++) { const sc3_tensor_t *t = s.g.tensors + i; uint64_t at; const int fd = sc3_gset_where(&s, t->file_offset, &at); uint8_t *b = malloc(t->nbytes); h = sum(t->name, strlen(t->name), h); h = sum(s.map + t->file_offset, t->nbytes, h);
        if (pread(fd, b, t->nbytes, (off_t)at) != (ssize_t)t->nbytes || memcmp(b, s.map + t->file_offset, t->nbytes) || t->idx != i) bad = 1;
        free(b); }
    printf("OPEN %d files, %llu tensors, %016llx%s\n", s.n, (unsigned long long)s.g.n_tensors, (unsigned long long)h, bad ? " PLACE WRONG" : ""); sc3_gset_close(&s); return 0;
}
