#ifndef GGUF_PART_H
#define GGUF_PART_H
/* Names of the files of a split GGUF, as llama.cpp's tools write them: NAME-00001-of-00003.gguf. C and C++. */
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#define GGUF_PART_TAIL 20
/* 1 if the name says it is part *no of *count, counted from 1. */
static inline int gguf_part_numbers(const char *path, unsigned *no, unsigned *count) {
    const size_t n = strlen(path); if (n <= GGUF_PART_TAIL) return 0;
    const char *t = path + n - GGUF_PART_TAIL; for (int i = 0; i < 5; i++) if (t[1 + i] < '0' || t[1 + i] > '9' || t[10 + i] < '0' || t[10 + i] > '9') return 0;
    return t[0] == '-' && !strncmp(t + 6, "-of-", 4) && !strcmp(t + 15, ".gguf") && sscanf(t, "-%5u-of-%5u", no, count) == 2 && *no >= 1 && *no <= *count;
}
/* The name of part no of the same set. 0, or -1 if it does not fit. Only for names with numbers in them. */
static inline int gguf_part_name(const char *path, unsigned no, unsigned count, char *out, size_t cap) {
    const int k = snprintf(out, cap, "%.*s-%05u-of-%05u.gguf", (int)(strlen(path) - GGUF_PART_TAIL), path, no, count); return k > 0 && (size_t)k < cap ? 0 : -1;
}
/* The first part holds the settings and the vocabulary. Whichever part is named: the first, if it is there; otherwise the path itself. */
static inline const char *gguf_first_part(const char *path, char *out, size_t cap) {
    unsigned a, n; return gguf_part_numbers(path, &a, &n) && a > 1 && !gguf_part_name(path, 1, n, out, cap) && !access(out, R_OK) ? out : path;
}
#endif
