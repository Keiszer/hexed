/* ts_tag.h: a small matrix of the output layer (sc3_twostage_file.h) knows its model file. For the engine program and for hexed brew */
#ifndef HE_TS_TAG_H
#define HE_TS_TAG_H
#include <fcntl.h>
#include <stdint.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#define TS_TAG_AT 80 /* byte of the header */
/* which model file a small matrix belongs to, at byte 80 of its header (hexed brew, cli/hexed/brew_head.cpp; sim-test/head2/mark.py): FNV-1a over the model file's size, its first and its last 64 KB. A small matrix of another model would leave good tokens out */
static uint64_t ts_model_tag(const char *model) { /* 0: unreadable */
    static uint8_t b[8 + 2 * 65536]; struct stat st; const int f = open(model, O_RDONLY); uint64_t h = 0xcbf29ce484222325ull; if (f < 0) return 0;
    if (fstat(f, &st) || st.st_size < 65536) { close(f); return 0; }
    const uint64_t n = (uint64_t)st.st_size; memcpy(b, &n, 8); const int bad = pread(f, b + 8, 65536, 0) != 65536 || pread(f, b + 8 + 65536, 65536, (off_t)(n - 65536u)) != 65536; close(f); if (bad) return 0;
    for (size_t i = 0; i < sizeof b; i++) h = (h ^ b[i]) * 0x100000001b3ull;
    return h ? h : 1u; }
__attribute__((unused)) static int ts_fits(const char *file, const char *model) { uint64_t t = 0; const int f = open(file, O_RDONLY); if (f < 0) return 0; const int ok = pread(f, &t, 8, TS_TAG_AT) == 8; close(f); return ok && t && t == ts_model_tag(model); }
#endif
