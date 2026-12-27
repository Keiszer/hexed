/* noise_model.c: a small stand-in for a model, for tests that compare the program with itself: the header of a real Qwen4 file, and pseudo-random weights with sensible scales in some of its
 * layers, the output layer and the embeddings. The other layers are holes, which take no space. What it says means nothing, but every weight counts, as in a real model.
 * noise_model HEADER_FILE OUT LAYER... ; build and run: noise_model.sh */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "sc3_gguf_set.h"
static uint64_t S; static uint64_t rnd(void) { uint64_t z = (S += 0x9E3779B97F4A7C15ull); z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9ull; z = (z ^ z >> 27) * 0x94D049BB133111EBull; return z ^ z >> 31; }
static uint16_t half_of(float f) { int e = 0; float m = f; while (m < 1 && e > -14) { m *= 2; e--; } const int q = (int)(m * 1024 + .5f); return (uint16_t)(m < 1 ? q : ((e + 15) << 10) + (q - 1024)); } /* small positive numbers */
/* by type: bytes of a block, places of its one or two scales (-1: none), their size */
static const struct { int type, bytes, a, b; float s; } T[] = { {16,66,0,-1,4e-4f}, {17,74,0,-1,4e-4f}, {22,82,0,-1,4e-4f}, {10,84,80,82,2e-3f}, {29,56,-1,-1,2e-3f}, {18,98,0,-1,2e-4f}, {21,110,0,-1,6e-5f}, {11,110,108,-1,2e-4f},
    {23,136,0,-1,2e-5f}, {12,144,0,2,1e-4f}, {13,176,0,2,1e-4f}, {14,210,208,-1,2e-5f}, {8,34,0,-1,3e-4f}, {20,18,0,-1,3e-4f} };
static int fill(const sc3_tensor_t *t, uint8_t *b) {
    const uint64_t n = t->nbytes; S = 1469598103934665603ull; for (const char *p = t->name; *p; p++) S = (S ^ (uint8_t)*p) * 1099511628211ull;
    if (t->type_id == 0 || t->type_id == 1 || t->type_id == 30) {
        const float k = strstr(t->name, "conv1d") ? .3f : .03f; const int one = strstr(t->name, "norm") != NULL, minus = strstr(t->name, "ssm_a") != NULL;
        for (uint64_t i = 0; i < t->elems; i++) { const float r = (float)(rnd() >> 40) / 16777216.f; float v = one ? .8f + .4f * r : minus ? -1.f - r : k * (2 * r - 1);
            if (t->type_id == 0) { memcpy(b + 4 * i, &v, 4); continue; } uint32_t u; memcpy(&u, &v, 4); uint16_t h = (uint16_t)(u >> 16); if (t->type_id == 1) h = (uint16_t)((v < 0 ? 0x8000 : 0) | half_of(v < 0 ? -v : v)); memcpy(b + 2 * i, &h, 2); }
        return 0; }
    for (uint64_t i = 0; i + 8 <= n; i += 8) { const uint64_t r = rnd(); memcpy(b + i, &r, 8); }
    for (size_t k = 0; k < sizeof T / sizeof *T; k++) if (T[k].type == (int)t->type_id) {
        for (uint64_t i = 0; i < n; i += (uint64_t)T[k].bytes) { uint8_t *q = b + i; const float r = .5f + (float)(rnd() >> 40) / 16777216.f; const uint16_t h = half_of(T[k].s * r);
            if (T[k].type == 29) for (int j = 0; j < 4; j++) q[49 + 2 * j] = (uint8_t)((q[49 + 2 * j] & 15) | (h >> 4 * j & 15) << 4); /* IQ1_M: the scale in the top bits of four words */
            else { memcpy(q + T[k].a, &h, 2); const uint16_t g = half_of(T[k].s * r * 8); if (T[k].b >= 0) memcpy(q + T[k].b, &g, 2); } }
        return 0; }
    fprintf(stderr, "%s: type %u is not known here\n", t->name, t->type_id); return 1;
}
int main(int argc, char **argv) {
    static struct sc3_gset gs; char e[600]; if (argc < 4) return 2;
    if (sc3_gset_open(&gs, argv[1], 0, e, sizeof e) || gs.n != 1) { fprintf(stderr, "%s\n", gs.n > 1 ? "only files of one part" : e); return 1; }
    uint64_t head = ~0ull, all = 0; for (uint64_t i = 0; i < gs.g.n_tensors; i++) if (gs.g.tensors[i].file_offset < head) head = gs.g.tensors[i].file_offset;
    FILE *in = fopen(argv[1], "rb"), *out = fopen(argv[2], "wbx"); uint8_t *b = malloc(head); if (!in || !out || !b || fread(b, 1, head, in) != head || fwrite(b, 1, head, out) != head) { perror("header"); return 1; } free(b);
    for (uint64_t i = 0; i < gs.g.n_tensors; i++) { const sc3_tensor_t *t = gs.g.tensors + i; int l = -1, take = 0; if (sscanf(t->name, "blk.%d.", &l) != 1) take = 1; for (int k = 3; k < argc && !take; k++) take = atoi(argv[k]) == l;
        if (!take) continue;
        if (!(b = malloc(t->nbytes + 8)) || fill(t, b) || fseeko(out, (off_t)t->file_offset, SEEK_SET) || fwrite(b, 1, t->nbytes, out) != t->nbytes) { perror(t->name); return 1; } free(b); all += t->nbytes; }
    if (fflush(out) || ftruncate(fileno(out), (off_t)gs.g.file_size) || fclose(out)) { perror("end"); return 1; }
    printf("%s: %.2f GB of weights\n", argv[2], (double)all / 1e9); return 0;
}
