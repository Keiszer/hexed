/* A GDN layer for sim-test/ppfew: the stored strips of two matrices of a local GGUF, everything else made up.
 * usage: ref FILE.gguf OUT SEED IN_BLOCK:NAME OUT_BLOCK:NAME. The matrix of 2,048 inputs and 12,288 outputs may come from a layer's experts (24 of them), the one of 4,096 inputs, too:
 * then two strips of 2,048 inputs are joined, part by part, as the format stores them. run.sh makes ref_body.c from moeq_ref.c with its main renamed */
#include "ref_body.c"
static uint8_t *strips(const char *spec, uint32_t K, uint32_t n, uint32_t *mode, uint64_t *sb) { /* n strips of K inputs */
    blk = atoi(spec); const sc3_tensor_t *t = T(strchr(spec, ':') + 1); place p = place_of(t); const int ex = strstr(spec, "exps") != NULL; const uint32_t k = t->dims[0], in = (uint32_t)p.R / 32, q = K / k, need = n * q; *mode = p.layout; const uint64_t s = p.bytes / in; *sb = s * q;
    if (k > K || (!ex && need > in)) { printf("%s does not fit\n", spec); exit(4); }
    uint8_t *b = malloc(s * (need + in)); for (uint32_t i = 0; i < need; i += in) if (pack_slice(&p, F[0].map + t->file_offset + (uint64_t)(i / in) * p.native, b + i * s)) exit(3);
    if (q == 1) return b;
    const uint32_t nb = k / 256, m = *mode; uint32_t part[3] = { 0 }; /* bytes a block of 256 inputs */
    if (m == 761 || m == 762) { part[0] = (m == 761 ? 24 : 28) * 128; part[1] = 128; part[2] = 64; } else if (m == 740) { part[0] = 24 * 128; part[1] = 512; part[2] = 64; } else if (m == 646) { part[0] = 4096; part[1] = 256; part[2] = 64; } else if (m == 752) { part[0] = 40 * 128; part[1] = 512; part[2] = 128; } else { printf("format %u is not joined here\n", m); exit(4); }
    if ((uint64_t)(part[0] + part[1] + part[2]) * nb != s) { printf("format %u: %llu bytes a strip\n", m, (unsigned long long)s); exit(4); }
    uint8_t *o = malloc(*sb * n), *d = o; for (uint32_t i = 0; i < n; i++) { uint32_t at = 0; for (int j = 0; j < 3; j++) { for (uint32_t h = 0; h < q; h++, d += part[j] * nb) memcpy(d, b + (i * q + h) * s + at, part[j] * nb); at += part[j] * nb; } }
    return o;
}
static FILE *f; static void pad(void) { while (ftell(f) % 128) fputc(0, f); } static void floats(uint32_t n, float a, float b) { for (uint32_t i = 0; i < n; i++) { const float v = a + b * gauss(); fwrite(&v, 4, 1, f); } }
int main(int ac, char **av) {
    if (ac != 6) return 2; blk = 0; g_with = 753; g_wtype = 8; if (open_shards(1, av + 1, F, 0)) return 2; S = (uint32_t)atoi(av[3]) * 2654435761u | 1u; uint32_t h[32] = { 0 }; uint64_t a, b; uint8_t *p = strips(av[4], 2048, 384, h, &a), *q = strips(av[5], 4096, 64, h + 1, &b); h[2] = a; h[3] = b;
    f = fopen(av[2], "wb"); fwrite(h, 4, 32, f); fwrite(p, 384, a, f); pad(); fwrite(q, 64, b, f); pad();
    for (uint32_t i = 0; i < 64 * 2048; i++) { const float v = 0.03f * gauss(); fwrite((const uint8_t *)&v + 2, 2, 1, f); }
    floats(4 * 8192, 0.1f, 0.3f); floats(32, -3.0f, 1.0f); for (int i = 0; i < 32; i++) { const float v = -0.05f - (float)(rnd() % 1000) / 500.0f; fwrite(&v, 4, 1, f); } floats(128, 1.0f, 0.2f);
    floats(3 * 8192, 0, 0.5f); floats(32 * 128 * 128, 0, 0.05f); for (int t = 0; t < 8; t++) { const float z = 0.05f * (float)(1 << t % 5); for (int i = 0; i < 2048; i++) { const __fp16 v = (__fp16)(gauss() * z); fwrite(&v, 2, 1, f); } }
    fclose(f); printf("formats %u and %u", h[0], h[1]); return 0; }
