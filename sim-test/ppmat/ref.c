/* The first R outputs of a matrix of a real GGUF for M inputs, in double from ggml's decoded weights, and its stored strips.
 * usage: ref FILE.gguf BLOCK NAME R M OUT. run.sh makes ref_body.c from moeq_ref.c with its main renamed.
 * KCUT in the environment: only that many of the inputs, a multiple of 256, as if the matrix had no more (for strips whose bytes are no multiple of 128) */
#include "ref_body.c"
int main(int ac, char **av) {
    if (ac != 7) return 2; blk = atoi(av[2]); S = 2654435761u; const uint32_t R = atoi(av[4]), M = atoi(av[5]); g_with = 753; g_wtype = 8; if (open_shards(1, av + 1, F, 0)) return 2;
    const sc3_tensor_t *t = T(av[3]); place p = place_of(t); const uint32_t K0 = t->dims[0], RR = t->dims[1], K = getenv("KCUT") ? atoi(getenv("KCUT")) : K0; if (!K || K > K0 || K0 != K && K % 256) return 4; const uint64_t sb = p.bytes / (RR / 32) * K / K0; if (R % 32 || R > RR || p.bytes % (RR / 32)) return 4;
    float *x = malloc((size_t)M * K * 4), *y = malloc((size_t)M * R * 4); for (size_t i = 0; i < (size_t)M * K; i++) x[i] = (float)(__fp16)(gauss() * 0.4f);
    #pragma omp parallel for
    for (uint32_t r = 0; r < R; r++) { float w[32768]; ggml_row(t->type_id, F[0].map + t->file_offset + (size_t)r * (p.native / RR), w, K0); for (uint32_t m = 0; m < M; m++) { double s = 0; for (uint32_t i = 0; i < K; i++) s += (double)w[i] * x[(size_t)m * K + i]; y[(size_t)m * R + r] = (float)s; } }
    const uint8_t *in = F[0].map + t->file_offset;
    if (K != K0) { const uint64_t a0 = p.native / RR, a = a0 * K / K0; uint8_t *c = malloc(a * RR); for (uint32_t r = 0; r < RR; r++) memcpy(c + r * a, in + r * a0, a); in = c; p.K = K; p.native = a * RR; p.bytes = p.bytes / K0 * K; }
    uint8_t *b = malloc(p.bytes); if (pack_slice(&p, in, b)) return 3;
    const uint32_t h[32] = { p.layout, K, R, M, (uint32_t)(sb * (R / 32)) }; FILE *f = fopen(av[6], "wb"); fwrite(h, 4, 32, f); fwrite(b, 1, h[4], f); while (ftell(f) % 128) fputc(0, f); fwrite(x, 4, (size_t)M * K, f); fwrite(y, 4, (size_t)M * R, f); fclose(f); printf("mode %u, %u x %u", h[0], K, RR); return 0; }
