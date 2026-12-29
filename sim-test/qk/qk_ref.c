/* Reference data for qk_main.c: random valid blocks in the file's own format, packed by the loader's packers,
 * decoded by ggml and multiplied in double. usage: qk_ref OUT MODE R K SEED [flip-byte] */
#define main loader_main
#include "sc3_quasar_main.c"
#undef main
static uint32_t S; static uint32_t rnd(void) { S ^= S << 13; S ^= S >> 17; S ^= S << 5; return S; }
static float gauss(void) { double a = 0; for (int i = 0; i < 12; i++) a += rnd() / 4294967296.0; return (float)(a - 6); }
static const struct { int mode, type, bb, bs, o, o2; } T[] = { /* block bytes, block length, scale offsets */
    {646,23,136,256,0,0}, {649,21,110,256,0,0}, {740,11,110,256,108,108}, {748,18,98,256,0,0}, {750,18,98,256,0,0}, {751,21,110,256,0,0}, {761,18,98,256,0,0}, {762,21,110,256,0,0},
    {628,2,18,32,0,0}, {647,20,18,32,0,0}, {650,6,22,32,0,0}, {684,39,17,32,0,0}, {685,40,36,64,0,0}, {687,41,18,128,0,0}, {688,41,18,128,0,0}, {700,1,2,1,0,0}, {707,42,18,64,0,0}, {719,43,1,1,0,0},
    {741,10,84,256,80,82}, {742,19,50,256,0,0}, {743,29,56,256,0,0}, {744,17,74,256,0,0}, {746,16,66,256,0,0}, {747,16,66,256,0,0}, {765,16,66,256,0,0}, {768,16,66,256,0,0}, {766,17,74,256,0,0}, {767,22,82,256,0,0}, {769,22,82,256,0,0}, {754,3,20,32,0,2}, {755,7,24,32,0,2}, {758,17,74,256,0,0}, {763,17,74,256,0,0}, {764,22,82,256,0,0},
    {752,13,176,256,0,2}, {753,8,34,32,0,0}, {756,14,210,256,208,208}, {733,12,144,256,0,2}, {745,22,82,256,0,0}, {757,22,82,256,0,0}, {701,30,2,1,0,0}, {702,0,4,1,0,0} };
static void decode(int type, const void *q, float *y, int64_t n) {
    if (type != 30 && type != 0) { ggml_row((uint32_t)type, q, y, n); return; }
    switch (type) {
    case 23: dequantize_row_iq4_xs(q, y, n); break; case 21: dequantize_row_iq3_s(q, y, n); break; case 11: dequantize_row_q3_K(q, y, n); break;
    case 18: dequantize_row_iq3_xxs(q, y, n); break; case 13: dequantize_row_q5_K(q, y, n); break; case 8: dequantize_row_q8_0(q, y, n); break;
    case 14: dequantize_row_q6_K(q, y, n); break; case 12: dequantize_row_q4_K(q, y, n); break; case 22: dequantize_row_iq2_s(q, y, n); break;
    case 30: for (int64_t i = 0; i < n; i++) { uint32_t u = (uint32_t)((const uint16_t *)q)[i] << 16; memcpy(y + i, &u, 4); } break;
    case 0: memcpy(y, q, (size_t)n * 4); break; } }
int main(int ac, char **av) {
    const int mode = atoi(av[2]); const uint64_t R = strtoull(av[3], 0, 0), K = strtoull(av[4], 0, 0); S = (uint32_t)atoi(av[5]) * 2654435761u | 1u;
    int e = -1; for (int i = 0; i < (int)(sizeof T / sizeof *T); i++) if (T[i].mode == mode) e = i; if (e < 0) return 2;
    const uint64_t nq = R * K / T[e].bs, native = nq * T[e].bb; uint8_t *q = malloc(native);
    if (mode == 701 || mode == 702) for (uint64_t i = 0; i < nq; i++) { float f = gauss() * 0.02f; memcpy(q + i * T[e].bb, (uint8_t *)&f + 4 - T[e].bb, T[e].bb); }
    else if (mode == 700) for (uint64_t i = 0; i < nq; i++) { uint16_t h = ggml_compute_fp32_to_fp16(gauss() * 0.02f); memcpy(q + 2 * i, &h, 2); }
    else for (uint64_t i = 0; i < native; i++) q[i] = (uint8_t)(rnd() >> 13);
    if (mode == 684) for (uint64_t i = 0; i < nq; i++) q[17 * i] = (uint8_t)(110 + q[17 * i] % 16);
    if (mode == 685) for (uint64_t i = 0; i < nq; i++) for (int k = 0; k < 4; k++) q[36 * i + k] = (uint8_t)(32 + q[36 * i + k] % 64);
    if (mode == 719) for (uint64_t i = 0; i < native; i++) if ((q[i] & 0x7F) == 0x7F) q[i] ^= 1;
    if (mode == 743) for (uint64_t i = 0; i < nq; i++) q[56 * i + 55] = (uint8_t)((q[56 * i + 55] & 0x0F) | 0x20); /* scale 2^-7..2^-3 */
    const int nod = mode == 743 || mode == 684 || mode == 685 || mode == 700 || mode == 719, f16 = mode == 700 || mode == 719;
    if (!nod && (mode < 701 || mode > 702)) for (uint64_t i = 0; i < nq; i++) for (int k = 0; k < 2; k++) { uint16_t h = (uint16_t)((rnd() >> 9 & 1023) | (4 + (rnd() >> 11) % 5) << 10); if (k && T[e].o2 == T[e].o) break; memcpy(q + i * T[e].bb + (k ? T[e].o2 : T[e].o), &h, 2); }
    if (mode == 646) for (uint64_t i = 0; i < nq; i++) q[i * 136 + 1] &= 0x0F; /* real d are subnormal-small */
    place p = { mode, K, R, 1, native, ((R + 31) / 32) * (K / 32) * (mode == 701 ? 2048 : mode == 702 ? 4096 : strip_tile(mode)) };
    uint8_t *b = calloc(1, p.bytes); if (pack_slice(&p, q, b)) return 3;
    if (ac > 6) b[strtoull(av[6], 0, 0) % p.bytes] ^= 1;
    if (getenv("TILES")) { /* for tile_main.c: the packed strips, then every weight as ggml decodes it */
        FILE *g = fopen(av[1], "wb"); uint64_t hd[16] = { (uint64_t)mode, R, K, p.bytes }; fwrite(hd, 8, 16, g); fwrite(b, 1, p.bytes, g); float *y = malloc(K * 4);
        for (uint64_t r = 0; r < R; r++) { decode(T[e].type, q + r * K / T[e].bs * T[e].bb, y, (int64_t)K); fwrite(y, 4, K, g); } fclose(g); return 0; }
    float *x = malloc(K * 4), *w = malloc(K * 4); double *xq = malloc(K * 8);
    for (uint64_t i = 0; i < K; i++) { x[i] = gauss() * (float)(1 + (i / 256) % 3); if (rnd() % 97 == 0) x[i] *= 20; if (i / 256 == 1 && K > 512) x[i] = 0; if (i / 32 == 21) x[i] *= 1e-36f; }
    const uint64_t g = (mode == 646 || mode == 649 || mode == 740 || mode == 748 || mode == 750 || mode == 751 || mode == 761 || mode == 762 || mode == 752 || mode == 756 || mode == 733 || mode == 753 || mode == 628 || mode == 647 || mode == 650 || mode == 684 || mode == 685 || mode == 754 || mode == 755 || (mode >= 741 && mode <= 747) || mode == 757 || mode == 758 || mode == 763 || mode == 764 || (mode >= 765 && mode <= 768)) ? 32 : 256;
    for (uint64_t i = 0; i < K; i += g) { float a = 0; for (uint64_t j = 0; j < g; j++) a = fmaxf(a, fabsf(x[i+j])); const int z = a < 1e-30f; const float is = z ? 0 : 127.0f / a, s = z ? 0 : a / 127.0f;
        for (uint64_t j = 0; j < g; j++) { float v = x[i+j] * is; int c = (int)(v + copysignf(0.5f, v)); c = c > 127 ? 127 : c < -127 ? -127 : c; if (f16) { xq[i+j] = z ? 0 : (double)sc3_fp16_to_f32(ggml_compute_fp32_to_fp16(x[i+j] * (1.0f / a))) * a; continue; } xq[i+j] = (mode == 701 || mode == 702) ? (double)x[i+j] : (double)c * s; } }
    FILE *f = fopen(av[1], "wb"); uint64_t h[16] = { (uint64_t)mode, R, K, p.bytes }; fwrite(h, 8, 16, f); fwrite(x, 4, K, f);
    double n = 0, d = 0; double *out = malloc(R * 16);
    for (uint64_t r = 0; r < R; r++) { decode(T[e].type, q + r * K / T[e].bs * T[e].bb, w, (int64_t)K); double y = 0, a = 0, t = 0; for (uint64_t i = 0; i < K; i++) { y += w[i] * xq[i]; a += fabs(w[i] * xq[i]); t += (double)w[i] * x[i]; } out[r] = y; out[R + r] = a; n += (y - t) * (y - t); d += t * t; }
    fwrite(out, 8, 2 * R, f); while (ftell(f) % 128) fputc(0, f); fwrite(b, 1, p.bytes, f); fclose(f);
    printf("mode %d %llux%llu input-rounding error %.2e\n", mode, (unsigned long long)R, (unsigned long long)K, sqrt(n / d)); return 0; }
