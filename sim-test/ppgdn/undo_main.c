/* undo.sh: a draft is checked and partly rejected. 5 tokens go through the state step, of which the first KEEP are the text's and the others wrong; sc3_gdn_lazy_take keeps KEEP; then the rest
 * of the text's 8 tokens. Outputs and the state after them must be those of the 8 tokens alone. */
#define main old_main
#include "main.c"
#undef main
#include "sc3_gdn_opt.h"
static struct sc3_gdn_lazy L[2] A; static __fp16 in[8 * 4 * 4096] A, o2[(8 + 1) * 4096] A; static float bb2[1024] A, dd2[1024] A;
static int pass(const __fp16 *qk, const __fp16 *v, const __fp16 *z, const float *b, const float *g, uint32_t from, uint32_t n, uint32_t good, __fp16 *res, struct sc3_gdn_lazy *past, struct sc3_gdn_lazy *next) {
    __fp16 *q = in, *w = in + 8 * 4096, *x = w + 8 * 4096; memset(in, 0x7E, sizeof in); memset(bb2, 0xFF, sizeof bb2); memset(dd2, 0xFF, sizeof dd2);
    for (uint32_t t = 0; t < n; t++) { const uint32_t s = t < good ? from + t : (from + 3u * t + 1u) % 8u; /* a wrong token: another one's values, stronger */
        memcpy(q + t * 4096, qk + s * 4096, 8192); memcpy(w + t * 4096, v + s * 4096, 8192); memcpy(x + t * 4096, z + s * 4096, 8192); if (t >= good) for (int i = 0; i < 4096; i++) w[t * 4096 + i] *= 3;
        for (int h = 0; h < 32; h++) { bb2[h * 32 + t] = b[s * 32 + h]; dd2[h * 32 + t] = elem_exp2_f32(g[s * 32 + h] * 1.4426950408889634f); } }
    memset(res + n * 4096, 0x7E, 8192); o.M = n; o.q = q; o.k = q + 2048; o.v = w; o.z = x; o.beta = bb2; o.d = dd2; o.out = res; o.past = past; o.next = next; if (sc3_ppg_reset(&o, 8u << 20)) { printf("FAIL reset\n"); return 1; }
    uint32_t done = 0, idle = 0, k = ORDER; while (done != 255) { int moved = 0; for (int i = 0; i < 8; i++) { const int t = (i * (ORDER | 1) + k) % 8; if (done >> t & 1) continue; cur = t; const int rc = sc3_ppg_poll(&o, rg + t, t); if (rc < 0) { printf("FAIL rc %d\n", rc); return 1; } if (rc == 2) done |= 1u << t; moved |= rc; } k += ORDER; idle = moved ? 0 : idle + 1; if (idle > 40) { printf("FAIL no thread can go on\n"); return 1; } }
    for (int i = 0; i < 8; i++) if (rg[i].push_idx != rg[i].pop_idx) { printf("FAIL transfers left\n"); return 1; } for (int i = 0; i < 4096; i += 64) if (((uint16_t *)res)[n * 4096 + i] != 0x7E7E) { printf("FAIL wrote past the result\n"); return 1; }
    return 0; }
int main(void) { SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; const uint32_t M = *(const uint32_t *)kase; const float *nm = (const float *)(kase + 128), *S0 = nm + 128, *S1 = S0 + 524288; const __fp16 *qk = (const __fp16 *)(S1 + 524288), *v = qk + M * 4096, *z = v + M * 4096; const float *y = (const float *)(z + M * 4096), *b = y + M * 4096, *g = b + M * 32; static uint8_t near_[7 * SC3_PPG_NEAR_B] A;
    if (M != 8) return 1; memcpy(st, S0, HEADS * 65536); for (int i = 0; i < 8; i++) rg[i].idx_mask = 255; memset(vt, JUNK, sizeof vt); o.vtcm = vt; o.heads = HEADS; o.state = st; o.qs = o.os = 4096; o.near = near_; o.norm = nm; o.eps = 1e-6f; sc3_gdn_lazy_init(&L[0], 0); sc3_gdn_lazy_init(&L[1], 0);
    if (pass(qk, v, z, b, g, 0, 5, KEEP, o2, NULL, &L[0])) return 1; if (memcmp(st, S0, HEADS * 65536)) { printf("FAIL the state changed before anything was accepted\n"); return 1; } memcpy(out, o2, KEEP * 8192); sc3_gdn_lazy_take(&L[0], KEEP);
    if (pass(qk, v, z, b, g, KEEP, 8 - KEEP, 8, out + KEEP * 4096, &L[0], SAME ? &L[0] : &L[1])) return 1; struct sc3_gdn_lazy *const e = SAME ? &L[0] : &L[1]; sc3_gdn_lazy_take(e, 8 - KEEP);
    for (int h = 0; h < HEADS; h++) { memcpy(vt, st + h * 16384, 65536); sc3_gdn_lazy_fold((HVX_Vector *)vt, e, h, e->n, NULL, NULL); memcpy(st + h * 16384, vt, 65536); }
    FILE *f = fopen(CASE ".out" NAME, "wb"); fwrite(out, 8192, M, f); fwrite(st, 65536, HEADS, f); fclose(f); printf("DONE\n"); return 0; }
