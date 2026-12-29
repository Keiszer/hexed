/* share.c WDIR LAYER FROM X.bin...: how much attention over lists has to load behind each way of choosing rows, counted on real inputs of the indexer (no simulator). The texts X.bin (f32[tokens][2048], what
 * llama.cpp gave layer LAYER) stand one behind the other; the tokens from FROM on are a batch. Ways: the best 512 pools; the 15 levels of sc3_pp_pick.inc with the first pools of the level at the limit;
 * and candidates to repair it. KEY8=1: the levels come from scores as SC3_PP_PICK_INT makes them (keys in 8 bits, whole numbers), while what a choice is worth is still counted with the exact ones;
 * a line U: the median of the 512th best score in those numbers, of 32,767, which says how fine they are. The slots are those of sc3_pp_fa.h: a block's new pools take the lowest slots that it does not read, every segment begins with empty ones. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "sc3_qwen4_indexer.h"
#define CAP 32768u
#define NP (CAP / 4u)
#define MT 4096u
static uint16_t wq[512 * 2048], wk[128 * 2048], raw[CAP * 128], pools[NP * 128]; static float qn[128], kn[128], rope[64], x[2048], q[512], sc[NP], S[MT][NP], S8[MT][NP], unit; static int8_t key8[NP][128]; static float step8[NP]; static int whole; static uint32_t meta[CAP * 2], sel[2112], N[MT]; static struct sc3_qsa_state st;
static uint16_t L[MT][512]; static const float *cs; static int by_score(const void *a, const void *b) { const uint16_t i = *(const uint16_t *)a, j = *(const uint16_t *)b; return cs[i] != cs[j] ? (cs[i] < cs[j]) - (cs[i] > cs[j]) : (i > j) - (i < j); }
static int num(const void *a, const void *b) { return (int)*(const uint16_t *)a - (int)*(const uint16_t *)b; }
/* as sc3_qsa8_put, sc3_ppe_query16, hk_keys8 and HMX: every head's product a whole number, rounded down, 0 where negative. The scale word's ten bits are left out */
static void scores8(const float *qq, uint32_t np, float *to) { static uint32_t have; for (; have < np; have++) { float a = 0, v[128]; for (int i = 0; i < 128; i++) { __fp16 h; memcpy(&h, pools + have * 128u + i, 2); v[i] = (float)h; if (fabsf(v[i]) > a) a = fabsf(v[i]); } step8[have] = a / 127.f; for (int i = 0; i < 128; i++) key8[have][i] = (int8_t)(a > 0 ? lrintf(v[i] * 127.f / a) : 0); }
    float m = 0, l = 0, w[512]; for (int i = 0; i < 512; i++) { l += qq[i] * qq[i]; if (fabsf(qq[i]) > m) m = fabsf(qq[i]); } l = sqrtf(l); const float top = 32767.f / (2.f * 1.1f * 11.3137085f / 32.f), g = m * top > l * 32000.f ? 32000.f / m : top / l; for (int i = 0; i < 512; i++) w[i] = rintf(qq[i] * g);
    for (uint32_t p = 0; p < np; p++) { float s = 0; for (int h = 0; h < 4; h++) { float d = 0; for (int i = 0; i < 128; i++) d += w[h * 128 + i] * (float)key8[p][i]; d = floorf(d * step8[p] * unit); s += d > 0 ? d : 0; } to[p] = s; } }
static int up(const void *a, const void *b) { const float x = *(const float *)a, y = *(const float *)b; return (x > y) - (x < y); }
static uint16_t ord[NP]; static uint8_t lv[NP]; static uint32_t A = 512u, D = 1u; /* A of the pools are chosen; D = 512 / A: everything is so much smaller, as if the text were D times as long */
/* as limits(): lets about aim of n pools through, from blocks of 32: of every `of` blocks the first `take`. Half of a short text's blocks give a limit with a spread of sqrt(1 / (2 w)), w: the pools counted; 128 blocks of a
 * text of T tokens one of sqrt(T / 4 / 4096 / aim). So half of them at D = 16 (w = 12 for 380) is about as shaky as 128 blocks at 260,000 tokens, two thirds as 256 blocks */
static float cut(const float *s, uint32_t n, uint32_t aim, uint32_t take, uint32_t of) {
    uint32_t bl = n / 32u, k = 0; float lo = 0, hi = 65504; for (uint32_t b = 0; b < bl; b++) k += b % of < take; const uint32_t w = aim * k * 32u / n; for (int i = 0; i < 30; i++) { const float m = (lo + hi) / 2; uint32_t c = 0; for (uint32_t b = 0; b < bl; b++) if (b % of < take) for (uint32_t j = 0; j < 32u; j++) c += s[b * 32u + j] > m; if (c >= w) lo = m; else hi = m; } return lo; }
static const struct way { uint32_t most, least, take, of, top; } way_[] = { /* MOST and LEAST of sc3_pp_pick.inc for 512 of all pools; the sample; the highest level */
    { 0 }, { 960, 380, 1, 2, 15 }, { 960, 256, 1, 2, 15 }, { 960, 190, 1, 2, 15 }, { 960, 128, 1, 2, 15 }, { 960, 380, 2, 3, 15 }, { 960, 256, 2, 3, 15 }, { 960, 190, 2, 3, 15 }, { 1200, 256, 2, 3, 15 }, { 960, 380, 1, 1, 15 } };
#define WAYS ((int)(sizeof way_ / sizeof *way_))
static uint32_t full; /* tokens with more than A pools in the highest level */
/* way 0: the best A. Else by levels, of the level at the limit the first pools. ~0: fewer than A above level 0 */
static uint32_t choose(uint32_t t, int way) { const float *s = way && whole ? S8[t] : S[t]; const uint32_t n = N[t]; uint16_t *l = L[t]; uint32_t c = 0;
    if (!way) { for (uint32_t i = 0; i < n; i++) ord[i] = (uint16_t)i; cs = s; qsort(ord, n, 2, by_score); memcpy(l, ord, A * 2u); qsort(l, A, 2, num); return 0; }
    const struct way *y = way_ + way; uint32_t most = y->most / D; if (most > n * 3u / 4u) most = n * 3u / 4u; const float t0 = cut(s, n, most, y->take, y->of), u = cut(s, n, y->least / D, y->take, y->of); uint32_t h[256] = { 0 };
    for (uint32_t i = 0; i < n; i++) { const float v = (s[i] - t0) / (u - t0) * (float)(y->top - 1u); const int a = v < 0 ? 0 : v > (float)y->top ? (int)y->top : (int)v; lv[i] = (uint8_t)a; h[a]++; }
    uint32_t over = 0, k = y->top; full += h[k] > A; while (k && over + h[k] < A) over += h[k--]; if (!k) return ~0u; uint32_t fill = A - over; static uint8_t in[NP]; for (uint32_t i = 0; i < n; i++) in[i] = lv[i] > k;
    for (uint32_t i = 0; i < n && fill; i++) if (lv[i] == k) { in[i] = 1; fill--; }
    for (uint32_t i = 0; i < n; i++) if (in[i]) l[c++] = (uint16_t)i; if (c != A) { printf("%u pools\n", c); exit(5); } return h[k]; }
#define WS (NP / 64u)
static uint64_t B[MT][WS]; /* the lists as sets */
int main(int ac, char **av) { if (ac < 5) return 2; const int l = atoi(av[2]); const uint32_t from = (uint32_t)atoi(av[3]); char p[600]; snprintf(p, sizeof p, "%s/w-%d.bin", av[1], l); FILE *f = fopen(p, "rb");
    if (!f || fread(wq, 2, 512 * 2048, f) != 512 * 2048 || fread(wk, 2, 128 * 2048, f) != 128 * 2048 || fread(qn, 4, 128, f) != 128 || fread(kn, 4, 128, f) != 128) return 3; fclose(f);
    { float top = 0; for (int i = 0; i < 128; i++) if (fabsf(kn[i]) > top) top = fabsf(kn[i]); unit = 1.f / 32.f / top; whole = getenv("KEY8") != NULL; } st.magic = SC3_QSA_STATE_MAGIC; st.version = 1; uint32_t pos = 0, M = 0; const char *rp = getenv("ROPE"); FILE *fr = rp ? fopen(rp, "rb") : NULL; if (!fr) return 3;
    for (int a = 4; a < ac; a++) { if (!(f = fopen(av[a], "rb"))) return 3; while (pos < CAP && M < MT && fread(x, 4, 2048, f) == 2048) { if (fread(rope, 4, 64, fr) != 64) { fclose(f); goto done; }
            const int rc = sc3_qsa_decode_step(wq, wk, qn, kn, x, rope, pos, 1e-6f, CAP, 0, &st, raw, pools, meta, sc, sel, q); if (rc) { printf("step %d at %u\n", rc, pos); return 4; } if (pos >= from) { N[M] = st.pools; if (whole) scores8(q, st.pools, S8[M]); memcpy(S[M++], sc, st.pools * 4u); } pos++; } fclose(f); }
done: M = M / 320u * 320u; if (M < 320u || N[0] < 700u) { printf("too little text: %u tokens\n", M); return 3; }
    if (whole) { static float b[MT], v[NP]; for (uint32_t t = 0; t < M; t++) { memcpy(v, S8[t], N[t] * 4u); qsort(v, N[t], 4, up); b[t] = v[N[t] - 512u]; } qsort(b, M, 4, up); printf("U %d %.0f\n", l, b[M / 2u]); }
    for (D = 1u; D <= 32u; D *= 4u) { A = 512u / D; const uint32_t SL = 2048u / D; double base = 0;
      for (int way = 0; way < WAYS; way++) { uint64_t news = 0, words = 0; uint32_t bad = 0, blocks = 0; full = 0; double worse = 0; static uint32_t pool[2048], used[2048], w[2048];
        for (uint32_t t = 0; t < M; t++) { if (choose(t, way) == ~0u) { bad++; choose(t, 0); } double s = 0; memset(B[t], 0, sizeof B[t]); for (uint32_t i = 0; i < A; i++) { s += S[t][L[t][i]]; B[t][L[t][i] / 64u] |= 1ull << L[t][i] % 64u; } if (!way) base += s; worse += s; }
        const uint32_t nw = (N[M - 1u] + 63u) / 64u;
        for (uint32_t a = 0; a < M; a += 320u) { uint64_t u[WS], uni[WS], in[WS]; memset(u, 255, sizeof u); memset(in, 0, sizeof in); memset(pool, 255, sizeof pool); uint8_t gone[320] = { 0 }; uint32_t left = 320u; /* a segment, as plan_sets with struct order */
            while (left) { uint32_t n = 0, have = 0; memset(uni, 0, sizeof uni);
                while (n < 32u && left) { uint32_t best = ~0u, at = 0; for (uint32_t i = 0; i < 320u; i++) if (!gone[i]) { uint32_t c = 0; for (uint32_t k = 0; k < nw; k++) c += (uint32_t)__builtin_popcountll(B[a + i][k] & ~u[k]); if (c < best) { best = c; at = i; } }
                    uint32_t c = 0; for (uint32_t k = 0; k < nw; k++) c += (uint32_t)__builtin_popcountll(uni[k] | B[a + at][k]); if (c > SL) break; have = c; for (uint32_t k = 0; k < nw; k++) { uni[k] |= B[a + at][k]; u[k] = n ? u[k] | B[a + at][k] : B[a + at][k]; } gone[at] = 1; left--; n++; }
                blocks++; memset(used, 0, sizeof used); uint32_t k = 0, top = 0, s = 0; for (uint32_t j = 0; j < SL; j++) if (pool[j] != ~0u && uni[pool[j] / 64u] >> pool[j] % 64u & 1u) { used[j] = 1; top = j + 1u; }
                for (uint32_t g = 0; g < nw; g++) for (uint64_t y = uni[g] & ~in[g]; y; y &= y - 1u) w[k++] = g * 64u + (uint32_t)__builtin_ctzll(y);
                for (uint32_t i = 0; i < k; i++, s++) { while (used[s]) s++; if (pool[s] != ~0u) in[pool[s] / 64u] &= ~(1ull << pool[s] % 64u); pool[s] = w[i]; in[w[i] / 64u] |= 1ull << w[i] % 64u; if (s >= top) top = s + 1u; }
                news += k; words += (top + 7u) / 8u; } }
        printf("W %d %u %d %.4f %.4f %.4f %.6f %u %u\n", l, D, way, (double)news * D / M, (double)words * D / M, (double)M / blocks, 1 - worse / base, bad, full); } }
    return 0; }
