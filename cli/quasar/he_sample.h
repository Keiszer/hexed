/* Sampling from the full score row, copied unchanged from host_engine.c (Qwen3); needs he.rng and HE_VOCAB_MAX. */
#pragma once
static uint64_t he_rand(void) { /* xoshiro256** */
    uint64_t *s = he.rng, x = s[1] * 5u, r = ((x << 7) | (x >> 57)) * 9u, t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = (s[3] << 45) | (s[3] >> 19); return r;
}
static void he_seed(uint64_t x) { for (int i = 0; i < 4; i++) { uint64_t z = (x += 0x9e3779b97f4a7c15ull); z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; he.rng[i] = z ^ (z >> 31); } }
typedef struct { float p; uint32_t id; } he_cand;
static int he_cmp(const void *a, const void *b) { const he_cand *x = a, *y = b; return x->p != y->p ? (x->p < y->p ? 1 : -1) : (x->id > y->id) - (x->id < y->id); }
static int he_sample(const float *l, uint32_t n, double temp, double top_p, double u, uint32_t *pick) {
    static float p[HE_VOCAB_MAX]; static he_cand c[HE_VOCAB_MAX]; float mx = -INFINITY; double sum = 0;
    for (uint32_t i = 0; i < n; i++) { if (!isfinite(l[i])) return -1; if (l[i] > mx) mx = l[i]; }
    const float k = (float)(1.0 / temp);
    for (uint32_t i = 0; i < n; i++) { p[i] = expf((l[i] - mx) * k); sum += p[i]; }
    /* Only the largest scores can be inside top-p, so sort just those: lower the cut until they hold enough. */
    const double want = top_p * sum; uint32_t m = 0; double got = 0;
    for (float cut = 1e-2f;; cut = cut > 1e-30f ? cut * 1e-3f : 0.f) { m = 0; got = 0; for (uint32_t i = 0; i < n; i++) if (p[i] >= cut) { c[m].p = p[i]; c[m++].id = i; got += p[i]; } if (got >= want || cut == 0.f) break; }
    if (top_p < 1.0) { qsort(c, m, sizeof *c, he_cmp); double s = 0; uint32_t e = 0; while (e < m) { s += c[e++].p; if (s >= want) break; } m = e; got = s; }
    double r = u * got; uint32_t i = 0;
    for (; i + 1u < m; i++) { r -= c[i].p; if (r < 0) break; }
    *pick = c[i].id; return 0;
}
