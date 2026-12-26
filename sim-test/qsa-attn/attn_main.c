/* Attention over selected rows. The reference is the dense decode as it is without the switch (old_decode), given a cache
 * that holds only the selected rows, one after the other: the results must have the same bits. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "sc3_qwen4_fa.h"
#include "sc3_qwen4_qsa_attn.h"
#include "sc3_quasar_attn_ref.h"
int old_decode(const float*, const float*, const uint8_t*, const uint8_t*, uint32_t, uint32_t, float, float*, float*, uint32_t, uint32_t);
enum { CAP = 4096, ROWS = 2051 };
static float q[4096] __attribute__((aligned(128))), gate[8192] __attribute__((aligned(128)));
static uint8_t K[2*CAP*288] __attribute__((aligned(128))), V[2*CAP*288] __attribute__((aligned(128))), KC[2*CAP*288] __attribute__((aligned(128))), VC[2*CAP*288] __attribute__((aligned(128)));
static float p0[4096] __attribute__((aligned(128))), g0[4096] __attribute__((aligned(128))), p1[4096] __attribute__((aligned(128))), g1[4096] __attribute__((aligned(128)));
static uint32_t sel[ROWS + 4];
static uint32_t sd = 7; static uint32_t next(void) { sd = sd * 1664525u + 1013904223u; return sd ^ sd >> 15; }
static float rnd(void) { sd = sd * 1664525u + 1013904223u; return ((int32_t)sd) / 2147483648.0f; }
static float gs(void) { return (rnd() + rnd() + rnd()) * 0.9f; }
static size_t at(int kv, uint32_t t) { return ((size_t)kv * CAP + t) * 288u; }
/* n rows below vis, as the indexer lists them: whole pools of 4 in order, then the newest vis % 4 rows. */
static void pick(uint32_t n, uint32_t vis) {
    const uint32_t tail = vis % 4u, pools = vis / 4u;
    uint32_t left = (n - tail) / 4u, k = 0;
    for (uint32_t p = 0; p < pools && left; p++) if (next() % (pools - p) < left) { for (int i = 0; i < 4; i++) sel[k++] = p * 4u + i; left--; }
    for (uint32_t i = 0; i < tail; i++) sel[k++] = pools * 4u + i;
}
static int bad;
static void one(uint32_t n, uint32_t vis, const uint32_t *list, int ti, const char *what) {
    for (int kv = 0; kv < 2; kv++) for (uint32_t t = 0; t < n; t++) { const uint32_t r = list ? list[t] : t; memcpy(KC + at(kv, t), K + at(kv, r), 288); memcpy(VC + at(kv, t), V + at(kv, r), 288); }
    memset(p1, 0x11, sizeof p1); memset(g1, 0x11, sizeof g1); memset(p0, 0x22, sizeof p0); memset(g0, 0x22, sizeof g0);
    const int r0 = old_decode(q, gate, KC, VC, n, CAP, 0.0625f, p0, g0, ti, 8);
    const int r1 = sc3_fa_opt_decode_worker(q, gate, K, V, n, CAP, 0.0625f, p1, g1, list, ti, 8);
    const int diff = memcmp(p0 + ti * 512, p1 + ti * 512, 2048) | memcmp(g0 + ti * 512, g1 + ti * 512, 2048);
    int fin = 1; for (int i = 0; i < 512; i++) fin &= isfinite(p1[ti * 512 + i]) && isfinite(g1[ti * 512 + i]);
    printf("%s rows %u of %u thread %d: rc %d %d %s\n", what, n, vis, ti, r0, r1, diff || !fin ? "DIFFER" : "same");
    bad |= r0 || r1 || diff || !fin;
}
static void rule(void) {
    struct sc3_qsa_state st; const uint32_t *r; uint32_t n;
    #define SET(pos_, cnt) (memset(&st, 0, sizeof st), st.magic = SC3_QSA_STATE_MAGIC, st.valid = (pos_) + 1u, st.sel_count = (cnt), sel[(cnt) - 1u] = (pos_))
    #define IS(at_, pos_, rc_, rows_, n_) do { const int rc = sc3_qsa_attn_rows(&st, sel, at_, pos_, &r, &n); \
        if (rc != (rc_) || (rc == 0 && (r != (rows_) || n != (n_)))) { printf("rule line %d: rc %d n %u\n", __LINE__, rc, n); bad = 1; } } while (0)
    SET(9u, 10u);       IS(10u, 9u, 0, NULL, 10u);     /* the list holds every row */
                        IS(0u, 9u, 0, NULL, 10u);      /* no selection: all rows, short text */
                        IS(9u, 9u, 0, NULL, 10u);      /* made for an earlier position */
    st.valid = 9u;      IS(10u, 9u, 0, NULL, 10u);
    SET(2050u, 2051u);  IS(0u, 2050u, 0, NULL, 2051u); IS(2051u, 2050u, 0, NULL, 2051u);
    SET(2051u, 2048u);  IS(2052u, 2051u, 0, sel, 2048u);
                        IS(0u, 2051u, -65, NULL, 0u);
                        IS(2051u, 2051u, -65, NULL, 0u);
    st.magic = 0u;      IS(2052u, 2051u, -65, NULL, 0u);
    SET(3000u, 2049u);  sel[2048] = 2999u; IS(3001u, 3000u, 0, sel, 2049u); /* newest row not selected */
    sel[2048] = 3001u;  IS(3001u, 3000u, -65, NULL, 0u);                   /* a row that does not exist */
    SET(3000u, 2052u);  IS(3001u, 3000u, -65, NULL, 0u);
    printf("rule: %s\n", bad ? "FAIL" : "ok");
}
int main(int ac, char **av) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const int part = atoi(av[1]);
    if (part == 0) rule();
    for (int kv = 0; kv < 2; kv++) for (uint32_t t = 0; t < CAP; t++) for (int m = 0; m < 2; m++) {
        uint8_t *w = (m ? V : K) + at(kv, t);
        for (int i = 0; i < 64; i++) ((uint32_t *)w)[i] = next() & 0x7F7F7F7Fu;
        for (int i = 0; i < 256; i += 3) w[i] = (uint8_t)-(int8_t)w[i];
        for (int g = 0; g < 8; g++) ((float *)(w + 256))[g] = 0.02f * (1.1f + rnd());
    }
    for (int i = 0; i < 8192; i++) gate[i] = gs() * 3;
    for (int i = 0; i < 4096; i++) q[i] = gs() * 6.0f;
    /* {rows, visible}: around block edges; lists that hold every row; the model's largest */
    static const uint32_t small[][2] = { {1,1}, {4,4}, {5,9}, {16,16}, {16,64}, {17,33}, {20,4096}, {100,403}, {256,256} };
    if (part == 1) for (int c = 0; c < 9; c++) { const uint32_t n = small[c][0], v = small[c][1]; pick(n, v);
        if (n == v) for (uint32_t i = 0; i < n; i++) if (sel[i] != i) { printf("list is not 0..n-1\n"); bad = 1; }
        one(n, v, sel, c & 1 ? 5 : 0, "list "); if (n == v) one(n, v, NULL, 3, "dense"); }
    if (part == 2) { pick(2051, 3999); one(2051, 3999, sel, 1, "list "); }
    if (part == 3) { pick(2048, 4096); one(2048, 4096, sel, 6, "list "); }
    if (part == 5) { pick(2048, 2304); memset(p1, 0, sizeof p1);
        const int rc = sc3_fa_opt_decode_worker(q, gate, K, V, 2048, CAP, 0.0625f, p1, g1, sel, 6, 8);
        const double a = sc3_attn_ref_err(q + 12 * 256, K + at(1, 0), V + at(1, 0), sel, 2048, 0.0625, p1 + 12 * 256);
        const double b = sc3_attn_ref_err(q + 12 * 256, K + at(1, 0), V + at(1, 0), NULL, 2304, 0.0625, p1 + 12 * 256);
        printf("checker rows: rc %d error against the selected rows %.2e, against all rows %.2e\n", rc, a, b);
        bad |= rc || !(a < 1e-4) || !(b > 1e-2); }
    if (part == 6) { /* blocks that sit together (the first, and one after a gap), blocks with a gap inside, a short last block */
        uint32_t k = 0; for (uint32_t r = 0; k < 16; r++) sel[k++] = r; for (uint32_t r = 400; k < 32; r++) sel[k++] = r;
        for (uint32_t r = 500; k < 40; r++) sel[k++] = r; for (uint32_t r = 700; k < 48; r++) sel[k++] = r; for (uint32_t r = 3000; k < 55; r++) sel[k++] = r;
        for (int ti = 0; ti < 8; ti++) one(55, 3007, sel, ti, "mixed"); for (uint32_t i = 48; i < 55; i++) sel[i] = 3100u + 2u * i; one(55, 3300, sel, 2, "mixed"); }
    if (part == 4) { for (uint32_t i = 0; i < 2051; i++) sel[i] = i; one(2051, 2051, sel, 7, "list "); }
    printf("%s\n", bad ? "FAIL" : "PASS");
    return bad;
}
