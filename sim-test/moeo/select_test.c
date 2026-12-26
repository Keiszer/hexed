/* The real softmax terms and selection against sc3_moe_route_row on the CPU: random logits, many exact and near ties, underflow. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define Q6_R_sfadd_RR(a, b) ((float)((a) + (b)))
#include "sc3_moe_route.c"
#include "moeo_select.h"
int main(void) { srand(9); int fails = 0, ties = 0; const int N = 400000;
    for (int k = 0; k < N; k++) { float l[256], p[256], q[256], w[8], v[8]; uint32_t a[8], b[8]; const int kind = k % 6; const float sc = kind == 5 ? 60.f : 1.f + rand() % 12;
        for (int i = 0; i < 256; i++) { l[i] = ((float)rand() / RAND_MAX - .5f) * sc; if (kind == 1) l[i] = roundf(l[i] * 2) / 2; if (kind == 2 && i) l[i] = nextafterf(l[rand() % i], rand() & 1 ? 9.f : -9.f); if (kind == 3) l[i] = 1.5f; if (kind == 4 && i > 5) l[i] = -200.f - rand() % 3; }
        float m = l[0]; for (int i = 1; i < 256; i++) if (l[i] > m) m = l[i]; for (int i = 0; i < 256; i++) p[i] = expf(l[i] - m);
        int r1 = sc3_moe_route_row(l, 256, 8, a, w, q), r2 = sc3_moeo_select(p, b, v); ties += kind && kind < 5;
        if (r1 || r2 || memcmp(a, b, 32) || memcmp(w, v, 32)) if (fails++ < 5) printf("FAIL case %d kind %d\n", k, kind); }
    printf("%s selection: %d rounds, %d with ties or underflow\n", fails ? "FAIL" : "PASS", N, ties); return fails != 0; }
