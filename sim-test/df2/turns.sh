#!/bin/bash
# turns.sh: the drafter's kept cosines and sines (he_draft.h, dr_turns) against the plain calculation, bit for bit, for steps forwards, jumps back and long texts; how long they take. SIMDIR: scratch. No DSP
H=$(cd "$(dirname "$0")" && pwd); S=${SIMDIR:?}/turns-t; mkdir -p $S; { sed -n '/^static const float \*dr_turns/,/^static void dr_ahead/p' $H/../../cli/quasar/he_draft.h; } > $S/part.h
cat > $S/t.c <<'C'
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
enum { DR_M = 8 }; static struct { uint32_t pos; } dr_, *g_dr = &dr_;
#include "part.h"
static double us(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e6 + t.tv_nsec / 1e3; }
int main(void) { static float a[16 * 128], b[16 * 128], f[64]; int bad = 0; double ta = 0, tb = 0; uint32_t pos = 40; srand(3); for (int j = 0; j < 64; j++) f[j] = (float)pow(1e7, -j / 64.0);
    for (int s = 0; s < 20000; s++) { const uint32_t n = 1u + (uint32_t)rand() % 8u, M = 8; pos += n; if (s % 997 == 996) pos = 10u + (uint32_t)rand() % 200000u; double t = us();
        for (uint32_t i = 0; i < n + M; i++) for (int j = 0; j < 64; j++) { const double x = (double)(pos - n + i) * f[j]; a[i * 128u + (uint32_t)j] = (float)cos(x); a[i * 128u + 64u + (uint32_t)j] = (float)sin(x); } ta += us() - t; t = us();
        for (uint32_t i = 0; i < n + M; i++) memcpy(b + i * 128u, dr_turns(pos - n + i), 512); tb += us() - t; bad += memcmp(a, b, (n + M) * 512u) != 0; g_dr->pos = pos; dr_ahead(); }
    printf("%s: before %.1f us a step, now %.1f\n", bad ? "FAIL" : "PASS", ta / 20000, tb / 20000); return bad > 0; }
C
gcc -O2 -w -I$S -o $S/t $S/t.c -lm && $S/t; r=$?; rm -rf $S; exit $r
