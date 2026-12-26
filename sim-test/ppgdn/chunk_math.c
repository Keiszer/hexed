/* One GDN head, T tokens: the plain recurrence in double, the same in float, and by chunks of B tokens as matrix products whose
 * factors and results are rounded to half precision (sums exact, as HMX's wide accumulator nearly is). */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef __fp16 h; enum { N = 128, TM = 2048 }; static double k[TM][N], q[TM][N], v[TM][N], d[TM], be[TM], o0[TM][N], S[N][N]; static float o1[TM][N], Sf[N][N], o2[TM][N], Sc[N][N];
static double rn(void) { double u = (rand() + 1.0) / (RAND_MAX + 2.0), w = (rand() + 1.0) / (RAND_MAX + 2.0); return sqrt(-2 * log(u)) * cos(6.283185307 * w); }
static double err(float (*o)[N], int a, int b) { double e = 0, s = 0; for (int t = a; t < b; t++) for (int i = 0; i < N; i++) { e += pow(o[t][i] - o0[t][i], 2); s += pow(o0[t][i], 2); } return sqrt(e / s); }
int main(void) { static const double dec[4] = { 1e-4, 1e-2, 0.3, 3 }; for (int cs = 0; cs < 12; cs++) { const double g = dec[cs % 4]; const int corr = cs / 4; srand(cs + 1); double base[N]; for (int i = 0; i < N; i++) base[i] = rn();
  for (int t = 0; t < TM; t++) { double a = 0, b = 0; for (int i = 0; i < N; i++) { k[t][i] = rn() + corr * base[i]; q[t][i] = rn() + corr * base[i]; v[t][i] = rn() * (corr == 2 ? 5 : .3); a += k[t][i] * k[t][i]; b += q[t][i] * q[t][i]; } for (int i = 0; i < N; i++) { k[t][i] /= sqrt(a); q[t][i] /= sqrt(b); } d[t] = exp(-g * exp(rn() * .5)); be[t] = 1 / (1 + exp(-rn() * 2)); }
  memset(S, 0, sizeof S); memset(Sf, 0, sizeof Sf); memset(Sc, 0, sizeof Sc);
  for (int t = 0; t < TM; t++) for (int i = 0; i < N; i++) { double a = 0, o = 0; for (int j = 0; j < N; j++) a += S[i][j] * d[t] * k[t][j]; a = be[t] * (v[t][i] - a); for (int j = 0; j < N; j++) { S[i][j] = S[i][j] * d[t] + a * k[t][j]; o += S[i][j] * q[t][j]; } o0[t][i] = o;
    float af = 0, of = 0, dt = (float)d[t]; for (int j = 0; j < N; j++) af += Sf[i][j] * dt * (float)k[t][j]; af = (float)be[t] * ((float)v[t][i] - af); for (int j = 0; j < N; j++) { Sf[i][j] = Sf[i][j] * dt + af * (float)k[t][j]; of += Sf[i][j] * (float)q[t][j]; } o1[t][i] = of; }
  printf("decay %.0e shared part %d: float %.1e", g, corr, err(o1, 0, TM));
  for (int B = 32; B <= 64; B *= 2) { memset(Sc, 0, sizeof Sc);
    for (int t0 = 0; t0 < TM; t0 += B) { static h Kh[64][N], Qh[64][N], Sh[N][N], A[64][N], C[64][N], G[64][64], H[64][64], Dl[64][N], U[N][N]; static float del[64][N], F[64][64]; float P[64];
      for (int t = 0; t < B; t++) for (int i = 0; i < N; i++) { Kh[t][i] = (h)k[t0 + t][i]; Qh[t][i] = (h)q[t0 + t][i]; }
      for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) Sh[i][j] = (h)Sc[i][j];
      float p = 1; for (int t = 0; t < B; t++) P[t] = p *= (float)d[t0 + t];
      for (int j = 0; j < B; j++) { F[j][j] = 1; for (int t = j + 1; t < B; t++) F[j][t] = F[j][t - 1] * (float)d[t0 + t]; } /* decay from after j up to t */
      for (int t = 0; t < B; t++) { for (int i = 0; i < N; i++) { double a = 0, c = 0; for (int j = 0; j < N; j++) { a += (double)Sh[i][j] * Kh[t][j]; c += (double)Sh[i][j] * Qh[t][j]; } A[t][i] = (h)a; C[t][i] = (h)c; }
        for (int j = 0; j < B; j++) { double a = 0, c = 0; for (int i = 0; i < N; i++) { a += (double)Kh[j][i] * Kh[t][i]; c += (double)Kh[j][i] * Qh[t][i]; } G[j][t] = (h)a; H[j][t] = (h)c; } }
      for (int t = 0; t < B; t++) for (int i = 0; i < N; i++) { float a = P[t] * (float)A[t][i], c; for (int j = 0; j < t; j++) a += del[j][i] * (F[j][t] * (float)G[j][t]); del[t][i] = (float)be[t0 + t] * ((float)v[t0 + t][i] - a);
        c = P[t] * (float)C[t][i]; for (int j = 0; j <= t; j++) c += del[j][i] * (F[j][t] * (float)H[j][t]); o2[t0 + t][i] = c; }
      for (int t = 0; t < B; t++) for (int i = 0; i < N; i++) Dl[t][i] = (h)(del[t][i] * F[t][B - 1]);
      for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) { double u = 0; for (int t = 0; t < B; t++) u += (double)Dl[t][i] * Kh[t][j]; U[i][j] = (h)u; Sc[i][j] = P[B - 1] * Sc[i][j] + (float)U[i][j]; } }
    double sm = 0, se = 0; for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) { sm += S[i][j] * S[i][j]; se += pow(Sc[i][j] - S[i][j], 2); }
    printf(" | chunks of %d: first 32 %.1e, all %.1e, last 64 %.1e, state %.1e", B, err(o2, 0, 32), err(o2, 0, TM), err(o2, TM - 64, TM), sqrt(se / sm)); }
  printf("\n"); } }
