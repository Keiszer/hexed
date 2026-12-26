/* loopt.c: one call of a strip kernel on random bytes, timed; no DMA, no packing. -DM=mode -DBL=bytes per tile * 8 */
#include "sc3_quasar_kern.c"
#include <stdio.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#define NB 8
#define CAT_(a,b) a##b
#define CAT(a,b) CAT_(a,b)
static HVX_Vector st[NB*48+8], ac[NB*73+64], o[2];
int main(void) { SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; uint32_t r = 7; uint8_t *p = (uint8_t *)st; for (unsigned i = 0; i < sizeof st; i++) { r = r * 1664525u + 1013904223u; p[i] = r >> 24; } int8_t *q = (int8_t *)ac; for (unsigned i = 0; i < sizeof ac; i++) q[i] = 1;
  for (int k = 0; k < 3; k++) { uint64_t a = hexagon_sim_read_pcycles(); CAT(strips_,M)((const uint8_t *)st, (const uint8_t *)ac, NB, 1, o); uint64_t b = hexagon_sim_read_pcycles(); if (k == 2) printf("LOOP %d %.1f per tile\n", M, (double)(b - a) / (NB * 8)); } return 0; }
