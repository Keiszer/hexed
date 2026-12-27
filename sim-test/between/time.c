/* What one thread does between two steps of a check: clearing the steps' structures, in cycles, out of the cache and in it. time.sh */
#include <stddef.h>
#include <stdio.h>
#include <string.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sc3_pp_hc.h"
#include "sc3_pp_gdn_layer.h"
#include "sc3_pp_moe.h"
#include "sc3_moe_few.h"
static struct sc3_pph h __attribute__((aligned(4096))); static struct sc3_ppl l __attribute__((aligned(4096))); static struct sc3_ppm m __attribute__((aligned(4096))); static struct sc3_moef f __attribute__((aligned(4096))); static uint8_t junk[8u << 20] __attribute__((aligned(4096)));
static volatile uint32_t sink; static void cold(void) { uint32_t s = 0; for (uint32_t i = 0; i < sizeof junk; i += 64) { s += junk[i]; junk[i] = (uint8_t)s; } sink = s; }
#define T(name, p, n) do { unsigned long long c[2]; for (int k = 0; k < 2; k++) { if (!k) cold(); const unsigned long long a = hexagon_sim_read_pcycles(); memset(p, 0, n); asm volatile("" :: "r"(p) : "memory"); c[k] = hexagon_sim_read_pcycles() - a; } printf("PART %-46s %6u bytes: %6llu cycles cold, %6llu warm\n", name, (unsigned)(n), c[0], c[1]); } while (0)
int main(void) { for (uint32_t i = 0; i < sizeof junk; i += 128) junk[i] = 1; 
    T("a mix", &h, sizeof h); T("a mix, without the passes of whole batches", &h, offsetof(struct sc3_pph, full)); T("a mix: threads", h.th, sizeof h.th); T("a mix: passes", h.full, sizeof h.full);
    T("a GDN layer", &l, sizeof l); T("a GDN layer, up to the steps' own", &l, offsetof(struct sc3_ppl, u)); T("GDN: state step", &l.u.st, sizeof l.u.st); T("GDN: matrix", &l.u.mat, sizeof l.u.mat); T("GDN: few", &l.few, sizeof l.few); T("GDN: early", &l.early, sizeof l.early);
    T("experts of whole batches", &m, sizeof m); T("experts of whole batches, the caller's part", &m, offsetof(struct sc3_ppm, pass) + sizeof m.pass); T("experts of a few tokens", &f, sizeof f); printf("DONE\n"); return 0; }
