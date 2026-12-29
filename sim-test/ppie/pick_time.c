/* Cycles of the parts of hk_pair (sc3_pp_pick.inc) for a pair of tokens that sees NP pools, on made-up scores: normally distributed, as real ones roughly are. The sources come with the
 * file itself, as its functions are static. Before every part the caches hold what the part before left. pick_time.sh runs it */
#include <hexagon_standalone.h>
#include <stdio.h>
#include <string.h>
#include "sc3_pp_ie.c"
unsigned long long hexagon_sim_read_pcycles(void);
#define A __attribute__((aligned(128)))
#ifndef NP
#define NP 21780
#endif
#define T 8
static uint8_t cand_[T][SC3_PPE_HP_CAND_B] A; static float q_[T * 1024] A; static uint32_t list_[T * 512] A; static struct sc3_ppe o; static uint8_t *vt;
void hmx_mul(uint8_t *a, const uint8_t *b, const uint8_t *c, const uint8_t *d, uint32_t e, uint32_t f, uint32_t g) {}
void hmx_int(uint8_t *a, const uint8_t *b, const uint8_t *c, const uint8_t *d, uint32_t e, uint32_t f, uint32_t g) {}
static unsigned x = 12345; static float nrm(void) { float s = 0; for (int i = 0; i < 12; i++) { x = x * 1103515245u + 12345u; s += (float)(x >> 8) * 0x1p-24f; } return s - 6.f; }
static uint16_t some[4096] A;
static void fill(void) { uint16_t *d = (uint16_t *)HK_UNIT(&o, 0); const uint32_t n = 4u * SC3_PPE_HP_HEAD / 2u; for (uint32_t i = 0; i < n; i += 64) { x = x * 1103515245u + 12345u; const uint32_t at = (x >> 9) % 4032u; memcpy(d + i, some + at, 128); } } /* four heads */
#define TIME(name, call) do { const unsigned long long t = hexagon_sim_read_pcycles(); call; printf("PART %-10s %7llu cycles\n", name, (hexagon_sim_read_pcycles() - t)); } while (0)
int main(void) { SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE;
    { unsigned int vb; asm volatile("r0 = cfgbase\n r0 = asl(r0, #5)\n r1 = #0x38\n r0 = memw_phys(r1, r0)\n %0 = asl(r0, #16)" : "=r"(vb) :: "r0", "r1"); vt = (uint8_t *)(uintptr_t)vb; for (int i = 0; i < 2; i++) add_translation_fixed(1 + i, (void *)(uintptr_t)(vb + i * 0x400000u), (void *)(uintptr_t)(vb + i * 0x400000u), 6, 7); }
    for (int i = 0; i < 4096; i++) { __fp16 h = (__fp16)(4.f * nrm()); memcpy(some + i, &h, 2); }
    o.vtcm = vt - SC3_PPE_HP_UNIT; o.M = T; o.pos = NP * 4 - T; o.cand = cand_; o.q = q_; o.list = list_; o.t0 = 0; o.quick = 1; o.ways = (NP + SC3_PPE_HP_POOLS - 1) / SC3_PPE_HP_POOLS; static uint8_t la[T * 22528] A, lb[T * 12288 + 128] A; o.levels = sc3_ppe_lv_room(&o, la, sizeof la, lb, sizeof lb); const uint32_t a0 = o.pos % 32u; (void)a0;
    unsigned long long all = 0; for (o.base = 0; o.base < NP; o.base += SC3_PPE_HP_POOLS) { fill(); const unsigned long long t = hexagon_sim_read_pcycles(); 
#ifdef LEVELS
        const int rc = hk_levels(&o, 0, 0, 0);
#else
        const int rc = hk_pair(&o, NULL, 0, 0, 0);
#endif
        const unsigned long long e = hexagon_sim_read_pcycles() - t; all += e; const struct cand *c = (const struct cand *)o.cand;
        printf("PAIR portion %u: %llu cycles, rc %d, candidates %u %u, floor %x, blocks %u\n", (unsigned)(o.base / SC3_PPE_HP_POOLS), e, rc, (unsigned)c[0].n, (unsigned)c[1].n, (unsigned)c[0].floor, (unsigned)(seen(&o, 1) + 31) / 32); }
    printf("PAIR all: %llu cycles, %llu a token\n", all, all / 2);
#ifndef LEVELS
    { /* the parts, with the limits found */ fill(); o.base = SC3_PPE_HP_POOLS; const uint32_t blocks = seen(&o, 1) / 32u, H = SC3_PPE_HP_HEAD / 128u; HVX_Vector *d = (HVX_Vector *)HK_UNIT(&o, 0); const HVX_Vector z = Q6_V_vzero(); static struct cand c A; int32_t fl[2] = { ((struct cand *)o.cand)->floor, ((struct cand *)o.cand)[1].floor }; hits *h = (hits *)sc3_qsa8_room[0];
        printf("PARTS of one portion, %u blocks:\n", (unsigned)blocks);
#define SUM(b) Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(Q6_Vqf16_vadd_VhfVhf(Q6_Vh_vmax_VhVh(d[16u * (b)], z), Q6_Vh_vmax_VhVh(d[16u * (b) + H], z)), Q6_Vqf16_vadd_VhfVhf(Q6_Vh_vmax_VhVh(d[16u * (b) + 2u * H], z), Q6_Vh_vmax_VhVh(d[16u * (b) + 3u * H], z))))
        TIME("sums", for (uint32_t b = 0; b < blocks; b++) d[16u * b] = SUM(b)); TIME("look", look(d, blocks, fl, h)); memset(&c, 0, sizeof c); c.floor = -1; TIME("join", join(&o, d, blocks, 0, fl, &c, 0)); printf("candidates %u\n", (unsigned)c.n);
        const uint32_t all_[2] = { NP, NP }; int32_t g[2]; TIME("guess", guess(d, blocks, all_, 900u, 128u, g)); struct cand *w = (struct cand *)o.cand; w->n = w->n < 512u ? 512u : w->n; TIME("prune", prune(&c, 1)); TIME("settle", settle(&o, NULL, w, 0, 0)); TIME("finish", finish(&o, NULL, 0, w, 0, 0)); }
#else
    { uint32_t nb[LV_WAYS], c[2]; const uint32_t l[2] = { 5, 6 }; o.base = 0; for (uint32_t i = 0; i < o.ways; i++) nb[i] = lv_blocks(&o, i, NP); hits *h = (hits *)sc3_qsa8_room[0]; printf("w %x %x\n", ((unsigned *)o.lv_a)[0], ((unsigned *)o.lv_a)[1]);
      for (uint32_t i = 1; i < 16; i++) { const uint32_t m[2] = { i, i }; lv_count(&o, 0, nb, m, c); printf("level %u: %u %u\n", (unsigned)i, (unsigned)c[0], (unsigned)c[1]); }
      TIME("count", lv_count(&o, 0, nb, l, c)); (void)h; TIME("list", lv_list(&o, 0, nb, l, 0)); fill(); struct lv_head w = *(struct lv_head *)o.lv_a; const uint32_t n[2] = { 170 * 32, 170 * 32 }; TIME("put", lv_put((HVX_Vector *)HK_UNIT(&o, 0), 170, n, &w, (HVX_Vector *)o.lv_a + 1)); }
#endif
    printf("DONE\n"); fflush(stdout); return 0; }
