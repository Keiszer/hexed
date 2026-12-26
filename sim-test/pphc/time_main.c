/* Cycles of the parts of a hyper-connection mix for a batch, one thread, one pair of tokens (mid: 32 tokens): for hexagon-sim --timing. */
#include <stdio.h>
#include <stdlib.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sc3_pp_hc.c"
unsigned long long qurt_timer_timetick_to_us(unsigned long long t) { return 0; } unsigned long long qurt_timer_get_ticks(void) { return 0; }
#define A __attribute__((aligned(2048)))
static uint8_t vt[SC3_PPH_VTCM] A; static float gam[8192] A, inj[64 * 32] A; static __fp16 y[64 * 2048] A, x[64 * 2048] A; static struct sc3_pph o;
#define TIME(name, call) do { unsigned long long t[3]; for (int i = 0; i < 3; i++) { t[i] = hexagon_sim_read_pcycles(); call; t[i] = hexagon_sim_read_pcycles() - t[i]; } printf("PART %-6s first time %6llu, in the cache %6llu\n", name, t[0], t[2]); } while (0)
int main(void) {
    SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; o.vtcm = vt; o.vtcm_size = SC3_PPH_VTCM; o.M = 64; o.gamma = gam; o.eps = 1e-6f; o.inj = inj; o.y = y; o.x = x; o.groups = 9; o.up_mode = 753;
    float *s = slot(&o, 0, 0); for (int i = 0; i < 16384; i++) s[i] = (i % 97 - 48) * 0.01f; for (int i = 0; i < 8192; i++) gam[i] = 1.0f + i % 7 * 0.1f; for (int i = 0; i < 64 * 32; i++) inj[i] = 0.001f; for (int i = 0; i < 64 * 2048; i++) y[i] = (i % 89 - 44) * 0.01f; gate_table(vt + SC3_PPH_TAB);
    static uint8_t dn[4 * 9 * DOWN_TILE] A, uw[16 * 2048] A; o.down = dn; o.up = uw; /* an eighth of a thread's share is enough: 4 columns of tiles */
    int rc = 0; TIME("fill", rc |= fill_pair(&o, 0, 64, 0, s, 1u)); TIME("fill-c", rc |= fill_pair(&o, 0, 64, 0, s, 0u)); TIME("mid", mid_rows(&o, 0, 64, 0)); TIME("emit", emit_pair(&o, 0, 64, 0, s)); for (int i = 0; i < 1; i++) TIME("up-w", sc3_qk_tiles_f16(753, uw, 256u, NULL, 0, 1, vt));
#ifdef SC3_PP_INT /* one pair of tokens down and up in one phase; mid: 32 tokens */
    gate_table(vt + H1_TAB); for (int i = 0; i < 256; i++) ((HVX_Vector *)(vt + H1_GAM))[i] = Q6_Vhf_vcvt_VsfVsf(((HVX_Vector *)gam)[i], ((HVX_Vector *)gam)[i]); o.k0 = 8; for (int i = 0; i < 16384; i++) ((float *)slot1(&o, 0, 0))[i] = (i % 97 - 48) * 0.01f; for (int i = 0; i < 8192; i++) ((__fp16 *)gap1(&o, 0, 0))[i % 4096] = (i % 89 - 44) * 0.01f; for (int i = 0; i < 256; i++) ((HVX_Vector *)(vt + H1_SU))[i] = ((HVX_Vector *)(vt + H1_SD))[i % 16] = Q6_Vh_vsplat_R(0x2000);
    TIME("fill1", rc |= fill_int(&o, 0, 0, 0)); TIME("mid1", mid_int(&o, 0)); TIME("emit1", emit_int(&o, 0));
#ifdef SC3_PP_SMALL /* a few tokens, 6: units of the first (36 tiles) and the second matrix (32 tiles) as before and with kept factors, two lines of the sums for all tokens against a pair's 32 */
    static uint8_t raw[4 * 9 * DOWN_TILE] A; for (int i = 0; i < sizeof raw; i++) raw[i] = i * 37 % 251 - 125; for (int k = 0; k < 36; k++) for (int j = 0; j < 32; j++) ((float *)(raw + k * DOWN_TILE + 1024))[j] = 1e-3f * (j + 3); for (int i = 0; i < 265; i++) ((HVX_Vector *)(vt + H1_INV))[i] = fl(126.5f * 128.0f / 0.035f); o.M = 6;
    static struct small_group z; z.inv = fl(126.5f * 128.0f / 0.035f); z.sum = z.sq = Q6_V_vzero(); TIME("piece", small_piece(&o, 0, 0, raw, &z)); TIME("few-1", few_down(&o, 3, raw)); for (int k = 0; k < 4; k++) for (int j = 0; j < 256; j++) ((__fp16 *)(raw + k * 8704 + 8192))[j] = 0.001f * (j % 32 + 3);
    TIME("four", up_four(&o, raw, 0)); TIME("few-2", few_strips(&o, 0, raw)); TIME("few-e", few_emit(&o, 5));
#endif
#endif
    printf("DONE %d\n", rc); return 0;
}
