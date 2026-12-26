#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>
#include <stdio.h>
#include <hexagon_sim_timer.h>
#include <stdint.h>
#include <string.h>

typedef unsigned long long dma_addr_t; typedef struct { volatile unsigned done; } dma_descriptor_2d;
typedef struct { dma_descriptor_2d *desc; unsigned pop_idx, idx_mask, push_idx; } dma_ring;
struct gemv_params { uint64_t K; uint32_t tidx, reps; uint8_t *ddr; };
static void gg_dmpoll(void){}
__attribute__((noinline)) int gg_push(dma_ring *r, dma_addr_t d, dma_addr_t s_, size_t n){ memcpy((void*)(uintptr_t)d,(void*)(uintptr_t)s_,n); r->desc[r->push_idx].done=1; r->push_idx=(r->push_idx+1)&r->idx_mask; return 1; }
static inline HVX_Vector f8_e4m3_to_f16_c(HVX_Vector v_code, HVX_Vector v_mask, HVX_Vector v_signmask, HVX_Vector v_rebias, HVX_Vector v_subscale, HVX_Vector v_minnorm) {
    HVX_Vector v_abs = Q6_V_vand_VV(v_code, v_mask);
    HVX_Vector v_sign = Q6_Vh_vasl_VhR(Q6_V_vand_VV(v_code, v_signmask), 8);
    HVX_Vector v_norm = Q6_Vh_vadd_VhVh(Q6_Vh_vasl_VhR(v_abs, 7), v_rebias);
    HVX_Vector v_sub = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_equals_Vh(v_abs), v_subscale);
    HVX_VectorPred q_sub = Q6_Q_vcmp_gt_VhVh(v_minnorm, v_abs);
    HVX_VectorPred q_nan = Q6_Q_vcmp_eq_VhVh(v_abs, v_mask);
    return Q6_V_vmux_QVV(q_nan, Q6_V_vzero(), Q6_V_vor_VV(Q6_V_vmux_QVV(q_sub, v_sub, v_norm), v_sign));
}
static __attribute__((noinline)) int tiled_703_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero) {
    (void)tiled_tb; (void)mask0F; (void)lut; (void)eightB; (void)fourB; (void)f32_32;
    (void)maskLo16W; (void)mask03b; (void)q6_i32; (void)q6_onehf; (void)one16; (void)zero;
    const HVX_Vector m7f_e = Q6_Vh_vsplat_R(0x7F);
    const HVX_Vector s80_e = Q6_Vh_vsplat_R(0x80);
    const HVX_Vector reb_e = Q6_Vh_vsplat_R(0x2000);
    const HVX_Vector sub_e = Q6_Vh_vsplat_R(0x1800);
    const HVX_Vector min_e = Q6_Vh_vsplat_R(0x08);
    const uint64_t nkte = w->K/32;
    const uint64_t strip_byteste = nkte*1024ull;
    const uint64_t chunk_byteste = strip_byteste<131072ull?strip_byteste:131072ull;
    const uint64_t cstridee = ((chunk_byteste+32767ull)/32768ull)*32768ull;
    const uint64_t nchunkse = (nkte+127ull)/128ull;
    const uint64_t ntilese = ((uint64_t)nrows+31ull)/32ull;
    const uint64_t seglene = ntilese*strip_byteste;
    const uint64_t segbasee = (uint64_t)w->tidx*seglene;
    const uint64_t total_chunkse = (uint64_t)w->reps*ntilese*nchunkse;
    uint8_t *tslotse = myW;
    int tbade = 0; uint64_t pushede = 0; uint64_t ti_ctre = 0;
    while (pushede<total_chunkse && pushede<2 && !tbade) {
        uint64_t sre = pushede/nchunkse; uint32_t tire = (uint32_t)(sre%ntilese); uint64_t cire = pushede%nchunkse;
        uint64_t tilere = nkte-cire*128ull; if (tilere>128ull) tilere=128ull;
        uint8_t *slote = tslotse + (pushede%2)*cstridee;
        if (!gg_push(r,(dma_addr_t)(uintptr_t)slote,(dma_addr_t)(uintptr_t)(w->ddr+segbasee+(uint64_t)tire*strip_byteste+cire*131072ull),(size_t)(tilere*1024ull))) tbade=2; else pushede++;
    }
    HVX_VectorPair acce = Q6_W_vzero();
    for (uint64_t cidxe=0; cidxe<total_chunkse && !tbade; cidxe++) {
        uint64_t cire2 = cidxe%nchunkse;
        uint64_t tilere2 = nkte-cire2*128ull; if (tilere2>128ull) tilere2=128ull;
        { volatile dma_descriptor_2d *d9e = &r->desc[r->pop_idx]; while (!d9e->done) { gg_dmpoll(); } r->pop_idx=(r->pop_idx+1)&r->idx_mask; }
        uint8_t *slote2 = tslotse + (cidxe%2)*cstridee;
        if (cire2==0) acce = Q6_W_vzero();
        for (uint64_t tre=0; tre<tilere2; tre++) {
            const HVX_Vector *wpe = (const HVX_Vector *)(slote2 + tre*1024ull);
            const HVX_Vector *ape = (const HVX_Vector *)(act_lo + (cire2*128ull+tre)*2048ull);
            for (int ie=0;ie<8;ie++) {
                HVX_VectorPair upe = Q6_Wuh_vunpack_Vub(wpe[ie]);
                HVX_VectorPair kpe = Q6_W_vdeal_VVR(Q6_V_hi_W(upe), Q6_V_lo_W(upe), -4);
                HVX_Vector w0e = f8_e4m3_to_f16_c(Q6_V_lo_W(kpe), m7f_e, s80_e, reb_e, sub_e, min_e);
                HVX_Vector w1e = f8_e4m3_to_f16_c(Q6_V_hi_W(kpe), m7f_e, s80_e, reb_e, sub_e, min_e);
                acce = Q6_Wsf_vmpyacc_WsfVhfVhf(acce, w0e, ape[2*ie]);
                acce = Q6_Wsf_vmpyacc_WsfVhfVhf(acce, w1e, ape[2*ie+1]);
            }
        }
        if (cire2==nchunkse-1) {
            uint32_t tire2 = (uint32_t)ti_ctre; ti_ctre++; if (ti_ctre>=ntilese) ti_ctre=0;
            uint32_t r0e = tire2*32;
            uint32_t cnte = nrows-r0e<32?(nrows-r0e):32;
            HVX_Vector vacce = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(acce), Q6_V_hi_W(acce));
            if (cnte==32) { *(HVX_Vector *)(oV+r0e) = vacce; }
            else { *(HVX_Vector *)vtmp = vacce; for (uint32_t je=0;je<cnte;je++) oV[r0e+je] = ((float *)vtmp)[je]; }
        }
        if (pushede<total_chunkse) {
            uint64_t sre2 = pushede/nchunkse; uint32_t tire3 = (uint32_t)(sre2%ntilese); uint64_t cire3 = pushede%nchunkse;
            uint64_t tilere3 = nkte-cire3*128ull; if (tilere3>128ull) tilere3=128ull;
            if (!gg_push(r,(dma_addr_t)(uintptr_t)slote2,(dma_addr_t)(uintptr_t)(w->ddr+segbasee+(uint64_t)tire3*strip_byteste+cire3*131072ull),(size_t)(tilere3*1024ull))) tbade=2; else pushede++;
        }
    }
    return tbade;
}
static __attribute__((noinline)) int tiled_719_run(struct gemv_params *w, dma_ring *r, uint8_t *myW, uint8_t *act_lo, float *oV, uint8_t *vtmp, uint32_t nrows, uint64_t tiled_tb, HVX_Vector mask0F, HVX_Vector lut, HVX_Vector eightB, HVX_Vector fourB, HVX_Vector f32_32, HVX_Vector maskLo16W, HVX_Vector mask03b, HVX_Vector q6_i32, HVX_Vector q6_onehf, HVX_Vector one16, HVX_Vector zero) {
    (void)tiled_tb; (void)mask0F; (void)lut; (void)eightB; (void)fourB; (void)f32_32;
    (void)maskLo16W; (void)mask03b; (void)q6_i32; (void)q6_onehf; (void)one16; (void)zero;
    const HVX_Vector keep = Q6_Vh_vsplat_R(0xBF80); /* sign | 4-bit exponent | 3-bit mantissa in fp16 position */
    const HVX_Vector x256 = Q6_V_vsplat_R(0x43800000);
    const uint64_t nkte = w->K/32;
    const uint64_t strip_byteste = nkte*1024ull;
    const uint64_t chunk_byteste = strip_byteste<131072ull?strip_byteste:131072ull;
    const uint64_t cstridee = ((chunk_byteste+32767ull)/32768ull)*32768ull;
    const uint64_t nchunkse = (nkte+127ull)/128ull;
    const uint64_t ntilese = ((uint64_t)nrows+31ull)/32ull;
    const uint64_t seglene = ntilese*strip_byteste;
    const uint64_t segbasee = (uint64_t)w->tidx*seglene;
    const uint64_t total_chunkse = (uint64_t)w->reps*ntilese*nchunkse;
    uint8_t *tslotse = myW;
    int tbade = 0; uint64_t pushede = 0; uint64_t ti_ctre = 0;
    while (pushede<total_chunkse && pushede<2 && !tbade) {
        uint64_t sre = pushede/nchunkse; uint32_t tire = (uint32_t)(sre%ntilese); uint64_t cire = pushede%nchunkse;
        uint64_t tilere = nkte-cire*128ull; if (tilere>128ull) tilere=128ull;
        uint8_t *slote = tslotse + (pushede%2)*cstridee;
        if (!gg_push(r,(dma_addr_t)(uintptr_t)slote,(dma_addr_t)(uintptr_t)(w->ddr+segbasee+(uint64_t)tire*strip_byteste+cire*131072ull),(size_t)(tilere*1024ull))) tbade=2; else pushede++;
    }
    HVX_VectorPair acce = Q6_W_vzero();
    for (uint64_t cidxe=0; cidxe<total_chunkse && !tbade; cidxe++) {
        uint64_t cire2 = cidxe%nchunkse;
        uint64_t tilere2 = nkte-cire2*128ull; if (tilere2>128ull) tilere2=128ull;
        { volatile dma_descriptor_2d *d9e = &r->desc[r->pop_idx]; while (!d9e->done) { gg_dmpoll(); } r->pop_idx=(r->pop_idx+1)&r->idx_mask; }
        uint8_t *slote2 = tslotse + (cidxe%2)*cstridee;
        if (cire2==0) acce = Q6_W_vzero();
        for (uint64_t tre=0; tre<tilere2; tre++) {
            const HVX_Vector *wpe = (const HVX_Vector *)(slote2 + tre*1024ull);
            const HVX_Vector *ape = (const HVX_Vector *)(act_lo + (cire2*128ull+tre)*2048ull);
            for (int ie=0;ie<8;ie++) {
                HVX_Vector ve = wpe[ie]; /* word bytes [j0 j2 j1 j3] */
                HVX_Vector w0e = Q6_V_vand_VV(Q6_Vh_vasr_VhR(Q6_Vh_vasl_VhR(ve, 8), 1), keep);
                HVX_Vector w1e = Q6_V_vand_VV(Q6_Vh_vasr_VhR(ve, 1), keep);
                acce = Q6_Wsf_vmpyacc_WsfVhfVhf(acce, w0e, ape[2*ie]);
                acce = Q6_Wsf_vmpyacc_WsfVhfVhf(acce, w1e, ape[2*ie+1]);
            }
        }
        if (cire2==nchunkse-1) {
            uint32_t tire2 = (uint32_t)ti_ctre; ti_ctre++; if (ti_ctre>=ntilese) ti_ctre=0;
            uint32_t r0e = tire2*32;
            uint32_t cnte = nrows-r0e<32?(nrows-r0e):32;
            HVX_Vector vacce = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(acce), Q6_V_hi_W(acce)), x256);
            if (cnte==32) { *(HVX_Vector *)(oV+r0e) = vacce; }
            else { *(HVX_Vector *)vtmp = vacce; for (uint32_t je=0;je<cnte;je++) oV[r0e+je] = ((float *)vtmp)[je]; }
        }
        if (pushede<total_chunkse) {
            uint64_t sre2 = pushede/nchunkse; uint32_t tire3 = (uint32_t)(sre2%ntilese); uint64_t cire3 = pushede%nchunkse;
            uint64_t tilere3 = nkte-cire3*128ull; if (tilere3>128ull) tilere3=128ull;
            if (!gg_push(r,(dma_addr_t)(uintptr_t)slote2,(dma_addr_t)(uintptr_t)(w->ddr+segbasee+(uint64_t)tire3*strip_byteste+cire3*131072ull),(size_t)(tilere3*1024ull))) tbade=2; else pushede++;
        }
    }
    return tbade;
}

#define AL __attribute__((aligned(128)))
#define K 8192
#define RT 3
static uint8_t wo[RT*K*32] AL, wn[RT*K*32] AL, slot[262144] AL, act[K*64] AL, vt[128] AL; static float o1[128] AL, o2[128] AL;
static uint32_t rs; static uint32_t rnd(void){ rs^=rs<<13; rs^=rs>>17; rs^=rs<<5; return rs; }
int main(int ac,char**av){ int p=av[1][0]-48; rs=99991+p*7919; int rows=p==0?96:p==1?65:p==2?33:95; int kk=p==2?4096:p==3?8128:K;
  uint32_t *w32=(uint32_t*)wo; for(int i=0;i<RT*K*8;i++){ uint32_t v=rnd(); if(p==1) v&=0x9F9F9F9F; if(p==3&&(i&1)) v|=0x70707070; uint32_t q=(v&0x7F7F7F7F)+0x01010101; v^=(q>>7)&0x01010101; w32[i]=v; wn[4*i]=v; wn[4*i+1]=v>>16; wn[4*i+2]=v>>8; wn[4*i+3]=v>>24; }
  uint16_t *a=(uint16_t*)act; for(int i=0;i<K*32;i++){ uint16_t v=rnd()>>5; v=(v&0x83FF)|((((v>>10)&31)%20)<<10); a[i]=v; }
  dma_descriptor_2d d[8]; struct gemv_params g={kk,0,2,0}; HVX_Vector z=Q6_V_vzero();
  #define GO(f,wt,o) { memset(d,0,sizeof d); dma_ring r={d,0,7,0}; g.ddr=wt; int rc=f(&g,&r,slot,act,o,vt,rows,1024,z,z,z,z,z,z,z,z,z,z,z); if(rc) printf("rc %d\n",rc); }
  GO(tiled_703_run,wo,o1) GO(tiled_719_run,wn,o2)
  int bad=0,nz=0; for(int i=0;i<128;i++){ bad+=memcmp(o1+i,o2+i,4)!=0; nz+=o2[i]!=0; }
  double mx=0; for(int i=0;i<rows;i++){ double e=o1[i]-o2[i]; if(e<0)e=-e; double m=o1[i]<0?-o1[i]:o1[i]; if(m>0&&e/m>mx) mx=e/m; }
  printf("rows %d K %d: %d of 128 output words differ (nonzero %d), worst relative %.2e\n%s\n",rows,kk,bad,nz,mx,bad?"FAIL":"PASS"); return 0; }
