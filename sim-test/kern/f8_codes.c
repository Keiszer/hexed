#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>
#include <stdio.h>
#include <hexagon_sim_timer.h>
#include <stdint.h>
#include <string.h>
static inline HVX_Vector f8_e4m3_to_f16_c(HVX_Vector v_code, HVX_Vector v_mask, HVX_Vector v_signmask, HVX_Vector v_rebias, HVX_Vector v_subscale, HVX_Vector v_minnorm) {
    HVX_Vector v_abs = Q6_V_vand_VV(v_code, v_mask);
    HVX_Vector v_sign = Q6_Vh_vasl_VhR(Q6_V_vand_VV(v_code, v_signmask), 8);
    HVX_Vector v_norm = Q6_Vh_vadd_VhVh(Q6_Vh_vasl_VhR(v_abs, 7), v_rebias);
    HVX_Vector v_sub = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_equals_Vh(v_abs), v_subscale);
    HVX_VectorPred q_sub = Q6_Q_vcmp_gt_VhVh(v_minnorm, v_abs);
    HVX_VectorPred q_nan = Q6_Q_vcmp_eq_VhVh(v_abs, v_mask);
    return Q6_V_vmux_QVV(q_nan, Q6_V_vzero(), Q6_V_vor_VV(Q6_V_vmux_QVV(q_sub, v_sub, v_norm), v_sign));
}
#define NK 64
#define AL __attribute__((aligned(128)))
static uint8_t wo[NK*1024] AL, wn[NK*1024] AL; static uint16_t act[NK*1024] AL;
static uint32_t rs=12345; static uint32_t rnd(void){ rs^=rs<<13; rs^=rs>>17; rs^=rs<<5; return rs; }
__attribute__((noinline)) void run_old(const uint8_t*w,const uint16_t*a,int nk,float*o){
  const HVX_Vector m7=Q6_Vh_vsplat_R(0x7F),s8=Q6_Vh_vsplat_R(0x80),rb=Q6_Vh_vsplat_R(0x2000),sb=Q6_Vh_vsplat_R(0x1800),mn=Q6_Vh_vsplat_R(8);
  HVX_VectorPair acc=Q6_W_vzero();
  for(int t=0;t<nk;t++){ const HVX_Vector*wp=(const HVX_Vector*)(w+t*1024),*ap=(const HVX_Vector*)((const uint8_t*)a+t*2048);
    for(int i=0;i<8;i++){ HVX_VectorPair u=Q6_Wuh_vunpack_Vub(wp[i]); HVX_VectorPair k=Q6_W_vdeal_VVR(Q6_V_hi_W(u),Q6_V_lo_W(u),-4);
      acc=Q6_Wsf_vmpyacc_WsfVhfVhf(acc,f8_e4m3_to_f16_c(Q6_V_lo_W(k),m7,s8,rb,sb,mn),ap[2*i]);
      acc=Q6_Wsf_vmpyacc_WsfVhfVhf(acc,f8_e4m3_to_f16_c(Q6_V_hi_W(k),m7,s8,rb,sb,mn),ap[2*i+1]); } }
  *(HVX_Vector*)o=Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(acc),Q6_V_hi_W(acc)); }
/* bytes in each word are [j0 j2 j1 j3]; hf bits = sign | (code&7F)<<7 = value * 2^-8, subnormals included */
__attribute__((noinline)) void run_new(const uint8_t*w,const uint16_t*a,int nk,float*o){
  const HVX_Vector mk=Q6_Vh_vsplat_R(0xBF80); HVX_VectorPair acc=Q6_W_vzero();
  for(int t=0;t<nk;t++){ const HVX_Vector*wp=(const HVX_Vector*)(w+t*1024),*ap=(const HVX_Vector*)((const uint8_t*)a+t*2048);
    for(int i=0;i<8;i++){ HVX_Vector v=wp[i];
      HVX_Vector w0=Q6_V_vand_VV(Q6_Vh_vasr_VhR(Q6_Vh_vasl_VhR(v,8),1),mk), w1=Q6_V_vand_VV(Q6_Vh_vasr_VhR(v,1),mk);
      acc=Q6_Wsf_vmpyacc_WsfVhfVhf(acc,w0,ap[2*i]); acc=Q6_Wsf_vmpyacc_WsfVhfVhf(acc,w1,ap[2*i+1]); } }
  *(HVX_Vector*)o=Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(acc),Q6_V_hi_W(acc)),Q6_V_vsplat_R(0x43800000)); }
static void repack(int n){ for(int i=0;i<n;i+=4){ wn[i]=wo[i]; wn[i+1]=wo[i+2]; wn[i+2]=wo[i+1]; wn[i+3]=wo[i+3]; } }
static uint32_t ob[32] AL, nb[32] AL;
int main(int ac,char**av_){ int part=av_[1][0]-48; long bad=0,n=0,nanbad=0;
  /* A: every code against 64 activation bit patterns, one product at a time */
  static const uint16_t sp[16]={0,0x8000,1,0x8001,0x3FF,0x400,0x401,0x3C00,0xBC00,0x3C01,0x7BFF,0xFBFF,0x0200,0x5555,0xD555,0x2E66};
  for(int c=part*64;c<part*64+64;c++) for(int r=0;r<4;r++){ memset(wo,0,1024); memset(act,0,2048);
    for(int j=0;j<32;j++){ int jj=(c+j+r)&3; wo[j*4+jj]=c; uint16_t av=r==0?sp[j&15]:(uint16_t)rnd(); if((av&0x7C00)==0x7C00) av&=0xBFFF; act[(jj>>1)*64+j*2+(jj&1)]=av; }
    repack(1024); run_old(wo,act,1,(float*)ob); run_new(wn,act,1,(float*)nb);
    for(int j=0;j<32;j++){ int d=ob[j]!=nb[j]; if((c&0x7F)==0x7F) nanbad+=d; else { n++; if(d){ if(bad<6) printf("code %02x act %04x old %08lx new %08lx\n",c,act[((c+j+r)&3)/2*64+j*2+((c+j+r)&1)],(unsigned long)ob[j],(unsigned long)nb[j]); bad++; } } } }
  printf("A single products: %ld compared, %ld differ; NaN-code products that differ: %ld\n",n,bad,nanbad);
  /* B: full rows, K=8192 */
  long rb=0; rs+=part*7919; for(int s=part;s<6;s+=4){ for(int i=0;i<NK*1024;i++){ uint8_t c=rnd()>>9; if(s==1) c&=0x87; if(s==2) c|=0x70; if((c&0x7F)==0x7F) c^=1; wo[i]=c; }
    for(int i=0;i<NK*1024;i++){ uint16_t a=rnd()>>7; a=(a&0x83FF)|(((a>>10)%(s==3?31:19))<<10); act[i]=a; }
    repack(NK*1024); run_old(wo,act,NK,(float*)ob); run_new(wn,act,NK,(float*)nb); for(int j=0;j<32;j++) rb+=ob[j]!=nb[j]; }
  printf("B full rows, %ld differ\n",rb);
  uint64_t c0=hexagon_sim_read_pcycles(),c1; run_old(wo,act,NK,(float*)ob); c1=hexagon_sim_read_pcycles(); uint64_t c2=c1; run_new(wn,act,NK,(float*)nb); c2=hexagon_sim_read_pcycles();
  printf("packets/cycles per tile (functional mode): old %.1f new %.1f\n",(double)(c1-c0)/NK,(double)(c2-c1)/NK); printf("%s\n",bad||rb?"FAIL":"PASS"); return 0; }
