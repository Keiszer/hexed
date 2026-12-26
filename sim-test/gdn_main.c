/* Bit-exact check of sc3_gdn_opt.c (the library build's own object) against
 * sc3_gdn.c. argv[1] = part, argv[2] = seed. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "sc3_gdn_opt.h"
#define A __attribute__((aligned(4096)))
asm(".section .rodata\n.p2align 12\n.globl real\nreal:\n.incbin \"real.bin\"\n.previous\n"); extern const uint8_t real[];
unsigned long long qurt_timer_timetick_to_us(unsigned long long t){ return 0; }
unsigned long long qurt_timer_get_ticks(void){ return 0; }
int qurt_hvx_lock(qurt_hvx_mode_t m){return 0;} int qurt_hvx_unlock(void){return 0;}
int qurt_mem_cache_clean(qurt_addr_t a,qurt_size_t s,qurt_mem_cache_op_t o,qurt_mem_cache_type_t t){return 0;}
struct side { float ring[3*8192],conv[8192],st[32*16384],step[4096],gated[4096],ba[64],g[32],be[32]; int err[32]; };
static struct side O A,N A; static float x[2048] A,qkvz[12288] A,cw[4*8192] A,sc[1536] A,sd[1536] A,nm[128] A,dt[32] A,sa[32] A;
static uint8_t wq[64*2176+4096] A,vt[8*0x40000] A,vo[8*73728] A,rm[8][16384] A; static uint16_t bf[64*2048] A; static dma_ring*R[8];
static int fails; static uint32_t s=1; static uint32_t rn(void){ s^=s<<13; s^=s>>17; s^=s<<5; return s; }
static float rf(void){ return ((rn()>>8)/16777216.f-.5f)*2; }
#define CK(c,...) do{ if(!(c)){ fails++; printf("FAIL " __VA_ARGS__); printf("\n"); } }while(0)
#define EQ(f,l) CK(!memcmp(O.f,N.f,sizeof O.f),"%s %s first=%d",l,#f,diff(O.f,N.f,sizeof O.f))
static int diff(const void*a,const void*b,unsigned n){ const int*p=a,*q=b; for(unsigned i=0;i<n/4;i++) if(p[i]!=q[i]) return i; return -1; }
static uint64_t cy; static unsigned long long mo[4],mn[4];
#define TM(m,...) do{ uint64_t _t=hexagon_sim_read_pcycles(); __VA_ARGS__; _t=(hexagon_sim_read_pcycles()-_t)/3; if(_t>m) m=_t; }while(0)
static void fill(int kind){ for(int i=0;i<2048;i++){ float f=rf(); x[i]=kind==1?f*1e-3f:kind==2?f*40:kind==3?(i%97?0:f):kind==4?f*f*f*8:f; } for(int i=0;i<12288;i++){ float f=rf(); qkvz[i]=kind==1?f*1e-3f:kind==2?f*30:kind==3?(i%53?0:f):f; } }
static int token(int bfm){ const uint8_t*w=bfm?(uint8_t*)bf:wq; int eo=0,en=0; const float eps=1e-6f;
 for(int t=0;t<8;t++) TM(mo[0],bfm?sc3_gdn_bf16_gemv_worker(bf,x,O.ba,64,2048,t,8):sc3_gdn_q80_gemv_worker(wq,x,O.ba,64,2048,t,8));
 uint64_t g0=hexagon_sim_read_pcycles(); eo=sc3_gdn_gate_prep_scalar(O.ba,dt,sa,O.be,O.g); mo[3]=(hexagon_sim_read_pcycles()-g0)/3;

#ifdef SC3_QWEN4_GDN_OPT2
 for(int t=7;t>=0;t--){ CK(!sc3_gdn_opt2_load_state(R[t],vt+t*0x40000,N.st,t,8),"load rc"); sc3_gdn_opt2_prefetch(w,bfm,cw,t,8); sc3_gdn_opt2_prefetch_ring(N.ring,t,8); }
#endif
 for(int t=7;t>=0;t--) TM(mn[0],sc3_gdn_opt_ba_gate_worker(w,bfm,x,N.ba,dt,sa,N.be,N.g,N.err,t,8)); for(int h=0;h<32&&!en;h++) en=N.err[h];
 EQ(ba,"ba"); CK(eo==en,"err %d/%d",eo,en); if(eo||en){
#ifdef SC3_QWEN4_GDN_OPT2
 for(int t=7;t>=0;t--){ CK(!sc3_gdn_opt2_drain(R[t],8),"drain rc"); CK(R[t]->push_idx==R[t]->pop_idx,"dma left pending"); }
#endif
 return eo; } EQ(g,"gate"); EQ(be,"beta");
 for(int t=0;t<8;t++) TM(mo[1],sc3_gdn_conv_silu_worker(O.ring,qkvz,cw,O.conv,t,8)); for(int t=0;t<8;t++) sc3_gdn_l2norm_qk_worker(O.conv,O.conv+2048,eps,t,8);
 for(int t=7;t>=0;t--) TM(mn[1],sc3_gdn_opt_conv_norm_worker(N.ring,qkvz,cw,N.conv,eps,t,8)); EQ(ring,"conv"); EQ(conv,"conv+norm");
 for(int t=0;t<8;t++){ int rc; TM(mo[2],rc=sc3_gdn_step_dma_worker(R[t],vo+t*73728,O.st,O.conv,O.conv+2048,O.conv+4096,O.g,O.be,O.step,t,8)); CK(!rc,"step rc"); }
 for(int t=0;t<8;t++) sc3_gdn_gated_rmsnorm_worker(O.step,qkvz+8192,nm,O.gated,eps,t,8);
 for(int t=7;t>=0;t--){ int rc; TM(mn[2],rc=sc3_gdn_opt_step_norm_worker(R[t],vt+t*0x40000,N.st,N.conv,N.conv+2048,N.conv+4096,N.g,N.be,N.step,qkvz+8192,nm,N.gated,eps,t,8)); CK(!rc,"opt step rc"); CK(R[t]->push_idx==R[t]->pop_idx,"dma left pending"); }
 EQ(step,"step"); EQ(st,"state"); EQ(gated,"gated norm"); return 0; }
/* The simulator has no user DMA: this hardware thread performs each queued
 * 2D transfer in ring order. */
static uint64_t dstk[1024] __attribute__((aligned(128))); static volatile int dstop; static volatile unsigned ncopy;
static void dma_thread(void*u){ uint32_t at[8]={0}; while(!dstop) for(int i=0;i<8;i++){ dma_ring*r=R[i]; if(!r) continue; while(*(volatile uint32_t*)&r->push_idx!=at[i]){ volatile dma_descriptor_2d*d=&r->desc[at[i]]; asm volatile("":::"memory"); unsigned rows=d->nrows_lo|((unsigned)d->nrows_hi<<8),n=d->row_size; const uint8_t*sp=(const uint8_t*)d->src; uint8_t*dp=(uint8_t*)d->dst;
   for(unsigned k=0;k<rows;k++,sp+=d->src_stride,dp+=d->dst_stride){ uint64_t*q=(uint64_t*)dp; const uint64_t*z=(const uint64_t*)sp; for(unsigned e=0;e<n/8;e++) q[e]=z[e]; }
   ncopy++; asm volatile("":::"memory"); d->done=1; at[i]=(at[i]+1)&r->idx_mask; } } thread_stop(); }
int main(int c,char**v){ int ntok=c>3?atoi(v[3]):1; int part=c>1?atoi(v[1]):0; s=(c>2?atoi(v[2]):1)*2654435761u|1; SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE; for(int i=0;i<8;i++) R[i]=gg_ring_init(rm[i],256);
 thread_create(dma_thread,dstk+1020,1,0); const uint8_t*p=real; memcpy(wq,p,139264); p+=139264; memcpy(cw,p,131072); p+=131072; memcpy(dt,p,128); p+=128; memcpy(sa,p,128); p+=128; memcpy(nm,p,512);
 if(part==0){ /* scale loop */ for(int k=0;k<12;k++){ float a=k==0?0:k==1?1e-30f:k==2?1e-41f:expf(rf()*6); for(int i=0;i<1536;i++){ uint32_t u=rn(); float f=rf()*(k&1?1e6f:1.f); if(i%31==0) f=0; if(i%37==0) f=-0.f; if(i%41==0) memcpy(&f,&u,4); sc[i]=sd[i]=f; } for(int i=0;i<1536;i++){ volatile float q=a*sc[i]; sc[i]=q; } uint64_t t=hexagon_sim_read_pcycles(); sc3_gdn_opt_scale(sd,1536,a); cy=(hexagon_sim_read_pcycles()-t)/3; CK(!memcmp(sc,sd,sizeof sc),"scale k=%d at %d",k,diff(sc,sd,sizeof sc)); } printf("scale share units=%llu\n",cy); }
 if(part>=1&&part<=5){ /* 3 tokens from random state */ for(int i=0;i<16384;i++) O.st[i]=rf()*(part==2?100:.1f); for(int h=1;h<32;h++){ memcpy(O.st+h*16384,O.st+h*131,(16384-h*131)*4); memcpy(O.st+h*16384+16384-h*131,O.st,h*131*4); } memcpy(N.st,O.st,sizeof O.st); for(int i=0;i<3*8192;i++) O.ring[i]=N.ring[i]=rf(); for(int m=0;m<ntok;m++){ fill(part-1); token(0); }
  if(part==1) printf("busiest thread units: ba+gate %llu(+%llu main) -> %llu | conv %llu -> %llu | step %llu -> %llu\n",mo[0],mo[3],mn[0],mo[1],mn[1],mo[2],mn[2]); }
 if(part==6){ /* odd weights: zero, subnormal, Inf block scales; extreme weights */ fill(0); for(int k=0;k<4;k++){ for(int i=0;i<139264;i++) wq[i]=rn()>>13; for(int r=0;r<64;r++) for(int b=0;b<64;b++){ uint16_t d=0x1000+(rn()&0xfff); if(k==1&&rn()%5==0) d=rn()&0x83ff; if(k==2&&r==40&&b==9) d=0x7c00; d|=(rn()&1)<<15; memcpy(wq+(r*64+b)*34,&d,2);} int e=token(0); CK(k==2?e==-55:e==0,"odd weights k=%d err %d",k,e); } }
 if(part==7){ /* bf16 weights */ for(int i=0;i<64*2048;i++){ float f=rf()*.05f; uint32_t u; memcpy(&u,&f,4); bf[i]=u>>16; } fill(0); token(1); if(ntok>1){ fill(2); token(1); }
  if(ntok==1) printf("busiest thread units: bf16 ba+gate %llu(+%llu main) -> %llu | conv %llu -> %llu | step %llu -> %llu\n",mo[0],mo[3],mn[0],mo[1],mn[1],mo[2],mn[2]); }
 if(part==9){ /* odd bf16 weights: signed zeros, subnormals, tiny and large values, then one Inf */
  for(int i=0;i<64*2048;i++){ uint32_t u=rn(); uint16_t h=(uint16_t)(0x3000+(u&0xbff)); if(u%7==0) h=0; else if(u%11==0) h=(u>>8)&0x7f; else if(u%13==0) h=0x4100; bf[i]=h|(uint16_t)((u>>20&1)<<15); }
  fill(4); CK(token(1)==0,"odd bf16 refused"); if(ntok>1){ bf[40*2048+77]=0x7f80; CK(token(1)==-55,"Inf weight accepted"); } }
 if(part==8){ /* errors leave ring and state alone */ fill(0); static struct side B A; float g; for(int k=ntok-1;k<(ntok==5?5:ntok);k++){ if(ntok==5){ g=sa[9]; sa[9]=0; CK(token(0)==-56,"first refusal"); sa[9]=g; } memcpy(&B,&N,sizeof B); if(k==0){x[17]=NAN;} if(k==1){sa[9]=0;} if(k==2){sa[30]=1; dt[5]=INFINITY;} if(k==3){sa[4]=2;} int e=0;  e=token(0); CK(e==(k==0?-55:k==1?-56:k==2?-55:k==3?-56:0),"err k=%d e=%d",k,e); if(k<4) CK(!memcmp(B.ring,N.ring,sizeof B.ring)&&!memcmp(B.st,N.st,sizeof B.st),"state touched on error"); } }
 dstop=1; printf("%s part=%d fails=%d copies=%u\n",fails?"FAIL":"PASS",part,fails,ncopy); return fails!=0; }
