#include <stdlib.h>
/* "t MODE": cycles per tile with memory excluded. "f FILE": run a packed blob written by mock_dsp.c, write the outputs back. */
static uint8_t slot[8*65536] __attribute__((aligned(128))), vt_[128] __attribute__((aligned(128)));
static uint64_t go(int m,int K,int reps,int rows,int tidx,uint8_t*blob,uint8_t*act,float*o){ dma_descriptor_2d d[8]; memset(d,0,sizeof d); dma_ring r={d,0,7,0}; struct gemv_params g={K,tidx,reps,m,blob};
  uint64_t c=hexagon_sim_read_pcycles(); int e=pk_dispatch(&g,&r,slot,act,o,vt_,rows,Q6_V_vand_QR(Q6_Q_vsetq_R(64),-1)); c=hexagon_sim_read_pcycles()-c; if(e){ printf("rc %d\n",e); exit(1); } return c; }
int main(int ac,char**av){
  if(av[1][0]=='t'){ int m=atoi(av[2]),K=1024; uint8_t*b=memalign(128,65536),*a=memalign(128,65536); float*o=memalign(128,4096); for(int i=0;i<65536;i+=4){ *(uint32_t*)(b+i)=0x0A1B0A1Bu&0x12121212u; *(uint32_t*)(a+i)=0x01020304u*(i|1); }
    for(int i=0;i<(int)sizeof slot;i+=4) *(uint32_t*)(slot+i)=0x12020212u; nocopy=1; uint64_t c1=go(m,K,4,32,0,b,a,o),c2=go(m,K,10,32,0,b,a,o); printf("RES %d %.1f\n",m,(double)(c2-c1)/(6*(K/32))); return 0; }
  FILE*f=fopen(av[2],"rb"); uint32_t h[6]; if(!f||fread(h,4,6,f)!=6) return 2; /* mode R K nth blob act */
  uint8_t*b=memalign(128,h[4]+128),*a=memalign(128,h[5]+128); fread(b,1,h[4],f); fread(a,1,h[5],f); fclose(f); int rp=h[1]/h[3]; float*o=memalign(128,4*(rp+32)); 
  char q[300]; snprintf(q,300,"%s.out",av[2]); f=fopen(q,"wb"); for(int t=0;t<(int)h[3];t++){ go(h[0],h[2],1,rp,t,b,a,o); fwrite(o,4,rp,f); } fclose(f); puts("SIM done"); return 0; }
