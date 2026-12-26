/* CPU stand-in for the DSP side: decodes the packed strips of the IQ modes from the layout text and multiplies in double.
   Lets host_main's own accuracy check judge the host packing without a DSP. MOCK_BUG=1 flips one weight bit. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <unistd.h>
#include <pthread.h>
#include "remote.h"
#include "rpcmem.h"
#include "AEEStdDef.h"
#include "m2_iface.h"
static void *B;
void rpcmem_init(void){} void rpcmem_deinit(void){}
void *rpcmem_alloc2(int h, uint32_t f, size_t n){ (void)h;(void)f; return B = aligned_alloc(4096,(n+4095)&~(size_t)4095); }
void *rpcmem_alloc(int h, uint32_t f, int n){ return rpcmem_alloc2(h,f,(size_t)n); }
void rpcmem_free(void *p){ free(p); } int rpcmem_to_fd(void *p){ (void)p; return 3; }
int remote_session_control(uint32_t r, void *d, uint32_t n){ (void)r;(void)d;(void)n; return 0; }
int fastrpc_mmap(int d,int fd,void*a,int o,size_t l,enum fastrpc_map_flags f){ (void)d;(void)fd;(void)a;(void)o;(void)l;(void)f; return 0; }
int fastrpc_munmap(int d,int fd,void*a,size_t l){ (void)d;(void)fd;(void)a;(void)l; return 0; }
int m2_iface_open(const char*u, remote_handle64*h){ (void)u; *h=1; return 0; } int m2_iface_close(remote_handle64 h){ (void)h; return 0; }
static double h2d(uint16_t h){ int e=(h>>10)&31,m=h&1023; double v=e?ldexp(1024+m,e-25):ldexp(m,-24); return h&0x8000?-v:v; }
typedef struct { int mode; uint32_t R,K,nth,t; const uint8_t *w,*a; float *y; } job;
static void *work(void *pv){ job *g=pv; uint32_t nkt=g->K/32, rp=g->R/g->nth, nt=(rp+31)/32; int m=g->mode, q3=m==649||m==725, b3=m>=720&&m<=724, single=m==717||m==722||m==723;
  uint64_t tb=b3?424:(q3?536:552), ab=m==725?1152:1024, wb=b3?384:512;
  static const int V2[6]={-43,-25,-8,8,25,43}, V1[6]={-9,-7,-1,1,7,9}; const int *V=m==723||m==724?V1:V2;
  for(uint32_t r0=0;r0<rp;r0++){ uint32_t ti=r0/32,j=r0%32; const uint8_t *s=g->w+((uint64_t)g->t*nt+ti)*nkt*tb; double y=0;
    for(uint32_t kt=0;kt<nkt;kt++){ const uint8_t *w=s+kt*wb; const int8_t *a=(const int8_t*)g->a+kt*ab; int lo=0,hi=0;
      for(int jj=0;jj<4;jj++){ int L=4*j+jj; uint8_t o[8];
        if(b3){ uint8_t A=w[L],Bb=w[128+L],C=w[256+L]; o[0]=A&7;o[1]=(A>>3)&7;o[2]=Bb&7;o[3]=(Bb>>3)&7;o[4]=C&7;o[5]=(C>>3)&7;o[6]=(A>>6)|((Bb>>6)&1)<<2;o[7]=(Bb>>7)|(C>>6)<<1; }
        else for(int i=0;i<4;i++){ o[2*i]=w[128*i+L]&15; o[2*i+1]=w[128*i+L]>>4; }
        for(int q=0;q<8;q++){ int c=o[q], v=m==725?2*c-15:(m==649?((c&8)?-(2*(c&7)+1):2*c+1):V[c]); if(q&1) hi+=v*a[128*q+L]; else lo+=v*a[128*q+L]; } }
      int hp=j<16?2*j:2*(j-16)+1; uint16_t d; int sc;
      if(q3){ const uint8_t *q=s+(uint64_t)nkt*512+(kt/8)*192; memcpy(&d,q+2*hp,2); sc=q[64+((kt%8)/2)*32+j]; sc=(kt&1)?sc>>4:sc&15; y+=h2d(d)*(2*sc+1)*(lo+hi); }
      else { const uint8_t *q=s+nkt*wb; sc=q[kt*32+j]; memcpy(&d,q+nkt*32+(kt/8)*64+2*hp,2); double e=h2d(d)/8; y+=single?e*(2*(sc&15)+1)*(lo+hi):e*((2*(sc&15)+1)*(double)lo+(2*(sc>>4)+1)*(double)hi); }
      if(m==725){ int32_t as,x=0; memcpy(&as,a+1024+4*j,4); for(int q=0;q<8;q++) for(int jj=0;jj<4;jj++) x+=a[128*q+4*j+jj]; if(as!=x){ y=NAN; } } }
    g->y[g->t*rp+r0]=(float)y; } return NULL; }
int m2_iface_test(remote_handle64 h, uint32 mode, uint32 fd, uint64 size, uint64 R, uint64 K, uint64 arg2, uint64*o0, uint64*o1, uint64*o2, int32*stage){ (void)h;(void)fd;(void)size;
  uint32_t nth=(arg2>>16)&0xFF; int m=mode; uint64_t tb=(m>=720&&m<=724)?424:((m==649||m==725)?536:552), blob=(uint64_t)nth*((R/nth+31)/32)*(K/32)*tb, act=(K/32)*(m==725?1152:1024), oo=(blob+act+7)&~7ull;
  if(getenv("DUMP")){ FILE*o=fopen(getenv("DUMP"),"wb"); fwrite(B,1,size,o); fclose(o); return 1; }
  if(m>=740&&m<=756){ /* run the library's own kernels in the simulator on the packed buffer */
    static const uint16_t T[17]={456,336,280,312,424,424,408,280,536,408,408,472,720,1088,640,768,840}, X[17]={1152,1152,1088,1408,1024,1024,1024,1024,1024,1024,1024,1024,1088,1024,1152,1152,1024}; tb=T[m-740]; blob=(uint64_t)nth*((R/nth+31)/32)*(K/32)*tb; act=(K/32)*X[m-740]; oo=(blob+act+7)&~7ull;
    uint8_t *q=B; if(oo+R*4+16>size) return 77; if(getenv("MOCK_BUG")) q[atoi(getenv("MOCK_BUG"))]^=1;
    char f[256],c[900]; snprintf(f,256,"%s/blob-%d",getenv("SIMDIR"),(int)getpid()); FILE*o=fopen(f,"wb"); uint32_t h6[6]={m,R,K,nth,blob,act}; fwrite(h6,4,6,o); fwrite(q,1,blob+act,o); fclose(o);
    snprintf(c,900,"$B/hexagon-sim --mv81 --simulated_returnval $PKELF -- f %s > %s.log 2>&1",f,f); int rc=system(c); strcat(f,".out"); o=fopen(f,"rb"); if(rc||!o||fread(q+oo,4,R,o)!=R) return 78; fclose(o); *o0=*o1=1000; *o2=(uint64)nth<<8; *stage=6; return 0; }
  if(getenv("DUMP")){ FILE*o=fopen(getenv("DUMP"),"wb"); fwrite(B,1,size,o); fclose(o); }
  uint8_t *p=B; if(getenv("MOCK_BUG")) p[4*((blob/tb)/2%32)]^=1;
  pthread_t th[8]; job g[8]; for(uint32_t t=0;t<nth;t++){ g[t]=(job){m,R,K,nth,t,p,p+blob,(float*)(p+oo)}; pthread_create(&th[t],0,work,&g[t]); } for(uint32_t t=0;t<nth;t++) pthread_join(th[t],0);
  *o0=*o1=1000; *o2=(uint64)nth<<8; *stage=6; return 0; }
