/* Stand-in for the DSP: every call runs the whole library in the simulator (LIBELF, SIMDIR). Use 1 thread. MOCK_BUG=byte flips a bit first. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <unistd.h>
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
int m2_iface_test(remote_handle64 h, uint32 mode, uint32 fd, uint64 size, uint64 a0, uint64 a1, uint64 a2, uint64*o0, uint64*o1, uint64*o2, int32*stage){ (void)h;(void)fd;
  char f[300],c[900]; snprintf(f,300,"%s/call-%d",getenv("SIMDIR"),(int)getpid()); if(getenv("MOCK_W0") && mode==760) { uint64_t w=((uint64_t*)B)[2]+5; if(w>=size) abort(); ((uint8_t*)B)[w]^=1; fprintf(stderr,"mock: flipped weight byte %llu of %llu\n",(unsigned long long)w,(unsigned long long)size); }
  if(getenv("MOCK_BUG") && strtoull(getenv("MOCK_BUG"),0,0)>=size) { fprintf(stderr,"mock: fault is outside the buffer\n"); abort(); }
  if(getenv("MOCK_BUG")) ((uint8_t*)B)[strtoull(getenv("MOCK_BUG"),0,0)]^=1; FILE*o=fopen(f,"wb"); uint64_t H[5]={mode,size,a0,a1,a2}; fwrite(H,8,5,o); fwrite(B,1,size,o); fclose(o);
  snprintf(c,900,"$B/hexagon-sim --mv81 --simulated_returnval $LIBELF -- %s > %s.log 2>&1",f,f); int rc=system(c); uint64_t r[4]; o=fopen(f,"rb"); if(rc||!o||fread(r,8,4,o)!=4||fread(B,1,size,o)!=size){ fprintf(stderr,"mock: simulator rc=%d\n",rc); return 78; } fclose(o); unlink(f); *o0=r[0];*o1=r[1];*o2=r[2];*stage=(int32)r[3]; return 0; }
