"""argv: out.c - the whole DSP library for the simulator: DMA becomes memcpy, a thread runs when it is created (so use 1 thread)."""
import re,sys
s=open('m2/m2_impl.c').read()
def body(sig,new):
    global s; i=s.index(sig); b=s.index('{',i); d=0; e=b
    while True:
        d+={'{':1,'}':-1}.get(s[e],0); e+=1
        if not d: break
    s=s[:b]+new+s[e:]
body('static inline bool gg_push(dma_ring *r','{ memcpy((void*)(uintptr_t)dst,(void*)(uintptr_t)src,size); r->desc[r->push_idx].done=1; r->push_idx=(r->push_idx+1)&r->idx_mask; return true; }')
body('static inline unsigned int gg_dmpoll','{ return 0; }')
s=re.sub(r'#include <(HAP_\w+|qurt\w*)\.h>\n','',s).replace('#include "m2_iface.h"','#include "sim_stubs.h"',1)
s+='''
int main(int ac,char**av){ FILE*f=fopen(av[1],"rb"); uint64_t h[5]; if(!f||fread(h,8,5,f)!=5) return 2; sim_buf=memalign(4096,h[1]+4096); if(!sim_buf||fread(sim_buf,1,h[1],f)!=h[1]) return 2; fclose(f);
 remote_handle64 q; uint64_t o[3]; int32_t st=0; m2_iface_open("",&q); m2_iface_test(q,(uint32_t)h[0],3,h[1],h[2],h[3],h[4],&o[0],&o[1],&o[2],&st); f=fopen(av[1],"wb"); uint64_t r[4]={o[0],o[1],o[2],(uint64_t)st}; fwrite(r,8,4,f); fwrite(sim_buf,1,h[1],f); fclose(f); return 0; }
'''
open(sys.argv[1],'w').write(s)
