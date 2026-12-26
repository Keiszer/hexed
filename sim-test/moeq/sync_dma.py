"""sync_dma.py SRC_DIR OUT_DIR: gemv_kernels.[ch] whose DMA is performed by the test (sim_push, sim_pop), not by the simulator."""
import sys
h=open(sys.argv[1]+'/gemv_kernels.h').read()
def body(name,new,one=False):
    global h
    i=h.index('static inline '+name); j=h.index('\n',i)+1 if one else h.index('\n}\n',i)+3
    h=h[:i]+new+h[j:]
body('unsigned int gg_dmpoll(','unsigned int sim_dmpoll(void);\n#define gg_dmpoll sim_dmpoll\n',True)
body('bool gg_push(','bool sim_push(dma_ring *r, dma_addr_t dst, dma_addr_t src, size_t size);\n#define gg_push sim_push\n')
body('int gg_pop_timeout(','int sim_pop(dma_ring *r, uint64_t us);\n#define gg_pop_timeout sim_pop\n')
open(sys.argv[2]+'/gemv_kernels.h','w').write(h); open(sys.argv[2]+'/gemv_kernels.c','w').write(open(sys.argv[1]+'/gemv_kernels.c').read())
