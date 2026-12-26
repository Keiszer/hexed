/* transfers of sim-test/ppfa/few.c: junk until they have landed. The oldest of a ring lands when it is waited for, or after a few looks */
#include "sc3_quasar_kern.h"
int sim_landed(dma_ring *r); int sim_pop_few(dma_ring *r);
#define SC3_PXF_LANDED(r) sim_landed(r)
#define SC3_PXF_POP(r) sim_pop_few(r)
