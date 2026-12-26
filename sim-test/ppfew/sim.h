/* transfers of sim-test/ppfew: junk until they have landed. One lands when it is waited for, or a few rounds of dmpoll after it is the oldest of its ring */
#include "sc3_quasar_kern.h"
int sim_landed(dma_ring *r); int sim_pop_few(dma_ring *r);
#define SC3_PXF_LANDED(r) sim_landed(r)
#define SC3_PXF_POP(r) sim_pop_few(r)
