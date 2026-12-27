/* for few.sh: has the oldest transfer of a ring landed? Only after a few looks */
#include "sc3_quasar_kern.h"
int sim_landed(dma_ring *r);
#define SC3_PPH_LANDED(r) sim_landed(r)
