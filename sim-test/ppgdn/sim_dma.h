/* for run.sh: transfers of the state step in the simulator. One first delivers junk, and the data only after a few looks at it; a store reads its buffer then. */
#include "sc3_quasar_kern.h"
bool sim_push2d(dma_ring *r, dma_addr_t d, dma_addr_t s, size_t row, size_t ss, size_t ds, size_t n); int sim_landed(dma_ring *r, uint32_t k); int sim_pop(dma_ring *r, uint64_t us); void sim_dmpoll(void);
#include <hexagon_sim_timer.h>
extern unsigned long long few_cyc; /* what few_head takes */
#define SC3_PPG_LANDED sim_landed
