/* for run.sh: a transfer has landed when the test says so */
struct dma_ring_s; int sim_landed(struct dma_ring_s *r);
void vec_in(void); void vec_out(unsigned t, unsigned k); /* counters */
