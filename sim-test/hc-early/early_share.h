/* All eight threads, part after part, forwards and backwards in turn: the meeting points are the loops. host.c tests the real ones. */
static int flip;
static int sc3_hc_early_share(struct sc3_ctx *c, dma_ring *r7, uint32_t tid7) {
  struct sc3_hc_job *j = &c->hc_job; int rc = 0, e;
  for (int p = 0; p < 3 && !rc; p++) { flip ^= 1; for (int i = 0; i < 8; i++) { const uint32_t tid = flip ? i : 7 - i; dma_ring *r = R[tid]; EARLY_AT
      e = p == 0 ? sc3_hc_early_down(j, r, down, up, tid) : p == 1 ? sc3_hc_early_up(j, r, up, tid) : (sc3_hc_early_sum(j, tid), 0); if (e) rc = e; } }
  if (rc) for (int t = 0; t < 8; t++) { dma_ring *r = R[t]; EARLY_DRAIN }
  return rc; }
