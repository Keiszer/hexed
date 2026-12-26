#ifndef SC3_TWIN_H
#define SC3_TWIN_H
/* Eight shares of work on fewer threads (SC3_TWINS), for NPUs with six vector units (Snapdragon 8 Elite). The steps cut their work into eight fixed shares: 64 rows of an expert, 256 of
 * the hidden values, two heads. Those stay, and so do the memory maps and every result. Where vector units are missing, two shares live on one thread, each with a stack of its own, and
 * SC3_YIELD() changes over: it stands in every loop in which a share waits for another one or for a transfer. A share that is alone on its thread, and any other thread, just goes on.
 * HVX registers need no saving: all of them belong to the caller in Hexagon's calling convention. A thread has one DMA engine, so the queues of its two shares have a common tail. */
#ifdef SC3_TWINS
void sc3_share_yield(void);
#define SC3_YIELD() sc3_share_yield()
#define GG_TAIL(r) (*(r)->at)
#else
#define SC3_YIELD() ((void)0)
#define GG_TAIL(r) ((r)->tail)
#endif
#endif
