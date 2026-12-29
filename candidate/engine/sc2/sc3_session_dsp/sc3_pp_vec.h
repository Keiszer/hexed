#ifndef SC3_PP_VEC_H
#define SC3_PP_VEC_H
/* Vector shares of the batch steps (kinds 48 to 52); one more share only drives the matrix unit. Seven with eight vector units. With SC3_PP_FIVE five, for NPUs with six (v79): seven shares and the matrix unit's on six
 * threads give two threads two shares each, and wherever the shares are fixed the others wait for them: 2/7 of a step's work after each other instead of 1/5. The results are the same.
 * Threads and shares: sc3_twin.inc pairs shares 2 and 4, 3 and 5 on six threads, so 0, 1, 6, 2, 3 are on a thread each, 7 is the session's own, which drives the matrix unit; 4 and 5 have nothing to do. */
#ifdef SC3_PP_FIVE
#ifdef SC3_PP_SMALL
#error "SC3_PP_FIVE: the steps for a few tokens (SC3_PP_SMALL) have seven vector shares"
#endif
#define SC3_PP_VEC 5u
#define SC3_PP_NONE 255u
static inline unsigned sc3_pp_tid(unsigned worker) { static const unsigned char to[8] = { 0, 1, 3, 4, SC3_PP_NONE, SC3_PP_NONE, 2, SC3_PP_VEC }; return to[worker & 7u]; }
#else
#define SC3_PP_VEC 7u
#endif
#endif
