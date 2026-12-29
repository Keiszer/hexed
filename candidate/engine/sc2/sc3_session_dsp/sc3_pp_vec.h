#ifndef SC3_PP_VEC_H
#define SC3_PP_VEC_H
/* Vector shares of the batch steps (kinds 48 to 52); one more share only drives the matrix unit. Seven with eight vector units. With SC3_PP_FIVE five, for NPUs with six (v79): seven shares and the matrix unit's on six
 * threads give two threads two shares each, and wherever the shares are fixed the others wait for them: 2/7 of a step's work after each other instead of 1/5. The results are the same.
 * Threads and shares: sc3_twin.inc pairs shares 2 and 4, 3 and 5 on six threads, so 0, 1, 6, 2, 3 are on a thread each, 7 is the session's own, which drives the matrix unit; 4 and 5 have nothing to do.
 * With SC3_PP_SMALL, too, the number changes between requests: the steps for a few tokens (up to 8, to check a draft) are cut for seven, larger batches and the steps of any model have five. sc3_pp_vec_now is set by the
 * session's thread before a request's first step, while no other thread is at work. MOST and LEAST are for sizes: room for every share, and for the largest part of the work a share can get. */
#ifdef SC3_PP_FIVE
#define SC3_PP_NONE 255u
#define SC3_PP_VEC_LEAST 5u
#ifdef SC3_PP_SMALL
extern unsigned sc3_pp_vec_now __attribute__((visibility("hidden"))); /* 5 or 7; sc3session_impl.c */
#define SC3_PP_VEC sc3_pp_vec_now
#define SC3_PP_VEC_MOST 7u
#define SC3_PP_VEC_SET(few) (sc3_pp_vec_now = (few) ? SC3_PP_VEC_MOST : SC3_PP_VEC_LEAST)
#else
#define SC3_PP_VEC 5u
#define SC3_PP_VEC_MOST 5u
#endif
static inline unsigned sc3_pp_tid(unsigned worker) { static const unsigned char to[8] = { 0, 1, 3, 4, SC3_PP_NONE, SC3_PP_NONE, 2, SC3_PP_VEC_LEAST }; return SC3_PP_VEC == 7u ? worker : to[worker & 7u]; }
#else
#define SC3_PP_VEC 7u
#define SC3_PP_VEC_MOST 7u
#define SC3_PP_VEC_LEAST 7u
#endif
#ifndef SC3_PP_VEC_SET
#define SC3_PP_VEC_SET(few) ((void)0)
#endif
#endif
