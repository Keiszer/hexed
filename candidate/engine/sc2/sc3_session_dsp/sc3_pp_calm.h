#ifndef SC3_PP_CALM_H
#define SC3_PP_CALM_H
/* For the loops of sc3_pp_session.inc and sc3_pp_ie.inc; their includer has SC3_PP_STALL, SC3_YIELD and the timer */
#ifdef SC3_PP_SMALL
#include "sc3_pp_small.h"
#endif
#ifndef SC3_NO_TICKS /* the indexer's tests build sc3_pp_ie.inc without the session */
#define SC3_NO_TICKS 0
#endif
/* Right behind the step of a thread's loop, whose result is rc: with SC3_FEW_CALM the rest of the round, which reads the timer, is left out. last: when the wait began. The builds with times by part read it always */
#if defined SC3_PP_SMALL_SWITCH && !defined SC3_PP_PROF
#define SC3_CALM_ON const int calm = FEW_ASKED(SC3_FEW_CALM) != 0u; uint32_t still = 0u
#define SC3_CALM(rc, last, fail) if (calm) { \
        if ((rc) == 1) { still = 0u; continue; } \
        if ((rc) != 0) break; \
        if (++still == 1u) (last) = HAP_perf_get_qtimer_count(); else if (still % 1024u == 0u && HAP_perf_get_qtimer_count() - (last) > SC3_PP_STALL) { fail; } \
        SC3_YIELD(); asm volatile("pause(#64)"); continue; }
#else
#define SC3_CALM_ON ((void)0)
#define SC3_CALM(rc, last, fail) ((void)0)
#endif
#endif
