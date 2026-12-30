#ifndef SC3_STEPS_AHEAD_H
#define SC3_STEPS_AHEAD_H
/* Weights loaded ahead, for one token of a model that is a list of steps (SC3_STEPS_AHEAD, sc3_steps.h). Between two matrices the memory used to rest: the last strips are multiplied, the threads meet, a
 * step's norms are worked on, and only then the next matrix asks for its first weights. With this the first matrices of the next step are asked for during the norms between the two, above their rows. The same
 * results, only the time of the transfers changes. NemoChonk, X2, 2026-12-29: the choice of experts 0.27 ms a token less, attention 0.03, the norms 0.06 more, the NPU's whole token 0.16 less.
 * Tried and taken out the same day: the output matrix of DeltaProduct during its state step. It was 0.23 ms faster and the state step and its gate 0.34 slower: the memory is busy there.
 * One job at a time is planned ahead (nx). sc3_steps_mats takes it over if it is asked for these very matrices; otherwise, and after an error, every thread empties its queue. Batches never plan one.
 * In the threads: sc3_mats_ahead (sc3_moe_any.h). */
#if defined SC3_STEPS && defined SC3_STEPS_AHEAD
#ifdef SC3_PP_FIVE
#error SC3_STEPS_AHEAD: a thread has to have the same number in all jobs
#endif
#include "sc3_moe_any.h"
#define SC3_STEPS_EARLY_AT 0x40000u /* the norms' rows lie below */
struct sc3_step;
struct sc3_steps_early { struct sc3_mats m; uint32_t on, n, desc[SC3_MATS]; const float *low; /* its floats, in ordinary memory */ };
#define SC3_STEPS_EARLY_CTX   struct sc3_steps_early nx;
#define SC3_STEPS_EARLY_SHARE if (kind == 59u && c->nx.on) sc3_mats_ahead(&c->nx.m, r, tid);
#define SC3_STEPS_EARLY(what) what
#else
#define SC3_STEPS_EARLY_CTX
#define SC3_STEPS_EARLY_SHARE
#define SC3_STEPS_EARLY(what)
#endif
#endif
