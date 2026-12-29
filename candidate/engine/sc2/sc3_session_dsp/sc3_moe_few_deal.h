#ifndef SC3_MOE_FEW_DEAL_H
#define SC3_MOE_FEW_DEAL_H
/* The experts of a check on five or six threads (SC3_TWINS). With eight equal shares some threads carry two, 2/8 of the arithmetic instead of 1/5, and the others wait. So the eighths of all experts are dealt out like
 * cards: piece j is part j % 8 of expert j / 8, and it goes to thread j % threads. Every share finds its own pieces by counting, without a list; a thread's two shares take turns. The threads with one share get one piece
 * more at the start, because each share has a part of the shared expert to itself. Every row is still summed in the same order: the bits stay. Without the host's threads (nt 0): part tid of every expert, as before.
 * Test: sim-test/moefew/deal.c */
#include <stdint.h>
struct sc3_few_deal { uint8_t nt, ns, ord[8], load[8], rank[8]; }; /* threads; those with one share; by share: its thread's place in the round, the thread's shares, which of them */
static inline void few_deal_set(struct sc3_few_deal *d, const uint8_t *thread) {
    uint8_t load[8] = { 0 }, seen[8] = { 0 }, at[8]; uint32_t nt = 0, ns = 0, k; *d = (struct sc3_few_deal){ 0 }; if (!thread) return;
    for (uint32_t s = 0; s < 8u; s++) { if (thread[s] >= 8u) return; load[thread[s]]++; if (thread[s] >= nt) nt = thread[s] + 1u; }
    for (uint32_t t = 0; t < nt; t++) { if (!load[t] || load[t] > 2u) return; ns += load[t] == 1u; }
    if (nt == 8u) return;
    k = 0; for (uint32_t two = 1; two <= 2u; two++) for (uint32_t t = 0; t < nt; t++) if (load[t] == two) at[t] = (uint8_t)k++;
    for (uint32_t s = 0; s < 8u; s++) { const uint32_t t = thread[s]; d->ord[s] = at[t]; d->load[s] = load[t]; d->rank[s] = seen[t]++; }
    d->ns = (uint8_t)ns; d->nt = (uint8_t)nt;
}
/* piece k of share s */
static inline uint32_t few_piece(const struct sc3_few_deal *d, uint32_t s, uint32_t k) {
    if (!d->nt) return 8u * k + s;
    if (d->load[s] == 1u) return k ? (uint32_t)d->ns + d->ord[s] + (k - 1u) * d->nt : d->ord[s];
    return (uint32_t)d->ns + d->ord[s] + (2u * k + d->rank[s]) * d->nt;
}
/* how many of n pieces share s has */
static inline uint32_t few_pieces(const struct sc3_few_deal *d, uint32_t s, uint32_t n) {
    if (!d->nt) return n / 8u;
    const uint32_t one = d->load[s] == 1u, step = one ? d->nt : 2u * d->nt, from = few_piece(d, s, one);
    return (one && n > d->ord[s]) + (n > from ? (n - from + step - 1u) / step : 0u);
}
#endif
