/* the scalar planning under another name, for sets_main.c */
#define PLAN_OLD 1
#include "sc3_pp_fa.c"
void scalar_plan(const struct sc3_ppa *o, uint32_t k) { plan_blocks(o, k); }
