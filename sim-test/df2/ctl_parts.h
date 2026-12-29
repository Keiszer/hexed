/* for ctl.c: names that the control code needs before it */
static void sent(struct sc3_df2 *o, uint32_t tid, uint32_t tag);
#define soft_pair(o, kh, q) ((void)0)
#define sc3_qk_act_bytes(m, K) 4096u
#define sc3_qk_tile_bytes(m) 720u
void df2_pair(uint8_t *out, const uint8_t *act, uint8_t *const *w, uint32_t loops, uint32_t range, const uint8_t *bank, uint32_t four);
static void hmx_mul(uint8_t *a, uint8_t *b, uint8_t *c, uint8_t *d, uint32_t e, uint32_t f, uint32_t g) {}
INL const uint8_t *sec(const struct sc3_df2 *o, uint32_t s) { return o->vtcm + O_PAR + (s & 1u) * SC3_DF2_PAR_B; }
