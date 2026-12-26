/* after sc3_pp_gdn_layer.c: the convolution stands in its own phase only when IN did not do it (ctl_parts.h: odd batches do) */
static void sc3_ppl_conv(const struct sc3_ppl *o, uint32_t tid) { if (o->inl || !(o->M & 1u) == 0) BAD("convolution done twice"); own(3, tid); }
static void sc3_ppl_conv_end(const struct sc3_ppl *o, uint32_t tid) { if (!o->inl || !(o->M & 1u) || o->last != ((o->M + 511u) / 512u & 1u)) BAD("history stored without the convolution"); own(3, tid); }
