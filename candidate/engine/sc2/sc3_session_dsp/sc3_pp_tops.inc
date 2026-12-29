/* SC3_FEW_TOPS: the largest weight of every output (32 a strip) of the GDN layers' input matrices in format 752, 48 KB a layer. Without it every tile's numbers are gone through twice, once to find it.
 * The first check that asks for the bit unpacks as before and writes down what it finds; a layer's numbers count once the whole layer has come through, whichever thread had which strip. They belong to the
 * weights that were mapped then: c->arena_gen counts what is mapped and unmapped, and the matrix's address is compared, too. Included by sc3session_impl.c; sim-test/ppfew/run.sh, TOPS=1 */
#define SC3_TOPS_B (384u * 128u)
/* where layer's numbers are or shall go, have: 1 if they count. NULL: not for this format, or no memory */
static uint8_t *sc3_tops_of(struct sc3_ctx *c, uint32_t layer, uint32_t mode, uint64_t w, uint32_t *have) {
    __typeof__(&c->tops[0]) t; *have = 0u; if (mode != 752u || layer >= sizeof c->tops / sizeof c->tops[0]) return NULL;
    t = &c->tops[layer]; if (!t->at) { if (c->tops_none) return NULL; if (!(t->at = memalign(128, SC3_TOPS_B))) { c->tops_none = 1u; return NULL; } t->ok = 0u; }
    if (t->ok && (t->w != w || t->gen != c->arena_gen)) t->ok = 0u;
    *have = t->ok; return t->at;
}
/* after the layer: whole: every strip came through the way that uses or writes them */
static void sc3_tops_done(struct sc3_ctx *c, uint32_t layer, uint64_t w, uint32_t have, uint32_t whole) {
    __typeof__(&c->tops[0]) t = &c->tops[layer]; if (!whole) { if (!have) t->ok = 0u; return; }
    if (have) c->tops_used++; else { t->w = w; t->gen = c->arena_gen; t->ok = 1u; }
}
