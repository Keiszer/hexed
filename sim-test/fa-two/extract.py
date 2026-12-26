"""extract.py OUT [fault]: the engine's own attention and indexer control code, one and two tokens, copied from the engine."""
import sys
X = 'candidate/engine/sc2/sc3_session_dsp/'
f = open(X + 'sc3session_impl.c').read(); g = open(X + 'sc3_gdn_tokens.inc').read(); p = open(X + 'sc3_fa_tokens.inc').read()
def take(s, sig):
    i = s.index(sig); return s[i:s.index('\n}\n', i) + 3]
o = '#ifndef CHEAP\n#ifdef SC3_ALL_FORMATS\n' + take(f, 'static int sess_gemv_qk_add(')
o += 'static int sess_gemv_qk(struct sc3_ctx *c, const struct sc3_desc *d, const float *x, float *out, int reuse_act, struct sc3_qk_top *top) { return sess_gemv_qk_add(c, d, x, NULL, out, reuse_act, 0, top); }\n#endif\n'
o += 'static int sess_gemv(struct sc3_ctx *c, uint32_t i, const float *x, const float *resid, float *out, uint32_t *asc, int alone, int reuse) { *asc = 0; return sess_gemv_qk(c, &c->hdr->desc[i], x, out, reuse, NULL); }\n'
o += take(f, 'static int sc3_tok_phase(') + '#ifndef CHEAP\n' + take(g, 'static int sess_gemv_qk2(') + '#endif\n' + take(g, 'static int sess_gemv_tokens(')
o += take(f, 'static int sc3_qsa_pool_phase(') + take(f, 'static int sc3_qsa_decode_step_pool(') + take(f, 'static int sc3_fa_run_token(') + take(f, 'static int sc3_qsa_run_token(')
fault = sys.argv[2] if len(sys.argv) > 2 else ''
F = {'sees': ('.n = { pos + 1u, pos + 2u }', '.n = { pos + 2u, pos + 2u }'), 'key': ('fl->wk_desc, 2u, x, k', 'fl->wk_desc, 2u, (const float *[2]){ x[0], x[0] }, k'), 'rope': ('(size_t)(pos + i) * 64u', '(size_t)pos * 64u'),
     'list': ('{ f->sel[0] = c->fa_sel0; f->n[0] = c->fa_sel0_n; }', '{ f->sel[0] = (const uint32_t *)(cb + ql->sel_off); f->n[0] = c->fa_sel0_n; }')}
if fault:
    a, b = F[fault]; assert p.count(a) == 1; p = p.replace(a, b)
open(sys.argv[1], 'w').write(o + p)
