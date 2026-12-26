"""extract.py OUT [fault]: the engine's own output-layer control code (mix, score matrix, top score), one and two tokens, copied from the engine."""
import sys
X = 'candidate/engine/sc2/sc3_session_dsp/'
f = open(X + 'sc3session_impl.c').read(); g = open(X + 'sc3_gdn_tokens.inc').read(); o = ''
def take(s, sig):
    i = s.index(sig); return s[i:s.index('\n}\n', i) + 3]
for sig in ('static int sc3_hc_share(', 'static int sc3_hc_phase(', 'static int sc3_hc_mix(', 'static int sc3_tok_phase('):
    o += take(f, sig)
o += '#ifdef SC3_ALL_FORMATS\n' + take(f, 'static int sess_gemv_qk_add(')
o += 'static int sess_gemv_qk(struct sc3_ctx *c, const struct sc3_desc *d, const float *x, float *out, int reuse_act, struct sc3_qk_top *top) { return sess_gemv_qk_add(c, d, x, NULL, out, reuse_act, 0, top); }\n'
o += take(g, 'static int sess_gemv_qk2(')
for sig in ('static int sc3_hc_mix_pair(', 'static int sc3_head_run(', 'static int sc3_head_run_pair('):
    o += take(f, sig)
fault = sys.argv[2] if len(sys.argv) > 2 else ''
if fault:
    a, b = {'input': ('x[0], x[1], lg[0], lg[1]', 'x[0], x[0], lg[0], lg[1]'), 'top': ('token[i] = top[i][b].row;', 'token[i] = top[0][b].row;')}[fault]
    assert o.count(a) == 1; o = o.replace(a, b)
open(sys.argv[1], 'w').write(o)
