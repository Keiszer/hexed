"""extract.py OUT [fault]: the engine's own GDN control code, copied from sc3session_impl.c. Fault 1 skips the drain after a refusal; 2 keeps the error but drains one transfer too few."""
import sys
f = open('candidate/engine/sc2/sc3_session_dsp/sc3session_impl.c').read(); o = ''
for sig in ('static int sc3_gdn_opt_share(struct sc3_ctx *c, const struct sc3_p3_job *j', 'static int sc3_gdn_opt_phase(struct sc3_ctx *c, uint32_t kind) {', 'static int sc3_gdn_run_one_token(struct sc3_ctx *c, const struct sc3_gdn_layer *gl,'):
    i = f.index(sig); o += f[i:f.index('\n}\n', i)+3]
a0 = f.index('static int sc3_tok_phase('); o += f[a0:f.index('\n}\n', a0)+3]; g = open('candidate/engine/sc2/sc3_session_dsp/sc3_gdn_tokens.inc').read(); o += g[g.index('/* n tokens through one GDN layer.'):g.index('/* M tokens of one layer')]
fault = sys.argv[2] if len(sys.argv) > 2 else '0'; a = 'return sc3_gdn_opt2_drain(r, c->nth);'
assert o.count(a) == 1
if fault != '0': o = o.replace(a, {'1': 'return 0;', '2': 'return sc3_gdn_opt2_drain(r, 11u);'}[fault]) # 32/11 = 2 of 4 transfers
open(sys.argv[1], 'w').write(o)
