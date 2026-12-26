"""extract.py OUT [fault]: the engine's own engram control code, one and two tokens, copied from the engine."""
import sys
X = 'candidate/engine/sc2/sc3_session_dsp/'
f = open(X + 'sc3session_impl.c').read(); g = open(X + 'sc3_gdn_tokens.inc').read()
def take(s, sig):
    i = s.index(sig); return s[i:s.index('\n}\n', i) + 3]
o = take(f, 'static int sc3_tok_phase(') + take(g, 'static int sess_gemv_tokens(') + take(f, 'static int sc3_ple_run(')
p = take(f, 'static int sc3_ple_run_pair(')
F = {'slot': ('(*seen + i) % 9u', '*seen % 9u'), 'count': ('*seen += 2u', '*seen += 1u'), 'input': ('p->value_desc, 2u, emb, val', 'p->value_desc, 2u, (const float *[2]){ emb[0], emb[0] }, val'), 'check': ('if (c->ple2.rc[i]) return c->ple2.rc[i];', 'if (i < 4 && c->ple2.rc[i]) return c->ple2.rc[i];')}
if len(sys.argv) > 2 and sys.argv[2]:
    a, b = F[sys.argv[2]]; assert p.count(a) == 1; p = p.replace(a, b)
open(sys.argv[1], 'w').write(o + p)
