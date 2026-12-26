"""extract.py OUT [fault]: the engine's own layer sequence, one and two tokens, copied from the engine."""
import sys
X = 'candidate/engine/sc2/sc3_session_dsp/'
f = open(X + 'sc3session_impl.c').read(); p = open(X + 'sc3_chain_two.inc').read()
def take(s, sig):
    i = s.index(sig); return s[i:s.index('\n}\n', i) + 3]
F = {'position': ('cl->attn, pos, cx, y, aw)', 'cl->attn, pos + 1u, cx, y, aw)'), 'input': ('rx, x, inj, mw)) != 0) return rc;\n        SC3_CHAIN_LAP2(4)', '(const float *const[2]){ res[0], res[0] }, x, inj, mw)) != 0) return rc;\n        SC3_CHAIN_LAP2(4)'),
     'overlap': ('SC3_CHAIN_TOK_Y_OFF(hdr))) };', 'SC3_GDN_TOK_WS_OFF(hdr, 1) + 98560u)) };'), 'combine': ('left = 1u;', 'left = 0u;'), 'engram': ('(cl->flags & SC3_CHAIN_F_PLE)', '0'),
     'copy': ('            memcpy(x[0], x[1], 8192u);\n', ''), 'check': ('sc3_tok_finite(c, cx)', '0'), 'range': ('count, req->pos + 1u)', 'count, req->pos)')}
if len(sys.argv) > 2 and sys.argv[2]:
    a, b = F[sys.argv[2]]; assert p.count(a) == 1, sys.argv[2]; p = p.replace(a, b)
open(sys.argv[1], 'w').write(take(f, 'static int sc3_chain_run(') + take(f, 'static int32_t sc3_chain_check(') + p)
