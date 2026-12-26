"""extract.py OUT [fault]: the engine's own layer sequence, one and two tokens, copied from the engine."""
import sys
X = 'candidate/engine/sc2/sc3_session_dsp/'
f = open(X + 'sc3session_impl.c').read(); p = open(X + 'sc3_chain_two.inc').read(); tap = open(X + 'sc3_dflash2_tap.inc').read()
def take(s, sig):
    i = s.index(sig); return s[i:s.index('\n}\n', i) + 3]
F = {'position': ('cl->attn, pos, cx, y, aw)', 'cl->attn, pos + 1u, cx, y, aw)'), 'input': ('rx, x, inj, mw)) != 0) return rc;\n        SC3_CHAIN_LAP2(4)', '(const float *const[2]){ res[0], res[0] }, x, inj, mw)) != 0) return rc;\n        SC3_CHAIN_LAP2(4)'),
     'overlap': ('SC3_CHAIN_TOK_Y_OFF(hdr))) };', 'SC3_GDN_TOK_WS_OFF(hdr, 1) + 98560u)) };'), 'combine': ('left = 1u;', 'left = 0u;'), 'engram': ('(cl->flags & SC3_CHAIN_F_PLE)', '0'),
     'copy': ('            memcpy(x[0], x[1], 8192u);\n', ''), 'check': ('sc3_tok_finite(c, cx)', '0'), 'range': ('count, req->pos + 1u)', 'count, req->pos)')}
# since SC3_QWEN4_AHEAD the sequence stands in sc3_chain_blocks, with sc3_chain_run's name in builds without it
A = 'uint32_t first, uint32_t n, uint32_t pos, uint32_t *at) {\n'; b0 = 'static int sc3_chain_blocks(struct sc3_ctx *c, ' + A + '#else\nstatic int sc3_chain_run(struct sc3_ctx *c, ' + A + '#endif\n'; assert f.count(b0) == 1
f = f[f.index(b0):].replace(b0, 'static int sc3_chain_run(struct sc3_ctx *c, ' + A, 1)
# faults in what the drafter reads (DF2=1): (part, old, new)
G = {'tap-value': ('p', 'SC3_CHAIN_TAP(cl->flags) - 1u, pos + k', '4u, pos + k'), 'tap-pos': ('p', '- 1u, pos + k, x[k]', '- 1u, pos, x[k]'), 'tap-token': ('p', 'pos + k, x[k]', 'pos + k, x[0]'),
     'tap-one': ('f', 'SC3_CHAIN_TAP(cl->flags) - 1u, pos, x)', 'SC3_CHAIN_TAP(cl->flags) - 1u, pos, y)'), 'tap-ring': ('t', '(pos % 2048u)', '(pos & 1023u)'), 'tap-tail': ('t', 'M > 2048u ? M - 2048u : 0u', '0u'),
     'tap-flush': ('t', 'sc3_pp_to_hf(y, x); sc3_main_hvx_exit(c); sc3_lean_out(y, 4096u)', 'sc3_pp_to_hf(y, x); sc3_main_hvx_exit(c)')}
if len(sys.argv) > 2 and sys.argv[2] in G:
    w, a, b = G[sys.argv[2]]; s = {'p': p, 'f': f, 't': tap}[w]; assert s.count(a) == 1, sys.argv[2]; s = s.replace(a, b)
    if w == 'p': p = s
    elif w == 'f': f = s
    else: tap = s
elif len(sys.argv) > 2 and sys.argv[2]:
    a, b = F[sys.argv[2]]; assert p.count(a) == 1, sys.argv[2]; p = p.replace(a, b)
open(sys.argv[1], 'w').write(tap + take(f, 'static int sc3_chain_run(') + take(f, 'static int32_t sc3_chain_check(') + p)
