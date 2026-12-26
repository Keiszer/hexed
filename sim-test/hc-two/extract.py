"""extract.py OUT: the engine's own hyper-connection control code, copied from sc3session_impl.c."""
import sys
f = open('candidate/engine/sc2/sc3_session_dsp/sc3session_impl.c').read(); o = ''
def take(sig):
    i = f.index(sig); return f[i:f.index('\n}\n', i) + 3]
a = f.index('static int sc3_tok_share('); b = f.index('    if (kind == 34u) {', a)
o += take('static int sc3_hc_share(')
o += 'static int sc3_tok_share(struct sc3_ctx *c, uint32_t kind, dma_ring *r, uint32_t tid) {\n' + f[b:f.index('\n    }\n', b) + 7] + '    return -99;\n}\n'
for sig in ('static int sc3_hc_phase(', 'static int sc3_hc_mix(', 'static int sc3_tok_phase(', 'static int sc3_hc_mix_pair('):
    o += take(sig)
open(sys.argv[1], 'w').write(o)
