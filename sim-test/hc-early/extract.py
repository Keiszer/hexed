"""extract.py OUT DIR [fault]: the engine's own mix control code, and copies of its kernels in DIR. Faults: 1 up strips over the down strips, 2 one vector missing from a thread's sum,
3 the combine takes another stream's weight, 4 the combine reads the wrong half of the block output, 5 no emptying after an error, 6 a stream's scale replaced by another's, 7 the weights of one tile column multiplied by the wrong input word, 9 the last 32 gammas of a thread not loaded, 10 the last thread's up strips over the shared values, 8 one row scale of the down matrix off by one. With SC3_QWEN4_AHEAD: 16 one chunk not waited for, 15 the next strips queued when only one thread has read its chunks, 14 queued over chunks not yet read, 13 the chunks after the eight more read from the wrong place, 11 the early chunks read one column too far, 12 the early chunks loaded twice."""
import sys
X = 'candidate/engine/sc2/sc3_session_dsp/'; f = open(X + 'sc3session_impl.c').read(); p = open(X + 'sc3_hc_early.inc').read(); k = open(X + 'sc3_qwen4_hc_early.inc').read()
def func(s, a): i = s.index(a); return s[i:s.index('\n}\n', i) + 3]
sh = func(p, 'static int sc3_hc_early_share('); at = sh[sh.index('    uint8_t *down ='):]; at = at[:at.index('\n')]
drain = sh[sh.index('    else while'):]; drain = drain[4 + 5:drain.index(' return -41;')] + ' rc = -41;'
n = int(sys.argv[3]) if len(sys.argv) > 3 else 0
def plant(s, a, b): assert s.count(a) == 1, (a, s.count(a)); return s.replace(a, b)
if n == 1: at = plant(at, 'c->vtcm_base + SC3_HC_NT * SC3_HC_VTCM_T + tid * SC3_HC_EARLY_UP_T', 'c->vtcm_base + tid * SC3_HC_VTCM_T')
if n == 2: k = plant(k, 'i < 8u * tid + 8u;', 'i < 8u * tid + 7u;')
if n == 3: k = plant(k, 'j->inj[tid / 2u]', 'j->inj[tid & 3u]')
if n == 4: k = plant(k, '*b = (const HVX_Vector *)(j->y + (tid & 1u) * 1024u)', '*b = (const HVX_Vector *)j->y')
if n == 5: drain = ';'
if n == 6: k = plant(k, '    if (rc) return rc;', '    if (rc) return rc; own.scale[1] = own.scale[0];')
if n == 7: k = plant(k, 'DOT(H, w, h5); DOT(L, w, l5)', 'DOT(H, w, h5); DOT(L, w, l4)')
if n == 9: k = plant(k, 'j->gamma + tid * 1024u), 4096u', 'j->gamma + tid * 1024u), 3968u')
if n == 11: k = plant(k, 'k < np ? more + (k - nr) * n[0]', 'k < np ? more + (k - nr + 1u) * n[0]')
if n == 13: k = plant(k, 'k < nr ? rest + (k - SC3_HC_PRE) * n[0]', 'k < nr ? rest + (k - SC3_HC_PRE + 1u) * n[0]')
if n == 14: k = plant(k, 'if (j->then && !over)', 'if (j->then)')
if n == 15: k = plant(k, 'memory_order_acquire) == SC3_HC_NT)', 'memory_order_acquire) >= 1u)')
if n == 16: k = plant(k, 'SC3_HC_PRE + j->there[tid] : 0u', 'SC3_HC_PRE + j->there[tid] + 1u : 0u')
if n == 12: k = plant(k, 'i = m ? 0u : np;', 'i = 0u;')
if n == 10: at = plant(at, 'tid * SC3_HC_EARLY_UP_T', '(tid + 1u) * SC3_HC_EARLY_UP_T')
if n == 8: k = plant(k, 'w[9u * g + 8u]', 'w[9u * (g ? g - 1u : g) + 8u]')
open(sys.argv[2] + '/sc3_qwen4_hc_early.inc', 'w').write(k); open(sys.argv[2] + '/sc3_qwen4_hc_opt.c', 'w').write(open(X + 'sc3_qwen4_hc_opt.c').read())
o = '#define EARLY_AT ' + at.strip() + '\n#define EARLY_DRAIN ' + drain + '\n' + p[p.index('#define SC3_HC_EARLY_WS_OFF'):p.index('static int sc3_hc_early_meet(')]
o += func(f, 'static int sc3_hc_share(') + 'static int sc3_hc_early_meet(struct sc3_ctx *c, uint32_t part, int rc) { return rc; }\n#include "early_share.h"\n' + func(p, 'static int sc3_hc_early_run(')
o += func(f, 'static int sc3_hc_phase(') + func(f, 'static int sc3_hc_mix(')
open(sys.argv[1], 'w').write(o)
if '/* First weights of a block, queued by' in f: i = f.index('/* First weights of a block, queued by'); open(sys.argv[2] + '/ahead_struct.h', 'w').write(f[i:f.index('#endif\nstruct sc3_ctx {', i)])
