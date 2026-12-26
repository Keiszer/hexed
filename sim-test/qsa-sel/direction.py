"""direction.py NAME=FILE...: does skipping rows move two programs' outputs the same way? Needs skip, all, off, on; further names are llama.cpp variants.
Per position from 2051 on: the change of the scores (centred over the tokens that either program finds likely), then the cosine between the changes."""
import sys, numpy as np
F = dict(a.split('=') for a in sys.argv[1:]); h = open(F['skip'], 'rb').read(16); n, V = (int.from_bytes(h[i:i+4], 'little') for i in (4, 8))
M = {k: np.memmap(f, '<f4', 'r', offset=16+4*n, shape=(n, V)) for k, f in F.items()}
S = lambda k, i: (lambda x: x - np.log(np.exp(x-x.max()).sum()) - x.max())(M[k][i].astype('f8'))
var = [k for k in F if k not in ('skip', 'all', 'off', 'on')]; out = {}
for i in range(151, n):
    s = {k: S(k, i) for k in F}; w = np.exp(s['all']) + np.exp(s['off']); w /= w.sum()
    def d(a, b): x = s[a] - s[b]; return x - (w*x).sum()
    ip = lambda x, y: (w*x*y).sum()
    e, l = d('on', 'off'), d('skip', 'all')
    out.setdefault('engine on-off with llama skip-all', []).append((ip(e, l), ip(e, e), ip(l, l)))
    b = d('off', 'all'); out.setdefault('engine off - llama all with engine on - llama skip', []).append((ip(b, d('on', 'skip')), ip(b, b), ip(d('on', 'skip'), d('on', 'skip'))))
    for v in var: x = d(v, 'all'); out.setdefault(f'llama {v}-all with llama skip-all', []).append((ip(x, l), ip(x, x), ip(l, l))); y = d(v, 'skip'); out.setdefault(f'size of llama {v}-skip', []).append((ip(y, y), ip(y, y), ip(l, l)))
for k, r in out.items():
    r = np.array(r); c = r[:, 0]/np.sqrt(r[:, 1]*r[:, 2]+1e-30); print(f'{k}: pooled cosine {r[:,0].sum()/np.sqrt(r[:,1].sum()*r[:,2].sum()):+.3f}, median per position {np.median(c):+.3f}, positive at {(c>0).sum()} of {len(c)}; rms change {np.sqrt(r[:,1].mean()):.3f} beside {np.sqrt(r[:,2].mean()):.3f}')
