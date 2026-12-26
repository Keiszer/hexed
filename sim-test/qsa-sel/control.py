"""control.py SKIP ALL OFF ON PSKIP PALL: does the engine's change from skipping rows agree with llama.cpp's as well as llama.cpp with other kernels (PLAIN=1) does?
Per position: scores as log-probabilities, centred with weights from the all-rows runs. Intervals: bootstrap over blocks of 20 positions."""
import sys, numpy as np
names = ['skip', 'all', 'off', 'on', 'pskip', 'pall']; h = open(sys.argv[1], 'rb').read(16); n, V = (int.from_bytes(h[i:i+4], 'little') for i in (4, 8))
M = {k: np.memmap(f, '<f4', 'r', offset=16+4*n, shape=(n, V)) for k, f in zip(names, sys.argv[1:])}
def lp(k, i): x = M[k][i].astype('f8'); x -= x.max(); return x - np.log(np.exp(x).sum())
K = [('skip', 'all'), ('skip', 'off'), ('skip', 'on'), ('skip', 'pskip'), ('all', 'pall'), ('all', 'off'), ('all', 'on'), ('pall', 'pskip'), ('off', 'on')]
kl = {k: [] for k in K}; ip = {k: [] for k in ('engine', 'control')}
for i in range(n):
    s = {k: lp(k, i) for k in names}
    for a, b in K: kl[a, b].append((np.exp(s[a])*(s[a]-s[b])).sum())
    if i < 151: continue
    w = np.exp(s['all'])
    def d(a, b): x = s[a]-s[b]; return x-(w*x).sum()
    l = d('skip', 'all')
    for k, x in (('engine', d('on', 'off')), ('control', d('pskip', 'pall'))): ip[k].append([(w*x*l).sum(), (w*x*x).sum(), (w*l*l).sum()])
print('mean KLD (reference | other)       before 2051   from 2051   at 2077')
for k in K: v = kl[k]; print(f'{k[0]:>6} | {k[1]:<6} {np.mean(v[:151]):24.5f} {np.mean(v[151:]):11.5f} {v[177]:9.3f}')
R = {k: np.array(v) for k, v in ip.items()}; rng = np.random.default_rng(1); m = 349; cos = lambda r: r[:, 0].sum()/np.sqrt(r[:, 1].sum()*r[:, 2].sum()); med = lambda r: np.median(r[:, 0]/np.sqrt(r[:, 1]*r[:, 2]+1e-30))
B = [np.concatenate([np.arange(s, s+20) % m for s in rng.integers(0, m, m//20+1)])[:m] for _ in range(2000)]
for name, f in (('pooled cosine', cos), ('median cosine', med)):
    b = {k: np.array([f(R[k][j]) for j in B]) for k in R}
    for k in R: print(f'{name}, {k} with llama skip-all: {f(R[k]):+.3f}  95% [{np.quantile(b[k], .025):+.3f}, {np.quantile(b[k], .975):+.3f}]')
    x = b['control']-b['engine']; print(f'{name}, control minus engine: {f(R["control"])-f(R["engine"]):+.3f}  95% [{np.quantile(x, .025):+.3f}, {np.quantile(x, .975):+.3f}]')
