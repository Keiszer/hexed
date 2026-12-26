"""parts.py EV: every part's time per token in each pass, and the transfer counters of the GDN phases and the attention (its row is 4). Reads a recorded run, judges nothing."""
import re, struct, sys, numpy as np
E = sys.argv[1]
def rd(a):
    b = open(f'{E}/{a}.prof', 'rb').read(); m, n, L, K, P, F, _, _ = struct.unpack('<8I', b[:32]); w = L*K + P*F
    x = np.frombuffer(b[32:], np.dtype([('u', '<f8'), ('v', '<u4', w)])).reshape(n, 2)[8:]; v = x['v'][:, :, :L*K].reshape(-1, 2, L, K)/19.2; fa = np.arange(L) % 4 == 3
    r = {'mix before GDN': v[:, :, ~fa, 0], 'GDN': v[:, :, ~fa, 2], 'mix before attn': v[:, :, fa, 0], 'attention': v[:, :, fa, 2], 'indexer+engram': v[..., 1], 'combines': v[..., [3, 6]], 'mix before MoE': v[..., 4], 'MoE': v[..., 5]}
    o = {k: y.reshape(len(y), -1).sum(1) for k, y in r.items()}; o['outside layers'] = x['u'].sum(1) - v.reshape(len(v), -1).sum(1); o['total'] = x['u'].sum(1); return o, x['v'][:, :, L*K:].astype(np.float64).sum(1).mean(0).reshape(P, F)
N = ('off-1', 'on-1', 'on-2', 'off-2', 'off-3', 'on-3'); A = {a: rd(a)[0] for a in N}
print(' '*16, *(f'{a:>7}' for a in N), '   off    on  on-off (us per token)')
for k in A['off-1']:
    on = np.mean([A[a][k].mean() for a in N if a[:2] == 'on']); of = np.mean([A[a][k].mean() for a in N if a[:3] == 'off']); print(f'{k:16}', *(f'{A[a][k].mean():7.0f}' for a in N), f'{of:6.0f} {on:6.0f} {on-of:+6.0f}')
for a in ('prof-off', 'prof-on'):
    c = rd(a)[1]
    for z, w, m in ((6, 'input matrix, gates', 30), (7, 'convolution', 30), (9, 'state, output matrix', 30), (2, 'GDN, rest', 30), (4, 'attention', 10)):
        tk, busy, wait, by, _, mby = c[z]; us = tk/19.2; th = 7*us*2112
        if us > 0: print(f'{a}: {w:20} {us/m:6.1f} us a layer, {(by+mby)/1e6:4.0f} MB queued; threads busy {100*(busy-wait)/th:.0f}%, waiting {100*wait/th:.0f}%, idle {100*(1-busy/th):.0f}%')
