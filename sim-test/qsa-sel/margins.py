"""margins.py DIR N: where the engine's plain C indexer and llama.cpp pick other pools from the same inputs: how close those pools' scores are, beside the spacing of the scores around rank 512."""
import sys, numpy as np
d, N = sys.argv[1], int(sys.argv[2])
def split(p):
    b = np.fromfile(p, '<u4'); i = 0; r = []
    while i < len(b): r.append(b[i+1:i+1+b[i]]); i += 1+int(b[i])
    return r
gap, cut, sp, by = [], [], [], {}
for l in range(3, 40, 4):
    a, e, s = split(f'{d}/sel-{l}.bin'), split(f'{d}/eng-{l}.bin'), split(f'{d}/sc-{l}.bin')
    for p in range(2051, N):
        v = s[p-2051].view('<f4'); r = np.sort(v)[::-1]; k = min(511, len(r)-2)
        if len(r) > 540: sp.append((r[491]-r[531])/40)
        x = np.setdiff1d(a[p], e[p])[::4]//4; y = np.setdiff1d(e[p], a[p])[::4]//4; b = by.setdefault((p-2051)//462, [0, 0]); b[1] += 1
        if len(x): b[0] += 1; gap.append(v[y].max()-v[x].min()); cut.append(r[k])
gap, cut = np.array(gap), np.array(cut)
print(f'{len(gap)} cases differ; score gap between the exchanged pools: median {np.median(gap):.2e}, 99% {np.quantile(gap, .99):.2e}, max {gap.max():.2e}; relative to the score at the cut, median {np.median(gap/cut):.1e}, max {(gap/cut).max():.1e}')
print(f'usual distance between neighbouring scores at the cut: median {np.median(sp):.2e}; share of cases by position: ' + ', '.join(f'{2051+462*k}+: {b[0]/b[1]:.0%}' for k, b in sorted(by.items())))
