"""blocks.py DIR [FIRST]: pools (4 rows) that blocks of 32 to 256 neighbouring tokens read together, the pools unpacked per token, and how many of a
block's pools the block before it had already loaded. Captures that were cut off are read up to the last whole position. LAYERS=3,19,39"""
import sys, os, numpy as np
d = sys.argv[1]; first = int(sys.argv[2]) if len(sys.argv) > 2 else 2112; sizes = (32, 64, 128, 256); al = {s: [] for s in sizes}; new = {s: [] for s in sizes}
for L in os.environ.get('LAYERS', '3,11,19,27,39').split(','):
    a = np.fromfile(f'{d}/sel-{L}.bin', np.uint32); at = [0]
    while at[-1] < len(a): at.append(at[-1] + 1 + int(a[at[-1]]))
    if at[-1] > len(a): at.pop()
    n = len(at) - 1; m = np.zeros((n, n // 4 + 1), bool)
    for p in range(first, n): m[p, a[at[p] + 1:at[p + 1]] // 4] = True
    line = []
    for s in sizes:
        u = [m[b:b + s].any(0) for b in range(first, n - s + 1, s)]; c = [int(x.sum()) for x in u]; al[s] += c; new[s] += [int((y & ~x).sum()) for x, y in zip(u, u[1:])]; line.append(f'{s}: {np.mean(c):.0f} (max {max(c)})')
    print(f'layer {L}, positions {first} to {n} | ' + ' | '.join(line), flush=True)
for s in sizes:
    u = np.array(al[s]); print(f'{s:4} tokens: {u.mean():.0f} pools, max {u.max()}, within 1,536: {100 * (u <= 1536).mean():.0f}%, unpacked per token {u.mean() / s:.1f}, new since the block before {np.mean(new[s]):.0f} = {np.mean(new[s]) / s:.1f} per token')
