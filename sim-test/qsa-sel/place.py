"""place.py DIR LAYER FIRST [TOKENS] [SLOTS ...]: attention over lists, where new pools should go so that fewer tiles of 8 are touched (each touched tile costs about the same, however many
new pools it gets). Blocks token by token as plan_blocks, starting empty every 512 tokens. Rules for the place of a new pool: low: the lowest free place (as the engine does); use: pools read by many
tokens of the block go to tiles with few free places, the others to those with many; next: the same by whether the block's last token reads it. Slots of 768 and 640 picture long texts."""
import sys, numpy as np
d, L, first = sys.argv[1], sys.argv[2], int(sys.argv[3]); cnt = int(sys.argv[4]) if len(sys.argv) > 4 else 1024; SL = [int(x) for x in sys.argv[5:]] or [1536, 768, 640]
a = np.fromfile(f'{d}/sel-{L}.bin', np.uint32); T = []; i = p = 0
while i < len(a) and len(T) < cnt:
    n = int(a[i])
    if p >= first: T.append(np.unique(a[i + 1:i + 1 + n] // 4))
    i += 1 + n; p += 1
N = max(int(t[-1]) for t in T) + 2
def run(S, rule):
    t = new = touched = words = blocks = runs = 0; seg = -1
    while t < len(T):
        if t // 512 != seg: seg = t // 512; where = np.full(N, -1); has = np.full(S, -1)
        m = np.zeros(N, np.int32); c = k = 0
        while k < 32 and t + k < len(T) and (t + k) // 512 == seg:
            q = T[t + k]; w = int((m[q] == 0).sum())
            if c + w > S: break
            m[q] += 1; c += w; k += 1
        u = np.flatnonzero(m); miss = u[where[u] < 0]; used = np.zeros(S, bool); used[where[u][where[u] >= 0]] = True; free = np.flatnonzero(~used)
        if rule != 'low':
            f = (~used).reshape(-1, 8).sum(1)[free // 8]; free = free[np.lexsort((free, f))]  # places in tiles with few free ones first
            key = m[miss] if rule == 'use' else np.isin(miss, T[t + k - 1]); order = np.argsort(-key.astype(int), kind='stable'); miss = miss[order]
            # many readers fill the scarce places, the rest the emptiest tiles
            pick = np.concatenate([free[:int((key > (1 if rule == 'use' else 0)).sum())], free[::-1][:len(miss) - int((key > (1 if rule == 'use' else 0)).sum())]])
        else: pick = free[:len(miss)]
        old = has[pick]; where[old[old >= 0]] = -1; has[pick] = miss; where[miss] = pick
        o = np.argsort(pick); runs += 1 + int(((np.diff(pick[o]) != 1) | (np.diff(miss[o]) != 1) | (pick[o][1:] % 8 == 0)).sum()) if len(miss) else 0
        new += len(miss); touched += len(np.unique(pick // 8)); words += int(where[u].max()) // 8 + 1; blocks += 1; t += k
    n = len(T); return f'{rule:4}: {n / blocks:4.1f} tokens and {words / blocks:4.0f} tiles a block; a token {new / n:5.1f} new pools in {touched / n:5.1f} tiles, {runs / n:5.1f} transfers'
for S in SL:
    for r in ('low', 'use', 'next'): print(f'layer {L} slots {S:4} {run(S, r)}', flush=True)
