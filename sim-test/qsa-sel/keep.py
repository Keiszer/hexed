"""keep.py DIR LAYER FIRST: attention over lists when a pool keeps its place in fast memory while it is used. For slots 1536, 1280, 1024 (and 768, 640: a
picture of long texts, where the picks of neighbours differ more): blocks by halving or token by token, places by age (lru) or lowest first (low),
starting empty every SEG tokens. Prints tokens a block, pools a token now and with keeping, and tiles of 32 rows a block up to the highest place used."""
import sys, numpy as np
d, L, first = sys.argv[1], sys.argv[2], int(sys.argv[3])
a = np.fromfile(f'{d}/sel-{L}.bin', np.uint32); at = [0]
while at[-1] < len(a): at.append(at[-1] + 1 + int(a[at[-1]]))
if at[-1] > len(a): at.pop()
n = len(at) - 1; T = [np.unique(a[at[p] + 1:at[p + 1]] // 4) for p in range(first, n)]; N = n // 4 + 2
def blocks(S, how):
    t, out = 0, []
    while t < len(T):
        end = min(len(T), (t // 32 + 1) * 32); k = end - t
        if how == 'half':
            while True:
                u = np.unique(np.concatenate(T[t:t + k]))
                if len(u) <= S: break
                k = (k + 1) // 2
        else:
            m = np.zeros(N, bool); c = 0; k = 0
            while t + k < end:
                q = T[t + k]; w = int((~m[q]).sum())
                if c + w > S: break
                m[q] = True; c += w; k += 1
            u = np.flatnonzero(m)
        out.append((t, k, u)); t += k
    return out
for S in (1536, 1280, 1024, 768, 640):
    for how in ('half', 'grow'):
        B = blocks(S, how); now = sum(len(u) for _, _, u in B); res = []
        for seg in (256, 512):
            for pol in ('low', 'lru'):
                new = words = 0; cur = -1
                for t, k, u in B:
                    if t // seg != cur: cur = t // seg; where = np.full(N, -1); has = np.full(S, -1); age = np.zeros(S)
                    miss = u[where[u] < 0]; used = np.zeros(S, bool); used[where[u][where[u] >= 0]] = True; free = np.flatnonzero(~used)
                    if pol == 'lru': free = free[np.argsort(age[free], kind='stable')]
                    pick = free[:len(miss)]; old = has[pick]; where[old[old >= 0]] = -1; has[pick] = miss; where[miss] = pick; age[where[u]] = t + 1; new += len(miss); words += int(where[u].max()) // 8 + 1
                res.append(f'{seg} {pol} {new / len(T):5.1f} new, {words / len(B):4.0f} tiles')
        print(f'layer {L} from {first} slots {S:4} {how}: {len(T) / len(B):4.1f} tokens a block, now {now / len(T):5.1f} pools a token, {now / len(B) / 8:4.0f} tiles | ' + ' | '.join(res), flush=True)
