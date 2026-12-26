"""overlap.py DIR [FIRST]: how many different rows the attention of 8 to 64 neighbouring tokens reads, from the sel-L.bin files of
capture.cpp (per position: count, then the rows). Decides how prompt batches past 2,048 tokens share their rows. BLOCKS=n: only every
n-th block. The last line per size is the share of blocks whose rows fit 2,048 and 4,096."""
import sys, os, glob, numpy as np
d = sys.argv[1]; first = int(sys.argv[2]) if len(sys.argv) > 2 else 2112; every = int(os.environ.get('BLOCKS', '4')); sizes = (8, 16, 32, 64); al = {s: [] for s in sizes}
files = sorted(glob.glob(f'{d}/sel-*.bin'), key=lambda p: int(p.rsplit('-', 1)[1][:-4]))
assert files, 'no sel-L.bin'
for f in files:
    a = np.fromfile(f, np.uint32); at = [0]
    while at[-1] < len(a): at.append(at[-1] + 1 + int(a[at[-1]]))
    if at[-1] > len(a) and os.environ.get('PARTIAL'): at.pop() # a capture that was stopped: whole positions only
    n = len(at) - 1; assert at[-1] == len(a) or os.environ.get('PARTIAL'), f + ': cut off'
    rows = lambda p: a[at[p] + 1:at[p + 1]]
    out = []
    for s in sizes:
        u, runs = [], []
        for b in range((first + 63) // 64 * 64, n - 63, 64 * every):
            seen = np.zeros(b + s, bool)
            for p in range(b, b + s):
                r = rows(p); assert len(r) <= 2051 and r[-1] <= p; seen[r] = True
            u.append(int(seen.sum())); runs.append(int(seen[0]) + int((seen[1:] & ~seen[:-1]).sum()))
        al[s] += u; out.append(f'{s}: {np.mean(u):.0f} rows (max {max(u)}), {np.mean(runs):.0f} runs')
    print(f'layer {f.rsplit("-", 1)[1][:-4]:>2}, {n} positions | ' + ' | '.join(out), flush=True)
for s in sizes:
    u = np.array(al[s]); print(f'{s} tokens: mean {u.mean():.0f}, 90% {np.percentile(u, 90):.0f}, max {u.max()} rows; fits 2,048: {100 * (u <= 2048).mean():.1f}%, 4,096: {100 * (u <= 4096).mean():.1f}%')
