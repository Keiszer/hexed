"""picks.py REF CONTROL PICKS PICKS2 [FROM N LAST]: the rows the DSP itself picked in a whole-model run (QUASAR_PICKS), against llama.cpp.
REF: capture + native output of llama.cpp (sel-L, x-L, w-L, sc-L); CONTROL: the same from llama.cpp with its other kernels (PLAIN=1).
Checks: every list is the best 512 pools of the DSP's own scores (lowest index wins ties) plus the newest rows; every pooled key follows from the
DSP's own keys. Picks from position FROM on; the prompt ends at N; positions N .. LAST-1 are generated text, held to the rule only. Then how far keys, scores and lists are from llama.cpp's, beside the control's distance."""
import os, sys, numpy as np
ref, ctl, files = sys.argv[1], sys.argv[2], sys.argv[3:5]; FROM, N, LAST = (int(v) for v in sys.argv[5:8]) if len(sys.argv) > 5 else (2051, 2400, 2400); LAY = list(range(3, 40, 4))
D, end = {}, {}
for f in files:
    b = np.fromfile(f, '<u4'); i = 0
    while i < len(b):
        p, l, n, m = (int(v) for v in b[i:i+4]); i += 4
        if n >> 31:
            n &= 0x7FFFFFFF; end[l] = (b[i:i+64*n].view('<f2').reshape(n, 128), b[i+64*n:i+64*(n+m)].view('<f2').reshape(m, 128)); i += 64*(n+m)
        else: assert (p, l) not in D; D[p, l] = (b[i:i+n], b[i+n:i+n+m].view('<f4')); i += n+m
    assert i == len(b), 'file cut short'
assert sorted(D) == [(p, l) for p in range(FROM, LAST) for l in LAY], f'{len(D)} lists, expected {(LAST-FROM)*len(LAY)}'; assert sorted(end) == LAY
def lists(d, l):
    if os.path.exists(f'{d}/sel.npz'): # pack.py: one bit per pool; the newest rows are always picked
        z = np.load(f'{d}/sel.npz')[str(l)]; return [np.concatenate([(np.flatnonzero(np.unpackbits(z[p])[:(p+1)//4])[:, None]*4 + np.arange(4)).ravel(), np.arange((p+1)//4*4, p+1)]) for p in range(len(z))]
    b = np.fromfile(f'{d}/sel-{l}.bin', '<u4'); i = 0; o = []
    while i < len(b): o.append(b[i+1:i+1+b[i]]); i += 1+int(b[i])
    return o
def scores(d, l):
    b = np.fromfile(f'{d}/sc-{l}.bin', '<u4'); i = 0; o = []
    while i < len(b): o.append(b[i+1:i+1+b[i]].view('<f4')); i += 1+int(b[i])
    return o
def keys(d, l):
    if os.path.exists(f'{d}/st-raw-{l}.bin'): return np.fromfile(f'{d}/st-raw-{l}.bin', '<f2').reshape(N, 128).astype('f4')
    k = (np.fromfile(f'{d}/w-{l}.bin', '<u2')[512*2048:640*2048].astype('<u4') << 16).view('<f4').reshape(128, 2048); return np.fromfile(f'{d}/x-{l}.bin', '<f4').reshape(N, 2048) @ k.T
badsel = badpool = 0; rope = np.fromfile(f'{ref}/rope.bin', '<f4').reshape(-1, 64)
print('layer   other pools than llama.cpp, mean (max): DSP   control |  score error: DSP control |  key error: DSP control'); T = []
for l in LAY:
    A, C, SA, SC = lists(ref, l), lists(ctl, l), scores(ref, l), scores(ctl, l); dd, dc, es, ec = [], [], [], []
    for p in range(FROM, LAST):
        s, sc = D[p, l]; m = (p+1)//4; assert len(sc) == m
        want = np.sort(np.lexsort((np.arange(m), -sc))[:512]); want = np.concatenate([(want[:, None]*4 + np.arange(4)).ravel(), np.arange(4*m, p+1)])
        badsel += not np.array_equal(s, want)
        if p >= N: continue
        a = np.unique(A[p][A[p] < 4*m]//4); dd.append(512-len(np.intersect1d(a, s[s < 4*m]//4))); dc.append(512-len(np.intersect1d(a, C[p][C[p] < 4*m]//4)))
        r = SA[p-2051]; q = np.sqrt((r*r).mean()); es.append(np.sqrt(((sc-r)**2).mean())/q); ec.append(np.sqrt(((SC[p-2051]-r)**2).mean())/q)
    raw, pool = end[l]; assert raw.shape == (N, 128) and pool.shape == (N//4, 128)
    kn = np.fromfile(f'{ref}/w-{l}.bin', '<f4')[-128:]; mean = raw.astype('f4').reshape(-1, 4, 128).mean(1); y = mean/np.sqrt((mean*mean).mean(1, keepdims=True)+1e-6)*kn
    c, sn = rope[np.arange(N//4)*4, :32], rope[np.arange(N//4)*4, 32:]; a0, a1 = y[:, :32].copy(), y[:, 32:64].copy(); y[:, :32] = a0*c-a1*sn; y[:, 32:64] = a0*sn+a1*c
    badpool += int((np.abs(pool.astype('f4')-y) > 1e-3*np.abs(y)+2e-5*np.abs(y).max()).any(1).sum())
    R, K = keys(ref, l), keys(ctl, l); e = lambda x: float(np.sqrt(((x-R)**2).sum()/(R*R).sum())); T.append((np.mean(dd), np.mean(dc)))
    print(f'{l:5} {np.mean(dd):38.2f} ({max(dd)}) {np.mean(dc):8.2f} ({max(dc)}) | {np.mean(es):16.4f} {np.mean(ec):.4f} | {e(raw.astype("f4")):13.4f} {e(K):.4f}')
    for p in (2077, 2222, 2335) if N == 2400 else (): print(f'      at {p}: other pools DSP {dd[p-FROM]}, control {dc[p-FROM]}')
d, c = np.mean([t[0] for t in T]), np.mean([t[1] for t in T]); print(f'ALL LAYERS other pools of 512: DSP {d:.2f}, control {c:.2f}')
print(f'LISTS that are not the best of their own scores: {badsel} of {len(D)}; POOLED KEYS that do not follow from the keys: {badpool} of {len(LAY)*N//4}')
assert badsel == 0 and badpool == 0, 'the DSP indexer breaks its own rule'
print('PICKS follow the rule')
if len(sys.argv) > 5: assert d <= 2*c, 'the DSP picks differ from llama.cpp more than twice as much as its two kernel sets do'; print('PICKS within twice the control')
