import sys, numpy as np
# banks.py DIR: the set 'banks' of cases.py; per case how much was written, the range, and a straight line from the sums to the 16-bit outputs (slope 2^-(24-e) where the exponent is followed)
Z = sys.argv[1]; d = np.load(Z+'/banks.npz'); names = [str(x) for x in d['names']]; raw = np.fromfile(Z+'/banks.out', 'u1').reshape(-1, 8448)
acts = lambda a: a.reshape(len(a), 64, 32).transpose(1, 0, 2).reshape(64, -1).astype('i8')
wg = lambda w: w.reshape(len(w), 8, 32, 4).transpose(2, 0, 1, 3).reshape(32, -1).astype('i8')
def line(x, y):
    a = x - x.mean(); b = y - y.mean(); sxy = (a*b).sum(); sx = (a*a).sum(); k = sxy/sx; return abs(sxy)/((sx*(b*b).sum())**.5 + 1e-30), k, y.mean() - k*x.mean()
for i, n in enumerate(names):
    c = acts(d[n+'.a']) @ wg(d[n+'.w']).T; o = raw[i, 256:2304]
    u = o.view('<u2').reshape(16, 32, 2).transpose(0, 2, 1).reshape(32, 32).astype('i8'); y = c[0::2] + 256*c[1::2]
    ok = (u > 0) & (u < 65535); s = ''
    if ok.sum() > 20: co, k, off = line(y[ok].astype('f8'), u[ok].astype('f8')); s = f'corr {co:.5f} slope 2^{np.log2(abs(k)):.3f} offset {off:.1f}'
    print(f'{n:16} written {(o != 0xEE).mean():.2f} min {u.min()} max {u.max()} at0 {np.mean(u == 0):.2f} atmax {np.mean(u == 65535):.2f} | {s}')
