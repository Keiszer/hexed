"""pack.py DIR FROM: store a reference compactly. The lists of llama.cpp as one bit per pool (sel.npz), the scores from position FROM on. Checked before the originals go."""
import os, sys, numpy as np
d, F = sys.argv[1], int(sys.argv[2]); z = {}
for l in range(3, 40, 4):
    b = np.fromfile(f'{d}/sel-{l}.bin', '<u4'); i = 0; o = []
    while i < len(b): o.append(b[i+1:i+1+b[i]]); i += 1+int(b[i])
    N = len(o); m = np.zeros((N, N//4), bool)
    for p, s in enumerate(o):
        k = (p+1)//4; m[p, s[s < 4*k][::4]//4] = True
        assert np.array_equal(s, np.concatenate([(np.flatnonzero(m[p])[:, None]*4+np.arange(4)).ravel(), np.arange(4*k, p+1)])), (l, p)
    z[str(l)] = np.packbits(m, axis=1)
np.savez_compressed(f'{d}/sel.npz', **z); y = np.load(f'{d}/sel.npz'); assert all(np.array_equal(y[k], z[k]) for k in z)
f = open(f'{d}/scores.bin', 'rb'); h = np.frombuffer(f.read(16), '<u4').copy(); n, V = int(h[1]), int(h[2]); ids = f.read(4*n); cut = F-(N-n); assert 0 <= cut < n
if cut:
    h[1] = n-cut
    with open(f'{d}/scores.new', 'wb') as g:
        g.write(h.tobytes()+ids[4*cut:]); f.seek(16+4*n+4*V*cut)
        while (c := f.read(1 << 24)): g.write(c)
    assert os.path.getsize(f'{d}/scores.new') == 16+4*(n-cut)*(V+1); os.replace(f'{d}/scores.new', f'{d}/scores.bin')
for l in range(3, 40, 4):
    for k in ('sel', 'eng'):
        if os.path.exists(f'{d}/{k}-{l}.bin'): os.remove(f'{d}/{k}-{l}.bin')
print(d, 'packed:', n-cut, 'scored positions')
