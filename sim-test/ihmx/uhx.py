"""uhx.py DIR SET...: the 16-bit form against its formula, bit by bit: u16 = clip(floor((lo + 256 hi + 256 ib) 2^(e - 24))), rows 2r and 2r + 1 of the activation as low and high byte, layout of an fp16 tile."""
import sys, numpy as np
Z = sys.argv[1]
acts = lambda a: a.reshape(len(a), 64, 32).transpose(1, 0, 2).reshape(64, -1).astype('i8')
wg = lambda w: w.reshape(len(w), 8, 32, 4).transpose(2, 0, 1, 3).reshape(32, -1).astype('i8')
for S in sys.argv[2:]:
    d = np.load(f'{Z}/{S}.npz'); names = [str(x) for x in d['names']]; raw = np.fromfile(f'{Z}/{S}.out', 'u1').reshape(-1, 8448)
    for i, n in enumerate(names):
        if '_cm_' in n or '_s1' in n: continue
        if n.startswith('mant'):
            c = acts(d[n+'.a']) @ wg(d[n+'.w']).T; w = d[n+'.b'][0][:32].astype('i8'); m = w & 1023; e = w >> 10 & 31; u = raw[i, 256:2304].view('<u2').reshape(16, 32, 2).transpose(0, 2, 1).reshape(32, 32).astype('i8')
            y = (c[0::2]+256*c[1::2]+256*(1 << 20)); f = np.clip((y*(1024+m)) >> (34-e), 0, 65535); g = np.clip(y >> (24-e), 0, 65535); print(f'{n:14} as a mantissa: exact {(f == u).mean():.4f}, off by at most {abs(f-u).max(0).tolist()}; as if ignored: {(g == u).mean(0).round(2).tolist()}'); continue
        a = acts(d[n+'.a']); W = d[n+'.w'].reshape(len(d[n+'.w']), -1, 1024); B = d[n+'.b']; r = []
        for t in range(4):
            o = raw[i, 256+2048*t:2304+2048*t]
            if (o == 0xEE).all(): continue
            u = o.view('<u2').reshape(16, 32, 2).transpose(0, 2, 1).reshape(32, 32).astype('i8')
            for k in range(W.shape[1]):
                c = a @ wg(W[:, k]).T
                for b in range(4):
                    e, ib = B[b][:32].astype('i8') >> 10, B[b][32:].astype('<u4').view('<i4').astype('i8')
                    if e.any() and (np.clip((c[0::2]+256*c[1::2]+256*ib) >> (24-e), 0, 65535) == u).all(): r.append(f'place {t} = tile {k} with bank {b}')
            if not r or not r[-1].startswith(f'place {t}'): r.append(f'place {t}: no match')
        print(f'{n:14}', '; '.join(r))
