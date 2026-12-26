"""sens.py LLAMA_SKIP LLAMA_ALL K1 K2 K3 K4: how far llama.cpp's own output moves when no rows are skipped, beside the engine's (switch off = all rows, on = skipping).
K files are kld_tokens output (REF A B): K1 skip|all,off  K2 skip|on,all  K3 all|off,on  K4 off|on,all."""
import sys
rd = lambda p: [tuple(map(float, l.split())) for l in open(p)]
k1, k2, k3, k4 = map(rd, sys.argv[3:7]); a, b = open(sys.argv[1], 'rb'), open(sys.argv[2], 'rb')
ha, hb = a.read(16), b.read(16); assert ha == hb; n, V = (int.from_bytes(ha[i:i+4], 'little') for i in (4, 8)); a.seek(16+4*n); b.seek(16+4*n)
eq = [a.read(4*V) == b.read(4*V) for _ in range(n)]; F, C = 1900, 2051; assert n == len(k1) == len(k4)
print(f'llama.cpp skip and all: byte-equal at {sum(eq[:C-F])} of {C-F} positions before {C}, {sum(eq[C-F:])} of {n-C+F} after')
rows = {'llama skip | llama all': [r[0] for r in k1], 'llama skip | engine off': [r[1] for r in k1], 'llama skip | engine on': [r[0] for r in k2], 'llama all  | engine off': [r[0] for r in k3], 'llama all  | engine on': [r[1] for r in k3], 'engine off | engine on': [r[0] for r in k4]}
def corr(x, y):
    m = lambda v: sum(v)/len(v); p, q = m(x), m(y); return sum((i-p)*(j-q) for i, j in zip(x, y))/(sum((i-p)**2 for i in x)*sum((j-q)**2 for j in y))**.5
for k, v in rows.items():
    u, w = v[:C-F], v[C-F:]; print(f'{k}: before {C} mean {sum(u)/len(u):.5f}; from {C} mean {sum(w)/len(w):.5f} median {sorted(w)[len(w)//2]:.5f} max {max(w):.3f}')
d = [r[1]-r[0] for r in k3[C-F:]]; m = sum(d)/len(d); se = (sum((x-m)**2 for x in d)/(len(d)-1)/len(d))**.5
o = [x-y for x, y in zip(rows['llama all  | engine off'][C-F:], rows['llama skip | engine on'][C-F:])]; mo = sum(o)/len(o); so = (sum((x-mo)**2 for x in o)/(len(o)-1)/len(o))**.5
print(f'paired from {C}: against llama all, on minus off {m:+.5f} +- {se:.5f}; like for like, (all|off) minus (skip|on) {mo:+.5f} +- {so:.5f}')
print(f"correlation of llama's own move with the engine's own move (skip|all vs off|on): {corr(rows['llama skip | llama all'][C-F:], rows['engine off | engine on'][C-F:]):.3f}")
print('position ' + ' '.join(f'{k:>24}' for k in rows))
for p in (1990, 2077, 2222, 2291, 2308, 2335, 2346, 2357): print(f'{p:8} ' + ' '.join(f'{v[p-F]:24.3f}' for v in rows.values()))
