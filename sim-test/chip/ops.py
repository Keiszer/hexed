"""ops.py V81 OTHER: compares the printed results of ops.c. For floats the largest relative difference in units of the last place; for sums at the size of the larger operand."""
import sys, struct
def rd(p): return {(l.split()[0], int(l.split()[1])): l.split()[2:] for l in open(p) if l.count(' ') == 33}
a, b = rd(sys.argv[1]), rd(sys.argv[2]); f = lambda h: struct.unpack('>f', bytes.fromhex(h))[0]; hf = lambda h: struct.unpack('>e', h)[0]; bad = 0; W = {}
if set(a) != set(b) or len(a) < 300: print('MISSING LINES', len(a), len(b)); sys.exit(1)
for k in a:
    n = k[0]; w = W.setdefault(n, [0, 0, 0, '']) # numbers, different, worst in last places
    for i, (x, y) in enumerate(zip(a[k], b[k])):
        if n.startswith('hf') : xs, ys, u = [hf(bytes.fromhex(x)[j:j+2]) for j in (0, 2)], [hf(bytes.fromhex(y)[j:j+2]) for j in (0, 2)], 2**-10
        elif n.startswith('i16'): xs, ys, u = struct.unpack('>2h', bytes.fromhex(x)), struct.unpack('>2h', bytes.fromhex(y)), None
        elif n.startswith('i32'): xs, ys, u = struct.unpack('>i', bytes.fromhex(x)), struct.unpack('>i', bytes.fromhex(y)), None
        else: xs, ys, u = [f(x)], [f(y)], 2**-23
        for p, q in zip(xs, ys):
            w[0] += 1
            fin = [z == z and abs(z) != 9e999 for z in (p, q)]
            if p != q and (u is None or any(fin)): # both not finite: infinity or NaN, the engine asks only for that
                w[1] += 1; big = max(abs(p), abs(q)) if p == p and q == q else 1
                if n.startswith('hf'): big = max(big, 2**-14) # below that the places are 2^-24 apart
                if n in ('sf.add', 'sf.sub'): big = max(abs(f(a['in.a', k[1]][i])), abs(f(a['in.b', k[1]][i])))
                if n.startswith('sf.wmpyacc'): big = max(big, abs(f(a['in.a' if n.endswith('lo') else 'in.b', k[1]][i])))
                d = 9e9 if p != p or q != q or abs(p) == 9e999 or abs(q) == 9e999 else abs(p-q) if u is None else abs(p-q)/(big*u)
                if d > w[2]: w[2] = d; w[3] = f'lane {i} of {k[1]}: {p!r} {q!r}'
LIM = {'sf.wmpyacc.lo': 3, 'sf.wmpyacc.hi': 3, 'sf.vdpa': 24, 'sf.widen.lo': 0, 'sf.widen.hi': 0, 'in.a': 0, 'in.b': 0, 'in.x': 0, 'in.y': 0} # sf.vdpa: two products and two sums, the last inexact before v79; a wrong pairing is orders of magnitude worse
for n, (c, d, m, s) in W.items(): ok = m <= LIM.get(n, 2 if n[0] != 'i' else 0); bad += not ok; print(f'{"ok  " if ok else "FAIL"} {n:14} {c} numbers, {d} differ, worst {m:.3g} {s}')
print('OPS', 'FAIL' if bad else 'PASS'); sys.exit(bad > 0)
