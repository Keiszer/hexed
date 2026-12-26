"""chain_exact.py start DUMP START: the dump's inputs as a START file for loss_ref. chain_exact.py cmp DUMP NAME=RES ...: every path of the dump and every other loss_ref result against the first one, per token. chain_exact.py judge DUMP START RES: is the batch at most 1.15 times as far from the exact result as one token at a time, median and 90%?"""
import array, struct, sys
R = 8192+2048+4+2048+8192
def dump(p):
    f = open(p, 'rb'); n, = struct.unpack('I', f.read(4)); o = []
    for _ in range(3): a = array.array('f'); a.fromfile(f, n*8192); o.append(a)
    return n, o
if sys.argv[1] == 'judge':
    n, (x, one, bat) = dump(sys.argv[2]); f = open(sys.argv[3], 'rb'); assert struct.unpack('4I', f.read(16))[2] == n
    e = array.array('f'); g = open(sys.argv[4], 'rb')
    for t in range(n):
        f.seek(16+4*(2*R*(t+1)-8192)); assert f.read(32768) == x[t*8192:(t+1)*8192].tobytes(), 'the exact result is for other inputs'
        g.seek(16+4*(2*R*(t+1)-8192)); e.fromfile(g, 8192)
    def q(a):
        r = []
        for t in range(4, n-6): i = t*8192; v = e[i:i+8192]; r.append((sum((p-w)*(p-w) for p, w in zip(a[i:i+8192], v))/sum(w*w for w in v))**.5)
        r.sort(); return r[len(r)//2], r[len(r)*9//10], r[-1]
    o, b = q(one), q(bat); ok = b[0] <= 1.15*o[0] and b[1] <= 1.15*o[1]
    print('EXACT one at a time: median %.2e p90 %.2e worst %.2e' % o); print('EXACT batch:         median %.2e p90 %.2e worst %.2e' % b); print('EXACT '+('PASS' if ok else 'FAIL')); sys.exit(not ok)
elif sys.argv[1] == 'start':
    n, (x, _, _) = dump(sys.argv[2]); f = open(sys.argv[3], 'wb'); f.write(struct.pack('4I', 0, 1, n, 0)); z = bytes(4*(2*R-8192))
    for t in range(n): f.write(z); x[t*8192:(t+1)*8192].tofile(f)
else:
    n, (x, one, bat) = dump(sys.argv[2]); T = {}
    for s in sys.argv[3:]:
        k, p = s.split('='); f = open(p, 'rb'); f.read(16); a = array.array('f')
        for t in range(n): f.seek(16+4*(2*R*(t+1)-8192)); a.fromfile(f, 8192)
        T[k] = a
    names = list(T); e = T[names[0]]
    def rel(a, t):
        i = t*8192; u, v = a[i:i+8192], e[i:i+8192]; d = sum((p-q)*(p-q) for p, q in zip(u, v)); return (d/sum(q*q for q in v))**.5
    for k, a in [('DSP one at a time', one), ('DSP batch', bat)]+[(k, T[k]) for k in names[1:]]:
        r = [rel(a, t) for t in range(4, n-6)]; q = sorted(r); print(f'{k:20} against {names[0]}: median {q[len(q)//2]:.2e} p90 {q[len(q)*9//10]:.2e} worst {q[-1]:.2e}')
