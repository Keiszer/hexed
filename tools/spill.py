"""spill.py <objdump -d output>: list HVX stores of a register last written as qf32/qf16. Such a store drops precision bits, so results depend on register pressure.
Packet-aware: in one packet a plain store saves the value from BEFORE the packet; only vN.new, or a register loaded with .cur/.tmp, gives the value written in it. Follows the listing in address order."""
import re, sys
def scan(lines):
    fn = ''; q = set(); hits = {}; pack = []
    def close():
        w = {}; cur = set()
        for a, l in pack:
            m = re.search(r'\bv(\d+)(?::(\d+))?(?:\.(\w+))?(?:\.cur|\.tmp)?\s*[+\-|&^]?= ', l)
            if m and 'vmem' not in l.split('=')[0]:
                for r in {int(x) for x in m.group(1, 2) if x}: w[r] = m[3] in ('qf32', 'qf16'); cur |= {r} if m[3] in ('cur', 'tmp') else set()
        for a, l in pack:
            m = re.search(r'vmemu?\([^)]*\)(?::nt)? = v(\d+)(\.new)?', l)
            if m and (w.get(int(m[1]), int(m[1]) in q) if m[2] or int(m[1]) in cur else int(m[1]) in q): hits.setdefault(fn, []).append(a)
        for r, b in w.items(): (q.add if b else q.discard)(r)
        pack.clear()
    for l in lines:
        m = re.match(r'^[0-9a-f]+ <(.+)>:', l)
        if m: close(); fn = m[1]; q.clear(); continue
        m = re.match(r'^\s*([0-9a-f]+):\t(.*)', l)
        if not m: continue
        for part in m[2].split('\t')[1:] if '\t' in m[2] else [m[2]]:
            for s in part.split(';'): pack.append((m[1], s))
        if re.search(r'\}\s*(:endloop\d+)?(:endloop\d+)?\s*$', l): close()
    close(); return hits
def selftest():
    f = lambda *p: ['0 <f>:']+[f' {i:x}:\taa bb cc dd\tdeadbeef { x}' if 0 else f' {i:x}:\taa bb cc dd\tdeadbeef {x}' for i, x in enumerate(p)]
    W = '{ \tv29.qf32 = vsub(v28.sf,v12.sf) }'; N = '{ \tr2 = r3 }'
    T = [(f(W, '{ \tvmem(r2+#0x0) = v29 }'), 1), (f(W, N, '{ \tvmem(r2+#0x0) = v29 }'), 1), (f('{ \tv29.sf = v1.qf32 }', '{ \tv29.qf32 = vsub(v28.sf,v12.sf)', '  \tvmem(r2+#0x0) = v29 }'), 0), (f('{ \tv29.qf32 = vsub(v28.sf,v12.sf)', '  \tvmem(r2+#0x0) = v29.new }'), 1),
         (f(W, '{ \tv29.cur = vmem(r1+#0x0)', '  \tvmem(r2+#0x0) = v29 }'), 0), (f(W, '{ \tv28.cur = vmem(r1+#0x0)', '  \tvmem(r2+#0x0) = v29 }'), 1),
         (f(W, '{ \tv29.sf = v29.qf32', '  \tvmem(r2+#0x0) = v29 }'), 1), (f(W, '{ \tv29.sf = v29.qf32 }', '{ \tvmem(r2+#0x0) = v29 }'), 0), (f('{ \tv5:4.qf32 = vmpy(v1.hf,v2.hf) }', '{ \tvmemu(r2+#0x0) = v4 }'), 1), (f(W, '{ \tv29 = vmem(r2+#0x0) }', '{ \tvmem(r3+#0x0) = v29 }'), 0), (f(W, '{ \tmemw(r1+#0x0) = r2; \tvmem(r2+#0x0) = v29 }'), 1)]
    r = [sum(map(len, scan(t).values())) == n for t, n in T]; print('SELFTEST', sum(r), 'of', len(r), r if not all(r) else ''); return all(r)
if __name__ == '__main__':
    if sys.argv[1] == '--selftest': sys.exit(not selftest())
    print(sys.argv[1], scan(open(sys.argv[1])))
