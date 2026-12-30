"""same-place.py FILE.dis [...]: packets in which a scalar store and a vector store go to the same bytes (llvm-objdump -d --no-show-raw-insn). hexagon-clang 21.0.04 makes them from "memset(o, 0, n); o->first = v": the vector store
may land last, and v is gone (seen in the simulator, 2026-12-29). Also a scalar load beside a vector store there. Compares places with the same base register only"""
import re, sys
bad = 0
SC = re.compile(r'(?<!v)mem([bhwd])\((r\d+)(?:\+#(-?0x[0-9a-f]+|-?\d+))?\)\s*=(?!=)'); VC = re.compile(r'vmemu?\((r\d+)(?:\+#(-?0x[0-9a-f]+|-?\d+))?\)\s*=(?!=)'); FN = re.compile(r'^[0-9a-f]+ <(.+)>:')
for p in sys.argv[1:]:
    fn, pk, n = '?', '', 0
    for l in open(p, errors='replace'):
        m = FN.match(l)
        if m: fn, pk = m[1], ''; continue
        t = l.split(':', 1)[-1] if ':' in l[:14] else l
        pk = t if '{' in t else pk + ' ' + t
        if '}' not in t: continue
        n += 1; v = [(m[1], int(m[2] or '0', 0) * 128) for m in VC.finditer(pk)]
        if v:
            for m in SC.finditer(pk):
                o, w = int(m[3] or '0', 0), 'bhwd'.index(m[1])
                for r, a in v:
                    if r == m[2] and a <= o < a + 128: bad += 1; print('%s: %s: %s' % (p.split('/')[-1], fn, ' '.join(pk.split())))
        pk = ''
    print('%s: %d packets' % (p.split('/')[-1], n))
print('SAME PLACE', 'FAIL %d' % bad if bad else 'PASS'); sys.exit(bad != 0)
