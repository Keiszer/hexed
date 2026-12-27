#!/usr/bin/env python3
"""loops.py LIB.dis [--least BYTES] [--known FILE] [--all]: hardware loops of a finished library that lie where the X2's DSP has been seen to end loops wrongly (docs/development.md, "Loops the DSP does not
always end correctly"; sim-test/iq3/place.py). LIB.dis: hexagon-llvm-objdump -d --no-show-raw-insn.
  BAD   the loop spans two 4 KB pages AND its last packet begins on a 128-byte line: the place in which sc3_iq3_762 crashed. Exit code 1.
  LINE  only the line: where add_squares failed in 7 of 11 passes, inside one page. Listed; an error with --strict (what build_sc3_session.sh asks for).
  NEAR  spans two pages, last packet elsewhere: a shift of the code by so many bytes makes it BAD (functions move in steps of 16 or 32 bytes).
Only innermost vector loops of at least --least bytes (128) count: the faults were seen in long, dense ones. --known: names, one a line, that may be BAD without an error (say why in the file).
No such loop at all is always an error, with --some fewer than 100: then the file was not read rightly (an empty one passed until 2026-12-27). --selftest: four made-up places."""
import re, sys
def loops(lines):
    fn, pk, start, out, end = '', [], None, [], False
    for l in lines:
        m = re.match(r'^([0-9a-f]+) <(.+)>:', l)
        if m: fn, pk, start = m[2], [], None; continue
        m = re.match(r'^\s*([0-9a-f]+):\s+(.*)', l)
        if not m: continue
        a, t = int(m[1], 16), m[2]
        if start is None: start, txt = a, ''
        txt += t + ';'
        if '}' in t:
            pk.append((start, a + 4, txt)); start = None
            if ':endloop0' in t: out.append((fn, pk))
    for fn, pk in out:
        e = next(i for i, p in enumerate(pk) if ':endloop0' in p[2] and p not in done(fn)); done(fn).append(pk[e]); at = None
        for i in range(e, -1, -1):
            m = re.search(r'loop0\(0x([0-9a-f]+)', pk[i][2])
            if m and int(m[1], 16) <= pk[e][0]: at = int(m[1], 16); break
        if at is None: yield fn, None, pk[e][0], pk[e][1], 0, 0; continue
        body = [p for p in pk[:e + 1] if p[0] >= at]; yield fn, at, pk[e][0], pk[e][1], len(body), sum(bool(re.search(r'\bv\d+', p[2])) for p in body)
_d = {}
def done(fn): return _d.setdefault(fn, [])
def kind(at, last, end): two, line = at >> 12 != (end - 1) >> 12, last % 128 == 0; return 'BAD' if two and line else 'LINE' if line else 'NEAR' if two else ''
def main(v):
    if v[:1] == ['--selftest']:
        T = [(0xd7c40, 0xd8000, 0xd8008, 'BAD'), (0x1000, 0x1180, 0x1190, 'LINE'), (0x1f00, 0x2010, 0x2020, 'NEAR'), (0x1000, 0x1190, 0x11a0, '')]; ok = all(kind(*t[:3]) == t[3] for t in T); print('SELFTEST', 'PASS' if ok else 'FAIL'); return not ok
    opt = lambda n, d: v[v.index(n) + 1] if n in v else d; least = int(opt('--least', '128')); known = {l.split()[0] for l in open(opt('--known', '/dev/null')) if l.strip() and l[0] != '#'}; n = 0; R = []
    for fn, at, last, end, np, nv in loops(open(v[0], errors='replace')):
        if at is None: R.append(('START?', fn, 0, last, end, 0)); continue
        if nv * 2 < np or end - at < least: continue
        n += 1; k = kind(at, last, end)
        if k: R.append((k, fn, at, last, end, np))
    for k in ('BAD', 'LINE', 'NEAR', 'START?'):
        for r in sorted((r for r in R if r[0] == k), key=lambda r: r[2] - r[4]):
            if k in ('BAD', 'LINE') or '--all' in v: print(f'{k:6} {r[1]:32} {r[2]:x}..{r[4]:x} {r[4] - r[2]:5} bytes {r[5]:4} packets' + (f', BAD if moved by +{-r[3] % 128}' if k == 'NEAR' else '') + (' (known)' if r[1] in known and k == 'BAD' else ''))
    bad = [r for r in R if (r[0] == 'BAD' or r[0] == 'LINE' and '--strict' in v) and r[1] not in known]; c = lambda k: sum(r[0] == k for r in R)
    bad = bad or n < (100 if '--some' in v else 1); print(f'LOOPS {"FAIL" if bad else "PASS"}: {n} long vector loops, {c("BAD")} BAD, {c("LINE")} on a line only, {c("NEAR")} over two pages only, {c("START?")} without a visible start'); return bool(bad)
sys.exit(main(sys.argv[1:]))
