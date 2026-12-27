#!/usr/bin/python3 -I
"""start_trace.py TRACE PAUSE REST TOUCH_MB: what --start-trace wrote (he_start.h) for a start with these settings: every part goes through its steps in order, nothing is read, packed or allocated between
the pause and the end of a part's start, nobody else does anything meanwhile, the pauses are as long as asked for, and new memory is not taken faster than allowed."""
import re, sys
f, pause, rest, touch = sys.argv[1], *map(float, sys.argv[2:5]); bad = []
def no(x): bad.append(x)
L = [re.fullmatch(r'\S+ +([\d.]+) s pid (\d+) part (\d+): (.*)', l) for l in open(f).read().splitlines()]
if not L or not all(L): sys.exit('FAIL a line that is none')
L = [(float(m[1]), int(m[3]), m[4]) for m in L]; i = max((k for k, l in enumerate(L) if l[2].startswith('start;')), default=-1); L = L[i:]
if i < 0: no('no beginning')
parts = sorted({p for _, p, w in L if w.startswith('ask the NPU')}); kind = lambda w: next((k for k in ('ask the NPU', 'allocate area', 'read and pack', 'pause', 'create the program', 'map', 'create the queue', 'start the session', 'more areas', 'rest', 'this part has started', 'first request') if w.startswith(k)), None)
order = 'ask the NPU,allocate area,read and pack,pause,create the program,map,create the queue,start the session,more areas,rest,this part has started,first request'.split(','); end = 0
if len(parts) < 2: no('fewer than two parts')
for p in parts:
    mine = [(t, kind(w), w) for t, q, w in L if q == p and kind(w)]; ks = [order.index(k) for _, k, _ in mine]
    if ks != sorted(ks): no(f'part {p}: steps out of order: ' + ', '.join(w for _, _, w in mine)[:300])
    at = lambda k: [t for t, x, _ in mine if x == k]
    for k in ('allocate area', 'read and pack', 'pause', 'create the program', 'map', 'create the queue', 'start the session', 'this part has started', 'first request'):
        if not at(k): no(f'part {p}: no "{k}"')
    if bad: break
    if at('create the program')[0] - at('pause')[0] < pause - .01: no(f'part {p}: pause of {at("create the program")[0] - at("pause")[0]:.2f} s')
    if p != parts[-1] and (not at('rest') or at('this part has started')[0] - at('rest')[0] < rest - .01): no(f'part {p}: no rest of {rest} s')
    if at('ask the NPU')[0] < end: no(f'part {p} began before the one before it had started')
    end = at('this part has started')[0]
    if len(at('allocate area')) != len(at('map')) + (any('work area' in w for t, q, w in L if w.startswith('allocate the shared')) and -1): no(f'part {p}: {len(at("allocate area"))} areas allocated, {len(at("map"))} mapped')
    a = [(t, float(w.rsplit(', ', 1)[1].split()[0])) for t, k, w in mine if k == 'allocate area']
    for (t0, mb), (t1, _) in zip(a, a[1:]):
        if mb > 30 and t1 - t0 < mb / touch * .97 - .005: no(f'part {p}: {mb} MB taken in {t1 - t0:.3f} s')
print('FAIL ' + '; '.join(bad)[:500] if bad else f'ok   the trace: {len(L)} steps, {len(parts)} parts'); sys.exit(bool(bad))
