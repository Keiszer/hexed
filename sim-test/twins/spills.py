"""spills.py LIB.dis: vector registers that go to the stack in a function that can hand its thread over (a call of sc3_share_yield, or of a function that can), and what they hold. A qf32 value loses bits on its way
through memory (measured on v79, 2026-12-27: xbench kind 6). Saved only where the thread waits, a sum then depends on the time. For every such function: stores of a vector whose last definition above is a qf32 result.
--all: every function with such a store, hand-over or not: the result is then wrong in the last digits, but always the same."""
import re, sys
fn = {}; k = None
for l in open(sys.argv[1], errors='replace'):
    m = re.match(r'^([0-9a-f]+) <(.+)>:', l)
    if m: k = m[2]; fn[k] = []; continue
    m = re.match(r'^\s*([0-9a-f]+):\s+(.*)', l)
    if k and m: fn[k].append((int(m[1], 16), m[2]))
if sum(map(len, fn.values())) < 1000: sys.exit('SPILLS FAIL: no library read from ' + sys.argv[1])
hands = {'sc3_share_yield'}; more = True
while more:
    more = False
    for f, L in fn.items():
        if f not in hands and any(re.search(r'\bcall\b.*<(%s)>' % '|'.join(map(re.escape, hands)), t) for _, t in L): hands.add(f); more = True
every = '--all' in sys.argv; tot = 0
for f in sorted(fn if every else hands - {'sc3_share_yield'}):
    L = fn[f]; out = []; calls = [i for i, (a, t) in enumerate(L) if re.search(r'\bcall\b', t)]; hc = [i for i in calls if re.search(r'<(%s)>' % '|'.join(map(re.escape, hands)), L[i][1])]
    for i, (a, t) in enumerate(L):
        m = re.search(r'vmem\((r29|r30)[^)]*\)(?::nt)?\s*=\s*v(\d+)(\.new)?', t)
        if not m: continue
        v = m[2]; d = None
        for j in range(i if m[3] else i - 1, max(-1, i - 1500), -1):
            u = L[j][1]
            if j != i or m[3]:
                if re.search(r'\bv%s(\.\w+)?\s*[|+]?=' % v, u) or any(int(x) <= int(v) <= int(y) or int(y) <= int(v) <= int(x) for x, y in re.findall(r'\bv(\d+):(\d+)(?:\.\w+)?\s*\+?=', u)): d = u; break
        if d and re.search(r'qf32\s*=|qf32\s*\+=|\.qf32=', d): out.append((a, v, d.strip('{} \t'), min((abs(i - c) for c in hc), default=-1)))
    tot += len(out)
    if every and not out: continue
    print(f'{f}: {len(hc)} hand-overs, {sum("vmem(r29" in t or "vmem(r30" in t for _, t in L)} vector moves on the stack, {len(out)} stores of qf32')
    for a, v, d, n in out[:6]: print(f'    {a:x} v{v} from "{d}", {n} instructions from a hand-over')
print('SPILLS', tot)
