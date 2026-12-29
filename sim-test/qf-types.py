#!/usr/bin/env python3
"""qf-types.py DISASSEMBLY [NAMES]: finds places where the compiler reads a vector register in another float format than the one it was written in: qf32 as sf, qf16 as hf, or the other way round.
Hexagon-clang 21.0.04 did so for v79 on the way out of an overlapped loop after exactly two rounds (gated_gelu, 2026-12-27): Gemma 4 E2B's layer inputs, 256 wide, had a wrong first vector, and nothing reported it.
DISASSEMBLY: hexagon-llvm-objdump -d --no-show-raw-insn of a library. NAMES: only functions that match. Follows every way through a function; registers from memory have no known format. 0: none found, 1: found."""
import re, sys
BAD = {('qf32', 'sf'), ('sf', 'qf32'), ('qf16', 'hf'), ('hf', 'qf16')}; F = ('qf32', 'qf16', 'sf', 'hf')
head = re.compile(r'^([0-9a-f]+) <([^>]+)>:'); line = re.compile(r'^\s*([0-9a-f]+):\s*(.*)$'); reg = re.compile(r'\bv(\d+)(?::(\d+))?(?:\.(\w+))?'); target = re.compile(r'(?:jump|loop0|loop1)[^0]*0x([0-9a-f]+)')
def nums(a, b): return (int(a), int(b)) if b else (int(a),)
def packets(ls):
    p = []; out = []
    for at, t in ls:
        end = '}' in t; t = t.replace('{', '').replace('}', '').strip()
        p += [(at, x.strip()) for x in t.split(';') if x.strip()]
        if end: out.append(p); p = []
    return out
def check(name, ls):
    ps = packets(ls)
    if not ps: return []
    start = {}; info = []
    for i, p in enumerate(ps):
        for at, _ in p: start[at] = i
        uses = []; defs = []; p_of = []; to = []; stop = False; ends = ''
        for at, t in p:
            m = target.search(t); cond = t.startswith('if')
            lp = re.search(r'loop([01])\(0x([0-9a-f]+)', t)
            if lp: to.append(('loop' + lp[1], int(lp[2], 16)))
            elif m and 'jump' in t: to.append(('jump', int(m[1], 16))); stop |= not cond
            if 'dealloc_return' in t or 'jumpr' in t: stop |= not cond
            e = re.search(r':endloop([01]+)', t); ends = e[1] if e else ends
            body = t; d = re.match(r'(?:if\s*\([^)]*\)\s*)?v(\d+)(?::(\d+))?(?:\.(\w+))?\s*(\+?=)\s*(.*)$', t)
            if d:
                body = d[5]; ty = d[3] if d[3] in F else None; copy = re.match(r'v(\d+)(?::(\d+))?$', body)
                if d[4] == '=' : defs.append((nums(d[1], d[2]), ty, nums(copy[1], copy[2]) if copy else None, cond, d[3] in ('cur', 'tmp'), at)); p_of.append(re.match(r'if\s*\((!?)(p\d)\)', t))
            for u in reg.finditer(body):
                if u[3] in F: uses.append((at, nums(u[1], u[2]), u[3], t))
        both = {} # if (p) and if (!p) for one register in one packet: together they always write it
        for d, c in zip(defs, p_of):
            if c: both.setdefault((d[0], c[2]), set()).add(c[1])
        defs = [d[:3] + ('first' if c and len(both[d[0], c[2]]) == 2 else d[3],) + d[4:] for d, c in zip(defs, p_of)]
        info.append((uses, defs, to, stop, ends))
    loops = [(i, start.get(a), k[4]) for i, x in enumerate(info) for k, a in x[2] if k[:4] == 'loop'] # where it is set up, its first packet, which of the two
    N = [None] * len(ps); N[0] = [frozenset()] * 32; todo = [0]; hits = {}
    while todo:
        i = todo.pop(); uses, defs, to, stop, ends = info[i]; s = list(N[i])
        now = {r for d in defs if d[4] for r in d[0]}
        for at, rs, ty, t in uses:
            for r in rs:
                if r not in now and any((x, ty) in BAD for x, _ in s[r]): hits[at] = (r, ['%s from %x' % z for z in sorted(s[r])], ty, t)
        old = list(s)
        wrote = [d[5] for d in defs]; seen = set()
        for k0, (rs, ty, copy, cond, _, _) in enumerate(defs):
            for k, r in enumerate(rs):
                new = (frozenset() if copy[k] in now else old[copy[k]]) if copy and len(copy) == len(rs) else frozenset([(ty, wrote[k0])]) if ty else frozenset() # .cur: the copy gets what is loaded in this packet
                if cond == 'first': s[r] = new | (s[r] if r in seen else frozenset()); seen.add(r)
                else: s[r] = old[r] | new if cond else new
        if any(re.match(r'(?:if\s*\([^)]*\)\s*)?callr?\b', t) for _, t in ps[i]): s = [frozenset()] * 32 # what a called function leaves is unknown
        nx = [] if stop else [i + 1]; nx += [start[a] for k, a in to if k == 'jump' and a in start]
        for e in ends: nx += [b for a, b, k in loops if k == e and b is not None and b <= i and a <= b][-1:]
        for n in nx:
            if n is None or n >= len(ps): continue
            if N[n] is None: N[n] = s; todo.append(n)
            else:
                j = [a | b for a, b in zip(N[n], s)]
                if j != N[n]: N[n] = j; todo.append(n)
    return [(name, a) + h for a, h in sorted(hits.items())]
want = re.compile(sys.argv[2]) if len(sys.argv) > 2 else None; name = None; ls = []; found = []; n = 0
def flush():
    global found, n
    if name and ls and (not want or want.search(name)): n += 1; found += check(name, ls)
for l in open(sys.argv[1], errors='replace'):
    m = head.match(l)
    if m: flush(); name = m[2]; ls = []; continue
    m = line.match(l)
    if m: ls.append((int(m[1], 16), m[2]))
flush()
for f, a, r, was, ty, t in found: print('READ AS ANOTHER FORMAT %s %x: v%d is %s, read as %s: %s' % (f, a, r, '/'.join(was), ty, t))
print('QF TYPES %s: %d functions, %d places' % ('FAIL' if found else 'PASS', n, len(found))); sys.exit(1 if found else 0)
