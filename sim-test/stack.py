"""stack.py DIS PREFIX [LIMIT]: the deepest stack use of every function whose name starts with PREFIX, from hexagon-llvm-objdump -d of the library, calls included. The engine's workers have 16,384 bytes; LIMIT (12,288) leaves room for the callers. Calls through pointers are not followed."""
import re, sys
fr, calls, name, even, k = {}, {}, {}, {}, None # by address: files may have static functions of the same name
for l in open(sys.argv[1]):
    m = re.match(r'([0-9a-f]+) <(.+)>:', l)
    if m: k = int(m[1], 16); name[k] = m[2]; fr[k] = [0, 0]; calls[k] = set(); continue
    if not k: continue
    m = re.search(r'allocframe\((?:r29,\s*)?#+(0x[0-9a-f]+|\d+)\)', l)
    if m: fr[k][0] = max(fr[k][0], int(m[1], 0) + 8)
    for m in re.finditer(r'r29 = add\((?:r29|r30),\s*#+-(0x[0-9a-f]+|\d+)\)', l): fr[k][1] = max(fr[k][1], int(m[1], 0))
    m = re.search(r'r29 = and\(r29,\s*#+-(0x[0-9a-f]+|\d+)\)', l)
    if m: even[k] = max(even.get(k, 8), int(m[1], 0)); assert even[k] in (8, 16, 32, 64, 128, 256), l # vectors in the frame: down to the next multiple
    m = re.search(r'\b(?:call|jump)(?::\w+)? 0x([0-9a-f]+) <[^>+]+>', l) or re.search(r'\bcall\b.*0x([0-9a-f]+) <[^>+]+>', l)
    if m and int(m[1], 16) != k: calls[k].add(int(m[1], 16))
# GO hands work to all threads by a number and does its own share, so by calls alone everybody who starts something would need the stack of everything. Below GO, WORK counts only if the path came through STARTER, the one function that
# starts it. A worker, which never comes through GO, may get any of it. As long as STARTER is not seen calling GO, for example because it was inlined, WORK counts everywhere. sim-test/stack_test.py looks whether the sources still agree
GO, ONLY = 'sc3_tok_phase', {'sc3_pp_hc_run': 'sc3_pph_poll', 'sc3_pp_fa_run': 'sc3_ppa_poll'}
ids = {}
for f, n in name.items(): ids.setdefault(n, []).append(f)
go = set(ids.get(GO, [])); ONLY = {s: w for s, w in ONLY.items() if any(calls[f] & go for f in ids.get(s, []))}
memo = {}
def deep(f, path=(), by=frozenset(), no=frozenset(), sp=0): # by: the starters passed; no: works that cannot be meant here; sp: where the stack is, from a multiple of 256
    if f not in fr or f in path or name[f] in no: return 0
    if name[f] in ONLY: by = by | {name[f]}
    if f in go: no = frozenset(w for s, w in ONLY.items() if s not in by)
    k = f, by, no, sp
    if k not in memo: own = fr[f][0] + (sp - fr[f][0]) % even.get(f, 1) + fr[f][1]; memo[k] = own + max([deep(g, path + (f,), by, no, (sp - own) % 256) for g in calls[f]] + [0])
    return memo[k]
worst = lambda f: max(deep(f, sp=sp) for sp in range(0, 256, 8)) # nobody knows where a thread's stack begins
lim = int(sys.argv[3]) if len(sys.argv) > 3 else 12288; L = sorted(((worst(f), sum(fr[f]), name[f]) for f in fr if name[f].startswith(sys.argv[2])), reverse=True); assert L, 'no such functions'
for d, own, f in L[:12]: print(f'{d:6} bytes with calls, {own:6} own  {f}{"   TOO MUCH" if d > lim else ""}')
bad = [f for d, _, f in L if d > lim]; print(f'STACK {"FAIL "+", ".join(bad) if bad else "PASS"}: {len(L)} functions, limit {lim}'); sys.exit(bool(bad))
