"""stack.py DIS PREFIX [LIMIT]: the deepest stack use of every function whose name starts with PREFIX, from hexagon-llvm-objdump -d of the library, calls included. The engine's workers have 16,384 bytes; LIMIT (12,288) leaves room for the callers. Calls through pointers are not followed."""
import re, sys
fr, calls, name, k = {}, {}, {}, None # by address: files may have static functions of the same name
for l in open(sys.argv[1]):
    m = re.match(r'([0-9a-f]+) <(.+)>:', l)
    if m: k = int(m[1], 16); name[k] = m[2]; fr[k] = [0, 0]; calls[k] = set(); continue
    if not k: continue
    m = re.search(r'allocframe\((?:r29,\s*)?#+(0x[0-9a-f]+|\d+)\)', l)
    if m: fr[k][0] = max(fr[k][0], int(m[1], 0) + 8)
    for m in re.finditer(r'r29 = add\((?:r29|r30),\s*#+-(0x[0-9a-f]+|\d+)\)', l): fr[k][1] = max(fr[k][1], int(m[1], 0))
    m = re.search(r'\b(?:call|jump)(?::\w+)? 0x([0-9a-f]+) <[^>+]+>', l) or re.search(r'\bcall\b.*0x([0-9a-f]+) <[^>+]+>', l)
    if m and int(m[1], 16) != k: calls[k].add(int(m[1], 16))
memo = {}
def deep(f, path=()):
    if f not in fr or f in path: return 0
    if f not in memo: memo[f] = sum(fr[f]) + max([deep(g, path + (f,)) for g in calls[f]] + [0])
    return memo[f]
lim = int(sys.argv[3]) if len(sys.argv) > 3 else 12288; L = sorted(((deep(f), sum(fr[f]), name[f]) for f in fr if name[f].startswith(sys.argv[2])), reverse=True); assert L, 'no such functions'
for d, own, f in L[:12]: print(f'{d:6} bytes with calls, {own:6} own  {f}{"   TOO MUCH" if d > lim else ""}')
bad = [f for d, _, f in L if d > lim]; print(f'STACK {"FAIL "+", ".join(bad) if bad else "PASS"}: {len(L)} functions, limit {lim}'); sys.exit(bool(bad))
