"""loops.py FILE.i...: every loop of the compiled library (preprocessed, with SC3_TWINS) that waits for something another thread does, and whether it hands over (sc3_share_yield). Fails if one does not, unless it runs
on the session's own thread only, which never carries two shares (sc3_p3_pool_init). Then takes the hand-over out of every such loop, one after the other: each must be found. Made by loops.sh."""
import bisect, os, re, sys
def close(s, i, a, b):
    d = 0
    while True:
        c = s[i]
        if c == '"' or (c == "'" and not s[i-1].isalnum()):
            q = c; i += 1
            while s[i] != q: i += 2 if s[i] == '\\' else 1
        elif c == a: d += 1
        elif c == b:
            d -= 1
            if d == 0: return i
        i += 1
def stmt(s, i): # end of the statement that begins at i
    while s[i].isspace(): i += 1
    if s[i] == '{': return close(s, i, '{', '}') + 1
    m = re.compile(r'(if|for|while)\s*\(').match(s, i)
    if m:
        e = stmt(s, close(s, m.end() - 1, '(', ')') + 1)
        k = re.compile(r'\s*else\b').match(s, e) if m[1] == 'if' else None
        return stmt(s, k.end()) if k else e
    m = re.compile(r'do\b').match(s, i)
    if m: return s.index(';', stmt(s, m.end())) + 1
    d = 0
    while True:
        c = s[i]
        if c == '"':
            i += 1
            while s[i] != '"': i += 2 if s[i] == '\\' else 1
        elif c in '({[': d += 1
        elif c in ')}]': d -= 1
        elif c == ';' and d == 0: return i + 1
        i += 1
# the session's own thread: it waits for its workers, or for the host. sc3_hmx_prefill.c: Qwen3 only, threads of its own
OWN = {'sc3_m5_pool_quiesce', 'sc3_process', 'engine_iface_session_stop', 'engine_iface_close'}; Y = 'sc3_share_yield()'
def load(f):
    out = []; cur = ('?', 0); ours = False
    for l in open(f, errors='replace'):
        m = re.match(r'# (\d+) "([^"]*)"', l)
        if m: cur = (os.path.basename(m[2]), int(m[1])); ours = '/sc3_session_dsp/' in m[2] or '/engine/dsp/' in m[2]; continue
        out.append((l, cur, ours)); cur = (cur[0], cur[1] + 1)
    return out
def loops(s, starts, at):
    fn = [(m.start(), m[1]) for m in re.finditer(r'^[A-Za-z_][^;{}=\n#]*?\b(\w+)\([^;{}]*\)\s*\{', s, re.M)]; fs = [a for a, _ in fn]
    for m in re.finditer(r'\b(while|for)\s*\(', s):
        k = bisect.bisect(starts, m.start()) - 1
        if not at[k][1]: continue
        e = close(s, m.end() - 1, '(', ')'); cond = s[m.end():e]; b = stmt(s, e + 1); body = s[e + 1:b]; whole = cond + body
        endless = re.fullmatch(r'\s*(;\s*;|1u?|;\s*;[^;]*)\s*', cond) is not None
        if not ((m[1] == 'while' and re.search(r'atomic_load|compare_exchange_strong', cond)) or (m[1] == 'while' and '_poll(' in cond) or ((endless or m[1] == 'while') and 'pause(' in body)): continue
        g = fn[bisect.bisect(fs, m.start()) - 1][1]
        yield at[k][0], g, cond, m.end(), b, Y in whole
def bad(L): return [(c, g, ' '.join(cond.split())[:110]) for c, g, cond, a, b, y in L if not y and 'pool_done' not in cond and g not in OWN]
n = own = faults = found = 0; wrong = []; files = {}
for f in sys.argv[1:]:
    if 'hmx_prefill' in f: continue
    out = load(f); starts = []; k = 0
    for l, _, _ in out: starts.append(k); k += len(l)
    s = ''.join(l for l, _, _ in out); at = [(c, o) for _, c, o in out]; L = list(loops(s, starts, at)); wrong += bad(L); n += len(L); own += sum(not x[5] for x in L)
    for c, g, cond, a, b, y in L:
        if not y: continue
        files.setdefault(c[0], []).append(f'{g}:{c[1]}'); t = s[:a] + s[a:b].replace(Y, '((void) 0)     ') + s[b:]; faults += 1; found += any(x[0] == c and x[1] == g for x in bad(loops(t, starts, at)))
for k, v in sorted(files.items()): print(f'{k}: {len(v)} waits hand over: {" ".join(sorted(set(v)))}')
for c, g, cond in wrong: print(f'NO HAND-OVER {c[0]}:{c[1]} {g}: {cond}')
print(f'{n} waiting loops, {own} on the session\'s own thread; {found} of {faults} taken out are found'); ok = not wrong and n > 30 and faults > 12 and found == faults; print('WAITS', 'PASS' if ok else 'FAIL'); sys.exit(not ok)
