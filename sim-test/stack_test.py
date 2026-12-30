"""stack_test.py: what stack.py makes of small made-up libraries, and whether the engine's sources still start the two works from one place only, as it assumes. No DSP, no simulator."""
import os, re, subprocess, sys, tempfile
H = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(H, '../candidate/engine/sc2/sc3_session_dsp'); bad = 0
def ck(ok, what):
    global bad
    if not ok: bad += 1; print('FAIL', what)
def depth(funcs, root, tool=None): # {name: (own bytes, [called], its frame begins at a multiple of this)} -> bytes with calls of root
    at = {n: 0x1000 * (i + 1) for i, n in enumerate(funcs)}; t = ''
    for n, (own, to, *ev) in funcs.items(): t += f'{at[n]:08x} <{n}>:\n' + (f'  {at[n]:x}: {{ allocframe(#0x{own - 8:x}) }}\n' if own else '') + (f'  {at[n] + 2:x}: {{ r29 = and(r29,#-0x{ev[0]:x}) }}\n' if ev else '') + ''.join(f'  {at[n] + 4:x}: {{ call 0x{at[c]:x} <{c}> }}\n' for c in to)
    with tempfile.NamedTemporaryFile('w', suffix='.dis') as f:
        f.write(t); f.flush(); o = subprocess.run([sys.executable, '-I', tool or H + '/stack.py', f.name, '', '99999'], capture_output=True, text=True).stdout
    return int(re.search(r'(\d+) bytes with calls, +\d+ own  ' + root + r'\b', o)[1])
base = {'top': (104, ['steps', 'sc3_pp_hc_run', 'sc3_pp_fa_run']), 'steps': (208, ['sc3_tok_phase']), 'sc3_pp_hc_run': (48, ['sc3_tok_phase']), 'sc3_pp_fa_run': (56, ['sc3_tok_phase']), 'sc3_tok_phase': (16, ['share']), 'worker': (24, ['share']),
        'share': (32, ['sc3_pph_poll', 'sc3_ppa_poll', 'other']), 'sc3_pph_poll': (4000, []), 'sc3_ppa_poll': (3000, []), 'other': (1000, [])}
def tests(tool=None):
    d = lambda f, r: depth(f, r, tool); r = []
    r += [d(base, 'steps') == 208 + 16 + 32 + 1000, d(base, 'sc3_pp_hc_run') == 48 + 16 + 32 + 4000, d(base, 'sc3_pp_fa_run') == 56 + 16 + 32 + 3000, d(base, 'top') == 104 + 48 + 48 + 4000, d(base, 'worker') == 24 + 32 + 4000]
    more = dict(base, steps=(208, ['sc3_tok_phase', 'sc3_pp_hc_run'])); r += [d(more, 'steps') == 208 + 48 + 48 + 4000] # the steps begin to use the mixes
    gone = {k: v for k, v in base.items() if k != 'sc3_pp_hc_run'}; gone['top'] = (104, ['steps', 'sc3_pp_fa_run', 'sc3_tok_phase']); r += [d(gone, 'steps') == 208 + 48 + 4000] # inlined: nobody knows who starts it
    left = dict(base, sc3_pp_hc_run=(48, [])); r += [d(left, 'steps') == 208 + 48 + 4000] # a leftover that starts nothing
    both = dict(base, sc3_pp_fa_run=(56, ['sc3_tok_phase', 'sc3_pp_hc_run'])); r += [d(both, 'sc3_pp_fa_run') == 56 + 48 + 48 + 4000]
    line = {'a': (136, ['b'], 128), 'b': (264, ['c'], 128), 'c': (40, [])}; r += [d(line, 'a') == 136 + 120 + 264 + 120 + 40, d(line, 'b') == 264 + 120 + 40, d(line, 'c') == 40] # b begins 0 past a multiple, so its 264 are always 120 short of the next
    far = {'a': (128, ['b'], 128), 'b': (256, ['c'], 128), 'c': (40, [])}; r += [d(far, 'a') == 128 + 120 + 256 + 40]
    odd = {'a': (128, ['b'], 128), 'b': (40, ['c']), 'c': (264, [], 128)}; r += [d(odd, 'a') == 128 + 120 + 40 + 264 + 80]
    wide = {'a': (8, ['b'], 256), 'b': (8, [], 32)}; r += [d(wide, 'a') == 8 + 248 + 8 + 24]
    two = {'a': (8, ['b'], 256), 'b': (128, ['c']), 'c': (8, [], 256)}; r += [d(two, 'a') == 8 + 248 + 128 + 8 + 120]
    return r
for i, ok in enumerate(tests()): ck(ok, f'made-up library {i}')
src = {f: open(os.path.join(D, f)).read() for f in os.listdir(D) if f.endswith(('.c', '.h', '.inc'))}
for poll, share, kind, starter in (('sc3_pph_poll', 'sc3_pp_hc_share', 50, 'sc3_pp_hc_run'), ('sc3_ppa_poll', 'sc3_pp_fa_share', 51, 'sc3_pp_fa_run')):
    n = {k: [(f, m.start()) for f, t in src.items() for m in re.finditer(k, t)] for k in (rf'\b{poll}\(', rf'\b{share}\(', rf'sc3_tok_phase\([^;]*?\b{kind}u?\b')}
    calls = [x for x in n[rf'\b{poll}\('] if not re.search(rf'(int|\*)\s*$', src[x[0]][:x[1]])]; ck(len(calls) == 1, f'{poll} is called from {len(calls)} places: {calls}')
    s = [x for x in n[rf'\b{share}\('] if re.search(r'return $', src[x[0]][:x[1]])]; ck(len(s) == 1 and f'if (kind == {kind}u) return {share}(' in src[s[0][0]], f'{share} is not work {kind} alone')
    g = n[rf'sc3_tok_phase\([^;]*?\b{kind}u?\b']; ck(len(g) == 1, f'work {kind} is started from {len(g)} places')
    if len(g) == 1: t = src[g[0][0]][:g[0][1]]; f = re.findall(r'^(?:static |__attribute__\(\(\w+\)\) )*\w+ (\w+)\([^;]*\) \{', t, re.M); ck(f and f[-1] == starter, f'work {kind} is started by {f[-1:]}, not {starter}')
odd = [(f, m[0]) for f, t in src.items() for m in re.finditer(r'sc3_tok_phase\(\w+, (?!\d+u\))[^)]*\)', t) if 'uint32_t kind' not in m[0]]; ck(not odd, f'work started by a number the test cannot read: {odd}')
s = open(H + '/stack.py').read(); seen = 0; F = [("if s not in by", "if True"), ("if s not in by", "if False"), ("if name[f] in ONLY: by = by | {name[f]}", "pass"), ("if any(calls[f] & go for f in ids.get(s, []))", "if s in ids"), ("if any(calls[f] & go for f in ids.get(s, []))", ""), ("k = f, by, no, sp", "k = f, sp"), ("k = f, by, no, sp", "k = f, by, no"), ("% even.get(f, 1)", "% 1"), ("(sp - own) % 256", "0 if f in even else sp"), ("(sp - own) % 256", "(sp - own) % 128"), ("range(0, 256, 8)", "(0,)")]
for a, b in F:
    assert s.count(a) == 1, a
    with tempfile.NamedTemporaryFile('w', suffix='.py') as f:
        f.write(s.replace(a, b)); f.flush()
        try: ok = all(tests(f.name))
        except Exception: ok = False
    seen += not ok; ok and print('not noticed:', a, '->', b)
ck(seen == len(F), f'{seen} of {len(F)} planted faults seen'); print('STACK TEST', 'FAIL' if bad else f'PASS: {seen} of {len(F)} planted faults seen'); sys.exit(bool(bad))
