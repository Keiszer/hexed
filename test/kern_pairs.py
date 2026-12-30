"""kern_pairs.py [--write] [m2_impl.c ...]: derive the loader's fast / --compact pairs from docs/kernel-pairs.tsv and check nothing is stale.
Fast = least time; within 3 % (run-to-run noise) the smaller one. Compact = fewest bytes, on a tie the faster one, but only if it saves at least 5 %.
Fails if: a kernel in the source is not in the table, a size or a recorded DSP time differs from it, a smaller kernel was never measured,
or the generated header is out of date."""
import glob, os, re, subprocess, sys, tempfile; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); from hexed_env import need; TREES = need('HEXED_KERNEL_TREES') # glob: folders with kernel sources and run logs
W = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); args = sys.argv[1:]; write = '--write' in args; bad = []
src = [a for a in args if a != '--write'] or sorted(glob.glob(TREES+'/m2/m2_impl.c')+glob.glob(TREES+'/candidate/engine/dsp/gemv_kernels.c'))
text = open(W+'/docs/kernel-pairs.tsv').read(); T = [l.split('\t') for l in text.split('\n') if l and l[0] != '#'][1:]
T = [dict(zip(('fmt', 'type', 'mode', 'bytes', 'native', 'us', 'st'), r)) for r in T]; by = {int(r['mode']): r for r in T}
if len(by) != len(T): bad.append('a mode is listed twice')
known = set(by) | {int(x) for l in text.split('\n') if l.startswith('# retired') or l.startswith('# modes') for x in re.findall(r'\b[67]\d\d\b', l)}
seen = set(); libs = []
for p in src:
    s = re.sub(r'/\*.*?\*/|//[^\n]*', '', open(p).read(), flags=re.S); m = {int(x) for x in re.findall(r'\b(?:mode|m) ?== ?([67]\d\d)\b', s)} | {int(x) for x in re.findall(r'\bC\(([67]\d\d)\)', s)}
    for a, b in re.findall(r'mode ?>= ?([67]\d\d) *&& *(?:w->)?mode ?<= ?([67]\d\d)', s): m |= set(range(int(a), int(b)+1))
    for x in sorted(m-known): bad.append(f'kernel {x} in {os.path.relpath(p, W)} is not in the table')
    if '/m2/' in p: libs.append((len(m), p, m, s))
    seen |= m
# stored sizes, from the DSP source itself
libs.sort(reverse=True); left = {m for m in by if m >= 600}
for _, p, have, s in libs:
  ms = sorted(left & have); left -= have
  if not ms: continue
  f = ''
  for n in ('pk_w', 'pk_b', 'pk_s', 'tiled_tile_bytes'):
    q = re.search(rf'^static (inline )?(__attribute__\(\(always_inline\)\) )?\w+ {n}\([^;]*?\) *\{{', s, re.M)
    if not q: continue
    i = q.start(); e = s.index('{', i); d = 0
    while True:
        d += {'{': 1, '}': -1}.get(s[e], 0); e += 1
        if not d: break
    f += s[i:e]+'\n'
  d = tempfile.mkdtemp(); open(d+'/s.c', 'w').write('#include <stdint.h>\n#include <stdio.h>\n'+f+'int main(){int M[]={'+','.join(map(str, ms))+'};for(unsigned i=0;i<sizeof M/4;i++)printf("%d %llu\\n",M[i],(unsigned long long)tiled_tile_bytes(M[i]));}')
  subprocess.run(['gcc', '-w', '-o', d+'/s', d+'/s.c'], check=True)
  for l in subprocess.check_output([d+'/s'], text=True).split('\n')[:-1]:
    m, b = map(int, l.split())
    if b != 4*int(by[m]['bytes']): bad.append(f'{m}: the kernel stores {b/4:g} bytes per 256 weights, the table says {by[m]["bytes"]}')
eng = re.search(r'^uint32_t sc3_qk_tile_bytes\(.*?^}', open(W+'/candidate/engine/sc2/sc3_session_dsp/sc3_quasar_kern.c').read(), re.M | re.S)[0] # kernels only the engine has
for m, b in ((int(a), int(b)) for a, b in re.findall(r'case (\d+)u: return (\d+)u;', eng)):
    if m in left:
        left.discard(m)
        if b != 4*int(by[m]['bytes']): bad.append(f'{m}: the engine stores {b/4:g} bytes per 256 weights, the table says {by[m]["bytes"]}')
if left: bad.append(f'no source has kernels {sorted(left)}')
# newest recorded time per kernel
got = {}; logs = sorted((p for p in glob.glob(TREES+'/engine/logs/sc3-repack/*/attempts/compare.log') if os.path.exists(os.path.dirname(p)+'/hashes.txt')), key=os.path.getmtime)
for p in logs:
    for fmt, m, us in re.findall(r'^(\S+)(?: compact)? +([5-7]\d\d)\*? .*? (\d+) us \(', open(p).read(), re.M): got[int(m)] = (fmt, us, p)
# kbench4's table (docs/kernel-audit.md, last section) is newer than those logs: every engine kernel in turns in the same memory
A = 'docs/kernel-audit.md'; same = set() # its kernels
for fmt, m, us in re.findall(r'^\| (\w+) \| (\d{3}) \| \d+ \| (\d+) \| [\d.]+ \| \d+ % \|', open(W+'/'+A).read(), re.M): got[int(m)] = (fmt, us, W+'/'+A); same.add(m)
gone = []
for m, (fmt, us, p) in got.items():
    if m not in by: bad.append(f'{m} was measured in {os.path.relpath(p, W)} but is not in the table')
    elif by[m]['us'] != us or by[m]['fmt'] != fmt: bad.append(f'{m}: newest sealed result is {fmt} {us} us, the table says {by[m]["fmt"]} {by[m]["us"]}')
for m, r in by.items():
    if r['us'][0] not in '-~' and m not in got: gone.append(m) # deleted with its work copy: nothing contradicts the time, but nobody can look it up
pairs = []; none = []
for m, r in by.items():
    if r['st'] == 'new' and r['us'] != '-': bad.append(f'{m}: measured, so its status must become use')
for t in dict.fromkeys((r['fmt'], r['type']) for r in T):
    C = [r for r in T if (r['fmt'], r['type']) == t and r['st'] == 'use']; M = [r for r in C if r['us'] != '-'] or C
    if not C: none.append(t[0]); continue
    M = [r for r in M if r['mode'] in same] or M # a time from another series, with another memory and clock, says nothing beside these
    if len(M) > 1 and any(r['us'] == '-' for r in M): bad.append(f'{t[0]}: several kernels, none measured')
    u = lambda r: 0 if r['us'] == '-' else int(r['us'].lstrip('~')); lo = min(map(u, M))
    fast = min((r for r in M if u(r) <= 1.03*lo), key=lambda r: (int(r['bytes']), u(r))); comp = min(M, key=lambda r: (int(r['bytes']), u(r)))
    if int(comp['bytes']) > 0.95*int(fast['bytes']): comp = fast
    for r in C:
        if r['us'] == '-' and int(r['bytes']) < int(comp['bytes']): bad.append(f'{r["mode"]}: smaller than {t[0]}\'s compact kernel but never measured')
    pairs.append((t[1], t[0], fast, comp))
h = '/* GENERATED by test/kern_pairs.py from docs/kernel-pairs.tsv: do not edit. */\nstatic const struct { uint32_t type; const char *name; int fast, compact; uint32_t fast_b, compact_b; } kern_pairs[] = { /* _b: bytes per 256 weights */\n'
h += ''.join(f'    {{{ty}, "{n}", {a["mode"]}, {b["mode"]}, {a["bytes"]}, {b["bytes"]}}},\n' for ty, n, a, b in pairs)+'};\n'
H = W+'/candidate/engine/sc2/sc3_kern_pairs.h'
if write and not bad: open(H, 'w').write(h)
elif not os.path.exists(H) or open(H).read() != h: bad.append('sc3_kern_pairs.h is out of date: run kern_pairs.py --write')
for ty, n, a, b in pairs: print(f'{n:8} native {a["native"]:>4} | fast {a["mode"]} {a["bytes"]:>4} B {a["us"]:>4} us | '+('compact is the same kernel' if a is b else f'compact {b["mode"]} {b["bytes"]:>4} B {b["us"]:>4} us'))
print('built, waiting for a sealed DSP time before they can be picked:', *(f'{r["fmt"]} {m} ({r["bytes"]} B)' for m, r in by.items() if r['st'] == 'new'))
print('no loadable kernel:', ' '.join(none)); print(f'{len(src)} sources, {len(logs)} sealed logs, {len(got)} measured kernels')
if gone: print('times whose log is gone:', *gone)
for x in bad: print('STALE', x)
print('KERNEL PAIRS', 'FAIL' if bad else 'PASS'); sys.exit(bool(bad))
