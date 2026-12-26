"""split_set_test.py: models split into several files, small and made up: the same tensors as in one file, and every refusal names its file. Run from the root of the source."""
import importlib.util, os, random, re, subprocess, sys, tempfile
src = open('sim-test/ple/split_test.py').read(); i, j = src.index('F = {0:'), src.index("d = folder('one')"); T = tempfile.TemporaryDirectory(); D = T.name; done = bad = 0
import struct; ROWS = 16*7; exec(src[i:j])
Q = 'candidate/engine/sc2'; subprocess.run(['gcc', '-std=gnu11', '-O1', '-g', '-w', '-fsanitize=address,undefined', '-I'+Q, 'sim-test/load/set_tool.c', Q+'/sc3_repack.c', Q+'/sc2_loader.c', 'cli/model_info.c', '-o', D+'/tool', '-lm', '-lpthread'], check=True)
def run(p): r = subprocess.run([D+'/tool', p], capture_output=True, text=True, errors='replace', timeout=60); assert 'Sanitizer' not in r.stderr, r.stderr[:3000]; return r.stdout
def check(what, ok, *seen):
    global done, bad; done += 1
    if not ok: bad += 1; print('FAIL', what, *[str(x)[:600] for x in seen])
line = lambda o, w: next((l for l in o.split('\n') if l.startswith(w)), '')
random.seed(5); TS = [other(f'blk.{i//4}.t{i}.weight', random.choice((1, 3, 8, 1024, 1025, 5000))) for i in range(24)]; KV = {'general.architecture': (8, 'test'), 'test.block_count': (4, 6)}
d = folder('one'); one = write(d+'/m.gguf', KV, TS); ref = line(run(one), 'OPEN'); check('one file', ref.startswith('OPEN 1 files, 24 tensors') and 'WRONG' not in ref, ref); want = ref.split()[-1]
def cut(stem, sizes, where=None, tensors=TS, **k):
    d = where or folder(stem); n = len(sizes); out = []; at = 0
    for i, z in enumerate(sizes): out.append(write(name(d, stem, i+1, n), KV if i == 0 else {}, tensors[at:at+z], (i, n, len(tensors)), **k)); at += z
    return out
for stem, sizes in (('two', [1, 23]), ('three', [9, 8, 7]), ('empty-first', [0, 12, 12]), ('many', [2]*12)):
    P = cut(stem, sizes); o = [run(p) for p in P]; check(stem+': as one file, whichever part is named', all(line(x, 'OPEN').split()[-1] == want and f'OPEN {len(sizes)} files' in x and line(x, 'FIRST') == 'FIRST '+P[0] and 'INFO 24 of 24' in x for x in o), o[0], o[-1])
P = cut('aligned', [12, 12], align=64); check('another alignment', line(run(P[1]), 'OPEN').split()[-1] == want, run(P[1]))
TT = TS+[table()]; P = cut('table', [10, 14, 1], tensors=TT); o = run(P[0]); check('with the engram table in a part of its own', 'OPEN 3 files, 25 tensors' in o and f'table {ROWS*256},' in o, o); os.unlink(P[2]); o = run(P[0]); check('only the table is missing', 'OPEN 2 files, 24 tensors' in o and 'gone [table-00003-of-00003.gguf]' in o and line(o, 'OPEN').split()[-1] == want, o)
def refused(what, want, p): o = run(p); check(what, re.search(want, line(o, 'REFUSED')) and 'LEFT OVER' not in o, o)
P = cut('tcut', [24, 1], tensors=TT); b = open(P[1], 'rb').read(); open(P[1], 'wb').write(b[:-500]); refused('a table cut short', r'tcut-00002-of-00002\.gguf: the file is cut short', P[0])
P = cut('gone', [8, 8, 8]); os.unlink(P[1]); refused('a missing part', r'gone-00002-of-00003\.gguf: this part of the model is missing', P[0]); o = run(P[2]); check('model_info says which', 'gone [gone-00002-of-00003.gguf]' in o, o)
P = cut('foreign', [8, 8, 8]); write(P[1], {}, TS[8:16], (1, 3, 99)); refused('a part of another set', r'foreign-00002-of-00003\.gguf: it does not belong', P[0]); check('told by model_info, too', 'belongs to another model' in run(P[0]), run(P[0]))
P = cut('order', [8, 8, 8]); write(P[1], {}, TS[8:16], (2, 3, 24)); refused('a part with a wrong number', r'order-00002-of-00003\.gguf: it does not belong', P[0])
P = cut('double', [8, 8, 8]); write(P[2], {}, TS[7:15], (2, 3, 24)); refused('a tensor in two parts', r'double-00003-of-00003\.gguf: it holds a tensor that another part has, too: blk\.\d+\.t\d+\.weight', P[0])
P = cut('short', [8, 8, 8]); b = open(P[1], 'rb').read(); open(P[1], 'wb').write(b[:-30]); refused('a part cut short', r'short-00002-of-00003\.gguf: the file is cut short', P[0]); open(P[1], 'wb').write(b[:100]); refused('cut in its header', r'short-00002-of-00003\.gguf: ', P[2]); open(P[1], 'wb').write(b''); refused('an empty part', r'short-00002-of-00003\.gguf: ', P[0])
P = cut('few', [8, 8, 8]); write(P[2], {}, TS[16:22], (2, 3, 24)); refused('too few tensors in all', 'do not hold as many tensors', P[0]); d = folder('names'); a = write(d+'/renamed.gguf', KV, TS[:8], (0, 3, 24)); refused('a part without its name', r'renamed\.gguf: it is one of several parts', a); a = write(d+'/most.gguf', KV, TS, (0, 2, 25)); check('renamed, only the table elsewhere', 'OPEN 1 files, 24' in run(a), run(a)); a = write(name(d, 'plain', 1, 2), KV, TS); check('only the name looks like a part', 'OPEN 1 files, 24' in run(a), run(a))
whole = [open(p, 'rb').read() for p in cut('fz', [8, 8, 8])]
for i in range(200):
    d2 = D+'/fz'; k = random.randrange(3); b = bytearray(whole[k]); [b.__setitem__(random.randrange(4, 900), random.choice((0, 1, 127, 255, random.randrange(256)))) for _ in range(random.randint(1, 4))]; open(name(d2, 'fz', k+1, 3), 'wb').write(b[:random.choice((len(b), len(b), 700))]); run(name(d2, 'fz', random.randint(1, 3), 3)); open(name(d2, 'fz', k+1, 3), 'wb').write(whole[k])
check('200 damaged sets: no crash', True); print(f'models in several files: {done-bad} of {done} checks pass'); sys.exit(bad > 0)
