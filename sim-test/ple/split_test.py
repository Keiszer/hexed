"""split_test.py: the engram table in every place a quantizer may put it. Small made-up GGUF files; no DSP, no real model. Run from the root of the source."""
import os, re, struct, subprocess, sys, tempfile
T = tempfile.TemporaryDirectory(); D = T.name; done = bad = 0
s = open('cli/quasar/he_serve.h').read(); i = s.index('static const char *hx_table('); open(D+'/hx_table.inc', 'w').write(s[i:s.index('\n}\n', i)+3])
subprocess.run(['gcc', '-std=gnu11', '-O1', '-g', '-Wall', '-Wextra', '-Wno-format-truncation', '-fsanitize=address,undefined', '-I'+D, '-Icandidate/engine/sc2', 'sim-test/ple/split_tool.c', 'candidate/engine/sc2/sc3_ple_host.c', '-o', D+'/tool', '-lm'], check=True)
def run(*a): r = subprocess.run([D+'/tool', *a], capture_output=True, text=True, errors='replace', timeout=60); assert 'Sanitizer' not in r.stderr, r.stderr[:2000]; return r.stdout.strip()
def check(what, ok, *seen):
    global done, bad; done += 1
    if not ok: bad += 1; print('FAIL', what, *[str(x)[:400] for x in seen])
ROWS = 16*7; MOD = [7]*16; OFF = [7*h for h in range(16)]
def keys(mult=(3, 5, 9), off=OFF, mod=MOD, eos=2, drop=(), extra=True, arch='qwen4exp'):
    k = {arch+'.ple.layer_multipliers': ('A', 10, list(mult)), arch+'.ple.head_offsets': ('A', 10, list(off)), arch+'.ple.head_vocab_sizes': ('A', 4, list(mod)), arch+'.ple.eos_token_id': (4, eos), arch+'.ple.ngram_size': (4, 3), arch+'.ple.heads_per_ngram': (4, 8), arch+'.embedding_length_per_layer_input': (4, 128)}
    if extra: k.update({'somebody.quantized_with': (8, 'a tool'), 'somebody.numbers': ('A', 6, [1.5, 2.5]), 'somebody.words': ('A', 8, ['a', 'b']), 'somebody.flag': (7, True)}) # settings nobody here knows
    return {a: b for a, b in k.items() if not any(a.endswith(x) for x in drop)}
F = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
def txt(x): x = x.encode(); return struct.pack('<Q', len(x))+x
def val(t, v): return txt(v) if t == 8 else struct.pack('<'+F[t], v)
def table(seed=1, rows=ROWS, typ=30, name='per_layer_token_embd.weight', dim=128): n = dim*2 if typ == 30 else dim//32*18; return name, (dim, rows), typ, bytes(((i*seed+i//251) % 120 if i % 2 == 0 else 60) if typ == 30 else (i*seed) % 60 for i in range(n*rows))
def other(name, n=64): return name, (n,), 0, struct.pack('<%df' % n, *range(n))
def write(path, kv, tensors, split=None, cut=0, align=None):
    kv = dict(kv)
    if split: kv.update({'split.no': (2, split[0]), 'split.count': (2, split[1]), 'split.tensors.count': (5, split[2])})
    if align: kv['general.alignment'] = (4, align)
    a = align or 32; b = b'GGUF'+struct.pack('<IQQ', 3, len(tensors), len(kv))
    for k, v in kv.items(): b += txt(k)+(struct.pack('<IIQ', 9, v[1], len(v[2]))+b''.join(val(v[1], x) for x in v[2]) if v[0] == 'A' else struct.pack('<I', v[0])+val(*v))
    data = b''
    for n, d, t, x in tensors: data += b'\0'*(-len(data) % a); b += txt(n)+struct.pack('<I', len(d))+struct.pack('<%dQ' % len(d), *d)+struct.pack('<IQ', t, len(data)); data += x
    b += b'\0'*(-len(b) % a)+data; open(path, 'wb').write(b[:len(b)-cut] if cut else b); return path
def folder(n): p = f'{D}/{n}'; os.makedirs(p); return p
def name(d, stem, i, n): return f'{d}/{stem}-{i:05d}-of-{n:05d}.gguf'

d = folder('one'); one = write(d+'/m.gguf', keys(), [other('a'), table(), other('b')]); WANT = run('open', one, one); check('all in one file', WANT.startswith('OK '), WANT); check('found there', run('find', one) == 'FOUND '+one)
d = folder('apart'); m = write(d+'/m.gguf', keys(), [other('a')]); t = write(d+'/anything.gguf', keys(), [table()]); check('a file of its own with settings', run('open', t, m) == WANT and run('find', m) == 'FOUND '+t, run('find', m))
for n, at in ((2, 1), (2, 0), (3, 1), (5, 4), (12, 7)): # parts, and the one with the table
    for alone in (True, False):
        d = folder(f's{n}-{at}-{alone}'); P = [write(name(d, 'some.model-x', i+1, n), keys() if i == 0 else {}, ([] if i == at and alone and i else [other(f't{i}')])+([table()] if i == at else []), (i, n, n)) for i in range(n)]
        check(f'{n} parts, table in part {at+1}{" alone" if alone else ""}: named by any part', all(run('open', a, b) == WANT for a in P for b in P), [run('open', a, P[0]) for a in P]); check('and found by itself', all(run('find', a).startswith('FOUND '+d) for a in P), run('find', P[0]))
d = folder('later'); P = [write(name(d, 'm', i+1, 3), keys() if i == 2 else {}, [table()] if i == 0 else [other(f't{i}')], (i, 3, 3)) for i in range(3)]; check('settings in the last part', run('open', P[0], P[1]) == WANT, run('open', P[0], P[1]))
d = folder('both'); P = [write(name(d, 'm', 1, 2), keys(), [other('a')], (0, 2, 2)), write(name(d, 'm', 2, 2), keys(), [table()], (1, 2, 2))]; check('settings in both, the same', run('open', P[1], P[0]) == WANT); write(P[1], keys(mult=(3, 5, 11)), [table()], (1, 2, 2)); check('settings in both, different', run('open', P[1], P[0]) == '-2 engram table does not belong to this model' and 'REFUSED the engram table of this model cannot' in run('find', P[0]), run('open', P[1], P[0]))
d = folder('two'); A = [write(name(d, 'big', 1, 2), keys(), [other('a')], (0, 2, 2)), write(name(d, 'big', 2, 2), {}, [table()], (1, 2, 2))]; B = [write(name(d, 'small', 1, 2), keys(), [other('a')], (0, 2, 2)), write(name(d, 'small', 2, 2), {}, [table()], (1, 2, 2))]; write(d+'/third.gguf', keys(), [table()])
check('two sets and a third table in one folder: each model takes its own', run('find', A[0]) == 'FOUND '+A[0] and run('find', B[0]) == 'FOUND '+B[0], run('find', A[0])); lone = write(d+'/lone.gguf', keys(), [other('a')]); check('a model without one cannot choose between them', 'more than one in its folder fits' in run('find', lone), run('find', lone))
d = folder('names'); m = write(d+'/m.gguf', keys(), [other('a')]); P = [write(name(d, 'tab', 1, 2), keys(), [other('a')], (0, 2, 2)), write(name(d, 'tab', 2, 2), {}, [table()], (1, 2, 2))]; os.symlink(P[1], d+'/again.gguf'); check('one table seen through both parts of its set is one', run('find', m).startswith('FOUND '+d+'/tab'), run('find', m))
q = write(d+'/iq4nl.gguf', keys(), [table(typ=20)]); check('IQ4_NL', run('open', q, m).startswith('OK ') and run('open', q, m) != WANT); a = write(d+'/al.gguf', keys(), [other('a', 5), table()], align=64); check('another alignment', run('open', a, m) == WANT)
# refusals
d = folder('bad'); m = write(d+'/m.gguf', keys(), [other('a')])
def refused(what, want, table_file, model=m): o = run('open', table_file, model); check(what, re.search(want, o) and not o.startswith('OK'), o)
refused('a table without any settings', r'-2 engram settings missing: no layer_multipliers in bare\.gguf', write(d+'/bare.gguf', {}, [table()]))
for x in ('layer_multipliers', 'head_offsets', 'head_vocab_sizes', 'eos_token_id', 'ngram_size', 'heads_per_ngram', 'embedding_length_per_layer_input'): refused('without '+x, f'-2 engram settings missing: no {x} in some', write(d+'/some.gguf', keys(drop=(x,)), [table()]))
refused('a model without settings', '-2 engram settings missing: no layer_multipliers in plain', write(d+'/t.gguf', keys(), [table()]), write(d+'/plain.gguf', {}, [other('a')])); refused('of another model', 'does not belong', write(d+'/t2.gguf', keys(eos=3), [table()])); refused('no table', '-1 no engram table in this file$', m); refused('no GGUF', 'not a GGUF', '/etc/passwd'); refused('nothing there', 'cannot open', d+'/none')
refused('cut short', r'-2 engram table is cut short: c\.gguf', write(d+'/c.gguf', keys(), [table()], cut=300)); refused('too few rows', 'too few rows', write(d+'/r.gguf', keys(), [table(rows=ROWS-1)])); refused('another width', 'unsupported shape', write(d+'/w.gguf', keys(), [table(dim=64)]))
for n, t in (('Q8_0', 8), ('IQ2_XXS', 16), ('number 99', 99)): refused('format '+n, f'has the format {n}; the engine reads IQ4_NL and BF16', write(d+'/f.gguf', keys(), [('per_layer_token_embd.weight', (128, ROWS), t, b'\0'*20000)]))
def pair(stem, first, second, k1=keys(), k2={}): return write(name(d, stem, 1, 2), k1, [other('a')], first), write(name(d, stem, 2, 2), k2, [table()], second)
a, b = pair('gone', (0, 2, 2), (1, 2, 2)); os.unlink(a); refused('part 1 is missing', r'no layer_multipliers in gone-00002-of-00002\.gguf or the other parts of its set that are here', b); a, b = pair('half', (0, 2, 2), (1, 2, 2)); os.unlink(b); refused('the part with the table is missing', 'no engram table in this file or the other parts', a)
for what, x, y in (('another number of tensors', (0, 2, 2), (1, 2, 9)), ('another number of parts', (0, 3, 2), (1, 2, 2)), ('another part number', (1, 2, 2), (1, 2, 2)), ('no number of tensors', (0, 2, 0), (1, 2, 0))): a, b = pair('mix', x, y); refused('parts that do not belong together: '+what, 'engram settings missing', b)
a, b = pair('ok', (0, 2, 2), (1, 2, 2)); os.rename(b, d+'/renamed.gguf'); refused('a part under another name proves nothing', 'engram settings missing', d+'/renamed.gguf'); a, b = pair('strange', (0, 2, 2), (1, 2, 2), k1=keys(mult=(1, 2, 3))); refused("a set's table with the settings of another model", 'does not belong', b)
d = folder('empty'); e = write(d+'/m.gguf', keys(), [other('a')]); write(d+'/bare.gguf', {}, [table()]); write(d+'/x.gguf', keys(eos=9), [table()]); open(d+'/junk.gguf', 'w').write('GGUF'); check('nothing that fits', 'there is none in its folder' in run('find', e), run('find', e))
d = folder('stop'); a = write(name(d, 'm', 1, 2), keys(), [other('a')], (0, 2, 2)); write(name(d, 'm', 2, 2), {}, [table()], (1, 2, 2), cut=100); write(d+'/z.gguf', keys(), [table()]); check('a damaged table of its own is told, not replaced', 'cannot be used: engram table is cut short' in run('find', a), run('find', a))
import random; random.seed(3); whole = open(one, 'rb').read(); d = folder('fuzz')
for i in range(300):
    b = bytearray(whole[:random.choice((len(whole), 900, 400))]); [b.__setitem__(random.randrange(4, min(len(b), 1300)), random.choice((0, 1, 127, 255, random.randrange(256)))) for _ in range(random.randint(1, 5))]; open(d+'/f.gguf', 'wb').write(b); run('open', d+'/f.gguf', random.choice(('-', one)))
check('300 damaged files: no crash', True); print(f'engram table in split files: {done-bad} of {done} checks pass'); sys.exit(bad > 0)
