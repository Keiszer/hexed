"""brew_test.py BUILD LLAMA_QUANTIZE GGUF_PY [F16_MODEL]: hexed brew has to write the same bytes as llama.cpp's llama-quantize. Most of it runs on a tiny
model made here (random weights); with F16_MODEL also on a real one. Needs numpy."""
import filecmp, fcntl, os, re, shutil, signal, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
B, Q = map(os.path.abspath, sys.argv[1:3]); sys.path.insert(0, sys.argv[3]); REAL = sys.argv[4] if len(sys.argv) > 4 else None
import numpy as np, gguf
T = tempfile.TemporaryDirectory(); D = T.name; done = bad = 0; os.makedirs(D+'/run')
def check(what, ok, *seen):
    global done, bad; done += 1
    if not ok: bad += 1; print(f'FAIL brew: {what} '+' '.join(str(x)[:900] for x in seen), flush=True)
ENV = {'HOME': D, 'PATH': '/usr/bin', 'XDG_RUNTIME_DIR': D+'/run'}
def brew(*a, env=None, **k): r = subprocess.run([B+'/hexed', 'brew', *a], capture_output=True, text=True, env=env or ENV, stdin=subprocess.DEVNULL, timeout=300, **k); return r.returncode, r.stdout, r.stderr
def theirs(*a): r = subprocess.run([Q, *a], capture_output=True, text=True, cwd=D, timeout=300); return r.returncode, (r.stdout+r.stderr)[-600:]
rng = np.random.default_rng(1); E, L, V = 256, 4, 320
def tensors():
    yield 'token_embd.weight', (V, E); yield 'output_norm.weight', (E,); yield 'output.weight', (V, E)
    for i in range(L):
        for n, s in (('attn_norm', (E,)), ('ffn_norm', (E,)), ('attn_q_norm', (64,)), ('attn_k_norm', (64,)), ('attn_q', (E, E)), ('attn_k', (128, E)), ('attn_v', (128, E)), ('attn_output', (E, E)), ('ffn_gate', (512, E)), ('ffn_up', (512, E)), ('ffn_down', (E, 512))): yield f'blk.{i}.{n}.weight', s
W = {n: (rng.standard_normal(s)*.05).astype(np.float32) for n, s in tensors()}
def model(path, dtype=np.float16, drop=()):
    w = gguf.GGUFWriter(path, 'qwen3'); w.add_name('Tiny'); w.add_block_count(L); w.add_context_length(512); w.add_embedding_length(E); w.add_feed_forward_length(512); w.add_head_count(4); w.add_head_count_kv(2); w.add_key_length(64); w.add_value_length(64); w.add_rope_freq_base(1e6); w.add_layer_norm_rms_eps(1e-6); w.add_file_type(1)
    w.add_tokenizer_model('gpt2'); w.add_tokenizer_pre('qwen2'); w.add_token_list([f't{i}' for i in range(V)]); w.add_token_types([1]*V); w.add_token_merges(['t 1']); w.add_eos_token_id(1)
    for n, a in W.items():
        if n not in drop: w.add_tensor(n, a.astype(dtype) if a.ndim > 1 else a)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
def matrix(path, scale=1, names=None):
    w = gguf.GGUFWriter(path, 'none'); w.add_string('general.type', 'imatrix'); w.add_array('imatrix.datasets', ['some/folder/words.txt']); w.add_uint32('imatrix.chunk_count', 7); w.add_uint32('imatrix.chunk_size', 512); r = np.random.default_rng(2)
    for n, a in W.items():
        if a.ndim > 1 and n != 'token_embd.weight': k = names(n) if names else n; w.add_tensor(k+'.in_sum2', (r.random((1, a.shape[1]*scale))*9+.01).astype(np.float32)); w.add_tensor(k+'.counts', np.array([[7.]], np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
S = D+'/src'; os.makedirs(S); M = S+'/Tiny-F16.gguf'; model(M); X = D+'/m.gguf'; matrix(X)
free = 'Q4_0 Q4_1 Q5_0 Q5_1 Q8_0 Q2_K Q3_K_S Q3_K_M Q3_K_L Q4_K_S Q4_K_M Q5_K_S Q5_K_M Q6_K IQ3_S IQ3_M IQ4_XS IQ4_NL TQ1_0 TQ2_0 BF16 F16'.split(); need = 'Q2_K_S IQ1_S IQ1_M IQ2_XXS IQ2_XS IQ2_S IQ2_M IQ3_XXS IQ3_XS'.split()
def one(j):
    t, m = j; a, b = f'{D}/a-{t}-{m}.gguf', f'{D}/b-{t}-{m}.gguf'; e = {**ENV, 'XDG_RUNTIME_DIR': f'{D}/run-{t}-{m}'}; os.makedirs(e['XDG_RUNTIME_DIR']) # the lock against a second brew is tested below
    x = brew(M, '--quant', t.lower(), '--out', a, '--threads', '2', *(['--imatrix', X] if m else []), env=e); y = theirs(*(['--imatrix', X] if m else []), M, b, t, '2')
    return t, m, x, y, os.path.exists(a) and os.path.exists(b) and filecmp.cmp(a, b, shallow=False)
with ThreadPoolExecutor(3) as ex:
    for t, m, x, y, same in ex.map(one, [(t, 0) for t in free]+[(t, 1) for t in free+need]): check(f'{t}{" with a matrix" if m else ""}: the same bytes', x[0] == 0 and y[0] == 0 and same, x, y)
check('the source is unchanged', os.listdir(S) == ['Tiny-F16.gguf']); check('no part is left', not [f for f in os.listdir(D) if f.endswith('.part')])
for t in need: r = brew(M, '--quant', t); check(f'{t} asks for a matrix', r[0] == 2 and 'needs an importance matrix' in r[2], r)
r = brew(M, '--quant', 'Q4_K'); check('name and place', r[0] == 0 and os.path.exists(S+'/Tiny-Q4_K_M.gguf') and 'wrote ' in r[1] and 'cannot run it' in r[1], r); r = brew(M, '--quant', 'Q4_K_M'); check('nothing is overwritten', r[0] == 2 and 'there already' in r[2], r)
r = brew(M, '--quant', 'IQ3_S', '--dry-run'); check('the plan', r[0] == 0 and 'IQ3_S' in r[1] and '->' in r[1] and not os.path.exists(S+'/Tiny-IQ3_S.gguf') and 'without an importance matrix' in r[2], r)
shutil.copy(X, S+'/imatrix.gguf'); r = brew(M, '--quant', 'IQ2_XXS', '--out', D+'/z.gguf'); check('a matrix beside the model is used and named', r[0] == 0 and 'beside the model' in r[2], r); os.unlink(S+'/imatrix.gguf')
r = brew(M, '--quant', 'Q4_K_M', '--tensor-type', 'attn_v=q8_0', '--tensor-type', 'token_embd=f16', '--out', D+'/t1.gguf'); y = theirs('--tensor-type', 'attn_v=q8_0', '--tensor-type', 'token_embd=f16', M, D+'/t2.gguf', 'Q4_K_M'); check('single tensors', r[0] == 0 and y[0] == 0 and filecmp.cmp(D+'/t1.gguf', D+'/t2.gguf', False), r, y)
size = os.path.getsize(M); r = brew(M, '--size', f'{size*.35/1e6:.3f}M', '--imatrix', X, '--out', D+'/s1.gguf'); y = theirs('--imatrix', X, '--target-size', str(int(float(f'{size*.35/1e6:.3f}')*1e6)), M, D+'/s2.gguf'); check('a size', r[0] == 0 and os.path.getsize(D+'/s1.gguf') < size*.37 and y[0] == 0 and filecmp.cmp(D+'/s1.gguf', D+'/s2.gguf', False), r, y)
q = S+'/Tiny-Q4_K_M.gguf'; r = brew(q, '--quant', 'Q4_0'); check('quantized already', r[0] == 2 and 'quantized already (Q' in r[2], r); r = brew(q, '--quant', 'Q4_0', '--allow-requantize', '--out', D+'/r1.gguf'); y = theirs('--allow-requantize', q, D+'/r2.gguf', 'Q4_0'); check('unless allowed', r[0] == 0 and y[0] == 0 and filecmp.cmp(D+'/r1.gguf', D+'/r2.gguf', False), r, y)
matrix(D+'/wrong.gguf', 2); matrix(D+'/other.gguf', 1, lambda n: 'x.'+n); open(D+'/junk', 'wb').write(b'junk'*99)
for f, w in (('wrong.gguf', 'another size'), ('other.gguf', 'none of its tensors'), ('junk', 'not a readable'), ('nothere', 'cannot open')): r = brew(M, '--quant', 'IQ3_S', '--imatrix', D+'/'+f, '--out', D+'/n.gguf'); check('matrix '+f, r[0] == 2 and w in r[2], r)
for a, w, rc in ((['--quant', 'Q4_K_X'], 'did you mean', 2), ([], 'give either', 2), (['--quant', 'Q4_0', '--size', '1G'], 'give either', 2), (['--size', '5'], 'takes a size', 2), (['--quant', 'Q4_0', '--threads', '0'], 'whole number', 2), (['--quant', 'Q4_0', '--tensor-type', 'x'], 'NAME=TYPE', 2), (['--quant', 'Q4_0', '--out', D+'/x.bin'], 'end with .gguf', 2), (['--quant', 'Q4_0', '--convert-devices', 'hybrid'], 'only cpu', 3), (['--quant', 'Q4_0', '--resume'], 'not part', 3), (['--quant', 'Q4_0', '--hf', 'a/b'], 'two different sources', 2), (['--quant', 'Q4_0', '--target', 'BF16'], 'need --hf', 2), (['--quant', 'Q4_0', '--hf-token', 'x'], 'need --hf', 2), (['--quant', 'Q4_0', '--out', D+'/no/x.gguf'], 'cannot use the folder', 2)): r = brew(M, *a); check(f'refused {a}', r[0] == rc and w in r[2], r)
r = brew('--quant', 'Q4_0', '--hf', 'a/b'); check('not from the network yet', r[0] == 3 and 'hexed summon --hf a/b' in r[2], r); r = brew(S, '--quant', 'Q4_0'); check('a folder is a drafter', r[0] == 2 and 'a drafter takes --quant Q8' in r[2], r); r = brew(D+'/junk', '--quant', 'Q4_0'); check('no GGUF', r[0] == 2, r); r = brew(D+'/none.gguf', '--quant', 'Q4_0'); check('no file', r[0] == 2 and 'cannot open' in r[2], r)
shutil.copy(M, D+'/P-00001-of-00002.gguf'); r = brew(D+'/P-00001-of-00002.gguf', '--quant', 'Q4_0'); check('a missing part', r[0] == 2 and 'part of the model is missing' in r[2], r); r = brew(D+'/P-00002-of-00002.gguf', '--quant', 'Q4_0'); check('not from the middle', r[0] == 2, r)
with open(D+'/run/hexed-brew.lock', 'w') as l: fcntl.flock(l, fcntl.LOCK_EX); r = brew(M, '--quant', 'Q4_0', '--out', D+'/k.gguf'); check('one brew at a time', r[0] == 5 and 'another hexed brew' in r[2], r)
# --repack hands over to the engine program; here a stand-in for it, the file itself is tested by sim-test/steps/repacked.sh
with open(D+'/engine', 'w') as f: f.write(f'#!/bin/sh\nprintf "%s\\n" "$@" > {D}/args\ncase "$2" in *Bad*) echo "hexed: the reason" >&2; exit 2;; esac\necho made\n')
os.chmod(D+'/engine', 0o755); EE = {**ENV, 'HEXED_ENGINE': D+'/engine'}; args = lambda: open(D+'/args').read().split('\n')[:-1]
r = brew(M, '--repack', env=EE); check('repack: beside the model', r[0] == 0 and args() == ['--model', M, '--repack', M[:-5]+'-repacked.gguf'] and 'made' in r[1] and 'hexed here -m' in r[1], r, args())
r = brew(M, '--repack', '--out', D+'/x.gguf', env=EE); check('repack: --out', r[0] == 0 and args()[3] == D+'/x.gguf', r, args()); os.unlink(D+'/args')
shutil.copy(M, D+'/Bad.gguf'); r = brew(D+'/Bad.gguf', '--repack', env=EE); check('repack: the reason of the engine', r[0] == 2 and 'the reason' in r[2] and 'hexed here' not in r[1], r); os.unlink(D+'/args')
for x in (['--quant', 'Q4_0'], ['--size', '1G'], ['--dry-run'], ['--threads', '2'], ['--allow-requantize']): r = brew(M, '--repack', *x, env=EE); check(f'repack with {x[0]}', r[0] == 2 and 'keeps the model as it is' in r[2] and not os.path.exists(D+'/args'), r)
r = brew(D+'/none.gguf', '--repack', env=EE); check('repack: no file', r[0] == 2 and not os.path.exists(D+'/args'), r); r = brew(M, '--repack', env={**ENV, 'HEXED_ENGINE': D+'/nothing'}); check('repack: no engine', r[0] == 3 and 'no engine program' in r[2], r)
with open(D+'/run/hexed-brew.lock', 'w') as l: fcntl.flock(l, fcntl.LOCK_EX); r = brew(M, '--repack', env=EE); check('repack: one at a time', r[0] == 5 and not os.path.exists(D+'/args'), r)
# a signal that only hexed brew gets has to reach the engine: it removes what it began
open(D+'/slow', 'w').write(f"#!/bin/bash\ntrap 'touch {D}/told; exit 130' TERM\ntouch {D}/up\nfor i in $(seq 100); do sleep .1; done\n"); os.chmod(D+'/slow', 0o755)
q = subprocess.Popen([B+'/hexed', 'brew', M, '--repack', '--out', D+'/y.gguf'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env={**ENV, 'HEXED_ENGINE': D+'/slow'})
for _ in range(100):
    if os.path.exists(D+'/up'): break
    time.sleep(.05)
q.terminate(); c = q.wait(30); check('repack: stopped by a signal', c == 130 and os.path.exists(D+'/told'), c)
# --two-stage: the small matrix of the output layer. A model with enough tokens for it, whose last norm hides that some values are large; the file is read here by the description of its format alone
def two(path, words, V=33408, E=512):
    global W; r = np.random.default_rng(5); keep, W = W, {}; g = np.ones(E, np.float32); w = gguf.GGUFWriter(path, 'qwen3'); w.add_name('Two'); w.add_block_count(1); w.add_context_length(512); w.add_embedding_length(E); w.add_feed_forward_length(64); w.add_head_count(4); w.add_head_count_kv(2); w.add_key_length(64); w.add_value_length(64); w.add_rope_freq_base(1e6); w.add_layer_norm_rms_eps(1e-6); w.add_file_type(1)
    w.add_tokenizer_model('gpt2'); w.add_tokenizer_pre('qwen2'); by = [chr(c) if 33 <= c < 127 or 161 <= c < 173 or 174 <= c < 256 else None for c in range(256)]; k = 0
    for c in range(256):
        if by[c] is None: by[c] = chr(256+k); k += 1
    w.add_token_list((by if words else [f'x{i}' for i in range(256)])+[f't{i}' for i in range(V-256)]); w.add_token_types([1]*V); w.add_token_merges(['t 1']); w.add_eos_token_id(300); O = (r.standard_normal((V, E))*.05).astype(np.float32); emb = (r.standard_normal((V, E))*np.where(np.arange(E) < 3, 30, 1)).astype(np.float32)
    w.add_tensor('token_embd.weight', emb.astype(np.float16)); w.add_tensor('output_norm.weight', g); w.add_tensor('output.weight', O.astype(np.float16))
    for n, s in (('attn_norm', (E,)), ('ffn_norm', (E,)), ('attn_q_norm', (64,)), ('attn_k_norm', (64,)), ('attn_q', (256, E)), ('attn_k', (128, E)), ('attn_v', (128, E)), ('attn_output', (E, 256)), ('ffn_gate', (64, E)), ('ffn_up', (64, E)), ('ffn_down', (E, 64))): w.add_tensor(f'blk.0.{n}.weight', np.ones(s, np.float32) if len(s) == 1 else (r.standard_normal(s)*.01).astype(np.float16))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close(); W = keep; return O
def rough(path, x): # the scores of all tokens from the small matrix
    import struct; F = np.fromfile(path, np.uint8); h = struct.unpack('<8I3Q2I', F[:64].tobytes()); V, K, R, n8, n4, n2, size, po, ao, ps, st = h[2:]; assert h[0] == 0x32535433 and size == len(F) and n8+n4+n2 == R and n4 == 0, h
    Z = F[po:po+R//32*ps].reshape(-1, ps); P = (Z[:, 128:].reshape(-1, K//4, 32, 4).transpose(0, 2, 1, 3).reshape(R, K)-128.)*Z[:, :128].copy().view(np.float32).reshape(-1, 1); y = P@x; A = F[ao:ao+V//32*st].reshape(-1, st); s = A[:, :384].copy().view(np.float32).reshape(-1, 3, 32)
    a = A[:, 384:384+n8*32].reshape(-1, n8//4, 32, 4).transpose(0, 2, 1, 3).reshape(V, n8)-128.; b = A[:, 384+n8*32:].reshape(-1, n2//16, 32, 4); b = np.stack([b>>(2*j)&3 for j in range(4)], 2).reshape(-1, n2//4, 32, 4).transpose(0, 2, 1, 3).reshape(V, n2)-1.5; return a@y[:n8]*s[:, 0].ravel()+b@y[n8:]*s[:, 2].ravel()
O = two(S+'/Two.gguf', True); size = np.where(np.arange(512) < 3, 30, 1); xs = rng.standard_normal((4, 512))*size; fit = lambda f: min(np.corrcoef(rough(f, x), O@x)[0, 1] for x in xs)
r = brew(S+'/Two.gguf', '--two-stage', '--dry-run'); check('two stages: the plan', r[0] == 0 and '33408 tokens x 512' in r[1] and not os.path.exists(S+'/Two.ts'), r)
r = brew(S+'/Two.gguf', '--two-stage', '--threads', '2'); good = fit(S+'/Two.ts') if r[0] == 0 else 0; check('two stages: scores close to the model\'s', good > .97 and 'norm' not in r[2] and 'finds it there by itself' in r[1] and '--two-stage' not in r[1], good, r)
r = brew(S+'/Two.gguf', '--two-stage'); check('two stages: never over a file', r[0] == 2 and 'there already' in r[2], r)
for V_, E_ in ((17408, 320), (32000, 576), (20480, 5120)): # any width, filled up to a multiple of 256 as the engine does it, and the vocabulary of Llama 2
    name = f'{S}/Two{E_}'; o = two(name+'.gguf', True, V_, E_); r = brew(name+'.gguf', '--two-stage', '--threads', '4'); z = rng.standard_normal((4, E_))*np.where(np.arange(E_) < 3, 30, 1); full = -(-E_//256)*256; off = [float(np.var(rough(name+'.ts', np.pad(x, (0, full-E_)))-o@x)/(.05**2*np.sum(x[3:]**2))) for x in z] if r[0] == 0 else [9]
    check(f'two stages: {V_} tokens x {E_}', max(off) < .135 and 'norm' not in r[2], off, r); print(E_, ['%.4f' % v for v in off]) # two bits for even random numbers: 0.119 of what they carry is lost, wherever the large inputs lie
    os.remove(name+'.gguf')
two(D+'/Mute.gguf', False); r = brew(D+'/Mute.gguf', '--two-stage', '--out', D+'/mute.ts'); poor = fit(D+'/mute.ts') if r[0] == 0 else 0; check('two stages: a model whose texts say nothing', r[0] == 0 and 'last norm' in r[2] and .5 < poor < good, poor, good, r)
r = brew(M, '--two-stage'); check('two stages: too few tokens', r[0] == 3 and 'would save nothing' in r[2] and 'this model has 256 and 320' in r[2], r); r = brew(D+'/none.gguf', '--two-stage'); check('two stages: no file', r[0] == 2, r)
for x in (['--quant', 'Q4_0'], ['--size', '1G'], ['--repack'], ['--allow-requantize'], ['--rank', '512']): r = brew(M, '--two-stage', *x); check(f'two stages with {x[0]}', r[0] == 2 and 'beside the model' in r[2], r)
with open(D+'/run/hexed-brew.lock', 'w') as l: fcntl.flock(l, fcntl.LOCK_EX); r = brew(S+'/Two.gguf', '--two-stage', '--out', D+'/k.ts'); check('two stages: one at a time', r[0] == 5 and not os.path.exists(D+'/k.ts'), r)
if REAL:
    for t in ('Q4_K_M', 'IQ4_XS'):
        a, b = f'{D}/real-a.gguf', f'{D}/real-b.gguf'; s = time.time(); r = brew(REAL, '--quant', t, '--out', a); s1 = time.time()-s; y = theirs(REAL, b, t, str(len(os.sched_getaffinity(0)))); check(f'real model, {t}: the same bytes', r[0] == 0 and y[0] == 0 and filecmp.cmp(a, b, False), r, y); print(f'  real model, {t}: {s1:.0f} s, {os.path.getsize(a)/1e6 if os.path.exists(a) else 0:.0f} MB', flush=True); [os.path.exists(x) and os.unlink(x) for x in (a, b)]
    for g in (signal.SIGINT, signal.SIGTERM):
        o = D+'/stop.gguf'; p = subprocess.Popen([B+'/hexed', 'brew', REAL, '--quant', 'IQ4_XS', '--out', o], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=ENV)
        for _ in range(200):
            time.sleep(.05)
            if os.path.exists(o+'.part') and os.path.getsize(o+'.part') > 30000000: break
        p.send_signal(g); e = p.communicate(timeout=120)[1]; check(f'stopped with {g.name}', p.returncode == 130 and 'nothing was kept' in e and not os.path.exists(o) and not os.path.exists(o+'.part'), p.returncode, e)
print(f'brew: {done-bad} of {done} checks pass'); sys.exit(bad > 0)
