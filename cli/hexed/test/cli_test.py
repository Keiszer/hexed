"""cli_test.py HEXED: flags, config file, both names of every command, model values and error messages. Needs no DSP and no model."""
import shutil, json, os, re, struct, subprocess, sys, tempfile
H = os.path.abspath(sys.argv[1]); bad = []; done = 0
T = tempfile.TemporaryDirectory(); D = T.name; os.makedirs(D+'/home/.config/hexed'); USUAL = D+'/home/.config/hexed/config.json'
def run(*a, env=None, stdin=None):
    e = {'HOME': D+'/home', 'PATH': '/usr/bin:/bin', 'LC_ALL': 'C.UTF-8', 'HEXED_ENGINE': os.path.dirname(H)+'/fake_engine'}; e.update(env or {})
    r = subprocess.run([H, *a], capture_output=True, text=True, errors='replace', env=e, cwd=D, timeout=60, input=stdin); return r.returncode, r.stdout, r.stderr
def check(name, ok, *seen):
    global done; done += 1
    if not ok: bad.append(name); print('FAIL', name, *[str(s)[:400] for s in seen])
def conf(text, path=None, mode=0o600):
    path = path or D+'/c.json'; open(path, 'w').write(text if isinstance(text, str) else json.dumps(text)); os.chmod(path, mode); return path
def values(*a, env=None, mode='everywhere'):
    rc, o, e = run('config', 'show', mode, '--json', *a, env=env)
    if rc: return {'error': e, 'rc': rc}
    return {x['name']: (x['value'], x['origin']) for x in json.loads(o)['settings']}
def refused(name, want, *a, env=None, rc=2):
    r, o, e = run(*a, env=env); check(name, r == rc and re.search(want, e) and e.startswith('hexed: ') and e.count('\n') == 1, r, e, o)
def gguf(path, kv, arch='testarch'):
    s = lambda t: struct.pack('<Q', len(t.encode()))+t.encode(); b = b''; kv = {'general.architecture': arch, **kv}
    for k, v in kv.items():
        b += s(k)
        if isinstance(v, str): b += struct.pack('<I', 8)+s(v)
        elif isinstance(v, float): b += struct.pack('<If', 6, v)
        elif isinstance(v, int): b += struct.pack('<Ii', 5, v)
        elif isinstance(v, list): b += struct.pack('<IIQ', 9, 8, len(v))+b''.join(map(s, v))
    open(path, 'wb').write(struct.pack('<IIQQ', 0x46554747, 3, 0, len(kv))+b); return path

for n, t, w in (('after an entry', '{"args": {"predict": 77,}}', 77), ('with remarks between', '{"args": {"predict": 77, // a, }\n /* , ] */ },}', 77), ('in a text', '{"args": {"predict": 77}, "models": {"a,}": {"args": {"seed": 5,},},},}', 77)): check('a comma left over '+n, values('--config', conf(t))['predict'][0] == w, values('--config', conf(t)))
for t in ('{"args": {,}}', '{"args": {"predict": 77,,}}', '{,}', '{"args" "x",}'): r = run('config', 'show', '--config', conf(t)); check('still refused '+t, r[0] == 2 and 'not valid JSON' in r[2], r)

# ---- names ----
rc, o, e = run('help'); check('help', rc == 0 and 'describe' in o and 'scry' in o and not e, rc, e)
pairs = [('tune', 'simmer'), ('describe', 'scry'), ('monitor', 'haunt'), ('extensions', 'familiars'), ('status', 'omen'), ('stop', 'banish'), ('config', 'grimoire')]
for a, b in pairs:
    check('same help '+a, run('help', a) == run('help', b) and run(a, '--help') == run('help', a) and run('help', a)[0] == 0, run('help', a), run('help', b))
    x = ['show'] if a == 'config' else [D+'/none.gguf'] if a in ('describe', 'tune') else []; check('same result '+a, run(a, *x) == run(b, *x), run(a, *x), run(b, *x))
check('bare hexed is help', run()[1] == run('help')[1] and run('-h')[1] == run('help')[1] and run('--version')[0] == 0)
refused('mistyped command', 'did you mean stop', 'stpo'); refused('mistyped second name', 'did you mean scry', 'scyr'); refused('strange command', 'lists them', 'zzzzzzzz')

# ---- where a value comes from ----
f = conf('{ "args": { "ctx-size": 1000, "temp": 0.5 }, "everywhere": { "args": { "ctx-size": 2000 } }, "here": { "args": { "ctx-size": 3000 } }, "models": { "m.gguf": { "args": { "ctx-size": 4000 } } } }')
g = lambda *a, **k: values('--config', f, *a, **k).get('ctx-size')
check('built-in', values()['ctx-size'] == (32768, 'built-in'), values())
check('command section before args', g() == (2000, 'everywhere in the config file'), g()); check('other command', g(mode='here')[0] == 3008, g(mode='here'))
check('model entry before command', g('-m', '/x/m.gguf') == (4000, 'models in the config file'), g('-m', '/x/m.gguf')); check('flag first', g('-m', '/x/m.gguf', '-c', '5000') == (5008, 'flag'), g('-c', '5000'))
for a in ('--ctx-size', '--context', '-c'): check('alias '+a, values(a, '64')['ctx-size'][0] == 64)
check('usual file is found', (conf({'args': {'predict': 77}}, USUAL), values()['predict'])[1] == (77, 'args in the config file'), values())
check('HEXED_CONFIG', values(env={'HEXED_CONFIG': f})['temp'][0] == 0.5); os.remove(USUAL)
P = 'HOST_ENGINE_POWER_MODE'; f2 = conf({'env': {P: 'balanced'}}, D+'/p.json')
check('variable in the file', values('--config', f2)['power-mode'] == ('balanced', 'env in the config file')); check('shell variable wins', values('--config', f2, env={P: 'power_saver'})['power-mode'][0] == 'power_saver')
check('shared memory is on, and off in every way', values()['shared-memory'][0] == 'on' and values(env={'HOST_ENGINE_SHARED_MEMORY': 'off'})['shared-memory'][0] == 'off' and values('--shared-memory', 'off')['shared-memory'] == ('off', 'flag') and values('--config', conf({'env': {'HOST_ENGINE_SHARED_MEMORY': 'off'}}, D+'/q.json'))['shared-memory'] == ('off', 'env in the config file'))
check('flag wins over variable', values('--config', f2, '--power-mode', 'burst', env={P: 'power_saver'})['power-mode'] == ('burst', 'flag'))
os.makedirs(D+'/sub', exist_ok=True); f3 = conf({'args': {'model': 'a.gguf', 'table': '~/t.gguf', 'log-file': '/l.log'}}, D+'/sub/c.json'); v = values('--config', f3)
check('paths in the file', v['model'][0] == os.path.realpath(D)+'/sub/a.gguf' and v['table'][0] == D+'/home/t.gguf' and v['log-file'][0] == '/l.log', v)
check('table of another model is dropped', values('--config', f3, '-m', 'b.gguf')['table'] == (None, 'not set') and values('--config', f3, '-m', 'b.gguf')['model'][0] == 'b.gguf', values('--config', f3, '-m', 'b.gguf'))
check('comments', values('--config', conf('// a\n{ /* "args": 1\n */ "args": { "predict": 5 // , "x"\n } }'))['predict'][0] == 5)

# ---- refusals ----
C = lambda t: ('config', 'show', '--config', conf(t))
refused('unknown key with line and advice', r'line 3: "args\.ctx-sise" .*did you mean "ctx-size"', *C('{\n "args": {\n  "ctx-sise": 5\n } }'))
refused('unknown section', 'did you mean "server"', *C({'servre': {}})); refused('alias in the file', 'written "ctx-size"', *C({'args': {'context': 5}}))
refused('key twice', r'line 2: "predict" is given twice', *C('{ "args": { "predict": 5,\n "predict": 6 } }')); refused('broken JSON', 'line 2: not valid JSON', *C('{ "args": {\n , } }')); refused('list instead of object', 'one object', *C('[]'))
for n, a, w in (('text', {'predict': '5'}, 'takes a number'), ('too large', {'ctx-size': 1e30}, 'is 16 to 1048576'), ('fraction', {'predict': 1.5}, 'whole number'), ('odd batch', {'ubatch-size': 5}, 'even number'), ('name', {'power-mode': 'fast'}, 'is one of'), ('one session', {'sessions': 1}, 'is 0 or 2 to 10'), ('no-auth', {'no-auth': True}, 'only taken on the command line'), ('key', {'api-key': 'x'}, 'api-key-file')): refused('file: '+n, w, *C({'args': a}))
refused('wrong value for the other command', 'takes a number', *C({'here': {'args': {'port': 'x'}}}), ); refused('wrong value for another model', 'takes a number', *C({'models': {'z': {'args': {'predict': 'x'}}}}))
for k in ('LD_PRELOAD', 'PATH', 'ADSP_LIBRARY_PATH', 'QUASAR_DUMP_KV'): refused('variable '+k, 'is not allowed here', *C({'env': {k: '/x'}}))
refused('same thing twice', 'keep one of them', *C({'env': {P: 'burst'}, 'args': {'power-mode': 'burst'}})); refused('bad variable', 'the variable '+P+' is one of', 'config', 'show', env={P: 'zz'})
refused('harness from another file', 'can run programs', *C({'harness': {'args': ['-e', 'x.ts']}})); conf({'harness': {'args': ['-c']}}, USUAL); check('harness from the usual file', run('config', 'show')[0] == 0, run('config', 'show')); os.remove(USUAL)
refused('key readable by others', 'chmod 600', 'config', 'show', '--config', conf({'env': {'HEXED_API_KEY': 'k'*40}}, D+'/k.json', 0o644)); r = run('config', 'list', '--config', conf({'env': {'HEXED_API_KEY': 'k'*40}}, D+'/k.json')); check('key is never shown', r[0] == 0 and 'kkkk' not in r[1]+r[2] and 'not shown' in r[1], r)
refused('server limit', 'whole number from 0 to 64', *C({'server': {'queue': 1000}})); refused('unknown limit', 'did you mean "queue"', *C({'server': {'queu': 1}}))
refused('missing file', 'cannot read', 'config', 'show', '--config', D+'/none'); refused('a folder', 'not a regular file', 'config', 'show', '--config', D); refused('model for a model', 'cannot be set', *C({'models': {'z': {'args': {'model': 'x'}}}}))
S = ('config', 'show')
for n, a, w in (('twice', ('-c', '64', '--context', '64'), 'given twice .*same as --ctx-size'), ('no value', ('-c',), 'takes a value'), ('equals', ('--ctx-size=5',), 'without an equals sign'), ('unknown', ('--ctx-sizes', '5'), 'did you mean --ctx-size'), ('not a number', ('-c', '0x40'), 'takes a number'), ('infinite', ('--temp', '1e999'), 'is 0 to 100'), ('nan', ('--temp', 'nan'), 'takes a number'), ('parallel', ('-np', '4'), 'can only be 1'), ('drafting', ('--draft-max', '9'), 'is 0 to 7'), ('word', ('word',), 'not an option'), ('object', ('--chat-template-kwargs', '[1]'), 'JSON object')): refused('flag: '+n, w, *S, *a)
r = run(*S, '-ngl', '99', '--jinja', '-c', '64'); check('flags of llama.cpp', r[0] == 0 and 'ignored' in r[2] and ' 64 ' in r[1], r); refused('here on the network', '127.0.0.1 only', 'config', 'show', 'here', '--host', '0.0.0.0')
r = run('config', 'show', '--config', conf('{ "args": { "\\u001b]0;x\\u0007": 1 } }')); check('no control characters', r[0] == 2 and '\x1b' not in r[2] and '\x07' not in r[2], r)

# ---- the usual file ----
r = run('config', 'init'); check('init', r[0] == 0 and os.stat(USUAL).st_mode & 0o777 == 0o600, r); v = values(); check('the usual file is valid', v.get('port') == (8642, 'everywhere in the config file') and v['ctx-size'] == (32768, 'built-in') and v['temp'] == (None, 'decided by the model'), v)
t = open(USUAL).read(); open(USUAL, 'w').write(t.replace('// "ram-headroom": 2,', '"ram-headroom": 5,').replace('// "ssd-awake": 30,', '"ssd-awake": 7,')); v = values(); check('a line whose slashes are taken away counts, whatever comma is left', v['ram-headroom'] == (5, 'args in the config file') and v['ssd-awake'] == (7, 'args in the config file'), v); open(USUAL, 'w').write(t)
open(USUAL, 'a').write('\n// mine\n'); refused('init never overwrites', 'nothing was changed', 'config', 'init'); check('still mine', open(USUAL).read().endswith('// mine\n')); os.remove(USUAL)
os.symlink(D+'/elsewhere', USUAL); check('init does not follow a link', run('config', 'init')[0] == 2 and not os.path.exists(D+'/elsewhere')); os.remove(USUAL)
L = json.loads(run('config', 'list', '--json')[1])['settings']; check('list is complete', len(L) > 25 and all(x['help'] and x['flags'].count('--') == 1 for x in L) and {x['name'] for x in L} >= {'model', 'ctx-size', 'api-key', 'power-mode'}, len(L))

# ---- values from the model ----
os.makedirs(D+'/m'); m = gguf(D+'/m/a.gguf', {'general.sampling.temp': 0.95, 'general.sampling.top_k': 33, 'general.sampling.mirostat': 2, 'tokenizer.ggml.tokens': ['a', 'bb', 'c'], 'testarch.context_length': 4096})
v = values('-m', m); check('from the GGUF', v['temp'] == (0.95, 'model (general.sampling.temp)') and v['top-k'][0] == 33 and v['top-p'] == (0.95, 'built-in'), v); check('flag before the model', values('-m', m, '--temp', '0.2')['temp'] == (0.2, 'flag'))
json.dump({'temperature': 0.4, 'top_p': 0.9, 'top_k': 5}, open(D+'/m/generation_config.json', 'w')); v = values('-m', m); check('then generation_config.json', (v['temp'][0], v['top-p'], v['top-k'][0]) == (0.95, (0.9, 'generation_config.json'), 33), v)
json.dump({'temperature': 1e9, 'top_p': 7, 'top_k': 2.5, 'do_sample': False}, open(D+'/m/generation_config.json', 'w')); v = values('-m', gguf(D+'/m/b.gguf', {})); check('strange values are left out', v['temp'][0] == 0 and v['top-p'][0] == 0.95 and v['top-k'][0] == 20, v)
os.remove(D+'/m/generation_config.json'); q = gguf(D+'/m/q.gguf', {}, 'qwen3'); v = values('-m', q); check("maker's advice", v['temp'][0] == 0.6 and 'qwen3' in v['temp'][1], v); v = values('-m', q, '--effort', 'off'); check('advice without reasoning', (v['temp'][0], v['top-p'][0]) == (0.7, 0.8), v)
r = run('scry', m); check('describe', r[0] == 3 and '0.95' in r[1] and 'not used: general.sampling.mirostat' in r[1] and '4096 tokens' in r[1], r); refused('describe nothing', 'which model', 'scry'); refused('describe a text', 'not a GGUF', 'scry', conf('x'*100, D+'/t.txt')); refused('describe nothing there', 'cannot open', 'scry', D+'/none.gguf')
r = run('scry', gguf(D+'/m/e.gguf', {'general.name': 'nice\x1b]0;evil\x07 name'})); check('no control characters from a model', '\x1b' not in r[1]+r[2] and '\x07' not in r[1]+r[2] and 'nice' in r[1], r)
def model(path, arch, ctx, layers, shape, kv):  # settings and tensor names only, as model_info.c looks at nothing else
    s = lambda t: struct.pack('<Q', len(t))+t.encode(); b = b''; kv = {'block_count': layers, 'context_length': ctx, **kv}; t = [('token_embd.weight', (kv['embedding_length'], shape[1]))]
    for i in range(layers): t += [(f'blk.{i}.{n}weight', (8,)) for n in shape[0](i)]
    for k, v in kv.items(): b += s(f'{arch}.{k}')+(struct.pack('<If', 6, v) if isinstance(v, float) else struct.pack('<II', 4, v))
    b += b''.join(s(n)+struct.pack('<I', len(d))+struct.pack(f'<{len(d)}Q', *d)+struct.pack('<IQ', 0, 0) for n, d in t)
    open(path, 'wb').write(struct.pack('<IIQQ', 0x46554747, 3, len(t), len(kv)+1)+s('general.architecture')+struct.pack('<I', 8)+s(arch)+b); return path
q3 = model(D+'/m/q3.gguf', 'qwen3', 40960, 28, (lambda i: ['attn_q.', 'attn_k.', 'attn_v.', 'attn_output.', 'attn_q_norm.', 'attn_k_norm.', 'attn_norm.', 'ffn_norm.', 'ffn_gate.', 'ffn_up.', 'ffn_down.'], 151936), {'embedding_length': 2048, 'attention.head_count': 16, 'attention.head_count_kv': 8, 'attention.key_length': 128, 'feed_forward_length': 6144, 'rope.freq_base': 1e6, 'attention.layer_norm_rms_epsilon': 1e-6})
r = run('scry', q3, env={'HEXED_FAKE': '{"check": "NO: too wide"}'}); check('the engine says no', r[0] == 3 and 'cannot run: too wide' in r[1], r); r = run('scry', q3, env={'HEXED_ENGINE': '/none'}); check('no such engine', r[0] == 3 and 'hexed-engine is missing' in r[1], r)
r = run('scry', q3); check('made-up Qwen3 is known', r[0] == 0 and 'the universal loader' in r[1], r)
v = values('-m', q3); check('Qwen3 gets its own defaults', [v[k][0] for k in ('ctx-size', 'predict', 'ubatch-size', 'ssd-awake')] == [32768, 16384, 4096, 'off'] and v['ssd-awake'][1] == 'built-in for the universal loader', v)
for a, w in (((), 16384), (('-c', '4096'), 2048), (('-c', '200000'), 100000), (('-c', '16'), 8), (('-c', '4096', '-n', '300'), 300)): v = values(*a); check('answers get half the context '+' '.join(a), v['predict'] == (w, 'flag' if '-n' in a else 'built-in: half of ctx-size'), v['predict'])
v = values('-m', q3, '-c', '512'); check('half of a smaller context, Qwen3', v['predict'][0] == 256, v['predict']); v = values('--config', conf({'args': {'ctx-size': 65536}})); check('half of the context in a file', v['predict'][0] == 32768, v['predict'])
for n, a, w in (('context', ('-c', '65536'), 'the model holds at most 40960'), ('batches', ('-ub', '9000'), 'at most 8192'), ('threads', ('-t', '4'), 'its own way')): refused('universal: '+n, w, 'config', 'show', '-m', q3, *a)
for a in (('-c', '512', '-n', '100'), ('--power-mode', 'balanced'), ('--temp', '0.5', '--top-p', '0.9', '--top-k', '5', '--min-p', '0.1', '--seed', '7'), ('--effort', 'off'), ('-ub', '0'), ('--sessions', '0')): r = run('config', 'show', '-m', q3, *a); check('Qwen3 takes '+a[0], r[0] == 0 and not r[2], r)
v = values('-m', q3); check('Qwen3 caches in 8 bits', [v[k] for k in ('cache-type-k', 'cache-type-v')] == [('q8_0', 'built-in')] * 2, v); v = values('-m', q3, '-ctk', 'f16', '-ctv', 'q4_0'); check('or as asked', [v[k] for k in ('cache-type-k', 'cache-type-v')] == [('f16', 'flag'), ('q4_0', 'flag')], v)
v = values('-m', q3); check('cached keys are rotated unless told not to', v['cache-rotation'] == ('on', 'built-in'), v); v = values('-m', q3, '--cache-rotation', 'off'); check('not rotated', v['cache-rotation'] == ('off', 'flag'), v)
q4 = model(D+'/m/q4.gguf', 'qwen4exp', 262144, 40, (lambda i: (['attn_qkv_gate.'] if i % 4 else ['attn_q.', 'attn_k.', 'attn_v.', 'attn_output.', 'attn_q_norm.', 'attn_k_norm.'])+['ffn_gate_inp.', 'ffn_gate_exps.', 'ffn_up_exps.', 'ffn_down_exps.', 'hc_attn_up.', 'hc_ffn_up.'], 248320), {'embedding_length': 2048, 'attention.head_count': 16, 'attention.head_count_kv': 2, 'attention.key_length': 256, 'expert_count': 256, 'expert_used_count': 8, 'expert_feed_forward_length': 512, 'expert_shared_feed_forward_length': 512, 'hyper_connection.count': 4, 'rope.freq_base': 1e7})
v = values('-m', q4); check('Quasar caches in 8 bits', [v[k] for k in ('cache-type-k', 'cache-type-v')] == [('q8_0', 'built-in')] * 2, v); refused('Quasar: no halves', '8 bits at most', 'config', 'show', '-m', q4, '-ctv', 'f16')
check('Quasar: nothing to rotate', v['cache-rotation'][1] == 'not set', v); r = run('config', 'show', '-m', q4, '--cache-rotation', 'off'); check('and says so', r[0] == 0 and 'cache-rotation is ignored' in r[2], r)
x3 = model(D+'/m/x3.gguf', 'qwen3moe', 40960, 2, (lambda i: ['attn_q.'], 1024), {'embedding_length': 2048, 'expert_count': 64, 'expert_used_count': 8})
v = values('-m', x3); check('experts: auto', v['expert-ram'] == ('auto', 'built-in'), v.get('expert-ram')); check('no experts, nothing to say', values('-m', q3)['expert-ram'][1] == 'not set' and not run('config', 'show', '-m', q3, '--config', conf({'args': {'expert-ram': 'auto'}}))[2])
for t, w in (('10', 10), ('10G', 10), ('10GB', 10), ('7.5', 7.5), ('free', 'free'), ('auto', 'auto')): v = values('-m', x3, '--expert-ram', t); check('experts: '+t, v['expert-ram'] == (w, 'flag'), v.get('expert-ram'))
for t, w in ((10, 10), ('10G', 10), ('free', 'free')): v = values('-m', x3, '--config', conf({'models': {'x3.gguf': {'args': {'expert-ram': t}}}})); check('experts, in the file: '+str(t), v['expert-ram'][0] == w and v['expert-ram'][1].startswith('models'), v.get('expert-ram'))
for t in ('0', '-1', '10M', 'G', '1e3', 'all', '1.2.3', '2000', ''): refused('experts: not '+repr(t), 'expert-ram', 'config', 'show', '-m', x3, '--expert-ram', t)
for m_, w in ((q3, 'no experts'), (q4, 'always lie in memory')): r = run('config', 'show', '-m', m_, '--expert-ram', '6'); check('experts: '+w, r[0] == 0 and 'expert-ram is ignored' in r[2] and w in r[2], r)
r = run('config', 'show', '-m', q3, '--load-power-mode', 'power_saver'); check('Qwen3 has no level for loading', r[0] == 0 and 'load-power-mode is ignored' in r[2], r)
v = values('-m', m, '-md', ''); check('no drafter, by flag', v['model-draft'] == ('', 'flag'), v.get('model-draft')); refused('other empty paths', 'takes a text', 'config', 'show', '--table', '')
v = values('-m', m, '-md', '/x/d.df2'); check('drafter', v['model-draft'] == ('/x/d.df2', 'flag') and v['draft-max'] == (5, 'built-in'), v)
for w, a in (('a drafter is only what the config names', {}), ('an empty drafter is none', {'model-draft': ''})): v = values('-m', m, '--config', conf({'args': a})); check(w, v.get('model-draft', ('',))[0] in ('', None), v)
v = values('-m', m, '--config', conf({'args': {'model-draft': '/x/a.df2'}, 'models': {os.path.basename(m): {'args': {'model-draft': ''}}}})); check('none for one model', v['model-draft'][0] in ('', None), v)
r = run('config', 'show', '-m', q3, '-md', '/x/d.df2'); check('no drafter for Qwen3', r[0] == 0 and 'model-draft is ignored' in r[2], r)
v = values('-m', m, '--two-stage', '/x/a.ts'); check('the small output matrix', v['two-stage'] == ('/x/a.ts', 'flag'), v.get('two-stage')); v = values('-m', m, '--two-stage', ''); check('none, by flag', v['two-stage'] == ('', 'flag'), v.get('two-stage')); r = run('config', 'show', '-m', q3, '--two-stage', '/x/a.ts'); check('for other models, too', r[0] == 0 and '/x/a.ts' in r[1] and 'ignored' not in r[2], r)
def tag(m): # ts_model_tag
    d = open(m, 'rb').read(); h = 0xcbf29ce484222325
    for x in struct.pack('<Q', len(d))+d[:65536]+d[-65536:]: h = (h ^ x)*0x100000001b3 & 2**64-1
    return h
big = D+'/m/big.gguf'; open(big, 'wb').write(open(q3, 'rb').read()+bytes(70000)); ts = D+'/big.ts'; open(ts, 'wb').write(bytes(80)+struct.pack('<Q', tag(big))+bytes(40)); f4 = conf({'args': {'two-stage': ts}}, D+'/ts.json')
r = run('config', 'show', '--config', f4, '-m', big); check('named for all models: used by its own', r[0] == 0 and ts in r[1] and 'two-stage' not in r[2], r)
r = run('config', 'show', '--config', f4, '-m', q3); check('and left out by others', r[0] == 0 and ts not in r[1] and 'made for another model' in r[2], r)
r = run('config', 'show', '-m', q3, '--two-stage', ts); check('but not when asked for by a flag', r[0] == 0 and ts in r[1] and 'ignored' not in r[2], r)
# files that lie beside the model
def lay(name, src, **files): # a folder with a model and other files: bytes, or for a drafter the number of tokens it says it knows
    d = f'{D}/beside-{name}'; os.mkdir(d); g = d+'/M.gguf'; open(g, 'wb').write(open(src, 'rb').read()+bytes(70000)+name.encode())
    for k, x in files.items():
        if isinstance(x, int): drafter(d, k, x)
        else: open(d+'/'+k.replace('_', '.'), 'wb').write(x)
    return d, g
def drafter(d, name, vocab=248320): open(f'{d}/{name}.df2', 'wb').write(struct.pack('<8I2Q', 0x32464453, 1, vocab, 512, 0, 0, 0, 0, 8192, 0).ljust(8192, b'\0')); open(f'{d}/{name}.books', 'wb').write(b'x')
def mine(g): return bytes(80)+struct.pack('<Q', tag(g))+bytes(40)
def seen(g, *a):
    r = run('config', 'show', '-m', g, '--json', *a); v = {x['name']: (x['value'], x['origin']) for x in json.loads(r[1])['settings']} if r[0] == 0 else {}
    return v.get('two-stage', (None, ''))[0], v.get('model-draft', (None, ''))[0], r[2], v
d, g = lay('ts', q3, a_ts=b'export default 1;\n', b_ts=bytes(200)); os.mkfifo(d+'/c.ts'); os.mkdir(d+'/d.ts'); x = seen(g); check('no file that belongs to the model', x[0] is None and 'beside' not in x[2], x)
open(d+'/z.ts', 'wb').write(mine(g)); x = seen(g); check('its output layer, whatever the name', x[0] == d+'/z.ts' and x[3]['two-stage'][1] == 'beside the model' and 'z.ts, found beside the model' in x[2], x)
open(d+'/M.ts', 'wb').write(mine(g)); check('rather the one named like it', seen(g)[0] == d+'/M.ts'); r = run('config', 'show', '-m', 'beside-ts/M.gguf'); check('the model named from another folder', r[0] == 0 and 'M.ts' in r[1], r)
check('not if none is wanted', seen(g, '--two-stage', '')[0] == '' and seen(g, '--config', conf({'args': {'two-stage': ''}}, D+'/no.json'))[0] == ''); check('nor if another is named', seen(g, '--two-stage', '/x/a.ts')[0] == '/x/a.ts')
x = seen(g, '--config', f4); check('one for another model is replaced', x[0] == d+'/M.ts' and 'ignored' not in x[2], x)
d, g = lay('df', q4, a=1024, b_df2=b'no drafter', c_df2=b''); x = seen(g); check('no drafter that fits', x[1] is None and 'draft' not in x[2], x)
drafter(d, 'swift'); x = seen(g); check('its drafter', x[1] == d+'/swift.df2' and x[3]['draft-max'][0] == 5 and 'drafting with swift.df2' in x[2], x); check('not with drafting off', seen(g, '--draft-max', '0')[1] is None and seen(g, '-md', '')[1] == '')
os.rename(d+'/swift.books', d+'/x'); check('not without its tables', seen(g)[1] is None); os.rename(d+'/x', d+'/swift.books'); os.truncate(d+'/swift.df2', 5000); check('nor cut short', seen(g)[1] is None)
drafter(d, 'swift'); drafter(d, 'swift-Q4'); x = seen(g); check('of several none is guessed', x[1] is None and 'swift-Q4.df2, swift.df2' in x[2], x); drafter(d, 'M'); check('but the one named like the model', seen(g)[1] == d+'/M.df2')
# drafters in the folder of another model, by summon's notes
R = f'{D}/kept'; n = 0
def keep(id, frm=(), model=True, drafters=(), at=None): # a folder as summon leaves it; drafters: (repository, for)
    global n; n += 1; d = f'{R}/{at or id}'; os.makedirs(d); fs = {}
    if model: open(d+'/M.gguf', 'wb').write(open(q4, 'rb').read()+bytes(70000)+b'%d' % n); fs['M.gguf'] = {'repository': id}
    for r, w, *up in drafters: os.mkdir(d+'/'+r); open(f'{d}/{r}/model.safetensors', 'wb').write(b'w'); fs[r+'/model.safetensors'] = {'repository': r.replace('--', '/'), 'drafter': True, 'for': w, 'from': up}
    json.dump({'model': id, 'from': list(frm), 'files': fs}, open(d+'/hexed-origin.json', 'w')); return d
big = keep('org/Big', model=False, drafters=[('d--zebra', 'org/Big')]); one = keep('me/One', ['org/Mid', 'org/Big']); two = keep('me/Two', ['org/Big']); far = keep('me/Far', ['org/Else'])
x = seen(one+'/M.gguf'); check('fetched, but not made yet', x[1] is None and f'hexed brew {big}/d--zebra --for {one}/M.gguf' in x[2], x); check('no such advice without drafting', 'brew' not in seen(one+'/M.gguf', '--draft-max', '0')[2]); check('nor for another model', 'draft' not in seen(far+'/M.gguf')[2], seen(far+'/M.gguf'))
drafter(big, 'zebra'); x = seen(one+'/M.gguf'); check("a finetune finds that of the original", x[1] == big+'/zebra.df2' and x[3]['model-draft'][1] == 'for org/Big' and 'a relative of this model' in x[2] and 'brew' not in x[2], x); check('so does another', seen(two+'/M.gguf')[1] == big+'/zebra.df2'); check('but none made from something else', seen(far+'/M.gguf')[1] is None)
check('off is off there, too', seen(one+'/M.gguf', '--draft-max', '0')[1] is None and seen(one+'/M.gguf', '-md', '')[1] == ''); drafter(one, 'mine'); check('its own folder first', seen(one+'/M.gguf')[1] == one+'/mine.df2' and seen(two+'/M.gguf')[1] == big+'/zebra.df2')
mid = keep('org/Mid', ['org/Big'], drafters=[('e--yak', 'org/Mid')]); os.unlink(one+'/mine.df2'); check('a finished one before an unfinished nearer one', seen(one+'/M.gguf')[1] == big+'/zebra.df2'); drafter(mid, 'yak'); check('the nearest first', seen(one+'/M.gguf')[1] == mid+'/yak.df2')
drafter(big, 'gnu'); x = seen(two+'/M.gguf'); check('of several there none is guessed', x[1] is None and 'several drafters for related models' in x[2] and 'zebra.df2' in x[2], x); os.unlink(big+'/gnu.df2'); drafter(big, 'gnu', 1000); check('one of another size does not count', seen(two+'/M.gguf')[1] == big+'/zebra.df2')
R = f'{D}/kept2'; a1 = keep('me/A', ['org/Big'], drafters=[('d--zebra', 'org/Big')]); a2 = keep('me/B', ['org/Big']); drafter(a1, 'zebra'); x = seen(a2+'/M.gguf'); check('one that lies with another finetune', x[1] == a1+'/zebra.df2', x)
R = f'{D}/kept3'; X = keep('me/X', ['org/Big']); Y = keep('you/Y', ['org/Big'], drafters=[('you--Y-DFlash2', 'you/Y', 'org/Big')]); O = keep('org/Other'); B = keep('org/Big'); C = keep('me/X-more', ['me/X', 'org/Big'])
x = seen(X+'/M.gguf'); check("a sibling's drafter, not made yet", x[1] is None and f'hexed brew {Y}/you--Y-DFlash2 --for {X}/M.gguf' in x[2], x); drafter(Y, 'Y-DFlash2'); w = Y+'/Y-DFlash2.df2'; x = seen(X+'/M.gguf', '--draft-max', '5'); check("a sibling's drafter", x[1] == w and x[3]['model-draft'][1] == 'for you/Y' and 'made for you/Y, a relative' in x[2], x)
check('its own model says nothing of relatives', seen(Y+'/M.gguf')[1] == w and 'relative' not in seen(Y+'/M.gguf')[2]); check('the original finds that of a finetune', seen(B+'/M.gguf')[1] == w); check('a cousin, too', seen(C+'/M.gguf')[1] == w); check('no relation, no drafter', seen(O+'/M.gguf')[1] is None)
os.unlink(Y+'/M.gguf'); check('also without the sibling itself', seen(X+'/M.gguf')[1] == w); Z = keep('he/Z', ['org/Big'], drafters=[('he--Z-DFlash2', 'he/Z', 'org/Big')]); drafter(Z, 'Z-DFlash2'); x = seen(X+'/M.gguf'); check('two siblings: neither is guessed', x[1] is None and w in x[2] and Z+'/Z-DFlash2.df2' in x[2], x)
shutil.rmtree(Z); os.mkdir(X+'/me--X-DFlash2'); open(X+'/me--X-DFlash2/model.safetensors', 'wb').write(b'w'); j = json.load(open(X+'/hexed-origin.json')); j['files']['me--X-DFlash2/model.safetensors'] = {'drafter': True, 'for': 'me/X'}; json.dump(j, open(X+'/hexed-origin.json', 'w'))
x = seen(X+'/M.gguf'); check('its own not made yet: the sibling\'s, and a word about it', x[1] == w and f'a closer drafter for me/X was fetched' in x[2] and f'hexed brew {X}/me--X-DFlash2 --for {X}/M.gguf' in x[2], x)
drafter(X, 'own'); x = seen(X+'/M.gguf'); check('its own first', x[1] == X+'/own.df2' and 'closer' not in x[2], x); check("a parent's before a sibling's", seen(C+'/M.gguf')[1] == X+'/own.df2')
os.mkdir(a2+'/up--mod'); shutil.move(a2+'/M.gguf', a2+'/up--mod/M.gguf'); check('a model one folder down', seen(a2+'/up--mod/M.gguf')[1] == a1+'/zebra.df2'); json.dump({'model': 7, 'from': [None, {}], 'files': {'x': 3, 'y': {'drafter': 1, 'for': []}}}, open(a1+'/hexed-origin.json', 'w')); check('a note full of nonsense', seen(a2+'/up--mod/M.gguf')[1] is None and seen(a1+'/M.gguf')[1] == a1+'/zebra.df2')
d, g = lay('other', q3, M=151936); x = seen(g); check('drafters are for Quasar only', x[1] is None and 'draft' not in x[2], x)
v = values('-m', m); check('no guessing from the text by itself', v['draft-text'] == (False, 'built-in'), v.get('draft-text')); v = values('-m', m, '--draft-text'); check('guessing from the text', v['draft-text'] == (True, 'flag'), v.get('draft-text'))
v = values('-m', q3); check('no draft layer in the file: not on', not v.get('draft-mtp', (None,))[0], v.get('draft-mtp')); v = values('-m', q4); check('nor for Quasar', not v.get('draft-mtp', (None,))[0], v.get('draft-mtp')); r = run('config', 'show', '-m', q3); check('and no word about it', 'draft-mtp is' not in r[2], r[2])
qd = model(D+'/m/qd.gguf', 'qwen3', 40960, 29, (lambda i: ['attn_q.', 'attn_k.', 'attn_v.', 'attn_output.', 'attn_q_norm.', 'attn_k_norm.', 'attn_norm.', 'ffn_norm.', 'ffn_gate.', 'ffn_up.', 'ffn_down.']+(['nextn.eh_proj.', 'nextn.enorm.', 'nextn.hnorm.'] if i == 28 else []), 151936), {'embedding_length': 2048, 'attention.head_count': 16, 'attention.head_count_kv': 8, 'attention.key_length': 128, 'feed_forward_length': 6144, 'rope.freq_base': 1e6, 'attention.layer_norm_rms_epsilon': 1e-6, 'nextn_predict_layers': 1})
v = values('-m', qd); check('a draft layer in the file: on', v.get('draft-mtp') == (True, 'built-in'), v.get('draft-mtp')); v = values('-m', qd, '--no-draft-mtp'); check('and off if asked', not v.get('draft-mtp', (None,))[0], v.get('draft-mtp'))
v = values('-m', q4, '--draft-mtp'); check('no draft layer for Quasar', not v.get('draft-mtp', (None,))[0], v.get('draft-mtp')); v = values('-m', q3, '--draft-mtp'); check('guessing with the draft layer', v['draft-mtp'] == (True, 'flag'), v.get('draft-mtp'))
r = run('config', 'show', '-m', q3, '--draft-text'); check('guessing from the text for Qwen3', r[0] == 0 and 'draft-text is ignored' not in r[2], r)
refused('level for loading', 'load-power-mode', 'config', 'show', '--load-power-mode', 'zz')
r = run('config', 'show', '-m', q3, '--config', conf({'args': {'ctx-size': 65536, 'ubatch-size': 4096, 'table': 't'}})); check('values for all models are adapted', r[0] == 0 and r[2].count('instead of') == 1 and 'no engram' in r[2] and ' 40960 ' in r[1], r)
refused('an entry for this model is not', 'does not fit this model', 'config', 'show', '-m', q3, '--config', conf({'models': {'q3.gguf': {'args': {'ctx-size': 65536}}}}))
whole = open(m, 'rb').read(); n = 0
for k in range(0, len(whole), 3):
    open(D+'/m/cut.gguf', 'wb').write(whole[:k]); r = run('scry', D+'/m/cut.gguf'); n += r[0] == 2 and r[2].startswith('hexed: ')
check('every shortened file is refused', n == len(range(0, len(whole), 3)), n)
import random; random.seed(1); n = 0
for _ in range(150):
    b = bytearray(whole)
    for _ in range(random.randint(1, 6)): b[random.randrange(4, len(b))] = random.choice((0, 255, 127, 128, random.randrange(256)))
    open(D+'/m/r.gguf', 'wb').write(b); r = run('scry', D+'/m/r.gguf'); n += r[0] in (0, 2, 3) and 'internal' not in r[2] and 'Sanitizer' not in r[2]
check('damaged files never crash', n == 150, n)
print(f'{done-len(bad)} of {done} checks pass'); sys.exit(bool(bad))
