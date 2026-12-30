"""server_test.py BUILD MODEL [PART...]: hexed everywhere with the fake engine. MODEL gives the vocabulary and the chat template; no DSP is used.
Parts run at the same time, each with a server and a home folder of its own."""
import glob, http.client, json, os, random, re, signal, socket, struct, subprocess, sys, tempfile, threading, time
from concurrent.futures import ThreadPoolExecutor
B, M = map(os.path.abspath, sys.argv[1:3]); W = float(os.environ.get('SLOW', 1))  # SLOW: more patience, for builds with checks
class Part:
    def __init__(s, name): s.name, s.bad, s.done, s.out = name, 0, 0, []; s.t = tempfile.TemporaryDirectory(); s.d = s.t.name; os.makedirs(s.d+'/run', 0o700); os.makedirs(s.d+'/home/.local/bin'); os.symlink(B+'/hexed', s.d+'/home/.local/bin/hexed'); s.p = None
    def check(s, name, ok, *seen):
        s.done += 1
        if not ok: s.bad += 1; s.out.append(f'FAIL {s.name}: {name} '+' '.join(str(x)[:600] for x in seen))
    def env(s, fake=None, **k): return {'HOME': s.d+'/home', 'XDG_RUNTIME_DIR': s.d+'/run', 'PATH': '/usr/bin:/bin', 'LC_ALL': 'C.UTF-8', 'HEXED_ENGINE': B+'/fake_engine', 'HEXED_FAKE': json.dumps(fake or {}), **k}
    def cli(s, *a, **k): r = subprocess.run([B+'/hexed', *a], capture_output=True, text=True, env=s.env(**k), timeout=90); return r.returncode, r.stdout, r.stderr
    def start(s, *a, fake=None, conf=None, wait=True, remember=False, **k):
        if conf is not None: json.dump(conf, open(s.d+'/c.json', 'w')); a = ('--config', s.d+'/c.json', *a)
        s.log = open(s.d+'/out', 'w+'); s.p = subprocess.Popen([B+'/hexed', 'everywhere', '-m', M, '--host', '127.0.0.1', '--port', '0', '-c', '4096', '-n', '1000', '-a', 'm', *([] if remember else ['--fresh']), *a], stdout=s.log, stderr=s.log, env=s.env(fake, **k), start_new_session=True)
        for _ in range(int(400*W)):
            t = open(s.d+'/out').read(); m = re.search(r'127\.0\.0\.1:(\d+)/v1', t)
            if s.p.poll() is not None: return t
            if m and (not wait or 'ready in' in t): s.port = int(m[1]); break
            time.sleep(.05)
        else: raise SystemExit(f'{s.name}: the server does not start: {t}')
        f = s.d+'/home/.config/hexed/api-key'; s.key = open(f).read().strip() if os.path.exists(f) else None; return t
    def stop(s, sig=signal.SIGTERM):
        if s.p and s.p.poll() is None: s.p.send_signal(sig)
        try: return s.p.wait(30*W)
        except subprocess.TimeoutExpired: s.p.kill(); s.check('the server ends', False); return None
    def ask(s, path='/v1/chat/completions', body=None, headers=None, method=None, key=True, raw=False):
        c = http.client.HTTPConnection('127.0.0.1', s.port, timeout=60*W); h = {'Authorization': 'Bearer '+s.key} if key and s.key else {}
        if body is not None: h['Content-Type'] = 'application/json'
        h.update(headers or {}); c.request(method or ('POST' if body is not None else 'GET'), path, body if isinstance(body, (str, bytes)) or body is None else json.dumps(body), h); r = c.getresponse()
        if raw: return c, r
        t = r.read(); c.close()
        try: return r.status, json.loads(t)
        except ValueError: return r.status, t.decode(errors='replace')
    def events(s, body):
        c, r = s.ask(body={**body, 'stream': True}, raw=True); out = []
        end = time.time()+40*W
        for l in r:
            if time.time() > end: raise TimeoutError('the answer does not end')
            l = l.decode().rstrip('\n')
            if l.startswith('data: '): out.append((time.time(), l[6:] if l == 'data: [DONE]' else json.loads(l[6:])))
            elif l: out.append((time.time(), ':'+l))
        c.close(); return r.status, out
    def socket(s, data=b'', limit=30): k = socket.create_connection(('127.0.0.1', s.port), limit*W); k.sendall(data); return k
def rest(k):
    b = b''
    try:
        while (x := k.recv(65536)): b += x
    except OSError: pass
    k.close(); return b
def say(text='ok', **k): return {'messages': [{'role': 'user', 'content': 'SAY'+json.dumps({'text': text, **k})}]}
def code(r): return r[0], r[1]['error']['code'] if isinstance(r[1], dict) and 'error' in r[1] else r[1]
TOOL = [{'type': 'function', 'function': {'name': 'run', 'description': 'runs', 'parameters': {'type': 'object', 'properties': {'cmd': {'type': 'string'}, 'n': {'type': 'integer'}}}}}]
CALL = '<tool_call>\n<function=run>\n<parameter=cmd>\nls "x"\n</parameter>\n<parameter=n>\n3\n</parameter>\n</function>\n</tool_call>'

def memory(p): # what the start says when there is too little memory to keep a second conversation
    said = lambda: [l for l in open(p.d+'/out').read().split('\n') if 'conversation' in l and 'note' in l]
    def go(aside, **k): p.start(fake={'aside': aside}, **k); time.sleep(.5*W); n = said(); p.stop(); return n
    n = go(1); p.check('no memory for a second conversation is said once at the start', len(n) == 1 and 'too little free memory' in n[0], n)
    n = go(2351); p.check('or up to which length one is kept', len(n) == 1 and 'more than about 2300 tokens' in n[0], n)
    p.check('nothing is said with enough memory', go(4097) == [], said()); p.check('nor by an engine that does not know', go(0) == [], said())
    p.check('nor if only one conversation is wanted', go(1, conf={'server': {'conversations': 1}}) == [], said())
def beside(p): # a file found beside the model is used, and never keeps the model from starting
    real = os.path.realpath(M); g = p.d+'/model/'+os.path.basename(real); os.makedirs(p.d+'/model'); A = p.d+'/args'; T = p.d+'/model/any.ts'
    for q in glob.glob(re.sub(r'-00001-of-', '-?????-of-', glob.escape(real))): os.symlink(q, p.d+'/model/'+os.path.basename(q))
    n = os.path.getsize(real); h = 0xcbf29ce484222325
    with open(real, 'rb') as f: a = f.read(65536); f.seek(n-65536); z = f.read()
    for x in n.to_bytes(8, 'little')+a+z: h = (h ^ x)*0x100000001b3 & 2**64-1
    open(T, 'wb').write(bytes(80)+h.to_bytes(8, 'little')+bytes(40)); text = lambda: open(p.d+'/o').read(); got = lambda: open(A).read().split('\n')
    def go(fake, *a):
        if os.path.exists(A): os.unlink(A)
        q = subprocess.Popen([B+'/hexed', 'everywhere', '-m', g, '--host', '127.0.0.1', '--port', '0', *a], stdout=open(p.d+'/o', 'w'), stderr=subprocess.STDOUT, env=p.env(fake, HEXED_FAKE_ARGS=A), start_new_session=True)
        for _ in range(int(400*W)):
            if q.poll() is not None or 'ready in' in text(): break
            time.sleep(.05)
        time.sleep(.2*W); q.poll() is None and q.send_signal(signal.SIGTERM); c = q.wait(30*W); return c, text()
    c, t = go({}); p.check('used', T in got() and 'any.ts, found beside the model' in t, t, got()); f = glob.glob(p.d+'/home/.config/hexed/models/*.json'); p.check('looked for at every start, not saved', len(f) == 1 and 'two-stage' not in open(f[0]).read(), f)
    c, t = go({'refuse': '--two-stage'}); p.check('the engine refuses: once more without', 'ready in' in t and 'starting without the files found beside the model: not enough free memory' in t and T not in got(), t, got())
    c, t = go({'load_fail': 'no luck'}); p.check('refused twice: its reason', c != 0 and 'ready in' not in t and t.count('starting without') == 1 and 'no luck' in t, c, t)
    c, t = go({'refuse': '--two-stage'}, '--two-stage', T); p.check('a file that was asked for is not left out', c != 0 and 'ready in' not in t and 'starting without' not in t and 'not enough free memory' in t, c, t)
    c, t = go({}, '--two-stage', ''); p.check('switched off', T not in got() and 'beside' not in t, t); c, t = go({}); p.check('and it stays off', T not in got() and 'beside' not in t, t, open(f[0]).read())
def api(p):
    t = p.start('--temp', '0.5', '--seed', '9'); p.check('key file', p.key and len(p.key) == 64 and os.stat(p.d+'/home/.config/hexed/api-key').st_mode & 0o777 == 0o600 and p.key not in t, t); p.check('the engine does not get the key', 'environment: no' in open(p.d+'/home/.local/state/hexed/hexed.log').read())
    r = p.ask('/v1/models'); p.check('models', r[0] == 200 and r[1]['data'][0]['id'] == 'm' and r[1]['data'][0]['context_window'] == 4096, r); p.check('model', p.ask('/v1/models/m')[1]['id'] == 'm' and code(p.ask('/v1/models/x')) == (404, 'model_not_found'))
    r = p.ask(body={'messages': [{'role': 'user', 'content': 'hi'}], 'top_k': 7, 'max_tokens': 50, 'model': 'm', 'strange': 1}); m = r[1]['choices'][0]; p.check('plain answer, reasoning not ended', r[0] == 200 and 'temp 0.50, top_k 7, seed 9, most 50' in m['message']['reasoning_content'] and m['message']['content'] == '' and m['finish_reason'] == 'stop', r)
    n = r[1]['usage']; p.check('usage', n['total_tokens'] == n['prompt_tokens']+n['completion_tokens'] and n['prompt_tokens_details'] == {'cached_tokens': 0}, n)
    n = p.ask(body=say('</think>one two three', read_ms=2000, delay_ms=5))[1]; u, t = n['usage'], n['timings']; p.check('speeds', t['prompt_n']+t['cache_n'] == u['prompt_tokens'] and t['predicted_n'] == u['completion_tokens'] and t['cache_n'] == u['prompt_tokens_details']['cached_tokens'] and t['prompt_ms'] > 0 and abs(t['prompt_per_second']-1e3*t['prompt_n']/t['prompt_ms']) < .02*t['prompt_per_second'] and abs(t['predicted_per_second']-1e3*t['predicted_n']/t['predicted_ms']) < .02*t['predicted_per_second'], t)
    r = p.ask(body=say('why</think>\n\nHello 🙂 <|im_start|>.')); m = r[1]['choices'][0]['message']; p.check('reasoning and text', m['reasoning_content'] == 'why' and m['content'] == 'Hello 🙂 .', r)
    r = p.ask(body={**say('x</think>Go.\n'+CALL), 'tools': TOOL})[1]['choices'][0]; c = r['message']['tool_calls'][0]; p.check('tool call', r['finish_reason'] == 'tool_calls' and c['type'] == 'function' and c['function']['name'] == 'run' and json.loads(c['function']['arguments']) == {'cmd': 'ls "x"', 'n': 3} and r['message']['content'] == 'Go.', r)
    r = p.ask(body={**say('</think>'+CALL), 'tools': TOOL, 'tool_choice': 'none'})[1]['choices'][0]; p.check('no tools wanted', 'tool_calls' not in r['message'] and '<function=run>' in r['message']['content'], r)
    r = p.ask(body={'messages': [{'role': 'system', 'content': 's'}, {'role': 'user', 'content': [{'type': 'text', 'text': 'a'}]}, {'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'c', 'type': 'function', 'function': {'name': 'run', 'arguments': '{"cmd": "x"}'}}]}, {'role': 'tool', 'tool_call_id': 'c', 'content': 'SAY{"text": "</think>done"}'}], 'tools': TOOL}); p.check('a tool result', r[1]['choices'][0]['message']['content'] == 'done', r)
    r = p.ask(body={**say('</think>one two three'), 'stop': 'two'})[1]['choices'][0]; p.check('stop text', r['message']['content'] == 'one ' and r['finish_reason'] == 'stop', r); r = p.ask(body={**say('</think>'+'a b '*50), 'max_completion_tokens': 5})[1]; p.check('length', r['choices'][0]['finish_reason'] == 'length' and r['usage']['completion_tokens'] == 5, r)
    r = p.ask('/v1/completions', {'prompt': 'SAY{"text": "plain <b>"}', 'max_tokens': 20}); p.check('completion', r[1]['choices'][0]['text'] == 'plain <b>' and r[1]['object'] == 'text_completion', r)
    for e in ('none', 'low', 'medium', 'xhigh'): p.check('effort '+e, p.ask(body={**say('ok'), 'reasoning_effort': e})[0] == 200)
    r = p.ask(body={**say('direct'), 'chat_template_kwargs': {'enable_thinking': False}}); p.check('without reasoning', r[1]['choices'][0]['message']['content'] == 'direct', r)
    r = p.ask(body={'messages': [{'role': 'user', 'content': 'word '*5000}]}); p.check('too long', code(r) == (400, 'context_length_exceeded') and re.search(r'exceeds the available context size \(4096 tokens\): the prompt has \d{4,}', r[1]['error']['message']), r)
    good = say(); wrong = {'messages': [{}, [], 'x', None, [5], [{'role': 'king', 'content': 'x'}], [{'content': 'x'}], [{'role': 'user', 'content': 5}], [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': 'x'}}]}], [{'role': 'assistant', 'tool_calls': [{}]}]], 'temperature': [-1, 'x', 1e300, True], 'top_p': [2], 'max_tokens': [0, 1.5, -5], 'n': [2], 'logprobs': [True], 'stop': [5, [''], ['a']*17], 'tools': [5, [5], [{'type': 'function'}]], 'tool_choice': ['required', {'type': 'function'}], 'response_format': [{'type': 'json_object'}], 'seed': [1.5, 1e20], 'reasoning_effort': ['much', 5], 'stream': ['yes'], 'stream_options': [5], 'chat_template_kwargs': [5, {'tools': []}, {'messages': []}, {'enable_thinking': 'x'}, {'add_generation_prompt': False}]}
    for k, l in wrong.items():
        for x in l: r = p.ask(body={**good, k: x}); p.check(f'wrong {k}', code(r) == (400, 'invalid_value'), x, r)
    for b in ('', '{', '[]', '5', '{"messages": 1e999}', '{"a":'*100+'1'+'}'*100, '['*200000, b'\xff\xfe{}', '{"messages": [{"role": "user", "content": "\ud800"}]}'.encode('utf-8', 'surrogatepass')): r = p.ask(body=b); p.check('broken body', r[0] == 400 and 'error' in r[1], b[:30], r)
    p.check('another model', code(p.ask(body={**good, 'model': 'gpt'})) == (404, 'model_not_found')); s = p.ask('/v1/status')[1]; p.check('status', s['state'] == 'ready' and s['totals']['requests'] > 10 and s['totals']['failed'] == 0 and p.ask('/metrics')[0] == 200, s)
    log = open(p.d+'/home/.local/state/hexed/hexed.log').read(); p.check('the log holds no texts', 'Hello' not in log and 'ls "x"' not in log and p.key not in log and 'field "strange" is not used' in log); p.stop()

def stream(p):
    p.start(); st, e = p.events({**say('hm so</think>\nHi 日本 there\n'+CALL, delay_ms=1), 'tools': TOOL, 'stream_options': {'include_usage': True}}); j = [x for _, x in e if isinstance(x, dict)]; d = [x['choices'][0]['delta'] for x in j if x['choices']]
    p.check('pieces', st == 200 and d[0] == {'role': 'assistant', 'content': ''} and ''.join(x.get('reasoning_content', '') for x in d) == 'hm so' and ''.join(x.get('content', '') for x in d) == 'Hi 日本 there' and json.loads([x for x in d if 'tool_calls' in x][0]['tool_calls'][0]['function']['arguments']) == {'cmd': 'ls "x"', 'n': 3}, d)
    p.check('end', j[-2]['choices'][0]['finish_reason'] == 'tool_calls' and j[-1]['choices'] == [] and j[-1]['usage']['completion_tokens'] > 5 and e[-1][1] == '[DONE]', e[-3:]); p.check('one id', len({x['id'] for x in j}) == 1)
    p.check('speeds in the last piece', j[-2]['timings']['predicted_n'] == j[-1]['usage']['completion_tokens'] and not any('timings' in x for x in j[:-2]), j[-2])
    st, e = p.events(say('</think>'+'a b c d '*5, delay_ms=30)); p.check('it really streams', e[-1][0]-e[1][0] > .4, e[-1][0]-e[1][0]); r = p.events({'messages': []}); p.check('errors come before the stream', r[0] == 400, r[0])
    st, e = p.events({**say('</think>x'), 'max_tokens': 1}); p.check('length', [x for _, x in e if isinstance(x, dict)][-1]['choices'][0]['finish_reason'] == 'length', e)
    st, e = p.events(say('</think>x', read_ms=13000)); p.check('signs of life while reading', sum(x == ':: keepalive' for _, x in e) >= 1 and e[-1][1] == '[DONE]', e[:3])
    # a client that leaves
    c, r = p.ask(body={**say('x '*900, delay_ms=20), 'stream': True}, raw=True); r.read(300); c.sock.close() if c.sock else r.close(); r.close(); time.sleep(1.5*W); s = p.ask('/v1/status')[1]; p.check('leaving cancels', s['live']['phase'] == 'idle' and s['totals']['cancelled'] == 1, s)
    # a client that never reads
    k = p.socket(); b = json.dumps({**say('y '*300, repeat=3), 'stream': True, 'max_tokens': 900}); k.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 2048); k.sendall(f'POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{p.port}\r\nAuthorization: Bearer {p.key}\r\nContent-Type: application/json\r\nContent-Length: {len(b)}\r\n\r\n{b}'.encode()); time.sleep(1); r = p.ask(body=say('</think>next')); p.check('a client that does not read holds nobody up', r[0] == 200, r); k.close(); p.stop()

def queue(p):
    p.start(conf={'server': {'queue': 2, 'conversation-timeout': 3}}); U = lambda c: {'role': 'user', 'content': c}; res = {}
    def go(n, b): res[n] = (p.ask(body=b), time.time())
    T = [threading.Thread(target=go, args=(i, say(f'</think>{i}', delay_ms=0, read_ms=int(3500*W)))) for i in range(5)]
    for t in T: t.start(); time.sleep(.25)
    h = p.ask('/health'); p.check('health answers while requests wait', h == (200, {'status': 'ok'}), h); s = p.ask('/v1/status')[1]; p.check('waiting', s['waiting'] == 2 and s['live']['phase'] == 'reading', s)
    for t in T: t.join()
    codes = [res[i][0][0] for i in range(5)]; p.check('two wait, the rest is refused', codes == [200, 200, 200, 429, 429] and code(res[3][0])[1] == 'queue_full', codes); p.check('in order', res[0][1] < res[1][1] < res[2][1])
    # two conversations keep their place, and going on reuses what was read
    talk = {}; used = []
    def turn(n, text): l = talk.setdefault(n, [U(f'conversation {n} '+'word '*200)]); r = p.ask(body={'messages': l+[U('SAY{"text": "'+text+'</think>'+text+'"}')]})[1]; talk[n] = l+[U('SAY{"text": "'+text+'</think>'+text+'"}'), {'role': 'assistant', 'content': text, 'reasoning_content': text}]; used.append(r['usage']['prompt_tokens_details']['cached_tokens']); return r['usage']['prompt_tokens']
    a = turn(1, 'one'); b = turn(2, 'two'); used.clear(); turn(1, 'three'); turn(2, 'four'); turn(1, 'five'); turn(2, 'six'); p.check('back and forth is read once', used[0] >= a and used[1] >= b and min(used) >= 200, used, a, b)
    s = p.ask('/v1/status')[1]; p.check('two are held', len(s['conversations']) == 2, s['conversations']); time.sleep(4); s = p.ask('/v1/status')[1]; p.check('the one used less recently is forgotten', len(s['conversations']) == 1, s['conversations']); used.clear(); turn(2, 'x'); turn(1, 'y'); p.check('the other one stayed', used[0] > 200 and used[1] < 100, used)
    c, r = None, None; k = threading.Thread(target=go, args=('a', say('</think>a', read_ms=int(3500*W)))); k.start(); time.sleep(.3); z = p.socket(); b = json.dumps(say('</think>never')); z.sendall(f'POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{p.port}\r\nAuthorization: Bearer {p.key}\r\nContent-Type: application/json\r\nContent-Length: {len(b)}\r\n\r\n{b}'.encode()); time.sleep(.5); w = p.ask('/v1/status')[1]['waiting']; z.close(); time.sleep(1); v = p.ask('/v1/status')[1]['waiting']; k.join(); p.check('who leaves while waiting is taken out', w == 1, w, v); n = p.ask('/v1/status')[1]['totals']['cancelled']; p.check('and never answered', n == 1, n); p.stop()

def crash(p):
    p.start(HEXED_ENGINE_SILENCE='4'); r = p.ask(body=say('a b c d e f', die_after=3)); p.check('an engine that dies', code(r) == (500, 'engine_error') and 'started again' in r[1]['error']['message'], r)
    def ready():
        for _ in range(int(200*W)):
            if p.ask('/health')[0] == 200: return True
            time.sleep(.05)
    p.check('health tells at once', p.ask('/health')[0] == 503); p.check('it comes back', ready()); p.check('and answers', p.ask(body=say('</think>ok'))[1]['choices'][0]['message']['content'] == 'ok')
    r = p.ask(body=say('a b c', fail_after=1)); p.check('a failure without details', code(r) == (500, 'engine_error') and 'secret' not in json.dumps(r[1]), r); p.check('its reason is in the log', '/secret/path' in open(p.d+'/home/.local/state/hexed/hexed.log').read()); p.check('still ready', p.ask('/health')[0] == 200)
    t = time.time(); st, e = p.events(say('</think>a b c d', hang_after=3)); p.check('an engine that hangs', 3 < time.time()-t < 25*W and 'error' in e[-1][1] and e[-1][1] != '[DONE]', e[-2:], time.time()-t); p.check('it comes back again', ready()); s = p.ask('/v1/status')[1]['totals']; p.check('counted', s['restarts'] == 2 and s['failed'] == 3, s)
    r = p.ask(body=say('a b', die_after=0)); t = p.p.wait(30*W); o = open(p.d+'/out').read(); p.check('three failures end the server', t == 1 and 'failed three times' in o, t, o[-500:]); p.check('nothing is left running', not subprocess.run(['pgrep', '-f', p.d], capture_output=True).stdout and p.cli('status')[1] == 'not running\n')
    q = Part('crash at the start'); q.start(fake={'load_fail': 'not enough free memory: 17.6 GB needed'}, wait=False); t = q.p.wait(30*W); o = open(q.d+'/out').read(); p.check('a refusal at the start', t == 1 and 'not enough free memory' in o and 'again' not in o, t, o[-400:])
    q = Part('a note while loading'); a = q.d+'/args'; q.start('--expert-ram', '6G', fake={'load_note': '6.0 GB of the experts are in memory\x1b[2J'}, HEXED_FAKE_ARGS=a); o = open(q.d+'/out').read(); p.check('a note of the engine is shown', 'note: 6.0 GB of the experts are in memory' in o and '\x1b[2J' not in o and 'ready in' in o, o[-400:]); got = open(a).read().split('\n'); p.check('a model without experts gets no cap', '--expert-ram' not in got and '--model' in got and 'expert-ram is ignored' in o, got); q.p.terminate(); q.p.wait(30*W)
    q = Part('dies at the start'); q.start(fake={'load_die': 1}, wait=False); t = q.p.wait(60*W); o = open(q.d+'/out').read(); p.check('dying at every start', t == 1 and 'failed three times' in o, t, o[-400:])

def safety(p):
    t = p.start(conf={'server': {'request-seconds': 3, 'connections': 6, 'max-request-mb': 1}}); H = f'Host: 127.0.0.1:{p.port}\r\n'; A = f'Authorization: Bearer {p.key}\r\n'; J = 'Content-Type: application/json\r\n'
    for path in ('/v1/models', '/v1/status', '/metrics', '/nothing', '/v1/chat/completions'):
        for h in ({}, {'Authorization': 'Bearer x'}, {'Authorization': 'Bearer '}, {'Authorization': p.key[:-1]}, {'Authorization': 'Bearer '+p.key+'0'}, {'x-api-key': 'x'*64}): r = p.ask(path, headers=h, key=False); p.check('a key is needed', code(r) == (401, 'invalid_api_key'), path, h, r)
    p.check('health without a key', p.ask('/health', key=False) == (200, {'status': 'ok'}) and p.ask('/v1/health', key=False)[0] == 200); p.check('the other header', p.ask('/v1/models', headers={'x-api-key': p.key}, key=False)[0] == 200)
    for h in ('evil.example', 'evil.example:%d' % p.port, '127.0.0.1:1', '127.0.0.1', '', '192.168.1.5:%d' % p.port, '[::1'): r = p.ask('/v1/models', headers={'Host': h}); p.check('wrong host', code(r) == (421, 'wrong_host'), h, r)
    p.check('localhost', p.ask('/v1/models', headers={'Host': f'localhost:{p.port}'})[0] == 200); r = p.ask(body=say(), headers={'Origin': 'http://127.0.0.1:%d' % p.port}); p.check('web pages', code(r) == (403, 'origin_refused'), r); p.check('preflight', p.ask('/v1/chat/completions', method='OPTIONS', headers={'Origin': 'http://x'})[0] == 403)
    for ty in ('text/plain', 'application/x-www-form-urlencoded', ''): r = p.ask(body=json.dumps(say()), headers={'Content-Type': ty}); p.check('content type', r[0] == 415, ty, r)
    p.check('charset is fine', p.ask(body=say(), headers={'Content-Type': 'application/json; charset=utf-8'})[0] == 200); p.check('methods', p.ask('/v1/models', method='POST', body='{}')[0] == 405 and p.ask('/v1/chat/completions')[0] == 405 and p.ask('/health', method='DELETE')[0] == 405)
    def raw(b): return rest(p.socket(b if isinstance(b, bytes) else b.encode()))
    for b in ('GET / HTTP/1.1\r\n\r\n\r\n', 'GET  / HTTP/1.1\r\n'+H+'\r\n', 'get /health HTTP/1.1\r\n'+H+'\r\n', 'GET http://x/ HTTP/1.1\r\n'+H+'\r\n', 'GET /health HTTP/2\r\n'+H+'\r\n', 'GET /health HTTP/1.1\r\n'+H+H+'\r\n', 'GET /health HTTP/1.1\r\n'+H+' folded: x\r\n\r\n', 'GET /health HTTP/1.1\r\n'+H+'a b: x\r\n\r\n', 'GET /health HTTP/1.1\r\n'+H+'a: \x01\r\n\r\n', 'GET /he\x00alth HTTP/1.1\r\n'+H+'\r\n', 'GET /health HTTP/1.1\r\n'+H+'x: '+'y'*40000+'\r\n\r\n', 'GET /health HTTP/1.1\r\n'+H+'x: y\r\n'*200+'\r\n',
              'POST /v1/chat/completions HTTP/1.1\r\n'+H+A+J+'Transfer-Encoding: chunked\r\n\r\n0\r\n\r\n', 'POST /v1/chat/completions HTTP/1.1\r\n'+H+A+J+'Content-Length: 2\r\nContent-Length: 3\r\n\r\n{}', 'POST /v1/chat/completions HTTP/1.1\r\n'+H+A+J+'Content-Length: -1\r\n\r\n', 'POST /v1/chat/completions HTTP/1.1\r\n'+H+A+J+'Content-Length: 99999999999999999999\r\n\r\n', 'POST /v1/chat/completions HTTP/1.1\r\n'+H+A+J+'\r\n{}'): r = raw(b); p.check('strange HTTP', re.match(rb'HTTP/1.1 (4\d\d|505) ', r) and b'Connection: close' in r, b[:70], r[:200])
    r = raw('POST /v1/chat/completions HTTP/1.1\r\n'+H+J+'Content-Length: 1000000\r\n\r\n'); p.check('the key is checked before the body', r.startswith(b'HTTP/1.1 401'), r[:100]); r = raw(b'POST /v1/chat/completions HTTP/1.1\r\n'+(H+A+J).encode()+b'Content-Length: 5000000\r\n\r\n'+b' '*3000000); p.check('too large, and the client still gets the reason', r.startswith(b'HTTP/1.1 413'), r[:100])
    t0 = time.time(); k = p.socket(b'GET /health HTT'); r = rest(k); p.check('slow senders are ended', r.startswith(b'HTTP/1.1 408') and 2 < time.time()-t0 < 8*W, r[:80], time.time()-t0); slow = [p.socket(b'GET /he') for _ in range(20)]; r = p.ask('/health'); p.check('idle connections do not keep others out', r[0] == 200, r); [x.close() for x in slow]
    t0 = time.time(); k = p.socket(('POST /v1/chat/completions HTTP/1.1\r\n'+H+A+J+'Content-Length: 900000\r\n\r\n').encode())
    try:
        while time.time()-t0 < 20: k.sendall(b' '); time.sleep(.2)
    except OSError: pass
    p.check('drip by drip counts as a whole', time.time()-t0 < 12*W, time.time()-t0)
    random.seed(4); base = ('POST /v1/chat/completions HTTP/1.1\r\n'+H+A+J+'Content-Length: 60\r\n\r\n'+'{"messages": [{"role": "user", "content": "SAY{}"}], "n": 1}').encode()
    for _ in range(300):
        b = bytearray(base)
        for _ in range(random.randint(1, 5)): i = random.randrange(len(b)); b[i:i+random.randint(0, 3)] = bytes(random.choices((0, 10, 13, 32, 34, 58, 92, 123, 125, 255, random.randrange(256)), k=random.randint(0, 4)))
        k = p.socket(bytes(b)); k.settimeout(.02); 
        try: k.recv(100)
        except OSError: pass
        k.close()
    time.sleep(1); p.check('alive after random requests', p.p.poll() is None and p.ask('/health')[0] == 200, open(p.d+'/out').read()[-1500:]); p.stop()
    q = Part('without a key'); t = q.start('--no-auth'); p.check('no-auth works and still checks the host', q.ask('/v1/models')[0] == 200 and q.ask('/v1/models', headers={'Host': 'evil.example'})[0] == 421 and not os.path.exists(q.d+'/home/.config/hexed/api-key'), t); q.stop()
    e = Part('keys')
    for f, w in ((('--no-auth', '--api-key', 'x'*40), 'contradict'), (('--api-key', 'short'), 'at least 16'), (('--host', 'example.com'), 'numeric address')): r = e.cli('everywhere', '-m', M, '--port', '0', *f); p.check('refused: '+w, r[0] == 2 and w in r[2], r)
    for text, mode, w in (('a'*40, 0o644, 'chmod 600'), ('', 0o600, '32 to 512'), ('short\n', 0o600, '32 to 512'), ('a b'*20, 0o600, 'cannot be sent')): open(e.d+'/k', 'w').write(text); os.chmod(e.d+'/k', mode); r = e.cli('everywhere', '-m', M, '--port', '0', '--api-key-file', e.d+'/k'); p.check('key file: '+w, r[0] == 2 and w in r[2], r)
    os.symlink(e.d+'/k', e.d+'/l'); r = e.cli('everywhere', '-m', M, '--port', '0', '--api-key-file', e.d+'/l'); p.check('a key file that is a link', r[0] == 2 and 'it is a link' in r[2], r)

def belongs(x, d):
    try: return d.encode() in open(f'/proc/{x}/environ', 'rb').read()
    except OSError: return False  # it has just ended
def engines(p): return [x for x in subprocess.run(['pgrep', 'fake_engine'], capture_output=True, text=True).stdout.split() if belongs(x, p.d)]
def hang(p):
    try: p.ask(body=say('a b', hang_after=0))
    except OSError: pass
def life(p):
    p.check('nothing runs', p.cli('status') == (1, 'not running\n', '') and p.cli('stop')[:2] == (0, 'not running\n')); t = p.start(fake={'load_ms': 1500*W}, wait=False); r = p.ask('/health'); p.check('default settings are written once', 'wrote default settings' in t and os.path.exists(p.d+'/home/.config/hexed/config.json'), t); p.check('loading', r == (503, {'status': 'loading'}), r); r = p.ask(body=say()); p.check('too early', code(r) == (503, 'not_ready'), r); r = p.cli('omen'); p.check('status while loading', r[0] == 0 and 'loading' in r[1], r)
    for _ in range(200):
        if p.ask('/health')[0] == 200: break
        time.sleep(.05)
    r = p.cli('status'); p.check('status', r[0] == 0 and re.match(r'running: everywhere, m, 127\.0\.0\.1:\d+, pid \d+, up \d+ s, idle\n', r[1]), r); r = p.cli('status', '--json'); p.check('status as JSON', json.loads(r[1])['status']['state'] == 'ready' and p.key not in r[1], r)
    r = p.cli('everywhere', '-m', M, '--port', '0'); p.check('a second server', r[0] == 5 and 'already running (everywhere, m,' in r[2], r); T = threading.Thread(target=lambda: p.__setattr__('last', p.ask(body=say('a '*900, delay_ms=20)))); T.start(); time.sleep(.5); t0 = time.time(); r = p.cli('banish'); T.join(); p.check('stop', r[:2] == (0, 'stopping ...\nstopped\n') and time.time()-t0 < 10*W and p.p.wait(5) == 0, r, time.time()-t0); p.check('open requests get an answer', code(p.last) == (503, 'engine_error'), p.last)
    p.check('nothing is left', not subprocess.run(['pgrep', '-f', 'fake_engine --model .*--ctx-size 4096.*'+p.d], capture_output=True).stdout and p.cli('status')[0] == 1); t = p.start(); r = p.stop(signal.SIGINT); p.check('Ctrl-C', r == 130 and 'stopped. 0 requests' in open(p.d+'/out').read(), r); p.check('the key stays the same', 'API key' not in t, t)
    os.chmod(p.d+'/run/hexed', 0o755); r = p.cli('status'); p.check('a folder others can read', r[0] == 2 and 'yours alone' in r[2], r); os.chmod(p.d+'/run/hexed', 0o700)
    t = p.start(); os.kill(p.p.pid, signal.SIGKILL); p.p.wait(); time.sleep(1); p.check('after a hard end the engine ends too', p.cli('status')[1] == 'not running\n' and not engines(p), engines(p)); t = p.start(); T = threading.Thread(target=hang, args=(p,)); T.start(); time.sleep(1); os.kill(p.p.pid, signal.SIGKILL); p.p.wait(); T.join(); time.sleep(.5); left = engines(p); p.check('also when the engine hangs', not left, left); t = p.start(); p.check('and a new one starts', 'ready in' in t, t); k = socket.socket(); k.bind(('127.0.0.1', 0)); k.listen(); q = Part('port'); r = q.cli('everywhere', '-m', M, '--host', '127.0.0.1', '--port', str(k.getsockname()[1])); p.check('a taken port', r[0] == 2 and 'is taken' in r[2], r); p.stop()
    os.unlink(p.d+'/home/.config/hexed/config.json'); r = p.cli('everywhere', '--fresh'); p.check('no model', r[0] == 2 and 'no model to load' in r[2], r); r = p.cli('everywhere', '-m', M, HEXED_ENGINE='/nowhere'); p.check('no engine', r[0] == 3 and 'no engine program' in r[2], r)

def remembers(p): # a deployed folder keeps its settings itself: a file for every model, and a start without options loads the last one again
    d = p.d+'/dist'; os.makedirs(d+'/configs', 0o700); subprocess.run(['cp', B+'/hexed', d+'/hexed'], check=True); # not in this process: another thread's child would inherit the open file, and Linux does not start a file that is open for writing
    X = d+'/configs/config.json'; L = d+'/configs/last-start.json'; os.unlink(p.d+'/home/.local/bin/hexed'); os.symlink(d+'/hexed', p.d+'/home/.local/bin/hexed')
    os.makedirs(p.d+'/w', exist_ok=True); open(p.d+'/w/tab.gguf', 'w').write('x'); os.symlink(M, p.d+'/w/rel.gguf'); real = os.path.realpath
    read = lambda f: json.loads(re.sub(r',(\s*[}\]])', r'\1', re.sub(r'("(?:\\.|[^"\\])*")|//[^\n]*|/\*.*?\*/', lambda m: m[1] or '', open(f).read(), flags=re.S)))
    def go(*a, **k): # starts, waits until it is ready, ends it
        with open(p.d+'/o', 'w+') as o:
            q = subprocess.Popen([d+'/hexed', 'everywhere', *a], stdout=o, stderr=o, env=p.env(**k), cwd=p.d+'/w', start_new_session=True)
            for _ in range(int(300*W)):
                t = open(p.d+'/o').read()
                if q.poll() is not None or 'ready in' in t: break
                time.sleep(.05)
            if q.poll() is None: q.send_signal(signal.SIGTERM)
            q.wait(30*W); return open(p.d+'/o').read()
    def show(*a, mode='everywhere'): r = subprocess.run([d+'/hexed', 'config', 'show', mode, '--json', *a], capture_output=True, text=True, env=p.env(), cwd=p.d+'/w', timeout=30); return {x['name']: (x['value'], x['origin']) for x in json.loads(r.stdout)['settings']} if not r.returncode else {'error': r.stderr}
    Z = '--host', '127.0.0.1', '--port', '0'
    D = d+'/configs/models'; J = lambda n: f'{D}/{n}.json'; files = lambda: sorted(os.listdir(D)) if os.path.isdir(D) else []; raw = lambda f: open(f).read(); last = lambda: json.load(open(L)).get('last')
    def put(f, x): open(f, 'w').write(x if isinstance(x, str) else json.dumps(x))
    def conf(*a, mode='everywhere'): r = subprocess.run([d+'/hexed', 'config', 'show', mode, *a], capture_output=True, text=True, env=p.env(), cwd=p.d+'/w', timeout=30); return r.returncode, r.stdout, r.stderr
    t = go('-m', p.d+'/nothing.gguf'); p.check('a wrong name writes nothing', os.listdir(d+'/configs') == [], t)
    N = os.path.basename(json.loads(conf('--json', '-m', M)[1])['model_file'])[:-5]; O = 'models/'+N+'.json'; p.check('looking writes nothing', os.listdir(d+'/configs') == [] and 'made when it is loaded' in conf('-m', M)[1])
    t = go('-m', M, *Z, '-c', '8192', '--temp', '0.5', '--draft-max', '3', '--no-auth'); c = read(X); p.check('the config lies in the folder', 'ready in' in t and X in t and os.stat(X).st_mode & 0o777 == 0o600 and not os.path.exists(p.d+'/home/.config/hexed/config.json'), t)
    p.check('model and table for both', all(c[w]['args'].get('model') == os.path.realpath(M) and ('table' in c[w]['args']) == ('table' in c['here']['args']) for w in ('here', 'everywhere')), c); p.check('a file for the model, private', files() == [N+'.json'] and os.stat(J(N)).st_mode & 0o777 == 0o600 and os.stat(D).st_mode & 0o777 == 0o700 and os.stat(L).st_mode & 0o777 == 0o600 and sorted(os.listdir(d+'/configs')) == ['config.json', 'last-start.json', 'models'], files())
    c = read(J(N)); p.check('with the options of the start', c == {'version': 1, 'args': {'model': M, 'ctx-size': 8192, 'temp': .5, 'draft-max': 3}, 'everywhere': {'args': {'host': '127.0.0.1', 'port': 0}}}, c); p.check('it says so', 'saved for this model in '+J(N)+': ' in t and 'ctx-size 8192' in t and 'no-auth' not in raw(J(N)) and last() == N, t)
    v = show(); p.check('loaded last, used again', v['ctx-size'] == (8192, O) and v['temp'] == (.5, O) and v['port'] == (0, O) and v['draft-max'] == (3, O) and v['model'] == (M, O) and v.get('no-auth', (False,))[0] is not True, v); h = show(mode='here'); p.check('for here, too, but not where to listen', h['ctx-size'] == (8192, O) and h['port'][1] != O and h['host'][0] == '127.0.0.1', h)
    b4 = raw(J(N)); t = go(); p.check('a start without options is the same again', 'context 8192' in t and 'ready in' in t and 'using the settings of '+N in t and '127.0.0.1' in t and 'saved' not in t and raw(J(N)) == b4, t)
    put(J(N), '{ // mine\n  "version": 1,\n  "args": {\n    "model": '+json.dumps(M)+', /* big */\n    "ctx-size": 8192, // enough\n    "temp": 0.5, // calm\n  },\n  "everywhere": { "args": { "host": "127.0.0.1", "port": 0 } }, // local\n}\n'); t = go('-c', '4096', '--top-k', '7'); x = raw(J(N)); p.check('options change only their values', '"ctx-size": 4096, // enough' in x and all(k in x for k in ('// mine', '/* big */', '// calm', '// local', '"temp": 0.5')) and show()['top-k'] == (7, O) and 'ctx-size 4096, top-k 7' in t, x, t)
    b4 = raw(J(N)); go('--fresh', *Z, '-m', M, '-c', '2048'); v = show('--fresh'); p.check('--fresh leaves it out and as it is', raw(J(N)) == b4 and v['ctx-size'] == (32768, 'built-in') and v['port'][0] == 8642, v); v = show('--temp', '0.7'); p.check('an option given now counts more', v['temp'] == (.7, 'flag') and v['ctx-size'][0] == 4096 and raw(J(N)) == b4, v)
    c = read(X); c['args']['ctx-size'] = 65536; c['env']['HOST_ENGINE_POWER_MODE'] = 'balanced'; c['models'] = {os.path.basename(M): {'args': {'seed': 5, 'temp': .9}}}; put(X, c); go('--power-mode', 'burst'); v = show(); p.check('it counts before the config file', v['ctx-size'] == (4096, O) and v['temp'] == (.5, O) and v['seed'] == (5, 'models in the config file') and v['power-mode'] == ('burst', O), v)
    e = read(J(N)); e['here'] = {'args': {'ctx-size': 16384}}; put(J(N), e); p.check('one command apart', show(mode='here')['ctx-size'][0] == 16384 and show()['ctx-size'][0] == 4096)
    b4 = raw(J(N)); os.unlink(J(N)); t = go(*Z, '--temp', '0.6'); x = raw(J(N)); p.check('a new file takes over the entry in the config file', read(J(N))['args'] == {'model': real(M), 'ctx-size': 65536, 'seed': 5, 'temp': .6, **({'table': c['everywhere']['args']['table']} if c['everywhere']['args'].get('table') else {})} and 'can be deleted in the config file' in t and '"everywhere": {\n    "args": {\n      "host": "127.0.0.1",\n      "port": 0\n    }\n  }\n}' in x, x, t); put(J(N), b4)
    # names
    for n in (N, N+'.json', N.upper(), os.path.basename(M).replace('-00001-of-00002', '') if N in os.path.basename(M).lower() else N): v = show('--config', n); p.check('--config '+n, v.get('ctx-size') == (4096, O), v)
    p.check('by its path as well', show('--config', J(N))['ctx-size'] == (4096, O) and show('--config', '../dist/configs/models/'+N+'.json')['ctx-size'] == (4096, O)); r = conf('--config', N[:-1]+'x'); p.check('a wrong name', r[0] == 2 and 'did you mean '+N in r[2] and 'There are:' in r[2], r)
    for bad, w in (('', 'takes the name'), ('..', 'cannot be a name'), ('.x', 'cannot be a name'), ('a\x1bb', 'cannot be a name')): r = conf('--config', bad); p.check('no name: '+repr(bad), r[0] == 2 and w in r[2] and '\x1b' not in r[2], r)
    m2 = p.d+'/small/'+os.path.basename(M); os.makedirs(p.d+'/small')
    for q in glob.glob(re.sub(r'-00001-of-', '-?????-of-', glob.escape(real(M)))): # another file, not a link to the same place; all parts of a split model
        try: os.link(q, p.d+'/small/'+os.path.basename(q))
        except OSError: subprocess.run(['cp', '--reflink=auto', q, p.d+'/small/'], check=True)
    t = go('-m', m2, *Z); p.check('another file of the same name gets a file of its own', files() == [N+'-2.json', N+'.json'] and last() == N+'-2' and show()['model'][0] == m2, files(), t); p.check('a new model starts with what fits it, now and later', show()['ctx-size'] == (32768, 'built-in') and show()['seed'][0] == 5 and show()['power-mode'][0] == 'balanced' and "starts with hexed's defaults: ctx-size in the config file are for "+os.path.basename(real(M)) in t and "hexed's defaults" not in conf()[2] and 'ctx-size' not in read(J(N+'-2'))['args'], show(), t); v = show('-m', M); p.check('and the first keeps its own', v['ctx-size'] == (4096, O), v)
    t = go('--config', N, '--seed', '8'); p.check('loaded by name', last() == N and show()['seed'] == (8, O) and 'using the settings' not in t, t); r = conf('--config', N, '-m', m2); p.check('settings of another model', r[0] == 2 and 'belongs to another model' in r[2], r)
    t = go('--config', 'quick', '-m', M, *Z, '-c', '2048'); p.check('a name of your own', 'quick.json' in files() and last() == 'quick' and show()['ctx-size'] == (2048, 'models/quick.json') and show('-m', M)['ctx-size'][0] == 2048 and show('--config', N)['ctx-size'][0] == 4096, files(), t)
    os.unlink(J('quick')); r = conf(); p.check('gone: the config file names the model', r[0] == 0 and 'are gone' in r[2] and '4096' in r[1], r); os.unlink(m2); os.unlink(L); put(L, {'last': N+'-2'}); t = go(); p.check('a model that is gone', 'cannot open the model' in t and N+'-2 name' in t and '--config NAME' in t, t)
    m3 = p.d+'/other/'+os.path.basename(M); os.makedirs(p.d+'/other'); os.symlink(M, m3); go('-m', m3, *Z); p.check('the same file by a link', files() == [N+'-2.json', N+'.json'] and last() == N, files()); os.unlink(J(N+'-2'))
    e = read(J(N)); e['args']['model'] = p.d+'/moved/away.gguf'; put(J(N), e); go('-m', M, *Z); p.check('a model that was moved keeps its settings', files() == [N+'.json'] and real(read(J(N))['args']['model']) == real(M) and read(J(N))['args']['ctx-size'] == 4096, read(J(N)))
    go('-m', 'rel.gguf', '--table', 'tab.gguf'); p.check('names from the folder it was started in', read(J(N))['args']['table'] == p.d+'/w/tab.gguf', read(J(N)))
    # damaged and strange files
    good = raw(J(N))
    for bad, w in (('{', 'not valid JSON'), ('[]', 'one object'), ('{"args": {"modle": 1}}', 'did you mean "model"'), ('{"args": {"temp": 1}}', '"args.model" is missing'), ('{"args": {"model": "x"}, "harness": {}}', 'counts for all models'), ('{"args": {"model": "x", "temp": "hot"}}', '"args.temp"'), ('{"args": {"model": "x"}, "here": {"args": {"model": "y"}}}', 'one for both'), ('{"version": 2, "args": {"model": "x"}}', 'another version')): put(J(N), bad); r = conf('--config', N); p.check('refused: '+bad[:40], r[0] == 2 and w in r[2] and J(N) in r[2], r); t = go('-m', M) if bad == '{' else ''; p.check('and never written over', raw(J(N)) == bad, t)
    put(J(N), good); put(D+'/broken.json', '{'); p.check('a damaged one beside it does no harm', show('-m', M)['ctx-size'][0] == 4096 and show()['ctx-size'][0] == 4096); os.unlink(D+'/broken.json')
    for bad in ('', '{', '[]', '{"last": 5}', '{"last": "../../x"}', '{"everywhere": {"set": {"temp": "x", "nothing": 1, "api-key": "k"}, "file": {}, "model": 7}}'): put(L, bad); v = show(); p.check('a damaged note does no harm: '+bad[:20], 'error' not in v, v)
    os.unlink(L); os.symlink(p.d+'/elsewhere', L); go('-m', M, *Z); p.check('never written through a link', not os.path.exists(p.d+'/elsewhere') and not os.path.islink(L))
    # a file elsewhere stands alone
    f = p.d+'/own.json'; put(f, {'args': {'model': M, 'predict': 77}}); b4 = raw(f), raw(J(N)); t = go('--config', f, *Z, '-c', '8192'); v = show(); p.check('a config file by its path, used again', v['predict'] == (77, 'args in the config file') and v['ctx-size'][0] == 32768 and last() == f, v, t); p.check('neither it nor the model file is changed', (raw(f), raw(J(N))) == b4 and 'not saved' in t, t); v = show('-m', M); p.check('-m leaves it', v['ctx-size'] == (4096, O), v); os.unlink(f); v = show(); p.check('or found missing', 'error' not in v and v['predict'][0] != 77, v)
    # what versions up to pre.5.1 noted
    def old(**k): os.unlink(J(N)) if os.path.exists(J(N)) else None; put(L, {'everywhere': {'model': M, 'config': '', 'set': {'predict': 700, 'ctx-size': 4096, 'host': '127.0.0.1', 'port': 0}, 'file': {'predict': None, 'ctx-size': 65536, 'host': '0.0.0.0', 'port': 8642}, **k}, 'here': {'model': M, 'config': '', 'set': {'top-p': .3}, 'file': {'top-p': None}}})
    old(); v = show(); p.check('the last start of an older version', v['predict'] == (700, 'last start') and v['ctx-size'] == (4096, 'last start'), v); t = go('--seed', '9'); c = read(J(N)); p.check('is taken over', c['args'] == {'model': M, 'temp': .9, 'predict': 700, 'ctx-size': 4096, 'seed': 9} and c['everywhere']['args'] == {'host': '127.0.0.1', 'port': 0} and last() == N and 'everywhere' not in json.load(open(L)), c, t); p.check('that of the other command waits', show(mode='here')['top-p'] == (.3, 'last start') and show(mode='here')['predict'] == (700, O), show(mode='here'))
    old(); os.link(real(M), m2); go('-m', m2, *Z); v = show('-m', M); p.check('that of another model waits until it is loaded', v['predict'] == (700, 'last start') and show()['model'][0] == m2 and show()['predict'][0] != 700, v, show()); go('-m', M); p.check('and is taken over then', show()['model'][0] == M and show()['predict'][0] == 700 and 'everywhere' not in json.load(open(L)), show()); os.unlink(m2)
    for x in files(): os.unlink(D+'/'+x)
    old(file={'predict': None, 'ctx-size': 1}); v = show(); p.check('not what the config file has changed since', v['ctx-size'][0] == 65536 and v['predict'][0] == 700, v); os.unlink(X); os.unlink(L); go('-m', M, *Z); os.unlink(X)
    r = subprocess.run([d+'/hexed', 'config', 'init'], capture_output=True, text=True, env=p.env()); c = read(X); p.check('config init takes the model loaded last', r.returncode == 0 and c['here']['args']['model'] == os.path.realpath(M), r, c); os.unlink(X); os.unlink(L); r = subprocess.run([d+'/hexed', 'config', 'init'], capture_output=True, text=True, env=p.env()); c = read(X); p.check('or leaves it to be filled in', r.returncode == 0 and c['here']['args']['model'] == '' and c['everywhere']['args']['table'] == '' and show()['model'][0] is None, c, show()); t = go(); p.check('and says where', 'no model to load' in t and X in t, t)
    os.chmod(d+'/configs', 0o777); r = subprocess.run([d+'/hexed', 'config', 'path'], capture_output=True, text=True, env=p.env()); p.check('a folder that others can write to is not used', '.config/hexed' in r.stdout, r)

parts = {f.__name__: f for f in (api, stream, queue, crash, safety, life, remembers, beside, memory)}; names = sys.argv[3:] or list(parts)
def run(n):
    p = Part(n); t = time.time()
    try: parts[n](p)
    except BaseException as e: import traceback; p.bad += 1; p.out.append(f'FAIL {n}: '+''.join(traceback.format_exception(e))[-900:]+(open(p.d+'/out').read()[-900:] if os.path.exists(p.d+'/out') else ''))
    finally:
        if p.p and p.p.poll() is None: os.killpg(p.p.pid, signal.SIGKILL)
        for x in engines(p): os.kill(int(x), signal.SIGKILL)
    return p, time.time()-t
with ThreadPoolExecutor(len(names)) as x: R = list(x.map(run, names))
for p, t in R: print('\n'.join(p.out[:12])+('\n' if p.out else '')+f'{p.name}: {p.done-p.bad} of {p.done} checks pass ({t:.0f} s)')
sys.exit(any(p.bad for p, _ in R))
