"""hub_test.py BUILD: hexed summon against a stand-in for Hugging Face on this machine; nothing goes to the internet. The files themselves come from
a second address, as they do there, so that a token sent along with a redirect would be seen. The stand-in also breaks off, lies and refuses."""
import hashlib, json, os, pty, re, signal, socket, subprocess, sys, tempfile, threading, time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
B = os.path.abspath(sys.argv[1]); COMMIT = '0123456789abcdef0123456789abcdef01234567'; TOKEN = 'hf_TestTokenThatNobodyMaySee123'
def data(n, seed):
    o = b''.join(hashlib.sha256(f'{seed}{i}'.encode()).digest() for i in range(n//32+1)); return o[:n]
class Hub:
    def __init__(s, files, **behave):
        s.files, s.b, s.seen, s.cuts, s.lock = files, behave, [], dict(behave.get('cuts', {})), threading.Lock(); hub = s; s.repos = behave.get('repos', {}); s.all = {**files, **{i+'/'+n: d for i, x in s.repos.items() for n, d in x.get('files', {}).items()}}
        class Main(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'
            def log_message(q, *a): pass
            def say(q, code, body=b'', **h):
                q.send_response(code); [q.send_header(k.replace('_', '-'), v) for k, v in h.items()]; q.send_header('Content-Length', str(len(body))); q.end_headers(); q.wfile.write(body)
            def do_GET(q):
                with hub.lock: hub.seen.append(('hub', q.path, q.headers.get('Authorization'), q.headers.get('Range')))
                if hub.b.get('error'): c, code = hub.b['error']; return q.say(c, b'{"error":"no"}', **({'X_Error_Code': code} if code else {}))
                if hub.b.get('shaky', 0) > 0: hub.b['shaky'] -= 1; return q.say(503)
                says = lambda id: {k: v for k, v in hub.repos.get(id, {}).items() if k != 'files'}
                m = re.fullmatch(r'/api/models/([^/]+/[^/?]+)', q.path)
                if m: return q.say(200, json.dumps({'id': m[1], **says(m[1])}).encode()) if m[1] in hub.repos else q.say(401, X_Error_Code='RepoNotFound')
                m = re.fullmatch(r'/api/models/([^/]+/[^/]+)/revision/([^?]+)\?blobs=true', q.path)
                if m:
                    if hub.b.get('junk'): return q.say(200, b'<html>')
                    if hub.b.get('private') and q.headers.get('Authorization') != 'Bearer '+TOKEN: return q.say(401, X_Error_Code='RepoNotFound')
                    sib = []
                    for n, d in hub.repos.get(m[1], {}).get('files', hub.files).items():
                        big = n.endswith(('.gguf', '.safetensors')); size = hub.b.get('sizes', {}).get(n, len(d)); x = {'rfilename': n, 'size': size, 'blobId': hashlib.sha1(b'blob %d\0' % len(d)+d).hexdigest()}
                        if big: x['lfs'] = {'sha256': hub.b.get('sums', {}).get(n, hashlib.sha256(d).hexdigest()), 'size': size, 'pointerSize': 130}
                        sib.append(x)
                    return q.say(200, json.dumps({'id': m[1], 'sha': COMMIT, 'gated': hub.b.get('gated', False), 'siblings': sib, **says(m[1])}).encode())
                m = re.fullmatch(r'/([^/]+/[^/]+)/resolve/'+COMMIT+'/(.+)', q.path); n = m and (m[1]+'/' if 'files' in hub.repos.get(m[1], {}) else '')+m[2]
                if m and n in hub.all: return q.say(302, b'moved', Location=hub.b.get('away') or f'http://127.0.0.1:{hub.cdn.server_port}/{n}')
                q.say(404, X_Error_Code='EntryNotFound')
        class Cdn(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'
            def log_message(q, *a): pass
            def do_GET(q):
                with hub.lock: hub.seen.append(('cdn', q.path, q.headers.get('Authorization'), q.headers.get('Range')))
                n = q.path[1:]; d = hub.all[n]+hub.b.get('extra', b''); a = 0; r = q.headers.get('Range')
                if r and not hub.b.get('no_range'): a = int(r[6:-1])
                if a and hub.b.get('wrong_range'): hub.b['wrong_range'] = False; a -= 1
                if a > len(d): q.send_response(416); q.send_header('Content-Length', '0'); q.end_headers(); return
                q.send_response(206 if r and not hub.b.get('no_range') else 200); q.send_header('Content-Length', str(len(d)-a)); r and q.send_header('Content-Range', f'bytes {a}-{len(d)-1}/{len(d)}'); q.end_headers()
                with hub.lock: k = hub.cuts.get(n, []); cut = k.pop(0) if k else None
                try:
                    if cut is not None: q.wfile.write(d[a:a+cut]); q.wfile.flush(); q.close_connection = True; q.connection.shutdown(socket.SHUT_RDWR); return
                    step = hub.b.get('slow')
                    if step:
                        for i in range(a, len(d), step): q.wfile.write(d[i:i+step]); q.wfile.flush(); time.sleep(.02)
                    else: q.wfile.write(d[a:])
                except OSError: pass
        s.main, s.cdn = ThreadingHTTPServer(('127.0.0.1', 0), Main), ThreadingHTTPServer(('127.0.0.1', 0), Cdn)
        for x in (s.main, s.cdn): x.daemon_threads = True; threading.Thread(target=x.serve_forever, args=(.05,), daemon=True).start()
    def close(s): [x.shutdown() or x.server_close() for x in (s.main, s.cdn)]
F = {'README.md': b'hello\n', 'config.json': b'{"a": 1}', 'tokenizer.json': b'{}', 'model-00001-of-00002.safetensors': data(9000, 'a'), 'model-00002-of-00002.safetensors': data(8000, 'b'), 'model.safetensors.index.json': b'{"x": 2}',
     'M-Q4_K_M.gguf': data(3000000, 'c'), 'M-Q4_K_S.gguf': data(1000, 'd'), 'M-IQ3_S.gguf': data(1000, 'e'), 'BF16/M-BF16-00001-of-00003.gguf': data(5000, 'f'), 'BF16/M-BF16-00002-of-00003.gguf': data(5001, 'g'), 'BF16/M-BF16-00003-of-00003.gguf': data(5002, 'h'),
     'M-Q8_0-00001-of-00002.gguf': data(100, 'i'), 'mmproj-M-F16.gguf': data(700, 'j'), 'M-engram-IQ4_NL.gguf': data(800, 'k'), 'M-Q6_K.gguf': data(900, 'l'), 'other/M-Q6_K.gguf': data(901, 'm')}
class Part:
    def __init__(s, name): s.name, s.done, s.bad, s.out = name, 0, 0, []; s.t = tempfile.TemporaryDirectory(); s.d = s.t.name; s.hubs = []
    def check(s, what, ok, *seen):
        s.done += 1
        if not ok: s.bad += 1; s.out.append(f'FAIL {s.name}: {what} '+' '.join(str(x)[:700] for x in seen))
    def hub(s, files=F, **k): h = Hub(files, **k); s.hubs.append(h); return h
    def env(s, h, **e): return {'HOME': s.d, 'PATH': '/usr/bin', 'HEXED_TEST_HUB': f'http://127.0.0.1:{h.main.server_port}', **e}
    def run(s, h, *a, env={}, cmd='summon', hf='up/mod', **k): r = subprocess.run([B+'/hexed', cmd, *(['--hf', hf] if hf else []), *a], capture_output=True, text=True, stdin=subprocess.DEVNULL, env=s.env(h, **env), timeout=60, **k); return r.returncode, r.stdout, r.stderr
    def files(s, d): return sorted(os.path.relpath(os.path.join(r, f), d) for r, _, x in os.walk(d) for f in x)
    def same(s, d, *names): return all(open(d+'/'+n, 'rb').read() == F[n] for n in names)

def names(p):
    h = p.hub(); r = p.run(h); p.check('the list', r[0] == 0 and all(x in r[1] for x in ('Q4_K_M', 'IQ3_S', '(3 parts)', 'INCOMPLETE', 'safetensors', 'beside the models')) and r[1].index('beside') < r[1].index('mmproj') and r[1].index('beside') < r[1].index('engram'), r); p.check('listing writes nothing', p.files(p.d) == []); p.check('both names', p.run(h, cmd='download')[1] == r[1])
    def dry(t): r = p.run(h, '--target', t, '--dry-run'); return r[0], [l.split()[-1] for l in r[1].splitlines()[1:-1]], r[2]
    for t, want in (('Q4_K_M', ['M-Q4_K_M.gguf']), ('iq3_s', ['M-IQ3_S.gguf']), ('BF16', [f'M-BF16-0000{i}-of-00003.gguf' for i in (1, 2, 3)]), ('BF16/M-BF16-00002-of-00003.gguf', [f'M-BF16-0000{i}-of-00003.gguf' for i in (1, 2, 3)]), ('mmproj-M-F16.gguf', ['mmproj-M-F16.gguf']), ('other/M-Q6_K.gguf', ['other/M-Q6_K.gguf']), ('README.md', ['README.md']),
                    ('SafeTensors', ['model-00001-of-00002.safetensors', 'model-00002-of-00002.safetensors', 'config.json', 'tokenizer.json', 'model.safetensors.index.json'])): r = dry(t); p.check('target '+t, r[0] == 0 and r[1] == want, r)
    r = dry('model-00001-of-00002.safetensors'); p.check('a weights file by name brings what describes it', r[0] == 0 and sorted(r[1]) == ['config.json', 'model-00001-of-00002.safetensors', 'model-00002-of-00002.safetensors', 'model.safetensors.index.json', 'tokenizer.json'], r)
    q = p.hub({'my_dflash2.safetensors': b'x'*90, 'config.json': b'{"dflash_config": {}}', 'README.md': b'r'}); r = p.run(q, '--target', 'safetensors', '--out', p.d+'/dr'); p.check("a drafter's own repository", r[0] == 0 and p.files(p.d+'/dr') == ['config.json', 'hexed-origin.json', 'my_dflash2.safetensors'] and 'hexed brew '+p.d+'/dr/my_dflash2.safetensors --for' in r[1], r, p.files(p.d)); [os.unlink(p.d+'/dr/'+x) for x in os.listdir(p.d+'/dr')]; os.rmdir(p.d+'/dr')
    for t, want in (('Q4_K', 'nothing in'), ('Q5_K_M', 'nothing in'), ('F16', 'nothing in'), ('IQ4_NL', 'nothing in'), ('Q6_K', 'more than one file fits'), ('Q8_0', 'incomplete'), ('m-q4_k_m.gguf', 'nothing in')): r = dry(t); p.check('refused target '+t, r[0] == 2 and want in r[2], r)
    p.check('dry runs write nothing', p.files(p.d) == [])
    for id in ('x', 'a/b/c', '../b', 'a/..', '-a/b', 'a/b?x', 'a/b c', '.a/b'): r = p.run(h, hf=None, *['--hf='+id]); p.check('refused repository '+id, r[0] == 2 and 'UPLOADER/MODEL' in r[2], r)
    for a, w in ((['--revision', '../x'], '--revision takes'), (['--targe', 'x'], 'did you mean --target'), (['extra'], 'unexpected'), (['--out'], 'needs a value'), (['--target', 'a', '--target', 'b'], 'given twice')): r = p.run(h, *a); p.check('refused '+a[0], r[0] == 2 and w in r[2], r)
    r = p.run(h, hf=None); p.check('without a model', r[0] == 2 and 'which model' in r[2], r); r = p.run(h, env={'HEXED_TEST_HUB': 'http://example.com'}); p.check('the test address is only for this machine', r[0] == 2 and 'only for tests' in r[2], r)
    e = p.hub({'M-Q4_0.gguf': b'x', '../evil.gguf': b'x', '/etc/evil-Q4_0.gguf': b'x', 'a/../../evil-Q4_0.gguf': b'x', '.bashrc': b'x', 'a/.ssh/k': b'x', 'n\nx-Q4_0.gguf': b'x', 'a\\b-Q4_0.gguf': b'x'}); r = p.run(e); p.check('names that lead elsewhere are left out', 'evil' not in r[1] and 'bashrc' not in r[1] and r[1].count('.gguf') == 1, r)
    big = p.hub(sizes={'M-IQ3_S.gguf': 10**15}); r = p.run(big, '--target', 'IQ3_S'); p.check('too large for the disk', r[0] == 2 and 'not enough room' in r[2] and p.files(p.d) == [], r)

def fetch(p):
    o = p.d+'/o'; h = p.hub(); r = p.run(h, '--target', 'Q4_K_M', '--out', o); p.check('a file arrives', r[0] == 0 and p.same(o, 'M-Q4_K_M.gguf') and p.files(o) == ['M-Q4_K_M.gguf', 'hexed-origin.json'], r, p.files(o)); j = json.load(open(o+'/hexed-origin.json')); p.check('where it came from', j['files']['M-Q4_K_M.gguf']['commit'] == COMMIT and j['files']['M-Q4_K_M.gguf']['repository'] == 'up/mod', j)
    n = len(h.seen); r = p.run(h, '--target', 'Q4_K_M', '--out', o); p.check('not fetched twice', r[0] == 0 and 'there already' in r[1] and len(h.seen) == n+1, r, h.seen[n:]); r = p.run(h, '--target', 'BF16', '--out', o); p.check('all parts, in their folder', r[0] == 0 and p.same(o, *[f'BF16/M-BF16-0000{i}-of-00003.gguf' for i in (1, 2, 3)]) and len(json.load(open(o+'/hexed-origin.json'))['files']) == 4, r)
    r = p.run(h, '--target', 'safetensors', '--out', o+'/st'); p.check('small files are checked, too', r[0] == 0 and p.same(o+'/st', 'config.json', 'model-00002-of-00002.safetensors') and 'original weights' in r[1], r); r = p.run(h, '--target', 'IQ3_S'); p.check('the usual folder', r[0] == 0 and p.same(p.d+'/.local/share/hexed/models/up/mod', 'M-IQ3_S.gguf'), r)
    open(o+'/M-IQ3_S.gguf', 'wb').write(b'mine'); r = p.run(h, '--target', 'IQ3_S', '--out', o); p.check('another file of that name stays', r[0] == 2 and 'not changed' in r[2] and open(o+'/M-IQ3_S.gguf', 'rb').read() == b'mine', r)
    os.makedirs(p.d+'/l'); os.symlink(p.d, p.d+'/l/BF16'); r = p.run(h, '--target', 'BF16', '--out', p.d+'/l'); p.check('never through a link', r[0] == 2 and 'link' in r[2] and not os.path.exists(p.d+'/M-BF16-00001-of-00003.gguf'), r)
    s = p.hub(shaky=2); r = p.run(s, '--target', 'IQ3_S', '--out', p.d+'/s'); p.check('a server with hiccups', r[0] == 0 and p.same(p.d+'/s', 'M-IQ3_S.gguf'), r)

def broken(p):
    N = 'M-Q4_K_M.gguf'; T = ('--target', 'Q4_K_M', '--out'); size = len(F[N])
    h = p.hub(cuts={N: [100000, 0, 700001, 1]}); r = p.run(h, *T, p.d+'/a'); g = [x[3] for x in h.seen if x[0] == 'cdn']; p.check('it goes on after every break', r[0] == 0 and p.same(p.d+'/a', N) and g == [None, 'bytes=100000-', 'bytes=100000-', 'bytes=800001-', 'bytes=800002-'], r, g)
    h = p.hub(cuts={N: [1000]*6}); r = p.run(h, *T, p.d+'/b'); f = p.files(p.d+'/b'); p.check('it gives up in the end and keeps what is there', r[0] == 1 and 'again and again' in r[2] and len(f) == 1 and f[0].endswith('.part') and os.path.getsize(p.d+'/b/'+f[0]) == 6000, r, f); r = p.run(h, *T, p.d+'/b'); p.check('the same command goes on', r[0] == 0 and p.same(p.d+'/b', N) and h.seen[-1][3] == 'bytes=6000-' and len(p.files(p.d+'/b')) == 2, r, h.seen[-1])
    h = p.hub(cuts={N: [50000]}, no_range=True); r = p.run(h, *T, p.d+'/c'); p.check('a server that always starts at the beginning', r[0] == 0 and p.same(p.d+'/c', N), r); h = p.hub(cuts={N: [50000]}, wrong_range=True); r = p.run(h, *T, p.d+'/d'); p.check('a wrong place is noticed', r[0] == 0 and p.same(p.d+'/d', N), r)
    h = p.hub(sums={N: '0'*64}); r = p.run(h, *T, p.d+'/e'); p.check('a wrong checksum', r[0] == 1 and 'not what the repository states' in r[2] and p.files(p.d+'/e') == [], r); h = p.hub(extra=b'more'); r = p.run(h, *T, p.d+'/f'); p.check('more bytes than stated', r[0] == 1 and 'more bytes' in r[2] and N not in p.files(p.d+'/f'), r)
    os.makedirs(p.d+'/g'); part = p.d+'/g/'+N+'.'+hashlib.sha256(F[N]).hexdigest()[:12]+'.part'; open(part, 'wb').write(b'\0'*size); h = p.hub(); r = p.run(h, *T, p.d+'/g'); p.check('a spoilt part does not become the file', r[0] == 1 and N not in p.files(p.d+'/g'), r); r = p.run(h, *T, p.d+'/g'); p.check('and the next try is clean', r[0] == 0 and p.same(p.d+'/g', N), r); open(part, 'wb').write(b'\0'*(size+5)); os.unlink(p.d+'/g/'+N); r = p.run(h, *T, p.d+'/g'); p.check('a part that is too long', r[0] == 0 and p.same(p.d+'/g', N), r)
    for i, sig in enumerate((signal.SIGINT, signal.SIGTERM)):
        h = p.hub(slow=30000); d = p.d+f'/h{i}'; q = subprocess.Popen([B+'/hexed', 'summon', '--hf', 'up/mod', *T, d], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=p.env(h))
        for _ in range(100):
            time.sleep(.05); f = p.files(d) if os.path.isdir(d) else []
            if f and os.path.getsize(d+'/'+f[0]) > 200000: break
        if not i: r = p.run(h, *T, d); p.check('two at once', r[0] == 2 and 'another hexed' in r[2], r)
        q.send_signal(sig); e = q.communicate(timeout=20)[1]; k = os.path.getsize(d+'/'+f[0]); h.b['slow'] = None; r = p.run(h, *T, d); p.check(f'stopped with {sig.name}, then on from there', q.returncode == 130 and 'goes on from it' in e and 0 < k < size and r[0] == 0 and p.same(d, N) and h.seen[-1][3] == f'bytes={k}-', q.returncode, e, k, r, h.seen[-1])

def access(p):
    for (c, code), tok, w, rc in (((401, 'RepoNotFound'), 0, 'or it is private', 2), ((401, None), 1, 'does not accept the token', 2), ((403, None), 1, 'may not read', 2), ((403, 'GatedRepo'), 0, 'accept its terms on https://huggingface.co/up/mod', 2), ((403, 'GatedRepo'), 1, 'no access yet', 2), ((404, 'RevisionNotFound'), 0, 'no such --revision', 2), ((500, None), 0, 'answer 500', 1), ((429, None), 0, 'asks to wait', 1)): h = p.hub(error=(c, code)); r = p.run(h, '--target', 'Q4_K_M', env={'HF_TOKEN': TOKEN} if tok else {}); p.check(f'{c} {code} token {tok}', r[0] == rc and w in r[2] and TOKEN not in r[1]+r[2], r)
    r = p.run(p.hub(junk=True)); p.check('an answer that is no list', r[0] == 1 and 'not a list' in r[2], r); r = p.run(p.hub(away='http://example.com/x'), '--target', 'IQ3_S'); p.check('a redirect to somewhere unsafe', r[0] == 1 and 'nowhere safe' in r[2], r)
    sent = lambda h: ({x[2] for x in h.seen if x[0] == 'hub'}, {x[2] for x in h.seen if x[0] == 'cdn'}); G = '--target', 'IQ3_S', '--out'
    for i, (a, e) in enumerate((((), {'HF_TOKEN': TOKEN}), (('--hf-token', TOKEN), {'HF_TOKEN': 'hf_other'}), (('--hf-token='+TOKEN,), {}))): h = p.hub(private=True); r = p.run(h, *a, *G, p.d+f'/{i}', env=e); p.check(f'token {i}: to Hugging Face only', r[0] == 0 and sent(h) == ({'Bearer '+TOKEN}, {None}), r, sent(h))
    os.makedirs(p.d+'/.cache/huggingface'); open(p.d+'/.cache/huggingface/token', 'w').write(TOKEN+'\n'); h = p.hub(private=True); r = p.run(h, *G, p.d+'/3'); p.check("token of Hugging Face's programs", r[0] == 0 and sent(h) == ({'Bearer '+TOKEN}, {None}), r); os.unlink(p.d+'/.cache/huggingface/token'); p.check('in no file', subprocess.run(['grep', '-r', TOKEN, p.d], capture_output=True).stdout == b'')
    for t in ('a b', 'x\r\nX-Evil: 1', 'ü'): r = p.run(p.hub(), env={'HF_TOKEN': t}); p.check('a token with odd characters', r[0] == 2 and 'no token has' in r[2], r)
    r = p.run(p.hub(), '--hf-token', '-', start_new_session=True); p.check('no keyboard, no question', r[0] == 2 and 'no terminal' in r[2], r)
    h = p.hub(private=True); pid, fd = pty.fork()
    if pid == 0: os.execve(B+'/hexed', ['hexed', 'summon', '--hf', 'up/mod', '--hf-token', '-', *G, p.d+'/4'], p.env(h))
    seen = b''
    while b'not shown' not in seen: seen += os.read(fd, 999)
    os.write(fd, TOKEN.encode()+b'\n')
    try:
        while True: seen += os.read(fd, 9999)
    except OSError: pass
    st = os.waitpid(pid, 0)[1]; p.check('asked for on the keyboard, unseen', st == 0 and TOKEN.encode() not in seen and sent(h) == ({'Bearer '+TOKEN}, {None}), st, seen)
    h = p.hub(private=True, slow=2000); q = subprocess.Popen([B+'/hexed', 'summon', '--hf', 'up/mod', '--hf-token', TOKEN, '--target', 'Q4_K_M', '--out', p.d+'/5'], stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=p.env(h)); time.sleep(.6); c = open(f'/proc/{q.pid}/cmdline').read(); q.kill(); q.communicate(); p.check('not visible to other programs', 'summon' in c and TOKEN not in c, c)

def folders(p):
    """One folder for a model: all its sizes, whoever made them, and the drafters for it, by what the repositories say and not by their names."""
    b = lambda how, id: {'tags': ['gguf', 'base_model:'+id, f'base_model:{how}:{id}']}; DR = {'config.json': b'{"dflash_config": {}}'}; x = lambda c: data(600, c)
    R = {'org/Big-35B': {'tags': ['x']}, 'a/Big-35B-GGUF': {**b('quantized', 'org/Big-35B'), 'files': {'Big-Q4_K_M.gguf': x('1'), 'Big-Q8_0.gguf': x('2'), 'BF16/Big-BF16-00001-of-00002.gguf': x('3'), 'BF16/Big-BF16-00002-of-00002.gguf': x('4'), 'README.md': b'a'}},
         'b/other-name': {**b('quantized', 'a/Big-35B-GGUF'), 'files': {'Big-IQ3_S.gguf': x('5'), 'Big-Q4_K_M.gguf': x('6'), 'Big-Q8_0.gguf': x('2')}},
         'me/Swiftlet': b('finetune', 'org/Big-35B'), 'q/Swiftlet-GGUF': {**b('quantized', 'me/Swiftlet'), 'files': {'Swiftlet-IQ3_S.gguf': x('7'), 'Swiftlet-IQ2_XXS.gguf': x('8')}},
         'd/zebra': {**b('adapter', 'org/Big-35B'), 'config': {'architectures': ['DFlash2DraftModel']}, 'files': {**DR, 'model.safetensors': x('9')}}, 'e/yak': {'tags': ['draft-model', 'base_model:d/zebra', 'base_model:finetune:d/zebra'], 'files': {**DR, 'model.safetensors': x('10')}},
         'g/gnu': {**b('quantized', 'd/zebra'), 'gguf': {'architecture': 'dflash'}, 'files': {'gnu-Q4_0.gguf': x('11')}}, 'h/lost': {'tags': ['drafter'], 'files': {**DR, 'model.safetensors': x('12')}}, 'i/hidden': {**b('drafter', 'secret/Model'), 'files': {**DR, 'model.safetensors': x('13')}},
         'k/ring': {**b('quantized', 'k/ring2'), 'files': {'ring-Q4_0.gguf': x('14')}}, 'k/ring2': b('quantized', 'k/ring'), 'l/evil': {**b('quantized', '../../evil'), 'files': {'evil-Q4_0.gguf': x('15')}}, 'm/plain': {'files': {'plain-Q4_0.gguf': x('16')}},
         'n/fast-mind': {'tags': ['speculative-decoding', 'base_model:org/Big-35B', 'base_model:finetune:org/Big-35B'], 'files': {'fast-Q4_0.gguf': x('17')}}, 'o/Swift2-GGUF': {**b('finetune', 'org/Big-35B'), 'files': {'Swift2-Q4_0.gguf': x('18')}}, 's/weights': {**b('quantized', 'org/Big-35B'), 'files': {'config.json': b'{}', 'model.safetensors': x('19')}}}
    h = p.hub(repos=R); n = 0
    def get(id, t, home, *a):
        r = subprocess.run([B+'/hexed', 'summon', '--hf', id, '--target', t, *a], capture_output=True, text=True, stdin=subprocess.DEVNULL, env={**p.env(h), 'HOME': home}, timeout=60); return r.returncode, r.stdout, r.stderr
    def home():
        nonlocal n; n += 1; d = p.d+f'/home{n}'; os.makedirs(d); return d, d+'/.local/share/hexed/models/'
    def is_(d, name, c): return os.path.exists(d+'/'+name) and open(d+'/'+name, 'rb').read() == x(c)
    H, M = home(); big = M+'org/Big-35B'; r = get('a/Big-35B-GGUF', 'Q4_K_M', H); p.check('the folder is that of the model', r[0] == 0 and is_(big, 'Big-Q4_K_M.gguf', '1') and 'belongs to org/Big-35B' in r[1], r, p.files(M))
    r = get('b/other-name', 'IQ3_S', H); p.check('another uploader, other names, over two steps', r[0] == 0 and is_(big, 'Big-IQ3_S.gguf', '5'), r, p.files(M)); r = get('a/Big-35B-GGUF', 'BF16', H); p.check('not in folders of the repository', r[0] == 0 and is_(big, 'Big-BF16-00001-of-00002.gguf', '3') and is_(big, 'Big-BF16-00002-of-00002.gguf', '4'), r, p.files(M))
    k = len(h.seen); r = get('a/Big-35B-GGUF', 'BF16', H); p.check('and not twice', r[0] == 0 and 'there already' in r[1] and not any(y[0] == 'cdn' for y in h.seen[k:]), r)
    r = get('b/other-name', 'Q4_K_M', H); p.check('the same name with other contents', r[0] == 0 and is_(big, 'Big-Q4_K_M.gguf', '1') and is_(big, 'b--other-name/Big-Q4_K_M.gguf', '6'), r, p.files(M)); r = get('b/other-name', 'Q4_K_M', H); p.check('that, too, not twice', r[0] == 0 and 'there already' in r[1], r)
    k = len(h.seen); r = get('b/other-name', 'Q8_0', H); r = get('a/Big-35B-GGUF', 'Q8_0', H); p.check('the same file from two', r[0] == 0 and 'there already' in r[1] and is_(big, 'Big-Q8_0.gguf', '2') and sum(y[0] == 'cdn' for y in h.seen[k:]) == 1, r, p.files(M))
    r = get('d/zebra', 'safetensors', H); p.check('a drafter by another name', r[0] == 0 and is_(big, 'd--zebra/model.safetensors', '9') and os.path.exists(big+'/d--zebra/config.json') and f'hexed brew {big}/d--zebra/model.safetensors --for MODEL.gguf' in r[1], r, p.files(M))
    r = get('e/yak', 'safetensors', H); p.check('a second one, made from the first', r[0] == 0 and is_(big, 'e--yak/model.safetensors', '10') and is_(big, 'd--zebra/model.safetensors', '9'), r, p.files(M)); r = get('g/gnu', 'Q4_0', H); p.check('one as GGUF', r[0] == 0 and is_(big, 'gnu-Q4_0.gguf', '11') and 'which hexed cannot use' in r[1], r, p.files(M))
    r = get('s/weights', 'safetensors', H); p.check('weights of another repository', r[0] == 0 and is_(big, 's--weights/model.safetensors', '19'), r, p.files(M)); p.check('one folder in all', [y for y in os.listdir(M)] == ['org'] and os.listdir(M+'org') == ['Big-35B'], p.files(M))
    j = json.load(open(big+'/hexed-origin.json')); p.check('the note', j['model'] == 'org/Big-35B' and j['files']['b--other-name/Big-Q4_K_M.gguf'] | {'commit': 0, 'sha256': 0, 'size': 0} == {'repository': 'b/other-name', 'name': 'Big-Q4_K_M.gguf', 'commit': 0, 'sha256': 0, 'size': 0} and j['files']['d--zebra/config.json']['drafter'] is True and j['files']['d--zebra/config.json']['for'] == 'org/Big-35B', j)
    H, M = home(); r = get('q/Swiftlet-GGUF', 'IQ3_S', H); p.check('a finetune has a folder of its own', r[0] == 0 and is_(M+'me/Swiftlet', 'Swiftlet-IQ3_S.gguf', '7'), r, p.files(M)); r = get('d/zebra', 'safetensors', H); s = M+'me/Swiftlet'
    p.check('a drafter for what it was made from', r[0] == 0 and is_(s, 'd--zebra/model.safetensors', '9') and 'was made from that' in r[1] and f'--for {s}/Swiftlet-IQ3_S.gguf' in r[1], r, p.files(M)); r = get('q/Swiftlet-GGUF', 'IQ2_XXS', H); p.check('the next size beside both', r[0] == 0 and is_(s, 'Swiftlet-IQ2_XXS.gguf', '8') and json.load(open(s+'/hexed-origin.json'))['model'] == 'me/Swiftlet', r, p.files(M))
    r = get('o/Swift2-GGUF', 'Q4_0', H); r2 = get('e/yak', 'safetensors', H); p.check('two models it could be for: neither', r2[0] == 0 and is_(M+'org/Big-35B', 'e--yak/model.safetensors', '10') and 'several of your models' in r2[1] and s in r2[1] and M+'o/Swift2-GGUF' in r2[1], r, r2); r = get('a/Big-35B-GGUF', 'Q4_K_M', H); p.check('the model after its drafter', r[0] == 0 and is_(M+'org/Big-35B', 'Big-Q4_K_M.gguf', '1'), r)
    r = get('d/zebra', 'safetensors', H); p.check('what was fetched stays where it is', r[0] == 0 and 'there already' in r[1] and not os.path.exists(M+'org/Big-35B/d--zebra'), r)
    H, M = home(); r = get('h/lost', 'safetensors', H); p.check('a drafter that does not say for what', r[0] == 0 and is_(M+'h/lost', 'model.safetensors', '12') and 'does not say for which model' in r[1], r, p.files(M)); r = get('i/hidden', 'safetensors', H); p.check('a model that cannot be asked', r[0] == 0 and is_(M+'secret/Model', 'i--hidden/model.safetensors', '13'), r, p.files(M))
    r = get('k/ring', 'Q4_0', H); p.check('a ring ends', r[0] == 0 and is_(M+'k/ring2', 'ring-Q4_0.gguf', '14'), r, p.files(M)); r = get('l/evil', 'Q4_0', H); p.check('a name that leads elsewhere', r[0] == 0 and is_(M+'l/evil', 'evil-Q4_0.gguf', '15'), r, p.files(M)); r = get('m/plain', 'Q4_0', H); p.check('one that says nothing', r[0] == 0 and is_(M+'m/plain', 'plain-Q4_0.gguf', '16'), r)
    r = get('n/fast-mind', 'Q4_0', H); p.check('a model that only mentions drafting', r[0] == 0 and is_(M+'n/fast-mind', 'fast-Q4_0.gguf', '17'), r, p.files(M))
    H, M = home(); r = [subprocess.run([B+'/hexed', 'summon', '--hf', 'up/mod', '--target', t], capture_output=True, text=True, env={**p.env(h), 'HOME': H}, timeout=60) for t in ('other/M-Q6_K.gguf', 'M-Q6_K.gguf')]; p.check('one name twice in a repository', all(y.returncode == 0 for y in r) and p.same(M+'up/mod', 'other/M-Q6_K.gguf', 'M-Q6_K.gguf'), r, p.files(M))
    o = p.d+'/own'; k = len(h.seen); r = get('a/Big-35B-GGUF', 'BF16', H, '--out', o); p.check('--out as before', r[0] == 0 and p.files(o) == ['BF16/Big-BF16-00001-of-00002.gguf', 'BF16/Big-BF16-00002-of-00002.gguf', 'hexed-origin.json'] and sum(y[1].startswith('/api') for y in h.seen[k:]) == 1, r, p.files(o))
    H, M = home(); os.makedirs(M+'a/Big-35B-GGUF'); L = M+'a/Big-35B-GGUF'; open(L+'/Big-Q8_0.gguf', 'wb').write(x('2')); json.dump({'files': {'Big-Q8_0.gguf': {'repository': 'a/Big-35B-GGUF', 'sha256': hashlib.sha256(x('2')).hexdigest()}}}, open(L+'/hexed-origin.json', 'w'))
    r = get('a/Big-35B-GGUF', 'Q4_K_M', H); r2 = get('b/other-name', 'IQ3_S', H); p.check('a folder from an earlier version goes on', r[0] == 0 == r2[0] and is_(L, 'Big-Q4_K_M.gguf', '1') and is_(L, 'Big-IQ3_S.gguf', '5'), r, r2, p.files(M))
    os.makedirs(p.d+'/w'); H, M = home(); os.makedirs(big2 := M+'org/Big-35B'); os.symlink(p.d+'/w', big2+'/d--zebra'); r = get('d/zebra', 'safetensors', H); p.check('never through a link here either', r[0] == 2 and 'link' in r[2] and os.listdir(p.d+'/w') == [], r)

def run(f):
    p = Part(f.__name__); t = time.time()
    try: f(p)
    except BaseException as e: import traceback; p.bad += 1; p.out.append(f'FAIL {p.name}: '+''.join(traceback.format_exception(e))[-1200:])
    [h.close() for h in p.hubs]; print('\n'.join(p.out[:10])+('\n' if p.out else '')+f'summon {p.name}: {p.done-p.bad} of {p.done} checks pass ({time.time()-t:.0f} s)', flush=True); return p.bad
with ThreadPoolExecutor(5) as x: sys.exit(sum(x.map(run, (names, fetch, broken, access, folders))) > 0)
