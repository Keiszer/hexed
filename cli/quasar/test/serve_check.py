"""serve_check.py BUILD OUT: hexed-engine on the CPU stand-in with 4 + 1 real layers (BUILD from
HEXED=1 TWO_TOK=1 PP_BATCH=1 TEST_DEFS="HS_FAULTS=1 HX_FIRST=8u" mock-build.sh). Whatever the engine keeps of a conversation, the scores of every
token of the answer must equal, byte for byte, those after reading the whole prompt anew; every piece left out when going back must show."""
# MODEL, PACKS, CACHE and THREADS: another model (noise_model.sh), its layers, the stand-in's memory in bytes and its threads; PAUSE and GAP as in lean-check.sh
import os, re, signal, socket, struct, subprocess, sys, time
B, O = map(os.path.abspath, sys.argv[1:3]); os.makedirs(O, exist_ok=True); T = '$HEXED_LLAMA_ROOT/models/'; M = os.environ.get('MODEL') or T+'quasar-swift-iq3s/Swift-Qwen4-35B-A3B-QUASAR-IQ3_S-00001-of-00002.gguf'; TB = T+'unbound-engram/Qwen4-35B-A3B-Unbound-engram-BF16.gguf'
LOADING, READY, FAILED, READING, TOKENS, DONE = 1, 2, 3, 4, 5, 6; GEN, CANCEL, FORGET, QUIT = 32, 33, 34, 35; END, LENGTH, CANCELLED, ERROR = 1, 2, 3, 4
bad = 0
def check(what, ok, *seen):
    global bad
    print('ok:' if ok else 'FAIL:', what, *([] if ok else [str(x)[:500] for x in seen]), flush=True); bad += not ok
class Engine:
    def __init__(s, name, *extra, env={}):
        time.sleep(int(os.environ.get('GAP') or 0)); (z := os.environ.get('PAUSE')) and os.path.exists(z) and os._exit(77)
        s.a, b = socket.socketpair(); s.name = name; s.err = open(f'{O}/{name}.err', 'w+'); s.id = 0; s.loading = []
        e = {**os.environ, 'QUASAR_GEN_TEST_PACKS': os.environ.get('PACKS') or 'b0-3 0 3 b39-39 39 39', 'MOCK_CACHE': os.environ.get('CACHE') or '1500000000', 'OMP_NUM_THREADS': os.environ.get('THREADS') or '3', 'MOCK_LOCK': f'{O}/lock-{name}', 'MOCK_ROWS': '1', 'HEXED_ENGINE_FD': str(b.fileno()), **env}; e = {k: v for k, v in e.items() if v is not None}
        s.p = subprocess.Popen([B+'/hexed-engine', '--model', M, '--ctx-size', '512', '--conversations', '2', '--ubatch-size', '16', '--load-threads', '4', '--ssd-awake', 'off', '--engine', next(x for x in (B+'/libsc3session-v81.so', B+'/hexed-engine') if os.path.exists(x)), *(extra or ('--table', TB))], pass_fds=[b.fileno()], stdout=s.err, stderr=s.err, env=e); b.close(); s.a.settimeout(200)
    def get(s):
        h = b''
        while len(h) < 16:
            k = s.a.recv(16-len(h))
            if not k: return None, 0, b''
            h += k
        t, n, i = struct.unpack('IIQ', h); d = b''
        while len(d) < n: d += s.a.recv(n-len(d))
        return t, i, d
    def ready(s):
        while True:
            t, _, d = s.get()
            if t == LOADING: s.loading.append(struct.unpack('II', d)); continue
            return t, d
    def send(s, t, i, d=b''): s.a.sendall(struct.pack('IIQ', t, len(d), i)+d)
    def ask(s, slot, ids, most, cancel=None, temp=0., seed=1, pen=1., raw=None):
        s.id += 1; s.send(GEN, s.id, struct.pack('IIII5diiQ', slot, len(ids) if raw is None else raw, most, 0, temp, 1., 0., pen, 0., 0, 64, seed)+struct.pack(f'{len(ids)}I', *ids)); out, read = [], []
        while True:
            t, i, d = s.get()
            if t is None: return None
            assert i == s.id, (i, s.id)
            if t == READING: read.append(struct.unpack('IIII', d)); (cancel == 'reading' and len(read) == 1) and s.send(CANCEL, s.id)
            if t == TOKENS: out += struct.unpack(f'{len(d)//4}I', d); (cancel == 'answer' and len(out) == 2) and s.send(CANCEL, s.id)
            if t == DONE: w = struct.unpack('IIIIdd', d[:32]); s.last = d[32:].decode(); s.err.flush(); r = open(s.err.name).read(); return {'why': w[0], 'prompt': w[1], 'kept': w[2], 'made': w[3], 'read_ms': w[4], 'answer_ms': w[5], 'out': out, 'read': read, 'sums': [x.split()[2:] for x in re.findall(rf'^SUM {s.id} .*$', r, re.M)]}
    def forget(s, slot): s.send(FORGET, 0, struct.pack('II', slot, 0))
    def end(s): s.send(QUIT, 0); return s.p.wait(60)
A = [785, 6722, 315, 9625, 374, 12095, 13, 1033, 264, 1273, 785, 3974, 13876, 39935, 34208, 916, 279, 15678, 5562, 13]  # the first token comes again at 10: the first turn has ended
Bq = [785, 8420, 9104, 374, 6623, 311, 1191, 264, 501, 1879, 315, 11514]
part = sys.argv[3] if len(sys.argv) > 3 else 'all'
if part in ('all', 'main'):
    e = Engine('main'); t, d = e.ready(); r = struct.unpack('6I', d) if t == READY else d; check('ready, with progress before', t == READY and r[0] == 1 and r[2:5] == (512, 2, 16) and e.loading and e.loading[-1][0] <= e.loading[-1][1] and sorted(e.loading) == e.loading, t, r, e.loading[-3:])
    later = []  # read anew at the end, in the same engine: a second one would need as much memory again
    def same(what, x, ids, kept): later.append((what, x, list(ids), kept))
    def compare(what, x, ids, kept): e.forget(0); y = e.ask(0, ids, len(x['out'])); check(f'{what}: same scores, {kept} tokens kept', x['sums'] and x['sums'] == y['sums'] and x['out'] == y['out'] and y['kept'] == 0 and x['kept'] == kept, x, y)
    a = e.ask(0, A, 4); same('first prompt', a, A, 0); check('reading is told', a['read'][-1][1:3] == (19, 20) and a['why'] == LENGTH and a['made'] == 4, a)
    p = A+a['out']+[198, 785, 11]; b = e.ask(0, p, 3); same('all of it repeated', b, p, 23)
    q = p[:-5]+[4340, 374, 279, 9104, 30]; c = e.ask(0, q, 3); same('another end', c, q, len(A)-8)
    c = e.ask(0, q, 3); same('the same prompt again', c, q, len(q)-8); f = A[:12]+[1111, 2222, 3333, 4444, 5555, 6666]; c = e.ask(0, f, 3); same('another conversation with the same first turn', c, f, 12)
    c = e.ask(0, [785]+Bq[1:9], 2); same('nothing in common', c, [785]+Bq[1:9], 0); c = e.ask(0, A, 3); same('and another, one token in common', c, A, 1)
    g = e.ask(1, Bq, 3); same('the second conversation', g, Bq, 0); p = A+c['out']+[13, 785]; h = e.ask(0, p, 3); same('back in the first', h, p, 22); q = Bq+g['out'][:1]+[99, 98, 97]; i = e.ask(1, q, 3); same('back in the second, with another end', i, q, len(Bq)-8)
    q = p[:-4]+[55, 56, 57]; i = e.ask(0, q, 2); same('the first again, with a mark from before', i, q, len(A)-8)
    x = e.ask(1, list(range(1000, 1100)), 5, cancel='reading'); check('cancelled while reading', x['why'] == CANCELLED and x['made'] == 0 and len(x['read']) < 7, x); y = e.ask(1, list(range(1000, 1050)), 2); same('and on from there', y, list(range(1000, 1050)), y['kept']); check('something was kept', y['kept'] >= 16, y)
    x = e.ask(0, A, 50, cancel='answer'); check('cancelled while answering', x['why'] == CANCELLED and 2 <= x['made'] < 50, x); p = A+x['out'][:-1]+[7]; y = e.ask(0, p, 2); same('and on from there', y, p, y['kept'])
    check('prompt too long', e.ask(0, [5]*512, 2)['why'] == ERROR and 'longer' in e.last); check('empty prompt', e.ask(0, [], 2)['why'] == ERROR); check('token out of range', e.ask(0, [785, 248320], 2)['why'] == ERROR); check('damaged request', e.ask(0, A, 2, raw=77)['why'] == ERROR and e.ask(5, A, 2)['why'] == ERROR)
    e.forget(0); y = e.ask(0, A, 4); same('after forgetting', y, A, 0); u, v, w = e.ask(0, A, 6, temp=2., seed=5), e.ask(0, A, 6, temp=2., seed=5), e.ask(0, A, 6, temp=2., seed=6); check('a seed repeats', u['out'] == v['out'] != w['out'], u, v, w); u = e.ask(0, A, 5, pen=50.); check('penalties count the prompt and the answer', len(set(u['out'])) == 5 and not set(u['out']) & set(A), u)
    for z in later: compare(*z)
    check('it ends in order', e.end() == 0, open(e.err.name).read()[-600:])
if part == 'back': # the second half of 'main' by itself: two conversations, cancelling, forgetting
    e = Engine('back'); t, d = e.ready(); check('ready', t == READY, t, d); later = []
    def keep(what, x, ids, kept): later.append((what, x, list(ids), kept))
    c = e.ask(0, A, 3); g = e.ask(1, Bq, 3); p = A+c['out']+[13, 785]; keep('back in the first', e.ask(0, p, 3), p, 22); q = Bq+g['out'][:1]+[99, 98, 97]; keep('back in the second, with another end', e.ask(1, q, 3), q, len(Bq)-8)
    q = p[:-4]+[55, 56, 57]; keep('the first again, with a mark from before', e.ask(0, q, 2), q, len(A)-8)
    x = e.ask(1, list(range(1000, 1100)), 5, cancel='reading'); check('cancelled while reading', x['why'] == CANCELLED and x['made'] == 0, x); y = e.ask(1, list(range(1000, 1050)), 2); keep('and on from there', y, list(range(1000, 1050)), y['kept'])
    x = e.ask(0, A, 50, cancel='answer'); check('cancelled while answering', x['why'] == CANCELLED and 2 <= x['made'] < 50, x); p = A+x['out'][:-1]+[7]; y = e.ask(0, p, 2); keep('and on from there', y, p, y['kept'])
    e.forget(0); keep('after forgetting', e.ask(0, A, 4), A, 0)
    for what, x, ids, kept in later: e.forget(0); y = e.ask(0, ids, len(x['out'])); check(f'{what}: same scores, {kept} tokens kept', x['sums'] and x['sums'] == y['sums'] and x['out'] == y['out'] and y['kept'] == 0 and x['kept'] == kept, x, y)
    check('it ends in order', e.end() == 0, open(e.err.name).read()[-600:])
if part in ('all', 'faults'):
    for f in (114, 120, 121, 130):
        e = Engine(f'f{f}', env={'HS_FAULT': str(f)}); e.ready(); a = e.ask(0, A, 4); q = A[:-5]+[4340, 374, 279, 9104, 30]; c = e.ask(0, q, 3); e.p.poll() is None and c and (e.forget(1), None); y = e.ask(1, q, 3) if c and c['why'] != ERROR else None; check(f'piece {f} left out is noticed', not c or c['why'] == ERROR or c['sums'] != y['sums'], c, y); e.a.close(); e.p.wait(60)
if part in ('all', 'ends'):
    e = Engine('gone'); e.ready(); e.a.close(); check('ends when the server is gone', e.p.wait(30) == 0); e = Engine('kid'); e.ready(); kids = subprocess.run(['pgrep', '-P', str(e.p.pid)], capture_output=True, text=True).stdout.split(); os.kill(int(kids[0]), signal.SIGKILL); check('ends when another session dies while it waits', e.p.wait(30) == 1)
    e = Engine('term'); e.ready(); e.send(GEN, 1, struct.pack('IIII5diiQ', 0, 20, 400, 0, 0., 1., 0., 1., 0., 0, 64, 1)+struct.pack('20I', *A)); time.sleep(3); e.p.send_signal(signal.SIGTERM); check('ends in order on SIGTERM', e.p.wait(60) == 0)
    for n, x, w in (('no table', ('--conversations', '1'), 'needs an engram table'), ('a file that is none', ('--table', M), 'table'), ('context', ('--table', TB, '--ctx-size', '99999999'), 'takes a whole number'), ('text options', ('--table', TB, '--prompt', 'x'), 'does not belong')): e = Engine('refused', *x); t, d = e.ready(); check(f'refused: {n}', t == FAILED and w in d.decode() and e.p.wait(30) == 2, t, d)
if __name__ == '__main__': print('SERVE CHECK', 'FAIL' if bad else 'PASS'); sys.exit(bad > 0)
