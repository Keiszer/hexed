"""serve_check.py DIR MODEL [draft]: two engines get the same requests; one keeps its conversation, the other forgets it before every request. The answers must be the same tokens.
draft: the first one guesses tokens from the text, too, which must change nothing."""
import os, random, re, socket, struct, subprocess, sys
D, M = sys.argv[1:3]; DRAFT = 'draft' in sys.argv[3:]; LOG = '.draft.log' if DRAFT else '.log'; READY, FAILED, READING, TOKENS, DONE, LOADING = 2, 3, 4, 5, 6, 1; GEN, CANCEL, FORGET, QUIT = 32, 33, 34, 35; R = random.Random(7); id_ = 0
class Engine:
    def __init__(s, more=()):
        s.a, b = socket.socketpair(); s.p = subprocess.Popen([D+'/hexed-engine', '--model', M, '--ctx-size', '4096', '--conversations', '2', '--ubatch-size', '256', '--ram-headroom', '0', *more], env={**os.environ, **({'MOCK_REPEAT': '1'} if DRAFT else {}), 'HEXED_ENGINE_FD': str(b.fileno())}, pass_fds=[b.fileno()], stdout=open(D+"/"+os.path.basename(M)+(LOG if more or not DRAFT else ".plain.log"),"w")); b.close(); s.load = 0
        while True:
            t, _, d = s.get()
            if t == LOADING: s.load = max(s.load, struct.unpack('II', d)[0]); continue
            if t == 8: s.note = d.decode(); continue
            if t != READY: sys.exit(f'no start: {t} {d}')
            break
        s.ready = struct.unpack('6I', d)
    def raw(s, n):
        d = b''
        while len(d) < n:
            k = s.a.recv(n-len(d))
            if not k: sys.exit('the engine has gone')
            d += k
        return d
    def get(s): t, n, i = struct.unpack('IIQ', s.raw(16)); return t, i, s.raw(n)
    def send(s, t, i, d=b''): s.a.sendall(struct.pack('IIQ', t, len(d), i)+d)
    def ask(s, ids, most, cancel=None, temp=0.):
        global id_; id_ += 1; s.send(GEN, id_, struct.pack('IIII5diiQ', 0, len(ids), most, 0, temp, 1., 0., 1., 0., 0, 64, 1)+struct.pack(f'{len(ids)}I', *ids)); out, reads = [], 0
        while True:
            t, i, d = s.get(); assert i == id_, (i, id_)
            if t == READING: reads += 1; cancel == 'reading' and reads == 1 and s.send(CANCEL, id_)
            if t == TOKENS: out += struct.unpack(f'{len(d)//4}I', d); cancel == 'answer' and len(out) == 3 and s.send(CANCEL, id_)
            if t == DONE: return out, struct.unpack('4I2d', d[:32]), d[32:]
a, b = Engine(('--draft-text', '--draft-max', '7') if DRAFT else ()), Engine(); assert a.ready[0] == 1 and a.ready[2] == 4096 and a.ready[3] == 1 and a.load > 0, (a.ready, a.load); bad = kept = 0
ids = lambda n: [R.randrange(1000, 20000) for _ in range(n)]
START, HEAD = 900, ids(400); conv = [START]+HEAD+[START]+ids(700)
for r in range(60):
    kind = R.choice(('on', 'on', 'think', 'think', 'edit', 'new', 'reading', 'answer', 'same')); 
    if kind == 'new': conv = [START]+HEAD+[START]+ids(R.randrange(1, 900))
    if kind == 'edit': conv = conv[:R.randrange(1, len(conv)+1)]+ids(R.randrange(1, 60))
    if len(conv) > 3600: conv = [START]+HEAD+[START]+ids(50)
    most = R.randrange(1, 40); b.send(FORGET, 0, struct.pack('II', 0, 0)); cancel = kind if kind in ('reading', 'answer') else None; temp = R.choice((0., .7))
    x, dx, tx = a.ask(conv, most, cancel, temp); y, dy, ty = b.ask(conv, most, None, temp); same = x == y if not cancel else x == y[:len(x)]; kept += dx[2]
    if tx or ty or not same or dy[2] or dx[1] != len(conv): bad += 1; print('DIFFERENT', r, kind, len(conv), dx, dy, tx, ty, flush=True)
    if not cancel and dx[0] != 2 : bad += 1; print('odd end', dx)
    if kind == 'think': conv = conv+[START]+ids(R.randrange(1, 40))  # as templates do that leave the reasoning out: the answer is not repeated
    elif kind != 'same': conv = conv+x+[START]+ids(R.randrange(1, 300))
# another thinking level: settings (901 in serve_mock's engine) behind the instructions come and go. States can only go back to a mark, which has to lie before them. Short turns: with a window LFM3 can go back 256 tokens
states = ', states 1,' in open(D+'/'+os.path.basename(M)+LOG).read(); rest = [START]+ids(60); a.send(FORGET, 0, struct.pack('II', 0, 0))
for r, level in enumerate((1, 0, 1, 1, 0)):
    conv = [START]+HEAD+([901, 902, 903] if level else [])+rest; b.send(FORGET, 0, struct.pack('II', 0, 0)); x, dx, tx = a.ask(conv, 5); y, dy, ty = b.ask(conv, 5)
    if x != y or tx or ty or (states and r and dx[2] < 1+len(HEAD)): bad += 1; print('DIFFERENT thinking level', r, 'kept', dx[2], x == y, tx, ty, flush=True)
    rest = rest+x+[START]+ids(20)
over, d, t = a.ask([5]*4096, 3); bad += d[0] != 4 or not t; full, d, _ = a.ask(ids(4090), 50); bad += d[0] != 2 or len(full) != 7; z, d, t = a.ask([2**31], 3); bad += d[0] != 4 or not t
if len(full) != 7: print('DIFFERENT at the full context', len(full))
for e in (a, b): e.send(QUIT, 0); bad += e.p.wait(20) != 0
g = [re.match(r'GUESSES (\d+) of (\d+)', l) for l in open(D+'/'+os.path.basename(M)+LOG)]; g = [(int(x[1]), int(x[2])) for x in g if x]; stay, made = sum(x for x, _ in g), sum(y for _, y in g)
if DRAFT and not states and (stay < 100 or made-stay < 50): bad += 1; print('too few guesses to say anything')
if DRAFT and states and (made or 'draft-text is left out' not in getattr(a, 'note', '')): bad += 1; print('guesses with states, or no word about it')
if DRAFT: print(f'{made} guesses, {stay} stayed')
print('ALL SAME' if not bad else f'{bad} bad', f'60 requests, {kept} tokens kept', os.path.basename(M))
