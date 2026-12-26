"""serve_draft.py BUILD IDS DRAFTER [PART...]: hexed-engine with a drafter on the DSP (BUILD: HEXED=1 DFLASH2=1 TEST_DEFS=HS_FAULTS=1 build-quasar.sh). What drafts leave behind must not show:
back:  after a drafted answer, back to an earlier token: the scores behind the new prompt are, byte for byte, those after reading it anew; also after another conversation
on:    drafted answers and a few new tokens in turn, 12 times; the scores behind each prompt against those after reading it anew: as close as single tokens and batches are (KLD)
ends:  length limits, cancelling, repeated seeds, every token once, evenly spread"""
import array, math, os, struct, sys, time
B, IDS, DR, *PART = sys.argv[1:]; OUT = os.environ.get('OUT', '.'); PART = PART or ['back', 'on', 'ends']; sys.argv = [sys.argv[0], B, OUT, 'none']
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import serve_check as C
SINGLE = os.environ.get('MOST') == '0' # the control: the same way, but every token on its own
ids = [int(x) for x in open(IDS).read().replace(',', ' ').split()]; t0 = time.time()
e = C.Engine('draft-'+'-'.join(PART), '--table', C.TB, '--ctx-size', '16384', '--ubatch-size', '4096', '--ssd-awake', '10', '--model-draft', DR, *([] if SINGLE else ['--draft-max', os.environ.get('MOST', '5')]), env={'QUASAR_GEN_TEST_PACKS': None, 'HX_DUMP': OUT, **({'QUASAR_DFLASH_MOST': '0'} if SINGLE else {})}); t, d = e.ready(); r = struct.unpack('6I', d) if t == C.READY else d
C.check('ready', t == C.READY, t, r); print(f'loaded in {time.time()-t0:.1f} s', flush=True)
if t != C.READY: sys.exit(1)
def ask(what, slot, p, most, temp=1., seed=1, cancel=0, pen=1.):
    e.id += 1; e.send(C.GEN, e.id, struct.pack('IIII5diiQ', slot, len(p), most, 0, temp, .95, 0., pen, 0., 20, 64, seed)+struct.pack(f'{len(p)}I', *p)); out, at = [], []
    while True:
        t, i, d = e.get()
        if t is None: print('the engine is gone'); print(open(e.err.name).read()[-600:]); sys.exit(1)
        if t == C.TOKENS: out += struct.unpack(f'{len(d)//4}I', d); at.append(time.time()); (cancel and len(out) == cancel) and e.send(C.CANCEL, e.id)
        if t == C.DONE: break
    w = struct.unpack('IIIIdd', d[:32]); s = [l.split()[4] for l in open(e.err.name).read().split('\n') if l.startswith(f'SUM {e.id} ')]
    x = {'why': w[0], 'kept': w[2], 'made': w[3], 'out': out, 'sum': s, 'at': at, 'id': e.id, 'n': len(p)}; print(f'  {what}: {len(p)} tokens, {w[2]} kept, read in {w[4]:.0f} ms, {w[3]} written at {1e3*w[3]/max(w[5],1e-9):.1f} tokens/s{", REFUSED: "+d[32:].decode() if w[0] == C.ERROR else ""}', flush=True); return x
def row(x): a = array.array('f'); a.frombytes(open(f'{OUT}/{x["id"]}.row', 'rb').read()); return a
def kld(a, b):
    ma, mb = max(a), max(b); sa = math.fsum(math.exp(v-ma) for v in a); sb = math.fsum(math.exp(v-mb) for v in b); k = 0.
    for u, v in zip(a, b):
        if u-ma > -25: p = math.exp(u-ma)/sa; k += p*(math.log(p)-(v-mb-math.log(sb)))
    return k
def equal(what, a, b, kept): C.check(f'{what}: the same scores behind the prompt', a['kept'] == kept and b['kept'] == 0 and a['sum'] and a['sum'] == b['sum'], a['kept'], b['kept'], a['sum'], b['sum'])
if 'back' in PART:
    n = 3003; P, Q = ids[:n], ids[:n-8]+ids[6000:6008]; ref = ask('anew', 0, Q, 1); e.forget(0); ask('first text', 0, P, 200); b = ask('another end', 0, Q, 100); equal(f'back to token {n-8}', b, ref, n-8)
    S = ids[4000:5503]; r1 = ask('second conversation', 1, S, 150); b = ask('first one again', 0, Q, 60); equal('back from the second conversation', b, ref, n-8); equal('the second one, too', ask('second one, the same prompt', 1, S, 60), r1, len(S)-8)
if 'on' in PART:
    p = ids[:1200]; seen = []; e.forget(0); had = 0
    for j in range(12):
        x = ask(f'turn {j+1}', 0, p, 17+5*j, seed=j+1); C.check(f'turn {j+1}: goes on where it stood', x['kept'] == had, x['kept'], had); seen.append((list(p), x)); keep = len(x['out'])-(1 if x['why'] == C.LENGTH else 0); had = len(p)+keep; p = p+x['out']+ids[5000+9*j:5009+9*j]
        os.rename(f'{OUT}/{x["id"]}.row', f'{OUT}/turn{j}.row')
    k = []
    for j, (q, x) in enumerate(seen):
        if not j: continue
        e.forget(0); y = ask('anew', 0, q, 1); a = array.array('f'); a.frombytes(open(f'{OUT}/turn{j}.row', 'rb').read()); k.append(kld(row(y), a))
    print('  KLD by turn:', ' '.join('%.4f' % v for v in k)); C.check('after drafts the scores are as after reading anew: mean KLD %.4f' % (sum(k)/len(k)), sum(k)/len(k) < .03 and max(k) < .3)
if 'ends' in PART:
    P = ids[:700]; e.forget(0)
    for most in (1, 2, 3, 7, 50): x = ask(f'at most {most}', 0, P, most); C.check(f'at most {most}: exactly that many or the end', len(x['out']) == x['made'] and (x['made'] == most and x['why'] == C.LENGTH or x['made'] < most and x['why'] == C.END), x['made'], x['why'], len(x['out']))
    a, b, c = (ask('a seed', 0, P, 80, seed=s) for s in (5, 5, 6)); C.check('a seed repeats, another differs', a['out'] == b['out'] != c['out'])
    x = ask('to be cancelled', 0, P, 400, cancel=20); C.check('cancelled', x['why'] == C.CANCELLED and 20 <= x['made'] < 40 and len(x['out']) == x['made'], x['why'], x['made'], len(x['out'])); q = P+x['out']+ids[3000:3010]; y = ask('and on', 0, q, 1); z = (e.forget(0), ask('anew', 0, q, 1))[1]; C.check('and on from there: KLD %.4f' % kld(row(z), row(y)), len(P)+len(x['out'])-1 <= y['kept'] <= len(P)+len(x['out']) and kld(row(z), row(y)) < .1, y['kept'])
    g = ask('greedy', 0, P, 60, temp=0.); h = ask('greedy with a penalty', 0, P, 60, temp=0., pen=1.3); C.check('greedy answers', g['made'] == h['made'] == 60 and g['out'] != h['out'])
    x = ask('evenly', 0, P, 300); w = sorted(b-a for a, b in zip(x['at'][5:], x['at'][6:])); C.check(f'evenly spread: half of the gaps under {1e3*w[len(w)//2]:.0f} ms, 95 % under {1e3*w[int(.95*len(w))]:.0f} ms, {100*sum(v < 1e-3 for v in w)/len(w):.0f} % at once', sum(v < 1e-3 for v in w) < .15*len(w) and w[int(.95*len(w))] < .08)
C.check('it ends in order', e.end() == 0, open(e.err.name).read()[-800:]); print('SERVE DRAFT', 'FAIL' if C.bad else 'PASS', f'{time.time()-t0:.0f} s'); sys.exit(C.bad > 0)
