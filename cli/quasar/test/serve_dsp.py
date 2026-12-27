"""serve_dsp.py BUILD IDS [HS_FAULT]: hexed-engine on the DSP (BUILD: HEXED=1 TEST_DEFS=HS_FAULTS=1 build-quasar.sh). Going back to an earlier token has to
give, byte for byte, the scores that reading the whole prompt anew gives. Prompts of equal length are read in the same batches, so rounding is no
excuse. Places: at the end of a pool of 4 rows, in the middle of one, after the other conversation, and after the first turn. MORE: options for the engine."""
import os, sys, time, struct
sys.argv, (B, IDS, *F) = [sys.argv[0], sys.argv[1], os.environ.get('OUT', '.'), 'none'], sys.argv[1:]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import serve_check as C
ids = [int(x) for x in open(IDS).read().replace(',', ' ').split()]; ONLY = bool(F); t0 = time.time()
assert max(ids) < 248320 and len(ids) > 12100
e = C.Engine('dsp'+''.join(F), '--table', C.TB, '--ctx-size', '16384', '--ubatch-size', '4096', '--ssd-awake', '10', '--load-threads', '6', *os.environ.get('MORE', '').split(), env={'QUASAR_GEN_TEST_PACKS': None, **({'HS_FAULT': F[0]} if F else {})}); t, d = e.ready(); r = struct.unpack('6I', d) if t == C.READY else d
C.check('ready', t == C.READY and r[2] == 16384, t, r); print(f'loaded in {time.time()-t0:.1f} s, batches of {r[4]}, {len(e.loading)} notes of progress', flush=True)
def ask(what, slot, p, most): x = e.ask(slot, p, most); print(f'  {what}: {len(p)} tokens, {x["kept"]} kept, read in {x["read_ms"]:.0f} ms, {x["made"]} written in {x["answer_ms"]:.0f} ms{", REFUSED: "+e.last if x["why"] == C.ERROR else ""}', flush=True); return x
def equal(what, a, b, kept): n = next((i for i, (x, y) in enumerate(zip(a['sums'], b['sums'])) if x != y), None); C.check(f'{what}: {len(a["sums"])} rows of scores are the same', a['kept'] == kept and b['kept'] == 0 and n is None and len(a['sums']) == len(b['sums']) > 1, 'kept', a['kept'], b['kept'], 'first difference at', n)
other = ids[12000:12008]
for n in ((8203,) if ONLY else () if os.environ.get('CASE') else (8203, 8200, 1500)):
    P, Q = ids[:n], ids[:n-8]+other; e.forget(0); ref = ask('anew', 0, Q, 60); e.forget(0); ask('first text', 0, P, 150); equal(f'back to token {n-8}', ask('another end', 0, Q, 60), ref, n-8)
    if ONLY: break
    if n == 8203: equal('and once more', ask('again', 0, Q, 60), ref, n-8)
if not ONLY: # the next single token has the position at which the old text would have gone on: rows the DSP keeps by position must not be used. Reading anew
    # is no fair comparison here: it writes out the postponed GDN updates at another token, which rounds differently. So: the same way back, once with
    # the engine expecting 8,202 next, once after other tokens and expecting 8,212
    P, R, Q = ids[:8202], ids[:8194]+ids[500:508], ids[:8195]+other; e.forget(0); anew = ask('anew', 0, Q, 60); e.forget(0); ask('one token shorter', 0, P, 1); a = ask('another end', 0, Q, 60); e.forget(0); ask('other tokens there', 0, R, 11); b = ask('another end', 0, Q, 60)
    C.check('the position the old text expected: the same scores', a['kept'] == b['kept'] == 8194 and a['sums'] == b['sums'] and len(a['sums']) == 60, a['kept'], b['kept'], a['sums'][:2], b['sums'][:2]); print('  the same tokens as after reading anew:', a['out'] == anew['out'], '(rounding differs)', flush=True)
if not ONLY and not os.environ.get('CASE'):
    P, Q = ids[:8203], ids[:8195]+other; e.forget(0); ref = ask('anew', 0, Q, 60); ask('first text', 0, P, 40); S = ids[9000:12003]; ref1 = ask('second conversation', 1, S, 60); equal('back from the second conversation', ask('first one', 0, Q, 60), ref, 8195)
    a = ask('second one, the same prompt', 1, S, 60); equal('the second one, too', a, ref1, len(S)-8)
    p = S+a['out']+ids[100:150]; x = ask('second one goes on', 1, p, 20); C.check('it goes on where it stood', x['kept'] == len(S)+a['made']-(a['why'] == C.LENGTH), x['kept'])
    P = [ids[0]]+[t for t in ids[1:5000] if t != ids[0]][:3000]; P = P+[ids[0]]+P[1:900]; Q = P[:3002]+P[1000:1899]; e.forget(0); ref = ask('anew', 0, Q, 40); e.forget(0); ask('text with two turns', 0, P, 20); equal('back to the end of the first turn', ask('another second turn', 0, Q, 40), ref, 3001)
C.check('it ends in order', e.end() == 0, open(e.err.name).read()[-800:]); print('SERVE DSP', 'FAIL' if C.bad else 'PASS', f'{time.time()-t0:.0f} s'); sys.exit(C.bad > 0)
