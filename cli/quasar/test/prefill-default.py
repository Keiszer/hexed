"""prefill-default.py BUILD OUT: how prompts are cut (QUASAR_PREFILL), on the CPU stand-in (mock-build.sh with HEXED=1 HS_FAULTS=1): without the variable (113519, on chips before v81 111), with 0, and with a library that refuses
batches of odd size (MOCK_BUG=66), and with the end of a prompt in one step (4), which the stand-in does not take: the usual way must follow, once and for all. The stand-in reads token by token, so all scores must be the same bytes, and only the cuts differ. turns: another largest batch for every prompt (QUASAR_BATCH_TURNS)."""
import os, re, sys
from concurrent.futures import ThreadPoolExecutor
sys.argv = sys.argv[:3]+['none']; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import serve_check as C
Q = [9104, 374, 6623, 311, 1191, 264, 501, 1879, 315, 11514, 785, 8420]; P = [Q, Q+[13, 1033, 264, 1273, 785, 3974, 13876]] # 11 tokens before the last, then 7 new ones, 6 before the last
def one(name, env, res):
    e = C.Engine('pd-'+name, *(('--table', C.TB, '--ubatch-size', '128') if name in ('tail', 'turns') else ()), env=env); t, d = e.ready(); res[name] = [t == C.READY]
    if t != C.READY: return
    for p in P: a = e.ask(0, p, 1); res[name].append((a['why'], a['prompt'], a['made'], a['sums'], [r[1] for r in a['read']]) if a else None)
    log = open(f'/proc/{e.p.pid}/fd/1', errors='replace').read(); e.end(); told[name] = log.count('does not take the end of a prompt in one step'); res[name].append(re.findall(r'^ROWS: (\d+) tokens read ahead, (\d+) not$', log, re.M)) # the engine's log has no name
R = {}; told = {}; W = {'default': {}, 'off': {'QUASAR_PREFILL': '0'}, 'refused': {'MOCK_BUG': '66'}, 'without64': {'QUASAR_PREFILL': '43'}, 'before': {'QUASAR_PREFILL': '111'}, 'once': {'QUASAR_PREFILL': '128'}, 'tail': {}, 'roomy': {'QUASAR_BATCH_LEAN': '0'}, 'turns': {'QUASAR_PREFILL': '107', 'QUASAR_BATCH_TURNS': '0,4,0'}}; W = {n: v for n, v in W.items() if n in os.environ.get('ONLY', ','.join(W)).split(',')}; list(ThreadPoolExecutor(int(os.environ.get('AT_ONCE', '1'))).map(lambda x: one(x[0], x[1], R), W.items())) # each takes about 6 GB
C.check('all ready', all(R[n][0] for n in W), R)
if os.environ.get('ONLY'): print(R, told); sys.exit()
for i in range(len(P)):
    a = [R[n][1+i] for n in W]; C.check(f'prompt {i+1}, {len(P[i])} tokens: answered', all(x and x[2] == 1 for x in a), a); C.check('  the same scores every time', a[0][3] and all(x[3] == a[0][3] for x in a), [x[3] for x in a]); print('  read up to:', {n: x[4] for n, x in zip(W, a)})
s = [R[n][1+i][4] for n in W for i in range(len(P))]; C.check('the default cuts differently from off', R['default'][1][4] != R['off'][1][4]); C.check('after a refusal even batches, as off', R['refused'][2][4] == R['off'][2][4])
C.check('the helper reads ahead for both prompts', all(len(R[n][3]) == 2 and all(int(x[1]) == 0 for x in R[n][3]) for n in W if n != 'once'), {n: R[n][3] for n in W}); C.check('  and as before the repair only for the first', len(R['once'][3]) >= 1 and R['once'][3][0][1] == '0' and all(x[0] == '0' for x in R['once'][3][1:]), R['once'][3])
C.check('a refused last step: said once, then never tried again', told['tail'] == 1 and not any(v for n, v in told.items() if n != 'tail'), told)
C.check('batch sizes in turns: at most 4 tokens for the first prompt, as ever for the second (the start takes the first entry)', [R['turns'][1+i][4] for i in range(2)] == [[4, 8, 9, 10, 11], R['without64'][2][4]], [R['turns'][1+i][4] for i in range(2)])
print('PREFILL DEFAULT PASS' if not C.bad else f'PREFILL DEFAULT FAIL {C.bad}')
