"""parts.py LOG... [FROM]: where attention over a prompt batch spends its time, from ATTPARTS lines in the engine logs of quasar_gen, one of each session (engine with SC3_PP_PROF=1, program with PP_PROF=1).
us per token, attention layers summed; each step's thread times divided by the seven vector threads, so work + inside + end over all steps is about the whole. FROM: only batches from that position on."""
import sys, collections
STEP = ('Q', 'K', 'V', 'norms', 'plan', 'key tiles', 'softmax', 'value tiles', 'gate', 'output')
logs = sys.argv[1:]; first = int(logs.pop()) if logs[-1].isdigit() else 0
S = [0] * 47; toks = {}; layers = set()
for g, l in ((g, l) for g in logs for l in open(g, errors='replace')):
    f = l.split()
    if not f or f[0] != 'ATTPARTS' or int(f[1]) < first: continue
    v = [int(x) for x in f[4:]]; assert len(v) == 47, l
    toks[int(f[1])] = int(f[2]); layers.add((g, int(f[3]))); S = [a + b for a, b in zip(S, v)]
n = sum(toks.values()); assert n, 'no ATTPARTS lines'
u = lambda x: x / 19.2 / n
print(f'{n} tokens in {len(toks)} batches, {len(layers)} layers; attention {u(S[0]):.1f} us per token')
print(f'{"step":12}{"work":>8}{"inside":>8}{"end":>8}{"sum":>8}{"HMX":>8}')
tot = [0] * 4
for i, s in enumerate(STEP):
    w = [u(S[k + i]) / 7 for k in (1, 11, 21)] + [u(S[31 + i])]; tot = [a + b for a, b in zip(tot, w)]
    print(f'{s:12}' + ''.join(f'{x:8.1f}' for x in w[:3] + [sum(w[:3])] + w[3:]))
print(f'{"all":12}' + ''.join(f'{x:8.1f}' for x in tot[:3] + [sum(tot[:3])] + tot[3:]))
print(f'waiting for rows (part of work): keys {u(S[41]) / 7:.1f}, values {u(S[42]) / 7:.1f}')
if S[44]: print(f'blocks of {S[43] / S[44]:.1f} tokens, {S[45] / S[44]:.0f} pools and {S[46] / S[44]:.0f} tiles a block, {S[45] / S[43]:.1f} pools a token')
