"""same.py REFERENCE OTHER...: files of ref.cpp's QS= over the same places. For every place and each of the 7 proposals (all before it given by the text): how likely the drafter finds the text's own token among its 16
candidates (0 if it is not there). Printed: the mean of that, the share of places where the likeliest candidate is the text's token, and the tokens a step expected with 7 drafted, 1 + the sum of the products of the
likelihoods; each as the difference to REFERENCE with the 95 % range from drawing whole blocks of 32 places again."""
import math, random, sys
def read(p):
    d = {}
    for l in open(p):
        v = l.split(); me = int(v[3]); s = [float(x) for x in v[4:]]; m = max(s); e = [math.exp(x - m) for x in s]
        d.setdefault((int(v[0]), int(v[1])), {})[int(v[2])] = (e[me] / sum(e) if me >= 0 else 0., me >= 0 and s[me] == m)
    o = {}
    for k, r in d.items():
        if len(r) != 7: continue
        q = [r[t] for t in sorted(r)]; f = 1.; steps = 1.; g = 1; hit = 1
        for x, top in q: f *= x; steps += f; g &= top; hit += g
        o[k] = (sum(x for x, _ in q) / 7, sum(t for _, t in q) / 7, steps, hit)
    return o
R = read(sys.argv[1]); random.seed(1); mean = lambda v: sum(v) / len(v)
names = ('likelihood', 'best is right', 'tokens a step', 'greedy a step')
print('%-22s %5d places  ' % (sys.argv[1], len(R)) + '  '.join('%s %.4f' % (n, mean([v[i] for v in R.values()])) for i, n in enumerate(names)))
for p in sys.argv[2:]:
    O = read(p); K = sorted(set(R) & set(O)); B = [K[i:i + 32] for i in range(0, len(K), 32)]; out = []
    for i, n in enumerate(names):
        b = [(sum(O[k][i] for k in x), sum(R[k][i] for k in x)) for x in B]; rel = lambda c: 100 * (sum(x for x, _ in c) / sum(y for _, y in c) - 1)
        t = sorted(rel([random.choice(b) for _ in b]) for _ in range(2000)); out.append('%s %+.2f %% [%+.2f, %+.2f]' % (n, rel(b), t[50], t[1949]))
    print('%-22s %5d places  ' % (p, len(K)) + '  '.join(out))
