"""parts.py LOG...: the EXPERTS lines of an SC3_PP_PROF build (quasar_gen) as a table: where the time of the batched expert step goes."""
import sys, collections
K = 'router inputs choice sort decode store hidden sum hmx-router hmx-up hmx-down'.split()
F = {}
def rows(files):
    for s, f in enumerate(files):
        for l in open(f, errors='replace'):
            w = l.split()
            if w[:1] == ['EXPERTS']: v = list(map(int, w[1:])); assert len(v) in (46, 51), len(v); yield v[0], v[1], (s, v[2]), v[3:46]
G = collections.defaultdict(list)
for pos, m, lay, d in rows(sys.argv[1:]): G[(pos, m)].append((lay, d))
for (pos, m), L in sorted(G.items()):
    n = len(L); us = lambda k: sum(d[k] for _, d in L) / 19.2 / n   # per layer
    print('== batch at %d, %d tokens, %d layers: %.0f us a layer, %.2f us per token and layer, %.0f us per token over the layers' % (pos, m, n, us(36), us(36)/m, us(36)*n/m))
    print('   cache flush %.0f; passes %.0f a layer, %.0f rows each, %.0f%% of the tile rows used; busiest vector thread %.0f, average %.0f' % (us(37), sum(d[38] for _, d in L)/n, sum(d[39] for _, d in L)/max(1, sum(d[38] for _, d in L)), 100*sum(d[39] for _, d in L)/max(1, sum(d[40] for _, d in L)), us(42), sum(us(k) for k in range(8))/7))
    print('   vector threads, us a layer and thread: work without transfers | waiting for transfers inside | waiting before')
    tot = [0, 0, 0]
    for k in range(8):
        a, b, c = (us(k)-us(22+k))/7, us(22+k)/7, us(11+k)/7; tot = [tot[0]+a, tot[1]+b, tot[2]+c]; print('   %-8s %7.0f %7.0f %7.0f' % (K[k], a, b, c))
    print('   %-8s %7.0f %7.0f %7.0f   sum %.0f of %.0f' % ('all', *tot, sum(tot), us(36)-us(37)))
    print('   before decoding: slot in use %.0f, weights not loaded %.0f, matrix unit behind %.0f' % tuple(us(33+k)/7 for k in range(3)))
    print('   matrix unit: ' + ', '.join('%s %.0f (waiting before %.0f)' % (K[k], us(k), us(11+k)) for k in (8, 9, 10)))
    B = collections.defaultdict(list)
    for _, d in L: B[tuple(d[41] >> s & 1023 for s in (0, 10, 20))].append(d)
    for f, ds in sorted(B.items()): print('   gate/up/down formats %s: %d layers, block %.0f, decode %.0f a thread' % ('/'.join(map(str, f)), len(ds), sum(d[36] for d in ds)/19.2/len(ds), sum(d[4]-d[26] for d in ds)/19.2/7/len(ds)))
    gap = us(36)-us(37)-sum(tot); print('   not in any part (waking up, ending): %.0f us a layer, %.1f%% %s' % (gap, 100*gap/us(36), 'PARTS ADD UP' if abs(gap) < 0.05*us(36) else 'PARTS DO NOT ADD UP'))
