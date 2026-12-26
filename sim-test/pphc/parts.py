"""parts.py ENGINE_LOG...: the parts of the batched mixes from the MIXPARTS lines of an SC3_PP_PROF run, first batch of each session, sums of its layers."""
import sys
R = []
for f in sys.argv[1:]:
    q = next((l.split() for l in open(f, errors='replace') if l.startswith('MIXPARTS ')), None)
    if q: R.append([int(x) for x in q[3:]])
if not R or any(len(r) not in (28, 29) or not r[1] for r in R): sys.exit('NO MIX PARTS')
a = [sum(r[k] for r in R) for k in range(28)]; n = a[1]; a = [x / 19.2 / n for x in a[:27]]; al = a[0]
print('%d mixes, %d tokens: %.0f us a mix (%.2f a token), writing the cache back before it %.0f' % (n, R[0][27], al, al / R[0][27], a[2]))
P = ['weights down', 'DOWN', 'MID', 'UP']; T = {19: 'DOWN: waiting for loads', 23: 'DOWN: arithmetic', 24: 'DOWN: queueing stores', 20: 'UP: waiting for loads', 25: 'UP: arithmetic', 21: 'waiting for a free buffer', 26: 'queueing loads', 22: 'the last stores'}
print('vector threads, us a thread:'); [print('  %-26s work %6.0f  %4.1f%%  waiting %6.0f  %4.1f%%' % (P[p], a[3 + p] / 7, 100 * a[3 + p] / 7 / al, a[7 + p] / 7, 100 * a[7 + p] / 7 / al)) for p in range(4)]
print('inside DOWN and UP, us a thread:'); [print('  %-26s %6.0f  %4.1f%%' % (T[k], a[k] / 7, 100 * a[k] / 7 / al)) for k in T]
if all(len(r) == 29 for r in R): print('  y came by DMA for %.1f%% of the pairs' % (100 * sum(r[28] for r in R) / (sum(r[1] for r in R) * ((R[0][27] + 1) // 2))))
print('matrix unit, us, work / waiting:'); [print('  %-26s %6.0f / %6.0f' % (P[p], a[11 + p], a[15 + p])) for p in range(4)]
s, h, i, w = sum(a[3:11]) / 7, sum(a[11:19]), sum(a[19:27]), a[4] + a[6]; ok = abs(s / al - 1) < 0.05 and abs(h / al - 1) < 0.05 and 0.85 < i / w < 1.02
print('MIX PARTS %s: vector threads %.1f%%, matrix unit %.1f%% of the mix, inside DOWN and UP %.1f%%' % ('ADD UP' if ok else 'DO NOT ADD UP', 100 * s / al, 100 * h / al, 100 * i / w)); sys.exit(not ok)
