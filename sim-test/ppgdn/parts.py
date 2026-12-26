"""parts.py ENGINE_LOG...: the parts of a batched GDN layer from the GDNPARTS lines of an SC3_PP_PROF run, first batch of each session, average of all layers."""
import sys
W = {1: 'beta/alpha to tiles', 2: 'IN: activations', 3: 'IN: unpacking', 4: 'IN: results', 5: 'beta/alpha matrix', 6: 'convolution, norms', 7: 'beta and decay', 8: 'state: load', 9: 'state: prep', 10: 'state: solve',
     11: 'state: outputs, norm, gate', 12: 'state: update', 13: 'state: store', 14: 'OUT: activations', 15: 'OUT: unpacking', 16: 'OUT: results'}
V = {17: 'IN before activations', 18: 'IN before unpacking', 19: 'IN before results', 20: 'beta/alpha', 21: 'state', 22: 'OUT before activations', 23: 'OUT before unpacking', 24: 'OUT before results'}
P = ['tiles', 'IN', 'beta/alpha', 'convolution', 'state', 'OUT']
R = []; seen = set()
for f in sys.argv[1:]:
    for l in open(f, errors='replace'):
        if l.startswith('GDNPARTS '):
            q = l.split(); k = (f, q[3])
            if k not in seen: seen.add(k); R.append((int(q[2]), [int(x) / 19.2 for x in q[4:]]))
if not R or any(len(r[1]) != 45 for r in R): sys.exit('NO GDN PARTS')
n = len(R); a = [sum(r[1][k] for r in R) / n for k in range(45)]; al = a[0]; rest = a[44] - sum(a[8:14])
print('%d layers, %d tokens: %.0f us a layer, cache handling before %.0f' % (n, R[0][0], al, a[43]))
print('vector threads, us a thread:'); [print('  %-28s %6.0f  %4.1f%%' % (W[k], a[k] / 7, 100 * a[k] / 7 / al)) for k in W]
print('  %-28s %6.0f  %4.1f%%' % ('state: requests, choosing', rest / 7, 100 * rest / 7 / al))
print('waiting, us a thread:'); [print('  %-28s %6.0f  %4.1f%%' % (V[k], a[k] / 7, 100 * a[k] / 7 / al)) for k in V]
[print('  %-28s %6.0f  %4.1f%%' % ('end of ' + P[p], a[25 + p] / 7, 100 * a[25 + p] / 7 / al)) for p in range(6)]
print('matrix unit, us, work / waiting:'); [print('  %-28s %6.0f / %6.0f' % (P[p], a[31 + p], a[37 + p])) for p in range(6)]
s, h = (sum(a[1:31]) + rest) / 7, sum(a[31:43]); ok = abs(s / al - 1) < 0.05 and abs(h / al - 1) < 0.05
print('GDN PARTS %s: vector threads %.1f%%, matrix unit %.1f%% of the layer' % ('ADD UP' if ok else 'DO NOT ADD UP', 100 * s / al, 100 * h / al)); sys.exit(not ok)
