"""prof_parts.py PROF [SKIP]: a --profile file of any number of sessions, from any engine (the times of the steps are always there, no counters needed): ms a token by step, over all sessions, median and mean over the tokens after the first SKIP (8)"""
import struct, sys, statistics as st
W = ['mix', 'indexer or engram', 'GDN or attention', 'combine', 'mix 2', 'experts', 'combine 2', 'output layer']
b = open(sys.argv[1], 'rb').read(); m, n, L, K, P, F, first, ns = struct.unpack('<8I', b[:32]); assert m == 0x464F5250 and K == 8; ns = ns or 2; n = min(n, 1024); skip = int(sys.argv[2]) if len(sys.argv) > 2 else 8
w = L * K + P * F; at = 32; T = []
for t in range(n):
    us, parts, lay = 0.0, [0.0] * 8, []
    for s in range(ns):
        u, = struct.unpack_from('<d', b, at); v = struct.unpack_from('<%dI' % (L * K), b, at + 8); at += 8 + 4 * w; us += u
        for l in range(L):
            r = [x / 19.2 for x in v[l * K:l * K + K]]
            if sum(r): lay.append((s, l, r)); parts = [p + x for p, x in zip(parts, r)]
    T.append((us, parts, lay))
assert at == len(b), 'length'; T = T[skip:]; print('%d tokens from position %d, %d sessions: NPU time median %.2f, mean %.2f ms' % (len(T), first + skip, ns, st.median(t[0] for t in T) / 1e3, st.mean(t[0] for t in T) / 1e3))
for k in range(8): print('  %-18s median %6.2f  mean %6.2f ms' % (W[k], st.median(t[1][k] for t in T) / 1e3, st.mean(t[1][k] for t in T) / 1e3))
print('  %-18s median %6.2f  mean %6.2f ms' % ('outside the steps', st.median(t[0] - sum(t[1]) for t in T) / 1e3, st.mean(t[0] - sum(t[1]) for t in T) / 1e3))
print('layer (session.layer): median us of indexer/engram, GDN/attention, experts')
for i, (s, l, _) in enumerate(T[0][2]): print('  %d.%-2d %6.0f %6.0f %6.0f' % (s, l, *(st.median(t[2][i][2][k] for t in T) for k in (1, 2, 5))), end='' if i % 4 < 3 else '\n')
print()
