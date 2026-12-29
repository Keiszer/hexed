"""prof_phases.py PROF NPU_MHZ [SKIP]: a --profile file of a counting build (SC3_QK_PROF): per phase, summed over all sessions, mean of the tokens after the first SKIP (8): time, bytes by transfer, GB/s, and
how much of the time a thread's queue of transfers was empty (mean of eight shares). With several shares on one thread the counted cycles of a share include the other's, so no busy column."""
import struct, sys
W = ['mix', 'engram', 'GDN/fallback', 'indexer', 'attention', 'combine', 'GDN 40 input matrix', 'GDN 41 convolution', 'experts', 'GDN 42 state+output', '-', 'experts, rest', 'output layer']
b = open(sys.argv[1], 'rb').read(); mhz = float(sys.argv[2]); skip = int(sys.argv[3]) if len(sys.argv) > 3 else 8
m, n, L, K, P, F, first, ns = struct.unpack('<8I', b[:32]); assert m == 0x464F5250 and F == 6 and P >= 13; ns = ns or 2; n = min(n, 1024); w = L * K + P * F; at = 32; S = [[0.0] * 6 for _ in range(P)]; tot = 0.0
for t in range(n):
    for s in range(ns):
        u, = struct.unpack_from('<d', b, at); v = struct.unpack_from('<%dI' % (P * F), b, at + 8 + 4 * L * K); at += 8 + 4 * w
        if t >= skip:
            tot += u
            for p in range(P):
                for f in range(F): S[p][f] += v[p * F + f]
assert at == len(b), 'length'; T = n - skip; print('%d tokens, NPU time %.2f ms' % (T, tot / T / 1e3)); seen = 0.0
print('%-22s %8s %8s %7s %7s' % ('phase', 'ms', 'MB', 'GB/s', 'empty'))
for p in range(13):
    us = S[p][0] / T / 19.2
    if us < 1: continue
    seen += us; mb = S[p][3] / T / 1e6; print('%-22s %8.2f %8.1f %7.1f %6.0f%%' % (W[p], us / 1e3, mb, mb / us * 1e3, 100 * S[p][5] / T / 8 / (us * mhz)))
print('%-22s %8.2f' % ('outside the phases', tot / T / 1e3 - seen / 1e3))
N = {13: ['router', 'route', '-', 'gate, up, down', '-', 'sum'], 19: ['input: start', 'input: strips', 'gates', 'convolution', 'heads', 'output']}
for name, at0 in (('experts', 13), ('GDN (SC3_PF_GDN_STEPS; else the attention\'s parts)', 19)): # units of 64 cycles, summed over eight shares
    print('%s: ms a token of a share, mean of eight' % name); print('  %-16s %7s %7s %7s %9s %8s' % ('step', 'whole', 'waiting', 'rest', 'meeting', '4th'))
    for i in range(6):
        a, w, o, k = (S[at0 + i][f] / T / 8 for f in range(4)); q = 64 / mhz / 1e3
        if a: print('  %-16s %7.2f %7.2f %7.2f %9.2f %8.1f' % (N[at0][i], a * q, w * q, (a - w) * q, o * q, k))
