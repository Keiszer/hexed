#!/usr/bin/python3 -I
"""fake_quant.py MODEL OUT BYTES MAIN SECOND: a file with MODEL's header in which the experts have the type MAIN, and as many of them SECOND as it takes to reach BYTES
(ffn_down_exps first). It holds no weights and takes no space on the disk: only for quasar_gen --plan and for tests that do not pack, to see what a quantization would need."""
import struct, sys
SIZE = {0: (1, 4), 1: (1, 2), 30: (1, 2), 8: (32, 34), 20: (32, 18), 10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50), 21: (256, 110), 22: (256, 82), 23: (256, 136), 29: (256, 56)}
TYPE = {'IQ2_XXS': 16, 'IQ2_XS': 17, 'IQ2_S': 22, 'Q2_K': 10, 'IQ1_S': 19, 'IQ1_M': 29, 'IQ3_XXS': 18}
FIXED = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
src, out, target, main, second = sys.argv[1], sys.argv[2], int(sys.argv[3]), TYPE[sys.argv[4]], TYPE[sys.argv[5]]
b = open(src, 'rb').read(64 << 20); p = 0
def u(f):
    global p
    v = struct.unpack_from('<' + f, b, p)[0]; p += struct.calcsize('<' + f); return v
def text():
    global p
    n = u('Q'); p += n; return b[p - n:p]
def skip(t):
    global p
    if t == 8: text()
    elif t == 9:
        e, n = u('I'), u('Q')
        if e == 8:
            for _ in range(n): text()
        else: p += FIXED[e] * n
    else: p += FIXED[t]
magic, version, tensors, keys = u('I'), u('I'), u('Q'), u('Q'); kv = b''; kept = 0; align = 32
for _ in range(keys):
    a = p; k = text(); t = u('I')
    if k == b'general.alignment': align = struct.unpack_from('<I', b, p)[0]
    skip(t)
    if not k.startswith(b'split.'): kv += b[a:p]; kept += 1
T = []
for _ in range(tensors):
    n = text(); d = [u('Q') for _ in range(u('I'))]; T.append([n, d, u('I')]); u('Q')
def up(x): return (x + align - 1) // align * align
def size(d, t):
    e = 1
    for x in d: e *= x
    return up(e // SIZE[t][0] * SIZE[t][1])
E = [x for x in T if b'_exps' in x[0]]
for x in E: x[2] = main
have = len(kv) + sum(size(d, t) for _, d, t in T); n = 0
for x in sorted(E, key=lambda x: b'ffn_down' not in x[0]):
    if have >= target: break
    have -= size(x[1], x[2]); x[2] = second; have += size(x[1], x[2]); n += 1
h = struct.pack('<IIQQ', magic, version, len(T), kept) + kv; o = 0
for m, d, t in T:
    h += struct.pack('<Q', len(m)) + m + struct.pack('<I', len(d)) + struct.pack('<%dQ' % len(d), *d) + struct.pack('<IQ', t, o); o += size(d, t)
h += b'\0' * (-len(h) % align)
with open(out, 'wb') as g: g.write(h); g.truncate(len(h) + o)
print('%s: %.2f GB, %d of %d expert tensors %s, the others %s' % (out, (len(h) + o) / 1e9, n, len(E), sys.argv[5], sys.argv[4]))
