"""make_split.py SRC OUTSTEM PARTS LAYERS: a real GGUF split into PARTS files, as llama.cpp's tool does it (settings in the first), but real bytes only for
the layers named (0-3,36-39) and everything outside of layers; the rest are holes, so it needs little room. For tests with a few layers."""
import os, struct, sys
src, stem, parts = sys.argv[1], sys.argv[2], int(sys.argv[3]); keep = set()
for x in sys.argv[4].split(','): a, _, b = x.partition('-'); keep |= set(range(int(a), int(b or a)+1))
f = open(src, 'rb'); rd = lambda n: f.read(n); u32 = lambda: struct.unpack('<I', rd(4))[0]; u64 = lambda: struct.unpack('<Q', rd(8))[0]; W = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
assert rd(4) == b'GGUF'; ver = u32(); nt = u64(); nk = u64(); kv = []; align = 32
def skip(t):
    if t == 8: f.seek(u64(), 1)
    elif t == 9:
        e, n = u32(), u64()
        if e == 8: [f.seek(u64(), 1) for _ in range(n)]
        else: f.seek(W[e]*n, 1)
    else: f.seek(W[t], 1)
for _ in range(nk):
    a = f.tell(); key = rd(u64()); t = u32(); v = f.tell(); skip(t); e = f.tell(); f.seek(a); raw = rd(e-a)
    if key == b'general.alignment': align = struct.unpack('<I', raw[-4:])[0]
    if not key.startswith(b'split.'): kv.append(raw)
T = []
for _ in range(nt): a = f.tell(); n = rd(u64()); nd = u32(); f.seek(8*nd+4, 1); off = u64(); e = f.tell(); f.seek(a); T.append([n.decode(), rd(e-a)[:-8], off])
base = -(-f.tell()//align)*align; end = os.path.getsize(src)-base; order = sorted(range(nt), key=lambda i: T[i][2])
for i, k in enumerate(order): T[k].append((T[order[i+1]][2] if i+1 < nt else end)-T[k][2])
per = -(-nt//parts); s = lambda b: struct.pack('<Q', len(b))+b; made = 0
for p in range(parts):
    mine = T[p*per:(p+1)*per]; k = (kv if p == 0 else [])+[s(b'split.no')+struct.pack('<IH', 2, p), s(b'split.count')+struct.pack('<IH', 2, parts), s(b'split.tensors.count')+struct.pack('<Ii', 5, nt)]
    head = b'GGUF'+struct.pack('<IQQ', 3, len(mine), len(k))+b''.join(k); at = 0; info = b''; where = []
    for n, raw, off, size in mine: info += raw+struct.pack('<Q', at); where.append(at); at += -(-size//align)*align
    head += info; head += b'\0'*(-len(head) % align); path = f'{stem}-{p+1:05d}-of-{parts:05d}.gguf'
    with open(path, 'xb') as o:
        o.write(head)
        for (n, raw, off, size), w in zip(mine, where):
            if n.startswith('blk.') and int(n.split('.')[1]) not in keep: continue
            f.seek(base+off); o.seek(len(head)+w); left = size
            while left: b = rd(min(left, 8 << 20)); o.write(b); left -= len(b); made += len(b)
        o.truncate(len(head)+at)
    print(path, len(mine), 'tensors', flush=True)
print('%.2f GB written' % (made/1e9))
