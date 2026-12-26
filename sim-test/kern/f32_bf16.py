"""argv: FILE.gguf OUTDIR | OUTDIR cmp. The same real F32 routing matrices through kernel 702 (F32) and 701 (BF16), one thread, whole library in the simulator: outputs must be the same bytes."""
import array, random, struct, sys, mmap
if sys.argv[2] == 'cmp':
    n = 0
    for i in range(3):
        o = []
        for m in (702, 701):
            b = open(f'{sys.argv[1]}/{i}-{m}', 'rb').read(); st = struct.unpack_from('<4Q', b)[3]; off = int(open(f'{sys.argv[1]}/{i}-{m}.off').read()); assert st == 6, ('stage', st); o.append(b[32+off:32+off+1024])
        x = array.array('f', o[0]); assert any(x) and all(v == v for v in x); n += o[0] == o[1]; print(f'matrix {i}: 256 outputs, largest {max(map(abs, x)):.3f},', 'same bytes' if o[0] == o[1] else 'DIFFERENT')
    print('F32 = BF16', 'PASS' if n == 3 else 'FAIL'); sys.exit(n != 3)
fh = open(sys.argv[1], 'rb'); m = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ); o = 8
def u(f):
    global o
    v = struct.unpack_from('<'+f, m, o)[0]; o += struct.calcsize(f); return v
def s():
    global o
    n = u('Q'); o += n; return m[o-n:o].decode()
F = {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
def val(t):
    global o
    if t == 8: return s()
    if t == 9:
        t2 = u('I'); n = u('Q')
        if t2 in F: o += n*struct.calcsize(F[t2])
        else: [val(t2) for _ in range(n)]
        return None
    return u(F[t])
nt = u('Q'); nk = u('Q'); al = 32; T = []
for _ in range(nk):
    k = s(); v = val(u('I')); al = v if k == 'general.alignment' else al
for _ in range(nt): n = s(); d = [u('Q') for _ in range(u('I'))]; T.append((n, d, u('I'), u('Q')))
base = (o+al-1)//al*al; T = [t for t in T if t[0].endswith('ffn_gate_inp.weight') and t[2] == 0]; random.seed(5)
for i, (n, d, _, off) in enumerate((T[0], T[len(T)//2], T[-1])):
    K, R = d; assert (K, R) == (2048, 256); w = m[base+off:base+off+K*R*4]; act = array.array('f', [random.gauss(0, 1)*(9 if random.random() < .01 else 1) for _ in range(K)]).tobytes()
    A = b''.join(act[4*c:4*c+4]*32 for c in range(K))
    for mode in (702, 701):
        z = 4 if mode == 702 else 2; bl = bytearray(K*R*z); strip = K*32*z
        for r in range(R):
            j = r % 32; b = r//32*strip
            for c in range(K):
                q = 4*(r*K+c)
                if z == 4: p = b+c*128+4*j; bl[p:p+4] = w[q:q+4]
                else: p = b+c//2*128+2*((c & 1)*32+j); assert w[q:q+2] == b'\0\0'; bl[p:p+2] = w[q+2:q+4]
        x = bytes(bl)+A; oo = (len(x)+7)//8*8; size = (oo+R*4+4096+4095)//4096*4096; x += bytes(size-len(x))
        open(f'{sys.argv[2]}/{i}-{mode}', 'wb').write(struct.pack('<5Q', mode, size, R, K, 1 | 1 << 16)+x); open(f'{sys.argv[2]}/{i}-{mode}.off', 'w').write(str(oo))
