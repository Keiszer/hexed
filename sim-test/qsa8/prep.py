"""prep.py DATA LAYER KIND OUT: input for main.c from real keys and queries: 16-bit rows, 8-bit blocks, two queries and the exact choice (64-bit). KIND: real, ties (every key five or six times), small (513 pools), big (6,784 pools: the real keys and changed copies)."""
import sys, numpy as np
d, l, kind, out = sys.argv[1:]; K = np.fromfile(f'{d}/l{l}-k.bin', '<f4').reshape(-1, 128); Q = np.fromfile(f'{d}/l{l}-q.bin', '<f4').reshape(-1, 512)[[40, 163]]
if kind == 'ties': K = K[np.arange(1500) % 280]
if kind == 'big': g = np.random.default_rng(5); K = np.concatenate([K, *(.55*K+.45*K[g.permutation(1700)] for _ in range(3))])[:6784]
K = K[:{'real': 1700, 'ties': 1490, 'small': 513, 'big': 6784}[kind]].astype('<f2'); n = len(K); v = K.astype('f4'); m = np.abs(v).max(1); step = m/np.float32(127); x = v*(np.float32(127)/m)[:, None]
c = np.trunc(x+np.where(x < 0, np.float32(-.5), np.float32(.5))).astype('i1'); nb = (n+31)//32; b = np.zeros((nb, 33, 32), '<u4')
b[:, :32] = np.concatenate([c, np.zeros((nb*32-n, 128), 'i1')]).copy().view('<u4').reshape(nb, 32, 32).transpose(0, 2, 1); b[:, 32] = np.concatenate([step, np.zeros(nb*32-n, 'f4')]).astype('<f4').view('<u4').reshape(nb, 32)
S = np.maximum(np.einsum('qhd,pd->qhp', Q.reshape(2, 4, 128).astype('f8'), K.astype('f8')), 0).sum(1); at = np.sort(np.argsort(-S, 1, kind='stable')[:, :512], 1).astype('<u4')
with open(out, 'wb') as f: f.write(np.array([n, nb], '<u4').tobytes()+K.tobytes()+b.tobytes()+Q.tobytes()+at.tobytes()+(S*.088388347648).astype('<f4').tobytes())
