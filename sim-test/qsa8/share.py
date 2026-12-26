"""share.py DATA LAYER POOLS FIRST N OUT: input for share.c: POOLS real 16-bit keys (past 1,700: changed copies), their 8-bit blocks with junk behind the last pool, N queries in a row from FIRST, and their exact choices (64-bit)."""
import sys, numpy as np
d, l, n, q0, nq, out = sys.argv[1:]; n, q0, nq = int(n), int(q0), int(nq); K = np.fromfile(f'{d}/l{l}-k.bin', '<f4').reshape(-1, 128); Q = np.fromfile(f'{d}/l{l}-q.bin', '<f4').reshape(-1, 512)[q0:q0+nq]
g = np.random.default_rng(5)
while len(K) < n: K = np.concatenate([K, .55*K[:1700]+.45*K[g.permutation(1700)]])
K = K[:n].astype('<f2'); v = K.astype('f4'); m = np.abs(v).max(1); step = m/np.float32(127); x = v*(np.float32(127)/m)[:, None]
c = np.trunc(x+np.where(x < 0, np.float32(-.5), np.float32(.5))).astype('i1'); nb = (n+31)//32; b = np.zeros((nb, 33, 32), '<u4'); left = nb*32-n
b[:, :32] = np.concatenate([c, np.sign(c[:left])*127 if left else c[:0]]).astype('i1').copy().view('<u4').reshape(nb, 32, 32).transpose(0, 2, 1); b[:, 32] = np.concatenate([step, np.full(left, 1., 'f4')]).astype('<f4').view('<u4').reshape(nb, 32)
S = np.maximum(np.einsum('qhd,pd->qhp', Q.reshape(-1, 4, 128).astype('f8'), K.astype('f8')), 0).sum(1); at = np.sort(np.argsort(-S, 1, kind='stable')[:, :512], 1).astype('<u4')
K2 = np.zeros((nb*32, 128), '<f2'); K2[:n] = K
with open(out, 'wb') as f: f.write(np.array([n, nq]+[0]*30, '<u4').tobytes()+K2.tobytes()+b.tobytes()+Q.tobytes()+at.tobytes())
