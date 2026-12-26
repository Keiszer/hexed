"""halves.py DUMP...: a token's sums of the attention's rows, calculated here with every rounding the tiles have (keys, queries, scores, weights, values, partial sums as halves) and without any,
against what the simulator got (run.sh with TILES=1 DUMP=1). If the tiles agree with the first (6e-4 allowed: a sum on the border between two halves can go either way), all of their distance from the second is rounding."""
import sys, numpy as np
H = lambda x: np.asarray(x, np.float64).astype(np.float16).astype(np.float64); U = lambda a: np.asarray(a).astype(np.int64) & 0xFFFF; mul = lambda a, b: (U(a) * U(b) + 0x8000) >> 16
def expn(d): # sc3_qwen4_fa_tiles.c, whole numbers as there
    y = np.floor(np.minimum(H(H(d) * float(np.uint16(0x3DC5).view(np.float16))), 24.) * 1024 + .5).astype(np.int64); f = U(y << 6); p = U(65531 - mul(f, 45305 - mul(f, 15126 - mul(f, 2588))))
    return np.where(y < 14 * 1024, U((13 << 10) - (y & 0x7C00) + (p >> 5)), p >> np.maximum((y >> 10) - 8, 0)).astype(np.uint16).view(np.float16).astype(np.float64)
off = lambda a, b: np.sqrt(((a - b) ** 2).sum(1) / (b ** 2).sum(1))
for p in sys.argv[1:]:
    b = open(p, 'rb').read(); n, m, op, last = np.frombuffer(b, '<u4', 4); scale = float(np.frombuffer(b, '<f4', 1, 16)[0]); at = 20 + 2048; F = np.frombuffer(b, '<f4', 4 * 4096, at).reshape(4, 16, 256).astype(np.float64); at += 65536
    c = np.frombuffer(b, np.uint8, offset=at).reshape(4, -1, 288)[:, :n]; R = c[:, :, :256].astype(np.int8) * np.repeat(c[:, :, 256:].copy().view('<f4'), 32, 2).astype(np.float64); q = F[0] * scale; ex, ha = np.zeros((16, 256)), np.zeros((16, 256)); hi = np.zeros(16); z = np.zeros(16)
    for h in range(2):
        i = slice(8 * h, 8 * h + 8); K, V = R[h], R[2 + h]; s = q[i] @ K.T; w = np.exp(s - s.max(1, keepdims=True)); ex[i] = w @ V / w.sum(1, keepdims=True); hi[i] = s.max(1); z[i] = w.sum(1)
        s = H(H(q[i]) @ H(K).T); w = expn(s.max(1, keepdims=True) - s); k = max(1, -(-int(m) // 128)); y = 0
        for j in range(k): r = slice(512 * j, n if j == k - 1 else 512 * j + 512); y = y + H(w[:, r] @ H(V[r]))
        ha[i] = y / w.sum(1, keepdims=True)
    t, v, x = off(F[1], ex), off(ha, ex), off(F[1], ha)
    print(f'{"PASS" if x.max() < 6e-4 else "FAIL"} {p.rsplit("/", 2)[-2]} {p.rsplit("/", 1)[-1]}: {n} rows, {op} of them single; tiles from exact: median {np.median(t):.2e}, worst {t.max():.2e} (query {t.argmax()}, largest score {hi[t.argmax()]:.1f}, weights add up to {z[t.argmax()]:.1f}); halves calculated here from exact: worst {v.max():.2e}; tiles from halves: worst {x.max():.2e}')
