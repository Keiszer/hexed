"""benes.py: the controls of vdelta, then vrdelta, for any order of 128 bytes (out[i] = in[P(i)]); prints the tables of sc3_pp_int.h."""
def solve(P):
    n = len(P); A, B = [0]*n, [0]*n # A: vdelta, distances n/2 .. 1; B: vrdelta, 1 .. n/2
    def rec(pos, perm): # out[pos[i]] = in[pos[perm[i]]]
        m = len(pos)
        if m == 2:
            if perm[0] == 1: A[pos[0]] |= 1; A[pos[1]] |= 1
            return
        h = m//2; side = [None]*m; inv = [0]*m
        for i, p in enumerate(perm): inv[p] = i
        for s in range(m): # side[i]: the half that carries output i; partners at the output, and at the input, use different halves
            i = s
            while side[i] is None: side[i] = 0; j = (i+h) % m; side[j] = 1; i = inv[(perm[j]+h) % m]
        lo, hi = [0]*h, [0]*h
        for i in range(m):
            p = perm[i]; w = side[i]
            if (i >= h) != w: B[pos[i]] |= pos[h]-pos[0]
            if (p >= h) != w: A[pos[p]] |= pos[h]-pos[0]
            (hi if w else lo)[i % h] = p % h
        rec(pos[:h], lo); rec(pos[h:], hi)
    rec(list(range(n)), P)
    v = list(range(n))
    for d in (64, 32, 16, 8, 4, 2, 1): v = [v[i ^ d] if A[i] & d else v[i] for i in range(n)]
    for d in (1, 2, 4, 8, 16, 32, 64): v = [v[i ^ d] if B[i] & d else v[i] for i in range(n)]
    assert v == P; return A, B
t4 = lambda l: l//16*16 + l % 4*4 + l % 16//4 # the turned order within 16, its own inverse
def order(o): return lambda i: t4(i) if o else i
def rows(o): # 64 halves of one token, two tiles: a tile's 32 low bytes, then its high ones
    f = order(o); return [2*(i//64*32 + f(i % 32)) + (i % 64 >= 32) for i in range(128)]
def pairs(o): # halves of tokens a and b in turns: a's 32 low bytes, high ones, then b's
    f = order(o); return [4*f(i % 32) + 2*(i//64) + (i % 64 >= 32) for i in range(128)]
def inverse(P): r = [0]*len(P); [r.__setitem__(p, i) for i, p in enumerate(P)]; return r
if __name__ == '__main__':
    T = [solve(p) for p in (rows(0), rows(1), pairs(0), pairs(1), [t4(i) for i in range(128)], inverse(pairs(0)))]
    for k, n in ((0, 'turn_a'), (1, 'turn_b')): print('static const uint8_t __attribute__((aligned(128))) %s[6][128] = { %s };' % (n, ', '.join('{ '+', '.join(map(str, t[k]))+' }' for t in T)))
