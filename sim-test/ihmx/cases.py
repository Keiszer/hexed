"""cases.py OUT.bin OUT.npz SET: cases for the integer probe. Activations [rows][k] unsigned bytes, weights [outputs][k] signed bytes; layouts as in llama.cpp's 8-bit kernels:
activation tile (32 inputs): byte r*32 + k ('sm' and 'cm' as stored are compared by the analysis); weight tile: byte (k/4)*128 + j*4 + k%4 for output j."""
import sys, struct, numpy as np
out, npz, which = sys.argv[1:4]; END, ACT, WGT, BIAS = 0x101000, 0x1000, 0x80000, 0x100000; r = np.random.default_rng(5); recs, keep = [], []
ctl = lambda bank, frac=0, sat=0, ret=0: 1 << 15 | frac << 14 | bank << 12 | sat << 1 | ret
def case(name, load, store, kt, ctrl, a, w, banks, rt=0x7E0, reps=0, wstep=1024, raw=False, bl=0):
    b = np.zeros(END, 'u1'); struct.pack_into('<13I', b, 0, load, store, kt, reps, *ctrl, rt, 2048, wstep, 32, bl); b[ACT:ACT+a.size] = a.ravel(); w = w.view('u1'); b[WGT:WGT+w.size] = w.ravel(); bk = np.asarray(banks, '<u4'); assert bk.shape == (4, 64); b[BIAS:BIAS+1024] = bk.view('u1').ravel(); recs.append(b.tobytes()); keep.append(name)
def act(kt, lo=0, hi=256): return r.integers(lo, hi, (kt, 2048)).astype('u1')         # raw tiles: which byte is which row is for the analysis
def wgt(kt, n=1, lo=-127, hi=128): return r.integers(lo, hi, (kt, n*1024)).astype('i1')
def bank(p_hi, ib, p_lo=None): return [np.r_[np.full(32, e << 10), np.asarray(ib) if np.ndim(ib) else np.full(32, ib)] for e in (p_hi, p_lo if p_lo is not None else p_hi+8)]
D = {}
def add(name, *a, **k): D[name+'.a'] = a[4]; D[name+'.w'] = a[5]; D[name+'.b'] = np.asarray(a[6]); case(name, *a, **k)
Z = [np.zeros(64, 'u4')]*2
if which == 'basic':
    for kt in (4, 64):
        a, w = act(kt), wgt(kt); p = 5 if kt == 4 else 8; ib = (32768 << p)
        add(f'ub_cm_{kt}', 1, 0, kt, [ctl(0, 0, 0, 1), ctl(1, 0, 1, 0), 0, 0], a, w, bank(16-p, ib, 24-p)+Z)
    a, w = act(8), wgt(8, 2); p = 6; bb = bank(16-p, 32768 << p, 24-p)
    add('ub_cm_deep_8', 3, 0, 8, [ctl(0, 0, 0, 1), ctl(1, 0, 1, 0), ctl(2, 0, 0, 1), ctl(3, 0, 1, 0)], a, w, bb+bb, wstep=2048)
    a, w = act(8), wgt(8); add('ub_sm_8', 0, 0, 8, [ctl(0, 0, 0, 1), ctl(1, 0, 1, 0), 0, 0], a, w, bb+Z)
elif which == 'uh':
    a, w = act(8), wgt(8)
    for e in (6, 8, 10, 12):
        for st, nm in ((2, 'cm'), (3, 'sm')):
            for sat in (0, 1): add(f'uh_{nm}_e{e}_s{sat}', 1, st, 8, [ctl(0, 0, sat, 1), ctl(0, 0, sat, 0), 0, 0], a, w, bank(e, 0)+Z, rt=0x7E0 if st == 2 else 0)
    add('uh_sm_ib', 1, 3, 8, [ctl(0, 0, 0, 1), ctl(0, 0, 0, 0), 0, 0], a, w, bank(8, 1 << 20)+Z, rt=0)
elif which == 'uhdeep': # two output tiles in the 16-bit form: which control words take the second; then sums near the ends of the range and a zero point far outside 32 bits
    a, w = act(8), wgt(8, 2); bb = bank(8, 1 << 20)[:1] + bank(9, 3 << 19)[:1] + bank(10, 5 << 18)[:1] + bank(11, 7 << 17)[:1]
    for i, cs in enumerate(([ctl(0), ctl(1), 0, 0], [ctl(0), ctl(2), 0, 0], [ctl(0, 0, 0, 1), ctl(2), 0, 0], [ctl(0), ctl(2), ctl(1), ctl(3)], [ctl(2), ctl(0), 0, 0], [ctl(0, 0, 0, 1), ctl(1), ctl(2, 0, 0, 1), ctl(3)])): add(f'deep_{i}', 3, 3, 8, cs, a, w, bb, rt=0, wstep=2048)
    a = act(64); w = np.clip(np.rint(r.normal(12, 45, (64, 1024))), -127, 127).astype('i1'); s = w.reshape(64, 8, 32, 4).transpose(2, 0, 1, 3).reshape(32, -1).astype('i8').sum(1)
    for e in (8, 9, 10): add(f'zero_{e}', 1, 3, 64, [ctl(0), 0, 0, 0], a, w, [np.r_[np.full(32, e << 10), (-128*s + (1 << (31-e))).astype('<i4').view('<u4')]]+[np.zeros(64, 'u4')]*3, rt=0)
    a2, w2 = act(8), wgt(8); mb = lambda f: [np.r_[(8 << 10) + f, np.full(32, 1 << 20)].astype('u4')] + [np.zeros(64, 'u4')]*3 # anything in the ten bits below the exponent, and above it?
    add('mant_step', 1, 3, 8, [ctl(0), 0, 0, 0], a2, w2, mb(np.arange(32)*32), rt=0); add('mant_one', 1, 3, 8, [ctl(0), 0, 0, 0], a2, w2, mb(1 << np.arange(32) % 10), rt=0); add('mant_high', 1, 3, 8, [ctl(0), 0, 0, 0], a2, w2, mb(np.r_[np.zeros(4, int), 1 << np.arange(16, 32), np.zeros(12, int)]), rt=0)
    w = np.full((64, 1024), 127, 'i1'); s = np.full(32, 127*2048); add('zero_max', 1, 3, 64, [ctl(0), 0, 0, 0], a, w, [np.r_[np.full(32, 8 << 10), (-128*s + (1 << 23)).astype('<i4').view('<u4')]]+[np.zeros(64, 'u4')]*3, rt=0)
elif which == 'perout': # an exponent and a zero point of its own for each output, two output tiles
    a, w = act(8), wgt(8, 2)
    for i in range(4):
        bb = []
        for _ in range(2): sh = r.integers(10, 17, 32); bb.append(np.r_[(24 - sh) << 10, (1 << (7 + sh)) + (1 << (sh - 9)) - 128*0].astype('u4'))
        add(f'perout_{i}', 3, 3, 8, [ctl(0), ctl(2), 0, 0], a, w, [bb[0], np.zeros(64, 'u4'), bb[1], np.zeros(64, 'u4')], rt=0, wstep=2048)
elif which == 'nib':
    a = act(8); w = r.integers(-128, 128, (8, 1024)).astype('i1'); p = 4; bb = bank(16-p, 32768 << p, 24-p)
    for l in (5, 7, 9): add(f'n_{l}', l, 0, 8, [ctl(0, 0, 0, 1), ctl(1, 0, 1, 0), ctl(2, 0, 0, 1), ctl(3, 0, 1, 0)], a, w, bb+bb, wstep=1024 if l != 9 else 512)
elif which == 'banks': # how the four banks are loaded (bl: ih_case.h's banks) against the exponent and zero point of bank 0 alone, then the control word bit by bit with
    # four equal banks; banks.py lines the results up with the sums. On v73 (the NPU, 2026): bl 0 and 2 follow neither (the last bank loaded, 3, is zero), bl 1 the exponent
    # but no zero point (bias = mxmem), bl 3 and 4 both to the bit (slope 2^-(24-e), offset 2^(e+4) for ib 2^20); bits 12 and 13 of the control word change nothing
    a, w = act(8), wgt(8); one = lambda e, ib: np.r_[np.full(32, e << 10), np.full(32, ib)].astype('<i8').astype('<u4'); Z = np.zeros(64, 'u4')
    for bl in range(5):
        for e in (6, 8, 10):
            for ib in (0, 1 << 20): add(f'bl{bl}_e{e}_ib{ib>>20}', 1, 3, 8, [ctl(0), 0, 0, 0], a, w, [one(e, ib), Z, Z, Z], rt=0, bl=bl)
    for bl in (0, 4):
        for bit in range(16): add(f'bit{bit}_bl{bl}', 1, 3, 8, [1 << bit, 0, 0, 0], a, w, [one(8, 1 << 20)]*4, rt=0, bl=bl)
elif which == 'speed':
    a = act(64); hf = np.full((64, 1024), 0x3000, '<u2').view('u1'); bb = bank(8, 32768 << 8, 16)
    for kt in (8, 32, 64):
        add(f't_hf_{kt}', 20, 7, kt, [0]*4, hf[:kt], hf[:kt].view('i1'), [np.r_[np.full(32, 0x3C00), np.zeros(32)]]*4, reps=20000//kt, wstep=2048)
        for l, st, ws, c, nm in ((1, 0, 1024, 2, 'ub_b'), (3, 0, 2048, 4, 'ub_b_deep'), (1, 3, 1024, 1, 'uh_b'), (3, 3, 2048, 2, 'uh_b_deep'), (5, 0, 1024, 4, 'ub_n2x'), (7, 0, 1024, 4, 'ub_n2x_deep')):
            cs = {1: [ctl(0), 0, 0, 0], 2: [ctl(0, 0, 0, 1), ctl(1, 0, 1, 0), 0, 0], 4: [ctl(0, 0, 0, 1), ctl(1, 0, 1, 0), ctl(2, 0, 0, 1), ctl(3, 0, 1, 0)]}[c]
            if c == 1: cs[1] = ctl(0)
            add(f't_{nm}_{kt}', l, st, kt, cs, a[:kt], wgt(kt, ws//1024), bb+bb, rt=0x7E0 if st == 0 else 0, reps=20000//kt, wstep=ws)
open(out, 'wb').write(b''.join(recs)); np.savez(npz, names=np.array(keep), **D); print(len(recs), 'cases')
