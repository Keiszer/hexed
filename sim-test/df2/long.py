"""long.py FEATURES OUT: all texts of a feature file (sim-test/dflash2/feat.cpp) as one, so that a place lies behind the drafter's window of 2,048 tokens. The answer begins at 1."""
import sys, struct
f = open(sys.argv[1], 'rb'); ids = b''; ft = []
while True:
    h = f.read(8)
    if len(h) < 8: break
    n, _ = struct.unpack('<II', h); ids += f.read(4 * n); ft.append(f.read(n * 10240 * 4))
open(sys.argv[2], 'wb').write(struct.pack('<II', len(ids) // 4, 1) + ids + b''.join(ft)); print(len(ids) // 4, 'tokens')
