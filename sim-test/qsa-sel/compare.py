"""compare.py DATA_DIR: the rows llama.cpp (sel-L.bin) and the engine (eng-L.bin) let attention read, position by position."""
import struct, sys
from pathlib import Path
d = Path(sys.argv[1])
def rd(p):
    b = p.read_bytes(); i = 0; o = []
    while i < len(b):
        c, = struct.unpack_from('<I', b, i); o.append(set(struct.unpack_from(f'<{c}I', b, i+4))); i += 4 + 4*c
    return o
tot = 0
for l in range(3, 40, 4):
    a, e = rd(d/f'sel-{l}.bin'), rd(d/f'eng-{l}.bin'); assert len(a) == len(e)
    bad = [t for t in range(len(a)) if a[t] != e[t]]; tot += len(bad)
    line = f'layer {l}: {len(a)} positions, {len(bad)} differ'
    if bad:
        only = [len(a[t] ^ e[t])//2 for t in bad]
        line += f' (first {bad[0]}, {sum(t < 2051 for t in bad)} before 2051); rows exchanged: mean {sum(only)/len(only):.1f}, max {max(only)}; sizes at {bad[0]}: llama {len(a[bad[0]])}, engine {len(e[bad[0]])}'
    print(line)
print('ALL', 'MATCH' if not tot else f'{tot} position-layers differ')
