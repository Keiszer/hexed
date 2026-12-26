"""weights.py GGUF_PART... OUTDIR: the indexer's two matrices (BF16 rows as in the file) and two norms of every attention layer, as w-L.bin: q[512][2048], k[128][2048] u16, qn[128], kn[128] f32."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../..')); from hexed_env import need
import sys
sys.path.append(os.path.expanduser('~/.local/lib/python3.15/site-packages')); sys.path.insert(0, need('GGML_SRC')+'/../gguf-py')
import numpy as np
from gguf import GGUFReader
parts, out = sys.argv[1:-1], sys.argv[-1]
T = {}
for p in parts:
    for t in GGUFReader(p).tensors: T[t.name] = t
for l in range(3, 40, 4):
    b = b''
    for n, rows, cols, size in (('q_proj', 512, 2048, 2), ('k_proj', 128, 2048, 2), ('q_norm', 1, 128, 4), ('k_norm', 1, 128, 4)):
        t = T[f'blk.{l}.indexer.{n}.weight']; d = t.data.tobytes()
        assert len(d) == rows*cols*size and int(t.shape[0]) == cols, (t.name, t.shape, t.tensor_type)
        b += d
    open(f'{out}/w-{l}.bin', 'wb').write(b)
print('weights of 10 layers written')
