"""df2_books.py DRAFTER.safetensors OUT.books: the two tables of a DFlash2 drafter's selector as a file of their own, in the same format, so that hexed does not need the whole download.
OUT has to stand beside the .df2 file of df2_pack and carry its name. Never writes over a file."""
import json, os, struct, sys
src, out = sys.argv[1:]
with open(src, 'rb') as f:
    n = struct.unpack('<Q', f.read(8))[0]; assert n < 1 << 24, 'no .safetensors file'; h = json.loads(f.read(n)); names = [k for w in ('predecessor', 'successor') for k in h if k.startswith(f'candidate_selector.{w}_codebook')]
    assert len(names) == 2 and all(h[k]['dtype'] == 'BF16' and h[k]['shape'][1] == 256 for k in names), f'no DFlash2 drafter with a selector of rank 256: {names}'
    head, at = {}, 0
    for k in names: a, b = h[k]['data_offsets']; head[k] = {'dtype': 'BF16', 'shape': h[k]['shape'], 'data_offsets': [at, at+b-a]}; at += b-a
    j = json.dumps(head, separators=(',', ':')).encode(); j += b' '*(-len(j) % 8)
    with open(out, 'xb') as g:
        g.write(struct.pack('<Q', len(j))+j)
        for k in names:
            a, b = h[k]['data_offsets']; f.seek(8+n+a); left = b-a
            while left: d = f.read(min(left, 1 << 24)); assert d, 'the file ends too early'; g.write(d); left -= len(d)
print(f'{out}: {os.path.getsize(out)} bytes')
