"""cut_model.py MODEL.gguf OUT.gguf LAYERS: a copy with the first LAYERS layers and the model's own draft layer, for serve-check.sh, whose stand-in for the NPU takes models of one part. PYTHONPATH: gguf-py."""
import re, sys
from gguf import GGUFReader, GGUFWriter, GGUFValueType
src, out, keep = sys.argv[1], sys.argv[2], int(sys.argv[3]); r = GGUFReader(src); f = r.fields; arch = f['general.architecture'].contents(); all_ = f[arch+'.block_count'].contents()-f[arch+'.nextn_predict_layers'].contents()
w = GGUFWriter(out, arch)
for k, v in f.items():
    if k.startswith('GGUF.') or k == 'general.architecture' or k.startswith('split.'): continue
    x = v.contents(); t = v.types[0]; x = keep+1 if k == arch+'.block_count' else x
    if t == GGUFValueType.ARRAY and len(x) == all_+1 and not k.startswith('tokenizer.'): x = x[:keep]+x[-1:]
    w.add_key_value(k, x, t, v.types[-1] if t == GGUFValueType.ARRAY else None)
for t in r.tensors:
    m = re.match(r'blk\.(\d+)\.(.*)', t.name); n = int(m[1]) if m else -1
    if keep <= n < all_: continue
    w.add_tensor(f'blk.{keep}.{m[2]}' if n >= all_ else t.name, t.data, raw_dtype=t.tensor_type)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
