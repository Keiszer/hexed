"""prep_gdn.py OUT: real blk.0 GDN tensors (shard 6) as one flat file:
beta_alpha q8_0 | conv1d f32 tap-major [4][8192] | dt[32] | a[32] | norm[128]"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); from hexed_env import need
import sys, glob, struct, numpy as np
f = glob.glob(need('HEXED_LLAMA_ROOT')+'/models/Qwen4-35B-A3B-Unbound-iq4nl-20gbfit/*00006-of*.gguf')[0]
b = np.memmap(f, mode='r'); p = 24; nt, nk = struct.unpack('<QQ', b[8:24].tobytes())
sz = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
def s():
    global p; n = struct.unpack('<Q', b[p:p+8].tobytes())[0]; r = b[p+8:p+8+n].tobytes(); p += 8+n; return r.decode('utf8', 'replace')
def v(t):
    global p
    if t == 8: return s()
    if t == 9:
        et, n = struct.unpack('<IQ', b[p:p+12].tobytes()); p += 12
        if et == 8:
            for _ in range(n): s()
        else: p += n*sz[et]
        return None
    r = b[p:p+sz[t]].tobytes(); p += sz[t]; return r
al = 32
for _ in range(nk):
    k = s(); t = struct.unpack('<I', b[p:p+4].tobytes())[0]; p += 4; x = v(t)
    if k == 'general.alignment': al = struct.unpack('<I', x)[0]
T = {}
for _ in range(nt):
    n = s(); d = struct.unpack('<I', b[p:p+4].tobytes())[0]; p += 4
    sh = struct.unpack(f'<{d}Q', b[p:p+8*d].tobytes()); p += 8*d; ty, off = struct.unpack('<IQ', b[p:p+12].tobytes()); p += 12; T[n] = (sh, ty, off)
base = (p + al-1)//al*al
g = lambda n, l: b[base+T['blk.0.'+n][2]:base+T['blk.0.'+n][2]+l].tobytes()
print({k: v for k, v in T.items() if k.startswith('blk.0.') and 'ssm' in k})
c = np.frombuffer(g('ssm_conv1d.weight', 131072), '<f4').reshape(8192, 4).T
open(sys.argv[1], 'wb').write(g('ssm_beta_alpha.weight', 139264) + np.ascontiguousarray(c).tobytes() + g('ssm_dt.bias', 128) + g('ssm_a', 128) + g('ssm_norm.weight', 512))
