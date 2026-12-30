"""drafter_test.py BUILD GGUF_PY: hexed brew with a drafter. A small made-up main model and DFlash2 drafters of odd sizes, random weights; everything the files hold is read back here
by the description in df2_file.h, and the drafter is calculated a second time in numpy. Then what brew has to refuse. Processor only, about a minute. Needs numpy."""
import json, os, shutil, signal, struct, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
B = os.path.abspath(sys.argv[1]); sys.path.insert(0, sys.argv[2])
os.environ.setdefault('OPENBLAS_CORETYPE', 'ARMV8')  # numpy 2.5.5 ends with an illegal instruction on the Snapdragon X2 otherwise
import numpy as np, gguf
T = tempfile.TemporaryDirectory(); D = T.name; done = bad = 0; os.makedirs(D+'/run')
def check(what, ok, *seen):
    global done, bad; done += 1
    if not ok: bad += 1; print(f'FAIL drafter: {what} '+' '.join(str(x)[:700] for x in seen), flush=True)
def brew(*a, dump=None, **k):
    e = {'HOME': D, 'PATH': '/usr/bin', 'XDG_RUNTIME_DIR': D+'/run'}; e.update({'HEXED_BREW_DUMP': dump} if dump else {})
    r = subprocess.run([B+'/hexed', 'brew', *map(str, a)], capture_output=True, text=True, env=e, stdin=subprocess.DEVNULL, timeout=300, **k); return r.returncode, r.stdout, r.stderr
# ---- the main model: words are single bytes ----
def byte_words():
    keep = list(range(33, 127))+list(range(161, 173))+list(range(174, 256)); out = {b: chr(b) for b in keep}; n = 0
    for b in range(256):
        if b not in out: out[b] = chr(256+n); n += 1
    return [out[b] for b in range(256)]
W, V, L = 640, 330, 4; rng = np.random.default_rng(3)
def main_model(path, width=W, vocab=V, tied=False):
    w = gguf.GGUFWriter(path, 'qwen3'); w.add_name('Tiny main'); w.add_block_count(L); w.add_context_length(4096); w.add_embedding_length(width); w.add_feed_forward_length(512); w.add_head_count(4); w.add_head_count_kv(2); w.add_key_length(64); w.add_value_length(64); w.add_layer_norm_rms_eps(1e-6); w.add_rope_freq_base(1e6)
    w.add_tokenizer_model('gpt2'); w.add_tokenizer_pre('qwen2'); words = byte_words(); w.add_token_list(words+[f'<x{i}>' for i in range(vocab-256)]); w.add_token_types([1]*256+[3]*(vocab-256)); w.add_token_merges(['a b']); w.add_eos_token_id(256); r = np.random.default_rng(4)
    def t(n, *s, k=.05): a = (r.standard_normal(s)*k).astype(np.float32); w.add_tensor(n, a.astype(np.float16) if a.ndim > 1 else np.ones(s, np.float32)); return a.astype(np.float16).astype(np.float32)
    e = t('token_embd.weight', vocab, width); t('output_norm.weight', width); o = e if tied else t('output.weight', vocab, width)
    for i in range(L):
        b = f'blk.{i}.'
        for n, s in (('attn_norm', (width,)), ('ffn_norm', (width,)), ('attn_q_norm', (64,)), ('attn_k_norm', (64,)), ('attn_q', (256, width)), ('attn_k', (128, width)), ('attn_v', (128, width)), ('attn_output', (width, 256)), ('ffn_gate', (512, width)), ('ffn_up', (512, width)), ('ffn_down', (width, 512))): t(b+n+'.weight', *s)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close(); return e, o
# ---- a drafter ----
def bf16(a): return (np.ascontiguousarray(a, np.float32).view(np.uint32) >> 16).astype(np.uint16)
def wide(u): return (u.astype(np.uint32) << 16).view(np.float32)
class Drafter:
    def __init__(s, layers=2, heads=10, kv=2, head=64, ff=1000, group=16, taps=(0, 2), rank=48, topk=8, block=6, causal=False, window=200, mask=7, width=W, vocab=V, kind='BF16', seed=5):
        s.__dict__.update(layers=layers, heads=heads, kv=kv, head=head, ff=ff, group=group, taps=list(taps), rank=rank, topk=topk, block=block, causal=causal, window=window, mask=mask, width=width, vocab=vocab, kind=kind); r = np.random.default_rng(seed); q, k, c, d = heads*head, kv*head, width//group*4, width; s.t = {}
        def t(n, *sh, m=0., v=.04): a = (m+r.standard_normal(sh)*v).astype(np.float32); s.t[n] = wide(bf16(a)).reshape(sh) if kind == 'BF16' else a if kind == 'F32' else a.astype(np.float16).astype(np.float32)
        t('fc.weight', d, d*len(taps)); t('hidden_norm.weight', d, m=1); t('norm.weight', d, m=1); t('candidate_selector.hidden_projection.weight', rank, d); t('candidate_selector.predecessor_codebook', vocab, rank); t('candidate_selector.successor_codebook', vocab, rank)
        for l in range(layers):
            p = f'layers.{l}.'
            for n, sh in (('self_attn.q_proj', (q, d)), ('self_attn.k_proj', (k, d)), ('self_attn.v_proj', (k, d)), ('self_attn.o_proj', (d, q)), ('mlp.up_proj', (ff, d)), ('mlp.gate_proj', (ff, d)), ('mlp.down_proj', (d, ff)), ('attention_conv.kernel_projection', (c, d)), ('mlp_conv.kernel_projection', (c, d))): t(p+n+'.weight', *sh)
            for n, m in (('input_layernorm', d), ('post_attention_layernorm', d), ('self_attn.q_norm', head), ('self_attn.k_norm', head)): t(p+n+'.weight', m, m=1)
            t(p+'attention_conv.base_kernel', 2, 2, d, m=.5); t(p+'mlp_conv.base_kernel', 2, 2, d, m=.5)
        s.t['layers.0.mlp.up_proj.weight'][3] = 0  # an output without weights
        s.t['layers.0.mlp.gate_proj.weight'][5] = np.where(np.arange(d) % 2, .5, -.5)  # all as large as the largest: the sum's limit
    def config(s, **more):
        c = {'architectures': ['DFlash2DraftModel'], 'hidden_size': s.width, 'num_hidden_layers': s.layers, 'num_attention_heads': s.heads, 'num_key_value_heads': s.kv, 'head_dim': s.head, 'intermediate_size': s.ff, 'vocab_size': s.vocab, 'hidden_act': 'silu', 'rms_norm_eps': 1e-6, 'is_causal': s.causal, 'use_sliding_window': bool(s.window), 'sliding_window': s.window or None,
             'layer_types': ['sliding_attention' if s.window else 'full_attention']*s.layers, 'rope_parameters': {'rope_theta': 50000, 'rope_type': 'default'}, 'dflash_config': {'block_size': s.block, 'conv_group_size': s.group, 'conv_kernel_size': 2, 'mask_token_id': s.mask, 'selector_rank': s.rank, 'selector_top_k': s.topk, 'target_layer_ids': s.taps}}
        for k, v in more.items(): (c['dflash_config'] if k in c['dflash_config'] or k.startswith('d_') else c)[k.removeprefix('d_')] = v
        return c
    def write(s, folder, parts=1, config=None, drop=(), extra=None):
        os.makedirs(folder); json.dump(config or s.config(), open(folder+'/config.json', 'w')); names = [n for n in s.t if n not in drop]; t = dict(s.t, **(extra or {})); names += [n for n in (extra or {}) if n not in names]; where = {}
        for i in range(parts):
            f = 'model.safetensors' if parts == 1 else f'model-{i+1:05d}-of-{parts:05d}.safetensors'; h, body, at = {}, [], 0
            for n in names[i::parts]: b = (bf16(t[n]) if s.kind == 'BF16' else t[n].astype({'F16': np.float16, 'F32': np.float32}[s.kind])).tobytes(); h[n] = {'dtype': s.kind, 'shape': list(t[n].shape), 'data_offsets': [at, at+len(b)]}; at += len(b); body.append(b); where[n] = f
            j = json.dumps(h).encode(); open(f'{folder}/{f}', 'wb').write(struct.pack('<Q', len(j))+j+b''.join(body))
        if parts > 1: json.dump({'weight_map': where}, open(folder+'/model.safetensors.index.json', 'w'))
        return folder
# ---- the drafter once more, straight from its description ----
def forward(d, embd, ids, taps, places):
    t, B, H = d.t, d.block, d.head; rms = lambda x, g: x/np.sqrt((x*x).mean(-1, keepdims=True)+1e-6)*g; fr = 50000.0**(-np.arange(0, H, 2)/H)
    def rope(x, pos): a = np.outer(pos, fr)[:, None, :]; c, s = np.cos(a), np.sin(a); p, q = x[..., :H//2], x[..., H//2:]; return np.concatenate([p*c-q*s, p*s+q*c], -1)
    ctx = rms(taps.astype(np.float64) @ t['fc.weight'].T, t['hidden_norm.weight']); K, X = [], []
    for l in range(d.layers): p = f'layers.{l}.self_attn.'; K.append(rope(rms((ctx @ t[p+'k_proj.weight'].T).reshape(-1, d.kv, H), t[p+'k_norm.weight']), np.arange(len(ids)))); X.append((ctx @ t[p+'v_proj.weight'].T).reshape(-1, d.kv, H))
    def conv(x, dyn, base, side):
        g = d.width//d.group; k = dyn.reshape(B, 2, 2, g)[:, side].repeat(d.group, -1)+base[side]; prev = np.vstack([np.zeros((1, d.width)), x[:-1]]); return k[:, 0]*x+k[:, 1]*prev
    out = []
    for at in places:
        x = embd[[ids[at]]+[d.mask]*(B-1)].astype(np.float64); pos = at+np.arange(B)
        for l in range(d.layers):
            p = f'layers.{l}.'; z = rms(x, t[p+'input_layernorm.weight']); dyn = z @ t[p+'attention_conv.kernel_projection.weight'].T; z = conv(z, dyn, t[p+'attention_conv.base_kernel'], 0)
            q = rope(rms((z @ t[p+'self_attn.q_proj.weight'].T).reshape(B, d.heads, H), t[p+'self_attn.q_norm.weight']), pos); k = rope(rms((z @ t[p+'self_attn.k_proj.weight'].T).reshape(B, d.kv, H), t[p+'self_attn.k_norm.weight']), pos); v = (z @ t[p+'self_attn.v_proj.weight'].T).reshape(B, d.kv, H)
            ks, vs, kp = np.vstack([K[l][:at], k]), np.vstack([X[l][:at], v]), np.concatenate([np.arange(at), pos]); s = np.einsum('the,iahe->thi', q, ks[:, :, None].repeat(d.heads//d.kv, 2).reshape(len(ks), 1, d.heads, H))/np.sqrt(H)
            see = np.ones((B, len(kp)), bool)
            if d.window: see &= kp[None] > pos[:, None]-d.window
            if d.causal: see &= kp[None] <= pos[:, None]
            s = np.where(see[:, None], s, -np.inf); s = np.exp(s-s.max(-1, keepdims=True)); s /= s.sum(-1, keepdims=True); o = np.einsum('thi,ihe->the', s, vs[:, :, None].repeat(d.heads//d.kv, 2).reshape(len(vs), d.heads, H)).reshape(B, -1)
            x = x+conv(o @ t[p+'self_attn.o_proj.weight'].T, dyn, t[p+'attention_conv.base_kernel'], 1); z = rms(x, t[p+'post_attention_layernorm.weight']); dyn = z @ t[p+'mlp_conv.kernel_projection.weight'].T; z = conv(z, dyn, t[p+'mlp_conv.base_kernel'], 0)
            g = z @ t[p+'mlp.gate_proj.weight'].T; x = x+conv((g/(1+np.exp(-g))*(z @ t[p+'mlp.up_proj.weight'].T)) @ t[p+'mlp.down_proj.weight'].T, dyn, t[p+'mlp_conv.base_kernel'], 1)
        out.append(rms(x, t['norm.weight'])[1:])
    return np.array(out)
# ---- what lies in a file ----
class File:
    def __init__(s, path):
        b = s.b = np.fromfile(path, np.uint8); s.h = struct.unpack('<8I2Q', b[:48].tobytes()); s.size = dict(zip('layers width heads kv head ff window block group rank topk causal mask vocab short taps'.split(), struct.unpack('<16I', b[48:112].tobytes()))); s.real = struct.unpack('<4f', b[112:128].tobytes()); s.four = int.from_bytes(b[260:268].tobytes(), 'little'); s.taps = list(struct.unpack('<32I', b[128:256].tobytes()))[:s.size['taps']]
        s.mat = b[s.h[5]:s.h[5]+32*s.h[3]].view(np.uint32).reshape(-1, 8); s.sec = [struct.unpack('<QII', b[s.h[6]+16*i:s.h[6]+16*i+16].tobytes()) for i in range(s.h[4])]
    def section(s, i, n): return s.b[s.sec[i][0]:s.sec[i][0]+4*n].view(np.float32)
    def matrix(s, i, sec, last=False):
        R, K, blk, nblk, bank, scale, rows, cols = map(int, s.mat[i]); kt = K//32; w0 = s.h[9]+65536*blk; st = R//32
        four = s.four >> i & 1; T = 2048 >> four; gb = 32 >> four
        if last: per = (gb-1)*65536//(kt*T)*2; g, n = np.arange(st)//per, np.arange(st) % per; gr = w0+(g*gb*65536); at = gr+65536+n//2*kt*T+n % 2*(T//2); bk, sl = gr+n*256, gr+32768+n*128
        else: n = np.arange(st); at = w0+n//2*kt*T+n % 2*(T//2); bk, sl = s.sec[sec][0]+bank+n*256, s.sec[sec][0]+scale+n*128
        if four: # a byte holds inputs 8 v + b and 8 v + 4 + b
            y = np.stack([np.lib.stride_tricks.as_strided(s.b[a:], (kt, 512), (1024, 1)) for a in at]).reshape(st, kt, 4, 32, 4).transpose(0, 3, 1, 2, 4); q = np.stack([y & 15, y >> 4], 4).astype(np.int8); q = np.where(q > 7, q-16, q).astype(np.int8).reshape(R, K)
        else: q = np.stack([s.b[a:a+(kt-1)*2048+1024].view(np.int8) if kt == 1 else np.lib.stride_tricks.as_strided(s.b[a:].view(np.int8), (kt, 1024), (2048, 1)) for a in at]).reshape(st, kt, 8, 32, 4).transpose(0, 3, 1, 2, 4).reshape(R, K)
        e = np.stack([s.b[a:a+128].view(np.int32) for a in bk]).reshape(R); z = np.stack([s.b[a+128:a+256].view(np.int32) for a in bk]).reshape(R); f = np.stack([s.b[a:a+128].view(np.float16) for a in sl]).reshape(R, 2); sh = 24-(e >> 10); sq = (q.astype(np.int64)**2).sum(1)
        ok = (f[:, 0] == f[:, 1]).all() and (z == (1 << (sh+7))+(1 << (sh-9))-q.astype(np.int64).sum(1)*128).all() and (np.sqrt(32.0*sq) <= 2.0**sh).all() and sh.min() >= 10 and sh.max() <= 16
        step = f[:, 0].astype(np.float64)/2.0**(sh-6); return q*step[:, None], step, ok, (rows, cols)
def look(name, d, out, embd, head, dump):
    f = File(out+'.df2'); s = f.size; check(name+': header', f.h[0] == 0x32464453 and f.h[1] == 2 and f.h[8] == len(f.b), f.h); want = dict(layers=d.layers, width=d.width, heads=d.heads, kv=d.kv, head=d.head, ff=d.ff, window=d.window, block=d.block, group=d.group, rank=d.rank, topk=d.topk, causal=int(d.causal), mask=d.mask, vocab=d.vocab, short=512, taps=len(d.taps))
    check(name+': sizes', s == want and f.taps == d.taps and np.allclose(f.real, (50000, 1e-6, 1, 1)), s, f.taps, f.real); names = ['attention_conv.kernel_projection', 'self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj', 'mlp_conv.kernel_projection', 'mlp.up_proj', 'mlp.gate_proj', 'mlp.down_proj']
    todo = [(0, 0, 'fc.weight')]+[(1+9*l+k, 1+l, f'layers.{l}.{n}.weight') for l in range(d.layers) for k, n in enumerate(names)]+[(1+9*d.layers, d.layers+1, 'candidate_selector.hidden_projection.weight')]; worst = 0
    for i, sec, n in todo:
        q, step, ok, size = f.matrix(i, sec); w = d.t[n]; r, c = w.shape; off = np.abs(q[:r, :c]-w)/step[:r, None]; worst = max(worst, off.max()); check(f'{name}: {n}', ok and size == (r, c) and off.max() < .57 and not q[r:].any() and not q[:, c:].any(), ok, size, off.max())
    for l in range(d.layers): p = f'layers.{l}.'; n = [p+x for x in ('input_layernorm.weight', 'post_attention_layernorm.weight', 'attention_conv.base_kernel', 'mlp_conv.base_kernel', 'self_attn.q_norm.weight', 'self_attn.k_norm.weight')]; a = np.concatenate([d.t[x].ravel() for x in n]); check(f'{name}: section of layer {l}', (f.section(1+l, len(a)) == a).all())
    check(name+': norms', (f.section(0, d.width) == d.t['hidden_norm.weight']).all() and (f.section(d.layers+1, d.width) == d.t['norm.weight']).all())
    used = np.zeros(f.h[7], int); [used.__setitem__(slice(int(m[2]), int(m[2]+m[3])), used[int(m[2]):int(m[2]+m[3])]+1) for m in f.mat]; check(name+': every block belongs to one matrix', (used == 1).all())
    raw = open(dump, 'rb').read(); at = 0; X = np.fromfile(dump+'.x', np.float32).reshape(-1, d.block-1, d.width); k = 0; far = 0
    while at < len(raw):
        n, first = struct.unpack_from('<2I', raw, at); ids = np.frombuffer(raw, np.int32, n, at+8); tp = np.frombuffer(raw, np.float32, n*d.width*len(d.taps), at+8+4*n).reshape(n, -1); at += 8+4*n+tp.nbytes; places = list(range(first, n-1)); some = [0, 1, len(places)//3, len(places)-1]; y = forward(d, embd, ids, tp, [places[i] for i in some]); far = max(far, np.abs(y-X[k:][some]).max()); k += len(places)
    check(name+': the drafter calculated twice', k == len(X) and far < 2e-3, far, k, X.shape); P = f.matrix(2+9*d.layers, d.layers+1)[0][:512, :d.width]; A, _, ok, size = f.matrix(3+9*d.layers, 0, True); x = X.reshape(-1, d.width)[::37]; e = x @ head.T; g = (x @ P.T) @ A[:d.vocab, :512].T
    err = ((e-g)**2).sum()/(e**2).sum(); check(name+': short output matrix', ok and size == (d.vocab, 512) and err < .05, ok, size, err); b = open(out+'.books', 'rb').read(); n, = struct.unpack_from('<Q', b); h = json.loads(b[8:8+n])
    for c in ('predecessor', 'successor'): z = h[f'candidate_selector.{c}_codebook']; a, o = z['data_offsets']; w = d.t[f'candidate_selector.{c}_codebook']; check(f'{name}: {c} table', z['dtype'] == 'BF16' and np.abs(wide(np.frombuffer(b, np.uint16, (o-a)//2, 8+n+a)).reshape(w.shape)-w).max() <= (0 if d.kind == 'BF16' else 1e-3) and z['shape'] == list(w.shape))
    return far, err, worst
def look4(name, out, old, d=None):
    # out: 4 bits; old: the 8-bit file of the same drafter; d: made from the original weights, otherwise from old
    f, g = File(out+'.df2'), File(old+'.df2'); n = len(g.mat); mask = sum(1 << i for i in range(n) if i in (0, n-1) or i < n-3 and (i-1) % 9 not in (0, 2, 3, 5)); check(name+': header', f.h[1] == 3 and f.h[8] == len(f.b) and f.four == mask and f.size == g.size and f.taps == g.taps and f.real == g.real, f.h, bin(f.four)); L = f.size['layers']; off = al = 0
    names = ['attention_conv.kernel_projection', 'self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj', 'mlp_conv.kernel_projection', 'mlp.up_proj', 'mlp.gate_proj', 'mlp.down_proj']
    for i in range(n):
        sec = 0 if i == 0 else L+1 if i >= n-3 else 1+(i-1)//9; q, step, ok, size = f.matrix(i, sec, i == n-1); w, _, _, size8 = g.matrix(i, sec, i == n-1); check(f'{name}: matrix {i}', ok and size == size8, ok, size, size8)
        if not mask >> i & 1: check(f'{name}: matrix {i} keeps 8 bits', np.abs(q-w).max() <= 1.2*step.max()*(d is not None or 1e-3)); continue
        if d and i < n-3: x = d.t['fc.weight' if i == 0 else f'layers.{(i-1)//9}.{names[(i-1) % 9]}.weight']; w = np.zeros_like(w); w[:x.shape[0], :x.shape[1]] = x
        elif d: continue  # the short output matrix: made anew, not the same in every bit
        v = np.rint(q/step[:, None]); want = np.clip(w/step[:, None], -7, 7); err = lambda s: ((w-np.clip(np.rint(w/s[:, None]), -7, 7)*s[:, None])**2).sum(1); e = err(step); check(f'{name}: matrix {i}: every number is the nearest', np.abs(v).max() <= 7 and np.abs(v-want).max() < .51, np.abs(v-want).max())
        some = (w != 0).any(1); check(f'{name}: matrix {i}: no other step is much better', all((e[some] <= 1.03*err(step*k)[some]).all() for k in (.6, .8, .9, 1.1, 1.25, 1.6))); off += e.sum(); al += (w**2).sum()
    for i in range(L+2): k = f.size['width']*10+2*f.size['head'] if 0 < i <= L else f.size['width']; check(f'{name}: section {i}', (f.section(i, k) == g.section(i, k)).all())
    used = np.zeros(f.h[7], int); [used.__setitem__(slice(int(m[2]), int(m[2]+m[3])), used[int(m[2]):int(m[2]+m[3])]+1) for m in f.mat]; check(name+': every block belongs to one matrix', (used == 1).all()); check(name+': the second file', open(out+'.books', 'rb').read() == open(old+'.books', 'rb').read())
    return 100*(off/al)**.5, len(f.b)/len(g.b)
M = D+'/main.gguf'; E, O = main_model(M); M2 = D+'/tied.gguf'; E2, O2 = main_model(M2, tied=True)
def good(j):
    name, d, main, e, o, parts = j; src = d.write(f'{D}/{name}', parts); r = brew(src, '--for', main, '--threads', 2, dump=f'{D}/{name}.dump'); check(name+': runs', r[0] == 0 and '--model-draft' in r[1] and not os.path.exists(src+'.df2.part'), *r); return (name, *look(name, d, src, e, o, f'{D}/{name}.dump')) if r[0] == 0 else None
odd = Drafter(); jobs = [('odd', odd, M, E, O, 1), ('causal', Drafter(layers=3, heads=4, kv=4, head=32, ff=96, group=8, taps=(1,), rank=64, topk=16, block=9, causal=True, window=0, kind='F32', seed=6), M, E, O, 3), ('tied', Drafter(layers=1, taps=(2, 1, 0), window=64, causal=True, kind='F16', seed=7), M2, E2, O2, 2)]
t0 = time.time()
with ThreadPoolExecutor(2) as x: res = [r for r in x.map(good, jobs) if r]
for r in res: print('%s: calculated twice, at most %.1e apart; short output matrix loses %.2f %%; weights at most %.2f steps off'%(r[0], r[1], 100*r[2], r[3]))
K = D+'/kept/org/Big'; odd.write(K+'/d--zebra') if os.makedirs(K) is None else 0; json.dump({'model': 'org/Big', 'files': {'d--zebra/model.safetensors': {'repository': 'd/zebra', 'drafter': True, 'for': 'org/Big'}}}, open(K+'/hexed-origin.json', 'w'))
for y in ('/d--zebra', '/d--zebra/model.safetensors'): r = brew(K+y, '--for', M, '--dry-run'); check('as summon laid it: beside the model, '+y, r[0] == 0 and f'  {K}/zebra.df2: ' in r[1] and f'{K}/zebra.books' in r[1], *r)
r = brew(K+'/d--zebra', '--for', M, '--dry-run', '--quant', 'Q4', '--out', D+'/there'); check('--out counts more', r[0] == 0 and D+'/there.df2' in r[1] and 'zebra.df2' not in r[1], *r)
r = brew(D+'/odd', '--for', M, '--threads', 2, '--quant', 'Q4'); check('4 bits from the original weights', r[0] == 0 and 'with 4 bits the weights are off by' in r[1] and os.path.exists(D+'/odd-Q4.books'), *r)
if r[0] == 0: print('4 bits from the original weights: off by %.1f %%, %.2f of the size'%look4('from weights', D+'/odd-Q4', D+'/odd', odd))
for n in ('odd', 'causal'):
    r = brew(f'{D}/{n}.df2', '--quant', 'q4', '--out', f'{D}/{n}-again', '--threads', 2); check(n+': 4 bits from 8', r[0] == 0 and '--model-draft' in r[1], *r)
    if r[0] == 0: print('%s: 4 bits from 8: off by %.1f %%, %.2f of the size'%(n, *look4(n+' from 8', f'{D}/{n}-again', f'{D}/{n}')))
# ---- what the engine says to files of other sizes ----
H = D+'/head'; c = subprocess.run(['gcc', '-std=gnu11', '-O1', '-Wall', '-Wextra', '-Werror', '-o', H, os.path.dirname(os.path.abspath(__file__))+'/../../quasar/test/df2_head_test.c'], capture_output=True, text=True); check('the test of the header builds', c.returncode == 0, c.stderr)
for f, n, w in (('odd', V, 'cannot draft with its size yet (layers: 2'), ('odd', V+1, 'belongs to another main model'), ('odd/model.safetensors', V, "no drafter's file")): x = subprocess.run([H, f'{D}/{f}'+('' if '/' in f else '.df2'), str(n)], capture_output=True, text=True); check('the engine refuses '+w, x.returncode == 1 and w in x.stdout, x)
# ---- refusals ----
n = 0
def no(what, code, text, *a, folder=None, **k):
    r = brew(*a, **k); check('refuses '+what, r[0] == code and text in r[2] and not r[2].count('internal'), *r)
def bad_one(what, code, text, config=None, **k): global n; n += 1; f = odd.write(f'{D}/bad{n}', config=config, **k); no(what, code, text, f, '--for', M, '--dry-run'); check(what+': leaves nothing', not [x for x in os.listdir(D) if x.startswith(f'bad{n}.')])
r = brew(D+'/odd/model.safetensors', '--for', M, '--dry-run'); check('dry run, the file itself', r[0] == 0 and 'width 640' in r[1] and 'reads layers 0, 2' in r[1], *r); no('to write over a file', 2, 'is there already', D+'/odd', '--for', M)
no('a drafter without its main model', 2, 'which main model', D+'/odd'); no('GGUF options with a drafter', 3, 'are for GGUF models', D+'/odd', '--for', M, '--imatrix', 'x'); no('a format of GGUF models', 2, 'takes --quant Q8', D+'/odd', '--for', M, '--quant', 'Q4_0'); no('4 bits from 4', 2, 'has 4 bits a weight already', D+'/odd-again.df2', '--quant', 'Q4', '--out', D+'/y'); no('a .df2 without --quant', 2, '--quant Q4 makes', D+'/odd.df2'); no('--for with a .df2', 2, 'holds all that is needed', D+'/odd.df2', '--quant', 'Q4', '--for', M); no('to write 4 bits over a file', 2, 'is there already', D+'/odd.df2', '--quant', 'Q4')
z = open(D+'/odd.df2', 'rb').read(); open(D+'/cut.df2', 'wb').write(z[:-5]); shutil.copy(D+'/odd.books', D+'/cut.books'); no('a cut .df2', 2, 'not complete', D+'/cut.df2', '--quant', 'Q4'); k = File(D+'/odd.df2'); at = k.h[9]+65536*int(k.mat[3][2])+70; open(D+'/dam.df2', 'wb').write(z[:at]+bytes([z[at] ^ 21])+z[at+1:]); shutil.copy(D+'/odd.books', D+'/dam.books'); no('a damaged .df2', 2, 'is damaged', D+'/dam.df2', '--quant', 'Q4'); check('leaves nothing of it', not [x for x in os.listdir(D) if x.startswith(('cut-', 'dam-'))]); shutil.copy(D+'/odd.df2', D+'/lone.df2'); no('a .df2 without its books', 2, 'second file is missing', D+'/lone.df2', '--quant', 'Q4')
no('drafter options with a GGUF', 2, 'belong to a drafter', M, '--for', M, '--quant', 'Q4_0'); no('a wrong rank', 2, '512 or 1024', D+'/odd', '--for', M, '--rank', '700'); no('a rank above the width', 2, 'too small for a short', D+'/odd', '--for', M, '--rank', '1024', '--out', D+'/x')
bad_one('a first DFlash', 3, 'first generation', config={'architectures': ['DFlashDraftModel'], 'dflash_config': {'block_size': 8}}, drop=[x for x in odd.t if 'selector' in x or 'conv' in x]); bad_one('another kind of drafter', 3, 'LlamaForCausalLMEagle3', config={'architectures': ['LlamaForCausalLMEagle3']}, drop=[x for x in odd.t if 'selector' in x or 'conv' in x])
bad_one('an unknown part', 3, 'layers.0.self_attn.sinks', extra={'layers.0.self_attn.sinks': np.ones(3, np.float32)}); bad_one('a missing part', 3, 'layers.1.mlp.down_proj.weight', drop=['layers.1.mlp.down_proj.weight']); bad_one('another shape', 2, 'layers.1.mlp.down_proj.weight', extra={'layers.1.mlp.down_proj.weight': np.ones((W, 999), np.float32)})
bad_one('a config of another drafter', 2, 'do not belong together', config=odd.config(num_attention_heads=20)); bad_one('an unknown setting', 3, 'fancy_mode', config=odd.config(d_fancy_mode=3)); bad_one('unknown inner values', 3, 'the inner values', config=odd.config(aux_hidden_state='hc_max')); r = brew(odd.write(D+'/named', config=odd.config(d_aux_hidden_state='hc_mix')), '--for', M, '--dry-run'); check('takes a config that names the inner values', r[0] == 0, *r); bad_one('a softcap', 3, 'final_logit_softcapping', config=odd.config(final_logit_softcapping=30.0)); bad_one('another activation', 3, 'gelu', config=odd.config(hidden_act='gelu')); bad_one('mixed windows', 3, 'some of its layers', config=odd.config(layer_types=['sliding_attention', 'full_attention']))
bad_one('long convolutions', 3, 'over 3 tokens', config=odd.config(conv_kernel_size=3)); bad_one('no layers named', 2, 'target_layer_ids', config=odd.config(target_layer_ids=[])); bad_one('a mask outside', 2, 'out of range', config=odd.config(mask_token_id=V)); bad_one('other rotary positions', 3, 'yarn', config=odd.config(rope_parameters={'rope_type': 'yarn', 'rope_theta': 1e4})); bad_one('text for a number', 2, 'not a usable number', config=odd.config(block_size='eight'))
f = odd.write(D+'/noconf'); os.unlink(f+'/config.json'); json.dump({'architectures': ['Something']}, open(f+'/config.json', 'w')); no('a config of another model beside the file', 2, 'does not define this drafter', f+'/model.safetensors', '--for', M); os.unlink(f+'/config.json'); no('no config.json', 2, 'config.json is missing', f, '--for', M); no('the file alone', 2, 'config.json is missing', f+'/model.safetensors', '--for', M); r = brew(f+'/model.safetensors', '--for', M, '--config', D+'/odd/config.json', '--dry-run'); check('--config', r[0] == 0, *r)
main_model(D+'/w.gguf', width=704); no('a main model of another width', 2, 'width of 640', D+'/odd', '--for', D+'/w.gguf', '--out', D+'/y'); main_model(D+'/v.gguf', vocab=400); no('a main model with other tokens', 2, 'knows 330 tokens', D+'/odd', '--for', D+'/v.gguf', '--out', D+'/y')
f = Drafter(taps=(0, 9), seed=8).write(D+'/far'); no('a layer the main model lacks', 2, 'has only 4', f, '--for', M); check('leaves nothing after that', not os.path.exists(D+'/far.df2')); f = Drafter(taps=(0, 3), seed=8).write(D+'/end'); r = brew(f, '--for', M); check('refuses a layer llama.cpp does not give', r[0] == 3 and 'cannot give the inner values' in r[2] and 'gdb' not in r[2] and not os.path.exists(D+'/end.df2'), *r)
raw = open(D+'/odd/model.safetensors', 'rb').read(); hn, = struct.unpack_from('<Q', raw)
for i, (what, b) in enumerate((('a cut file', raw[:len(raw)//2]), ('a huge header', struct.pack('<Q', 1 << 62)+raw[8:]), ('no JSON', raw[:8]+b'{'*hn+raw[8+hn:]), ('an empty file', b''), ('offsets outside', raw[:8]+raw[8:8+hn].replace(b'"data_offsets": [0,', b'"data_offsets": [9,', 1)+raw[8+hn:]))): f = f'{D}/dam{i}'; os.makedirs(f); shutil.copy(D+'/odd/config.json', f); open(f+'/model.safetensors', 'wb').write(b); no(what, 2, 'hexed: ', f, '--for', M)
f = odd.write(D+'/out', 2); j = json.load(open(f+'/model.safetensors.index.json')); j['weight_map']['fc.weight'] = '../odd/model.safetensors'; json.dump(j, open(f+'/model.safetensors.index.json', 'w')); no('a list that leaves its folder', 2, 'outside its folder', f, '--for', M)
t = dict(odd.t); x = odd.t['fc.weight'].copy(); x[1, 1] = np.nan; f = odd.write(D+'/nan', extra={'fc.weight': x}); no('a weight that is no number', 1, 'not a number', f, '--for', M, '--threads', 2); check('leaves nothing after a bad weight', not [x for x in os.listdir(D) if x.startswith('nan.')])
f = Drafter(seed=9).write(D+'/halt'); p = subprocess.Popen([B+'/hexed', 'brew', f, '--for', M, '--threads', '1'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env={'HOME': D, 'PATH': '/usr/bin'}); time.sleep(2); p.send_signal(signal.SIGINT); check('stops when told', p.wait(10) == 130, p.returncode); check('and leaves nothing', not [x for x in os.listdir(D) if x.startswith('halt.')])
print(f'{done-bad} of {done} drafter checks pass, {time.time()-t0:.0f} s'); sys.exit(bad != 0)
