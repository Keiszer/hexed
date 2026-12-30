#!/usr/bin/env python3
"""steps_test.py PROGRAM [REAL.gguf TEXT ...]: the list of steps (cli/model_steps.c, built with -DMS_MAIN) of made-up GGUF headers, without weights:
every family of ARCHITECTURES-PLAN.md, then planted faults, each of which must be refused with the right reason. LFM3's sizes are those of its real file, the others the plan's."""
import os, struct, subprocess, sys, tempfile
prog, real = sys.argv[1], sys.argv[2:]; bad = 0
S = lambda s: struct.pack('<Q', len(s)) + s.encode()
def val(v):
    if isinstance(v, bool): return 7, struct.pack('<?', v)
    if isinstance(v, int): return 4, struct.pack('<I', v)
    if isinstance(v, float): return 6, struct.pack('<f', v)
    if isinstance(v, str): return 8, S(v)
    t = val(v[0])[0]; return 9, struct.pack('<IQ', t, len(v)) + b''.join(val(x)[1] for x in v)
def write(path, kv, ts, no_arch=False):
    with open(path, 'wb') as f:
        f.write(b'GGUF' + struct.pack('<IQQ', 3, len(ts), len(kv)))
        for k, v in sorted(kv.items(), key=lambda x: x[0] != 'general.architecture'): t, b = val(v); f.write(S(k) + struct.pack('<I', t) + b)
        for n, d in ts.items(): f.write(S(n) + struct.pack('<I', len(d)) + struct.pack('<%dQ' % len(d), *d) + struct.pack('<IQ', 12, 0))
def model(arch, D, L, voc, **k): return {'general.architecture': arch, f'{arch}.block_count': L, f'{arch}.embedding_length': D, f'{arch}.attention.layer_norm_rms_epsilon': 1e-6, **{f'{arch}.' + a.replace('__', '.'): v for a, v in k.items()}}, {'token_embd.weight': [D, voc], 'output_norm.weight': [D]}
def attn(t, i, D, H, G, h, gate=0):
    p = f'blk.{i}.'; t[p + 'attn_q.weight'] = [D, H * h * (2 if gate == 1 else 1)]; t[p + 'attn_k.weight'] = t[p + 'attn_v.weight'] = [D, G * h]; t[p + 'attn_output.weight'] = [H * h, D]; t[p + 'attn_q_norm.weight'] = t[p + 'attn_k_norm.weight'] = [h]
    if gate == 2: t[p + 'attn_gate.weight'] = [D, H]
def dense(t, i, D, F): p = f'blk.{i}.ffn_'; t[p + 'gate.weight'] = t[p + 'up.weight'] = [D, F]; t[p + 'down.weight'] = [F, D]
def exps(t, i, D, F, N): p = f'blk.{i}.ffn_'; t[p + 'gate_inp.weight'] = [D, N]; t[p + 'gate_exps.weight'] = t[p + 'up_exps.weight'] = [D, F, N]; t[p + 'down_exps.weight'] = [F, D, N]
def conv(t, i, D, l): p = f'blk.{i}.shortconv.'; t[p + 'conv.weight'] = [l, D]; t[p + 'in_proj.weight'] = [D, 3 * D]; t[p + 'out_proj.weight'] = [D, D]
def norms(t, i, D, *names): t.update({f'blk.{i}.{n}.weight': [D] for n in names})
def gdn(t, i, D, K, V, h, l, split=False):
    p = f'blk.{i}.'
    if split: t[p + 'attn_qkv.weight'] = [D, (2 * K + V) * h]; t[p + 'attn_gate.weight'] = [D, V * h]; t[p + 'ssm_beta.weight'] = t[p + 'ssm_alpha.weight'] = [D, V]
    else: t[p + 'attn_qkv_gate.weight'] = [D, 2 * (K + V) * h]; t[p + 'ssm_beta_alpha.weight'] = [D, 2 * V]
    t[p + 'ssm_conv1d.weight'] = [l, (2 * K + V) * h]; t[p + 'ssm_dt.bias'] = t[p + 'ssm_a'] = [V]; t[p + 'ssm_norm.weight'] = [h]; t[p + 'ssm_out.weight'] = [V * h, D]
def lfm3():
    D, L = 2048, 24; at = {2: 0, 4: 1, 6: 0, 8: 1, 10: 0, 12: 1, 14: 0, 16: 1, 18: 0, 20: 1, 22: 0} # six full, five with a window
    kv, t = model('lfm3', D, L, 65536, feed_forward_length=7680, attention__head_count=16, attention__head_count_kv=[4 if i in at else 0 for i in range(L)], attention__key_length=128, attention__sliding_window=256,
                  attention__sliding_window_pattern=[at.get(i, 0) == 1 for i in range(L)], rope__freq_base=1e6, rope__freq_base_swa=1e4, rope__dimension_count=128, shortconv__l_cache=7); t['rope_freqs.weight'] = [64]
    for i in range(L): norms(t, i, D, 'attn_norm', 'post_attention_norm', 'ffn_norm', 'post_ffw_norm'); dense(t, i, D, 7680); attn(t, i, D, 16, 4, 128, 2) if i in at else conv(t, i, D, 7)
    return kv, t
def lfm2():
    kv, t = model('lfm2', 2048, 16, 65536, feed_forward_length=8192, attention__head_count=32, attention__head_count_kv=[8 if i % 3 == 2 else 0 for i in range(16)], rope__freq_base=1e6, shortconv__l_cache=3)
    for i in range(16): norms(t, i, 2048, 'attn_norm', 'ffn_norm'); dense(t, i, 2048, 8192); attn(t, i, 2048, 32, 8, 64) if i % 3 == 2 else conv(t, i, 2048, 3)
    return kv, t
def lfm2moe():
    kv, t = model('lfm2moe', 2048, 24, 65536, feed_forward_length=7168, attention__head_count=32, attention__head_count_kv=[8 if i % 4 == 2 else 0 for i in range(24)], rope__freq_base=1e6, shortconv__l_cache=3, expert_count=32, expert_used_count=4, expert_feed_forward_length=1792, expert_gating_func=2)
    for i in range(24):
        norms(t, i, 2048, 'attn_norm', 'ffn_norm'); attn(t, i, 2048, 32, 8, 64) if i % 4 == 2 else conv(t, i, 2048, 3)
        if i < 2: dense(t, i, 2048, 7168)
        else: exps(t, i, 2048, 1792, 32); t[f'blk.{i}.exp_probs_b.bias'] = [32]
    return kv, t
def qwen35(split=False):
    D = 5120; kv, t = model('qwen35', D, 65, 248320, nextn_predict_layers=1, feed_forward_length=17408, attention__head_count=24, attention__head_count_kv=4, attention__key_length=256, rope__freq_base=1e7, rope__dimension_count=64, ssm__conv_kernel=4, ssm__state_size=128, ssm__group_count=16, ssm__time_step_rank=48, ssm__inner_size=6144)
    for i in range(65): norms(t, i, D, 'attn_norm', 'post_attention_norm'); dense(t, i, D, 17408); attn(t, i, D, 24, 4, 256, 1) if i % 4 == 3 or i == 64 else gdn(t, i, D, 16, 48, 128, 4, split)
    t['output.weight'] = [D, 248320]; t['blk.64.nextn.eh_proj.weight'] = [2 * D, D]; return kv, t # the draft layer is not a step
def gemma4(moe=True):
    D = 2816; L = 30; kv, t = model('gemma4', D, L, 262144, feed_forward_length=2112, attention__head_count=8, attention__head_count_kv=[2 if i % 6 == 5 else 8 for i in range(L)], attention__key_length=512, attention__key_length_swa=256, attention__sliding_window=1024,
        attention__sliding_window_pattern=[i % 6 != 5 for i in range(L)], rope__freq_base=1e6, rope__freq_base_swa=1e4, rope__dimension_count=512, rope__dimension_count_swa=256, final_logit_softcapping=30.0, attention__shared_kv_layers=0, expert_count=128 if moe else 0, expert_used_count=8 if moe else 0, expert_feed_forward_length=704)
    for i in range(L):
        norms(t, i, D, 'attn_norm', 'post_attention_norm', 'ffn_norm', 'post_ffw_norm'); dense(t, i, D, 2112); f = i % 6 == 5; attn(t, i, D, 8, 2 if f else 8, 512 if f else 256); t[f'blk.{i}.layer_output_scale.weight'] = [1]; t['rope_freqs.weight'] = [256]
        if moe: norms(t, i, D, 'post_ffw_norm_1', 'pre_ffw_norm_2', 'post_ffw_norm_2'); exps(t, i, D, 704, 128); t[f'blk.{i}.ffn_gate_inp.scale'] = [D]
    return kv, t
def e2b(n=35, shared=20):
    D = 1536; kv, t = model('gemma4', D, n, 262144, feed_forward_length=[6144 if i < n - shared else 12288 for i in range(n)], attention__head_count=8, attention__head_count_kv=1, attention__key_length=512, attention__key_length_swa=256, attention__sliding_window=512,
        attention__sliding_window_pattern=[i % 5 != 4 for i in range(n)], rope__freq_base=1e6, rope__freq_base_swa=1e4, rope__dimension_count=512, rope__dimension_count_swa=256, final_logit_softcapping=30.0, attention__shared_kv_layers=shared, embedding_length_per_layer_input=256)
    t['rope_freqs.weight'] = [256]; t['per_layer_token_embd.weight'] = [256 * n, 262144]; t['per_layer_model_proj.weight'] = [D, 256 * n]; t['per_layer_proj_norm.weight'] = [256]
    for i in range(n):
        norms(t, i, D, 'attn_norm', 'post_attention_norm', 'ffn_norm', 'post_ffw_norm', 'post_norm'); dense(t, i, D, 6144 if i < n - shared else 12288); attn(t, i, D, 8, 1, 512 if i % 5 == 4 else 256); t[f'blk.{i}.layer_output_scale.weight'] = [1]
        t[f'blk.{i}.inp_gate.weight'] = [D, 256]; t[f'blk.{i}.proj.weight'] = [256, D]
    return kv, t
def nemo():
    # DeltaProduct, attention without positions, experts in fewer numbers, three streams mixed by fixed numbers; two layers of each kind of the real file's 40
    D, L, H, K, V = 3072, 8, 24, 128, 64; at, moe = {3, 7}, {2, 3, 4, 5}
    kv, t = model('nemochonk', D, L, 262144, feed_forward_length=[12288 if i < 2 else 0 for i in range(L)], attention__head_count=16, attention__head_count_kv=[int(i in at) for i in range(L)], attention__key_length=256, attention__value_length=256, attention__layer_norm_epsilon=1e-6, rope__freq_base=1e4,
        expert_count=384, expert_used_count=10, expert_shared_count=1, expert_feed_forward_length=[4096 if i in moe else 0 for i in range(L)], expert_weights_scale=3.16, expert_weights_norm=True, expert_gating_func=2, moe_latent_size=768, router_bias_space='score', hyper_connection__count=3,
        attention__indexer__head_count=4, attention__indexer__key_length=128, attention__indexer__top_k=2048, ssm__conv_kernel=4, ssm__group_count=H, ssm__state_size=K, ssm__time_step_rank=H, ssm__inner_size=H * V)
    t['output.weight'] = [D, 262144]; t['hc_head_read.weight'] = [3]
    def hc(p, w): t.update({f'{p}hc_{w}_read.weight': [3], f'{p}hc_{w}_write.weight': [3], f'{p}hc_{w}_mix.weight': [3, 3]})
    for i in range(L):
        p = f'blk.{i}.'; norms(t, i, D, 'attn_norm'); hc(p, 'attn'); w = lambda n, *d: t.update({p + n: list(d)})
        if i in at:
            w('attn_q.weight', D, 4096); w('attn_k.weight', D, 256); w('attn_v.weight', D, 256); w('attn_output.weight', 4096, D)
            w('indexer.attn_q_b.weight', D, 512); w('indexer.attn_k.weight', D, 128); w('indexer.proj.weight', D, 4); [w('indexer.' + n, d) for n, d in (('q_norm.weight', D), ('q_norm.bias', D), ('k_norm.weight', 128), ('k_norm.bias', 128))]
        else:
            w('attn_q.weight', D, H * K); w('attn_k.weight', D, 3 * H * K); w('attn_v.weight', D, 3 * H * V); w('attn_gate.weight', D, H * V); w('attn_output.weight', H * V, D); w('ssm_alpha.weight', D, H); w('ssm_beta.weight', D, 3 * H)
            w('ssm_conv1d.weight', 4, H * (K + 3 * (K + V))); w('ssm_a.weight', H); w('ssm_dt.bias', H); w('ssm_norm.weight', H * V)
        if i < 2 or i in moe: norms(t, i, D, 'ffn_norm'); hc(p, 'ffn')
        if i < 2: w('ffn_up.weight', D, 12288); w('ffn_down.weight', 12288, D)
        if i in moe:
            w('hc_moe_read.weight', 3); norms(t, i, D, 'ffn_pre_exp_norm'); w('ffn_gate_inp.weight', D, 384); w('exp_probs_b.bias', 384); w('ffn_latent_down.weight', D, 768); w('ffn_latent_up.weight', 768, D); w('ffn_routed_norm.weight', 768)
            w('ffn_up_exps.weight', 768, 4096, 384); w('ffn_down_exps.weight', 4096, 768, 384); w('ffn_up_shexp.weight', D, 4096); w('ffn_down_shexp.weight', 4096, D)
    return kv, t
def no_kv(k, t): [t.pop(f'blk.{i}.attn_{x}.weight') for i in range(15, 35) for x in ('k', 'v', 'k_norm')]; return k, t
T = tempfile.mkdtemp(dir=os.environ.get('TMPDIR'))
def run(p, rules=None): r = subprocess.run([prog] + (["--rules", rules] if rules is not None else []) + [p], capture_output=True, text=True, errors='replace'); return r.returncode, r.stdout + r.stderr
def check(name, rc, out, code, *texts):
    global bad; miss = [x for x in texts if x not in out]; ok = rc == code and not miss; bad += not ok; print('ok  ' if ok else 'FAIL', name, '' if ok else f'rc={rc} missing={miss}\n{out}')
def good(name, m, *texts): p = f'{T}/m.gguf'; write(p, *m); check(name, *run(p), 0, *texts)
def fault(name, m, change, text): kv, t = m; change(kv, t); p = f'{T}/m.gguf'; write(p, kv, t); check('refused: ' + name, *run(p), 3, 'cannot be listed', text)
good('LFM3', lfm3(), 'steps      48, width 2048, 1 residual stream, output from the embedding table\n', '13 x    convolution, reach 7, norm before, norm after\n', '6 x    attention 16 x 128, 4 for keys and values, its own frequencies, a gate a head, norm before, norm after\n', '5 x    attention 16 x 128, 4 for keys and values, window 256, a gate a head, norm before, norm after\n', '24 x    dense 7680, SiLU, norm before, norm after\n')
good('LFM2.5 dense', lfm2(), 'steps      32', '11 x    convolution, reach 3, norm before\n', '5 x    attention 32 x 64, 8 for keys and values, norm before\n', '16 x    dense 8192, SiLU, norm before\n')
good('LFM2.5 experts', lfm2moe(), 'steps      48', '2 x    dense 7168, SiLU, norm before\n', '22 x    experts 4 of 32, width 1792, SiLU, biased router, norm before\n')
for split in (False, True): good('Qwen3.8 27B' + ', inputs in parts' * split, qwen35(split), 'steps      128, width 5120, 1 residual stream, 8 bits for GDN attention\n', '48 x    GDN 48 value and 16 key heads of 128, reach 4, SiLU gate' + ', inputs in parts' * split + ', norm before\n', '16 x    attention 24 x 256, 4 for keys and values, 64 rotated, a gate a value, norm before\n', '64 x    dense 17408, SiLU, norm before\n')
good('Gemma 4 with experts', gemma4(), 'steps      120, width 2816', 'scores capped at 30, embeddings times 53.07', '25 x    attention 8 x 256, 8 for keys and values, window 1024, values normalized, norm before, norm after\n', '5 x    attention 8 x 512, 2 for keys and values, its own frequencies', '30 x    dense 2112, GELU, norm before, norm after, kept for the next\n', '30 x    experts 8 of 128, width 704, GELU, router with its own input, norm before, norm after, kept for the next\n', '30 x    sum, norm after, then a scale\n')
good('Gemma 4 dense', gemma4(False), 'steps      60', '30 x    dense 2112, GELU, norm before, norm after, then a scale\n')
# an architecture without a line in the table: rules from outside, settings nobody reads, attention without norms
def llama(**more):
    kv, t = model('llama', 2048, 4, 128256, feed_forward_length=8192, attention__head_count=32, attention__head_count_kv=8, attention__key_length=64, attention__value_length=64, rope__freq_base=5e5, rope__dimension_count=64, vocab_size=128256, **more); t['rope_freqs.weight'] = [32]
    for i in range(4): norms(t, i, 2048, 'attn_norm', 'ffn_norm'); dense(t, i, 2048, 8192); attn(t, i, 2048, 32, 8, 64); t.pop(f'blk.{i}.attn_q_norm.weight'); t.pop(f'blk.{i}.attn_k_norm.weight')
    return kv, t
def ruled(name, m, rules, code, *texts): p = f'{T}/m.gguf'; write(p, *m); check(name, *run(p, rules), code, *texts)
ruled('unknown, without rules', llama(), None, 3, 'architecture llama: its rules are not known here')
ruled('unknown, with rules', llama(), 'positions=pairs', 0, 'steps      8', '4 x    attention 32 x 64, 8 for keys and values, its own frequencies, no norms of queries and keys, positions in pairs, norm before\n')
ruled('unknown, the common rules', llama(), '', 0, 'no norms of queries and keys, norm before\n')
ruled('unknown, like gemma4 but SiLU', llama(), 'like=gemma4, activation=silu # as its paper says', 0, 'embeddings times 45.25', 'values normalized', '8192, SiLU')
ruled('rules win over the table', lfm2(), 'activation=gelu', 0, 'dense 8192, GELU')
ruled('refused: a setting nobody reads', llama(residual_scale=0.22), 'positions=pairs', 3, 'nothing here reads its setting residual_scale (1 such)')
ruled('a setting named as unused', llama(residual_scale=0.22), 'positions=pairs unused=residual_scale', 0, 'steps      8')
ruled('refused: the second of two such settings', llama(residual_scale=0.22, embedding_scale=8.0), 'unused=residual_scale', 3, 'embedding_scale (2 such)')
ruled('a factor of one', llama(residual_scale=1.0), '', 0, 'steps      8')
for r, text in (('positions=sideways', 'no such rule'), ('positions', 'NAME=VALUE'), ('scores=2', 'a factor up to 1'), ('like=nemotron', 'not known here'), ('positions=pairs like=lfm3', 'must be the first')): ruled('refused rule: ' + r, llama(), r, 4, text)
def one_norm(m): m[1]['blk.2.attn_q_norm.weight'] = [64]; return m
ruled('refused: one norm of two', one_norm(llama()), '', 3, 'layer 2 has no attn_k_norm.weight')
def values(m): m[0]['llama.attention.value_length'] = 32; return m
ruled('refused: values of another size', values(llama()), '', 3, 'values of 32 beside keys of 64')
b = 'blk.4.'
fault('unknown architecture', lfm3(), lambda k, t: [k.update({x.replace('lfm3.', 'nemotron.'): k.pop(x)}) for x in list(k) if x.startswith('lfm3.')] + [k.update({'general.architecture': 'nemotron'})], 'architecture nemotron: its rules are not known here')
fault('a tensor missing', lfm3(), lambda k, t: t.pop(b + 'attn_k.weight'), 'layer 4 has no attn_k.weight')
fault('a norm missing', lfm3(), lambda k, t: t.pop(b + 'attn_norm.weight'), 'layer 4 has no attn_norm.weight')
fault('both norms of the dense part missing', lfm2(), lambda k, t: t.pop(b + 'ffn_norm.weight'), 'layer 4 has no ffn_norm.weight')
fault('an unknown tensor', lfm3(), lambda k, t: t.update({b + 'attn_norm.bias': [2048]}), 'not known here, such as blk.4.attn_norm.bias')
fault('a tensor without use', lfm2(), lambda k, t: t.update({b + 'layer_output_scale.weight': [1], b + 'pre_ffw_norm_2.weight': [2048]}), 'layer 4: nothing here uses its pre_ffw_norm_2.weight')
fault('a gate of the wrong size', lfm3(), lambda k, t: t.update({b + 'attn_gate.weight': [2048, 8]}), 'layer 4: attn_gate.weight is 2048 x 8 x 1, its settings ask for 2048 x 16 x 1')
fault('wrong width', lfm3(), lambda k, t: k.update({'lfm3.embedding_length': 2560}), 'its settings ask for')
fault('wrong heads', lfm3(), lambda k, t: k.update({'lfm3.attention.head_count': 8}), 'layer 2: ')
fault('heads that cannot share', lfm3(), lambda k, t: k.update({'lfm3.attention.head_count_kv': 3}), '16 heads cannot share 3')
fault('no key/value heads', lfm3(), lambda k, t: k.update({'lfm3.attention.head_count_kv': [0] * 24}), 'layer 2: attention without a number of heads')
fault('an array too short', lfm3(), lambda k, t: k.update({'lfm3.attention.head_count_kv': [4] * 10}), 'layer 10: attention without a number of heads')
fault('a window without a size', lfm3(), lambda k, t: k.pop('lfm3.attention.sliding_window'), 'layer 4 has a window, but its size is missing')
fault('a convolution of another length', lfm3(), lambda k, t: k.update({'lfm3.shortconv.l_cache': 4}), 'shortconv.conv.weight is 7 x 2048')
fault('no length of the convolution', lfm3(), lambda k, t: k.pop('lfm3.shortconv.l_cache'), 'how long its convolutions are')
fault('two mixers in a layer', lfm3(), lambda k, t: conv(t, 4, 2048, 7), 'layer 4 has more than one')
fault('no mixer', lfm3(), lambda k, t: [t.pop(b + 'attn_' + x + '.weight') for x in ('q', 'k', 'v', 'output', 'gate', 'q_norm', 'k_norm')], 'layer 4 has neither attention nor')
fault('no dense part', lfm3(), lambda k, t: [t.pop(b + 'ffn_' + x + '.weight') for x in ('gate', 'up', 'down')], 'neither a dense part nor experts')
fault('rotation wider than a head', lfm3(), lambda k, t: k.update({'lfm3.rope.dimension_count_swa': 130}), '130 rotated values')
fault('a table of frequencies of another length', lfm3(), lambda k, t: t.update({'rope_freqs.weight': [32]}), 'rope_freqs.weight has 32 values')
fault('an unknown tensor outside the layers', lfm3(), lambda k, t: t.update({'rope_scale.weight': [64]}), 'not known here, such as rope_scale.weight')
fault('no epsilon', lfm3(), lambda k, t: k.pop('lfm3.attention.layer_norm_rms_epsilon'), 'epsilon')
fault('more experts used than there are', lfm2moe(), lambda k, t: k.update({'lfm2moe.expert_used_count': 33}), 'cannot be')
fault('an expert count that does not match', lfm2moe(), lambda k, t: k.update({'lfm2moe.expert_count': 64}), 'layer 2: ffn_gate_inp.weight is 2048 x 32')
fault('unknown gating', lfm2moe(), lambda k, t: k.update({'lfm2moe.expert_gating_func': 3}), 'not known here (3)')
fault('GDN heads', qwen35(), lambda k, t: k.update({'qwen35.ssm.time_step_rank': 32}), 'layer 0: attn_qkv_gate.weight')
fault('a GDN tensor', qwen35(), lambda k, t: t.pop('blk.8.ssm_dt.bias'), 'layer 8 has no ssm_dt.bias')
fault('the experts\' own norm', gemma4(), lambda k, t: t.pop(b + 'pre_ffw_norm_2.weight'), 'layer 4 has no pre_ffw_norm_2.weight')
E2B = ('steps      106, width 1536', '1 x    inputs of all layers, 256 numbers each\n', '16 x    attention 8 x 256, 1 for keys and values, window 512, keys and values of layer 13,', '4 x    attention 8 x 512, 1 for keys and values, its own frequencies, keys and values of layer 14,', '35 x    input of the layer, 256 numbers, GELU, norm after, then a scale\n', '20 x    dense 12288, GELU, norm before, norm after\n')
good('Gemma 4 with inputs a layer and shared caches', e2b(), *E2B); good('the same without the unused keys and values', no_kv(*e2b()), *E2B)
fault('a cache missing before the shared ones', e2b(), lambda k, t: t.pop('blk.14.attn_k.weight'), 'layer 14 has no attn_k.weight')
fault('all layers share', e2b(), lambda k, t: k.update({'gemma4.attention.shared_kv_layers': 35}), 'use the keys and values of others')
fault('no layer of its kind before', e2b(), lambda k, t: k.update({'gemma4.attention.shared_kv_layers': 32}), 'layer 4 reads the keys and values of another layer, but none before')
fault('other heads than the source', e2b(), lambda k, t: k.update({'gemma4.attention.head_count_kv': [1] * 20 + [2] + [1] * 14}), 'layer 20 cannot read the keys and values of layer 13')
fault('no table of inputs', e2b(), lambda k, t: t.pop('per_layer_token_embd.weight'), 'the inputs of its layers')
fault('a matrix of inputs for fewer layers', e2b(), lambda k, t: t.update({'per_layer_model_proj.weight': [1536, 256 * 34]}), 'the inputs of its layers')
fault('no norm of the inputs', e2b(), lambda k, t: t.pop('per_layer_proj_norm.weight'), 'the inputs of its layers')
fault('a layer without its input gate', e2b(), lambda k, t: t.pop('blk.7.inp_gate.weight'), 'layer 7 has no inp_gate.weight')
fault('input gates, but no size said', e2b(), lambda k, t: k.pop('gemma4.embedding_length_per_layer_input'), 'nothing here uses its')
fault('a size beyond 32 bits', lfm3(), lambda k, t: t.update({b + 'attn_k.weight': [2048 + 2 ** 32, 512]}), 'layer 4: attn_k.weight')
M = ', streams by fixed numbers, norm before\n'
good('NemoChonk', nemo(), 'steps      14, width 3072, 3 residual streams\n', '6 x    GDN 24 value and 24 key heads of 128, reach 4, SiLU gate, inputs in parts, 3 updates a token, values of 64, gate before the norm' + M, '2 x    dense 12288, squared ReLU, no gate' + M,
     '2 x    attention 16 x 256, 1 for keys and values, no positions, indexer of 4 weighted heads beyond 2048 positions, no norms of queries and keys' + M, '4 x    experts 10 of 384, width 4096, squared ReLU, in 768 numbers, no gate, chosen before the mixer, weights times 3.16, a shared one of 4096, biased router' + M)
N = 'nemochonk.'
fault('no mix of the streams', nemo(), lambda k, t: t.pop('blk.0.hc_attn_mix.weight'), 'layer 0 has no hc_attn_mix.weight')
fault('streams that never become one', nemo(), lambda k, t: t.pop('hc_head_read.weight'), 'how its streams become one')
fault('a head that reads fewer streams', nemo(), lambda k, t: t.update({'hc_head_read.weight': [2]}), 'reads 2 of its 3 streams')
fault('keys for two and a half updates', nemo(), lambda k, t: t.update({'blk.0.attn_k.weight': [3072, 7680]}), 'layer 0: attn_k.weight is 3072 x 7680')
fault('values for fewer updates than keys', nemo(), lambda k, t: t.update({'blk.0.attn_v.weight': [3072, 3072]}), 'layer 0: attn_v.weight is 3072 x 3072')
fault('no gate of a GDN layer', nemo(), lambda k, t: t.pop('blk.4.attn_gate.weight'), 'layer 4 has no attn_gate.weight')
fault('values wider than keys', nemo(), lambda k, t: k.update({N + 'ssm.inner_size': 6144}), 'values of 256 beside keys of 128')
fault('a decay above 1', nemo(), lambda k, t: k.update({N + 'ssm.decay_min': 0.5}), 'a decay above 1')
fault('a bias on what is not known', nemo(), lambda k, t: k.update({N + 'router_bias_space': 'logit'}), "the router's bias")
fault('two shared experts', nemo(), lambda k, t: k.update({N + 'expert_shared_count': 2}), '2 shared experts')
fault('experts of another width', nemo(), lambda k, t: k.update({N + 'moe_latent_size': 1024}), 'layer 2: ffn_latent_down.weight is 3072 x 768')
fault('experts, but their width is 0', nemo(), lambda k, t: k.update({N + 'expert_feed_forward_length': [4096 if i in (2, 3) else 0 for i in range(8)]}), 'layer 4 has experts, but it says their width is 0')
fault('a part missing that the file announces', nemo(), lambda k, t: [t.pop(x) for x in list(t) if x.startswith('blk.5.ffn_') or x.startswith('blk.5.hc_ffn') or x in ('blk.5.exp_probs_b.bias', 'blk.5.hc_moe_read.weight')], 'layer 5 has no ffn_norm.weight')
fault('a norm where nothing follows', nemo(), lambda k, t: t.update({'blk.6.ffn_pre_exp_norm.weight': [3072]}), 'layer 6: nothing here uses its ffn_pre_exp_norm.weight')
fault('no sizes of the indexer', nemo(), lambda k, t: k.pop(N + 'attention.indexer.top_k'), 'sizes of its indexer')
fault('no bias of the indexer', nemo(), lambda k, t: t.pop('blk.3.indexer.k_norm.bias'), 'layer 3 has no indexer.k_norm.bias')
fault('GDN in two forms at once', nemo(), lambda k, t: t.update({'blk.0.attn_qkv.weight': [3072, 9984]}), 'layer 0 has more than one')
ruled('refused: settings of latent experts in another model', llama(expert_weights_scale=3.16), '', 3, 'nothing here reads its setting expert_weights_scale')
fault('weights of experts that nothing scales', lfm2moe(), lambda k, t: k.update({'lfm2moe.expert_weights_scale': 2.5}), 'the weights of its experts times 2.5')
# settings and tensors spread over two files, whichever is named first
kv, t = lfm3(); n = list(t); a, c = {x: t[x] for x in n[:100]}, {x: t[x] for x in n[100:]}; s = {'split.count': 2, 'split.tensors.count': len(t)}
write(f'{T}/s-00001-of-00002.gguf', {**kv, **s}, a); write(f'{T}/s-00002-of-00002.gguf', s, c); one = run(f'{T}/s-00001-of-00002.gguf'); check('two files', *one, 0, 'steps      48'); two = run(f'{T}/s-00002-of-00002.gguf'); check('the second one named', *two, 0, one[1])
os.unlink(f'{T}/s-00002-of-00002.gguf'); check('refused: a file missing', *run(f'{T}/s-00001-of-00002.gguf'), 3, 'a part of the model is missing: s-00002-of-00002.gguf')
for f, text in zip(real[::2], real[1::2]): check(os.path.basename(f), *run(f), 0, *text.split('|'))
for f in os.listdir(T): os.unlink(f'{T}/{f}')
os.rmdir(T); print('STEPS', 'FAIL' if bad else 'PASS'); sys.exit(bad != 0)
