#!/usr/bin/env python3
"""Q2-3 MoE prefill token-loop verification suite (G-3-1..G-3-4, G-3-7).

Verbs:
  gen-acts      --out-dir D
  check-equiv   --tl-dir D1 --dec-dir D2 --tokens N --layers 0,1,2,3
  check-split   --full-dir D1 --split-dir D2 --tokens N --layers 0,1,2,3
  check-poison  --base-dir D1 --poison-dir D2 --tokens N --poison-idx J --layers 0,1,2,3
  check-oracle  --shard-list S --tl-acts F --tl-dir D --tokens N --layers 0,1,2,3
  report-timing --tl-dir D --tokens N --layers 0,1,2,3 --label L
"""
import argparse
import hashlib
import math
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sc3_q1c_oracle as qo  # noqa: E402
import sc3_q2_oracle as q2o  # noqa: E402


def splitmix64_f32_row(seed, dim=2048):
    x = seed & 0xFFFFFFFFFFFFFFFF
    out = np.empty(dim, dtype=np.float32)
    for i in range(dim):
        x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = x
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        z = z ^ (z >> 31)
        # map to [-0.5, 0.5]
        u = ((z >> 40) / float(1 << 24)) - 0.5
        out[i] = np.float32(u)
    return out


def cmd_gen_acts(args):
    os.makedirs(args.out_dir, exist_ok=True)
    # Build 256 deterministic rows: token 0 = exact zero-act, tokens 1..255 = splitmix64
    rows = [np.zeros(2048, dtype=np.float32)]
    for t in range(1, 256):
        rows.append(splitmix64_f32_row(0x517CC1B727220A95 ^ (t * 0x100000001B3)))
    arr256 = np.stack(rows, axis=0)
    for m in (8, 32, 256):
        p = os.path.join(args.out_dir, f"acts_m{m}.f32")
        arr256[:m].tofile(p)
        h = hashlib.sha256(open(p, "rb").read()).hexdigest()
        print(f"GEN_ACTS m={m} path={p} bytes={os.path.getsize(p)} sha256={h}")
    # Individual files for tokens 0..7 so moe-probe (decode op-6) can run exact same rows
    for t in range(8):
        p = os.path.join(args.out_dir, f"act_t{t}.f32")
        arr256[t].tofile(p)
    # Poison-token ubatch (m=8, perturb token 4 only)
    p8 = arr256[:8].copy()
    p8[4] = splitmix64_f32_row(0xDEADBEEFCAFEBABE)
    pp = os.path.join(args.out_dir, "acts_m8_poison4.f32")
    p8.tofile(pp)
    print(f"GEN_ACTS poison path={pp} bytes={os.path.getsize(pp)}")
    # NaN-at-token-3 ubatch (m=8, NaN injected into token 3 elem 17)
    n8 = arr256[:8].copy()
    n8[3, 17] = np.float32("nan")
    np_path = os.path.join(args.out_dir, "acts_m8_nan3.f32")
    n8.tofile(np_path)
    print(f"GEN_ACTS nan path={np_path} bytes={os.path.getsize(np_path)}")
    return 0


def cmd_check_equiv(args):
    layers = [int(x) for x in args.layers.split(",")]
    checked = 0
    for L in layers:
        for t in range(args.tokens):
            for sfx in ("moe_out.f32", "ids.u32", "weights.f32", "logits.f32"):
                p_tl = os.path.join(args.tl_dir, f"t{t}_l{L}.{sfx}")
                p_dc = os.path.join(args.dec_dir, f"a{t}_l{L}.{sfx}")
                b1 = open(p_tl, "rb").read()
                b2 = open(p_dc, "rb").read()
                if b1 != b2:
                    print(f"G31_EQUIV_FAIL layer={L} tok={t} sfx={sfx} len={len(b1)}/{len(b2)}")
                    return 1
            checked += 1
    print(f"G31_EQUIV_PASS cases={checked} byte_equal=1 (moe_out+ids+weights+logits)")
    return 0


def cmd_check_split(args):
    layers = [int(x) for x in args.layers.split(",")]
    checked = 0
    for L in layers:
        for t in range(args.tokens):
            for sfx in ("moe_out.f32", "ids.u32", "weights.f32", "logits.f32"):
                p1 = os.path.join(args.full_dir, f"t{t}_l{L}.{sfx}")
                p2 = os.path.join(args.split_dir, f"t{t}_l{L}.{sfx}")
                if open(p1, "rb").read() != open(p2, "rb").read():
                    print(f"G32_SPLIT_FAIL layer={L} tok={t} sfx={sfx}")
                    return 1
            checked += 1
    print(f"G32_SPLIT_PASS cases={checked} byte_equal=1")
    return 0


def cmd_check_poison(args):
    layers = [int(x) for x in args.layers.split(",")]
    clean_ok = 0
    poison_changed = 0
    for L in layers:
        for t in range(args.tokens):
            p1 = os.path.join(args.base_dir, f"t{t}_l{L}.moe_out.f32")
            p2 = os.path.join(args.poison_dir, f"t{t}_l{L}.moe_out.f32")
            eq = open(p1, "rb").read() == open(p2, "rb").read()
            if t == args.poison_idx:
                if eq:
                    print(f"G32_POISON_FAIL layer={L} tok={t} expected_diff_got_equal")
                    return 1
                poison_changed += 1
            else:
                if not eq:
                    print(f"G32_POISON_FAIL layer={L} tok={t} cross_token_contamination")
                    return 1
                clean_ok += 1
    print(f"G32_POISON_PASS clean_unchanged={clean_ok} poison_changed={poison_changed}")
    return 0


def fp64_route(logits_f64, k=8):
    mx = np.max(logits_f64)
    e = np.exp(logits_f64 - mx)
    probs = e / np.sum(e)
    # strict > so ties keep lower index
    rem = probs.copy()
    ids = []
    wgts = []
    for _ in range(k):
        best = int(np.argmax(rem))
        ids.append(best)
        wgts.append(float(rem[best]))
        rem[best] = -1.0
    sel_sum = sum(wgts)
    denom = max(sel_sum, 6.103515625e-5)
    wgts = [w / denom for w in wgts]
    return np.array(ids, dtype=np.uint32), np.array(wgts, dtype=np.float64), probs


def cmd_check_oracle(args):
    layers = [int(x) for x in args.layers.split(",")]
    acts = np.fromfile(args.tl_acts, dtype=np.float32).reshape(-1, 2048)
    bo = q2o.BlockOracle(args.shard_list)
    min_cos = 1.0
    max_rel = 0.0
    max_werr = 0.0
    max_wsum = 0.0
    tie_flips = 0
    cases = 0
    for L in layers:
        v_shexp = bo.vec1d(f"blk.{L}.ffn_gate_inp_shexp.weight")
        for t in range(args.tokens):
            x = acts[t].astype(np.float64)
            is_zero = bool(np.all(x == 0.0))
            logits_ref = bo.gemv(f"blk.{L}.ffn_gate_inp.weight", 0, 256, 2048, x)
            ids_ref, w_ref, probs_ref = fp64_route(logits_ref, 8)
            ids_dsp = np.fromfile(os.path.join(args.tl_dir, f"t{t}_l{L}.ids.u32"), dtype=np.uint32)
            w_dsp = np.fromfile(os.path.join(args.tl_dir, f"t{t}_l{L}.weights.f32"), dtype=np.float32).astype(np.float64)
            out_dsp = np.fromfile(os.path.join(args.tl_dir, f"t{t}_l{L}.moe_out.f32"), dtype=np.float32).astype(np.float64)
            if is_zero:
                if not np.array_equal(ids_dsp, np.arange(8, dtype=np.uint32)):
                    print(f"G33_ZERO_IDS_FAIL layer={L} tok={t} got={ids_dsp.tolist()}")
                    return 1
                if np.max(np.abs(w_dsp - 0.125)) > 1e-6:
                    print(f"G33_ZERO_W_FAIL layer={L} tok={t} got={w_dsp.tolist()}")
                    return 1
            else:
                if not np.array_equal(ids_dsp, ids_ref):
                    sp = np.sort(probs_ref)[::-1]
                    if sp[7] - sp[8] > 1e-6:
                        print(f"G33_IDS_FAIL layer={L} tok={t} dsp={ids_dsp.tolist()} ref={ids_ref.tolist()} gap={sp[7]-sp[8]:.3e}")
                        return 1
                    tie_flips += 1
                werr = float(np.max(np.abs(w_dsp - w_ref)))
                wsum = abs(float(np.sum(w_dsp)) - 1.0)
                max_werr = max(max_werr, werr)
                max_wsum = max(max_wsum, wsum)
                if werr >= 1e-5 or wsum >= 1e-6:
                    print(f"G33_W_FAIL layer={L} tok={t} werr={werr:.3e} wsum={wsum:.3e}")
                    return 1
            out_ref = np.zeros(2048, dtype=np.float64)
            for s_i in range(8):
                e = int(ids_ref[s_i])
                gv = bo.gemv_q(f"blk.{L}.ffn_gate_exps.weight", e, 512, 2048, x)
                uv = bo.gemv_q(f"blk.{L}.ffn_up_exps.weight", e, 512, 2048, x)
                hid = (gv * q2o._sigmoid64(gv)) * uv
                out_ref += w_ref[s_i] * bo.gemv_q(f"blk.{L}.ffn_down_exps.weight", e, 2048, 512, hid)
            sg = bo.gemv_q(f"blk.{L}.ffn_gate_shexp.weight", None, 512, 2048, x)
            su = bo.gemv_q(f"blk.{L}.ffn_up_shexp.weight", None, 512, 2048, x)
            sh = (sg * q2o._sigmoid64(sg)) * su
            sd = bo.gemv_q(f"blk.{L}.ffn_down_shexp.weight", None, 2048, 512, sh)
            dot = float(np.dot(v_shexp, x))
            g_sig = 1.0 / (1.0 + math.exp(-dot))
            out_ref += g_sig * sd
            if is_zero:
                if np.max(np.abs(out_dsp)) > 1e-6:
                    print(f"G34_ZERO_OUT_FAIL layer={L} tok={t} maxabs={np.max(np.abs(out_dsp)):.3e}")
                    return 1
            else:
                cos, rel = q2o._cosrel(out_ref, out_dsp)
                min_cos = min(min_cos, cos)
                max_rel = max(max_rel, rel)
                if cos < 0.9999 or rel >= 1e-2:
                    print(f"G34_OUT_FAIL layer={L} tok={t} cos={cos:.7f} rel={rel:.3e}")
                    return 1
            cases += 1
    print(f"G33_G34_ORACLE_PASS cases={cases} tie_flips={tie_flips} min_cos={min_cos:.7f} max_rel={max_rel:.3e} max_werr={max_werr:.3e} max_wsum={max_wsum:.3e}")
    return 0


def cmd_report_timing(args):
    layers = [int(x) for x in args.layers.split(",")]
    rt_all = []
    tt_all = []
    for L in layers:
        rt = np.fromfile(os.path.join(args.tl_dir, f"l{L}.rticks.u64"), dtype=np.uint64)
        tt = np.fromfile(os.path.join(args.tl_dir, f"l{L}.ticks.u64"), dtype=np.uint64)
        rt_all.append(rt[:args.tokens] / 19.2)       # us
        tt_all.append(tt[:args.tokens] / 19200.0)    # ms
    rt_us = np.concatenate(rt_all)
    tt_ms = np.concatenate(tt_all)
    r_med, r_max = float(np.median(rt_us)), float(np.max(rt_us))
    t_med, t_mean, t_tot = float(np.median(tt_ms)), float(np.mean(tt_ms)), float(np.sum(tt_ms))
    ok = (r_med <= 500.0 and r_max <= 500.0)
    print(f"G37_TIMING label={args.label} mode=token-loop_not_HMX M={args.tokens} layers={len(layers)} "
          f"router_med_us={r_med:.3f} router_max_us={r_max:.3f} router_gate={'PASS' if ok else 'FAIL'} "
          f"tok_med_ms={t_med:.3f} tok_mean_ms={t_mean:.3f} total_4L_ms={t_tot:.3f}")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("gen-acts"); p.add_argument("--out-dir", required=True)
    p = sub.add_parser("check-equiv")
    p.add_argument("--tl-dir", required=True); p.add_argument("--dec-dir", required=True)
    p.add_argument("--tokens", type=int, required=True); p.add_argument("--layers", default="0,1,2,3")
    p = sub.add_parser("check-split")
    p.add_argument("--full-dir", required=True); p.add_argument("--split-dir", required=True)
    p.add_argument("--tokens", type=int, required=True); p.add_argument("--layers", default="0,1,2,3")
    p = sub.add_parser("check-poison")
    p.add_argument("--base-dir", required=True); p.add_argument("--poison-dir", required=True)
    p.add_argument("--tokens", type=int, required=True); p.add_argument("--poison-idx", type=int, required=True)
    p.add_argument("--layers", default="0,1,2,3")
    p = sub.add_parser("check-oracle")
    p.add_argument("--shard-list", required=True); p.add_argument("--tl-acts", required=True)
    p.add_argument("--tl-dir", required=True); p.add_argument("--tokens", type=int, required=True)
    p.add_argument("--layers", default="0,1,2,3")
    p = sub.add_parser("report-timing")
    p.add_argument("--tl-dir", required=True); p.add_argument("--tokens", type=int, required=True)
    p.add_argument("--layers", default="0,1,2,3"); p.add_argument("--label", required=True)
    a = ap.parse_args()
    return {
        "gen-acts": cmd_gen_acts,
        "check-equiv": cmd_check_equiv,
        "check-split": cmd_check_split,
        "check-poison": cmd_check_poison,
        "check-oracle": cmd_check_oracle,
        "report-timing": cmd_report_timing,
    }[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
