#!/usr/bin/env python3
"""SwiGLU dev host tools (NEW dev tree only; never compiled into DSP).

Stage 1: Oracle-S host model (line-for-line port of elem_hvx.c scalar
exp2/recip + production casts/association), FP16-bit comparator with
negative-control self-tests (NC1/NC2/NC6), and the FMA-vs-separate
simulation that rejects the separate-rounding vector sigmoid (L4).
Stage 2/3: parser/gates for the CHECK telemetry packed into the 128 B
PFPROF publish (SC3LIVE_PFPROF s0..s15 line; slot0 = magic). Fail-closed:
no line / wrong magic / any counter off gate => FAIL rc1.

Telemetry layout (must match sc3_pf_swiglu_publish_check in impl.c; rev4
non-overlapping s12 -- nc_mask is 10 bits now, widen/comp follow it):
 s0 magic 0x53574943484B3101
 s1 real_mismatch            s2 real_first_idx (2^64-1 if none)
 s3 real_checked             s4 synth_mismatch (finite)
 s5 synth_checked            s6 nonfinite_mismatch (class)
 s7 nonfinite_checked        s8 pack_mismatch
 s9 pack_checked             s10 tail_mismatch
 s11 tail_checked
 s12 nc_mask(bits0..9: NC1..NC9,NC-TG) | widen_mask<<10 | comp_mask<<14
     | selected_comp<<18 | comp_fb0<<26 | comp_fb1<<34 | comp_fb2<<42
     | comp_fb3<<50 | comp_proven<<58
 s13 nc1_obs | nc2_obs<<16 | nc7_obs<<32 | nc4_obs<<48 (16-bit fields)
 s14 widen_comp0_mismatch | synth_fallbacks<<32
 s15 real_fallbacks | canary_fail<<32 | table_built<<48

Exact healthy counts (audited against impl.c loops):
 synth_checked = 5 (table probe) + 63488*6 (exhaustive finite) + 1048576
               = 1429509
 nonfinite_checked = 2048*3 + 2048*4 = 14336
 pack_checked = 63488 (exact) + 190458 (midpoints) + 22 (boundary)
              + 262144 (random) = 516112, padded to a 64-batch = 516160
 tail_checked = 1+31+32+33+63+64+65+128+192 = 609
 synth_fallbacks = tail6 + NC8 + NC9 + NC-TG = 9 (comp search contributes
              0 when healthy and is never reset out of the accounting)
"""
import re
import struct
import sys

import numpy as np

MAGIC = 0x53574943484B3101
LOG2E = np.float32(1.4426950408889634)


def f32(x):
    return np.float32(x)


def _fma(a, b, c):
    # Single-rounding FMA modelled via float64 intermediate (rare double
    # rounding possible; device scalar code is the truth for bit gates).
    return np.float32(np.float64(a) * np.float64(b) + np.float64(c))


def exp2_scalar_fma(z):
    z = f32(z)
    if z > 126.0:
        z = f32(126.0)
    elif z < -126.0:
        z = f32(-126.0)
    n = int(z)  # trunc toward zero
    f = f32(z - f32(n))
    if f > 0.5:
        n += 1
        f = f32(f - f32(1.0))
    elif f < -0.5:
        n -= 1
        f = f32(f + f32(1.0))
    p = f32(1.5252734e-05)
    for c in (0.0001540353, 0.0013333558, 0.0096181286, 0.0555041097,
              0.2402265072, 0.6931471825, 1.0):
        p = _fma(p, f, f32(c))
    ebits = np.uint32((n + 127) << 23)
    return f32(p * np.array([ebits], dtype=np.uint32).view(np.float32)[0])


def recip_scalar_fma(d):
    d = f32(d)
    dbits = np.array([d], dtype=np.float32).view(np.uint32)[0]
    y = np.array([np.uint32(0x7EF311C3) - dbits], dtype=np.uint32).view(np.float32)[0]
    y = f32(y)
    for _ in range(3):
        t = _fma(f32(-1.0) * d, y, f32(2.0))
        y = f32(y * t)
    return y


def sigmoid_scalar_oracle(gv):
    gv = f32(gv)
    return recip_scalar_fma(f32(1.0 + exp2_scalar_fma(f32(-gv * LOG2E))))


def fp16_bits_of_f32(x):
    with np.errstate(over="ignore", invalid="ignore"):
        return int(np.array([f32(x)], dtype=np.float32).astype(np.float16).view(np.uint16)[0])


def f32_of_fp16_bits(b):
    return f32(np.array([np.uint16(b)], dtype=np.uint16).view(np.float16)[0].astype(np.float32))


def oracle_swiglu_bits(g_bits, u_bits):
    gv = f32_of_fp16_bits(g_bits)
    uv = f32_of_fp16_bits(u_bits)
    sig = sigmoid_scalar_oracle(gv)
    prod = f32(f32(gv * sig) * uv)
    return fp16_bits_of_f32(prod)


def fp16_class(b):
    e = (int(b) >> 10) & 31
    if e != 31:
        return 0
    return 2 if (int(b) & 1023) else 1


def ordered(b):
    b = int(b) & 0xFFFF
    return (~b & 0xFFFF) if (b & 0x8000) else (b | 0x8000)


def compare_bits(cand, oracle):
    cand = np.asarray(cand, dtype=np.uint16).ravel()
    oracle = np.asarray(oracle, dtype=np.uint16).ravel()
    if cand.shape != oracle.shape:
        raise ValueError("shape mismatch")
    mism = np.nonzero(cand != oracle)[0]
    out = {
        "n_mismatch": int(mism.size),
        "first_idx": int(mism[0]) if mism.size else -1,
        "last_idx": int(mism[-1]) if mism.size else -1,
        "max_ord_ulp": 0,
        "cand_nonfinite": int(sum(1 for b in cand if fp16_class(b))),
        "oracle_nonfinite": int(sum(1 for b in oracle if fp16_class(b))),
        "class_mismatch": int(sum(1 for a, b in zip(cand, oracle)
                                   if fp16_class(a) != fp16_class(b))),
    }
    for i in mism:
        out["max_ord_ulp"] = max(out["max_ord_ulp"],
                                 abs(ordered(cand[i]) - ordered(oracle[i])))
    return out


def _exp2_np(z, fma):
    z = np.clip(z.astype(np.float32), np.float32(-126.0), np.float32(126.0))
    n = np.trunc(z).astype(np.int32)
    f = (z - n.astype(np.float32)).astype(np.float32)
    hi = f > np.float32(0.5)
    lo = f < np.float32(-0.5)
    n = n + hi.astype(np.int32) - lo.astype(np.int32)
    f = np.where(hi, f - np.float32(1.0), f)
    f = np.where(lo, f + np.float32(1.0), f).astype(np.float32)
    p = np.full(z.shape, np.float32(1.5252734e-05), dtype=np.float32)
    for c in (0.0001540353, 0.0013333558, 0.0096181286, 0.0555041097,
              0.2402265072, 0.6931471825, 1.0):
        cc = np.float32(c)
        if fma:
            p = (p.astype(np.float64) * f.astype(np.float64)
                 + np.float64(cc)).astype(np.float32)
        else:
            p = (p * f + cc).astype(np.float32)
    ebits = ((n + 127).astype(np.uint32) << np.uint32(23))
    return (p * ebits.view(np.float32)).astype(np.float32)


def _recip_np(d, fma):
    dbits = d.view(np.uint32)
    y = (np.uint32(0x7EF311C3) - dbits).view(np.float32).astype(np.float32)
    two = np.float32(2.0)
    for _ in range(3):
        if fma:
            t = ((-d).astype(np.float64) * y.astype(np.float64)
                 + np.float64(two)).astype(np.float32)
        else:
            t = (two - d * y).astype(np.float32)
        y = (y * t).astype(np.float32)
    return y


def _sigmoid_np(g, fma):
    t = _exp2_np((g * LOG2E * np.float32(-1.0)).astype(np.float32), fma)
    return _recip_np((t + np.float32(1.0)).astype(np.float32), fma)


def cmd_fma_sim():
    finite = np.array([b for b in range(65536) if ((b >> 10) & 31) != 31],
                      dtype=np.uint16)
    assert finite.size == 63488
    g = finite.view(np.float16).astype(np.float32)
    s_fma = _sigmoid_np(g, True)
    s_sep = _sigmoid_np(g, False)
    fp32_diff = int(np.count_nonzero(s_fma.view(np.uint32) != s_sep.view(np.uint32)))
    rng = np.random.default_rng(12345)
    n = 2000000
    def rand_finite(count):
        out = np.empty(count, dtype=np.uint16)
        filled = 0
        while filled < count:
            cand = rng.integers(0, 65536, size=count - filled, dtype=np.uint32).astype(np.uint16)
            ok = ((cand >> 10) & 31) != 31
            take = int(np.count_nonzero(ok))
            out[filled:filled + take] = cand[ok]
            filled += take
        return out
    gb = rand_finite(n)
    ub = rand_finite(n)
    gv = gb.view(np.float16).astype(np.float32)
    uv = ub.view(np.float16).astype(np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        o_fma = ((gv * _sigmoid_np(gv, True)) * uv).astype(np.float32).astype(np.float16)
        o_sep = ((gv * _sigmoid_np(gv, False)) * uv).astype(np.float32).astype(np.float16)
    fp16_diff = int(np.count_nonzero(o_fma.view(np.uint16) != o_sep.view(np.uint16)))
    # Gate is diff>0 (existence), never an exact count: the R1 seed gave
    # 40, the research sim gave 54 -- both correctly reject L4 (rev13).
    print(f"FMA_SIM finite_gates=63488 fp32_sigmoid_diff={fp32_diff} "
          f"fp32_pct={100.0 * fp32_diff / 63488:.3f} random_pairs=2000000 "
          f"fp16_out_diff={fp16_diff}")
    ok = fp32_diff > 0 and fp16_diff > 0
    print("FMA_SIM_%s separate_rounding_differs_rejects_L4=%s"
          % ("PASS" if ok else "FAIL", "yes" if ok else "no"))
    return 0 if ok else 1


def cmd_self_test():
    fails = []
    def expect(name, cond):
        print(f"HOSTNC {name} ok={1 if cond else 0}")
        if not cond:
            fails.append(name)
    # Oracle sanity: pack(widen(x)) == x for all finite FP16; Oracle-S
    # against a direct numpy recomputation on a small asymmetric set.
    rt_bad = 0
    for b in range(65536):
        if ((b >> 10) & 31) == 31:
            continue
        if fp16_bits_of_f32(f32_of_fp16_bits(b)) != b:
            rt_bad += 1
    expect("roundtrip_finite_fp16", rt_bad == 0)
    n = 512
    rng = np.random.default_rng(7)
    gb = rng.integers(0, 65536, size=n).astype(np.uint16)
    ub = rng.integers(0, 65536, size=n).astype(np.uint16)
    keep = [i for i in range(n) if fp16_class(gb[i]) == 0 and fp16_class(ub[i]) == 0]
    gb, ub = gb[keep], ub[keep]
    oracle = np.array([oracle_swiglu_bits(int(g), int(u)) for g, u in zip(gb, ub)],
                      dtype=np.uint16)
    cand = oracle.copy()
    r = compare_bits(cand, oracle)
    expect("identity_zero", r["n_mismatch"] == 0 and r["first_idx"] == -1)
    # NC1: 1-ulp flip at middle and last.
    cand2 = oracle.copy()
    cand2[len(cand2) // 2] ^= 1
    r = compare_bits(cand2, oracle)
    expect("NC1_1ulp_mid", r["n_mismatch"] == 1 and r["first_idx"] == len(cand2) // 2)
    cand2 = oracle.copy()
    cand2[-1] ^= 1
    r = compare_bits(cand2, oracle)
    expect("NC1_1ulp_last", r["n_mismatch"] == 1 and r["first_idx"] == len(cand2) - 1)
    # NC2: 32-rotate must fail loudly.
    cand3 = np.roll(oracle, 32)
    r = compare_bits(cand3, oracle)
    expect("NC2_rotate32", r["n_mismatch"] >= 100)
    # NC6: stale second half (first-half bytes) must fail in 2nd half.
    cand4 = oracle.copy()
    half = len(cand4) // 2
    cand4[half:] = cand4[: len(cand4) - half]
    r = compare_bits(cand4, oracle)
    expect("NC6_stale_half", r["first_idx"] >= half and r["n_mismatch"] >= 16)
    # NC3 host analogue: 0xABAB poison dest must not pass vacuously.
    cand5 = np.full_like(oracle, 0xABAB)
    r = compare_bits(cand5, oracle)
    expect("NC3_poison", r["n_mismatch"] >= 100)
    # --- Telemetry fixtures (rev13): golden passes; every single-field
    # mutation below must FAIL independently (magic, counts, masks, NC
    # obs, canary/table/fallback, s12/s13 boundary fields, malformed). ---
    expect("telem_golden_p32", check_pf_array(golden_pf(32), 32)[0] == [])
    expect("telem_golden_p5", check_pf_array(golden_pf(5), 5)[0] == [])
    for sc in (1, 2, 3):
        expect(f"telem_golden_comp{sc}", check_pf_array(golden_pf(32, sc), 32)[0] == [])
    expect("telem_parse_roundtrip",
           parse_pfprof_text(pfprof_line(golden_pf(32))) == golden_pf(32))
    expect("telem_missing_line_fails", parse_pfprof_text("no pfprof here\n") is None)
    short = pfprof_line(golden_pf(32)).rsplit(" s15=", 1)[0]
    expect("telem_short_line_fails", parse_pfprof_text(short) is None)
    expect("telem_truncated_fails",
           check_pf_array(golden_pf(32)[:15], 32)[0] != [])
    def mut(idx, val, name):
        p = golden_pf(32); p[idx] = val
        expect(name, check_pf_array(p, 32)[0] != [])
    mut(0, MAGIC + 1, "telem_bad_magic")
    mut(1, 1, "telem_real_mismatch")
    mut(2, 0, "telem_real_first")
    mut(3, 28 * 32 * 6144 - 1, "telem_real_checked_low")
    mut(3, 28 * 32 * 6144 + 1, "telem_real_checked_high")
    mut(4, 1, "telem_synth_mismatch")
    mut(5, EXP_SYNTH_CHECKED - 1, "telem_synth_checked_low")
    mut(5, EXP_SYNTH_CHECKED + 128, "telem_synth_checked_high")
    mut(6, 1, "telem_nonfinite_mismatch")
    mut(7, EXP_NONFINITE_CHECKED - 128, "telem_nonfinite_checked")
    mut(8, 1, "telem_pack_mismatch")
    mut(9, EXP_PACK_PADDED - 64, "telem_pack_checked")
    mut(9, EXP_PACK_CHECKED, "telem_pack_unpadded_fails")
    mut(10, 1, "telem_tail_mismatch")
    mut(11, EXP_TAIL_CHECKED - 1, "telem_tail_checked")
    # s12 mask independence: each NC bit cleared individually must fail.
    for b in range(10):
        p = golden_pf(32); p[12] &= ~(1 << b)
        expect(f"telem_nc_bit{b}_clear_fails", check_pf_array(p, 32)[0] != [])
    # s12 widen/comp/selected independence + boundaries.
    p = golden_pf(32); p[12] &= ~(1 << 10)
    expect("telem_widen_sel_clear_fails", check_pf_array(p, 32)[0] != [])
    p = golden_pf(32); p[12] &= ~(1 << 14)
    expect("telem_comp_sel_clear_fails", check_pf_array(p, 32)[0] != [])
    p = golden_pf(32); p[12] = (p[12] & ~(0xFF << 18)) | (4 << 18)
    expect("telem_sel_comp4_fails", check_pf_array(p, 32)[0] != [])
    p = golden_pf(32); p[12] = (p[12] & ~(0xFF << 18)) | (255 << 18)
    expect("telem_sel_comp255_fails", check_pf_array(p, 32)[0] != [])
    for i in range(4):
        p = golden_pf(32); p[12] |= (1 << (26 + 8 * i))
        expect(f"telem_comp_fb{i}_nonzero_fails", check_pf_array(p, 32)[0] != [])
    p = golden_pf(32); p[12] &= ~(1 << 58)
    expect("telem_comp_proven0_fails", check_pf_array(p, 32)[0] != [])
    p = golden_pf(32); p[12] |= (1 << 59)
    expect("telem_s12_reserved_fails", check_pf_array(p, 32)[0] != [])
    p = golden_pf(32); p[12] |= (1 << 63)
    expect("telem_s12_reserved63_fails", check_pf_array(p, 32)[0] != [])
    # Old overlapping layout (widen<<8 with NC9 at bit8) must NOT pass:
    # widen bit for comp0 lands at bit8 = NC9, widen field reads 0.
    p = golden_pf(32)
    p[12] = 0x1FF | (1 << 8) | (1 << 16)
    expect("telem_old_overlap_layout_fails", check_pf_array(p, 32)[0] != [])
    # s13 boundaries: each obs field at/below/above its gate.
    def mut13(field, val, name, want_fail):
        p = golden_pf(32)
        p[13] = (p[13] & ~(0xFFFF << (16 * field))) | (val << (16 * field))
        got_fail = check_pf_array(p, 32)[0] != []
        expect(name, got_fail == want_fail)
    mut13(0, 0, "telem_nc1obs0_fails", True)
    mut13(0, 2, "telem_nc1obs2_fails", True)
    mut13(0, 1, "telem_nc1obs1_passes", False)
    mut13(1, 99, "telem_nc2obs99_fails", True)
    mut13(1, 100, "telem_nc2obs100_passes", False)
    mut13(2, 63, "telem_nc7obs63_fails", True)
    mut13(2, 64, "telem_nc7obs64_passes", False)
    mut13(2, 65, "telem_nc7obs65_fails", True)
    mut13(3, 95, "telem_nc4obs95_fails", True)
    mut13(3, 96, "telem_nc4obs96_passes", False)
    # s14/s15 fallback/canary/table independence.
    mut(14, (EXP_SYNTH_FB - 1) << 32, "telem_synth_fb_low_fails")
    mut(14, (EXP_SYNTH_FB + 1) << 32, "telem_synth_fb_high_fails")
    mut(15, 1 | (1 << 48), "telem_real_fb_fails")
    mut(15, (1 << 32) | (1 << 48), "telem_canary_fails")
    mut(15, 0, "telem_table_not_built_fails")
    mut(15, 1 << 49, "telem_table_bit1_only_fails")
    # Count audit constants themselves (exact, incl. pack padding).
    expect("count_audit_constants",
           EXP_SYNTH_CHECKED == 1429509 and EXP_NONFINITE_CHECKED == 14336
           and EXP_PACK_CHECKED == 516112 and EXP_PACK_PADDED == 516160
           and EXP_TAIL_CHECKED == 609 and EXP_SYNTH_FB == 9)
    print("HOST_ORACLE_SELFTEST_%s" % ("PASS" if not fails else "FAIL " + ",".join(fails)))
    return 0 if not fails else 1


PF_RE = re.compile(r"^SC3LIVE_PFPROF .*?s0=(\d+) s1=(\d+) s2=(\d+) s3=(\d+) s4=(\d+) "
                   r"s5=(\d+) s6=(\d+) s7=(\d+) s8=(\d+) s9=(\d+) s10=(\d+) "
                   r"s11=(\d+) s12=(\d+) s13=(\d+) s14=(\d+) s15=(\d+)\s*$", re.M)


EXP_SYNTH_CHECKED = 5 + 63488 * 6 + 1048576          # 1429509
EXP_NONFINITE_CHECKED = 2048 * 3 + 2048 * 4            # 14336
EXP_PACK_CHECKED = 63488 + 190458 + 22 + 262144        # 516112 -> padded 516160
EXP_PACK_PADDED = ((EXP_PACK_CHECKED + 63) // 64) * 64  # 516160
EXP_TAIL_CHECKED = 1 + 31 + 32 + 33 + 63 + 64 + 65 + 128 + 192  # 609
EXP_SYNTH_FB = 9                                       # tail6+NC8+NC9+NC-TG


def parse_pfprof_text(text):
    ms = PF_RE.findall(text)
    if not ms:
        return None
    return [int(x) for x in ms[-1]]


def parse_pfprof(path):
    return parse_pfprof_text(open(path, "r", errors="replace").read())


def check_pf_array(pf, m_prompt):
    """Pure gate evaluation on an s0..s15 array; returns (fails, details).
    Used identically by cmd_check_telemetry and the self-test fixtures
    (rev13: positive/negative fixtures for every field)."""
    fails = []
    det = []
    def expect(name, cond, detail=""):
        det.append((name, bool(cond), detail))
        if not cond:
            fails.append(name)
    if pf is None or len(pf) != 16:
        return ["missing_or_short_pfprof_line"], det
    expect("magic", pf[0] == MAGIC, f"s0={pf[0]:#x}")
    if pf[0] != MAGIC:
        return fails, det
    nc_mask = pf[12] & 0x3FF
    widen_mask = (pf[12] >> 10) & 0xF
    comp_mask = (pf[12] >> 14) & 0xF
    sel_comp = (pf[12] >> 18) & 0xFF
    comp_fb = [(pf[12] >> (26 + 8 * i)) & 0xFF for i in range(4)]
    comp_proven = (pf[12] >> 58) & 1
    s12_reserved = (pf[12] >> 59) & 0x1F
    nc1_obs = pf[13] & 0xFFFF
    nc2_obs = (pf[13] >> 16) & 0xFFFF
    nc7_obs = (pf[13] >> 32) & 0xFFFF
    nc4_obs = (pf[13] >> 48) & 0xFFFF
    widen0_mm = pf[14] & 0xFFFFFFFF
    synth_fb = (pf[14] >> 32) & 0xFFFFFFFF
    real_fb = pf[15] & 0xFFFFFFFF
    canary_fail = (pf[15] >> 32) & 0xFFFF
    table_built = (pf[15] >> 48) & 1
    expect("real_mismatch0", pf[1] == 0, f"value={pf[1]} first={pf[2]}")
    expect("real_first_none", pf[2] == (1 << 64) - 1)
    expect("real_checked", pf[3] == 28 * m_prompt * 6144, f"value={pf[3]}")
    expect("synth_finite0", pf[4] == 0, f"value={pf[4]}")
    expect("synth_checked", pf[5] == EXP_SYNTH_CHECKED, f"value={pf[5]} want={EXP_SYNTH_CHECKED}")
    expect("nonfinite_class0", pf[6] == 0, f"value={pf[6]}")
    expect("nonfinite_checked", pf[7] == EXP_NONFINITE_CHECKED, f"value={pf[7]}")
    expect("pack0", pf[8] == 0, f"value={pf[8]}")
    expect("pack_checked", pf[9] == EXP_PACK_PADDED, f"value={pf[9]} want={EXP_PACK_PADDED}")
    expect("tail0", pf[10] == 0, f"value={pf[10]}")
    expect("tail_checked", pf[11] == EXP_TAIL_CHECKED, f"value={pf[11]}")
    expect("nc_mask_1_9tg", nc_mask == 0x3FF, f"mask={nc_mask:#x}")
    expect("nc1_obs1", nc1_obs == 1, f"value={nc1_obs}")
    expect("nc2_obs", nc2_obs >= 100, f"value={nc2_obs}")
    expect("nc7_obs64", nc7_obs == 64, f"value={nc7_obs}")
    expect("nc4_obs", nc4_obs >= 96, f"value={nc4_obs}")
    expect("s12_reserved0", s12_reserved == 0, f"value={s12_reserved}")
    expect("comp_proven1", comp_proven == 1, f"value={comp_proven}")
    expect("comp_fb_all0", all(v == 0 for v in comp_fb), f"fb={comp_fb}")
    expect("widen_selected", sel_comp < 4 and ((widen_mask >> sel_comp) & 1) == 1,
           f"widen_mask={widen_mask:#x} comp={sel_comp}")
    expect("comp_selected", sel_comp < 4 and ((comp_mask >> sel_comp) & 1) == 1,
           f"comp_mask={comp_mask:#x} comp={sel_comp}")
    expect("synth_fallbacks9", synth_fb == EXP_SYNTH_FB, f"value={synth_fb} "
           f"(tail6+nc8+nc9+nc-tg; comp0_widen_mismatch={widen0_mm})")
    expect("real_fallback0", real_fb == 0, f"value={real_fb}")
    expect("canary0", canary_fail == 0, f"value={canary_fail}")
    expect("table_built", table_built == 1)
    return fails, det


def golden_pf(m_prompt=32, sel_comp=0):
    """Healthy telemetry array for fixtures (mirrors impl publish)."""
    pf = [0] * 16
    pf[0] = MAGIC
    pf[1] = 0
    pf[2] = (1 << 64) - 1
    pf[3] = 28 * m_prompt * 6144
    pf[4] = 0; pf[5] = EXP_SYNTH_CHECKED
    pf[6] = 0; pf[7] = EXP_NONFINITE_CHECKED
    pf[8] = 0; pf[9] = EXP_PACK_PADDED
    pf[10] = 0; pf[11] = EXP_TAIL_CHECKED
    pf[12] = (0x3FF | ((1 << sel_comp) << 10) | ((1 << sel_comp) << 14)
              | (sel_comp << 18) | (1 << 58))
    pf[13] = 1 | (120 << 16) | (64 << 32) | (110 << 48)
    pf[14] = (EXP_SYNTH_FB << 32)
    pf[15] = 1 << 48
    return pf


def pfprof_line(pf):
    return ("SC3LIVE_PFPROF " + " ".join(f"s{i}={v}" for i, v in enumerate(pf)))


def cmd_check_telemetry(path, m_prompt):
    pf = parse_pfprof(path)
    if pf is None:
        print("SWIGU_CHECK_FAIL reason=no_SC3LIVE_PFPROF_line (fail-closed)")
        return 1
    fails, det = check_pf_array(pf, m_prompt)
    for name, ok, detail in det:
        print(f"SWIGU_TELEM {name} ok={1 if ok else 0} {detail}")
    print("SWIGU_TELEMETRY " + " ".join(f"s{i}={v}" for i, v in enumerate(pf)))
    print("SWIGU_CHECK_%s" % ("PASS" if not fails else "FAIL " + ",".join(fails)))
    return 0 if not fails else 1


def cmd_slot8(path):
    pf = parse_pfprof(path)
    text = open(path, "r", errors="replace").read()
    m = re.search(r"SC3LIVE_PREFILL .*?dsp_ticks=(\d+)", text)
    if pf is None or not m:
        print("SLOT8_FAIL no pfprof/prefill line")
        return 1
    dsp = int(m.group(1))
    slot8_ms = pf[8] / 19200.0
    print(f"SLOT8 slot8_ticks={pf[8]} slot8_ms={slot8_ms:.3f} dsp_ticks={dsp} "
          f"dsp_ms={dsp / 19200.0:.3f} slot8_pct={100.0 * pf[8] / dsp:.2f}")
    return 0


def main(argv):
    if len(argv) >= 2 and argv[1] == "self-test":
        return cmd_self_test()
    if len(argv) >= 2 and argv[1] == "fma-sim":
        return cmd_fma_sim()
    if len(argv) >= 3 and argv[1] == "check-telemetry":
        m_prompt = 32
        if "--M" in argv:
            m_prompt = int(argv[argv.index("--M") + 1])
        return cmd_check_telemetry(argv[2], m_prompt)
    if len(argv) >= 3 and argv[1] == "slot8":
        return cmd_slot8(argv[2])
    print("usage: swigu_check.py self-test|fma-sim|check-telemetry LOG [--M N]|slot8 LOG")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
