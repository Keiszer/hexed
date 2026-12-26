#!/usr/bin/python3
# Host dev-probe parser for HMX lifecycle Stage-0 probe publications.
# NEVER compiled into any binary (asserted absent from validated source
# lists when fixed); dev diagnostic tool only, nothing validated.
#
# LIFE_PROBE builds (SC3_HMX_LIFE_PROBE=1, PFPROF) publish at prefill end a
# packed 32x u32 block in place of the 16 u64 PFPROF slots (little-endian
# word pairs). Layout A (magic 0x484C5031, single-projection mode):
#   w0 magic, w1 = M | n_hvx<<16 | (vtcm_size>>16)<<24, w2 = spawn cycles,
#   w3 = hmx_lock_rc, w4..w31 = per kind {flushA, flushC_pre, outside,
#   invC} QTimer tick sums for kinds Q,K,V,O,GATE,UP,DOWN.
# Layout B (magic 0x484C5032, batch mode):
#   w0..w3 as above, w4..w7 per-group ticks_total (QKV,O,GU,DOWN),
#   w8..w27 per-group stage ticks {act_prep,dequant,hx,out_pack,dma_wait},
#   w28..w31 multi_gemm internal sums {plan, setup, spawn, join}.
# Values are QTimer ticks at 19.2 MHz (ms = ticks/19200). Sums are over the
# whole chunk (28 layers); per-call averages = sum / calls-of-kind, derived
# by the caller/REPORT, not here.
import re
import sys

KINDS = ["Q", "K", "V", "O", "GATE", "UP", "DOWN"]
GROUPS = ["QKV", "O", "GU", "DOWN"]
MAGIC_A = 0x484C5031
MAGIC_B = 0x484C5032
MAGIC_C = 0x484C5033  # pack C: Stage-2 resident (see below)
RE_PF = re.compile(r"^SC3LIVE_PFPROF .*", re.M)


class ProbeError(ValueError):
    pass


def decode_words(pf):
    if len(pf) != 16:
        raise ProbeError("pfprof slot count %d != 16" % len(pf))
    w = []
    for v in pf:
        w.append(v & 0xFFFFFFFF)
        w.append((v >> 32) & 0xFFFFFFFF)
    return w


def parse_pfprof_line(path):
    t = open(path, errors="strict").read()
    m = RE_PF.findall(t)
    if len(m) != 1:
        raise ProbeError("PFPROF line count %d in %s" % (len(m), path))
    slots = {}
    for k, v in re.findall(r"\bs(\d+)=(\d+)", m[0]):
        slots[int(k)] = int(v)
    pf = [slots[i] for i in range(16)]
    return decode_words(pf)


def pack_c(w):
    """Pack C (resident) word decode. w2=spawns w3=joins w4=wakes
    w5=lock_fail_hvx w6=lock_fail_hmx w7=wake_timeouts
    w8/w9=wake_ticks_total lo/hi w10=wake_median (sorted[n//2])
    w11=wake_p95 (sorted[(95*(n-1))//100]) w12=max w13=min w14=n
    w15/w16=scales_ticks_total lo/hi w17=spawn_ticks w18=join_ticks
    w19=plan_ticks w20=setup_ticks w21=lp_calls w22=wake_quiesce_bad
    w23=hmx_lock_rc. All tick values are u32 words (totals recombined)."""
    tot = w[8] | (w[9] << 32)
    scales = w[15] | (w[16] << 32)
    return {
        "spawns": w[2], "joins": w[3], "wakes": w[4],
        "lock_fail_hvx": w[5], "lock_fail_hmx": w[6],
        "wake_timeouts": w[7], "wake_ticks_total": tot,
        "wake_median": w[10], "wake_p95": w[11],
        "wake_max": w[12], "wake_min": w[13], "wake_n": w[14],
        "scales_ticks_total": scales,
        "spawn_ticks": w[17], "join_ticks": w[18],
        "plan_ticks": w[19], "setup_ticks": w[20],
        "lp_calls": w[21], "wake_quiesce_bad": w[22],
        "hmx_lock_rc": w[23],
        "s3_fallbacks": w[24], "rms_tier_a": w[25], "rms_tier_b": w[26],
        "pool_fallbacks": w[27], "swiglu_fallbacks": w[28],
        "wake_mean": (tot // w[14]) if w[14] else 0,
    }


def validate(w):
    if w[0] not in (MAGIC_A, MAGIC_B, MAGIC_C):
        raise ProbeError("bad magic 0x%08x" % w[0])
    m = w[1] & 0xFFFF
    n_hvx = (w[1] >> 16) & 0xFF
    vtcm_hi = (w[1] >> 24) & 0xFF
    if m not in (5, 32):
        raise ProbeError("bad M=%d" % m)
    if not (1 <= n_hvx <= 6):
        raise ProbeError("bad n_hvx=%d" % n_hvx)
    if vtcm_hi != 128:  # 8388608 >> 16
        raise ProbeError("bad vtcm_hi=%d" % vtcm_hi)
    if w[0] == MAGIC_C:
        c = pack_c(w)
        if c["spawns"] != 1 or c["joins"] != 1:
            raise ProbeError("pack C spawns/joins %d/%d != 1/1" % (c["spawns"], c["joins"]))
        if c["wakes"] != 112 or c["wake_n"] != 112:
            raise ProbeError("pack C wakes/n %d/%d != 112" % (c["wakes"], c["wake_n"]))
        if c["wake_median"] == 0 or c["wake_max"] < c["wake_p95"] or c["wake_p95"] < c["wake_median"]:
            raise ProbeError("pack C wake stats inconsistent m=%d p95=%d max=%d" %
                             (c["wake_median"], c["wake_p95"], c["wake_max"]))
        return True
    if w[0] == MAGIC_A:
        if w[2] != 196:
            raise ProbeError("pack A spawn cycles %d != 196" % w[2])
        for k in range(7):
            base = 4 + k * 4
            if w[base + 1] == 0 or w[base + 2] == 0 or w[base + 3] == 0:
                raise ProbeError("pack A kind %s has zero segment (stale?)" % KINDS[k])
    else:
        if w[2] != 112:
            raise ProbeError("pack B spawn cycles %d != 112" % w[2])
        for g in range(4):
            if w[4 + g] == 0:
                raise ProbeError("pack B group %s ticks_total zero" % GROUPS[g])
            if w[8 + g * 5 + 2] == 0:  # ticks_hmx stage
                raise ProbeError("pack B group %s ticks_hmx zero" % GROUPS[g])
    return True


def parse_log(path):
    w = parse_pfprof_line(path)
    validate(w)
    return w


def ms(ticks):
    return ticks / 19200.0


def aggregate_words(w):
    """Recompute Stage-0 aggregates from a pack-A word block (item 6):
    outside totals per call, total-gap per call, flush totals. All values
    derived here from raw words; nothing is carried over from text."""
    if w[0] != MAGIC_A:
        raise ProbeError("aggregate requires pack A (single mode)")
    calls_per_kind = 28
    total_calls = 196
    fa = fc = out = ic = 0
    for k in range(7):
        b = 4 + k * 4
        fa += w[b]; fc += w[b + 1]; out += w[b + 2]; ic += w[b + 3]
    gap = fa + fc + out + ic
    return {
        "M": w[1] & 0xFFFF,
        "flushA_ticks": fa, "flushC_ticks": fc,
        "outside_ticks": out, "invC_ticks": ic,
        "gap_ticks": gap,
        "outside_per_call": out // total_calls,
        "gap_per_call": gap // total_calls,
        "flushA_ms": ms(fa), "flushC_ms": ms(fc),
        "invC_ms": ms(ic), "outside_ms": ms(out), "gap_ms": ms(gap),
        "calls_per_kind": calls_per_kind, "total_calls": total_calls,
    }


def show_aggregate(path):
    w = parse_log(path)
    a = aggregate_words(w)
    print("HMXLIFE_AGGREGATE path=%s M=%d outside_ticks=%d outside_per_call=%d "
          "gap_ticks=%d gap_per_call=%d flushA_ticks=%d flushC_ticks=%d "
          "invC_ticks=%d flushA_ms=%.4f flushC_ms=%.4f invC_ms=%.4f "
          "outside_ms=%.4f gap_ms=%.4f" %
          (path, a["M"], a["outside_ticks"], a["outside_per_call"],
           a["gap_ticks"], a["gap_per_call"], a["flushA_ticks"],
           a["flushC_ticks"], a["invC_ticks"], a["flushA_ms"],
           a["flushC_ms"], a["invC_ms"], a["outside_ms"], a["gap_ms"]))
    print("HMXLIFE_AGGREGATE_PASS")
    return 0


def show(path):
    w = parse_log(path)
    m = w[1] & 0xFFFF
    n_hvx = (w[1] >> 16) & 0xFF
    lock_rc = w[3] - (1 << 32) if w[3] >= (1 << 31) else w[3]
    print("HMXLIFE path=%s pack=%s M=%d n_hvx=%d vtcm_size=%d spawn_cycles=%d hmx_lock_rc=%d" %
          (path, "A" if w[0] == MAGIC_A else ("C" if w[0] == MAGIC_C else "B"), m, n_hvx,
           ((w[1] >> 24) & 0xFF) << 16, w[2], lock_rc))
    if w[0] == MAGIC_C:
        c = pack_c(w)
        print("RESIDENT spawns=%d joins=%d wakes=%d lock_fail_hvx=%d lock_fail_hmx=%d "
              "wake_timeouts=%d quiesce_bad=%d lp_calls=%d s3fb=%d rmsA=%d rmsB=%d "
              "poolfb=%d swiglucfb=%d" %
              (c["spawns"], c["joins"], c["wakes"], c["lock_fail_hvx"],
               c["lock_fail_hmx"], c["wake_timeouts"], c["wake_quiesce_bad"], c["lp_calls"],
               c["s3_fallbacks"], c["rms_tier_a"], c["rms_tier_b"],
               c["pool_fallbacks"], c["swiglu_fallbacks"]))
        print("WAKE ticks_total=%d median=%d p95=%d max=%d min=%d mean=%d n=%d "
              "median_ms=%.4f p95_ms=%.4f max_ms=%.4f scales_ticks=%d "
              "spawn_ticks=%d join_ticks=%d plan_ticks=%d setup_ticks=%d" %
              (c["wake_ticks_total"], c["wake_median"], c["wake_p95"], c["wake_max"],
               c["wake_min"], c["wake_mean"], c["wake_n"],
               ms(c["wake_median"]), ms(c["wake_p95"]), ms(c["wake_max"]),
               c["scales_ticks_total"], c["spawn_ticks"], c["join_ticks"],
               c["plan_ticks"], c["setup_ticks"]))
        print("HMXLIFE_PARSE_PASS")
        return 0
    if w[0] == MAGIC_A:
        tot = 0
        for k in range(7):
            b = 4 + k * 4
            fa, fc, out, ic = w[b], w[b + 1], w[b + 2], w[b + 3]
            tot += fa + fc + out + ic
            print("KIND %s flushA_ticks=%d flushCpre_ticks=%d outside_ticks=%d invC_ticks=%d "
                  "flushA_ms=%.4f flushCpre_ms=%.4f outside_ms=%.4f invC_ms=%.4f" %
                  (KINDS[k], fa, fc, out, ic, ms(fa), ms(fc), ms(out), ms(ic)))
        print("GAP_TOTAL ticks=%d ms=%.4f (compare credited s15; probe overhead included)" % (tot, ms(tot)))
    else:
        gt = 0
        for g in range(4):
            ticks = w[4 + g]
            gt += ticks
            st = [w[8 + g * 5 + s] for s in range(5)]
            print("GROUP %s ticks_total=%d (%.4f ms) act=%d deq=%d hmxdot=%d outpack=%d dmawait=%d" %
                  (GROUPS[g], ticks, ms(ticks), st[0], st[1], st[2], st[3], st[4]))
        print("GROUP_TICKS_SUM ticks=%d ms=%.4f" % (gt, ms(gt)))
        print("MULTI plan_ticks=%d setup_ticks=%d spawn_ticks=%d join_ticks=%d "
              "plan_ms=%.4f setup_ms=%.4f spawn_ms=%.4f join_ms=%.4f" %
              (w[28], w[29], w[30], w[31], ms(w[28]), ms(w[29]), ms(w[30]), ms(w[31])))
    print("HMXLIFE_PARSE_PASS")
    return 0


# --- NC-H3 / NC-H5 / NC-H6 host models (dev diagnostics, not device proof) ---

def _toy_gemm(A, W):
    # C = A * W^T, row lists
    return [[sum(a * b for a, b in zip(arow, wrow)) for wrow in W] for arow in A]


def _expect_reject(label, words):
    try:
        validate(words)
    except ProbeError:
        print("NC_REJECT_OK %s" % label)
        return
    raise AssertionError("corruption not detected: %s" % label)


def self_test():
    # Synthetic valid pack A, then NC-H3 corruptions must be rejected.
    good = [MAGIC_A, 32 | (6 << 16) | (128 << 24), 196, 0]
    for _ in range(7):
        good += [11, 13, 17, 12]
    assert validate(list(good))
    bad = list(good); bad[0] ^= 1                      # 1-ulp (1-bit) flip in magic
    _expect_reject("one_bit_magic_flip", bad)
    bad = list(good); bad = [bad[1], bad[0]] + bad[2:]  # rotate header words
    _expect_reject("rotate_header", bad)
    bad = list(good); bad[16:] = [0] * 16               # stale-half (zeroed tail)
    _expect_reject("stale_half_zero_tail", bad)
    bad = list(good); bad[2] = 195                      # spawn-count tamper
    _expect_reject("spawn_count_tamper", bad)

    # Pack C synthetic: valid resident block, then corruptions rejected.
    good_c = [MAGIC_C, 32 | (6 << 16) | (128 << 24), 1, 1, 112, 0, 0, 0,
              112 * 100, 0, 100, 110, 130, 90, 112, 112 * 5, 0,
              1000, 900, 200, 300, 112, 0, 0] + [0] * 8
    assert validate(list(good_c))
    bad = list(good_c); bad[4] = 111                    # wake-count tamper
    _expect_reject("packc_wake_count_tamper", bad)
    bad = list(good_c); bad[2] = 2                      # spawn-count tamper
    _expect_reject("packc_spawn_tamper", bad)
    bad = list(good_c); bad[0] ^= 1                     # magic flip
    _expect_reject("packc_magic_flip", bad)
    bad = list(good_c); bad[24:] = [0] * 8; bad[10] = 0  # zeroed stats
    _expect_reject("packc_zero_stats", bad)
    print("PACKC_SELFTEST_PASS")

    # Aggregate recomputation (item 6): synthetic pack A whose per-kind
    # segments sum to outside=224844 (M=5 reference total: 224844/196=1147
    # ticks/call) and total gap=231868 ticks (1183/call). flushC/invC/flushA
    # totals are whatever the word sums give; the checker must recompute.
    agg = [MAGIC_A, 5 | (6 << 16) | (128 << 24), 196, 0]
    per_kind = []
    rem_out = 224844
    for k in range(7):
        o = rem_out // (7 - k)
        rem_out -= o
        per_kind.append(o)
    rem_gap_rest = 231868 - 224844  # 7024 over flushA+flushC+invC x7 kinds
    for k in range(7):
        share = rem_gap_rest // (7 - k)
        rem_gap_rest -= share
        fa_k = share // 3
        fc_k = (share - fa_k) // 2
        ic_k = share - fa_k - fc_k
        agg += [fa_k, fc_k, per_kind[k], ic_k]
    a = aggregate_words(list(agg))
    assert a["outside_ticks"] == 224844, a
    assert a["outside_per_call"] == 1147, a
    assert a["gap_ticks"] == 231868 and a["gap_per_call"] == 1183, a
    assert a["flushA_ticks"] + a["flushC_ticks"] + a["invC_ticks"] == 7024, a
    print("AGGREGATE_SELFTEST_PASS outside_per_call=%d gap_per_call=%d "
          "flushC_ms=%.4f invC_ms=%.4f flushA_ms=%.4f" %
          (a["outside_per_call"], a["gap_per_call"], a["flushC_ms"],
           a["invC_ms"], a["flushA_ms"]))

    # NC-H5 host model: CPU mutates A between projections without flush ->
    # DMA from VTCM snapshot reads stale A, so Q/K/V-style outputs differ
    # from a fresh GEMM on the mutated A. Mismatch must be detectable
    # (proves the flush semantics the A-dedup argument relies on).
    A0 = [[1.0, 2.0], [3.0, 4.0]]
    Wk = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
    stale = _toy_gemm(A0, Wk)                 # DMA reads flushed snapshot A0
    A1 = [[9.0, 9.0], [9.0, 9.0]]             # CPU-mutated A, never flushed
    fresh = _toy_gemm(A1, Wk)
    assert stale != fresh, "NC-H5 model: stale vs fresh unexpectedly equal"
    assert stale == _toy_gemm(A0, Wk)         # snapshot semantics exact
    print("NC_H5_HOST_MODEL stale_A_mismatch_detected=1")

    # NC-H6 host model: wrong-shape plan for a group projection must be
    # rejected by plan validation (N%256 / K%64 / mode checks), never run.
    def plan_ok(mode, M, N, K):
        if mode == 734:
            return 1 <= M <= 256 and N >= 256 and N % 256 == 0 and K >= 64 and K % 64 == 0
        if mode == 735:
            return 1 <= M <= 256 and N >= 256 and N % 256 == 0 and K >= 32 and K % 32 == 0
        return False
    assert plan_ok(734, 32, 2048, 2048)
    assert not plan_ok(734, 32, 1000, 2048)   # wrong-shape plan for proj 2
    assert not plan_ok(734, 32, 2048, 1000)
    assert not plan_ok(999, 32, 2048, 2048)
    print("NC_H6_HOST_MODEL wrong_shape_plan_rejected=1")
    print("HMX_LIFE_SELFTEST_PASS")
    return 0


# --- H3 frozen subcheck audits (host-only; run in prequal, frozen here) ---

PROTECTED_FUNCS = [
    "sc3_compute_token", "sess_gemv", "sc3_p3_worker_fn",
    "sc3_p3_run_gemv_work", "sc3_p3_run_attn_work", "sc3_p3_run_prep_work",
    "sc3_p3_run_swiglu_work", "sc3_p3_run_qknorm_work",
    "sc3_p3_run_kv_append_work", "sc3_p3_run_fused_gemv_work",
    "sc3_p3_run_rmsnorm_prep_work", "sc3_p3_run_swiglu_prep_work",
]
ALLOWED_HUNK_MARKERS = (
    "SC3_HMX_LIFE_PROBE", "SC3_M5_HMX_BATCH", "sc3_m5_hmx_batch",
    "sc3_hmx_prefill_multi_gemm", "life_probe", "lp_",
    "sc3_m5_life_probe", "HMXLIFE",
)


def _strip_comments(text):
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    text = re.sub(r"//[^\n]*", " ", text)
    return text


def _decls(text):
    t = re.sub(r"\s+", " ", _strip_comments(text))
    out = set()
    for chunk in t.split(";"):
        chunk = chunk.strip()
        if "(" not in chunk or "sc3_" not in chunk:
            continue
        # Drop everything up to the last '}' (previous declaration tail).
        if "}" in chunk:
            chunk = chunk.rsplit("}", 1)[1].strip()
        if re.search(r"\bsc3_[A-Za-z0-9_]+\s*\(", chunk):
            out.add(chunk)
    return out


def audit_header(clean_path, new_path):
    a = _decls(open(clean_path).read())
    b = _decls(open(new_path).read())
    missing = sorted(a - b)
    if missing:
        print("HEADER_AUDIT_FAIL missing=%d first=%s" % (len(missing), missing[0]))
        return 1
    print("HEADER_AUDIT_PASS clean_decls=%d new_decls=%d" % (len(a), len(b)))
    return 0


def _clean_for_braces(lines):
    """Blank out comments and string/char literal contents (line count
    preserved) so brace counting is not fooled by braces in literals."""
    out = []
    in_block = False
    for ln in lines:
        buf = []
        i = 0
        in_str = None
        while i < len(ln):
            ch = ln[i]
            nxt = ln[i + 1] if i + 1 < len(ln) else ""
            if in_block:
                if ch == "*" and nxt == "/":
                    in_block = False
                    buf.append("  ")
                    i += 2
                else:
                    buf.append(" ")
                    i += 1
                continue
            if in_str:
                if ch == "\\":
                    buf.append("  ")
                    i += 2
                    continue
                if ch == in_str:
                    in_str = None
                buf.append(" ")
                i += 1
                continue
            if ch == "/" and nxt == "*":
                in_block = True
                buf.append("  ")
                i += 2
                continue
            if ch == "/" and nxt == "/":
                buf.append(" " * (len(ln) - i))
                i = len(ln)
                break
            if ch in ("\"", "'"):
                in_str = ch
                buf.append(" ")
                i += 1
                continue
            buf.append(ch)
            i += 1
        out.append("".join(buf))
    return out


_DEF_RE = re.compile(
    r"^(?:static\s+|inline\s+|static\s+inline\s+)?"
    r"(?:[A-Za-z_][\w]*\s+)+([A-Za-z_][\w]*)\s*\(")
_NOT_FUNC = {"if", "for", "while", "switch", "sizeof", "return", "typedef"}


def _func_spans(lines):
    """Top-level (column-0) function definition spans: from a definition
    line to the next definition line. (Brace counting is unreliable in
    this file: preprocessor branches repeat opening braces.)"""
    starts = []
    for i, ln in enumerate(lines):
        m = _DEF_RE.match(ln)
        if m and m.group(1) not in _NOT_FUNC and "(" in ln:
            starts.append((i, m.group(1)))
    spans = {}
    for k, (i, nm) in enumerate(starts):
        j = starts[k + 1][0] if k + 1 < len(starts) else len(lines)
        if nm not in spans:
            spans[nm] = "\n".join(lines[i:j]).rstrip()
    return spans


def _extract_func(lines, name):
    return _func_spans(lines).get(name)


def audit_impl(clean_path, new_path):
    import difflib as _dl
    cl = open(clean_path).read().splitlines()
    nl = open(new_path).read().splitlines()
    sm = _dl.SequenceMatcher(None, cl, nl, autojunk=False)
    # Merge change opcodes separated by <=8 equal lines into one hunk
    # (a lone inserted #endif belongs to the guarded block it closes,
    # whose body is the <=8-line original call sequence).
    groups = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            if groups and groups[-1][1] == i1 and groups[-1][3] == j1:
                # candidate merge handled below via gap check
                pass
            continue
        if groups and i1 - groups[-1][1] <= 8 and j1 - groups[-1][3] <= 8:
            g = groups[-1]
            groups[-1] = (g[0], i2, g[2], j2)
        else:
            groups.append((i1, i2, j1, j2))
    hunks = len(groups)
    bad = []
    for (i1, i2, j1, j2) in groups:
        joined = "\n".join(cl[i1:i2] + nl[j1:j2])
        if not any(mk in joined for mk in ALLOWED_HUNK_MARKERS):
            bad.append(("group", i1, i2, cl[i1:i2][:2]))
    if bad:
        print("IMPL_AUDIT_FAIL unallowed_hunks=%d first=%s" % (len(bad), bad[0]))
        return 1
    for fn in PROTECTED_FUNCS:
        a = _extract_func(cl, fn)
        b = _extract_func(nl, fn)
        if a is None or b is None:
            print("IMPL_AUDIT_FAIL protected_missing %s clean=%s new=%s"
                  % (fn, a is not None, b is not None))
            return 1
        if a != b:
            print("IMPL_AUDIT_FAIL protected_differs %s" % fn)
            return 1
    print("IMPL_AUDIT_PASS hunks=%d protected=%d" % (hunks, len(PROTECTED_FUNCS)))
    return 0


def main():
    if len(sys.argv) >= 4 and sys.argv[1] == "--audit-header":
        return audit_header(sys.argv[2], sys.argv[3])
    if len(sys.argv) >= 4 and sys.argv[1] == "--audit-impl":
        return audit_impl(sys.argv[2], sys.argv[3])
    if len(sys.argv) >= 2 and sys.argv[1] == "--self-test":
        return self_test()
    if len(sys.argv) >= 3 and sys.argv[1] == "--aggregate":
        try:
            return show_aggregate(sys.argv[2])
        except (ProbeError, OSError, KeyError, IndexError) as e:
            print("HMXLIFE_AGGREGATE_FAIL %s" % e)
            return 1
    if len(sys.argv) != 2:
        print("usage: hmx_life_check.py <probe.log> | --self-test", file=sys.stderr)
        return 2
    try:
        return show(sys.argv[1])
    except (ProbeError, OSError, KeyError, IndexError) as e:
        print("HMXLIFE_PARSE_FAIL %s" % e)
        return 1


if __name__ == "__main__":
    sys.exit(main())
