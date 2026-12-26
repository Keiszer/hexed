#!/usr/bin/python3
"""A1-1 r3 live-gen log analyzer.

Fixed rules (the a1-profile design note):
  OLS slope over ALL generated-token points pos=n_prompt..1023 (spikes and
  the first-decode point included, no exclusions). Windows are the s9.2
  bins. SUMMARY ids are compared byte-exact (timing floats excluded).
PFPROF reconciliation: stage_sum = slots 0..11; residual% =
(dsp_ticks-stage_sum)/dsp_ticks must be <=5% and >=-0.1%; slot14 <=
slots(2+4+7+9); slots12+13 <= slot3; slot15 == (2+4+7+9)-14.
PF overhead: PFPROF dsp_ms vs same-config unprof a1 dsp_ms: >5% STOP,
3-5% flag.  a1/a2 spread >10% triggers ONLY the predeclared matching a3
tiebreak (median of 3). Fixed/marginal per stage: (pf32-pf5)/27 and
pf5-5*marginal (derived, labelled).

Commands: ols LOG...; check LOG [--require-wall] [--require-pfprof]
[--prompt CSV]; compare LOGA LOGB; pfprof LOG; deviation CAND CRED;
overhead PFPROF UNPROF; need-a3 R01=PATH ...; report RID=PATH ...;
self-test.
Exit codes: 0 pass, 1 gate failure, 2 usage/IO error.
"""
import re
import sys
import os
import io
import contextlib
import tempfile

RE_VALIDATE = re.compile(r"^SC3SESSVALIDATE pass=(\d) field=(\S+) enforce=(\d)")
RE_EMB = re.compile(r"^SC3LIVE_EMB_CHECK tok=(\d+) maxabs=(\S+) pass=(\d)")
RE_PREFILL = re.compile(
    r"^SC3LIVE_PREFILL pos0=(\d+) M=(\d+) out_tok=(\d+) scan=(\d+) ok=(\d) "
    r"dsp_ticks=(\d+) ms=([0-9.]+) prefill_tok_s=([0-9.]+)")
RE_WALL = re.compile(
    r"^SC3LIVE_PREFILL_WALL pos0=(\d+) M=(\d+) host_embed_ms=([0-9.]+) "
    r"packet_ms=([0-9.]+) host_scan_ms=([0-9.]+) chunk_wall_ms=([0-9.]+) "
    r"dsp_ms=([0-9.]+)")
RE_PFPROF = re.compile(r"^SC3LIVE_PFPROF pos0=(\d+) M=(\d+) (.+)$")
RE_TOK = re.compile(
    r"^SC3LIVE_TOK pos=(\d+) phase=(\S+) in_tok=(\d+) out_tok=(\d+) scan=(\d+) "
    r"ok=(\d) dsp_ticks=(\d+) ms=([0-9.]+)$")
RE_SUMMARY = re.compile(
    r"^SC3LIVE_SUMMARY n_prompt=(\d+) n_gen=(\d+) prompt_ms=([0-9.]+) "
    r"gen_mean_ms=([0-9.]+) gen_tok_s=([0-9.]+) ids=(.*)$")
RE_STATS = re.compile(r"^SC3SESSSTATS (.+)$")
RE_RESULT = re.compile(r"^SC3SESSRESULT arm=(\S+) verdict=(\S+)")
RE_TEARDOWN = re.compile(
    r"^SC3SESSTD step=session_stop .*stop_rc=(\d+) close_rc=(\d+) join_rc=(\d+)")
RE_HOSTNEG = re.compile(r"^SC3SESSHOSTNEG id=(\S+) pass=(\d) field=(\S+)")
RE_HOSTNEGSUM = re.compile(r"^SC3SESSHOSTNEGSUMMARY pass=(\d+) fail=(\d+) verdict=(\S+)")
RE_KV = re.compile(r"(\w+)=([0-9]+)")

WINDOWS = [(0, 31), (32, 63), (64, 127), (128, 255),
           (256, 511), (512, 767), (768, 1023)]
PF_NAMES = ["entry", "attn_rmsnorm", "hmx_qkv_life", "stage3_total",
            "hmx_o_life", "attn_resid", "ffn_rmsnorm", "hmx_gu_life",
            "swiglu", "hmx_down_life", "ffn_resid", "final_block",
            "stage3_attn", "stage3_rest", "hmx_ticks_total", "hmx_life_gap"]

P5 = [785, 6722, 315, 9625, 374]
P32 = [785, 6722, 315, 9625, 374, 12095, 13, 576, 6722, 315, 9856, 374,
       19846, 13, 576, 6722, 315, 15344, 374, 21718, 13, 576, 6722, 315,
       17689, 374, 24081, 13, 576, 6722, 315, 6323]

META = {
    "R00a": ("bf16-p32", "cred", "a1"),
    "R00b": ("q8-p32", "cred", "a1"),
    "R01": ("bf16-p32", "unprof", "a1"), "R02": ("bf16-p32", "unprof", "a2"),
    "R03": ("q8-p32", "unprof", "a1"), "R04": ("q8-p32", "unprof", "a2"),
    "R05": ("bf16-p5", "unprof", "a1"), "R06": ("bf16-p5", "unprof", "a2"),
    "R07": ("q8-p5", "unprof", "a1"), "R08": ("q8-p5", "unprof", "a2"),
    "R09": ("bf16-p32", "pfprof", "a1"),
    "R10": ("q8-p32", "pfprof", "a1"),
    "R11": ("bf16-p5", "pfprof", "a1"),
    "R12": ("q8-p5", "pfprof", "a1"),
    "R13": ("q8-p32", "pfprof", "a2"),
    "R01a3": ("bf16-p32", "unprof", "a3"),
    "R03a3": ("q8-p32", "unprof", "a3"),
    "R05a3": ("bf16-p5", "unprof", "a3"),
    "R07a3": ("q8-p5", "unprof", "a3"),
}
PF_CONTROL = {"R09": "R01", "R10": "R03", "R11": "R05", "R12": "R07", "R13": "R03"}
PAIRS = [("bf16-p32", "R01", "R02", "R01a3"), ("q8-p32", "R03", "R04", "R03a3"),
         ("bf16-p5", "R05", "R06", "R05a3"), ("q8-p5", "R07", "R08", "R07a3")]


def prompt_for(cfg):
    return P5 if cfg.endswith("-p5") else P32


def parse_pf_slots(rest):
    slots = {}
    for tok in rest.split():
        m = re.fullmatch(r"s(\d+)=(\d+)", tok)
        if not m:
            raise ValueError("bad PFPROF token %r" % tok)
        idx = int(m.group(1))
        if idx in slots:
            raise ValueError("duplicate PFPROF slot s%d" % idx)
        if idx < 0 or idx > 15:
            raise ValueError("PFPROF slot out of range s%d" % idx)
        slots[idx] = int(m.group(2))
    if sorted(slots) != list(range(16)):
        raise ValueError("PFPROF slots not 0..15: %s" % sorted(slots))
    return [slots[i] for i in range(16)]


def parse_log(text):
    d = {"validate": [], "emb": [], "prefill": [], "wall": [], "pfprof": [],
         "tok": [], "summary": [], "stats": [], "result": [], "teardown": [],
         "hostneg": [], "hostnegsum": [], "nan_lines": 0, "parse_errors": []}
    for line in text.splitlines():
        m = RE_VALIDATE.match(line)
        if m:
            d["validate"].append((int(m.group(1)), m.group(2), int(m.group(3)))); continue
        m = RE_EMB.match(line)
        if m:
            d["emb"].append((int(m.group(1)), m.group(2), int(m.group(3)))); continue
        m = RE_PREFILL.match(line)
        if m:
            d["prefill"].append({"pos0": int(m.group(1)), "M": int(m.group(2)),
                                 "out": int(m.group(3)), "scan": int(m.group(4)),
                                 "ok": int(m.group(5)), "ticks": int(m.group(6)),
                                 "ms": float(m.group(7))}); continue
        m = RE_WALL.match(line)
        if m:
            d["wall"].append({"pos0": int(m.group(1)), "M": int(m.group(2)),
                              "embed": float(m.group(3)), "packet": float(m.group(4)),
                              "scan": float(m.group(5)), "chunk": float(m.group(6)),
                              "dsp_ms": float(m.group(7))}); continue
        m = RE_PFPROF.match(line)
        if m:
            try:
                slots = parse_pf_slots(m.group(3))
            except ValueError as e:
                d["parse_errors"].append(str(e)); continue
            d["pfprof"].append({"pos0": int(m.group(1)), "M": int(m.group(2)),
                                 "slots": slots}); continue
        m = RE_TOK.match(line)
        if m:
            d["tok"].append({"pos": int(m.group(1)), "phase": m.group(2),
                             "in": int(m.group(3)), "out": int(m.group(4)),
                             "scan": int(m.group(5)), "ok": int(m.group(6)),
                             "ticks": int(m.group(7)), "ms": float(m.group(8))}); continue
        m = RE_SUMMARY.match(line)
        if m:
            try:
                ids = [int(x) for x in m.group(6).split(",") if x != ""]
            except ValueError:
                d["parse_errors"].append("SUMMARY ids non-integer"); continue
            d["summary"].append({"n_prompt": int(m.group(1)), "n_gen": int(m.group(2)),
                                 "prompt_ms": float(m.group(3)), "gen_mean": float(m.group(4)),
                                 "gen_tok_s": float(m.group(5)), "ids": ids}); continue
        m = RE_STATS.match(line)
        if m:
            try:
                d["stats"].append({k: int(v) for k, v in RE_KV.findall(m.group(1))})
            except ValueError:
                d["parse_errors"].append("STATS non-integer"); continue
            continue
        m = RE_RESULT.match(line)
        if m:
            d["result"].append((m.group(1), m.group(2))); continue
        m = RE_TEARDOWN.match(line)
        if m:
            d["teardown"].append(tuple(int(x) for x in m.groups())); continue
        m = RE_HOSTNEGSUM.match(line)
        if m:
            d["hostnegsum"].append((int(m.group(1)), int(m.group(2)), m.group(3))); continue
        m = RE_HOSTNEG.match(line)
        if m:
            d["hostneg"].append((m.group(1), int(m.group(2)), m.group(3))); continue
        if line.startswith("SC3LIVE_NAN"):
            d["nan_lines"] += 1
    return d


def ols_slope_us(points):
    """points: list of (pos, ms). Returns slope in us/tok."""
    n = len(points)
    if n < 2:
        raise ValueError("OLS needs >=2 points, got %d" % n)
    mx = sum(p for p, _ in points) / n
    my = sum(v for _, v in points) / n
    sxy = sum((p - mx) * (v - my) for p, v in points)
    sxx = sum((p - mx) ** 2 for p, _ in points)
    if sxx == 0:
        raise ValueError("OLS zero variance in pos")
    return (sxy / sxx) * 1000.0


def windows(points):
    out = []
    for lo, hi in WINDOWS:
        vals = [v for p, v in points if lo <= p <= hi]
        out.append((lo, hi, len(vals), (sum(vals) / len(vals) if vals else None)))
    return out


def pfprof_reconcile(pf, dsp_ticks):
    s = pf["slots"]
    stage_sum = sum(s[0:12])
    life = s[2] + s[4] + s[7] + s[9]
    errs = []
    flags = []
    if dsp_ticks <= 0:
        errs.append("dsp_ticks<=0")
        resid_pct = float("inf")
    else:
        resid_pct = 100.0 * (dsp_ticks - stage_sum) / dsp_ticks
    if s[14] > life:
        errs.append("slot14>hmx_life")
    if s[12] + s[13] > s[3]:
        errs.append("slot12+13>slot3")
    if s[15] != life - s[14]:
        errs.append("slot15!=life-slot14")
    if resid_pct > 5.0:
        errs.append("residual_pct>5 (%.3f)" % resid_pct)
    if resid_pct < -0.1:
        errs.append("residual_pct<-0.1 (%.3f)" % resid_pct)
    if 2.0 < resid_pct <= 5.0:
        flags.append("residual_pct>2 flag (%.3f)" % resid_pct)
    return {"stage_sum": stage_sum, "life": life, "resid_pct": resid_pct,
            "errs": errs, "flags": flags}


def check_log(d, require_wall=False, require_pfprof=False, prompt=None):
    """Return list of failure strings (empty == pass)."""
    f = []
    for e in d["parse_errors"]:
        f.append("parse_error:" + e)
    # unique headers: exactly one VALIDATE pass=1 field=none enforce=1 and one EMB pass=1
    if len(d["validate"]) != 1:
        f.append("validate_count=%d expect=1" % len(d["validate"]))
    elif d["validate"][0] != (1, "none", 1):
        f.append("validate_not_pass1_none_enforce1 got=%s" % (d["validate"][0],))
    if len(d["emb"]) != 1:
        f.append("emb_count=%d expect=1" % len(d["emb"]))
    else:
        _tok, mxs, ep = d["emb"][0]
        try:
            mxv = float(mxs)
        except ValueError:
            f.append("emb_maxabs_not_number:%s" % mxs)
            mxv = float("inf")
        if ep != 1:
            f.append("emb_check_not_pass1")
        if not (mxv <= 1e-5):
            f.append("emb_maxabs=%s>1e-5" % mxs)
    if d["nan_lines"]:
        f.append("nan_lines=%d" % d["nan_lines"])

    if len(d["prefill"]) == 0:
        f.append("no_prefill_line")
    elif len(d["prefill"]) > 1:
        f.append("prefill_count=%d expect=1" % len(d["prefill"]))
    for p in d["prefill"]:
        if p["ok"] != 1 or p["out"] != p["scan"]:
            f.append("prefill_ok_argmax pos0=%d" % p["pos0"])
        if p["ticks"] <= 0:
            f.append("prefill_ticks<=0 pos0=%d" % p["pos0"])

    if len(d["summary"]) != 1:
        f.append("summary_count=%d" % len(d["summary"]))
        return f
    sm = d["summary"][0]
    n_prompt, n_gen = sm["n_prompt"], sm["n_gen"]
    ids = sm["ids"]
    if n_prompt + n_gen != 1024:
        f.append("total_toks!=1024 (%d+%d)" % (n_prompt, n_gen))
    ids_ok = len(ids) == n_prompt + n_gen + 1
    if not ids_ok:
        f.append("ids_len=%d expect=%d" % (len(ids), n_prompt + n_gen + 1))
    if prompt is not None:
        if len(ids) < n_prompt or ids[:n_prompt] != prompt:
            f.append("prompt_prefix_mismatch")

    if len(d["prefill"]) == 1:
        p0 = d["prefill"][0]
        if p0["pos0"] != 0:
            f.append("prefill_pos0=%d expect=0" % p0["pos0"])
        if p0["M"] != n_prompt:
            f.append("prefill_M=%d expect_n_prompt=%d" % (p0["M"], n_prompt))
        if ids_ok and len(ids) > n_prompt and ids[n_prompt] != p0["out"]:
            f.append("prefill_out!=ids[n_prompt]")
    pf_ms = sum(p["ms"] for p in d["prefill"])
    if abs(pf_ms - sm["prompt_ms"]) > 0.01 * max(1, len(d["prefill"])):
        f.append("prompt_ms_recomputed=%.3f summary=%.3f" % (pf_ms, sm["prompt_ms"]))

    exp_pos = list(range(n_prompt, n_prompt + n_gen))
    got_pos = [t["pos"] for t in d["tok"]]
    if len(got_pos) != n_gen or got_pos != exp_pos:
        f.append("tok_pos_not_contiguous_gen_range (got %d .. expect %d..%d)"
                 % (len(got_pos), n_prompt, n_prompt + n_gen - 1))
    first_tok_seen = False
    for t in d["tok"]:
        if t["phase"] != "gen":
            f.append("tok_phase pos=%d phase=%s" % (t["pos"], t["phase"]))
        if t["ok"] != 1 or t["out"] != t["scan"]:
            f.append("tok_ok_argmax pos=%d" % t["pos"]); break
        pos = t["pos"]
        if ids_ok:
            if pos < 0 or pos + 1 >= len(ids):
                f.append("tok_pos_out_of_ids pos=%d" % pos); break
            if t["in"] != ids[pos]:
                f.append("tok_in_mismatch pos=%d in=%d ids=%d" % (pos, t["in"], ids[pos])); break
            if t["out"] != ids[pos + 1]:
                f.append("tok_out_mismatch pos=%d out=%d ids=%d" % (pos, t["out"], ids[pos + 1])); break
            if not first_tok_seen and pos == n_prompt:
                if len(d["prefill"]) == 1 and t["in"] != d["prefill"][0]["out"]:
                    f.append("first_tok_in!=prefill_out")
                first_tok_seen = True
    if d["tok"]:
        pts = [(t["pos"], t["ms"]) for t in d["tok"]]
        gen_mean = sum(v for _, v in pts) / len(pts)
        if abs(gen_mean - sm["gen_mean"]) > 0.01:
            f.append("gen_mean_recomputed=%.3f summary=%.3f" % (gen_mean, sm["gen_mean"]))
    if not d["stats"]:
        f.append("no_stats_line")
    else:
        st = d["stats"][-1]
        for k, v in [("computed", 1024), ("gemv_calls", 201728), ("gemv_bad", 0),
                     ("bad", 0), ("guard", 0), ("fault_packets", 0),
                     ("fault_terminal", 0), ("alive", 1)]:
            if st.get(k) != v:
                f.append("stats_%s=%s expect=%d" % (k, st.get(k), v))
    if len(d["result"]) != 1 or d["result"][0] != ("live-gen", "PASS"):
        f.append("result_not_livegen_pass got=%s" % (d["result"],))
    if not d["teardown"]:
        f.append("no_teardown_line")
    else:
        for t in d["teardown"]:
            if t != (0, 0, 0):
                f.append("teardown_rc!=0 got=%s" % (t,))

    # WALL (validated when present or required)
    if d["wall"] or require_wall:
        if len(d["wall"]) != len(d["prefill"]):
            f.append("wall_count=%d prefill_count=%d" % (len(d["wall"]), len(d["prefill"])))
        wall_by = {}
        for w in d["wall"]:
            k = (w["pos0"], w["M"])
            if k in wall_by:
                f.append("wall_duplicate pos0=%d M=%d" % k)
            wall_by[k] = w
            segsum = w["embed"] + w["packet"] + w["scan"]
            if w["chunk"] + 0.005 < segsum:
                f.append("wall_chunk<segments pos0=%d chunk=%.3f sum=%.3f" % (w["pos0"], w["chunk"], segsum))
            if w["embed"] < 0 or w["packet"] < 0 or w["scan"] < 0 or w["chunk"] < 0:
                f.append("wall_negative pos0=%d" % w["pos0"])
        for p in d["prefill"]:
            k = (p["pos0"], p["M"])
            w = wall_by.get(k)
            if w is None:
                f.append("wall_missing pos0=%d M=%d" % k); continue
            if abs(w["dsp_ms"] - p["ms"]) > 0.01:
                f.append("wall_dsp_ms_mismatch pos0=%d wall=%.3f pref=%.3f"
                         % (p["pos0"], w["dsp_ms"], p["ms"]))
        for k in wall_by:
            if len(d["prefill"]) == 1 and k != (d["prefill"][0]["pos0"], d["prefill"][0]["M"]):
                f.append("wall_extra pos0=%d M=%d" % k)

    # PFPROF (validated when present or required)
    if d["pfprof"] or require_pfprof:
        if len(d["pfprof"]) != len(d["prefill"]):
            f.append("pfprof_count=%d prefill_count=%d" % (len(d["pfprof"]), len(d["prefill"])))
        pf_by = {}
        for pf in d["pfprof"]:
            k = (pf["pos0"], pf["M"])
            if k in pf_by:
                f.append("pfprof_duplicate pos0=%d M=%d" % k)
            pf_by[k] = pf
        for p in d["prefill"]:
            k = (p["pos0"], p["M"])
            pf = pf_by.get(k)
            if pf is None:
                f.append("pfprof_missing pos0=%d M=%d" % k)
                continue
            rec = pfprof_reconcile(pf, p["ticks"])
            for e in rec["errs"]:
                f.append("pfprof pos0=%d %s" % (p["pos0"], e))
        if len(d["prefill"]) == 1:
            for k in pf_by:
                if k != (d["prefill"][0]["pos0"], d["prefill"][0]["M"]):
                    f.append("pfprof_extra pos0=%d M=%d" % k)
    return f


def summary_ids(d):
    if len(d["summary"]) != 1:
        raise ValueError("need exactly 1 SUMMARY, got %d" % len(d["summary"]))
    return d["summary"][0]["ids"]


def prefill_out(d):
    if len(d["prefill"]) == 1:
        return d["prefill"][0]["out"]
    return None


def prefill_ms(d):
    if not d["prefill"]:
        raise ValueError("no prefill line")
    return sum(p["ms"] for p in d["prefill"])


def lcp(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def load(path):
    with open(path, "r", errors="strict") as fh:
        return parse_log(fh.read())


def cmd_ols(paths):
    rc = 0
    for path in paths:
        try:
            d = load(path)
            sm = d["summary"][0]
            pts = [(t["pos"], t["ms"]) for t in d["tok"] if t["pos"] >= sm["n_prompt"]]
            slope = ols_slope_us(pts)
            gen_mean = sum(v for _, v in pts) / len(pts)
            print("%s n_prompt=%d n_gen_pts=%d prefill_ms=%.3f gen_mean_ms=%.3f "
                  "gen_tok_s=%.2f ols_us_per_tok=%.2f" %
                  (path, sm["n_prompt"], len(pts),
                   sum(p["ms"] for p in d["prefill"]), gen_mean,
                   1000.0 / gen_mean if gen_mean else 0.0, slope))
            for lo, hi, cnt, mean in windows(pts):
                print("  window %d..%d n=%d mean_ms=%s" %
                      (lo, hi, cnt, ("%.3f" % mean) if mean is not None else "NA"))
            med = sorted(v for _, v in pts)[len(pts) // 2]
            print("  median_ms_diagnostic=%.3f (non-headline)" % med)
        except Exception as e:
            print("%s ERROR %s" % (path, e)); rc = 1
    return rc


def cmd_check(path, require_wall, require_pfprof, prompt):
    try:
        d = load(path)
    except Exception as e:
        print("CHECK_FAIL %s io/parse %s" % (path, e)); return 1
    try:
        fails = check_log(d, require_wall, require_pfprof, prompt)
    except Exception as e:
        print("CHECK_FAIL %s analyzer_error %s" % (path, e)); return 1
    if fails:
        print("CHECK_FAIL %s" % path)
        for x in fails:
            print("  FAIL %s" % x)
        return 1
    print("CHECK_PASS %s" % path)
    return 0


def compare_logs(a, b):
    """Return (rc, lines). Compares n_prompt, n_gen, ids, prefill out."""
    out = []
    try:
        ia, ib = summary_ids(a), summary_ids(b)
    except Exception as e:
        return 1, ["COMPARE_FAIL summary %s" % e]
    sa, sb = a["summary"][0], b["summary"][0]
    bad = False
    if sa["n_prompt"] != sb["n_prompt"] or sa["n_gen"] != sb["n_gen"]:
        out.append("COMPARE_FAIL n_prompt/n_gen a=(%d,%d) b=(%d,%d)" %
                   (sa["n_prompt"], sa["n_gen"], sb["n_prompt"], sb["n_gen"]))
        bad = True
    if ia != ib:
        n = lcp(ia, ib)
        va = ia[n] if n < len(ia) else None
        vb = ib[n] if n < len(ib) else None
        out.append("COMPARE_FAIL lcp=%d first_diff_index=%d a=%s b=%s len_a=%d len_b=%d"
                   % (n, n, va, vb, len(ia), len(ib)))
        bad = True
    pao, pbo = prefill_out(a), prefill_out(b)
    out.append("  prefill_out a=%s b=%s" % (pao, pbo))
    if pao is not None and pbo is not None and pao != pbo:
        out.append("COMPARE_FAIL prefill_out_mismatch a=%s b=%s" % (pao, pbo))
        bad = True
    if bad:
        return 1, out
    return 0, ["COMPARE_PASS ids_equal len=%d prefill_out=%s" % (len(ia), pao)] + out


def cmd_compare(pa, pb):
    try:
        a, b = load(pa), load(pb)
    except Exception as e:
        print("COMPARE_FAIL io/parse %s" % e); return 2
    for tag, d in (("a", a), ("b", b)):
        if d["parse_errors"]:
            print("COMPARE_FAIL parse_errors %s %s" % (tag, d["parse_errors"])); return 2
    rc, lines = compare_logs(a, b)
    for x in lines:
        print(x)
    return rc


def cmd_pfprof(path):
    try:
        d = load(path)
    except Exception as e:
        print("PFPROF_FAIL %s %s" % (path, e)); return 2
    rc = 0
    pf_by = {}
    for pf in d["pfprof"]:
        k = (pf["pos0"], pf["M"])
        if k in pf_by:
            print("PFPROF_FAIL duplicate pos0=%d M=%d" % k); rc = 1
        pf_by[k] = pf
    if len(d["prefill"]) != 1:
        print("PFPROF_FAIL prefill_count=%d expect=1" % len(d["prefill"])); return 1
    for p in d["prefill"]:
        k = (p["pos0"], p["M"])
        pf = pf_by.get(k)
        print("chunk pos0=%d M=%d dsp_ticks=%d dsp_ms=%.3f" % (p["pos0"], p["M"], p["ticks"], p["ms"]))
        if pf is None:
            print("  PFPROF_MISSING"); rc = 1; continue
        s = pf["slots"]; rec = pfprof_reconcile(pf, p["ticks"])
        for i, name in enumerate(PF_NAMES):
            print("  slot%-2d %-16s ticks=%-12d ms=%9.3f pct_dsp=%6.2f" %
                  (i, name, s[i], s[i] / 19200.0, 100.0 * s[i] / p["ticks"] if p["ticks"] else 0))
        print("  stage_sum_ticks=%d residual_ticks=%d residual_pct=%.3f life_ticks=%d gap_ticks=%d"
              % (rec["stage_sum"], p["ticks"] - rec["stage_sum"], rec["resid_pct"], rec["life"], s[15]))
        for fl in rec["flags"]:
            print("  RESIDUAL_FLAG %s" % fl)
        if rec["errs"]:
            print("  PF_FAIL %s" % ";".join(rec["errs"])); rc = 1
    for w in d["wall"]:
        print("wall pos0=%d M=%d embed_ms=%.3f packet_ms=%.3f scan_ms=%.3f chunk_ms=%.3f dsp_ms=%.3f gap_ms=%.3f"
              % (w["pos0"], w["M"], w["embed"], w["packet"], w["scan"], w["chunk"], w["dsp_ms"],
                 w["chunk"] - (w["embed"] + w["packet"] + w["scan"])))
    return rc


def _load_checked(path):
    d = load(path)
    return d


def cmd_deviation(cand_path, cred_path):
    try:
        c = _load_checked(cand_path); k = _load_checked(cred_path)
        cp = prefill_ms(c); kp = prefill_ms(k)
        if kp <= 0 or cp <= 0:
            raise ValueError("nonpositive prefill")
        cg = sum(t["ms"] for t in c["tok"]) / len(c["tok"])
        kg = sum(t["ms"] for t in k["tok"]) / len(k["tok"])
        if kg <= 0:
            raise ValueError("nonpositive gen mean")
    except Exception as e:
        print("DEVIATION_ERROR %s" % e); return 2
    dp = 100.0 * (cp - kp) / kp
    dg = 100.0 * (cg - kg) / kg
    print("timing_dev cand_prefill=%.3f cred=%.3f dev_pct=%.2f cand_gen_mean=%.3f cred=%.3f dev_pct=%.2f"
          % (cp, kp, dp, cg, kg, dg))
    if abs(dp) > 25.0 or abs(dg) > 15.0:
        print("TIMING_DEVIATION_FLAG prefill_pct=%.2f gen_mean_pct=%.2f" % (dp, dg))
        return 1
    return 0


def cmd_overhead(pf_path, unprof_path):
    try:
        pf = load(pf_path); up = load(unprof_path)
        pfm = prefill_ms(pf); upm = prefill_ms(up)
        if upm <= 0:
            raise ValueError("nonpositive unprof prefill")
    except Exception as e:
        print("OVERHEAD_ERROR %s" % e); return 2
    pct = 100.0 * (pfm - upm) / upm
    print("PF_OVERHEAD pf=%.3f unprof=%.3f overhead_pct=%.2f" % (pfm, upm, pct))
    if pct > 5.0:
        print("PF_OVERHEAD_STOP >5%% (%.2f)" % pct)
        return 1
    if pct >= 3.0:
        print("PF_OVERHEAD_FLAG 3-5%% (%.2f)" % pct)
    return 0


def _load_pairs(pairs):
    out = {}
    for arg in pairs:
        if "=" not in arg:
            raise ValueError("bad RID=PATH arg %r" % arg)
        rid, path = arg.split("=", 1)
        if rid not in META:
            raise ValueError("unknown run id %r (ladders/unknown not analyzable)" % rid)
        out[rid] = load(path)
    return out


def cmd_need_a3(pairs):
    try:
        logs = _load_pairs(pairs)
    except Exception as e:
        print("NEED_A3_ERROR %s" % e); return 2
    need = []
    for cfg, r1, r2, r3 in PAIRS:
        if r1 not in logs or r2 not in logs:
            print("NEED_A3_ERROR missing %s/%s for %s" % (r1, r2, cfg)); return 2
        try:
            a1 = prefill_ms(logs[r1]); a2 = prefill_ms(logs[r2])
        except Exception as e:
            print("NEED_A3_ERROR %s" % e); return 2
        spread = 100.0 * abs(a1 - a2) / min(a1, a2)
        print("A12_SPREAD cfg=%s a1=%.3f a2=%.3f spread_pct=%.2f" % (cfg, a1, a2, spread))
        if spread > 10.0:
            need.append(r3)
    if need:
        for rid in need:
            print("A3_NEEDED %s" % rid)
    else:
        print("A3_NONE")
    return 0


def _ids_safe(d):
    if d is not None and len(d["summary"]) == 1:
        return d["summary"][0]["ids"]
    return None


def cmd_report(pairs):
    fails = []
    flags = []
    try:
        logs = _load_pairs(pairs)
    except Exception as e:
        print("REPORT_ERROR %s" % e); return 2
    required = ["R00a", "R00b", "R01", "R02", "R03", "R04", "R05", "R06",
                "R07", "R08", "R09", "R10", "R11", "R12", "R13"]
    for rid in required:
        if rid not in logs:
            fails.append("missing_required_run:%s" % rid)
    data = {}
    for rid in sorted(logs.keys()):
        d = logs[rid]
        cfg, kind, pd = META[rid]
        if d["parse_errors"]:
            fails.append("%s:parse_errors=%s" % (rid, ";".join(d["parse_errors"])))
        req_wall = kind != "cred"
        req_pf = kind == "pfprof"
        try:
            errs = check_log(d, req_wall, req_pf, prompt_for(cfg))
        except Exception as e:
            print("REPORT_ERROR %s check %s" % (rid, e)); return 2
        for e in errs:
            fails.append("%s:%s" % (rid, e))
        structural = False
        if len(d["summary"]) != 1:
            fails.append("%s:summary_count=%d expect=1" % (rid, len(d["summary"])))
            structural = True
        if not d["tok"]:
            fails.append("%s:no_tok_lines" % rid)
            structural = True
        if len(d["prefill"]) != 1:
            fails.append("%s:prefill_count=%d expect=1" % (rid, len(d["prefill"])))
            structural = True
        if kind == "pfprof":
            if len(d["pfprof"]) != 1:
                fails.append("%s:pfprof_count=%d expect=1" % (rid, len(d["pfprof"])))
                structural = True
            else:
                sl = d["pfprof"][0].get("slots")
                if not isinstance(sl, list) or len(sl) != 16 or any(not isinstance(v, int) for v in sl):
                    fails.append("%s:pfprof_slots_malformed" % rid)
                    structural = True
        if structural:
            print("REPORT_SKIP rid=%s structural-incomplete (see FAIL list)" % rid)
            continue
        sm = d["summary"][0]
        pts = [(t["pos"], t["ms"]) for t in d["tok"] if t["pos"] >= sm["n_prompt"]]
        try:
            gen_mean = sum(v for _, v in pts) / len(pts)
            slope = ols_slope_us(pts)
            pf_ms = prefill_ms(d)
        except Exception as e:
            print("REPORT_ERROR %s compute %s" % (rid, e)); return 2
        data[rid] = {"d": d, "cfg": cfg, "kind": kind, "pd": pd,
                     "pf_ms": pf_ms, "gen_mean": gen_mean, "ols": slope, "pts": pts}
        print("RUN rid=%s cfg=%s kind=%s pd=%s prefill_ms=%.3f gen_mean_ms=%.3f "
              "gen_tok_s=%.2f ols_us_per_tok=%.2f windows=%s"
              % (rid, cfg, kind, pd, pf_ms, gen_mean,
                 1000.0 / gen_mean if gen_mean else 0.0, slope,
                 ",".join("%d-%d:%.3f" % (lo, hi, mean if mean is not None else float("nan"))
                          for lo, hi, _cnt, mean in windows(pts))))
        for lo, hi, cnt, mean in windows(pts):
            print("WINDOW rid=%s bin=%d-%d n=%d mean_ms=%s" %
                  (rid, lo, hi, cnt, ("%.3f" % mean) if mean is not None else "NA"))

    # Identity cross-checks: a2 vs a1, PFPROF vs unprof control, a3 vs a1.
    for cfg, r1, r2, r3 in PAIRS:
        if r1 in logs and r2 in logs:
            i1, i2 = _ids_safe(logs[r1]), _ids_safe(logs[r2])
            if i1 is not None and i2 is not None and i1 != i2:
                fails.append("ids_mismatch:%s_vs_%s" % (r1, r2))
        if r3 in logs and r1 in logs:
            i3, i1 = _ids_safe(logs[r3]), _ids_safe(logs[r1])
            if i3 is not None and i1 is not None and i3 != i1:
                fails.append("ids_mismatch:%s_vs_%s" % (r3, r1))
    for pfrid, ctrl in PF_CONTROL.items():
        if pfrid in logs and ctrl in logs:
            ip, ic = _ids_safe(logs[pfrid]), _ids_safe(logs[ctrl])
            if ip is not None and ic is not None and ip != ic:
                fails.append("ids_mismatch:%s_vs_%s" % (pfrid, ctrl))

    # PFPROF per-run reconciliation + stage tables + weighted lifecycle.
    for rid in sorted(data):
        if data[rid]["kind"] != "pfprof":
            continue
        d = data[rid]
        if len(d["d"]["prefill"]) != 1 or len(d["d"]["pfprof"]) != 1:
            fails.append("%s:pfprof_structural_missing" % rid)
            continue
        p = d["d"]["prefill"][0]
        pf = d["d"]["pfprof"][0]
        s = pf["slots"]
        try:
            rec = pfprof_reconcile(pf, p["ticks"])
        except Exception as e:
            fails.append("%s:pfprof_reconcile_error:%s" % (rid, e))
            continue
        print("PFPROF rid=%s pos0=%d M=%d dsp_ticks=%d dsp_ms=%.3f stage_sum_ms=%.3f "
              "residual_ms=%.3f residual_pct=%.3f flags=%s errs=%s"
              % (rid, p["pos0"], p["M"], p["ticks"], p["ms"], rec["stage_sum"] / 19200.0,
                 (p["ticks"] - rec["stage_sum"]) / 19200.0, rec["resid_pct"],
                 ";".join(rec["flags"]) or "none", ";".join(rec["errs"]) or "none"))
        for fl in rec["flags"]:
            flags.append("%s:%s" % (rid, fl))
            print("RESIDUAL_FLAG rid=%s %s" % (rid, fl))
        for e in rec["errs"]:
            fails.append("%s:%s" % (rid, e))
        for i, name in enumerate(PF_NAMES):
            print("SLOT rid=%s slot=%d name=%s ticks=%d ms=%.3f pct_dsp=%.2f"
                  % (rid, i, name, s[i], s[i] / 19200.0,
                     100.0 * s[i] / p["ticks"] if p["ticks"] else 0.0))
        hmx_calls = 196
        life_ms = rec["life"] / 19200.0
        gap_ms = s[15] / 19200.0
        print("LIFECYCLE rid=%s hmx_calls=%d life_ms=%.3f ticks_total_ms=%.3f gap_ms=%.3f "
              "gap_per_call_ticks=%.2f gap_pct_dsp=%.2f life_pct_dsp=%.2f"
              % (rid, hmx_calls, life_ms, s[14] / 19200.0, gap_ms,
                 s[15] / float(hmx_calls), 100.0 * s[15] / p["ticks"] if p["ticks"] else 0.0,
                 100.0 * rec["life"] / p["ticks"] if p["ticks"] else 0.0))

    # PF overhead vs same-config unprof a1.
    for pfrid in ["R09", "R10", "R11", "R12", "R13"]:
        ctrl = PF_CONTROL[pfrid]
        if pfrid not in data or ctrl not in data:
            continue
        pfm = data[pfrid]["pf_ms"]; upm = data[ctrl]["pf_ms"]
        pct = 100.0 * (pfm - upm) / upm if upm else float("inf")
        print("PF_OVERHEAD rid=%s control=%s pf_ms=%.3f unprof_ms=%.3f overhead_pct=%.2f"
              % (pfrid, ctrl, pfm, upm, pct))
        if pct > 5.0:
            fails.append("%s:PF_OVERHEAD_STOP>5" % pfrid)
        elif pct >= 3.0:
            flags.append("%s:PF_OVERHEAD_FLAG(%.2f)" % (pfrid, pct))
            print("PF_OVERHEAD_FLAG rid=%s pct=%.2f" % (pfrid, pct))

    # a1/a2 spread and predeclared-only a3 tiebreaks.
    for cfg, r1, r2, r3 in PAIRS:
        if r1 not in data or r2 not in data:
            continue
        a1, a2 = data[r1]["pf_ms"], data[r2]["pf_ms"]
        if min(a1, a2) <= 0:
            fails.append("nonpositive_prefill:%s_%s" % (r1, r2))
            continue
        spread = 100.0 * abs(a1 - a2) / min(a1, a2)
        print("A12_SPREAD cfg=%s a1_ms=%.3f a2_ms=%.3f spread_pct=%.2f triggered=%d"
              % (cfg, a1, a2, spread, 1 if spread > 10.0 else 0))
        if spread > 10.0:
            if r3 not in data:
                fails.append("A3_MISSING:%s" % r3)
                print("A3_MISSING cfg=%s expect=%s" % (cfg, r3))
            else:
                med = sorted([a1, a2, data[r3]["pf_ms"]])[1]
                print("A3_MEDIAN cfg=%s a3=%s median_ms=%.3f" % (cfg, r3, med))
        else:
            if r3 in data:
                fails.append("A3_UNEXPECTED:%s" % r3)
                print("A3_UNEXPECTED cfg=%s a3=%s spread_pct=%.2f" % (cfg, r3, spread))

    # Fixed vs marginal per stage (derived, labelled): BF16 R09/R11, Q8 R10/R12.
    for fmt, r32, r5 in [("bf16", "R09", "R11"), ("q8", "R10", "R12")]:
        if r32 not in data or r5 not in data:
            continue
        try:
            p32 = data[r32]["d"]["prefill"][0]
            p5 = data[r5]["d"]["prefill"][0]
            s32 = data[r32]["d"]["pfprof"][0]["slots"]
            s5 = data[r5]["d"]["pfprof"][0]["slots"]
            if len(s32) != 16 or len(s5) != 16:
                raise ValueError("pfprof slots not 16")
        except Exception as e:
            print("REPORT_ERROR FM %s" % e); fails.append("FM_structural:%s" % e); continue
        for i in range(16):
            ms32 = s32[i] / 19200.0; ms5 = s5[i] / 19200.0
            marg = (ms32 - ms5) / 27.0
            fixed = ms5 - 5.0 * marg
            print("FM fmt=%s slot=%d name=%s ms32=%.3f ms5=%.3f marginal_ms_per_tok=%.4f "
                  "fixed_ms=%.4f share32_pct=%.2f share5_pct=%.2f"
                  % (fmt, i, PF_NAMES[i], ms32, ms5, marg, fixed,
                     100.0 * ms32 / p32["ms"], 100.0 * ms5 / p5["ms"]))
        d32 = p32["ms"]; d5 = p5["ms"]
        marg = (d32 - d5) / 27.0
        fixed = d5 - 5.0 * marg
        print("FM fmt=%s slot=total name=dsp_ms ms32=%.3f ms5=%.3f marginal_ms_per_tok=%.4f "
              "fixed_ms=%.4f share32_pct=100.00 share5_pct=100.00"
              % (fmt, d32, d5, marg, fixed))

    # R13 repeatability diagnostics relative to R10.
    if "R10" in data and "R13" in data:
        try:
            p10 = data["R10"]["d"]["prefill"][0]; p13 = data["R13"]["d"]["prefill"][0]
            s10 = data["R10"]["d"]["pfprof"][0]["slots"]; s13 = data["R13"]["d"]["pfprof"][0]["slots"]
            if len(s10) != 16 or len(s13) != 16:
                raise ValueError("pfprof slots not 16")
        except Exception as e:
            print("REPORT_ERROR REPEAT %s" % e); fails.append("REPEAT_structural:%s" % e)
        else:
            print("REPEAT R10_ms=%.3f R13_ms=%.3f delta_ms=%.3f delta_pct=%.2f"
                  % (p10["ms"], p13["ms"], p13["ms"] - p10["ms"],
                     100.0 * (p13["ms"] - p10["ms"]) / p10["ms"]))
            for i in range(16):
                print("REPEAT_SLOT slot=%d name=%s r10_ms=%.3f r13_ms=%.3f delta_ms=%.3f"
                      % (i, PF_NAMES[i], s10[i] / 19200.0, s13[i] / 19200.0,
                         (s13[i] - s10[i]) / 19200.0))

    for fl in flags:
        print("FLAG %s" % fl)
    if fails:
        print("REPORT_FAIL count=%d" % len(fails))
        for x in fails:
            print("  FAIL %s" % x)
        return 1
    print("REPORT_PASS flags=%d" % len(flags))
    return 0

def synth_log(corrupt=None, cfg="bf16-p5", kind="pfprof", rd="a1",
              dsp_ticks=None, slot_scale=None, gen_add_ms=0.0, ids_override=None,
              prompt_override=None, prefill_out_override=None):
    """Build a synthetic live-gen log or mutate one for corruption tests."""
    n_prompt = 32 if cfg.endswith("-p32") else 5
    n_gen = 1024 - n_prompt
    prompt = P32 if n_prompt == 32 else P5
    out0 = 374 if n_prompt == 32 else 12095
    if ids_override is not None:
        ids = list(ids_override)
    else:
        ids = prompt + [out0] + [1000 + i for i in range(n_gen - 1)] + [9999]
    if prompt_override is not None:
        prompt = list(prompt_override)
    if prefill_out_override is not None:
        out0 = prefill_out_override
    if slot_scale is None:
        slot_scale = 10 if n_prompt == 32 else 1
    base_slots = [1000, 200000, 30000, 400000, 20000, 10000, 150000, 40000,
                  300000, 20000, 10000, 50000, 250000, 140000, 95000, 15000]
    slots = [v * slot_scale for v in base_slots]
    if dsp_ticks is None:
        prefill_dsp_ticks = 1250000 * slot_scale
    else:
        prefill_dsp_ticks = int(dsp_ticks)
    prefill_ms_v = prefill_dsp_ticks / 19200.0
    lines = ["SC3SESSVALIDATE pass=1 field=none enforce=1",
             "SC3LIVE_EMB_CHECK tok=71337 maxabs=0 pass=1",
             "SC3LIVE_PREFILL pos0=0 M=%d out_tok=%d scan=%d ok=1 dsp_ticks=%d ms=%.3f prefill_tok_s=40.00"
             % (n_prompt, out0, out0, prefill_dsp_ticks, prefill_ms_v)]
    if kind != "cred":
        embed = 1.0
        pkt = prefill_ms_v + 0.5
        scan = 0.5
        lines.append("SC3LIVE_PREFILL_WALL pos0=0 M=%d host_embed_ms=%.3f packet_ms=%.3f host_scan_ms=%.3f chunk_wall_ms=%.3f dsp_ms=%.3f"
                     % (n_prompt, embed, pkt, scan, embed + pkt + scan + 0.1, prefill_ms_v))
    total_ms = 0.0
    tok_lines = []
    for pos in range(n_prompt, 1024):
        ms = 10.0 + (pos - n_prompt) * 0.00338 + gen_add_ms
        total_ms += ms
        tok_lines.append(
            "SC3LIVE_TOK pos=%d phase=gen in_tok=%d out_tok=%d scan=%d ok=1 dsp_ticks=%d ms=%.3f"
            % (pos, ids[pos], ids[pos + 1], ids[pos + 1], int(round(ms * 19200)), ms))
    gen_mean = total_ms / n_gen
    lines.append("SC3LIVE_SUMMARY n_prompt=%d n_gen=%d prompt_ms=%.3f gen_mean_ms=%.3f gen_tok_s=%.2f ids=%s"
                 % (n_prompt, n_gen, prefill_ms_v, gen_mean, 1000.0 / gen_mean,
                    ",".join(str(x) for x in ids)))
    lines.append("SC3SESSSTATS tag=live-gen rc=0 packets_seen=1020 submitted=1020 last_seq=1019 worker_tid=1 alive=1 last_err=0 bad=0 guard=0 fault_packets=0 computed=1024 transport=0 gemv_calls=201728 gemv_bad=0 use_callbacks=1 fault_terminal=0")
    lines.append("SC3SESSTD step=session_stop tag=live rc=0 stop_rc=0 close_rc=0 join_rc=0 packets_seen=1021 submitted=1021")
    lines.append("SC3SESSRESULT arm=live-gen verdict=PASS rung=none blocked=0 dsp_fault=0")

    def set_slot(name, value):
        nonlocal slots
        idx = int(name[1:])
        slots[idx] = value

    if corrupt == "tok_ok0":
        tok_lines[0] = tok_lines[0].replace(" ok=1 dsp_ticks=", " ok=0 dsp_ticks=", 1)
    elif corrupt == "missing_prefill":
        lines = [ln for ln in lines if not ln.startswith("SC3LIVE_PREFILL ")]
    elif corrupt == "duplicate_prefill":
        for ln in list(lines):
            if ln.startswith("SC3LIVE_PREFILL "):
                lines.append(ln); break
    elif corrupt == "nan_line":
        lines.append("SC3LIVE_NAN_AT idx=1 h=0 c=1 val=nan v=0 vq=0 vd=0")
    elif corrupt == "s12_13_gt_s3":
        set_slot("s12", slots[3])
    elif corrupt == "s15_mismatch":
        set_slot("s15", slots[15] + 1)
    elif corrupt == "teardown_rc":
        lines = [ln.replace("stop_rc=0 close_rc=0 join_rc=0", "stop_rc=1 close_rc=0 join_rc=0")
                 for ln in lines]
    elif corrupt == "dup_validate":
        lines.insert(1, "SC3SESSVALIDATE pass=1 field=none enforce=1")
    elif corrupt == "summary_flip":
        for i, ln in enumerate(lines):
            if ln.startswith("SC3LIVE_SUMMARY "):
                lines[i] = ln[:-4] + "8888"
                break
    elif corrupt == "truncate_tok":
        if tok_lines:
            del tok_lines[0]
    elif corrupt == "no_stats":
        lines = [ln for ln in lines if not ln.startswith("SC3SESSSTATS ")]
    elif corrupt == "pfprof_residual":
        set_slot("s1", slots[1] + 100000)
    elif corrupt == "pfprof_slot14":
        set_slot("s14", slots[2] + slots[4] + slots[7] + slots[9] + 999999)
    elif corrupt == "wall_chunk":
        lines = [ln.replace("chunk_wall_ms=%.3f" % (1.0 + prefill_ms_v + 0.5 + 0.5 + 0.1),
                            "chunk_wall_ms=10.000") for ln in lines]
    elif corrupt == "prefill_argmax":
        lines = [ln.replace("out_tok=%d scan=%d" % (out0, out0),
                            "out_tok=%d scan=999" % out0) for ln in lines]
    elif corrupt == "missing_teardown":
        lines = [ln for ln in lines if not ln.startswith("SC3SESSTD step=session_stop ")]

    # PFPROF line (only when kind == pfprof, unless removed by corruption)
    pf_line = None
    if kind == "pfprof":
        pf_line = ("SC3LIVE_PFPROF pos0=0 M=%d " % n_prompt +
                   " ".join("s%d=%d" % (i, v) for i, v in enumerate(slots)))
        if corrupt == "bad_pf_token":
            pf_line = pf_line.replace("s15=%d" % slots[15], "s15=abc")
        elif corrupt == "pfprof_missing_slot":
            pf_line = pf_line.replace(" s15=%d" % slots[15], "")
        elif corrupt == "pfprof_duplicate_slot":
            pf_line = pf_line.replace("s14=%d" % slots[14], "s15=%d" % slots[15])

    final = []
    for ln in lines:
        if ln.startswith(("SC3SESSVALIDATE ", "SC3LIVE_EMB_CHECK ", "SC3LIVE_PREFILL ")):
            final.append(ln)
        elif ln.startswith("SC3LIVE_PREFILL_WALL "):
            if corrupt != "missing_wall":
                final.append(ln)
    if pf_line is not None and corrupt != "missing_pfprof":
        final.append(pf_line)
    final.extend(tok_lines)
    for ln in lines:
        if ln.startswith(("SC3SESSVALIDATE ", "SC3LIVE_EMB_CHECK ", "SC3LIVE_PREFILL ",
                          "SC3LIVE_PREFILL_WALL ")):
            continue
        final.append(ln)
    return "\n".join(final) + "\n"


def _write_synth_suite(tmpdir, corrupt_map=None, overrides=None):
    """Write the 15 required live logs; return list of RID=PATH args and paths."""
    corrupt_map = corrupt_map or {}
    overrides = overrides or {}
    specs = [
        ("R00a", "bf16-p32", "cred", "a1"),
        ("R00b", "q8-p32", "cred", "a1"),
        ("R01", "bf16-p32", "unprof", "a1"),
        ("R02", "bf16-p32", "unprof", "a2"),
        ("R03", "q8-p32", "unprof", "a1"),
        ("R04", "q8-p32", "unprof", "a2"),
        ("R05", "bf16-p5", "unprof", "a1"),
        ("R06", "bf16-p5", "unprof", "a2"),
        ("R07", "q8-p5", "unprof", "a1"),
        ("R08", "q8-p5", "unprof", "a2"),
        ("R09", "bf16-p32", "pfprof", "a1"),
        ("R10", "q8-p32", "pfprof", "a1"),
        ("R11", "bf16-p5", "pfprof", "a1"),
        ("R12", "q8-p5", "pfprof", "a1"),
        ("R13", "q8-p32", "pfprof", "a2"),
    ]
    args = []
    paths = {}
    for rid, cfg, kind, rd in specs:
        kw = dict(overrides.get(rid, {}))
        kw["corrupt"] = corrupt_map.get(rid)
        text = synth_log(cfg=cfg, kind=kind, rd=rd, **kw)
        path = os.path.join(tmpdir, rid + ".log")
        with open(path, "w") as fh:
            fh.write(text)
        paths[rid] = path
        args.append("%s=%s" % (rid, path))
    return args, paths


def _run_captured(fn, *args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = fn(*args)
    return rc, buf.getvalue()


def cmd_self_test():
    fails = []

    def expect(name, cond):
        print("SELFTEST %s %s" % (name, "PASS" if cond else "FAIL"))
        if not cond:
            fails.append(name)

    good = parse_log(synth_log())
    expect("synth_valid_passes", check_log(good, True, True) == [])
    pts = [(t["pos"], t["ms"]) for t in good["tok"]]
    expect("synth_ols_3.38", abs(ols_slope_us(pts) - 3.38) < 0.005)
    expect("synth_ids_6", summary_ids(good)[5] == 12095)
    expect("synth_first_tok_in_prefill_out", good["tok"][0]["in"] == prefill_out(good))
    for name in ["tok_ok0", "missing_wall", "missing_pfprof", "missing_prefill",
                 "duplicate_prefill", "nan_line", "s12_13_gt_s3", "s15_mismatch",
                 "teardown_rc", "dup_validate", "truncate_tok", "no_stats",
                 "pfprof_residual", "pfprof_slot14", "wall_chunk", "bad_pf_token",
                 "prefill_argmax", "missing_teardown"]:
        d = parse_log(synth_log(name))
        bad = check_log(d, True, True)
        expect("corrupt_" + name + "_fails", len(bad) > 0)
    sf = parse_log(synth_log("summary_flip"))
    rc_cmp, lines_cmp = compare_logs(good, sf)
    expect("corrupt_summary_flip_compare_fails", rc_cmp != 0)
    import copy
    badn = copy.deepcopy(good)
    badn["summary"][0]["n_prompt"] = 6
    rc_cmp2, _ = compare_logs(good, badn)
    expect("compare_nprompt_mismatch_fails", rc_cmp2 != 0)
    bado = copy.deepcopy(good)
    bado["prefill"][0]["out"] = 999
    rc_cmp3, _ = compare_logs(good, bado)
    expect("compare_prefill_out_mismatch_fails", rc_cmp3 != 0)
    expect("compare_equal_passes", compare_logs(good, good)[0] == 0)
    a = list(range(20)); b = list(a); a[6] = 11; b[6] = 13
    expect("lcp_index6", lcp(a, b) == 6)
    w = windows(pts)
    expect("windows_bins", w[0][2] == 27 and w[-1][2] == 256)
    r_ok = pfprof_reconcile({"slots": [1000, 200000, 30000, 400000, 20000, 10000, 150000,
                                       40000, 300000, 20000, 10000, 50000, 250000, 140000,
                                       95000, 15000]}, 1250000)
    expect("reconcile_good", r_ok["errs"] == [])
    r_hi = pfprof_reconcile({"slots": [0, 0, 0, 100, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -15]}, 100)
    expect("reconcile_slot15_negative_life_fails", len(r_hi["errs"]) > 0)
    # malformed / missing / duplicate PFPROF slots
    for bad_slot_line in ["s0=1 s1=2", " ".join("s%d=%d" % (i, i) for i in range(16)) + " s0=9",
                          " ".join("s%d=%d" % (i, i) for i in range(15)) + " s15=x",
                          " ".join("s%d=%d" % (i, i) for i in range(16)) + " s16=1"]:
        try:
            parse_pf_slots(bad_slot_line)
            expect("bad_pf_slots_rejected", False)
        except ValueError:
            expect("bad_pf_slots_rejected", True)

    # --- full report positive + corruption synthetic tests ---
    import tempfile
    tmpbase = tempfile.mkdtemp(prefix="a1-analyze-selftest-", dir=os.environ.get("TMPDIR"))
    args, paths = _write_synth_suite(tmpbase)
    rc, out = _run_captured(cmd_report, args)
    expect("report_positive_passes", rc == 0 and "REPORT_PASS" in out)
    expect("report_has_fm_and_lifecycle", "FM fmt=" in out and "LIFECYCLE rid=" in out and "REPEAT R10" in out)
    # positive report with predeclared a3 (required only when spread >10%): not needed here
    for cname, cmap in [
        ("report_missing_pfprof_slots", {"R09": "pfprof_missing_slot"}),
        ("report_malformed_pfprof_token", {"R09": "bad_pf_token"}),
        ("report_missing_pfprof_line", {"R09": "missing_pfprof"}),
        ("report_duplicate_pfprof_slot", {"R10": "pfprof_duplicate_slot"}),
    ]:
        td = tempfile.mkdtemp(prefix=cname + "-", dir=os.environ.get("TMPDIR"))
        cargs, _ = _write_synth_suite(td, corrupt_map=cmap)
        rc, out = _run_captured(cmd_report, cargs)
        expect(cname + "_fails", rc != 0 and "REPORT_FAIL" in out)
    # full report ids mismatch corruption
    td = tempfile.mkdtemp(prefix="report-ids-", dir=os.environ.get("TMPDIR"))
    bad_ids = P32 + [374] + [1000 + i for i in range(991)] + [9998]
    cargs, _ = _write_synth_suite(td, overrides={"R02": {"ids_override": bad_ids}})
    rc, out = _run_captured(cmd_report, cargs)
    expect("report_ids_mismatch_fails", rc != 0 and "ids_mismatch" in out)
    # full report PF overhead corruption (>5%)
    td = tempfile.mkdtemp(prefix="report-overhead-", dir=os.environ.get("TMPDIR"))
    cargs, _ = _write_synth_suite(
        td, overrides={"R09": {"dsp_ticks": 13800000, "slot_scale": 11}})
    rc, out = _run_captured(cmd_report, cargs)
    expect("report_pf_overhead_stop_fails", rc != 0 and "PF_OVERHEAD_STOP" in out)

    # --- overhead positive + corruption ---
    td = tempfile.mkdtemp(prefix="overhead-", dir=os.environ.get("TMPDIR"))
    pf_p = os.path.join(td, "pf.log"); up_p = os.path.join(td, "up.log")
    open(pf_p, "w").write(synth_log(cfg="bf16-p5", kind="pfprof", dsp_ticks=1250000))
    open(up_p, "w").write(synth_log(cfg="bf16-p5", kind="unprof", dsp_ticks=1250000))
    rc, out = _run_captured(cmd_overhead, pf_p, up_p)
    expect("overhead_positive_passes", rc == 0 and "PF_OVERHEAD" in out and "STOP" not in out)
    up_bad = os.path.join(td, "up_bad.log")
    open(up_bad, "w").write(synth_log(cfg="bf16-p5", kind="unprof", dsp_ticks=1150000))
    rc, out = _run_captured(cmd_overhead, pf_p, up_bad)
    expect("overhead_gt5_corrupt_fails", rc == 1 and "PF_OVERHEAD_STOP" in out)
    up_flag = os.path.join(td, "up_flag.log")
    open(up_flag, "w").write(synth_log(cfg="bf16-p5", kind="unprof", dsp_ticks=1208000))
    rc, out = _run_captured(cmd_overhead, pf_p, up_flag)
    expect("overhead_3to5_flag_passes", rc == 0 and "PF_OVERHEAD_FLAG" in out)

    # --- deviation positive + corruption ---
    td = tempfile.mkdtemp(prefix="deviation-", dir=os.environ.get("TMPDIR"))
    cred_p = os.path.join(td, "cred.log"); cand_p = os.path.join(td, "cand.log")
    open(cred_p, "w").write(synth_log(cfg="bf16-p5", kind="cred", dsp_ticks=1250000))
    open(cand_p, "w").write(synth_log(cfg="bf16-p5", kind="unprof", dsp_ticks=1250000))
    rc, out = _run_captured(cmd_deviation, cand_p, cred_p)
    expect("deviation_positive_passes", rc == 0 and "timing_dev" in out)
    cand_pf = os.path.join(td, "cand_pf.log")
    open(cand_pf, "w").write(synth_log(cfg="bf16-p5", kind="unprof", dsp_ticks=1650000))
    rc, out = _run_captured(cmd_deviation, cand_pf, cred_p)
    expect("deviation_prefill_corrupt_fails", rc == 1 and "TIMING_DEVIATION_FLAG" in out)
    cand_g = os.path.join(td, "cand_g.log")
    open(cand_g, "w").write(synth_log(cfg="bf16-p5", kind="unprof", dsp_ticks=1250000, gen_add_ms=2.0))
    rc, out = _run_captured(cmd_deviation, cand_g, cred_p)
    expect("deviation_gen_corrupt_fails", rc == 1 and "TIMING_DEVIATION_FLAG" in out)

    # --- need-a3 positive + corruption ---
    td = tempfile.mkdtemp(prefix="needa3-", dir=os.environ.get("TMPDIR"))
    pairs = []
    for rid, cfg, kind, rd in [("R01", "bf16-p32", "unprof", "a1"),
                               ("R02", "bf16-p32", "unprof", "a2"),
                               ("R03", "q8-p32", "unprof", "a1"),
                               ("R04", "q8-p32", "unprof", "a2"),
                               ("R05", "bf16-p5", "unprof", "a1"),
                               ("R06", "bf16-p5", "unprof", "a2"),
                               ("R07", "q8-p5", "unprof", "a1"),
                               ("R08", "q8-p5", "unprof", "a2")]:
        pth = os.path.join(td, rid + ".log")
        open(pth, "w").write(synth_log(cfg=cfg, kind=kind, rd=rd))
        pairs.append("%s=%s" % (rid, pth))
    rc, out = _run_captured(cmd_need_a3, pairs)
    expect("need_a3_none_positive", rc == 0 and "A3_NONE" in out)
    pairs_bad = list(pairs)
    r2p = os.path.join(td, "R02_big.log")
    open(r2p, "w").write(synth_log(cfg="bf16-p32", kind="unprof", rd="a2", dsp_ticks=16000000))
    pairs_bad[1] = "R02=" + r2p
    rc, out = _run_captured(cmd_need_a3, pairs_bad)
    expect("need_a3_triggered_corrupt", rc == 0 and "A3_NEEDED R01a3" in out)
    rc, out = _run_captured(cmd_need_a3, pairs[:-1])
    expect("need_a3_missing_rc2", rc == 2 and "NEED_A3_ERROR" in out)

    print("SELF_TEST_%s" % ("PASS" if not fails else "FAIL %s" % ",".join(fails)))
    return 1 if fails else 0

def main(argv):
    if len(argv) < 2:
        print(__doc__); return 2
    cmd = argv[1]
    if cmd == "ols" and len(argv) > 2:
        return cmd_ols(argv[2:])
    if cmd == "check" and len(argv) > 2:
        req_wall = "--require-wall" in argv
        req_pf = "--require-pfprof" in argv
        prompt = None
        rest = []
        i = 2
        while i < len(argv):
            if argv[i] == "--require-wall" or argv[i] == "--require-pfprof":
                i += 1
            elif argv[i] == "--prompt":
                if i + 1 >= len(argv):
                    print("usage: check LOG [--require-wall] [--require-pfprof] [--prompt CSV]"); return 2
                try:
                    prompt = [int(x) for x in argv[i + 1].split(",")]
                except ValueError:
                    print("bad --prompt CSV"); return 2
                i += 2
            else:
                rest.append(argv[i]); i += 1
        if len(rest) != 1 or not prompt and "--prompt" in argv:
            print("usage: check LOG [--require-wall] [--require-pfprof] [--prompt CSV]"); return 2
        return cmd_check(rest[0], req_wall, req_pf, prompt)
    if cmd == "compare" and len(argv) == 4:
        return cmd_compare(argv[2], argv[3])
    if cmd == "pfprof" and len(argv) == 3:
        return cmd_pfprof(argv[2])
    if cmd == "deviation" and len(argv) == 4:
        return cmd_deviation(argv[2], argv[3])
    if cmd == "overhead" and len(argv) == 4:
        return cmd_overhead(argv[2], argv[3])
    if cmd == "need-a3" and len(argv) > 2:
        return cmd_need_a3(argv[2:])
    if cmd == "report" and len(argv) > 2:
        return cmd_report(argv[2:])
    if cmd == "self-test" and len(argv) == 2:
        return cmd_self_test()
    print(__doc__); return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
