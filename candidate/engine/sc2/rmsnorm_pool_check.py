#!/usr/bin/env python3
"""Host-only RMSNorm pool dev probe parser (never compiled in).

Parses SC3LIVE_PFPROF slot lines and SC3LIVE_SUMMARY lines from dev
probe logs. Clean PFPROF builds publish the validated 16 slots; CHECK
and FORCE builds publish magic 0x524D53504F4F4C31 overwrites:

CHECK layout (ticks unless noted):
  0 magic; 1 s1+s6 wall; 2 tid rows tid0..4 (12b each);
  3 seg_guard; 4 seg_dispatch; 5 seg_mainslice; 6 seg_donespin;
  7 seg_unlock; 8 seg_quiesce;
  9 windows | rows<<32; 10 tier_a | tier_b<<32;
  11 synth_mm | synth_checked<<32; 12 real_mm | real_checked<<32;
  13 real_first_packed | nonfin_mm<<32;
  14 nonfin_checked | wrongassoc_mm<<32;
  15 tid rows tid5..7 (12b each) | fbshape<<48

FORCE layout:
  0 magic; 1 s1+s6 wall; 2 windows; 3 rows; 4 tier_a; 5 tier_b;
  6 seg_guard; 7 seg_dispatch; 8 seg_mainslice; 9 seg_donespin;
  10 seg_unlock; 11 seg_quiesce; 12..15 zero

Usage:
  rmsnorm_pool_check.py parse LOG...
  rmsnorm_pool_check.py devanalysis EVDIR
  rmsnorm_pool_check.py --selftest
"""
import hashlib
import re
import sys

MAGIC = 0x524D53504F4F4C31
MAGIC2 = 0x524D53504F4F4C32  # dev2 CHECK publish v2 (sections+locators)
TICKS_PER_MS = 19200.0

RE_PFPROF = re.compile(r"^SC3LIVE_PFPROF pos0=(\d+) M=(\d+) (.+)$")
RE_SUMMARY = re.compile(
    r"^SC3LIVE_SUMMARY n_prompt=(\d+) n_gen=(\d+) prompt_ms=([\d.]+) "
    r"gen_mean_ms=([\d.]+) gen_tok_s=([\d.]+) ids=([0-9,]*)\s*$")
RE_SLOT = re.compile(r"^s(\d+)=(-?\d+)$")


def parse_log(path):
    slots = None
    summary_ids = None
    prompt_ms = None
    with open(path, "r", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            m = RE_PFPROF.match(line)
            if m:
                vals = {}
                ok = True
                for tok in m.group(3).split():
                    sm = RE_SLOT.match(tok)
                    if not sm:
                        ok = False
                        break
                    vals[int(sm.group(1))] = int(sm.group(2))
                if ok and len(vals) == 16:
                    slots = [vals[i] for i in range(16)]
                continue
            m = RE_SUMMARY.match(line)
            if m:
                summary_ids = m.group(6)
                prompt_ms = float(m.group(3))
    return {"slots": slots, "ids": summary_ids, "prompt_ms": prompt_ms}


def ids_sha(ids):
    if ids is None:
        return None
    return hashlib.sha256(ids.encode()).hexdigest()


def lo32(v):
    return v & 0xFFFFFFFF


def hi32(v):
    return (v >> 32) & 0xFFFFFFFF


def decode_check(s):
    tids = [0] * 8
    for t in range(5):
        tids[t] = (s[2] >> (12 * t)) & 0xFFF
    for t in range(5, 8):
        tids[t] = (s[15] >> (12 * (t - 5))) & 0xFFF
    first = lo32(s[13])
    return {
        "kind": "check",
        "wall_s1s6_ms": s[1] / TICKS_PER_MS,
        "tid_rows": tids,
        "seg_guard_ms": s[3] / TICKS_PER_MS,
        "seg_dispatch_ms": s[4] / TICKS_PER_MS,
        "seg_mainslice_ms": s[5] / TICKS_PER_MS,
        "seg_donespin_ms": s[6] / TICKS_PER_MS,
        "seg_unlock_ms": s[7] / TICKS_PER_MS,
        "seg_quiesce_ms": s[8] / TICKS_PER_MS,
        "windows": lo32(s[9]),
        "rows": hi32(s[9]),
        "tier_a": lo32(s[10]),
        "tier_b": hi32(s[10]),
        "synth_mm": lo32(s[11]),
        "synth_checked": hi32(s[11]),
        "real_mm": lo32(s[12]),
        "real_checked": hi32(s[12]),
        "real_first": first,
        "real_first_layer": first & 0x3F if first != 0xFFFFFFFF else None,
        "real_first_slot": (first >> 6) & 1 if first != 0xFFFFFFFF else None,
        "real_first_row": (first >> 7) & 0x3F if first != 0xFFFFFFFF else None,
        "real_first_i": (first >> 13) & 0x7FF if first != 0xFFFFFFFF else None,
        "nonfin_mm": hi32(s[13]),
        "nonfin_checked": lo32(s[14]),
        "wrongassoc_mm": hi32(s[14]),
        "fbshape": (s[15] >> 48) & 0xFFFF,
    }


def decode_check2(s):
    tids = [0] * 8
    for t in range(5):
        tids[t] = (s[2] >> (12 * t)) & 0xFFF
    for t in range(5, 8):
        tids[t] = (s[15] >> (12 * (t - 5))) & 0xFFF
    secs = [(s[11] >> (12 * k)) & 0xFFF for k in range(5)]
    first = s[13] & 0x3FFFFF
    return {
        "kind": "check",
        "wall_s1s6_ms": s[1] / TICKS_PER_MS,
        "tid_rows": tids,
        "seg_guard_ms": (s[3] / TICKS_PER_MS if lo32(s[12]) == 0 else None),
        "seg_dispatch_ms": s[4] / TICKS_PER_MS,
        "seg_mainslice_ms": s[5] / TICKS_PER_MS,
        "seg_donespin_ms": s[6] / TICKS_PER_MS,
        "seg_unlock_ms": s[7] / TICKS_PER_MS,
        "seg_quiesce_ms": s[8] / TICKS_PER_MS,
        "windows": lo32(s[9]),
        "rows": hi32(s[9]),
        "tier_a": lo32(s[10]),
        "tier_b": hi32(s[10]),
        "synth_mm": sum(secs),
        "synth_sections": secs,  # row,direct,wrongoracle,offset,bnd (sat 4095)
        "synth_checked": (s[13] >> 22) & 0xFFFFF,
        "synth_first_section": first & 7 if first != 0x3FFFFF else None,
        "synth_first_case": (first >> 3) & 0xFF if first != 0x3FFFFF else None,
        "synth_first_i": (first >> 11) & 0x7FF if first != 0x3FFFFF else None,
        "synth_first_prod_bits": lo32(s[14]),
        "real_mm": lo32(s[12]),
        "real_checked": hi32(s[12]),
        "real_first_layer": (s[3] & 0x3F) if lo32(s[12]) else None,
        "real_first_slot": ((s[3] >> 6) & 1) if lo32(s[12]) else None,
        "real_first_row": ((s[3] >> 7) & 0x3F) if lo32(s[12]) else None,
        "real_first_i": ((s[3] >> 13) & 0x7FF) if lo32(s[12]) else None,
        "nonfin_checked": (s[13] >> 42) & 0x3FFF,
        "nonfin_mm": (s[13] >> 56) & 0xFF,
        "wrongassoc_mm": hi32(s[14]),
        "fbshape": (s[15] >> 48) & 0xFFFF,
    }

def decode_force(s):
    return {
        "kind": "force",
        "wall_s1s6_ms": s[1] / TICKS_PER_MS,
        "windows": s[2],
        "rows": s[3],
        "tier_a": s[4],
        "tier_b": s[5],
        "seg_guard_ms": s[6] / TICKS_PER_MS,
        "seg_dispatch_ms": s[7] / TICKS_PER_MS,
        "seg_mainslice_ms": s[8] / TICKS_PER_MS,
        "seg_donespin_ms": s[9] / TICKS_PER_MS,
        "seg_unlock_ms": s[10] / TICKS_PER_MS,
        "seg_quiesce_ms": s[11] / TICKS_PER_MS,
    }


def describe(tag, path):
    d = parse_log(path)
    out = {"tag": tag, "path": path, "ids_sha": ids_sha(d["ids"]),
           "prompt_ms": d["prompt_ms"]}
    s = d["slots"]
    if s is None:
        out["kind"] = "none"
    elif s[0] == MAGIC2:
        out.update(decode_check2(s))
    elif s[0] == MAGIC:
        out.update(decode_check(s) if tag.find("check") >= 0 else decode_force(s))
    else:
        out["kind"] = "clean"
        out["s1_ms"] = s[1] / TICKS_PER_MS
        out["s6_ms"] = s[6] / TICKS_PER_MS
        out["s1s6_ms"] = (s[1] + s[6]) / TICKS_PER_MS
        out["slot8_ms"] = s[8] / TICKS_PER_MS
    return out


def mean(xs):
    return sum(xs) / len(xs)


def devanalysis(ev):
    def log(tag):
        return "%s/%s/probe.log" % (ev, tag)

    scalar32 = [describe("scalar", log("dev-q8p32-scalar-a%d" % i)) for i in (1, 2)]
    pool32 = [describe("pool", log("dev-q8p32-pool-a%d" % i)) for i in (1, 2)]
    scalar5 = [describe("scalar5", log("dev-q8p5-scalar-a%d" % i)) for i in (1, 2)]
    pool5 = [describe("pool5", log("dev-q8p5-pool-a%d" % i)) for i in (1, 2)]
    chk_q8 = describe("check", log("dev-q8p32-check-a1"))
    chk_bf = describe("check", log("dev-bf16p32-check-a1"))
    chk_p5 = describe("check", log("dev-q8p5-check-a1"))
    nc1 = describe("force-lockfail", log("dev-q8p32-lockfail-a1"))
    nc2 = describe("force", log("dev-q8p32-timeout-a1"))

    lines = []
    def emit(s):
        lines.append(s)
        print(s)

    sc_c = mean([x["s1s6_ms"] for x in scalar32])
    po_c = mean([x["s1s6_ms"] for x in pool32])
    p_dev = sc_c - po_c
    d1 = scalar32[0]["s1s6_ms"] - pool32[0]["s1s6_ms"]
    d2 = scalar32[1]["s1s6_ms"] - pool32[1]["s1s6_ms"]
    emit("D1 scalar_s1s6_central=%.4f pool_s1s6_central=%.4f P_dev=%.4f "
         "replica_delta1=%.4f replica_delta2=%.4f" % (sc_c, po_c, p_dev, d1, d2))
    emit("D1 scalar_runs=%s pool_runs=%s" % (
        ",".join("%.4f" % x["s1s6_ms"] for x in scalar32),
        ",".join("%.4f" % x["s1s6_ms"] for x in pool32)))
    emit("D1 p5_prompt_scalar_central=%.4f p5_prompt_pool_central=%.4f "
         "p5_delta=%.4f" % (mean([x["prompt_ms"] for x in scalar5]),
                            mean([x["prompt_ms"] for x in pool5]),
                            mean([x["prompt_ms"] for x in scalar5]) -
                            mean([x["prompt_ms"] for x in pool5])))
    for nm, c in (("q8p32", chk_q8), ("bf16p32", chk_bf), ("q8p5", chk_p5)):
        if c.get("kind") != "check":
            emit("D2 %s kind=%s PARSE_FAIL" % (nm, c.get("kind")))
            continue
        emit("D2 %s sections=%s first=sec%s,case%s,i%s,prodbits=%s" % (nm, c.get("synth_sections"), c.get("synth_first_section"), c.get("synth_first_case"), c.get("synth_first_i"), c.get("synth_first_prod_bits")))
        emit("D2 %s wall=%.4f windows=%d rows=%d tier_a=%d tier_b=%d fbshape=%d "
             "synth_mm=%d synth_checked=%d real_mm=%d real_checked=%d "
             "real_first=%s nonfin_mm=%d nonfin_checked=%d wrongassoc_mm=%d "
             "tid_rows=%s seg_guard=%.4f seg_dispatch=%.4f seg_main=%.4f "
             "seg_done=%.4f seg_unlock=%.4f seg_quiesce=%.4f" % (
                 nm, c["wall_s1s6_ms"], c["windows"], c["rows"], c["tier_a"],
                 c["tier_b"], c["fbshape"], c["synth_mm"], c["synth_checked"],
                 c["real_mm"], c["real_checked"],
                 "layer=%s,slot=%s,row=%s,i=%s" % (c["real_first_layer"],
                     c["real_first_slot"], c["real_first_row"], c["real_first_i"])
                 if c["real_first_layer"] is not None else "none",
                 c["nonfin_mm"], c["nonfin_checked"], c["wrongassoc_mm"],
                 ",".join(str(x) for x in c["tid_rows"]),
                 c["seg_guard_ms"], c["seg_dispatch_ms"], c["seg_mainslice_ms"],
                 c["seg_donespin_ms"], c["seg_unlock_ms"], c["seg_quiesce_ms"]))
    ref_ids = scalar32[0]["ids_sha"]
    emit("NC1 windows=%s rows=%s tier_a=%s tier_b=%s wall_s1s6_ms=%.4f "
         "summary_eq_scalar=%s" % (nc1.get("windows"), nc1.get("rows"),
         nc1.get("tier_a"), nc1.get("tier_b"), nc1.get("wall_s1s6_ms", -1),
         nc1["ids_sha"] == ref_ids))
    emit("NC2 windows=%s rows=%s tier_a=%s tier_b=%s wall_s1s6_ms=%.4f "
         "summary_eq_scalar=%s" % (nc2.get("windows"), nc2.get("rows"),
         nc2.get("tier_a"), nc2.get("tier_b"), nc2.get("wall_s1s6_ms", -1),
         nc2["ids_sha"] == ref_ids))
    emit("SUMMARY scalar_a1_sha=%s pool_a1_eq=%s pool_a2_eq=%s check_q8_eq=%s "
         "check_bf_eq=%s" % (ref_ids,
                             pool32[0]["ids_sha"] == ref_ids,
                             pool32[1]["ids_sha"] == ref_ids,
                             chk_q8["ids_sha"] == ref_ids,
                             chk_bf["ids_sha"] == ref_ids))

    d1_pass = p_dev >= 2.0 and d1 >= 1.8 and d2 >= 1.8
    def d2_pass(c, expect_checked, expect_rows, expect_tids):
        if c.get("kind") != "check":
            return False
        return (c["synth_mm"] == 0 and c["synth_checked"] >= 262144 and
                all(v == 0 for v in c.get("synth_sections", [0])) and
                c["real_mm"] == 0 and c["real_checked"] == expect_checked and
                c["nonfin_mm"] == 0 and c["nonfin_checked"] > 0 and
                c["wrongassoc_mm"] > 0 and c["fbshape"] == 2 and
                c["tier_a"] - c["fbshape"] == 0 and c["tier_b"] == 0 and
                c["windows"] == expect_rows // 32 and c["rows"] == expect_rows and
                (not expect_tids or all(x > 0 for x in c["tid_rows"])))
    d2_ok = (d2_pass(chk_q8, 1792 * 2048, 1792, True) and
             d2_pass(chk_bf, 1792 * 2048, 1792, True) and
             chk_p5.get("real_mm") == 0 and
             chk_p5.get("real_checked") == 5 * 56 * 2048)
    # p5 real_checked: 28 layers x 2 slots x 5 rows x 2048 = 573440.
    nc1_pass = (nc1.get("kind") == "force" and nc1["windows"] == 0 and
        nc1["tier_a"] == 56 and nc1["tier_b"] == 0 and
        nc1["ids_sha"] == ref_ids and
        nc1["wall_s1s6_ms"] >= 0.8 * sc_c)
    nc2_pass = (nc2.get("kind") == "force" and nc2["windows"] == 0 and
        nc2["tier_b"] == 56 and nc2["tier_a"] == 0 and
        nc2["ids_sha"] == ref_ids and
        nc2["wall_s1s6_ms"] >= 0.8 * sc_c)
    emit("VERDICT_D1=%s VERDICT_D2=%s VERDICT_NC1=%s VERDICT_NC2=%s" % (
        "PASS" if d1_pass else "FAIL", "PASS" if d2_ok else "FAIL",
        "PASS" if nc1_pass else "FAIL", "PASS" if nc2_pass else "FAIL"))
    return 0


def selftest():
    slots = [0] * 16
    slots[0] = MAGIC
    slots[1] = 130000
    slots[2] = 224 | (224 << 12) | (224 << 24) | (224 << 36) | (224 << 48)
    slots[9] = 56 | (1792 << 32)
    slots[11] = 0 | (300000 << 32)
    slots[12] = 0 | (3670016 << 32)
    slots[13] = 0xFFFFFFFF | (0 << 32)
    slots[14] = 10240 | (123 << 32)
    slots[15] = 224 | (224 << 12) | (224 << 24) | (2 << 48)
    c = decode_check(slots)
    assert c["windows"] == 56 and c["rows"] == 1792, c
    assert c["tid_rows"] == [224] * 8, c
    assert c["synth_checked"] == 300000 and c["real_checked"] == 3670016, c
    assert c["wrongassoc_mm"] == 123 and c["fbshape"] == 2, c
    assert abs(c["wall_s1s6_ms"] - 130000 / TICKS_PER_MS) < 1e-9, c
    # parse round-trip through a PFPROF line
    line = "SC3LIVE_PFPROF pos0=0 M=32 " + " ".join(
        "s%d=%d" % (i, slots[i]) for i in range(16))
    m = RE_PFPROF.match(line)
    assert m, "pfprof regex"
    # v2 round-trip
    s2 = [0] * 16
    s2[0] = MAGIC2
    s2[1] = 130000
    s2[2] = slots[2]
    s2[9] = 56 | (1792 << 32)
    s2[11] = (3) | (4 << 12) | (5 << 24) | (6 << 36) | (7 << 48)
    s2[12] = 0 | (3670016 << 32)
    s2[13] = (2 | (9 << 3) | (1234 << 11)) | (350208 << 22) | (10240 << 42) | (0 << 56)
    s2[14] = 0x3F800000 | (999 << 32)
    s2[15] = 224 | (224 << 12) | (224 << 24) | (2 << 48)
    c2 = decode_check2(s2)
    assert c2["synth_sections"] == [3, 4, 5, 6, 7], c2
    assert c2["synth_mm"] == 25 and c2["synth_checked"] == 350208, c2
    assert c2["synth_first_section"] == 2 and c2["synth_first_case"] == 9, c2
    assert c2["synth_first_i"] == 1234, c2
    assert c2["synth_first_prod_bits"] == 0x3F800000, c2
    assert c2["wrongassoc_mm"] == 999 and c2["nonfin_checked"] == 10240, c2
    assert c2["tid_rows"] == [224] * 8 and c2["fbshape"] == 2, c2
    print("RMSPOOL_CHECK_SELFTEST PASS")
    return 0


def main(argv):
    if len(argv) == 2 and argv[1] == "--selftest":
        return selftest()
    if len(argv) >= 3 and argv[1] == "parse":
        for path in argv[2:]:
            print("%s %s" % (path, describe("check" if "check" in path else "force", path)))
        return 0
    if len(argv) == 3 and argv[1] == "devanalysis":
        return devanalysis(argv[2])
    sys.stderr.write(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
