#!/usr/bin/python3
"""A1-1 r3 M3 byte-diff tool.

Ranges (from the a1-profile design note): compare [0, raw_act_off) and
[raw_out_off, s_size); allowance is ONLY [raw_resid_off, raw_resid_off+128).
Offsets are parsed from plan header.bin, never hardcoded values.
Header word indices follow struct sc3_header field order in
sc3_session_layout.h (all u32): s_size=4, header_bytes=5,
raw_act_off=1135, raw_out_off=1136, raw_resid_off=1137
(24 prefix words + 197*5 desc words = 1009; +28*4 norm words = 1121;
+out_norm=1121; then 16 region words starting kv_table_off=1122 ...
raw_resid_off=1137; total 1186 words = 4744 B).

Commands: diff HEADER ORACLE_DUMPS CAND_DUMPS | --self-test
Position sets in oracle and candidate must be identical (extras rejected).
Exit: 0 pass (0 forbidden diffs), 1 forbidden diffs/missing/size/set, 2 usage.
"""
import os
import re
import struct
import sys

IDX_S_SIZE = 4
IDX_HEADER_BYTES = 5
IDX_RAW_ACT = 1135
IDX_RAW_OUT = 1136
IDX_RAW_RESID = 1137
ALLOWANCE = 128
POS_RE = re.compile(r"^pos\d+$")


def parse_header(path):
    with open(path, "rb") as fh:
        data = fh.read()
    if len(data) < 4744:
        raise ValueError("header too small %d" % len(data))
    w = struct.unpack("<1186I", data[:4744])
    if w[IDX_HEADER_BYTES] != 4744:
        raise ValueError("header_bytes=%d expect 4744" % w[IDX_HEADER_BYTES])
    h = {"s_size": w[IDX_S_SIZE], "raw_act": w[IDX_RAW_ACT],
         "raw_out": w[IDX_RAW_OUT], "raw_resid": w[IDX_RAW_RESID]}
    if not (0 < h["raw_act"] < h["raw_out"] < h["raw_resid"] < h["s_size"]):
        raise ValueError("offset order invalid %s" % h)
    if h["raw_resid"] + ALLOWANCE > h["s_size"]:
        raise ValueError("allowance exceeds s_size %s" % h)
    return h


def compare_bytes(a, b, raw_act, raw_out, raw_resid):
    if len(a) != len(b):
        raise ValueError("size mismatch %d vs %d" % (len(a), len(b)))
    pre = allow = post = gap = 0
    lo, hi = raw_resid, raw_resid + ALLOWANCE
    for i in range(len(a)):
        if a[i] == b[i]:
            continue
        if i < raw_act:
            pre += 1
        elif i < raw_out:
            gap += 1  # [raw_act, raw_out) is outside compared ranges
        elif lo <= i < hi:
            allow += 1
        else:
            post += 1
    return {"pre": pre, "allow": allow, "post": post, "gap_ignored": gap,
            "forbidden": pre + post}


def compare_position_sets(oracle_positions, cand_positions):
    """Return (ok, missing, extra). Position sets must be identical."""
    os_ = set(oracle_positions)
    cs_ = set(cand_positions)
    missing = sorted(os_ - cs_)
    extra = sorted(cs_ - os_)
    return (not missing and not extra), missing, extra


def list_positions(d):
    return sorted(x for x in os.listdir(d)
                  if POS_RE.match(x) and os.path.isdir(os.path.join(d, x)))


def cmd_diff(header_path, oracle_dir, cand_dir):
    if not header_path or not oracle_dir or not cand_dir:
        print("BYTE_DIFF_ERROR usage"); return 2
    try:
        h = parse_header(header_path)
    except Exception as e:
        print("BYTE_DIFF_ERROR header %s" % e); return 1
    if not os.path.isdir(oracle_dir):
        print("BYTE_DIFF_ERROR oracle dir missing %s" % oracle_dir); return 1
    if not os.path.isdir(cand_dir):
        print("BYTE_DIFF_ERROR candidate dir missing %s" % cand_dir); return 1
    print("header s_size=%d raw_act=%d raw_out=%d raw_resid=%d allowance=[%d,%d)"
          % (h["s_size"], h["raw_act"], h["raw_out"], h["raw_resid"],
             h["raw_resid"], h["raw_resid"] + ALLOWANCE))
    try:
        opos = list_positions(oracle_dir)
        cpos = list_positions(cand_dir)
    except Exception as e:
        print("BYTE_DIFF_ERROR listdir %s" % e); return 1
    ok_sets, missing, extra = compare_position_sets(opos, cpos)
    if not ok_sets:
        print("POSITION_SET_MISMATCH oracle=%s cand=%s missing=%s extra=%s"
              % (opos, cpos, missing, extra))
        return 1
    if not opos:
        print("BYTE_DIFF_ERROR no pos dirs"); return 1
    tot_forbidden = tot_allow = tot_gap = 0
    rc = 0
    for pos in opos:
        pa = os.path.join(oracle_dir, pos, "S.bin")
        pb = os.path.join(cand_dir, pos, "S.bin")
        if not (os.path.isfile(pa) and os.path.isfile(pb)):
            print("%s MISSING oracle=%s cand=%s" % (pos, pa, pb)); rc = 1; continue
        with open(pa, "rb") as fh:
            a = fh.read()
        with open(pb, "rb") as fh:
            b = fh.read()
        if len(a) != h["s_size"] or len(b) != h["s_size"]:
            print("%s SIZE_MISMATCH oracle=%d cand=%d s_size=%d"
                  % (pos, len(a), len(b), h["s_size"])); rc = 1; continue
        r = compare_bytes(a, b, h["raw_act"], h["raw_out"], h["raw_resid"])
        tot_forbidden += r["forbidden"]
        tot_allow += r["allow"]
        tot_gap += r["gap_ignored"]
        print("%s pre=%d allow=%d post=%d gap_ignored=%d forbidden=%d"
              % (pos, r["pre"], r["allow"], r["post"], r["gap_ignored"], r["forbidden"]))
        if r["forbidden"]:
            rc = 1
    print("TOTAL forbidden=%d allow=%d gap_ignored=%d positions=%d"
          % (tot_forbidden, tot_allow, tot_gap, len(opos)))
    print("BYTE_DIFF_%s" % ("FAIL" if rc else "PASS"))
    return rc


def cmd_self_test():
    fails = []

    def expect(name, cond):
        print("SELFTEST %s %s" % (name, "PASS" if cond else "FAIL"))
        if not cond:
            fails.append(name)

    size = 4000; raw_act = 1000; raw_out = 2000; raw_resid = 3000
    base = bytearray((i * 7) & 0xFF for i in range(size))

    def mutated(idx):
        b = bytearray(base); b[idx] ^= 0xFF; return bytes(b)

    def forb(idx):
        return compare_bytes(bytes(base), mutated(idx), raw_act, raw_out, raw_resid)["forbidden"]

    expect("identical_zero", compare_bytes(bytes(base), bytes(base), raw_act, raw_out, raw_resid)["forbidden"] == 0)
    expect("flip_rawact_minus1_forbidden", forb(raw_act - 1) == 1)
    expect("flip_rawact_gap_ignored", forb(raw_act) == 0)
    expect("flip_rawout_minus1_gap", forb(raw_out - 1) == 0)
    expect("flip_rawout_forbidden", forb(raw_out) == 1)
    expect("flip_resid_plus127_allowed", forb(raw_resid + 127) == 0)
    expect("flip_resid_allowed_count", compare_bytes(bytes(base), mutated(raw_resid + 127), raw_act, raw_out, raw_resid)["allow"] == 1)
    expect("flip_resid_plus128_forbidden", forb(raw_resid + 128) == 1)
    expect("flip_last_forbidden", forb(size - 1) == 1)
    try:
        compare_bytes(b"x" * 10, b"x" * 11, 2, 4, 6)
        expect("size_mismatch_raises", False)
    except ValueError:
        expect("size_mismatch_raises", True)
    ok, miss, extra = compare_position_sets(["pos0", "pos1"], ["pos0", "pos1"])
    expect("pos_sets_identical_ok", ok and not miss and not extra)
    ok, miss, extra = compare_position_sets(["pos0", "pos1"], ["pos0", "pos1", "pos2"])
    expect("pos_sets_extra_rejected", (not ok) and extra == ["pos2"] and not miss)
    ok, miss, extra = compare_position_sets(["pos0", "pos1"], ["pos0"])
    expect("pos_sets_missing_rejected", (not ok) and miss == ["pos1"] and not extra)
    print("SELF_TEST_%s" % ("PASS" if not fails else "FAIL %s" % ",".join(fails)))
    return 1 if fails else 0


def main(argv):
    if len(argv) == 5 and argv[1] == "diff":
        return cmd_diff(argv[2], argv[3], argv[4])
    if len(argv) == 2 and argv[1] == "--self-test":
        return cmd_self_test()
    print("usage: %s diff HEADER ORACLE_DUMPS CAND_DUMPS | --self-test" % argv[0])
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
