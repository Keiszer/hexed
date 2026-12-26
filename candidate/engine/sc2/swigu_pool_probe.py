#!/usr/bin/python3
# Host-only dev parser for the SWIGPOOL1 Branch B pool dev publish.
# Magic 0x535749504F4F4C31 ("SWIGPOOL1"). Slots (16 x u64, from the host
# SC3LIVE_PFPROF s0..s15 line):
#   0 magic; 1 wake_sum ticks; 2 wake_windows; 3 cal_sum; 4 cal_count (2000);
#   5 pool_fallbacks; 6 tier_a; 7 tier_b; 8 pool_windows; 9 pool_elems;
#   10 slot8_wall ticks (pre-overwrite pfprof[8]); 11 pf_swiglu_fallbacks;
#   12 last_n elems; 13 sig_built; 14 pool_created; 15 reserved 0.
# Usage:
#   swigu_pool_probe.py parse LOG --mode wake --m 32
#   swigu_pool_probe.py parse LOG --mode nc-b1 | --mode nc-b2
#   swigu_pool_probe.py --self-test
# Exit: 0 = PASS, 1 = REJECT (validation), 2 = usage/parse error.
import re
import sys

MAGIC = 0x535749504F4F4C31
MAGIC_NAME = "SWIGPOOL1"
TICKS_PER_MS = 19200.0
PF_RE = re.compile(
    r"^SC3LIVE_PFPROF pos0=(\d+) M=(\d+)((?: s\d+=\d+)+)\s*$", re.M)


class PoolReject(Exception):
    pass


def parse_pf_lines(text):
    lines = []
    for m in PF_RE.finditer(text):
        pos0 = int(m.group(1)); mm = int(m.group(2))
        slots = [0] * 16
        for k, v in re.findall(r"s(\d+)=(\d+)", m.group(3)):
            slots[int(k)] = int(v)
        lines.append({"pos0": pos0, "M": mm, "slots": slots})
    return lines


def select_line(text, mode, mm):
    lines = parse_pf_lines(text)
    if not lines:
        raise PoolReject("no SC3LIVE_PFPROF lines")
    if mode == "wake":
        cand = [x for x in lines if x["M"] == mm]
        if not cand:
            raise PoolReject("no PFPROF line with M=%d (have %s)"
                             % (mm, [x["M"] for x in lines]))
        return cand[-1]
    return lines[0]


def validate(slots, mode, mm):
    if slots[0] != MAGIC:
        raise PoolReject("bad magic 0x%x want 0x%x (%s)"
                         % (slots[0] & 0xFFFFFFFFFFFFFFFF, MAGIC, MAGIC_NAME))
    if slots[15] != 0:
        raise PoolReject("slot15 reserved nonzero: %d" % slots[15])
    if slots[4] != 2000:
        raise PoolReject("cal_count=%d want 2000" % slots[4])
    if slots[3] <= 0:
        raise PoolReject("cal_sum=%d want >0" % slots[3])
    if slots[13] != 1:
        raise PoolReject("sig_built=%d want 1" % slots[13])
    if slots[14] != 7:
        raise PoolReject("pool_created=%d want 7 (8-thread wake/NC builds)" % slots[14])
    if mode == "wake":
        if slots[2] != 28:
            raise PoolReject("wake_windows=%d want 28" % slots[2])
        if slots[1] <= 0:
            raise PoolReject("wake_sum=%d want >0" % slots[1])
        if slots[5] != 0 or slots[6] != 0 or slots[7] != 0 or slots[11] != 0:
            raise PoolReject("wake fallbacks nonzero fb=%d a=%d b=%d pf=%d"
                             % (slots[5], slots[6], slots[7], slots[11]))
        if slots[12] != mm * 6144:
            raise PoolReject("last_n=%d want %d (M=%d)" % (slots[12], mm * 6144, mm))
        if mm >= 5:
            if slots[8] != 28:
                raise PoolReject("pool_windows=%d want 28 at M=%d" % (slots[8], mm))
        else:
            if slots[8] != 0:
                raise PoolReject("pool_windows=%d want 0 below threshold (M=%d)" % (slots[8], mm))
    elif mode == "nc-b1":
        if slots[6] != 28 or slots[7] != 0:
            raise PoolReject("nc-b1 tier_a=%d tier_b=%d want 28/0" % (slots[6], slots[7]))
        if slots[5] != 28 or slots[11] != 28:
            raise PoolReject("nc-b1 fallbacks pool=%d pf=%d want 28/28" % (slots[5], slots[11]))
        if slots[8] != 0 or slots[1] != 0 or slots[2] != 0:
            raise PoolReject("nc-b1 windows/wake nonzero win=%d wake=%d/%d" % (slots[8], slots[1], slots[2]))
        if slots[12] != 32 * 6144:
            raise PoolReject("nc-b1 last_n=%d want %d" % (slots[12], 32 * 6144))
    elif mode == "nc-b2":
        if slots[7] != 28 or slots[6] != 0:
            raise PoolReject("nc-b2 tier_a=%d tier_b=%d want 0/28" % (slots[6], slots[7]))
        if slots[5] != 28 or slots[11] != 28:
            raise PoolReject("nc-b2 fallbacks pool=%d pf=%d want 28/28" % (slots[5], slots[11]))
        if slots[8] != 0 or slots[1] != 0 or slots[2] != 0:
            raise PoolReject("nc-b2 windows/wake nonzero win=%d wake=%d/%d" % (slots[8], slots[1], slots[2]))
        if slots[12] != 32 * 6144:
            raise PoolReject("nc-b2 last_n=%d want %d" % (slots[12], 32 * 6144))
    else:
        raise PoolReject("unknown mode %s" % mode)


def corrected_wake_ms(slots):
    mean_pair = slots[3] / float(slots[4])
    corr_ticks = slots[1] - slots[2] * mean_pair
    return corr_ticks, corr_ticks / TICKS_PER_MS


def report(slots, mode, mm, path):
    corr_ticks, corr_ms = corrected_wake_ms(slots)
    raw_ms = slots[1] / TICKS_PER_MS
    slot8_ms = slots[10] / TICKS_PER_MS
    for i, v in enumerate(slots):
        print("POOLPROBE_SLOT %d %d %.3f" % (i, v, v / TICKS_PER_MS))
    print("SWIGU_POOL_PASS mode=%s m=%d wake_raw_ms=%.3f wake_corr_ms=%.3f "
          "wake_corr_ticks=%.3f wake_windows=%d pool_windows=%d pool_elems=%d "
          "tier_a=%d tier_b=%d fallbacks=%d slot8_ms=%.3f last_n=%d"
          % (mode, mm, raw_ms, corr_ms, corr_ticks, slots[2], slots[8],
             slots[9], slots[6], slots[7], slots[5], slot8_ms, slots[12]))
    return 0


def make_text(slots, mm):
    s = " ".join("s%d=%d" % (i, v) for i, v in enumerate(slots))
    return "SC3LIVE_PFPROF pos0=0 M=%d %s\n" % (mm, s)


def self_test():
    # wake M32 good
    good = [MAGIC, 100000, 28, 100, 2000, 0, 0, 0, 28, 196608, 800000, 0,
            196608, 1, 7, 0]
    validate(good, "wake", 32)
    sel = select_line(make_text(good, 32), "wake", 32)
    assert sel["slots"] == good
    # wake M1 good (below threshold: pool_windows 0)
    m1 = list(good); m1[8] = 0; m1[9] = 0; m1[12] = 6144
    validate(m1, "wake", 1)
    # nc-b1 good
    b1 = [MAGIC, 0, 0, 100, 2000, 28, 28, 0, 0, 0, 11000000, 28,
          196608, 1, 7, 0]
    validate(b1, "nc-b1", 32)
    b2 = list(b1); b2[6] = 0; b2[7] = 28
    validate(b2, "nc-b2", 32)

    def expect_reject(label, slots, mode, mm=None):
        try:
            validate(slots, mode, 32 if mm is None else mm)
        except PoolReject:
            print("SELFTEST_REJECT_OK %s" % label)
            return
        raise AssertionError("expected reject: %s" % label)

    bad = list(good); bad[0] ^= 1; expect_reject("magic", bad, "wake")
    bad = list(good); bad[15] = 1; expect_reject("reserved15", bad, "wake")
    bad = list(good); bad[8] = 27; expect_reject("windows27", bad, "wake")
    bad = list(b1); bad[7] = 28; expect_reject("b1-tierb", bad, "nc-b1")
    bad = list(b2); bad[6] = 28; expect_reject("b2-tiera", bad, "nc-b2")
    bad = list(m1); bad[8] = 28; expect_reject("m1-windows", bad, "wake", mm=1)
    print("SWIGU_POOL_SELFTEST_PASS")


def main(argv):
    if len(argv) >= 2 and argv[1] == "--self-test":
        self_test()
        return 0
    if len(argv) < 3 or argv[1] != "parse":
        print("usage: swigu_pool_probe.py parse LOG --mode wake|nc-b1|nc-b2 [--m N] | --self-test")
        return 2
    path = argv[2]
    mode = None; mm = 32; i = 3
    while i < len(argv):
        if argv[i] == "--mode" and i + 1 < len(argv):
            mode = argv[i + 1]; i += 2
        elif argv[i] == "--m" and i + 1 < len(argv):
            mm = int(argv[i + 1]); i += 2
        else:
            print("bad arg %s" % argv[i]); return 2
    if mode not in ("wake", "nc-b1", "nc-b2"):
        print("bad --mode %s" % mode); return 2
    try:
        text = open(path, errors="strict").read()
    except Exception as e:
        print("POOLPROBE_FAIL io %s" % e); return 2
    try:
        line = select_line(text, mode, mm)
        validate(line["slots"], mode, mm)
    except PoolReject as e:
        print("POOLPROBE_REJECT %s" % e)
        return 1
    return report(line["slots"], mode, mm, path)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
