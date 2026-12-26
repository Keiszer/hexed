#!/usr/bin/env python3
"""Q2-2a negative-leg drivers (host-only plan mutations + plan verify).

Verbs:
  mutate-arena-kind   copy plan dir, patch one arena_table.bin kind word
                      (+ session_plan.tsv #ARENA kind token, keeping the
                      host dual-lock consistent)
  mutate-fill         copy plan dir, drop one arena_fill.tsv #FILL row
                      whose name= matches, or patch its arena_id token
  flags15-zerotail    copy plan-moeext, patch ma_flags 31->15 and zero
                      moe_tab_off/moe_n_layers (header.bin + #HEADER row)
  verify-moeext       assert plan-moeext tokens: kinds [0,1,1,1,2],
                      ma_flags=31 ma_pd_id=0 ma_n_pds=1, and every #DESC
                      has a #FILL row with fill_arena == arena_id.
Each mutate verb refuses if out-dir pre-exists.  Table/desc/flags
mutations for the carried legs reuse the sc3_q2_negative.py.
"""
import argparse
import os
import shutil
import struct
import sys

PLAN_FILES = ["header.bin", "session_plan.tsv", "arena_table.bin",
              "kv_table.bin", "trig.bin", "arena_fill.tsv", "moe_table.bin"]


def refuse(field, detail):
    print(f"SC3Q22ANEG_REFUSE field={field} detail={detail}")
    sys.exit(2)


def copy_plan(src, dst):
    if os.path.exists(dst):
        refuse("out_dir", f"preexisting {dst}")
    os.makedirs(dst)
    for fn in PLAN_FILES:
        p = os.path.join(src, fn)
        if os.path.exists(p):
            shutil.copyfile(p, os.path.join(dst, fn))


def patch_arena_kind(plan_dir, arena, kind):
    raw = open(os.path.join(plan_dir, "arena_table.bin"), "rb").read()
    entries = [list(struct.unpack_from("<IIQQ", raw, o)) for o in range(0, len(raw), 24)]
    if arena >= len(entries):
        refuse("arena_kind_idx", f"arena={arena} n={len(entries)}")
    entries[arena][1] = kind
    with open(os.path.join(plan_dir, "arena_table.bin"), "wb") as f:
        for e in entries:
            f.write(struct.pack("<IIQQ", *e))
    lines = open(os.path.join(plan_dir, "session_plan.tsv")).read().splitlines()
    out = []
    for line in lines:
        f = line.split("\t")
        if f and f[0] == "#ARENA":
            aid = None
            for tok in f[1:]:
                if tok.startswith("arena_id="):
                    aid = int(tok.split("=", 1)[1])
            if aid == arena:
                f = [x if not x.startswith("kind=") else f"kind={kind}" for x in f]
                line = "\t".join(f)
        out.append(line)
    open(os.path.join(plan_dir, "session_plan.tsv"), "w").write("\n".join(out) + "\n")


def cmd_mutate_arena_kind(args):
    copy_plan(args.plan_dir, args.out_dir)
    patch_arena_kind(args.out_dir, args.arena, args.kind)
    print(f"MUTATE_ARENA_KIND_OK out={args.out_dir} arena={args.arena} kind={args.kind}")
    return 0


def _fill_rows(plan_dir):
    return open(os.path.join(plan_dir, "arena_fill.tsv")).read().splitlines()


def _kv(line):
    return dict(t.split("=", 1) for t in line.strip().split("\t")[1:] if "=" in t)


def cmd_mutate_fill(args):
    copy_plan(args.plan_dir, args.out_dir)
    lines = _fill_rows(args.out_dir)
    out = []
    hit = 0
    for line in lines:
        if line.startswith("#FILL"):
            kv = _kv(line)
            if kv.get("name") == args.name:
                hit += 1
                if args.drop:
                    continue
                f = [x if not x.startswith("arena_id=") else f"arena_id={args.arena_id}" for x in line.split("\t")]
                line = "\t".join(f)
        out.append(line)
    open(os.path.join(args.out_dir, "arena_fill.tsv"), "w").write("\n".join(out) + "\n")
    if hit != 1:
        refuse("fill_name_hits", f"name={args.name} hits={hit} want=1")
    print(f"MUTATE_FILL_OK out={args.out_dir} name={args.name} drop={1 if args.drop else 0} arena_id={args.arena_id} hits={hit}")
    return 0


def cmd_flags15_zerotail(args):
    copy_plan(args.plan_dir, args.out_dir)
    hdr = os.path.join(args.out_dir, "header.bin")
    words = os.path.getsize(hdr) // 4
    patches = {words - 11: 15, words - 7: 0, words - 6: 0}
    with open(hdr, "r+b") as f:
        for wi, val in patches.items():
            f.seek(wi * 4)
            f.write(struct.pack("<I", val))
    tsv = open(os.path.join(args.out_dir, "session_plan.tsv")).read().splitlines()
    out = []
    for line in tsv:
        f = line.split("\t")
        if f and f[0] == "#HEADER":
            repl = {"ma_flags=": "ma_flags=15", "moe_tab_off=": "moe_tab_off=0",
                    "moe_n_layers=": "moe_n_layers=0"}
            f2 = []
            for x in f:
                done = x
                for pre, nv in repl.items():
                    if x.startswith(pre):
                        done = nv
                f2.append(done)
            line = "\t".join(f2)
        out.append(line)
    open(os.path.join(args.out_dir, "session_plan.tsv"), "w").write("\n".join(out) + "\n")
    print(f"FLAGS15_ZEROTAIL_OK out={args.out_dir} ma_flags=15 moe_tab_off=0 moe_n_layers=0")
    return 0


def cmd_verify_moeext(args):
    plan = args.plan_dir
    lines = open(os.path.join(plan, "session_plan.tsv")).read().splitlines()
    kinds = {}
    descs = {}
    flags = pd = npds = None
    for line in lines:
        f = line.split("\t")
        if not f:
            continue
        if f[0] == "#ARENA":
            kv = _kv(line)
            kinds[int(kv["arena_id"])] = int(kv["kind"])
        elif f[0] == "#DESC":
            kv = _kv(line)
            descs[kv["name"]] = kv
        elif f[0] == "#HEADER":
            kv = _kv(line)
            flags = int(kv["ma_flags"]); pd = int(kv["ma_pd_id"]); npds = int(kv["ma_n_pds"])
    raw = open(os.path.join(plan, "arena_table.bin"), "rb").read()
    entries = [struct.unpack_from("<IIQQ", raw, o) for o in range(0, len(raw), 24)]
    bin_kinds = [e[1] for e in entries]
    want = [0, 1, 1, 1, 2]
    tsv_kinds = [kinds[i] for i in sorted(kinds)]
    fill = {}
    for line in _fill_rows(plan):
        if line.startswith("#FILL"):
            kv = _kv(line)
            fill.setdefault(kv.get("name", ""), []).append(int(kv["arena_id"]))
    bad = []
    if bin_kinds != want:
        bad.append(f"arena_table_kinds={bin_kinds}")
    if tsv_kinds != want:
        bad.append(f"tsv_kinds={tsv_kinds}")
    if flags != 31:
        bad.append(f"ma_flags={flags}")
    if pd != 0 or npds != 1:
        bad.append(f"ma_pd_id={pd} ma_n_pds={npds}")
    n_desc = 0
    for name, kv in descs.items():
        n_desc += 1
        aid = int(kv["arena_id"])
        fa = fill.get(name.split("#")[0])
        if not fa or aid not in fa:
            bad.append(f"fill_arena_mismatch desc={name} arena={aid} fill={fa}")
    print(f"MOEEXT_VERIFY kinds_bin={bin_kinds} kinds_tsv={tsv_kinds} ma_flags={flags} ma_pd_id={pd} ma_n_pds={npds} n_desc={n_desc}")
    if bad:
        for b in bad:
            print(f"MOEEXT_VERIFY_FAIL {b}")
        print("MOEEXT_VERIFY_FAIL")
        return 1
    print(f"MOEEXT_VERIFY_PASS n_desc={n_desc} all_fill_arena_eq_arena=1")
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("mutate-arena-kind")
    m.add_argument("--plan-dir", required=True)
    m.add_argument("--out-dir", required=True)
    m.add_argument("--arena", type=int, required=True)
    m.add_argument("--kind", type=int, required=True)
    m.set_defaults(fn=cmd_mutate_arena_kind)
    mf = sub.add_parser("mutate-fill")
    mf.add_argument("--plan-dir", required=True)
    mf.add_argument("--out-dir", required=True)
    mf.add_argument("--name", required=True)
    mf.add_argument("--drop", action="store_true", default=False)
    mf.add_argument("--arena-id", type=int, default=-1)
    mf.set_defaults(fn=cmd_mutate_fill)
    fz = sub.add_parser("flags15-zerotail")
    fz.add_argument("--plan-dir", required=True)
    fz.add_argument("--out-dir", required=True)
    fz.set_defaults(fn=cmd_flags15_zerotail)
    v = sub.add_parser("verify-moeext")
    v.add_argument("--plan-dir", required=True)
    v.set_defaults(fn=cmd_verify_moeext)
    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
