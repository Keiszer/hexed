#!/usr/bin/env python3
"""Q2-1 negative-leg drivers (host-only plan mutations + crafted acts).

Verbs:
  mutate-table   copy plan dir, patch one moe_table.bin word
  mutate-desc    copy plan dir, patch one header.bin desc word
  mutate-flags   copy plan dir, patch header ma_flags word
  bias-manifest  copy MANIFEST2 + synthetic bias tensor row
  nan-act        crafted NaN activation (2048 f32)
Each mutate verb refuses if out-dir pre-exists and copies only the
plan files the host/DSP legs need.
"""
import argparse
import json
import os
import shutil
import struct
import sys

PLAN_FILES = ["header.bin", "session_plan.tsv", "arena_table.bin",
              "kv_table.bin", "trig.bin", "arena_fill.tsv", "moe_table.bin"]
MOE_FIELDS = ["router_desc", "gate_desc", "up_desc", "down_desc",
              "shexp_gate_desc", "shexp_up_desc", "shexp_down_desc",
              "shexp_gate_vec_off", "stride_gate", "stride_up",
              "stride_down", "w_scale_bits", "n_experts", "topk",
              "layout_tag", "shexp_gate_arena"]
HEADER_WORDS = 4744 // 4
DESC_KEY_IDX = {"mode": 0, "R": 1, "K": 2, "blob_off": 3, "arena_id": 4}


def refuse(field, detail):
    print(f"SC3Q2NEG_REFUSE field={field} detail={detail}")
    sys.exit(2)


def copy_plan(src, dst):
    if os.path.exists(dst):
        refuse("out_dir", f"preexisting {dst}")
    os.makedirs(dst)
    for fn in PLAN_FILES:
        p = os.path.join(src, fn)
        if os.path.exists(p):
            shutil.copyfile(p, os.path.join(dst, fn))


def patch_u32(path, byte_off, value):
    with open(path, "r+b") as f:
        f.seek(byte_off)
        f.write(struct.pack("<I", value & 0xFFFFFFFF))


def cmd_mutate_table(args):
    copy_plan(args.plan_dir, args.out_dir)
    if args.field not in MOE_FIELDS:
        refuse("mutate_field", args.field)
    fi = MOE_FIELDS.index(args.field)
    off = args.layer * 64 + fi * 4
    path = os.path.join(args.out_dir, "moe_table.bin")
    if not os.path.exists(path):
        refuse("moe_table_missing", path)
    patch_u32(path, off, int(args.value, 0))
    print(f"MUTATE_TABLE_OK out={args.out_dir} layer={args.layer} field={args.field} value={args.value}")
    return 0


def cmd_mutate_desc(args):
    copy_plan(args.plan_dir, args.out_dir)
    if args.key not in DESC_KEY_IDX:
        refuse("mutate_key", args.key)
    wi = 24 + args.desc * 5 + DESC_KEY_IDX[args.key]
    patch_u32(os.path.join(args.out_dir, "header.bin"), wi * 4, int(args.value, 0))
    print(f"MUTATE_DESC_OK out={args.out_dir} desc={args.desc} key={args.key} value={args.value}")
    return 0


def cmd_mutate_flags(args):
    copy_plan(args.plan_dir, args.out_dir)
    hdr = os.path.join(args.out_dir, "header.bin")
    words = os.path.getsize(hdr) // 4
    wi = words - 11  # ma_flags tail word
    patch_u32(hdr, wi * 4, int(args.value, 0))
    print(f"MUTATE_FLAGS_OK out={args.out_dir} value={args.value} word={wi}")
    return 0


def cmd_bias_manifest(args):
    if os.path.exists(args.out):
        refuse("bias_out_exists", args.out)
    man = json.load(open(args.manifest2))
    fake = dict(man["tensors"][0])
    fake = dict(fake)
    fake["name"] = "blk.0.ffn_gate_inp_b.weight"
    man["tensors"] = list(man["tensors"]) + [fake]
    with open(args.out, "w") as f:
        json.dump(man, f)
    print(f"BIAS_MANIFEST_OK out={args.out} added=blk.0.ffn_gate_inp_b.weight")
    return 0


def cmd_nan_act(args):
    if os.path.exists(args.out):
        refuse("nan_out_exists", args.out)
    vals = [float("nan")] + [0.1] * 2047
    with open(args.out, "wb") as f:
        f.write(struct.pack("<2048f", *vals))
    print(f"NAN_ACT_OK out={args.out} n=2048 nan_at=0")
    return 0


# ------------------------------------------------------- carried planner legs
# Planner/host-only subset of the frozen sc3_q14_negative.py legs
# (N20, N23, N24-planner, N25-planner, N26, N27, N30, N31, N32,
# N33-planner, N38, vocab0), re-executed with identical commands
# where the Q2-1 build table provides the needed host binary
# (on-unprof-q8 for N20). DSP ext-tier legs of that driver
# (N21/N22/N28/N29/N33-DSP/N34/N35/N36/N37 + N24-host/N25H seq32
# host legs) are NOT run here: Q2-1 has no EXTVa/SEQ32768 build;
# they remain validated in the Q1-4 r4 runs (see their
# disposition table). patch helpers mirror the frozen driver.
import importlib.util as _ilu  # noqa: E402
import subprocess as _sp  # noqa: E402

_CARRIED_FAILS = []


def _cnote(ok, tag, detail=""):
    print(f"{tag} pass={1 if ok else 0} {detail}")
    if not ok:
        _CARRIED_FAILS.append(tag)
    return ok


def _crun(cmd, env_extra=None, timeout=1200):
    env = {k: v for k, v in os.environ.items() if not k.startswith("SC3_")}
    if env_extra:
        env.update(env_extra)
    p = _sp.run(cmd, stdout=_sp.PIPE, stderr=_sp.STDOUT, text=True,
                env=env, timeout=timeout)
    return p.returncode, p.stdout


def _ccopy_plan(src, dst):
    if os.path.exists(dst):
        refuse("carried_workdir", f"preexisting {dst} (rename-preserve and retry)")
    shutil.copytree(src, dst, symlinks=True)


def _cpatch_table(plan_dir, fn):
    raw = open(os.path.join(plan_dir, "arena_table.bin"), "rb").read()
    entries = [list(struct.unpack_from("<IIQQ", raw, o)) for o in range(0, len(raw), 24)]
    fn(entries)
    with open(os.path.join(plan_dir, "arena_table.bin"), "wb") as f:
        for e in entries:
            f.write(struct.pack("<IIQQ", *e))
    tsv = open(os.path.join(plan_dir, "session_plan.tsv")).read().splitlines()
    out = []
    by_id = {e[0]: e for e in entries}
    for line in tsv:
        f = line.split("\t")
        if f and f[0] == "#ARENA":
            aid = None
            for tok in f[1:]:
                if tok.startswith("arena_id="):
                    aid = int(tok.split("=", 1)[1])
            if aid in by_id:
                e = by_id[aid]
                f = [x if not x.startswith("kind=") else f"kind={e[1]}" for x in f]
                f = [x if not x.startswith("size=") else f"size={e[3]}" for x in f]
                line = "\t".join(f)
        out.append(line)
    open(os.path.join(plan_dir, "session_plan.tsv"), "w").write("\n".join(out) + "\n")


def _cload_planner(path):
    spec = _ilu.spec_from_file_location("plan", path)
    m = _ilu.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _cpatch_header(plan_dir, planner, fn):
    data = open(os.path.join(plan_dir, "header.bin"), "rb").read()
    scalars, desc_rows, bases, norm_off, out_norm, ids_hdr, _res = planner.unpack_header(data)
    scalars["ma_n_weight_arenas"] = _res[0]
    scalars["ma_n_arenas_total"] = _res[1]
    scalars["ma_arena_table_off"] = _res[2]
    scalars["ma_total_lo"] = _res[3]
    scalars["ma_total_hi"] = _res[4]
    scalars["ma_flags"] = _res[5]
    if _res[6] or _res[7] or _res[8]:
        scalars["ma_n_s_arenas"] = _res[6]
        scalars["ma_pd_id"] = _res[7]
        scalars["ma_n_pds"] = _res[8]
    fn(scalars, desc_rows, bases, norm_off)
    open(os.path.join(plan_dir, "header.bin"), "wb").write(
        planner.pack_header(scalars, desc_rows, bases, norm_off, out_norm, ids_hdr))


def cmd_carried_planner(args):
    import re as _re
    if os.path.exists(args.workdir):
        refuse("carried_workdir", f"preexisting {args.workdir} (rename-preserve and retry)")
    os.makedirs(args.workdir)
    planner = _cload_planner(args.plan_py)
    py = "/usr/bin/python3"
    # N20: ext plan on EXTVa-OFF (MA-on/MOE-off) host -> rc2 pre-open
    rc, out = _crun([args.on_host, args.on_so, "--arm", "pos", "--plan-dir", args.plan_ext_pd0,
                     "--blobs", args.blobs, "--a1act", args.a1act, "--probe-plan"])
    print(out)
    _cnote(rc == 2 and "SC3SESSALLOC" not in out and "step=open" not in out
           and "reason=ma_tail" in out, "NEG_N20_PASS",
           f"rc={rc} (EXTVa-off host loader refuses ext plan: cap_w=0 field=ma_tail, pre-open, zero allocs)")
    # N23: norm offset into ext arena range -> planner graph refusal
    d = os.path.join(args.workdir, "plan-normext")
    _ccopy_plan(args.plan_q8_ma_live, d)
    def _n23(scalars, desc_rows, bases, norm_off):
        norm_off["attn_norm"][0] = 600000000
    _cpatch_header(d, planner, _n23)
    rc, out = _crun([py, "-B", args.plan_py, "check-header", "--header", os.path.join(d, "header.bin"),
                     "--seq-max", "1024", "--actb", "--kv-q8", "--multi-arena"])
    print(out)
    _cnote(rc == 2 and "field=attn_norm_off[0]" in out, "NEG_N23_PASS", f"rc={rc}")
    # N24 planner leg: single-FD 32K refusal
    outdir24 = os.path.join(args.workdir, "plan-single32k-should-not-exist")
    rc, out = _crun([py, "-B", args.plan_py, "plan", "--manifest", args.manifest, "--blobs", args.blobs,
                     "--p1plan", args.p1plan, "--s0-refs", args.s0_refs, "--s0-dumps", args.s0_dumps,
                     "--out-dir", outdir24, "--actb", "--seq-max", "32768", "--kv-q8", "--multi-arena"])
    print(out)
    _cnote(rc == 2 and "field=s_size" in out and "2152146112" in out and not os.path.exists(outdir24),
           "NEG_N24_PASS", f"rc={rc} (planner leg)")
    # N25 planner leg: split inside kv_k
    d = os.path.join(args.workdir, "plan-split-badcut")
    _ccopy_plan(args.plan_split, d)
    def _badcut(entries):
        s_entries = [e for e in entries if e[1] == 2]
        s_entries[0][3] = 100000000
        s_entries[1][3] = 2152146112 - 100000000
    _cpatch_table(d, _badcut)
    rc, out = _crun([py, "-B", args.plan_py, "check-header", "--header", os.path.join(d, "header.bin"),
                     "--seq-max", "32768", "--actb", "--kv-q8", "--multi-arena"])
    print(out)
    _cnote(rc == 2 and "field=s_split" in out, "NEG_N25_PASS", f"rc={rc}")
    # N26/N27 synthetic censuses
    cen = json.load(open(args.census_real))
    _gate = [t for t in cen["tensors"] if t["name"] == "blk.0.ffn_gate_exps.weight"][0]
    big = dict(cen)
    big["tensors"] = cen["tensors"] + [dict(_gate, name=f"blk.0.ffn_gate_exps.weight#dup{i}") for i in range(30)]
    cb = os.path.join(args.workdir, "census-dup.json")
    json.dump(big, open(cb, "w"))
    rc, out = _crun([py, "-B", args.plan_py, "ext-plan", "--census", cb,
                     "--out-dir", os.path.join(args.workdir, "plan-dup-should-not-exist"),
                     "--pd-id", "0", "--actb", "--kv-q8", "--vocab", "248320"])
    print(out)
    _cnote(rc == 2 and ("field=pd_budget" in out), "NEG_N26_PASS", f"rc={rc}")
    dupt = [t for t in cen["tensors"] if t["name"] == "blk.0.ffn_gate_exps.weight"][0]
    lst = []
    for i in range(140):
        t2 = dict(dupt); t2["name"] = f"blk.0.ffn_gate_exps.weight#dup{i}"; lst.append(t2)
    big2 = dict(cen); big2["tensors"] = lst
    cb2 = os.path.join(args.workdir, "census-many.json")
    json.dump(big2, open(cb2, "w"))
    rc, out = _crun([py, "-B", args.plan_py, "ext-plan", "--census", cb2,
                     "--out-dir", os.path.join(args.workdir, "plan-many-should-not-exist"),
                     "--pd-id", "0", "--actb", "--kv-q8", "--vocab", "248320"])
    print(out)
    _cnote(rc == 2 and "field=ma_n_weight_arenas" in out, "NEG_N27_PASS", f"rc={rc}")
    # N30 disk floor ext-plan
    out30 = os.path.join(args.workdir, "plan-diskfloor-should-not-exist")
    rc, out = _crun([py, "-B", args.plan_py, "ext-plan", "--census", args.census_real,
                     "--out-dir", out30, "--pd-id", "0", "--actb", "--kv-q8", "--vocab", "248320"],
                    env_extra={"SC3_DISK_FREE_OVERRIDE_BYTES": "1"})
    print(out)
    _cnote(rc == 2 and "field=disk_floor" in out and not os.path.exists(out30), "NEG_N30_PASS", f"rc={rc}")
    # N31 mode-510 ext probe desc planner
    rc, out = _crun([py, "-B", args.plan_py, "ext-plan", "--census", args.census_real,
                     "--out-dir", os.path.join(args.workdir, "plan-510-should-not-exist"),
                     "--pd-id", "0", "--actb", "--kv-q8", "--vocab", "248320",
                     "--probe-desc", "whole:blk.0.ssm_beta_alpha.weight"])
    print(out)
    _cnote(rc == 2 and "field=desc0_mode" in out, "NEG_N31_PASS", f"rc={rc}")
    # N32 build refusals
    for tag, envx, needle in [
        ("EXTVA_NOMA", {"SC3_MULTI_PD_EXTVA": "1", "SC3_P3_POOL": "1", "SC3_M5_PREFILL": "1"},
         "REFUSING SC3_MULTI_PD_EXTVA=1 without SC3_MULTI_ARENA=1"),
        ("SEQ_MIXED", {"SC3_LIVE_SEQ32768": "1", "SC3_LIVE_SEQ1024": "1", "SC3_MULTI_ARENA": "1",
                       "SC3_MULTI_PD_EXTVA": "1", "SC3_P3_POOL": "1", "SC3_M5_PREFILL": "1"},
         "REFUSING SC3_LIVE_SEQ32768=1"),
    ]:
        bd = os.path.join(args.wt, "engine", "sc2", f"build-sc3-session-a1q2-neg32-{tag}")
        envx2 = dict(envx); envx2["SC3_SESSION_BUILD_DIR"] = bd
        rc, out = _crun(["bash", "engine/sc2/build_sc3_session.sh"], env_extra=envx2)
        print(out)
        _cnote(rc == 2 and needle in out and not os.path.exists(bd), f"NEG_N32_{tag}_PASS", f"rc={rc}")
    # N33 planner leg: graph plan with ext desc
    d = os.path.join(args.workdir, "plan-graph-ext")
    _ccopy_plan(args.plan_q8_ma_live, d)
    def _desc133(scalars, desc_rows, bases, norm_off):
        desc_rows[133]["arena_id"] = 1
        scalars["ma_flags"] = scalars.get("ma_flags", 1) | 8
    _cpatch_header(d, planner, _desc133)
    def _kind1(entries):
        entries[1][1] = 1
    _cpatch_table(d, _kind1)
    rc, out = _crun([py, "-B", args.plan_py, "check-header", "--header", os.path.join(d, "header.bin"),
                     "--seq-max", "1024", "--actb", "--kv-q8", "--multi-arena"])
    print(out)
    _cnote(rc == 2 and _re.search(r"field=desc\d+_ext_arena", out) is not None, "NEG_N33_PLANNER_PASS", f"rc={rc}")
    # N38: non-ACTB probe-S 735 desc
    d = os.path.join(args.workdir, "plan-probeb-735")
    _ccopy_plan(args.plan_probeb, d)
    def _m735(scalars, desc_rows, bases, norm_off):
        desc_rows[0]["mode"] = 735
    _cpatch_header(d, planner, _m735)
    rc, out = _crun([py, "-B", args.plan_py, "check-header", "--header", os.path.join(d, "header.bin"),
                     "--seq-max", "1024", "--kv-q8", "--multi-arena"])
    print(out)
    _cnote(rc == 2 and "field=desc0_mode" in out, "NEG_N38_PASS", f"rc={rc}")
    # vocab-0
    outv = os.path.join(args.workdir, "plan-vocab0-should-not-exist")
    rc, out = _crun([py, "-B", args.plan_py, "probe-plan", "--manifest2", "/nonexistent.json",
                     "--pack", "/nonexistent.bin", "--out-dir", outv, "--actb",
                     "--seq-max", "1024", "--kv-q8", "--probe-s", "--vocab", "0"])
    print(out)
    _cnote(rc == 2 and "field=vocab" in out and not os.path.exists(outv), "NEG_VOCAB0_PASS", f"rc={rc}")
    print("NEG_Q14CARRIED_PLANNER_PASS" if not _CARRIED_FAILS else f"NEG_Q14CARRIED_PLANNER_FAIL {_CARRIED_FAILS}")
    return 0 if not _CARRIED_FAILS else 1


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("mutate-table")
    m.add_argument("--plan-dir", required=True)
    m.add_argument("--out-dir", required=True)
    m.add_argument("--layer", type=int, default=0)
    m.add_argument("--field", required=True)
    m.add_argument("--value", required=True)
    m.set_defaults(fn=cmd_mutate_table)
    d = sub.add_parser("mutate-desc")
    d.add_argument("--plan-dir", required=True)
    d.add_argument("--out-dir", required=True)
    d.add_argument("--desc", type=int, required=True)
    d.add_argument("--key", required=True)
    d.add_argument("--value", required=True)
    d.set_defaults(fn=cmd_mutate_desc)
    f = sub.add_parser("mutate-flags")
    f.add_argument("--plan-dir", required=True)
    f.add_argument("--out-dir", required=True)
    f.add_argument("--value", required=True)
    f.set_defaults(fn=cmd_mutate_flags)
    b = sub.add_parser("bias-manifest")
    b.add_argument("--manifest2", required=True)
    b.add_argument("--out", required=True)
    b.set_defaults(fn=cmd_bias_manifest)
    n = sub.add_parser("nan-act")
    n.add_argument("--out", required=True)
    n.set_defaults(fn=cmd_nan_act)
    cp = sub.add_parser("carried-planner")
    cp.add_argument("--wt", required=True)
    cp.add_argument("--workdir", required=True)
    cp.add_argument("--on-host", required=True)
    cp.add_argument("--on-so", required=True)
    cp.add_argument("--plan-py", required=True)
    cp.add_argument("--plan-probeb", required=True)
    cp.add_argument("--plan-q8-ma-live", required=True)
    cp.add_argument("--plan-ext-pd0", required=True)
    cp.add_argument("--plan-split", required=True)
    cp.add_argument("--blobs", required=True)
    cp.add_argument("--a1act", required=True)
    cp.add_argument("--census-real", required=True)
    cp.add_argument("--manifest", required=True)
    cp.add_argument("--p1plan", required=True)
    cp.add_argument("--s0-refs", required=True)
    cp.add_argument("--s0-dumps", required=True)
    cp.set_defaults(fn=cmd_carried_planner)
    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
