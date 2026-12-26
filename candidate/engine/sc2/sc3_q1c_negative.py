#!/usr/bin/env python3
"""Q1-3 negative drivers N12-N19 (truth-table rows). Host-only.

Each subcommand prints evidence lines plus a NEG_*_PASS line on success
and exits nonzero (with FAIL detail) otherwise. Run under the launcher
dual-lock wrapper (subprocesses inherit the held locks), exactly as the
launcher runs them in dev before release and in the validation tree.
"""
import argparse
import os
import shutil
import struct
import subprocess
import sys

VOCAB_WORD = 13
S_SIZE_WORD = 4
DESC0_WORD = 24  # scalars(24) then desc0.mode
RAW_OUT_OFF_WORD = 24 + 197 * 5 + 113 + 14  # bases start + raw_out_off idx14
MA_FLAGS_WORD = 24 + 197 * 5 + 113 + 16 + 32 + 5  # tail: ma_flags is 6th tail word


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def expect(label, rc, out, want_rc, want_substr):
    ok = (rc == want_rc and want_substr in out)
    print(f"{label} rc={rc} want_rc={want_rc} want_substr={want_substr!r} match={1 if ok else 0}")
    for ln in out.splitlines():
        if "field=" in ln or "REFUSE" in ln or "SC3SESSVALIDATE" in ln:
            print(f"  evidence: {ln}")
    if not ok:
        print(out[-3000:])
        print(f"NEG_{label}_FAIL")
        sys.exit(1)
    return ok


def fresh_dir(path):
    if os.path.exists(path):
        shutil.rmtree(path)
    os.makedirs(path)
    return path


def copy_min_plan(src, dst):
    fresh_dir(dst)
    for fn in ("header.bin", "arena_table.bin"):
        shutil.copyfile(os.path.join(src, fn), os.path.join(dst, fn))
    return dst


def mutate_words(hdr_path, updates):
    data = bytearray(open(hdr_path, "rb").read())
    for word, val in updates.items():
        struct.pack_into("<I", data, word * 4, val & 0xFFFFFFFF)
    with open(hdr_path, "wb") as f:
        f.write(data)


def check_header(plan_py, hdr_path):
    return run(["/usr/bin/python3", "-B", plan_py, "check-header",
                "--header", hdr_path, "--seq-max", "1024", "--actb",
                "--kv-q8", "--multi-arena"])


def cmd_probe_s_vocab(args):
    for v in (248321, 65536):
        dst = copy_min_plan(args.plan_dir, os.path.join(args.workdir, f"vocab{v}"))
        hdr = os.path.join(dst, "header.bin")
        mutate_words(hdr, {VOCAB_WORD: v})
        rc, out = check_header(args.plan_py, hdr)
        expect("probe_s_vocab", rc, out, 2, "field=vocab")
    print("NEG_probe_s_vocab_PASS vocab248321+65536 refuse field=vocab")
    return 0


def cmd_graph_bits(args):
    # row 3: graph header with bit2 set (bit1 clear), flags=5
    dst = copy_min_plan(args.plan_dir, os.path.join(args.workdir, "graphbit2"))
    hdr = os.path.join(dst, "header.bin")
    mutate_words(hdr, {MA_FLAGS_WORD: 5})
    rc, out = check_header(args.plan_py, hdr)
    expect("graph_bit2", rc, out, 2, "field=ma_flags")
    # row 2: graph header vocab=248320
    dst = copy_min_plan(args.plan_dir, os.path.join(args.workdir, "graphvocab"))
    hdr = os.path.join(dst, "header.bin")
    mutate_words(hdr, {VOCAB_WORD: 248320})
    rc, out = check_header(args.plan_py, hdr)
    expect("graph_vocab", rc, out, 2, "field=vocab")
    print("NEG_graph_bits_PASS bit2 field=ma_flags + vocab248320 field=vocab")
    return 0


def cmd_mode510(args):
    out_dir = os.path.join(args.workdir, "mode510-emit")
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    rc, out = run(["/usr/bin/python3", "-B", args.plan_py, "probe-plan",
                   "--manifest2", args.manifest2, "--pack", args.pack,
                   "--out-dir", out_dir, "--actb", "--seq-max", "1024",
                   "--kv-q8", "--probe-s", "--vocab", "248320",
                   "--probe-desc", "whole:blk.0.ssm_beta_alpha.weight"])
    expect("mode510_emit", rc, out, 2, "field=desc0_mode")
    if os.path.exists(out_dir):
        print(f"NEG_mode510_FAIL out_dir created {out_dir}")
        return 1
    dst = copy_min_plan(args.plan_dir, os.path.join(args.workdir, "mode510hdr"))
    hdr = os.path.join(dst, "header.bin")
    mutate_words(hdr, {DESC0_WORD: 510})
    rc, out = check_header(args.plan_py, hdr)
    expect("mode510_hdr", rc, out, 2, "field=desc0_mode")
    print("NEG_mode510_PASS emit+header field=desc0_mode")
    return 0


def cmd_canonical_701(args):
    dst = copy_min_plan(args.plan_dir, os.path.join(args.workdir, "pc701hdr"))
    hdr = os.path.join(dst, "header.bin")
    mutate_words(hdr, {DESC0_WORD: 701})
    rc, out = check_header(args.plan_py, hdr)
    expect("canonical701_planner", rc, out, 2, "field=desc0_mode")
    # host leg: full plan copy, mutated header only
    hdir = os.path.join(args.workdir, "host701")
    if os.path.exists(hdir):
        shutil.rmtree(hdir)
    shutil.copytree(args.plan_dir, hdir)
    mutate_words(os.path.join(hdir, "header.bin"), {DESC0_WORD: 701})
    rc, out = run([args.host_bin, args.host_so, "--arm", "pos",
                   "--plan-dir", hdir, "--blobs", args.blobs,
                   "--a1act", args.a1act, "--probe-plan"])
    expect("canonical701_host", rc, out, 2, "field=desc0_mode")
    print("NEG_canonical701_PASS planner+host field=desc0_mode")
    return 0


def cmd_pc_head_shape(args):
    dst = copy_min_plan(args.plan_dir, os.path.join(args.workdir, "pcheadshape"))
    hdr = os.path.join(dst, "header.bin")
    mutate_words(hdr, {DESC0_WORD + 1: 248320})  # desc0.R, mode647 kept
    rc, out = check_header(args.plan_py, hdr)
    expect("pc_head_shape", rc, out, 2, "field=desc0_shape")
    print("NEG_pc_head_shape_PASS R248320 in PC field=desc0_shape")
    return 0


def cmd_gather_boundary(args):
    cases = [("248320", "248320"), ("151936", "151936")]
    for k, (gid, voc) in enumerate(cases):
        outp = os.path.join(args.workdir, f"gather-neg{k}.bin")
        if os.path.exists(outp):
            os.remove(outp)
        rc, out = run([args.validate_bin, "--gather-ids",
                       "--shard-list", args.shard_list, "--ids", gid,
                       "--vocab", voc, "--out", outp])
        expect("gather_boundary", rc, out, 2, "field=token_id")
        if os.path.exists(outp):
            print(f"NEG_gather_boundary_FAIL output created {outp}")
            return 1
    print("NEG_gather_boundary_PASS id==vocab refuse field=token_id x2, no output")
    return 0


def cmd_canonical_host_head(args):
    hdir = os.path.join(args.workdir, "hosthead")
    if os.path.exists(hdir):
        shutil.rmtree(hdir)
    shutil.copytree(args.plan_dir, hdir)
    hdr = os.path.join(hdir, "header.bin")
    mutate_words(hdr, {DESC0_WORD: 650, DESC0_WORD + 1: 248320, DESC0_WORD + 2: 2048})
    rc, out = run([args.host_bin, args.host_so, "--arm", "pos",
                   "--plan-dir", hdir, "--blobs", args.blobs,
                   "--a1act", args.a1act, "--probe-plan"])
    expect("canonical_host_head", rc, out, 2, "field=desc0_shape")
    print("NEG_canonical_host_head_PASS PC 650/R248320 host field=desc0_shape pre-open")
    return 0


def cmd_probes_mutate(args):
    dst = copy_min_plan(args.plan_dir, os.path.join(args.workdir, "pssize"))
    hdr = os.path.join(dst, "header.bin")
    mutate_words(hdr, {S_SIZE_WORD: 73802944})
    rc, out = check_header(args.plan_py, hdr)
    expect("probes_s_size", rc, out, 2, "field=s_size")
    dst = copy_min_plan(args.plan_dir, os.path.join(args.workdir, "psbase"))
    hdr = os.path.join(dst, "header.bin")
    data = open(hdr, "rb").read()
    cur = struct.unpack_from("<I", data, RAW_OUT_OFF_WORD * 4)[0]
    mutate_words(hdr, {RAW_OUT_OFF_WORD: cur + 131072})
    rc, out = check_header(args.plan_py, hdr)
    expect("probes_base_planner", rc, out, 2, "field=raw_out_off")
    hdir = os.path.join(args.workdir, "hostpsbase")
    if os.path.exists(hdir):
        shutil.rmtree(hdir)
    shutil.copytree(args.plan_dir, hdir)
    hdr = os.path.join(hdir, "header.bin")
    data = open(hdr, "rb").read()
    cur = struct.unpack_from("<I", data, RAW_OUT_OFF_WORD * 4)[0]
    mutate_words(hdr, {RAW_OUT_OFF_WORD: cur + 131072})
    rc, out = run([args.host_bin, args.host_so, "--arm", "pos",
                   "--plan-dir", hdir, "--blobs", args.blobs,
                   "--a1act", args.a1act, "--probe-plan"])
    expect("probes_base_host", rc, out, 2, "field=raw_out_off")
    print("NEG_probes_mutate_PASS s_size + raw_out_off (planner+host)")
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe-s-vocab")
    p.add_argument("--plan-dir", required=True); p.add_argument("--plan-py", required=True)
    p.add_argument("--workdir", required=True); p.set_defaults(fn=cmd_probe_s_vocab)
    p = sub.add_parser("graph-bits")
    p.add_argument("--plan-dir", required=True); p.add_argument("--plan-py", required=True)
    p.add_argument("--workdir", required=True); p.set_defaults(fn=cmd_graph_bits)
    p = sub.add_parser("mode510")
    p.add_argument("--plan-dir", required=True); p.add_argument("--plan-py", required=True)
    p.add_argument("--workdir", required=True); p.add_argument("--manifest2", required=True)
    p.add_argument("--pack", required=True); p.set_defaults(fn=cmd_mode510)
    p = sub.add_parser("canonical-701")
    p.add_argument("--plan-dir", required=True); p.add_argument("--plan-py", required=True)
    p.add_argument("--workdir", required=True); p.add_argument("--host-bin", required=True)
    p.add_argument("--host-so", required=True); p.add_argument("--blobs", required=True)
    p.add_argument("--a1act", required=True); p.set_defaults(fn=cmd_canonical_701)
    p = sub.add_parser("pc-head-shape")
    p.add_argument("--plan-dir", required=True); p.add_argument("--plan-py", required=True)
    p.add_argument("--workdir", required=True); p.set_defaults(fn=cmd_pc_head_shape)
    p = sub.add_parser("gather-boundary")
    p.add_argument("--shard-list", required=True); p.add_argument("--validate-bin", required=True)
    p.add_argument("--workdir", required=True); p.set_defaults(fn=cmd_gather_boundary)
    p = sub.add_parser("canonical-host-head")
    p.add_argument("--plan-dir", required=True); p.add_argument("--workdir", required=True)
    p.add_argument("--host-bin", required=True); p.add_argument("--host-so", required=True)
    p.add_argument("--blobs", required=True); p.add_argument("--a1act", required=True)
    p.set_defaults(fn=cmd_canonical_host_head)
    p = sub.add_parser("probes-mutate")
    p.add_argument("--plan-dir", required=True); p.add_argument("--plan-py", required=True)
    p.add_argument("--workdir", required=True); p.add_argument("--host-bin", required=True)
    p.add_argument("--host-so", required=True); p.add_argument("--blobs", required=True)
    p.add_argument("--a1act", required=True); p.set_defaults(fn=cmd_probes_mutate)
    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
