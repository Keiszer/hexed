#!/usr/bin/env python3
"""Q1-2 negative drivers + generated trait test + census comparisons.

Modes (each prints NEG_<name>_PASS on success, exits nonzero otherwise):
  traits --validator BIN --ggml-h ggml.h --ggml-c ggml.c
         --ggml-common ggml-common.h --workdir DIR
  census-compare --py-census F --c-census F [--ggufpy-census F]
  probe-overlap --plan-dir D --plan-py P --workdir DIR
  graph-overlap --plan-dir D --plan-py P --workdir DIR
  graph-norm-overlap --plan-dir D --plan-py P --workdir DIR
  probe-oob --plan-dir D --plan-py P --workdir DIR
  probe-vocab --plan-dir D --plan-py P --workdir DIR
  shardneg --pack-bin B --shard-list a,b,c --workdir DIR
           [--companion-present]
  diskfloor --pack-bin B --shard-list a,b,... --workdir DIR --need-bytes N

Host-only; subprocesses inherit the launcher's locked environment.
"""
import argparse
import json
import os
import re
import shutil
import struct
import subprocess
import sys

PY = "/usr/bin/python3"


def fail(name, detail):
    print(f"NEG_{name}_FAIL detail={detail}")
    sys.exit(1)


def run(cmd, env_extra=None):
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if env_extra:
        env.update(env_extra)
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    return p.returncode, p.stdout + p.stderr


def copy_plan(src, dst):
    if os.path.exists(dst):
        fail("copy_plan", f"preexists {dst}")
    os.makedirs(dst)
    for fn in ("header.bin", "arena_table.bin", "session_plan.tsv"):
        sp = os.path.join(src, fn)
        if os.path.exists(sp):
            shutil.copyfile(sp, os.path.join(dst, fn))


def patch_word(header_path, word_idx, value):
    data = bytearray(open(header_path, "rb").read())
    struct.pack_into("<I", data, word_idx * 4, value & 0xFFFFFFFF)
    open(header_path, "wb").write(bytes(data))


def get_words(header_path):
    data = open(header_path, "rb").read()
    return struct.unpack("<" + "I" * (len(data) // 4), data)


def desc_word(i, field):
    base = {"mode": 0, "R": 1, "K": 2, "blob_off": 3, "arena_id": 4}[field]
    return 24 + i * 5 + base


def check_header(plan_py, plan_dir):
    return run([PY, "-B", plan_py, "check-header", "--header",
                os.path.join(plan_dir, "header.bin"),
                "--seq-max", "1024", "--actb", "--kv-q8", "--multi-arena"])


def expect_rc2_field(name, rc, out, field_pat):
    if rc != 2:
        fail(name, f"rc={rc} want=2 out={out[-500:]}")
    if not re.search(field_pat, out):
        fail(name, f"field pattern {field_pat} not in out={out[-500:]}")


# ------------------------------------------------------------------ traits
def cmd_traits(args):
    name = "traits"
    ggml_h = open(args.ggml_h).read()
    ggml_h = "\n".join(ln for ln in ggml_h.splitlines() if not ln.strip().startswith("//"))
    enum = {}
    for m in re.finditer(r"GGML_TYPE_(\w+)\s*=\s*(\d+)", ggml_h):
        enum[m.group(1)] = int(m.group(2))
    common = open(args.ggml_common).read()
    qk = {}
    for m in re.finditer(r"#define\s+(QK\w+)\s+(\d+)", common):
        qk[m.group(1)] = int(m.group(2))
    blocks = sorted(set(re.findall(r"\}\s*(block_\w+)\s*;", common)))
    if not blocks:
        fail(name, "no block structs parsed")
    os.makedirs(args.workdir, exist_ok=True)
    src = os.path.join(args.workdir, "traitgen.c")
    exe = os.path.join(args.workdir, "traitgen")
    with open(src, "w") as f:
        f.write('#define GGML_COMMON_DECL_C 1\n#define GGML_COMMON_IMPL_C 1\n')
        f.write('#include <stdio.h>\n#include <stdint.h>\n#include <stdbool.h>\n')
        f.write('#include "ggml-common.h"\n')
        f.write("int main(void){\n")
        for b in blocks:
            f.write(f'printf("%s %zu\\n", "{b}", sizeof({b}));\n')
        f.write("return 0;}\n")
    incdir = os.path.dirname(os.path.abspath(args.ggml_common))
    rc, out = run(["cc", f"-I{incdir}", src, "-o", exe])
    if rc:
        fail(name, f"traitgen compile rc={rc} {out[-400:]}")
    rc, out = run([exe])
    if rc:
        fail(name, f"traitgen run rc={rc}")
    sizes = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 2:
            sizes[parts[0]] = int(parts[1])
    ggml_c = open(args.ggml_c).read()
    upstream = {}
    scalar_sizes = {"float": 4, "double": 8, "int8_t": 1, "uint8_t": 1,
                    "int16_t": 2, "uint16_t": 2, "int32_t": 4, "uint32_t": 4,
                    "int64_t": 8, "uint64_t": 8, "ggml_half": 2,
                    "ggml_fp16_t": 2, "ggml_bf16_t": 2, "ggml_fp8_e4m3_t": 1,
                    "ggml_fp8_e5m2_t": 1}
    for m in re.finditer(r"\[GGML_TYPE_(\w+)\]\s*=\s*\{([^{}]*)\}", ggml_c, re.S):
        tname, body = m.group(1), m.group(2)
        mb = re.search(r"\.blck_size\s*=\s*([^,]+),", body)
        ms = re.search(r"\.type_size\s*=\s*([^,]+),", body)
        if not mb or not ms:
            continue
        bexpr = mb.group(1).strip()
        for k, v in qk.items():
            bexpr = bexpr.replace(k, str(v))
        if not re.fullmatch(r"[0-9\s\+\-\*/\(\)]+", bexpr):
            continue
        blck = eval(bexpr, {"__builtins__": {}}, {})
        sexpr = ms.group(1).strip()
        sm = re.fullmatch(r"sizeof\((\w+)\)", sexpr)
        if sm:
            covered = sm.group(1)
            if covered in sizes:
                nbytes = sizes[covered]
            elif covered in scalar_sizes:
                nbytes = scalar_sizes[covered]
            else:
                continue
        elif re.fullmatch(r"[0-9]+", sexpr):
            nbytes = int(sexpr)
        else:
            continue
        tid = enum.get(tname)
        if tid is None:
            continue
        upstream[tid] = (tname, blck, nbytes)
    rc, out = run([args.validator, "--selftest-traits"])
    if rc:
        fail(name, f"validator traits rc={rc}")
    claimed = {}
    for line in out.splitlines():
        m = re.match(r"TRAIT id=(\d+) type=(\S+) blck=(\d+) bytes=(\d+)", line)
        if m:
            claimed[int(m.group(1))] = (m.group(2), int(m.group(3)), int(m.group(4)))
    if not claimed:
        fail(name, "validator claimed no traits")
    mism = []
    for tid, (tname, blck, nbytes) in sorted(claimed.items()):
        if tid not in upstream:
            mism.append(f"id={tid} type={tname} not upstream-generated")
            continue
        uname, ublck, ubytes = upstream[tid]
        if blck != ublck or nbytes != ubytes:
            mism.append(f"id={tid} type={tname} validator=({blck},{nbytes}) upstream=({ublck},{ubytes})")
    if 18 not in claimed or claimed[18][2] != 98:
        mism.append("IQ3_XXS id=18 must be claimed with bytes=98 (D-Q1-8 pin)")
    for tid, (tname, blck, nbytes) in sorted(upstream.items()):
        print(f"TRAITGEN id={tid} type={tname} blck={blck} bytes={nbytes} claimed={1 if tid in claimed else 0}")
    if mism:
        for mm in mism:
            print(f"TRAIT_MISMATCH {mm}")
        fail(name, f"{len(mism)} trait mismatches")
    print(f"NEG_traits_PASS claimed={len(claimed)} upstream={len(upstream)} mismatches=0")
    return 0


# -------------------------------------------------------------- census cmp
def cmd_census_compare(args):
    name = "census_compare"
    A = json.load(open(args.py_census))
    B = json.load(open(args.c_census))
    keys = ["name", "type_id", "dims", "mode", "R", "K", "native_bytes",
            "pack_bytes", "file_offset", "shard_index"]
    bad = []
    if len(A["tensors"]) != len(B["tensors"]):
        fail(name, f"count py={len(A['tensors'])} c={len(B['tensors'])}")
    for x, y in zip(A["tensors"], B["tensors"]):
        for k in keys:
            if x[k] != y[k]:
                bad.append(f"{x['name']} field={k} py={x[k]} c={y[k]}")
    for k in ("total_tensors", "total_native_bytes", "total_pack_bytes"):
        if A[k] != B[k]:
            bad.append(f"total {k} py={A[k]} c={B[k]}")
    if args.ggufpy_census:
        G = json.load(open(args.ggufpy_census))
        gt = {t["name"]: t for t in G["tensors"]}
        if len(gt) != len(A["tensors"]):
            bad.append(f"ggufpy count {len(gt)} vs py {len(A['tensors'])}")
        for x in A["tensors"]:
            g = gt.get(x["name"])
            if g is None:
                bad.append(f"ggufpy missing {x['name']}")
                continue
            for k in ("type_id", "dims", "native_bytes", "file_offset", "shard_index"):
                if x[k] != g[k]:
                    bad.append(f"ggufpy {x['name']} field={k} py={x[k]} ref={g[k]}")
    if bad:
        for b in bad[:20]:
            print(f"CENSUS_MISMATCH {b}")
        fail(name, f"{len(bad)} mismatches")
    print(f"NEG_census_compare_PASS tensors={len(A['tensors'])} total_native={A['total_native_bytes']}")
    return 0


# ------------------------------------------------------------- header negs
def cmd_probe_overlap(args):
    dst = os.path.join(args.workdir, "mut-probe-overlap")
    copy_plan(args.plan_dir, dst)
    hdr = os.path.join(dst, "header.bin")
    w = get_words(hdr)
    patch_word(hdr, desc_word(1, "blob_off"), w[desc_word(0, "blob_off")])
    rc, out = check_header(args.plan_py, dst)
    expect_rc2_field("probe_overlap", rc, out, r"field=desc0_overlap")
    print("NEG_probe_overlap_PASS")
    return 0


def _desc_rows(plan_dir):
    rows = []
    for line in open(os.path.join(plan_dir, "session_plan.tsv")):
        f = line.rstrip("\n").split("\t")
        if f and f[0] == "#DESC":
            kv = dict(tok.split("=", 1) for tok in f[1:] if "=" in tok)
            rows.append(kv)
    return rows


def cmd_graph_overlap(args):
    dst = os.path.join(args.workdir, "mut-graph-overlap")
    copy_plan(args.plan_dir, dst)
    hdr = os.path.join(dst, "header.bin")
    rows = _desc_rows(args.plan_dir)
    r133 = next(r for r in rows if int(r["idx"]) == 133)
    other = next(r for r in rows if int(r["idx"]) != 133 and r["arena_id"] == r133["arena_id"])
    patch_word(hdr, desc_word(133, "blob_off"), int(other["blob_off"]))
    rc, out = check_header(args.plan_py, dst)
    expect_rc2_field("graph_overlap", rc, out, r"field=desc\d+_overlap")
    print(f"NEG_graph_overlap_PASS other_desc={other['idx']}")
    return 0


def cmd_graph_norm_overlap(args):
    dst = os.path.join(args.workdir, "mut-graph-norm-overlap")
    copy_plan(args.plan_dir, dst)
    hdr = os.path.join(dst, "header.bin")
    rows = _desc_rows(args.plan_dir)
    a0 = next(r for r in rows if r["arena_id"] == "0")
    w = get_words(hdr)
    attn0 = w[24 + 197 * 5]  # attn_norm_off[0]
    patch_word(hdr, desc_word(int(a0["idx"]), "blob_off"), attn0)
    rc, out = check_header(args.plan_py, dst)
    expect_rc2_field("graph_norm_overlap", rc, out, r"field=desc\d+_overlap")
    print(f"NEG_graph_norm_overlap_PASS desc={a0['idx']} attn_norm0={attn0}")
    return 0


def cmd_probe_oob(args):
    dst = os.path.join(args.workdir, "mut-probe-oob")
    copy_plan(args.plan_dir, dst)
    hdr = os.path.join(dst, "header.bin")
    w = get_words(hdr)
    n_w = w[len(w) - 16]
    patch_word(hdr, desc_word(0, "arena_id"), n_w)
    rc, out = check_header(args.plan_py, dst)
    expect_rc2_field("probe_oob", rc, out, r"field=desc0_arena_id")
    print("NEG_probe_oob_PASS")
    return 0


def cmd_probe_vocab(args):
    dst = os.path.join(args.workdir, "mut-probe-vocab")
    copy_plan(args.plan_dir, dst)
    hdr = os.path.join(dst, "header.bin")
    patch_word(hdr, 13, 248320)  # vocab scalar word
    rc, out = check_header(args.plan_py, dst)
    expect_rc2_field("probe_vocab", rc, out, r"field=vocab")
    print("NEG_probe_vocab_PASS")
    return 0


# --------------------------------------------------------------- shard negs
def cmd_shardneg(args):
    name = "shardneg"
    shards = [p for p in args.shard_list.split(",") if p]
    if len(shards) < 3:
        fail(name, "need >=3 shards")
    # (a) missing last shard
    outa = os.path.join(args.workdir, "mut-pack-missing")
    rc, out = run([args.pack_bin, "--shard-list", ",".join(shards[:-1]),
                   "--out-dir", outa, "--name-prefix", "synth.blk0."])
    if rc != 2 or "field=split_count" not in out:
        fail(name, f"(a) rc={rc} out={out[-400:]}")
    if os.path.exists(outa):
        fail(name, "(a) out dir created on refusal")
    print("NEG_shardneg_a_PASS missing_shard_refused")
    # (b) duplicate shard (duplicate tensor names across the set)
    outb = os.path.join(args.workdir, "mut-pack-dup")
    rc, out = run([args.pack_bin, "--shard-list", f"{shards[0]},{shards[0]}",
                   "--out-dir", outb, "--name-prefix", "synth.blk0."])
    if rc != 2 or "field=duplicate_name" not in out:
        fail(name, f"(b) rc={rc} out={out[-400:]}")
    if os.path.exists(outb):
        fail(name, "(b) out dir created on refusal")
    print("NEG_shardneg_b_PASS duplicate_refused")
    # (c) companion .gguf present in dir: explicit list still wins
    if args.companion_present:
        outc = os.path.join(args.workdir, "pack-companion-check")
        rc, out = run([args.pack_bin, "--shard-list", args.shard_list,
                       "--out-dir", outc, "--name-prefix", "synth.router."])
        if rc != 0 or "SC3Q1BPACK_OK" not in out:
            fail(name, f"(c) rc={rc} out={out[-400:]}")
        print("NEG_shardneg_c_PASS companion_ignored_list_only")
    else:
        print("NEG_shardneg_c_SKIP companion not staged")
    # (d) r2 issue 8: missing-middle shard [s0,s2] must refuse.
    # s0 bears split metadata (split_count=3), so a 2-shard list
    # [s0,s2] fails split_count==npaths. (The [s1,s2] case bears no
    # split metadata anywhere and is the documented limitation.)
    outd = os.path.join(args.workdir, "mut-pack-missing-middle")
    rc, out = run([args.pack_bin, "--shard-list", f"{shards[0]},{shards[2]}",
                   "--out-dir", outd, "--name-prefix", "synth.blk0."])
    if rc != 2 or "field=split_count" not in out:
        fail(name, f"(d) rc={rc} out={out[-400:]}")
    if os.path.exists(outd):
        fail(name, "(d) out dir created on refusal")
    print("NEG_shardneg_d_PASS missing_middle_refused")
    print("NEG_shardneg_PASS")
    return 0


def cmd_diskfloor(args):
    name = "diskfloor"
    shards = [p for p in args.shard_list.split(",") if p]
    need = int(args.need_bytes)
    fake_free = need + (10 << 30) - 1  # need > free - 10GiB by 1
    outd = os.path.join(args.workdir, "mut-pack-diskfloor")
    rc, out = run([args.pack_bin, "--shard-list", ",".join(shards),
                   "--out-dir", outd, "--name-prefix", "synth.blk0."],
                  env_extra={"SC3_FAKE_FREE_BYTES": str(fake_free)})
    if rc != 2 or "field=disk_floor" not in out:
        fail(name, f"rc={rc} out={out[-400:]}")
    if os.path.exists(outd):
        fail(name, "out dir created on disk-floor refusal")
    print(f"NEG_diskfloor_PASS need={need} fake_free={fake_free}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("traits")
    t.add_argument("--validator", required=True)
    t.add_argument("--ggml-h", required=True)
    t.add_argument("--ggml-c", required=True)
    t.add_argument("--ggml-common", required=True)
    t.add_argument("--workdir", required=True)
    t.set_defaults(fn=cmd_traits)
    c = sub.add_parser("census-compare")
    c.add_argument("--py-census", required=True)
    c.add_argument("--c-census", required=True)
    c.add_argument("--ggufpy-census", default=None)
    c.set_defaults(fn=cmd_census_compare)
    for nm, fn in (("probe-overlap", cmd_probe_overlap),
                   ("graph-overlap", cmd_graph_overlap),
                   ("graph-norm-overlap", cmd_graph_norm_overlap),
                   ("probe-oob", cmd_probe_oob),
                   ("probe-vocab", cmd_probe_vocab)):
        s = sub.add_parser(nm)
        s.add_argument("--plan-dir", required=True)
        s.add_argument("--plan-py", required=True)
        s.add_argument("--workdir", required=True)
        s.set_defaults(fn=fn)
    sn = sub.add_parser("shardneg")
    sn.add_argument("--pack-bin", required=True)
    sn.add_argument("--shard-list", required=True)
    sn.add_argument("--workdir", required=True)
    sn.add_argument("--companion-present", action="store_true")
    sn.set_defaults(fn=cmd_shardneg)
    df = sub.add_parser("diskfloor")
    df.add_argument("--pack-bin", required=True)
    df.add_argument("--shard-list", required=True)
    df.add_argument("--workdir", required=True)
    df.add_argument("--need-bytes", required=True)
    df.set_defaults(fn=cmd_diskfloor)
    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
