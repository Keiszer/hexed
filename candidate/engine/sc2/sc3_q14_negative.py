#!/usr/bin/env python3
"""Q1-4 negatives N20-N38 (+ vocab-0 leg) driver (host-only orchestration;
device legs run the launcher binaries already built this run).
Prints NEG_<id>_PASS per leg; exit 0 iff all pass. No DSP session is
opened by this driver itself except through the host binaries."""
import argparse
import importlib.util
import json
import os
import shutil
import struct
import subprocess
import sys

FAILS = []


def note(ok, tag, detail=""):
    print(f"{tag} pass={1 if ok else 0} {detail}")
    if not ok:
        FAILS.append(tag)
    return ok


def clean_env(extra=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("SC3_")}
    if extra:
        env.update(extra)
    return env


def run(cmd, env_extra=None, timeout=1200):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, env=clean_env(env_extra), timeout=timeout)
    return p.returncode, p.stdout


def copy_plan(src, dst):
    if os.path.exists(dst):
        shutil.rmtree(dst)
    shutil.copytree(src, dst, symlinks=True)


def patch_table(plan_dir, fn):
    """fn(entries) mutates [[id,kind,va,size],...]; rewrites table+TSV rows."""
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


def load_planner(path):
    spec = importlib.util.spec_from_file_location("plan", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def patch_header(plan_dir, planner, fn):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wt", required=True)
    ap.add_argument("--ev", required=True)
    ap.add_argument("--att", required=True)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--on-host", required=True)
    ap.add_argument("--on-so", required=True)
    ap.add_argument("--onext-host", required=True)
    ap.add_argument("--onext-so", required=True)
    ap.add_argument("--off-host", required=True)
    ap.add_argument("--seq32-host", required=True)
    ap.add_argument("--seq32-so", required=True)
    ap.add_argument("--off-so", required=True)
    ap.add_argument("--plan-py", required=True)
    ap.add_argument("--plan-probe", required=True)
    ap.add_argument("--plan-probeb", required=True)
    ap.add_argument("--plan-q8-ma-live", required=True)
    ap.add_argument("--plan-ext-pd0", required=True)
    ap.add_argument("--plan-ext-pd1", required=True)
    ap.add_argument("--plan-split", required=True)
    ap.add_argument("--blobs", required=True)
    ap.add_argument("--pack-probeb", required=True)
    ap.add_argument("--a1act", required=True)
    ap.add_argument("--act4096", required=True)
    ap.add_argument("--shard-list", required=True)
    ap.add_argument("--census-real", required=True)
    ap.add_argument("--realdir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--p1plan", required=True)
    ap.add_argument("--s0-refs", required=True)
    ap.add_argument("--s0-dumps", required=True)
    a = ap.parse_args()
    os.makedirs(a.workdir, exist_ok=True)
    planner = load_planner(a.plan_py)
    py = "/usr/bin/python3"
    shards = a.shard_list

    # N20: ext plan on EXTVa-OFF host -> rc2 pre-open, zero allocs
    rc, out = run([a.on_host, a.on_so, "--arm", "pos", "--plan-dir", a.plan_ext_pd0,
                   "--blobs", a.blobs, "--a1act", a.a1act, "--probe-plan"])
    print(out)
    note(rc == 2 and "SC3SESSALLOC" not in out and "step=open" not in out
         and "reason=ma_tail" in out, "NEG_N20_PASS",
         f"rc={rc} (EXTVa-off host loader refuses ext plan: cap_w=0 field=ma_tail, pre-open, zero allocs)")

    # N21 + N22/N36: adder-neg + guard on full PD0 ext plan (onext build)
    dumps_g = os.path.join(a.workdir, "guard-dumps")
    dumps_g2 = os.path.join(a.workdir, "guard22-dumps")
    os.makedirs(dumps_g, exist_ok=True)
    os.makedirs(dumps_g2, exist_ok=True)
    rc, out = run([a.onext_host, a.onext_so, "--arm", "ext-adder-neg",
                   "--plan-dir", a.plan_ext_pd0, "--shard-list", shards,
                   "--a1act", a.act4096, "--probe-dumps", dumps_g])
    print(out)
    note(rc == 0 and "SC3EXTADDER_NEG" in out and "pass=1" in out
         and "arena_rc=9105" in out, "NEG_N21_PASS",
         f"rc={rc} (out-of-order adder refused, then completed)")
    rc, out = run([a.onext_host, a.onext_so, "--arm", "ext-guard",
                   "--plan-dir", a.plan_ext_pd0, "--shard-list", shards,
                   "--a1act", a.act4096, "--probe-dumps", dumps_g2])
    print(out)
    import re as _re
    m = _re.search(r"guard_refusals=(\d+)", out)
    gt = int(m.group(1)) if m else -1
    ok22 = (rc == 0 and "dispatch_status=-1020" in out and gt >= 1
            and "SC3EXTGUARD_RESULT pass=1" in out)
    note(ok22, "NEG_N22_PASS", f"rc={rc} guard_refusals={gt}")
    note(ok22, "NEG_N36_PASS", f"rc={rc} guard_refusals={gt} (dispatch-before-complete, then adder completes + probe OK)")

    # N23: norm offset into ext arena range -> planner graph refusal
    d = os.path.join(a.workdir, "plan-normext")
    copy_plan(a.plan_q8_ma_live, d)
    def _n23(scalars, desc_rows, bases, norm_off):
        norm_off["attn_norm"][0] = 600000000
    patch_header(d, planner, _n23)
    rc, out = run([py, "-B", a.plan_py, "check-header", "--header", os.path.join(d, "header.bin"),
                   "--seq-max", "1024", "--actb", "--kv-q8", "--multi-arena"])
    print(out)
    note(rc == 2 and "field=attn_norm_off[0]" in out, "NEG_N23_PASS", f"rc={rc}")

    # N24: single-FD 32K planner refusal + host loader refusal on merged-S copy
    outdir24 = os.path.join(a.workdir, "plan-single32k-should-not-exist")
    rc, out = run([py, "-B", a.plan_py, "plan", "--manifest", a.manifest, "--blobs", a.blobs,
                   "--p1plan", a.p1plan, "--s0-refs", a.s0_refs, "--s0-dumps", a.s0_dumps,
                   "--out-dir", outdir24, "--actb", "--seq-max", "32768", "--kv-q8", "--multi-arena"])
    print(out)
    note(rc == 2 and "field=s_size" in out and "2152146112" in out and not os.path.exists(outdir24),
         "NEG_N24_PASS", f"rc={rc} (planner leg)")
    # r2 fix7: loader-consistent single-FD plan (ma_n_s_arenas=1,
    # n_total=n_w+1, one S entry == hdr s_size) -> host split
    # validation refuses field=s_size (per-FD >=2GiB), pre-open.
    d = os.path.join(a.workdir, "plan-split-singlefd")
    copy_plan(a.plan_split, d)
    def _merge(entries):
        nw = len([e for e in entries if e[1] != 2])
        ssum = sum(e[3] for e in entries if e[1] == 2)
        entries[:] = [e for e in entries if e[1] != 2] + [[nw, 2, 0, ssum]]
    patch_table(d, _merge)
    # loader counts #ARENA rows vs ma_n_total: drop merged-away row(s)
    _tsv = os.path.join(d, "session_plan.tsv")
    _lines = open(_tsv).read().splitlines()
    _nw = 3
    _keep = []
    for _ln in _lines:
        _f = _ln.split("\t")
        if _f and _f[0] == "#ARENA":
            _aid = None
            for _tok in _f[1:]:
                if _tok.startswith("arena_id="):
                    _aid = int(_tok.split("=", 1)[1])
            if _aid is not None and _aid > _nw:
                continue
        _keep.append(_ln)
    open(_tsv, "w").write("\n".join(_keep) + "\n")
    def _singlefd(scalars, desc_rows, bases, norm_off):
        scalars["ma_n_s_arenas"] = 1
        scalars["ma_n_arenas_total"] = scalars["ma_n_weight_arenas"] + 1
    patch_header(d, planner, _singlefd)
    rc, out = run([a.seq32_host, a.seq32_so, "--arm", "pos", "--plan-dir", d,
                   "--blobs", a.blobs, "--a1act", a.a1act])
    print(out)
    note(rc == 2 and "field=s_size" in out and "SC3SESSALLOC" not in out and "step=open" not in out,
         "NEG_N24_HOST_PASS", f"rc={rc} (seq32768 host split validation field=s_size pre-open zero allocs)")

    # N25: split inside kv_k -> planner field=s_split
    d = os.path.join(a.workdir, "plan-split-badcut")
    copy_plan(a.plan_split, d)
    def _badcut(entries):
        for e in entries:
            if e[1] == 2 and e[0] == 4:  # S0 id = n_w (3) + 0... ids: S entries are last two
                pass
        s_entries = [e for e in entries if e[1] == 2]
        s0 = s_entries[0]
        s0[3] = 100000000  # inside kv_k region (kv_v_off=1071644672)
        s_entries[1][3] = 2152146112 - 100000000
    patch_table(d, _badcut)
    rc, out = run([py, "-B", a.plan_py, "check-header", "--header", os.path.join(d, "header.bin"),
                   "--seq-max", "32768", "--actb", "--kv-q8", "--multi-arena"])
    print(out)
    note(rc == 2 and "field=s_split" in out, "NEG_N25_PASS", f"rc={rc}")
    # r2 fix1 N25H host legs (enforced pos arm on seq32768 build):
    # (a) smaller S sum (hdr s_size unchanged) -> field=s_size rc2
    # (b) sum preserved but cut moved mid-region -> field=s_split rc2
    # both before any alloc/fill (zero SC3SESSALLOC, no open).
    for tag, delta0, field in [("SUM", -4096, "field=s_size"), ("CUT", -4096, "field=s_split")]:
        d = os.path.join(a.workdir, f"plan-split-n25h-{tag.lower()}")
        copy_plan(a.plan_split, d)
        def _mut(entries, _tag=tag):
            sent = [e for e in entries if e[1] == 2]
            sent[0][3] += delta0
            if _tag == "CUT":
                sent[1][3] -= delta0
        patch_table(d, _mut)
        rc, out = run([a.seq32_host, a.seq32_so, "--arm", "pos", "--plan-dir", d,
                       "--blobs", a.blobs, "--a1act", a.a1act])
        print(out)
        note(rc == 2 and field in out and "SC3SESSALLOC" not in out and "step=open" not in out,
             f"NEG_N25H_{tag}_PASS", f"rc={rc} expect {field} pre-alloc")

    # N26/N27: synthetic censuses forcing pd_budget / n_w>32
    cen = json.load(open(a.census_real))
    _gate = [t for t in cen["tensors"] if t["name"] == "blk.0.ffn_gate_exps.weight"][0]
    big = dict(cen)
    big["tensors"] = cen["tensors"] + [dict(_gate, name=f"blk.0.ffn_gate_exps.weight#dup{i}") for i in range(30)]
    cb = os.path.join(a.workdir, "census-dup.json")
    json.dump(big, open(cb, "w"))
    rc, out = run([py, "-B", a.plan_py, "ext-plan", "--census", cb,
                   "--out-dir", os.path.join(a.workdir, "plan-dup-should-not-exist"),
                   "--pd-id", "0", "--actb", "--kv-q8", "--vocab", "248320"])
    print(out)
    note(rc == 2 and ("field=pd_budget" in out), "NEG_N26_PASS", f"rc={rc}")
    dupt = [t for t in cen["tensors"] if t["name"] == "blk.0.ffn_gate_exps.weight"][0]
    lst = []
    for i in range(140):
        t2 = dict(dupt)
        t2["name"] = f"blk.0.ffn_gate_exps.weight#dup{i}"
        lst.append(t2)
    big2 = dict(cen)
    big2["tensors"] = lst
    cb2 = os.path.join(a.workdir, "census-many.json")
    json.dump(big2, open(cb2, "w"))
    rc, out = run([py, "-B", a.plan_py, "ext-plan", "--census", cb2,
                   "--out-dir", os.path.join(a.workdir, "plan-many-should-not-exist"),
                   "--pd-id", "0", "--actb", "--kv-q8", "--vocab", "248320"])
    print(out)
    note(rc == 2 and "field=ma_n_weight_arenas" in out, "NEG_N27_PASS", f"rc={rc}")

    # N28: PD1 handed PD0 header (swapped headers) -> DSP stage45 refuse
    d0 = os.path.join(a.workdir, "plan-swap-pd0")
    d1 = os.path.join(a.workdir, "plan-swap-pd1")
    copy_plan(a.plan_ext_pd0, d0)
    copy_plan(a.plan_ext_pd1, d1)
    shutil.copyfile(os.path.join(a.plan_ext_pd1, "header.bin"), os.path.join(d0, "header.bin"))
    shutil.copyfile(os.path.join(a.plan_ext_pd0, "header.bin"), os.path.join(d1, "header.bin"))
    dumps28 = os.path.join(a.workdir, "swap-dumps")
    os.makedirs(dumps28, exist_ok=True)
    rc, out = run([a.onext_host, a.onext_so, "--arm", "ext-twopd", "--plan-dir", d0,
                   "--plan-dir-pd1", d1, "--shard-list", shards, "--a1act", a.act4096,
                   "--dumps", dumps28])
    print(out)
    note(rc != 0 and ("SC3EXTFAIL pd=0 step=init stage=45" in out or "arena_table_size" in out or "stage=45" in out), "NEG_N28_PASS", f"rc={rc} (swapped-header mismatch refused at loader dual-lock; DSP stage45 header backstop is UNTESTED by this leg - no claim made)")

    # N29: cumulative memgate gap via env override -> BLOCKED rc2, zero allocs
    rc, out = run([a.onext_host, a.onext_so, "--arm", "ext-twopd", "--plan-dir", a.plan_ext_pd0,
                   "--plan-dir-pd1", a.plan_ext_pd1, "--shard-list", shards,
                   "--a1act", a.act4096, "--dumps", dumps28],
                  env_extra={"SC3_MEMAVAIL_OVERRIDE_BYTES": "1"})
    print(out)
    note(rc == 2 and "verdict=BLOCKED" in out and "SC3SESSALLOC" not in out, "NEG_N29_PASS", f"rc={rc}")

    # N30: direct disk floor (forced mechanism) -> field=disk_floor, no out dir
    out30 = os.path.join(a.workdir, "plan-diskfloor-should-not-exist")
    rc, out = run([py, "-B", a.plan_py, "ext-plan", "--census", a.census_real,
                   "--out-dir", out30, "--pd-id", "0", "--actb", "--kv-q8", "--vocab", "248320"],
                  env_extra={"SC3_DISK_FREE_OVERRIDE_BYTES": "1"})
    print(out)
    note(rc == 2 and "field=disk_floor" in out and not os.path.exists(out30), "NEG_N30_PASS", f"rc={rc}")

    # N31: mode-510 ext probe desc -> planner field=desc0_mode
    rc, out = run([py, "-B", a.plan_py, "ext-plan", "--census", a.census_real,
                   "--out-dir", os.path.join(a.workdir, "plan-510-should-not-exist"),
                   "--pd-id", "0", "--actb", "--kv-q8", "--vocab", "248320",
                   "--probe-desc", "whole:blk.0.ssm_beta_alpha.weight"])
    print(out)
    note(rc == 2 and "field=desc0_mode" in out, "NEG_N31_PASS", f"rc={rc} (510 ext probe desc refused field=desc0_mode; live-verified r2)")

    # N32: build refusals rc2 pre-mkdir (both)
    for tag, envx, needle in [
        ("EXTVA_NOMA", {"SC3_MULTI_PD_EXTVA": "1", "SC3_P3_POOL": "1", "SC3_M5_PREFILL": "1"},
         "REFUSING SC3_MULTI_PD_EXTVA=1 without SC3_MULTI_ARENA=1"),
        ("SEQ_MIXED", {"SC3_LIVE_SEQ32768": "1", "SC3_LIVE_SEQ1024": "1", "SC3_MULTI_ARENA": "1",
                       "SC3_MULTI_PD_EXTVA": "1", "SC3_P3_POOL": "1", "SC3_M5_PREFILL": "1"},
         "REFUSING SC3_LIVE_SEQ32768=1"),
    ]:
        bd = os.path.join(a.wt, "engine", "sc2", f"build-sc3-session-a1q14-neg32-{tag}")
        envx2 = dict(envx)
        envx2["SC3_SESSION_BUILD_DIR"] = bd
        rc, out = run(["bash", "engine/sc2/build_sc3_session.sh"], env_extra=envx2)
        print(out)
        note(rc == 2 and needle in out and not os.path.exists(bd), f"NEG_N32_{tag}_PASS", f"rc={rc}")

    # N33: graph plan with ext desc -> planner refuse + DSP bypass stage46
    d = os.path.join(a.workdir, "plan-graph-ext")
    copy_plan(a.plan_q8_ma_live, d)
    def _desc133(scalars, desc_rows, bases, norm_off):
        desc_rows[133]["arena_id"] = 1
        scalars["ma_flags"] = scalars.get("ma_flags", 1) | 8
    patch_header(d, planner, _desc133)
    def _kind1(entries):
        entries[1][1] = 1
    patch_table(d, _kind1)
    rc, out = run([py, "-B", a.plan_py, "check-header", "--header", os.path.join(d, "header.bin"),
                   "--seq-max", "1024", "--actb", "--kv-q8", "--multi-arena"])
    print(out)
    import re as _re2
    note(rc == 2 and _re2.search(r"field=desc\d+_ext_arena", out) is not None, "NEG_N33_PLANNER_PASS", f"rc={rc} (first ext desc idx dev-pinned from log)")
    rc, out = run([a.onext_host, a.onext_so, "--arm", "probe-bypass", "--plan-dir", d,
                   "--blobs", a.blobs, "--a1act", a.a1act, "--probe-plan"],
                  env_extra={"SC3_BYPASS_OK": "1"})
    print(out)
    note("stage=46" in out and "arena_rc=1177" in out, "NEG_N33_DSP_PASS", f"rc={rc} (1046+131 first ext desc)")

    # N34: split-S table sum != logical (S1 size bumped) -> DSP stage48 arc2300
    d = os.path.join(a.workdir, "plan-split-summismatch")
    copy_plan(a.plan_split, d)
    def _sumbump(entries):
        s_entries = [e for e in entries if e[1] == 2]
        s_entries[-1][3] += 4096
    patch_table(d, _sumbump)
    rc, out = run([a.seq32_host, a.seq32_so, "--arm", "probe-bypass", "--plan-dir", d,
                   "--blobs", a.blobs, "--a1act", a.a1act, "--probe-plan"],
                  env_extra={"SC3_BYPASS_OK": "1"})
    print(out)
    note("stage=48" in out and "arena_rc=2300" in out, "NEG_N34_PASS", f"rc={rc} (seq32768 host DSP stage48 arc2300 sum backstop)")
    # r2 fix7: clean close after the DSP refusal (never-imported queue
    # rc14 tolerated in noinit path) + follow-up fresh ping/session.
    note("dspqueue_close_noinit_tolerated rc=14" in out or "dspqueue_close" in out and "SC3SESSABORT" not in out,
         "NEG_N34_CLEAN_PASS", f"rc={rc} (noinit teardown completed without cleanup_abort)")
    rc2, out2 = run([a.seq32_host, a.seq32_so, "--arm", "pos", "--plan-dir", a.plan_split,
                     "--blobs", a.blobs, "--a1act", a.a1act, "--probe-desc", "133"])
    print(out2)
    note("SC3SESSPING tag=initial rc=0" in out2 and "SC3SESSPKT tag=transport" in out2
         and "ok=1" in out2 and "step=iface_close rc=0" in out2 and "SC3SESSABORT" not in out2,
         "NEG_N34_FOLLOWUP_PING_PASS", f"rc={rc2} (fresh good-plan session after N34 refusal: ping+transport ok, clean close; pos-arm gemv_a1 on seq32768 split plan is out of leg scope)")

    # N35: bit3 clear + kind1 entry (and arena0-kind1 variant) -> DSP stage45
    for tag, idx1 in [("KIND1", 1), ("ARENA0KIND1", 0)]:
        d = os.path.join(a.workdir, f"plan-probeb-{tag.lower()}")
        copy_plan(a.plan_probeb, d)
        def _mk(entries, _i=idx1):
            entries[_i][1] = 1
        patch_table(d, _mk)
        rc, out = run([a.onext_host, a.onext_so, "--arm", "probe-bypass", "--plan-dir", d,
                       "--blobs", a.pack_probeb, "--a1act", a.act4096, "--probe-plan"],
                      env_extra={"SC3_BYPASS_OK": "1"})
        print(out)
        if tag == "ARENA0KIND1":
            # arena0 is always HAP_mmap2-mapped first: an ext-kind
            # arena0 entry therefore fails at its map (stage44,
            # arena_rc=1001+0) when the FD/len is not normal-mappable,
            # or at the post-map kind check (stage45/1045). Exactly
            # one of the two, rc!=0; pin recorded from output.
            note((("stage=44" in out and "arena_rc=1001" in out) or ("stage=45" in out and "arena_rc=1045" in out)) and rc != 0, f"NEG_N35_{tag}_PASS", f"rc={rc} (arena0-kind1: stage44/1001 map fail OR stage45/1045 post-map kind check; no other arena mapped)")
        else:
            note("stage=45" in out and "arena_rc=1045" in out, f"NEG_N35_{tag}_PASS", f"rc={rc} (bit3 CLEAR kind1 entry: stage45/1045 pre-validation before W1 map; r2 fix2)")

    # N37: ext desc mode 510 -> DSP stage46 (planner leg is N31)
    d = os.path.join(a.workdir, "plan-probeb-510ext")
    copy_plan(a.plan_probeb, d)
    def _m510(scalars, desc_rows, bases, norm_off):
        desc_rows[0]["mode"] = 510
        desc_rows[0]["arena_id"] = 1
        scalars["ma_flags"] = scalars.get("ma_flags", 7) | 8
    patch_header(d, planner, _m510)
    def _k1(entries):
        entries[1][1] = 1
    patch_table(d, _k1)
    rc, out = run([a.onext_host, a.onext_so, "--arm", "probe-bypass", "--plan-dir", d,
                   "--blobs", a.pack_probeb, "--a1act", a.act4096, "--probe-plan"],
                  env_extra={"SC3_BYPASS_OK": "1"})
    print(out)
    note("stage=46" in out and "arena_rc=1046" in out, "NEG_N37_PASS", f"rc={rc}")

    # N38: non-ACTB probe-S 735 desc -> planner field=desc0_mode
    d = os.path.join(a.workdir, "plan-probeb-735")
    copy_plan(a.plan_probeb, d)
    def _m735(scalars, desc_rows, bases, norm_off):
        desc_rows[0]["mode"] = 735
    patch_header(d, planner, _m735)
    rc, out = run([py, "-B", a.plan_py, "check-header", "--header", os.path.join(d, "header.bin"),
                   "--seq-max", "1024", "--kv-q8", "--multi-arena"])
    print(out)
    note(rc == 2 and "field=desc0_mode" in out, "NEG_N38_PASS", f"rc={rc} (non-ACTB flavour refuses 735 desc field=desc0_mode)")

    # (a) vocab-0 -> planner field=vocab, no out dir
    outv = os.path.join(a.workdir, "plan-vocab0-should-not-exist")
    rc, out = run([py, "-B", a.plan_py, "probe-plan", "--manifest2", "/nonexistent.json",
                   "--pack", "/nonexistent.bin", "--out-dir", outv, "--actb",
                   "--seq-max", "1024", "--kv-q8", "--probe-s", "--vocab", "0"])
    print(out)
    note(rc == 2 and "field=vocab" in out and not os.path.exists(outv), "NEG_VOCAB0_PASS", f"rc={rc}")

    print("NEG_Q14_ALL_PASS" if not FAILS else f"NEG_Q14_FAIL {FAILS}")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
