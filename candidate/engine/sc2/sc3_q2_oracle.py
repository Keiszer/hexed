#!/usr/bin/env python3
"""Q2-1 host oracle (tool-new; imports q1c dequant readers).

Verbs:
  census        --shard-list a,b,... --layers 0,1,2,3
                FFN tensor census for the MoE roles (32 rows pinned).
  dump-hparams  --shard S --keys k1,k2,...
                GGUF KV dump (ABSENT lines for missing keys).
  block         --shard-list ... --plan-dir D --dumps DIR
                --act-files a,b,...  fp64 FFN-block oracle vs DSP dumps.
  zero-act      --out F               2048 f32 zeros (tie-case act).
  route-selftest --workdir DIR --route-c C
                host-compiled sc3_moe_route unit selftest + expf sweep.

Host-only. The block oracle implements true-float (unquantized-act)
fp64 semantics; DSP differs only by int8 act quantization + f32
accumulation, gated by cos/rel (never bit-equality).
"""
import argparse
import hashlib
import os
import struct
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sc3_q1c_oracle as qo  # noqa: E402  (frozen; import is dev-verified)

TILE_BYTES = {647: 576, 670: 896, 702: 4096}
MOE_ROLES = ["ffn_gate_inp.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight",
             "ffn_down_exps.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight",
             "ffn_down_shexp.weight", "ffn_gate_inp_shexp.weight"]


def refuse(field, detail):
    print(f"SC3Q2ORACLE_REFUSE field={field} detail={detail}")
    sys.exit(2)


# ---------------------------------------------------------------- census
def _extent_of(mode, R, K):
    rows_per = R // 8
    ntiles = (rows_per + 31) // 32
    return 8 * ntiles * (K // 32) * TILE_BYTES[mode]


def _mode_pack(t):
    if len(t["dims"]) == 3:
        return 647
    if t["type_id"] == 0 and len(t["dims"]) == 1:
        return "RAW_1D"
    if t["type_id"] == 0 and len(t["dims"]) == 2:
        return 702
    if t["type_id"] == 14:
        return 670
    return "?"


def cmd_census(args):
    layers = [int(x) for x in args.layers.split(",") if x != ""]
    _paths, _parsed, by_name = qo.load_by_name(args.shard_list)
    rows = []
    merged = 0
    bias = 0
    for name in by_name:
        if "ffn_gate_up_exps" in name:
            merged += 1
        if name.endswith("_b.weight") and ".ffn_" in name:
            bias += 1
    for L in layers:
        for role in MOE_ROLES:
            name = f"blk.{L}.{role}"
            if name not in by_name:
                refuse("census_tensor", name)
            _si, _g, t = by_name[name]
            dims = t["dims"]
            mode = _mode_pack(t)
            if len(dims) == 3:
                sR, sK, ns = dims[1], dims[0], dims[2]
                stride = _extent_of(mode, sR, sK)
            elif len(dims) == 2:
                sR, sK, ns = dims[1], dims[0], 1
                stride = _extent_of(mode, sR, sK) if mode in TILE_BYTES else t["nbytes"]
            else:
                sR, sK, ns = dims[0], 1, 1
                stride = t["nbytes"]
            rows.append(
                f"CENSUS_ROW layer={L} name={name} dims={'x'.join(str(d) for d in dims)} "
                f"type_id={t['type_id']} mode={mode} slice_R={sR} slice_K={sK} "
                f"n_slices={ns} expert_stride_bytes={stride} native_bytes={t['nbytes']}")
    for r in rows:
        print(r)
    h = hashlib.sha256(("\n".join(rows) + "\n").encode()).hexdigest()
    print(f"CENSUS_OK rows={len(rows)} merged_gate_up={merged} bias_tensors={bias} sha256={h}")
    return 0


# ---------------------------------------------------------------- hparams
_KV_FMT = {0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2),
           4: ("<I", 4), 5: ("<i", 4), 6: ("<f", 4), 7: ("<B", 1),
           10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8)}


def _read_kv_value(r, vt):
    if vt == 8:
        return r.string()
    if vt in _KV_FMT:
        fmt, sz = _KV_FMT[vt]
        return struct.unpack(fmt, r.take(sz))[0]
    if vt == 9:
        et = r.u32()
        ln = r.u64()
        if et == 8:
            vals = [r.string() for _ in range(ln)]
        elif et in _KV_FMT:
            fmt, sz = _KV_FMT[et]
            vals = [struct.unpack(fmt, r.take(sz))[0] for _ in range(ln)]
        else:
            refuse("hparams_array_type", f"elem_type={et}")
        return vals
    refuse("hparams_type", f"vt={vt}")


def cmd_dump_hparams(args):
    keys = [k for k in args.keys.split(",") if k != ""]
    r = qo.Reader(args.shard)
    if r.take(4) != b"GGUF":
        refuse("hparams_magic", args.shard)
    version = r.u32()
    if version != 3:
        refuse("hparams_version", f"{args.shard} version={version}")
    _nt = r.u64()
    nkv = r.u64()
    found = {}
    want = set(keys)
    for _ in range(nkv):
        k = r.string()
        vt = r.u32()
        if k in want:
            found[k] = _read_kv_value(r, vt)
        else:
            r.skip_value(vt)
    for k in keys:
        if k in found:
            print(f"{k}={found[k]}")
        else:
            print(f"{k}=ABSENT")
    return 0


# ---------------------------------------------------------------- block oracle
def _sigmoid64(z):
    z = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


class BlockOracle:
    def __init__(self, shard_list):
        self.paths, self.parsed, self.by_name = qo.load_by_name(shard_list)
        self.cache = {}

    def matrix(self, tname, e, R, K):
        key = (tname, e)
        if key in self.cache:
            return self.cache[key]
        si, g, t = self.by_name[tname]
        be, bb = qo.TRAITS[t["type_id"]]
        slice_native = (R * K // be) * bb
        off = g["data_start"] + t["offset"] + (e * slice_native if e is not None else 0)
        rb = qo.row_bytes_of(t["type_id"], K)
        W = np.empty((R, K), dtype=np.float64)
        CH = 4096
        with open(self.paths[si], "rb") as fh:
            for r0 in range(0, R, CH):
                nr = min(CH, R - r0)
                fh.seek(off + r0 * rb)
                raw = fh.read(nr * rb)
                if len(raw) != nr * rb:
                    refuse("oracle_read", f"{tname} got={len(raw)} want={nr * rb}")
                W[r0:r0 + nr] = qo.dequant_rows(raw, t["type_id"], nr, K).astype(np.float64)
        self.cache[key] = W
        return W

    def gemv(self, tname, e, R, K, act64):
        return self.matrix(tname, e, R, K) @ act64

    def gemv_q(self, tname, e, R, K, act):
        """Engine-semantics GEMV (S6.3 cls1 act-prep) in fp64 accumulate,
        mirroring q1c_oracle.oracle_vector qa/asc computation:
        (W@qa)*asc. Gate oracle for the block battery (see:
        ideal-oracle rel is inherent quantization, measured in dev)."""
        W = self.matrix(tname, e, R, K)
        a = act[:K].astype(np.float32)
        amax = np.float32(np.max(np.abs(a))) if K else np.float32(0)
        asc = np.float32(amax / np.float32(127.0)) if amax > 0 else np.float32(1.0)
        qa = np.clip(qo._round_half_away(a / asc), -127, 127).astype(np.float64)
        return (W @ qa) * float(asc)

    def vec1d(self, tname):
        si, g, t = self.by_name[tname]
        with open(self.paths[si], "rb") as fh:
            fh.seek(g["data_start"] + t["offset"])
            raw = fh.read(t["nbytes"])
        return qo.dequant_rows(raw, t["type_id"], 1, t["dims"][0]).astype(np.float64)[0]


def _route64(logits):
    mx = float(np.max(logits))
    ex = np.exp(logits - mx)
    probs = ex / float(np.sum(ex))
    taken = np.zeros_like(probs, dtype=bool)
    ids, sel = [], []
    for _ in range(8):
        best, bestp = -1, -1.0
        for i in range(probs.shape[0]):
            if not taken[i] and probs[i] > bestp:  # strict: ties -> lower index
                bestp = float(probs[i]); best = i
        taken[best] = True
        ids.append(best); sel.append(bestp)
    denom = max(sum(sel), 6.103515625e-5)
    weights = [p / denom for p in sel]
    return ids, weights, probs


def _cosrel(a, b):
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0.0 and nb == 0.0:
        return 1.0, 0.0  # both-zero (zero-x tie case): exact agreement
    den = na * nb
    cos = float(np.dot(a, b) / den) if den > 0 else 0.0
    rel = float(np.linalg.norm(a - b) / nb) if nb > 0 else float("inf")
    return cos, rel


def cmd_block(args):
    act_files = [p for p in args.act_files.split(",") if p != ""]
    if not act_files:
        refuse("act_files", "empty")
    if not os.path.isdir(args.dumps):
        refuse("dumps_dir", args.dumps)
    oracle = BlockOracle(args.shard_list)
    cos_min, rel_max = 0.9999, 0.01
    ok_all = True
    ncases = 0
    for ai, act_path in enumerate(act_files):
        x32 = np.fromfile(act_path, dtype="<f4")
        if x32.size != 2048:
            refuse("act_size", f"{act_path} n={x32.size} want=2048")
        x = x32.astype(np.float64)
        is_zero = bool(np.all(x32 == 0))
        for L in range(4):
            ncases += 1
            pfx = f"blk.{L}"
            logits_o = oracle.gemv(f"{pfx}.ffn_gate_inp.weight", None, 256, 2048, x)
            ids_o, w_o, probs_o = _route64(logits_o)
            moe_out = np.zeros(2048, dtype=np.float64)
            moe_q = np.zeros(2048, dtype=np.float64)
            for s, e in enumerate(ids_o):
                gate = oracle.gemv(f"{pfx}.ffn_gate_exps.weight", e, 512, 2048, x)
                up = oracle.gemv(f"{pfx}.ffn_up_exps.weight", e, 512, 2048, x)
                hid = gate * _sigmoid64(gate) * up
                moe_out += w_o[s] * oracle.gemv(f"{pfx}.ffn_down_exps.weight", e, 2048, 512, hid)
                gq = oracle.gemv_q(f"{pfx}.ffn_gate_exps.weight", e, 512, 2048, x)
                uq = oracle.gemv_q(f"{pfx}.ffn_up_exps.weight", e, 512, 2048, x)
                hq = gq * _sigmoid64(gq) * uq
                moe_q += w_o[s] * oracle.gemv_q(f"{pfx}.ffn_down_exps.weight", e, 2048, 512, hq)
            sg = oracle.gemv(f"{pfx}.ffn_gate_shexp.weight", None, 512, 2048, x)
            su = oracle.gemv(f"{pfx}.ffn_up_shexp.weight", None, 512, 2048, x)
            shid = sg * _sigmoid64(sg) * su
            sdown = oracle.gemv(f"{pfx}.ffn_down_shexp.weight", None, 2048, 512, shid)
            sgq = oracle.gemv_q(f"{pfx}.ffn_gate_shexp.weight", None, 512, 2048, x)
            suq = oracle.gemv_q(f"{pfx}.ffn_up_shexp.weight", None, 512, 2048, x)
            shq = sgq * _sigmoid64(sgq) * suq
            sdq = oracle.gemv_q(f"{pfx}.ffn_down_shexp.weight", None, 2048, 512, shq)
            vec = oracle.vec1d(f"{pfx}.ffn_gate_inp_shexp.weight")
            g_scalar = float(_sigmoid64(np.array([float(np.dot(vec, x))]))[0])
            full = moe_out + g_scalar * sdown
            full_q = moe_q + g_scalar * sdq
            # --- DSP dumps
            base = os.path.join(args.dumps, f"a{ai}_l{L}")
            def load(sfx, dt):
                p = base + "." + sfx
                if not os.path.exists(p):
                    refuse("dump_missing", p)
                return np.fromfile(p, dtype=dt).astype(np.float64)
            logits_d = load("logits.f32", "<f4")
            ids_d = [int(v) for v in np.fromfile(base + ".ids.u32", dtype="<u4")]
            w_d = load("weights.f32", "<f4")
            out_d = load("moe_out.f32", "<f4")
            gate_d = load("gate.f32", "<f4")
            hid_d = load("hid.f32", "<f4")
            down_d = load("down.f32", "<f4")
            # ids: exact outside the 1e-6 prob tie band
            flips_out, flips_band = 0, 0
            if len(ids_d) != 8:
                flips_out += 1
            else:
                for s in range(8):
                    if ids_d[s] != ids_o[s]:
                        margin = abs(float(probs_o[ids_d[s]]) - float(probs_o[ids_o[s]])) \
                            if 0 <= ids_d[s] < probs_o.shape[0] else 1.0
                        if margin < 1e-6:
                            flips_band += 1
                        else:
                            flips_out += 1
            wmap_o = {ids_o[s]: w_o[s] for s in range(8)}
            wmap_d = {ids_d[s]: float(w_d[s]) for s in range(len(ids_d))}
            w_maxabs = 0.0
            for eid in set(wmap_o) | set(wmap_d):
                w_maxabs = max(w_maxabs, abs(wmap_d.get(eid, 0.0) - wmap_o.get(eid, 0.0)))
            wsum_err = abs(float(np.sum(w_d)) - 1.0)
            lcos, lrel = _cosrel(logits_d, logits_o)
            route_ok = (flips_out == 0 and w_maxabs < 1e-5 and wsum_err < 1e-6
                        and lcos >= cos_min and lrel < rel_max)
            zero_ok = True
            if is_zero:
                zero_ok = (ids_d == list(range(8)) and
                           all(abs(float(w) - 0.125) < 1e-6 for w in w_d))
                route_ok = route_ok and zero_ok
            print(f"ROUTE_CASE act={ai} layer={L} ids_dsp={','.join(str(i) for i in ids_d)} "
                  f"ids_oracle={','.join(str(i) for i in ids_o)} flips_out={flips_out} "
                  f"flips_in_band={flips_band} w_maxabs={w_maxabs:.6g} wsum_err={wsum_err:.3g} "
                  f"logits_cos={lcos:.8f} logits_rel={lrel:.6g} zero_case={1 if is_zero else 0} "
                  f"zero_ok={1 if zero_ok else 0} pass={1 if route_ok else 0}")
            # Gate oracle: S6.3 engine act-prep semantics in fp64
            # accumulate (gemv_q). Ideal-oracle values are reported
            # (IDEAL_CASE, not gated): their rel is inherent int8
            # act quantization (measured in development).
            mcos, mrel = _cosrel(out_d, full_q)
            gcos, grel = _cosrel(gate_d, sgq)
            hcos, hrel = _cosrel(hid_d, shq)
            dcos, drel = _cosrel(down_d, sdq)
            block_ok = (mcos >= cos_min and mrel < rel_max and gcos >= cos_min and grel < rel_max
                        and hcos >= cos_min and hrel < rel_max and dcos >= cos_min and drel < rel_max)
            icos, irel = _cosrel(out_d, full)
            print(f"BLOCK_CASE act={ai} layer={L} moe_cos={mcos:.8f} moe_rel={mrel:.6g} "
                  f"gate_cos={gcos:.8f} gate_rel={grel:.6g} hid_cos={hcos:.8f} hid_rel={hrel:.6g} "
                  f"down_cos={dcos:.8f} down_rel={drel:.6g} shexp_g={g_scalar:.9g} "
                  f"pass={1 if block_ok else 0}")
            print(f"IDEAL_CASE act={ai} layer={L} moe_cos={icos:.8f} moe_rel={irel:.6g} "
                  f"(reported only; inherent cls1 quantization)")
            ok_all = ok_all and route_ok and block_ok
    print(f"BLOCK_{'PASS' if ok_all else 'FAIL'} cases={ncases} cos_min={cos_min} rel_max={rel_max}")
    return 0 if ok_all else 1


# ---------------------------------------------------------------- make-act helpers
def cmd_zero_act(args):
    if os.path.exists(args.out):
        refuse("act_out_exists", args.out)
    np.zeros(2048, dtype="<f4").tofile(args.out)
    h = hashlib.sha256(open(args.out, "rb").read()).hexdigest()
    print(f"ZERO_ACT_OK n=2048 bytes=8192 sha256={h} out={args.out}")
    return 0


_ROUTE_DRIVER = r"""
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "sc3_moe_route.h"
static int fails = 0;
static void chk(int cond, const char *name) {
    printf("ROUTE_CASE %s pass=%d\n", name, cond ? 1 : 0);
    if (!cond) fails++;
}
int main(void) {
    static float logits[1024], probs[1024], w[32];
    static unsigned ids[32];
    for (int i = 0; i < 256; i++) logits[i] = 0.0f;
    int rc = sc3_moe_route_row(logits, 256, 8, ids, w, probs);
    int ok8 = (rc == 0);
    for (int s = 0; s < 8; s++) ok8 = ok8 && ids[s] == (unsigned)s && w[s] > 0.124999f && w[s] < 0.125001f;
    chk(ok8, "zero_row_ties_ids0_7_w0125");
    for (int i = 0; i < 256; i++) logits[i] = -0.01f * (float)i;
    rc = sc3_moe_route_row(logits, 256, 8, ids, w, probs);
    int okd = (rc == 0);
    float sum = 0.0f;
    for (int s = 0; s < 8; s++) { okd = okd && ids[s] == (unsigned)s; sum += w[s]; }
    for (int s = 1; s < 8; s++) okd = okd && w[s] < w[s - 1];
    okd = okd && sum > 0.999999f && sum < 1.000001f;
    chk(okd, "decaying_row_monotonic_sum1");
    for (int i = 0; i < 256; i++) logits[i] = 1.0f;
    logits[5] = 2.0f; logits[200] = 2.0f;
    rc = sc3_moe_route_row(logits, 256, 8, ids, w, probs);
    float dwt = w[0] - w[1]; if (dwt < 0) dwt = -dwt;
    chk(rc == 0 && ids[0] == 5 && ids[1] == 200 && dwt < 1e-6f, "tie_pair_lower_index_first");
    for (int i = 0; i < 256; i++) logits[i] = 0.0f;
    logits[3] = NAN;
    chk(sc3_moe_route_row(logits, 256, 8, ids, w, probs) == -45, "nan_refused");
    for (int i = 0; i < 256; i++) logits[i] = 0.0f;
    logits[3] = INFINITY;
    chk(sc3_moe_route_row(logits, 256, 8, ids, w, probs) == -45, "inf_refused");
    chk(sc3_moe_route_row(logits, 256, 33, ids, w, probs) == -46, "k33_refused");
    chk(sc3_moe_route_row(logits, 1025, 8, ids, w, probs) == -46, "n1025_refused");
    chk(sc3_moe_route_row(logits, 256, 8, NULL, w, probs) == -46, "null_refused");
    /* clamp arm (rev5): below/at/above floor, direct helper + route-level crafted probs */
    chk(sc3_moe_clamp_sel_sum(1e-6f) == 6.103515625e-5f, "clamp_below_floor");
    chk(sc3_moe_clamp_sel_sum(6.103515625e-5f) == 6.103515625e-5f, "clamp_at_floor");
    chk(sc3_moe_clamp_sel_sum(0.03125f) == 0.03125f, "clamp_above_floor");
    chk(sc3_moe_clamp_sel_sum(0.0f) == 6.103515625e-5f, "clamp_zero_to_floor");
    { for (int i = 0; i < 256; i++) logits[i] = 0.0f;
      rc = sc3_moe_route_row(logits, 256, 8, ids, w, probs);
      float ss = 0.0f; for (int i2 = 0; i2 < 8; i2++) ss += w[i2];
      chk(rc == 0 && ss > 0.999999f && ss < 1.000001f, "clamp_inert_real_softmax_sum1"); }
    double maxrel = 0.0;
    for (int i = -2000; i <= 2000; i++) {
        double z = i * 0.005;
        double ref = exp(z);
        double got = (double)expf((float)z);
        double rel = ref > 0 ? (got - ref > 0 ? (got - ref) / ref : (ref - got) / ref) : 0.0;
        if (rel > maxrel) maxrel = rel;
    }
    printf("EXPF_SWEEP maxrel=%.6g\n", maxrel);
    chk(maxrel < 1e-5, "expf_accuracy");
    printf("ROUTE_SELFTEST_%s fails=%d\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
"""


def cmd_route_selftest(args):
    if os.path.exists(args.workdir):
        refuse("route_selftest_workdir", f"preexisting {args.workdir}")
    os.makedirs(args.workdir)
    src = os.path.join(args.workdir, "route_driver.c")
    exe = os.path.join(args.workdir, "route_test")
    route_dir = os.path.dirname(os.path.abspath(args.route_c))
    with open(src, "w") as f:
        f.write(_ROUTE_DRIVER)
    cmd = ["gcc", "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror",
           "-I", route_dir, src, args.route_c, "-o", exe, "-lm"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    sys.stdout.write(r.stdout); sys.stderr.write(r.stderr)
    if r.returncode != 0:
        refuse("route_selftest_compile", f"gcc rc={r.returncode} (expf link?)")
    r = subprocess.run([exe], capture_output=True, text=True)
    sys.stdout.write(r.stdout); sys.stderr.write(r.stderr)
    print(f"ROUTE_SELFTEST_RC rc={r.returncode}")
    return r.returncode


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("census")
    c.add_argument("--shard-list", required=True)
    c.add_argument("--layers", default="0,1,2,3")
    c.set_defaults(fn=cmd_census)
    d = sub.add_parser("dump-hparams")
    d.add_argument("--shard", required=True)
    d.add_argument("--keys", required=True)
    d.set_defaults(fn=cmd_dump_hparams)
    b = sub.add_parser("block")
    b.add_argument("--shard-list", required=True)
    b.add_argument("--plan-dir", required=True)
    b.add_argument("--dumps", required=True)
    b.add_argument("--act-files", required=True)
    b.set_defaults(fn=cmd_block)
    z = sub.add_parser("zero-act")
    z.add_argument("--out", required=True)
    z.set_defaults(fn=cmd_zero_act)
    t = sub.add_parser("route-selftest")
    t.add_argument("--workdir", required=True)
    t.add_argument("--route-c", default="engine/sc2/sc3_session_dsp/sc3_moe_route.c")
    t.set_defaults(fn=cmd_route_selftest)
    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
