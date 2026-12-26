#!/usr/bin/env python3
"""Q1-3 independent host oracle (tool-new; never imports packer writers).

Modes:
  oracle  --shard-list a,b,c --probe-plan-dir D --act ACT --dumps DIR
           [--cos-min X --rel-max Y]
           DSP probe dumps vs fp64-accumulate dequant GEMV oracle
           (modes 628/647/650/670/701/702; 650 head argmax exact + margin)
  make-act --out F --n 4096 --seed 20261220
           deterministic pinned activation vector (splitmix64 uniform)
  gather  --shard-list a,b,c --ids 0,1,248319 [--vocab N] --c-bin F
           independent Q4_K embed-row dequant vs C validator rows (bitwise)

Host-only. Native dequant readers are this file's own; the C validator's
inverse readers are a separate implementation (two-path gather proof).
"""
import argparse
import hashlib
import os
import struct
import sys

import numpy as np

TRAITS = {
    0: (1, 4), 1: (1, 2), 30: (1, 2),
    2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24),
    8: (32, 34), 9: (32, 36),
    10: (256, 84), 11: (256, 110), 12: (256, 144),
    13: (256, 176), 14: (256, 210), 20: (32, 18),
}
IQ4NL_LUT_INT = [-127, -104, -83, -65, -49, -35, -22, -10,
                 1, 13, 25, 38, 53, 69, 89, 113]
KV_ELEM_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def refuse(field, detail):
    print(f"SC3Q1CORACLE_REFUSE field={field} detail={detail}")
    sys.exit(2)


# ---------------------------------------------------------------- GGUF parse
class Reader:
    def __init__(self, path):
        self.f = open(path, "rb")
        self.pos = 0

    def take(self, n):
        b = self.f.read(n)
        if len(b) != n:
            refuse("parse_truncated", f"pos={self.pos} need={n}")
        self.pos += n
        return b

    def u32(self):
        return struct.unpack("<I", self.take(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.take(8))[0]

    def string(self):
        n = self.u64()
        return self.take(n).decode("utf-8", "surrogateescape")

    def skip_value(self, vt):
        if vt == 8:
            self.string()
        elif vt == 9:
            et = self.u32()
            ln = self.u64()
            if et == 8:
                for _ in range(ln):
                    self.string()
            elif et == 3:
                self.take(ln * 2)
            else:
                if et not in KV_ELEM_SIZES:
                    refuse("parse_kv_array_type", f"elem_type={et}")
                self.take(ln * KV_ELEM_SIZES[et])
        elif vt in KV_ELEM_SIZES:
            self.take(KV_ELEM_SIZES[vt])
        else:
            refuse("parse_kv_type", f"type={vt}")


def parse_gguf(path):
    r = Reader(path)
    if r.take(4) != b"GGUF":
        refuse("parse_magic", path)
    version = r.u32()
    if version != 3:
        refuse("parse_version", f"{path} version={version}")
    nt = r.u64()
    nkv = r.u64()
    alignment = 32
    for _ in range(nkv):
        k = r.string()
        vt = r.u32()
        if k == "general.alignment" and vt == 4:
            alignment = r.u32()
        else:
            r.skip_value(vt)
    tensors = []
    for _ in range(nt):
        name = r.string()
        nd = r.u32()
        dims = [r.u64() for _ in range(nd)]
        tid = r.u32()
        off = r.u64()
        if tid not in TRAITS:
            refuse("parse_type", f"{name} type={tid}")
        be, bb = TRAITS[tid]
        n = 1
        for d in dims:
            n *= d
        if n % be:
            refuse("parse_elems", f"{name} n={n} block={be}")
        tensors.append({"name": name, "dims": dims, "type_id": tid,
                        "offset": off, "nbytes": n // be * bb})
    header_end = r.pos
    r.f.close()
    data_start = (header_end + alignment - 1) // alignment * alignment
    return {"path": path, "alignment": alignment, "data_start": data_start,
            "tensors": tensors}


def load_by_name(shard_list):
    paths = [p for p in shard_list.split(",") if p]
    if not paths:
        refuse("shard_list", "empty")
    parsed = [parse_gguf(p) for p in paths]
    by_name = {}
    for si, g in enumerate(parsed):
        for t in g["tensors"]:
            if t["name"] in by_name:
                refuse("dup_tensor", t["name"])
            by_name[t["name"]] = (si, g, t)
    return paths, parsed, by_name


# ---------------------------------------------------------------- dequant
def _round_half_away(x):
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def dequant_rows(raw, type_id, nr, K):
    """float32 (nr,K) dequantized matrix from nr contiguous native rows."""
    kt = K // 32
    if type_id in (20, 2):
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(nr, kt, 18)
        d = arr[:, :, :2].copy().view("<f2").reshape(nr, kt).astype(np.float32)
        qs = arr[:, :, 2:]
        codes = np.empty((nr, kt, 32), dtype=np.int32)
        codes[:, :, :16] = qs & 15
        codes[:, :, 16:] = qs >> 4
        if type_id == 20:
            lut = np.array(IQ4NL_LUT_INT, dtype=np.float32)
            vals = d[:, :, None] * lut[codes]
        else:
            vals = d[:, :, None] * (codes.astype(np.float32) - 8.0)
        return vals.reshape(nr, K)
    if type_id == 6:  # Q5_0: {fp16 d; u32 qh; 16 qs bytes}, 22B/32
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(nr, kt, 22)
        d = arr[:, :, :2].copy().view("<f2").reshape(nr, kt).astype(np.float32)
        qh = arr[:, :, 2:6].copy().view("<u4").reshape(nr, kt)
        qs = arr[:, :, 6:]
        codes = np.empty((nr, kt, 32), dtype=np.int32)
        codes[:, :, :16] = qs & 15
        codes[:, :, 16:] = qs >> 4
        bits = ((qh[:, :, None] >> np.arange(32, dtype=np.uint32)) & 1).astype(np.int32)
        codes = codes | (bits << 4)
        vals = d[:, :, None] * (codes.astype(np.float32) - 16.0)
        return vals.reshape(nr, K)
    if type_id == 8:  # Q8_0 host leg (not a DSP probe mode here)
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(nr, kt, 34)
        d = arr[:, :, :2].copy().view("<f2").reshape(nr, kt).astype(np.float32)
        qs = arr[:, :, 2:].copy().view(np.int8).astype(np.float32)
        return (d[:, :, None] * qs).reshape(nr, K)
    if type_id == 14:  # Q6_K
        nb = K // 256
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(nr, nb, 210)
        d = arr[:, :, 208:210].copy().view("<f2").astype(np.float32)[:, :, 0]
        scales = arr[:, :, 192:208].copy().view(np.int8).astype(np.float32)
        ql = arr[:, :, :128]
        qh = arr[:, :, 128:192]
        vals = np.empty((nr, K), dtype=np.float32)
        for e in range(256):
            c, w = e // 128, e % 128
            g, l = w // 32, w % 32
            qlb = ql[:, :, c * 64 + (l + 32 if g in (1, 3) else l)]
            qhb = qh[:, :, c * 32 + l]
            cnt = e % 32
            if g == 0:
                code = (qlb & 15) | (((qhb >> 0) & 3) << 4)
            elif g == 1:
                code = (qlb & 15) | (((qhb >> 2) & 3) << 4)
            elif g == 2:
                code = (qlb >> 4) | (((qhb >> 4) & 3) << 4)
            else:
                code = (qlb >> 4) | (((qhb >> 6) & 3) << 4)
            sb = (e % 256) // 32
            si = sb * 2 + (1 if cnt >= 16 else 0)
            for b in range(nb):
                vals[:, b * 256 + e] = d[:, b] * scales[:, b, si] * (code[:, b].astype(np.float32) - 32.0)
        return vals
    if type_id == 30:  # BF16
        arr = np.frombuffer(raw, dtype="<u2").reshape(nr, K)
        return (arr.astype(np.uint32) << 16).view(np.float32)
    if type_id == 0:  # F32
        return np.frombuffer(raw, dtype="<f4").reshape(nr, K).copy()
    refuse("oracle_type", f"type_id={type_id}")


def row_bytes_of(type_id, K):
    be, bb = TRAITS[type_id]
    return (K // be) * bb


def oracle_vector(paths, si, g, t, e, R, K, mode, act):
    be, bb = TRAITS[t["type_id"]]
    slice_native = (R * K // be) * bb
    off = g["data_start"] + t["offset"] + (e * slice_native if e is not None else 0)
    raw_total = slice_native
    a = act[:K].astype(np.float32)
    amax = np.max(np.abs(a)) if K else np.float32(0)
    asc = np.float32(amax / np.float32(127.0)) if amax > 0 else np.float32(1.0)
    qa = np.clip(_round_half_away(a / asc), -127, 127).astype(np.float64)
    act64 = a.astype(np.float64)
    rb = row_bytes_of(t["type_id"], K)
    out = np.empty((R,), dtype=np.float64)
    CH = 4096
    with open(paths[si], "rb") as fh:
        for r0 in range(0, R, CH):
            nr = min(CH, R - r0)
            fh.seek(off + r0 * rb)
            raw = fh.read(nr * rb)
            if len(raw) != nr * rb:
                refuse("oracle_read", f"{t['name']} got={len(raw)} want={nr * rb}")
            W = dequant_rows(raw, t["type_id"], nr, K).astype(np.float64)
            if mode in (701, 702):
                out[r0:r0 + nr] = W @ act64
            elif mode in (647, 650):
                # standalone 647/650 kernels emit W@qa directly (no asc
                # post-epilogue in sess_gemv; dev-proven: cos=1.0 with
                # dump/oracle ratio exactly 1/asc for 650 in iter2)
                out[r0:r0 + nr] = W @ qa
            else:
                out[r0:r0 + nr] = (W @ qa) * float(asc)
    return out


def cmd_oracle(args):
    paths, _parsed, by_name = load_by_name(args.shard_list)
    act = np.fromfile(args.act, dtype="<f4")
    tsv = open(os.path.join(args.probe_plan_dir, "session_plan.tsv")).read().splitlines()
    probes = []
    for line in tsv:
        f = line.split("\t")
        if f and f[0] == "#DESC":
            probes.append(dict(tok.split("=", 1) for tok in f[1:] if "=" in tok))
    cos_min = float(args.cos_min)
    rel_max = float(args.rel_max)
    ok_all = True
    for kv in probes:
        idx = int(kv["idx"])
        mode = int(kv["mode"])
        R, K = int(kv["R"]), int(kv["K"])
        name = kv["name"]
        tname, e = name, None
        if "#e=" in name:
            tname, es = name.split("#e=", 1)
            e = int(es)
        if tname not in by_name:
            refuse("oracle_tensor", name)
        si, g, t = by_name[tname]
        oracle = oracle_vector(paths, si, g, t, e, R, K, mode, act)
        dump = np.fromfile(os.path.join(args.dumps, f"desc{idx}.out.f32"), dtype="<f4").astype(np.float64)
        if dump.shape != oracle.shape:
            print(f"PROBE desc{idx} tensor={name} mode={mode} R={R} K={K} FAIL shape got={dump.shape} want={oracle.shape}")
            ok_all = False
            continue
        num = float(np.dot(dump, oracle))
        den = float(np.linalg.norm(dump) * np.linalg.norm(oracle))
        cos = num / den if den > 0 else 0.0
        rel = float(np.linalg.norm(dump - oracle) / np.linalg.norm(oracle)) if np.linalg.norm(oracle) > 0 else float("inf")
        ok = cos >= cos_min and rel < rel_max
        ok_all = ok_all and ok
        print(f"PROBE desc{idx} tensor={name} mode={mode} R={R} K={K} arena={kv.get('arena_id')} "
              f"cos={cos:.8f} rel_err={rel:.6g} pass={1 if ok else 0}")
        if mode == 650:
            da = int(np.argmax(dump))
            oa = int(np.argmax(oracle))
            top2 = np.partition(oracle, -2)[-2:]
            margin = float(top2[1] - top2[0]) if oracle.size > 1 else float("inf")
            am_ok = (da == oa)
            ok_all = ok_all and am_ok
            print(f"PROBEARGMAX desc{idx} tensor={name} dump_argmax={da} oracle_argmax={oa} "
                  f"match={1 if am_ok else 0} margin={margin:.9g} oracle_top1={float(top2[1]):.9g} oracle_top2={float(top2[0]):.9g}")
            if not am_ok:
                print(f"PROBEARGMAX_FAIL desc{idx}")
    print(f"ORACLE_{'PASS' if ok_all else 'FAIL'} probes={len(probes)} cos_min={cos_min} rel_max={rel_max}")
    return 0 if ok_all else 1


# ---------------------------------------------------------------- make-act
def cmd_make_act(args):
    n = int(args.n)
    seed = int(args.seed)
    mask = (1 << 64) - 1
    vals = np.empty((n,), dtype=np.float64)
    state = seed & mask
    for i in range(n):
        state = (state + 0x9E3779B97F4A7C15) & mask
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        z = z ^ (z >> 31)
        vals[i] = ((z >> 11) / 9007199254740992.0) * 2.0 - 1.0
    arr = vals.astype("<f4")
    if os.path.exists(args.out):
        refuse("act_out_exists", args.out)
    arr.tofile(args.out)
    h = hashlib.sha256(arr.tobytes()).hexdigest()
    print(f"ACT_OK n={n} seed={seed} bytes={arr.nbytes} sha256={h} out={args.out}")
    return 0


# ---------------------------------------------------------------- gather
def _get_scale_min_k4(j, scales):
    if j < 4:
        return scales[j] & 63, scales[j + 4] & 63
    d = (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4)
    m = (scales[j + 4] >> 4) | ((scales[j - 0] >> 6) << 4)
    return d, m


def deq_q4k_row(row):
    out = np.empty((2048,), dtype=np.float32)
    for nb in range(8):
        blk = row[nb * 144:(nb + 1) * 144]
        d = np.frombuffer(blk[0:2], dtype="<f2").astype(np.float32)[0]
        minv = np.frombuffer(blk[2:4], dtype="<f2").astype(np.float32)[0]
        scales = blk[4:16]
        qs = blk[16:144]
        base = nb * 256
        isub = 0
        for j in range(4):
            sc1, m1 = _get_scale_min_k4(isub + 0, scales)
            sc2, m2 = _get_scale_min_k4(isub + 1, scales)
            d1 = np.float32(d * np.float32(sc1))
            m1v = np.float32(minv * np.float32(m1))
            d2 = np.float32(d * np.float32(sc2))
            m2v = np.float32(minv * np.float32(m2))
            q = np.frombuffer(qs[j * 32:(j + 1) * 32], dtype=np.uint8)
            out[base + j * 64:base + j * 64 + 32] = d1 * (q & 15).astype(np.float32) - m1v
            out[base + j * 64 + 32:base + j * 64 + 64] = d2 * (q >> 4).astype(np.float32) - m2v
            isub += 2
    return out


def cmd_gather(args):
    paths, _parsed, by_name = load_by_name(args.shard_list)
    if "token_embd.weight" not in by_name:
        refuse("embed_shape", "token_embd_missing")
    si, g, t = by_name["token_embd.weight"]
    if t["type_id"] != 12 or len(t["dims"]) != 2 or t["dims"][0] != 2048:
        refuse("embed_shape", f"type={t['type_id']} dims={t['dims']}")
    vocab_tensor = int(t["dims"][1])
    if t["nbytes"] != vocab_tensor * 1152:
        refuse("embed_shape", f"nbytes={t['nbytes']} want={vocab_tensor * 1152}")
    ids = [int(x) for x in args.ids.split(",") if x != ""]
    if not ids:
        refuse("ids", "empty")
    bound = vocab_tensor
    if args.vocab is not None:
        bound = min(bound, int(args.vocab))
    for i in ids:
        if i < 0 or i >= bound or i >= vocab_tensor:
            refuse("token_id", f"id={i} bound={bound}")
    cbin = np.fromfile(args.c_bin, dtype="<f4")
    if cbin.size != len(ids) * 2048:
        refuse("c_bin_size", f"got={cbin.size} want={len(ids) * 2048}")
    cbin = cbin.reshape(len(ids), 2048)
    all_exact = True
    maxabs = 0.0
    with open(paths[si], "rb") as fh:
        for ii, i in enumerate(ids):
            fh.seek(g["data_start"] + t["offset"] + i * 1152)
            raw = fh.read(1152)
            if len(raw) != 1152:
                refuse("gather_read", f"id={i}")
            orow = deq_q4k_row(raw)
            crow = cbin[ii]
            exact = bool(np.array_equal(orow.view(np.uint32), crow.view(np.uint32)))
            md = float(np.max(np.abs(orow.astype(np.float64) - crow.astype(np.float64))))
            maxabs = max(maxabs, md)
            all_exact = all_exact and exact
            print(f"GATHER_ROW id={i} exact={1 if exact else 0} maxabs={md:.9g}")
    print(f"GATHER_{'PASS' if all_exact else 'FAIL'} ids={','.join(str(i) for i in ids)} "
          f"vocab={vocab_tensor} bound={bound} maxabs={maxabs:.9g} exact=1_required")
    return 0 if all_exact else 1


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("oracle")
    o.add_argument("--shard-list", required=True)
    o.add_argument("--probe-plan-dir", required=True)
    o.add_argument("--act", required=True)
    o.add_argument("--dumps", required=True)
    o.add_argument("--cos-min", default="0.9999")
    o.add_argument("--rel-max", default="0.01")
    o.set_defaults(fn=cmd_oracle)
    a = sub.add_parser("make-act")
    a.add_argument("--out", required=True)
    a.add_argument("--n", type=int, default=4096)
    a.add_argument("--seed", type=int, default=20261220)
    a.set_defaults(fn=cmd_make_act)
    gg = sub.add_parser("gather")
    gg.add_argument("--shard-list", required=True)
    gg.add_argument("--ids", required=True)
    gg.add_argument("--vocab", type=int, default=None)
    gg.add_argument("--c-bin", required=True)
    gg.set_defaults(fn=cmd_gather)
    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
