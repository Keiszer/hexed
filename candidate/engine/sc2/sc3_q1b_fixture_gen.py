#!/usr/bin/env python3
"""Q1-2 synthetic fixture generator + independent GGUF census + DSP probe oracle.

Modes:
  generate --out-dir DIR --seed N     write the seeded 3-shard synthetic GGUF
  census --shard-list a,b,c --out F   independent-parser census JSON
  oracle --shard-list a,b,c --probe-plan-dir D --act ACT --dumps DIR
         [--cos-min X --rel-max Y]    compare DSP probe dumps vs host oracle

Host-only. No DSP/transport symbols. Deterministic for a pinned seed on
this interpreter/numpy (regeneration hash pinned in the run notes).
"""
import argparse
import hashlib
import json
import math
import os
import struct
import sys

import numpy as np

SEED_PIN = 20261220
ALIGNMENT = 32

# ggml type traits (own table; validator cross-checks against ggml-common.h):
# type_id -> (block_elems, block_bytes)
TRAITS = {
    0: (1, 4), 1: (1, 2), 30: (1, 2),
    2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24),
    8: (32, 34), 9: (32, 36),
    10: (256, 84), 11: (256, 110), 12: (256, 144),
    13: (256, 176), 14: (256, 210), 20: (32, 18),
}
TYPE_NAMES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
              8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K",
              13: "Q5_K", 14: "Q6_K", 20: "IQ4_NL", 30: "BF16"}
MODE_FOR_TYPE = {20: 647, 6: 650, 14: 670, 8: 510, 30: 701, 2: 628, 3: 731}
TB = {628: 576, 731: 768, 670: 896, 647: 576, 650: 704, 701: 2048, 702: 4096}
IQ4NL_LUT_INT = [-127, -104, -83, -65, -49, -35, -22, -10,
                 1, 13, 25, 38, 53, 69, 89, 113]


def refuse(field, detail):
    print(f"SC3Q1BFIX_REFUSE field={field} detail={detail}")
    sys.exit(2)


# ---------------------------------------------------------------- GGUF write
def _s(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def _kv_u32(k, v):
    return _s(k) + struct.pack("<II", 4, v)


def _kv_u64(k, v):
    return _s(k) + struct.pack("<IQ", 10, v)


def _kv_str(k, v):
    return _s(k) + struct.pack("<I", 8) + _s(v)


def tensor_spec():
    """(name, type_id, dims[ne0..], mode, slice_R, slice_K) in §4 order."""
    out = []
    for L in range(5):
        out.append((f"synth.blk{L}.ffn_gate_exps", 20, [2048, 512, 256], 647, 512, 2048))
        out.append((f"synth.blk{L}.ffn_up_exps", 20, [2048, 512, 256], 647, 512, 2048))
        out.append((f"synth.blk{L}.ffn_down_exps", 20, [512, 2048, 256], 647, 2048, 512))
    out.append(("synth.output.weight", 6, [2048, 248320], 650, 248320, 2048))
    for a in range(5, 9):
        out.append((f"synth.blk{a}.attn_q.weight", 2, [2048, 2048], 628, 2048, 2048))
    for a in (5, 6):
        out.append((f"synth.blk{a}.attn_output.weight", 14, [2048, 2048], 670, 2048, 2048))
    out.append(("synth.router.weight", 0, [2048, 256], 702, 256, 2048))
    out.append(("synth.blk0.ssm_out", 30, [2048, 2048], 701, 2048, 2048))
    out.append(("synth.blk0.hc_down_inject", 8, [2048, 260], 510, 260, 2048))
    return out


def native_bytes_of(type_id, dims):
    be, bb = TRAITS[type_id]
    n = 1
    for d in dims:
        n *= d
    if n % be:
        refuse("native_elems", f"type={type_id} dims={dims}")
    return n // be * bb


def pack_bytes_of(mode, type_id, dims, slice_R, slice_K):
    if mode is None:
        return native_bytes_of(type_id, dims)
    if mode == 510:
        Rp = (slice_R + 7) // 8 * 8
        return Rp * (slice_K + (slice_K // 32) * 2)
    if mode == 702 and len(dims) == 2:
        R, K = slice_R, slice_K
    else:
        R, K = slice_R, slice_K
    rows_per = ((R + 7) // 8 * 8) // 8
    ntiles = (rows_per + 31) // 32
    ext = 8 * ntiles * (K // 32) * TB[mode]
    nslices = dims[2] if len(dims) == 3 else 1
    return ext * nslices


def _rng(seed, idx):
    return np.random.default_rng(np.random.SeedSequence([seed, idx]))


def _fp16_uniform(rng, shape):
    return (rng.uniform(0.25, 1.75, size=shape).astype("<f2"))


def gen_tensor_chunks(type_id, dims, rng, rows_chunk=4096):
    """Yield native byte chunks for one tensor (2D: R=dims[1] rows)."""
    if len(dims) == 3:
        K, R, ns = dims
        for _e in range(ns):
            yield from gen_tensor_chunks(type_id, [K, R], rng, rows_chunk)
        return
    K, R = dims
    kt = K // 32
    r0 = 0
    while r0 < R:
        nr = min(rows_chunk, R - r0)
        if type_id in (20, 2):  # IQ4_NL / Q4_0: 18B blocks
            d = _fp16_uniform(rng, (nr, kt))
            qs = rng.integers(0, 256, size=(nr, kt, 16), dtype=np.uint8)
            arr = np.empty((nr * kt, 18), dtype=np.uint8)
            arr[:, :2] = d.view(np.uint8).reshape(-1, 2)
            arr[:, 2:] = qs.reshape(-1, 16)
            yield arr.tobytes()
        elif type_id == 6:  # Q5_0: 22B blocks
            d = _fp16_uniform(rng, (nr, kt))
            qh = rng.integers(0, 256, size=(nr, kt, 4), dtype=np.uint8)
            qs = rng.integers(0, 256, size=(nr, kt, 16), dtype=np.uint8)
            arr = np.empty((nr * kt, 22), dtype=np.uint8)
            arr[:, :2] = d.view(np.uint8).reshape(-1, 2)
            arr[:, 2:6] = qh.reshape(-1, 4)
            arr[:, 6:] = qs.reshape(-1, 16)
            yield arr.tobytes()
        elif type_id == 14:  # Q6_K: 210B per 256
            nb = K // 256
            d = _fp16_uniform(rng, (nr, nb))
            scales = rng.integers(-8, 9, size=(nr, nb, 16)).astype(np.int8)
            ql = rng.integers(0, 256, size=(nr, nb, 128), dtype=np.uint8)
            qh = rng.integers(0, 256, size=(nr, nb, 64), dtype=np.uint8)
            arr = np.empty((nr * nb, 210), dtype=np.uint8)
            a3 = arr.reshape(nr, nb, 210)
            a3[:, :, :128] = ql
            a3[:, :, 128:192] = qh
            a3[:, :, 192:208] = scales.view(np.uint8)
            a3[:, :, 208:210] = d.view(np.uint8).reshape(nr, nb, 2)
            yield arr.tobytes()
        elif type_id == 8:  # Q8_0: 34B blocks
            d = _fp16_uniform(rng, (nr, kt))
            qs = rng.integers(-128, 128, size=(nr, kt, 32)).astype(np.int8)
            arr = np.empty((nr * kt, 34), dtype=np.uint8)
            arr[:, :2] = d.view(np.uint8).reshape(-1, 2)
            arr[:, 2:] = qs.view(np.uint8).reshape(-1, 32)
            yield arr.tobytes()
        elif type_id == 30:  # BF16
            v = rng.uniform(-1.0, 1.0, size=(nr, K)).astype(np.float32)
            bits = (v.view(np.uint32) >> 16).astype("<u2")
            yield bits.tobytes()
        elif type_id == 0:  # F32
            v = (rng.standard_normal(size=(nr, K)) * 0.05).astype("<f4")
            yield v.tobytes()
        else:
            refuse("gen_type", f"type_id={type_id}")
        r0 += nr


def cmd_generate(args):
    if os.path.exists(args.out_dir):
        refuse("out_dir", f"preexisting path={args.out_dir}")
    os.makedirs(args.out_dir)
    seed = int(args.seed)
    specs = tensor_spec()
    shard_of = []
    for i in range(len(specs)):
        shard_of.append(0 if i < 6 else (1 if i < 12 else 2))
    shard_names = [f"synth-{j:05d}-of-00003.gguf" for j in range(3)]
    spec_tensors = []
    shard_sha = []
    shard_size = []
    for s in range(3):
        idxs = [i for i in range(len(specs)) if shard_of[i] == s]
        # header length is offset-value independent: build with dummy offsets
        def build_header(offsets):
            kv = _kv_str("general.name", "sc3-q1b-synthetic")
            kv += _kv_u32("general.alignment", ALIGNMENT)
            nkv_extra = 0
            if s == 0:
                kv += _kv_u32("split.no", 0)
                kv += _kv_u32("split.count", 3)
                kv += _kv_u64("split.tensors.count", len(idxs))
                nkv_extra = 3
            hdr = b"GGUF" + struct.pack("<IQQ", 3, len(idxs), 2 + nkv_extra) + kv
            for j, i in enumerate(idxs):
                name, tid, dims, _m, _sr, _sk = specs[i]
                hdr += _s(name) + struct.pack("<I", len(dims))
                for d in dims:
                    hdr += struct.pack("<Q", d)
                hdr += struct.pack("<IQ", tid, offsets[j])
            return hdr
        dummy = build_header([0] * len(idxs))
        data_start = (len(dummy) + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT
        offsets = []
        cur = 0
        for i in idxs:
            _n, tid, dims, _m, _sr, _sk = specs[i]
            offsets.append(cur)
            cur = (cur + native_bytes_of(tid, dims) + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT
        header = build_header(offsets)
        assert len(header) == len(dummy)
        path = os.path.join(args.out_dir, shard_names[s])
        h = hashlib.sha256()
        with open(path, "wb") as f:
            def w(b):
                f.write(b)
                h.update(b)
            w(header)
            w(b"\x00" * (data_start - len(header)))
            for j, i in enumerate(idxs):
                name, tid, dims, mode, sR, sK = specs[i]
                want = native_bytes_of(tid, dims)
                rng = _rng(seed, i)
                got = 0
                for chunk in gen_tensor_chunks(tid, dims, rng):
                    w(chunk)
                    got += len(chunk)
                if got != want:
                    refuse("generation_size", f"name={name} got={got} want={want}")
                pad = offsets[j] + want
                nxt = offsets[j + 1] if j + 1 < len(idxs) else None
                # we have written contiguously from data_start; pad to next
                cur_off = offsets[j] + want
                if nxt is not None:
                    w(b"\x00" * (nxt - cur_off))
                    cur_off = nxt
                pb = pack_bytes_of(mode, tid, dims, sR, sK)
                spec_tensors.append({
                    "name": name, "type_id": tid, "type_name": TYPE_NAMES[tid],
                    "dims": dims, "mode": mode, "R": dims[1], "K": dims[0],
                    "slice_R": sR, "slice_K": sK,
                    "n_slices": dims[2] if len(dims) == 3 else 1,
                    "expert_stride_bytes": pb // (dims[2] if len(dims) == 3 else 1),
                    "pad_rows": ((sR + 7) // 8 * 8 - sR) if mode == 510 else 0,
                    "native_bytes": want, "pack_bytes": pb,
                    "shard_index": s, "shard_file": shard_names[s],
                    "file_offset": data_start + offsets[j],
                })
        shard_sha.append(h.hexdigest())
        shard_size.append(os.path.getsize(path))
        print(f"SC3Q1BFIX_SHARD shard={s} tensors={len(idxs)} size={shard_size[-1]} sha256={shard_sha[-1]}")
    tot_native = sum(t["native_bytes"] for t in spec_tensors)
    tot_pack = sum(t["pack_bytes"] for t in spec_tensors)
    spec = {"format": "sc3-q1b-fixture/v1", "seed": seed,
            "shards": shard_names, "shard_sha256": shard_sha, "shard_sizes": shard_size,
            "tensors": spec_tensors, "total_native_bytes": tot_native,
            "total_pack_bytes": tot_pack}
    with open(os.path.join(args.out_dir, "fixture-spec.json"), "w") as f:
        json.dump(spec, f, indent=1, sort_keys=True)
        f.write("\n")
    print(f"SC3Q1BFIX_OK tensors={len(spec_tensors)} native={tot_native} pack={tot_pack} seed={seed}")
    return 0


# ---------------------------------------------------------------- GGUF parse
KV_ELEM_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


class Reader:
    def __init__(self, path):
        self.f = open(path, "rb")
        self.data = self.f.read()
        self.pos = 0

    def take(self, n):
        b = self.data[self.pos:self.pos + n]
        if len(b) != n:
            refuse("census_truncated", f"pos={self.pos} need={n}")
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
                    refuse("census_kv_array_type", f"elem_type={et}")
                self.take(ln * KV_ELEM_SIZES[et])
        elif vt in KV_ELEM_SIZES:
            self.take(KV_ELEM_SIZES[vt])
        else:
            refuse("census_kv_type", f"type={vt}")


def parse_gguf(path):
    r = Reader(path)
    magic = r.take(4)
    if magic != b"GGUF":
        refuse("census_magic", path)
    version = r.u32()
    if version != 3:
        refuse("census_version", f"{path} version={version}")
    nt = r.u64()
    nkv = r.u64()
    kv = {}
    alignment = 32
    for _ in range(nkv):
        k = r.string()
        vt = r.u32()
        if k == "general.alignment" and vt == 4:
            alignment = r.u32()
            kv[k] = alignment
        elif k in ("split.no", "split.count", "split.tensors.count") and vt in KV_ELEM_SIZES and vt != 6:
            fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
                   10: "<Q", 11: "<q"}[vt]
            kv[k] = int(struct.unpack(fmt, r.take(struct.calcsize(fmt)))[0])
        else:
            r.skip_value(vt)
    tensors = []
    for _ in range(nt):
        name = r.string()
        nd = r.u32()
        dims = [r.u64() for _ in range(nd)]
        tid = r.u32()
        off = r.u64()
        tensors.append({"name": name, "dims": dims, "type_id": tid, "offset": off})
    header_end = r.pos
    data_start = (header_end + alignment - 1) // alignment * alignment
    r.f.close()
    return {"path": path, "alignment": alignment, "data_start": data_start,
            "kv": kv, "tensors": tensors, "file_size": os.path.getsize(path)}


def mode_and_shape(t):
    tid = t["type_id"]
    dims = t["dims"]
    if tid == 0 and len(dims) == 1:
        return "RAW_1D", dims[0], 1, 1, dims[0], 1
    mode = MODE_FOR_TYPE.get(tid)
    if tid == 0 and len(dims) >= 2:
        mode = 702
    if len(dims) == 3:
        K, R, ns = dims
        if mode is not None and K % 32:
            mode = None
        return mode, R, K, R, K, ns
    if len(dims) == 2:
        K, R = dims
        if mode is not None and K % 32:
            mode = None  # K=4 conv-class tensors: converter fallback, not tiled
        return mode, R, K, R, K, 1
    return mode, dims[0], 1, dims[0], 1, 1


def census_tensor(t, shard_index, data_start):
    mode, R, K, sR, sK, ns = mode_and_shape(t)
    nb = native_bytes_of(t["type_id"], t["dims"])
    if mode == 510:
        Rp = (sR + 7) // 8 * 8
        pb = Rp * (sK + (sK // 32) * 2) * ns
        pad_rows = Rp - sR
    elif mode is None or mode == "RAW_1D":
        pb = nb
        pad_rows = 0
    else:
        Rp = (sR + 7) // 8 * 8
        rows_per = Rp // 8
        ntiles = (rows_per + 31) // 32
        pb = 8 * ntiles * (sK // 32) * TB[mode] * ns
        pad_rows = Rp - sR
    return {"name": t["name"], "type_id": t["type_id"],
            "type_name": TYPE_NAMES.get(t["type_id"], f"TYPE{t['type_id']}"),
            "ndims": len(t["dims"]), "dims": t["dims"],
            "mode": mode, "R": R, "K": K, "slice_R": sR, "slice_K": sK,
            "n_slices": ns, "expert_stride_bytes": (pb // ns if ns else pb),
            "pad_rows": pad_rows, "native_bytes": nb, "pack_bytes": pb,
            "shard_index": shard_index,
            "file_offset": data_start + t["offset"]}


def cmd_census(args):
    paths = [p for p in args.shard_list.split(",") if p]
    if not paths:
        refuse("shard_list", "empty")
    if os.path.exists(args.out):
        refuse("out_exists", args.out)
    shards = []
    tensors = []
    for si, p in enumerate(paths):
        g = parse_gguf(p)
        shards.append({"path": p, "shard_index": si, "alignment": g["alignment"],
                       "data_start": g["data_start"], "file_size": g["file_size"],
                       "split_no": g["kv"].get("split.no"),
                       "split_count": g["kv"].get("split.count"),
                       "split_tensors_count": g["kv"].get("split.tensors.count"),
                       "n_tensors": len(g["tensors"])})
        for t in g["tensors"]:
            tensors.append(census_tensor(t, si, g["data_start"]))
    cen = {"format": "sc3-q1b-census/v1", "shards": shards, "tensors": tensors,
           "total_tensors": len(tensors),
           "total_native_bytes": sum(t["native_bytes"] for t in tensors),
           "total_pack_bytes": sum(t["pack_bytes"] for t in tensors)}
    with open(args.out, "w") as f:
        json.dump(cen, f, indent=1, sort_keys=True)
        f.write("\n")
    print(f"SC3Q1BCENSUS_OK tensors={len(tensors)} native={cen['total_native_bytes']} pack={cen['total_pack_bytes']}")
    return 0


# ---------------------------------------------------------------- oracle
def _round_half_away(x):
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def dequant_native_slice(tinfo_bytes, type_id, R, K):
    """float32 dequantized (R,K) matrix from native slice bytes."""
    kt = K // 32
    if type_id in (20, 2):
        arr = np.frombuffer(tinfo_bytes, dtype=np.uint8).reshape(R, kt, 18)
        d = arr[:, :, :2].copy().view("<f2").reshape(R, kt).astype(np.float32)
        qs = arr[:, :, 2:]
        codes = np.empty((R, kt, 32), dtype=np.int32)
        codes[:, :, :16] = qs & 15
        codes[:, :, 16:] = qs >> 4
        if type_id == 20:
            lut = np.array(IQ4NL_LUT_INT, dtype=np.float32)
            vals = d[:, :, None] * lut[codes]
        else:
            vals = d[:, :, None] * (codes.astype(np.float32) - 8.0)
        return vals.reshape(R, K)
    if type_id == 14:
        nb = K // 256
        arr = np.frombuffer(tinfo_bytes, dtype=np.uint8).reshape(R, nb, 210)
        d = arr[:, :, 208:210].copy().view("<f2").astype(np.float32)[:, :, 0]
        scales = arr[:, :, 192:208].copy().view(np.int8).astype(np.float32)
        ql = arr[:, :, :128]
        qh = arr[:, :, 128:192]
        vals = np.empty((R, K), dtype=np.float32)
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
    refuse("oracle_type", f"type_id={type_id}")


def cmd_oracle(args):
    paths = [p for p in args.shard_list.split(",") if p]
    parsed = [parse_gguf(p) for p in paths]
    by_name = {}
    for si, g in enumerate(parsed):
        for t in g["tensors"]:
            if t["name"] in by_name:
                refuse("oracle_dup", t["name"])
            by_name[t["name"]] = (si, g, t)
    act = np.fromfile(args.act, dtype="<f4")
    tsv = open(os.path.join(args.probe_plan_dir, "session_plan.tsv")).read().splitlines()
    probes = []
    for line in tsv:
        f = line.split("\t")
        if f and f[0] == "#DESC":
            kv = dict(tok.split("=", 1) for tok in f[1:] if "=" in tok)
            probes.append(kv)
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
        be, bb = TRAITS[t["type_id"]]
        slice_native = (R * K // be) * bb
        off = g["data_start"] + t["offset"] + (e * slice_native if e is not None else 0)
        with open(paths[si], "rb") as fh:
            fh.seek(off)
            raw = fh.read(slice_native)
        if len(raw) != slice_native:
            refuse("oracle_read", f"{name} got={len(raw)} want={slice_native}")
        W = dequant_native_slice(raw, t["type_id"], R, K).astype(np.float64)
        a = act[:K].astype(np.float32)
        amax = np.max(np.abs(a)) if K else np.float32(0)
        asc = np.float32(amax / np.float32(127.0)) if amax > 0 else np.float32(1.0)
        qa = np.clip(_round_half_away(a / asc), -127, 127).astype(np.float64)
        if mode == 647:
            oracle = W @ qa
        else:
            oracle = (W @ qa) * float(asc)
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
    print(f"ORACLE_{'PASS' if ok_all else 'FAIL'} probes={len(probes)} cos_min={cos_min} rel_max={rel_max}")
    return 0 if ok_all else 1


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--out-dir", required=True)
    g.add_argument("--seed", type=int, default=SEED_PIN)
    g.set_defaults(fn=cmd_generate)
    c = sub.add_parser("census")
    c.add_argument("--shard-list", required=True)
    c.add_argument("--out", required=True)
    c.set_defaults(fn=cmd_census)
    o = sub.add_parser("oracle")
    o.add_argument("--shard-list", required=True)
    o.add_argument("--probe-plan-dir", required=True)
    o.add_argument("--act", required=True)
    o.add_argument("--dumps", required=True)
    o.add_argument("--cos-min", default="0.9999")
    o.add_argument("--rel-max", default="0.01")
    o.set_defaults(fn=cmd_oracle)
    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
