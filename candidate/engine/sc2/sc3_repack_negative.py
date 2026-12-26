#!/usr/bin/env python3
"""S-C3 Phase 1 offline tooling (D6: Python offline only; the packer and
validator are native C). Subcommands:

  make-case CASE --src GGUF --dst PATH [--census JSON]
      Build one malformed scratch input for the battery. Cases:
      bad_magic truncated_header truncated_tensor_dir align_zero
      align48 align131072 offset_misalign overlap span_past_eof
      offset_wrap elems_overflow elems_block shape_gate_K100
      shape_gate_R ndims5 zero_dim duplicate_name type_mutated
      truncated_payload sha_mismatch census_mismatch
      Prints one line describing the mutation; caller runs the C
      packer and asserts a loud named refusal.

  check-manifest MANIFEST [--census JSON]
      Independent (third) recomputation of every pinned manifest
      number: totals, mode/type counts, sequential pack offsets,
      1GiB plan, 512MiB x3 plan, strict 2x512 scan
      (must find zero feasible boundaries) and relocated
      extents. Optional census cross-check of all 310 records.

  sample-crosscheck --gguf GGUF --manifest M --blobs B [--gguf-py DIR]
      Sampled-row dequant cross-check (V6): rows of blk.0
      Q4_1 down (731), blk.0 Q4_0 attn_q (628) and token_embd rows
      {0,75,151935} (670, plus segment-pad zero checks), dequantized
      in Python from native GGUF bytes and from pack tiles with
      struct '<e' fp16 handling (independent of both C programs).
      When a gguf-py tree is supplied its dequantize() is also run
      on the native rows and compared. 670 uses the recorded
      fp16-dv tolerance class; 628/731 must match bit-exactly as
      float32 values.
"""
import argparse
import json
import mmap
import struct
import sys

PINNED_SHA = "c876f159707a4e4f70e045106c69db15bfc935a4981706fd4f65c6e7ea1e81c5"
C = 1 << 29
H = 131072


# ---------------------------------------------------------------- GGUF scan
class Scan:
    def __init__(self, path):
        self.f = open(path, "rb")
        self.f.seek(0, 2)
        self.file_size = self.f.tell()
        self.f.seek(0)
        magic = self._bytes(4)
        assert magic == b"GGUF", magic
        self.version = self._u32()
        assert self.version == 3
        self.n_tensors = self._u64()
        self.n_kv = self._u64()
        self.align_pos = None
        self.alignment = 32
        for _ in range(self.n_kv):
            key = self._str()
            vt = self._u32()
            if key == "general.alignment":
                self.align_pos = self.f.tell()
                self.alignment = self._u32()
            else:
                self._skip(vt)
        self.kv_end = self.f.tell()
        self.tensors = []
        for idx in range(self.n_tensors):
            name_pos = self.f.tell()
            name = self._str()
            ndims_pos = self.f.tell()
            nd = self._u32()
            dims_pos = [self.f.tell() + 8 * i for i in range(nd)]
            dims = [self._u64() for _ in range(nd)]
            type_pos = self.f.tell()
            ty = self._u32()
            off_pos = self.f.tell()
            off = self._u64()
            self.tensors.append(dict(
                idx=idx, name=name, name_bytes_pos=name_pos + 8,
                ndims=nd, ndims_pos=ndims_pos, dims=dims, dims_pos=dims_pos,
                type_id=ty, type_pos=type_pos, offset=off, offset_pos=off_pos))
        self.header_end = self.f.tell()
        a = self.alignment or 32
        self.data_start = ((self.header_end + a - 1) // a) * a
        self.f.close()

    def _bytes(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise ValueError("short read")
        return b

    def _u16(self):
        return struct.unpack("<H", self._bytes(2))[0]

    def _u32(self):
        return struct.unpack("<I", self._bytes(4))[0]

    def _u64(self):
        return struct.unpack("<Q", self._bytes(8))[0]

    def _str(self):
        n = self._u64()
        return self._bytes(n).decode("utf-8", "surrogateescape")

    def _skip(self, vt):
        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if vt == 8:
            n = self._u64()
            self.f.seek(n, 1)
        elif vt == 9:
            et = self._u32()
            ln = self._u64()
            if et == 8:
                for _ in range(ln):
                    n = self._u64()
                    self.f.seek(n, 1)
            else:
                self.f.seek(sizes[et] * ln, 1)
        elif vt in sizes:
            self.f.seek(sizes[vt], 1)
        else:
            raise ValueError(f"bad kv type {vt}")

    def by_name(self, name):
        for t in self.tensors:
            if t["name"] == name:
                return t
        raise KeyError(name)


def copy_prefix(src, dst, nbytes):
    with open(src, "rb") as a, open(dst, "wb") as b:
        left = nbytes
        while left > 0:
            chunk = a.read(min(1 << 20, left))
            if not chunk:
                break
            b.write(chunk)
            left -= len(chunk)


def make_sparse_full(src, dst, scan, patches):
    """Full logical size, copied header prefix, zero payload (sparse),
    then byte patches [(offset, bytes), ...]."""
    with open(src, "rb") as a:
        head = a.read(scan.data_start)
    with open(dst, "wb") as b:
        b.truncate(scan.file_size)
        b.seek(0)
        b.write(head)
        for off, data in patches:
            b.seek(off)
            b.write(data)


def patch_in_file(path, patches):
    with open(path, "r+b") as f:
        for off, data in patches:
            f.seek(off)
            f.write(data)


def make_case(case, src, dst, census):
    scan = Scan(src)
    tok = scan.by_name("token_embd.weight")
    attn_q = scan.by_name("blk.0.attn_q.weight")
    first = scan.tensors[0]
    desc = ""
    if case == "bad_magic":
        copy_prefix(src, dst, scan.data_start)
        patch_in_file(dst, [(0, b"X")])
        desc = "byte0 of GGUF magic flipped"
    elif case == "truncated_header":
        copy_prefix(src, dst, 1000)
        desc = "file truncated to 1000 bytes inside KV header"
    elif case == "truncated_tensor_dir":
        copy_prefix(src, dst, scan.kv_end + 100)
        desc = "file truncated 100 bytes into tensor directory"
    elif case in ("align_zero", "align48", "align131072"):
        # The pinned file carries NO general.alignment KV (default 32),
        # so insert one at the end of the KV block and bump n_kv. The
        # parser's W11-strict alignment check fires right after KV.
        val = {"align_zero": 0, "align48": 48, "align131072": 131072}[case]
        with open(src, "rb") as f:
            head = bytearray(f.read(scan.kv_end))
            rest = f.read(scan.data_start - scan.kv_end)
        nkv = struct.unpack_from("<Q", head, 16)[0]
        struct.pack_into("<Q", head, 16, nkv + 1)
        key = b"general.alignment"
        entry = struct.pack("<Q", len(key)) + key + struct.pack("<II", 4, val)
        with open(dst, "wb") as f:
            f.write(bytes(head) + entry + rest)
        desc = f"general.alignment KV inserted (absent in pinned file) with value {val}; n_kv incremented"
    elif case == "offset_misalign":
        copy_prefix(src, dst, scan.data_start)
        patch_in_file(dst, [(tok["offset_pos"], struct.pack("<Q", tok["offset"] + 1))])
        desc = "token_embd offset +1 (offset%alignment!=0)"
    elif case == "overlap":
        make_sparse_full(src, dst, scan,
                         [(tok["offset_pos"], struct.pack("<Q", first["offset"]))])
        desc = "token_embd offset set to first tensor offset (span overlap)"
    elif case == "span_past_eof":
        rel = scan.file_size - scan.data_start  # file_offset == file_size
        make_sparse_full(src, dst, scan,
                         [(first["offset_pos"], struct.pack("<Q", rel))])
        desc = f"{first['name']} offset set so span starts at EOF (past-EOF span)"
    elif case == "offset_wrap":
        copy_prefix(src, dst, scan.data_start)
        patch_in_file(dst, [(tok["offset_pos"], struct.pack("<Q", 0xFFFFFFFFFFFFFF00))])
        desc = "token_embd offset patched near 2^64 (wrap)"
    elif case == "elems_overflow":
        copy_prefix(src, dst, scan.data_start)
        patch_in_file(dst, [(tok["dims_pos"][0], struct.pack("<Q", 1 << 33)),
                            (tok["dims_pos"][1], struct.pack("<Q", 1 << 33))])
        desc = "token_embd dims patched to 2^33 x 2^33 (elems product overflow, checked before dim_too_large)"
    elif case == "elems_block":
        copy_prefix(src, dst, scan.data_start)
        patch_in_file(dst, [(attn_q["dims_pos"][0], struct.pack("<Q", 100)),
                            (attn_q["dims_pos"][1], struct.pack("<Q", 2049))])
        desc = "blk.0.attn_q K=100,R=2049 patched (elems=204900, elems%32!=0; checked before shape gate)"
    elif case == "shape_gate_K100":
        copy_prefix(src, dst, scan.data_start)
        patch_in_file(dst, [(attn_q["dims_pos"][0], struct.pack("<Q", 100))])
        desc = "blk.0.attn_q K patched 2048->100 (K%256 shape gate; elems%32 still passes)"
    elif case == "shape_gate_R":
        copy_prefix(src, dst, scan.data_start)
        patch_in_file(dst, [(attn_q["dims_pos"][1], struct.pack("<Q", 2049))])
        desc = "blk.0.attn_q R patched 2048->2049 (R%8!=0, elems%block still passes)"
    elif case == "ndims5":
        copy_prefix(src, dst, scan.data_start)
        patch_in_file(dst, [(tok["ndims_pos"], struct.pack("<I", 5))])
        desc = "token_embd ndims patched 2->5"
    elif case == "zero_dim":
        copy_prefix(src, dst, scan.data_start)
        patch_in_file(dst, [(attn_q["dims_pos"][0], struct.pack("<Q", 0))])
        desc = "blk.0.attn_q K patched to 0"
    elif case == "duplicate_name":
        copy_prefix(src, dst, scan.data_start)
        t1 = scan.by_name("blk.1.attn_q.weight")
        # name bytes: find the '1' in blk.1...
        pos = t1["name_bytes_pos"] + len("blk.")
        with open(dst, "r+b") as f:
            f.seek(pos)
            assert f.read(1) == b"1"
            f.seek(pos)
            f.write(b"0")
        desc = "blk.1.attn_q.weight renamed to blk.0.attn_q.weight (duplicate)"
    elif case == "type_mutated":
        copy_prefix(src, dst, scan.data_start)
        patch_in_file(dst, [(attn_q["type_pos"], struct.pack("<I", 999))])
        desc = "blk.0.attn_q type_id patched 2->999 (no traits entry)"
    elif case == "truncated_payload":
        copy_prefix(src, dst, 100_000_000)
        desc = "file truncated to 100000000 bytes (payload spans past EOF)"
    elif case == "sha_mismatch":
        make_sparse_full(src, dst, scan, [(100_000_000, b"\x01")])
        desc = "one payload byte flipped at offset 100000000 in a full-size copy (sha256 gate)"
    elif case == "census_mismatch":
        if not census:
            raise SystemExit("census_mismatch needs --census")
        with open(census) as f:
            doc = json.load(f)
        for t in doc["tensors"]:
            if t["name"] == "token_embd.weight":
                t["file_offset"] += 32
        with open(dst, "w") as f:
            json.dump(doc, f)
        desc = "census copy: token_embd file_offset +32"
    else:
        raise SystemExit(f"unknown case {case}")
    print(f"MAKE_CASE case={case} dst={dst} desc={desc}")
    return 0


# ---------------------------------------------------------------- manifest
def check_manifest(path, census_path):
    with open(path) as f:
        m = json.load(f)
    ts = m["tensors"]
    errs = []

    def chk(cond, msg):
        if not cond:
            errs.append(msg)

    chk(m["format"] == "sc3-repack-phase1/v1", "format")
    chk(m["gguf"]["sha256"] == PINNED_SHA, "gguf sha pinned")
    chk(m["gguf"]["size"] == 1056782912, "gguf size")
    chk(m["gguf"]["alignment"] == 32 and m["gguf"]["data_start"] == 5952064, "gguf hdr")
    chk(len(ts) == 310, "tensor count 310")
    from collections import Counter
    chk(Counter(t["type"] for t in ts) == Counter({"Q4_0": 193, "F32": 113, "Q4_1": 3, "Q6_K": 1}), "type counts")
    chk(Counter(t["mode_pack"] for t in ts) == Counter({"628": 193, "731": 3, "670": 1, "RAW_1D": 113}), "mode counts")
    q41 = sorted(t["name"] for t in ts if t["type"] == "Q4_1")
    chk(q41 == ["blk.0.ffn_down.weight", "blk.1.ffn_down.weight", "blk.2.ffn_down.weight"], "q41 names")
    chk(not any(t["name"] == "output.weight" for t in ts), "no output.weight")
    alias = [t for t in ts if "EMBED_GATHER_ALIAS" in t["role_flags"]]
    chk(len(alias) == 1 and alias[0]["name"] == "token_embd.weight", "tied alias count==1")
    chk("LM_HEAD_GEMV_670" in alias[0]["role_flags"], "tied lm_head role") if alias else None
    chk(alias and alias[0]["pad_rows"] == 128 and alias[0]["ntiles_per_seg"] == 594
        and alias[0]["pack_nbytes"] == 272498688, "token pad/tiles/bytes")
    # sequential offsets
    cur = 0
    hdr = tuple(sorted((t["layer"], t["idx"]) for t in ts))
    chk([(t["layer"], t["idx"]) for t in ts] == list(hdr), "manifest in strict (layer,idx) order")
    for t in ts:
        chk(t["pack_offset"] == cur and t["pack_offset"] % 128 == 0, f"offset seq {t['name']}")
        if t["mode_pack"] == "RAW_1D":
            chk(t["tb"] == 0 and t["pack_nbytes"] == t["native_nbytes"], f"raw sizing {t['name']}")
        cur += t["pack_nbytes"]
    chk(cur == 1072795648, f"pack total {cur}")
    chk(m["pack"]["total_bytes"] == 1072795648 and m["pack"]["align_pad_bytes"] == 0, "pack header fields")
    per = {}
    for mode in ("628", "731", "670", "RAW_1D"):
        per[mode] = sum(t["pack_nbytes"] for t in ts if t["mode_pack"] == mode)
    chk(per == {"628": 771489792, "731": 28311552, "670": 272498688, "RAW_1D": 495616}, f"per-mode bytes {per}")
    # arena plans
    ap = m["arena_plans"]
    chk(ap["plan_1gib_1arena"]["total_bytes"] == 1072926720, "1gib total")
    chk(ap["plan_1gib_1arena"]["margin_bytes"] == 815104, "1gib margin")
    chk(ap["plan_512mib_3arena"]["arena_blobs_bytes"] == [534537216, 509921280, 28337152], "512x3 blobs")
    chk(ap["plan_512mib_3arena"]["arena_total_bytes"] == [534668288, 510052352, 28468224], "512x3 totals")
    chk(ap["plan_512mib_3arena"]["arena_margin_bytes"] == [2202624, 26818560, 508402688], "512x3 margins")
    # recompute 512x3 membership from layers
    sums3 = [0, 0, 0]
    for t in ts:
        a = 0 if t["layer"] <= 8 else (1 if t["layer"] <= 26 else 2)
        sums3[a] += t["pack_nbytes"]
        chk(t["arena_id_512mib"] == a, f"512x3 id {t['name']}")
    chk(sums3 == [534537216, 509921280, 28337152], "512x3 recomputed sums")
    # strict 2 scan
    sizes = [t["pack_nbytes"] for t in ts]
    tot = sum(sizes)
    for hh in (0, 4096, 65536, 131072):
        pref = 0
        feas = 0
        for b in range(len(sizes) + 1):
            if pref + hh <= C and tot - pref <= C:
                feas += 1
            if b < len(sizes):
                pref += sizes[b]
        chk(feas == 0, f"strict2 feasible H={hh} count={feas}")
    sp = ap["plan_2x512mib_strict"]
    chk(sp["status"] == "INFEASIBLE", "strict status")
    chk(sp["cum_after_blk8_bytes"] == 534537216, "cum blk8")
    chk(sp["remainder_after_blk8_bytes"] == 538258432, "remainder blk8")
    chk(sp["remainder_over_cap_bytes"] == 1387520, "remainder over")
    chk(sp["required_prefix_window_h131072"] == [1387520, 2202624], f"window {sp['required_prefix_window_h131072']}")
    chk(sp["attainable_prefix_after_blk9_attn_norm_bytes"] == 1188352, "attainable attn_norm prefix")
    chk(sp["attainable_after_blk9_attn_output_bytes"] == 3547648, "attainable attn_output prefix")
    # relocated
    rp = ap["plan_2x512mib_relocated"]
    chk(rp["status"] == "FEASIBLE_NONSTRICT", "relocated status")
    chk(rp["arena_blobs_bytes"] == [536739840, 536055808], "reloc blobs")
    chk(rp["arena_margin_bytes"] == [0, 684032], "reloc margins")
    sums2 = [0, 0]
    for t in ts:
        a0 = (t["name"] == "token_embd.weight"
              or (0 <= t["layer"] <= 8 and t["mode_pack"] != "RAW_1D")
              or t["name"] in ("blk.9.attn_k.weight", "blk.9.attn_v.weight"))
        a = 0 if a0 else 1
        sums2[a] += t["pack_nbytes"]
        chk(t["arena_id_2x512_relocated"] == a, f"reloc id {t['name']}")
    chk(sums2 == [536739840, 536055808], "reloc recomputed sums")
    for t in ts:
        chk(t["arena_id_1gib"] == 0 and t["off_in_arena_1gib"] == H + t["pack_offset"], f"1gib off {t['name']}")
    if census_path:
        with open(census_path) as f:
            cen = {t["name"]: t for t in json.load(f)["tensors"]}
        chk(len(cen) == 310, "census count")
        for t in ts:
            c = cen.get(t["name"])
            chk(c is not None, f"census has {t['name']}")
            if c:
                chk(c["type_id"] == t["type_id"] and c["nbytes"] == t["native_nbytes"]
                    and c["file_offset"] == t["native_file_offset"] and c["shard"] == 0,
                    f"census record {t['name']}")
                chk(c["dims"][0] == t["K"] and (len(c["dims"]) < 2 or c["dims"][1] == t["R"]),
                    f"census dims {t['name']}")
    if errs:
        print("CHECK_MANIFEST_FAIL errors=" + "; ".join(errs[:12]) + f" (total {len(errs)})")
        return 1
    print(f"CHECK_MANIFEST_PASS tensors=310 pack=1072795648 per_mode={per} "
          f"1gib_total=1072926720 margin=815104 512x3={sums3} reloc={sums2} "
          f"strict2_feasible=0 window=[1387520,2202624]")
    return 0


# ---------------------------------------------------------------- sampling
def fp16(b):
    return struct.unpack("<e", bytes(b))[0]


def q4_nib(qs, p):
    return (qs[p] & 0xF) if p < 16 else (qs[p - 16] >> 4)


def native_row_dequant(mm, tinfo, r):
    """Python-float dequant of one native row. Returns list[float]."""
    K, R = tinfo["K"], tinfo["R"]
    base = tinfo["native_file_offset"]
    out = [0.0] * K
    ty = tinfo["type"]
    if ty == "Q4_0":
        nkt = K // 32
        for kt in range(nkt):
            blk = mm[base + (r * nkt + kt) * 18: base + (r * nkt + kt) * 18 + 18]
            d = fp16(blk[0:2])
            for p in range(32):
                out[kt * 32 + p] = d * (q4_nib(blk[2:], p) - 8)
    elif ty == "Q4_1":
        nkt = K // 32
        for kt in range(nkt):
            blk = mm[base + (r * nkt + kt) * 20: base + (r * nkt + kt) * 20 + 20]
            d = fp16(blk[0:2]); m_ = fp16(blk[2:4])
            for p in range(32):
                out[kt * 32 + p] = d * q4_nib(blk[4:], p) + m_
    elif ty == "Q6_K":
        nb = K // 256
        for b in range(nb):
            blk = mm[base + (r * nb + b) * 210: base + (r * nb + b) * 210 + 210]
            ql, qh, scales = blk[0:128], blk[128:192], blk[192:208]
            d = fp16(blk[208:210])
            for e in range(256):
                c, w, g, l = e // 128, e % 128, (e % 128) // 32, e % 32
                qlb = ql[c * 64:(c + 1) * 64]
                qhb = qh[c * 32:(c + 1) * 32]
                if g == 0:
                    lo, hi = qlb[l] & 15, (qhb[l] >> 0) & 3
                elif g == 1:
                    lo, hi = qlb[l + 32] & 15, (qhb[l] >> 2) & 3
                elif g == 2:
                    lo, hi = qlb[l] >> 4, (qhb[l] >> 4) & 3
                else:
                    lo, hi = qlb[l + 32] >> 4, (qhb[l] >> 6) & 3
                q = lo | (hi << 4)
                out[b * 256 + e] = d * float(struct.unpack("<b", bytes([scales[e // 16]]))[0]) * (q - 32)
    else:
        raise ValueError(ty)
    return out


def pack_row_dequant(mm, tinfo, r):
    K, R = tinfo["K"], tinfo["R"]
    po = tinfo["pack_offset"]
    rows_per = R // 8
    ntiles = (rows_per + 31) // 32
    nkt = K // 32
    t = r // rows_per
    local = r % rows_per
    ti, j = local // 32, local % 32
    seg = (t * ntiles + ti) * nkt
    out = [0.0] * K
    mode = tinfo["mode_pack"]
    if mode == "628":
        for kt in range(nkt):
            tilew = mm[po + seg * 576 + kt * 512: po + seg * 576 + kt * 512 + 512]
            scbase = po + seg * 576 + nkt * 512 + (kt // 2) * 128
            h = 2 * j + (kt & 1)
            d = fp16(mm[scbase + 2 * h: scbase + 2 * h + 2])
            for i in range(4):
                for jj in range(4):
                    byte = tilew[128 * i + 4 * j + jj]
                    for col, nib in ((8 * i + jj, byte & 15), (8 * i + 4 + jj, byte >> 4)):
                        out[kt * 32 + col] = d * (nib - 8)
    elif mode == "731":
        for kt in range(nkt):
            tile = mm[po + (seg + kt) * 768: po + (seg + kt) * 768 + 768]
            dv = struct.unpack("<f", bytes(tile[512 + 4 * j:516 + 4 * j]))[0]
            cf = struct.unpack("<f", bytes(tile[640 + 4 * j:644 + 4 * j]))[0]
            for i in range(4):
                for jj in range(4):
                    byte = tile[128 * i + 4 * j + jj]
                    for col, nib in ((8 * i + jj, byte & 15), (8 * i + 4 + jj, byte >> 4)):
                        out[kt * 32 + col] = dv * nib + cf
    elif mode == "670":
        nb = K // 256
        for kt in range(nkt):
            tile = mm[po + (seg + kt) * 896: po + (seg + kt) * 896 + 896]
            sb = kt % 8
            dv0 = fp16(tile[768 + 2 * j:770 + 2 * j])
            dv1 = fp16(tile[768 + 64 + 2 * j:770 + 64 + 2 * j])
            for lk in range(32):
                g, pos = lk >> 2, j * 4 + (lk & 3)
                lo = (tile[(g >> 1) * 128 + pos] >> ((g & 1) * 4)) & 15
                hi = (tile[512 + (g >> 2) * 128 + pos] >> ((g & 3) * 2)) & 3
                q = lo | (hi << 4)
                dv = dv1 if lk >= 16 else dv0
                out[kt * 32 + lk] = dv * (q - 32)
    else:
        raise ValueError(mode)
    return out


def f32(x):
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def sample_crosscheck(args):
    with open(args.manifest) as f:
        man = {t["name"]: t for t in json.load(f)["tensors"]}
    cases = [
        ("blk.0.ffn_down.weight", [0, 1, 31, 32, 255, 2047], "exact"),
        ("blk.0.attn_q.weight", [0, 1, 31, 32, 1023, 2047], "exact"),
        ("token_embd.weight", [0, 75, 151935], "fp16dv"),
    ]
    bad = 0
    with open(args.gguf, "rb") as gf, open(args.blobs, "rb") as bf:
        gm = mmap.mmap(gf.fileno(), 0, access=mmap.ACCESS_READ)
        bm = mmap.mmap(bf.fileno(), 0, access=mmap.ACCESS_READ)
        # gguf-py native reference (optional but attempted when supplied)
        ggufpy = {}
        if args.gguf_py:
            try:
                sys.path.insert(0, args.gguf_py)
                import numpy as np  # noqa
                from gguf.gguf_reader import GGUFReader
                from gguf.quants import dequantize
                from gguf.constants import GGMLQuantizationType
                reader = GGUFReader(args.gguf)
                want = {c[0]: c for c in cases}
                for t in reader.tensors:
                    if t.name in want:
                        qt = getattr(GGMLQuantizationType, man[t.name]["type"])
                        raw = None
                        # reader tensor .data is the raw quantized array;
                        # dequantize whole tensor only for the two blk.0
                        # tensors; token rows handled by slicing raw bytes.
                        ggufpy[t.name] = (t, qt, dequantize)
                print(f"V6_GGUFPY_LOADED tensors={sorted(ggufpy)}")
            except Exception as e:  # recorded, python-native check still runs
                print(f"V6_GGUFPY_UNAVAILABLE err={type(e).__name__}: {e}")
                ggufpy = {}
        for name, rows, kind in cases:
            ti = man[name]
            for r in rows:
                nat = native_row_dequant(gm, ti, r)
                pak = pack_row_dequant(bm, ti, r)
                md = max(abs(f32(a) - f32(b)) for a, b in zip(nat, pak))
                mr = max(abs(f32(a)) for a in nat)
                if kind == "exact":
                    ok = md == 0.0
                else:
                    ok = md <= 1e-3 * mr
                print(f"V6_SAMPLE name={name} row={r} kind={kind} maxdiff={md:.9g} maxref={mr:.9g} {'OK' if ok else 'FAIL'}")
                if not ok:
                    bad += 1
                if name in ggufpy and name != "token_embd.weight":
                    t, qt, dequantize = ggufpy[name]
                    import numpy as np
                    ref = np.asarray(dequantize(t.data, qt)).astype(np.float32).reshape(ti["R"], ti["K"])[r]
                    md2 = float(np.max(np.abs(ref - np.array([f32(x) for x in pak], dtype=np.float32))))
                    ok2 = md2 == 0.0
                    print(f"V6_GGUFPY name={name} row={r} maxdiff_vs_pack={md2:.9g} {'OK' if ok2 else 'FAIL'}")
                    if not ok2:
                        bad += 1
                elif name in ggufpy and name == "token_embd.weight":
                    # byte-slice this row's native blocks through gguf-py
                    t, qt, dequantize = ggufpy[name]
                    import numpy as np
                    K = ti["K"]; nb = K // 256
                    off = ti["native_file_offset"] + r * nb * 210
                    raw = np.frombuffer(gm[off:off + nb * 210], dtype=np.uint8).reshape(1, nb * 210)
                    ref = np.asarray(dequantize(raw, qt)).astype(np.float32).reshape(K)
                    md2 = float(np.max(np.abs(ref - np.array([f32(x) for x in pak], dtype=np.float32))))
                    mr2 = float(np.max(np.abs(ref)))
                    ok2 = md2 <= 1e-3 * mr2
                    print(f"V6_GGUFPY name={name} row={r} maxdiff_vs_pack={md2:.9g} maxref={mr2:.9g} {'OK' if ok2 else 'FAIL'}")
                    if not ok2:
                        bad += 1
        # segment-local pad rows of token_embd must be all zero in pack
        ti = man["token_embd.weight"]
        po = ti["pack_offset"]; K = ti["K"]
        rows_per = ti["R"] // 8; ntiles = (rows_per + 31) // 32; nkt = K // 32
        pad_nonzero = 0; pad_checked = 0
        for tseg in (0, 7):
            for ti_ in (ntiles - 1,):
                for kt in range(nkt):
                    tile = bm[po + (((tseg * ntiles + ti_) * nkt + kt) * 896):
                              po + (((tseg * ntiles + ti_) * nkt + kt) * 896 + 896)]
                    for j in range(32):
                        if ti_ * 32 + j < rows_per:
                            continue
                        for lk in range(32):
                            g, pos = lk >> 2, j * 4 + (lk & 3)
                            pad_checked += 2
                            if tile[(g >> 1) * 128 + pos]:
                                pad_nonzero += 1
                            if tile[512 + (g >> 2) * 128 + pos]:
                                pad_nonzero += 1
                        pad_checked += 4
                        if any(tile[768 + 2 * j:770 + 2 * j]) or any(tile[768 + 64 + 2 * j:770 + 64 + 2 * j]):
                            pad_nonzero += 1
        okp = pad_nonzero == 0
        print(f"V6_PAD token_embd seg0+seg7_last_tile_pad_checked={pad_checked} nonzero={pad_nonzero} {'OK' if okp else 'FAIL'}")
        if not okp:
            bad += 1
    print("SAMPLE_CROSSCHECK_" + ("PASS" if not bad else "FAIL") + f" bad={bad}")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("make-case")
    p1.add_argument("case")
    p1.add_argument("--src", required=True)
    p1.add_argument("--dst", required=True)
    p1.add_argument("--census")
    p2 = sub.add_parser("check-manifest")
    p2.add_argument("manifest")
    p2.add_argument("--census")
    p3 = sub.add_parser("sample-crosscheck")
    p3.add_argument("--gguf", required=True)
    p3.add_argument("--manifest", required=True)
    p3.add_argument("--blobs", required=True)
    p3.add_argument("--gguf-py")
    a = ap.parse_args()
    if a.cmd == "make-case":
        return make_case(a.case, a.src, a.dst, a.census)
    if a.cmd == "check-manifest":
        return check_manifest(a.manifest, a.census)
    return sample_crosscheck(a)


if __name__ == "__main__":
    raise SystemExit(main())
