#!/usr/bin/env python3
"""SC3 S1 session plan tool (host-only, offline).

Builds the canonical S1 artifacts into an ABSENT-CHECKED output dir:
  session_plan.tsv  audit rows (#SC3SESSPLAN/#HEADER/#S_LAYOUT/#DESC/
                    #NORM/#KVBLOCK/#SLICE/#WITNESS[/ #MUTATION])
  header.bin        exact sc3_header bytes (sc3_session_layout.h order)
  kv_table.bin      448 x sc3_kv_block (BF16, bitmaps 0)
  trig.bin          [pos][2][64] cos/sin f32, theta=1e6 double->f32

Subcommands:
  plan          build canonical artifacts from manifest+blobs+P1 plan,
                asserting every pinned sha/count/offset (mutated
                trusted inputs are refused, naming the field).
                --mutate KEY=EXPR (repeatable) applies a labelled
                header mutation AFTER canonical asserts (DN arms).
  check-header  re-validate a header.bin against constants and (when
                given) the manifest; refuses naming the field (HN).
  slice-fnv     word-FNV slice gate over a scratch slice copy (HN7).

All S-arena arithmetic is recomputed from first principles here
(corrected BF16 KV total 3,670,016 B); the C layout
header carries the same constants as the dual lock.
"""
import argparse
import hashlib
import json
import math
import os
import re
import shutil
import struct
import sys

EXPECT_MANIFEST_SHA256 = "2d67fc181ac44b59dbf987aed987f54b115a700a474e214b955a9410ba308806"
EXPECT_BLOBS_SHA256 = "122d1c399b32891eacd1d520242e2ec00f32bb9575b68df374761e9d7089baba"
EXPECT_BLOBS_BYTES = 1072795648
EXPECT_W_BYTES = 1072926720
EXPECT_HDR_RESERVE = 131072
EXPECT_P1PLAN_SHA256 = "49509c487c3357e5d2dcce7f9cc3e97c1183a0eb0f480f9f63bd1dc38bcc058b"
EXPECT_A1_ACTF32_SHA256 = "1c52244e8b6d6230bce1c9cae4114f65a8badb30dc6c635c0280e9324d8e7373"
EXPECT_A1_STAGED_SHA256 = "912113d5018b2197bd430b511cb42d7e83f374f95a087409edd90d0bc7ded190"
EXPECT_A1_REFG_SHA256 = "8feeed64f37a610a961fc9112e1cf062340d536e1440082a8abcd290e4a508a4"
EXPECT_A1_OUT_SHA256 = "ea4242e6581954db714cab065776f5c2a2dca254057681d3c6aab602221168bf"
EXPECT_GGUF_SHA256 = "c876f159707a4e4f70e045106c69db15bfc935a4981706fd4f65c6e7ea1e81c5"
EXPECT_GGUF_TOKEN_EMBD_NATIVE_OFF = 5960256
REGRESSION_ROWS = [0, 75, 369, 374, 3881, 71337, 18991, 18992, 151934, 151935]

NL = 28
NDESC = 197
D_MODEL, N_HEAD, N_KV, HD, FFN, VOCAB, SEQ_MAX, NTH = 2048, 16, 8, 128, 6144, 151936, 32, 8
EPS_BITS, THETA_BITS = 0x358637BD, 0x49742400
THETA = 1000000.0
KV_BLOCKS = 448
KV_BLOCK_BYTES = 16 * HD * 2          # 4096 (BF16)
KV_BLOCK_BYTES_Q8 = 16 * (HD + 4 * 4) # 2304 (Q8_0: int8 q[16][128] + f32 d[16][4])
KV_PLANE_BYTES = KV_BLOCKS * KV_BLOCK_BYTES  # per kind
KV_TOTAL_BYTES = 2 * KV_PLANE_BYTES   # corrected: 3,670,016 (not 36,700,160)
STAGE_LAYER_BYTES = 155648
TILE_BYTES = {628: 576, 731: 768, 670: 896, 734: 576, 735: 768, 736: 896,
              647: 576, 650: 704, 701: 2048, 702: 4096}
MA_N_SLOTS_W = 8
NORMAL_WINDOW_BYTES = int(3.9355 * (1 << 30))  # E2 packed normal-VA planning cap
ACTB_MAP = {628: 734, 731: 735, 670: 736}

KINDS = ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"]
KIND_RK = {
    "attn_q": (2048, 2048), "attn_k": (1024, 2048), "attn_v": (1024, 2048),
    "attn_output": (2048, 2048), "ffn_gate": (6144, 2048), "ffn_up": (6144, 2048),
    "ffn_down": (2048, 6144),
}
HEAD_RK = (151936, 2048)

# Canonical S layout (recomputed; mirrors sc3_session_layout.h).
ROWCACHE_SLOTS = 32
def s_layout(actb=False, seq_max=32, kv_q8=False, vocab=151936, raw_act_bytes=None):
    # Q1-3: vocab/raw_act_bytes params (probe-S). Defaults reproduce the
    # canonical layouts byte-identically (Qwen3 graph plans unchanged).
    kv_blocks = NL * N_KV * (seq_max // 16)
    kv_bb = KV_BLOCK_BYTES_Q8 if kv_q8 else KV_BLOCK_BYTES
    kv_plane_bytes = kv_blocks * kv_bb
    lay = {}
    off = 0
    def region(name, nbytes):
        nonlocal off
        lay[name] = off
        off += nbytes
        return off - nbytes
    region("kv_table_off", kv_blocks * 32)
    region("kv_k_off", kv_plane_bytes)
    region("kv_v_off", kv_plane_bytes)
    region("stage_off", NL * STAGE_LAYER_BYTES)
    region("x_off", 8192)
    region("stage_emb_off", 8192)
    region("xfin_off", 8192)
    region("logits_off", 2 * vocab * 4)
    region("zero_off", 8192)
    region("trig_off", seq_max * HD * 4)
    region("rowcache_off", ROWCACHE_SLOTS * 8192)
    region("rowcache_ids_off", 512)
    region("raw_act_f32_off", 24576)
    region("raw_act_off", raw_act_bytes if raw_act_bytes is not None else (245952 if actb else 221312))
    region("raw_out_off", vocab * 4 + 4096)
    region("raw_resid_off", 8192)
    lay["s_total"] = off
    return lay


# Q1-3 probe-S act-prep sizing (host mirror of the DSP authority
# gemv_kernels_tiled_act_bytes(mode,K) under ACTB_B).
ACT_PREP_PER_KT = {628: 1024, 647: 1024, 650: 1024, 670: 1024,
                   731: 1152, 734: 1152, 735: 1280, 736: 1152,
                   701: 4096, 702: 4096, 700: 2048, 703: 2048}
# Q1-4: non-ACTB flavour (DSP authority gemv_kernels.c
# tiled_act_per_kt: 734/735/736 fall through to 1024 without ACTB_B;
# 731 stays 1152 in both flavours).
ACT_PREP_PER_KT_NONACTB = {628: 1024, 647: 1024, 650: 1024, 670: 1024,
                           731: 1152, 734: 1024, 735: 1024, 736: 1024,
                           701: 4096, 702: 4096, 700: 2048, 703: 2048}


def act_prep_bytes(mode, K, actb=True):
    tbl = ACT_PREP_PER_KT if actb else ACT_PREP_PER_KT_NONACTB
    return (int(K) // 32) * tbl[int(mode)]


def stage_extent_bytes(mode, K, actb=True):
    return align128(act_prep_bytes(mode, K, actb)) + 8


def probe_s_raw_act_bytes(actb, descs):
    canonical = 245952 if actb else 221312
    max_prep = 0
    for d in descs:
        mode = int(d["mode"])
        if mode in ACT_PREP_PER_KT:
            max_prep = max(max_prep, act_prep_bytes(mode, int(d["K"]), actb))
    return max(canonical, align128(align128(max_prep) + 8))


def probe_s_layout(actb, seq_max, kv_q8, vocab, descs):
    return s_layout(actb, seq_max, kv_q8=kv_q8, vocab=vocab,
                    raw_act_bytes=probe_s_raw_act_bytes(actb, descs))


def _s_split_sizes(actb, seq_max, kv_q8):
    """Q1-4 split-S: greedy region-boundary packing of the logical S
    space into FDs <2GiB (n_s<=4). 32K Q8 ACTB -> exactly 2 FDs split
    at kv_v_off. A region alone >=2GiB refuses field=s_split."""
    lay = s_layout(actb, seq_max, kv_q8=kv_q8)
    bounds = sorted((lay[k], k) for k in BASE_FIELDS)
    spans = []
    for i, (off, name) in enumerate(bounds):
        end = bounds[i + 1][0] if i + 1 < len(bounds) else lay["s_total"]
        spans.append((name, end - off))
    for name, sz in spans:
        if sz >= 2 * 1024 * 1024 * 1024:
            refuse("s_split", f"region {name} bytes={sz} >= 2GiB (no intra-region cut in Q1-4)")
    if lay["s_total"] < 2 * 1024 * 1024 * 1024:
        return [lay["s_total"]]
    # Pinned first cut at kv_v_off (32K Q8 ACTB: S0=kv_table+kv_k=
    # 1071644672, S1=rest=1080501440); remainder greedy max-fill <2GiB.
    cut = lay["kv_v_off"]
    sizes = [cut]
    cur = 0
    for name, sz in spans:
        off = dict((n, o) for (o, n) in bounds)[name]
        if off < cut:
            continue
        if cur + sz >= 2 * 1024 * 1024 * 1024 and cur > 0:
            sizes.append(cur)
            cur = 0
        cur += sz
    if cur:
        sizes.append(cur)
    if len(sizes) > 4:
        refuse("s_split", f"n_s={len(sizes)} want<=4")
    if sum(sizes) != lay["s_total"]:
        refuse("s_split", f"sum={sum(sizes)} want={lay['s_total']}")
    return sizes

S_LAY = s_layout(False)
S_LAY_ACTB = s_layout(True)
assert KV_TOTAL_BYTES == 3670016, KV_TOTAL_BYTES
assert S_LAY["s_total"] == 10435712, S_LAY["s_total"]
assert S_LAY_ACTB["s_total"] == 10460352, S_LAY_ACTB["s_total"]
assert S_LAY["kv_k_off"] == 14336 and S_LAY["stage_off"] == 14336 + 3670016

SCALAR_FIELDS = [
    "magic", "version", "nth", "w_size", "s_size", "header_bytes",
    "n_layer", "n_desc", "d_model", "n_head", "n_kv_head", "head_dim",
    "ffn_dim", "vocab", "seq_max", "eps_bits", "theta_bits",
    "kv_blocks", "kv_layout", "kv_type", "cache_mode",
    "vtcm_need_force", "vtcm_need_host", "reserved0",
]
BASE_FIELDS = [
    "kv_table_off", "kv_k_off", "kv_v_off", "stage_off", "trig_off",
    "x_off", "stage_emb_off", "xfin_off", "logits_off", "zero_off",
    "rowcache_off", "rowcache_ids_off", "raw_act_f32_off", "raw_act_off",
    "raw_out_off", "raw_resid_off",
]
HEADER_BYTES = (len(SCALAR_FIELDS) + NDESC * 5 + (NL * 4 + 1) + len(BASE_FIELDS)
                + SEQ_MAX + 16) * 4  # 4744


def refuse(field, detail):
    print(f"SC3SESSPLAN_REFUSE field={field} detail={detail}")
    sys.exit(2)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def word_fnv(data):
    h = 14695981039346656037
    n = len(data) // 8
    for (w,) in struct.iter_unpack("<Q", data[: n * 8]):
        h ^= w
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    for i in range(n * 8, len(data)):
        h ^= data[i]
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def assert_struct_e():
    if sys.version_info < (3, 6):
        refuse("python_struct_e", f"version={sys.version_info}")
    try:
        ok = (struct.pack("<e", 1.5) == struct.pack("<H", 0x3E00)
              and struct.pack("<e", -1.5) == struct.pack("<H", 0xBE00)
              and struct.unpack("<e", struct.pack("<e", 1.5))[0] == 1.5
              and struct.unpack("<e", struct.pack("<e", -2.5))[0] == -2.5)
    except Exception as exc:  # pragma: no cover - interpreter without 'e'
        refuse("python_struct_e", f"detail={exc}")
    if not ok:
        refuse("python_struct_e", "pack/unpack '<e' vectors mismatch")


def f32_of(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def fp16_bits_to_float(bits):
    return struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0]


def f32_to_fp16_bits(x_f32):
    return struct.unpack("<H", struct.pack("<e", x_f32))[0]


def rd16_le(buf, off):
    return struct.unpack_from("<H", buf, off)[0]


def q6k_native_code(blk, e):
    c = e // 128
    w = e % 128
    g = w // 32
    l = w % 32
    ql = c * 64
    qh = 128 + c * 32
    if g == 0:
        lo = blk[ql + l] & 15
        hi = (blk[qh + l] >> 0) & 3
    elif g == 1:
        lo = blk[ql + l + 32] & 15
        hi = (blk[qh + l] >> 2) & 3
    elif g == 2:
        lo = blk[ql + l] >> 4
        hi = (blk[qh + l] >> 4) & 3
    else:
        lo = blk[ql + l + 32] >> 4
        hi = (blk[qh + l] >> 6) & 3
    return lo | (hi << 4)


def signed_byte(b):
    return b - 256 if b >= 128 else b


def produce_and_check_rowcache(blobs_path, gguf_path, expect_gguf_sha, man, ladder_ids):
    assert_struct_e()
    gsha = sha256_file(gguf_path)
    if gsha != expect_gguf_sha:
        refuse("gguf_sha256", f"got={gsha} want={expect_gguf_sha}")
    by_name = {t["name"]: t for t in man["tensors"]}
    tok = by_name.get("token_embd.weight")
    if tok is None:
        refuse("token_embd", "missing from manifest")
    if tok.get("pack_offset") != 0:
        refuse("token_embd_pack_offset", f"got={tok.get('pack_offset')} want=0")
    if tok.get("native_file_offset") != EXPECT_GGUF_TOKEN_EMBD_NATIVE_OFF:
        refuse("token_embd_native_offset", f"got={tok.get('native_file_offset')} want={EXPECT_GGUF_TOKEN_EMBD_NATIVE_OFF}")
    pack_base = tok["pack_offset"]
    native_off = tok["native_file_offset"]
    ladder_slot = {}
    for slot, r in enumerate(ladder_ids):
        if r not in ladder_slot:
            ladder_slot[r] = slot
    check_rows = []
    for r in list(ladder_ids) + REGRESSION_ROWS:
        if r not in check_rows:
            check_rows.append(r)
    rowcache = bytearray(262144)
    slot_shas = [None] * len(ladder_ids)
    with open(blobs_path, "rb") as bf, open(gguf_path, "rb") as gf:
        for row in check_rows:
            rows_per = 18992
            ntiles = 594
            t = row // rows_per
            rem = row % rows_per
            ti = rem // 32
            j = rem % 32
            values = [0.0] * 2048
            codebad = 0
            dvbad = 0
            maxdiff = 0.0
            maxref = 0.0
            for kt in range(64):
                tile_off = pack_base + (((t * ntiles + ti) * 64) + kt) * 896
                bf.seek(tile_off)
                tile = bf.read(896)
                if len(tile) != 896:
                    refuse("producer_read", f"row={row} kt={kt} short tile at {tile_off}")
                b256 = kt // 8
                sb = kt % 8
                si = sb * 2
                nblk_off = native_off + (row * 8 + b256) * 210
                gf.seek(nblk_off)
                nblk = gf.read(210)
                if len(nblk) != 210:
                    refuse("producer_read", f"row={row} kt={kt} short native block at {nblk_off}")
                df = f32_of(fp16_bits_to_float(rd16_le(nblk, 208)))
                sc0 = signed_byte(nblk[192 + si])
                sc1 = signed_byte(nblk[192 + si + 1])
                dv0 = rd16_le(tile, 768 + j * 2)
                dv1 = rd16_le(tile, 768 + 64 + j * 2)
                dn0 = f32_of(df * sc0)
                dn1 = f32_of(df * sc1)
                e0 = f32_to_fp16_bits(dn0)
                e1 = f32_to_fp16_bits(dn1)
                if dv0 != e0 or dv1 != e1:
                    dvbad += 1
                dv0f = f32_of(fp16_bits_to_float(dv0))
                dv1f = f32_of(fp16_bits_to_float(dv1))
                for lk in range(32):
                    g = lk >> 2
                    pos_in_tile = j * 4 + (lk & 3)
                    lo = (tile[(g >> 1) * 128 + pos_in_tile] >> ((g & 1) * 4)) & 15
                    hi = (tile[512 + (g >> 2) * 128 + pos_in_tile] >> ((g & 3) * 2)) & 3
                    qp = lo | (hi << 4)
                    qn = q6k_native_code(nblk, sb * 32 + lk)
                    if qp != qn:
                        codebad += 1
                    half1 = lk >= 16
                    vn = f32_of((dn1 if half1 else dn0) * (qn - 32))
                    vp = f32_of((dv1f if half1 else dv0f) * (qp - 32))
                    values[kt * 32 + lk] = vp
                    d = abs(vn - vp)
                    if d > maxdiff:
                        maxdiff = d
                    rf = abs(vn)
                    if rf > maxref:
                        maxref = rf
            row_bytes = struct.pack("<2048f", *values)
            row_sha = hashlib.sha256(row_bytes).hexdigest()
            exact_ok = (codebad == 0 and dvbad == 0)
            tol_ok = maxdiff <= 1e-3 * maxref
            pass_all = exact_ok and tol_ok
            slot = ladder_slot.get(row, "-")
            print(f"SC3SESSPLANROW row={row} slot={slot} sha256={row_sha} codebad={codebad} "
                  f"dvbad={dvbad} maxdiff={maxdiff:.17g} maxref={maxref:.17g} pass={1 if pass_all else 0}")
            sys.stdout.flush()
            if row in ladder_slot:
                s = ladder_slot[row]
                # Only the first slot for a duplicated ladder id carries the row;
                # duplicate slots (not used by the S2 ladder) share the bytes.
                for ds, dr in enumerate(ladder_ids):
                    if dr == row:
                        rowcache[ds * 8192:(ds + 1) * 8192] = row_bytes
                        slot_shas[ds] = row_sha
            if codebad != 0:
                refuse("producer_codebad", f"row={row} codebad={codebad} dvbad={dvbad}")
            if dvbad != 0:
                refuse("producer_dvbad", f"row={row} codebad={codebad} dvbad={dvbad}")
            if not tol_ok:
                refuse("producer_maxdiff", f"row={row} maxdiff={maxdiff:.17g} maxref={maxref:.17g}")
    return bytes(rowcache), slot_shas


def align128(x):
    return (x + 127) & ~127


def round32k(x):
    return ((x + 32767) // 32768) * 32768


def gemv_need(mode, R, K):
    """Mirror of shipped sc2_vtcm_need per-descriptor form (tiled
    modes only): wb = 2*round32k(nb*8*tb), sb = 0."""
    rows_per = R // 8
    nb = K // 256
    wb = 2 * round32k(nb * 8 * TILE_BYTES[mode])
    act_off = align128(8 * wb)
    act_bytes = (K // 32) * (1280 if mode == 735 else (1152 if mode in (731, 734, 736) else (4096 if mode in (701, 702) else 1024)))
    scr_base = align128(act_off + act_bytes)
    scr_bytes = align128(1024 + 4 * rows_per)
    return scr_base + 8 * scr_bytes + 4096


# Regression pins from the S0 run / kernel helper authority.
assert gemv_need(628, 2048, 2048) == 1134592
assert gemv_need(731, 2048, 6144) == 2863104
assert gemv_need(670, 151936, 2048) == 1734656
assert gemv_need(734, 2048, 2048) == 1142784
assert gemv_need(735, 2048, 6144) == 2887680
assert gemv_need(736, 151936, 2048) == 1742848


def extent_of(mode, R, K):
    rows_per = R // 8
    ntiles = (rows_per + 31) // 32
    return 8 * ntiles * (K // 32) * TILE_BYTES[mode]


def load_manifest(path, expect_sha):
    raw = open(path, "rb").read()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != expect_sha:
        refuse("manifest_sha256", f"got={sha} want={expect_sha}")
    man = json.loads(raw.decode())
    if man.get("format") != "sc3-repack-phase1/v1":
        refuse("manifest_format", man.get("format"))
    if man.get("header_reserve_bytes") != EXPECT_HDR_RESERVE:
        refuse("header_reserve_bytes", man.get("header_reserve_bytes"))
    counts = {}
    for t in man["tensors"]:
        counts[t["mode_pack"]] = counts.get(t["mode_pack"], 0) + 1
    if counts != {"628": 193, "731": 3, "670": 1, "RAW_1D": 113}:
        refuse("mode_counts", counts)
    if man["pinned"]["mode_counts"] != {"628": 193, "731": 3, "670": 1, "RAW_1D": 113}:
        refuse("pinned_mode_counts", man["pinned"]["mode_counts"])
    if man["pinned"]["tied_count"] != 1:
        refuse("tied_count", man["pinned"]["tied_count"])
    ordered = sorted(man["tensors"], key=lambda t: t["pack_offset"])
    expect_off = 0
    for t in ordered:
        if t["pack_offset"] != expect_off:
            refuse("pack_offset_contiguity", f"name={t['name']} got={t['pack_offset']} want={expect_off}")
        if t["off_in_arena_1gib"] != t["pack_offset"] + EXPECT_HDR_RESERVE:
            refuse("off_in_arena_1gib", f"name={t['name']} got={t['off_in_arena_1gib']}")
        expect_off += t["pack_nbytes"]
    if expect_off != EXPECT_BLOBS_BYTES:
        refuse("pack_total_bytes", expect_off)
    return man, sha


def build_descriptors(man):
    by_name = {t["name"]: t for t in man["tensors"]}
    descs = []
    for L in range(NL):
        for kind in KINDS:
            name = f"blk.{L}.{kind}.weight"
            t = by_name.get(name)
            if t is None:
                refuse("desc_name", name)
            mode = int(t["mode_pack"])
            R, K = KIND_RK[kind]
            if (t["R"], t["K"]) != (R, K):
                refuse("desc_shape", f"name={name} got={t['R']}x{t['K']} want={R}x{K}")
            ext = extent_of(mode, R, K)
            if ext != t["pack_nbytes"]:
                refuse("desc_extent", f"name={name} got={ext} want={t['pack_nbytes']}")
            descs.append({"idx": len(descs), "name": name, "mode": mode, "R": R, "K": K,
                          "blob_off": t["off_in_arena_1gib"], "arena_id": 0, "extent": ext})
    t = by_name["token_embd.weight"]
    if t["mode_pack"] != "670" or (t["R"], t["K"]) != HEAD_RK:
        refuse("head_desc", f"mode={t['mode_pack']} shape={t['R']}x{t['K']}")
    ext = extent_of(670, *HEAD_RK)
    if ext != t["pack_nbytes"]:
        refuse("head_extent", f"got={ext} want={t['pack_nbytes']}")
    descs.append({"idx": NDESC - 1, "name": "token_embd.weight", "mode": 670,
                  "R": HEAD_RK[0], "K": HEAD_RK[1], "blob_off": t["off_in_arena_1gib"],
                  "arena_id": 0, "extent": ext})
    # placement rules
    for d in descs:
        if d["mode"] == 731:
            L, k = divmod(d["idx"], 7)
            if not (k == 6 and L in (0, 1, 2)):
                refuse("mode731_placement", f"idx={d['idx']} name={d['name']}")
        if d["mode"] == 670 and d["idx"] != NDESC - 1:
            refuse("mode670_placement", f"idx={d['idx']}")
    counts = {m: sum(1 for d in descs if d["mode"] == m) for m in (628, 731, 670)}
    if counts != {628: 193, 731: 3, 670: 1}:
        refuse("desc_mode_counts", counts)
    return descs


def build_norms(man):
    by_name = {t["name"]: t for t in man["tensors"]}
    norms = []  # (kind, layer, off, len, name)
    for L in range(NL):
        for kind, suffix, ln in (("attn_norm", "attn_norm", 8192), ("ffn_norm", "ffn_norm", 8192),
                                 ("attn_q_norm", "attn_q_norm", 512), ("attn_k_norm", "attn_k_norm", 512)):
            name = f"blk.{L}.{suffix}.weight"
            t = by_name.get(name)
            if t is None or t["mode_pack"] != "RAW_1D" or t["pack_nbytes"] != ln:
                refuse("norm", f"name={name} tensor={t}")
            norms.append((kind, L, t["off_in_arena_1gib"], ln, name))
    t = by_name["output_norm.weight"]
    if t["mode_pack"] != "RAW_1D" or t["pack_nbytes"] != 8192:
        refuse("out_norm", t["name"])
    norms.append(("out_norm", 9999, t["off_in_arena_1gib"], 8192, "output_norm.weight"))
    if len(norms) != 113:
        refuse("norm_count", len(norms))
    return norms


MA_HDR_BYTES_TAIL = 6  # ma fields in the 16-word reserved tail (v2)
MA_ARENA_BYTES_DEFAULT = 512 * 1024 * 1024
DISK_FLOOR_BYTES = 10 * 1024 * 1024 * 1024


def ma_assign_arenas(descs, norms, arena_bytes, max_arenas=None, last_align=128):
    """Greedy strict-desc-order fill into <=arena_bytes weight arenas.

    Norms are packed arena0-first after the header reserve (arena0
    pinning rule); no tensor straddles an arena. Returns
    (descs2, norms2, arenas, fill_rows) where arenas[i] is a dict
    {id,size,tensor_bytes,pad_bytes,used_end} and fill_rows are
    (arena_id, dst_off, src_off_in_blobs, len, kind, name).
    """
    if arena_bytes % 128 or arena_bytes < 16 * 1024 * 1024:
        refuse("arena_bytes", f"got={arena_bytes} want 128-multiple >=16MiB")
    if arena_bytes > 512 * 1024 * 1024:
        refuse("arena_bytes", f"got={arena_bytes} want <=536870912 (512MiB hard chunk cap)")
    norms2 = []
    fill = []
    cur = EXPECT_HDR_RESERVE
    for (kind, L, off, ln, name) in norms:
        cur = align128(cur)
        norms2.append((kind, L, cur, ln, name))
        fill.append((0, cur, off - EXPECT_HDR_RESERVE, ln, "norm", name))
        cur += ln
    arenas = []
    descs2 = []
    used_end = cur
    tensor_bytes = 0
    layer_lo = None

    def close_arena(size):
        arenas.append({"id": len(arenas), "size": size,
                       "tensor_bytes": tensor_bytes,
                       "used_end": used_end,
                       "pad_bytes": size - used_end,
                       "layer_lo": layer_lo if layer_lo is not None else -1,
                       "layer_hi": cur_layer_hi})
    cur_arena = 0
    cur_off = align128(used_end)
    cur_layer_hi = -1
    arena_start_used = used_end
    for d in descs:
        ext = d["extent"]
        if ext > arena_bytes:
            refuse(f"desc{d['idx']}_extent", f"extent={ext} > arena_bytes={arena_bytes} (no-straddle)")
        if cur_off + ext > arena_bytes:
            close_arena(arena_bytes)
            cur_arena += 1
            cur_off = 0
            tensor_bytes = 0
            layer_lo = None
            arena_start_used = 0
            used_end = 0
        L = d["idx"] // 7 if d["idx"] < NDESC - 1 else 28
        if layer_lo is None:
            layer_lo = L
        cur_layer_hi = L
        d2 = dict(d)
        d2["arena_id"] = cur_arena
        d2["blob_off"] = cur_off
        descs2.append(d2)
        fill.append((cur_arena, cur_off, d["blob_off"] - EXPECT_HDR_RESERVE,
                     ext, "desc", d["name"]))
        tensor_bytes += ext
        cur_off = align128(cur_off + ext)
        used_end = d2["blob_off"] + ext
    close_arena(((used_end + last_align - 1) // last_align) * last_align)
    _maxa = MA_N_SLOTS_W if max_arenas is None else max_arenas
    if len(arenas) > _maxa:
        refuse("ma_n_weight_arenas", f"got={len(arenas)} want<={_maxa} (IDL fixed slots w0..w7)" if max_arenas is None else f"got={len(arenas)} want<={_maxa}")
    return descs2, norms2, arenas, fill


def canonical_header(descs, norms, actb=False, seq_max=32, kv_q8=False, ma=None):
    lay = s_layout(actb, seq_max, kv_q8=kv_q8)
    kv_blocks = NL * N_KV * (seq_max // 16)
    scalars = {
        "magic": 0x53433341, "version": 2 if ma else 1, "nth": NTH,
        "w_size": ma["arena0_size"] if ma else EXPECT_W_BYTES, "s_size": lay["s_total"],
        "header_bytes": HEADER_BYTES, "n_layer": NL, "n_desc": NDESC,
        "d_model": D_MODEL, "n_head": N_HEAD, "n_kv_head": N_KV,
        "head_dim": HD, "ffn_dim": FFN, "vocab": VOCAB, "seq_max": seq_max,
        "eps_bits": EPS_BITS, "theta_bits": THETA_BITS,
        "kv_blocks": kv_blocks, "kv_layout": 0, "kv_type": 2 if kv_q8 else 1,
        "cache_mode": 0, "vtcm_need_force": 0,
        "vtcm_need_host": max(gemv_need(d["mode"], d["R"], d["K"]) for d in descs),
        "reserved0": 0,
    }
    if ma:
        total = ma["total_weight_bytes"]
        scalars["ma_n_weight_arenas"] = ma["n_weight_arenas"]
        scalars["ma_n_arenas_total"] = ma["n_weight_arenas"] + ma.get("n_s_arenas", 1)
        scalars["ma_arena_table_off"] = HEADER_BYTES
        scalars["ma_total_lo"] = total & 0xFFFFFFFF
        scalars["ma_total_hi"] = (total >> 32) & 0xFFFFFFFF
        scalars["ma_flags"] = ma.get("ma_flags", 1)
        if "n_s_arenas" in ma:
            scalars["ma_n_s_arenas"] = ma["n_s_arenas"]
            scalars["ma_pd_id"] = ma.get("pd_id", 0)
            scalars["ma_n_pds"] = ma.get("n_pds", 0)
    bases = {k: lay[k] for k in BASE_FIELDS}
    norm_off = {}
    for kind in ("attn_norm", "ffn_norm", "attn_q_norm", "attn_k_norm"):
        norm_off[kind] = [next(o for (k2, L2, o, _ln, _n) in norms if k2 == kind and L2 == L)
                          for L in range(NL)]
    out_norm = next(o for (k2, _L, o, _ln, _n) in norms if k2 == "out_norm")
    return scalars, bases, norm_off, out_norm


def pack_header(scalars, desc_rows, bases, norm_off, out_norm, ids_hdr):
    vals = [scalars[k] & 0xFFFFFFFF for k in SCALAR_FIELDS]
    for d in desc_rows:
        vals += [d["mode"] & 0xFFFFFFFF, d["R"] & 0xFFFFFFFF, d["K"] & 0xFFFFFFFF,
                 d["blob_off"] & 0xFFFFFFFF, d["arena_id"] & 0xFFFFFFFF]
    for kind in ("attn_norm", "ffn_norm", "attn_q_norm", "attn_k_norm"):
        vals += [v & 0xFFFFFFFF for v in norm_off[kind]]
    vals.append(out_norm & 0xFFFFFFFF)
    vals += [bases[k] & 0xFFFFFFFF for k in BASE_FIELDS]
    vals += [v & 0xFFFFFFFF for v in ids_hdr]
    if "ma_n_weight_arenas" in scalars:
        vals += [scalars[k] & 0xFFFFFFFF for k in (
            "ma_n_weight_arenas", "ma_n_arenas_total", "ma_arena_table_off",
            "ma_total_lo", "ma_total_hi", "ma_flags")]
        if "ma_n_s_arenas" in scalars:
            vals += [scalars["ma_n_s_arenas"] & 0xFFFFFFFF,
                     scalars.get("ma_pd_id", 0) & 0xFFFFFFFF,
                     scalars.get("ma_n_pds", 0) & 0xFFFFFFFF]
            vals += [scalars.get("moe_tab_off", 0) & 0xFFFFFFFF,
                     scalars.get("moe_n_layers", 0) & 0xFFFFFFFF]
            vals += [0] * 5
        else:
            vals += [0] * 10
    else:
        vals += [0] * 16
    data = struct.pack("<" + "I" * len(vals), *vals)
    assert len(data) == HEADER_BYTES, len(data)
    return data


def unpack_header(data):
    if len(data) != HEADER_BYTES:
        refuse("header_bytes_file", f"len={len(data)} want={HEADER_BYTES}")
    vals = struct.unpack("<" + "I" * (HEADER_BYTES // 4), data)
    it = iter(vals)
    scalars = {k: next(it) for k in SCALAR_FIELDS}
    desc_rows = [{"mode": next(it), "R": next(it), "K": next(it),
                  "blob_off": next(it), "arena_id": next(it)} for _ in range(NDESC)]
    norm_off = {}
    for kind in ("attn_norm", "ffn_norm", "attn_q_norm", "attn_k_norm"):
        norm_off[kind] = [next(it) for _ in range(NL)]
    out_norm = next(it)
    bases = {k: next(it) for k in BASE_FIELDS}
    ids_hdr = [next(it) for _ in range(ROWCACHE_SLOTS)]
    reserved = [next(it) for _ in range(16)]
    return scalars, desc_rows, bases, norm_off, out_norm, ids_hdr, reserved


def apply_mutations(muts, scalars, bases, desc_rows):
    applied = []
    allscalars = dict(scalars)
    allscalars.update(bases)

    def get(key):
        m = re.match(r"^desc(\d+)\.(mode|R|K|blob_off|arena_id)$", key)
        if m:
            return desc_rows[int(m.group(1))][m.group(2)]
        if key in allscalars:
            return allscalars[key]
        refuse("mutate_key", key)

    def put(key, val):
        m = re.match(r"^desc(\d+)\.(mode|R|K|blob_off|arena_id)$", key)
        if m:
            desc_rows[int(m.group(1))][m.group(2)] = val & 0xFFFFFFFF
            return
        if key in bases:
            bases[key] = val & 0xFFFFFFFF
            return
        if key in scalars:
            scalars[key] = val & 0xFFFFFFFF
            return
        refuse("mutate_key", key)

    for mut in muts:
        if "+=" in mut or "-=" in mut:
            op = "+=" if "+=" in mut else "-="
            key, dexpr = mut.split(op, 1)
            key = key.strip()
            cur = get(key)
            new = cur + (int(dexpr.strip()) if op == "+=" else -int(dexpr.strip()))
            put(key, new)
            applied.append((key, cur, new & 0xFFFFFFFF))
            continue
        key, _, expr = mut.partition("=")
        key = key.strip()
        expr = expr.strip()
        cur = get(key)
        mrel = re.match(r"^([+-]\d+)$", expr)
        mbase = re.match(r"^(w_size|s_size)([+-]\d+)$", expr)
        if mrel:
            new = cur + int(mrel.group(1))
        elif mbase:
            new = allscalars[mbase.group(1)] + int(mbase.group(2))
        elif re.match(r"^\d+$", expr):
            new = int(expr)
        elif re.match(r"^0x[0-9a-fA-F]+$", expr):
            new = int(expr, 16)
        else:
            refuse("mutate_expr", mut)
        put(key, new)
        applied.append((key, cur, new & 0xFFFFFFFF))
    return applied


def _ma_overlap_refuse(desc_rows, extents, norm_spans):
    """Pairwise desc-desc (per arena) + desc-norm/norm-norm (arena0)
    overlap refusal, mirroring DSP stage-46 semantics (adjust item 2)."""
    n = len(desc_rows)
    for i in range(n):
        di = desc_rows[i]
        bi, ei = di["blob_off"], di["blob_off"] + extents[i]
        for j in range(i + 1, n):
            dj = desc_rows[j]
            if di["arena_id"] != dj["arena_id"]:
                continue
            bj, ej = dj["blob_off"], dj["blob_off"] + extents[j]
            if bi < ej and bj < ei:
                refuse(f"desc{i}_overlap", f"desc{i} overlaps desc{j} arena={di['arena_id']}")
    for i in range(n):
        di = desc_rows[i]
        if di["arena_id"] != 0:
            continue
        bi, ei = di["blob_off"], di["blob_off"] + extents[i]
        for (off, ln, label) in norm_spans:
            if bi < off + ln and off < ei:
                refuse(f"desc{i}_overlap", f"desc{i} overlaps norm {label}")
    for a in range(len(norm_spans)):
        oa, la, na = norm_spans[a]
        for b in range(a + 1, len(norm_spans)):
            ob, lb, nb = norm_spans[b]
            if oa < ob + lb and ob < oa + la:
                refuse("norm_overlap", f"{na} overlaps {nb}")


PROBE_MODES = (628, 731, 670, 734, 735, 736, 647)


PROBE_S_MODES = PROBE_MODES + (650, 701, 702)


MOE_LAYER_FIELDS = ["router_desc", "gate_desc", "up_desc", "down_desc",
                    "shexp_gate_desc", "shexp_up_desc", "shexp_down_desc",
                    "shexp_gate_vec_off", "stride_gate", "stride_up",
                    "stride_down", "w_scale_bits", "n_experts", "topk",
                    "layout_tag", "shexp_gate_arena"]
MOE_ROLE_RK = [(702, 256, 2048), (647, 512, 2048), (647, 512, 2048),
               (647, 2048, 512), (670, 512, 2048), (670, 512, 2048),
               (670, 2048, 512)]


def _validate_moe_rows(scalars, desc_rows, ma_arenas, ma_tail, moe_bytes, ma_kinds=None):
    """Q2-1/Q2-2a MoE table validation (planner mirror of DSP stage 46)."""
    if moe_bytes is None:
        refuse("moe_table", "bit4 set but moe_table.bin missing")
    moe_tab_off = ma_tail[9] if len(ma_tail) > 9 else 0
    moe_n_layers = ma_tail[10] if len(ma_tail) > 10 else 0
    n_tot = ma_tail[1]
    tab_expected = align128(ma_tail[2] + n_tot * 24)
    if moe_tab_off != tab_expected:
        refuse("moe_tab_off", f"got={moe_tab_off} want={tab_expected}")
    if moe_n_layers < 1 or moe_n_layers > 4:
        refuse("moe_n_layers", f"got={moe_n_layers} want=1..4 (Q2-1)")
    vecs_off = align128(moe_tab_off + moe_n_layers * 64)
    vecs_end = vecs_off + moe_n_layers * 8192
    if vecs_end > EXPECT_HDR_RESERVE:
        refuse("moe_table", f"vecs_end={vecs_end} want<={EXPECT_HDR_RESERVE}")
    if len(moe_bytes) != vecs_end - moe_tab_off:
        refuse("moe_table_size", f"got={len(moe_bytes)} want={vecs_end - moe_tab_off}")
    if scalars["n_desc"] != 7 * moe_n_layers:
        refuse("n_desc", f"got={scalars['n_desc']} want={7 * moe_n_layers} (7 per MoE layer)")
    rows = []
    for L in range(moe_n_layers):
        vals = struct.unpack_from("<16I", moe_bytes, L * 64)
        ml = dict(zip(MOE_LAYER_FIELDS, vals))
        didx = [ml["router_desc"], ml["gate_desc"], ml["up_desc"], ml["down_desc"],
                ml["shexp_gate_desc"], ml["shexp_up_desc"], ml["shexp_down_desc"]]
        if ml["layout_tag"] != 1:
            refuse("moe_layout", f"layer={L} got={ml['layout_tag']} want=1 (tensor-major)")
        if ml["n_experts"] != 256:
            refuse("expert_count", f"layer={L} got={ml['n_experts']} want=256")
        if ml["topk"] != 8:
            refuse("topk", f"layer={L} got={ml['topk']} want=8")
        if ml["w_scale_bits"] not in (0, 0x3F800000):
            refuse("w_scale", f"layer={L} got=0x{ml['w_scale_bits']:08x} want 0.0f|1.0f bits")
        if ml["shexp_gate_arena"] != 0:
            refuse("shexp_gate_arena", f"layer={L} got={ml['shexp_gate_arena']} want=0 (arena0 reserve)")
        if ml["shexp_gate_vec_off"] != vecs_off + L * 8192:
            refuse("shexp_gate_vec_off", f"layer={L} got={ml['shexp_gate_vec_off']} want={vecs_off + L * 8192}")
        for r in range(7):
            di = L * 7 + r
            if didx[r] != di:
                refuse(f"desc{di}_mode", f"layer={L} role={r} desc_idx={didx[r]} want={di} (frozen emission order)")
            d = desc_rows[di]
            em, eR, eK = MOE_ROLE_RK[r]
            if d["mode"] != em:
                refuse(f"desc{di}_mode", f"got={d['mode']} want={em} (MoE role {r} layer {L})")
            if (d["R"], d["K"]) != (eR, eK):
                refuse(f"desc{di}_shape", f"got={d['R']}x{d['K']} want={eR}x{eK} (MoE role {r} layer {L})")
            if ma_kinds is not None:
                aid = d["arena_id"]
                kind = ma_kinds[aid] if 0 <= aid < len(ma_kinds) else None
                if kind not in (0, 1) or (kind == 1 and not (ma_tail[5] & 8)):
                    refuse(f"desc{di}_arena_kind", f"got={kind} want 0|1 (kind1 requires bit3) flags={ma_tail[5]} arena={aid} (MoE role {r} layer {L})")
        for r, skey in enumerate(("stride_gate", "stride_up", "stride_down")):
            di = L * 7 + 1 + r
            d = desc_rows[di]
            want_ext = extent_of(d["mode"], d["R"], d["K"])
            if ml[skey] != want_ext:
                refuse("expert_stride", f"desc{di} got={ml[skey]} want={want_ext}")
            send = d["blob_off"] + 255 * ml[skey] + ml[skey]
            if send > ma_arenas[d["arena_id"]]:
                refuse(f"desc{di}_extent", f"slice_end={send} arena_size={ma_arenas[d['arena_id']]} (e=255 slice exits arena)")
        rows.append(ml)
    return rows


def _validate_probe_header(scalars, desc_rows, bases, norm_off, out_norm,
                           ids_hdr, ma_arenas, ma_tail, actb, seq_max, kv_q8,
                           moe_bytes=None, ma_kinds=None):
    n_w, n_tot, tab_off, tot_lo, tot_hi, ma_flags = ma_tail[:6]
    if not (ma_flags & 2):
        refuse("ma_flags", f"flags={ma_flags} want bit1 probe set in probe branch")
    probe_s = bool(ma_flags & 4)
    moe = bool(ma_flags & 16)
    _fbase = ma_flags & ~8
    if moe:
        if not probe_s or ma_flags not in (23, 31):
            refuse("ma_flags", f"flags={ma_flags} want 23|31 (table|probe|probe-S|moe[|extva])")
    elif probe_s and _fbase != 7:
        refuse("ma_flags", f"flags={ma_flags} want 7|15 (table|probe|probe-S[|extva])")
    elif not probe_s and _fbase != 3:
        refuse("ma_flags", f"flags={ma_flags} want 3|11 (table|probe[,extva], canonical)")
    nd = scalars["n_desc"]
    if nd < 1 or nd > 196:
        refuse("n_desc", f"got={nd} want=1..196 (probe; idx196 head never reachable)")
    vocab = scalars["vocab"]
    if probe_s:
        if vocab not in (151936, 248320):
            refuse("vocab", f"got={vocab} want 151936 or 248320 (probe-S)")
        lay = probe_s_layout(actb, seq_max, kv_q8, vocab, desc_rows[:nd])
    else:
        if vocab != VOCAB:
            refuse("vocab", f"got={vocab} want={VOCAB} (canonical probe)")
        lay = s_layout(actb, seq_max, kv_q8=kv_q8)
    raw_act_region = lay["raw_out_off"] - lay["raw_act_off"]
    raw_out_region = lay["raw_resid_off"] - lay["raw_out_off"]
    allowed_modes = PROBE_S_MODES if probe_s else PROBE_MODES
    kv_blocks = NL * N_KV * (seq_max // 16)
    want = {
        "magic": 0x53433341, "version": 2, "nth": NTH,
        "w_size": ma_arenas[0], "s_size": lay["s_total"],
        "header_bytes": HEADER_BYTES, "n_layer": NL,
        "d_model": D_MODEL, "n_head": N_HEAD, "n_kv_head": N_KV,
        "head_dim": HD, "ffn_dim": FFN, "seq_max": seq_max,
        "eps_bits": EPS_BITS, "theta_bits": THETA_BITS, "kv_blocks": kv_blocks,
        "kv_layout": 0, "kv_type": 2 if kv_q8 else 1, "cache_mode": 0,
    }
    for k, v in want.items():
        if scalars[k] != v:
            refuse(k, f"got={scalars[k]} want={v} (probe)")
    for k in BASE_FIELDS:
        if bases[k] != lay[k]:
            refuse(k, f"got={bases[k]} want={lay[k]} (probe S layout)")
    extents = []
    for i, d in enumerate(desc_rows):
        if i >= nd:
            if any(d[f] != 0 for f in ("mode", "R", "K", "blob_off", "arena_id")):
                refuse(f"desc{i}_unused_nonzero", f"desc={d} want all-zero past n_desc={nd}")
            extents.append(0)
            continue
        if d["R"] == 0 or d["K"] == 0 or d["R"] % 8 or d["K"] % 32:
            refuse(f"desc{i}_shape", f"got={d['R']}x{d['K']} want R%8==0 K%32==0 R,K>0")
        if d["R"] * 4 + 4096 > raw_out_region:
            refuse(f"desc{i}_shape", f"R={d['R']} raw_out need={d['R'] * 4 + 4096} region={raw_out_region}")
        if d["mode"] not in allowed_modes:
            refuse(f"desc{i}_mode", f"got={d['mode']} want probe mode {allowed_modes}")
        if not actb and d["mode"] in (734, 735, 736):
            refuse(f"desc{i}_mode", f"got={d['mode']} want ACTB_B flavour (non-ACTB plans refuse 734/735/736)")
        _tbl = ACT_PREP_PER_KT if actb else ACT_PREP_PER_KT_NONACTB
        if d["mode"] in ACT_PREP_PER_KT and stage_extent_bytes(d["mode"], d["K"], actb) > raw_act_region:
            refuse(f"desc{i}_shape", f"mode={d['mode']} K={d['K']} stage_extent={stage_extent_bytes(d['mode'], d['K'], actb)} raw_act_region={raw_act_region}")
        ext = extent_of(d["mode"], d["R"], d["K"])
        extents.append(ext)
        aid = d["arena_id"]
        if aid >= len(ma_arenas):
            refuse(f"desc{i}_arena_id", f"got={aid} n_weight={len(ma_arenas)} (probe)")
        if d["blob_off"] % 128 or d["blob_off"] < (EXPECT_HDR_RESERVE if aid == 0 else 0):
            refuse(f"desc{i}_blob_off", f"got={d['blob_off']} arena={aid} (probe)")
        if d["blob_off"] + ext > ma_arenas[aid]:
            refuse(f"desc{i}_extent_past_arena", f"blob_off={d['blob_off']} extent={ext} arena_size={ma_arenas[aid]} (probe)")
    for kind in ("attn_norm", "ffn_norm", "attn_q_norm", "attn_k_norm"):
        if any(v != 0 for v in norm_off[kind]):
            refuse(f"{kind}_off_probe", "want all-zero norm offsets in probe header")
    if out_norm != 0:
        refuse("out_norm_off_probe", f"got={out_norm} want=0 in probe header")
    if any(v != 0xFFFFFFFF for v in ids_hdr):
        refuse("rowcache_ids_hdr", "want all 0xffffffff in probe cache_mode 0")
    _ma_overlap_refuse(desc_rows[:nd], extents[:nd], [])
    if moe:
        _validate_moe_rows(scalars, desc_rows, ma_arenas, ma_tail, moe_bytes, ma_kinds=ma_kinds)
    elif len(ma_tail) > 10 and (ma_tail[9] or ma_tail[10]):
        refuse("moe_tab_off", "bit4 clear but MoE tail words nonzero")


def validate_header(scalars, desc_rows, bases, norm_off, out_norm, ids_hdr, manifest=None, actb=False, seq_max=32, kv_q8=False, ma_arenas=None, ma_tail=None, ma_s_sizes=None, ma_kinds=None, moe_bytes=None):
    """Refusals naming the first bad field (canonical S1 rules)."""
    ma = ma_arenas is not None
    if ma:
        if ma_tail is None:
            refuse("ma_tail", "missing v2 tail fields")
        n_w, n_tot, tab_off, tot_lo, tot_hi, ma_flags = ma_tail[:6]
        n_s_tail = ma_tail[6] if len(ma_tail) > 6 else 0
        n_s = len(ma_s_sizes) if ma_s_sizes is not None else (n_s_tail or 1)
        if n_w != len(ma_arenas) or n_tot != n_w + n_s:
            refuse("ma_n_weight_arenas", f"tail n_w={n_w} n_tot={n_tot} n_s={n_s} arenas={len(ma_arenas)}")
        if tab_off < HEADER_BYTES or tab_off + n_tot * 24 > EXPECT_HDR_RESERVE:
            refuse("ma_arena_table_off", f"off={tab_off} n_tot={n_tot}")
        if ((tot_hi << 32) | tot_lo) != sum(ma_arenas):
            refuse("ma_total_weight_bytes", f"tail={(tot_hi << 32) | tot_lo} want={sum(ma_arenas)}")
        if not (ma_flags & 1):
            refuse("ma_flags", f"flags={ma_flags}")
        if (ma_flags & 4) and not (ma_flags & 2):
            refuse("ma_flags", f"flags={ma_flags} want bit2 clear in graph header")
        for i, sz in enumerate(ma_arenas):
            if sz == 0 or sz >= 2 * 1024 * 1024 * 1024:
                refuse(f"arena{i}_size", f"size={sz} want 0<size<2GiB")
        if ma_s_sizes is not None:
            if sum(ma_s_sizes) != scalars["s_size"]:
                refuse("s_size", f"table S sum={sum(ma_s_sizes)} want hdr s_size={scalars['s_size']}")
            for sj, sz in enumerate(ma_s_sizes):
                if sz == 0 or sz >= 2 * 1024 * 1024 * 1024:
                    refuse(f"s_arena{sj}_size", f"size={sz} want 0<size<2GiB")
        if ma_kinds is not None:
            if len(ma_kinds) != n_tot:
                refuse("arena_kinds", f"got={len(ma_kinds)} want={n_tot}")
            if ma_kinds[0] != 0:
                refuse("arena0_kind", f"got={ma_kinds[0]} want=0 (arena0 normal-VA always)")
            for i, k in enumerate(ma_kinds[:n_w]):
                if k not in (0, 1):
                    refuse(f"arena{i}_kind", f"got={k} want 0 or 1")
                if k == 1 and not (ma_flags & 8):
                    refuse(f"arena{i}_kind", f"got=1 (ext) with bit3 clear flags={ma_flags}")
            for sj, k in enumerate(ma_kinds[n_w:]):
                if k != 2:
                    refuse(f"s_arena{sj}_kind", f"got={k} want=2")
        _cap = 32 if (ma_flags & 8) else MA_N_SLOTS_W
        if n_w > _cap:
            refuse("ma_n_weight_arenas", f"got={n_w} want<={_cap} (IDL slots; bit3 extva raises to 32)")
        if ma_flags & 2:
            _validate_probe_header(scalars, desc_rows, bases, norm_off, out_norm,
                                   ids_hdr, ma_arenas, ma_tail, actb, seq_max, kv_q8,
                                   moe_bytes=moe_bytes, ma_kinds=ma_kinds)
            return
    lay = s_layout(actb, seq_max, kv_q8=kv_q8)
    kv_blocks = NL * N_KV * (seq_max // 16)
    kv_bb = KV_BLOCK_BYTES_Q8 if kv_q8 else KV_BLOCK_BYTES
    kv_plane_bytes = kv_blocks * kv_bb
    want_scalars = {
        "magic": 0x53433341, "version": 2 if ma else 1, "nth": NTH,
        "w_size": ma_arenas[0] if ma else EXPECT_W_BYTES,
        "s_size": lay["s_total"], "header_bytes": HEADER_BYTES, "n_layer": NL,
        "n_desc": NDESC, "d_model": D_MODEL, "n_head": N_HEAD, "n_kv_head": N_KV,
        "head_dim": HD, "ffn_dim": FFN, "vocab": VOCAB, "seq_max": seq_max,
        "eps_bits": EPS_BITS, "theta_bits": THETA_BITS, "kv_blocks": kv_blocks,
        "kv_layout": 0, "kv_type": 2 if kv_q8 else 1,
    }
    for k, want in want_scalars.items():
        if scalars[k] != want:
            refuse(k, f"got={scalars[k]} want={want}")
    if scalars["cache_mode"] not in (0, 1):
        refuse("cache_mode", f"got={scalars['cache_mode']} want=0 or 1")
    if scalars["cache_mode"] == 0:
        if any(v != 0xFFFFFFFF for v in ids_hdr):
            refuse("rowcache_ids_hdr", "want all 0xffffffff in cache_mode 0")
    else:
        if all(v == 0xFFFFFFFF for v in ids_hdr):
            refuse("cache_mode", "got=1 want=ladders ids prefix (sentinel-only refused)")
        seen_sentinel = False
        prefix_len = 0
        for v in ids_hdr:
            if v == 0xFFFFFFFF:
                seen_sentinel = True
            elif seen_sentinel:
                refuse("rowcache_ids_hdr", "sentinel hole in cache_mode 1 ids")
            elif v >= VOCAB:
                refuse("rowcache_ids_hdr", f"id={v} want < {VOCAB}")
            else:
                prefix_len += 1
        if prefix_len == 0:
            refuse("cache_mode", "got=1 want=nonempty ids prefix")
    for k in BASE_FIELDS:
        if bases[k] != lay[k]:
            refuse(k, f"got={bases[k]} want={lay[k]} (canonical S layout)")
    if ma and ma_s_sizes is not None and len(ma_s_sizes) > 1:
        _bounds = {lay[k] for k in BASE_FIELDS} | {lay["s_total"]}
        _acc = 0
        for _sz in ma_s_sizes[:-1]:
            _acc += _sz
            if _acc not in _bounds:
                refuse("s_split", f"split at logical {_acc} not a region boundary")
    # S ranges in-bounds / non-overlap (implied by equality, asserted too)
    spans = []
    sizes = {"kv_table_off": kv_blocks * 32, "kv_k_off": kv_plane_bytes, "kv_v_off": kv_plane_bytes,
             "stage_off": NL * STAGE_LAYER_BYTES, "trig_off": seq_max * HD * 4, "x_off": 8192,
             "stage_emb_off": 8192, "xfin_off": 8192, "logits_off": 2 * VOCAB * 4,
             "zero_off": 8192, "rowcache_off": 262144, "rowcache_ids_off": 512,
             "raw_act_f32_off": 24576, "raw_act_off": 245952 if actb else 221312,
             "raw_out_off": VOCAB * 4 + 4096, "raw_resid_off": 8192}
    for k, sz in sizes.items():
        if bases[k] + sz > scalars["s_size"]:
            refuse(k, f"range past s_size base={bases[k]} bytes={sz} s_size={scalars['s_size']}")
        spans.append((bases[k], bases[k] + sz, k))
    spans.sort()
    for (a0, a1, k0), (b0, _b1, k1) in zip(spans, spans[1:]):
        if b0 < a1:
            refuse("s_region_overlap", f"{k0} overlaps {k1}")
    counts = {628: 0, 731: 0, 670: 0, 734: 0, 735: 0, 736: 0}
    for i, d in enumerate(desc_rows):
        if i < NDESC - 1:
            L, kk = divmod(i, 7)
            eR, eK = KIND_RK[KINDS[kk]]
        else:
            eR, eK = HEAD_RK
        if (d["R"], d["K"]) != (eR, eK):
            refuse(f"desc{i}_shape", f"got={d['R']}x{d['K']} want={eR}x{eK}")
        if d["mode"] not in TILE_BYTES:
            refuse(f"desc{i}_mode", f"got={d['mode']}")
        counts[d["mode"]] += 1
        if d["mode"] in (731, 735):
            L, kk = divmod(i, 7)
            if not (kk == 6 and L in (0, 1, 2) and i < NDESC - 1):
                refuse(f"desc{i}_mode{d['mode']}_placement", f"idx={i}")
        if d["mode"] in (670, 736) and i != NDESC - 1:
            refuse(f"desc{i}_mode{d['mode']}_placement", f"idx={i}")
        ext = extent_of(d["mode"], d["R"], d["K"])
        if ma:
            aid = d["arena_id"]
            if aid >= len(ma_arenas):
                refuse(f"desc{i}_arena_id", f"got={aid} n_weight={len(ma_arenas)}")
            if ma_kinds is not None and aid < len(ma_kinds) and ma_kinds[aid] == 1:
                refuse(f"desc{i}_ext_arena", f"got={aid} kind=1 (graph plans never consume ext weights in Q1-4)")
            if d["blob_off"] % 128 or d["blob_off"] < (EXPECT_HDR_RESERVE if aid == 0 else 0):
                refuse(f"desc{i}_blob_off", f"got={d['blob_off']} arena={aid}")
            if d["blob_off"] + ext > ma_arenas[aid]:
                refuse(f"desc{i}_extent_past_arena", f"blob_off={d['blob_off']} extent={ext} arena_size={ma_arenas[aid]}")
        else:
            if d["arena_id"] != 0:
                refuse(f"desc{i}_arena_id", f"got={d['arena_id']}")
            if d["blob_off"] < EXPECT_HDR_RESERVE or d["blob_off"] % 128:
                refuse(f"desc{i}_blob_off", f"got={d['blob_off']}")
            if d["blob_off"] + ext > scalars["w_size"]:
                refuse(f"desc{i}_extent_past_w", f"blob_off={d['blob_off']} extent={ext} w_size={scalars['w_size']}")
    want_counts = ({628: 0, 731: 0, 670: 0, 734: 193, 735: 3, 736: 1}
                   if actb else {628: 193, 731: 3, 670: 1, 734: 0, 735: 0, 736: 0})
    if counts != want_counts:
        refuse("desc_mode_counts", counts)
    if ma:
        exts = [extent_of(d["mode"], d["R"], d["K"]) for d in desc_rows]
        nspans = []
        for kind, ln in (("attn_norm", 8192), ("ffn_norm", 8192), ("attn_q_norm", 512), ("attn_k_norm", 512)):
            for L, off in enumerate(norm_off[kind]):
                nspans.append((off, ln, f"{kind}[{L}]"))
        nspans.append((out_norm, 8192, "out_norm"))
        _ma_overlap_refuse(desc_rows, exts, nspans)
    for kind, ln in (("attn_norm", 8192), ("ffn_norm", 8192), ("attn_q_norm", 512), ("attn_k_norm", 512)):
        for L, off in enumerate(norm_off[kind]):
            if off + ln > scalars["w_size"] or off < EXPECT_HDR_RESERVE:
                refuse(f"{kind}_off[{L}]", f"off={off} len={ln}")
    if out_norm + 8192 > scalars["w_size"]:
        refuse("out_norm_off", f"off={out_norm}")
    if manifest is not None:
        by_name = {t["name"]: t for t in manifest["tensors"]}
        for i, d in enumerate(desc_rows):
            if i < NDESC - 1:
                L, kk = divmod(i, 7)
                name = f"blk.{L}.{KINDS[kk]}.weight"
            else:
                name = "token_embd.weight"
            t = by_name[name]
            if not ma and d["blob_off"] != t["off_in_arena_1gib"]:
                refuse(f"desc{i}_blob_off_vs_manifest",
                       f"name={name} got={d['blob_off']} want={t['off_in_arena_1gib']}")
            if extent_of(d["mode"], d["R"], d["K"]) != t["pack_nbytes"]:
                refuse(f"desc{i}_extent_vs_manifest", f"name={name}")
            want_mode = ACTB_MAP[int(t["mode_pack"])] if actb else int(t["mode_pack"])
            if want_mode != d["mode"]:
                refuse(f"desc{i}_mode_vs_manifest", f"name={name}")
        if not ma:
            for kind, suffix in (("attn_norm", "attn_norm"), ("ffn_norm", "ffn_norm"),
                                 ("attn_q_norm", "attn_q_norm"), ("attn_k_norm", "attn_k_norm")):
                for L in range(NL):
                    want = by_name[f"blk.{L}.{suffix}.weight"]["off_in_arena_1gib"]
                    if norm_off[kind][L] != want:
                        refuse(f"{kind}_off[{L}]_vs_manifest", f"got={norm_off[kind][L]} want={want}")
            if out_norm != by_name["output_norm.weight"]["off_in_arena_1gib"]:
                refuse("out_norm_off_vs_manifest", f"got={out_norm}")


def _probe_tensor_extent(t):
    if t["mode"] == "RAW_1D":
        return int(t["pack_nbytes"])
    mode = int(t["mode"])
    if mode == 510:
        Rp = int(t["R"]) + int(t.get("pad_rows", 0))
        return Rp * (int(t["K"]) + (int(t["K"]) // 32) * 2)
    ext = extent_of(mode, int(t["slice_R"]), int(t["slice_K"]))
    return ext * int(t.get("n_slices", 1))


def cmd_probe_plan(args):
    if os.path.exists(args.out_dir):
        refuse("out_dir", f"preexisting path={args.out_dir}")
    arena_bytes = int(args.arena_bytes)
    if arena_bytes % 128 or arena_bytes < 16 * 1024 * 1024:
        refuse("arena_bytes", f"got={arena_bytes} want 128-multiple >=16MiB")
    if arena_bytes > 512 * 1024 * 1024:
        refuse("arena_bytes", f"got={arena_bytes} want <=536870912 (512MiB hard chunk cap)")
    actb = bool(getattr(args, "actb", False))
    seq_max = int(getattr(args, "seq_max", 1024))
    kv_q8 = bool(getattr(args, "kv_q8", False))
    probe_s = bool(getattr(args, "probe_s", False))
    vocab = int(getattr(args, "vocab", 151936))
    if probe_s:
        if vocab not in (151936, 248320):
            refuse("vocab", f"got={vocab} want 151936 or 248320 (probe-S)")
    elif vocab != 151936:
        refuse("vocab", f"got={vocab} want=151936 (canonical probe; --probe-s required)")
    lay_chk = s_layout(actb, seq_max, kv_q8=kv_q8, vocab=vocab)
    if lay_chk["s_total"] >= 2 * 1024 * 1024 * 1024:
        refuse("s_size", f"S arena total={lay_chk['s_total']} >= 2147483648")
    parent = os.path.dirname(os.path.abspath(args.out_dir)) or "."
    free_b = shutil.disk_usage(parent).free
    if free_b < DISK_FLOOR_BYTES + 64 * 1024 * 1024:
        refuse("disk_floor", f"free={free_b} want>={DISK_FLOOR_BYTES + 64 * 1024 * 1024}")
    man2 = json.load(open(args.manifest2))
    if man2.get("format") != "sc3-q1b-manifest2/v1":
        refuse("manifest2_format", man2.get("format"))
    pack_bytes = os.path.getsize(args.pack)
    if pack_bytes != int(man2["pack_bytes"]):
        refuse("pack_bytes", f"got={pack_bytes} want={man2['pack_bytes']}")
    descs_in = []
    for i, t in enumerate(man2["tensors"]):
        ext = _probe_tensor_extent(t)
        if ext != int(t["pack_nbytes"]):
            refuse(f"tensor{i}_pack_nbytes", f"name={t['name']} got={ext} want={t['pack_nbytes']}")
        descs_in.append({"idx": i, "name": t["name"],
                         "mode": 0 if t["mode"] == "RAW_1D" else int(t["mode"]),
                         "R": int(t["slice_R"]), "K": int(t["slice_K"]),
                         "blob_off": int(t["pack_offset"]) + EXPECT_HDR_RESERVE,
                         "arena_id": 0, "extent": ext})
    descs2, _norms2, arenas, fill = ma_assign_arenas(descs_in, [], arena_bytes)
    by_name = {d["name"]: d for d in descs2}
    t_by_name = {t["name"]: t for t in man2["tensors"]}

    def slice_desc(tname, e):
        d = by_name[tname]
        t = t_by_name[tname]
        stride = int(t["expert_stride_bytes"])
        return {"name": f"{tname}#e={e}", "mode": int(t["mode"]),
                "R": int(t["slice_R"]), "K": int(t["slice_K"]),
                "blob_off": d["blob_off"] + e * stride, "arena_id": d["arena_id"],
                "extent": extent_of(int(t["mode"]), int(t["slice_R"]), int(t["slice_K"])),
                "pack_off": int(t["pack_offset"]) + e * stride}

    def whole_desc(tname):
        d = by_name[tname]
        t = t_by_name[tname]
        return {"name": tname, "mode": int(t["mode"]), "R": int(t["R"]), "K": int(t["K"]),
                "blob_off": d["blob_off"], "arena_id": d["arena_id"],
                "extent": int(t["pack_nbytes"]), "pack_off": int(t["pack_offset"])}

    probes = []
    specs = getattr(args, "probe_desc", None) or []
    if specs:
        for spec in specs:
            if spec.startswith("whole:"):
                nm = spec[len("whole:"):]
                if nm not in by_name:
                    refuse("probe_desc_tensor", nm)
                probes.append(whole_desc(nm))
            elif spec.startswith("slice:"):
                nm, _, es = spec[len("slice:"):].rpartition(":")
                if nm not in by_name:
                    refuse("probe_desc_tensor", nm)
                try:
                    ee = int(es)
                except ValueError:
                    refuse("probe_desc_spec", spec)
                if ee < 0 or ee >= int(t_by_name[nm].get("n_slices", 1)):
                    refuse("probe_desc_expert", f"{nm} e={ee} out of range")
                probes.append(slice_desc(nm, ee))
            else:
                refuse("probe_desc_spec", spec)
    else:
        for e in (0, 255):
            probes.append(slice_desc("synth.blk4.ffn_gate_exps", e))
        for e in (0, 128, 255):
            probes.append(slice_desc("synth.blk4.ffn_down_exps", e))
        attn_q = next(t["name"] for t in man2["tensors"] if t["name"].endswith(".attn_q.weight"))
        attn_o = next(t["name"] for t in man2["tensors"] if t["name"].endswith(".attn_output.weight"))
        probes.append(whole_desc(attn_q))
        probes.append(whole_desc(attn_o))
    if len(probes) > 196:
        refuse("probe_count", f"got={len(probes)} want<=196")
    lay = probe_s_layout(actb, seq_max, kv_q8, vocab, probes) if probe_s else s_layout(actb, seq_max, kv_q8=kv_q8)
    total_w = sum(a["size"] for a in arenas)
    kv_blocks = NL * N_KV * (seq_max // 16)
    scalars = {
        "magic": 0x53433341, "version": 2, "nth": NTH,
        "w_size": arenas[0]["size"], "s_size": lay["s_total"],
        "header_bytes": HEADER_BYTES, "n_layer": NL, "n_desc": len(probes),
        "d_model": D_MODEL, "n_head": N_HEAD, "n_kv_head": N_KV,
        "head_dim": HD, "ffn_dim": FFN, "vocab": vocab, "seq_max": seq_max,
        "eps_bits": EPS_BITS, "theta_bits": THETA_BITS, "kv_blocks": kv_blocks,
        "kv_layout": 0, "kv_type": 2 if kv_q8 else 1, "cache_mode": 0,
        "vtcm_need_force": 0,
        "vtcm_need_host": max((gemv_need(d["mode"], d["R"], d["K"]) if d["mode"] in TILE_BYTES else 0) for d in probes),
        "reserved0": 0,
        "ma_n_weight_arenas": len(arenas), "ma_n_arenas_total": len(arenas) + 1,
        "ma_arena_table_off": HEADER_BYTES,
        "ma_total_lo": total_w & 0xFFFFFFFF, "ma_total_hi": (total_w >> 32) & 0xFFFFFFFF,
        "ma_flags": 7 if probe_s else 3,
    }
    bases = {k: lay[k] for k in BASE_FIELDS}
    desc_rows = [{"mode": d["mode"], "R": d["R"], "K": d["K"],
                  "blob_off": d["blob_off"], "arena_id": d["arena_id"]} for d in probes]
    while len(desc_rows) < NDESC:
        desc_rows.append({"mode": 0, "R": 0, "K": 0, "blob_off": 0, "arena_id": 0})
    norm_off = {k: [0] * NL for k in ("attn_norm", "ffn_norm", "attn_q_norm", "attn_k_norm")}
    ids_hdr = [0xFFFFFFFF] * ROWCACHE_SLOTS
    ma_tail = [scalars[k] for k in ("ma_n_weight_arenas", "ma_n_arenas_total",
                                    "ma_arena_table_off", "ma_total_lo",
                                    "ma_total_hi", "ma_flags")]
    validate_header(scalars, desc_rows, bases, norm_off, 0, ids_hdr, None,
                    actb=actb, seq_max=seq_max, kv_q8=kv_q8,
                    ma_arenas=[a["size"] for a in arenas], ma_tail=ma_tail)
    # slice witness FNV over the first probe's pack bytes (r2 issue 1:
    # per-arena witnesses — first slice <=16MiB in EVERY weight arena;
    # d0 (arena4) stays the FIRST #SLICE row for legacy-field compat.
    # Probe-plan only; graph-plan #SLICE emission is untouched, so
    # frozen Qwen3 plan output stays byte-identical.)
    d0 = probes[0]
    witnesses = [d0]
    seen_arenas = {d0["arena_id"]}
    for dd in descs2:
        aid = dd["arena_id"]
        if aid in seen_arenas:
            continue
        tt = t_by_name[dd["name"]]
        if tt["mode"] == "RAW_1D":
            continue
        cand = slice_desc(dd["name"], 0) if int(tt.get("n_slices", 1)) > 1 else whole_desc(dd["name"])
        if cand["extent"] > 16 * 1024 * 1024:
            continue
        witnesses.append(cand)
        seen_arenas.add(aid)
    if len(witnesses) != len(arenas):
        refuse("witness_arenas", f"got={len(witnesses)} want={len(arenas)} arenas={sorted(seen_arenas)}")
    witness_fnvs = []
    with open(args.pack, "rb") as f:
        for wd in witnesses:
            f.seek(wd["pack_off"])
            wb = f.read(wd["extent"])
            if len(wb) != wd["extent"]:
                refuse("slice_read", f"got={len(wb)} want={wd['extent']}")
            witness_fnvs.append(word_fnv(wb))
    slice_fnv = witness_fnvs[0]
    os.makedirs(args.out_dir)
    bph = seq_max // 16
    kv_bb = KV_BLOCK_BYTES_Q8 if kv_q8 else KV_BLOCK_BYTES
    kv_type_id = 2 if kv_q8 else 1
    with open(os.path.join(args.out_dir, "kv_table.bin"), "wb") as f:
        for idx in range(kv_blocks):
            L = idx // (N_KV * bph)
            kvh = (idx // bph) % N_KV
            blk = idx % bph
            f.write(struct.pack("<8I", L, kvh, blk * 16, 0, kv_type_id, kv_type_id,
                                lay["kv_k_off"] + idx * kv_bb, lay["kv_v_off"] + idx * kv_bb))
    trig = []
    for pos in range(seq_max):
        for cs in range(2):
            for i in range(64):
                freq = 1000000.0 ** (-i / 64.0)
                ang = pos * freq
                v = math.cos(ang) if cs == 0 else math.sin(ang)
                trig.append(struct.unpack("<f", struct.pack("<f", v))[0])
    with open(os.path.join(args.out_dir, "trig.bin"), "wb") as f:
        f.write(struct.pack("<" + "f" * len(trig), *trig))
    with open(os.path.join(args.out_dir, "header.bin"), "wb") as f:
        f.write(pack_header(scalars, desc_rows, bases, norm_off, 0, ids_hdr))
    with open(os.path.join(args.out_dir, "arena_table.bin"), "wb") as f:
        for a in arenas:
            f.write(struct.pack("<IIQQ", a["id"], 0, 0, a["size"]))
        f.write(struct.pack("<IIQQ", len(arenas), 2, 0, lay["s_total"]))
    with open(os.path.join(args.out_dir, "arena_fill.tsv"), "w") as f:
        for (aid, doff, soff, ln, kind, name) in fill:
            f.write(f"#FILL\tarena_id={aid}\tdst_off={doff}\tsrc_off={soff}\tlen={ln}\tkind={kind}\tname={name}\n")
    lines = []
    lines.append("\t".join(["#SC3SESSPLAN", f"manifest2={args.manifest2}",
                            f"pack_bytes={pack_bytes}", f"ma_pack_bytes={pack_bytes}",
                            f"w_bytes={arenas[0]['size']}", f"s_bytes={lay['s_total']}",
                            f"header_bytes={HEADER_BYTES}"]))
    lines.append("\t".join(["#HEADER"] + [f"{k}={scalars[k]}" for k in SCALAR_FIELDS] +
                            [f"{k}={scalars[k]}" for k in ("ma_n_weight_arenas", "ma_n_arenas_total",
                                                           "ma_arena_table_off", "ma_total_lo",
                                                           "ma_total_hi", "ma_flags")]))
    lines.append("\t".join(["#S_LAYOUT"] + [f"{k}={bases[k]}" for k in BASE_FIELDS] +
                            [f"s_total={lay['s_total']}"]))
    for i, d in enumerate(probes):
        lines.append("\t".join(["#DESC", f"idx={i}", f"name={d['name']}", f"mode={d['mode']}",
                                f"R={d['R']}", f"K={d['K']}", f"blob_off={d['blob_off']}",
                                f"arena_id={d['arena_id']}", f"extent={d['extent']}"]))
    for a in arenas:
        lines.append("\t".join(["#ARENA", f"arena_id={a['id']}", "kind=0",
                                f"size={a['size']}", f"tensor_bytes={a['tensor_bytes']}",
                                f"pad_bytes={a['pad_bytes']}", f"layer_lo={a['layer_lo']}",
                                f"layer_hi={a['layer_hi']}"]))
    lines.append("\t".join(["#ARENA", f"arena_id={len(arenas)}", "kind=2",
                            f"size={lay['s_total']}", "tensor_bytes=0", "pad_bytes=0",
                            "layer_lo=-1", "layer_hi=-1"]))
    for wd, wfnv in zip(witnesses, witness_fnvs):
        lines.append("\t".join(["#SLICE", f"tensor={wd['name']}", f"pack_off={wd['pack_off']}",
                                f"pack_len={wd['extent']}", f"host_pack_cs=0x{wfnv:016x}",
                                f"arena_off={wd['blob_off']}", f"arena_id={wd['arena_id']}"]))
    with open(os.path.join(args.out_dir, "session_plan.tsv"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"SC3PROBEPLAN_OK probes={len(probes)} n_weight={len(arenas)} "
          f"total_weight={total_w} mapped_total={total_w + lay['s_total']} "
          f"pack_bytes={pack_bytes} slice_fnv=0x{slice_fnv:016x} witnesses={len(witnesses)}")
    for wd, wfnv in zip(witnesses, witness_fnvs):
        print(f"SC3PROBEWITNESS tensor={wd['name']} arena={wd['arena_id']} len={wd['extent']} fnv=0x{wfnv:016x}")
    for a in arenas:
        print(f"SC3PROBEARENA arena={a['id']} size={a['size']} tensor_bytes={a['tensor_bytes']} pad={a['pad_bytes']}")
    return 0


MOE_ROLES = [
    # (suffix, manifest mode str, slice_R, slice_K, n_slices)
    ("ffn_gate_inp.weight", "702", 256, 2048, 1),
    ("ffn_gate_exps.weight", "647", 512, 2048, 256),
    ("ffn_up_exps.weight", "647", 512, 2048, 256),
    ("ffn_down_exps.weight", "647", 2048, 512, 256),
    ("ffn_gate_shexp.weight", "670", 512, 2048, 1),
    ("ffn_up_shexp.weight", "670", 512, 2048, 1),
    ("ffn_down_shexp.weight", "670", 2048, 512, 1),
    ("ffn_gate_inp_shexp.weight", "RAW_1D", 2048, 1, 1),
]


def cmd_probe_moe_plan(args):
    """Q2-1 probe-MoE plan: layers 0-3 FFN subset (28 GEMV descs +
    session-local MoE table + shexp gate vectors in arena0 reserve)
    over an existing MANIFEST2 pack (planner-side subset selection;
    no new pack)."""
    if os.path.exists(args.out_dir):
        refuse("out_dir", f"preexisting path={args.out_dir}")
    arena_bytes = int(args.arena_bytes)
    ext_tier = bool(getattr(args, "ext_tier", False))
    if arena_bytes % 128 or arena_bytes < 16 * 1024 * 1024:
        refuse("arena_bytes", f"got={arena_bytes} want 128-multiple >=16MiB")
    if ext_tier and arena_bytes % (2 * 1024 * 1024) != 0:
        refuse("arena_bytes", f"got={arena_bytes} want 2MiB-multiple (ext map alignment; r2 fix3)")
    if arena_bytes > 512 * 1024 * 1024:
        refuse("arena_bytes", f"got={arena_bytes} want <=536870912 (512MiB hard chunk cap)")
    actb = bool(getattr(args, "actb", False))
    seq_max = int(getattr(args, "seq_max", 1024))
    kv_q8 = bool(getattr(args, "kv_q8", False))
    vocab = int(getattr(args, "vocab", 248320))
    if vocab not in (151936, 248320):
        refuse("vocab", f"got={vocab} want 151936 or 248320 (probe-S)")
    parent = os.path.dirname(os.path.abspath(args.out_dir)) or "."
    free_b = shutil.disk_usage(parent).free
    if free_b < DISK_FLOOR_BYTES + 64 * 1024 * 1024:
        refuse("disk_floor", f"free={free_b} want>={DISK_FLOOR_BYTES + 64 * 1024 * 1024}")
    man2 = json.load(open(args.manifest2))
    if man2.get("format") != "sc3-q1b-manifest2/v1":
        refuse("manifest2_format", man2.get("format"))
    pack_bytes = os.path.getsize(args.pack)
    if pack_bytes != int(man2["pack_bytes"]):
        refuse("pack_bytes", f"got={pack_bytes} want={man2['pack_bytes']}")
    for t in man2["tensors"]:
        if re.match(r"^blk\.\d+\.ffn_.*_b\.weight$", t["name"]):
            refuse("bias_tensor", f"name={t['name']} (expert/router biases refused in Q2-1)")
    t_by_name = {t["name"]: t for t in man2["tensors"]}
    descs_in = []
    vec_tensors = []
    for L in range(4):
        for (suffix, mode_s, sR, sK, ns) in MOE_ROLES:
            name = f"blk.{L}.{suffix}"
            t = t_by_name.get(name)
            if t is None:
                refuse("moe_tensor", f"name={name} missing from MANIFEST2")
            tmode = t["mode"] if isinstance(t["mode"], str) else str(int(t["mode"]))
            if tmode != mode_s or int(t["slice_R"]) != sR or int(t["slice_K"]) != sK:
                refuse("moe_tensor_shape", f"name={name} mode={t['mode']} slice={t['slice_R']}x{t['slice_K']} want={mode_s} {sR}x{sK}")
            if int(t.get("n_slices", 1)) != ns:
                refuse("moe_tensor_shape", f"name={name} n_slices={t.get('n_slices')} want={ns}")
            if mode_s == "RAW_1D":
                if int(t["pack_nbytes"]) != 8192:
                    refuse("moe_tensor_shape", f"name={name} pack_nbytes={t['pack_nbytes']} want=8192")
                vec_tensors.append((L, t))
                continue
            ext_slice = extent_of(int(mode_s), sR, sK)
            if ns == 256 and int(t.get("expert_stride_bytes", -1)) != ext_slice:
                refuse("expert_stride", f"name={name} got={t.get('expert_stride_bytes')} want={ext_slice}")
            if int(t["pack_nbytes"]) != ext_slice * ns:
                refuse("moe_tensor_shape", f"name={name} pack_nbytes={t['pack_nbytes']} want={ext_slice * ns}")
            descs_in.append({"idx": len(descs_in), "name": name,
                             "mode": int(mode_s), "R": sR, "K": sK,
                             "blob_off": int(t["pack_offset"]) + EXPECT_HDR_RESERVE,
                             "arena_id": 0, "extent": int(t["pack_nbytes"])})
    if len(descs_in) != 28:
        refuse("moe_desc_count", f"got={len(descs_in)} want=28")
    descs2, _norms2, arenas, fill = ma_assign_arenas(
        descs_in, [], arena_bytes,
        last_align=(2 * 1024 * 1024 if ext_tier else 128))
    _kinds = ([0] + [1] * (len(arenas) - 1) + [2]) if ext_tier else ([0] * len(arenas) + [2])
    probes = descs2
    lay = probe_s_layout(actb, seq_max, kv_q8, vocab, probes)
    total_w = sum(a["size"] for a in arenas)
    n_tot = len(arenas) + 1
    moe_tab_off = align128(HEADER_BYTES + n_tot * 24)
    vecs_off = align128(moe_tab_off + 4 * 64)
    vecs_end = vecs_off + 4 * 8192
    if vecs_end > EXPECT_HDR_RESERVE:
        refuse("moe_table", f"vecs_end={vecs_end} want<={EXPECT_HDR_RESERVE}")
    # MoE table + shexp gate vectors image (starts at moe_tab_off).
    moe_rows = []
    table = bytearray()
    for L in range(4):
        stride_g = extent_of(647, 512, 2048)
        stride_d = extent_of(647, 2048, 512)
        row = [L * 7 + 0, L * 7 + 1, L * 7 + 2, L * 7 + 3, L * 7 + 4, L * 7 + 5,
               L * 7 + 6, vecs_off + L * 8192, stride_g, stride_g, stride_d, 0,
               256, 8, 1, 0]
        moe_rows.append(row)
        table += struct.pack("<16I", *row)
    table += b"\x00" * (vecs_off - moe_tab_off - len(table))
    vec_bytes = {}
    with open(args.pack, "rb") as pf:
        for (L, t) in vec_tensors:
            pf.seek(int(t["pack_offset"]))
            vb = pf.read(8192)
            if len(vb) != 8192:
                refuse("moe_vec_read", f"layer={L} got={len(vb)} want=8192")
            vec_bytes[L] = vb
    for L in range(4):
        table += vec_bytes[L]
    moe_bytes = bytes(table)
    assert len(moe_bytes) == vecs_end - moe_tab_off
    kv_blocks = NL * N_KV * (seq_max // 16)
    scalars = {
        "magic": 0x53433341, "version": 2, "nth": NTH,
        "w_size": arenas[0]["size"], "s_size": lay["s_total"],
        "header_bytes": HEADER_BYTES, "n_layer": NL, "n_desc": len(probes),
        "d_model": D_MODEL, "n_head": N_HEAD, "n_kv_head": N_KV,
        "head_dim": HD, "ffn_dim": FFN, "vocab": vocab, "seq_max": seq_max,
        "eps_bits": EPS_BITS, "theta_bits": THETA_BITS, "kv_blocks": kv_blocks,
        "kv_layout": 0, "kv_type": 2 if kv_q8 else 1, "cache_mode": 0,
        "vtcm_need_force": 0,
        "vtcm_need_host": max(gemv_need(d["mode"], d["R"], d["K"]) for d in probes),
        "reserved0": 0,
        "ma_n_weight_arenas": len(arenas), "ma_n_arenas_total": n_tot,
        "ma_arena_table_off": HEADER_BYTES,
        "ma_total_lo": total_w & 0xFFFFFFFF, "ma_total_hi": (total_w >> 32) & 0xFFFFFFFF,
        "ma_flags": 31 if ext_tier else 23,
        "ma_n_s_arenas": 1, "ma_pd_id": 0, "ma_n_pds": 1,
        "moe_tab_off": moe_tab_off, "moe_n_layers": 4,
    }
    bases = {k: lay[k] for k in BASE_FIELDS}
    desc_rows = [{"mode": d["mode"], "R": d["R"], "K": d["K"],
                  "blob_off": d["blob_off"], "arena_id": d["arena_id"]} for d in probes]
    while len(desc_rows) < NDESC:
        desc_rows.append({"mode": 0, "R": 0, "K": 0, "blob_off": 0, "arena_id": 0})
    norm_off = {k: [0] * NL for k in ("attn_norm", "ffn_norm", "attn_q_norm", "attn_k_norm")}
    ids_hdr = [0xFFFFFFFF] * ROWCACHE_SLOTS
    ma_tail = [scalars[k] for k in ("ma_n_weight_arenas", "ma_n_arenas_total",
                                    "ma_arena_table_off", "ma_total_lo",
                                    "ma_total_hi", "ma_flags", "ma_n_s_arenas",
                                    "ma_pd_id", "ma_n_pds", "moe_tab_off",
                                    "moe_n_layers")]
    validate_header(scalars, desc_rows, bases, norm_off, 0, ids_hdr, None,
                    actb=actb, seq_max=seq_max, kv_q8=kv_q8,
                    ma_arenas=[a["size"] for a in arenas], ma_tail=ma_tail,
                    ma_kinds=_kinds, moe_bytes=moe_bytes)

    def slice_desc2(d_in):
        t = t_by_name[d_in["name"]]
        return {"name": f"{d_in['name']}#e=0", "mode": d_in["mode"],
                "R": d_in["R"], "K": d_in["K"], "blob_off": d_in["blob_off"],
                "arena_id": d_in["arena_id"],
                "extent": extent_of(d_in["mode"], d_in["R"], d_in["K"]),
                "pack_off": int(t["pack_offset"])}

    witnesses = [probes[0]]
    seen_arenas = {probes[0]["arena_id"]}
    for dd in descs2:
        aid = dd["arena_id"]
        if aid in seen_arenas:
            continue
        tt = t_by_name[dd["name"]]
        cand = slice_desc2(dd) if int(tt.get("n_slices", 1)) > 1 else {
            "name": dd["name"], "mode": dd["mode"], "R": dd["R"], "K": dd["K"],
            "blob_off": dd["blob_off"], "arena_id": aid,
            "extent": int(tt["pack_nbytes"]), "pack_off": int(tt["pack_offset"])}
        if cand["extent"] > 16 * 1024 * 1024:
            continue
        witnesses.append(cand)
        seen_arenas.add(aid)
    if len(witnesses) != len(arenas):
        refuse("witness_arenas", f"got={len(witnesses)} want={len(arenas)} arenas={sorted(seen_arenas)}")
    # first witness is probes[0] (a whole desc): give it a pack_off.
    witnesses[0] = {"name": probes[0]["name"], "mode": probes[0]["mode"],
                    "R": probes[0]["R"], "K": probes[0]["K"],
                    "blob_off": probes[0]["blob_off"], "arena_id": probes[0]["arena_id"],
                    "extent": int(t_by_name[probes[0]["name"]]["pack_nbytes"]),
                    "pack_off": int(t_by_name[probes[0]["name"]]["pack_offset"])}
    witness_fnvs = []
    with open(args.pack, "rb") as f:
        for wd in witnesses:
            f.seek(wd["pack_off"])
            wb = f.read(wd["extent"])
            if len(wb) != wd["extent"]:
                refuse("slice_read", f"got={len(wb)} want={wd['extent']}")
            witness_fnvs.append(word_fnv(wb))
    slice_fnv = witness_fnvs[0]
    os.makedirs(args.out_dir)
    bph = seq_max // 16
    kv_bb = KV_BLOCK_BYTES_Q8 if kv_q8 else KV_BLOCK_BYTES
    kv_type_id = 2 if kv_q8 else 1
    with open(os.path.join(args.out_dir, "kv_table.bin"), "wb") as f:
        for idx in range(kv_blocks):
            L = idx // (N_KV * bph)
            kvh = (idx // bph) % N_KV
            blk = idx % bph
            f.write(struct.pack("<8I", L, kvh, blk * 16, 0, kv_type_id, kv_type_id,
                                lay["kv_k_off"] + idx * kv_bb, lay["kv_v_off"] + idx * kv_bb))
    trig = []
    for pos in range(seq_max):
        for cs in range(2):
            for i in range(64):
                freq = 1000000.0 ** (-i / 64.0)
                ang = pos * freq
                v = math.cos(ang) if cs == 0 else math.sin(ang)
                trig.append(struct.unpack("<f", struct.pack("<f", v))[0])
    with open(os.path.join(args.out_dir, "trig.bin"), "wb") as f:
        f.write(struct.pack("<" + "f" * len(trig), *trig))
    with open(os.path.join(args.out_dir, "header.bin"), "wb") as f:
        f.write(pack_header(scalars, desc_rows, bases, norm_off, 0, ids_hdr))
    with open(os.path.join(args.out_dir, "arena_table.bin"), "wb") as f:
        for a in arenas:
            f.write(struct.pack("<IIQQ", a["id"], _kinds[a["id"]], 0, a["size"]))
        f.write(struct.pack("<IIQQ", len(arenas), 2, 0, lay["s_total"]))
    with open(os.path.join(args.out_dir, "moe_table.bin"), "wb") as f:
        f.write(moe_bytes)
    with open(os.path.join(args.out_dir, "arena_fill.tsv"), "w") as f:
        for (aid, doff, soff, ln, kind, name) in fill:
            f.write(f"#FILL\tarena_id={aid}\tdst_off={doff}\tsrc_off={soff}\tlen={ln}\tkind={kind}\tname={name}\n")
    lines = []
    lines.append("\t".join(["#SC3SESSPLAN", f"manifest2={args.manifest2}",
                            f"pack_bytes={pack_bytes}", f"ma_pack_bytes={pack_bytes}",
                            f"w_bytes={arenas[0]['size']}", f"s_bytes={lay['s_total']}",
                            f"header_bytes={HEADER_BYTES}"]))
    lines.append("\t".join(["#HEADER"] + [f"{k}={scalars[k]}" for k in SCALAR_FIELDS] +
                            [f"{k}={scalars[k]}" for k in ("ma_n_weight_arenas", "ma_n_arenas_total",
                                                            "ma_arena_table_off", "ma_total_lo",
                                                            "ma_total_hi", "ma_flags",
                                                            "ma_n_s_arenas", "ma_pd_id", "ma_n_pds",
                                                            "moe_tab_off", "moe_n_layers")]))
    lines.append("\t".join(["#S_LAYOUT"] + [f"{k}={bases[k]}" for k in BASE_FIELDS] +
                            [f"s_total={lay['s_total']}"]))
    for i, d in enumerate(probes):
        lines.append("\t".join(["#DESC", f"idx={i}", f"name={d['name']}", f"mode={d['mode']}",
                                f"R={d['R']}", f"K={d['K']}", f"blob_off={d['blob_off']}",
                                f"arena_id={d['arena_id']}", f"extent={d['extent']}"]))
    for a in arenas:
        lines.append("\t".join(["#ARENA", f"arena_id={a['id']}", f"kind={_kinds[a['id']]}",
                                f"size={a['size']}", f"tensor_bytes={a['tensor_bytes']}",
                                f"pad_bytes={a['pad_bytes']}", f"layer_lo={a['layer_lo']}",
                                f"layer_hi={a['layer_hi']}"]))
    lines.append("\t".join(["#ARENA", f"arena_id={len(arenas)}", "kind=2",
                            f"size={lay['s_total']}", "tensor_bytes=0", "pad_bytes=0",
                            "layer_lo=-1", "layer_hi=-1"]))
    for wd, wfnv in zip(witnesses, witness_fnvs):
        lines.append("\t".join(["#SLICE", f"tensor={wd['name']}", f"pack_off={wd['pack_off']}",
                                f"pack_len={wd['extent']}", f"host_pack_cs=0x{wfnv:016x}",
                                f"arena_off={wd['blob_off']}", f"arena_id={wd['arena_id']}"]))
    for L in range(4):
        row = moe_rows[L]
        lines.append("\t".join(["#MOE", f"layer={L}", f"router_desc={row[0]}",
                                f"gate_desc={row[1]}", f"up_desc={row[2]}",
                                f"down_desc={row[3]}", f"shexp_gate_desc={row[4]}",
                                f"shexp_up_desc={row[5]}", f"shexp_down_desc={row[6]}",
                                f"shexp_gate_vec_off={row[7]}", f"stride_gate={row[8]}",
                                f"stride_up={row[9]}", f"stride_down={row[10]}",
                                f"w_scale_bits={row[11]}", f"n_experts={row[12]}",
                                f"topk={row[13]}", f"layout_tag={row[14]}",
                                f"shexp_gate_arena={row[15]}"]))
    with open(os.path.join(args.out_dir, "session_plan.tsv"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"SC3MOEPLAN_OK layers=4 probes={len(probes)} n_weight={len(arenas)} "
          f"total_weight={total_w} mapped_total={total_w + lay['s_total']} "
          f"s_total={lay['s_total']} moe_tab_off={moe_tab_off} vecs_off={vecs_off} "
          f"vecs_end={vecs_end} pack_bytes={pack_bytes} slice_fnv=0x{slice_fnv:016x} witnesses={len(witnesses)} ext_tier={1 if ext_tier else 0} ma_flags={scalars['ma_flags']}")
    for wd, wfnv in zip(witnesses, witness_fnvs):
        print(f"SC3MOEWITNESS tensor={wd['name']} arena={wd['arena_id']} len={wd['extent']} fnv=0x{wfnv:016x}")
    for a in arenas:
        print(f"SC3MOEARENA arena={a['id']} kind={_kinds[a['id']]} size={a['size']} tensor_bytes={a['tensor_bytes']} pad={a['pad_bytes']}")
    return 0


def cmd_shard_plan(args):
    arena_bytes = int(args.arena_bytes)
    if arena_bytes % 128 or arena_bytes < 16 * 1024 * 1024:
        refuse("arena_bytes", f"got={arena_bytes} want 128-multiple >=16MiB")
    if arena_bytes > 512 * 1024 * 1024:
        refuse("arena_bytes", f"got={arena_bytes} want <=536870912 (512MiB hard chunk cap)")
    cen = json.load(open(args.census))
    if cen.get("format") != "sc3-q1b-census/v1":
        refuse("census_format", cen.get("format"))
    def _layer_rank(name):
        m = re.match(r"^blk\.(\d+)\.", name)
        if m:
            return int(m.group(1))
        if name.startswith("output"):
            return 9999
        if "nextn" in name:
            return 9998
        return 5000

    ordered = [t for t in cen["tensors"] if t["mode"] is not None]
    excluded = len(cen["tensors"]) - len(ordered)
    ordered.sort(key=lambda t: _layer_rank(t["name"]))  # stable: strict layer order
    chunks = []
    cur = 0
    cur_tensors = 0
    first = None
    last = None
    tot_pad = 0
    for i, t in enumerate(ordered):
        ext = int(t["pack_bytes"])
        if ext > arena_bytes:
            refuse(f"desc{i}_extent", f"name={t['name']} extent={ext} > arena_bytes={arena_bytes} (no-straddle)")
        if cur + ext > arena_bytes:
            chunks.append((first, last, cur_tensors, cur))
            tot_pad += arena_bytes - cur
            cur = 0
            cur_tensors = 0
            first = None
        if first is None:
            first = t["name"]
        last = t["name"]
        cur += ext
        cur_tensors += 1
    if cur_tensors:
        chunks.append((first, last, cur_tensors, cur))
    mapped = sum(c[3] for c in chunks) + tot_pad
    # last partial chunk is sized to used_end (align128), full chunks arena_bytes
    mapped_sizes = [arena_bytes] * (len(chunks) - 1) + [align128(chunks[-1][3])] if chunks else []
    mapped = sum(mapped_sizes)
    ext_cap = (14 * (1 << 30) // arena_bytes) * arena_bytes
    normal_pds = -(-mapped // NORMAL_WINDOW_BYTES) if mapped else 0
    ext_pds = -(-mapped // ext_cap) if mapped else 0
    tot_tb = sum(int(t["pack_bytes"]) for t in ordered)
    print(f"SC3SHARDPLAN_OK tensors={len(ordered)} excluded_no_mode={excluded} tensor_bytes={tot_tb} "
          f"chunks={len(chunks)} mapped={mapped} pads_total={tot_pad}")
    for ci, (f0, l0, nt, used) in enumerate(chunks):
        sz = mapped_sizes[ci]
        print(f"SC3SHARDCHUNK chunk={ci} tensors={nt} used={used} size={sz} pad={sz - used} first={f0} last={l0}")
    print(f"SC3SHARDPD normal_window={NORMAL_WINDOW_BYTES} normal_pds={normal_pds} "
          f"ext_cap={ext_cap} ext_pds={ext_pds} (arithmetic estimate only)")
    return 0


def cmd_plan(args):
    if os.path.exists(args.out_dir):
        refuse("out_dir", f"preexisting path={args.out_dir}")
    cache_mode = args.cache_mode
    trig_theta = args.trig_theta
    ladder_ids = []
    if cache_mode == 1:
        if not args.rowcache_ids:
            refuse("cache_mode", "got=1 want=--rowcache-ids prefix (sentinel-only refused)")
        if not args.gguf:
            refuse("gguf", "got=missing want=--gguf for cache_mode 1")
        if not args.expect_gguf_sha256:
            refuse("gguf_sha256", "got=missing want=--expect-gguf-sha256 for cache_mode 1")
        try:
            ladder_ids = [int(x.strip(), 0) for x in args.rowcache_ids.split(",") if x.strip() != ""]
        except ValueError:
            refuse("rowcache_ids_hdr", f"got={args.rowcache_ids} want=decimal csv")
        if not (1 <= len(ladder_ids) <= SEQ_MAX):
            refuse("rowcache_ids_hdr", f"len={len(ladder_ids)} want=1..{SEQ_MAX}")
        for v in ladder_ids:
            if v >= VOCAB or v == 0xFFFFFFFF:
                refuse("rowcache_ids_hdr", f"id={v} want < {VOCAB}")
    else:
        if args.rowcache_ids or args.gguf or args.expect_gguf_sha256:
            refuse("rowcache_ids", "mode-1 inputs refused in cache_mode 0")
        if trig_theta != 1000000.0:
            refuse("trig_theta", f"got={trig_theta} want=1000000.0 in cache_mode 0")
    man_sha = sha256_file(args.manifest)
    man, _ = load_manifest(args.manifest, args.expect_manifest_sha256 or EXPECT_MANIFEST_SHA256)
    # blobs pin
    bsize = os.path.getsize(args.blobs)
    if bsize != EXPECT_BLOBS_BYTES:
        refuse("blobs_size", f"got={bsize} want={EXPECT_BLOBS_BYTES}")
    bsha = sha256_file(args.blobs)
    if bsha != (args.expect_blobs_sha256 or EXPECT_BLOBS_SHA256):
        refuse("blobs_sha256", f"got={bsha} want={args.expect_blobs_sha256 or EXPECT_BLOBS_SHA256}")
    p1_sha = sha256_file(args.p1plan)
    if p1_sha != (args.expect_p1plan_sha256 or EXPECT_P1PLAN_SHA256):
        refuse("p1plan_sha256", f"got={p1_sha} want={args.expect_p1plan_sha256 or EXPECT_P1PLAN_SHA256}")
    # P1 plan witness row
    p1row = None
    for line in open(args.p1plan):
        if line.startswith("#"):
            continue
        f = line.rstrip("\n").split("\t")
        if len(f) == 8 and f[1] == "blk.0.attn_q.weight":
            p1row = f
    if p1row is None:
        refuse("p1plan_witness_row", "blk.0.attn_q.weight missing")
    by_name = {t["name"]: t for t in man["tensors"]}
    wt = by_name["blk.0.attn_q.weight"]
    if (int(p1row[3]), int(p1row[4]), int(p1row[6])) != (wt["pack_offset"], wt["pack_nbytes"], wt["off_in_arena_1gib"]):
        refuse("p1plan_witness_offset", f"row={p1row} manifest={wt['pack_offset']},{wt['pack_nbytes']},{wt['off_in_arena_1gib']}")
    p1_cs = int(p1row[7], 16)
    with open(args.blobs, "rb") as f:
        f.seek(wt["pack_offset"])
        slice_bytes = f.read(wt["pack_nbytes"])
    slice_fnv = word_fnv(slice_bytes)
    if slice_fnv != p1_cs:
        refuse("witness_slice_fnv", f"got=0x{slice_fnv:016x} want=0x{p1_cs:016x}")

    def witness(path, want_sha, field):
        sha = sha256_file(path)
        if sha != want_sha:
            refuse(field, f"path={path} got={sha} want={want_sha}")
        return sha

    w_act = witness(os.path.join(args.s0_refs, "A1.actf32.bin"), EXPECT_A1_ACTF32_SHA256, "A1_actf32_sha256")
    w_staged = witness(os.path.join(args.s0_refs, "A1.staged.bin"), EXPECT_A1_STAGED_SHA256, "A1_staged_sha256")
    w_refg = witness(os.path.join(args.s0_refs, "A1.refg.bin"), EXPECT_A1_REFG_SHA256, "A1_refg_sha256")
    w_out = witness(os.path.join(args.s0_dumps, "A1.out.bin"), EXPECT_A1_OUT_SHA256, "A1_out_sha256")
    act = struct.unpack("<2048f", open(os.path.join(args.s0_refs, "A1.actf32.bin"), "rb").read(8192))
    amax = max(abs(v) for v in act)
    if not (amax > 0 and all(math.isfinite(v) for v in act)):
        refuse("A1_act_pattern", f"amax={amax}")

    actb = bool(getattr(args, "actb", False))
    seq_max = int(getattr(args, "seq_max", 32))
    kv_q8 = bool(getattr(args, "kv_q8", False))
    multi_arena = bool(getattr(args, "multi_arena", False))
    split_s = bool(getattr(args, "split_s", False))
    arena_bytes = int(getattr(args, "arena_bytes", MA_ARENA_BYTES_DEFAULT))
    if split_s and not multi_arena:
        refuse("s_split", "want --multi-arena with --split-s")
    if multi_arena:
        s_tot32 = s_layout(actb, seq_max, kv_q8=kv_q8)["s_total"]
        if s_tot32 >= 2 * 1024 * 1024 * 1024 and not split_s:
            refuse("s_size", f"S arena total={s_tot32} >= 2147483648 (seq{seq_max} Q8/Qwen3; 32K unsupported until S-split)")
        parent = os.path.dirname(os.path.abspath(args.out_dir)) or "."
        free_b = shutil.disk_usage(parent).free
        if free_b < DISK_FLOOR_BYTES + 64 * 1024 * 1024:
            refuse("disk_floor", f"free={free_b} want>={DISK_FLOOR_BYTES + 64 * 1024 * 1024}")
    kv_bb = KV_BLOCK_BYTES_Q8 if kv_q8 else KV_BLOCK_BYTES
    kv_type_id = 2 if kv_q8 else 1
    bph = seq_max // 16
    kv_blocks = NL * N_KV * bph
    kv_plane_bytes = kv_blocks * kv_bb
    kv_total_bytes = 2 * kv_plane_bytes
    lay = s_layout(actb, seq_max, kv_q8=kv_q8)
    descs = build_descriptors(man)
    if actb:
        for d in descs:
            d["mode"] = ACTB_MAP[d["mode"]]
    norms = build_norms(man)
    ma_arenas = None
    ma_fill = []
    ma_dict = None
    ma_s_sizes = None
    if multi_arena:
        descs, norms, ma_arenas, ma_fill = ma_assign_arenas(descs, norms, arena_bytes)
        ma_dict = {"arena0_size": ma_arenas[0]["size"],
                   "n_weight_arenas": len(ma_arenas),
                   "total_weight_bytes": sum(a["size"] for a in ma_arenas)}
        if split_s:
            ma_s_sizes = _s_split_sizes(actb, seq_max, kv_q8)
            ma_dict["n_s_arenas"] = len(ma_s_sizes)
            ma_dict["pd_id"] = 0
            ma_dict["n_pds"] = 1
    scalars, bases, norm_off, out_norm = canonical_header(
        descs, norms, actb=actb, seq_max=seq_max, kv_q8=kv_q8, ma=ma_dict)
    desc_rows = [{"mode": d["mode"], "R": d["R"], "K": d["K"], "blob_off": d["blob_off"],
                  "arena_id": d["arena_id"]} for d in descs]
    ids_hdr = [0xFFFFFFFF] * ROWCACHE_SLOTS
    rowcache_bytes = None
    slot_shas = []
    if cache_mode == 1:
        scalars["cache_mode"] = 1
        ids_hdr = list(ladder_ids) + [0xFFFFFFFF] * (ROWCACHE_SLOTS - len(ladder_ids))
        rowcache_bytes, slot_shas = produce_and_check_rowcache(
            args.blobs, args.gguf, args.expect_gguf_sha256, man, ladder_ids)
    want_need = 2887680 if actb else 2863104
    if scalars["vtcm_need_host"] != want_need:
        refuse("vtcm_need_host", scalars["vtcm_need_host"])
    # canonical validation before mutations
    ma_tail = None
    if multi_arena:
        ma_tail = [scalars[k] for k in ("ma_n_weight_arenas", "ma_n_arenas_total",
                                        "ma_arena_table_off", "ma_total_lo",
                                        "ma_total_hi", "ma_flags")]
        if split_s:
            ma_tail.append(scalars["ma_n_s_arenas"])
    validate_header(scalars, desc_rows, bases, norm_off, out_norm, ids_hdr, man,
                    actb=actb, seq_max=seq_max, kv_q8=kv_q8,
                    ma_arenas=[a["size"] for a in ma_arenas] if multi_arena else None,
                    ma_tail=ma_tail, ma_s_sizes=ma_s_sizes if multi_arena else None,
                    ma_kinds=([0] * len(ma_arenas) + [2] * len(ma_s_sizes)) if (multi_arena and ma_s_sizes is not None) else None)
    applied = apply_mutations(args.mutate or [], scalars, bases, desc_rows)

    os.makedirs(args.out_dir)
    # kv_table.bin
    kv_rows = []
    for idx in range(kv_blocks):
        L = idx // (N_KV * bph)
        kv = (idx // bph) % N_KV
        blk = idx % bph
        kv_rows.append((L, kv, blk * 16, 0, kv_type_id, kv_type_id,
                        lay["kv_k_off"] + idx * kv_bb,
                        lay["kv_v_off"] + idx * kv_bb))
    with open(os.path.join(args.out_dir, "kv_table.bin"), "wb") as f:
        for r in kv_rows:
            f.write(struct.pack("<8I", *r))
    # trig.bin [pos][2][64]
    trig = []
    for pos in range(seq_max):
        for cs in range(2):
            for i in range(64):
                freq = trig_theta ** (-i / 64.0)
                ang = pos * freq
                v = math.cos(ang) if cs == 0 else math.sin(ang)
                trig.append(struct.unpack("<f", struct.pack("<f", v))[0])
    with open(os.path.join(args.out_dir, "trig.bin"), "wb") as f:
        f.write(struct.pack("<" + "f" * len(trig), *trig))
    trig_sha = sha256_file(os.path.join(args.out_dir, "trig.bin"))
    if cache_mode == 1:
        with open(os.path.join(args.out_dir, "rowcache.bin"), "wb") as f:
            f.write(rowcache_bytes)
    # header.bin
    data = pack_header(scalars, desc_rows, bases, norm_off, out_norm, ids_hdr)
    with open(os.path.join(args.out_dir, "header.bin"), "wb") as f:
        f.write(data)
    if multi_arena:
        with open(os.path.join(args.out_dir, "arena_table.bin"), "wb") as f:
            for a in ma_arenas:
                f.write(struct.pack("<IIQQ", a["id"], 0, 0, a["size"]))
            if ma_s_sizes is not None:
                for sj, ssz in enumerate(ma_s_sizes):
                    f.write(struct.pack("<IIQQ", len(ma_arenas) + sj, 2, 0, ssz))
            else:
                f.write(struct.pack("<IIQQ", len(ma_arenas), 2, 0, lay["s_total"]))
        with open(os.path.join(args.out_dir, "arena_fill.tsv"), "w") as f:
            for (aid, doff, soff, ln, kind, name) in ma_fill:
                f.write(f"#FILL\tarena_id={aid}\tdst_off={doff}\tsrc_off={soff}\tlen={ln}\tkind={kind}\tname={name}\n")
    # session_plan.tsv
    lines = []
    lines.append("\t".join(["#SC3SESSPLAN", f"manifest_sha256={man_sha}", f"blobs_sha256={bsha}",
                            f"blobs_bytes={EXPECT_BLOBS_BYTES}", f"w_bytes={EXPECT_W_BYTES}",
                            f"s_bytes={lay['s_total']}", f"header_bytes={HEADER_BYTES}",
                            f"kv_planes_bytes={kv_total_bytes}", f"p1plan_sha256={p1_sha}"]))
    hdr_toks = [f"{k}={scalars[k]}" for k in SCALAR_FIELDS]
    if multi_arena:
        hdr_toks += [f"{k}={scalars[k]}" for k in (
            "ma_n_weight_arenas", "ma_n_arenas_total", "ma_arena_table_off",
            "ma_total_lo", "ma_total_hi", "ma_flags")]
        if "ma_n_s_arenas" in scalars:
            hdr_toks += [f"ma_n_s_arenas={scalars['ma_n_s_arenas']}",
                         f"ma_pd_id={scalars.get('ma_pd_id', 0)}",
                         f"ma_n_pds={scalars.get('ma_n_pds', 0)}"]
    lines.append("\t".join(["#HEADER"] + hdr_toks))
    lines.append("\t".join(["#S_LAYOUT"] + [f"{k}={bases[k]}" for k in BASE_FIELDS] +
                            [f"s_total={lay['s_total']}", f"kv_table_bytes={kv_blocks * 32}",
                             f"kv_plane_bytes={kv_plane_bytes}", f"kv_total_bytes={kv_total_bytes}",
                             f"stage_bytes={NL * STAGE_LAYER_BYTES}"]))
    for d in descs:
        cur = desc_rows[d["idx"]]
        lines.append("\t".join(["#DESC", f"idx={d['idx']}", f"name={d['name']}", f"mode={cur['mode']}",
                                f"R={cur['R']}", f"K={cur['K']}", f"blob_off={cur['blob_off']}",
                                f"arena_id={cur['arena_id']}", f"extent={d['extent']}"]))
    for j, (kind, L, off, ln, name) in enumerate(norms):
        lines.append("\t".join(["#NORM", f"idx={j}", f"name={name}", f"kind={kind}", f"layer={L}",
                                f"off={off}", f"len={ln}"]))
    if multi_arena:
        for a in ma_arenas:
            lines.append("\t".join(["#ARENA", f"arena_id={a['id']}", "kind=0",
                                    f"size={a['size']}", f"tensor_bytes={a['tensor_bytes']}",
                                    f"pad_bytes={a['pad_bytes']}", f"layer_lo={a['layer_lo']}",
                                    f"layer_hi={a['layer_hi']}"]))
        if ma_s_sizes is not None:
            for sj, ssz in enumerate(ma_s_sizes):
                lines.append("\t".join(["#ARENA", f"arena_id={len(ma_arenas) + sj}", "kind=2",
                                        f"size={ssz}", "tensor_bytes=0", "pad_bytes=0",
                                        "layer_lo=-1", "layer_hi=-1"]))
        else:
            lines.append("\t".join(["#ARENA", f"arena_id={len(ma_arenas)}", "kind=2",
                                    f"size={lay['s_total']}", "tensor_bytes=0", "pad_bytes=0",
                                    "layer_lo=-1", "layer_hi=-1"]))
    for idx, r in enumerate(kv_rows):
        lines.append("\t".join(["#KVBLOCK", f"idx={idx}", f"layer={r[0]}", f"kv={r[1]}", f"pos_lo={r[2]}",
                                f"k_off={r[6]}", f"v_off={r[7]}"]))
    if cache_mode == 1:
        for slot, tid in enumerate(ladder_ids):
            lines.append("\t".join(["#ROWCACHE", f"slot={slot}", f"id={tid}", f"sha256={slot_shas[slot]}"]))
        lines.append("\t".join(["#TRIGTHETA", f"theta={trig_theta!r}", f"trig_sha256={trig_sha}",
                                f"theta_bits={THETA_BITS}"]))
    slice_off = desc_rows[0]["blob_off"] if multi_arena else wt["off_in_arena_1gib"]
    slice_row = ["#SLICE", "tensor=blk.0.attn_q.weight", f"pack_off={wt['pack_offset']}",
                 f"pack_len={wt['pack_nbytes']}", f"host_pack_cs=0x{p1_cs:016x}",
                 f"arena_off={slice_off}"]
    if multi_arena:
        slice_row.append(f"arena_id={desc_rows[0]['arena_id']}")
    lines.append("\t".join(slice_row))
    for fn, sha in (("A1.actf32.bin", w_act), ("A1.staged.bin", w_staged),
                    ("A1.refg.bin", w_refg), ("A1.out.bin", w_out)):
        lines.append("\t".join(["#WITNESS", f"file={fn}", f"sha256={sha}"]))
    for key, old, new in applied:
        lines.append("\t".join(["#MUTATION", f"key={key}", f"old={old}", f"new={new}"]))
    with open(os.path.join(args.out_dir, "session_plan.tsv"), "w") as f:
        f.write("\n".join(lines) + "\n")
    mut_txt = ",".join(f"{k}:{o}->{n}" for (k, o, n) in applied) or "none"
    modes_txt = "734:193,735:3,736:1" if actb else "628:193,731:3,670:1"
    print(f"SC3SESSPLAN_OK descs=197 modes={modes_txt} norms=113 kv_blocks={kv_blocks} "
          f"kv_planes_bytes={kv_total_bytes} s_bytes={lay['s_total']} w_bytes={EXPECT_W_BYTES} "
          f"header_bytes={HEADER_BYTES} vtcm_need_host={scalars['vtcm_need_host']} "
          f"A1_amax={amax} slice_fnv=0x{slice_fnv:016x} mutations={mut_txt}")
    return 0


def cmd_check_header(args):
    data = open(args.header, "rb").read()
    scalars, desc_rows, bases, norm_off, out_norm, ids_hdr, _res = unpack_header(data)
    man = None
    if args.manifest:
        man, _ = load_manifest(args.manifest, EXPECT_MANIFEST_SHA256)
    ma_arenas = None
    ma_tail = None
    ma_s_sizes = None
    ma_kinds = None
    if getattr(args, "multi_arena", False):
        tabpath = os.path.join(os.path.dirname(os.path.abspath(args.header)), "arena_table.bin")
        if not os.path.exists(tabpath):
            refuse("arena_table", f"missing {tabpath}")
        raw = open(tabpath, "rb").read()
        if len(raw) % 24:
            refuse("arena_table_size", f"len={len(raw)}")
        entries = [struct.unpack_from("<IIQQ", raw, o) for o in range(0, len(raw), 24)]
        _ns = _res[6] or 1
        ma_arenas = [e[3] for e in entries[:-_ns]]
        ma_s_sizes = [e[3] for e in entries[-_ns:]]
        ma_kinds = [e[1] for e in entries]
        ma_tail = _res
    moe_bytes = None
    if getattr(args, "multi_arena", False) and (_res[5] & 16):
        mpath = os.path.join(os.path.dirname(os.path.abspath(args.header)), "moe_table.bin")
        if not os.path.exists(mpath):
            refuse("moe_table", f"missing {mpath}")
        moe_bytes = open(mpath, "rb").read()
    validate_header(scalars, desc_rows, bases, norm_off, out_norm, ids_hdr, man,
                    actb=bool(getattr(args, "actb", False)),
                    seq_max=int(getattr(args, "seq_max", 32)),
                    kv_q8=bool(getattr(args, "kv_q8", False)),
                    ma_arenas=ma_arenas, ma_tail=ma_tail,
                    ma_s_sizes=ma_s_sizes, ma_kinds=ma_kinds,
                    moe_bytes=moe_bytes)
    print("SC3SESSCHECKHDR_OK header_bytes=" + str(HEADER_BYTES))
    return 0


def cmd_ext_plan(args):
    """Q1-4 per-PD ext-VA probe plan (direct GGUF->arena fill rows)."""
    if os.path.exists(args.out_dir):
        refuse("out_dir", f"preexisting path={args.out_dir}")
    _parent = os.path.dirname(os.path.abspath(args.out_dir)) or "."
    _free_b = shutil.disk_usage(_parent).free
    _ovr = os.environ.get("SC3_DISK_FREE_OVERRIDE_BYTES")
    if _ovr is not None:
        _free_b = int(_ovr)
    if _free_b < DISK_FLOOR_BYTES + 64 * 1024 * 1024:
        refuse("disk_floor", f"free={_free_b} want>={DISK_FLOOR_BYTES + 64 * 1024 * 1024}")
    arena_bytes = int(args.arena_bytes)
    if arena_bytes % 128 or arena_bytes < 16 * 1024 * 1024:
        refuse("arena_bytes", f"got={arena_bytes} want 128-multiple >=16MiB")
    if arena_bytes % (2 * 1024 * 1024) != 0:
        refuse("arena_bytes", f"got={arena_bytes} want 2MiB-multiple (ext map alignment; r2 fix3)")
    if arena_bytes > 512 * 1024 * 1024:
        refuse("arena_bytes", f"got={arena_bytes} want <=536870912 (512MiB hard chunk cap)")
    pd_id = int(args.pd_id)
    n_pds = int(getattr(args, "n_pds", 2))
    if n_pds != 2 or pd_id not in (0, 1):
        refuse("pd_id", f"got pd_id={pd_id} n_pds={n_pds} want 0|1 of 2")
    actb = bool(getattr(args, "actb", False))
    seq_max = int(getattr(args, "seq_max", 1024))
    if seq_max != 1024:
        refuse("seq_max", f"got={seq_max} want=1024 (PD probe sessions use canonical seq1024 S)")
    kv_q8 = bool(getattr(args, "kv_q8", False))
    vocab = int(getattr(args, "vocab", 248320))
    if vocab not in (151936, 248320):
        refuse("vocab", f"got={vocab} want 151936 or 248320 (probe-S)")
    cen = json.load(open(args.census))
    if cen.get("format") != "sc3-q1b-census/v1":
        refuse("census_format", cen.get("format"))

    def _layer_rank(name):
        m = re.match(r"^blk\.(\d+)\.", name)
        if m:
            return int(m.group(1))
        if name.startswith("output"):
            return 9999
        if "nextn" in name:
            return 9998
        return 5000

    ordered = [t for t in cen["tensors"] if t["mode"] is not None]
    ordered.sort(key=lambda t: _layer_rank(t["name"]))
    mine = [t for t in ordered if (0 if _layer_rank(t["name"]) < 20 else 1) == pd_id]
    descs_in = []
    cum = EXPECT_HDR_RESERVE
    t_by_name = {}
    for t in mine:
        t_by_name[t["name"]] = t
        ext = int(t["pack_bytes"])
        descs_in.append({"idx": _layer_rank(t["name"]) * 7, "name": t["name"],
                         "mode": 0 if t["mode"] == "RAW_1D" else int(t["mode"]),
                         "R": int(t["slice_R"]), "K": int(t["slice_K"]),
                         "blob_off": cum, "arena_id": 0, "extent": ext})
        cum += ext
    descs2, _nm, arenas, fill = ma_assign_arenas(descs_in, [], arena_bytes, max_arenas=32, last_align=2 * 1024 * 1024)
    by_name = {d["name"]: d for d in descs2}

    def whole_desc(tname):
        d = by_name[tname]
        t = t_by_name[tname]
        return {"name": tname, "mode": 0 if t["mode"] == "RAW_1D" else int(t["mode"]),
                "R": int(t["R"]), "K": int(t["K"]),
                "blob_off": d["blob_off"], "arena_id": d["arena_id"],
                "extent": int(t["pack_bytes"])}

    def slice_desc(tname, e):
        d = by_name[tname]
        t = t_by_name[tname]
        stride = int(t["expert_stride_bytes"])
        return {"name": f"{tname}#e={e}", "mode": int(t["mode"]),
                "R": int(t["slice_R"]), "K": int(t["slice_K"]),
                "blob_off": d["blob_off"] + e * stride, "arena_id": d["arena_id"],
                "extent": extent_of(int(t["mode"]), int(t["slice_R"]), int(t["slice_K"]))}

    probes = []
    covered = set()
    for spec in (getattr(args, "probe_desc", None) or []):
        if spec.startswith("whole:"):
            nm = spec[len("whole:"):]
            if nm not in by_name:
                refuse("probe_desc_tensor", nm)
            pd_ = whole_desc(nm)
        elif spec.startswith("slice:"):
            nm, _, es = spec[len("slice:"):].rpartition(":")
            if nm not in by_name:
                refuse("probe_desc_tensor", nm)
            try:
                ee = int(es)
            except ValueError:
                refuse("probe_desc_spec", spec)
            if ee < 0 or ee >= int(t_by_name[nm].get("n_slices", 1)):
                refuse("probe_desc_expert", f"{nm} e={ee} out of range")
            pd_ = slice_desc(nm, ee)
        else:
            refuse("probe_desc_spec", spec)
        probes.append(pd_)
        covered.add(pd_["arena_id"])
    for d in descs2:
        if d["arena_id"] in covered:
            continue
        t = t_by_name[d["name"]]
        if t["mode"] == "RAW_1D" or int(t["mode"]) not in PROBE_S_MODES:
            continue
        cand = slice_desc(d["name"], 0) if int(t.get("n_slices", 1)) > 1 else whole_desc(d["name"])
        probes.append(cand)
        covered.add(d["arena_id"])
    if len(probes) > 196:
        refuse("probe_count", f"got={len(probes)} want<=196")
    lay = probe_s_layout(actb, seq_max, kv_q8, vocab, probes)
    total_w = sum(a["size"] for a in arenas)
    mapped_pd = total_w + lay["s_total"]
    if mapped_pd > 14 * 1024 * 1024 * 1024:
        refuse("pd_budget", f"mapped={mapped_pd} want<=15032385536 (14.0 GiB per-PD budget)")
    kv_blocks = NL * N_KV * (seq_max // 16)
    scalars = {
        "magic": 0x53433341, "version": 2, "nth": NTH,
        "w_size": arenas[0]["size"], "s_size": lay["s_total"],
        "header_bytes": HEADER_BYTES, "n_layer": NL, "n_desc": len(probes),
        "d_model": D_MODEL, "n_head": N_HEAD, "n_kv_head": N_KV,
        "head_dim": HD, "ffn_dim": FFN, "vocab": vocab, "seq_max": seq_max,
        "eps_bits": EPS_BITS, "theta_bits": THETA_BITS, "kv_blocks": kv_blocks,
        "kv_layout": 0, "kv_type": 2 if kv_q8 else 1, "cache_mode": 0,
        "vtcm_need_force": 0,
        "vtcm_need_host": max((gemv_need(d["mode"], d["R"], d["K"]) if d["mode"] in TILE_BYTES else 0) for d in probes),
        "reserved0": 0,
        "ma_n_weight_arenas": len(arenas), "ma_n_arenas_total": len(arenas) + 1,
        "ma_arena_table_off": HEADER_BYTES,
        "ma_total_lo": total_w & 0xFFFFFFFF, "ma_total_hi": (total_w >> 32) & 0xFFFFFFFF,
        "ma_flags": 15,
        "ma_n_s_arenas": 1, "ma_pd_id": pd_id, "ma_n_pds": n_pds,
    }
    bases = {k: lay[k] for k in BASE_FIELDS}
    desc_rows = [{"mode": d["mode"], "R": d["R"], "K": d["K"],
                  "blob_off": d["blob_off"], "arena_id": d["arena_id"]} for d in probes]
    while len(desc_rows) < NDESC:
        desc_rows.append({"mode": 0, "R": 0, "K": 0, "blob_off": 0, "arena_id": 0})
    norm_off = {k: [0] * NL for k in ("attn_norm", "ffn_norm", "attn_q_norm", "attn_k_norm")}
    ids_hdr = [0xFFFFFFFF] * ROWCACHE_SLOTS
    ma_tail = [scalars[k] for k in ("ma_n_weight_arenas", "ma_n_arenas_total",
                                    "ma_arena_table_off", "ma_total_lo",
                                    "ma_total_hi", "ma_flags", "ma_n_s_arenas")]
    _kinds = [0] + [1] * (len(arenas) - 1) + [2]
    validate_header(scalars, desc_rows, bases, norm_off, 0, ids_hdr, None,
                    actb=actb, seq_max=seq_max, kv_q8=kv_q8,
                    ma_arenas=[a["size"] for a in arenas], ma_tail=ma_tail,
                    ma_s_sizes=[lay["s_total"]], ma_kinds=_kinds)
    os.makedirs(args.out_dir)
    bph = seq_max // 16
    kv_bb = KV_BLOCK_BYTES_Q8 if kv_q8 else KV_BLOCK_BYTES
    kv_type_id = 2 if kv_q8 else 1
    with open(os.path.join(args.out_dir, "kv_table.bin"), "wb") as f:
        for idx in range(kv_blocks):
            L = idx // (N_KV * bph)
            kvh = (idx // bph) % N_KV
            blk = idx % bph
            f.write(struct.pack("<8I", L, kvh, blk * 16, 0, kv_type_id, kv_type_id,
                                lay["kv_k_off"] + idx * kv_bb, lay["kv_v_off"] + idx * kv_bb))
    trig = []
    for pos in range(seq_max):
        for cs in range(2):
            for i in range(64):
                freq = 1000000.0 ** (-i / 64.0)
                ang = pos * freq
                v = math.cos(ang) if cs == 0 else math.sin(ang)
                trig.append(struct.unpack("<f", struct.pack("<f", v))[0])
    with open(os.path.join(args.out_dir, "trig.bin"), "wb") as f:
        f.write(struct.pack("<" + "f" * len(trig), *trig))
    with open(os.path.join(args.out_dir, "header.bin"), "wb") as f:
        f.write(pack_header(scalars, desc_rows, bases, norm_off, 0, ids_hdr))
    with open(os.path.join(args.out_dir, "arena_table.bin"), "wb") as f:
        for a in arenas:
            f.write(struct.pack("<IIQQ", a["id"], _kinds[a["id"]], 0, a["size"]))
        f.write(struct.pack("<IIQQ", len(arenas), 2, 0, lay["s_total"]))
    with open(os.path.join(args.out_dir, "arena_fill.tsv"), "w") as f:
        for (aid, doff, soff, ln, kind, name) in fill:
            t = t_by_name[name]
            mode_s = "RAW_1D" if t["mode"] == "RAW_1D" else str(int(t["mode"]))
            f.write(f"#FILL\tarena_id={aid}\tdst_off={doff}\tsrc_off={soff}\tlen={ln}\tkind={kind}\tname={name}"
                    f"\tshard_id={t['shard_index']}\tfile_off={t['file_offset']}\tnative_len={t['native_bytes']}"
                    f"\tmode={mode_s}\tR={t['R']}\tK={t['K']}\tslice_r={t['slice_R']}\tslice_k={t['slice_K']}"
                    f"\tn_slices={t.get('n_slices', 1)}\tpad_rows={t.get('pad_rows', 0)}\ttype_id={t['type_id']}\n")
    lines = []
    lines.append("\t".join(["#SC3SESSPLAN", f"census={args.census}",
                            f"ma_pack_bytes=0", f"direct=1", f"pd_id={pd_id}", f"n_pds={n_pds}",
                            f"w_bytes={arenas[0]['size']}", f"s_bytes={lay['s_total']}",
                            f"header_bytes={HEADER_BYTES}"]))
    lines.append("\t".join(["#HEADER"] + [f"{k}={scalars[k]}" for k in SCALAR_FIELDS] +
                            [f"{k}={scalars[k]}" for k in ("ma_n_weight_arenas", "ma_n_arenas_total",
                                                           "ma_arena_table_off", "ma_total_lo",
                                                           "ma_total_hi", "ma_flags",
                                                           "ma_n_s_arenas", "ma_pd_id", "ma_n_pds")]))
    lines.append("\t".join(["#S_LAYOUT"] + [f"{k}={bases[k]}" for k in BASE_FIELDS] +
                            [f"s_total={lay['s_total']}"]))
    for i, d in enumerate(probes):
        lines.append("\t".join(["#DESC", f"idx={i}", f"name={d['name']}", f"mode={d['mode']}",
                                f"R={d['R']}", f"K={d['K']}", f"blob_off={d['blob_off']}",
                                f"arena_id={d['arena_id']}", f"extent={d['extent']}"]))
    for a in arenas:
        lines.append("\t".join(["#ARENA", f"arena_id={a['id']}", f"kind={_kinds[a['id']]}",
                                f"size={a['size']}", f"tensor_bytes={a['tensor_bytes']}",
                                f"pad_bytes={a['pad_bytes']}", f"layer_lo={a['layer_lo']}",
                                f"layer_hi={a['layer_hi']}"]))
    lines.append("\t".join(["#ARENA", f"arena_id={len(arenas)}", "kind=2",
                            f"size={lay['s_total']}", "tensor_bytes=0", "pad_bytes=0",
                            "layer_lo=-1", "layer_hi=-1"]))
    lines.append("\t".join(["#EXTPD", f"pd_id={pd_id}", f"n_pds={n_pds}",
                            f"mapped={mapped_pd}", f"tensors={len(mine)}"]))
    with open(os.path.join(args.out_dir, "session_plan.tsv"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"SC3EXTPLAN_OK pd={pd_id} tensors={len(mine)} probes={len(probes)} "
          f"n_weight={len(arenas)} total_weight={total_w} mapped_pd={mapped_pd} "
          f"s_total={lay['s_total']} mapped_total={mapped_pd}")
    for a in arenas:
        print(f"SC3EXARENA arena={a['id']} kind={_kinds[a['id']]} size={a['size']} "
              f"tensor_bytes={a['tensor_bytes']} pad={a['pad_bytes']}")
    return 0


def cmd_slice_fnv(args):
    with open(args.file, "rb") as f:
        f.seek(args.off)
        data = f.read(args.len)
    if len(data) != args.len:
        refuse("slice_fnv_len", f"got={len(data)} want={args.len}")
    got = word_fnv(data)
    want = int(args.expect, 0)
    print(f"SC3SESSSLICE off={args.off} len={args.len} fnv=0x{got:016x} expect=0x{want:016x} match={int(got == want)}")
    if got != want:
        refuse("slice_fnv", f"got=0x{got:016x} want=0x{want:016x}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--manifest", required=True)
    p.add_argument("--blobs", required=True)
    p.add_argument("--p1plan", required=True)
    p.add_argument("--s0-refs", required=True)
    p.add_argument("--s0-dumps", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--mutate", action="append", default=[])
    p.add_argument("--expect-manifest-sha256", default=None)
    p.add_argument("--expect-blobs-sha256", default=None)
    p.add_argument("--expect-p1plan-sha256", default=None)
    p.add_argument("--cache-mode", type=int, choices=[0, 1], default=0)
    p.add_argument("--rowcache-ids", default=None)
    p.add_argument("--gguf", default=None)
    p.add_argument("--expect-gguf-sha256", default=None)
    p.add_argument("--trig-theta", type=float, default=1000000.0)
    p.add_argument("--actb", action="store_true", default=False)
    p.add_argument("--seq-max", type=int, choices=[32, 512, 1024, 32768], default=32)
    p.add_argument("--kv-q8", action="store_true", default=False)
    p.add_argument("--multi-arena", action="store_true", default=False)
    p.add_argument("--split-s", action="store_true", default=False)
    p.add_argument("--arena-bytes", type=int, default=MA_ARENA_BYTES_DEFAULT)
    p.set_defaults(fn=cmd_plan)
    c = sub.add_parser("check-header")
    c.add_argument("--header", required=True)
    c.add_argument("--manifest", default=None)
    c.add_argument("--actb", action="store_true", default=False)
    c.add_argument("--seq-max", type=int, choices=[32, 512, 1024, 32768], default=32)
    c.add_argument("--kv-q8", action="store_true", default=False)
    c.add_argument("--multi-arena", action="store_true", default=False)
    c.set_defaults(fn=cmd_check_header)
    pp = sub.add_parser("probe-plan")
    pp.add_argument("--manifest2", required=True)
    pp.add_argument("--pack", required=True)
    pp.add_argument("--out-dir", required=True)
    pp.add_argument("--arena-bytes", type=int, default=MA_ARENA_BYTES_DEFAULT)
    pp.add_argument("--actb", action="store_true", default=False)
    pp.add_argument("--seq-max", type=int, choices=[32, 512, 1024], default=1024)
    pp.add_argument("--kv-q8", action="store_true", default=False)
    pp.add_argument("--probe-s", action="store_true", default=False)
    pp.add_argument("--vocab", type=int, default=151936)
    pp.add_argument("--probe-desc", action="append", default=[])
    pp.set_defaults(fn=cmd_probe_plan)
    mp = sub.add_parser("probe-moe-plan")
    mp.add_argument("--manifest2", required=True)
    mp.add_argument("--pack", required=True)
    mp.add_argument("--out-dir", required=True)
    mp.add_argument("--arena-bytes", type=int, default=MA_ARENA_BYTES_DEFAULT)
    mp.add_argument("--actb", action="store_true", default=False)
    mp.add_argument("--seq-max", type=int, choices=[32, 512, 1024], default=1024)
    mp.add_argument("--kv-q8", action="store_true", default=False)
    mp.add_argument("--vocab", type=int, default=248320)
    mp.add_argument("--ext-tier", action="store_true", default=False)
    mp.set_defaults(fn=cmd_probe_moe_plan)
    sp = sub.add_parser("shard-plan")
    sp.add_argument("--census", required=True)
    sp.add_argument("--arena-bytes", type=int, default=MA_ARENA_BYTES_DEFAULT)
    sp.set_defaults(fn=cmd_shard_plan)
    ep = sub.add_parser("ext-plan")
    ep.add_argument("--census", required=True)
    ep.add_argument("--out-dir", required=True)
    ep.add_argument("--pd-id", type=int, required=True)
    ep.add_argument("--n-pds", type=int, default=2)
    ep.add_argument("--arena-bytes", type=int, default=MA_ARENA_BYTES_DEFAULT)
    ep.add_argument("--actb", action="store_true", default=False)
    ep.add_argument("--seq-max", type=int, default=1024)
    ep.add_argument("--kv-q8", action="store_true", default=False)
    ep.add_argument("--vocab", type=int, default=248320)
    ep.add_argument("--probe-desc", action="append", default=[])
    ep.set_defaults(fn=cmd_ext_plan)
    s = sub.add_parser("slice-fnv")
    s.add_argument("--file", required=True)
    s.add_argument("--off", type=int, required=True)
    s.add_argument("--len", type=int, required=True)
    s.add_argument("--expect", required=True)
    s.set_defaults(fn=cmd_slice_fnv)
    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
