#!/usr/bin/env python3
"""S-C3 offline logits replay (Phase 0 + Phase 1 factorial).

Authority: the logits design note sections 2-10 as superseded by
the logits-adjust design note C1-C8. Fixed in advance:
(record not published).

Single-file host tool. Reads only pinned inputs; writes only the phase1
--outdir logits bins (absent-checked, 'xb'). No device/build/session code,
no greedy feed path (teacher ids are constants asserted against the
W12 consumer index and the session header; computed argmax is used only
for readout/control checks and is never fed anywhere).

Subcommands: smoke | unit | pins | phase0 | phase1
Exit codes: 0 pass, 1 gate/control fail, 2 refusal (pin/env), 3 tool fail.
All verdicts are recomputed by the runner from machine lines.
"""

import argparse
import hashlib
import json
import math
import os
import struct
import sys
import time
import traceback

WT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GGUF_PATH = os.path.expanduser("~/models/Qwen/Qwen3-1.7B/Qwen3-1.7B-Q4_0.gguf")
W12_DIR = os.path.join(WT_ROOT, "engine/logs/sc3-w12-reference")
PHASE1_DIR = os.path.join(WT_ROOT, "engine/logs/sc3-repack/phase1/run1")
PLAN_DIR = os.path.join(WT_ROOT, "engine/logs/sc3-repack/2026-12-18-session-s2/plan-s2-a2/plan")
DUMPS_DIR = os.path.join(WT_ROOT, "engine/logs/sc3-repack/2026-12-18-session-s2/s2-ladder-a1/dumps")

TEACHER_IDS = [71337, 374, 3881, 369, 1181, 32976, 8592]
W12_TOKENS = [1181, 32976, 8592, 1947]          # p3..p6
DSP_ARGMAX = [1181, 16807, 4627, 1947]          # p3..p6 (observed DSP)
NL, NDESC = 28, 197
D_MODEL, N_HEAD, N_KV, HD, FFN, VOCAB = 2048, 16, 8, 128, 6144, 151936
KINDS = ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"]
KIND_RK = {
    "attn_q": (2048, 2048), "attn_k": (1024, 2048), "attn_v": (1024, 2048),
    "attn_output": (2048, 2048), "ffn_gate": (6144, 2048), "ffn_up": (6144, 2048),
    "ffn_down": (2048, 6144),
}
STAGE_LAYER_BYTES = 155648
STG = {"xn": 0, "xn2": 8192, "x1": 16384, "x2": 24576, "q": 32768, "k": 40960,
       "v": 45056, "attn": 49152, "gate": 57344, "up": 81920, "swi": 106496,
       "qpre": 131072, "qn": 139264, "kpre": 147456, "kn": 151552}
EPS_F32 = struct.unpack("<f", struct.pack("<I", 0x358637BD))[0]
HDR_RESERVE = 131072

PINS = [
    ("gguf", GGUF_PATH, "c876f159707a4e4f70e045106c69db15bfc935a4981706fd4f65c6e7ea1e81c5", 1056782912),
    ("w12_manifest", os.path.join(W12_DIR, "manifest.json"),
     "8e45bebdbef1927105ff9846b950b3e15d18af2901b085b5355861d441cf386e", None),
    ("w12_index", os.path.join(W12_DIR, "consumer_index.jsonl"),
     "d0f05e7855cdea280d326f370ea7573900deca59438f8fdbe7702df0179a4624", None),
    ("w12_raw_run1", os.path.join(W12_DIR, "captures/run1/raw-fp32-run1.bin"),
     "c8e03164ed06cbda248a5b56e9705b163853d3511c29a79818fbb491dcdfaf14", 622329856),
    ("phase1_manifest", os.path.join(PHASE1_DIR, "manifest.json"),
     "2d67fc181ac44b59dbf987aed987f54b115a700a474e214b955a9410ba308806", None),
    ("phase1_blobs", os.path.join(PHASE1_DIR, "blobs.bin"),
     "122d1c399b32891eacd1d520242e2ec00f32bb9575b68df374761e9d7089baba", 1072795648),
    ("plan_header", os.path.join(PLAN_DIR, "header.bin"),
     "882a617f66cbfc8b397b416cd1df656c32a711f251d02f47e53506b4e9f1f43a", None),
    ("plan_trig", os.path.join(PLAN_DIR, "trig.bin"),
     "71667a6c8af9356b567abefb12b4376a5c2c9ff17c62d0a0599f5331b9b2d205", None),
    ("plan_rowcache", os.path.join(PLAN_DIR, "rowcache.bin"),
     "e2ade81a917d1ecf1920d05f8e53ff122ec28b7d8ad9ac8fec28ff272a37787e", None),
    ("plan_tsv", os.path.join(PLAN_DIR, "session_plan.tsv"),
     "687e27d29894a463b2c0273cf9fef8e367473794f5680524636e46ee44c9ffed", None),
    ("plan_kv_table", os.path.join(PLAN_DIR, "kv_table.bin"),
     "611b6645e76037e86ba554ba26c5948e52a402a8f0f7fc7b3e6567aa4c431035", None),
]
S_PIN = {
    0: "bfc49f9fd0dd68bf77542f7b477c19fdd8c474c3eea575df05a3e2fef402096d",
    1: "590b237001ad80092097a32d194cbb4336a5b5a13b63763f8477aad9bcbb3b0e",
    2: "a5ac8d5968f48d98c24499c26d0f61e39dc5760339232f12c547d3921c1b54fa",
    3: "43b55f103e84aa007e7207b6025c660b65c22b949fe7e3a4022a2b929f6a2f89",
    4: "1e3ee9ffd1ba07621f42dcc853f00bb6eb4f91b3e5c7237998504b272f24cf41",
    5: "467e42c7d4a190137d970ceff24d5d2a04f3e16efb78cf2c8ea6fb70b566cb0a",
    6: "70d1aaa90164aed88d56005fe88c7d9b70da5706525a9b96a7d39d0772cbbf9f",
}
S_BYTES = 10435712
W12_ROW_SHA = {
    412: "7eaed73e3a346f9c9981435048e5484aa46160689cc6e9b31ac58c43f3ac3b6e",
    413: "64ec495fd0013ba470c8923b73ae727d78d684158debd8f432173c35c362986f",
    414: "5eec6d61a0b54bd79a46fab830ef5fdb8b41e653ca70893ffee677b9d9179fd5",
    415: "36f908fe2b8a5a6900d54290bb05708cfde4b19007ab75cc134ac94c41dd5ad0",
}


class Refuse(Exception):
    def __init__(self, field, detail=""):
        super().__init__(f"field={field} detail={detail}")
        self.field = field
        self.detail = detail


class ToolFail(Exception):
    pass


def log(line):
    print(line, flush=True)


def refuse(field, detail=""):
    raise Refuse(field, detail)


try:
    import numpy as np
except Exception as exc:  # smoke-path failure evidence
    print(f"LOGITSREPLAY_REFUSE field=numpy_import detail={exc!r}", flush=True)
    sys.exit(2)


def env_check():
    if sys.executable != "/usr/bin/python3":
        refuse("env_executable", f"got={sys.executable} want=/usr/bin/python3")
    if sys.version_info[:3] != (3, 15, 2):
        refuse("env_python_version", f"got={sys.version_info[:3]} want=(3,15,2)")
    if np.__version__ != "2.5.5":
        refuse("env_numpy_version", f"got={np.__version__} want=2.5.5")
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        if os.environ.get(var) != "4":
            refuse(f"env_{var}", f"got={os.environ.get(var)!r} want=4")
    log(f"LOGITSREPLAY_ENV exe={sys.executable} python={sys.version_info[0]}.{sys.version_info[1]}.{sys.version_info[2]} "
        f"numpy={np.__version__} OPENBLAS_NUM_THREADS={os.environ.get('OPENBLAS_NUM_THREADS')} "
        f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')} PYTHONDONTWRITEBYTECODE={os.environ.get('PYTHONDONTWRITEBYTECODE')} "
        f"TMPDIR={os.environ.get('TMPDIR')}")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 22)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def f32arr(a):
    return np.asarray(a, dtype=np.float32)


# ---------------- quantisers (C6 f32-stepped; C1 Q8_K sign law) ----------------

def _check_finite(x):
    if not np.all(np.isfinite(x)):
        raise ToolFail("nonfinite_activation")


def quant_g(act):
    """DSP-global: asc=f32(amax/127); qa=clamp+-127(half_away(f32(x/asc)))."""
    x = f32arr(act).reshape(-1)
    _check_finite(x)
    amax = np.float32(np.max(np.abs(x))) if x.size else np.float32(0.0)
    if amax == np.float32(0.0):
        return np.zeros(x.shape, dtype=np.int32), 0.0
    asc = np.float32(amax / np.float32(127.0))
    qf = (x / asc).astype(np.float32, copy=False)
    if qf.dtype != np.float32:
        qf = qf.astype(np.float32)
    trunc = np.trunc(qf).astype(np.int32)
    frac = (qf - trunc.astype(np.float32)).astype(np.float32, copy=False)
    adj = np.zeros(x.shape, dtype=np.int32)
    adj[frac >= np.float32(0.5)] += 1
    adj[frac <= np.float32(-0.5)] -= 1
    qa = np.clip(trunc + adj, -127, 127).astype(np.int32)
    return qa, float(asc)


def _q80_core(x32):
    amax = np.max(np.abs(x32), axis=1).astype(np.float32, copy=False)
    dpre = np.zeros(x32.shape[0], dtype=np.float32)
    nz = amax != np.float32(0.0)
    dpre[nz] = (amax[nz] / np.float32(127.0)).astype(np.float32, copy=False)
    idv = np.zeros(x32.shape[0], dtype=np.float32)
    idv[nz] = (np.float32(1.0) / dpre[nz]).astype(np.float32, copy=False)
    prod = (x32 * idv[:, None]).astype(np.float32, copy=False)
    qa = np.rint(prod).astype(np.int32)
    if qa.size and (int(qa.min()) < -127 or int(qa.max()) > 127):
        raise ToolFail(f"q8_0_qa_range min={int(qa.min())} max={int(qa.max())}")
    da = dpre.astype(np.float16).astype(np.float64)
    return qa, da, dpre


def quant_b_q80(act):
    x = f32arr(act).reshape(-1, 32)
    _check_finite(x)
    qa, da, dpre = _q80_core(x)
    return qa, da


def quant_b_q81(act):
    x = f32arr(act).reshape(-1, 32)
    _check_finite(x)
    qa, da, dpre = _q80_core(x)
    sum_qa = qa.sum(axis=1).astype(np.int32)
    sa_prod = (dpre * sum_qa.astype(np.float32)).astype(np.float32, copy=False)
    sa = sa_prod.astype(np.float16).astype(np.float64)
    return qa, da, sa


def quant_b_q8k(act):
    """Per 256: signed first-max; iscale=f32(-127/max); da=f32(1/iscale)."""
    x = f32arr(act).reshape(-1, 256)
    _check_finite(x)
    absx = np.abs(x)
    idx = np.argmax(absx, axis=1)  # first maximum (strict > update)
    rows = np.arange(x.shape[0])
    signed_max = x[rows, idx].astype(np.float32, copy=False)
    iscale = np.zeros(x.shape[0], dtype=np.float32)
    nz = signed_max != np.float32(0.0)
    iscale[nz] = (np.float32(-127.0) / signed_max[nz]).astype(np.float32, copy=False)
    prod = (x * iscale[:, None]).astype(np.float32, copy=False)
    qa_f = np.rint(prod)
    qa_f = np.minimum(qa_f, np.float32(127.0))  # row-form upper clamp (C1)
    qa = qa_f.astype(np.int32)
    if qa.size and (int(qa.min()) < -127 or int(qa.max()) > 127):
        raise ToolFail(f"q8k_qa_range_C1 min={int(qa.min())} max={int(qa.max())}")
    da32 = np.zeros(x.shape[0], dtype=np.float32)
    da32[nz] = (np.float32(1.0) / iscale[nz]).astype(np.float32, copy=False)
    return qa, da32.astype(np.float64)


# ---------------- native GGUF decoders ----------------

def _fp16bits_to_f64(bits):
    return np.asarray(bits, dtype=np.uint16).view(np.float16).astype(np.float64)


def decode_native_q40(raw, R, K):
    nb = K // 32
    blk = np.frombuffer(raw, dtype=np.uint8).reshape(R * nb, 18)
    d_bits = blk[:, 0:2].copy().view(np.uint16).reshape(R, nb)
    qs = blk[:, 2:18].reshape(R, nb, 16)
    codes = np.empty((R, nb, 32), dtype=np.int8)
    codes[..., :16] = (qs & 15).astype(np.int8) - np.int8(8)
    codes[..., 16:] = (qs >> 4).astype(np.int8) - np.int8(8)
    return {"wtype": "q40", "R": R, "K": K, "codes": np.ascontiguousarray(codes.reshape(R, K)),
            "scales": _fp16bits_to_f64(d_bits), "scale_bits": d_bits.copy()}


def decode_native_q41(raw, R, K):
    nb = K // 32
    blk = np.frombuffer(raw, dtype=np.uint8).reshape(R * nb, 20)
    d_bits = blk[:, 0:2].copy().view(np.uint16).reshape(R, nb)
    m_bits = blk[:, 2:4].copy().view(np.uint16).reshape(R, nb)
    qs = blk[:, 4:20].reshape(R, nb, 16)
    codes = np.empty((R, nb, 32), dtype=np.int8)
    codes[..., :16] = (qs & 15).astype(np.int8)
    codes[..., 16:] = (qs >> 4).astype(np.int8)
    dv_f32 = d_bits.view(np.float16).astype(np.float32)
    mw_f32 = m_bits.view(np.float16).astype(np.float32)
    return {"wtype": "q41", "R": R, "K": K, "codes": np.ascontiguousarray(codes.reshape(R, K)),
            "dv": dv_f32.astype(np.float64), "mw": mw_f32.astype(np.float64),
            "dv_f32bits": dv_f32.view(np.uint32).copy(), "mw_f32bits": mw_f32.view(np.uint32).copy()}


def decode_q6k_raw(raw, R, K):
    """raw: GGUF Q6_K blocks (210 B each) for R rows x K cols (K multiple of 256)."""
    nb = K // 256
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(R, nb, 210)
    ql = arr[:, :, 0:128]
    qh = arr[:, :, 128:192]
    scales_i8 = arr[:, :, 192:208].copy().view(np.int8).reshape(R, nb, 16)
    d_bits = arr[:, :, 208:210].copy().view(np.uint16).reshape(R, nb)
    df_f64 = _fp16bits_to_f64(d_bits)
    df_f32 = d_bits.view(np.float16).astype(np.float32)
    codes = np.empty((R, nb, 256), dtype=np.int8)
    for c in range(2):
        for g in range(4):
            base = c * 128 + g * 32
            if g == 0:
                lo = ql[:, :, c * 64:c * 64 + 32] & 15
                hi = (qh[:, :, c * 32:c * 32 + 32] >> 0) & 3
            elif g == 1:
                lo = ql[:, :, c * 64 + 32:c * 64 + 64] & 15
                hi = (qh[:, :, c * 32:c * 32 + 32] >> 2) & 3
            elif g == 2:
                lo = ql[:, :, c * 64:c * 64 + 32] >> 4
                hi = (qh[:, :, c * 32:c * 32 + 32] >> 4) & 3
            else:
                lo = ql[:, :, c * 64 + 32:c * 64 + 64] >> 4
                hi = (qh[:, :, c * 32:c * 32 + 32] >> 6) & 3
            code = (lo | (hi << 4)).astype(np.int16) - 32
            codes[:, :, base:base + 32] = code.astype(np.int8)
    wscale = (df_f64[:, :, None] * scales_i8.astype(np.float64)).reshape(R, nb * 16)
    return {"wtype": "q6k", "R": R, "K": K, "codes": np.ascontiguousarray(codes.reshape(R, K)),
            "wscale": np.ascontiguousarray(wscale),
            "df_f64": df_f64, "df_f32": df_f32,
            "scales_i8_sub16": scales_i8.reshape(R, nb * 16).astype(np.int16)}


# ---------------- pack decoders (writers' inverses) ----------------

def _seg_drop_rows(a, R, rows_per, ntiles, tail_axes):
    """a reshaped (8, ntiles*32, *tail) -> drop segment pad rows -> (R, *tail)."""
    shape = (8, ntiles * 32) + tail_axes
    arr = a.reshape(shape)
    if ntiles * 32 != rows_per:
        arr = arr[:, :rows_per]
    return np.ascontiguousarray(arr.reshape((R,) + tail_axes))


def decode_pack_628(raw, R, K):
    nb = K // 32
    rows_per, ntiles = R // 8, (R // 8 + 31) // 32
    G = 8 * ntiles
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(G, nb * 576)
    w = arr[:, :nb * 512].reshape(G, nb, 4, 32, 4)
    comb = np.empty((G, nb, 4, 32, 2, 4), dtype=np.int8)
    comb[..., 0, :] = (w & 15).astype(np.int8) - np.int8(8)
    comb[..., 1, :] = (w >> 4).astype(np.int8) - np.int8(8)
    codes_b = comb.transpose(0, 1, 3, 2, 4, 5).reshape(G, nb, 32, 32)  # (group,kt,rowj,col)
    codes_t = codes_b.reshape(8, ntiles, nb, 32, 32).transpose(0, 1, 3, 2, 4)
    codes = _seg_drop_rows(codes_t.reshape(8, ntiles * 32, K), R, rows_per, ntiles, (K,))
    sc_bytes = arr[:, nb * 512:].reshape(G, nb // 2, 128).copy()
    sc_bits_pair = sc_bytes.view(np.uint16).reshape(G, nb // 2, 64).reshape(G, nb // 2, 32, 2)
    sc_bits_b = np.empty((G, nb, 32), dtype=np.uint16)
    sc_bits_b[:, 0::2, :] = sc_bits_pair[..., 0]
    sc_bits_b[:, 1::2, :] = sc_bits_pair[..., 1]
    sc_t = sc_bits_b.reshape(8, ntiles, nb, 32).transpose(0, 1, 3, 2)
    scale_bits = _seg_drop_rows(sc_t.reshape(8, ntiles * 32, nb), R, rows_per, ntiles, (nb,))
    return {"wtype": "q40", "R": R, "K": K, "codes": codes,
            "scales": _fp16bits_to_f64(scale_bits.ravel()).reshape(R, nb),
            "scale_bits": scale_bits}


def decode_pack_731(raw, R, K):
    nb = K // 32
    rows_per, ntiles = R // 8, (R // 8 + 31) // 32
    tiles = np.frombuffer(raw, dtype=np.uint8).reshape(8, ntiles, nb, 768)
    w = tiles[:, :, :, :512].reshape(8, ntiles, nb, 4, 32, 4)
    comb = np.empty((8, ntiles, nb, 4, 32, 2, 4), dtype=np.int8)
    comb[..., 0, :] = (w & 15).astype(np.int8)
    comb[..., 1, :] = (w >> 4).astype(np.int8)
    codes_b = comb.transpose(0, 1, 2, 4, 3, 5, 6).reshape(8, ntiles, nb, 32, 32)
    codes_t = codes_b.transpose(0, 1, 3, 2, 4)
    codes = _seg_drop_rows(codes_t.reshape(8, ntiles * 32, K), R, rows_per, ntiles, (K,))

    def _f32plane(off):
        seg = tiles[:, :, :, off:off + 128].copy().reshape(8, ntiles, nb, 32, 4)
        bits = seg.view(np.uint32).reshape(8, ntiles, nb, 32)
        t = bits.transpose(0, 1, 3, 2)
        return _seg_drop_rows(t.reshape(8, ntiles * 32, nb), R, rows_per, ntiles, (nb,))

    dv_bits = _f32plane(512)
    mw_bits = _f32plane(640)
    return {"wtype": "q41", "R": R, "K": K, "codes": codes,
            "dv": dv_bits.view(np.float32).astype(np.float64),
            "mw": mw_bits.view(np.float32).astype(np.float64),
            "dv_f32bits": dv_bits, "mw_f32bits": mw_bits}


def decode_pack_670(raw, R, K):
    nb = K // 32
    nb256 = K // 256
    rows_per, ntiles = R // 8, (R // 8 + 31) // 32
    tiles = np.frombuffer(raw, dtype=np.uint8).reshape(8, ntiles, nb, 896)
    lo_plane = tiles[:, :, :, :512].reshape(8, ntiles, nb, 4, 32, 4)
    hi_plane = tiles[:, :, :, 512:768].reshape(8, ntiles, nb, 2, 32, 4)
    codes_b = np.empty((8, ntiles, nb, 32, 32), dtype=np.int8)
    for g in range(8):
        lo = (lo_plane[:, :, :, g >> 1, :, :] >> ((g & 1) * 4)) & 15
        hi = (hi_plane[:, :, :, g >> 2, :, :] >> ((g & 3) * 2)) & 3
        code = (lo | (hi << 4)).astype(np.int16) - 32
        codes_b[:, :, :, :, g * 4:(g + 1) * 4] = code.astype(np.int8)
    codes_t = codes_b.transpose(0, 1, 3, 2, 4)
    codes = _seg_drop_rows(codes_t.reshape(8, ntiles * 32, K), R, rows_per, ntiles, (K,))
    # dv halves -> sub16 ordering (b256, sb32, half)
    def _dvbits(off):
        seg = tiles[:, :, :, off:off + 64].copy().reshape(8, ntiles, nb, 32, 2)
        return seg.view(np.uint16).reshape(8, ntiles, nb, 32)
    dv0b = _dvbits(768)
    dv1b = _dvbits(832)
    dvall = np.stack([dv0b, dv1b], axis=-1)  # (8,nt,nb32,32j,2)
    dvall = dvall.reshape(8, ntiles, nb256, 8, 32, 2)  # kt=(b256,sb32)
    dvsub = dvall.transpose(0, 1, 4, 2, 3, 5)  # (8,nt,j,b256,sb32,half)
    dv_bits = _seg_drop_rows(dvsub.reshape(8, ntiles * 32, nb256 * 16), R, rows_per, ntiles, (nb256 * 16,))
    wscale = dv_bits.view(np.float16).astype(np.float64)
    # pad-lane audit (last tile per segment, j >= rows_per%32 when nonzero)
    pad_bad = 0
    rem = rows_per % 32
    if rem:
        pad_bad += int(np.count_nonzero(lo_plane[:, -1, :, :, rem:, :]))
        pad_bad += int(np.count_nonzero(hi_plane[:, -1, :, :, rem:, :]))
        pad_bad += int(np.count_nonzero(dv0b[:, -1, :, rem:]))
        pad_bad += int(np.count_nonzero(dv1b[:, -1, :, rem:]))
    return {"wtype": "q6k", "R": R, "K": K, "codes": codes, "wscale": np.ascontiguousarray(wscale),
            "dv_bits_sub16": dv_bits, "pad_bad": pad_bad, "nb256": nb256}


# ---------------- GEMV pure (no resid) ----------------

def make_blocked(dec, need_f64):
    R, K = dec["R"], dec["K"]
    if dec["wtype"] in ("q40", "q41"):
        nb = K // 32
        dec["codes_b_i32"] = np.ascontiguousarray(dec["codes"].reshape(R, nb, 32).astype(np.int32))
        if need_f64:
            dec["codes_b_f64"] = np.ascontiguousarray(dec["codes"].reshape(R, nb, 32).astype(np.float64))
    return dec


def _ib(dec, qa):
    nb = dec["K"] // 32
    return np.einsum("rbc,bc->rb", dec["codes_b_i32"], qa.reshape(nb, 32).astype(np.int32)).astype(np.float64)


def _fb(dec, act):
    nb = dec["K"] // 32
    return np.einsum("rbc,bc->rb", dec["codes_b_f64"], f32arr(act).reshape(nb, 32).astype(np.float64))


def gemv_pure(dec, act, model):
    """model in {G,B,F}; returns f64 pure GEMV output (resid added by caller)."""
    wt = dec["wtype"]
    R, K = dec["R"], dec["K"]
    if wt == "q40":
        if model == "G":
            qa, asc = quant_g(act)
            return asc * np.sum(dec["scales"] * _ib(dec, qa), axis=1)
        if model == "B":
            qa, da = quant_b_q80(act)
            return np.sum((dec["scales"] * da[None, :]) * _ib(dec, qa), axis=1)
        return np.sum(dec["scales"] * _fb(dec, act), axis=1)
    if wt == "q41":
        nb = K // 32
        if model == "G":
            qa, asc = quant_g(act)
            asum = qa.reshape(nb, 32).sum(axis=1).astype(np.float64)
            grouped = np.sum(dec["dv"] * _ib(dec, qa) + dec["mw"] * asum[None, :], axis=1)
            return asc * grouped
        if model == "B":
            qa, da, sa = quant_b_q81(act)
            return np.sum(dec["dv"] * (da[None, :] * _ib(dec, qa)) + dec["mw"] * sa[None, :], axis=1)
        asum_a = f32arr(act).reshape(nb, 32).astype(np.float64).sum(axis=1)
        return np.sum(dec["dv"] * _fb(dec, act) + dec["mw"] * asum_a[None, :], axis=1)
    # q6k: chunked over rows (block-16 sub-sums, exact integers)
    nsb = K // 256
    nsub = nsb * 16
    if model == "G":
        qa, asc = quant_g(act)
        qa16 = qa.reshape(nsub, 16)
        da_sub = None
    elif model == "B":
        qa256, da256 = quant_b_q8k(act)
        qa16 = qa256.reshape(nsub, 16)
        da_sub = np.repeat(da256, 16)  # 16 sub-blocks of 16 per 256-superblock
    else:
        act16 = f32arr(act).reshape(nsub, 16).astype(np.float64)
    out = np.empty(R, dtype=np.float64)
    chunk = 8192
    for r0 in range(0, R, chunk):
        r1 = min(R, r0 + chunk)
        cb = dec["codes"][r0:r1].reshape(r1 - r0, nsub, 16)
        ws = dec["wscale"][r0:r1]
        if model == "F":
            fb = np.einsum("rbc,bc->rb", cb.astype(np.float64), act16)
            out[r0:r1] = np.sum(ws * fb, axis=1)
        else:
            ib = np.einsum("rbc,bc->rb", cb.astype(np.int32), qa16.astype(np.int32)).astype(np.float64)
            if model == "G":
                out[r0:r1] = asc * np.sum(ws * ib, axis=1)
            else:
                out[r0:r1] = np.sum((ws * da_sub[None, :]) * ib, axis=1)
    return out


# ---------------- context / pins ----------------

SCALAR_FIELDS = ["magic", "version", "nth", "w_size", "s_size", "header_bytes", "n_layer",
                 "n_desc", "d_model", "n_head", "n_kv_head", "head_dim", "ffn_dim", "vocab",
                 "seq_max", "eps_bits", "theta_bits", "kv_blocks", "kv_layout", "kv_type",
                 "cache_mode", "vtcm_need_force", "vtcm_need_host", "reserved0"]
BASE_FIELDS = ["kv_table_off", "kv_k_off", "kv_v_off", "stage_off", "trig_off", "x_off",
               "stage_emb_off", "xfin_off", "logits_off", "zero_off", "rowcache_off",
               "rowcache_ids_off", "raw_act_f32_off", "raw_act_off", "raw_out_off", "raw_resid_off"]
BASE_EXPECT = {"kv_table_off": 0, "kv_k_off": 14336, "kv_v_off": 1849344, "stage_off": 3684352,
               "trig_off": 9290752, "x_off": 8042496, "stage_emb_off": 8050688, "xfin_off": 8058880,
               "logits_off": 8067072, "zero_off": 9282560, "rowcache_off": 9307136,
               "rowcache_ids_off": 9569280, "raw_act_f32_off": 9569792, "raw_act_off": 9594368,
               "raw_out_off": 9815680, "raw_resid_off": 10427520}


class Ctx:
    pass


def _read_at(f, off, n):
    f.seek(off)
    b = f.read(n)
    if len(b) != n:
        refuse("short_read", f"off={off} n={n} got={len(b)}")
    return b


def verify_pins(neg_s_copy=None, w12_sha_override=None, teacher_override=None):
    env_check()
    ctx = Ctx()
    # file pins
    for name, path, exp, size in PINS:
        if not os.path.isfile(path):
            refuse(f"pin_missing_{name}", path)
        if size is not None and os.path.getsize(path) != size:
            refuse(f"pin_size_{name}", f"got={os.path.getsize(path)} want={size}")
        got = sha256_file(path)
        if got != exp:
            refuse(f"pin_sha256_{name}", f"got={got} want={exp}")
        log(f"LOGITSREPLAY_PIN name={name} sha256={got} ok=1")
    for pos in range(7):
        path = os.path.join(DUMPS_DIR, f"pos{pos}", "S.bin")
        if neg_s_copy is not None and pos == 3:
            # negative-test hook: check the supplied truncated copy instead
            if os.path.getsize(neg_s_copy) != S_BYTES:
                refuse("neg_s_copy_size_S_pos3",
                       f"got={os.path.getsize(neg_s_copy)} want={S_BYTES} path={neg_s_copy}")
            got = sha256_file(neg_s_copy)
            if got != S_PIN[3]:
                refuse("neg_s_copy_sha256_S_pos3", f"got={got} want={S_PIN[3]}")
            continue
        if os.path.getsize(path) != S_BYTES:
            refuse(f"pin_size_S_pos{pos}", f"got={os.path.getsize(path)} want={S_BYTES}")
        got = sha256_file(path)
        if got != S_PIN[pos]:
            refuse(f"pin_sha256_S_pos{pos}", f"got={got} want={S_PIN[pos]}")
        log(f"LOGITSREPLAY_PIN name=S_pos{pos} sha256={got} ok=1")
    # manifest
    man = json.load(open(os.path.join(PHASE1_DIR, "manifest.json")))
    tensors = man["tensors"]
    by_name = {t["name"]: t for t in tensors}
    if len(tensors) != 310:
        refuse("manifest_tensor_count", f"got={len(tensors)} want=310")
    counts = {}
    for t in tensors:
        counts[t["mode_pack"]] = counts.get(t["mode_pack"], 0) + 1
    if counts != {"628": 193, "731": 3, "670": 1, "RAW_1D": 113}:
        refuse("manifest_mode_counts", f"got={counts}")
    for t in tensors:
        if t["off_in_arena_1gib"] - t["pack_offset"] != HDR_RESERVE:
            refuse("manifest_arena_delta", f"name={t['name']}")
    ctx.man, ctx.by_name = man, by_name
    # descriptors by name (as session plan)
    descs = []
    for L in range(NL):
        for kind in KINDS:
            name = f"blk.{L}.{kind}.weight"
            t = by_name.get(name)
            if t is None:
                refuse("desc_missing", name)
            R, K = KIND_RK[kind]
            if (t["R"], t["K"]) != (R, K):
                refuse("desc_shape", f"name={name} got={t['R']}x{t['K']}")
            descs.append({"idx": len(descs), "name": name, "kind": kind, "layer": L,
                          "mode": int(t["mode_pack"]), "R": R, "K": K, "tensor": t})
    tok = by_name["token_embd.weight"]
    descs.append({"idx": 196, "name": "token_embd.weight", "kind": "head", "layer": -1,
                  "mode": 670, "R": VOCAB, "K": 2048, "tensor": tok})
    ctx.descs = descs
    # header parse + asserts
    hraw = open(os.path.join(PLAN_DIR, "header.bin"), "rb").read()
    if len(hraw) != 4744:
        refuse("header_size", f"got={len(hraw)} want=4744")
    words = struct.unpack(f"<{len(hraw)//4}I", hraw)
    hdr = {}
    i = 0
    for f in SCALAR_FIELDS:
        hdr[f] = words[i]; i += 1
    hdesc = []
    for d in range(NDESC):
        hdesc.append(words[i:i + 5]); i += 5
    for key in ("attn_norm_off", "ffn_norm_off", "q_norm_off", "k_norm_off"):
        hdr[key] = list(words[i:i + NL]); i += NL
    hdr["out_norm_off"] = words[i]; i += 1
    for f in BASE_FIELDS:
        hdr[f] = words[i]; i += 1
    hdr["rowcache_ids_hdr"] = list(words[i:i + 32]); i += 32
    scalar_expect = {"magic": 0x53433341, "version": 1, "nth": 8, "w_size": 1072926720,
                     "s_size": S_BYTES, "header_bytes": 4744, "n_layer": 28, "n_desc": 197,
                     "d_model": 2048, "n_head": 16, "n_kv_head": 8, "head_dim": 128,
                     "ffn_dim": 6144, "vocab": VOCAB, "seq_max": 32, "eps_bits": 0x358637BD,
                     "theta_bits": 0x49742400, "kv_blocks": 448, "kv_layout": 0, "kv_type": 1,
                     "cache_mode": 1}
    for k, v in scalar_expect.items():
        if hdr[k] != v:
            refuse(f"header_{k}", f"got={hdr[k]} want={v}")
    for k, v in BASE_EXPECT.items():
        if hdr[k] != v:
            refuse(f"header_{k}", f"got={hdr[k]} want={v}")
    for idx, d in enumerate(descs):
        mode, R, K, blob_off, arena_id = hdesc[idx]
        t = d["tensor"]
        if (mode, R, K) != (d["mode"], d["R"], d["K"]) or arena_id != 0:
            refuse(f"header_desc_{idx}", f"name={d['name']} got={(mode,R,K,arena_id)}")
        if blob_off != t["off_in_arena_1gib"] or blob_off - t["pack_offset"] != HDR_RESERVE:
            refuse(f"header_desc_blob_off_{idx}", f"name={d['name']} blob_off={blob_off} pack={t['pack_offset']}")
    # norm offsets by name
    def _norm_off(name):
        return by_name[name]["off_in_arena_1gib"]
    for L in range(NL):
        checks = [(hdr["attn_norm_off"][L], _norm_off(f"blk.{L}.attn_norm.weight"), f"attn_norm_{L}"),
                  (hdr["ffn_norm_off"][L], _norm_off(f"blk.{L}.ffn_norm.weight"), f"ffn_norm_{L}"),
                  (hdr["q_norm_off"][L], _norm_off(f"blk.{L}.attn_q_norm.weight"), f"q_norm_{L}"),
                  (hdr["k_norm_off"][L], _norm_off(f"blk.{L}.attn_k_norm.weight"), f"k_norm_{L}")]
        for got, want, nm in checks:
            if got != want:
                refuse(f"header_{nm}", f"got={got} want={want}")
    if hdr["out_norm_off"] != _norm_off("output_norm.weight"):
        refuse("header_out_norm_off", f"got={hdr['out_norm_off']}")
    ctx.hdr = hdr
    # teacher ids (consumer index + header), with negative overrides
    exp_teacher = list(teacher_override) if teacher_override is not None else TEACHER_IDS
    if hdr["rowcache_ids_hdr"][:7] != exp_teacher:
        refuse("teacher_feed_ids_header", f"got={hdr['rowcache_ids_hdr'][:7]} want={exp_teacher}")
    # consumer index rows 412-415 + raw row shas + argmax
    idx_rows = {}
    with open(os.path.join(W12_DIR, "consumer_index.jsonl")) as f:
        for line in f:
            row = json.loads(line)
            if 412 <= row["row_index"] <= 415:
                idx_rows[row["row_index"]] = row
    if sorted(idx_rows) != [412, 413, 414, 415]:
        refuse("consumer_rows", f"got={sorted(idx_rows)}")
    raw_path = os.path.join(W12_DIR, "captures/run1/raw-fp32-run1.bin")
    ctx.w12_rows = []
    with open(raw_path, "rb") as rf:
        for j, ridx in enumerate([412, 413, 414, 415]):
            row = idx_rows[ridx]
            if row["teacher_feed_ids"] != exp_teacher:
                refuse(f"teacher_feed_ids_row{ridx}", f"got={row['teacher_feed_ids']} want={exp_teacher}")
            if row["token_id"] != W12_TOKENS[j] or row["pos_produced"] != j + 3:
                refuse(f"consumer_row{ridx}_token_pos", f"token={row['token_id']} pos={row['pos_produced']}")
            if row["byte_offset"] != ridx * VOCAB * 4:
                refuse(f"consumer_row{ridx}_byte_offset", f"got={row['byte_offset']}")
            rf.seek(row["byte_offset"])
            rbytes = rf.read(VOCAB * 4)
            exp_sha = W12_ROW_SHA[ridx]
            if ridx == 412 and w12_sha_override is not None:
                exp_sha = w12_sha_override  # negative-test hook (a2 only)
            got_sha = sha256_bytes(rbytes)
            if got_sha != exp_sha or got_sha != row["logits_sha256"]:
                refuse(f"w12_row{ridx}_sha256", f"got={got_sha} want={exp_sha}")
            vals = np.frombuffer(rbytes, dtype=np.float32)
            if int(np.argmax(vals)) != W12_TOKENS[j]:
                refuse(f"w12_row{ridx}_argmax", f"got={int(np.argmax(vals))} want={W12_TOKENS[j]}")
            ctx.w12_rows.append(vals.copy())
            log(f"LOGITSREPLAY_PIN name=w12_row{ridx} sha256={got_sha} token={W12_TOKENS[j]} ok=1")
    # trig / rowcache sizes (sha already pinned)
    ctx.trig = np.frombuffer(open(os.path.join(PLAN_DIR, "trig.bin"), "rb").read(), dtype=np.float32).copy()
    if ctx.trig.size != 32 * 2 * 64:
        refuse("trig_size", f"got={ctx.trig.size}")
    ctx.rowcache = np.frombuffer(open(os.path.join(PLAN_DIR, "rowcache.bin"), "rb").read(), dtype=np.float32).copy()
    if ctx.rowcache.size != 32 * 2048:
        refuse("rowcache_size", f"got={ctx.rowcache.size}")
    log("LOGITSREPLAY_PINS verdict=PASS")
    return ctx


def open_ctx_files(ctx):
    ctx.gguf_f = open(GGUF_PATH, "rb")
    ctx.blobs_f = open(os.path.join(PHASE1_DIR, "blobs.bin"), "rb")
    return ctx


def read_native_tensor(ctx, t):
    return _read_at(ctx.gguf_f, t["native_file_offset"], t["native_nbytes"])


def read_pack_tensor(ctx, t):
    return _read_at(ctx.blobs_f, t["pack_offset"], t["pack_nbytes"])


def decode_native(ctx, name):
    t = ctx.by_name[name]
    raw = read_native_tensor(ctx, t)
    if t["mode_pack"] == "628":
        return decode_native_q40(raw, t["R"], t["K"])
    if t["mode_pack"] == "731":
        return decode_native_q41(raw, t["R"], t["K"])
    if t["mode_pack"] == "670":
        return decode_q6k_raw(raw, t["R"], t["K"])
    raise ToolFail(f"decode_native_mode_{t['mode_pack']}")


def decode_pack(ctx, name):
    t = ctx.by_name[name]
    raw = read_pack_tensor(ctx, t)
    if t["mode_pack"] == "628":
        return decode_pack_628(raw, t["R"], t["K"])
    if t["mode_pack"] == "731":
        return decode_pack_731(raw, t["R"], t["K"])
    if t["mode_pack"] == "670":
        return decode_pack_670(raw, t["R"], t["K"])
    raise ToolFail(f"decode_pack_mode_{t['mode_pack']}")


def load_norms(ctx, source):
    out = {}
    for t in ctx.man["tensors"]:
        if t["mode_pack"] != "RAW_1D":
            continue
        if source == "native":
            b = _read_at(ctx.gguf_f, t["native_file_offset"], t["native_nbytes"])
        else:
            b = _read_at(ctx.blobs_f, t["pack_offset"], t["pack_nbytes"])
        out[t["name"]] = np.frombuffer(b, dtype=np.float32).copy()
    return out


def native_emb_row(ctx, token_id):
    t = ctx.by_name["token_embd.weight"]
    off = t["native_file_offset"] + token_id * 8 * 210
    raw = _read_at(ctx.gguf_f, off, 8 * 210)
    dec = decode_q6k_raw(raw, 1, 2048)
    vals = dec["codes"][0].astype(np.float64) * np.repeat(dec["wscale"][0], 16)
    return vals.astype(np.float32)


# ---------------- metrics ----------------

def vec_metrics(ref, cand):
    r = np.asarray(ref, dtype=np.float64).reshape(-1)
    c = np.asarray(cand, dtype=np.float64).reshape(-1)
    diff = c - r
    maxabs = float(np.max(np.abs(diff))) if diff.size else 0.0
    rms = float(np.sqrt(np.mean(diff * diff))) if diff.size else 0.0
    nr = float(np.sqrt(np.dot(r, r)))
    nc = float(np.sqrt(np.dot(c, c)))
    cos = float(np.dot(r, c) / (nr * nc)) if nr > 0 and nc > 0 else 0.0
    amax_ref = float(np.max(np.abs(r))) if r.size else 0.0
    return {"maxabs": maxabs, "rms": rms, "cos": cos, "amax_ref": amax_ref,
            "norm_ref": nr, "argmax": int(np.argmax(c)) if c.size else -1,
            "finite": bool(np.all(np.isfinite(c)) and np.all(np.isfinite(r)))}


# ---------------- smoke / unit ----------------

def do_smoke():
    env_check()
    a32 = np.array([[1, 2], [3, 4]], dtype=np.float32)
    m32 = a32 @ a32
    if not np.array_equal(m32, np.array([[7, 10], [15, 22]], dtype=np.float32)):
        refuse("smoke_f32_matmul", f"got={m32!r}")
    a64 = np.array([[1.5, 2.0]], dtype=np.float64)
    m64 = a64 @ np.array([[2.0], [1.0]], dtype=np.float64)
    if float(m64[0, 0]) != 5.0:
        refuse("smoke_f64_matmul", f"got={m64!r}")
    if struct.unpack("<H", struct.pack("<e", 1.5))[0] != 0x3E00:
        refuse("smoke_struct_e", "pack mismatch")
    if struct.unpack("<e", struct.pack("<e", -2.5))[0] != -2.5:
        refuse("smoke_struct_e", "roundtrip mismatch")
    log("LOGITSREPLAY_SMOKE f32_matmul=ok f64_matmul=ok struct_e=ok numpy=2.5.5 exe=/usr/bin/python3")
    # one C6 unit vector (Q8_K max>0, chosen in advance)
    x = np.zeros(256, dtype=np.float32)
    x[:5] = [127, 0.5, 1.5, -2.5, -127]
    qa, da = quant_b_q8k(x)
    if list(qa[0, :5]) != [-127, 0, -2, 2, 127] or float(da[0]) != -1.0:
        refuse("smoke_q8k_unit", f"qa={list(qa[0,:5])} da={float(da[0])}")
    log("LOGITSREPLAY_SMOKE q8k_unit_vector=ok verdict=PASS")
    return 0


def _expect(name, got, want):
    if got != want:
        log(f"LOGITSREPLAY_UNIT name={name} ok=0 got={got!r} want={want!r}")
        refuse(f"unit_{name}", f"got={got!r} want={want!r}")
    log(f"LOGITSREPLAY_UNIT name={name} ok=1")


def do_unit():
    env_check()
    # 5.1 Q8_0 tie
    x = np.zeros(32, dtype=np.float32); x[:8] = [127, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5, -127]
    qa, da = quant_b_q80(x)
    _expect("q80_tie_qa", list(qa[0, :8]), [127, 0, 2, 2, 0, -2, -2, -127])
    _expect("q80_tie_da", float(da[0]), 1.0)
    _expect("q80_tie_rest", list(qa[0, 8:]), [0] * 24)
    # 5.2 zero blocks
    qa, da = quant_b_q80(np.zeros(32, dtype=np.float32))
    _expect("q80_zero", (list(qa[0]), float(da[0])), ([0] * 32, 0.0))
    x = np.zeros(32, dtype=np.float32); x[:3] = [127, 10.5, -20.5]
    qa, da, sa = quant_b_q81(x)
    _expect("q81_qa", list(qa[0, :3]), [127, 10, -20])
    _expect("q81_da_sa", (float(da[0]), float(sa[0])), (1.0, 117.0))
    qa, da, sa = quant_b_q81(np.zeros(32, dtype=np.float32))
    _expect("q81_zero", (list(qa[0]), float(da[0]), float(sa[0])), ([0] * 32, 0.0, 0.0))
    # 5.4 Q8K max>0
    x = np.zeros(256, dtype=np.float32); x[:5] = [127, 0.5, 1.5, -2.5, -127]
    qa, da = quant_b_q8k(x)
    _expect("q8k_pos_qa", list(qa[0, :5]), [-127, 0, -2, 2, 127])
    _expect("q8k_pos_da", float(da[0]), -1.0)
    # 5.5 Q8K max<0
    x = np.zeros(256, dtype=np.float32); x[:5] = [-127, 0.5, -1.5, 2.5, 127]
    qa, da = quant_b_q8k(x)
    _expect("q8k_neg_qa", list(qa[0, :5]), [-127, 0, -2, 2, 127])
    _expect("q8k_neg_da", float(da[0]), 1.0)
    # 5.6 Q8K zero
    qa, da = quant_b_q8k(np.zeros(256, dtype=np.float32))
    _expect("q8k_zero", (int(np.abs(qa).sum()), float(da[0])), (0, 0.0))
    # 5.7 G half-away + zero
    x = np.zeros(32, dtype=np.float32); x[:8] = [127, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5, -127]
    qa, asc = quant_g(x)
    _expect("g_tie_qa", list(qa[:8]), [127, 1, 2, 3, -1, -2, -3, -127])
    _expect("g_asc", float(asc), 1.0)
    qa, asc = quant_g(np.zeros(32, dtype=np.float32))
    _expect("g_zero", (int(np.abs(qa).sum()), float(asc)), (0, 0.0))
    # 5.8 dot micro-tests
    act = np.zeros(32, dtype=np.float32); act[0] = 127
    dec41 = make_blocked({"wtype": "q41", "R": 1, "K": 32,
                          "codes": np.ones((1, 32), dtype=np.int8),
                          "dv": np.array([[2.0]]), "mw": np.array([[3.0]])}, need_f64=True)
    _expect("dot_q41_b", float(gemv_pure(dec41, act, "B")[0]), 635.0)
    dec40 = make_blocked({"wtype": "q40", "R": 1, "K": 32,
                          "codes": np.ones((1, 32), dtype=np.int8),
                          "scales": np.array([[2.0]])}, need_f64=True)
    _expect("dot_q40_b", float(gemv_pure(dec40, act, "B")[0]), 254.0)
    actk = np.zeros(256, dtype=np.float32); actk[0] = 127
    dec6k = {"wtype": "q6k", "R": 1, "K": 256, "codes": np.ones((1, 256), dtype=np.int8),
             "wscale": np.full((1, 16), 2.0)}  # K=256 -> 16 sub-blocks of 16
    _expect("dot_q6k_b", float(gemv_pure(dec6k, actk, "B")[0]), 254.0)
    log("LOGITSREPLAY_UNITALL verdict=PASS")
    return 0


# ---------------- pack audit ----------------

def pack_audit(ctx):
    total_bad = 0
    corr = 0
    for d in ctx.descs:
        name, mode = d["name"], d["mode"]
        nat = decode_native(ctx, name)
        pak = decode_pack(ctx, name)
        codebad = int(np.count_nonzero(nat["codes"] != pak["codes"]))
        scalebad = dvbad = padbad = 0
        dv_max = dv_rms = 0.0
        if mode == 628:
            scalebad = int(np.count_nonzero(nat["scale_bits"] != pak["scale_bits"]))
        elif mode == 731:
            dvbad = int(np.count_nonzero(nat["dv_f32bits"] != pak["dv_f32bits"]))
            scalebad = int(np.count_nonzero(nat["mw_f32bits"] != pak["mw_f32bits"]))
        else:
            # expected dv bits: fp16_RNE(f32(df * scale_int8)) per sub16
            df_sub = np.repeat(nat["df_f32"], 16, axis=1)
            prod = (df_sub * nat["scales_i8_sub16"].astype(np.float32)).astype(np.float32, copy=False)
            exp_bits = prod.astype(np.float16).view(np.uint16)
            dvbad = int(np.count_nonzero(exp_bits != pak["dv_bits_sub16"]))
            delta = np.abs(pak["wscale"] - prod.astype(np.float64))
            dv_max = float(np.max(delta)); dv_rms = float(np.sqrt(np.mean(delta * delta)))
            padbad = int(pak.get("pad_bad", 0))
            rows_per = d["R"] // 8
            segmax = []
            for t in range(8):
                seg = delta[t * rows_per:(t + 1) * rows_per]
                segmax.append(float(np.max(seg)) if seg.size else 0.0)
            log(f"LOGITSREPLAY_PACK670SEG name={name} seg_maxabs={','.join(f'{v:.6g}' for v in segmax)}")
        ok = (codebad == 0 and scalebad == 0 and dvbad == 0 and padbad == 0)
        if not ok:
            total_bad += 1
        corr += 1
        log(f"LOGITSREPLAY_PACK name={name} mode={mode} codebad={codebad} scalebad={scalebad} "
            f"dvbad={dvbad} padbad={padbad} dv_maxabs_delta={dv_max:.6g} dv_rms_delta={dv_rms:.6g} ok={1 if ok else 0}")
    norm_bad = 0
    norm_n = 0
    for t in ctx.man["tensors"]:
        if t["mode_pack"] != "RAW_1D":
            continue
        norm_n += 1
        nb_ = _read_at(ctx.blobs_f, t["pack_offset"], t["pack_nbytes"])
        gb = _read_at(ctx.gguf_f, t["native_file_offset"], t["native_nbytes"])
        bad = int(np.count_nonzero(np.frombuffer(nb_, dtype=np.uint8) != np.frombuffer(gb, dtype=np.uint8)))
        if bad:
            norm_bad += 1
        log(f"LOGITSREPLAY_NORM name={t['name']} bytes={t['pack_nbytes']} badbytes={bad} ok={1 if bad == 0 else 0}")
    verdict = "PASS" if (total_bad == 0 and norm_bad == 0) else "FAIL"
    log(f"LOGITSREPLAY PACKAUDIT tensors={corr} norms={norm_n} tensor_fails={total_bad} norm_fails={norm_bad} verdict={verdict}")
    return verdict == "PASS"


# ---------------- Phase 0 ----------------

def stage_off(ctx, L, sub):
    return ctx.hdr["stage_off"] + L * STAGE_LAYER_BYTES + sub


def plane(ctx, S, off, n):
    return S[off // 4: off // 4 + n]


def do_phase0():
    t0 = time.time()
    ctx = verify_pins()
    open_ctx_files(ctx)
    audit_ok = pack_audit(ctx)
    hdr = ctx.hdr
    instances = 0
    passes = 0
    worst_rel = 0.0
    fails = []
    for pos in range(7):
        spath = os.path.join(DUMPS_DIR, f"pos{pos}", "S.bin")
        S = np.fromfile(spath, dtype="<f4")
        Sraw = np.fromfile(spath, dtype=np.uint8)
        if S.size * 4 != S_BYTES:
            refuse(f"S_size_pos{pos}", f"got={S.size*4}")
        zero_bad = int(np.count_nonzero(Sraw[hdr["zero_off"]:hdr["zero_off"] + 8192]))
        zero6144_bad = int(np.count_nonzero(Sraw[hdr["raw_act_f32_off"]:hdr["raw_act_f32_off"] + 24576]))
        log(f"LOGITSREPLAY_P0POS pos={pos} zero_off_badbytes={zero_bad} zero6144_badbytes={zero6144_bad}")
        for d in ctx.descs:
            idx, L, kind, mode, R, K = d["idx"], d["layer"], d["kind"], d["mode"], d["R"], d["K"]
            zero_region_fail = ""
            if idx == 196:
                act = plane(ctx, S, hdr["xfin_off"], K)
                ref = plane(ctx, S, hdr["logits_off"] + (pos & 1) * VOCAB * 4, R)
                resid = None
            else:
                base = lambda sub: stage_off(ctx, L, sub)
                if kind == "attn_q":
                    act, ref, resid = plane(ctx, S, base(STG["xn"]), K), plane(ctx, S, base(STG["qpre"]), R), np.zeros(R)
                elif kind == "attn_k":
                    act, ref, resid = plane(ctx, S, base(STG["xn"]), K), plane(ctx, S, base(STG["kpre"]), R), np.zeros(R)
                elif kind == "attn_v":
                    act, ref, resid = plane(ctx, S, base(STG["xn"]), K), plane(ctx, S, base(STG["v"]), R), np.zeros(R)
                elif kind == "attn_output":
                    act = plane(ctx, S, base(STG["attn"]), K)
                    ref = plane(ctx, S, base(STG["x1"]), R)
                    resid = (plane(ctx, S, hdr["x_off"], R).astype(np.float64) if L == 0
                             else plane(ctx, S, stage_off(ctx, L - 1, STG["x2"]), R).astype(np.float64))
                elif kind == "ffn_gate":
                    act, ref, resid = plane(ctx, S, base(STG["xn2"]), K), plane(ctx, S, base(STG["gate"]), R), np.zeros(R)
                elif kind == "ffn_up":
                    act, ref, resid = plane(ctx, S, base(STG["xn2"]), K), plane(ctx, S, base(STG["up"]), R), np.zeros(R)
                else:  # ffn_down
                    act = plane(ctx, S, base(STG["swi"]), K)
                    ref = plane(ctx, S, base(STG["x2"]), R)
                    resid = plane(ctx, S, base(STG["x1"]), R).astype(np.float64)
                if kind in ("attn_q", "attn_k", "attn_v") and zero_bad:
                    zero_region_fail = "zero_off"
                    resid = plane(ctx, S, hdr["zero_off"], R).astype(np.float64)
                if kind in ("ffn_gate", "ffn_up") and zero6144_bad:
                    zero_region_fail = "zero6144_raw_act_f32_off"
                    resid = plane(ctx, S, hdr["raw_act_f32_off"], R).astype(np.float64)
            dec = decode_pack(ctx, d["name"])
            make_blocked(dec, need_f64=False)
            pure = gemv_pure(dec, act, "G")
            out = pure if resid is None else pure + resid
            out = np.asarray(out, dtype=np.float64).reshape(-1)
            m = vec_metrics(ref, out)
            denom = max(1.0, m["amax_ref"])
            rel = m["maxabs"] / denom
            worst_rel = max(worst_rel, rel)
            ok = (m["finite"] and m["norm_ref"] > 0 and m["maxabs"] <= 1e-5 * denom
                  and m["cos"] >= 0.9999999)
            if zero_region_fail:
                ok = False
            instances += 1
            if ok:
                passes += 1
            else:
                fails.append((pos, idx, kind, R))
            log(f"LOGITSREPLAY P0 pos={pos} desc={idx} name={d['name']} kind={kind} mode={mode} "
                f"R={R} K={K} maxabs={m['maxabs']:.9g} amax_ref={m['amax_ref']:.9g} rel={rel:.9g} "
                f"cos={m['cos']:.12g} pass={1 if ok else 0}" + (f" zero_region={zero_region_fail}" if zero_region_fail else ""))
            del dec
        log(f"LOGITSREPLAY_P0PROGRESS pos={pos} done elapsed={time.time()-t0:.1f}s")
    verdict = "PASS" if (instances == 1379 and passes == 1379 and audit_ok) else "FAIL"
    log(f"LOGITSREPLAY P0 instances={instances} pass={passes} worst_rel={worst_rel:.9g} verdict={verdict} pack_audit_ok={1 if audit_ok else 0} fails={fails[:20]}")
    log(f"LOGITSREPLAY_PHASE0 elapsed={time.time()-t0:.1f}s verdict={verdict}")
    return 0 if verdict == "PASS" else 1


# ---------------- Phase 1 ----------------

ARMS = {
    "A1": {"act": "B", "kv": "F16", "src": "native"},
    "A2": {"act": "G", "kv": "BF16", "src": "pack"},
    "A3": {"act": "F", "kv": "F16", "src": "native"},
    "A4": {"act": "G", "kv": "F16", "src": "pack"},
    "A5": {"act": "B", "kv": "BF16", "src": "native"},
    "A6": {"act": "F", "kv": "BF16", "src": "native"},
    "SWAP": {"act": "G", "kv": "F16", "src": "native"},  # label-swap diagnostic
}
ATTN_SCALE = 1.0 / math.sqrt(128.0)


def rmsnorm(x_f32, gamma_f32):
    x = np.asarray(x_f32, dtype=np.float64).reshape(-1)
    g = np.asarray(gamma_f32, dtype=np.float64).reshape(-1)
    inv = 1.0 / math.sqrt(float(np.dot(x, x)) / x.size + float(EPS_F32))
    return (x * inv * g).astype(np.float32)


def rmsnorm_heads(x_f32, gamma_f32, nhead):
    x = np.asarray(x_f32, dtype=np.float64).reshape(nhead, HD)
    g = np.asarray(gamma_f32, dtype=np.float64).reshape(-1)
    ss = np.sum(x * x, axis=1) / HD + float(EPS_F32)
    inv = 1.0 / np.sqrt(ss)
    return (x * inv[:, None] * g[None, :]).reshape(-1).astype(np.float32)


def rope(v_f32, nhead, cos64, sin64):
    v = np.asarray(v_f32, dtype=np.float64).reshape(nhead, HD)
    a = v[:, :64]; b = v[:, 64:]
    c = np.asarray(cos64, dtype=np.float64); s = np.asarray(sin64, dtype=np.float64)
    out = np.empty_like(v)
    out[:, :64] = a * c[None, :] - b * s[None, :]
    out[:, 64:] = a * s[None, :] + b * c[None, :]
    return out.reshape(-1).astype(np.float32)


def bf16_store_values(x_f32):
    x = np.ascontiguousarray(np.asarray(x_f32, dtype=np.float32).reshape(-1))
    u = x.view(np.uint32).copy()
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    u2 = u + np.uint32(0x7FFF) + lsb
    bf = (u2 >> np.uint32(16)) << np.uint32(16)
    return bf.view(np.float32).astype(np.float64)


def kv_store(x_f32, kvtype):
    if kvtype == "F16":
        return np.asarray(x_f32, dtype=np.float32).astype(np.float16).astype(np.float64).reshape(-1)
    return bf16_store_values(x_f32)


def attention(q_f32, Kcache, Vcache):
    # Kcache/Vcache: (t,1024) f64 stored values, t<=pos+1 rows filled
    t = Kcache.shape[0]
    Q = np.asarray(q_f32, dtype=np.float64).reshape(N_HEAD, HD)
    K = Kcache.reshape(t, N_KV, HD)
    V = Vcache.reshape(t, N_KV, HD)
    out = np.empty((N_HEAD, HD), dtype=np.float64)
    for kvh in range(N_KV):
        for gi in range(2):
            h = kvh * 2 + gi
            scores = (K[:, kvh, :] @ Q[h]) * ATTN_SCALE
            mx = float(np.max(scores))
            e = np.exp(scores - mx)
            w = e / float(np.sum(e))
            out[h] = w @ V[:, kvh, :]
    return out.reshape(-1).astype(np.float32)


def swiglu(gate, up):
    g = np.asarray(gate, dtype=np.float64).reshape(-1)
    u = np.asarray(up, dtype=np.float64).reshape(-1)
    silu = g / (1.0 + np.exp(-g))
    return (silu * u).astype(np.float32)


def readout_line(ctx, arm, pos, cand_f32, ref, refname, w12_token=None):
    m = vec_metrics(ref, cand_f32)
    amax_ref = m["amax_ref"]
    tol = 5e-3 * amax_ref
    margin = (tol / m["maxabs"]) if m["maxabs"] > 0 else float("inf")
    tag = "MARGINAL" if margin < 1.5 else "-"
    flip = ""
    if w12_token is not None:
        flip = f" w12_token={w12_token} flip={1 if m['argmax'] != w12_token else 0}"
    log(f"LOGITSREPLAY_LOGITS arm={arm} pos={pos} vs={refname} maxabs={m['maxabs']:.9g} "
        f"tol={tol:.9g} margin={margin:.9g} cos={m['cos']:.12g} argmax={m['argmax']}{flip} tag={tag}")
    return m, tol, margin


def do_phase1(arm_names, outdir):
    t0 = time.time()
    if os.path.exists(outdir):
        refuse("phase1_outdir_exists", outdir)
    for a in arm_names:
        if a not in ARMS:
            refuse("phase1_arm_unknown", a)
    ctx = verify_pins()
    open_ctx_files(ctx)
    os.mkdir(outdir)
    norms_native = load_norms(ctx, "native")
    norms_pack = load_norms(ctx, "pack")
    norms_by_src = {"native": norms_native, "pack": norms_pack}
    trig = ctx.trig.reshape(32, 2, 64)
    # per-arm state
    st = {}
    for a in arm_names:
        st[a] = {"kvK": [np.zeros((7, 1024), dtype=np.float64) for _ in range(NL)],
                 "kvV": [np.zeros((7, 1024), dtype=np.float64) for _ in range(NL)],
                 "x1": {}, "x2": {}, "xfin": {}, "logits": {}}
    need_native = any(ARMS[a]["src"] == "native" for a in arm_names)
    need_pack = any(ARMS[a]["src"] == "pack" for a in arm_names)
    head_exposures = []
    for pos in range(7):
        cos64 = trig[pos, 0]; sin64 = trig[pos, 1]
        emb_native = native_emb_row(ctx, TEACHER_IDS[pos]) if need_native else None
        emb_pack = ctx.rowcache[pos * 2048:(pos + 1) * 2048].copy() if need_pack else None
        cur = {}
        for a in arm_names:
            cur[a] = (emb_native.copy() if ARMS[a]["src"] == "native" else emb_pack.copy())
        for L in range(NL):
            planes = {a: {} for a in arm_names}
            for a in arm_names:
                gn = norms_by_src[ARMS[a]["src"]]
                planes[a]["xn"] = rmsnorm(cur[a], gn[f"blk.{L}.attn_norm.weight"])
            # Q/K/V (act xn, resid 0)
            for kind, outkey in (("attn_q", "qpre"), ("attn_k", "kpre"), ("attn_v", "v")):
                name = f"blk.{L}.{kind}.weight"
                decs = {}
                if need_native:
                    decs["native"] = make_blocked(decode_native(ctx, name), need_f64=True)
                if need_pack:
                    decs["pack"] = make_blocked(decode_pack(ctx, name), need_f64=False)
                for a in arm_names:
                    pure = gemv_pure(decs[ARMS[a]["src"]], planes[a]["xn"], ARMS[a]["act"])
                    planes[a][outkey] = pure.astype(np.float32)
                del decs
            for a in arm_names:
                gn = norms_by_src[ARMS[a]["src"]]
                qn = rmsnorm_heads(planes[a]["qpre"], gn[f"blk.{L}.attn_q_norm.weight"], N_HEAD)
                kn = rmsnorm_heads(planes[a]["kpre"], gn[f"blk.{L}.attn_k_norm.weight"], N_KV)
                planes[a]["q"] = rope(qn, N_HEAD, cos64, sin64)
                planes[a]["k"] = rope(kn, N_KV, cos64, sin64)
                st[a]["kvK"][L][pos] = kv_store(planes[a]["k"], ARMS[a]["kv"])
                st[a]["kvV"][L][pos] = kv_store(planes[a]["v"], ARMS[a]["kv"])
                planes[a]["attn"] = attention(planes[a]["q"], st[a]["kvK"][L][:pos + 1], st[a]["kvV"][L][:pos + 1])
            # O (+cur)
            name = f"blk.{L}.attn_output.weight"
            decs = {}
            if need_native:
                decs["native"] = make_blocked(decode_native(ctx, name), need_f64=True)
            if need_pack:
                decs["pack"] = make_blocked(decode_pack(ctx, name), need_f64=False)
            for a in arm_names:
                pure = gemv_pure(decs[ARMS[a]["src"]], planes[a]["attn"], ARMS[a]["act"])
                planes[a]["x1"] = (pure + cur[a].astype(np.float64)).astype(np.float32)
            del decs
            for a in arm_names:
                gn = norms_by_src[ARMS[a]["src"]]
                planes[a]["xn2"] = rmsnorm(planes[a]["x1"], gn[f"blk.{L}.ffn_norm.weight"])
            for kind, outkey in (("ffn_gate", "gate"), ("ffn_up", "up")):
                name = f"blk.{L}.{kind}.weight"
                decs = {}
                if need_native:
                    decs["native"] = make_blocked(decode_native(ctx, name), need_f64=True)
                if need_pack:
                    decs["pack"] = make_blocked(decode_pack(ctx, name), need_f64=False)
                for a in arm_names:
                    pure = gemv_pure(decs[ARMS[a]["src"]], planes[a]["xn2"], ARMS[a]["act"])
                    planes[a][outkey] = pure.astype(np.float32)
                del decs
            # DOWN (+x1)
            name = f"blk.{L}.ffn_down.weight"
            decs = {}
            if need_native:
                decs["native"] = make_blocked(decode_native(ctx, name), need_f64=True)
            if need_pack:
                decs["pack"] = make_blocked(decode_pack(ctx, name), need_f64=False)
            for a in arm_names:
                planes[a]["swi"] = swiglu(planes[a]["gate"], planes[a]["up"])
                pure = gemv_pure(decs[ARMS[a]["src"]], planes[a]["swi"], ARMS[a]["act"])
                planes[a]["x2"] = (pure + planes[a]["x1"].astype(np.float64)).astype(np.float32)
                st[a]["x1"][(pos, L)] = planes[a]["x1"].copy()
                st[a]["x2"][(pos, L)] = planes[a]["x2"].copy()
                cur[a] = planes[a]["x2"]
            del decs
        # final norm + head
        decs = {}
        if need_native:
            decs["native"] = decode_native(ctx, "token_embd.weight")
        if need_pack:
            decs["pack"] = decode_pack(ctx, "token_embd.weight")
        for a in arm_names:
            gn = norms_by_src[ARMS[a]["src"]]
            xfin = rmsnorm(cur[a], gn["output_norm.weight"])
            st[a]["xfin"][pos] = xfin.copy()
            pure = gemv_pure(decs[ARMS[a]["src"]], xfin, ARMS[a]["act"])
            st[a]["logits"][pos] = pure.astype(np.float32)
        if pos >= 3 and "A1" in st and "A2" in st:
            # head exposures (C7): A1 xfin/native, A2 xfin/pack, x {G,B,F}
            expo = {}
            for src_arm, decsrc in (("A1", "native"), ("A2", "pack")):
                xf = st[src_arm]["xfin"][pos]
                for q in ("G", "B", "F"):
                    lg = gemv_pure(decs[decsrc], xf, q).astype(np.float32)
                    expo[(src_arm, q)] = lg
                    m = vec_metrics(st[src_arm]["logits"][pos], lg)
                    log(f"LOGITSREPLAY_HEADX pos={pos} xfin={src_arm} headsrc={decsrc} quant={q} "
                        f"vs_arm_maxabs={m['maxabs']:.9g} vs_arm_rms={m['rms']:.9g} argmax={m['argmax']}")
            for src_arm in ("A1", "A2"):
                for q1, q2 in (("G", "B"), ("G", "F"), ("B", "F")):
                    m = vec_metrics(expo[(src_arm, q1)], expo[(src_arm, q2)])
                    log(f"LOGITSREPLAY_HEADPAIR pos={pos} xfin={src_arm} q1={q1} q2={q2} "
                        f"maxabs={m['maxabs']:.9g} rms={m['rms']:.9g}")
            # cross-source charge: B on A1 xfin, pack vs native
            lg_pack_b = gemv_pure(decs["pack"], st["A1"]["xfin"][pos], "B").astype(np.float32)
            m = vec_metrics(expo[("A1", "B")], lg_pack_b)
            log(f"LOGITSREPLAY_HEADXCHARGE pos={pos} quant=B xfin=A1 native_vs_pack maxabs={m['maxabs']:.9g} rms={m['rms']:.9g}")
            head_exposures.append(pos)
        del decs
        log(f"LOGITSREPLAY_PHASE1PROGRESS pos={pos} elapsed={time.time()-t0:.1f}s")
    # ---- snapshot logits + planes ----
    snap_logits = {}
    snap_planes = {}
    for pos in range(7):
        S = np.fromfile(os.path.join(DUMPS_DIR, f"pos{pos}", "S.bin"), dtype="<f4")
        snap_logits[pos] = plane(ctx, S, ctx.hdr["logits_off"] + (pos & 1) * VOCAB * 4, VOCAB).copy()
        for L in range(NL):
            snap_planes[(pos, L, "x1")] = plane(ctx, S, stage_off(ctx, L, STG["x1"]), 2048).copy()
            snap_planes[(pos, L, "x2")] = plane(ctx, S, stage_off(ctx, L, STG["x2"]), 2048).copy()
        snap_planes[(pos, -1, "xfin")] = plane(ctx, S, ctx.hdr["xfin_off"], 2048).copy()
    # ---- readouts vs W12 (p3-6) and vs snapshot logits (p0-6) ----
    ctrl_a1 = None
    ctrl_a2_log = None
    for a in arm_names:
        for j in range(4):
            pos = j + 3
            m, tol, margin = readout_line(ctx, a, pos, st[a]["logits"][pos], ctx.w12_rows[j], "W12", W12_TOKENS[j])
            if a == "A1":
                ok = (m["maxabs"] <= 0.05 and m["cos"] >= 0.99995 and m["argmax"] == W12_TOKENS[j]
                      and m["norm_ref"] > 0)
                ctrl_a1 = ok if ctrl_a1 is None else (ctrl_a1 and ok)
        for pos in range(7):
            m, tol, margin = readout_line(ctx, a, pos, st[a]["logits"][pos], snap_logits[pos], "SNAP")
            if a == "A2" and pos >= 3:
                j = pos - 3
                ok = (m["maxabs"] <= 0.05 and m["cos"] >= 0.99995 and m["argmax"] == DSP_ARGMAX[j])
                ctrl_a2_log = ok if ctrl_a2_log is None else (ctrl_a2_log and ok)
    # SWAP control evaluated explicitly (as A1 config)
    swap_verdict = None
    if "SWAP" in st:
        okall = True
        for j in range(4):
            pos = j + 3
            m = vec_metrics(ctx.w12_rows[j], st["SWAP"]["logits"][pos])
            ok = (m["maxabs"] <= 0.05 and m["cos"] >= 0.99995 and m["argmax"] == W12_TOKENS[j])
            okall = okall and ok
        swap_verdict = okall
        log(f"LOGITSREPLAY_CTRL name=SWAP_AS_A1 pass={1 if okall else 0} expected=0 note=label_swap_negative")
    # ---- A2 plane controls (399) ----
    plane_checks = 0
    plane_pass = 0
    if "A2" in st:
        for pos in range(7):
            for L in range(NL):
                for pl in ("x1", "x2"):
                    ref = snap_planes[(pos, L, pl)]
                    cand = st["A2"][pl][(pos, L)]
                    m = vec_metrics(ref, cand)
                    tol = 1e-3 * m["amax_ref"]
                    ok = (m["finite"] and m["norm_ref"] > 0 and m["maxabs"] <= tol and m["cos"] >= 0.9999)
                    plane_checks += 1; plane_pass += 1 if ok else 0
                    log(f"LOGITSREPLAY_PLANE arm=A2 pos={pos} layer={L} plane={pl} maxabs={m['maxabs']:.9g} "
                        f"maxref={m['amax_ref']:.9g} tol={tol:.9g} cos={m['cos']:.12g} pass={1 if ok else 0}")
            ref = snap_planes[(pos, -1, "xfin")]
            cand = st["A2"]["xfin"][pos]
            m = vec_metrics(ref, cand)
            tol = 1e-3 * m["amax_ref"]
            ok = (m["finite"] and m["norm_ref"] > 0 and m["maxabs"] <= tol and m["cos"] >= 0.9999)
            plane_checks += 1; plane_pass += 1 if ok else 0
            log(f"LOGITSREPLAY_PLANE arm=A2 pos={pos} layer=-1 plane=xfin maxabs={m['maxabs']:.9g} "
                f"maxref={m['amax_ref']:.9g} tol={tol:.9g} cos={m['cos']:.12g} pass={1 if ok else 0}")
        log(f"LOGITSREPLAY_PLANECOUNT checks={plane_checks} pass={plane_pass} expected_checks=399")
    # ---- pairwise logits + per-layer decay ----
    for pos in range(7):
        for ii in range(len(arm_names)):
            for jj in range(ii + 1, len(arm_names)):
                a1, a2 = arm_names[ii], arm_names[jj]
                m = vec_metrics(st[a1]["logits"][pos], st[a2]["logits"][pos])
                log(f"LOGITSREPLAY_PAIR pos={pos} a={a1} b={a2} maxabs={m['maxabs']:.9g} rms={m['rms']:.9g} cos={m['cos']:.12g}")
    if "A1" in st:
        for a in arm_names:
            if a == "A1":
                continue
            for pos in range(7):
                for L in range(NL):
                    m = vec_metrics(st["A1"]["x2"][(pos, L)], st[a]["x2"][(pos, L)])
                    log(f"LOGITSREPLAY_LAYERDECAY arm={a} vs=A1 pos={pos} layer={L} plane=x2 "
                        f"maxabs={m['maxabs']:.9g} rms={m['rms']:.9g} cos={m['cos']:.12g}")
                m = vec_metrics(st["A1"]["xfin"][pos], st[a]["xfin"][pos])
                log(f"LOGITSREPLAY_LAYERDECAY arm={a} vs=A1 pos={pos} layer=-1 plane=xfin "
                    f"maxabs={m['maxabs']:.9g} rms={m['rms']:.9g} cos={m['cos']:.12g}")
    # ---- write logits bins ('xb', absent-checked by creation) ----
    for a in arm_names:
        path = os.path.join(outdir, f"{a}_logits_f32.bin")
        with open(path, "xb") as f:
            for pos in range(7):
                f.write(np.asarray(st[a]["logits"][pos], dtype="<f4").tobytes())
        log(f"LOGITSREPLAY_LOGITSBIN arm={a} path={path} sha256={sha256_file(path)}")
    # ---- verdicts ----
    if "A1" in st and "A2" in st:
        a1ok = bool(ctrl_a1)
        a2ok = bool(ctrl_a2_log) and plane_checks == 399 and plane_pass == 399
        log(f"LOGITSREPLAY_CTRL name=A1_vs_W12 pass={1 if a1ok else 0}")
        log(f"LOGITSREPLAY_CTRL name=A2_vs_SNAP pass={1 if a2ok else 0} logits_pass={1 if ctrl_a2_log else 0} "
            f"planes={plane_pass}/{plane_checks}")
        verdict = "PASS-CTRL" if (a1ok and a2ok) else "REPLAY-INCONCLUSIVE"
        log(f"LOGITSREPLAY_PHASE1 arms={','.join(arm_names)} verdict={verdict} elapsed={time.time()-t0:.1f}s head_exposure_pos={head_exposures}")
        return 0 if verdict == "PASS-CTRL" else 1
    log(f"LOGITSREPLAY_PHASE1 arms={','.join(arm_names)} verdict=SUBSET elapsed={time.time()-t0:.1f}s")
    if "SWAP" in st:
        # label-swap attempt succeeds as a tool run iff SWAP fails A1 control
        return 0 if swap_verdict is False else 1
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("smoke")
    sub.add_parser("unit")
    pp = sub.add_parser("pins")
    pp.add_argument("--neg-s-copy", default=None)
    pp.add_argument("--w12-sha-override", default=None)
    pp.add_argument("--teacher-override", default=None, help="comma ids (negative tests only)")
    sub.add_parser("phase0")
    p1 = sub.add_parser("phase1")
    p1.add_argument("--arms", default="A1,A2,A3,A4,A5,A6")
    p1.add_argument("--outdir", required=True)
    args = ap.parse_args(argv)
    t0 = time.time()
    try:
        if args.cmd == "smoke":
            rc = do_smoke()
        elif args.cmd == "unit":
            rc = do_unit()
        elif args.cmd == "pins":
            t_ov = None
            if args.teacher_override is not None:
                t_ov = [int(v) for v in args.teacher_override.split(",") if v != ""]
            verify_pins(neg_s_copy=args.neg_s_copy, w12_sha_override=args.w12_sha_override,
                        teacher_override=t_ov)
            rc = 0
        elif args.cmd == "phase0":
            rc = do_phase0()
        elif args.cmd == "phase1":
            arm_names = [a.strip() for a in args.arms.split(",") if a.strip()]
            rc = do_phase1(arm_names, args.outdir)
        else:
            rc = 2
    except Refuse as r:
        log(f"LOGITSREPLAY_REFUSE field={r.field} detail={r.detail}")
        return 2
    except ToolFail as e:
        log(f"LOGITSREPLAY_TOOLFAIL detail={e}")
        return 3
    except Exception:
        traceback.print_exc()
        log("LOGITSREPLAY_TOOLFAIL detail=traceback_above")
        return 3
    log(f"LOGITSREPLAY_DONE cmd={args.cmd} rc={rc} elapsed={time.time()-t0:.1f}s")
    return rc


if __name__ == "__main__":
    sys.exit(main())
