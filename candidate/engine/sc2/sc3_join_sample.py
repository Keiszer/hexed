#!/usr/bin/env python3
"""S-C3 S0 join Python third-implementation sample checker (offline).

Contract: the sc3-join design note. Independent of
the C host tool: JSON manifest parsing here, struct-based fp16
widening ('<e'), float32-rounded asc/quotient with half-away
rounding for qa, and pack-tile grouped readers written from the
tile addressing (628 split-scale strips, 731 dv@512/coef@640,
670 lo/hi planes + dv@768). Gates:
  * sample rows: |py_grouped_scaled - C_ref| <= 1e-9 * max|ref|
    (C sample values from refs/<arm>.samples.tsv, maxref from
    plan.tsv #ARM rows);
  * when DSP dumps exist, qa reconstructed from the staged-act dump
    (vec splat words) must equal the qa recomputed here from the
    actf32 dump;
  * gather cross-check: pack codes vs native GGUF codes exact and
    pack dv bits == struct RNE(d*scale) for rows {0, 151935}.
Reads only; writes nothing. Exit 0 = all checks pass.
"""

import argparse
import json
import math
import struct
import sys


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def fp16(b):
    return struct.unpack("<e", b)[0]


def fp16_bits(x):
    return struct.unpack("<H", struct.pack("<e", x))[0]


def round_half_away(x):
    return math.floor(x + 0.5) if x >= 0 else math.ceil(x - 0.5)


def compute_qa(act):
    amax = max(abs(v) for v in act)
    asc = f32(amax / 127.0)
    qa = []
    for v in act:
        q = round_half_away(f32(v / asc))
        qa.append(max(-127, min(127, q)))
    return qa, asc, amax


def qa_from_staged(staged, K, cls):
    stride = 1152 if cls == 0 else 1024
    qa = [0] * K
    for kt in range(K // 32):
        base = kt * stride
        for vec in range(8):
            w = staged[base + vec * 128: base + vec * 128 + 4]
            for b in range(4):
                v = w[b]
                qa[kt * 32 + vec * 4 + b] = v - 256 if v > 127 else v
    return qa


def grouped_row(mode, sl, R, K, row, qa, act, asc, resid_v):
    rows_per = R // 8
    ntiles = (rows_per + 31) // 32
    nkt = K // 32
    t = row // rows_per
    rem = row % rows_per
    ti = rem // 32
    j = rem % 32
    g = 0.0
    if mode == 628:
        group_off = ((t * ntiles + ti) * nkt) * 576
        for kt in range(nkt):
            tilew = sl[group_off + kt * 512: group_off + kt * 512 + 512]
            scb = sl[group_off + nkt * 512 + (kt // 2) * 128:]
            d = fp16(scb[2 * (2 * j + (kt & 1)): 2 * (2 * j + (kt & 1)) + 2])
            dot = 0
            for i in range(4):
                for jj in range(4):
                    byte = tilew[128 * i + 4 * j + jj]
                    plo = 8 * i + jj
                    dot += ((byte & 15) - 8) * qa[kt * 32 + plo]
                    dot += ((byte >> 4) - 8) * qa[kt * 32 + plo + 4]
            g += d * dot
        return asc * g
    if mode == 731:
        for kt in range(nkt):
            off = (((t * ntiles + ti) * nkt + kt) * 768)
            tile = sl[off: off + 768]
            dv = struct.unpack("<f", tile[512 + j * 4: 512 + j * 4 + 4])[0]
            coef = struct.unpack("<f", tile[640 + j * 4: 640 + j * 4 + 4])[0]
            dot = 0
            for i in range(4):
                for jj in range(4):
                    byte = tile[128 * i + 4 * j + jj]
                    plo = 8 * i + jj
                    dot += (byte & 15) * qa[kt * 32 + plo]
                    dot += (byte >> 4) * qa[kt * 32 + plo + 4]
            asum = sum(qa[kt * 32: kt * 32 + 32])
            g += dv * dot + coef * asum
        return resid_v + asc * g
    # 670
    for kt in range(nkt):
        off = (((t * ntiles + ti) * nkt + kt) * 896)
        tile = sl[off: off + 896]
        dv0 = fp16(tile[768 + j * 2: 768 + j * 2 + 2])
        dv1 = fp16(tile[768 + 64 + j * 2: 768 + 64 + j * 2 + 2])
        for lk in range(32):
            gg = lk >> 2
            pos = j * 4 + (lk & 3)
            lo = (tile[(gg >> 1) * 128 + pos] >> ((gg & 1) * 4)) & 15
            hi = (tile[512 + (gg >> 2) * 128 + pos] >> ((gg & 3) * 2)) & 3
            qp = (lo | (hi << 4)) - 32
            dv = dv1 if lk >= 16 else dv0
            g += dv * qp * qa[kt * 32 + lk]
    return asc * g


def native_code(blk, e):
    c = e // 128
    w = e % 128
    g = w // 32
    l = w % 32
    ql = blk[c * 64:(c + 1) * 64]
    qh = blk[128 + c * 32: 128 + (c + 1) * 32]
    if g == 0:
        lo, hi = ql[l] & 15, (qh[l] >> 0) & 3
    elif g == 1:
        lo, hi = ql[l + 32] & 15, (qh[l] >> 2) & 3
    elif g == 2:
        lo, hi = ql[l] >> 4, (qh[l] >> 4) & 3
    else:
        lo, hi = ql[l + 32] >> 4, (qh[l] >> 6) & 3
    return lo | (hi << 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--blobs", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--refs", required=True)
    ap.add_argument("--dumps", default=None)
    ap.add_argument("--plan", required=True)
    args = ap.parse_args()

    man = json.load(open(args.manifest))
    tensors = {t["name"]: t for t in man["tensors"]}
    plan_arms = {}
    with open(args.plan) as f:
        for line in f:
            if line.startswith("#ARM\t"):
                kv = dict(p.split("=", 1) for p in line.rstrip("\n").split("\t")[1:] if "=" in p)
                plan_arms[kv["arm"]] = kv

    blobs = open(args.blobs, "rb")
    gguf = open(args.gguf, "rb")

    sampled = {
        "A1": [0, 2047], "A2": [0, 2047],
        "A3": [0, 2047], "A4": [0, 2047],
        "A7": [0, 75, 18991, 18992, 151934, 151935],
    }
    fails = 0
    checks = 0
    for arm, rows in sampled.items():
        meta = plan_arms.get(arm)
        if meta is None:
            print(f"SC3JOINPY_FAIL arm={arm} missing_plan_row")
            fails += 1
            continue
        t = tensors[meta["tensor"]]
        mode = int(meta["mode"])
        R = int(t["R"])
        K = int(t["K"])
        cls = int(meta["cls"])
        maxref = float(meta["maxref"])
        tol = 1e-9 * maxref
        act = list(struct.unpack(f"<{K}f", open(f"{args.refs}/{arm}.actf32.bin", "rb").read()))
        qa_calc, asc, amax = compute_qa(act)
        resid = [0.0] * R
        if mode == 731:
            resid = list(struct.unpack(f"<{R}f", open(f"{args.refs}/{arm}.resid.bin", "rb").read()))
        qa_use = qa_calc
        if args.dumps:
            try:
                staged = open(f"{args.dumps}/{arm}.act.bin", "rb").read()
            except FileNotFoundError:
                staged = None
            if staged is not None:
                qa_dump = qa_from_staged(staged, K, cls)
                mismatch = sum(1 for a, b in zip(qa_dump, qa_calc) if a != b)
                checks += 1
                ok = mismatch == 0
                if not ok:
                    fails += 1
                print(f"SC3JOINPYQA arm={arm} dumped_qa_mismatch={mismatch} ok={1 if ok else 0}")
                qa_use = qa_dump
        cref = {}
        with open(f"{args.refs}/{arm}.samples.tsv") as f:
            for line in f:
                p = line.rstrip("\n").split("\t")
                cref[int(p[1])] = float(p[2])
        blobs.seek(int(t["pack_offset"]))
        sl = blobs.read(int(t["pack_nbytes"]))
        for r in rows:
            py = grouped_row(mode, sl, R, K, r, qa_use, act, asc, resid[r])
            diff = abs(py - cref[r])
            ok = diff <= tol
            checks += 1
            if not ok:
                fails += 1
            print(f"SC3JOINPY arm={arm} row={r} py={py:.17g} cref={cref[r]:.17g} diff={diff:.6g} tol={tol:.6g} ok={1 if ok else 0}")

    # gather cross-check rows {0, 151935}
    tok = tensors["token_embd.weight"]
    R, K = int(tok["R"]), int(tok["K"])
    rows_per = R // 8
    ntiles = (rows_per + 31) // 32
    nkt = K // 32
    nb = K // 256
    blobs.seek(int(tok["pack_offset"]))
    sl = blobs.read(int(tok["pack_nbytes"]))
    for row in (0, 151935):
        t = row // rows_per
        rem = row % rows_per
        ti = rem // 32
        j = rem % 32
        codebad = 0
        dvbad = 0
        for kt in range(nkt):
            off = (((t * ntiles + ti) * nkt + kt) * 896)
            tile = sl[off: off + 896]
            b256 = kt // 8
            sb = kt % 8
            si = sb * 2
            gguf.seek(int(tok["native_file_offset"]) + (row * nb + b256) * 210)
            nblk = gguf.read(210)
            df = fp16(nblk[208:210])
            sc = [struct.unpack("<b", nblk[192 + si:192 + si + 1])[0],
                  struct.unpack("<b", nblk[192 + si + 1:192 + si + 2])[0]]
            dv0 = struct.unpack("<H", tile[768 + j * 2: 768 + j * 2 + 2])[0]
            dv1 = struct.unpack("<H", tile[768 + 64 + j * 2: 768 + 64 + j * 2 + 2])[0]
            if dv0 != fp16_bits(df * sc[0]) or dv1 != fp16_bits(df * sc[1]):
                dvbad += 1
            for lk in range(32):
                gg = lk >> 2
                pos = j * 4 + (lk & 3)
                lo = (tile[(gg >> 1) * 128 + pos] >> ((gg & 1) * 4)) & 15
                hi = (tile[512 + (gg >> 2) * 128 + pos] >> ((gg & 3) * 2)) & 3
                if (lo | (hi << 4)) != native_code(nblk, sb * 32 + lk):
                    codebad += 1
        ok = codebad == 0 and dvbad == 0
        checks += 1
        if not ok:
            fails += 1
        print(f"SC3JOINPYGATHER consumer=host_gather_leg row={row} codebad={codebad} dvbad={dvbad} ok={1 if ok else 0}")

    print(f"SC3JOINPYSUM checks={checks} fails={fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
