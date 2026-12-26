#!/usr/bin/env python3
"""sc3_j3_sample.py - independent Python third implementation for J3 (G-J3-1).

Written fresh from the sc3-rope design note
formulas only (authorship independence statement for the REPORT):
  eps = f32 bits 0x358637bd widened to double;
  per-head RMSNorm-128: inv = 1/sqrt(ss/128 + eps), ss sequential
  ascending, y = ((x*inv)*gamma); NEOX pairs (i,i+64), theta=1e6,
  freq_i = pow(1e6, -2i/128) double, ang = p*freq_i, double cos/sin;
  scores: ascending double dot * (1/sqrt(128)) double, kv = q_head//2;
  softmax double exp(s-max), weighted V (V untouched).
Reads dumps only (vectors/gammas/meta + C double-stage dumps in the
run dir); never reads the pack/blobs, never imports engine code.
Gate G-J3-1: maxabs <= 1e-9*max(1,max|ref|) every stage incl.
scores/attn_out, full vectors; pos0 postrope == normed exactly.
Exit 0 iff all stages pass.
"""
import math
import struct
import sys
from pathlib import Path

HD = 128
HQ, HK, NT = 16, 8, 6
TPOS = [0, 1, 2, 3, 16, 127]
PPOS = [0, 1, 3, 16, 127]
EPS_D = struct.unpack("<f", struct.pack("<I", 0x358637BD))[0]
THETA = 1000000.0


def read_f32(path, n):
    data = Path(path).read_bytes()
    vals = struct.unpack("<%df" % n, data[: 4 * n])
    if len(data) != 4 * n:
        raise ValueError(f"short file {path}: {len(data)} != {4*n}")
    return list(vals)


def read_f64(path, n):
    data = Path(path).read_bytes()
    vals = struct.unpack("<%dd" % n, data[: 8 * n])
    if len(data) != 8 * n:
        raise ValueError(f"short file {path}: {len(data)} != {8*n}")
    return list(vals)


def norm_row(x, gamma):
    ss = 0.0
    for v in x:
        ss += v * v
    inv = 1.0 / math.sqrt(ss / 128.0 + EPS_D)
    return [(v * inv) * g for v, g in zip(x, gamma)]


def rope_row(normed, pos):
    out = list(normed)
    for i in range(64):
        freq = THETA ** (-2.0 * i / 128.0)
        ang = float(pos) * freq
        c = math.cos(ang)
        s = math.sin(ang)
        a = normed[i]
        b = normed[i + 64]
        out[i] = a * c - b * s
        out[i + 64] = a * s + b * c
    return out


def main():
    if len(sys.argv) != 2:
        print("usage: sc3_j3_sample.py <dumpdir>", file=sys.stderr)
        return 2
    d = Path(sys.argv[1])
    meta = (d / "meta.txt").read_text()
    # bit pins from dumps (census eps round-trip, theta bits)
    eps_bits_ok = "pin_eps_bits=0x358637bd" in meta
    theta_bits_ok = "pin_theta_bits=0x49742400" in meta
    census_val = None
    for line in meta.splitlines():
        if line.startswith("census_eps="):
            census_val = float(line.split("=", 1)[1])
    census_bits = struct.unpack("<I", struct.pack("<f", census_val))[0] if census_val is not None else 0
    pin_ok = eps_bits_ok and theta_bits_ok and census_bits == 0x358637BD
    print(f"SC3J3_PY_PIN eps_bits_ok={int(eps_bits_ok)} theta_bits_ok={int(theta_bits_ok)} "
          f"census_eps_bits=0x{census_bits:08x} pack_k_in_meta={int('pack_offset_k=273678336' in meta)} "
          f"pack_q_in_meta={int('pack_offset_q=278405632' in meta)} {'PASS' if pin_ok else 'FAIL'}")

    gq = read_f32(d / "gamma_q.f32", HD)
    gk = read_f32(d / "gamma_k.f32", HD)
    fails = 0 if pin_ok else 1
    stages = 0

    def check(name, mine, ref):
        nonlocal fails, stages
        stages += 1
        maxref = max((abs(v) for v in ref), default=0.0)
        tol = 1e-9 * max(1.0, maxref)
        obs = max((abs(a - b) for a, b in zip(mine, ref)), default=0.0)
        ok = obs <= tol
        if not ok:
            fails += 1
        print(f"SC3J3_PY stage={name} maxabs={obs:.12g} tol={tol:.12g} maxref={maxref:.12g} "
              f"margin={(tol/obs if obs else float('inf')):.6g} {'PASS' if ok else 'FAIL'}")
        return ok

    # per vector / position stages, full vectors
    vec_data = {}
    for vname in ("va", "vt", "vz"):
        qraw = read_f32(d / f"{vname}_qraw.f32", HQ * HD)
        kraw = read_f32(d / f"{vname}_kraw.f32", NT * HK * HD)
        vec_data[vname] = (qraw, kraw)
        for p in PPOS:
            ti = TPOS.index(p)
            qn, qp = [], []
            for h in range(HQ):
                row = qraw[h * HD:(h + 1) * HD]
                nrow = norm_row(row, gq)
                qn.extend(nrow)
                qp.extend(rope_row(nrow, p))
            kn, kp = [], []
            for h in range(HK):
                row = kraw[(ti * HK + h) * HD:(ti * HK + h + 1) * HD]
                nrow = norm_row(row, gk)
                kn.extend(nrow)
                kp.extend(rope_row(nrow, p))
            check(f"{vname}_p{p}_qnorm", qn, read_f64(d / f"{vname}_p{p}_qnorm_d.f64", HQ * HD))
            check(f"{vname}_p{p}_qpost", qp, read_f64(d / f"{vname}_p{p}_qpost_d.f64", HQ * HD))
            check(f"{vname}_p{p}_knorm", kn, read_f64(d / f"{vname}_p{p}_knorm_d.f64", HK * HD))
            check(f"{vname}_p{p}_kpost", kp, read_f64(d / f"{vname}_p{p}_kpost_d.f64", HK * HD))
            if p == 0:
                ok = (qn == qp) and (kn == kp)
                if not ok:
                    fails += 1
                print(f"SC3J3_PY pos0_exact vec={vname} q_exact={int(qn == qp)} k_exact={int(kn == kp)} "
                      f"{'PASS' if ok else 'FAIL'}")

    # grouped G1/G2 from VA dumps only
    vraw = read_f32(d / "va_vraw.f32", NT * HK * HD)
    qraw_va = vec_data["va"][0]
    kraw_va = vec_data["va"][1]
    scale = 1.0 / math.sqrt(128.0)
    for gname, qp_pos, tlist in (("g1", 3, [0, 1, 2, 3]), ("g2", 127, [0, 16, 127])):
        qpost = [rope_row(norm_row(qraw_va[h * HD:(h + 1) * HD], gq), qp_pos) for h in range(HQ)]
        kpost = []
        for tpos in tlist:
            ti = TPOS.index(tpos)
            kpost.append([rope_row(norm_row(kraw_va[(ti * HK + h) * HD:(ti * HK + h + 1) * HD], gk), tpos)
                          for h in range(HK)])
        scores, out = [], []
        for h in range(HQ):
            kv = h // 2
            srow = []
            for t in range(len(tlist)):
                dot = 0.0
                for i in range(HD):
                    dot += qpost[h][i] * kpost[t][kv][i]
                srow.append(dot * scale)
            scores.extend(srow)
            m = max(srow)
            exps = [math.exp(s - m) for s in srow]
            den = 0.0
            for e in exps:
                den += e
            w = [e / den for e in exps]
            orow = [0.0] * HD
            for i in range(HD):
                acc = 0.0
                for t, tpos in enumerate(tlist):
                    ti = TPOS.index(tpos)
                    acc += w[t] * vraw[(ti * HK + kv) * HD + i]
                orow[i] = acc
            out.extend(orow)
        check(f"{gname}_scores", scores, read_f64(d / f"{gname}_scores_d.f64", HQ * len(tlist)))
        check(f"{gname}_attn_out", out, read_f64(d / f"{gname}_out_d.f64", HQ * HD))

    print(f"SC3J3_PY summary stages={stages} fails={fails}")
    if fails:
        print("SC3J3_PY verdict=FAIL_G-J3-1")
        return 1
    print("SC3J3_PY verdict=PASS_G-J3-1")
    return 0


if __name__ == "__main__":
    sys.exit(main())
